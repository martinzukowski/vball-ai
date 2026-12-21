"""Analyze: detect rallies on a ready video with the heuristic detector.

Downloads the playback proxy, measures motion/whistle signals inside the play area, stores
them as an artifact (so changing sensitivity later doesn't need re-decoding), runs
``heuristic-v1`` and writes an analysis run + rallies. The new run becomes the active one
atomically with the job's success.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import Connection, func, insert, select, update
from sqlalchemy.orm import Session

from vball_core import jobs, pipelines
from vball_core.db.enums import (
    CalibrationSource,
    JobKind,
    ModelStatus,
    ModelTask,
    RunStatus,
    VideoStatus,
)
from vball_core.db.models import AnalysisRun, CameraSegment, ModelVersion, Rally, Video
from vball_core.logging import get_logger
from vball_core.settings import Settings
from vball_core.storage import ObjectStorage
from vball_worker.context import JobContext, JobResult
from vball_worker.media import InvalidMediaError
from vball_worker.rally.features import extract_features
from vball_worker.rally.heuristic import DETECTOR, detect_rallies, sensitivity_options

log = get_logger("vball_worker.analyze")
_BUNDLES: dict[str, Any] = {}  # sha256 -> loaded model, reused across jobs


def production_rally_model(ctx: JobContext) -> ModelVersion | None:
    with Session(ctx.engine, expire_on_commit=False) as session:
        mv = session.scalars(
            select(ModelVersion).where(
                ModelVersion.task == ModelTask.RALLY, ModelVersion.status == ModelStatus.PRODUCTION
            )
        ).first()
        if mv is not None:
            session.expunge(mv)
        return mv


def load_model(mv: ModelVersion, storage: ObjectStorage, settings: Settings) -> Any:
    if mv.sha256 in _BUNDLES:
        return _BUNDLES[mv.sha256]
    from vball_ml.rally_model import load_bundle  # heavy import (torch) only when needed

    cache = Path(settings.worker_scratch_dir or tempfile.gettempdir()) / "models"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{mv.sha256}.pt"
    if not path.exists():
        storage.download(mv.artifact_uri, str(path))
    if hashlib.sha256(path.read_bytes()).hexdigest() != mv.sha256:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"model artifact {mv.artifact_uri} failed its sha256 check")
    _BUNDLES[mv.sha256] = load_bundle(str(path))
    return _BUNDLES[mv.sha256]


def reusable_features(ctx: JobContext, video_id: Any, play_area: Any) -> str | None:
    """Key of features saved by an earlier analysis of this video with the same extractor and
    play area, so re-detection with a new model takes seconds instead of re-running DINOv2."""
    from vball_ml.features import EXTRACTOR_VERSION

    with ctx.engine.connect() as conn:
        rows = conn.execute(
            select(AnalysisRun.params)
            .where(AnalysisRun.video_id == video_id)
            .order_by(AnalysisRun.created_at.desc())
        ).all()
    for (params,) in rows:
        key = (params or {}).get("learned_features_key")
        if not key:
            continue
        same_extractor = params.get("extractor", EXTRACTOR_VERSION) == EXTRACTOR_VERSION
        if same_extractor and params.get("play_area") == play_area:
            return str(key)
    return None


_BALL_NET: dict[str, Any] = {}  # storage key -> loaded WASB model


def previous_key(ctx: JobContext, video_id: Any, name: str) -> str | None:
    """An artifact (e.g. "ball_key", "players_key") from the newest analysis of the video that
    has one: a re-analysis (new rally model) keeps the ball path and player tracks found earlier,
    and with the player tracks the owner's names, which are stored next to them."""
    with ctx.engine.connect() as conn:
        rows = conn.execute(
            select(AnalysisRun.params)
            .where(AnalysisRun.video_id == video_id)
            .order_by(AnalysisRun.created_at.desc())
        ).all()
    for (params,) in rows:
        if (params or {}).get(name):
            return str(params[name])
    return None


def previous_ball_key(ctx: JobContext, video_id: Any) -> str | None:
    """Ball path from an earlier analysis (re-analysis after the original was deleted)."""
    return previous_key(ctx, video_id, "ball_key")


def track_ball(
    ctx: JobContext,
    settings: Settings,
    storage: ObjectStorage,
    original_key: str,
    work: Path,
    duration: float,
    out_key: str,
    rallies: list[tuple[float, float]] | None = None,
) -> str | None:
    """Run WASB on the full-resolution original (or the playback copy once the original is gone)
    and store the ball path as JSON. Failures are logged, not raised: rallies are the main
    result, the ball path is extra."""
    try:
        from vball_ml.ball import FPS, best_path, load_wasb, to_json, track

        if settings.ball_model_key not in _BALL_NET:
            weights = work / "wasb.pth.tar"
            storage.download(settings.ball_model_key, str(weights))
            _BALL_NET[settings.ball_model_key] = load_wasb(weights)
        original = work / "original"
        with ctx.stage("download_original"):
            storage.download(original_key, str(original))
        with ctx.stage("ball"):
            result = track(
                original,
                _BALL_NET[settings.ball_model_key],
                on_progress=lambda p: ctx.progress(0.86 + 0.1 * p),
                expected_frames=int(duration * FPS),
            )
        result["x"], result["y"] = best_path(result["candidates"], result["fps"], rallies or [])
        path = work / "ball.json"
        path.write_text(json.dumps(to_json(result), separators=(",", ":")))
        storage.upload(str(path), out_key, "application/json")
        # Raw candidates (several per frame) so path linking can be improved without re-running
        # the tracker.
        cand = work / "ball_candidates.npz"
        np.savez_compressed(cand, candidates=result["candidates"], fps=result["fps"])
        storage.upload(
            str(cand),
            out_key.replace("ball.json", "ball_candidates.npz"),
            "application/octet-stream",
        )
        seen = float((~np.isnan(result["x"])).mean()) if len(result["x"]) else 0.0
        log.info("ball_tracked", frames=len(result["x"]), seen=round(seen, 3))
        return out_key
    except Exception as exc:
        log.error("ball_tracking_failed", error=type(exc).__name__, detail=str(exc)[:300])
        return None


def track_players(
    ctx: JobContext,
    settings: Settings,
    storage: ObjectStorage,
    proxy_key: str,
    work: Path,
    out_key: str,
    rallies: list[tuple[float, float]],
    previous_key: str | None = None,
) -> str | None:
    """Detect and track people during rallies on the playback copy, mark our (near-side)
    players and store them as JSON. Failures are logged, not raised (players are extra).
    ``previous_key``: the players.json the owner's names refer to, if not ``out_key`` (an earlier
    analysis); the names are carried over to the new tracks."""
    try:
        from vball_ml.players import (
            FPS,
            Appearance,
            carry_over,
            carry_roster,
            detect_and_track,
            load_reid,
            our_side,
            people_artifacts,
            reid_embeddings,
            split_tracks,
            to_json,
        )

        for local, key in (
            (settings.players_weights, settings.players_model_key),
            (settings.reid_weights, settings.reid_model_key),
        ):
            if not Path(local).exists():  # first run on this machine: fetch from storage
                Path(local).parent.mkdir(parents=True, exist_ok=True)
                storage.download(key, local)
        app = Appearance()
        proxy = work / "proxy_players.mp4"
        with ctx.stage("download_proxy"):
            storage.download(proxy_key, str(proxy))
        with ctx.stage("players"):
            det = detect_and_track(
                str(proxy),
                rallies,
                settings.players_weights,
                on_progress=lambda p: ctx.progress(0.5 + 0.4 * p),
                appearance=app,
            )
        # Describe each person along the whole track and cut tracks where the tracker swapped to
        # someone else, before sides are voted per track and before the name grid is built.
        with ctx.stage("people"):
            emb = reid_embeddings(app, load_reid(settings.reid_weights))
            det, pieces = split_tracks(det, app, emb)
            ours, net = our_side(det, FPS, rallies)
            index, sheet, vecs = people_artifacts(det, ours, pieces)
        roster = carry_names(storage, work, previous_key or out_key, det, carry_over, carry_roster)
        path = work / "players.json"
        path.write_text(json.dumps(to_json(det, ours, net), separators=(",", ":")))
        storage.upload(str(path), out_key, "application/json")
        # Name grid: who's who (photos + re-ID descriptions per tracked person)
        base = out_key.replace("players.json", "people")
        for name, data, ctype in (
            (".json", json.dumps(index, separators=(",", ":")).encode(), "application/json"),
            (".jpg", sheet, "image/jpeg"),
            ("_emb.bin", vecs, "application/octet-stream"),
        ):
            f = work / f"people{name}"
            f.write_bytes(data)
            storage.upload(str(f), base + name, ctype)
        if roster is not None:  # last, so names never point at tracks that weren't uploaded
            f = work / "roster.json"
            f.write_text(json.dumps(roster))
            key = out_key.replace("players.json", "roster.json")
            storage.upload(str(f), key, "application/json")
        log.info(
            "players_tracked",
            names_carried=len(roster["people"]) if roster else 0,
            boxes=len(det.frame),
            ours=int(ours.sum()),
            tracks=len(app.samples),
            pieces=len(pieces),
        )
        return out_key
    except Exception as exc:
        log.error("player_tracking_failed", error=type(exc).__name__, detail=str(exc)[:300])
        return None


def find_touches(
    ctx: JobContext,
    storage: ObjectStorage,
    work: Path,
    ball_key: str,
    players_key: Any,
    rallies: list[tuple[float, float]],
    out_key: str,
) -> str | None:
    """Ball touches (vball_ml.touches: gravity arcs + learned scoring) from the stored ball path
    and player boxes, saved as JSON. CPU only, a few seconds. Failures are logged, not raised
    (touches are extra)."""
    try:
        from vball_core.action_types import add_types
        from vball_ml.touches import detect

        with ctx.stage("touches"):
            bpath = work / "ball_for_touches.json"
            storage.download(ball_key, str(bpath))
            players = None
            if players_key:
                ppath = work / "players_for_touches.json"
                storage.download(str(players_key), str(ppath))
                players = json.loads(ppath.read_text())
            ball = json.loads(bpath.read_text())
            out = detect(ball, rallies, players)
            out["touches"] = add_types(ball, out["touches"])  # serve / set / attack ... (guesses)
            path = work / "touches.json"
            path.write_text(json.dumps(out, separators=(",", ":")))
            storage.upload(str(path), out_key, "application/json")
        log.info("touches_found", touches=len(out["touches"]))
        return out_key
    except Exception as exc:
        log.error("touches_failed", error=type(exc).__name__, detail=str(exc)[:300])
        return None


def carry_names(
    storage: ObjectStorage,
    work: Path,
    old_key: str,
    det: Any,
    carry_over: Any,
    carry_roster: Any,
) -> dict[str, Any] | None:
    """Re-tracking renumbers tracks; keep the owner's names by moving each pick to the new track
    with the same photo. Reads the previous players.json, so call it before uploading the new
    one. Returns the renumbered roster, or None if there was none (or it couldn't be read, in
    which case the old file is left alone)."""
    base = old_key.replace("players.json", "")
    if storage.object_size(base + "roster.json") is None:
        return None
    try:
        old_players, old_roster = work / "players_old.json", work / "roster_old.json"
        storage.download(old_key, str(old_players))
        storage.download(base + "roster.json", str(old_roster))
        mapping = carry_over(json.loads(old_players.read_text())["frames"], det)
        roster: dict[str, Any] = carry_roster(json.loads(old_roster.read_text()), mapping)
        return roster
    except Exception as exc:  # names are the owner's work: keep the old file, say why
        log.error("names_not_carried", error=type(exc).__name__, detail=str(exc)[:300])
        return None


def learned_rallies(
    ctx: JobContext,
    proxy: Path,
    play_area: Any,
    bundle: Any,
    work: Path,
    duration: float,
    storage: ObjectStorage,
    reuse_key: str | None = None,
) -> list[dict[str, Any]]:
    import numpy as np

    from vball_ml.features import audio_bands, video_embeddings
    from vball_ml.rally_model import STEP

    feat_file = work / "learned_features.npz"
    x = None
    if reuse_key:
        try:
            with ctx.stage("reuse_features"):
                storage.download(reuse_key, str(feat_file))
                x = np.load(feat_file)["x"]
        except Exception as exc:  # artifact gone: fall back to extracting again
            log.warning("feature_reuse_failed", error=type(exc).__name__)
            x = None
    if x is None:
        with ctx.stage("embeddings"):
            vid = video_embeddings(
                proxy,
                play_area,
                on_progress=lambda p: ctx.progress(0.05 + 0.8 * p),
                expected_steps=int(duration / STEP) + 1,
            )
            x = np.concatenate([vid, audio_bands(proxy, len(vid))], axis=1).astype(np.float32)
        # Keep the features so this video can become training data without re-extracting.
        np.savez_compressed(feat_file, x=x)
    ctx.progress(0.85)
    with ctx.stage("model"):
        prob, spans = bundle.rallies(x)  # recipe (motion, normalisation, decoding) from the model
    return [
        {
            "start": s,
            "end": e,
            "confidence": float(prob[int(s / STEP) : max(int(s / STEP) + 1, int(e / STEP))].mean()),
        }
        for s, e in spans
    ]


def run_analyze(ctx: JobContext, settings: Settings, storage: ObjectStorage) -> JobResult:
    with Session(ctx.engine, expire_on_commit=False) as session:
        video = session.get(Video, ctx.job.video_id)
        if video is not None:
            session.expunge(video)
    if video is None or video.status == VideoStatus.DELETED:
        raise InvalidMediaError("The video was deleted.")
    if video.status != VideoStatus.READY or not video.proxy_key or not video.duration_s:
        raise InvalidMediaError("The video isn't ready for analysis.")
    duration = float(video.duration_s)
    if ctx.job.params.get("ball_only"):
        return run_ball_only(ctx, settings, storage, video, duration)
    proxy_key = video.proxy_key
    sensitivity = int(ctx.job.params.get("sensitivity", 0))
    play_area = video.play_area
    run_id = uuid.uuid4()

    mv = production_rally_model(ctx)
    learned_features_key: str | None = None
    learned: list[dict[str, Any]] | None = None
    fallback_reason: str | None = None if mv else "no production rally model"
    feats = None
    det = None
    with tempfile.TemporaryDirectory(dir=settings.worker_scratch_dir, prefix="analyze-") as tmp:
        work = Path(tmp)
        proxy = work / "proxy.mp4"
        with ctx.stage("download"):
            storage.download(proxy_key, str(proxy))
        ctx.progress(0.05)
        if mv is not None:
            try:
                # fresh_features: re-embed even if saved features exist (timing/extractor tests)
                reuse_key = (
                    None
                    if ctx.job.params.get("fresh_features")
                    else reusable_features(ctx, video.id, play_area)
                )
                learned = learned_rallies(
                    ctx,
                    proxy,
                    play_area,
                    load_model(mv, storage, settings),
                    work,
                    duration,
                    storage,
                    reuse_key,
                )
                feat_file = work / "learned_features.npz"
                if reuse_key:
                    learned_features_key = reuse_key
                elif feat_file.exists():
                    learned_features_key = (
                        f"artifacts/{video.owner_id}/{video.id}/{run_id}/learned_features.npz"
                    )
                    storage.upload(str(feat_file), learned_features_key, "application/octet-stream")
            except Exception as exc:  # keep the user's video usable: fall back to the heuristic
                fallback_reason = f"learned model failed: {type(exc).__name__}"
                log.error("learned_model_failed", error=type(exc).__name__, detail=str(exc)[:300])
        # The ball path is added by a separate "ball only" job (queued below) so rallies don't
        # wait for it; a re-analysis keeps the path found earlier.
        ball_key = previous_ball_key(ctx, video.id)
        track_original = (
            settings.ball_tracking and video.original_deleted_at is None and ball_key is None
        )
        if learned is None:
            with ctx.stage("features"):
                feats = extract_features(
                    proxy,
                    duration,
                    play_area,
                    on_progress=lambda p: ctx.progress(0.05 + 0.85 * p),
                )
            blob = gzip.compress(json.dumps(feats.to_json()).encode())
            features_key = f"artifacts/{video.owner_id}/{video.id}/{run_id}/features.json.gz"
            with ctx.stage("upload"):
                path = work / "features.json.gz"
                path.write_bytes(blob)
                storage.upload(str(path), features_key, "application/gzip")
            with ctx.stage("detect"):
                det = detect_rallies(feats, sensitivity_options(sensitivity))
    ctx.progress(0.97)

    if learned is not None and mv is not None:
        detector = f"learned:{mv.version}"
        pipeline = pipelines.RALLY_LEARNED
        found = learned
        params: dict[str, Any] = {
            "detector": detector,
            "model_version": mv.version,
            "sensitivity": 0,
            "play_area": play_area,
            "mode": "learned",
            "camera_moves": [],
            "learned_features_key": learned_features_key,
            "extractor": "dinov2s-cls-crop+logband32-v1",
        }
        cams = [0.0]
    else:
        if feats is None or det is None:
            raise RuntimeError("no rally detection result")
        detector, pipeline = DETECTOR, pipelines.RALLY_HEURISTIC
        found = [
            {
                "start": r["start"],
                "end": r["end"],
                "serve": r.get("serve"),
                "whistle": r.get("whistle"),
                "score": r.get("score"),
            }
            for r in det.rallies
        ]
        params = {
            "detector": detector,
            "sensitivity": sensitivity,
            "play_area": play_area,
            "mode": det.mode,
            "whistles": len(det.whistles),
            "features_key": features_key,
            "features_sha256": hashlib.sha256(blob).hexdigest(),
            "camera_moves": feats.cams[1:],
            "fallback_reason": fallback_reason,
        }
        cams = feats.cams

    params["ball_key"] = ball_key
    params["players_key"] = previous_key(ctx, video.id, "players_key")
    params["touches_key"] = previous_key(ctx, video.id, "touches_key")

    def finalize(conn: Connection) -> None:
        conn.execute(
            update(AnalysisRun)
            .where(AnalysisRun.video_id == video.id, AnalysisRun.is_active)
            .values(is_active=False)
        )
        conn.execute(
            insert(AnalysisRun).values(
                id=run_id,
                video_id=video.id,
                job_id=ctx.job.id,
                pipeline_version=pipeline,
                params=params,
                model_version_ids=[mv.id] if (mv is not None and learned is not None) else [],
                status=RunStatus.SUCCEEDED,
                is_active=True,
            )
        )
        bounds = [*cams, duration]
        segs = [
            {
                "analysis_run_id": run_id,
                "start_t": bounds[i],
                "end_t": bounds[i + 1],
                "source": CalibrationSource.MANUAL if play_area else None,
                "image_keypoints": {"play_area": play_area} if play_area else None,
            }
            for i in range(len(cams))
            if bounds[i + 1] > bounds[i]
        ]
        if segs:
            conn.execute(insert(CameraSegment), segs)
        rows = []
        for r in found:
            start, end = float(r["start"]), min(float(r["end"]), duration)
            if end <= start:
                continue
            serve = r.get("serve")
            rows.append(
                {
                    "analysis_run_id": run_id,
                    "video_id": video.id,
                    "start_t": start,
                    "end_t": end,
                    "serve_t": serve if serve is not None and start <= serve <= end else None,
                    # Learned: mean model probability inside the rally (not calibrated yet).
                    # Heuristic scores aren't probabilities, so they stay NULL.
                    "confidence": r.get("confidence"),
                    "detector": detector,
                    "model_version_id": mv.id if learned is not None and mv is not None else None,
                    "features": {"score": r.get("score"), "whistle": bool(r.get("whistle"))},
                }
            )
        if rows:
            conn.execute(insert(Rally), rows)
        if track_original:
            jobs.enqueue(
                conn,
                video_id=video.id,
                owner_id=video.owner_id,
                kind=JobKind.ANALYZE,
                pipeline_version=pipelines.RALLY_HEURISTIC,
                params={"ball_only": True},
            )

    return JobResult(finalize=finalize)


def run_ball_only(
    ctx: JobContext, settings: Settings, storage: ObjectStorage, video: Video, duration: float
) -> JobResult:
    """Ball path for a video whose rallies are already done: track on the full-resolution
    original (the playback copy if it's gone), attach the path to the active analysis, then
    delete the original."""
    with ctx.engine.connect() as conn:
        run = conn.execute(
            select(AnalysisRun.id, AnalysisRun.params).where(
                AnalysisRun.video_id == video.id, AnalysisRun.is_active
            )
        ).first()
        if run is None:
            raise InvalidMediaError("No rally analysis to add the ball path to.")
        rallies = [
            (float(a), float(b))
            for a, b in conn.execute(
                select(Rally.start_t, Rally.end_t).where(Rally.analysis_run_id == run.id)
            )
        ]
    if ctx.job.params.get("relink"):
        return relink_ball(ctx, storage, video, run.params or {}, rallies, settings)
    run_id = run.id
    touches_only = bool(ctx.job.params.get("touches_only"))
    do_ball = not ctx.job.params.get("players_only") and not touches_only
    # The original is deleted once the ball has been tracked; re-tracking (e.g. with a better
    # detector) then reads the 720p playback copy, decoded to the same 1024x576 frames.
    had_original = video.original_deleted_at is None
    ball_source = video.original_key if had_original else video.proxy_key
    if do_ball and not ball_source:
        raise InvalidMediaError("No video file is available for ball tracking.")
    added: dict[str, str] = {}
    with tempfile.TemporaryDirectory(dir=settings.worker_scratch_dir, prefix="ball-") as tmp:
        if do_ball:
            key = track_ball(
                ctx,
                settings,
                storage,
                str(ball_source),
                Path(tmp),
                duration,
                f"artifacts/{video.owner_id}/{video.id}/{run_id}/ball.json",
                rallies,
            )
            if key is None:  # keep the original so a later run can try again
                raise RuntimeError("ball tracking failed")
            added["ball_key"] = key
        # "no_players": re-track the ball only (e.g. a new ball detector), keep the players
        do_players = (
            settings.players_tracking and not ctx.job.params.get("no_players") and not touches_only
        )
        if do_players and video.proxy_key and rallies:
            pkey = track_players(
                ctx,
                settings,
                storage,
                video.proxy_key,
                Path(tmp),
                f"artifacts/{video.owner_id}/{video.id}/{run_id}/players.json",
                rallies,
                previous_key=(run.params or {}).get("players_key")
                or previous_key(ctx, video.id, "players_key"),
            )
            if pkey:
                added["players_key"] = pkey
        params = (run.params or {}) | added
        if params.get("ball_key") and rallies:
            tkey = find_touches(
                ctx,
                storage,
                Path(tmp),
                str(params["ball_key"]),
                params.get("players_key"),
                rallies,
                f"artifacts/{video.owner_id}/{video.id}/{run_id}/touches.json",
            )
            if tkey:
                added["touches_key"] = tkey
    if not added:
        raise RuntimeError("nothing was tracked")

    def finalize(conn: Connection) -> None:
        pairs = [v for item in added.items() for v in item]
        conn.execute(
            update(AnalysisRun)
            .where(AnalysisRun.video_id == video.id, AnalysisRun.is_active)
            .values(params=AnalysisRun.params.op("||")(func.jsonb_build_object(*pairs)))
        )

    def delete_original() -> None:
        if settings.keep_originals or not do_ball or not had_original:
            return
        try:
            storage.delete(video.original_key)
            with ctx.engine.begin() as conn:
                conn.execute(
                    update(Video)
                    .where(Video.id == video.id)
                    .values(original_deleted_at=datetime.now(UTC))
                )
            log.info("original_deleted", video_id=str(video.id))
        except Exception as exc:  # the proxy is safe; the original just stays (counts storage)
            log.warning("original_delete_failed", video_id=str(video.id), error=type(exc).__name__)

    return JobResult(finalize=finalize, after_commit=delete_original)


def relink_ball(
    ctx: JobContext,
    storage: ObjectStorage,
    video: Video,
    params: dict[str, Any],
    rallies: list[tuple[float, float]],
    settings: Settings,
) -> JobResult:
    """Recompute the ball path from the saved candidates (no tracker run, no original needed),
    e.g. after the linking improved."""
    from vball_ml.ball import best_path, to_json

    key = params.get("ball_key")
    if not key:
        raise InvalidMediaError("This video has no ball candidates to relink.")
    with tempfile.TemporaryDirectory(dir=settings.worker_scratch_dir, prefix="relink-") as tmp:
        cand = Path(tmp) / "c.npz"
        storage.download(str(key).replace("ball.json", "ball_candidates.npz"), str(cand))
        d = np.load(cand)
        fps = float(d["fps"])
        x, y = best_path(d["candidates"], fps, rallies)
        out = Path(tmp) / "ball.json"
        out.write_text(json.dumps(to_json({"fps": fps, "x": x, "y": y}), separators=(",", ":")))
        storage.upload(str(out), str(key), "application/json")
    log.info("ball_relinked", frames=len(x), seen=round(float((~np.isnan(x)).mean()), 3))
    return JobResult(finalize=lambda conn: None)
