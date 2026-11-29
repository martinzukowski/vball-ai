"""Ingest end to end: Postgres + S3 (SeaweedFS) + ffmpeg, driven by the real worker loop."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest
from mediakit import make_clip
from pydantic import SecretStr
from sqlalchemy import Engine, text

from vball_core import jobs, pipelines
from vball_core.db.enums import JobKind
from vball_core.settings import Environment, Settings
from vball_core.storage import ObjectStorage
from vball_worker.media import probe
from vball_worker.runner import Worker

pytestmark = [pytest.mark.db, pytest.mark.ffmpeg]


@pytest.fixture
def settings(migrated_url: str, s3_env: dict[str, str], tmp_path: Path) -> Settings:
    return Settings(
        env=Environment.TEST,
        database_url=SecretStr(migrated_url),
        log_json=False,
        s3_endpoint_url=s3_env["endpoint"],
        s3_access_key_id=SecretStr(s3_env["key"]),
        s3_secret_access_key=SecretStr(s3_env["secret"]),
        s3_bucket=s3_env["bucket"],
        worker_scratch_dir=str(tmp_path),
    )


@pytest.fixture
def storage(settings: Settings) -> ObjectStorage:
    s = ObjectStorage(settings)
    s.ensure_bucket()
    return s


@pytest.fixture
def worker(settings: Settings, engine: Engine, storage: ObjectStorage) -> Worker:
    return Worker(settings, engine=engine, storage=storage, worker_id="test-worker")


def uploaded_video(
    engine: Engine, storage: ObjectStorage, file: Path | None, suffix: str = ".mov"
) -> dict[str, Any]:
    """Rows + object as they are right after POST /videos/{id}/upload/complete."""
    owner, video_id = uuid.uuid4(), uuid.uuid4()
    key = f"originals/{owner}/{video_id}{suffix}"
    size = file.stat().st_size if file else 1234
    if file:
        storage.upload(str(file), key, "video/quicktime")
    with engine.begin() as c:
        c.execute(text("INSERT INTO profiles (id) VALUES (:id)"), {"id": owner})
        c.execute(
            text(
                "INSERT INTO videos (id, owner_id, filename, size_bytes, content_type, "
                "original_key, status) VALUES (:id, :o, 'match.mov', :s, 'video/quicktime', :k, "
                "'uploaded')"
            ),
            {"id": video_id, "o": owner, "s": size, "k": key},
        )
        jobs.enqueue(
            c,
            video_id=video_id,
            owner_id=owner,
            kind=JobKind.INGEST,
            pipeline_version=pipelines.INGEST,
        )
    return {"id": video_id, "owner": owner, "key": key}


def video_row(engine: Engine, video_id: uuid.UUID) -> dict[str, Any]:
    with engine.connect() as c:
        return dict(
            c.execute(text("SELECT * FROM videos WHERE id = :id"), {"id": video_id})
            .mappings()
            .one()
        )


def job_row(engine: Engine, video_id: uuid.UUID) -> dict[str, Any]:
    with engine.connect() as c:
        return dict(
            c.execute(
                text("SELECT * FROM processing_jobs WHERE video_id = :id AND kind = 'ingest'"),
                {"id": video_id},
            )
            .mappings()
            .one()
        )


def test_ingest_makes_proxy_and_deletes_original(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    clip = make_clip(tmp_path / "match.mov", seconds=4, size="1920x1080")
    v = uploaded_video(engine, storage, clip)

    assert worker.run_until_idle() >= 1

    row = video_row(engine, v["id"])
    assert row["status"] == "ready"
    assert (row["width"], row["height"]) == (1920, 1080)
    assert 3.9 < row["duration_s"] < 4.2
    assert row["fps_num"] / row["fps_den"] == 30
    assert row["video_codec"] == "h264"
    assert row["sha256"]
    assert len(row["sha256"]) == 64
    assert row["proxy_size_bytes"] > 0
    assert row["original_deleted_at"] is not None
    assert storage.object_size(v["key"]) is None  # original gone (free-tier budget)

    proxy = tmp_path / "proxy.mp4"
    storage.download(row["proxy_key"], str(proxy))
    p = probe(proxy)
    assert (p.width, p.height) == (1280, 720)
    assert storage.object_size(row["poster_key"])

    job = job_row(engine, v["id"])
    assert job["state"] == "succeeded"
    assert job["progress"] == 1.0
    with engine.connect() as c:
        stages = {
            r[0]
            for r in c.execute(
                text("SELECT stage FROM job_stage_metrics WHERE job_id = :id"), {"id": job["id"]}
            )
        }
    assert {"download", "probe", "transcode", "poster", "upload"} <= stages


def test_keep_originals_setting(
    settings: Settings, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    keep = settings.model_copy(update={"keep_originals": True})
    w = Worker(keep, engine=engine, storage=storage, worker_id="keeper")
    v = uploaded_video(engine, storage, make_clip(tmp_path / "a.mov", seconds=2))
    w.run_until_idle()
    assert video_row(engine, v["id"])["original_deleted_at"] is None
    assert storage.object_size(v["key"])


def test_not_a_video_fails_without_retry(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    junk = tmp_path / "junk.mov"
    junk.write_bytes(b"definitely not a video " * 500)
    v = uploaded_video(engine, storage, junk)
    worker.run_until_idle()
    job = job_row(engine, v["id"])
    assert job["state"] == "failed"
    assert job["error_code"] == "input_invalid"
    assert job["attempt"] == 1
    row = video_row(engine, v["id"])
    assert row["status"] == "failed"
    assert "couldn't be read as a video" in row["error_message"]
    assert storage.object_size(v["key"])  # original kept so the user can see what happened


def test_missing_original_is_retried_then_gives_up(
    worker: Worker, engine: Engine, storage: ObjectStorage
) -> None:
    v = uploaded_video(engine, storage, None)  # row exists, object doesn't
    worker.run_until_idle()
    job = job_row(engine, v["id"])
    assert job["state"] == "queued"  # transient storage error -> retry with backoff
    assert job["error_code"] == "transient"
    assert video_row(engine, v["id"])["status"] == "ingesting"

    for _ in range(5):  # skip the backoff and let attempts run out
        with engine.begin() as c:
            c.execute(
                text("UPDATE processing_jobs SET run_after = now() WHERE video_id = :id"),
                {"id": v["id"]},
            )
        worker.run_until_idle()
    job = job_row(engine, v["id"])
    assert job["state"] == "failed"
    assert job["attempt"] == job["max_attempts"]
    assert video_row(engine, v["id"])["status"] == "failed"


def test_cancelled_job_is_not_run(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    v = uploaded_video(engine, storage, make_clip(tmp_path / "c.mov", seconds=2))
    with engine.begin() as c:
        c.execute(
            text("UPDATE processing_jobs SET cancel_requested = true WHERE video_id = :id"),
            {"id": v["id"]},
        )
    worker.run_until_idle()
    assert job_row(engine, v["id"])["state"] == "cancelled"
    assert video_row(engine, v["id"])["status"] == "uploaded"


def test_lost_lease_during_processing_writes_nothing(
    settings: Settings, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    """Heartbeat finds the job cancelled mid-transcode: the worker abandons it."""
    v = uploaded_video(engine, storage, make_clip(tmp_path / "d.mov", seconds=6))
    w = Worker(settings, engine=engine, storage=storage, worker_id="w", heartbeat_interval_s=0.2)

    from vball_worker import runner

    original = runner.HANDLERS[JobKind.INGEST]

    def cancel_then_run(ctx: Any, s: Settings, st: ObjectStorage) -> Any:
        with engine.begin() as c:
            c.execute(
                text("UPDATE processing_jobs SET cancel_requested = true WHERE id = :id"),
                {"id": ctx.job.id},
            )
        return original(ctx, s, st)

    runner.HANDLERS[JobKind.INGEST] = cancel_then_run
    try:
        w.run_until_idle()
    finally:
        runner.HANDLERS[JobKind.INGEST] = original
    row = video_row(engine, v["id"])
    assert row["status"] == "ingesting"  # not marked ready
    assert row["proxy_key"] is None
    assert job_row(engine, v["id"])["state"] == "running"  # left for sweep to finalise


def test_analysis_runs_after_ingest(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    v = uploaded_video(engine, storage, make_clip(tmp_path / "m.mov", seconds=6))
    assert worker.run_until_idle() == 2  # ingest, then analyze
    with engine.connect() as c:
        run = (
            c.execute(
                text("SELECT * FROM analysis_runs WHERE video_id = :id AND is_active"),
                {"id": v["id"]},
            )
            .mappings()
            .one()
        )
        segs = c.execute(
            text("SELECT count(*) FROM camera_segments WHERE analysis_run_id = :r"),
            {"r": run["id"]},
        ).scalar_one()
    assert run["status"] == "succeeded"
    assert run["pipeline_version"] == "rally-heuristic-1"
    assert run["params"]["detector"] == "heuristic-v1"
    assert segs >= 1
    assert storage.object_size(run["params"]["features_key"])


def _register_model(
    engine: Engine, storage: ObjectStorage, tmp_path: Path, corrupt: bool = False
) -> str:
    import hashlib

    import numpy as np

    from vball_ml.rally_model import Bundle, labels_for, save_bundle, train

    x = np.random.default_rng(0).normal(size=(400, 416)).astype(np.float32)
    y = labels_for(400, [(10.0, 30.0), (50.0, 70.0)])
    x[y == 1, 0] += 3.0  # learnable signal
    net, norm = train(x, y, np.ones(400, bool), epochs=40, crop=200)
    path = tmp_path / "model.pt"
    save_bundle(str(path), Bundle([net], norm, {"version": "test-1"}))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    key = f"models/rally/test-{uuid.uuid4()}/model.pt"
    storage.upload(str(path), key, "application/octet-stream")
    with engine.begin() as c:
        c.execute(text("UPDATE model_versions SET status='retired' WHERE status='production'"))
        c.execute(
            text(
                "INSERT INTO model_versions (task, name, version, artifact_uri, sha256, framework, "
                "status, promoted_at) VALUES ('rally','t',:v,:k,:s,'pytorch','production',now())"
            ),
            {"v": f"test-{uuid.uuid4().hex[:6]}", "k": key, "s": "0" * 64 if corrupt else digest},
        )
    return digest


@pytest.fixture
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    import vball_ml.features as feats

    # The analysis embeds frames (video_embeddings) and adds audio bands (audio_bands); fake both
    # so tests don't run DINOv2.
    def fake_video(
        video: Any, play_area: Any, start_step: int = 0, n_steps: int | None = None, **_: Any
    ) -> Any:
        total = int(probe(Path(video)).duration_s / 0.2)
        n = total - start_step if n_steps is None else n_steps
        x = np.zeros((n, 384), np.float32)
        steps = np.arange(start_step, start_step + n)
        x[steps < total // 2, 0] = 3.0  # first half looks like "rally" to the test model
        return x

    def fake_audio(video: Any, n_steps: int) -> Any:
        return np.zeros((n_steps, 32), np.float32)

    monkeypatch.setattr(feats, "video_embeddings", fake_video)
    monkeypatch.setattr(feats, "audio_bands", fake_audio)


def _active_run(engine: Engine, video_id: uuid.UUID) -> dict[str, Any]:
    with engine.connect() as c:
        return dict(
            c.execute(
                text("SELECT * FROM analysis_runs WHERE video_id=:v AND is_active"), {"v": video_id}
            )
            .mappings()
            .one()
        )


def test_learned_model_used_when_registered(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path, fake_embeddings: None
) -> None:
    _register_model(engine, storage, tmp_path)
    try:
        v = uploaded_video(engine, storage, make_clip(tmp_path / "l.mov", seconds=8))
        worker.run_until_idle()
        run = _active_run(engine, v["id"])
        assert run["pipeline_version"] == "rally-learned-1"
        assert run["params"]["detector"].startswith("learned:")
        assert run["model_version_ids"]
        with engine.connect() as c:
            rows = c.execute(
                text("SELECT detector, confidence FROM rallies WHERE analysis_run_id=:r"),
                {"r": run["id"]},
            ).all()
        assert rows
        assert all(r.detector.startswith("learned:") and 0 <= r.confidence <= 1 for r in rows)
    finally:
        with engine.begin() as c:
            c.execute(text("UPDATE model_versions SET status='retired' WHERE status='production'"))


def test_corrupt_model_falls_back_to_heuristic(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path, fake_embeddings: None
) -> None:
    _register_model(engine, storage, tmp_path, corrupt=True)
    try:
        v = uploaded_video(engine, storage, make_clip(tmp_path / "c2.mov", seconds=6))
        worker.run_until_idle()
        run = _active_run(engine, v["id"])
        assert run["pipeline_version"] == "rally-heuristic-1"
        assert run["params"]["fallback_reason"].startswith("learned model failed")
    finally:
        with engine.begin() as c:
            c.execute(text("UPDATE model_versions SET status='retired' WHERE status='production'"))


def _queue_export(engine: Engine, video_id: uuid.UUID, clips: list[list[float]]) -> uuid.UUID:
    import json

    with engine.begin() as c:
        owner = c.execute(
            text("SELECT owner_id FROM videos WHERE id=:v"), {"v": video_id}
        ).scalar_one()
        ex = c.execute(
            text(
                "INSERT INTO highlight_exports (video_id, owner_id, clips, options) "
                'VALUES (:v, :o, CAST(:c AS jsonb), \'{"name": "t"}\') RETURNING id'
            ),
            {"v": video_id, "o": owner, "c": json.dumps(clips)},
        ).scalar_one()
        job = jobs.enqueue(
            c,
            video_id=video_id,
            owner_id=owner,
            kind=JobKind.HIGHLIGHT,
            pipeline_version="highlight-1",
            params={"export_id": str(ex)},
        )
        c.execute(text("UPDATE highlight_exports SET job_id=:j WHERE id=:e"), {"j": job, "e": ex})
    return ex


def test_highlight_export_cuts_and_joins(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    v = uploaded_video(engine, storage, make_clip(tmp_path / "h.mov", seconds=8))
    worker.run_until_idle()  # ingest + analyze
    ex = _queue_export(engine, v["id"], [[1.0, 3.0], [4.0, 5.5]])
    worker.run_until_idle()
    with engine.connect() as c:
        row = (
            c.execute(text("SELECT * FROM highlight_exports WHERE id=:e"), {"e": ex})
            .mappings()
            .one()
        )
    assert row["status"] == "ready"
    out = tmp_path / "out.mp4"
    storage.download(row["output_key"], str(out))
    info = probe(out)
    assert abs(info.duration_s - 3.5) < 0.15  # sum of clips, within a couple of frames
    assert info.audio_codec == "aac"
    assert row["size_bytes"] == out.stat().st_size


def test_highlight_failure_marks_export_failed(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    v = uploaded_video(engine, storage, make_clip(tmp_path / "f.mov", seconds=4))
    worker.run_until_idle()
    with engine.begin() as c:  # proxy disappears -> storage error -> retries -> fails
        key = c.execute(
            text("SELECT proxy_key FROM videos WHERE id=:v"), {"v": v["id"]}
        ).scalar_one()
    storage.delete(key)
    ex = _queue_export(engine, v["id"], [[0.5, 1.5]])
    for _ in range(4):
        with engine.begin() as c:
            c.execute(text("UPDATE processing_jobs SET run_after=now() WHERE kind='highlight'"))
        worker.run_until_idle()
    with engine.connect() as c:
        status = c.execute(
            text("SELECT status FROM highlight_exports WHERE id=:e"), {"e": ex}
        ).scalar_one()
    assert status == "failed"


def _fractal_clip(path: Path, seconds: int, region: str = "") -> Path:
    """Continuously changing frames (a zooming fractal), so fingerprint matching is exact."""
    import subprocess

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi",
            "-i", f"mandelbrot=size=320x180:rate=30{region}",
            "-t", str(seconds), "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


def _cut(src: Path, out: Path, spans: list[tuple[int, int]]) -> Path:
    import subprocess

    parts = "".join(
        f"[0:v]trim={a}:{b},setpts=PTS-STARTPTS[p{i}];" for i, (a, b) in enumerate(spans)
    )
    joined = "".join(f"[p{i}]" for i in range(len(spans)))
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(src),
            "-filter_complex", f"{parts}{joined}concat=n={len(spans)}:v=1[v]",
            "-map", "[v]", "-pix_fmt", "yuv420p", str(out),
        ],
        check=True,
    )  # fmt: skip
    return out


def _attach(engine: Engine, storage: ObjectStorage, video: dict[str, Any], cut: Path) -> None:
    key = f"references/{video['owner']}/{video['id']}/{uuid.uuid4()}.mp4"
    storage.upload(str(cut), key, "video/mp4")
    with engine.begin() as c:
        jobs.enqueue(
            c,
            video_id=video["id"],
            owner_id=video["owner"],
            kind=JobKind.REFERENCE,
            pipeline_version=pipelines.REFERENCE,
            params={"key": key, "source": "balltime"},
        )
    video["ref_key"] = key


def test_reference_cut_becomes_labels(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    src = _fractal_clip(tmp_path / "match.mp4", 40)
    v = uploaded_video(engine, storage, src, suffix=".mp4")
    worker.run_until_idle()  # ingest (+ analysis) makes the playback copy
    _attach(engine, storage, v, _cut(src, tmp_path / "cut.mp4", [(5, 12), (20, 28)]))
    worker.run_until_idle()
    with engine.connect() as c:
        job = c.execute(
            text("SELECT state FROM processing_jobs WHERE video_id=:v AND kind='reference'"),
            {"v": v["id"]},
        ).scalar_one()
        rallies = c.execute(
            text("SELECT rallies FROM rally_label_sets WHERE video_id=:v"), {"v": v["id"]}
        ).scalar_one()
    assert job == "succeeded"
    flat = [t for r in rallies for t in (r["start_t"], r["end_t"])]
    # Balltime padding is trimmed (start -0.4 s, end +2.8 s): 5-12 -> 4.6-9.2, 20-28 -> 19.6-25.2
    assert flat == pytest.approx([4.6, 9.2, 19.6, 25.2], abs=0.3)
    assert all(r["source"] == "reference:balltime" for r in rallies)
    assert storage.object_size(v["ref_key"]) is None  # the cut is deleted afterwards


def test_reference_cut_of_another_video_is_rejected(
    worker: Worker, engine: Engine, storage: ObjectStorage, tmp_path: Path
) -> None:
    v = uploaded_video(engine, storage, _fractal_clip(tmp_path / "a.mp4", 30), suffix=".mp4")
    worker.run_until_idle()
    other = _fractal_clip(tmp_path / "b.mp4", 30, region=":start_x=0.28:start_y=0.53")
    _attach(engine, storage, v, _cut(other, tmp_path / "cut.mp4", [(3, 10), (15, 22)]))
    worker.run_until_idle()
    with engine.connect() as c:
        state, msg = c.execute(
            text(
                "SELECT state, error_message FROM processing_jobs "
                "WHERE video_id=:v AND kind='reference'"
            ),
            {"v": v["id"]},
        ).one()
        labels = c.execute(
            text("SELECT count(*) FROM rally_label_sets WHERE video_id=:v"), {"v": v["id"]}
        ).scalar_one()
    assert state == "failed"
    assert "doesn't line up" in msg
    assert labels == 0


def test_ball_path_added_after_rallies(
    settings: Settings,
    engine: Engine,
    storage: ObjectStorage,
    tmp_path: Path,
    fake_embeddings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ball tracking on: ingest keeps the original, rallies are saved first, then a
    ball-only job attaches the path and deletes the original."""
    import vball_worker.analyze as analyze

    calls: list[str] = []

    def fake_track(
        ctx: Any,
        s: Any,
        st: ObjectStorage,
        original_key: str,
        work: Any,
        duration: float,
        out_key: str,
        rallies: Any = None,
    ) -> str:
        assert st.object_size(original_key) is not None  # original still there
        assert rallies  # linking uses the rallies found first
        calls.append(original_key)
        return out_key

    monkeypatch.setattr(analyze, "track_ball", fake_track)
    settings.ball_tracking = True
    w = Worker(settings, engine=engine, storage=storage, worker_id="ball-test")
    _register_model(engine, storage, tmp_path)
    try:
        v = uploaded_video(engine, storage, make_clip(tmp_path / "b.mov", seconds=8))
        w.run_until_idle()
        run = _active_run(engine, v["id"])
        with engine.connect() as c:
            kinds = c.execute(
                text(
                    "SELECT params FROM processing_jobs WHERE video_id=:v AND kind='analyze' "
                    "ORDER BY created_at"
                ),
                {"v": v["id"]},
            ).all()
            deleted = c.execute(
                text("SELECT original_deleted_at IS NOT NULL FROM videos WHERE id=:v"),
                {"v": v["id"]},
            ).scalar_one()
        assert [bool(p.get("ball_only")) for (p,) in kinds] == [False, True]
        assert len(calls) == 1
        assert run["params"]["ball_key"].endswith(f"/{run['id']}/ball.json")
        assert deleted
        assert storage.object_size(v["key"]) is None
    finally:
        with engine.begin() as c:
            c.execute(text("UPDATE model_versions SET status='retired' WHERE status='production'"))
