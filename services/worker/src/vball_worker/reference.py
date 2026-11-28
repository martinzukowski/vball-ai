"""Reference job: line up an attached reference cut (e.g. Balltime's condensed export) with the
video's playback copy and store its rallies as reference labels.

They show on the video page as "Agreement with Balltime" and become training data for the
rally model. The uploaded cut is deleted afterwards (only the rally times are kept).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, insert
from sqlalchemy.orm import Session

from vball_core.db.enums import VideoStatus
from vball_core.db.models import RallyLabelSet, Video
from vball_core.logging import get_logger
from vball_core.settings import Settings
from vball_core.storage import ObjectStorage
from vball_worker.context import JobContext, JobResult
from vball_worker.media import InvalidMediaError

log = get_logger("vball_worker.reference")
MIN_MATCH = 0.85  # median fingerprint match below this: the cut isn't from this video


def run_reference(ctx: JobContext, settings: Settings, storage: ObjectStorage) -> JobResult:
    from vball_ml.reference import align_cut  # numpy/ffmpeg only

    with Session(ctx.engine, expire_on_commit=False) as session:
        video = session.get(Video, ctx.job.video_id)
        if video is not None:
            session.expunge(video)
    if video is None or video.status != VideoStatus.READY or not video.proxy_key:
        raise InvalidMediaError("The video isn't ready.")
    key = str(ctx.job.params["key"])
    source = str(ctx.job.params.get("source", "balltime"))
    with tempfile.TemporaryDirectory(dir=settings.worker_scratch_dir, prefix="reference-") as tmp:
        proxy, cut = Path(tmp) / "proxy.mp4", Path(tmp) / "cut.mp4"
        with ctx.stage("download"):
            storage.download(video.proxy_key, str(proxy))
            storage.download(key, str(cut))
        ctx.progress(0.3)
        with ctx.stage("align"):
            found = align_cut(proxy, cut)
    ctx.progress(0.9)
    matches = sorted(r["match"] for r in found)
    if not found or matches[len(matches) // 2] < MIN_MATCH:
        raise InvalidMediaError(
            "That cut doesn't line up with this video. Attach the Balltime export of this match."
        )
    log.info("reference_aligned", rallies=len(found), weakest=matches[0])
    rallies: list[dict[str, Any]] = [
        {
            "start_t": float(r["start"]),
            "end_t": float(r["end"]),
            "source": f"reference:{source}",
            "edited": False,
            "predicted_start_t": None,
            "predicted_end_t": None,
        }
        for r in found
    ]

    def finalize(conn: Connection) -> None:
        conn.execute(
            insert(RallyLabelSet).values(
                video_id=video.id,
                user_id=video.owner_id,
                duration_s=video.duration_s,
                rallies=rallies,
                n_rallies=len(rallies),
            )
        )

    def cleanup() -> None:
        try:
            storage.delete(key)
        except Exception as exc:  # leftovers are small and harmless
            log.warning("reference_cut_delete_failed", error=type(exc).__name__)

    return JobResult(finalize=finalize, after_commit=cleanup)
