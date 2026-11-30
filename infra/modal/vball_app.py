"""VBall's video processing on Modal: workers that only run while there is work.

    uvx modal deploy infra/modal/vball_app.py      (from the repo root, after `modal setup`)

* ``wake``       HTTPS endpoint the API calls right after queuing a job (bearer token
                 VBALL_WORKER_WAKE_TOKEN). Starts the right worker(s) and returns at once.
* ``sweep``      every 30 min: the same check, for anything missed (e.g. a deferred job whose
                 storage cap has reset, or a worker that died holding a job).
* ``cpu_worker`` ingest (playback copy), highlight exports, reference cuts; 4 cores.
* ``gpu_worker`` rally analysis (DINOv2 on a T4 GPU).

The website and API stay on Vercel. Configuration comes from the Modal secret ``vball`` (the
VBALL_* lines of infra/production.env plus VBALL_WORKER_WAKE_TOKEN; see docs/DEPLOY.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal

try:
    from fastapi import Request
except ImportError:  # deploying from an environment without FastAPI; the container has it
    Request = Any  # type: ignore[misc,assignment]

# Repo root, used only when building images on the laptop. Inside a container the file runs
# as /root/vball_app.py (no repo around it), so fall back instead of failing on import.
_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
SRC = {
    "packages/vball_core/src": "/app/core",
    "services/worker/src": "/app/worker",
    "ml/src": "/app/ml",
}
CPU_KINDS = {"ingest", "highlight", "reference"}

app = modal.App("vball")
secret = modal.Secret.from_name("vball")
cache = modal.Volume.from_name("vball-cache", create_if_missing=True)  # DINOv2 weights
# Training data for experiments / retraining: data/features/*.npz + ml/references/*.json
data = modal.Volume.from_name("vball-data", create_if_missing=True)
state = modal.Dict.from_name("vball-state", create_if_missing=True)  # e.g. last retrain time


def with_source(image: modal.Image) -> modal.Image:
    image = image.env({"PYTHONPATH": ":".join(SRC.values()), "VBALL_ENV": "production"})
    for local, remote in SRC.items():
        image = image.add_local_dir(ROOT / local, remote, ignore=["**/__pycache__"])
    return image


control_image = with_source(
    modal.Image.debian_slim(python_version="3.12").pip_install_from_requirements(
        str(ROOT / "deploy/api/requirements.txt")  # FastAPI + SQLAlchemy + psycopg, no ML
    )
)
worker_image = with_source(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install_from_requirements(str(ROOT / "infra/modal/requirements-worker.txt"))
    # PyPI's Linux torch/torchvision wheels are the CUDA builds (the repo pins CPU builds).
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .env(
        {
            "HF_HOME": "/cache/hf",
            "VBALL_WORKER_SCRATCH_DIR": "/scratch",
            # Ball path (WASB on the original) during analysis; the weights are in storage.
            "VBALL_BALL_TRACKING": "true",
            # Our players (RF-DETR + ByteTrack) in the same job; model cached on the volume.
            "VBALL_PLAYERS_TRACKING": "true",
            "VBALL_PLAYERS_WEIGHTS": "/cache/players/rf-detr-small.pth",
            "VBALL_REID_WEIGHTS": "/cache/reid/osnet_ain_x1_0_ms.pth",  # name grid
        }
    )
    .run_commands("mkdir -p /scratch")
)


def waiting_work() -> tuple[dict[str, int], set[str]]:
    """Runnable jobs per kind (incl. ones whose worker died) and kinds a live worker holds."""
    from sqlalchemy import create_engine, func, or_, select

    from vball_core.db.enums import JobState
    from vball_core.db.models import ProcessingJob as J
    from vball_core.settings import get_settings

    engine = create_engine(get_settings().database_dsn(), pool_size=1)
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                select(J.kind, func.count())
                .where(
                    or_(
                        (J.state == JobState.QUEUED)
                        & (J.run_after <= func.now())
                        & (J.attempt < J.max_attempts)
                        & J.cancel_requested.is_(False),
                        (J.state == JobState.RUNNING) & (J.lease_expires_at < func.now()),
                    )
                )
                .group_by(J.kind)
            ).all()
            busy = conn.execute(
                select(J.kind)
                .where(J.state == JobState.RUNNING, J.lease_expires_at >= func.now())
                .distinct()
            ).all()
    finally:
        engine.dispose()

    def name(k: Any) -> str:
        return str(getattr(k, "value", k))

    return {name(k): int(n) for k, n in rows}, {name(k) for (k,) in busy}


def start_workers() -> dict[str, Any]:
    """Spawn a worker for each kind of waiting job unless one is already busy with it (a live
    worker drains the queue before it exits)."""
    waiting, running = waiting_work()
    started = []
    if any(waiting.get(k) for k in CPU_KINDS) and not running & CPU_KINDS:
        cpu_worker.spawn()
        started.append("cpu")
    if waiting.get("analyze") and "analyze" not in running:
        gpu_worker.spawn()
        started.append("gpu")
    if needs_retrain():
        retrain.spawn()
        started.append("retrain")
    return {"waiting": waiting, "started": started}


def needs_retrain() -> bool:
    """A reference cut attached since the production model was promoted and since the last
    retraining attempt (promoted or not), so each new reference triggers one attempt."""
    from sqlalchemy import create_engine, text

    from vball_core.settings import get_settings

    engine = create_engine(get_settings().database_dsn(), pool_size=1)
    try:
        with engine.connect() as c:
            newest = c.execute(
                text(
                    "SELECT max(created_at) FROM rally_label_sets "
                    "WHERE rallies->0->>'source' LIKE 'reference:%'"
                )
            ).scalar()
            promoted = c.execute(
                text(
                    "SELECT max(promoted_at) FROM model_versions "
                    "WHERE task = 'rally' AND status = 'production'"
                )
            ).scalar()
    finally:
        engine.dispose()
    if newest is None:
        return False
    last = state.get("last_retrain_at")
    marks = [t.timestamp() for t in (promoted,) if t is not None] + ([last] if last else [])
    return newest.timestamp() > max(marks, default=0.0)


def _run_worker(kinds: list[str], worker_id: str) -> int:
    from vball_core.db.enums import JobKind
    from vball_core.logging import configure_logging
    from vball_core.settings import get_settings
    from vball_worker.runner import Worker

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    done = Worker(settings, kinds=[JobKind(k) for k in kinds], worker_id=worker_id).run_until_idle()
    cache.commit()  # keep downloaded model weights for the next run
    start_workers()  # e.g. ingest just queued an analysis for the GPU worker
    return done


@app.function(
    image=worker_image,
    secrets=[secret],
    volumes={"/cache": cache},
    cpu=4.0,
    memory=4096,
    timeout=3 * 3600,
    max_containers=1,
)
def cpu_worker() -> int:
    return _run_worker(sorted(CPU_KINDS), "modal-cpu")


@app.function(
    image=worker_image,
    secrets=[secret],
    volumes={"/cache": cache},
    gpu="T4",
    cpu=4.0,  # decoding the 1080p original for ball tracking
    memory=16384,
    timeout=3600,
    max_containers=1,
)
def gpu_worker() -> int:
    return _run_worker(["analyze"], "modal-gpu")


@app.function(image=control_image, secrets=[secret], timeout=60)
@modal.fastapi_endpoint(method="POST")
def wake(request: Request) -> dict[str, Any]:
    import hmac
    import os

    from fastapi import HTTPException

    expected = os.environ.get("VBALL_WORKER_WAKE_TOKEN", "")
    given = request.headers.get("authorization", "").removeprefix("Bearer ")
    if not expected or not hmac.compare_digest(given, expected):
        raise HTTPException(status_code=401, detail="unauthorized")
    return start_workers()


@app.function(image=control_image, secrets=[secret], schedule=modal.Period(minutes=30), timeout=60)
def sweep() -> dict[str, Any]:
    return start_workers()


@app.function(image=worker_image, volumes={"/data": data}, gpu="T4", timeout=2 * 3600)
def experiment(name: str, sets: list[str]) -> dict[str, Any]:
    """One held-out experiment (vball_ml.experiments) on a GPU, reading the training data from
    the vball-data volume. Upload data with:
    modal volume put vball-data data/features data/features --force
    modal volume put vball-data ml/references ml/references --force"""
    import os

    os.environ["VBALL_ML_ROOT"] = "/data"
    from vball_ml import experiments as ex

    return ex.run(name, ex.recipe_from(sets))


@app.local_entrypoint()
def experiments(specs: str) -> None:
    """Run experiments in parallel on Modal GPUs and append them to ml/experiments/log.jsonl.

    modal run infra/modal/vball_app.py::experiments --specs "name1:k=v k=v;name2:k=v"
    """
    import json

    jobs = []
    for spec in filter(None, (s.strip() for s in specs.split(";"))):
        name, _, sets = spec.partition(":")
        jobs.append((name, sets.split()))  # settings are space-separated (values hold commas)
    log = ROOT / "ml" / "experiments" / "log.jsonl"
    from vball_ml.experiments import summary

    for row in experiment.starmap(jobs, order_outputs=False):
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(summary(row), flush=True)


@app.function(
    image=worker_image,
    secrets=[secret],
    volumes={"/data": data},
    gpu="T4",
    timeout=2 * 3600,
    max_containers=1,
)
def retrain(publish: bool = True) -> dict[str, Any]:
    """Retrain on every labelled match (original matches on the volume + reference cuts
    attached on the site), publish only if not worse on the test match, then re-cut videos."""
    import os
    import time

    os.environ["VBALL_ML_ROOT"] = "/data"
    if publish:
        state["last_retrain_at"] = time.time()
    from vball_ml.retrain import default_version
    from vball_ml.retrain import retrain as run

    result = run(default_version(), publish=publish)
    if result["promoted"]:  # only when publish=True
        recut_all()
        start_workers()
    return result


def recut_all() -> None:
    """Queue rally analysis for every ready video with the new production model (saved model
    inputs are reused, so this takes seconds per video on the GPU)."""
    from sqlalchemy import create_engine, select

    from vball_core import jobs, pipelines
    from vball_core.db.enums import JobKind, VideoStatus
    from vball_core.db.models import Video
    from vball_core.settings import get_settings

    engine = create_engine(get_settings().database_dsn(), pool_size=1)
    try:
        with engine.begin() as c:
            for v in c.execute(
                select(Video.id, Video.owner_id, Video.play_area).where(
                    Video.status == VideoStatus.READY
                )
            ):
                jobs.enqueue(
                    c,
                    video_id=v.id,
                    owner_id=v.owner_id,
                    kind=JobKind.ANALYZE,
                    pipeline_version=pipelines.RALLY_HEURISTIC,
                    params={"sensitivity": 0, "play_area": v.play_area, "recut": time_tag()},
                )
    finally:
        engine.dispose()


def time_tag() -> str:
    import time

    return str(int(time.time()))
