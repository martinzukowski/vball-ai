"""Retrain the rally model on every labelled match and promote it only if it is not worse.

Training data:
* the original matches (features + Balltime references in ``ROOT/data/features`` and
  ``ROOT/ml/references``; on Modal the ``vball-data`` volume), the production recipe's list;
* every video on the site with an attached reference cut (``reference:*`` label set) and saved
  model inputs, except cloud copies of the original matches (``data/cloud_links.json``).

Gate: the candidate and the current production model are both scored on untouched test matches
(never trained on; Harry Xu). The candidate is published only if it has new data and its test
score is not lower (tolerance 0.005). Each match also gets a held-out score from a model trained
without it (leave-one-match-out), which the video page shows instead of in-sample agreement.

    python -m vball_ml.retrain --version V [--publish]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import Engine, create_engine, select, text
from sqlalchemy.orm import Session

from vball_core.db.enums import ModelStatus, ModelTask
from vball_core.db.models import ModelVersion
from vball_core.logging import get_logger
from vball_core.settings import Settings, get_settings
from vball_core.storage import ObjectStorage
from vball_ml import experiments as ex
from vball_ml.features import EXTRACTOR_VERSION
from vball_ml.rally_model import Bundle, labels_for, load_bundle, save_bundle
from vball_ml.train_production import BEST

log = get_logger("vball_ml.retrain")
TEST = ["harryxu"]
TOLERANCE = 0.005


@dataclass
class Match:
    key: str  # laptop match name or cloud video id
    x: np.ndarray  # raw features [n, 416]
    ref: list[tuple[float, float]]
    video_ids: list[str]  # app video ids that show this match (for the held-out card)


def cloud_links() -> dict[str, str]:
    """Cloud video id -> laptop match name, for site copies of the original matches."""
    path = ex.ROOT / "data" / "cloud_links.json"
    return json.loads(path.read_text()) if path.exists() else {}


def laptop_matches(links: dict[str, str]) -> list[Match]:
    names = [m for m in BEST.matches.split(",") if m]
    by_name: dict[str, list[str]] = {}
    for vid, name in links.items():
        by_name.setdefault(name, []).append(vid)
    return [Match(m, ex.load(m, BEST.input), ex.refs(m), by_name.get(m, [])) for m in names]


def site_matches(engine: Engine, storage: ObjectStorage, links: dict[str, str]) -> list[Match]:
    """Videos with an attached reference cut and saved model inputs from the same extractor."""
    sql = text(
        """
        SELECT DISTINCT ON (l.video_id) l.video_id, l.rallies,
               (SELECT a.params->>'learned_features_key' FROM analysis_runs a
                 WHERE a.video_id = l.video_id
                   AND a.params->>'learned_features_key' IS NOT NULL
                   AND coalesce(a.params->>'extractor', :ext) = :ext
                 ORDER BY a.created_at DESC LIMIT 1) AS features_key
        FROM rally_label_sets l JOIN videos v ON v.id = l.video_id
        WHERE v.status <> 'deleted' AND l.rallies->0->>'source' LIKE 'reference:%'
        ORDER BY l.video_id, l.created_at DESC
        """
    )
    with engine.connect() as c:
        rows = c.execute(sql, {"ext": EXTRACTOR_VERSION}).all()
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for vid, rallies, key in rows:
            if str(vid) in links or not key:
                continue
            path = Path(tmp) / f"{vid}.npz"
            storage.download(key, str(path))
            ref = [(float(r["start_t"]), float(r["end_t"])) for r in rallies]
            out.append(Match(str(vid), np.load(path)["x"], ref, [str(vid)]))
    return out


def production(engine: Engine) -> ModelVersion | None:
    with Session(engine, expire_on_commit=False) as s:
        mv = s.scalars(
            select(ModelVersion).where(
                ModelVersion.task == ModelTask.RALLY, ModelVersion.status == ModelStatus.PRODUCTION
            )
        ).first()
        if mv is not None:
            s.expunge(mv)
        return mv


def test_score(model: Bundle | None, inputs: dict[str, np.ndarray]) -> float:
    """Mean F1 on the test matches. A saved model (with a recipe in its meta) prepares raw
    inputs itself; a freshly fitted one (empty meta) takes prepared inputs."""
    if model is None:
        return 0.0
    return float(np.mean([ex.evaluate(BEST, model, inputs[m], ex.refs(m))["f1_50"] for m in TEST]))


def retrain(version: str, publish: bool, settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    engine = create_engine(settings.database_dsn())
    storage = ObjectStorage(settings)
    links = cloud_links()
    matches = laptop_matches(links) + site_matches(engine, storage, links)
    prod = production(engine)
    trained_before = set(((prod.metrics or {}) if prod else {}).get("trained_on", []))
    new = [m for m in matches if not (set(m.video_ids) & trained_before) and m.video_ids]
    data = {m.key: (ex.prepare(m.x, BEST, m.key), m.ref) for m in matches}
    raw_test = {t: ex.load(t, BEST.input) for t in TEST}
    prepared_test = {t: ex.prepare(x, BEST, t) for t, x in raw_test.items()}
    log.info("retrain_data", matches=len(matches), new=[m.key for m in new])

    # Held-out score per match: a model trained on all the other matches.
    held: dict[str, float] = {}
    for m in matches:
        others = [k for k in data if k != m.key]
        xs = np.concatenate([data[k][0] for k in others])
        ys = np.concatenate([labels_for(len(data[k][0]), data[k][1]) for k in others])
        held[m.key] = ex.evaluate(BEST, ex.fit(BEST, xs, ys), *data[m.key])["f1_50"]
    xs = np.concatenate([d[0] for d in data.values()])
    ys = np.concatenate([labels_for(len(d[0]), d[1]) for d in data.values()])
    candidate = ex.fit(BEST, xs, ys)

    with tempfile.TemporaryDirectory() as tmp:
        current = None
        if prod is not None:
            art = Path(tmp) / "prod.pt"
            storage.download(prod.artifact_uri, str(art))
            current = load_bundle(str(art))
        cand_test = test_score(candidate, prepared_test)
        prod_test = test_score(current, raw_test)
        promote = bool(new) and cand_test >= prod_test - TOLERANCE
        result: dict[str, Any] = {
            "version": version,
            "matches": len(matches),
            "new": [m.key for m in new],
            "held_out": held,
            "test": {"candidate": round(cand_test, 3), "production": round(prod_test, 3)},
            "promoted": False,
            "reason": "no new labelled matches"
            if not new
            else ("better or equal on the test match" if promote else "worse on the test match"),
        }
        log.info("retrain_result", **{k: v for k, v in result.items() if k != "held_out"})
        if not (promote and publish):
            return result
        trained_on = sorted({v for m in matches for v in m.video_ids} | trained_before)
        by_video = {
            v: {"f1": held[m.key], "held_out": "match"} for m in matches for v in m.video_ids
        }
        meta: dict[str, Any] = {
            "version": version,
            "extractor": EXTRACTOR_VERSION,
            "motion": BEST.motion,
            "input_norm": "per_video" if BEST.video_norm else "global",
            "decode": {"threshold": 0.5, "min_gap_s": BEST.min_gap_s, "min_len_s": 2.0},
            "trained_at": datetime.now(UTC).isoformat(),
            "trained_on": trained_on,
            "matches": len(matches),
            "test": result["test"],
            "held_out_by_video": by_video,
        }
        meta["metrics"] = {
            "trained_on": trained_on,
            "held_out_by_video": by_video,
            "test": result["test"],
            "held_out_mean": round(float(np.mean(list(held.values()))), 3),
        }
        path = Path(tmp) / "model.pt"
        save_bundle(str(path), Bundle(candidate.nets, candidate.norm, meta))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        from vball_ml.train_rally import register

        register(str(path), version, digest, meta)
        result["promoted"] = True
        return result


def default_version() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d") + "." + uuid.uuid4().hex[:4]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None)
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    print(json.dumps(retrain(a.version or default_version(), a.publish), indent=1))


if __name__ == "__main__":
    main()
