"""Train and judge the touch model on matches with a Balltime action list (reference only).

    python -m vball_ml.touch_train MANIFEST.json [--out model.json]

MANIFEST: a list of matches, each {"name", "ball": ball.json, "players": players.json or null,
"rallies": [[start, end], ...] or a path, "actions": *.balltime_actions.txt, "alignment":
*.balltime.json}. Reports leave-one-match-out results (train on the others, test on the one
left out: F1 of touches within 1 s of a Balltime action) for the model and the rule baseline,
then trains on all matches and writes the model if --out is given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from vball_ml.touches import (
    TouchModel,
    balltime_actions,
    candidate_features,
    decode,
    fit,
    fix_serves,
    match,
    rescue_reversals,
    rule_scores,
    segment_arcs,
    select,
)


def _json(p: Any) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8")) if isinstance(p, str) else p


def load_match(spec: dict[str, Any]) -> dict[str, Any]:
    ball = _json(spec["ball"])
    fps = float(ball["fps"])
    x = np.array([np.nan if v is None else v / 1000 for v in ball["x"]], np.float64)
    y = np.array([np.nan if v is None else v / 1000 for v in ball["y"]], np.float64)
    rallies = [(float(a), float(b)) for a, b in _json(spec["rallies"])]
    players = _json(spec["players"]) if spec.get("players") else None
    frames = (
        {int(k): np.array(v, np.float64) for k, v in players["frames"].items()} if players else None
    )
    arcs = segment_arcs(x, y, fps, rallies)
    feats, times, _ = candidate_features(
        x, y, fps, rallies, arcs, frames, float(players["fps"]) if players else 5.0
    )
    acts = balltime_actions(
        Path(spec["actions"]).read_text(encoding="utf-8"), _json(spec["alignment"])
    )
    truth = np.array([t for t, _ in acts], np.float64)
    _, uf = match(truth, times)
    labels = np.zeros(len(times), np.float32)
    labels[list(uf)] = 1
    return {
        "name": spec["name"],
        "feats": feats,
        "times": times,
        "truth": truth,
        "labels": labels,
        "kinds": [k for _, k in acts],
        "path": (x, y, fps, rallies, arcs),
    }


def score(
    m: dict[str, Any],
    scores: np.ndarray,
    threshold: float,
    serves: bool = True,
    reversals: bool = False,
) -> dict[str, Any]:
    if serves and reversals:
        found, _ = select(m["feats"], m["times"], scores, threshold, m["path"])
        return _report(m, found)
    keep = decode(m["times"], scores, threshold)
    found = [float(t) for t in m["times"][keep]]
    if reversals:
        found = rescue_reversals(m["feats"], m["times"], found)
    if serves:
        x, y, fps, rallies, arcs = m["path"]
        found = fix_serves(x, y, fps, rallies, arcs, found)
    return _report(m, found)


def _report(m: dict[str, Any], found: list[float]) -> dict[str, Any]:
    ut, uf = match(m["truth"], np.array(found))
    rec = len(ut) / max(len(m["truth"]), 1)
    prec = len(uf) / max(len(found), 1)
    return {
        "found": round(rec, 3),
        "precision": round(prec, 3),
        "f1": round(2 * rec * prec / max(rec + prec, 1e-9), 3),
        "touches": len(found),
        "reference": len(m["truth"]),
        "serves_found": f"{sum(1 for i in ut if m['kinds'][i] == 'Serve')}/"
        f"{sum(1 for k in m['kinds'] if k == 'Serve')}",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out")
    args = ap.parse_args()
    matches = [load_match(s) for s in _json(args.manifest)]
    for m in matches:
        cover = len(match(m["truth"], m["times"])[0]) / max(len(m["truth"]), 1)
        print(f"{m['name']}: {len(m['times'])} candidates cover {cover:.0%} of Balltime's actions")
    for held in matches:
        rest = [m for m in matches if m is not held]
        model = fit(
            np.concatenate([m["feats"] for m in rest]),
            np.concatenate([m["labels"] for m in rest]),
            [m["name"] for m in rest],
        )
        p = model.scores(held["feats"])
        before = score(held, p, model.threshold, serves=False)
        after = score(held, p, model.threshold)
        rev = score(held, p, model.threshold, reversals=True)
        rules = score(held, rule_scores(held["feats"]), 0.5)
        print(f"held out {held['name']}:")
        print(f"  model          {before}")
        print(f"  model + serves {after}")
        print(f"  full (site)    {rev}")
        print(f"  rules + serves {rules}")
    if args.out:
        model = fit(
            np.concatenate([m["feats"] for m in matches]),
            np.concatenate([m["labels"] for m in matches]),
            [m["name"] for m in matches],
        )
        Path(args.out).write_text(model.to_json(), encoding="utf-8")
        print("wrote", args.out, "threshold", round(model.threshold, 2))


if __name__ == "__main__":
    main()


__all__ = ["TouchModel", "load_match", "main", "score"]
