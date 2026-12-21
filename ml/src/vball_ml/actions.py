"""Action types of touches (M19): serve, reception, set, attack, dig, free ball sent/received.

Each touch is described by the ball's flight into it and out of it (`touch_features`: speed,
going up or down, how high the next flight rises, time to the neighbouring touches, place in
the rally). A multinomial logistic regression gives per-touch type probabilities, and a rally
grammar learned from Balltime's action lists (which type follows which) picks the most likely
sequence per rally (Viterbi). Labels: Balltime's action lists (reference only), matched to our
touches within 1 s.

    python -m vball_ml.actions MANIFEST.json [--out model.json]

uses the same manifest as vball_ml.touch_train and reports leave-one-match-out accuracy of the
model and of a baseline that only uses volleyball order (serve, reception, then set, attack, dig
repeating).
"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from vball_core.action_types import (  # noqa: F401 - re-exported for callers
    F32,
    F64,
    FEATURES,
    TYPES,
    ActionModel,
    add_types,
    ball_arrays,
    default_model,
    touch_features,
)
from vball_ml.touches import detect, match


def balltime_types(text: str, alignment: list[dict[str, Any]]) -> list[tuple[float, str]]:
    """(time in the original video, action type) from a *.balltime_actions.txt file: like
    vball_ml.touches.balltime_actions but with the full type name (e.g. "Free Ball Sent")."""
    ref = {int(r["rally"]): r for r in alignment}
    out: list[tuple[float, str]] = []
    for line in text.splitlines():
        if not line.strip() or line.startswith(("#", "R ")):
            continue
        rally, mmss, rest = line.split(" ", 2)
        r = ref.get(int(rally))
        if r is None:
            continue
        kind = rest.split(" |")[0].split(" by ")[0].strip()
        mm, ss = mmss.split(":")
        t = float(r["start"]) + int(mm) * 60 + int(ss) + 0.5 - float(r["cut_start"])
        out.append((t, kind))
    # By time only, keeping the list's own order within a second: a serve and its reception
    # often share a whole second, and sorting by (time, name) put "Reception" before "Serve".
    return sorted(out, key=lambda a: a[0])


def grammar(sequences: list[list[str]]) -> tuple[F64, F64]:
    """Start and transition log-probabilities (add-one smoothed) from type sequences."""
    n = len(TYPES)
    start = np.ones(n)
    trans = np.ones((n, n))
    for seq in sequences:
        ids = [TYPES.index(s) for s in seq if s in TYPES]
        if ids:
            start[ids[0]] += 1
        for a, b in itertools.pairwise(ids):
            trans[a, b] += 1
    return np.log(start / start.sum()), np.log(trans / trans.sum(1, keepdims=True))


def fit(
    feats: F32, labels: list[str], sequences: list[list[str]], trained_on: list[str]
) -> ActionModel:
    import torch

    keep = [i for i, s in enumerate(labels) if s in TYPES]
    x = feats[keep]
    y = np.array([TYPES.index(labels[i]) for i in keep])
    mean, std = x.mean(0), x.std(0) + 1e-6
    xt = torch.tensor((x - mean) / std, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    torch.manual_seed(0)
    lin = torch.nn.Linear(x.shape[1], len(TYPES))
    opt = torch.optim.AdamW(lin.parameters(), lr=0.02, weight_decay=1e-2)
    for _ in range(800):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lin(xt), yt)
        loss.backward()
        opt.step()
    start, trans = grammar(sequences)
    return ActionModel(
        mean=[float(v) for v in mean],
        std=[float(v) for v in std],
        weights=lin.weight.detach().numpy().astype(float).tolist(),
        bias=[float(v) for v in lin.bias.detach().numpy()],
        start=[float(v) for v in start],
        trans=trans.tolist(),
        trained_on=trained_on,
        version=f"types-{date.today().isoformat()}",
    )


def order_baseline(rallies: list[list[int]], n: int) -> list[str]:
    """Volleyball order only: serve, reception, then set, attack, dig repeating."""
    cycle = ("Set", "Attack", "Dig")
    out = [""] * n
    for idx in rallies:
        for k, i in enumerate(idx):
            out[i] = "Serve" if k == 0 else "Reception" if k == 1 else cycle[(k - 2) % 3]
    return out


def load(spec: dict[str, Any]) -> dict[str, Any]:
    def js(p: Any) -> Any:
        return json.loads(Path(p).read_text(encoding="utf-8")) if isinstance(p, str) else p

    ball, players = js(spec["ball"]), (js(spec["players"]) if spec.get("players") else None)
    rallies = [(float(a), float(b)) for a, b in js(spec["rallies"])]
    touches = detect(ball, rallies, players)["touches"]
    x, y, fps = ball_arrays(ball)
    feats, groups = touch_features(x, y, fps, touches)
    acts = balltime_types(Path(spec["actions"]).read_text(encoding="utf-8"), js(spec["alignment"]))
    truth_t = np.array([t for t, _ in acts])
    times = np.array([t["t"] for t in touches], np.float64)
    labels = [""] * len(touches)
    for j, i in align(truth_t, times):
        labels[j] = acts[i][1]
    # the reference's own sequences, per rally, for the grammar
    seqs: dict[int, list[str]] = {}
    for line in Path(spec["actions"]).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith(("#", "R ")):
            continue
        rally, _, rest = line.split(" ", 2)
        seqs.setdefault(int(rally), []).append(rest.split(" |")[0].split(" by ")[0].strip())
    return {
        "name": spec["name"],
        "feats": feats,
        "groups": groups,
        "labels": labels,
        "sequences": list(seqs.values()),
        "matched": match(truth_t, times),
    }


def align(truth: F64, found: F64, tol: float = 1.2, gap: float = 0.6) -> list[tuple[int, int]]:
    """(found index, truth index) pairs of an order-keeping alignment of two time-sorted lists
    (dynamic programming: a pair costs its time difference, leaving one out costs ``gap``; pairs
    further apart than ``tol`` are not allowed). Unlike closest-first matching it never crosses:
    Balltime's whole-second times put e.g. a set and an attack in the same second, and closest-
    first could give the set's label to the attack touch."""
    n, m = len(truth), len(found)
    cost = np.full((n + 1, m + 1), np.inf)
    move = np.zeros((n + 1, m + 1), np.int8)
    cost[0, :] = np.arange(m + 1) * gap
    cost[:, 0] = np.arange(n + 1) * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(truth[i - 1] - found[j - 1])
            opts = [
                cost[i - 1, j - 1] + d if d <= tol else np.inf,
                cost[i - 1, j] + gap,
                cost[i, j - 1] + gap,
            ]
            k = int(np.argmin(opts))
            cost[i, j], move[i, j] = opts[k], k
    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        k = move[i, j]
        if k == 0:
            pairs.append((j - 1, i - 1))
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def accuracy(pred: list[str], labels: list[str]) -> tuple[float, int]:
    pairs = [(p, t) for p, t in zip(pred, labels, strict=True) if t]
    return (sum(p == t for p, t in pairs) / max(len(pairs), 1)), len(pairs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out")
    args = ap.parse_args()
    matches = [load(s) for s in json.loads(Path(args.manifest).read_text(encoding="utf-8"))]
    for held in matches:
        rest = [m for m in matches if m is not held]
        model = fit(
            np.concatenate([m["feats"] for m in rest]),
            [lab for m in rest for lab in m["labels"]],
            [s for m in rest for s in m["sequences"]],
            [m["name"] for m in rest],
        )
        acc, n = accuracy(model.label(held["feats"], held["groups"]), held["labels"])
        base, _ = accuracy(order_baseline(held["groups"], len(held["labels"])), held["labels"])
        print(f"held out {held['name']}: model {acc:.0%}, order only {base:.0%} (of {n} touches)")
    if args.out:
        model = fit(
            np.concatenate([m["feats"] for m in matches]),
            [lab for m in matches for lab in m["labels"]],
            [s for m in matches for s in m["sequences"]],
            [m["name"] for m in matches],
        )
        Path(args.out).write_text(model.to_json(), encoding="utf-8")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
