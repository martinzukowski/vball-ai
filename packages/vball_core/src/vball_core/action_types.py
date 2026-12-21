"""Action types of touches (M19): applying the model. Training lives in vball_ml.actions.

Each touch is described by the ball's flight into it and out of it (`touch_features`: speed,
going up or down, how high the next flight rises, time to the neighbouring touches, place in
the rally). A multinomial logistic regression gives per-touch type probabilities, and a rally
grammar (which type follows which, from Balltime's action lists) picks the most likely sequence
per rally (Viterbi). Numpy only, so the API can type touches with the newest bundled model
(action_model.json) without the video being processed again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]

ASPECT = 16 / 9  # positions are fractions of width / height; speeds in width units
TYPES = ("Serve", "Reception", "Set", "Attack", "Dig", "Free Ball Sent", "Free Ball Received")
FEATURES = (
    "index",  # place in the rally (0 = first), capped at 6, /6
    "first",
    "dt_prev",  # seconds since the previous touch (capped 3, /3); 1 for the first
    "dt_next",  # seconds to the next touch (capped 3, /3); 1 for the last
    "last",
    "speed_out",  # ball speed just after the touch (screen widths/s, log1p)
    "up_out",  # +1 the ball goes up after the touch, -1 down
    "rise_out",  # how far the ball rises after the touch (frame heights)
    "speed_in",
    "up_in",
    "x",
    "y",
)


def _ball(x: F64, y: F64, f0: int, f1: int) -> tuple[F64, F64]:
    f = np.arange(max(f0, 0), min(f1, len(x)))
    m = ~np.isnan(x[f])
    return x[f][m], y[f][m]


def ball_arrays(ball: dict[str, Any]) -> tuple[F64, F64, float]:
    """ball.json -> x, y (fractions of the frame, NaN where unseen) and fps."""
    x = np.array([np.nan if v is None else v / 1000 for v in ball["x"]], np.float64)
    y = np.array([np.nan if v is None else v / 1000 for v in ball["y"]], np.float64)
    return x, y, float(ball["fps"])


def touch_features(
    x: F64, y: F64, fps: float, touches: list[dict[str, Any]]
) -> tuple[F32, list[list[int]]]:
    """``FEATURES`` per touch (touches as vball_ml.touches.detect gives them), and the touch
    indices of each rally in time order."""
    rows: list[list[float]] = []
    by_rally: dict[int, list[int]] = {}
    for i, t in enumerate(touches):
        by_rally.setdefault(int(t["rally"]), []).append(i)
    rallies = [sorted(v, key=lambda i: touches[i]["t"]) for _, v in sorted(by_rally.items())]
    place: dict[int, tuple[int, float | None, float | None]] = {}
    for idx in rallies:
        for k, i in enumerate(idx):
            prev = touches[idx[k - 1]]["t"] if k else None
            nxt = touches[idx[k + 1]]["t"] if k + 1 < len(idx) else None
            place[i] = (k, prev, nxt)
    for i, t in enumerate(touches):
        k, prev, nxt = place[i]
        tt = float(t["t"])
        f = round(tt * fps)
        end = round(nxt * fps) if nxt is not None else f + round(fps)
        bx, by = _ball(x, y, f, min(end, f + round(1.5 * fps)))
        ix, iy = _ball(x, y, f - round(0.5 * fps), f)
        speed_out = up_out = rise_out = speed_in = up_in = 0.0
        if len(bx) >= 3:
            dur = len(bx) / fps
            speed_out = float(np.hypot((bx[-1] - bx[0]) * ASPECT, by[-1] - by[0]) / max(dur, 1e-3))
            up_out = float(np.sign(by[0] - by[min(len(by) - 1, 5)]))
            rise_out = float(by[0] - by.min())
        if len(ix) >= 3:
            dur = len(ix) / fps
            speed_in = float(np.hypot((ix[-1] - ix[0]) * ASPECT, iy[-1] - iy[0]) / max(dur, 1e-3))
            up_in = float(np.sign(iy[0] - iy[-1]))
        px = t["x"] / 1000 if t.get("x") is not None else 0.5
        py = t["y"] / 1000 if t.get("y") is not None else 0.5
        rows.append(
            [
                min(k, 6) / 6,
                float(k == 0),
                min(tt - prev, 3.0) / 3 if prev is not None else 1.0,
                min(nxt - tt, 3.0) / 3 if nxt is not None else 1.0,
                float(nxt is None),
                float(np.log1p(speed_out)),
                up_out,
                rise_out,
                float(np.log1p(speed_in)),
                up_in,
                px,
                py,
            ]
        )
    return np.array(rows, np.float32).reshape(-1, len(FEATURES)), rallies


@dataclass
class ActionModel:
    """Standardised features -> softmax over ``TYPES``; ``start``/``trans``: log-probabilities of
    the first type and of type b following type a (rally grammar, from training lists)."""

    mean: list[float]
    std: list[float]
    weights: list[list[float]]  # len(TYPES) x len(FEATURES)
    bias: list[float]
    start: list[float]
    trans: list[list[float]]
    trained_on: list[str]
    version: str = ""  # e.g. "types-2026-12-18": changes whenever the model is retrained

    def probs(self, feats: F32) -> F64:
        z = (feats - np.array(self.mean)) / np.array(self.std)
        logits = z @ np.array(self.weights).T + np.array(self.bias)
        e = np.exp(logits - logits.max(1, keepdims=True))
        out: F64 = e / e.sum(1, keepdims=True)
        return out

    def label(self, feats: F32, rallies: list[list[int]]) -> list[str]:
        """Most likely type sequence per rally (Viterbi over probs and the grammar)."""
        lp = np.log(self.probs(feats) + 1e-9)
        start, trans = np.array(self.start), np.array(self.trans)
        out = [""] * len(feats)
        for idx in rallies:
            if not idx:
                continue
            score = start + lp[idx[0]]
            back = []
            for i in idx[1:]:
                cand = score[:, None] + trans
                back.append(cand.argmax(0))
                score = cand.max(0) + lp[i]
            s = int(score.argmax())
            path = [s]
            for b in reversed(back):
                s = int(b[s])
                path.append(s)
            for i, s in zip(idx, reversed(path), strict=True):
                out[i] = TYPES[s]
        return out

    def to_json(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def from_json(cls, text: str) -> ActionModel:
        return cls(**json.loads(text))


def default_model() -> ActionModel:
    """The model bundled with the package (action_model.json)."""
    text = resources.files("vball_core").joinpath("action_model.json").read_text(encoding="utf-8")
    return ActionModel.from_json(text)


def add_types(
    ball: dict[str, Any], touches: list[dict[str, Any]], model: ActionModel | None = None
) -> list[dict[str, Any]]:
    """``touches`` with a "type" each: the most likely action type, from the ball's flight in
    and out and the rally grammar. Best guesses; held-out accuracy in docs/PROGRESS.md."""
    if not touches:
        return touches
    x, y, fps = ball_arrays(ball)
    feats, groups = touch_features(x, y, fps, touches)
    kinds = (model or default_model()).label(feats, groups)
    return [t | {"type": k} for t, k in zip(touches, kinds, strict=True)]
