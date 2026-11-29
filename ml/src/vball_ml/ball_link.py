"""Turn per-frame ball candidates into one plausible flight path, without labels.

1. Court prior (per video): where candidates appear during the video's own rallies vs during
   dead time. Our ball is in play mostly during our rallies; a ball on a neighbouring court shows
   up just as often in our dead time, so its area scores low. Learned from the rally times the
   rally model already found; no manual court marking.
2. Linking (Viterbi): each frame picks one candidate or "no ball", minimising a cost that
   rewards confident detections in the court's area and penalises jumps a real ball can't make
   between frames. A neighbouring court's ball can't take over the path because getting there
   would need an impossible jump.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
GRID = (32, 18)  # court-prior cells (x, y)
ASPECT = 16 / 9  # positions are fractions of width/height; distances in width units


def court_prior(
    cands: F32, fps: float, rallies: Sequence[tuple[float, float]]
) -> npt.NDArray[np.float64]:
    """log((rally density + eps) / (dead-time density + eps)) per grid cell, smoothed.
    cands: [n, K, 3] (x, y, score) NaN-padded."""
    n = len(cands)
    t = np.arange(n) / fps
    in_rally = np.zeros(n, bool)
    for a, b in rallies:
        in_rally |= (t >= a) & (t <= b)
    gx, gy = GRID

    def density(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
        c = cands[mask].reshape(-1, 3)
        c = c[~np.isnan(c[:, 0])]
        h, _, _ = np.histogram2d(
            np.clip(c[:, 0], 0, 0.9999),
            np.clip(c[:, 1], 0, 0.9999),
            bins=(gx, gy),
            range=((0, 1), (0, 1)),
            weights=c[:, 2],
        )
        h = _blur(h)
        return h / max(int(mask.sum()), 1)  # per frame, so rally/dead lengths don't matter

    eps = 1e-3
    return np.log((density(in_rally) + eps) / (density(~in_rally) + eps))


def _blur(h: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    p = np.pad(h, 1, mode="edge")
    return (
        p[1:-1, 1:-1] * 4
        + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    ) / 8  # fmt: skip


def prior_at(prior: npt.NDArray[np.float64], x: F32, y: F32) -> npt.NDArray[np.float64]:
    gx, gy = GRID
    ix = np.clip((np.nan_to_num(x) * gx).astype(int), 0, gx - 1)
    iy = np.clip((np.nan_to_num(y) * gy).astype(int), 0, gy - 1)
    return prior[ix, iy]


def link(
    cands: F32,
    prior: npt.NDArray[np.float64] | None = None,
    gate: float = 0.06,  # max plausible move per frame (fraction of frame width)
    w_prior: float = 0.6,
    none_cost: float = 1.2,  # cost of "no ball" in a frame
    start_cost: float = 1.0,  # starting a path segment (after "no ball")
) -> tuple[F32, F32]:
    """Best path through the candidates (Viterbi). Returns x, y (NaN where no ball)."""
    n, k, _ = cands.shape
    s = k + 1  # states: candidates 0..k-1, "no ball" = k
    x, y, score = cands[..., 0], cands[..., 1], cands[..., 2]
    valid = ~np.isnan(x)
    emit = np.full((n, s), np.inf)
    emit[:, :k] = np.where(valid, -np.log(np.clip(np.nan_to_num(score), 1e-3, 1)), np.inf)
    if prior is not None:
        emit[:, :k] -= w_prior * np.where(valid, prior_at(prior, x, y).reshape(n, k), 0)
    emit[:, k] = none_cost
    cost = emit[0].copy()
    cost[:k] += start_cost
    back = np.zeros((n, s), np.int64)
    for i in range(1, n):
        # transitions candidate a (frame i-1) -> candidate b (frame i)
        dx = (x[i][None, :] - x[i - 1][:, None]) * ASPECT
        dy = y[i][None, :] - y[i - 1][:, None]
        d = np.hypot(dx, dy) / ASPECT  # in frame-width units
        move = np.where(d <= gate, (d / gate) ** 2, np.inf)
        move = np.where(np.isnan(move), np.inf, move)
        trans = np.full((s, s), np.inf)
        trans[:k, :k] = move
        trans[:k, k] = 0.0  # ball lost
        trans[k, :k] = start_cost  # ball (re)appears anywhere
        trans[k, k] = 0.0
        total = cost[:, None] + trans
        back[i] = total.argmin(0)
        cost = total.min(0) + emit[i]
    state = int(cost.argmin())
    px = np.full(n, np.nan, np.float32)
    py = np.full(n, np.nan, np.float32)
    for i in range(n - 1, -1, -1):
        if state < k:
            px[i], py[i] = x[i, state], y[i, state]
        state = int(back[i, state])
    return px, py
