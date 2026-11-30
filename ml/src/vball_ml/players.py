"""Our team's players (the near side of the net), found without labels.

Detection (RF-DETR, COCO "person") and tracking (ByteTrack) give person tracks. Per video:

1. Bystanders: tracks that barely move during rallies (bench, scorer, spectators) are dropped.
2. The net: a straight line on the floor is a straight line on screen. It's chosen so that the
   near side holds about 6 moving people per rally frame (6s volleyball) and stands lower in the
   frame than the other side (the owner's team is always nearer the camera).
3. Sides per track: players don't cross the net during a set, so each track gets one side by
   majority vote over its frames instead of a frame-by-frame call (people standing at the net
   are otherwise ambiguous).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

PLAYERS_PER_SIDE = 6
F32 = npt.NDArray[np.float32]


@dataclass
class Detections:
    """One row per person box: frame index, track id (-1 = unconfirmed), box x0 y0 x1 y1 as
    fractions of the frame."""

    frame: npt.NDArray[np.int64]
    track: npt.NDArray[np.int64]
    box: F32  # [n, 4]

    @property
    def foot(self) -> F32:
        return np.stack([(self.box[:, 0] + self.box[:, 2]) / 2, self.box[:, 3]], 1)

    @property
    def height(self) -> F32:
        return self.box[:, 3] - self.box[:, 1]


def in_rallies(
    frame: npt.NDArray[np.int64], fps: float, rallies: Sequence[tuple[float, float]]
) -> npt.NDArray[np.bool_]:
    t = frame / fps
    m = np.zeros(len(frame), bool)
    for a, b in rallies:
        m |= (t >= a) & (t <= b)
    return m


def movers(d: Detections, rally: npt.NDArray[np.bool_], fps: float) -> npt.NDArray[np.bool_]:
    """False for tracks that barely move during rallies relative to their size (bystanders)."""
    keep = np.ones(len(d.frame), bool)
    foot, h = d.foot, d.height
    spots: list[tuple[F32, float]] = []  # where bystanders stand (median foot, height)
    for k in np.unique(d.track):
        if k < 0:
            continue
        m = (d.track == k) & rally
        if m.sum() < 5:
            continue
        speed = np.hypot(*np.diff(foot[m], axis=0).T).sum() / (m.sum() / fps)
        if speed / float(np.median(h[m])) < 0.15:
            keep[d.track == k] = False
            spots.append((np.median(foot[m], 0), float(np.median(h[m]))))
    # Unconfirmed detections (track -1) where a bystander sits are that bystander.
    loose = d.track < 0
    for spot, size in spots:
        near = np.hypot(*(foot - spot).T) < 0.5 * size
        keep[loose & near] = False
    return keep


def fit_net(
    d: Detections, active: npt.NDArray[np.bool_], lower_weight: float = 10.0
) -> tuple[float, float, float] | None:
    """(nx, ny, c): our side is nx*x + ny*y > c. Chosen so our side has ~6 active people per
    frame, preferring the side that stands lower in the frame (= closer to the camera, where
    the owner's team always is). Size alone isn't enough: on HJSC G2S2 it traded our back row
    (positions 5/6) for the opponents' players by the far post; preferring "lower" counted our
    back row as ours 0% -> 100% and those opponents 100% -> 1% (same for weights 5-20)."""
    foot = d.foot
    frames = np.unique(d.frame[active])
    if len(frames) == 0:
        return None
    best: tuple[float, float, float, float] | None = None
    for ang in np.radians(np.arange(0, 360, 2)):
        nx, ny = float(np.cos(ang)), float(np.sin(ang))
        s = nx * foot[:, 0] + ny * foot[:, 1]
        for c in np.quantile(s[active], np.linspace(0.05, 0.95, 61)):
            near = active & (s > c)
            far = active & ~near
            if near.sum() < 10 or far.sum() < 10:
                continue
            cnt = np.bincount(d.frame[near], minlength=int(d.frame.max()) + 1)[frames]
            lower = float(foot[near, 1].mean() - foot[far, 1].mean())
            cost = float(np.abs(cnt - PLAYERS_PER_SIDE).mean()) - lower_weight * lower
            if best is None or cost < best[0]:
                best = (cost, nx, ny, float(c))
    return None if best is None else best[1:]


def our_side(
    d: Detections, fps: float, rallies: Sequence[tuple[float, float]]
) -> tuple[npt.NDArray[np.bool_], tuple[float, float, float] | None]:
    """Per detection: is it one of our (near-side) players? Plus the fitted net line."""
    rally = in_rallies(d.frame, fps, rallies)
    keep = movers(d, rally, fps)
    net = fit_net(d, keep & rally)
    if net is None:
        return np.zeros(len(d.frame), bool), None
    nx, ny, c = net
    margin = nx * d.foot[:, 0] + ny * d.foot[:, 1] - c
    ours = keep & (margin > 0)
    for k in np.unique(d.track):  # one side per track: majority vote, weighted by distance
        if k < 0:
            continue
        m = (d.track == k) & keep
        if m.any():
            ours[m] = bool(np.sum(np.clip(margin[m], -0.05, 0.05)) > 0)
    return ours, net
