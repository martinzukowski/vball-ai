"""Picking our (near-side) players without labels: ~6 movers lower in the frame, bystanders
dropped, one side per track."""

from __future__ import annotations

import numpy as np

from vball_ml.players import Detections, our_side


def scene(frames: int = 100, fps: float = 5.0) -> tuple[Detections, np.ndarray]:
    rng = np.random.default_rng(0)
    rows, ours = [], []
    # 6 of ours (lower in the frame, feet y 0.6-0.8), 6 opponents (feet y 0.45-0.52, smaller),
    # 1 bystander sitting still at the left edge, at our depth
    people = [(0.2 + 0.1 * i, 0.6 + 0.04 * (i % 3), 0.25, True, True) for i in range(6)]
    people += [(0.3 + 0.08 * i, 0.45 + 0.01 * (i % 3), 0.12, False, True) for i in range(6)]
    people += [(0.03, 0.7, 0.2, False, False)]
    for f in range(frames):
        for k, (x, y, h, mine, moves) in enumerate(people):
            jx = 0.08 * np.sin(f / 3 + k) if moves else 0.0  # ~1 m/s, like real play
            jy = 0.01 * np.cos(f / 4 + k) if moves else 0.0
            fx, fy = x + jx + rng.normal(0, 0.002), y + jy
            rows.append((f, k, fx - h / 6, fy - h, fx + h / 6, fy))
            ours.append(mine)
    r = np.array(rows, np.float32)
    det = Detections(r[:, 0].astype(np.int64), r[:, 1].astype(np.int64), r[:, 2:6])
    return det, np.array(ours)


def test_our_six_are_found() -> None:
    d, truth = scene()
    ours, net = our_side(d, 5.0, [(0.0, 20.0)])
    assert net is not None
    assert (ours == truth).mean() > 0.98
    assert not ours[d.track == 12].any()  # the still bystander at our depth is not a player
