"""Pseudo-labels for self-training the ball detector, and its loss."""

from __future__ import annotations

import numpy as np
import torch

from vball_ml.ball_train import compare, pseudo_labels, wbce


def arc_scene() -> tuple[np.ndarray, list[tuple[float, float]]]:
    """One rally (frames 30-89 at 30 fps): the ball goes up, its peak is lost, it comes down.
    Before and after the rally a warm-up ball sits elsewhere."""
    n = 120
    c = np.full((n, 4, 3), np.nan, np.float32)
    t = np.arange(60, dtype=np.float32)
    x = 0.2 + 0.005 * t
    y = 0.6 - 0.03 * t + 0.0005 * t**2
    seen = (t <= 18) | (t >= 42)
    r = 30 + np.flatnonzero(seen)
    c[r, 0, 0], c[r, 0, 1], c[r, 0, 2] = x[seen], y[seen], 0.9
    c[:25, 0, 0], c[:25, 0, 1], c[:25, 0, 2] = 0.8, 0.7, 0.9  # warm-up ball, dead time
    return c, [(1.0, 89 / 30)]


def test_pseudo_labels_keep_rally_path_and_mark_filled_peak() -> None:
    c, rallies = arc_scene()
    x, y, kind = pseudo_labels(c, 30.0, rallies)
    assert (kind[:25] == 0).all() and np.isnan(x[:25]).all()  # dead time never labelled
    assert (kind[30:49] == 1).all() and (kind[72:90] == 1).all()  # detections on the path
    assert (kind[49:72] == 2).all()  # the lost peak, filled by the arc
    assert np.nanmin(y) < 0.2  # the peak is high in the frame


def test_compare_counts_new_detections_at_filled_peak() -> None:
    c, rallies = arc_scene()
    new = c.copy()
    _, y, kind = pseudo_labels(c, 30.0, rallies)
    x, _, _ = pseudo_labels(c, 30.0, rallies)
    peak = kind == 2
    new[peak, 0, 0], new[peak, 0, 1], new[peak, 0, 2] = x[peak], y[peak], 0.8
    row = compare(c, new, 30.0, rallies)
    assert row["arc_confirmed"] == 1.0 and row["anchors_kept"] == 1.0
    assert compare(c, c, 30.0, rallies)["arc_confirmed"] == 0.0


def test_wbce_ignores_unlabelled_frames() -> None:
    target = torch.zeros(1, 3, 8, 8)
    target[0, 0, 4, 4] = 1
    good = target.clone().clamp(0.01, 0.99)
    bad = torch.full_like(target, 0.5)
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    assert wbce(good, target, mask) < wbce(bad, target, mask)
    only_unlabelled = bad.clone()
    only_unlabelled[0, 0] = good[0, 0]  # frames 1-2 wrong but unlabelled: no loss from them
    assert torch.isclose(wbce(only_unlabelled, target, mask), wbce(good, target, mask))
