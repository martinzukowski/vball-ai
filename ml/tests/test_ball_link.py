"""Linking candidates into one flight path ignores a stronger ball on another court."""

from __future__ import annotations

import numpy as np

from vball_ml.ball_link import court_prior, link


def scene(n: int = 120) -> np.ndarray:
    """Real ball moving smoothly across the left half; a decoy ball (another court) sitting at
    the far right, stronger than the real one on every 5th frame."""
    t = np.arange(n)
    c = np.full((n, 4, 3), np.nan, np.float32)
    c[:, 0, 0] = 0.1 + 0.003 * t  # x
    c[:, 0, 1] = 0.5 + 0.1 * np.sin(t / 10)  # y
    c[:, 0, 2] = 0.7
    c[:, 1, 0], c[:, 1, 1], c[:, 1, 2] = 0.9, 0.3, 0.6
    c[t % 5 == 0, 1, 2] = 0.95
    return c


def test_link_follows_the_smooth_ball() -> None:
    c = scene()
    x, _ = link(c)
    assert np.nanmax(np.abs(x - c[:, 0, 0])) < 1e-6  # never jumps to the decoy


def test_strongest_per_frame_would_switch() -> None:
    c = scene()
    strongest = c[np.arange(len(c)), np.nanargmax(c[..., 2], 1), 0]
    assert (strongest == 0.9).sum() == 24  # the naive path jumps to the decoy 24 times


def test_court_prior_favours_where_rallies_happen() -> None:
    c = scene(300)
    c[150:, 0] = np.nan  # our ball only during the "rally" (first 5 s at 30 fps)
    prior = court_prior(c, 30.0, [(0.0, 5.0)])
    # our court (seen only during rallies) scores well above the decoy's area, which is seen
    # as often in dead time as in rallies and so comes out neutral (about 0)
    assert prior[3, 9] > 1.0
    assert abs(prior[28, 5]) < 0.1


def test_arc_fills_a_lost_peak() -> None:
    from vball_ml.ball import fill_arcs

    t = np.arange(60, dtype=np.float32)
    x = (0.2 + 0.005 * t).astype(np.float32)
    y = (0.6 - 0.03 * t + 0.0005 * t**2).astype(np.float32)  # up, peak at t=30, down
    lost = (t > 18) & (t < 42)  # peak hidden (bright ceiling)
    xg, yg = x.copy(), y.copy()
    xg[lost], yg[lost] = np.nan, np.nan
    _, fy = fill_arcs(xg, yg, fps=30.0)
    assert not np.isnan(fy[lost]).any()
    assert np.abs(fy[lost] - y[lost]).max() < 0.005
