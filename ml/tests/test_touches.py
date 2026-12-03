"""Touches from the ball path: arcs, candidates, decoding, scoring against a reference."""

from __future__ import annotations

import numpy as np

from vball_ml.touches import (
    FEATURES,
    TouchModel,
    balltime_actions,
    candidate_features,
    decode,
    match,
    rule_scores,
    segment_arcs,
)

FPS = 30.0


def path(
    pieces: list[tuple[float, float, float, float, float]], seconds: float
) -> tuple[np.ndarray, np.ndarray]:
    """Ball positions at FPS from gravity arcs: (start s, x0, vx, y0, vy) each, until the next."""
    n = int(seconds * FPS)
    x, y = np.full(n, np.nan), np.full(n, np.nan)
    for k, (s, x0, vx, y0, vy) in enumerate(pieces):
        end = pieces[k + 1][0] if k + 1 < len(pieces) else seconds
        for f in range(int(s * FPS), int(end * FPS)):
            t = f / FPS - s
            x[f], y[f] = x0 + vx * t, y0 + vy * t + 0.25 * t * t  # screen y grows downwards
    return x, y


def test_a_touch_splits_the_path_into_two_arcs_and_is_a_candidate() -> None:
    # ball comes down to a player at 1.5 s and is sent back up and the other way
    x, y = path([(0.0, 0.2, 0.15, 0.3, -0.2), (1.5, 0.425, -0.12, 0.5, -0.5)], 3.0)
    rallies = [(0.0, 3.0)]
    arcs = segment_arcs(x, y, FPS, rallies)
    assert len(arcs) == 2
    feats, times, rally = candidate_features(x, y, FPS, rallies, arcs)
    assert feats.shape == (1, len(FEATURES))
    assert abs(times[0] - 1.5) < 0.1
    assert rally[0] == 0
    assert np.expm1(feats[0, FEATURES.index("log_jump")]) > 0.5


def test_one_flight_is_one_arc() -> None:
    x, y = path([(0.0, 0.1, 0.2, 0.3, -0.3)], 2.5)
    assert len(segment_arcs(x, y, FPS, [(0.0, 2.5)])) == 1


def test_player_features_find_the_player_at_the_ball() -> None:
    x, y = path([(0.0, 0.2, 0.15, 0.3, -0.2), (1.5, 0.425, -0.12, 0.5, -0.5)], 3.0)
    rallies = [(0.0, 3.0)]
    arcs = segment_arcs(x, y, FPS, rallies)
    # around 1.5 s (samples 7-8 at 5 fps) a player stands under the ball, another far away
    boxes = np.array([[400, 480, 460, 800, 1, 3], [800, 500, 850, 800, 0, 4]], float)
    frames = {7: boxes, 8: boxes}
    feats, _, _ = candidate_features(x, y, FPS, rallies, arcs, frames)
    assert feats[0, FEATURES.index("player_dist")] < 0.2
    assert feats[0, FEATURES.index("player_ours")] == 1


def test_decode_keeps_one_touch_per_window_and_the_confident_ones() -> None:
    times = np.array([1.0, 1.2, 2.0, 3.0])
    scores = np.array([0.6, 0.9, 0.2, 0.7])
    assert decode(times, scores, 0.5) == [1, 3]


def test_match_is_one_to_one_closest_first() -> None:
    ut, uf = match(np.array([1.0, 2.0]), np.array([1.1, 1.4, 5.0]))
    assert ut == {0, 1}
    assert uf == {0, 1}


def test_rule_baseline_ignores_the_dead_ball_tail() -> None:
    feats = np.zeros((2, len(FEATURES)), np.float32)
    feats[:, FEATURES.index("log_jump")] = np.log1p(1.0)
    feats[:, FEATURES.index("to_end")] = [10 / 20, 1 / 20]  # 10 s and 1 s before the end
    assert list(rule_scores(feats)) == [1.0, 0.0]


def test_model_round_trips_through_json() -> None:
    m = TouchModel([0.0] * 2, [1.0] * 2, [1.0, -1.0], 0.0, 0.4, ["a"])
    again = TouchModel.from_json(m.to_json())
    feats = np.array([[2.0, 0.0]], np.float32)
    assert again.scores(feats)[0] > 0.8


def test_balltime_times_map_to_the_original_video() -> None:
    text = "# header\nR 1 0:00 - 0:11\n1 0:01 Serve | In play\n2 0:14 Serve | Ace\n9 1:00 Set | x\n"
    align = [
        {"rally": 1, "cut_start": -0.4, "start": 6.6},
        {"rally": 2, "cut_start": 12.6, "start": 35.6},
    ]
    assert balltime_actions(text, align) == [(8.5, "Serve"), (37.5, "Serve")]


def test_detect_lists_touches_with_the_player_and_side() -> None:
    from vball_ml.touches import detect

    x, y = path([(0.0, 0.2, 0.15, 0.3, -0.2), (1.5, 0.425, -0.12, 0.5, -0.5)], 3.0)
    ball = {
        "fps": FPS,
        "x": [None if np.isnan(v) else round(v * 1000) for v in x],
        "y": [None if np.isnan(v) else round(v * 1000) for v in y],
    }
    boxes = [[400, 480, 460, 800, 1, 3], [800, 500, 850, 800, 0, 4]]
    players = {"fps": 5.0, "frames": {"7": boxes, "8": boxes}}
    # a model that calls any big velocity change a touch
    jump_only = TouchModel(
        [0.0] * len(FEATURES),
        [1.0] * len(FEATURES),
        [8.0 if f == "log_jump" else 0.0 for f in FEATURES],
        -2.0,
        0.5,
        ["test"],
    )
    out = detect(ball, [(0.0, 3.0)], players, jump_only)
    serve, t = out["touches"]  # every rally gets its serve: here where the first flight starts
    assert serve["serve"] is True
    assert serve["t"] < 0.1
    assert abs(t["t"] - 1.5) < 0.1
    assert t["rally"] == 0
    assert t["track"] == 3
    assert t["side"] == "ours"


def test_bundled_model_loads() -> None:
    from vball_ml.touches import default_model

    m = default_model()
    assert len(m.weights) == len(FEATURES)
    assert 0 < m.threshold < 1


def test_serve_is_added_where_the_first_real_flight_starts() -> None:
    from vball_ml.touches import fix_serves

    # a bounce before serving (barely moves), then the serve flies across, then a touch at 2.5 s
    x, y = path(
        [(0.0, 0.1, 0.0, 0.70, -0.1), (0.6, 0.1, 0.35, 0.65, -0.6), (2.5, 0.75, -0.2, 0.5, -0.5)],
        4.0,
    )
    rallies = [(0.0, 4.0)]
    arcs = segment_arcs(x, y, FPS, rallies)
    out = fix_serves(x, y, FPS, rallies, arcs, [2.5])
    assert len(out) == 2
    assert abs(out[0] - 0.6) < 0.1  # the serve, not the bounce at 0 s
    assert out[1] == 2.5


def test_extra_touches_at_the_server_are_merged_and_earlier_ones_dropped() -> None:
    from vball_ml.touches import fix_serves

    x, y = path([(0.0, 0.1, 0.35, 0.65, -0.6), (2.5, 0.975, -0.2, 0.5, -0.5)], 4.0)
    rallies = [(0.0, 4.0)]
    arcs = segment_arcs(x, y, FPS, rallies)
    # -0.3: before the serve; 0.0: the serve; 0.1: the server again (same spot); 2.5: a touch
    out = fix_serves(x, y, FPS, rallies, arcs, [-0.3, 0.0, 0.1, 2.5])
    assert out == [0.0, 2.5]


def test_a_fast_reversal_at_a_player_soon_after_a_touch_is_a_touch() -> None:
    from vball_ml.touches import rescue_reversals

    def cand(cos: float, speed: float, dist: float, above: float) -> np.ndarray:
        row = np.zeros(len(FEATURES), np.float32)
        row[FEATURES.index("cos_angle")] = cos
        row[FEATURES.index("log_speed_in")] = np.log1p(speed)
        row[FEATURES.index("player_dist")] = dist
        row[FEATURES.index("above_player")] = above
        return row

    # attack at 1.0 s; 1.3: a block (ball comes back off raised hands); 1.6: a bounce at a
    # player's feet; 2.9: a slow turn; 4.5: a reversal long after the last touch
    feats = np.stack(
        [
            cand(-0.9, 0.8, 0.05, 0.0),
            cand(-0.9, 0.8, 0.05, -1.1),
            cand(-0.9, 0.1, 0.05, 0.0),
            cand(-0.9, 0.8, 0.05, 0.0),
        ]
    )
    times = np.array([1.3, 1.6, 2.9, 4.5])
    assert rescue_reversals(feats, times, [1.0]) == [1.0, 1.3]


def test_straight_on_splits_are_not_touches() -> None:
    from vball_ml.touches import FEATURES, not_touches

    feats = np.zeros((2, len(FEATURES)), np.float32)
    feats[:, FEATURES.index("cos_angle")] = [1.0, -0.9]
    feats[:, FEATURES.index("log_jump")] = np.log1p([0.1, 1.5])
    assert not_touches(feats).tolist() == [True, False]


def test_two_strong_touches_may_be_close() -> None:
    from vball_ml.touches import decode

    times = np.array([10.0, 10.4])
    scores = np.array([0.9, 0.8])
    assert decode(times, scores, 0.5) == [0]  # one per 0.45 s
    assert decode(times, scores, 0.5, jumps=np.array([1.5, 1.4])) == [0, 1]  # attack, then dig
    assert decode(times, scores, 0.5, jumps=np.array([1.5, 0.5])) == [0]


def test_serve_moves_from_the_toss_to_the_hit() -> None:
    from vball_ml.touches import FEATURES, serve_at_hit

    times = np.array([1.0, 1.8, 3.0])
    feats = np.zeros((3, len(FEATURES)), np.float32)
    feats[:, FEATURES.index("log_speed_in")] = np.log1p([0.3, 0.4, 0.5])
    feats[:, FEATURES.index("log_speed_out")] = np.log1p([0.4, 2.0, 0.5])
    assert serve_at_hit(feats, times, [(0.0, 5.0)], [1.0, 1.8, 3.0]) == [1.8, 3.0]
    feats[1, FEATURES.index("log_speed_out")] = np.log1p(0.6)  # not a hard hit: keep both
    assert serve_at_hit(feats, times, [(0.0, 5.0)], [1.0, 1.8, 3.0]) == [1.0, 1.8, 3.0]
