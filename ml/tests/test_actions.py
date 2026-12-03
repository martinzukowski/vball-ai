"""Action types: label alignment, rally grammar, Viterbi labelling, the order baseline."""

from __future__ import annotations

import numpy as np

from vball_ml.actions import (
    FEATURES,
    TYPES,
    ActionModel,
    align,
    balltime_types,
    grammar,
    order_baseline,
)


def test_alignment_keeps_order_where_closest_first_would_cross() -> None:
    # Balltime: set and attack in the same whole second (10.5); ours: set 10.2, attack 10.9.
    truth = np.array([9.5, 10.5, 10.5])  # reception, set, attack
    found = np.array([9.4, 10.2, 10.9])
    assert align(truth, found) == [(0, 0), (1, 1), (2, 2)]


def test_alignment_skips_what_has_no_partner() -> None:
    assert align(np.array([1.0, 5.0]), np.array([1.1, 3.0, 5.2])) == [(0, 0), (2, 1)]


def test_grammar_learns_what_follows_what() -> None:
    start, trans = grammar([["Serve", "Reception", "Set", "Attack"]] * 5)
    s, r, st = TYPES.index("Serve"), TYPES.index("Reception"), TYPES.index("Set")
    assert int(np.argmax(start)) == s
    assert int(np.argmax(trans[s])) == r
    assert int(np.argmax(trans[r])) == st


def test_viterbi_uses_the_grammar_to_fix_an_unsure_touch() -> None:
    start, trans = grammar([["Serve", "Reception", "Set", "Attack"]] * 20)
    n = len(FEATURES)
    # a model with no feature weights: only the grammar decides
    flat = ActionModel(
        [0.0] * n,
        [1.0] * n,
        [[0.0] * n for _ in TYPES],
        [0.0] * len(TYPES),
        start.tolist(),
        trans.tolist(),
        [],
    )
    feats = np.zeros((4, n), np.float32)
    assert flat.label(feats, [[0, 1, 2, 3]]) == ["Serve", "Reception", "Set", "Attack"]


def test_order_baseline() -> None:
    assert order_baseline([[0, 1, 2, 3, 4, 5]], 6) == [
        "Serve",
        "Reception",
        "Set",
        "Attack",
        "Dig",
        "Set",
    ]


def test_balltime_types_keep_full_names_and_drop_players() -> None:
    text = "# h\n1 0:01 Serve by #9 | In play\n1 0:03 Free Ball Sent | In play\n"
    assert balltime_types(text, [{"rally": 1, "cut_start": 0.0, "start": 10.0}]) == [
        (11.5, "Serve"),
        (13.5, "Free Ball Sent"),
    ]


def test_bundled_model_types_every_touch() -> None:
    from vball_ml.actions import add_types

    ball = {"fps": 30.0, "x": [500] * 90, "y": [400] * 90}
    touches = [
        {"t": 0.5, "rally": 0, "x": 500, "y": 400},
        {"t": 1.5, "rally": 0, "x": 500, "y": 400},
    ]
    out = add_types(ball, touches)
    assert [t["type"] in TYPES for t in out] == [True, True]
    assert out[0]["type"] == "Serve"  # first touch of a rally
