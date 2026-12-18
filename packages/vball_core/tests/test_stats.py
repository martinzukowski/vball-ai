from __future__ import annotations

from typing import Any

from vball_core.stats import RallySpan, by_rally, compute, possession, serve_direction


def tch(t: float, kind: str | None, y: int | None = 500, track: int = -1) -> dict[str, Any]:
    return {"t": t, "type": kind, "x": 500, "y": y, "track": track}


def line(stats: Any, team: str | None, key: str) -> int:
    ts = next(s for s in stats.teams if s.team == team)
    return int(next(x for x in ts.lines if x.key == key).count)


def test_touches_grouped_by_rally_time() -> None:
    rallies = [RallySpan(1, 10, 20), RallySpan(2, 30, 40)]
    g = by_rally([tch(35, "Serve"), tch(9.7, "Serve"), tch(25, "Set"), tch(40.4, "Dig")], rallies)
    assert [t["t"] for t in g[1]] == [9.7]  # within the 0.5 s pad
    assert [t["t"] for t in g[2]] == [35, 40.4]  # 25 is between rallies: dropped


def test_serve_direction_from_next_touch() -> None:
    # Near side serves: the ball goes up the frame (away from the camera) to the reception.
    assert serve_direction([tch(0, "Serve", 800), tch(1, "Reception", 300)]) == "near"
    assert serve_direction([tch(0, "Serve", 250), tch(1, "Reception", 700)]) == "far"
    assert serve_direction([tch(0, "Serve", 500), tch(1, "Reception", 510)]) is None  # too close
    assert serve_direction([tch(0, "Serve", None), tch(1, "Reception", 700)]) is None
    assert serve_direction([tch(0, "Set", 800), tch(1, "Attack", 300)]) is None  # no serve found
    assert serve_direction([tch(0, "Serve", 800)]) is None


def test_possession_flips_on_receiving_and_after_three() -> None:
    ts = [
        tch(0, "Serve"),
        tch(1, "Reception"),
        tch(2, "Set"),
        tch(3, "Attack"),
        tch(4, "Dig"),
        tch(5, "Set"),
        tch(6, "Attack"),
        tch(7, "Set"),  # 4th touch in a row: must be the other team even if typed wrong
    ]
    assert possession(ts, "near") == ["near", "far", "far", "far", "near", "near", "near", "far"]
    assert possession(ts, None) == [None] * 8
    assert possession([tch(0, "Set"), tch(1, "Attack")], "near") == [None, None]


def test_compute_counts_teams_and_endings() -> None:
    rallies = [
        RallySpan(1, 0, 10),
        RallySpan(2, 20, 30),
        RallySpan(3, 40, 45),
        RallySpan(4, 50, 55),
    ]
    touches = [
        # Rally 1: we serve, they receive, set, attack; we dig, set, attack (kill).
        tch(1, "Serve", 800),
        tch(2, "Reception", 300),
        tch(3, "Set", 280),
        tch(4, "Attack", 250),
        tch(5, "Dig", 700, track=7),
        tch(6, "Set", 650, track=3),
        tch(7, "Attack", 600, track=7),
        # Rally 2: they serve, it ends on the serve (no direction: height decides).
        tch(21, "Serve", 240),
        # Rally 3: no serve found: touches have no team.
        tch(41, "Set", 400),
        tch(42, "Attack", 400),
        # Rally 4: they serve, we receive (direction readable: gives the far serves' height).
        tch(51, "Serve", 260),
        tch(52, "Reception", 750),
    ]
    s = compute(touches, rallies)
    assert s.rallies == 4
    assert s.touches == 12
    assert s.serves_found == 3
    assert s.sides_known == 3
    assert [r.served_by for r in s.rally_rows] == ["near", "far", None, "far"]
    assert [r.side_how for r in s.rally_rows] == [
        "serve direction",
        "serve height",
        "unknown",
        "serve direction",
    ]
    assert line(s, "near", "serve") == 1
    assert line(s, "far", "serve") == 2
    assert line(s, "near", "reception") == 1
    assert line(s, "near", "attack") == 1
    assert line(s, "near", "attack_end") == 1
    assert line(s, "far", "attack") == 1
    assert line(s, "far", "attack_end") == 0
    assert line(s, "far", "serve_end") == 1
    assert line(s, "near", "serve_end") == 0
    assert line(s, "near", "dig") == 1
    assert line(s, "far", "reception") == 1
    assert line(s, None, "attack") == 1  # rally 3's attack, team unknown
    near = next(x for x in s.teams if x.team == "near")
    assert near.rallies_served == 1
    attack = next(x for x in near.lines if x.key == "attack_end").moments[0]
    assert (attack.t, attack.rally, attack.track) == (7.0, 1, 7)
    assert (attack.x, attack.y) == (500, 600)  # ball position kept for per-player checks
    assert s.rally_rows[0].ended_with == "Attack"
    assert s.rally_rows[0].ended_by == "near"
    assert s.avg_rally_s == round((10 + 10 + 5 + 5) / 4, 1)


def test_serve_height_needs_both_groups_apart() -> None:
    # Only near-side serves with a readable direction: no height rule for the unknown rally.
    rallies = [RallySpan(1, 0, 5), RallySpan(2, 10, 15)]
    s = compute([tch(1, "Serve", 800), tch(2, "Reception", 300), tch(11, "Serve", 240)], rallies)
    assert [r.served_by for r in s.rally_rows] == ["near", None]


def test_empty_video() -> None:
    s = compute([], [])
    assert s.rallies == 0
    assert s.avg_rally_s is None
    assert s.avg_touches is None
    assert [t.team for t in s.teams] == ["near", "far"]
