from __future__ import annotations

from typing import Any

from vball_core.stats import (
    RallySpan,
    by_rally,
    calibrate,
    compute,
    possession,
    serve_move,
    server_side,
)

FPS = 5


def tch(t: float, kind: str | None, y: int | None = 500, track: int = -1) -> dict[str, Any]:
    return {"t": t, "type": kind, "x": 500, "y": y, "track": track}


def line(stats: Any, team: str | None, key: str) -> int:
    ts = next(s for s in stats.teams if s.team == team)
    return int(next(x for x in ts.lines if x.key == key).count)


def server_box(y: int, near: bool) -> list[float]:
    """A player box with the ball (x=500, y) half a box height above its top: the server."""
    h = 300 if near else 100  # near players are big on screen
    top = y + h // 2
    return [500 - h // 6, top, 500 + h // 6, top + h, 1 if near else 0, 1 if near else 2]


def players_at(serves: dict[float, list[float]]) -> dict[str, Any]:
    return {"fps": FPS, "frames": {str(round(t * FPS)): [b] for t, b in serves.items()}}


# Two cameras, same match: where the serve is hit and where it goes, in thousandths of the frame.
# Low tripod: the near server's hit is near the top of the frame and the ball comes down.
LOW_TRIPOD = {"near": (150, 400), "far": (380, 300)}
# High camera: the near server's hit is low in the frame and the ball goes up.
HIGH_CAMERA = {"near": (750, 350), "far": (250, 600)}


def match(camera: dict[str, tuple[int, int]], order: str) -> tuple[list, list, dict[str, Any]]:
    """Rallies served by `order` ("n"/"f" per rally): serve + reception, server visible."""
    rallies, touches, serves = [], [], {}
    for i, c in enumerate(order):
        side = "near" if c == "n" else "far"
        t0 = 10.0 * i
        serve_y, next_y = camera[side]
        rallies.append(RallySpan(i + 1, t0, t0 + 8))
        touches += [tch(t0 + 1, "Serve", serve_y), tch(t0 + 2, "Reception", next_y)]
        serves[t0 + 1] = server_box(serve_y, side == "near")
    return rallies, touches, players_at(serves)


def test_touches_grouped_by_rally_time() -> None:
    rallies = [RallySpan(1, 10, 20), RallySpan(2, 30, 40)]
    g = by_rally([tch(35, "Serve"), tch(9.7, "Serve"), tch(25, "Set"), tch(40.4, "Dig")], rallies)
    assert [t["t"] for t in g[1]] == [9.7]  # within the 0.5 s pad
    assert [t["t"] for t in g[2]] == [35, 40.4]  # 25 is between rallies: dropped


def test_serve_move() -> None:
    assert serve_move([tch(0, "Serve", 800), tch(1, "Reception", 300)]) == "up"
    assert serve_move([tch(0, "Serve", 250), tch(1, "Reception", 700)]) == "down"
    assert serve_move([tch(0, "Serve", 500), tch(1, "Reception", 510)]) is None  # too close
    assert serve_move([tch(0, "Serve", None), tch(1, "Reception", 700)]) is None
    assert serve_move([tch(0, "Set", 800), tch(1, "Attack", 300)]) is None  # no serve found
    assert serve_move([tch(0, "Serve", 800)]) is None


def test_server_side_is_the_player_under_the_ball() -> None:
    near = players_at({1.0: server_box(150, near=True)})
    far = players_at({1.0: server_box(380, near=False)})
    assert server_side([tch(1, "Serve", 150)], near) == "near"
    assert server_side([tch(1, "Serve", 380)], far) == "far"
    assert server_side([tch(1, "Serve", 900)], far) is None  # ball nowhere near the player
    assert server_side([tch(1, "Serve", 150)], None) is None  # no player tracking
    assert server_side([tch(1, "Set", 150)], near) is None  # no serve


def test_calibrate_learns_each_cameras_direction() -> None:
    order = "nfnnffnfnf"
    for camera, up_side in ((LOW_TRIPOD, "far"), (HIGH_CAMERA, "near")):
        rallies, touches, players = match(camera, order)
        g = by_rally(touches, rallies)
        side, agree, disagree = calibrate(
            {n: serve_move(ts) for n, ts in g.items()},
            {n: server_side(ts, players) for n, ts in g.items()},
        )
        assert (side, agree, disagree) == (up_side, 10, 0)


def test_calibrate_needs_a_clear_majority() -> None:
    assert calibrate({1: "up", 2: "up"}, {1: "near", 2: "near"}) == (None, 2, 0)  # too few
    split = {1: "up", 2: "up", 3: "up", 4: "up"}
    assert calibrate(split, {1: "near", 2: "far", 3: "near", 4: "far"})[0] is None


def test_serving_side_right_for_both_cameras_even_where_the_server_is_hidden() -> None:
    order = "nfnnffnfnf"
    for camera in (LOW_TRIPOD, HIGH_CAMERA):
        rallies, touches, players = match(camera, order)
        # Two servers hidden from the player tracking: the video's direction still decides.
        for t in ("11", "31"):  # rallies 2 and 4 (serves at 11 s and 31 s)
            players["frames"].pop(str(round(float(t) * FPS)))
        s = compute(touches, rallies, players)
        want = ["near" if c == "n" else "far" for c in order]
        assert [r.served_by for r in s.rally_rows] == want
        assert {r.side_how for r in s.rally_rows} == {"serve direction"}
        assert line(s, "near", "serve") == order.count("n")
        assert line(s, "far", "reception") == order.count("n")  # they receive our serves


def test_without_players_no_side_is_guessed() -> None:
    rallies, touches, _ = match(LOW_TRIPOD, "nfnf")
    s = compute(touches, rallies)
    assert [r.served_by for r in s.rally_rows] == [None] * 4
    assert s.serve_up_side is None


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
        # Rally 2: they serve, it ends on the serve (server hidden: its height decides).
        tch(21, "Serve", 240),
        # Rally 3: no serve found: touches have no team.
        tch(41, "Set", 400),
        tch(42, "Attack", 400),
        # Rally 4: they serve, we receive.
        tch(51, "Serve", 260),
        tch(52, "Reception", 750),
    ]
    # Servers visible in rallies 1 and 4 only: too few to work out the video's direction, so
    # each of those rallies uses its server's side.
    players = players_at({1.0: server_box(800, near=True), 51.0: server_box(260, near=False)})
    s = compute(touches, rallies, players)
    assert s.rallies == 4
    assert s.touches == 12
    assert s.serves_found == 3
    assert s.sides_known == 3
    assert s.serve_up_side is None
    assert [r.served_by for r in s.rally_rows] == ["near", "far", None, "far"]
    assert [r.side_how for r in s.rally_rows] == [
        "server position",
        "serve height",
        "unknown",
        "server position",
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


def test_empty_video() -> None:
    s = compute([], [])
    assert s.rallies == 0
    assert s.avg_rally_s is None
    assert s.avg_touches is None
    assert [t.team for t in s.teams] == ["near", "far"]
