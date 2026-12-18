"""Match statistics (M21) from the touches the worker found.

Input: the video's rallies (as the site shows them, edits applied) and touches.json
(vball_ml.touches.detect + vball_ml.actions.add_types: time, ball position, best-guess type,
nearest tracked player). Nothing here is learned; every rule is a heuristic and the page says so.

Which team touched the ball (no reliable per-touch side exists yet):
1. Serving side per rally. The serve moves the ball up or down the frame, but which way means
   "near side served" depends on the camera: from a low tripod the near server hits the ball near
   the top of the frame and it comes DOWN to the far court; from a high camera it goes UP. So
   each video works it out for itself: in rallies where the server can be seen (the ball at a
   tracked player's hands at the serve, whose side the player tracking knows), the serve's
   direction is compared with that player's side, and the direction that agrees most decides
   for the whole video (only when clearly better than chance). A rally whose direction can't be
   read uses the server's side, then the serve's height against the match's other serves.
2. Possession then follows the rally: the ball changes sides at each Reception, Dig or Free Ball
   Received, and after three touches by one team.
The near side is "us" (the camera is behind our team, as the player tracking assumes).
Measured with vball_ml.stats_eval (stats-v1, fixed "up = near": serving side 30% right on HJSC
Caspian, the one stored match whose Balltime list says who served).

Every number keeps the moments it was counted from, so the page can link each one to video.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import mean
from typing import Any, Literal

VERSION = "stats-v2"

Team = Literal["near", "far"]
Move = Literal["up", "down"]
SideHow = Literal["serve direction", "server position", "serve height", "unknown"]
TYPES = ("Serve", "Reception", "Set", "Attack", "Dig", "Free Ball Sent", "Free Ball Received")
RECEIVING = frozenset({"Reception", "Dig", "Free Ball Received"})  # ball just crossed the net
MAX_TOUCHES = 3  # per side before the ball must cross
SERVE_DY = 30  # thousandths of the frame: smaller serve->next-touch moves don't decide the side
RALLY_PAD = 0.5  # s: touches this close outside a rally still belong to it
# The server: a player box whose x-range (widened by half its width each side) holds the ball and
# whose top is between half a box height above the ball and 2 box heights below it.
SERVER_SIDE_SLACK = 0.5
SERVER_ABOVE = (-0.5, 2.0)
# The video's serve direction is trusted only with this many more agreeing than disagreeing
# rallies, and at least this share agreeing.
CALIBRATE_MARGIN = 3
CALIBRATE_SHARE = 0.6


@dataclass(frozen=True)
class RallySpan:
    number: int  # 1-based, as on the video page
    start_t: float
    end_t: float


@dataclass
class Moment:
    t: float  # seconds into the video
    rally: int  # rally number (1-based)
    type: str | None = None
    team: Team | None = None
    track: int = -1  # nearest tracked player (-1: none close enough)
    x: int | None = None  # ball position at the touch, thousandths of the frame
    y: int | None = None


@dataclass
class StatLine:
    key: str
    label: str
    moments: list[Moment] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.moments)


@dataclass
class TeamStats:
    team: Team | None  # None: touches in rallies whose serving side couldn't be read
    lines: list[StatLine]
    rallies_served: int


@dataclass
class RallyRow:
    number: int
    start_t: float
    end_t: float
    touches: int
    served_by: Team | None
    side_how: SideHow
    ended_with: str | None  # type of the last touch
    ended_by: Team | None


@dataclass
class MatchStats:
    version: str
    rallies: int
    rally_time_s: float
    avg_rally_s: float | None
    avg_touches: float | None
    touches: int
    serves_found: int  # rallies whose serve was found
    sides_known: int  # rallies whose serving side could be read
    teams: list[TeamStats]
    rally_rows: list[RallyRow]
    moments: list[Moment]  # every touch with its rally, type and team
    # This video's serve direction: which side serves move the ball up the frame (None: not
    # worked out), and how many rallies' server positions agreed / disagreed.
    serve_up_side: Team | None = None
    serve_votes: tuple[int, int] = (0, 0)


def _f(v: Any) -> float | None:
    return None if v is None else float(v)


def by_rally(
    touches: Iterable[Mapping[str, Any]], rallies: Sequence[RallySpan]
) -> dict[int, list[Mapping[str, Any]]]:
    """Touches grouped by the rally they fall in (by time; touches outside rallies dropped)."""
    out: dict[int, list[Mapping[str, Any]]] = {r.number: [] for r in rallies}
    for t in sorted(touches, key=lambda x: float(x["t"])):
        tt = float(t["t"])
        for r in rallies:
            if r.start_t - RALLY_PAD <= tt <= r.end_t + RALLY_PAD:
                out[r.number].append(t)
                break
    return out


def _serve(ts: Sequence[Mapping[str, Any]]) -> int | None:
    """Index of the rally's serve: the first touch if it is typed (or flagged) as a serve."""
    if ts and (ts[0].get("type") == "Serve" or ts[0].get("serve")):
        return 0
    return None


def serve_move(ts: Sequence[Mapping[str, Any]]) -> Move | None:
    """Which way the serve sends the ball in the frame: "up" when the next touch is higher."""
    i = _serve(ts)
    if i is None or i + 1 >= len(ts):
        return None
    y0, y1 = _f(ts[i].get("y")), _f(ts[i + 1].get("y"))
    if y0 is None or y1 is None or abs(y1 - y0) < SERVE_DY:
        return None
    return "up" if y1 < y0 else "down"


def _boxes(players: Mapping[str, Any], t: float) -> list[Sequence[float]]:
    """Player boxes [x0, y0, x1, y1, ours, track] at the 5 fps sample nearest to t."""
    frames = players.get("frames") or {}
    f = round(t * float(players.get("fps") or 5))
    for g in (f, f - 1, f + 1):
        if frames.get(str(g)):
            return list(frames[str(g)])
    return []


def server_side(ts: Sequence[Mapping[str, Any]], players: Mapping[str, Any] | None) -> Team | None:
    """Side of the player the ball is at when served (hands above the head), by the player
    tracking's near/far side of that box; None if no such player is seen."""
    i = _serve(ts)
    if i is None or players is None:
        return None
    x, y = _f(ts[i].get("x")), _f(ts[i].get("y"))
    if x is None or y is None:
        return None
    best: tuple[float, Team] | None = None
    lo, hi = SERVER_ABOVE
    for b in _boxes(players, float(ts[i]["t"])):
        w, h = b[2] - b[0], max(b[3] - b[1], 1.0)
        if not b[0] - SERVER_SIDE_SLACK * w <= x <= b[2] + SERVER_SIDE_SLACK * w:
            continue
        above = (b[1] - y) / h
        if lo <= above <= hi:
            score = abs(above - 0.5)  # hands are about half a box above the top of the head
            if best is None or score < best[0]:
                best = (score, "near" if b[4] >= 0.5 else "far")
    return best[1] if best else None


def calibrate(
    moves: Mapping[int, Move | None], servers: Mapping[int, Team | None]
) -> tuple[Team | None, int, int]:
    """Which side's serves move the ball up the frame in this video, from the rallies where both
    the serve's direction and the server's side are known: (side or None, agree, disagree)."""
    up_near = up_far = 0
    for n, mv in moves.items():
        sv = servers.get(n)
        if mv is None or sv is None:
            continue
        if (mv == "up") == (sv == "near"):
            up_near += 1
        else:
            up_far += 1
    total = up_near + up_far
    agree, disagree = max(up_near, up_far), min(up_near, up_far)
    if agree - disagree < CALIBRATE_MARGIN or agree < CALIBRATE_SHARE * total:
        return None, agree, disagree
    return ("near" if up_near > up_far else "far"), agree, disagree


def possession(ts: Sequence[Mapping[str, Any]], served_by: Team | None) -> list[Team | None]:
    """Team of each touch of a rally, starting from the serving team (all None if unknown)."""
    if served_by is None or _serve(ts) is None:
        return [None] * len(ts)
    other: dict[Team, Team] = {"near": "far", "far": "near"}
    team: Team = served_by
    run = 0
    out: list[Team | None] = []
    for k, t in enumerate(ts):
        if k > 0 and (t.get("type") in RECEIVING or run >= MAX_TOUCHES):
            team = other[team]
            run = 0
        out.append(team)
        run += 1
    return out


LINES: tuple[tuple[str, str, str | None], ...] = (
    # key, label, touch type counted (None: computed below)
    ("serve", "Serves", "Serve"),
    ("serve_end", "Serves that ended the rally (ace or serve error)", None),
    ("reception", "Receptions", "Reception"),
    ("set", "Sets", "Set"),
    ("attack", "Attacks", "Attack"),
    ("attack_end", "Attacks that ended the rally (kill or attack error)", None),
    ("dig", "Digs", "Dig"),
    ("free_sent", "Free balls sent", "Free Ball Sent"),
    ("free_received", "Free balls received", "Free Ball Received"),
)


def compute(
    touches: Iterable[Mapping[str, Any]],
    rallies: Sequence[RallySpan],
    players: Mapping[str, Any] | None = None,
) -> MatchStats:
    """Stats of one video. ``players``: its players.json (boxes with the near/far side), which
    lets the video work out its own serve direction; without it serving sides stay unknown
    unless a rally's serve height can be compared (it never can without a direction)."""
    groups = by_rally(touches, rallies)
    # Serving side: this video's serve direction, worked out from the visible servers.
    moves = {n: serve_move(ts) for n, ts in groups.items()}
    servers = {n: server_side(ts, players) for n, ts in groups.items()}
    up_side, agree, disagree = calibrate(moves, servers)
    other: dict[Team, Team] = {"near": "far", "far": "near"}
    side: dict[int, Team | None] = {}
    how: dict[int, SideHow] = {}
    for n in groups:
        mv, sv = moves[n], servers[n]
        if up_side is not None and mv is not None:
            side[n], how[n] = (up_side if mv == "up" else other[up_side]), "serve direction"
        elif sv is not None:
            side[n], how[n] = sv, "server position"
        else:
            side[n], how[n] = None, "unknown"
    # Then the serve's height in the frame against the match's other serves (either way up).
    heights: dict[Team, list[float]] = {"near": [], "far": []}
    for n, s in side.items():
        y = _f(groups[n][0].get("y")) if s else None
        if s and y is not None:
            heights[s].append(y)
    if heights["near"] and heights["far"]:
        near_y, far_y = mean(heights["near"]), mean(heights["far"])
        if abs(near_y - far_y) >= 2 * SERVE_DY:  # the two groups are clearly apart in the frame
            cut = (near_y + far_y) / 2
            for n, ts in groups.items():
                y = _f(ts[0].get("y")) if ts and _serve(ts) is not None else None
                if side[n] is None and y is not None:
                    side[n] = "near" if (y >= cut) == (near_y > far_y) else "far"
                    how[n] = "serve height"

    moments: list[Moment] = []
    rows: list[RallyRow] = []
    for r in rallies:
        ts = groups[r.number]
        teams = possession(ts, side[r.number])
        ms = [
            Moment(
                t=float(t["t"]),
                rally=r.number,
                type=t.get("type") if t.get("type") in TYPES else None,
                team=team,
                track=int(t.get("track", -1) if t.get("track") is not None else -1),
                x=None if t.get("x") is None else round(float(t["x"])),
                y=None if t.get("y") is None else round(float(t["y"])),
            )
            for t, team in zip(ts, teams, strict=True)
        ]
        moments.extend(ms)
        rows.append(
            RallyRow(
                number=r.number,
                start_t=r.start_t,
                end_t=r.end_t,
                touches=len(ms),
                served_by=side[r.number] if _serve(ts) is not None else None,
                side_how=how[r.number] if _serve(ts) is not None else "unknown",
                ended_with=ms[-1].type if ms else None,
                ended_by=ms[-1].team if ms else None,
            )
        )

    last: dict[int, Moment] = {}
    for m in moments:
        last[m.rally] = m  # moments are in time order, so the last one per rally wins
    teams_out: list[TeamStats] = []
    for team in ("near", "far", None):
        mine = [m for m in moments if m.team == team]
        if team is None and not mine:
            continue
        lines: list[StatLine] = []
        for key, label, kind in LINES:
            if kind is not None:
                picked = [m for m in mine if m.type == kind]
            elif key == "serve_end":
                picked = [m for m in mine if m.type == "Serve" and last.get(m.rally) is m]
            else:  # attack_end
                picked = [m for m in mine if m.type == "Attack" and last.get(m.rally) is m]
            lines.append(StatLine(key, label, picked))
        teams_out.append(
            TeamStats(
                team=team,
                lines=lines,
                rallies_served=sum(1 for row in rows if row.served_by == team)
                if team is not None
                else 0,
            )
        )

    lengths = [r.end_t - r.start_t for r in rallies]
    counts = [row.touches for row in rows if row.touches]
    return MatchStats(
        version=VERSION,
        rallies=len(rallies),
        rally_time_s=round(sum(lengths), 1),
        avg_rally_s=round(mean(lengths), 1) if lengths else None,
        avg_touches=round(mean(counts), 1) if counts else None,
        touches=len(moments),
        serves_found=sum(1 for n in groups if _serve(groups[n]) is not None),
        sides_known=sum(1 for row in rows if row.served_by is not None),
        teams=teams_out,
        rally_rows=rows,
        moments=moments,
        serve_up_side=up_side,
        serve_votes=(agree, disagree),
    )
