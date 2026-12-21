"""Touches (ball contacts) from the ball path, without hand labels.

Between touches the ball flies on one gravity arc (on screen: x roughly linear in time, y
quadratic). So each rally's ball path is cut into arcs (`segment_arcs`); every boundary between
two arcs is a touch candidate. Candidates are described (`candidate_features`: how the ball's
velocity jumps, where it is, when in the rally, how close a player is) and scored by a small
learned model (`TouchModel`, logistic regression trained on Balltime's action lists, a reference
only); `decode` keeps the confident ones, one per `NMS_S`.

Measured on two matches (HJSC G2S2 and Alan Song, 2026-12-02; train on one, test on the other)
against Balltime's actions within 1 s: F1 0.80 / 0.70. Arc boundaries cover 94-96% of
Balltime's actions; some "false" touches are real touches Balltime doesn't list (e.g. the set
between a dig and an attack). The rule baseline (`rule_scores`: velocity jump >= 0.5 and not in
the last 3 s of the rally) scored 0.75 / 0.73.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]

ASPECT = 16 / 9  # positions are fractions of width/height; velocities in width units
ARC_TOL = 0.006  # RMS fit error (frame fractions) an arc may have
ARC_MAX_GAP = 15  # frames (0.5 s at 30 fps) one arc may skip
ARC_MIN_PTS = 5
NMS_S = 0.45  # at most one touch per this many seconds
TAIL_S = 3.0  # rule baseline: our rally ends sit ~4.7 s after the last touch (Balltime padding)
VERSION = "touches-arcs-logreg-serves-reversals-v4"

FEATURES = (
    "log_jump",  # velocity change between the arcs, in units of the ball's speed
    "cos_angle",  # direction change (1 = straight on, -1 = reversed)
    "log_speed_in",
    "log_speed_out",
    "down_in",  # +1 the ball was going down (screen y grows) before, -1 up
    "down_out",
    "gap",  # frames without the ball between the arcs (/30, capped at 1)
    "x",
    "y",
    "since_start",  # seconds into the rally (/20, capped)
    "to_end",  # seconds before the rally's end (/20, capped)
    "player_dist",  # distance from the ball to the nearest player box, in box heights
    "above_player",  # how far above that box's top the ball is, in box heights
    "player_ours",  # that player is on our side
    "player_height",
    "players_close",  # player boxes within half a box height
    "log_pts_in",
    "log_pts_out",
)


def segment_arcs(
    x: F64,
    y: F64,
    fps: float,
    rallies: list[tuple[float, float]],
    tol: float = ARC_TOL,
) -> list[tuple[int, int, int]]:
    """(rally index, first frame, last frame) of each gravity arc in each rally. An arc grows
    while one fit (x linear, y quadratic in time) explains its last 40 points to within ``tol``
    (and no point is off by more than 3 * ``tol``); gaps over ``ARC_MAX_GAP`` end it."""
    seen = ~np.isnan(x)
    arcs: list[tuple[int, int, int]] = []
    for ri, (a, e) in enumerate(rallies):
        frames = [f for f in range(int(a * fps), min(int(e * fps) + 1, len(x))) if seen[f]]
        cur: list[int] = []
        for f in frames:
            if cur and f - cur[-1] > ARC_MAX_GAP:
                if len(cur) >= ARC_MIN_PTS:
                    arcs.append((ri, cur[0], cur[-1]))
                cur = []
            cand = [*cur, f]
            if len(cand) >= ARC_MIN_PTS:
                rms, worst = _fit_error(x, y, np.array(cand[-40:]), fps)
                if worst > 3 * tol or rms > tol:
                    if len(cur) >= ARC_MIN_PTS:
                        arcs.append((ri, cur[0], cur[-1]))
                    cur = [f]
                    continue
            cur = cand
        if len(cur) >= ARC_MIN_PTS:
            arcs.append((ri, cur[0], cur[-1]))
    return arcs


def _fit_error(x: F64, y: F64, f: npt.NDArray[np.int64], fps: float) -> tuple[float, float]:
    t = f / fps
    a1 = np.vstack([np.ones_like(t), t]).T
    a2 = np.vstack([np.ones_like(t), t, t**2]).T
    rx = x[f] - a1 @ np.linalg.lstsq(a1, x[f], rcond=None)[0]
    ry = y[f] - a2 @ np.linalg.lstsq(a2, y[f], rcond=None)[0]
    d = np.hypot(rx, ry)
    return float(np.sqrt(np.mean(d**2))), float(d.max())


@dataclass
class _Arc:
    v_first: F64
    v_last: F64
    p_first: F64
    p_last: F64
    n: int


def _arc(x: F64, y: F64, f0: int, f1: int, fps: float) -> _Arc:
    f = np.array([g for g in range(f0, f1 + 1) if not np.isnan(x[g])])
    t = f / fps
    px = np.polyfit(t, x[f] * ASPECT, 1 if len(f) < 6 else 2)
    py = np.polyfit(t, y[f], 2)
    dpx, dpy = np.polyder(px), np.polyder(py)

    def vel(tt: float) -> F64:
        return np.array([np.polyval(dpx, tt), np.polyval(dpy, tt)], np.float64)

    def pos(tt: float) -> F64:
        return np.array([np.polyval(px, tt) / ASPECT, np.polyval(py, tt)], np.float64)

    return _Arc(vel(t[0]), vel(t[-1]), pos(t[0]), pos(t[-1]), len(f))


def candidate_features(
    x: F64,
    y: F64,
    fps: float,
    rallies: list[tuple[float, float]],
    arcs: list[tuple[int, int, int]],
    player_frames: dict[int, F64] | None = None,
    player_fps: float = 5.0,
    where: list[dict[str, float]] | None = None,
) -> tuple[F32, F64, npt.NDArray[np.int64]]:
    """One row of ``FEATURES`` per boundary between consecutive arcs of a rally, its time in
    seconds and its rally index. ``player_frames``: sampled frame -> boxes [x0, y0, x1, y1, ours,
    track] in thousandths (players.json), or None (player features then say "no player").
    ``where``, if given, gets one entry per candidate: ball position and the nearest player's
    track, side and distance (for showing touches)."""
    rows: list[list[float]] = []
    times: list[float] = []
    rally_of: list[int] = []
    for ri, (a, e) in enumerate(rallies):
        mine = [q for q in arcs if q[0] == ri]
        for (_, s1, e1), (_, s2, e2) in itertools.pairwise(mine):
            a1, a2 = _arc(x, y, s1, e1, fps), _arc(x, y, s2, e2, fps)
            sp1, sp2 = float(np.linalg.norm(a1.v_last)), float(np.linalg.norm(a2.v_first))
            jump = float(np.linalg.norm(a2.v_first - a1.v_last)) / max(sp1, sp2, 0.05)
            cos = float(a1.v_last @ a2.v_first) / (sp1 * sp2 + 1e-9)
            t = (e1 + s2) / 2 / fps
            p = (a1.p_last + a2.p_first) / 2
            near = _player(p, t, player_frames, player_fps)
            if where is not None:
                where.append(
                    {"x": float(p[0]), "y": float(p[1]), "track": near[5], "ours": near[2]}
                    | {"player_dist": near[0]}
                )
            rows.append(
                [
                    float(np.log1p(jump)),
                    cos,
                    float(np.log1p(sp1)),
                    float(np.log1p(sp2)),
                    float(np.sign(a1.v_last[1])),
                    float(np.sign(a2.v_first[1])),
                    min(s2 - e1, 30) / 30,
                    float(p[0]),
                    float(p[1]),
                    min(t - a, 20.0) / 20,
                    min(e - t, 20.0) / 20,
                    *near[:5],
                    float(np.log(a1.n)),
                    float(np.log(a2.n)),
                ]
            )
            times.append(t)
            rally_of.append(ri)
    feats = np.array(rows, np.float32).reshape(-1, len(FEATURES))
    return feats, np.array(times, np.float64), np.array(rally_of, np.int64)


def _player(
    p: F64, t: float, frames: dict[int, F64] | None, fps: float
) -> tuple[float, float, float, float, float, float]:
    """(distance, above, ours, height, close count, track id) of the player box nearest the
    ball; track -1 when there is none."""
    if not frames:
        return 9.0, 0.0, 0.0, 0.0, 0.0, -1.0
    f = round(t * fps)
    boxes = frames.get(f)
    if boxes is None or len(boxes) == 0:
        boxes = frames.get(f - 1)
    if boxes is None or len(boxes) == 0:
        return 9.0, 0.0, 0.0, 0.0, 0.0, -1.0
    b = boxes[:, :4] / 1000
    h = np.maximum(b[:, 3] - b[:, 1], 1e-3)
    dx = np.maximum(np.maximum(b[:, 0] - p[0], p[0] - b[:, 2]), 0) * ASPECT
    dy = np.maximum(np.maximum(b[:, 1] - p[1], p[1] - b[:, 3]), 0)
    d = np.hypot(dx, dy) / h
    k = int(np.argmin(d))
    above = float(np.clip((b[k, 1] - p[1]) / h[k], -2, 2))
    track = float(boxes[k, 5]) if boxes.shape[1] > 5 else -1.0
    return (
        min(float(d[k]), 9.0),
        above,
        float(boxes[k, 4]),
        float(h[k]),
        float((d < 0.5).sum()),
        track,
    )


@dataclass
class TouchModel:
    """Standardised features -> logistic regression; ``threshold`` picked on training data."""

    mean: list[float]
    std: list[float]
    weights: list[float]
    bias: float
    threshold: float
    trained_on: list[str]
    version: str = VERSION

    def scores(self, feats: F32) -> F64:
        z = (feats - np.array(self.mean)) / np.array(self.std)
        out: F64 = 1 / (1 + np.exp(-(z @ np.array(self.weights) + self.bias)))
        return out

    def to_json(self) -> str:
        return json.dumps(self.__dict__)

    @classmethod
    def from_json(cls, text: str) -> TouchModel:
        return cls(**json.loads(text))


def fit(feats: F32, labels: F32, trained_on: list[str], epochs: int = 600) -> TouchModel:
    """Logistic regression (class-balanced, L2) with torch. ``labels``: 1 where a candidate
    matches a reference action. The threshold is the probability that maximises F1 over the
    training candidates."""
    import torch

    mean = feats.mean(0)
    std = feats.std(0) + 1e-6
    xt = torch.tensor((feats - mean) / std, dtype=torch.float32)
    yt = torch.tensor(labels, dtype=torch.float32)
    torch.manual_seed(0)
    lin = torch.nn.Linear(feats.shape[1], 1)
    opt = torch.optim.AdamW(lin.parameters(), lr=0.01, weight_decay=1e-2)
    pos = float(labels.mean())
    pw = torch.tensor((1 - pos) / max(pos, 1e-3))
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            lin(xt).squeeze(1), yt, pos_weight=pw
        )
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = torch.sigmoid(lin(xt).squeeze(1)).numpy()
    best, thr = -1.0, 0.5
    for th in np.linspace(0.05, 0.95, 91):
        pred = p >= th
        tp = float((pred & (labels > 0)).sum())
        f1 = 2 * tp / max(float(pred.sum()) + float((labels > 0).sum()), 1.0)
        if f1 > best:
            best, thr = f1, float(th)
    return TouchModel(
        mean=[float(v) for v in mean],
        std=[float(v) for v in std],
        weights=[float(v) for v in lin.weight.detach().numpy()[0]],
        bias=float(lin.bias.detach().numpy()[0]),
        threshold=thr,
        trained_on=trained_on,
    )


def rule_scores(feats: F32) -> F64:
    """Baseline without a model: 1 where the velocity jumps by at least half the ball's speed and
    the rally isn't in its last ``TAIL_S`` seconds (the ball is dead there), else 0."""
    jump = np.expm1(feats[:, FEATURES.index("log_jump")])
    to_end = feats[:, FEATURES.index("to_end")] * 20
    return ((jump >= 0.5) & (to_end > TAIL_S)).astype(np.float64)


STRAIGHT_COS = 0.95  # a "touch" where the ball goes on the same way...
STRAIGHT_JUMP = 0.3  # ...at nearly the same speed is an arc-fit split, not a touch
STRONG_JUMP = 1.2  # two candidates that both change the ball's velocity this much...
NMS_STRONG_S = 0.3  # ...may be this close (a hard attack and the dig right after it)


def not_touches(feats: F32) -> npt.NDArray[np.bool_]:
    """Candidates where the ball goes on the same way at nearly the same speed: the arc fit
    split one flight (often the serve's: owner's feedback 2026-12-03, HJSC G2S2 rally 25 had
    three such "touches" on the serve). Held out on 4 matches, zeroing them raised F1 on all
    four (0.850/0.721/0.824/0.814 -> 0.864/0.722/0.841/0.832)."""
    cos = feats[:, FEATURES.index("cos_angle")]
    jump = np.expm1(feats[:, FEATURES.index("log_jump")])
    out: npt.NDArray[np.bool_] = (cos > STRAIGHT_COS) & (jump < STRAIGHT_JUMP)
    return out


def decode(
    times: F64,
    scores: F64,
    threshold: float,
    nms_s: float = NMS_S,
    jumps: F64 | None = None,
) -> list[int]:
    """Indices of the touches kept: score >= threshold, most confident first, at most one per
    ``nms_s`` seconds (two arc boundaries are often found for one touch). With ``jumps``
    (velocity change per candidate), two that both jump by ``STRONG_JUMP`` may be
    ``NMS_STRONG_S`` apart: a hard attack and the dig 0.4 s later were one touch before
    (owner's feedback, Alan Song 1:23). Sorted by time."""
    chosen: list[int] = []
    for j in np.argsort(-scores):
        if scores[j] < threshold:
            break
        ok = True
        for c in chosen:
            strong = jumps is not None and min(jumps[j], jumps[c]) >= STRONG_JUMP
            if abs(times[j] - times[c]) <= (NMS_STRONG_S if strong else nms_s):
                ok = False
                break
        if ok:
            chosen.append(int(j))
    return sorted(chosen, key=lambda j: times[j])


def select(
    feats: F32,
    times: F64,
    scores: F64,
    threshold: float,
    path: tuple[F64, F64, float, list[tuple[float, float]], list[tuple[int, int, int]]],
) -> tuple[list[float], set[float]]:
    """The full pick used on the site: drop straight-on splits, decode, rescue reversals, fix
    serves, move a serve found at the toss to the hit. Returns (touch times, rescued times)."""
    x, y, fps, rallies, arcs = path
    scores = np.where(not_touches(feats), 0.0, scores)
    jumps = np.expm1(feats[:, FEATURES.index("log_jump")]).astype(np.float64)
    kept = [float(times[j]) for j in decode(times, scores, threshold, jumps=jumps)]
    rescued = set(rescue_reversals(feats, times, kept)) - set(kept)
    found = fix_serves(x, y, fps, rallies, arcs, [*kept, *rescued])
    return serve_at_hit(feats, times, rallies, found), rescued


def match(truth: F64, found: F64, tol: float = 1.0) -> tuple[set[int], set[int]]:
    """One-to-one matching of reference times to found times within ``tol``, closest first.
    Returns (matched truth indices, matched found indices)."""
    pairs = sorted(
        (abs(float(truth[i]) - float(found[j])), i, j)
        for i in range(len(truth))
        for j in range(len(found))
        if abs(float(truth[i]) - float(found[j])) <= tol
    )
    ut: set[int] = set()
    uf: set[int] = set()
    for _, i, j in pairs:
        if i not in ut and j not in uf:
            ut.add(i)
            uf.add(j)
    return ut, uf


def balltime_actions(text: str, alignment: list[dict[str, Any]]) -> list[tuple[float, str]]:
    """(time in the original video, action type) from a *.balltime_actions.txt file, mapped with
    its *.balltime.json alignment (t = start + (t_cut + 0.5 - cut_start); Balltime's whole-second
    times are truncated, hence +0.5). Rallies missing from the alignment are skipped."""
    ref = {int(r["rally"]): r for r in alignment}
    out: list[tuple[float, str]] = []
    for line in text.splitlines():
        if not line.strip() or line.startswith(("#", "R ")):
            continue
        rally, mmss, kind = line.split()[:3]
        r = ref.get(int(rally))
        if r is None:
            continue
        mm, ss = mmss.split(":")
        t = float(r["start"]) + int(mm) * 60 + int(ss) + 0.5 - float(r["cut_start"])
        out.append((t, kind))
    return sorted(out, key=lambda a: a[0])  # keep the list's order within a second


PLAYER_NEAR = 1.0  # a touch is credited to a player box within one box height of the ball


def detect(
    ball: dict[str, Any],
    rallies: list[tuple[float, float]],
    players: dict[str, Any] | None,
    model: TouchModel | None = None,
) -> dict[str, Any]:
    """Touches of a video as stored for the site: ``ball`` and ``players`` are the ball.json and
    players.json contents. Each touch: time, rally index, score, the nearest player's track (if
    one is within ``PLAYER_NEAR`` box heights) and side ("ours"/"theirs", by that player).

    Side and track are NOT reliable yet and the site doesn't show them: on HJSC Caspian, 57 of 84
    opponent touches (Balltime's "by Opponent") came out "ours", because near-side players are
    big on screen and their boxes cover the far court. Times are what's measured (F1 ~0.8)."""
    fps = float(ball["fps"])
    x = np.array([np.nan if v is None else v / 1000 for v in ball["x"]], np.float64)
    y = np.array([np.nan if v is None else v / 1000 for v in ball["y"]], np.float64)
    frames = (
        {int(k): np.array(v, np.float64) for k, v in players["frames"].items()} if players else None
    )
    where: list[dict[str, float]] = []
    arcs = segment_arcs(x, y, fps, rallies)
    feats, times, rally = candidate_features(
        x, y, fps, rallies, arcs, frames, float(players["fps"]) if players else 5.0, where
    )
    model = model or default_model()
    scores = model.scores(feats)
    picked, rescued = select(feats, times, scores, model.threshold, (x, y, fps, rallies, arcs))
    index = {round(float(times[j]), 3): j for j in range(len(times))}
    touches: list[dict[str, Any]] = []
    for t in picked:
        j = index.get(round(t, 3))
        if j is None:  # a serve with no candidate: its place on the ball path
            g = min(max(round(t * fps), 0), len(x) - 1)
            ri = next((i for i, (a, e) in enumerate(rallies) if a - 0.5 <= t <= e + 0.5), -1)
            touches.append(
                {
                    "t": round(t, 2),
                    "rally": ri,
                    "score": None,
                    "x": None if np.isnan(x[g]) else round(float(x[g]) * 1000),
                    "y": None if np.isnan(y[g]) else round(float(y[g]) * 1000),
                    "track": -1,
                    "side": None,
                    "serve": True,
                }
            )
            continue
        w = where[j]
        near = w["player_dist"] <= PLAYER_NEAR and w["track"] >= 0
        touches.append(
            {
                "t": round(float(times[j]), 2),
                "rally": int(rally[j]),
                "score": round(float(scores[j]), 3),
                "x": round(w["x"] * 1000),
                "y": round(w["y"] * 1000),
                "track": int(w["track"]) if near else -1,
                "side": ("ours" if w["ours"] else "theirs") if near else None,
                **(
                    {"reversal": True}
                    if round(float(times[j]), 3) in {round(r, 3) for r in rescued}
                    else {}
                ),
            }
        )
    return {"version": VERSION, "model": model.trained_on, "touches": touches}


def default_model() -> TouchModel:
    """The model bundled with the package (touch_model.json, trained on the matches it names)."""
    from importlib import resources

    text = resources.files("vball_ml").joinpath("touch_model.json").read_text(encoding="utf-8")
    return TouchModel.from_json(text)


SERVE_SNAP_S = 0.6  # a found touch this close to where the serve should be is the serve
SERVER_REPEAT_S = 1.5  # touches this soon after the serve, at the server's spot, are the serve
SERVER_SPOT = 0.1  # "the server's spot": within this distance (frame fractions) of the serve
SERVE_TRAVEL = 0.1  # a served ball travels at least this far on screen (width units)


def fix_serves(
    x: F64,
    y: F64,
    fps: float,
    rallies: list[tuple[float, float]],
    arcs: list[tuple[int, int, int]],
    times: list[float],
) -> list[float]:
    """Every rally has exactly one serve, and nothing before it. Touch candidates are boundaries
    between arcs, so a serve whose toss wasn't tracked had no candidate (HJSC G2S2 rally 2: the
    first arc starts at the serve contact), and a tracked toss could add extra touches at the
    server (owner's feedback, 2026-12-03). Per rally: the serve is where the first arc that
    travels at least ``SERVE_TRAVEL`` starts (bounces before serving and the toss barely move);
    touches before it are dropped, one is added if none is within ``SERVE_SNAP_S``, and others
    within ``SERVER_REPEAT_S`` after it at the server's spot are merged into it."""
    out: list[float] = []
    seen = ~np.isnan(x)
    for ri, (a, e) in enumerate(rallies):
        mine = sorted(t for t in times if a - 0.5 <= t <= e + 0.5)
        # the serve starts the first arc that travels (bounces and the toss barely move)
        flight: tuple[int, _Arc] | None = None
        for r, s0, f0 in arcs:
            if r != ri:
                continue
            arc = _arc(x, y, s0, f0, fps)
            d = arc.p_last - arc.p_first
            if float(np.hypot(d[0] * ASPECT, d[1])) >= SERVE_TRAVEL:
                flight = (s0, arc)
                break
        if flight is None:
            out += mine
            continue
        serve_f, arc = flight
        serve_t = serve_f / fps
        sp = np.array([x[serve_f], y[serve_f]]) if seen[serve_f] else arc.p_first
        near = [t for t in mine if abs(t - serve_t) <= SERVE_SNAP_S]
        serve = min(near, key=lambda t: abs(t - serve_t)) if near else serve_t
        kept = [serve]
        for t in mine:
            if t <= serve + 1e-6:
                continue  # before the serve (bounces, the toss) or the serve itself
            if t - serve <= SERVER_REPEAT_S:
                g = round(t * fps)
                win = [k for k in range(g - 3, g + 4) if 0 <= k < len(x) and seen[k]]
                if win:
                    k = min(win, key=lambda k: abs(k - g))
                    if float(np.hypot(x[k] - sp[0], y[k] - sp[1])) < SERVER_SPOT:
                        continue  # the server again: same touch
            kept.append(t)
        out += kept
    return sorted(out)


SERVE_HIT_S = 1.5  # the touch after the "serve" this soon...
SERVE_HIT_SPEED = 1.2  # ...sending the ball off this fast (screen widths per second)...
SERVE_HIT_RATIO = 2.5  # ...and this many times faster than it came: the toss was found, not the hit


def serve_at_hit(
    feats: F32, times: F64, rallies: list[tuple[float, float]], found: list[float]
) -> list[float]:
    """When the first two touches of a rally are a slow ball (the toss) then a hard one, the
    second is the serve and the first is dropped (HJSC G2S2 rally 25: the "serve" was the toss
    and the real serve came out as a reception). Held out on 4 matches: F1 up on two, same on
    two."""
    index = {round(float(t), 3): j for j, t in enumerate(times)}
    s_in = np.expm1(feats[:, FEATURES.index("log_speed_in")])
    s_out = np.expm1(feats[:, FEATURES.index("log_speed_out")])
    out: list[float] = []
    for a, e in rallies:
        mine = sorted(t for t in found if a - 0.5 <= t <= e + 0.5)
        if len(mine) >= 2 and mine[1] - mine[0] <= SERVE_HIT_S:
            j = index.get(round(mine[1], 3))
            hard = j is not None and s_out[j] >= max(SERVE_HIT_SPEED, SERVE_HIT_RATIO * s_in[j])
            if hard:
                mine = mine[1:]
        out += mine
    outside = {t for t in found if not any(a - 0.5 <= t <= e + 0.5 for a, e in rallies)}
    return sorted(set(out) | outside)


REVERSAL_COS = -0.4  # the ball comes back the way it came (blocks, sets at the net)
REVERSAL_SPEED = 0.4  # ...arriving fast (screen widths per second)
REVERSAL_AFTER = (0.15, 0.7)  # ...this soon after the previous touch (s)
REVERSAL_PLAYER = 0.3  # ...at a player (box heights)
REVERSAL_HIGH = -0.5  # ...at the player's upper half or above (not a bounce at their feet)


def rescue_reversals(feats: F32, times: F64, kept: list[float]) -> list[float]:
    """Touches the model skips: a fast ball that reverses at a player shortly after the previous
    touch. Mostly blocks (Balltime never lists blocks, so the model learned to skip them; owner's
    feedback 2026-12-03) and sets or tips at the net. Checked by eye on HJSC G2S2: a block at the
    net (208.0 s), a jump set at the net (503.2 s), a touch at a mid-court player's hands
    (458.6 s). Of 8 checked by eye (G2S2, Alan Song), 6 were real touches incl. 3 blocks; the 2
    others had the ball at the player's feet (-1.05, -1.19 box heights; a floor bounce), hence
    ``REVERSAL_HIGH`` (the real ones were -0.22 to +0.03). Returns ``kept`` plus rescued times."""
    cos = feats[:, FEATURES.index("cos_angle")]
    speed = np.expm1(feats[:, FEATURES.index("log_speed_in")])
    dist = feats[:, FEATURES.index("player_dist")]
    high = feats[:, FEATURES.index("above_player")]
    out = sorted(kept)
    lo, hi = REVERSAL_AFTER
    for j in np.argsort(times):
        t = float(times[j])
        if cos[j] >= REVERSAL_COS or speed[j] < REVERSAL_SPEED or dist[j] > REVERSAL_PLAYER:
            continue
        if high[j] < REVERSAL_HIGH:
            continue
        before = [k for k in out if k < t - 1e-6]
        if any(abs(k - t) <= lo for k in out) or not before or not lo <= t - before[-1] <= hi:
            continue
        out = sorted([*out, t])
    return out
