"""Judge the stats (vball_core.stats) against Balltime's action lists (reference only).

    python -m vball_ml.stats_eval DATA_DIR [--refs ml/references]

DATA_DIR holds one folder per video with the files the site uses (touches.json, players.json;
as the stats page reads them). Each video is paired with the Balltime reference whose action
times it agrees with best (no hand-kept id list), using the reference's aligned rallies as the
rallies. Reported per match, so a change can be judged on every match at once:

- touches: our touches vs Balltime's actions within 1 s (precision / recall / F1);
- types: share of matched touches whose best-guess type equals Balltime's;
- serving side and team of each touch, where Balltime says who ("by Opponent" = far side,
  anyone else named = us);
- "ball at one of our players": the per-player rule's first step (the ball at exactly one
  player box, on our side, nobody else close), on Balltime touches by us vs by the opponent;
- counts per team and type, ours vs Balltime's.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vball_core.action_types import ActionModel, add_types, default_model
from vball_core.stats import RallySpan, compute
from vball_ml.actions import fit, load
from vball_ml.touches import match

TOL = 1.0  # s: a touch matches a Balltime action this close
ASPECT = 16 / 9
AT_BODY = 0.2  # same rule as the stats page (apps/web/.../stats/player-stats.ts)
ABOVE_HEAD = 0.6
SIDE_SLACK = 0.25
CROWD = 0.5


@dataclass
class Action:
    t: float  # time in the original video
    rally: int  # Balltime rally number
    kind: str
    team: str | None  # "near" (us), "far" (opponent), None (not recorded)
    by: str | None


def read_actions(text: str, alignment: list[dict[str, Any]]) -> list[Action]:
    ref = {int(r["rally"]): r for r in alignment}
    out: list[Action] = []
    for line in text.splitlines():
        if not line.strip() or line.startswith(("#", "R ")):
            continue
        rally, mmss, rest = line.split(" ", 2)
        r = ref.get(int(rally))
        if r is None:
            continue
        head = rest.split(" |")[0]
        kind, _, who = head.partition(" by ")
        by = who.strip() or None
        team = None if by in (None, "?", "player") else "far" if by == "Opponent" else "near"
        mm, ss = mmss.split(":")
        t = float(r["start"]) + int(mm) * 60 + int(ss) + 0.5 - float(r["cut_start"])
        out.append(Action(t, int(rally), kind.strip(), team, by))
    return sorted(out, key=lambda a: a.t)


def boxes_at(players: dict[str, Any], t: float) -> list[list[float]]:
    """Player boxes at time t: the nearest 5 fps sample (or the one before)."""
    f = round(t * float(players["fps"]))
    frames = players["frames"]
    return list(frames.get(str(f)) or frames.get(str(f - 1)) or frames.get(str(f + 1)) or [])


def where(bx: float, by: float, b: list[float]) -> tuple[float, float]:
    h = max(b[3] - b[1], 1.0)
    dx = max(b[0] - bx, bx - b[2], 0.0) * ASPECT
    dy = max(b[1] - by, by - b[3], 0.0)
    return float(np.hypot(dx, dy) / h), (b[1] - by) / h


def at_one_of_ours(bx: float, by: float, boxes: list[list[float]]) -> str:
    """'ours' / 'theirs' (the one player at the ball isn't ours) / 'away' / 'crowded'."""

    def at(b: list[float]) -> bool:
        d, above = where(bx, by, b)
        w = b[2] - b[0]
        beside = b[0] - SIDE_SLACK * w <= bx <= b[2] + SIDE_SLACK * w
        return d <= AT_BODY or (beside and 0 < above <= ABOVE_HEAD)

    hits = [b for b in boxes if at(b)]
    if not hits:
        return "away"
    if len(hits) > 1 or any(b is not hits[0] and where(bx, by, b)[0] <= CROWD for b in boxes):
        return "crowded"
    return "ours" if hits[0][4] >= 0.5 else "theirs"


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}% ({a}/{b})" if b else "-"


def evaluate(
    video: Path,
    actions: list[Action],
    alignment: list[dict[str, Any]],
    model: ActionModel | None = None,
) -> dict[str, Any]:
    """``model``: re-type the stored touches with it (as the API does with the bundled model);
    None keeps the types stored by the worker."""
    touches = json.loads((video / "touches.json").read_text())["touches"]
    players = json.loads((video / "players.json").read_text())
    if model is not None:
        touches = add_types(json.loads((video / "ball.json").read_text()), touches, model)
    spans = [
        RallySpan(int(r["rally"]), float(r["start"]), float(r["end"]))
        for r in sorted(alignment, key=lambda r: float(r["start"]))
    ]
    stats = compute(touches, spans, players)
    ours = sorted(stats.moments, key=lambda m: m.t)
    truth_t = np.array([a.t for a in actions])
    found_t = np.array([m.t for m in ours])
    ut, _ = match(truth_t, found_t, TOL)
    # Pairs (truth index, found index), closest first, as match() chose them.
    pairs = []
    used_t: set[int] = set()
    used_f: set[int] = set()
    for _, i, j in sorted(
        (abs(truth_t[i] - found_t[j]), i, j)
        for i in range(len(truth_t))
        for j in range(len(found_t))
        if abs(truth_t[i] - found_t[j]) <= TOL
    ):
        if i not in used_t and j not in used_f:
            used_t.add(i)
            used_f.add(j)
            pairs.append((i, j))

    tp = len(ut)
    res: dict[str, Any] = {
        "touches": {
            "ours": len(ours),
            "balltime": len(actions),
            "precision": tp / len(ours) if ours else 0.0,
            "recall": tp / len(actions) if actions else 0.0,
        }
    }
    p, r = res["touches"]["precision"], res["touches"]["recall"]
    res["touches"]["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    res["types"] = sum(1 for i, j in pairs if ours[j].type == actions[i].kind), len(pairs)
    res["serve_direction"] = {"up_side": stats.serve_up_side, "votes": list(stats.serve_votes)}

    # Serving side: Balltime's serve "by" per rally vs ours.
    serve_by = {a.rally: a.team for a in actions if a.kind == "Serve" and a.team}
    rows = {row.number: row for row in stats.rally_rows}
    known = [(n, t) for n, t in serve_by.items() if n in rows]
    res["serve_side"] = {
        "with_reference": len(known),
        "we_decided": sum(1 for n, _ in known if rows[n].served_by),
        "right": sum(1 for n, t in known if rows[n].served_by == t),
    }
    # Team of each matched touch, where Balltime says who.
    team_pairs = [(actions[i].team, ours[j].team) for i, j in pairs if actions[i].team]
    res["team"] = {
        "with_reference": len(team_pairs),
        "we_decided": sum(1 for _, o in team_pairs if o),
        "right": sum(1 for t, o in team_pairs if o == t),
    }
    # First step of the per-player rule, on Balltime's touches by us vs by the opponent.
    geo: dict[str, Counter[str]] = {"near": Counter(), "far": Counter()}
    for i, j in pairs:
        a, m = actions[i], ours[j]
        if a.team is None:
            continue
        if m.x is None or m.y is None:
            geo[a.team]["no ball"] += 1
            continue
        boxes = boxes_at(players, m.t)
        geo[a.team][at_one_of_ours(m.x, m.y, boxes) if boxes else "no boxes"] += 1
    res["ball_at_player"] = {k: dict(v) for k, v in geo.items()}
    # Counts per team and type.
    counts: dict[str, dict[str, list[int]]] = {}
    for team in ("near", "far"):
        for kind in ("Serve", "Reception", "Set", "Attack", "Dig"):
            mine = sum(1 for m in ours if m.team == team and m.type == kind)
            theirs = sum(1 for a in actions if a.team == team and a.kind == kind)
            counts.setdefault(team, {})[kind] = [mine, theirs]
    res["counts"] = counts if any(a.team for a in actions) else None
    return res


def pair_videos(data: Path, refs: Path) -> list[tuple[Path, str, float]]:
    """Each reference with an alignment -> the video whose touches agree with it best."""
    out = []
    videos = [d for d in data.iterdir() if (d / "touches.json").exists()]
    for align in sorted(refs.glob("*.balltime.json")):
        name = align.name.removesuffix(".balltime.json")
        acts_file = refs / f"{name}.balltime_actions.txt"
        if not acts_file.exists():
            continue
        alignment = json.loads(align.read_text())
        truth = np.array([a.t for a in read_actions(acts_file.read_text(), alignment)])
        best: tuple[float, Path | None] = (0.0, None)
        for v in videos:
            found = np.array(
                [t["t"] for t in json.loads((v / "touches.json").read_text())["touches"]]
            )
            ut, _ = match(truth, found, TOL)
            f1 = 2 * len(ut) / (len(truth) + len(found)) if len(truth) + len(found) else 0.0
            if f1 > best[0]:
                best = (f1, v)
        if best[1] is not None and best[0] >= 0.3:  # a real pairing, not chance agreement
            out.append((best[1], name, best[0]))
    return out


def _spec(video: Path, name: str, refs: Path) -> dict[str, Any]:
    """vball_ml.actions manifest entry for a paired video (rallies from the reference)."""
    alignment = json.loads((refs / f"{name}.balltime.json").read_text())
    rallies = [[float(r["start"]), float(r["end"])] for r in alignment]
    return {
        "name": name,
        "ball": str(video / "ball.json"),
        "players": str(video / "players.json"),
        "rallies": sorted(rallies),
        "actions": str(refs / f"{name}.balltime_actions.txt"),
        "alignment": alignment,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--refs", type=Path, default=Path("ml/references"))
    ap.add_argument("--json", type=Path, help="also write the results here")
    ap.add_argument(
        "--types",
        choices=("stored", "bundled", "held-out"),
        default="held-out",
        help="action types: as the worker stored them; re-typed with the bundled model (what the "
        "site shows, but in-sample for matches it was trained on); or re-typed with a model "
        "trained on the other paired matches only (honest)",
    )
    args = ap.parse_args()
    results = {}
    paired = pair_videos(args.data, args.refs)
    specs = {name: _spec(video, name, args.refs) for video, name, _ in paired}
    loaded = {name: load(s) for name, s in specs.items()} if args.types == "held-out" else {}
    for video, name, f1 in paired:
        alignment = json.loads((args.refs / f"{name}.balltime.json").read_text())
        actions = read_actions((args.refs / f"{name}.balltime_actions.txt").read_text(), alignment)
        model: ActionModel | None = None
        if args.types == "bundled":
            model = default_model()
        elif args.types == "held-out":
            rest = [m for n, m in loaded.items() if n != name]
            model = fit(
                np.concatenate([m["feats"] for m in rest]),
                [lab for m in rest for lab in m["labels"]],
                [s for m in rest for s in m["sequences"]],
                [m["name"] for m in rest],
            )
        r = evaluate(video, actions, alignment, model)
        results[name] = r | {"video": video.name}
        t = r["touches"]
        print(f"\n== {name} (video {video.name[:8]}, pairing F1 {f1:.2f})")
        print(
            f"touches   F1 {t['f1']:.2f}  precision {t['precision']:.2f}  recall {t['recall']:.2f}"
            f"  ({t['ours']} ours / {t['balltime']} Balltime)"
        )
        print(f"types     right {pct(*r['types'])} of matched touches")
        sd = r["serve_direction"]
        print(
            f"serve direction: {sd['up_side'] or 'not worked out'} side's serves go up the frame"
            f" (server votes {sd['votes'][0]} agree / {sd['votes'][1]} disagree)"
        )
        s, tm = r["serve_side"], r["team"]
        if s["with_reference"]:
            print(
                f"serve side decided {pct(s['we_decided'], s['with_reference'])}, "
                f"right {pct(s['right'], s['we_decided'])} of decided"
            )
            print(
                f"team      decided {pct(tm['we_decided'], tm['with_reference'])}, "
                f"right {pct(tm['right'], tm['we_decided'])} of decided"
            )
            print("ball at a player (per-player rule, step 1):")
            for team, c in r["ball_at_player"].items():
                total = sum(c.values())
                print(
                    f"  Balltime {'us' if team == 'near' else 'opponent'} ({total}): "
                    + ", ".join(f"{k} {pct(v, total)}" for k, v in sorted(c.items()))
                )
            print("counts ours / Balltime:")
            for team, kinds in (r["counts"] or {}).items():
                print(
                    f"  {'us  ' if team == 'near' else 'them'} "
                    + "  ".join(f"{k} {a}/{b}" for k, (a, b) in kinds.items())
                )
        else:
            print("(this reference doesn't say who touched: no team / serve-side check)")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
