"""Find the rallies in a reference cut (e.g. a Balltime export) without its rally list.

Usage: python segment_reference_cut.py ORIGINAL.mp4 CUT.mp4 OUT.json [--check REF.json]

Every 2 s window of the cut is matched against the original by frame fingerprints (the same
32x18 grey fingerprints as align_reference_cut.py). Inside one rally the offset
(source time - cut time) is constant; it jumps at every cut. Runs of constant offset are the
rallies, written in original-video seconds in the same format as align_reference_cut.py.
--check scores the result against an existing reference (one-to-one, tIoU >= 0.5).
"""

import argparse
import json

import numpy as np

from vball_ml.reference import BALLTIME_PAD, fingerprints, segments, window_offsets


def f1(ours: list[tuple[float, float]], ref: list[tuple[float, float]]) -> float:
    def tiou(x: tuple[float, float], y: tuple[float, float]) -> float:
        inter = max(0.0, min(x[1], y[1]) - max(x[0], y[0]))
        return inter / (max(x[1], y[1]) - min(x[0], y[0]))

    pairs = sorted(((tiou(o, r), i, j) for i, o in enumerate(ours) for j, r in enumerate(ref)))
    used_o, used_r = set(), set()
    for v, i, j in reversed(pairs):
        if v >= 0.5 and i not in used_o and j not in used_r:
            used_o.add(i)
            used_r.add(j)
    m = len(used_o)
    return 2 * m / (len(ours) + len(ref)) if ours or ref else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("original")
    ap.add_argument("cut")
    ap.add_argument("out")
    ap.add_argument("--check")
    # Default: Balltime export padding, measured on HJSC G2S1, confirmed on TFC Dino/Carlos.
    ap.add_argument(
        "--pad", default=",".join(map(str, BALLTIME_PAD)), help="trim at clip start,end (s)"
    )
    a = ap.parse_args()
    S, C = fingerprints(a.original), fingerprints(a.cut)
    print("frames: source", len(S), "cut", len(C))
    off, score = window_offsets(S, C)
    pad = tuple(float(v) for v in a.pad.split(","))
    res = segments(off, score, pad)  # type: ignore[arg-type]
    mono = all(res[i]["start"] > res[i - 1]["start"] for i in range(1, len(res)))
    print(f"{len(res)} rallies | monotonic: {mono} | weakest match {min(r['match'] for r in res)}")
    json.dump(res, open(a.out, "w"), indent=1)
    if a.check:
        ref = json.load(open(a.check))
        r = [(x["start"], x["end"]) for x in ref]
        o = [(x["start"], x["end"]) for x in res]
        starts = [min(abs(x[0] - y[0]) for y in r) for x in o]
        ends = [min(abs(x[1] - y[1]) for y in r) for x in o]
        sd = [x[0] - min(r, key=lambda y: abs(y[0] - x[0]))[0] for x in o]
        ed = [x[1] - min(r, key=lambda y: abs(y[1] - x[1]))[1] for x in o]
        print(f"signed median start/end diff {np.median(sd):+.1f}/{np.median(ed):+.1f} s")
        print(
            f"vs {a.check}: {len(o)} vs {len(r)} rallies, F1@0.5 {f1(o, r):.3f}, "
            f"median start/end diff {np.median(starts):.1f}/{np.median(ends):.1f} s"
        )


if __name__ == "__main__":
    main()
