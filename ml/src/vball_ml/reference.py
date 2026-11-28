"""Rallies of a reference cut (e.g. Balltime's condensed export) in the original video's time.

Every 2 s window of the cut is matched against the original by tiny greyscale fingerprints
(32x18 at 5 fps). Inside one rally the offset (original time - cut time) is constant; it jumps
at every cut, so runs of constant offset are the rallies. Works against the 720p playback copy
too (fingerprints are resolution independent). Measured: 45/45 and 46/46 rallies on two matches
with Balltime's own lists, median 0.2 s start / 0.6 s end difference.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import numpy.typing as npt

from vball_ml.features import tool

W, H, FPS = 32, 18, 5
WIN = 2 * FPS  # frames per matching window
MIN_LEN_S = 2.0
# Balltime pads each rally in its export relative to its own rally list (start, end), measured
# on HJSC G2S1 and confirmed without retuning on TFC Dino/Carlos.
BALLTIME_PAD = (-0.4, 2.8)

F32 = npt.NDArray[np.float32]


def fingerprints(path: Path | str) -> F32:
    raw = subprocess.run(  # noqa: S603
        [
            tool("ffmpeg"),
            "-v",
            "error",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"fps={FPS},scale={W}:{H}:flags=area,format=gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    x = np.frombuffer(raw, np.uint8).reshape(-1, W * H).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    x /= x.std(1, keepdims=True) + 1e-6
    return x


def window_offsets(src: F32, cut: F32) -> tuple[npt.NDArray[np.int64], F32]:
    """Best source offset (frames) and its score for the window starting at each cut frame."""
    m = cut @ src.T / cut.shape[1]  # [cut, source] per-frame correlation
    n_c, n_s = m.shape[0] - WIN + 1, m.shape[1] - WIN + 1
    acc = np.zeros((n_c, n_s), np.float32)
    for k in range(WIN):
        acc += m[k : k + n_c, k : k + n_s]
    acc /= WIN
    best = acc.argmax(1)
    return best - np.arange(n_c), acc[np.arange(n_c), best]


def segments(
    offset: npt.NDArray[np.int64], score: F32, pad: tuple[float, float] = (0.0, 0.0)
) -> list[dict[str, float]]:
    """Runs of constant offset. Each cut frame takes the offset of the window centred on it;
    windows straddling a cut give 1-2 s blips of a wrong offset, which are dropped (a real clip
    is longer). ``pad`` trims the clip edges (see BALLTIME_PAD)."""
    half = WIN // 2
    n = len(offset) + WIN - 1
    idx = np.clip(np.arange(n) - half, 0, len(offset) - 1)
    off, sc = offset[idx], score[idx]
    runs: list[list[int]] = []  # [first frame, last frame, offset]
    for f in range(n):
        if runs and abs(int(off[f]) - runs[-1][2]) <= 2:
            runs[-1][1] = f
        else:
            runs.append([f, f, int(off[f])])
    runs = [r for r in runs if (r[1] - r[0] + 1) / FPS >= MIN_LEN_S]
    merged: list[list[int]] = []  # neighbours that share an offset (a blip removed between)
    for r in runs:
        if merged and abs(r[2] - merged[-1][2]) <= 2:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    out: list[dict[str, float]] = []
    for a, b, o in merged:
        c0, c1 = a / FPS + pad[0], (b + 1) / FPS - pad[1]
        if c1 - c0 < MIN_LEN_S:
            continue
        out.append(
            {
                "rally": len(out) + 1,
                "cut_start": round(c0, 1),
                "cut_end": round(c1, 1),
                "start": round(c0 + o / FPS, 1),
                "end": round(c1 + o / FPS, 1),
                "match": round(float(sc[a : b + 1].mean()), 3),
            }
        )
    return out


def align_cut(
    original: Path | str, cut: Path | str, pad: tuple[float, float] = BALLTIME_PAD
) -> list[dict[str, float]]:
    """Reference rallies (original-video seconds) from a condensed cut of that video."""
    off, sc = window_offsets(fingerprints(original), fingerprints(cut))
    return segments(off, sc, pad)
