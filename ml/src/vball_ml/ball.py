"""Ball tracking with WASB (an HRNet that reads 3 consecutive frames and outputs a ball heatmap
for each), run on overlapping tiles of the full-resolution frame.

Measured on HJSC indoor footage (corner camera, 1080p): the ball found in 19% of rally frames
on the whole frame at WASB's 512x288 input, 42% on 6 tiles of a 1024x576 decode (the ball is
twice as large to the model). Pretrained weights (indoor volleyball) from the WASB authors;
see vball_ml/third_party/wasb_hrnet.py for code source and license.

Output per frame (at ``fps``): ball centre in normalised frame coordinates (NaN = not seen)
and the heatmap score.
"""

from __future__ import annotations

import itertools
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from vball_ml.features import tool

F32 = npt.NDArray[np.float32]
W, H = 512, 288  # WASB input
TILE = 2  # decode at 2x WASB's input (1024x576) and cover it with 2 rows x 3 columns of tiles
FPS = 30.0
THRESHOLD = 0.5
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
VERSION = "wasb-volleyball-tiled6-30fps-v1"


class _Cfg(dict):  # type: ignore[type-arg]
    """WASB's model code reads its config both as cfg['KEY'] and cfg.KEY."""

    def __getattr__(self, name: str) -> Any:
        return self[name]


def _cfg(d: Any) -> Any:
    if isinstance(d, dict):
        return _Cfg({k: _cfg(v) for k, v in d.items()})
    return d


# src/configs/model/wasb.yaml of WASB-SBDT
WASB_CFG = _cfg(
    {
        "name": "hrnet",
        "frames_in": 3,
        "frames_out": 3,
        "inp_height": H,
        "inp_width": W,
        "out_height": H,
        "out_width": W,
        "rgb_diff": False,
        "out_scales": [0],
        "MODEL": {
            "EXTRA": {
                "FINAL_CONV_KERNEL": 1,
                "PRETRAINED_LAYERS": ["*"],
                "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
                "STAGE1": {
                    "NUM_MODULES": 1,
                    "NUM_BRANCHES": 1,
                    "BLOCK": "BOTTLENECK",
                    "NUM_BLOCKS": [1],
                    "NUM_CHANNELS": [32],
                    "FUSE_METHOD": "SUM",
                },
                "STAGE2": {
                    "NUM_MODULES": 1,
                    "NUM_BRANCHES": 2,
                    "BLOCK": "BASIC",
                    "NUM_BLOCKS": [2, 2],
                    "NUM_CHANNELS": [16, 32],
                    "FUSE_METHOD": "SUM",
                },
                "STAGE3": {
                    "NUM_MODULES": 1,
                    "NUM_BRANCHES": 3,
                    "BLOCK": "BASIC",
                    "NUM_BLOCKS": [2, 2, 2],
                    "NUM_CHANNELS": [16, 32, 64],
                    "FUSE_METHOD": "SUM",
                },
                "STAGE4": {
                    "NUM_MODULES": 1,
                    "NUM_BRANCHES": 4,
                    "BLOCK": "BASIC",
                    "NUM_BLOCKS": [2, 2, 2, 2],
                    "NUM_CHANNELS": [16, 32, 64, 128],
                    "FUSE_METHOD": "SUM",
                },
                "DECONV": {"NUM_DECONVS": 0, "KERNEL_SIZE": [], "NUM_BASIC_BLOCKS": 2},
            },
            "INIT_WEIGHTS": True,
        },
    }
)


def load_wasb(weights: Path | str, device: str | None = None) -> torch.nn.Module:
    from vball_ml.third_party.wasb_hrnet import HRNet

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = HRNet(WASB_CFG)
    state = torch.load(str(weights), map_location="cpu", weights_only=False)
    net.load_state_dict(state["model_state_dict"])
    return net.eval().to(device)


def _tiles() -> list[tuple[int, int]]:
    fw, fh = W * TILE, H * TILE
    return [(ox, oy) for oy in (0, fh - H) for ox in (0, (fw - W) // 2, fw - W)]


def track(
    video: Path | str,
    net: torch.nn.Module,
    batch: int = 8,  # clips per pass (x6 tiles); runs in its own job, without DINOv2 on the GPU
    on_progress: Callable[[float], None] | None = None,
    expected_frames: int | None = None,
) -> dict[str, Any]:
    """Ball position per frame at FPS. Returns {fps, x, y, score} (x/y normalised, NaN = none)."""
    device = next(net.parameters()).device
    if device.type == "cuda":
        torch.cuda.empty_cache()  # release what the rally model left cached
    fw, fh = W * TILE, H * TILE
    offs = _tiles()
    proc = subprocess.Popen(  # noqa: S603
        [
            tool("ffmpeg"), "-v", "error", "-i", str(video), "-an",
            "-vf", f"fps={FPS:g},scale={fw}:{fh}:flags=area",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    assert proc.stdout is not None
    frame_bytes = fw * fh * 3
    xs: list[float] = []
    ys: list[float] = []
    scores: list[float] = []
    mean = torch.tensor(MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 1, 3, 1, 1)

    def run(clips: list[np.ndarray]) -> None:
        # clips: [n, 3, fh, fw, 3] uint8 -> tiles [n * T, 9, H, W] normalised
        c = torch.from_numpy(np.stack(clips)).to(device)
        c = c.permute(0, 1, 4, 2, 3).float() / 255.0  # [n, 3f, 3c, fh, fw]
        c = (c - mean) / std
        tiles = torch.stack([c[..., oy : oy + H, ox : ox + W] for ox, oy in offs], 1)
        n, t = tiles.shape[:2]
        half = device.type == "cuda"  # fp16 on the GPU: ~2x faster, same detections in practice
        with torch.inference_mode(), torch.autocast("cuda", enabled=half):
            out = net(tiles.reshape(n * t, 9, H, W))[0].float()
        hm = out.sigmoid().reshape(n, t, 3, H * W)
        best, idx = hm.max(-1)  # [n, t, 3]
        tile = best.argmax(1)  # [n, 3]
        for i in range(n):
            for k in range(3):
                ti = int(tile[i, k])
                score = float(best[i, ti, k])
                j = int(idx[i, ti, k])
                ox, oy = offs[ti]
                scores.append(score)
                if score > THRESHOLD:
                    xs.append((j % W + ox) / fw)
                    ys.append((j // W + oy) / fh)
                else:
                    xs.append(float("nan"))
                    ys.append(float("nan"))

    pending: list[np.ndarray] = []
    n_frames = 0
    while True:
        buf = proc.stdout.read(frame_bytes * 3)
        got = len(buf) // frame_bytes
        if got == 0:
            break
        frames = np.frombuffer(buf[: got * frame_bytes], np.uint8).reshape(got, fh, fw, 3)
        if got < 3:  # pad the last clip with its final frame; extra outputs are dropped below
            frames = np.concatenate([frames, np.repeat(frames[-1:], 3 - got, 0)])
        pending.append(frames)
        n_frames += got
        if len(pending) == batch:
            run(pending)
            pending = []
            if on_progress and expected_frames:
                on_progress(min(1.0, n_frames / expected_frames))
    if pending:
        run(pending)
    proc.wait()
    n = n_frames
    x, y = fill_gaps(np.array(xs[:n], np.float32), np.array(ys[:n], np.float32))
    return {"fps": FPS, "x": x, "y": y, "score": np.array(scores[:n], np.float32)}


def fill_gaps(x: F32, y: F32, max_gap: int = 6, max_step: float = 0.06) -> tuple[F32, F32]:
    """Fill short runs of missing frames (<= max_gap) by straight lines between the detections
    on either side, when the ball moved plausibly little per frame (<= max_step of the frame
    width). Longer gaps stay missing."""
    x, y = x.copy(), y.copy()
    seen = np.flatnonzero(~np.isnan(x))
    for a, b in itertools.pairwise(seen):
        gap = b - a - 1
        if gap == 0 or gap > max_gap:
            continue
        step = float(np.hypot(x[b] - x[a], y[b] - y[a])) / (gap + 1)
        if step > max_step:
            continue
        f = np.arange(1, gap + 1, dtype=np.float32) / (gap + 1)
        x[a + 1 : b] = x[a] + (x[b] - x[a]) * f
        y[a + 1 : b] = y[a] + (y[b] - y[a]) * f
    return x, y


def to_json(t: dict[str, Any]) -> dict[str, Any]:
    """Compact form for the web player: positions in thousandths of the frame (null = none)."""

    def q(a: F32) -> list[int | None]:
        return [None if np.isnan(v) else round(float(v) * 1000) for v in a]

    return {"version": VERSION, "fps": t["fps"], "x": q(t["x"]), "y": q(t["y"])}
