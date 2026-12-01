"""Self-training the ball detector (WASB) on our own gyms, with no hand labels.

1. Track a match with the current weights; link the candidates into one flight path per rally
   (Viterbi + court prior) and fill short gaps and lost arc peaks (``ball.best_path``).
2. Those positions, inside the rally times from the match's reference cut, are pseudo-labels:
   frames where the path has the ball are supervised (ball there, nowhere else in the frame);
   rally frames without a path position are left out (the ball may be there unseen); dead time
   is left out (warm-up balls).
3. Fine-tune WASB on clips of 3 frames from those rallies, tile by tile, as the tracker sees
   them (512x288 tiles of a 1024x576 decode). Arc-filled peaks teach it the ball against the
   ceiling, where the pretrained model rarely fires.
4. Judge on matches from a gym not used in training (``compare``): independent evidence only,
   i.e. the new detector *detecting* the ball where the old path was only filled in by physics,
   keeping the old confident detections, and not adding far-court jumps.
"""

from __future__ import annotations

import itertools
import json
import math
import subprocess
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from vball_ml.ball import FPS, MEAN, STD, TILE, H, W, best_path
from vball_ml.ball_link import ASPECT, court_prior, link
from vball_ml.features import tool

F32 = npt.NDArray[np.float32]
GYMS = {  # match name (ml/references/<name>.balltime.json) -> gym
    "hjsc_adam_vs_bigchillin_g2s1": "hjsc",
    "hjsc_adam_vs_bigchillin_g2s2": "hjsc",
    "hjsc_adam_vs_caspian_g2s1": "hjsc",
    "tfc_dino_vs_carlos_t2_g1s1": "tfc",
    "tfc_dino_vs_harryxu_seeding_g2s2": "tfc",
    "tfc_playoffs_t2_finals_s2": "tfc",
}
HIGH = 0.25  # "high ball": top quarter of the frame, where the pretrained model struggles
RADIUS = 2.5  # target disk radius in output pixels (WASB's binary_fixed_size heatmap)


def rallies_of(references: Path, name: str) -> list[tuple[float, float]]:
    rows = json.loads((references / f"{name}.balltime.json").read_text(encoding="utf-8"))
    return [(float(r["start"]), float(r["end"])) for r in rows]


def in_rallies(n: int, fps: float, rallies: Sequence[tuple[float, float]]) -> npt.NDArray[np.bool_]:
    t = np.arange(n) / fps
    m = np.zeros(n, bool)
    for a, b in rallies:
        m |= (t >= a) & (t <= b)
    return m


def pseudo_labels(
    cands: F32, fps: float, rallies: Sequence[tuple[float, float]]
) -> tuple[F32, F32, npt.NDArray[np.int8]]:
    """Per frame: x, y (normalised, NaN = unlabelled) and kind (0 none, 1 detected, 2 filled)."""
    x, y = best_path(cands, fps, list(rallies))
    det_x, _ = link(cands, court_prior(cands, fps, rallies))
    keep = in_rallies(len(x), fps, rallies) & ~np.isnan(x)
    kind = np.zeros(len(x), np.int8)
    kind[keep] = np.where(np.isnan(det_x[keep]), 2, 1)
    x = np.where(keep, x, np.nan).astype(np.float32)
    y = np.where(keep, y, np.nan).astype(np.float32)
    return x, y, kind


def _frames(video: Path | str) -> Iterator[np.ndarray]:
    """Frames at FPS, 1024x576 RGB, exactly as the tracker decodes them."""
    fw, fh = W * TILE, H * TILE
    proc = subprocess.Popen(  # noqa: S603
        [
            tool("ffmpeg"), "-v", "error", "-i", str(video), "-an",
            "-vf", f"fps={FPS:g},scale={fw}:{fh}:flags=area",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    assert proc.stdout is not None
    size = fw * fh * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(fh, fw, 3)
    proc.wait()


def dump_clips(
    video: Path | str,
    x: F32,
    y: F32,
    kind: npt.NDArray[np.int8],
    out: Path,
    easy_every: int = 3,
    quality: int = 90,
) -> dict[str, int]:
    """Save the 3-frame clips that have labels (JPEG) with their labels to one .npz.
    Every clip with a high or filled-in ball is kept (the hard cases), 1 in ``easy_every`` of
    the rest."""
    import cv2

    n = len(x)
    jpgs: list[bytes] = []
    labels: list[np.ndarray] = []
    clip: list[np.ndarray] = []
    n_easy = 0
    for i, frame in enumerate(_frames(video)):
        if i >= n - n % 3:
            break
        clip.append(frame)
        if len(clip) < 3:
            continue
        frames, clip = clip, []
        s = slice(i - 2, i + 1)
        if not (kind[s] > 0).any():
            continue
        hard = bool(((kind[s] == 2) | ((kind[s] > 0) & (y[s] < HIGH))).any())
        if not hard:
            n_easy += 1
            if n_easy % easy_every:
                continue
        for f in frames:
            ok, enc = cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
            assert ok
            jpgs.append(enc.tobytes())
        labels.append(np.stack([x[s], y[s], kind[s].astype(np.float32)], 1))  # [3, 3]
    offsets = np.cumsum([0] + [len(j) for j in jpgs]).astype(np.int64)
    np.savez(
        out,
        data=np.frombuffer(b"".join(jpgs), np.uint8),
        offsets=offsets,
        labels=np.stack(labels).astype(np.float32),
    )
    lab = np.stack(labels)
    return {
        "clips": len(labels),
        "frames_labelled": int((lab[..., 2] > 0).sum()),
        "frames_filled": int((lab[..., 2] == 2).sum()),
        "frames_high": int(((lab[..., 2] > 0) & (lab[..., 1] < HIGH)).sum()),
        "mb": int(offsets[-1] // 1_000_000),
    }


class ClipTiles(torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Random 512x288 tiles of labelled clips: (input [9,H,W] uint8, target [3,H,W], mask [3]).
    Most samples are tiles that contain the ball; the rest are anywhere in the frame (negatives
    for other balls, heads, lights)."""

    def __init__(self, files: Sequence[Path], samples: int, p_ball: float = 0.75) -> None:
        self.parts = [dict(np.load(f)) for f in files]
        self.index = [(p, i) for p, d in enumerate(self.parts) for i in range(len(d["labels"]))]
        # weight hard clips (filled / high ball) x3
        w = []
        for p, i in self.index:
            lab = self.parts[p]["labels"][i]
            hard = ((lab[:, 2] == 2) | ((lab[:, 2] > 0) & (lab[:, 1] < HIGH))).any()
            w.append(3.0 if hard else 1.0)
        self.weights = np.array(w) / np.sum(w)
        self.samples = samples
        self.p_ball = p_ball

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        import cv2

        rng = np.random.default_rng((k * 7919 + torch.initial_seed()) % 2**32)
        p, i = self.index[int(rng.choice(len(self.index), p=self.weights))]
        d = self.parts[p]
        lab = d["labels"][i].copy()  # [3, (x, y, kind)]
        frames = []
        for f in range(3):
            a, b = d["offsets"][3 * i + f], d["offsets"][3 * i + f + 1]
            frames.append(np.asarray(cv2.imdecode(d["data"][a:b], cv2.IMREAD_COLOR))[..., ::-1])
        clip = np.stack(frames)  # [3, fh, fw, 3] RGB
        fh, fw = clip.shape[1:3]
        if rng.random() < 0.5:  # mirror
            clip = clip[:, :, ::-1]
            lab[:, 0] = 1 - lab[:, 0]
        px, py = lab[:, 0] * fw, lab[:, 1] * fh
        seen = lab[:, 2] > 0
        if seen.any() and rng.random() < self.p_ball:
            j = int(rng.choice(np.flatnonzero(seen)))
            ox = int(np.clip(px[j] - rng.uniform(24, W - 24), 0, fw - W))
            oy = int(np.clip(py[j] - rng.uniform(24, H - 24), 0, fh - H))
        else:
            ox, oy = int(rng.integers(0, fw - W + 1)), int(rng.integers(0, fh - H + 1))
        tile: npt.NDArray[Any] = clip[:, oy : oy + H, ox : ox + W]
        if rng.random() < 0.8:  # brightness / contrast jitter, same for the 3 frames
            g, b = rng.uniform(0.75, 1.25), rng.uniform(-20, 20)
            tile = np.clip(tile.astype(np.float32) * g + b, 0, 255).astype(np.uint8)
        target = np.zeros((3, H, W), np.float32)
        yy, xx = np.mgrid[0:H, 0:W]
        for f in range(3):
            if seen[f]:
                target[f] = ((xx - (px[f] - ox)) ** 2 + (yy - (py[f] - oy)) ** 2) <= RADIUS**2
        inp = np.ascontiguousarray(tile.transpose(0, 3, 1, 2).reshape(9, H, W))
        return (
            torch.from_numpy(inp),
            torch.from_numpy(target),
            torch.from_numpy(seen.astype(np.float32)),
        )


def wbce(prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """WASB's weighted BCE (focal, gamma 2) per frame, averaged over labelled frames."""
    p = prob.clamp(1e-6, 1 - 1e-6)
    loss = -(((1 - p) ** 2) * target * torch.log(p) + (p**2) * (1 - target) * torch.log(1 - p))
    per_frame = loss.mean((-1, -2))  # [B, 3]
    return (per_frame * mask).sum() / mask.sum().clamp(min=1)


def finetune(
    net: torch.nn.Module,
    files: Sequence[Path],
    steps: int = 3000,
    batch: int = 16,
    lr: float = 1e-4,
    workers: int = 6,
    on_log: Callable[[str], None] = print,
) -> torch.nn.Module:
    device = next(net.parameters()).device
    data = ClipTiles(files, samples=steps * batch)
    loader = torch.utils.data.DataLoader(
        data, batch_size=batch, num_workers=workers, persistent_workers=workers > 0
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    mean = torch.tensor(MEAN, device=device).repeat(3).view(1, 9, 1, 1)
    std = torch.tensor(STD, device=device).repeat(3).view(1, 9, 1, 1)
    net.train()
    running = 0.0
    for step, (inp, target, mask) in enumerate(loader):
        inp = (inp.to(device).float() / 255.0 - mean) / std
        target, mask = target.to(device), mask.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = net(inp)[0]
        loss = wbce(logits.float().sigmoid(), target, mask)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        running = 0.98 * running + 0.02 * loss.item() if step else loss.item()
        if step % 250 == 0 or step == steps - 1:
            on_log(f"step {step} loss {running:.5f}")
    return net.eval()


def _near(cands: F32, x: F32, y: F32, r: float) -> npt.NDArray[np.bool_]:
    """Per frame: some candidate within r (frame-width units) of (x, y)."""
    dx = (cands[..., 0] - x[:, None]) * ASPECT
    dy = cands[..., 1] - y[:, None]
    d = np.hypot(dx, dy) / ASPECT
    return np.nan_to_num(d, nan=np.inf).min(1) <= r


def compare(
    base: F32, new: F32, fps: float, rallies: Sequence[tuple[float, float]]
) -> dict[str, float]:
    """Old vs new detector on one held-out match (candidates [n, K, 3] from each).

    * arc_confirmed: of rally frames where the old path was only *filled in* (gap/arc), the
      share where the new detector actually detects the ball there (higher = better recall
      on the hard frames; evidence independent of the fill).
    * anchors_kept: of the old confident detections on the path (score >= 0.8), the share the
      new detector still finds (guards against forgetting).
    * coverage / coverage_high: share of rally frames with a path position (all / top quarter
      of the frame, as a share of rally frames).
    * jumps: per 1000 rally frames, path moves of > 0.15 frame widths within 3 frames
      (a real ball can't; these are switches to another ball)."""
    n = min(len(base), len(new))
    base, new = base[:n], new[:n]
    rally = in_rallies(n, fps, rallies)
    out: dict[str, float] = {}
    bx, by, bk = pseudo_labels(base, fps, rallies)
    filled = bk == 2
    out["arc_frames"] = int(filled.sum())
    out["arc_confirmed"] = (
        float(_near(new[filled], bx[filled], by[filled], 0.015).mean())
        if filled.any()
        else math.nan
    )
    lx, ly = link(base, court_prior(base, fps, rallies))
    score = np.full(n, np.nan, np.float32)
    on = ~np.isnan(lx)
    hit = (base[on, :, 0] == lx[on, None]) & (base[on, :, 1] == ly[on, None])
    score[on] = np.where(hit, base[on, :, 2], -1).max(1)
    anchors = rally & (score >= 0.8)
    out["anchors"] = int(anchors.sum())
    out["anchors_kept"] = float(_near(new[anchors], lx[anchors], ly[anchors], 0.01).mean())
    for tag, c in (("base", base), ("new", new)):
        x, y = best_path(c, fps, list(rallies))
        seen = rally & ~np.isnan(x)
        out[f"coverage_{tag}"] = float(seen.sum() / rally.sum())
        out[f"coverage_high_{tag}"] = float((seen & (y < HIGH)).sum() / rally.sum())
        j = 0
        idx = np.flatnonzero(seen)
        for a, b in itertools.pairwise(idx):
            if b - a <= 3 and math.hypot((x[b] - x[a]) * ASPECT, y[b] - y[a]) / ASPECT > 0.15:
                j += 1
        out[f"jumps_{tag}"] = 1000.0 * j / rally.sum()
        out[f"raw_high_{tag}"] = float(
            ((c[..., 2] > 0.5) & (c[..., 1] < HIGH)).any(1)[rally].mean()
        )
    return out


def contact_sheet(
    video: Path | str,
    base: F32,
    new: F32,
    fps: float,
    rallies: Sequence[tuple[float, float]],
    out: Path,
    n: int = 24,
    seed: int = 0,
) -> int:
    """Crops around new-path detections high in the frame that the old path didn't have, for a
    quick visual check that they really are the ball. Returns the number of such frames."""
    import cv2

    nx, ny, nk = pseudo_labels(new, fps, rallies)
    bx, _, _ = pseudo_labels(base, fps, rallies)
    pick = np.flatnonzero((nk == 1) & (ny < HIGH) & np.isnan(bx))
    total = len(pick)
    if total == 0:
        return 0
    pick = np.sort(np.random.default_rng(seed).choice(pick, min(n, total), replace=False))
    tiles: list[npt.NDArray[Any]] = []
    fw, fh = W * TILE, H * TILE
    c = 64
    for i in pick:
        raw = subprocess.run(  # noqa: S603
            [
                tool("ffmpeg"), "-v", "error", "-ss", f"{i / fps:.3f}", "-i", str(video),
                "-frames:v", "1", "-vf", f"scale={fw}:{fh}:flags=area",
                "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
            ],
            capture_output=True, check=True,
        ).stdout  # fmt: skip
        img: npt.NDArray[Any] = np.frombuffer(raw, np.uint8).reshape(fh, fw, 3).copy()
        px, py = int(nx[i] * fw), int(ny[i] * fh)
        img = cv2.copyMakeBorder(img, c, c, c, c, cv2.BORDER_CONSTANT)
        crop = img[py : py + 2 * c, px : px + 2 * c].copy()
        cv2.circle(crop, (c, c), 9, (0, 0, 255), 1)
        crop = cv2.resize(crop, (2 * c * 2, 2 * c * 2), interpolation=cv2.INTER_NEAREST)
        label = f"{i / fps:.1f}s"
        cv2.putText(crop, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(crop)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[r : r + 6], 1) for r in range(0, len(tiles), 6)]
    cv2.imwrite(str(out), np.concatenate(rows, 0))
    return total


def save_weights(net: torch.nn.Module, path: Path) -> None:
    torch.save({"model_state_dict": net.state_dict()}, str(path))
