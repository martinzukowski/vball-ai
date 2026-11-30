"""Our team's players (the near side of the net), found without labels.

Detection (RF-DETR, COCO "person") and tracking (ByteTrack) give person tracks. Per video:

1. Bystanders: tracks that barely move during rallies (bench, scorer, spectators) are dropped.
2. The net: a straight line on the floor is a straight line on screen. It's chosen so that the
   near side holds about 6 moving people per rally frame (6s volleyball) and stands lower in the
   frame than the other side (the owner's team is always nearer the camera).
3. Sides per track: players don't cross the net during a set, so each track gets one side by
   majority vote over its frames instead of a frame-by-frame call (people standing at the net
   are otherwise ambiguous).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

PLAYERS_PER_SIDE = 6
F32 = npt.NDArray[np.float32]


@dataclass
class Detections:
    """One row per person box: frame index, track id (-1 = unconfirmed), box x0 y0 x1 y1 as
    fractions of the frame."""

    frame: npt.NDArray[np.int64]
    track: npt.NDArray[np.int64]
    box: F32  # [n, 4]

    @property
    def foot(self) -> F32:
        return np.stack([(self.box[:, 0] + self.box[:, 2]) / 2, self.box[:, 3]], 1)

    @property
    def height(self) -> F32:
        return self.box[:, 3] - self.box[:, 1]


def in_rallies(
    frame: npt.NDArray[np.int64], fps: float, rallies: Sequence[tuple[float, float]]
) -> npt.NDArray[np.bool_]:
    t = frame / fps
    m = np.zeros(len(frame), bool)
    for a, b in rallies:
        m |= (t >= a) & (t <= b)
    return m


def movers(d: Detections, rally: npt.NDArray[np.bool_], fps: float) -> npt.NDArray[np.bool_]:
    """False for tracks that barely move during rallies relative to their size (bystanders)."""
    keep = np.ones(len(d.frame), bool)
    foot, h = d.foot, d.height
    spots: list[tuple[F32, float]] = []  # where bystanders stand (median foot, height)
    for k in np.unique(d.track):
        if k < 0:
            continue
        m = (d.track == k) & rally
        if m.sum() < 5:
            continue
        speed = np.hypot(*np.diff(foot[m], axis=0).T).sum() / (m.sum() / fps)
        if speed / float(np.median(h[m])) < 0.15:
            keep[d.track == k] = False
            spots.append((np.median(foot[m], 0), float(np.median(h[m]))))
    # Unconfirmed detections (track -1) where a bystander sits are that bystander.
    loose = d.track < 0
    for spot, size in spots:
        near = np.hypot(*(foot - spot).T) < 0.5 * size
        keep[loose & near] = False
    return keep


def fit_net(
    d: Detections, active: npt.NDArray[np.bool_], lower_weight: float = 10.0
) -> tuple[float, float, float] | None:
    """(nx, ny, c): our side is nx*x + ny*y > c. Chosen so our side has ~6 active people per
    frame, preferring the side that stands lower in the frame (= closer to the camera, where
    the owner's team always is). Size alone isn't enough: on HJSC G2S2 it traded our back row
    (positions 5/6) for the opponents' players by the far post; preferring "lower" counted our
    back row as ours 0% -> 100% and those opponents 100% -> 1% (same for weights 5-20)."""
    foot = d.foot
    frames = np.unique(d.frame[active])
    if len(frames) == 0:
        return None
    best: tuple[float, float, float, float] | None = None
    for ang in np.radians(np.arange(0, 360, 2)):
        nx, ny = float(np.cos(ang)), float(np.sin(ang))
        s = nx * foot[:, 0] + ny * foot[:, 1]
        for c in np.quantile(s[active], np.linspace(0.05, 0.95, 61)):
            near = active & (s > c)
            far = active & ~near
            if near.sum() < 10 or far.sum() < 10:
                continue
            cnt = np.bincount(d.frame[near], minlength=int(d.frame.max()) + 1)[frames]
            lower = float(foot[near, 1].mean() - foot[far, 1].mean())
            cost = float(np.abs(cnt - PLAYERS_PER_SIDE).mean()) - lower_weight * lower
            if best is None or cost < best[0]:
                best = (cost, nx, ny, float(c))
    return None if best is None else best[1:]


def our_side(
    d: Detections, fps: float, rallies: Sequence[tuple[float, float]], min_frames: int = 15
) -> tuple[npt.NDArray[np.bool_], tuple[float, float, float] | None]:
    """Per detection: is it one of our (near-side) players? Plus the whole-video net line.

    The line is refitted for each rally (the camera may be re-aimed or zoomed during a match),
    falling back to the whole-video line for rallies too short to fit; each track then gets one
    side by majority vote."""
    rally = in_rallies(d.frame, fps, rallies)
    keep = movers(d, rally, fps)
    net = fit_net(d, keep & rally)
    if net is None:
        return np.zeros(len(d.frame), bool), None
    margin = np.full(len(d.frame), np.nan, np.float32)
    t = d.frame / fps
    for a, b in rallies:
        in_r = (t >= a) & (t <= b)
        line = net
        if len(np.unique(d.frame[in_r & keep])) >= min_frames:
            line = fit_net(d, in_r & keep) or net
        nx, ny, c = line
        margin[in_r] = nx * d.foot[in_r, 0] + ny * d.foot[in_r, 1] - c
    rest = np.isnan(margin)  # outside rallies: whole-video line
    nx, ny, c = net
    margin[rest] = nx * d.foot[rest, 0] + ny * d.foot[rest, 1] - c
    ours = keep & (margin > 0)
    for k in np.unique(d.track):  # one side per track: majority vote, weighted by distance
        if k < 0:
            continue
        m = (d.track == k) & keep
        if m.any():
            ours[m] = bool(np.sum(np.clip(margin[m], -0.05, 0.05)) > 0)
    return ours, net


FPS = 5.0  # player boxes per second (people move slower than the ball)
DETECT_THRESHOLD = 0.4
VERSION = "rfdetr-small-bytetrack-nearside-v3-reid"


def detect_and_track(
    video: str,
    rallies: Sequence[tuple[float, float]],
    weights: str,
    batch: int = 8,
    on_progress: object = None,
    appearance: Appearance | None = None,
) -> Detections:
    """Person boxes during rallies at FPS, tracked within each rally (a fresh tracker per rally,
    so track ids never span the dead time between rallies). With ``appearance``, also collects
    crops of each tracked person (for recognising who is who)."""
    import subprocess

    from rfdetr import RFDETRSmall
    from trackers import ByteTrackTracker

    from vball_ml.features import tool

    w, h = 1280, 720
    model = RFDETRSmall(pretrain_weights=weights)
    frames_out: list[int] = []
    tracks_out: list[int] = []
    boxes_out: list[list[float]] = []
    next_id = 0
    total = sum(b - a for a, b in rallies) or 1.0
    done = 0.0
    for a, b in rallies:
        raw = subprocess.run(  # noqa: S603
            [
                tool("ffmpeg"), "-v", "error", "-ss", f"{a:.2f}", "-t", f"{b - a:.2f}",
                "-i", video, "-an", "-vf", f"fps={FPS:g},scale={w}:{h}",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
            ],
            capture_output=True,
            check=True,
        ).stdout  # fmt: skip
        frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
        tracker = ByteTrackTracker()
        ids: dict[int, int] = {}
        for i0 in range(0, len(frames), batch):
            chunk = list(frames[i0 : i0 + batch])
            preds = model.predict(chunk, threshold=DETECT_THRESHOLD)
            preds = preds if isinstance(preds, list) else [preds]
            for j, raw_det in enumerate(preds):
                person: Any = raw_det[raw_det.class_id == 1]  # COCO class 1 = person
                det: Any = tracker.update(person)
                f = round(a * FPS) + i0 + j
                for box, tid in zip(det.xyxy, det.tracker_id, strict=True):
                    t = int(tid)
                    if t >= 0 and t not in ids:
                        ids[t] = next_id
                        next_id += 1
                    frames_out.append(f)
                    tracks_out.append(ids.get(t, -1))
                    boxes_out.append([box[0] / w, box[1] / h, box[2] / w, box[3] / h])
                    if appearance is not None and t >= 0:
                        appearance.add(ids[t], frames[i0 + j], box)
        done += b - a
        if callable(on_progress):
            on_progress(done / total)
    return Detections(
        np.array(frames_out, np.int64),
        np.array(tracks_out, np.int64),
        np.array(boxes_out, np.float32).reshape(-1, 4),
    )


def to_json(
    d: Detections, ours: npt.NDArray[np.bool_], net: tuple[float, float, float] | None
) -> dict[str, object]:
    """Compact form for the web player: per sampled frame, boxes in thousandths of the frame,
    then 1 for our players (0 for everyone else), then the track id (-1 = unconfirmed)."""
    frames: dict[str, list[list[int]]] = {}
    for f, box, o, t in zip(d.frame, d.box, ours, d.track, strict=True):
        frames.setdefault(str(int(f)), []).append(
            [*(round(float(v) * 1000) for v in box), int(o), int(t)]
        )
    return {"version": VERSION, "fps": FPS, "net": list(net) if net else None, "frames": frames}


@dataclass
class Appearance:
    """Crops of each tracked person: a few spread over the track (to describe how they look) and
    the biggest one (a photo for the name grid)."""

    per_track: int = 6
    crops: dict[int, list[npt.NDArray[np.uint8]]] = field(default_factory=dict)
    seen: dict[int, int] = field(default_factory=dict)
    photo: dict[int, tuple[float, npt.NDArray[np.uint8]]] = field(default_factory=dict)

    def add(self, track: int, frame: npt.NDArray[np.uint8], box: Any) -> None:
        x0, y0, x1, y1 = (int(v) for v in box)
        if x1 - x0 < 8 or y1 - y0 < 16:
            return
        crop = frame[max(0, y0) : y1, max(0, x0) : x1]
        n = self.seen.get(track, 0)
        self.seen[track] = n + 1
        if n % 2 == 0 and len(self.crops.setdefault(track, [])) < self.per_track:
            self.crops[track].append(_resize(crop, 112, 224))
        area = float((x1 - x0) * (y1 - y0))
        if track not in self.photo or area > self.photo[track][0]:
            self.photo[track] = (area, _resize(crop, 80, 160))

    def embeddings(self, batch: int = 64) -> dict[int, F32]:
        """Mean DINOv2 (small) CLS embedding of each track's crops, L2-normalised."""
        import torch
        from transformers import AutoModel

        from vball_ml.features import MODEL_ID

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModel.from_pretrained(MODEL_ID).eval().to(dev)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        items = [(t, c) for t, cs in self.crops.items() for c in cs]
        sums: dict[int, F32] = {}
        with torch.inference_mode():
            for i in range(0, len(items), batch):
                chunk = items[i : i + batch]
                x = torch.from_numpy(np.stack([c for _, c in chunk])).to(dev)
                x = (x.permute(0, 3, 1, 2).float() / 255 - mean) / std
                cls = model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy()
                for (t, _), e in zip(chunk, cls, strict=True):
                    sums[t] = sums.get(t, np.zeros(len(e), np.float32)) + e
        return {t: v / (np.linalg.norm(v) + 1e-6) for t, v in sums.items()}


def _resize(img: npt.NDArray[np.uint8], w: int, h: int) -> npt.NDArray[np.uint8]:
    from PIL import Image

    return np.asarray(Image.fromarray(img).resize((w, h)), np.uint8)


def group_people(
    d: Detections, emb: dict[int, F32], min_similarity: float = 0.75
) -> dict[int, int]:
    """Track -> person id. Tracks are merged most-similar first (average similarity between
    groups) while they look alike enough; two groups seen in the same frame can't be one person."""
    tracks = sorted(emb)
    frames_of = {t: set(d.frame[d.track == t].tolist()) for t in tracks}
    groups: dict[int, list[int]] = {t: [t] for t in tracks}
    seen: dict[int, set[int]] = {t: set(frames_of[t]) for t in tracks}
    vec = np.stack([emb[t] for t in tracks]) if tracks else np.zeros((0, 1), np.float32)
    sim = vec @ vec.T
    idx = {t: i for i, t in enumerate(tracks)}
    while True:
        best, pair = min_similarity, None
        keys = list(groups)
        for i, ga in enumerate(keys):
            ia = [idx[t] for t in groups[ga]]
            for gb in keys[i + 1 :]:
                if seen[ga] & seen[gb]:
                    continue  # on screen at the same time: different people
                ib = [idx[t] for t in groups[gb]]
                s = float(sim[np.ix_(ia, ib)].mean())
                if s > best:
                    best, pair = s, (ga, gb)
        if pair is None:
            break
        ga, gb = pair
        groups[ga] += groups.pop(gb)
        seen[ga] |= seen.pop(gb)
    person: dict[int, int] = {}
    for pid, (_, members) in enumerate(
        sorted(groups.items(), key=lambda kv: -sum(len(frames_of[t]) for t in kv[1]))
    ):
        for t in members:
            person[t] = pid
    return person


def load_reid(weights: str) -> Any:
    """OSNet-AIN x1.0 person re-identification model (multi-source, built to work on footage it
    wasn't trained on); vendored MIT code in vball_ml/third_party/osnet_ain.py."""
    import torch

    from vball_ml.third_party.osnet_ain import osnet_ain_x1_0

    net = osnet_ain_x1_0(num_classes=1, pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    state = {
        k.replace("module.", ""): v
        for k, v in state.items()
        if not k.replace("module.", "").startswith("classifier")
    }
    net.load_state_dict(state, strict=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return net.eval().to(dev)


def reid_embeddings(app: Appearance, net: Any, batch: int = 64) -> dict[int, F32]:
    """Mean re-ID embedding per track (L2-normalised): how each person looks, for telling people
    apart. Measured on HJSC G2S2: much purer people groups than general image features."""
    import torch

    dev = next(net.parameters()).device
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    items = [(t, _resize(c, 128, 256)) for t, cs in app.crops.items() for c in cs]
    sums: dict[int, F32] = {}
    with torch.inference_mode():
        for i in range(0, len(items), batch):
            chunk = items[i : i + batch]
            x = torch.from_numpy(np.stack([c for _, c in chunk])).to(dev)
            x = (x.permute(0, 3, 1, 2).float() / 255 - mean) / std
            f = torch.nn.functional.normalize(net(x).float(), dim=1).cpu().numpy()
            for (t, _), e in zip(chunk, f, strict=True):
                sums[t] = sums.get(t, np.zeros(len(e), np.float32)) + e
    return {t: v / (np.linalg.norm(v) + 1e-6) for t, v in sums.items()}


PHOTO_W, PHOTO_H, SHEET_COLS = 80, 160, 32


def people_artifacts(
    d: Detections, ours: npt.NDArray[np.bool_], app: Appearance, emb: dict[int, F32]
) -> tuple[dict[str, Any], bytes, bytes]:
    """For the name grid: (index JSON, photo sheet JPEG, embeddings as int8 bytes).

    Tracks are ordered by how much they're on our side, then by size; row i of the embeddings
    and tile i of the sheet belong to index["tracks"][i]."""
    import io

    from PIL import Image

    tracks = [t for t in emb if t in app.photo]
    info = {}
    for t in tracks:
        m = d.track == t
        info[t] = (float(ours[m].mean()) if m.any() else 0.0, int(m.sum()))
    tracks.sort(key=lambda t: (-round(info[t][0], 1), -info[t][1]))
    rows = max(1, -(-len(tracks) // SHEET_COLS))
    sheet = Image.new("RGB", (SHEET_COLS * PHOTO_W, rows * PHOTO_H), (20, 20, 20))
    for i, t in enumerate(tracks):
        tile = Image.fromarray(app.photo[t][1]).resize((PHOTO_W, PHOTO_H))
        sheet.paste(tile, ((i % SHEET_COLS) * PHOTO_W, (i // SHEET_COLS) * PHOTO_H))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=80)
    vecs = np.stack([emb[t] for t in tracks]) if tracks else np.zeros((0, 512), np.float32)
    q = np.clip(np.round(vecs * 127), -127, 127).astype(np.int8)
    index = {
        "version": VERSION,
        "dim": int(vecs.shape[1]) if len(vecs) else 512,
        "photo": {"w": PHOTO_W, "h": PHOTO_H, "cols": SHEET_COLS},
        "tracks": [{"id": int(t), "ours": round(info[t][0], 2), "n": info[t][1]} for t in tracks],
    }
    return index, buf.getvalue(), q.tobytes()
