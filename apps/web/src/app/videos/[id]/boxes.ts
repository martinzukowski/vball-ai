/* Player boxes over time: join broken tracks back together and smooth boxes between samples.

   Boxes come at 5 fps as [x0, y0, x1, y1, ours, track] in thousandths of the frame. When a
   player jumps, swings or comes close to the camera the tracker often loses them for a moment
   and restarts them under a new track id, so a name given to the old id would vanish. */

/** Player boxes per sampled frame: [x0, y0, x1, y1, ours, track]. */
export type Frames = Record<string, number[][]>;

export const GAP = 5; // sampled frames (1 s at 5 fps) a lost player may reappear after
const ASPECT = 16 / 9; // box x is in thousandths of the width, y of the height

type Span = { first: number; last: number; start: number[]; end: number[] };

function spans(frames: Frames): Map<number, Span> {
  const out = new Map<number, Span>();
  for (const [k, boxes] of Object.entries(frames)) {
    const f = Number(k);
    for (const b of boxes) {
      const t = b[5];
      if (t < 0) continue;
      const s = out.get(t);
      if (!s) out.set(t, { first: f, last: f, start: b, end: b });
      else {
        if (f < s.first) [s.first, s.start] = [f, b];
        if (f > s.last) [s.last, s.end] = [f, b];
      }
    }
  }
  return out;
}

/** Track id -> id of the first track in its chain. A track that ends and another that starts
    within `gap` samples, in about the same place and at about the same size, are joined (closest
    pairs first; each track continues at most one other). */
export function stitch(frames: Frames, gap = GAP): Map<number, number> {
  const s = spans(frames);
  const ids = [...s.keys()];
  const links: { from: number; to: number; cost: number }[] = [];
  for (const to of ids) {
    const b = s.get(to)!;
    const hb = b.start[3] - b.start[1];
    for (const from of ids) {
      const a = s.get(from)!;
      const dt = b.first - a.last;
      if (dt <= 0 || dt > gap) continue;
      const ha = a.end[3] - a.end[1];
      if (ha <= 0 || hb <= 0 || hb / ha < 0.6 || ha / hb < 0.6) continue;
      const dx = ((b.start[0] + b.start[2] - a.end[0] - a.end[2]) / 2) * ASPECT;
      const dy = (b.start[1] + b.start[3] - a.end[1] - a.end[3]) / 2;
      const cost = Math.hypot(dx, dy) / Math.max(ha, hb);
      if (cost > 0.5 + 0.15 * dt) continue; // moved farther than a person can in that time
      links.push({ from, to, cost });
    }
  }
  links.sort((x, y) => x.cost - y.cost);
  const next = new Map<number, number>();
  const prev = new Map<number, number>();
  for (const l of links)
    if (!next.has(l.from) && !prev.has(l.to)) {
      next.set(l.from, l.to);
      prev.set(l.to, l.from);
    }
  const root = new Map<number, number>();
  for (const t of ids) {
    let r = t;
    while (prev.has(r)) r = prev.get(r)!;
    root.set(t, r);
  }
  return root;
}

export type Samples = Map<number, { f: number[]; b: number[][] }>;

/** Each track's samples in time order (for smooth boxes). */
export function samplesByTrack(frames: Frames): Samples {
  const out: Samples = new Map();
  const keys = Object.keys(frames)
    .map(Number)
    .sort((a, b) => a - b);
  for (const f of keys)
    for (const b of frames[String(f)]) {
      if (b[5] < 0) continue;
      let s = out.get(b[5]);
      if (!s) out.set(b[5], (s = { f: [], b: [] }));
      s.f.push(f);
      s.b.push(b);
    }
  return out;
}

/** Boxes at a fractional sample time `ft`: each tracked player's box slides between its samples
    (gaps up to `hold` samples are bridged) instead of jumping 5 times a second. */
export function boxesAt(frames: Frames, samples: Samples, ft: number, hold = 2): number[][] {
  const out: number[][] = [];
  for (const { f, b } of samples.values()) {
    if (ft < f[0] || ft > f[f.length - 1] + 1) continue;
    let lo = 0;
    let hi = f.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (f[mid] <= ft) lo = mid;
      else hi = mid - 1;
    }
    const a = b[lo];
    const n = lo + 1 < f.length ? lo + 1 : -1;
    if (n >= 0 && f[n] - f[lo] <= hold + 1) {
      const w = (ft - f[lo]) / (f[n] - f[lo]);
      out.push([...[0, 1, 2, 3].map((k) => a[k] + (b[n][k] - a[k]) * w), a[4], a[5]]);
    } else if (ft - f[lo] < 1) out.push(a);
  }
  // Boxes the tracker hasn't confirmed yet have no id to follow: this sample's, as before.
  const k = Math.floor(ft);
  for (const bx of frames[String(k)] ?? frames[String(k - 1)] ?? []) if (bx[5] < 0) out.push(bx);
  return out;
}
