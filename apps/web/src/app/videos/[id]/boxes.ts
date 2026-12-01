/* Player boxes over time. Boxes come at 5 fps as [x0, y0, x1, y1, ours, track] in thousandths
   of the frame; drawn as-is they jump 5 times a second and blink out when the tracker misses a
   player for a moment (a jump, a swing, a close-up), so each player's box slides between its
   samples and short gaps are bridged. */

/** Player boxes per sampled frame: [x0, y0, x1, y1, ours, track]. */
export type Frames = Record<string, number[][]>;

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
