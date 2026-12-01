/* Who's who: tracked appearances (photos + re-ID descriptions) and the owner's names for them.
   Similarity search runs in the browser so each grid refill is instant. */

import type { Frames } from "./boxes";

export type { Frames };

export type PeopleIndex = {
  version?: string; // the worker's player pipeline (descriptions differ between versions)
  dim: number;
  photo: { w: number; h: number; cols: number };
  tracks: { id: number; ours: number; n: number }[];
};
// tracks: appearances picked for the name; not_tracks: shown for it and left unpicked
export type Roster = { people: { name: string; tracks: number[]; not_tracks?: number[] }[] };

export type People = {
  index: PeopleIndex;
  photosUrl: string;
  vecs: Float32Array; // tracks.length x dim, L2-normalised
  roster: Roster;
};

export const MATCH = 0.7; // an unpicked appearance must be at least this similar to the picks...
// ...and this much more like them than like anyone ruled out. Measured on HJSC G2S2 with the
// owner's picks held out one at a time: whole-track descriptions with swapped tracks split
// ("-split" pipelines) separate people better (0.03: him 26/27, best other 1/27; at 0.01 others
// 3/27); the older first-2.4-s descriptions need the lower bar (0.01: him 26/27, others 1/27).
export function barFor(version?: string): number {
  return version?.includes("split") ? 0.03 : 0.01;
}
const K = 5; // closest examples averaged on each side
const PICKED = 2; // score of an appearance the owner picked (beats any similarity)

/** A name for one tracked appearance: picked by the owner, or a look-alike with its score. */
export type Named = { name: string; score: number };

export async function loadPeople(urls: {
  index_url: string;
  photos_url: string;
  embeddings_url: string;
  roster_url?: string | null;
}): Promise<People> {
  const [index, raw, roster] = await Promise.all([
    fetch(urls.index_url).then((r) => r.json() as Promise<PeopleIndex>),
    fetch(urls.embeddings_url).then((r) => r.arrayBuffer()),
    urls.roster_url
      ? fetch(urls.roster_url).then((r) => r.json() as Promise<Roster>)
      : Promise.resolve({ people: [] } as Roster),
  ]);
  const q = new Int8Array(raw);
  const vecs = new Float32Array(q.length);
  for (let i = 0; i < index.tracks.length; i++) {
    let norm = 0;
    for (let k = 0; k < index.dim; k++) norm += q[i * index.dim + k] ** 2;
    norm = Math.sqrt(norm) || 1;
    for (let k = 0; k < index.dim; k++) vecs[i * index.dim + k] = q[i * index.dim + k] / norm;
  }
  return { index, photosUrl: urls.photos_url, vecs, roster };
}

/** Mean of the given rows, normalised (a person's "look"). */
export function centroid(p: People, rows: number[]): Float32Array {
  const c = new Float32Array(p.index.dim);
  for (const r of rows) for (let k = 0; k < p.index.dim; k++) c[k] += p.vecs[r * p.index.dim + k];
  let norm = 0;
  for (let k = 0; k < c.length; k++) norm += c[k] ** 2;
  norm = Math.sqrt(norm) || 1;
  for (let k = 0; k < c.length; k++) c[k] /= norm;
  return c;
}

export function similarity(p: People, row: number, c: Float32Array): number {
  let s = 0;
  for (let k = 0; k < p.index.dim; k++) s += p.vecs[row * p.index.dim + k] * c[k];
  return s;
}

export function rowOf(p: People): Map<number, number> {
  return new Map(p.index.tracks.map((t, i) => [t.id, i]));
}

/** Sampled frames each track appears in. */
export function framesByTrack(frames: Frames): Map<number, Set<string>> {
  const out = new Map<number, Set<string>>();
  for (const [f, boxes] of Object.entries(frames))
    for (const b of boxes) {
      const t = b[5];
      if (t < 0) continue;
      let s = out.get(t);
      if (!s) out.set(t, (s = new Set()));
      s.add(f);
    }
  return out;
}

/** Mean similarity of `row` to its `k` closest rows: one mixed-up example (a crop with two people
    in it) can't decide the match on its own, as it could with the single closest. */
function closest(p: People, row: number, rows: number[], k = K): number {
  if (rows.length === 0) return -1;
  const sims = rows.map((r) => {
    let s = 0;
    for (let d = 0; d < p.index.dim; d++) s += p.vecs[row * p.index.dim + d] * p.vecs[r * p.index.dim + d];
    return s;
  });
  sims.sort((x, y) => y - x);
  const top = sims.slice(0, k);
  return top.reduce((x, y) => x + y, 0) / top.length;
}

/** Track id -> name (with a score) for every appearance that may be a named person.

    Teammates in the same kit look alike to the appearance model (on HJSC G2S2 the owner and a
    teammate scored 0.889 and 0.891 against his picks), so each name also has "not them"
    examples: everyone on screen at the same time as a picked appearance (certainly someone
    else), photos shown for the name and left unpicked, and other people's picks. The score is
    how much more an appearance looks like the picks than like those examples (mean of the K
    closest on each side); above the bar (`barFor`) it's a candidate, and `labelBoxes` then gives the name to
    the single best candidate on screen. Measured on the owner's 27 picks, each held out in
    turn: he ranked first among the players on screen 26/27 and cleared the bar 26/27, while the
    best other player in those scenes cleared it 1/27. */
export function namesByTrack(p: People, frames?: Frames | null): Map<number, Named> {
  const rows = rowOf(p);
  const seen = frames ? framesByTrack(frames) : new Map<number, Set<string>>();
  const rowsOf = (tracks: Iterable<number>) => {
    const out: number[] = [];
    for (const t of tracks) {
      const r = rows.get(t);
      if (r !== undefined) out.push(r);
    }
    return out;
  };
  const picked = new Map<number, string>();
  for (const person of p.roster.people) for (const t of person.tracks) picked.set(t, person.name);

  const looks = p.roster.people.map((person) => {
    const mine = new Set(person.tracks);
    const busy = new Set<string>();
    for (const t of mine) for (const f of seen.get(t) ?? []) busy.add(f);
    const not = new Set<number>(person.not_tracks ?? []);
    for (const [t, name] of picked) if (name !== person.name) not.add(t);
    for (const [t, fs] of seen) if (!mine.has(t) && [...fs].some((f) => busy.has(f))) not.add(t);
    for (const t of mine) not.delete(t);
    return { name: person.name, not, pos: rowsOf(mine), neg: rowsOf(not) };
  });

  const bar = barFor(p.index.version);
  const out = new Map<number, Named>();
  for (const [t, name] of picked) out.set(t, { name, score: PICKED });
  p.index.tracks.forEach((t, i) => {
    if (out.has(t.id)) return;
    let best = -Infinity;
    let who = "";
    for (const l of looks) {
      if (l.not.has(t.id) || l.pos.length === 0) continue;
      const pos = closest(p, i, l.pos);
      const score = pos - closest(p, i, l.neg);
      if (pos >= MATCH && score > bar && score > best) [best, who] = [score, l.name];
    }
    if (who) out.set(t.id, { name: who, score: best });
  });
  return out;
}

/** Names for one frame's boxes: each name on at most one box (one person can't be in two
    places), given to the box most likely to be them. */
export function labelBoxes(boxes: number[][], names: Map<number, Named>): (string | undefined)[] {
  const order = boxes
    .map((b, i) => ({ i, n: names.get(b[5]) }))
    .filter((x): x is { i: number; n: Named } => x.n !== undefined)
    .sort((a, b) => b.n.score - a.n.score);
  const used = new Set<string>();
  const out: (string | undefined)[] = boxes.map(() => undefined);
  for (const { i, n } of order) {
    if (used.has(n.name)) continue;
    used.add(n.name);
    out[i] = n.name;
  }
  return out;
}

/** A broad first grid: spread-out looks (farthest-point), likely teammates first. */
export function diverse(p: People, exclude: Set<number>, k: number): number[] {
  const pool = p.index.tracks
    .map((t, i) => ({ i, score: t.ours + Math.min(t.n, 40) / 200 }))
    .filter((x) => !exclude.has(x.i) && p.index.tracks[x.i].ours >= 0.3)
    .sort((a, b) => b.score - a.score)
    .slice(0, 300)
    .map((x) => x.i);
  if (pool.length === 0) return [];
  const chosen = [pool[0]];
  while (chosen.length < Math.min(k, pool.length)) {
    let far = -1;
    let pick = -1;
    for (const r of pool) {
      if (chosen.includes(r)) continue;
      let near = Infinity;
      for (const c of chosen) {
        let s = 0;
        for (let d = 0; d < p.index.dim; d++) s += p.vecs[r * p.index.dim + d] * p.vecs[c * p.index.dim + d];
        near = Math.min(near, 1 - s);
      }
      if (near > far) [far, pick] = [near, r];
    }
    chosen.push(pick);
  }
  return chosen;
}

/** Next grid for the person being named: most similar to the picks, never shown before. */
export function moreLike(p: People, picked: number[], shown: Set<number>, k: number): number[] {
  const c = centroid(p, picked);
  return p.index.tracks
    .map((_, i) => i)
    .filter((i) => !shown.has(i))
    .map((i) => ({ i, s: similarity(p, i, c) }))
    .sort((a, b) => b.s - a.s)
    .slice(0, k)
    .map((x) => x.i);
}
