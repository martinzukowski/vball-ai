/* Who's who: tracked appearances (photos + re-ID descriptions) and the owner's names for them.
   Similarity search runs in the browser so each grid refill is instant. */

import { type Frames, stitch } from "./boxes";

export type { Frames };

export type PeopleIndex = {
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

export const MATCH = 0.7; // an unpicked appearance must be at least this similar to a pick...
export const MARGIN = 0.05; // ...and this much more like the picks than like anyone ruled out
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

function nearest(p: People, row: number, rows: number[]): number {
  let best = -1;
  for (const r of rows) {
    let s = 0;
    for (let k = 0; k < p.index.dim; k++) s += p.vecs[row * p.index.dim + k] * p.vecs[r * p.index.dim + k];
    if (s > best) best = s;
  }
  return best;
}

/** Track id -> name: picked appearances, plus unpicked ones that clearly look like one person.

    Teammates in the same kit look alike, so similarity to the picks alone hands a name to the
    wrong people. So each name also has "not them" examples: everyone on screen at the same time
    as a picked appearance (certainly someone else), photos shown for the name and left unpicked,
    and other people's picks. An appearance gets the name only if its closest pick is at least
    MATCH similar and MARGIN closer than its closest "not them" example.

    With the player boxes known (`frames`), tracks broken by a jump or a close-up are joined
    first (`stitch`), and each joined track is named as one: a pick names all its pieces. */
export function namesByTrack(p: People, frames?: Frames | null): Map<number, Named> {
  const rows = rowOf(p);
  const seen = frames ? framesByTrack(frames) : new Map<number, Set<string>>();
  const root = frames ? stitch(frames) : new Map<number, number>();
  const chainOf = (t: number) => root.get(t) ?? t;
  const members = new Map<number, number[]>();
  const add = (t: number) => {
    const c = chainOf(t);
    const m = members.get(c);
    if (!m) members.set(c, [t]);
    else if (!m.includes(t)) m.push(t);
  };
  for (const t of seen.keys()) add(t);
  for (const t of p.index.tracks) add(t.id);
  const weight = new Map(p.index.tracks.map((t) => [t.id, Math.max(1, t.n)]));
  const chainFrames = (c: number) => {
    const out = new Set<string>();
    for (const t of members.get(c) ?? []) for (const f of seen.get(t) ?? []) out.add(f);
    return out;
  };
  const rowsOf = (chains: Iterable<number>) => {
    const out: number[] = [];
    for (const c of chains)
      for (const t of members.get(c) ?? [chainOf(c)]) {
        const r = rows.get(t);
        if (r !== undefined) out.push(r);
      }
    return out;
  };

  const picked = new Map<number, string>(); // chain -> name
  for (const person of p.roster.people) for (const t of person.tracks) picked.set(chainOf(t), person.name);

  const looks = p.roster.people.map((person) => {
    const mine = new Set(person.tracks.map(chainOf));
    const busy = new Set<string>();
    for (const c of mine) for (const f of chainFrames(c)) busy.add(f);
    const not = new Set<number>(); // chains that are certainly or probably someone else
    for (const t of person.not_tracks ?? []) not.add(chainOf(t));
    for (const [c, name] of picked) if (name !== person.name) not.add(c);
    for (const c of members.keys())
      if (!mine.has(c) && [...chainFrames(c)].some((f) => busy.has(f))) not.add(c);
    for (const c of mine) not.delete(c);
    return { name: person.name, busy, not, pos: rowsOf(mine), neg: rowsOf(not) };
  });

  const out = new Map<number, Named>();
  for (const [c, ts] of members) {
    const name = picked.get(c);
    if (name) {
      for (const t of ts) out.set(t, { name, score: PICKED });
      continue;
    }
    let best = -Infinity;
    let who = "";
    for (const l of looks) {
      if (l.not.has(c) || l.pos.length === 0) continue;
      // weighted over the chain's pieces that have a description
      let w = 0;
      let pos = 0;
      let margin = 0;
      for (const t of ts) {
        const r = rows.get(t);
        if (r === undefined) continue;
        const wt = weight.get(t) ?? 1;
        const sp = nearest(p, r, l.pos);
        pos += wt * sp;
        margin += wt * (sp - nearest(p, r, l.neg));
        w += wt;
      }
      if (w === 0) continue;
      pos /= w;
      margin /= w;
      if (pos >= MATCH && margin >= MARGIN && margin > best) [best, who] = [margin, l.name];
    }
    if (who) for (const t of ts) out.set(t, { name: who, score: best });
  }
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
