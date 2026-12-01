/* Who's who: tracked appearances (photos + re-ID descriptions) and the owner's names for them.
   Similarity search runs in the browser so each grid refill is instant. */

export type PeopleIndex = {
  dim: number;
  photo: { w: number; h: number; cols: number };
  tracks: { id: number; ours: number; n: number }[];
};
export type Roster = { people: { name: string; tracks: number[] }[] };

export type People = {
  index: PeopleIndex;
  photosUrl: string;
  vecs: Float32Array; // tracks.length x dim, L2-normalised
  roster: Roster;
};

export const MATCH = 0.7; // unpicked appearances this similar to a named person get their name
const PICKED = 2; // score of an appearance the owner picked (beats any similarity)

/** A name for one tracked appearance: picked by the owner, or a look-alike with its similarity. */
export type Named = { name: string; score: number };

/** Player boxes per sampled frame: [x0, y0, x1, y1, ours, track]. */
export type Frames = Record<string, number[][]>;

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

/** Track id -> name: picked appearances, plus unpicked ones clearly closest to one named person.

    Teammates in the same kit look alike, so similarity alone would hand one name to the whole
    team. With the player boxes known (`frames`), an appearance that is on screen at the same
    time as one the owner picked for a name is someone else, so it never gets that name. */
export function namesByTrack(p: People, frames?: Frames | null): Map<number, Named> {
  const rows = rowOf(p);
  const out = new Map<number, Named>();
  const seen = frames ? framesByTrack(frames) : null;
  const looks = p.roster.people.map((person) => {
    const busy = new Set<string>(); // frames where a picked appearance of this person is on screen
    for (const t of person.tracks) for (const f of seen?.get(t) ?? []) busy.add(f);
    return {
      name: person.name,
      busy,
      c: centroid(
        p,
        person.tracks.map((t) => rows.get(t)).filter((r): r is number => r !== undefined),
      ),
    };
  });
  for (const person of p.roster.people)
    for (const t of person.tracks) out.set(t, { name: person.name, score: PICKED });
  if (looks.length === 0) return out;
  p.index.tracks.forEach((t, i) => {
    if (out.has(t.id)) return;
    const mine = seen?.get(t.id);
    let best = -1;
    let name = "";
    for (const l of looks) {
      if (mine && [...mine].some((f) => l.busy.has(f))) continue; // on screen with them
      const s = similarity(p, i, l.c);
      if (s > best) [best, name] = [s, l.name];
    }
    if (best >= MATCH) out.set(t.id, { name, score: best });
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
