"use client";

import { useMemo, useState } from "react";

import { apiErrorMessage, authedApi } from "@/lib/api/authed";

import { type People, type Roster, diverse, moreLike, rowOf } from "./people";

const GRID = 16;

/** Name our players: type a name, pick 1-2 photos of them, get more look-alikes, repeat. */
export function NameGrid({
  videoId,
  people,
  onSaved,
}: {
  videoId: string;
  people: People;
  onSaved: (r: Roster) => void;
}) {
  const [roster, setRoster] = useState<Roster>(people.roster);
  const [name, setName] = useState("");
  const [naming, setNaming] = useState<string | null>(null);
  const [picked, setPicked] = useState<number[]>([]); // rows picked for the current name
  const [roundPicks, setRoundPicks] = useState<Set<number>>(new Set());
  const [passed, setPassed] = useState<number[]>([]); // rows shown for this name, left unpicked
  const [shown, setShown] = useState<Set<number>>(new Set());
  const [grid, setGrid] = useState<number[]>([]);
  const [error, setError] = useState<string | null>(null);
  const rows = useMemo(() => rowOf(people), [people]);
  const taken = useMemo(() => {
    const s = new Set<number>();
    for (const p of roster.people) for (const t of p.tracks) {
      const r = rows.get(t);
      if (r !== undefined) s.add(r);
    }
    return s;
  }, [roster, rows]);

  function start() {
    const n = name.trim();
    if (!n) return;
    setNaming(n);
    setPicked([]);
    setRoundPicks(new Set());
    setPassed([]);
    const first = diverse(people, taken, GRID);
    setShown(new Set([...taken, ...first]));
    setGrid(first);
  }

  /** Photos on the current grid that weren't picked: "not this person" examples. */
  function unpicked() {
    return [...passed, ...grid.filter((r) => !roundPicks.has(r))];
  }

  function next() {
    const all = [...picked, ...roundPicks];
    setPassed(unpicked());
    setPicked(all);
    setRoundPicks(new Set());
    if (all.length === 0) {
      const more = diverse(people, shown, GRID); // nothing picked: show other people
      setShown(new Set([...shown, ...more]));
      return setGrid(more);
    }
    const more = moreLike(people, all, shown, GRID);
    setShown(new Set([...shown, ...more]));
    setGrid(more);
  }

  async function done() {
    const all = [...picked, ...roundPicks];
    if (!naming || all.length === 0) return setNaming(null);
    const id = (r: number) => people.index.tracks[r].id;
    const others = roster.people.filter((p) => p.name.toLowerCase() !== naming.toLowerCase());
    const old = roster.people.find((p) => p.name.toLowerCase() === naming.toLowerCase());
    const tracks = [...new Set([...(old?.tracks ?? []), ...all.map(id)])];
    const notTracks = [...new Set([...(old?.not_tracks ?? []), ...unpicked().map(id)])].filter(
      (t) => !tracks.includes(t),
    );
    const next: Roster = {
      people: [...others, { name: naming, tracks, not_tracks: notTracks }],
    };
    const res = await authedApi().PUT("/videos/{video_id}/roster", {
      params: { path: { video_id: videoId } },
      body: next,
    });
    if (!res.response.ok) return setError(apiErrorMessage(res.error, res.response.status));
    setRoster(next);
    onSaved(next);
    setNaming(null);
    setName("");
  }

  async function remove(n: string) {
    const next: Roster = { people: roster.people.filter((p) => p.name !== n) };
    const res = await authedApi().PUT("/videos/{video_id}/roster", {
      params: { path: { video_id: videoId } },
      body: next,
    });
    if (!res.response.ok) return setError(apiErrorMessage(res.error, res.response.status));
    setRoster(next);
    onSaved(next);
  }

  const { w, h, cols } = people.index.photo;
  const tile = (r: number) => ({
    backgroundImage: `url(${people.photosUrl})`,
    backgroundPosition: `-${(r % cols) * w}px -${Math.floor(r / cols) * h}px`,
    width: w,
    height: h,
  });

  return (
    <section className="mt-3 rounded-xl border border-slate-200 bg-white p-4 text-sm shadow-sm">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-semibold">Our players</span>
        {roster.people.map((p) => (
          <span key={p.name} className="rounded-full bg-emerald-50 px-2.5 py-1 text-emerald-800">
            {p.name}
            <button
              type="button"
              onClick={() => void remove(p.name)}
              className="ml-1.5 text-emerald-500 hover:text-red-600"
              aria-label={`Remove ${p.name}`}
            >
              ×
            </button>
          </span>
        ))}
        {!naming && (
          <form
            className="flex gap-1.5"
            onSubmit={(e) => {
              e.preventDefault();
              start();
            }}
          >
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Name"
              maxLength={40}
              className="w-32 rounded border px-2 py-1"
            />
            <button type="submit" className="rounded bg-blue-600 px-2.5 py-1 text-white">
              Start
            </button>
          </form>
        )}
      </div>

      {naming && (
        <div className="mt-3">
          <p className="mb-2 text-slate-600">
            Pick every photo of <b>{naming}</b> here, then <b>More like these</b>. Photos you
            leave unpicked count as &ldquo;not {naming}&rdquo;, which teaches it to tell look-alikes
            apart. {picked.length} picked so far.
          </p>
          <div className="flex flex-wrap gap-1.5">
            {grid.map((r) => {
              const on = roundPicks.has(r);
              return (
                <button
                  key={r}
                  type="button"
                  onClick={() => {
                    const s = new Set(roundPicks);
                    if (on) s.delete(r);
                    else s.add(r);
                    setRoundPicks(s);
                  }}
                  style={tile(r)}
                  className={`rounded border-4 ${on ? "border-emerald-500" : "border-transparent"}`}
                  aria-label={on ? "Unpick" : "Pick"}
                />
              );
            })}
            {grid.length === 0 && <p className="text-slate-500">No more photos to show.</p>}
          </div>
          <div className="mt-3 flex gap-2">
            <button type="button" onClick={next} className="rounded border px-3 py-1.5">
              More like these
            </button>
            <button
              type="button"
              onClick={() => void done()}
              className="rounded bg-emerald-600 px-3 py-1.5 text-white"
            >
              Done
            </button>
            <button
              type="button"
              onClick={() => setNaming(null)}
              className="px-2 text-slate-500 hover:underline"
            >
              Cancel
            </button>
          </div>
        </div>
      )}
      {error && <p className="mt-2 text-red-700">{error}</p>}
    </section>
  );
}
