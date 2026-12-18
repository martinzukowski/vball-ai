"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";

import { apiErrorMessage, authedApi } from "@/lib/api/authed";
import type { components } from "@/lib/api/schema";
import { formatDuration } from "@/lib/format";

import { type People, loadPeople, namesByTrack } from "../people";
import type { PlayerTracks } from "../rally-video";
import { type LeftOut, type Moment, PLAYER_TYPES, type PlayerStats, playerStats } from "./player-stats";

type Stats = components["schemas"]["StatsOut"];
type Team = "near" | "far" | null;

const TEAM_NAME: Record<string, string> = { near: "Us", far: "Them", none: "Side unknown" };
const teamName = (t: Team | undefined) => (t === undefined ? "" : TEAM_NAME[t ?? "none"]);
const LEAD_IN_S = 1.5; // play from a little before the moment
const CLIP_AFTER_S = 2; // ...to a little after it, then on to the next one in "Play all"
const SHORT_TYPE: Record<string, string> = {
  Reception: "Rec.",
  "Free Ball Sent": "Free ball",
  "Free Ball Received": "Free ball rec.",
};

type Picked = { title: string; moments: Moment[] };

export function StatsView() {
  const { id } = useParams<{ id: string }>();
  const videoRef = useRef<HTMLVideoElement>(null);
  const [filename, setFilename] = useState<string | null>(null);
  const [src, setSrc] = useState<string | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [picked, setPicked] = useState<Picked | null>(null);
  const [people, setPeople] = useState<People | null>(null);
  const [players, setPlayers] = useState<PlayerTracks | null>(null);

  useEffect(() => {
    let stale = false;
    void (async () => {
      const api = authedApi();
      const params = { params: { path: { video_id: id } } };
      const v = await api.GET("/videos/{video_id}", params);
      if (stale) return;
      if (!v.data) return setError(apiErrorMessage(v.error, v.response.status));
      setFilename(v.data.filename);
      const s = await api.GET("/videos/{video_id}/stats", params);
      if (stale) return;
      if (!s.data) {
        return setError(
          s.response.status === 404
            ? "No stats for this video yet: touches are found after ball and player tracking"
            : apiErrorMessage(s.error, s.response.status),
        );
      }
      setStats(s.data);
      const p = await api.GET("/videos/{video_id}/playback", params);
      if (!stale) setSrc(p.data?.url ?? null);
    })();
    return () => {
      stale = true;
    };
  }, [id]);

  // Names (optional): the same look-alike matching as the video page's labels.
  useEffect(() => {
    let stale = false;
    void (async () => {
      const api = authedApi();
      const params = { params: { path: { video_id: id } } };
      const [pe, pl] = await Promise.all([
        api.GET("/videos/{video_id}/people", params),
        api.GET("/videos/{video_id}/players", params),
      ]);
      if (stale || !pe.data) return;
      const loaded = await loadPeople(pe.data);
      if (!loaded.roster.people.length) return; // nobody named yet
      let tracks: PlayerTracks = { fps: 5, frames: {} }; // none: every touch "no position"
      if (pl.data) {
        const res = await fetch(pl.data.url);
        if (res.ok) tracks = (await res.json()) as PlayerTracks;
      }
      if (stale) return;
      setPlayers(tracks);
      setPeople(loaded);
    })();
    return () => {
      stale = true;
    };
  }, [id]);

  const perPlayer = useMemo(() => {
    if (!stats || !people || !players) return null;
    return playerStats(stats.moments, namesByTrack(people, players.frames), players);
  }, [stats, people, players]);

  function play(t: number) {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = Math.max(0, t - LEAD_IN_S);
    void v.play();
    v.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  // Reel: play the picked moments back to back (each from just before to just after it).
  const [reel, setReel] = useState<number | null>(null);
  const reelRef = useRef<{ i: number | null; moments: Moment[] }>({ i: null, moments: [] });
  useEffect(() => {
    reelRef.current = { i: reel, moments: picked?.moments ?? [] };
  }, [reel, picked]);

  function playReel(i: number) {
    const ms = picked?.moments ?? [];
    if (i < 0 || i >= ms.length) return setReel(null);
    reelRef.current = { i, moments: ms }; // before the seek's timeupdate
    setReel(i);
    play(ms[i].t);
  }

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    const onTime = () => {
      const { i, moments } = reelRef.current;
      if (i === null || !moments[i]) return;
      const t = moments[i].t;
      const now = v.currentTime;
      if (now < t - LEAD_IN_S - 1 || now > t + CLIP_AFTER_S + 2) {
        setReel(null); // the user scrubbed elsewhere: stop following the reel
      } else if (now >= t + CLIP_AFTER_S) {
        const next = i + 1;
        if (next >= moments.length) {
          v.pause();
          setReel(null);
        } else {
          reelRef.current = { i: next, moments };
          setReel(next);
          v.currentTime = Math.max(0, moments[next].t - LEAD_IN_S);
        }
      }
    };
    v.addEventListener("timeupdate", onTime);
    return () => v.removeEventListener("timeupdate", onTime);
  }, [src]);

  function pick(title: string, moments: Moment[]) {
    const sorted = [...moments].sort((a, b) => a.t - b.t);
    setPicked({ title, moments: sorted });
    reelRef.current = { i: sorted.length ? 0 : null, moments: sorted };
    setReel(sorted.length ? 0 : null);
    if (sorted.length) play(sorted[0].t);
  }

  if (error) {
    return (
      <p role="alert" className="text-red-700 dark:text-red-400">
        {error}.{" "}
        <Link href={`/videos/${id}`} className="underline">
          Back to the video
        </Link>
      </p>
    );
  }
  if (!stats) return <p className="text-slate-500">Loading…</p>;

  const teams = stats.teams;
  const lineKeys = teams[0]?.lines.map((l) => ({ key: l.key, label: l.label })) ?? [];

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-slate-200 pb-3 dark:border-slate-800">
        <h1 className="min-w-0 flex-1 truncate text-lg font-semibold" title={filename ?? ""}>
          Stats · {filename}
        </h1>
        <Link href={`/videos/${id}`} className="text-sm text-blue-700 hover:underline">
          Back to rallies
        </Link>
      </div>

      <p className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:border-amber-700 dark:bg-amber-950 dark:text-amber-200">
        First version. Every number here is a heuristic, not a measured result. Touches and their
        types are the app&apos;s best guesses, and which team touched the ball comes from the
        serve&apos;s direction and the order of play. Click any number to watch the moments behind
        it.
      </p>

      <div className="flex flex-col gap-4 lg:flex-row lg:items-start">
        <div className="flex flex-col gap-4 lg:min-w-0 lg:flex-[3]">
          <Summary stats={stats} />

          <section className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 text-left text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                <tr>
                  <th className="px-3 py-2 font-medium">Team stats</th>
                  {teams.map((t) => (
                    <th key={t.team ?? "none"} className="px-3 py-2 text-right font-medium">
                      {teamName(t.team)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr className="border-t border-slate-100 dark:border-slate-800">
                  <td className="px-3 py-1.5 text-slate-600 dark:text-slate-400">Rallies served</td>
                  {teams.map((t) => (
                    <td key={t.team ?? "none"} className="px-3 py-1.5 text-right tabular-nums">
                      {t.team ? t.rallies_served : ""}
                    </td>
                  ))}
                </tr>
                {lineKeys.map(({ key, label }) => (
                  <tr key={key} className="border-t border-slate-100 dark:border-slate-800">
                    <td className="px-3 py-1.5">{label}</td>
                    {teams.map((t) => {
                      const line = t.lines.find((l) => l.key === key);
                      const title = `${teamName(t.team)} · ${label}`;
                      return (
                        <td key={t.team ?? "none"} className="px-3 py-1 text-right">
                          <CountButton
                            count={line?.count ?? 0}
                            active={picked?.title === title}
                            onClick={() => pick(title, line?.moments ?? [])}
                          />
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          <PlayerTable
            perPlayer={perPlayer}
            hasPeople={people !== null}
            picked={picked}
            onPick={pick}
          />

          <RallyTable stats={stats} onPlay={play} />
        </div>

        <aside className="flex flex-col gap-3 lg:sticky lg:top-4 lg:flex-[2]">
          {src ? (
            <video
              ref={videoRef}
              src={src}
              controls
              playsInline
              className="aspect-video w-full rounded-xl bg-black"
            />
          ) : (
            <div className="aspect-video w-full rounded-xl bg-slate-200 dark:bg-slate-800" />
          )}
          {picked && (
            <div className="rounded-xl border border-slate-200 bg-white p-3 text-sm shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="font-medium">
                  {picked.title} · {picked.moments.length}
                </span>
                <div className="flex items-center gap-3">
                  {picked.moments.length > 0 &&
                    (reel === null ? (
                      <button
                        type="button"
                        onClick={() => playReel(0)}
                        className="text-blue-700 hover:underline dark:text-blue-400"
                      >
                        Play all
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => {
                          setReel(null);
                          videoRef.current?.pause();
                        }}
                        className="text-blue-700 hover:underline dark:text-blue-400"
                      >
                        Stop
                      </button>
                    ))}
                  <button
                    type="button"
                    onClick={() => {
                      setPicked(null);
                      setReel(null);
                    }}
                    className="text-slate-500 hover:underline"
                  >
                    Close
                  </button>
                </div>
              </div>
              {reel !== null && picked.moments[reel] && (
                <p className="mb-2 text-slate-600 dark:text-slate-400">
                  Playing {reel + 1} of {picked.moments.length} · rally {picked.moments[reel].rally}
                  {picked.moments[reel].type && ` · ${picked.moments[reel].type} (best guess)`}
                </p>
              )}
              {picked.moments.length === 0 ? (
                <p className="text-slate-500">None found.</p>
              ) : (
                <div className="flex max-h-64 flex-wrap gap-1.5 overflow-y-auto">
                  {picked.moments.map((m, i) => (
                    <button
                      key={`${m.t}-${m.rally}`}
                      type="button"
                      onClick={() => playReel(i)}
                      title={`Rally ${m.rally}${m.type ? ` · ${m.type} (best guess)` : ""}: play from here`}
                      className={`rounded-md px-2 py-1 tabular-nums ${
                        reel === i
                          ? "bg-blue-600 text-white"
                          : "bg-slate-100 hover:bg-blue-100 dark:bg-slate-800 dark:hover:bg-blue-900"
                      }`}
                    >
                      {formatDuration(m.t)}
                      <span className={`ml-1 text-xs ${reel === i ? "text-blue-100" : "text-slate-500"}`}>
                        R{m.rally}
                        {m.type && ` · ${SHORT_TYPE[m.type] ?? m.type}`}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}

function CountButton({
  count,
  active,
  onClick,
}: {
  count: number;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      disabled={count === 0}
      onClick={onClick}
      className={`min-w-8 rounded px-2 py-0.5 tabular-nums ${
        active
          ? "bg-blue-600 text-white"
          : "text-blue-700 hover:bg-blue-50 disabled:text-slate-400 disabled:hover:bg-transparent dark:text-blue-400 dark:hover:bg-blue-950"
      }`}
    >
      {count}
    </button>
  );
}

function Summary({ stats }: { stats: Stats }) {
  const tiles: [string, string][] = [
    ["Rallies", String(stats.rallies)],
    ["Rally time", formatDuration(stats.rally_time_s)],
    ["Average rally", stats.avg_rally_s === null ? "–" : `${stats.avg_rally_s} s`],
    ["Touches per rally", stats.avg_touches === null ? "–" : String(stats.avg_touches)],
    ["Serving side found", `${stats.sides_known} of ${stats.rallies}`],
  ];
  return (
    <section className="grid grid-cols-2 gap-2 sm:grid-cols-5">
      {tiles.map(([label, value]) => (
        <div
          key={label}
          className="rounded-xl border border-slate-200 bg-white px-3 py-2 shadow-sm dark:border-slate-800 dark:bg-slate-900"
        >
          <div className="text-xs text-slate-500">{label}</div>
          <div className="text-lg font-semibold tabular-nums">{value}</div>
        </div>
      ))}
    </section>
  );
}

function LeftOutNote({ leftOut }: { leftOut: LeftOut }) {
  const parts: [number, string][] = [
    [leftOut.theirs, "the other team's by the play order"],
    [leftOut.away, "the ball wasn't at anyone's body"],
    [leftOut.crowded, "more than one player at the ball"],
    [leftOut.notOurs, "a player not on our side"],
    [leftOut.unnamed, "one of ours without a name"],
    [leftOut.noBall, "no ball or player position"],
  ];
  const shown = parts.filter(([n]) => n > 0);
  if (!shown.length) return null;
  return (
    <p className="px-3 pb-3 pt-2 text-xs text-slate-500">
      Left out as unsure: {shown.map(([n, why]) => `${n} (${why})`).join(", ")}.
    </p>
  );
}

function PlayerTable({
  perPlayer,
  hasPeople,
  picked,
  onPick,
}: {
  perPlayer: PlayerStats | null;
  hasPeople: boolean;
  picked: Picked | null;
  onPick: (title: string, moments: Moment[]) => void;
}) {
  const rows = perPlayer?.rows ?? null;
  return (
    <section className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="px-3 pt-2 text-sm font-medium">Our players</div>
      {!hasPeople ? (
        <p className="px-3 pb-3 pt-1 text-sm text-slate-500">
          Name players on the video page (&quot;Name players&quot;) to see their touches here.
        </p>
      ) : !perPlayer || !rows ? (
        <p className="px-3 pb-3 pt-1 text-sm text-slate-500">Loading player positions…</p>
      ) : rows.length === 0 ? (
        <>
          <p className="px-3 pt-1 text-sm text-slate-500">
            No touches clearly by a named player.
          </p>
          <LeftOutNote leftOut={perPlayer.leftOut} />
        </>
      ) : (
        <>
          <p className="px-3 pt-1 text-xs text-slate-500">
            Strict: a touch counts for a named player only when the ball is at their body (or
            just above their head) at that moment and nobody else is close. Unsure touches are
            left out rather than guessed. Click a name to watch all of their touches back to back.
          </p>
          <table className="mt-1 w-full text-sm">
            <thead className="bg-slate-50 text-left text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              <tr>
                <th className="px-3 py-2 font-medium">Player</th>
                {PLAYER_TYPES.map((t) => (
                  <th key={t} className="px-3 py-2 text-right font-medium">
                    {t}
                  </th>
                ))}
                <th className="px-3 py-2 text-right font-medium">All touches</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name} className="border-t border-slate-100 dark:border-slate-800">
                  <td className="px-3 py-1.5">
                    <button
                      type="button"
                      onClick={() => onPick(`${r.name} · all touches`, r.total)}
                      title={`Watch all ${r.total.length} touches counted for ${r.name}`}
                      className={`font-medium hover:underline ${
                        picked?.title === `${r.name} · all touches`
                          ? "text-blue-700 dark:text-blue-400"
                          : ""
                      }`}
                    >
                      {r.name}
                    </button>
                  </td>
                  {PLAYER_TYPES.map((t) => {
                    const title = `${r.name} · ${t}`;
                    const ms = r.byType[t] ?? [];
                    return (
                      <td key={t} className="px-3 py-1 text-right">
                        <CountButton
                          count={ms.length}
                          active={picked?.title === title}
                          onClick={() => onPick(title, ms)}
                        />
                      </td>
                    );
                  })}
                  <td className="px-3 py-1 text-right">
                    <CountButton
                      count={r.total.length}
                      active={picked?.title === `${r.name} · all touches`}
                      onClick={() => onPick(`${r.name} · all touches`, r.total)}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <LeftOutNote leftOut={perPlayer.leftOut} />
        </>
      )}
    </section>
  );
}

function RallyTable({ stats, onPlay }: { stats: Stats; onPlay: (t: number) => void }) {
  return (
    <section className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="px-3 pt-2 text-sm font-medium">Rallies</div>
      <table className="mt-1 w-full text-sm">
        <thead className="bg-slate-50 text-left text-slate-600 dark:bg-slate-800 dark:text-slate-300">
          <tr>
            <th className="px-3 py-2 font-medium">#</th>
            <th className="px-3 py-2 font-medium">Start</th>
            <th className="px-3 py-2 text-right font-medium">Length</th>
            <th className="px-3 py-2 text-right font-medium">Touches</th>
            <th className="px-3 py-2 font-medium">Served by</th>
            <th className="px-3 py-2 font-medium">Last touch</th>
          </tr>
        </thead>
        <tbody>
          {stats.rally_rows.map((r) => (
            <tr
              key={r.number}
              onClick={() => onPlay(r.start_t + LEAD_IN_S)}
              className="cursor-pointer border-t border-slate-100 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800"
            >
              <td className="px-3 py-1.5 tabular-nums">{r.number}</td>
              <td className="px-3 py-1.5 tabular-nums">{formatDuration(r.start_t)}</td>
              <td className="px-3 py-1.5 text-right tabular-nums">
                {Math.round(r.end_t - r.start_t)} s
              </td>
              <td className="px-3 py-1.5 text-right tabular-nums">{r.touches}</td>
              <td
                className="px-3 py-1.5"
                title={r.side_how === "unknown" ? undefined : `From the ${r.side_how}`}
              >
                {r.served_by ? teamName(r.served_by) : <span className="text-slate-400">?</span>}
              </td>
              <td className="px-3 py-1.5">
                {r.ended_with ? (
                  <>
                    {r.ended_with}
                    {r.ended_by && (
                      <span className="text-slate-500"> · {teamName(r.ended_by)}</span>
                    )}
                  </>
                ) : (
                  <span className="text-slate-400">–</span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
