"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";

import { apiErrorMessage, authedApi } from "@/lib/api/authed";
import type { components } from "@/lib/api/schema";
import { formatDuration } from "@/lib/format";

import { type People, loadPeople, namesByTrack } from "../people";
import type { PlayerTracks } from "../rally-video";
import { type Moment, PLAYER_TYPES, playerRows } from "./player-stats";

type Stats = components["schemas"]["StatsOut"];
type Team = "near" | "far" | null;

const TEAM_NAME: Record<string, string> = { near: "Us", far: "Them", none: "Side unknown" };
const teamName = (t: Team | undefined) => (t === undefined ? "" : TEAM_NAME[t ?? "none"]);
const LEAD_IN_S = 1.5; // play from a little before the moment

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
      if (pl.data) {
        const res = await fetch(pl.data.url);
        if (res.ok && !stale) setPlayers((await res.json()) as PlayerTracks);
      }
      if (!stale) setPeople(loaded);
    })();
    return () => {
      stale = true;
    };
  }, [id]);

  const rows = useMemo(() => {
    if (!stats || !people) return null;
    return playerRows(stats.moments, namesByTrack(people, players?.frames));
  }, [stats, people, players]);

  function play(t: number) {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = Math.max(0, t - LEAD_IN_S);
    void v.play();
    v.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  function pick(title: string, moments: Moment[]) {
    setPicked({ title, moments });
    if (moments.length) play(moments[0].t);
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
            rows={rows}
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
                <button
                  type="button"
                  onClick={() => setPicked(null)}
                  className="text-slate-500 hover:underline"
                >
                  Close
                </button>
              </div>
              {picked.moments.length === 0 ? (
                <p className="text-slate-500">None found.</p>
              ) : (
                <div className="flex max-h-64 flex-wrap gap-1.5 overflow-y-auto">
                  {picked.moments.map((m) => (
                    <button
                      key={`${m.t}-${m.rally}`}
                      type="button"
                      onClick={() => play(m.t)}
                      title={`Rally ${m.rally}${m.type ? ` · ${m.type} (best guess)` : ""}`}
                      className="rounded-md bg-slate-100 px-2 py-1 tabular-nums hover:bg-blue-100 dark:bg-slate-800 dark:hover:bg-blue-900"
                    >
                      {formatDuration(m.t)}
                      <span className="ml-1 text-xs text-slate-500">R{m.rally}</span>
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

function PlayerTable({
  rows,
  hasPeople,
  picked,
  onPick,
}: {
  rows: ReturnType<typeof playerRows> | null;
  hasPeople: boolean;
  picked: Picked | null;
  onPick: (title: string, moments: Moment[]) => void;
}) {
  return (
    <section className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="px-3 pt-2 text-sm font-medium">Our players (rough)</div>
      {!hasPeople || !rows ? (
        <p className="px-3 pb-3 pt-1 text-sm text-slate-500">
          Name players on the video page (&quot;Name players&quot;) to see their touches here.
        </p>
      ) : rows.length === 0 ? (
        <p className="px-3 pb-3 pt-1 text-sm text-slate-500">
          No touches matched to a named player yet.
        </p>
      ) : (
        <>
          <p className="px-3 pt-1 text-xs text-slate-500">
            A touch counts for the named player nearest the ball on our side; that isn&apos;t
            always who touched it.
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
                  <td className="px-3 py-1.5">{r.name}</td>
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
