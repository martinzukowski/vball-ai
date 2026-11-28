"use client";

/* Quick touch marking (throwaway tool): watch the video and press an action at each touch.
   Marks are ground truth for checking automatic touch detection. */

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { apiErrorMessage, authedApi } from "@/lib/api/authed";
import type { components } from "@/lib/api/schema";
import { formatDuration } from "@/lib/format";

type Mark = components["schemas"]["TouchMarkOut"];
type Action = Mark["action"];
type Rally = components["schemas"]["RallyOut"];

const ACTIONS: { action: Action; label: string; key: string }[] = [
  { action: "serve", label: "Serve", key: "s" },
  { action: "receive", label: "Receive", key: "r" },
  { action: "pass", label: "Pass", key: "p" },
  { action: "set", label: "Set", key: "e" },
  { action: "attack", label: "Attack", key: "a" },
  { action: "block", label: "Block", key: "b" },
  { action: "dig", label: "Dig", key: "d" },
  { action: "free_ball", label: "Free ball", key: "f" },
  { action: "recycle", label: "Recycle", key: "c" },
];
const ERRORS: { action: Action; label: string; key: string }[] = [
  { action: "serve_error", label: "Serve error", key: "S" },
  { action: "receive_error", label: "Receive error", key: "R" },
  { action: "pass_error", label: "Pass error", key: "P" },
  { action: "set_error", label: "Set error", key: "E" },
  { action: "attack_error", label: "Attack error", key: "A" },
];
const LABEL = Object.fromEntries([...ACTIONS, ...ERRORS].map((a) => [a.action, a.label]));

export function TouchMarker() {
  const { id } = useParams<{ id: string }>();
  const ref = useRef<HTMLVideoElement>(null);
  const [src, setSrc] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [rallies, setRallies] = useState<Rally[]>([]);
  const [marks, setMarks] = useState<Mark[]>([]);
  const [slow, setSlow] = useState(false);
  const [skip, setSkip] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const api = authedApi();
    const params = { params: { path: { video_id: id } } };
    void (async () => {
      const v = await api.GET("/videos/{video_id}", params);
      if (!v.data) return setError(apiErrorMessage(v.error, v.response.status));
      setName(v.data.filename);
      const [p, r, m] = await Promise.all([
        api.GET("/videos/{video_id}/playback", params),
        api.GET("/videos/{video_id}/rallies", params),
        api.GET("/videos/{video_id}/touches", params),
      ]);
      setSrc(p.data?.url ?? null);
      setRallies(r.data?.rallies ?? []);
      setMarks(m.data ?? []);
    })();
  }, [id]);

  const mark = useCallback(
    async (action: Action) => {
      const v = ref.current;
      if (!v) return;
      const t = Math.round(v.currentTime * 100) / 100;
      const res = await authedApi().POST("/videos/{video_id}/touches", {
        params: { path: { video_id: id } },
        body: { t, action },
      });
      if (res.data) {
        const added = res.data;
        setMarks((ms) => [...ms, added].sort((a, b) => a.t - b.t));
      } else setError(apiErrorMessage(res.error, res.response.status));
    },
    [id],
  );

  const remove = useCallback(
    async (m: Mark) => {
      setMarks((ms) => ms.filter((x) => x.id !== m.id));
      await authedApi().DELETE("/videos/{video_id}/touches/{mark_id}", {
        params: { path: { video_id: id, mark_id: m.id } },
      });
    },
    [id],
  );

  const back3 = useCallback(() => {
    const v = ref.current;
    if (v) v.currentTime = Math.max(0, v.currentTime - 3);
  }, []);

  const toggleSlow = useCallback(() => {
    setSlow((s) => {
      if (ref.current) ref.current.playbackRate = s ? 1 : 0.25;
      return !s;
    });
  }, []);

  // Keyboard: letters mark actions (Shift = the error version), Z = -3 s, X = slow,
  // Space = play/pause, Backspace = delete the last mark.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.target instanceof HTMLInputElement || e.ctrlKey || e.metaKey || e.altKey) return;
      const v = ref.current;
      const hit = [...ACTIONS, ...ERRORS].find((a) => a.key === e.key);
      if (hit) void mark(hit.action);
      else if (e.key === "z" || e.key === "Z") back3();
      else if (e.key === "x" || e.key === "X") toggleSlow();
      else if (e.key === " " && v) void (v.paused ? v.play() : v.pause());
      else if (e.key === "Backspace" && marks.length) {
        const last = [...marks].sort((a, b) => b.created_at.localeCompare(a.created_at))[0];
        void remove(last);
      } else return;
      e.preventDefault();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mark, back3, toggleSlow, remove, marks]);

  function onTime() {
    const v = ref.current;
    if (!v || !skip || v.paused || rallies.length === 0) return;
    const t = v.currentTime;
    if (!rallies.some((r) => t >= r.start_t - 1 && t < r.end_t + 1)) {
      const next = rallies.find((r) => r.start_t - 1 > t);
      if (next) v.currentTime = Math.max(0, next.start_t - 1);
      else v.pause();
    }
  }

  if (error) return <p className="text-red-700">{error}</p>;
  const btn = "rounded border px-2.5 py-1.5 text-sm hover:bg-slate-50 active:bg-slate-100";
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center gap-3 text-sm">
        <Link href={`/videos/${id}`} className="text-slate-500 hover:underline">
          ← Back
        </Link>
        <h1 className="min-w-0 flex-1 truncate font-semibold">Mark touches · {name}</h1>
        <label className="flex items-center gap-1.5">
          <input type="checkbox" checked={skip} onChange={(e) => setSkip(e.target.checked)} />
          Skip dead time
        </label>
      </div>

      {src ? (
        <video
          ref={ref}
          src={src}
          controls
          playsInline
          onTimeUpdate={onTime}
          className="max-h-[60vh] w-full rounded bg-black"
        />
      ) : (
        <div className="aspect-video w-full rounded bg-slate-900" />
      )}

      <div className="flex flex-wrap gap-1.5">
        <button type="button" onClick={back3} className={btn}>
          −3 s <kbd className="text-slate-400">Z</kbd>
        </button>
        <button
          type="button"
          onClick={toggleSlow}
          className={`${btn} ${slow ? "border-blue-600 bg-blue-50 text-blue-700" : ""}`}
        >
          0.25× slow <kbd className="text-slate-400">X</kbd>
        </button>
        <span className="mx-1 w-px self-stretch bg-slate-200" />
        {ACTIONS.map((a) => (
          <button key={a.action} type="button" onClick={() => void mark(a.action)} className={btn}>
            {a.label} <kbd className="text-slate-400">{a.key.toUpperCase()}</kbd>
          </button>
        ))}
      </div>
      <div className="flex flex-wrap gap-1.5">
        {ERRORS.map((a) => (
          <button
            key={a.action}
            type="button"
            onClick={() => void mark(a.action)}
            className={`${btn} border-red-200 text-red-700`}
          >
            {a.label} <kbd className="text-red-300">⇧{a.key}</kbd>
          </button>
        ))}
        <span className="self-center text-xs text-slate-400">
          Space play/pause · Backspace deletes the last mark
        </span>
      </div>

      <div className="text-sm">
        <p className="mb-1 text-slate-500">{marks.length} marks</p>
        <ul className="max-h-64 overflow-y-auto rounded border">
          {marks.map((m) => (
            <li key={m.id} className="flex items-center gap-3 border-b px-3 py-1 last:border-0">
              <button
                type="button"
                className="tabular-nums text-blue-700 hover:underline"
                onClick={() => {
                  if (ref.current) ref.current.currentTime = Math.max(0, m.t - 1);
                }}
              >
                {formatDuration(m.t)}.{String(Math.round((m.t % 1) * 10))}
              </button>
              <span className={m.action.endsWith("_error") ? "text-red-700" : ""}>
                {LABEL[m.action]}
              </span>
              <button
                type="button"
                onClick={() => void remove(m)}
                className="ml-auto text-slate-400 hover:text-red-600"
                aria-label="Delete mark"
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
