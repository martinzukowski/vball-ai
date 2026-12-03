"use client";

import { type RefObject, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { formatDuration } from "@/lib/format";

import { type Samples, boxesAt, samplesByTrack } from "./boxes";
import { type Named, labelBoxes } from "./people";

const HIDE_AFTER_MS = 2500;
const TRAIL = 15; // frames of ball path drawn behind the current position (0.5 s at 30 fps)

export type BallTrack = { fps: number; x: (number | null)[]; y: (number | null)[] };

export type PlayerTracks = { fps: number; frames: Record<string, number[][]> };

/** Draw the recent ball path and/or our players' boxes over the picture (object-contain:
 *  account for letterboxing). */
function drawOverlay(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  ball: BallTrack | null | undefined,
  players: PlayerTracks | null | undefined,
  names?: Map<number, Named> | null,
  samples?: Samples | null,
) {
  const w = video.clientWidth;
  const h = video.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const vw = video.videoWidth || 16;
  const vh = video.videoHeight || 9;
  const scale = Math.min(w / vw, h / vh);
  const ox = (w - vw * scale) / 2;
  const oy = (h - vh * scale) / 2;
  const px = (v: number) => ox + (v / 1000) * vw * scale;
  const py = (v: number) => oy + (v / 1000) * vh * scale;
  if (players) {
    // boxes exist at players.fps; each player's box slides between its samples
    const ft = video.currentTime * players.fps;
    const f = Math.floor(ft);
    const boxes = samples
      ? boxesAt(players.frames, samples, ft)
      : (players.frames[String(f)] ?? players.frames[String(f - 1)] ?? []);
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "rgba(40,220,90,0.95)";
    ctx.font = "600 12px Inter, sans-serif";
    const named = names && names.size > 0 ? labelBoxes(boxes, names) : null;
    for (const [k, [x0, y0, x1, y1, ours]] of boxes.entries()) {
      // With names saved, named people are ours; otherwise the automatic near-side guess.
      const name = named ? named[k] : undefined;
      if (named ? !name : !ours) continue;
      ctx.strokeRect(px(x0), py(y0), px(x1) - px(x0), py(y1) - py(y0));
      if (name) {
        const tw = ctx.measureText(name).width + 8;
        ctx.fillStyle = "rgba(40,220,90,0.95)";
        ctx.fillRect(px(x0), py(y0) - 16, tw, 16);
        ctx.fillStyle = "#06290f";
        ctx.fillText(name, px(x0) + 4, py(y0) - 4);
      }
    }
  }
  if (ball) {
    const now = Math.floor(video.currentTime * ball.fps);
    for (let k = TRAIL - 1; k >= 0; k--) {
      const i = now - k;
      const x = ball.x[i];
      const y = ball.y[i];
      if (i < 0 || x == null || y == null) continue;
      ctx.beginPath();
      ctx.arc(px(x), py(y), k === 0 ? 6 : 3, 0, Math.PI * 2);
      ctx.fillStyle =
        k === 0 ? "rgba(255,90,40,0.95)" : `rgba(255,220,0,${0.85 - k / TRAIL / 1.3})`;
      ctx.fill();
    }
  }
}

/** Video with the site's own controls (never the browser's), so skipping dead time never
 *  flashes a control bar, and fullscreen is the site's own container (same behaviour in and
 *  out of fullscreen). Rallies are shaded on the seek bar. */
export function RallyVideo({
  videoRef,
  src,
  poster,
  rallies,
  onTimeUpdate,
  ball,
  players,
  names,
  touches,
}: {
  videoRef: RefObject<HTMLVideoElement | null>;
  src: string;
  poster?: string;
  rallies: { start_t: number; end_t: number }[];
  onTimeUpdate: () => void;
  ball?: BallTrack | null;
  players?: PlayerTracks | null;
  names?: Map<number, Named> | null;
  touches?: number[] | null; // ball touch times (s): ticks on the seek bar
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const samples = useMemo(() => (players ? samplesByTrack(players.frames) : null), [players]);
  const hideTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [muted, setMuted] = useState(false);
  const [full, setFull] = useState(false);
  const [visible, setVisible] = useState(true);

  const nudge = useCallback(() => {
    setVisible(true);
    clearTimeout(hideTimer.current);
    hideTimer.current = setTimeout(() => {
      if (videoRef.current && !videoRef.current.paused) setVisible(false);
    }, HIDE_AFTER_MS);
  }, [videoRef]);

  const togglePlay = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) void v.play();
    else v.pause();
  }, [videoRef]);

  const toggleFull = useCallback(() => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void box.current?.requestFullscreen();
  }, []);

  useEffect(() => {
    const onChange = () => setFull(document.fullscreenElement === box.current);
    document.addEventListener("fullscreenchange", onChange);
    return () => {
      document.removeEventListener("fullscreenchange", onChange);
      clearTimeout(hideTimer.current);
    };
  }, []);

  // Overlay: redraw every animation frame while shown (smooth even between timeupdates).
  useEffect(() => {
    const c = canvas.current;
    const v = videoRef.current;
    if (!c || !v) return;
    if (!ball && !players) {
      c.getContext("2d")?.clearRect(0, 0, c.width, c.height);
      return;
    }
    let raf = 0;
    const loop = () => {
      drawOverlay(c, v, ball, players, names, samples);
      raf = requestAnimationFrame(loop);
    };
    loop();
    return () => cancelAnimationFrame(raf);
  }, [ball, players, names, samples, videoRef]);

  function onKey(e: React.KeyboardEvent) {
    const v = videoRef.current;
    if (!v) return;
    if (e.key === " " || e.key === "k") togglePlay();
    else if (e.key === "ArrowRight") v.currentTime = Math.min(v.duration, v.currentTime + 5);
    else if (e.key === "ArrowLeft") v.currentTime = Math.max(0, v.currentTime - 5);
    else if (e.key === "f") toggleFull();
    else if (e.key === "m") v.muted = !v.muted;
    else return;
    e.preventDefault();
    nudge();
  }

  const show = visible || !playing;
  return (
    <div
      ref={box}
      tabIndex={0}
      onKeyDown={onKey}
      onPointerMove={nudge}
      onPointerDown={nudge}
      className={`group relative overflow-hidden bg-black outline-none ${
        full ? "flex items-center" : "rounded-lg"
      } ${show ? "" : "cursor-none"}`}
    >
      <video
        ref={videoRef}
        src={src}
        poster={poster}
        playsInline
        preload="metadata"
        onClick={togglePlay}
        onDoubleClick={toggleFull}
        onPlay={() => {
          setPlaying(true);
          nudge();
        }}
        onPause={() => setPlaying(false)}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
        onVolumeChange={(e) => setMuted(e.currentTarget.muted)}
        onTimeUpdate={(e) => {
          setTime(e.currentTarget.currentTime);
          onTimeUpdate();
        }}
        className={`w-full object-contain ${full ? "h-full" : "aspect-video"}`}
      />
      <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full" />
      <div
        className={`absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/70 to-transparent px-3 pt-6 pb-2 text-white transition-opacity duration-200 ${
          show ? "opacity-100" : "pointer-events-none opacity-0"
        }`}
      >
        <div className="relative h-4">
          {/* Drawn seek bar (track, rallies, progress, handle); an invisible range input on
              top does the dragging and keyboard seeking. */}
          <div className="pointer-events-none absolute inset-x-0 top-1.5 h-1 rounded-full bg-white/25">
            {duration > 0 &&
              rallies.map((r) => (
                <div
                  key={r.start_t}
                  className="absolute inset-y-0 rounded-sm bg-sky-300/70"
                  style={{
                    left: `${(r.start_t / duration) * 100}%`,
                    width: `${Math.max(0.2, ((r.end_t - r.start_t) / duration) * 100)}%`,
                  }}
                />
              ))}
            {duration > 0 &&
              touches?.map((t) => (
                <div
                  key={t}
                  className="absolute -inset-y-0.5 w-px bg-amber-300"
                  style={{ left: `${(t / duration) * 100}%` }}
                />
              ))}
            <div
              className="absolute inset-y-0 left-0 rounded-full bg-white/80"
              style={{ width: `${duration ? (time / duration) * 100 : 0}%` }}
            />
            <div
              className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white shadow"
              style={{ left: `${duration ? (time / duration) * 100 : 0}%` }}
            />
          </div>
          <input
            type="range"
            aria-label="Seek"
            min={0}
            max={duration || 0}
            step={0.1}
            value={time}
            onChange={(e) => {
              const v = videoRef.current;
              if (v) v.currentTime = Number(e.target.value);
            }}
            className="absolute inset-0 w-full cursor-pointer opacity-0"
          />
        </div>
        <div className="mt-1 flex items-center gap-3 text-sm">
          <button type="button" onClick={togglePlay} aria-label={playing ? "Pause" : "Play"}>
            {playing ? "❚❚" : "▶"}
          </button>
          <span className="tabular-nums">
            {formatDuration(time)} / {formatDuration(duration)}
          </span>
          <span className="flex-1" />
          <button
            type="button"
            onClick={() => {
              const v = videoRef.current;
              if (v) v.muted = !v.muted;
            }}
            aria-label={muted ? "Unmute" : "Mute"}
          >
            {muted ? "🔇" : "🔊"}
          </button>
          <button
            type="button"
            onClick={toggleFull}
            aria-label={full ? "Exit fullscreen" : "Fullscreen"}
          >
            {full ? "⤡" : "⤢"}
          </button>
        </div>
      </div>
    </div>
  );
}
