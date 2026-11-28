"use client";

import { type RefObject, useCallback, useEffect, useRef, useState } from "react";

import { formatDuration } from "@/lib/format";

const HIDE_AFTER_MS = 2500;

/** Video with the site's own controls (never the browser's), so skipping dead time never
 *  flashes a control bar, and fullscreen is the site's own container (same behaviour in and
 *  out of fullscreen). Rallies are shaded on the seek bar. */
export function RallyVideo({
  videoRef,
  src,
  poster,
  rallies,
  onTimeUpdate,
}: {
  videoRef: RefObject<HTMLVideoElement | null>;
  src: string;
  poster?: string;
  rallies: { start_t: number; end_t: number }[];
  onTimeUpdate: () => void;
}) {
  const box = useRef<HTMLDivElement>(null);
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
