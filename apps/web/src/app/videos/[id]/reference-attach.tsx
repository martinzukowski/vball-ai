"use client";

import { useRef, useState } from "react";

import { apiErrorMessage, authedApi } from "@/lib/api/authed";
import type { components } from "@/lib/api/schema";

type Rallies = components["schemas"]["RalliesOut"];

/** Small "Attach reference cut" link: upload a reference export of this match (e.g. Balltime's
 *  condensed cut); the server lines it up with the video and shows the agreement card. */
export function ReferenceAttach({
  videoId,
  job,
  onQueued,
}: {
  videoId: string;
  job: Rallies["reference_job"];
  onQueued: (d: Rallies) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const working = status !== null || job?.state === "queued" || job?.state === "running";

  async function attach(file: File) {
    setError(null);
    setStatus("Uploading 0%");
    const api = authedApi();
    const params = { params: { path: { video_id: videoId } } };
    const up = await api.POST("/videos/{video_id}/reference/upload", {
      ...params,
      body: { size_bytes: file.size, content_type: file.type || "video/mp4" },
    });
    if (!up.data) {
      setStatus(null);
      return setError(apiErrorMessage(up.error, up.response.status));
    }
    const { url, key, content_type } = up.data;
    const ok = await new Promise<boolean>((resolve) => {
      const xhr = new XMLHttpRequest();
      xhr.open("PUT", url);
      xhr.setRequestHeader("Content-Type", content_type);
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) setStatus(`Uploading ${Math.round((e.loaded / e.total) * 100)}%`);
      };
      xhr.onload = () => resolve(xhr.status >= 200 && xhr.status < 300);
      xhr.onerror = () => resolve(false);
      xhr.send(file);
    });
    if (!ok) {
      setStatus(null);
      return setError("Upload failed. Check your connection and try again.");
    }
    const res = await api.POST("/videos/{video_id}/reference", {
      ...params,
      body: { key, source: "balltime" },
    });
    setStatus(null);
    if (res.data) onQueued(res.data);
    else setError(apiErrorMessage(res.error, res.response.status));
  }

  return (
    <div className="mt-2 text-xs text-slate-500">
      <input
        ref={input}
        type="file"
        accept="video/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (f) void attach(f);
        }}
      />
      {status ? (
        <span>{status}</span>
      ) : job?.state === "queued" || job?.state === "running" ? (
        <span>Lining up the reference cut…</span>
      ) : (
        <button
          type="button"
          disabled={working}
          onClick={() => input.current?.click()}
          className="underline hover:text-slate-700"
        >
          Attach reference cut
        </button>
      )}
      {job?.state === "failed" && !status && (
        <span className="ml-2 text-red-700">{job.error_message}</span>
      )}
      {error && <span className="ml-2 text-red-700">{error}</span>}
    </div>
  );
}
