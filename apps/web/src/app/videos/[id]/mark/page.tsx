import type { Metadata } from "next";
import { Suspense } from "react";

import { TouchMarker } from "./touch-marker";

export const metadata: Metadata = { title: "Mark touches · VBall" };

export default function MarkTouchesPage() {
  return (
    <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-3 px-4 py-4">
      <Suspense fallback={<p className="text-slate-500">Loading…</p>}>
        <TouchMarker />
      </Suspense>
    </main>
  );
}
