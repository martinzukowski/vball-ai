import type { Metadata } from "next";
import { Suspense } from "react";

import { StatsView } from "./stats-view";

export const metadata: Metadata = { title: "Stats · VBall" };

export default function StatsPage() {
  return (
    <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-4 px-4 py-6">
      {/* Reads the route parameter and loads on the client with the user's token. */}
      <Suspense fallback={<p className="text-slate-500">Loading…</p>}>
        <StatsView />
      </Suspense>
    </main>
  );
}
