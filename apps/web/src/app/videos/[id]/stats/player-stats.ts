import type { components } from "@/lib/api/schema";

import type { Named } from "../people";

export type Moment = components["schemas"]["MomentOut"];

// Columns of the per-player table (Balltime-style type names, as the worker writes them).
export const PLAYER_TYPES = ["Serve", "Reception", "Set", "Attack", "Dig"] as const;

export type PlayerRow = {
  name: string;
  total: Moment[];
  byType: Record<string, Moment[]>;
};

/** Our named players' touches: a touch counts for a name when it is on our (near) side and the
 *  nearest tracked player is that name's best match. Rough: the nearest player isn't always the
 *  one who touched the ball, and names are look-alike guesses beyond the owner's picks. */
export function playerRows(moments: Moment[], names: Map<number, Named>): PlayerRow[] {
  const rows = new Map<string, PlayerRow>();
  for (const m of moments) {
    if (m.team !== "near" || m.track < 0) continue;
    const named = names.get(m.track);
    if (!named) continue;
    let row = rows.get(named.name);
    if (!row) {
      row = { name: named.name, total: [], byType: {} };
      rows.set(named.name, row);
    }
    row.total.push(m);
    if (m.type) (row.byType[m.type] ??= []).push(m);
  }
  return [...rows.values()].sort((a, b) => b.total.length - a.total.length);
}
