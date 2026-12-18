import { describe, expect, it } from "vitest";

import { type Moment, playerRows } from "./player-stats";

const m = (t: number, type: string | null, team: "near" | "far" | null, track: number): Moment => ({
  t,
  rally: 1,
  type,
  team,
  track,
});

describe("playerRows", () => {
  it("counts our named players' touches by type, most touches first", () => {
    const names = new Map([
      [1, { name: "Martin", score: 1 }],
      [2, { name: "Ana", score: 0.5 }],
      [3, { name: "Martin", score: 0.2 }], // another appearance of the same person
    ]);
    const rows = playerRows(
      [
        m(1, "Serve", "near", 1),
        m(2, "Attack", "near", 3),
        m(3, "Set", "near", 2),
        m(4, "Dig", "far", 1), // their side: not ours, whoever is nearest
        m(5, "Dig", null, 1), // side unknown
        m(6, "Dig", "near", 9), // nobody named
        m(7, null, "near", 2), // no type: total only
      ],
      names,
    );
    expect(rows.map((r) => [r.name, r.total.length])).toEqual([
      ["Martin", 2],
      ["Ana", 2],
    ]);
    expect(rows[0].byType.Serve?.length).toBe(1);
    expect(rows[0].byType.Attack?.map((x) => x.t)).toEqual([2]);
    expect(rows[1].byType.Set?.length).toBe(1);
    expect(rows[0].byType.Dig).toBeUndefined();
  });
});
