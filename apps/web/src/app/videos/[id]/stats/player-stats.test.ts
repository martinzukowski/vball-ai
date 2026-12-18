import { describe, expect, it } from "vitest";

import { type Moment, playerStats, toucher, where } from "./player-stats";

const m = (
  t: number,
  type: string | null,
  team: "near" | "far" | null,
  x: number | null = 500,
  y: number | null = 500,
): Moment => ({ t, rally: 1, type, team, track: -1, x, y });

// Boxes [x0, y0, x1, y1, ours, track] in thousandths; 200 tall.
const ME = [450, 450, 550, 650, 1, 1];
const MATE = [700, 450, 800, 650, 1, 2];
const OPP = [100, 100, 140, 180, 0, 3];

describe("where / toucher", () => {
  it("measures distance in box heights and height above the box", () => {
    expect(where(500, 500, ME).d).toBe(0); // inside
    expect(where(500, 350, ME).above).toBeCloseTo(0.5); // 100 above a 200-tall box
    expect(where(600, 500, ME).d).toBeCloseTo((50 * 16) / 9 / 200);
  });

  it("finds the one player the ball is at", () => {
    expect(toucher(500, 500, [ME, MATE])).toEqual({ box: ME });
    expect(toucher(500, 360, [ME, MATE])).toEqual({ box: ME }); // above the head: hands
    expect(toucher(500, 250, [ME, MATE])).toEqual({ why: "away" }); // a full box above
    expect(toucher(630, 550, [ME, MATE])).toEqual({ why: "away" }); // between the two
  });

  it("gives up when someone else is close", () => {
    const close = [540, 450, 640, 650, 1, 2]; // shoulder to shoulder
    expect(toucher(500, 500, [ME, close])).toEqual({ why: "crowded" });
  });
});

describe("playerStats", () => {
  const names = new Map([[1, { name: "Martin", score: 2 }]]);
  const players = { fps: 5, frames: { "10": [ME, MATE, OPP], "11": [ME, MATE, OPP] } };

  it("counts only touches at a named player of ours, and says why others were left out", () => {
    const { rows, leftOut } = playerStats(
      [
        m(2.0, "Set", "near", 500, 500), // at Martin
        m(2.1, "Attack", null, 500, 380), // side unknown, ball above Martin's head: counts
        m(2.05, "Dig", "far"), // the other team's touch by the play order
        m(2.0, "Dig", "near", 750, 500), // at the unnamed teammate
        m(2.0, "Set", "near", 120, 140), // at the opponent's box
        m(2.0, "Set", "near", 300, 900), // nowhere near anyone
        m(2.0, "Set", "near", null, null), // no ball position
        m(9.0, "Set", "near", 500, 500), // no boxes at that time
      ],
      names,
      players,
    );
    expect(rows.map((r) => [r.name, r.total.length])).toEqual([["Martin", 2]]);
    expect(rows[0].byType.Set?.length).toBe(1);
    expect(rows[0].byType.Attack?.length).toBe(1);
    expect(leftOut).toEqual({
      theirs: 1,
      noBall: 2,
      away: 1,
      crowded: 0,
      notOurs: 1,
      unnamed: 1,
    });
  });

  it("gives a name only to the best look-alike on screen, as the video page labels it", () => {
    // The opponent is a weaker look-alike of Martin (as teammates in the same kit can be):
    // while Martin is on screen, the name is his, so a touch at the look-alike isn't Martin's.
    const lookAlike = new Map([
      [1, { name: "Martin", score: 2 }],
      [3, { name: "Martin", score: 0.05 }],
    ]);
    const { rows, leftOut } = playerStats(
      [m(2.0, "Attack", "near", 120, 140), m(2.0, "Set", "near", 500, 500)],
      lookAlike,
      players,
    );
    expect(rows.map((r) => [r.name, r.total.map((x) => x.type)])).toEqual([
      ["Martin", ["Set"]],
    ]);
    expect(leftOut.notOurs).toBe(1);
  });
});
