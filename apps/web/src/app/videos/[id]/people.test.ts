import { describe, expect, it } from "vitest";

import { type People, diverse, labelBoxes, moreLike, namesByTrack } from "./people";

// 6 tracks in 2-D "looks": tracks 10-12 are one person (near x), 20-22 another (near y)
function people(roster: People["roster"] = { people: [] }): People {
  const looks = [
    [1, 0],
    [0.95, 0.1],
    [0.9, 0.15],
    [0, 1],
    [0.1, 0.95],
    [0.2, 0.9],
  ];
  const vecs = new Float32Array(looks.flatMap(([a, b]) => {
    const n = Math.hypot(a, b);
    return [a / n, b / n];
  }));
  return {
    index: {
      dim: 2,
      photo: { w: 80, h: 160, cols: 32 },
      tracks: [10, 11, 12, 20, 21, 22].map((id) => ({ id, ours: 1, n: 10 })),
    },
    photosUrl: "",
    vecs,
    roster,
  };
}

describe("name grid matching", () => {
  it("first grid spreads across different looks", () => {
    const g = diverse(people(), new Set(), 2);
    expect(new Set(g.map((r) => (r < 3 ? "x" : "y")))).toEqual(new Set(["x", "y"]));
  });

  it("refills with look-alikes of the picks, never repeating", () => {
    const g = moreLike(people(), [0], new Set([0]), 2);
    expect(g).toEqual([1, 2]);
  });

  it("names picked tracks and confident look-alikes only", () => {
    const names = namesByTrack(people({ people: [{ name: "Martin", tracks: [10] }] }));
    expect(names.get(10)?.name).toBe("Martin");
    expect(names.get(12)?.name).toBe("Martin"); // looks like him
    expect(names.has(20)).toBe(false); // someone else
  });

  // The owner's report: one name typed, one photo picked, and every teammate's box got the name.
  const box = (track: number, x = 0) => [x, 400, x + 100, 700, 1, track];

  it("never gives a name to someone on screen at the same time as the picked person", () => {
    const frames = { "0": [box(10), box(11)], "1": [box(10), box(12)], "50": [box(12)] };
    const names = namesByTrack(people({ people: [{ name: "Martin", tracks: [10] }] }), frames);
    expect(names.has(11)).toBe(false); // next to Martin, so not Martin, however alike
    expect(names.has(12)).toBe(false); // also seen next to him in frame 1
  });

  it("still names a look-alike from a moment the picked person isn't on screen", () => {
    const frames = { "0": [box(10)], "50": [box(11)] };
    const names = namesByTrack(people({ people: [{ name: "Martin", tracks: [10] }] }), frames);
    expect(names.get(11)?.name).toBe("Martin");
  });

  it("puts each name on one box per frame: the picked one, else the closest look-alike", () => {
    const names = namesByTrack(people({ people: [{ name: "Martin", tracks: [10] }] }));
    expect(labelBoxes([box(12), box(10), box(11)], names)).toEqual([undefined, "Martin", undefined]);
    expect(labelBoxes([box(12), box(11)], names)).toEqual([undefined, "Martin"]); // 11 is closer
    expect(labelBoxes([box(20), box(-1)], names)).toEqual([undefined, undefined]);
  });

  // The owner's second report: a look-alike teammate (same kit) kept getting his name.
  it("a photo left unpicked for a name keeps that look-alike (and those near him) from it", () => {
    const roster = { people: [{ name: "Martin", tracks: [10], not_tracks: [11] }] };
    const names = namesByTrack(people(roster));
    expect(names.has(11)).toBe(false); // ruled out
    expect(names.has(12)).toBe(false); // closer to 11 (not him) than the margin allows
  });

  it("a teammate seen next to the picked person becomes a 'not him' example everywhere", () => {
    // 11 stands next to Martin (10) in frame 0; later 12, who looks most like 11, is alone.
    const frames = { "0": [box(10, 100), box(11, 600)], "50": [box(12, 300)] };
    const names = namesByTrack(people({ people: [{ name: "Martin", tracks: [10] }] }), frames);
    expect(names.has(12)).toBe(false);
  });

  it("a pick names the whole player even when the tracker split them in two", () => {
    const frames = { "0": [box(10, 100)], "2": [box(20, 110)] }; // 20 continues 10 after a jump
    const names = namesByTrack(people({ people: [{ name: "Martin", tracks: [10] }] }), frames);
    expect(names.get(20)?.name).toBe("Martin");
  });
});
