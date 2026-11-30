import { describe, expect, it } from "vitest";

import { type People, diverse, moreLike, namesByTrack } from "./people";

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
    expect(names.get(10)).toBe("Martin");
    expect(names.get(12)).toBe("Martin"); // looks like him
    expect(names.has(20)).toBe(false); // someone else
  });
});
