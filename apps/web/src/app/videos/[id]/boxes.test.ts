import { describe, expect, it } from "vitest";

import { boxesAt, samplesByTrack, stitch } from "./boxes";

const at = (x: number, track: number, h = 300) => [x, 400, x + 100, 400 + h, 1, track];

describe("player boxes over time", () => {
  it("joins a track lost for a moment (a jump) with the one that starts where it ended", () => {
    const frames = {
      "0": [at(100, 1), at(600, 2)],
      "1": [at(110, 1), at(600, 2)],
      "3": [at(130, 7), at(600, 2)], // player 1 back after 2 samples, as track 7
    };
    const root = stitch(frames);
    expect(root.get(7)).toBe(1);
    expect(root.get(2)).toBe(2); // never joined to a player who was there all along
  });

  it("doesn't join tracks far apart, too long apart, or of very different size", () => {
    expect(stitch({ "0": [at(100, 1)], "2": [at(700, 5)] }).get(5)).toBe(5);
    expect(stitch({ "0": [at(100, 1)], "20": [at(100, 5)] }).get(5)).toBe(5);
    expect(stitch({ "0": [at(100, 1)], "1": [at(100, 5, 120)] }).get(5)).toBe(5);
  });

  it("slides a box between samples and bridges a short gap", () => {
    const frames = { "0": [at(100, 1)], "2": [at(200, 1)] };
    const s = samplesByTrack(frames);
    expect(boxesAt(frames, s, 1)[0][0]).toBeCloseTo(150);
    expect(boxesAt(frames, s, 2.5)[0][0]).toBe(200); // last sample held briefly
    expect(boxesAt(frames, s, 3.5)).toEqual([]); // then gone
  });
});
