import { describe, expect, it } from "vitest";

import { boxesAt, samplesByTrack } from "./boxes";

const at = (x: number, track: number, h = 300) => [x, 400, x + 100, 400 + h, 1, track];

describe("player boxes over time", () => {
  it("slides a box between samples and bridges a short gap", () => {
    const frames = { "0": [at(100, 1)], "2": [at(200, 1)] };
    const s = samplesByTrack(frames);
    expect(boxesAt(frames, s, 1)[0][0]).toBeCloseTo(150);
    expect(boxesAt(frames, s, 2.5)[0][0]).toBe(200); // last sample held briefly
    expect(boxesAt(frames, s, 3.5)).toEqual([]); // then gone
  });
});
