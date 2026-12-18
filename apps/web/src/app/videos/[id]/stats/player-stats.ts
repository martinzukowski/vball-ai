import type { components } from "@/lib/api/schema";

import { type Frames, boxesAt, samplesByTrack } from "../boxes";
import { type Named, labelBoxes } from "../people";

export type Moment = components["schemas"]["MomentOut"];

// Columns of the per-player table (Balltime-style type names, as the worker writes them).
export const PLAYER_TYPES = ["Serve", "Reception", "Set", "Attack", "Dig"] as const;

// Who touched it: strict on purpose (owner, 2026-12-18: on Alan Song the old "nearest player
// within a box height" rule credited him 13 touches and 1 was his). Rules of thumb, not tuned on
// any video; distances in heights of the player's box, as in vball_ml.touches.
const ASPECT = 16 / 9; // positions are fractions of width / height
export const AT_BODY = 0.2; // the ball is on (or just off) the player's box...
export const ABOVE_HEAD = 0.6; // ...or above it, within this (hands up: sets, attacks, blocks)
const SIDE_SLACK = 0.25; // ...and not more than this (box widths) beside it
export const CROWD = 0.5; // anyone else this close: can't tell who touched it

export type PlayerRow = {
  name: string;
  total: Moment[];
  byType: Record<string, Moment[]>;
};

export type LeftOut = {
  theirs: number; // the play order says the other team touched it
  noBall: number; // no ball position or no player boxes at that moment
  away: number; // the ball wasn't at anyone's body
  crowded: number; // more than one player at the ball
  notOurs: number; // the player at the ball isn't on our side
  unnamed: number; // one of ours, not named
};

export type PlayerStats = { rows: PlayerRow[]; leftOut: LeftOut };

/** Distance from the ball to a box (in box heights) and how far above its top the ball is. */
export function where(bx: number, by: number, box: number[]): { d: number; above: number } {
  const [x0, y0, x1, y1] = box;
  const h = Math.max(y1 - y0, 1);
  const dx = Math.max(x0 - bx, bx - x1, 0) * ASPECT;
  const dy = Math.max(y0 - by, by - y1, 0);
  return { d: Math.hypot(dx, dy) / h, above: (y0 - by) / h };
}

function atBody(bx: number, by: number, box: number[]): boolean {
  const { d, above } = where(bx, by, box);
  if (d <= AT_BODY) return true;
  const w = box[2] - box[0];
  const beside = bx >= box[0] - SIDE_SLACK * w && bx <= box[2] + SIDE_SLACK * w;
  return beside && above > 0 && above <= ABOVE_HEAD;
}

/** The one player box the ball is at (index into `boxes`), or why there isn't one. */
export function toucher(
  bx: number,
  by: number,
  boxes: number[][],
): { box: number[] } | { why: "away" | "crowded" } {
  const at = boxes.filter((b) => atBody(bx, by, b));
  if (at.length === 0) return { why: "away" };
  if (at.length > 1) return { why: "crowded" };
  const others = boxes.filter((b) => b !== at[0] && where(bx, by, b).d <= CROWD);
  return others.length ? { why: "crowded" } : { box: at[0] };
}

/** Our named players' touches, counted only when it's clear who touched the ball: the ball is
 *  at one player's body at that moment (boxes slide between their 5 fps samples, as drawn on the
 *  video page), nobody else is close, and the video page would label that box with a name at
 *  that moment (named people are ours, as on the video page). Touches it can't be sure of are
 *  left out and counted by reason. */
export function playerStats(
  moments: Moment[],
  names: Map<number, Named>,
  players: { fps: number; frames: Frames },
): PlayerStats {
  const samples = samplesByTrack(players.frames);
  const rows = new Map<string, PlayerRow>();
  const leftOut: LeftOut = { theirs: 0, noBall: 0, away: 0, crowded: 0, notOurs: 0, unnamed: 0 };
  for (const m of moments) {
    if (m.team === "far") {
      leftOut.theirs++;
      continue;
    }
    if (m.x == null || m.y == null) {
      leftOut.noBall++;
      continue;
    }
    const boxes = boxesAt(players.frames, samples, m.t * players.fps);
    if (boxes.length === 0) {
      leftOut.noBall++;
      continue;
    }
    const hit = toucher(m.x, m.y, boxes);
    if ("why" in hit) {
      leftOut[hit.why]++;
      continue;
    }
    // The name shown on that box on the video page: names are look-alike candidates, and each
    // name goes only to the best candidate on screen (labelBoxes), never to every look-alike.
    const name = labelBoxes(boxes, names)[boxes.indexOf(hit.box)];
    if (!name) {
      if (hit.box[4] < 0.5) leftOut.notOurs++;
      else leftOut.unnamed++;
      continue;
    }
    let row = rows.get(name);
    if (!row) {
      row = { name, total: [], byType: {} };
      rows.set(name, row);
    }
    row.total.push(m);
    if (m.type) (row.byType[m.type] ??= []).push(m);
  }
  return {
    rows: [...rows.values()].sort((a, b) => b.total.length - a.total.length),
    leftOut,
  };
}
