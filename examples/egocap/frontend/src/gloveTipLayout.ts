// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Where the lettered controls of the fingertips are drawn in the controller–glove offset tool's picture.
 *
 * A fingertip's control normally sits just beyond the fingertip. Before a hand is fitted its fingertips can
 * project onto one another, and controls drawn on them would cover each other: only the top one could be read
 * or clicked. So controls that would overlap are fanned out on a ring round the fingertips they belong to, each
 * joined to its fingertip by a line, and no two controls ever overlap, however the fingertips fall.
 *
 * Everything here is plain geometry in one unit of length, whichever the caller draws in.
 */

/** A fingertip to place a control for. */
export interface TipAnchor {
  /** What tells this fingertip from the others; the result is keyed by it. */
  key: string;
  /** Where the fingertip is drawn, across. */
  x: number;
  /** Where the fingertip is drawn, down. */
  y: number;
  /** The direction a lone control is put in from its fingertip, across: any length, zero for straight up. */
  awayX?: number;
  /** That direction, down. */
  awayY?: number;
}

/** The sizes a layout is made with, in the unit the fingertips are given in. */
export interface TipLayoutSizes {
  /** The radius of a control. */
  radius: number;
  /** The least room between two controls' edges. */
  gap: number;
  /** How far from its fingertip a lone control's middle is put. */
  reach: number;
  /** The box every control is kept inside when it has room for them; none when there is no such box. */
  bounds?: { left: number; top: number; right: number; bottom: number };
}

/** Where one fingertip's control is drawn. */
export interface TipLabel {
  /** The middle of the control, across. */
  x: number;
  /** The middle of the control, down. */
  y: number;
  /** Whether the control shares a ring with others, having been moved off where it would sit alone. */
  fanned: boolean;
}

/** A point, across then down. */
type Point = [number, number];

/** Fingertips nearer one another than this share of a control's radius count as being in one place. */
const SAME_PLACE = 0.05;

/** The direction of a vector as a unit vector, or straight up for one with no length. */
function unit(x: number, y: number): Point {
  const length = Math.hypot(x, y);
  return length > 1e-9 ? [x / length, y / length] : [0, -1];
}

/** A value held inside a range; the middle of the range when the range is too short to hold anything. */
function held(value: number, low: number, high: number): number {
  return low > high ? (low + high) / 2 : Math.min(high, Math.max(low, value));
}

/** Where a control that shares its fingertip with no other is put: beyond the fingertip, or on its near side
 * where the far side is outside the box. */
function alone(anchor: TipAnchor, sizes: TipLayoutSizes): Point {
  const [dx, dy] = unit(anchor.awayX ?? 0, anchor.awayY ?? 0);
  const beyond: Point = [anchor.x + sizes.reach * dx, anchor.y + sizes.reach * dy];
  const { bounds, radius } = sizes;
  if (bounds === undefined) return beyond;
  /** Whether a control with its middle at a point lies wholly inside the box. */
  const inside = ([x, y]: Point) => x >= bounds.left + radius && x <= bounds.right - radius && y >= bounds.top + radius && y <= bounds.bottom - radius;
  if (inside(beyond)) return beyond;
  // The other side of the fingertip keeps the control beside the fingertip and not on it.
  const before: Point = [anchor.x - sizes.reach * dx, anchor.y - sizes.reach * dy];
  if (inside(before)) return before;
  return [held(beyond[0], bounds.left + radius, bounds.right - radius), held(beyond[1], bounds.top + radius, bounds.bottom - radius)];
}

/**
 * Where the controls of fingertips that would overlap are put: evenly round a ring about the middle of the
 * fingertips, wide enough that neighbours keep their distance, each on the side of the ring its fingertip is on.
 * Fingertips in one place are taken in the order given, the first at the top and the rest clockwise.
 */
function ring(anchors: TipAnchor[], sizes: TipLayoutSizes): Point[] {
  const count = anchors.length;
  const apart = 2 * sizes.radius + sizes.gap;
  const radius = Math.max(sizes.reach, apart / (2 * Math.sin(Math.PI / count)));
  let centreX = anchors.reduce((sum, anchor) => sum + anchor.x, 0) / count;
  let centreY = anchors.reduce((sum, anchor) => sum + anchor.y, 0) / count;
  const angles = anchors.map((anchor) => (Math.hypot(anchor.x - centreX, anchor.y - centreY) > SAME_PLACE * sizes.radius ? Math.atan2(anchor.y - centreY, anchor.x - centreX) : null));
  // Round the ring in the order the fingertips lie round its middle, so the joining lines cross as little as
  // they can; fingertips at the middle itself have no side and keep the order they were given in.
  const order = anchors.map((_anchor, at) => at).sort((a, b) => (angles[a] ?? -Math.PI) - (angles[b] ?? -Math.PI) || a - b);
  // The ring is turned so that its places lie nearest the fingertips they are for: by the mean of what each
  // fingertip's own angle would turn it by. With every fingertip at the middle the first place is the top.
  let [sine, cosine] = [0, 0];
  order.forEach((member, place) => {
    const angle = angles[member];
    if (angle === null) return;
    sine += Math.sin(angle - (2 * Math.PI * place) / count);
    cosine += Math.cos(angle - (2 * Math.PI * place) / count);
  });
  const turn = Math.hypot(sine, cosine) > 1e-9 ? Math.atan2(sine, cosine) : -Math.PI / 2;
  if (sizes.bounds !== undefined) {
    // The whole ring moves, never one control of it: moving one would bring it onto its neighbour.
    const reach = radius + sizes.radius;
    centreX = held(centreX, sizes.bounds.left + reach, sizes.bounds.right - reach);
    centreY = held(centreY, sizes.bounds.top + reach, sizes.bounds.bottom - reach);
  }
  const places: Point[] = new Array<Point>(count);
  order.forEach((member, place) => {
    const angle = turn + (2 * Math.PI * place) / count;
    places[member] = [centreX + radius * Math.cos(angle), centreY + radius * Math.sin(angle)];
  });
  return places;
}

/**
 * Where to draw each fingertip's control so that no two overlap: their middles are at least two radii and the
 * gap apart, whatever the fingertips' positions, all in one place included. A fingertip whose control would
 * overlap no other keeps it beside the fingertip. The result is keyed as the fingertips are, and is the same
 * for the same fingertips in the same order.
 */
export function layoutTipLabels(anchors: TipAnchor[], sizes: TipLayoutSizes): Map<string, TipLabel> {
  const apart = 2 * sizes.radius + sizes.gap;
  // Each fingertip starts in a group of its own; groups whose controls would overlap are joined and laid out
  // again as one ring, until none overlap. One ring of them all never overlaps itself, so this ends.
  let groups: number[][] = anchors.map((_anchor, at) => [at]);
  for (;;) {
    const placed: Point[] = new Array<Point>(anchors.length);
    for (const group of groups) {
      const members = group.map((at) => anchors[at]);
      const points = group.length === 1 ? [alone(members[0], sizes)] : ring(members, sizes);
      group.forEach((at, position) => (placed[at] = points[position]));
    }
    const clash = firstClash(groups, placed, apart);
    if (clash === null) {
      const fanned = new Set(groups.filter((group) => group.length > 1).flat());
      return new Map(anchors.map((anchor, at) => [anchor.key, { x: placed[at][0], y: placed[at][1], fanned: fanned.has(at) }]));
    }
    const [first, second] = clash;
    // Joined in the order the fingertips were given, so the outcome does not depend on which clash was found.
    const joined = [...groups[first], ...groups[second]].sort((a, b) => a - b);
    groups = [...groups.filter((_group, at) => at !== first && at !== second), joined].sort((a, b) => a[0] - b[0]);
  }
}

/** The first two groups, in order, that hold controls nearer one another than `apart`; null when none do. */
function firstClash(groups: number[][], placed: Point[], apart: number): [number, number] | null {
  for (let first = 0; first < groups.length; first++) {
    for (let second = first + 1; second < groups.length; second++) {
      const near = groups[first].some((a) => groups[second].some((b) => Math.hypot(placed[a][0] - placed[b][0], placed[a][1] - placed[b][1]) < apart - 1e-9));
      if (near) return [first, second];
    }
  }
  return null;
}
