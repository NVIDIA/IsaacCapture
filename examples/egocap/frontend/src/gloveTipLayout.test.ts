// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Where the fingertips' lettered controls are drawn: beside a lone fingertip, and fanned out wherever they would overlap. */
import { describe, expect, it } from "vitest";
import { layoutTipLabels, type TipAnchor, type TipLabel, type TipLayoutSizes } from "./gloveTipLayout";

/** Controls 9 across the radius with 2 between them, so two middles are never nearer than 20. */
const SIZES: TipLayoutSizes = { radius: 9, gap: 2, reach: 18 };
const APART = 20;

const anchor = (key: string, x: number, y: number, away?: [number, number]): TipAnchor => ({ key, x, y, awayX: away?.[0], awayY: away?.[1] });
const at = (labels: Map<string, TipLabel>, key: string): TipLabel => labels.get(key) as TipLabel;

/** The least distance between any two controls of a layout. */
function nearest(labels: Map<string, TipLabel>): number {
  const all = Array.from(labels.values());
  let least = Infinity;
  for (let first = 0; first < all.length; first++) {
    for (let second = first + 1; second < all.length; second++) least = Math.min(least, Math.hypot(all[first].x - all[second].x, all[first].y - all[second].y));
  }
  return least;
}

/** A repeatable run of numbers from 0 up to 1, so a test over many layouts fails the same way every time. */
function numbers(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return state / 4294967296;
  };
}

describe("a fingertip whose control overlaps no other", () => {
  it("has it beside the fingertip, in the direction given, or straight up without one", () => {
    const labels = layoutTipLabels([anchor("a", 100, 100, [3, 4]), anchor("b", 300, 100), anchor("c", 500, 100, [0, 0])], SIZES);
    expect(at(labels, "a")).toEqual({ x: 100 + 18 * 0.6, y: 100 + 18 * 0.8, fanned: false });
    expect(at(labels, "b")).toEqual({ x: 300, y: 82, fanned: false });
    expect(at(labels, "c")).toEqual({ x: 500, y: 82, fanned: false });
  });

  it("has it on the near side of the fingertip where the far side is outside the box, and inside the box in a corner", () => {
    const bounds = { left: 0, top: 0, right: 640, bottom: 480 };
    const labels = layoutTipLabels([anchor("top", 320, 12), anchor("fine", 320, 240), anchor("corner", 4, 4, [-1, -1])], { ...SIZES, bounds });
    // Straight up from (320, 12) is 6 from the top edge, less than the control's radius: it goes below.
    expect(at(labels, "top")).toEqual({ x: 320, y: 30, fanned: false });
    expect(at(labels, "fine")).toEqual({ x: 320, y: 222, fanned: false });
    const corner = at(labels, "corner");
    expect(corner.x).toBeCloseTo(4 + 18 / Math.SQRT2);
    expect(corner.y).toBeCloseTo(4 + 18 / Math.SQRT2);
  });

  it("is held inside the box where neither side of the fingertip has room", () => {
    const labels = layoutTipLabels([anchor("a", 10, 10, [1, 0])], { ...SIZES, bounds: { left: 0, top: 0, right: 30, bottom: 100 } });
    expect(at(labels, "a")).toEqual({ x: 21, y: 10, fanned: false });
  });
});

describe("fingertips whose controls would overlap", () => {
  it("fans five in one place round a ring, the first at the top and the rest clockwise, none nearer than a control's width", () => {
    const keys = ["T", "I", "M", "R", "L"];
    const labels = layoutTipLabels(
      keys.map((key) => anchor(key, 200, 150, [0, -1])),
      SIZES,
    );
    const radius = APART / (2 * Math.sin(Math.PI / 5));
    expect(radius).toBeLessThan(18);
    keys.forEach((key, place) => {
      const angle = -Math.PI / 2 + (2 * Math.PI * place) / 5;
      // The ring is no smaller than a lone control's reach, so its controls stand clear of the fingertips.
      expect(at(labels, key).x).toBeCloseTo(200 + 18 * Math.cos(angle));
      expect(at(labels, key).y).toBeCloseTo(150 + 18 * Math.sin(angle));
      expect(at(labels, key).fanned).toBe(true);
    });
    expect(nearest(labels)).toBeGreaterThanOrEqual(APART);
  });

  it("widens the ring for more controls than the reach has room for: both hands on one point", () => {
    const keys = Array.from({ length: 10 }, (_unused, index) => `tip${index}`);
    const labels = layoutTipLabels(
      keys.map((key) => anchor(key, 50, 50)),
      SIZES,
    );
    expect(nearest(labels)).toBeCloseTo(APART);
    for (const key of keys) expect(Math.hypot(at(labels, key).x - 50, at(labels, key).y - 50)).toBeCloseTo(APART / (2 * Math.sin(Math.PI / 10)));
  });

  it("puts each control on the side of the ring its fingertip is on", () => {
    // A row of fingertips six apart: the controls go round in the order of the row's two halves.
    const labels = layoutTipLabels(
      [0, 1, 2, 3].map((index) => anchor(`f${index}`, 100 + 6 * index, 100)),
      SIZES,
    );
    expect(nearest(labels)).toBeGreaterThanOrEqual(APART - 1e-9);
    expect(at(labels, "f0").x).toBeLessThan(at(labels, "f3").x);
    expect(Array.from(labels.values()).every((label) => label.fanned)).toBe(true);
  });

  it("splits two in one place to either side of it", () => {
    const labels = layoutTipLabels([anchor("a", 100, 100), anchor("b", 100, 100)], SIZES);
    expect(at(labels, "a")).toEqual({ x: expect.closeTo(100), y: 82, fanned: true });
    expect(at(labels, "b")).toEqual({ x: expect.closeTo(100), y: 118, fanned: true });
  });

  it("leaves fingertips far from the crowd beside themselves, and joins a second crowd only when the rings meet", () => {
    const crowd = (name: string, x: number) => [0, 1, 2].map((index) => anchor(`${name}${index}`, x, 100));
    const apart = layoutTipLabels([...crowd("a", 100), ...crowd("b", 300), anchor("lone", 500, 100)], SIZES);
    expect(at(apart, "lone")).toEqual({ x: 500, y: 82, fanned: false });
    expect(Math.hypot(at(apart, "a0").x - 100, at(apart, "a0").y - 100)).toBeCloseTo(18);
    expect(Math.hypot(at(apart, "b0").x - 300, at(apart, "b0").y - 100)).toBeCloseTo(18);
    // Thirty apart, the two rings would run into each other: they become one ring about the middle of the six.
    const met = layoutTipLabels([...crowd("a", 100), ...crowd("b", 130)], SIZES);
    expect(nearest(met)).toBeGreaterThanOrEqual(APART - 1e-9);
    for (const label of met.values()) expect(Math.hypot(label.x - 115, label.y - 100)).toBeCloseTo(APART / (2 * Math.sin(Math.PI / 6)));
  });

  it("keeps a ring inside the box by moving all of it", () => {
    const bounds = { left: 0, top: 0, right: 640, bottom: 480 };
    const labels = layoutTipLabels(
      [0, 1, 2, 3, 4].map((index) => anchor(`f${index}`, 2, 478)),
      { ...SIZES, bounds },
    );
    expect(nearest(labels)).toBeGreaterThanOrEqual(APART - 1e-9);
    for (const label of labels.values()) {
      expect(label.x).toBeGreaterThanOrEqual(9 - 1e-9);
      expect(label.y).toBeLessThanOrEqual(471 + 1e-9);
    }
  });

  it("never draws two controls nearer than a control's width, wherever ten fingertips fall", () => {
    const next = numbers(7);
    const bounds = { left: -0.5, top: -0.5, right: 639.5, bottom: 479.5 };
    for (let run = 0; run < 300; run++) {
      // From all over the picture down to a patch a few pixels across, where every control clashes.
      const spread = [600, 120, 40, 8, 0][run % 5];
      const anchors = Array.from({ length: 10 }, (_unused, index) => anchor(`tip${index}`, 20 + next() * spread, 20 + next() * spread * 0.7, [next() - 0.5, next() - 0.5]));
      const labels = layoutTipLabels(anchors, { ...SIZES, bounds });
      expect(labels.size).toBe(10);
      expect(nearest(labels)).toBeGreaterThanOrEqual(APART - 1e-6);
      // The same fingertips give the same picture, so a control does not move between two renders.
      expect(layoutTipLabels(anchors, { ...SIZES, bounds })).toEqual(labels);
    }
  });

  it("has nothing to place for no fingertip", () => {
    expect(layoutTipLabels([], SIZES).size).toBe(0);
  });
});
