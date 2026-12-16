// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The flat drawing of a hand: its frame, its size, and what is left out when joints are missing. */
import { describe, expect, it } from "vitest";
import { handJointIndex as at } from "./handJoints";
import { DRAWN_JOINTS, fitScale, flattenHand, handBones, smoothReach, type FlatHand, type HandCell } from "./handProjection";
import { handDisplay, movedHand, syntheticHand, type Point3 } from "./handTestDoubles";

/** A hand's flat form, which these tests expect to exist. */
function flat(joints: readonly Point3[], side: "left" | "right", invalid: readonly number[] = []): FlatHand {
  const result = flattenHand(handDisplay(joints, { invalid }).joints, side);
  if (result === null) throw new Error("the hand could not be laid flat");
  return result;
}

const TIPS = ["Thumb Tip", "Index Tip", "Middle Tip", "Ring Tip", "Little Tip"] as const;
const CELL: HandCell = { up: 138, down: 6, left: 64, right: 84 };

describe("flattenHand", () => {
  it("puts the wrist at the bottom and the fingers up", () => {
    const hand = flat(syntheticHand("right"), "right");
    expect(hand.points[at("Wrist")]!.x).toBeCloseTo(0, 12);
    expect(hand.points[at("Wrist")]!.y).toBeCloseTo(0, 12);
    for (const joint of DRAWN_JOINTS) expect(hand.points[joint]!.y).toBeGreaterThanOrEqual(0);
    for (const finger of ["Index", "Middle", "Ring", "Little"] as const) {
      const ys = (["Metacarpal", "Proximal", "Intermediate", "Distal", "Tip"] as const).map((part) => hand.points[at(`${finger} ${part}`)]!.y);
      expect([...ys].sort((a, b) => a - b)).toEqual(ys);
    }
    // The middle finger of an open hand stands close to upright.
    const tip = hand.points[at("Middle Tip")]!;
    expect(Math.abs(tip.x)).toBeLessThan(0.1 * tip.y);
  });

  it("draws a left hand as a left hand and a right hand as a right hand, seen from the back", () => {
    const left = flat(syntheticHand("left"), "left");
    const right = flat(syntheticHand("right"), "right");
    // Thumb and index finger toward the middle of the panel: to the right on the left hand, to the left on the right.
    expect(left.points[at("Thumb Tip")]!.x).toBeGreaterThan(0);
    expect(left.points[at("Index Proximal")]!.x).toBeGreaterThan(left.points[at("Little Proximal")]!.x);
    expect(right.points[at("Thumb Tip")]!.x).toBeLessThan(0);
    expect(right.points[at("Index Proximal")]!.x).toBeLessThan(right.points[at("Little Proximal")]!.x);
    // The two are mirror images of each other.
    left.points.forEach((point, joint) => {
      expect(point!.x).toBeCloseTo(-right.points[joint]!.x, 9);
      expect(point!.y).toBeCloseTo(right.points[joint]!.y, 9);
    });
  });

  it("draws the same hand wherever it is in the room and however it is turned", () => {
    const joints = syntheticHand("right", { curl: 0.4, spread: 0.5 });
    const still = flat(joints, "right");
    const moved = flat(movedHand(joints, [1.1, -2.3, 0.7], [0.4, 1.2, -0.6]), "right");
    still.points.forEach((point, joint) => {
      expect(moved.points[joint]!.x).toBeCloseTo(point!.x, 9);
      expect(moved.points[joint]!.y).toBeCloseTo(point!.y, 9);
    });
    expect(moved.reach).toBeCloseTo(still.reach, 9);
  });

  it("measures a fist the same size as an open hand, so closing the hand does not zoom in", () => {
    const open = flat(syntheticHand("left"), "left");
    const fist = flat(syntheticHand("left", { curl: 1 }), "left");
    expect(fist.reach).toBeCloseTo(open.reach, 9);
    // The reach is measured along the bones, so no joint is ever drawn farther from the wrist than that, and
    // an open hand comes close to it.
    expect(Math.max(...TIPS.map((tip) => open.points[at(tip)]!.y))).toBeLessThanOrEqual(open.reach);
    expect(open.points[at("Middle Tip")]!.y).toBeGreaterThan(0.9 * open.reach);
    // At one scale the fist is the smaller drawing, with its fingertips pulled in toward the palm.
    expect(fitScale(fist.points, fist.reach, CELL)).toBeCloseTo(fitScale(open.points, open.reach, CELL), 9);
    expect(fist.points[at("Middle Tip")]!.y).toBeLessThan(0.6 * open.points[at("Middle Tip")]!.y);
  });

  it("leaves out a joint that is flagged invalid or has no position", () => {
    const joints = syntheticHand("right");
    const hand = flat(joints, "right", [at("Index Intermediate")]);
    expect(hand.points[at("Index Intermediate")]).toBeNull();
    expect(hand.points[at("Index Distal")]).not.toBeNull();
    const unplaced = handDisplay(joints).joints.map((joint, index) => (index === at("Ring Tip") ? { ...joint, position: null } : joint));
    expect(flattenHand(unplaced, "right")!.points[at("Ring Tip")]).toBeNull();
  });

  it("still measures a hand whose fingertips are missing, from the bones it has", () => {
    const joints = syntheticHand("right");
    const whole = flat(joints, "right");
    const tipless = flat(joints, "right", TIPS.map((tip) => at(tip)));
    expect(tipless.reach).toBeGreaterThan(0.8 * whole.reach);
    expect(tipless.reach).toBeLessThan(whole.reach);
  });

  it("gives no drawing without the wrist or a knuckle that spans the palm, or when they do not span one", () => {
    const joints = syntheticHand("left");
    for (const missing of ["Wrist", "Index Proximal", "Little Proximal"] as const) {
      expect(flattenHand(handDisplay(joints, { invalid: [at(missing)] }).joints, "left")).toBeNull();
    }
    const collapsed = joints.map((): Point3 => [0.1, 0.2, 0.3]);
    expect(flattenHand(handDisplay(collapsed).joints, "left")).toBeNull();
    expect(flattenHand([], "left")).toBeNull();
  });
});

describe("handBones", () => {
  it("joins the wrist to each finger, each joint to the next, and the knuckles across the palm", () => {
    const bones = handBones(flat(syntheticHand("right"), "right").points);
    expect(bones.every((bone) => !bone.bridged)).toBe(true);
    const has = (from: Parameters<typeof at>[0], to: Parameters<typeof at>[0]) => bones.some((bone) => bone.from === at(from) && bone.to === at(to));
    expect(has("Wrist", "Thumb Metacarpal")).toBe(true);
    expect(has("Wrist", "Little Metacarpal")).toBe(true);
    expect(has("Index Distal", "Index Tip")).toBe(true);
    expect(has("Index Proximal", "Middle Proximal")).toBe(true);
    expect(has("Ring Proximal", "Little Proximal")).toBe(true);
    // No bone ends on the palm joint, and none joins two fingers anywhere but at the knuckles.
    expect(bones.some((bone) => bone.from === at("Palm") || bone.to === at("Palm"))).toBe(false);
    expect(has("Index Tip", "Middle Tip")).toBe(false);
  });

  it("bridges a missing joint with a marked line and draws nothing past the last joint", () => {
    const points = flat(syntheticHand("right"), "right", [at("Index Intermediate"), at("Ring Tip")]).points;
    const bones = handBones(points);
    const bridge = bones.find((bone) => bone.from === at("Index Proximal") && bone.to === at("Index Distal"));
    expect(bridge?.bridged).toBe(true);
    expect(bones.filter((bone) => bone.bridged)).toHaveLength(1);
    expect(bones.some((bone) => bone.from === at("Index Intermediate") || bone.to === at("Index Intermediate"))).toBe(false);
    expect(bones.some((bone) => bone.to === at("Ring Tip"))).toBe(false);
  });
});

describe("fitScale", () => {
  it("fills the room above the wrist with the hand's reach", () => {
    const hand = flat(syntheticHand("left"), "left");
    expect(fitScale(hand.points, hand.reach, CELL)).toBeCloseTo(CELL.up / hand.reach, 9);
  });

  it("only ever shrinks from that, and only as far as keeps every joint in its cell", () => {
    const hand = flat(syntheticHand("left", { spread: 1 }), "left");
    const full = CELL.up / hand.reach;
    const narrow: HandCell = { ...CELL, right: 20 };
    const scale = fitScale(hand.points, hand.reach, narrow);
    expect(scale).toBeLessThan(full);
    const farthest = Math.max(...hand.points.map((point) => point?.x ?? 0));
    expect(farthest * scale).toBeCloseTo(narrow.right, 9);
    expect(fitScale([{ x: 0, y: -0.02 }], hand.reach, CELL)).toBeCloseTo(CELL.down / 0.02, 9);
    expect(fitScale([null], hand.reach, CELL)).toBe(full);
  });
});

describe("smoothReach", () => {
  it("starts from the first measurement and eases toward later ones", () => {
    expect(smoothReach(null, 0.18)).toBe(0.18);
    const eased = smoothReach(0.18, 0.2);
    expect(eased).toBeGreaterThan(0.18);
    expect(eased).toBeLessThan(0.19);
    expect(smoothReach(0.18, 0.18)).toBe(0.18);
  });
});
