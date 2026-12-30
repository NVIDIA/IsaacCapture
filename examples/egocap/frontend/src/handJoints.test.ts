// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The finger chains held to a synthetic open hand that is built by wire position alone. */
import { describe, expect, it } from "vitest";
import { HAND_FINGER_CHAINS, HAND_KNUCKLE_ROW, HAND_WRIST, OPENXR_26_JOINT_NAMES, handJointIndex } from "./handJoints";
import { syntheticHand, type Point3 } from "./handTestDoubles";

const distance = (a: Point3, b: Point3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

describe("hand joint names", () => {
  it("lists the 26 OpenXR joints once each and finds a joint by name", () => {
    expect(OPENXR_26_JOINT_NAMES).toHaveLength(26);
    expect(new Set(OPENXR_26_JOINT_NAMES).size).toBe(26);
    expect(handJointIndex("Palm")).toBe(0);
    expect(handJointIndex(HAND_WRIST)).toBe(1);
    expect(handJointIndex("Little Tip")).toBe(25);
  });
});

/** The Node process the tests run in, as far as reading a file needs it; the page's own types do not describe it. */
declare const process: { getBuiltinModule: (id: "node:fs") => { readFileSync: (path: URL, encoding: "utf8") => string } };

describe("hand joint names against the capture protocol", () => {
  it("are the protocol's 26 names in the protocol's order, written as words", () => {
    // The protocol sends no names, only the order's identifier, so its table is read from its source file.
    const source = process
      .getBuiltinModule("node:fs")
      .readFileSync(new URL(import.meta.url.replace(/frontend\/src\/[^/]+$/, "capture_server/capture_server/protocol.py")), "utf8");
    const table = /^HAND_JOINT_NAMES: tuple\[str, \.\.\.\] = \(\n([^)]*)\)/m.exec(source);
    expect(table).not.toBeNull();
    const protocolNames = Array.from((table as RegExpExecArray)[1].matchAll(/"([A-Z_]+)"/g), (match) => match[1]);
    expect(protocolNames).toHaveLength(26);
    // "THUMB_METACARPAL" on the capture side is "Thumb Metacarpal" on the page.
    const asWords = (name: string) =>
      name
        .split("_")
        .map((word) => word[0] + word.slice(1).toLowerCase())
        .join(" ");
    expect(protocolNames.map(asWords)).toEqual([...OPENXR_26_JOINT_NAMES]);
  });
});

describe("finger chains", () => {
  it("put every joint but the palm and the wrist on exactly one finger", () => {
    const chained = HAND_FINGER_CHAINS.flatMap((chain) => chain.joints);
    expect(new Set(chained).size).toBe(chained.length);
    expect([...chained].sort()).toEqual(OPENXR_26_JOINT_NAMES.filter((name) => name !== "Palm" && name !== HAND_WRIST).sort());
    expect(HAND_FINGER_CHAINS.map((chain) => chain.finger)).toEqual(["Thumb", "Index", "Middle", "Ring", "Little"]);
  });

  it.each(["left", "right"] as const)("run joint to joint along each finger of an open %s hand, outward from the wrist", (side) => {
    const hand = syntheticHand(side);
    const wrist = hand[handJointIndex(HAND_WRIST)];
    for (const chain of HAND_FINGER_CHAINS) {
      const points = chain.joints.map((name) => hand[handJointIndex(name)]);
      // Outward: each joint is farther from the wrist than the one before it.
      const fromWrist = points.map((point) => distance(wrist, point));
      for (let i = 1; i < fromWrist.length; i++) expect(fromWrist[i], `${chain.finger} joint ${i}`).toBeGreaterThan(fromWrist[i - 1]);
      // Consecutive: on a straight finger each joint lies between its two neighbours, which a joint out of
      // order or from another finger would not.
      for (let i = 1; i < points.length - 1; i++) {
        const detour = distance(points[i - 1], points[i]) + distance(points[i], points[i + 1]) - distance(points[i - 1], points[i + 1]);
        expect(detour, `${chain.finger} joint ${i}`).toBeLessThan(1e-9);
      }
      // A bone has a length: no two joints of a chain share a place.
      for (let i = 1; i < points.length; i++) expect(distance(points[i - 1], points[i])).toBeGreaterThan(0.01);
    }
  });

  it("name the knuckles as the joint after each finger's metacarpal, index first", () => {
    const fingers = HAND_FINGER_CHAINS.filter((chain) => chain.finger !== "Thumb");
    expect(HAND_KNUCKLE_ROW).toEqual(fingers.map((chain) => chain.joints[1]));
    // Across an open hand the row runs in one direction, with no knuckle out of place.
    const across = HAND_KNUCKLE_ROW.map((name) => syntheticHand("right")[handJointIndex(name)][0]);
    expect([...across].sort((a, b) => a - b)).toEqual(across);
  });
});
