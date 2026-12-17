// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The 26-joint hand skeleton of the tracking stream: the joints' names in wire order, and how they chain into
 * fingers. Everything on this page that names a joint or draws a bone reads these tables. They restate the order
 * the stream declares and the recorder converts hands by; the capture side and the 3D view keep tables of their
 * own. A hand that is drawn wrong is therefore a reason to check the recorded order and its source first: these
 * tables change only together with the recorder's, since changed alone they would hide a fault that every take
 * carries.
 */

/** The standard OpenXR XR_EXT_hand_tracking 26-joint name/order (Palm,
 * Wrist, then 4 thumb + 5-per-finger joints for index/middle/ring/little)
 * -- the wire protocol identifies this ordering scheme by reference
 * (HandJointOrder.OPENXR_26, validated in captureProtocol.ts), not by
 * sending names, so the matching label set for that one supported scheme
 * lives here. */
export const OPENXR_26_JOINT_NAMES = [
  "Palm",
  "Wrist",
  "Thumb Metacarpal",
  "Thumb Proximal",
  "Thumb Distal",
  "Thumb Tip",
  "Index Metacarpal",
  "Index Proximal",
  "Index Intermediate",
  "Index Distal",
  "Index Tip",
  "Middle Metacarpal",
  "Middle Proximal",
  "Middle Intermediate",
  "Middle Distal",
  "Middle Tip",
  "Ring Metacarpal",
  "Ring Proximal",
  "Ring Intermediate",
  "Ring Distal",
  "Ring Tip",
  "Little Metacarpal",
  "Little Proximal",
  "Little Intermediate",
  "Little Distal",
  "Little Tip",
] as const;

/** One joint's name in the OpenXR order. */
export type HandJointName = (typeof OPENXR_26_JOINT_NAMES)[number];

/** A finger as a chain of joints. */
export interface FingerChain {
  /** The finger's name. */
  finger: "Thumb" | "Index" | "Middle" | "Ring" | "Little";
  /** Its joints from the one nearest the wrist out to the tip: a bone joins the wrist to the first, and each
   * joint to the next. */
  joints: readonly HandJointName[];
}

/** The joint every finger chain hangs from. */
export const HAND_WRIST: HandJointName = "Wrist";

/** How the joints chain into fingers. This is the OpenXR order taken at its word: a glove skeleton that reports
 * its joints in another order draws crossed bones, and nothing on the wire can tell. `handJoints.test.ts` holds
 * the table to a synthetic open hand; the README's hand view section says how to check it with gloves on. The
 * palm joint is on no chain: it is the palm's centre, not a bone end. */
export const HAND_FINGER_CHAINS: readonly FingerChain[] = [
  { finger: "Thumb", joints: ["Thumb Metacarpal", "Thumb Proximal", "Thumb Distal", "Thumb Tip"] },
  { finger: "Index", joints: ["Index Metacarpal", "Index Proximal", "Index Intermediate", "Index Distal", "Index Tip"] },
  { finger: "Middle", joints: ["Middle Metacarpal", "Middle Proximal", "Middle Intermediate", "Middle Distal", "Middle Tip"] },
  { finger: "Ring", joints: ["Ring Metacarpal", "Ring Proximal", "Ring Intermediate", "Ring Distal", "Ring Tip"] },
  { finger: "Little", joints: ["Little Metacarpal", "Little Proximal", "Little Intermediate", "Little Distal", "Little Tip"] },
];

/** The knuckles, where the four fingers meet the palm, from the thumb's side across to the little finger. The
 * first and the last span the palm, so the hand's own frame is built from them and the wrist. */
export const HAND_KNUCKLE_ROW: readonly HandJointName[] = ["Index Proximal", "Middle Proximal", "Ring Proximal", "Little Proximal"];

/** Where a named joint sits in the wire order. */
export function handJointIndex(name: HandJointName): number {
  return OPENXR_26_JOINT_NAMES.indexOf(name);
}
