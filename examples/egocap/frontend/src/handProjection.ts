// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Turns one hand's tracking-space joints into a flat drawing of the hand: wrist at the bottom, fingers up,
 * whatever the hand's pose. Pure and independent of React, so the geometry is testable on its own.
 *
 * The hand's frame is built from three joint positions (the wrist and the two knuckles that span the palm) and
 * never from a joint orientation: a glove passes its maker's bone rotations through, and their axes are not the
 * ones OpenXR gives a tracked hand, while a position means the same thing from every source.
 */
import { HAND_FINGER_CHAINS, HAND_KNUCKLE_ROW, HAND_WRIST, handJointIndex } from "./handJoints";
import type { HandJoint } from "./trackingDecoder";

/** Which hand a drawing is of. */
export type HandSide = "left" | "right";

/** A joint's place in the palm plane, in metres from the wrist. */
export interface FlatPoint {
  /** Toward the viewer's right. */
  x: number;
  /** Toward the fingers. */
  y: number;
}

/** One hand laid flat in its own frame. */
export interface FlatHand {
  /** A place per joint in wire order; null for a joint that is flagged invalid or carries no position. */
  points: ReadonlyArray<FlatPoint | null>;
  /** The hand's size in metres: the longest wrist-to-fingertip chain measured along its bones. Bone lengths do
   * not change as fingers bend, so a drawing scaled by this keeps its size from an open hand to a fist. */
  reach: number;
}

/** A bone to draw between two joints, by wire index. */
export interface HandBone {
  /** The joint nearer the wrist. */
  from: number;
  /** The joint farther out. */
  to: number;
  /** True when a joint between the two is missing, so the line stands in for bones that cannot be placed. */
  bridged: boolean;
}

/** The room a drawing has around its wrist, in drawing units. */
export interface HandCell {
  /** Above the wrist, toward the fingers. */
  up: number;
  /** Below the wrist. */
  down: number;
  /** To the viewer's left of the wrist. */
  left: number;
  /** To the viewer's right of the wrist. */
  right: number;
}

/** A point or a direction in tracking space. */
type Vec3 = readonly [number, number, number];

const WRIST = handJointIndex(HAND_WRIST);
const INDEX_KNUCKLE = handJointIndex(HAND_KNUCKLE_ROW[0]);
const LITTLE_KNUCKLE = handJointIndex(HAND_KNUCKLE_ROW[HAND_KNUCKLE_ROW.length - 1]);
/** The finger chains by wire index. */
const CHAINS: ReadonlyArray<readonly number[]> = HAND_FINGER_CHAINS.map((chain) => chain.joints.map(handJointIndex));
/** Every line of joints a bone can run along: each finger from the wrist out, then the row of knuckles. */
const BONE_PATHS: ReadonlyArray<readonly number[]> = [...CHAINS.map((chain) => [WRIST, ...chain]), HAND_KNUCKLE_ROW.map(handJointIndex)];

/** The joints the drawing shows, by wire index: the wrist and every joint on a finger. */
export const DRAWN_JOINTS: readonly number[] = [WRIST, ...CHAINS.flat()];

/** How far a new measurement moves the drawing's size toward itself. Bone lengths are steady, so this only
 * has to take the shimmer out of a noisy source without lagging a change of wearer by more than a second or two. */
const REACH_SMOOTHING = 0.15;

/** Shorter than this, a direction between two joints is noise and no frame can be built from it. */
const MIN_SPAN_M = 1e-4;

/** The difference of two points. */
function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

/** The dot product of two vectors. */
function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** A vector's length. */
function norm(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

/** The vector at unit length, or null when it is too short to have a direction. */
function unit(a: Vec3): Vec3 | null {
  const length = norm(a);
  return length < MIN_SPAN_M ? null : [a[0] / length, a[1] / length, a[2] / length];
}

/** A joint's position when the source vouches for it, else null. */
function usable(joint: HandJoint | undefined): Vec3 | null {
  if (joint === undefined || !joint.valid || joint.position === null || joint.position.length !== 3) return null;
  return joint.position as unknown as Vec3;
}

/** Lays a hand flat: its joints expressed in a frame fixed to the palm and projected onto the palm's plane.
 *
 * "Up" runs from the wrist to the midpoint of the index and little-finger knuckles; "across" is the line between
 * those knuckles with its "up" part removed. The view is of the back of the hand, so a left hand has its thumb
 * to the viewer's right and a right hand to the left. The side decides that mirroring, not the data: three
 * positions cannot tell a hand from its mirror image, so a glove reporting the wrong side still draws as the
 * side it claims. Null when the wrist or either knuckle is missing, or the three do not span a palm. */
export function flattenHand(joints: readonly HandJoint[], side: HandSide): FlatHand | null {
  const wrist = usable(joints[WRIST]);
  const index = usable(joints[INDEX_KNUCKLE]);
  const little = usable(joints[LITTLE_KNUCKLE]);
  // Without these three there is no palm to fix a frame to.
  if (wrist === null || index === null || little === null) return null;
  const toIndex = sub(index, wrist);
  const toLittle = sub(little, wrist);
  const up = unit([toIndex[0] + toLittle[0], toIndex[1] + toLittle[1], toIndex[2] + toLittle[2]]);
  // The knuckles' midpoint on the wrist itself gives no direction to call up.
  if (up === null) return null;
  const span = sub(index, little);
  const lean = dot(span, up);
  const across = unit([span[0] - lean * up[0], span[1] - lean * up[1], span[2] - lean * up[2]]);
  // Both knuckles in line with the wrist span no palm.
  if (across === null) return null;
  // Seen from the back, the index finger is on the viewer's right of a left hand and on the left of a right hand.
  const mirror = side === "left" ? 1 : -1;
  const points = joints.map((joint) => {
    const position = usable(joint);
    if (position === null) return null;
    const offset = sub(position, wrist);
    return { x: mirror * dot(offset, across), y: dot(offset, up) };
  });
  // Measured in tracking space, along the bones: the projection would shorten a bent finger.
  let reach = 0;
  for (const chain of CHAINS) {
    let length = 0;
    let previous = wrist;
    for (const jointIndex of chain) {
      const position = usable(joints[jointIndex]);
      // A missing joint is stepped over, so a finger without its tip still measures the bones it has.
      if (position === null) continue;
      length += norm(sub(position, previous));
      previous = position;
    }
    reach = Math.max(reach, length);
  }
  return { points, reach };
}

/** The drawing's size after one more measurement: the measurement itself to begin with, then eased toward each
 * new one, so a source whose joints shimmer does not make the whole hand pulse. */
export function smoothReach(previous: number | null, measured: number): number {
  return previous === null ? measured : previous + (measured - previous) * REACH_SMOOTHING;
}

/** The bones between the joints that can be placed. Joints that follow each other on a finger, or along the
 * knuckles, get a bone; where one between them is missing, the gap is bridged and marked so, and nothing is
 * drawn past the last joint that can be placed. */
export function handBones(points: ReadonlyArray<FlatPoint | null>): HandBone[] {
  const bones: HandBone[] = [];
  for (const path of BONE_PATHS) {
    let previous: number | null = null;
    path.forEach((jointIndex, place) => {
      // A bone runs from the last joint that could be placed to the next one that can.
      if (points[jointIndex] == null) return;
      if (previous !== null) bones.push({ from: path[previous], to: jointIndex, bridged: place - previous > 1 });
      previous = place;
    });
  }
  return bones;
}

/** How many drawing units a metre takes for a hand of this reach in this cell. The reach fills the room above
 * the wrist; the result is only ever reduced from that, and only as far as keeps every joint inside the cell,
 * so a hand with unusual proportions cannot run into the other hand's half. */
export function fitScale(points: ReadonlyArray<FlatPoint | null>, reach: number, cell: HandCell): number {
  let scale = cell.up / reach;
  // Each edge of the cell caps the scale by the joint that reaches farthest toward it.
  for (const point of points) {
    if (point == null) continue;
    if (point.y > 0) scale = Math.min(scale, cell.up / point.y);
    if (point.y < 0) scale = Math.min(scale, cell.down / -point.y);
    if (point.x > 0) scale = Math.min(scale, cell.right / point.x);
    if (point.x < 0) scale = Math.min(scale, cell.left / -point.x);
  }
  return scale;
}
