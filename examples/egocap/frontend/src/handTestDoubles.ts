// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Synthetic hands for tests and for the hand view's drawing harness. A hand is built by wire position alone
 * (palm, wrist, four thumb joints, then five per finger), never through the tables in handJoints.ts, so a test
 * can hold those tables to it. The proportions follow the mock capture server's hand; nothing here was measured
 * on a person or a glove.
 */
import type { HandSide } from "./handProjection";
import type { DecodedTracking, HandDisplay } from "./trackingDecoder";
import type { AcceptedTracking } from "./useCaptureSession";

/** A point or direction in metres: x right, y up, z toward the viewer. */
export type Point3 = [number, number, number];

/** How a synthetic hand is held. */
export interface SyntheticHandPose {
  /** How far the fingers are bent, from 0 (open and straight) to 1 (a fist). */
  curl?: number;
  /** How far the fingers are fanned apart, from 0 to 1. */
  spread?: number;
}

/** Bone lengths per finger in metres: the metacarpal, then the three finger bones. */
const FINGER_BONES_M: ReadonlyArray<readonly [number, number, number, number]> = [
  [0.055, 0.045, 0.026, 0.02],
  [0.052, 0.05, 0.029, 0.021],
  [0.048, 0.046, 0.027, 0.02],
  [0.044, 0.036, 0.02, 0.018],
];
/** Where each finger's metacarpal starts across the palm, for a right hand: index on the thumb's side. */
const FINGER_BASE_X_M = [-0.03, -0.01, 0.01, 0.03];
/** The most each finger joint bends, knuckle first, in radians. */
const FINGER_MAX_BEND = [85, 100, 70].map((degrees) => (degrees * Math.PI) / 180);
const THUMB_BONES_M = [0.045, 0.038, 0.03];

/** The vector turned about the x axis. */
function rotateX([x, y, z]: Point3, angle: number): Point3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [x, c * y - s * z, s * y + c * z];
}

/** The vector turned about the y axis. */
function rotateY([x, y, z]: Point3, angle: number): Point3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [c * x + s * z, y, -s * x + c * z];
}

/** The vector turned about the z axis. */
function rotateZ([x, y, z]: Point3, angle: number): Point3 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [c * x - s * y, s * x + c * y, z];
}

/** The sum of a point and a vector. */
function add(a: Point3, b: Point3): Point3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

/** The 26 joint positions of a hand in its own frame, in wire order: the wrist at the origin, the fingers
 * toward -z, the back of the hand toward +y, and the thumb toward -x on a right hand and +x on a left. */
export function syntheticHand(side: HandSide, { curl = 0, spread = 0 }: SyntheticHandPose = {}): Point3[] {
  const sign = side === "left" ? -1 : 1;
  const joints: Point3[] = Array.from({ length: 26 }, () => [0, 0, 0]);
  joints[0] = [0, 0, -0.045];
  // The thumb leaves the wrist sideways and a little toward the palm, and folds as it curls.
  const thumbBend = (curl * Math.PI) / 3;
  let position: Point3 = [-0.03 * sign, -0.01, -0.025];
  let direction: Point3 = [-0.55 * sign, -0.15, -0.8];
  const length = Math.hypot(...direction);
  direction = [direction[0] / length, direction[1] / length, direction[2] / length];
  for (let k = 0; k < 4; k++) {
    joints[2 + k] = position;
    if (k === 3) break;
    position = add(position, [direction[0] * THUMB_BONES_M[k], direction[1] * THUMB_BONES_M[k], direction[2] * THUMB_BONES_M[k]]);
    direction = rotateX(direction, (-thumbBend / 2) * (k === 0 ? 0.3 : 1));
  }
  FINGER_BONES_M.forEach(([metacarpal, ...bones], finger) => {
    const first = 6 + 5 * finger;
    const fan = (-10 * Math.PI) / 180 * spread * (finger - 1.5) * sign;
    position = [FINGER_BASE_X_M[finger] * (1 + 0.8 * spread) * sign, 0, -0.012];
    joints[first] = position;
    position = add(position, rotateY([0, 0, -metacarpal], fan));
    let bend = 0;
    bones.forEach((bone, k) => {
      joints[first + 1 + k] = position;
      bend += curl * FINGER_MAX_BEND[k];
      // Bending turns a bone toward -y, the palm's side.
      position = add(position, rotateY(rotateX([0, 0, -bone], -bend), fan));
    });
    joints[first + 4] = position;
  });
  return joints;
}

/** The same joints after the whole hand is turned (about x, then y, then z, in radians) and moved. */
export function movedHand(joints: readonly Point3[], turn: Point3, offset: Point3): Point3[] {
  return joints.map((joint) => add(rotateZ(rotateY(rotateX(joint, turn[0]), turn[1]), turn[2]), offset));
}

/** A decoded hand from joint positions; the joints listed in `invalid` (by wire index) are flagged invalid. */
export function handDisplay(joints: readonly Point3[], { present = true, invalid = [] }: { present?: boolean; invalid?: readonly number[] } = {}): HandDisplay {
  return {
    present,
    joints: joints.map((position, index) => ({ position: [...position], orientation: [0, 0, 0, 1], radius: 0.01, valid: !invalid.includes(index) })),
  };
}

/** A hand the stream reports as absent. */
export const ABSENT_HAND: HandDisplay = handDisplay(syntheticHand("left"), { present: false });

/** One accepted tracking sample holding the two hands, as fresh as the moment it is built unless `ageMs` says
 * otherwise. The head and controllers are absent: the hand view does not read them. */
export function handSample(left: HandDisplay, right: HandDisplay, ageMs = 0): AcceptedTracking {
  const controller = {
    present: false,
    gripPosition: null,
    gripOrientation: null,
    gripValid: false,
    aimPosition: null,
    aimOrientation: null,
    aimValid: false,
    primaryClick: null,
    secondaryClick: null,
    thumbstickX: null,
    thumbstickY: null,
    thumbstickClick: null,
    menuClick: null,
    squeezeValue: null,
    triggerValue: null,
  };
  const decoded: DecodedTracking = {
    head: { present: false, position: null, orientation: null, isValid: false, isTracked: false },
    controllerLeft: controller,
    controllerRight: controller,
    handLeft: left,
    handRight: right,
  };
  return {
    decoded,
    descriptor: { kind: "tracking", stream_id: 0, payload_size: 0, fields: [], positionUnit: 1, quaternionOrder: 1, axes: 1, handJointOrder: 1 },
    sequence: 1n,
    snapshotAgeMs: ageMs,
    snapshotReceivedAtMonotonic: performance.now(),
  };
}
