// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Test doubles for the gloves: states in the backend's wire shape, and a backend that plays a calibration through
 * in memory. The operator, the file names and the steps are made up; the steps stand for whatever the glove
 * maker's software would name its own.
 */
import { vi } from "vitest";
import type { GloveCalibrationBackend } from "./GloveCalibrationDialog";
import { GloveRefusal, type GloveCalibration, type GloveSide, type GloveState, type GloveStep } from "./glovesApi";

/** The sentences the backend words, as the tests quote them. */
export const NO_PAIR = "there is no glove calibration for Alex; open Glove calibration under Settings, Devices to make one";
export const RIGHT_REFUSED = "the right glove did not accept Alex_right.mcal: a file made for another glove is refused this way; calibrate the gloves again with the gloves this station uses";
export const SAVED = "Alex's glove calibration is saved for both gloves; capture loads it whenever Alex records";
export const CANCELLED = "the calibration was cancelled; nothing was saved, and the calibration there was before stays";
export const STALE_STEP = "that step is no longer the one waiting for you; the page shows the current step";
export const NOT_MCAL = "the file chosen for the left glove is not a glove calibration file: its name must end in .mcal";
export const TAKE_FIRST = "finish the take being recorded first";
export const KEPT = "the capture server could not say which glove calibration files it has now (it did not answer in time); capture keeps the files it loaded, and the capture server is asked again";
export const RESTARTING = "capture is restarting to load the operator's glove calibration";
export const COMING_BACK = "capture is coming back after the glove calibration";

/** Alex's view at a station with gloves where capture runs for Alex, who has no pair yet. */
export const GLOVES_MISSING: GloveState = {
  uses_gloves: true,
  required: false,
  operator: "Alex",
  in_use: "Alex",
  current: true,
  expected: { left: "Alex_left.mcal", right: "Alex_right.mcal" },
  found: false,
  loaded: null,
  problem: NO_PAIR,
  note: null,
  hands: { left: null, right: null },
  waiting: null,
  capture: null,
  capture_running: true,
  can_save: true,
  calibration: null,
};

/** The same view once Alex's pair is loaded. */
export const GLOVES_LOADED: GloveState = { ...GLOVES_MISSING, found: true, loaded: { left: "Alex_left.mcal", right: "Alex_right.mcal" }, problem: null };

/** Sam's view at that station: Sam has a pair, and capture runs with Alex's until Sam records. */
export const GLOVES_ELSEWHERE: GloveState = { ...GLOVES_LOADED, operator: "Sam", current: false, expected: { left: "Sam_left.mcal", right: "Sam_right.mcal" } };

/** One step, as the glove software would give it. */
export function step(side: GloveSide, index: number, overrides: Partial<GloveStep> = {}): GloveStep {
  const poses: Array<[string, string]> = [
    ["Flat hand", "Lay your hand flat on the table."],
    ["Fist", "Make a fist and hold it."],
    ["Thumb to fingertips", "Touch your thumb to each fingertip in turn."],
  ];
  const [title, instruction] = poses[index % poses.length];
  return { token: `${side}-${index}`, side, index, count: 3, title, instruction, mode: "hold", duration_seconds: 0, continuous: false, estimated_seconds: 0, ...overrides };
}

/** A calibration that waits for the operator at the left glove's second step. */
export const RUN_WAITING: GloveCalibration = {
  id: "c1",
  operator: "Alex",
  files: { left: "Alex_left.mcal", right: "Alex_right.mcal" },
  phase: "awaiting_step",
  active: true,
  gloves: ["left", "right"],
  step: step("left", 1),
  elapsed_seconds: null,
  offered: [step("left", 0), step("left", 1)],
  message: null,
  capture_back: false,
};

/** A state with a calibration in it. */
export function withRun(run: Partial<GloveCalibration>, base: GloveState = GLOVES_MISSING): GloveState {
  return { ...base, calibration: { ...RUN_WAITING, ...run } };
}

/** A fake backend and the hands to drive it by: what it answers next, and what it was asked. */
export interface FakeGloves extends GloveCalibrationBackend {
  /** The state the next read, and every accepted change, answers with. */
  state: GloveState;
  /** The refusal the next change answers with, once; null to accept it. */
  refuse: GloveRefusal | null;
  /** The `watch` each read named, in order. */
  watched: Array<string | null>;
}

/** A backend that answers from `state`, counts its calls, and plays the changes a calibration goes through. */
export function fakeGloves(initial: GloveState = GLOVES_MISSING): FakeGloves {
  const fake = { state: initial, refuse: null as GloveRefusal | null, watched: [] as Array<string | null> } as FakeGloves;
  /** Answer a change: the refusal set for it, or the state after `apply`. */
  const changed = (apply: () => void) => async () => {
    const refusal = fake.refuse;
    if (refusal !== null) {
      fake.refuse = null;
      throw refusal;
    }
    apply();
    return fake.state;
  };
  fake.read = vi.fn(async (_token: string, _operator: string, _signal: AbortSignal, watch: string | null) => {
    fake.watched.push(watch);
    return fake.state;
  });
  fake.lookUp = vi.fn((_token: string, _operator: string) => changed(() => undefined)());
  fake.start = vi.fn((_token: string, _operator: string) =>
    changed(() => {
      fake.state = withRun({ phase: "starting", step: null, offered: [], gloves: [] }, fake.state);
    })(),
  );
  fake.giveFiles = vi.fn((_token: string, _operator: string, _left: File, _right: File) =>
    changed(() => {
      // Stored and looked for: the operator now has a pair to load.
      fake.state = { ...fake.state, found: true, problem: null };
    })(),
  );
  fake.download = vi.fn(async (_token: string, operator: string) => {
    const refusal = fake.refuse;
    if (refusal !== null) {
      fake.refuse = null;
      throw refusal;
    }
    return (["left", "right"] as const).map((side) => ({ side, name: `${operator}_${side}.mcal`, bytes: new TextEncoder().encode(`${side} file`) as Uint8Array<ArrayBuffer> }));
  });
  fake.saveInBrowser = vi.fn();
  fake.copy = vi.fn(async (_token: string, operator: string, folder: string, _replace: boolean) => {
    const refusal = fake.refuse;
    if (refusal !== null) {
      fake.refuse = null;
      throw refusal;
    }
    return { folder, left: `${operator}_left.mcal`, right: `${operator}_right.mcal` };
  });
  fake.confirm = vi.fn((_token: string, _operator: string, _calibration: string, _stepToken: string) => changed(() => undefined)());
  fake.cancel = vi.fn((_token: string, _operator: string, _calibration: string, _leaving?: boolean) =>
    changed(() => {
      const run = fake.state.calibration;
      // Capture was given up for the calibration, and is only asked for again as it ends.
      if (run !== null) fake.state = { ...fake.state, capture: COMING_BACK, capture_running: false, calibration: { ...run, phase: "cancelled", active: false, step: null, message: CANCELLED } };
    })(),
  );
  return fake;
}

/** A refusal as the backend sends one, with the state beside it. */
export function refusal(message: string, status = 409, gloves: GloveState | null = null, exists: readonly GloveSide[] = []): GloveRefusal {
  return new GloveRefusal(message, status, gloves, exists);
}
