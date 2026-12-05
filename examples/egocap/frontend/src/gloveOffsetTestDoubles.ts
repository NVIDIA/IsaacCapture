// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The controller–glove offset tool for tests: a labelling session, hands drawn at known pixels, a backend that
 * behaves like the real one (a fit moves the overlay, a reset moves it back), and object URLs that name the
 * frame they hold, which jsdom does not provide.
 */
import { vi } from "vitest";
import { fakeRecorderBackend } from "./calibrationTestDoubles";
import type { InstallBatchOutcome } from "./calibrationTypes";
import type { GloveOffsetBackend } from "./GloveOffsetDialog";
import { GloveInstallRefusal, type GloveClick, type GloveOverview, type GloveSample, type GloveSession, type HandOffset, type HandOverlay, type HandSide, type HandTurn, type PixelPoint } from "./gloveOffsetApi";
import { SettingsHttpError } from "./settingsApi";

/** The take the fixture session was built from. */
export const GLOVE_TAKE = "session_20261124-101500_abc123/episode_4";

/** The fixture session's id, which every call for it names. */
export const GLOVE_SESSION_ID = "glove-session-1";

/** What the fake backend answers a call that names a session it no longer holds. */
export const SESSION_REPLACED = "the labelling session was replaced by another";

/** What a session says, and refuses a fit and an install with, once the headset calibration changed under it. */
export const HEADSET_CHANGED = "The headset calibration changed since this session was prepared. Prepare the frames again.";

/** What an install's reply says of the recording batch when none was open: nothing. */
export const NO_BATCH_OPEN: InstallBatchOutcome = { ended: false, new_batch_needed: false, note: null };

/** What an install's reply says when a batch stays open that was opened before it. */
export const NEW_BATCH_NEEDED: InstallBatchOutcome = {
  ended: false,
  new_batch_needed: true,
  note: "The batch that is open does not carry this calibration: start a new batch on the recording page, and the takes after it will.",
};

/** What an install's reply says when the install ended the batch that was open. */
export const BATCH_ENDED: InstallBatchOutcome = { ended: true, new_batch_needed: false, note: "A new batch was started, so the takes recorded from now on carry this calibration." };

/** What an install answers, with a 500, when the offsets were written and the batch then could not be ended. */
export const BATCH_NOT_ENDED = "The offsets were installed, but the recording batch could not be ended. Start a new batch before recording.";

/** What an install answers, with a 503, when the offsets went in and the calibration log could not be written. */
export const INSTALLED_UNLOGGED = "wrist_calibration_offsets.json is installed, but the calibration log was not updated";

/** A session's warning of installed offsets the fit does not start from. */
export const UNTRUSTED_OFFSETS_WARNING =
  "wrist_calibration_offsets.json was made with another tracking source or another tool: calibrate again. The fit does not start from that file, and installing replaces it.";

/** A session's warning of a glove whose skeleton does not list its joints in the order the tool reads them in. */
export const JOINT_ORDER_WARNING = "the left glove's skeleton does not list its joints in the expected order, so its fingertips may be drawn on the wrong fingers";

const NO_OFFSET: HandOffset = { rot_deg: [0, 0, 0], trans_m: [0, 0, 0] };

/** The offset the fake backend's fit leaves a fitted hand with: turned a few degrees and shifted a few centimetres. */
export const FITTED_OFFSET: HandOffset = { rot_deg: [1.5, -2.2, 0.46], trans_m: [0.004, -0.0127, 0.0213] };

/** A hand's fitted offset as the page says it. */
export const FITTED_OFFSET_WORDS = "Offset from the controller: turned x 1.5°, y -2.2°, z 0.5°; wrist origin at x -4 mm, y 13 mm, z -21 mm.";

/** A hand's offset as the page says it while it is still the offset the fixture session starts from, which the fixture leaves at nothing. */
export const NO_OFFSET_WORDS = "Offset from the controller: turned x 0°, y 0°, z 0°; wrist origin at x 0 mm, y 0 mm, z 0 mm.";

/** How far a fit moves every projected point of the fake backend's overlays, in pixels across. */
export const FIT_SHIFT_PX = 8;

/** How far a turn of a hand moves them, so a test can tell the hands were read again after one. */
export const TURN_SHIFT_PX = 3;

/** What the backend refuses a turn of a fitted hand with. */
export const NOT_TURNED_FITTED = "This hand has been fitted. Reset to turn it by hand.";

/**
 * A session over forty frames that started from no installed offsets, so it cannot be installed until fitted.
 * Its skeleton is the wrist (joint 0) and, per finger, a knuckle and a tip.
 */
export const GLOVE_SESSION_FIXTURE: GloveSession = {
  id: GLOVE_SESSION_ID,
  take: GLOVE_TAKE,
  samples: 40,
  image_size_wh: [640, 480],
  fingers: ["thumb", "index", "middle", "ring", "little"],
  bones: [0, 1, 2, 3, 4].flatMap((finger): [number, number][] => [
    [0, 1 + 2 * finger],
    [1 + 2 * finger, 2 + 2 * finger],
  ]),
  start: "nominal",
  turnable: ["left", "right"],
  offsets: { left: NO_OFFSET, right: NO_OFFSET },
  fits: { left: null, right: null },
  install: { allowed: false, reason: "fit the left hand first" },
  installed: false,
  warnings: [],
};

/** The fixture session on a station with installed offsets, with Install allowed, as the backend allows it once a
 * hand was fitted there. The fits are left as the fixture has them: the tests that use it read only where the
 * session started and whether Install is offered. As such a session starts, see `GLOVE_SESSION_NOTHING_FITTED`. */
export const GLOVE_SESSION_FROM_INSTALLED: GloveSession = { ...GLOVE_SESSION_FIXTURE, start: "installed", turnable: [], install: { allowed: true, reason: null } };

/** The fixture session as a station with installed offsets starts it: no hand fitted yet, so nothing to install. */
export const GLOVE_SESSION_NOTHING_FITTED: GloveSession = { ...GLOVE_SESSION_FROM_INSTALLED, install: { allowed: false, reason: "Fit a hand first" } };

/** The headset is calibrated, no wrist offsets are installed, nothing was recorded and no session is open. */
export const GLOVE_OVERVIEW_FIXTURE: GloveOverview = { headIntrinsics: true, headExtrinsics: true, wristOffsets: false, recording: null, session: null };

/**
 * One tracked hand. The left hand's fingertips are at x = 140, 170, 200, 230, 260 and the right hand's at
 * x = 380, 410, 440, 470, 500, thumb first, all at y = 180; `shift` moves every point across.
 */
export function handOverlayFixture(side: HandSide, shift = 0): HandOverlay {
  const centre = (side === "left" ? 200 : 440) + shift;
  const wrist: PixelPoint = [centre, 330];
  const joints: PixelPoint[] = [wrist];
  const tips: PixelPoint[] = [];
  for (let finger = 0; finger < 5; finger++) {
    const x = centre + (finger - 2) * 30;
    joints.push([x, 250], [x, 180]);
    tips.push([x, 180]);
  }
  return {
    valid: true,
    joints_px: joints,
    tips_px: tips,
    wrist_axes_px: { origin: wrist, x: [centre + 30, 330], y: [centre, 300], z: [centre - 20, 345] },
    controller_axes_px: { origin: [centre + 10, 350], x: [centre + 40, 350], y: [centre + 10, 320], z: [centre - 10, 365] },
  };
}

/** A hand that was not tracked in the frame. */
export const UNTRACKED_HAND: HandOverlay = { valid: false, joints_px: [], tips_px: [] };

/** A sample that is sure to carry both hands, so a test can change either without first checking it is there. */
export type TwoHandSample = GloveSample & { overlay: Record<HandSide, HandOverlay> };

/** A sample with both hands tracked, every point moved across by `shift`. */
export function sampleFixture(index: number, shift = 0): TwoHandSample {
  return { index, frame_index: 100 + 12 * index, overlay: { left: handOverlayFixture("left", shift), right: handOverlayFixture("right", shift) } };
}

const FRAME_OF = new WeakMap<Blob, number>();

/** A frame's picture, remembered by the sample it shows so its object URL can name it. */
export function frameBlob(index: number): Blob {
  const blob = new Blob([`frame ${index}`], { type: "image/jpeg" });
  FRAME_OF.set(blob, index);
  return blob;
}

/** Stand in for the object URLs jsdom lacks: a frame's URL is `blob:frame-<index>`. Returns what was revoked. */
export function stubObjectUrls(): { revoked: string[] } {
  const revoked: string[] = [];
  URL.createObjectURL = vi.fn((blob: Blob | MediaSource) => `blob:frame-${FRAME_OF.get(blob as Blob)}`);
  URL.revokeObjectURL = vi.fn((url: string) => void revoked.push(url));
  return { revoked };
}

/** Longer than the slice React's scheduler gives work before it lets other tasks in, in milliseconds. */
const RENDER_SLICE_OUTLASTED_MS = 12;

/**
 * Hold the caller as a slow render does. Called from something a component reads while it renders, it makes that
 * render outlast the scheduler's slice, so the render's effects run in a later task than the one that changed the
 * page: what any render can do on a loaded machine. Whatever must hold by the time the page has changed can then
 * be seen not to, by looking between the two.
 */
export function outlastRenderSlice(): void {
  const until = performance.now() + RENDER_SLICE_OUTLASTED_MS;
  while (performance.now() < until);
}

/** A click on the fixture session. */
export function click(sample: number, side: HandSide, finger: number, u: number, v: number): GloveClick {
  return { sample, side, finger, u, v };
}

/**
 * A backend holding one labelling session. A turn of a hand that may still be turned adds a quarter turn to one
 * of its angles and moves the overlays by `TURN_SHIFT_PX`. A fit gives each hand with three clicks a fit that states how many
 * frames those clicks were on and the offset `FITTED_OFFSET`, lets the session be installed, and moves the
 * overlays by `FIT_SHIFT_PX`; a reset undoes that. An install answers with what became of the recording batch,
 * `NO_BATCH_OPEN` unless `batch` is set. With `unlogged` set, an install puts the offsets in and then fails as
 * the backend does when the calibration log cannot be written: a 503 that says they are installed, with what
 * became of the batch. A call that names another session than the one held is refused, as it is once
 * `replaceSession` has swapped in a session built elsewhere. Once `goStale` was called the session refuses to be
 * fitted or installed and a read of it says why, until another is built.
 */
export function fakeGloveBackend(start: { overview?: GloveOverview; session?: GloveSession } = {}) {
  const first = start.session ?? start.overview?.session ?? GLOVE_SESSION_FIXTURE;
  let session = first;
  let shift = 0;
  let replacements = 0;
  let stale: string | null = null;
  let batch = NO_BATCH_OPEN;
  let unlogged = false;
  /** Refuse a call made for a session that is no longer the one held; a call that names none is taken as it comes. */
  const holding = (held: string | undefined) => {
    if (held !== undefined && held !== session.id) throw new SettingsHttpError(SESSION_REPLACED, 409);
  };
  /** Refuse a fit or an install of a session whose sources changed under it, in the words a read of it then gives. */
  const current = () => {
    if (stale !== null) throw new SettingsHttpError(stale, 409);
  };
  const backend = {
    /** The recorder's calls, over a take of their own. */
    recorder: fakeRecorderBackend(),
    /** What the next install says became of the recording batch. */
    get batch() {
      return batch;
    },
    set batch(next: InstallBatchOutcome) {
      batch = next;
    },
    /** Whether the next install puts the offsets in and then fails for want of the calibration log. */
    get unlogged() {
      return unlogged;
    },
    set unlogged(next: boolean) {
      unlogged = next;
    },
    /** Swap in a session of `take` under a new id, as another browser preparing one does; returns it. */
    replaceSession: (take: string): GloveSession => {
      replacements += 1;
      session = { ...first, take, id: `${first.id}-replaced-${replacements}` };
      shift = 0;
      stale = null;
      return session;
    },
    /** Have what the session was built from change under it, as a headset calibration installed meanwhile does. */
    goStale: (reason: string = HEADSET_CHANGED) => {
      stale = reason;
    },
    overview: vi.fn(async (_token: string, _signal: AbortSignal) => start.overview ?? GLOVE_OVERVIEW_FIXTURE),
    createSession: vi.fn(async (_token: string, take: string | null) => {
      // Under the id it started with, so a test can write this session's replies by hand; `replaceSession` is
      // the build that brings a new id.
      session = { ...first, take: take ?? GLOVE_TAKE };
      shift = 0;
      // Built from the calibration as it is now.
      stale = null;
      return session;
    }),
    // A session that is over offers no install, and says why where the page shows the reason.
    session: vi.fn(async (_token: string): Promise<GloveSession> => (stale === null ? session : { ...session, stale, install: { allowed: false, reason: stale } })),
    // Typed as the route's reply, not as the fixture, so a test can answer with a hand missing.
    sample: vi.fn(async (_token: string, index: number, _signal: AbortSignal, held?: string): Promise<GloveSample> => {
      holding(held);
      return sampleFixture(index, shift);
    }),
    frame: vi.fn(async (_token: string, index: number, _signal: AbortSignal, held?: string) => {
      holding(held);
      return frameBlob(index);
    }),
    fit: vi.fn(async (_token: string, clicks: GloveClick[], held?: string) => {
      holding(held);
      current();
      const fits = { ...session.fits };
      const offsets = { ...session.offsets };
      for (const side of ["left", "right"] as const) {
        const used = clicks.filter((placed) => placed.side === side);
        if (used.length < 3) continue;
        fits[side] = { rms_px: 4.26, clicks: used.length, frames: new Set(used.map((placed) => placed.sample)).size };
        offsets[side] = FITTED_OFFSET;
      }
      shift += FIT_SHIFT_PX;
      // A fitted hand is where its clicks put it, and is no longer turned by hand.
      const turnable = (session.turnable ?? []).filter((side) => fits[side] === null);
      session = { ...session, fits, offsets, turnable, install: { allowed: true, reason: null }, installed: false };
      return session;
    }),
    turn: vi.fn(async (_token: string, side: HandSide, about: HandTurn, held?: string) => {
      holding(held);
      if (!(session.turnable ?? []).includes(side)) throw new SettingsHttpError(NOT_TURNED_FITTED, 409);
      const turned = session.offsets[side].rot_deg.map((angle, axis) => angle + (axis === (about === "roll" ? 2 : 0) ? 90 : 0)) as [number, number, number];
      shift += TURN_SHIFT_PX;
      session = { ...session, offsets: { ...session.offsets, [side]: { ...session.offsets[side], rot_deg: turned } } };
      return session;
    }),
    reset: vi.fn(async (_token: string, held?: string) => {
      holding(held);
      shift = 0;
      session = { ...session, fits: first.fits, offsets: first.offsets, turnable: first.turnable, install: first.install, installed: false };
      return session;
    }),
    install: vi.fn(async (_token: string, _operator: string, held?: string): Promise<GloveSession> => {
      holding(held);
      current();
      session = { ...session, installed: true };
      // The file is in place whatever became of the log: the refusal says so, in the backend's words for it and
      // for the batch.
      if (unlogged) throw new GloveInstallRefusal(`${INSTALLED_UNLOGGED}. ${batch.note ?? ""}`.trimEnd(), 503, true, batch);
      // Only this reply says what became of the batch: the session read afterwards does not repeat it.
      return { ...session, recording_batch: batch };
    }),
    // Checked, not annotated: a fake that drifts from the dialog's interface fails to compile, and tests keep the mocks' own types.
  } satisfies GloveOffsetBackend & { replaceSession: (take: string) => GloveSession; goStale: (reason?: string) => void; batch: InstallBatchOutcome; unlogged: boolean };
  return backend;
}
