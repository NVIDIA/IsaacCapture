// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The controller–glove offset tool's calls (`/api/calibration/...`): what the tool needs of the calibration
 * overview, the labelling session built from a take, its sampled frames with the hands projected into them,
 * and the fit, reset and install that change the session.
 *
 * Every call carries the run's control token, reads included: the routes refuse anything without it.
 */
import type { CalibrationRecording, InstallBatchOutcome, LensModel } from "./calibrationTypes";
import { CHANGE_TIMEOUT_MS, READ_TIMEOUT_MS, withTimeout } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

/** The head camera's intrinsics file; the fit cannot project a glove without it. */
export const HEAD_INTRINSICS_FILE = "head_camera_intrinsics.json";
/** The head camera's position on the headset; the fit cannot project a glove without it. */
export const HEAD_EXTRINSICS_FILE = "head_camera_extrinsics.json";
/** The file an install writes. */
export const WRIST_OFFSETS_FILE = "wrist_calibration_offsets.json";
/** How many frames a labelling session samples from its take. */
export const GLOVE_SESSION_SAMPLES = 40;

/** A hand, as the session keys everything that is per hand. */
export type HandSide = "left" | "right";

/** The hands in the order they are listed. */
export const HAND_SIDES: readonly HandSide[] = ["left", "right"];

/**
 * A position in the frame, in image pixels: across, then down. As in the backend's library (`camera_model.py`), a
 * whole number is the centre of a pixel, so a frame `width` across runs from -0.5 to `width - 0.5`.
 */
export type PixelPoint = [number, number];

/** Where the frame's top left corner is, across and down, in those pixels: half a pixel before the first centre. */
export const PICTURE_CORNER_PX = -0.5;

/** One hand's offset from its controller. */
export interface HandOffset {
  /** The rotation, as three angles in degrees. */
  rot_deg: [number, number, number];
  /** The translation, in meters: the wrist origin lies at minus this along the controller's axes. */
  trans_m: [number, number, number];
}

/** How well one hand's latest fit matches the clicks it used. */
export interface HandFit {
  /** The root-mean-square distance between the projected fingertips and the clicks, in pixels. */
  rms_px: number;
  /** How many clicks the fit used. */
  clicks: number;
  /** How many frames those clicks were spread over; absent from a backend that does not count them. */
  frames?: number;
  /** Whether the clicks fit the hand turned another way as well, so the fit may be the wrong one of the two. The
   * backend's `review` sentence says so in words; absent from a backend that does not look for a second answer. */
  ambiguous?: boolean;
  /** How far an open hand's fingertips may lie from where the fit puts them, in millimeters, as one standard
   * deviation predicted from where the clicks lie: how loosely the clicks hold the hand, which the error does not
   * say. A thousand when they leave a direction free. Absent from a backend that does not work it out. */
  fingertip_sigma_mm?: number;
  /** How differently the clicked frames show the hand turned, in degrees: how far its orientations in the camera
   * lie from their mean, as a root mean square. Frames of one pose give a few degrees. */
  view_turn_deg?: number;
  /** How differently they show it near and far: its largest distance from the camera over its smallest. */
  view_distance_ratio?: number;
  /** How far off the fit predicts the clicks of frames left out of it, in pixels; null for clicks on one frame,
   * which leave nothing to leave out. */
  held_out_px?: number | null;
  /** The sample the other frames agree with least, as the session numbers its samples; null when none was left out. */
  held_out_frame?: number | null;
  /** The backend's word for the fit, by its one rule: `pass` for a fit that meets every requirement and may be
   * installed, `review` for one that does not. Absent from a backend that gives none. */
  grade?: FitGrade;
  /** The one sentence on what the fit still needs, as the backend's; null or absent for one that passes. */
  review?: string | null;
  /** Which requirement that sentence is about, by the name of the figure here it is held against (`frames`,
   * `clicks`, `view_turn_deg`, `fingertip_sigma_mm`, `held_out_px`, `rms_px`) or a name with no figure; null or
   * absent for a fit that passes and from a backend that does not say. */
  held_by?: string | null;
}

/** What a hand's fit needs to pass, as the backend holds it; each figure stands beside a fit's own in its details. */
export interface PassNeeds {
  /** The fewest frames a hand is clicked on. */
  frames?: number;
  /** The fewest clicks a hand has. */
  clicks?: number;
  /** The least `view_turn_deg`. */
  view_turn_deg?: number;
  /** The largest `fingertip_sigma_mm`. */
  fingertip_sigma_mm?: number;
  /** The largest `held_out_px`, in pixels of this session's pictures. */
  held_out_px?: number;
}

/** A figure a pass needs, in words that follow a fit's own figure; nothing where the backend names none. */
function neededWords(limit: number | undefined, unit: string, direction: "or more" | "or less"): string {
  return typeof limit === "number" && Number.isFinite(limit) ? ` (needs ${Number(limit.toFixed(1))}${unit} ${direction})` : "";
}

/**
 * What a fit rests on beyond its error, a line each, for the details of a hand: how differently its frames show
 * the hand, and how well it predicts frames left out of it. A line is left out when the backend gives no figure
 * for it. These are the evidence a pass is held to; the face of a hand shows one figure (`faceFigureWords`).
 */
export function fitEvidenceWords(fit: HandFit, needs: PassNeeds | undefined): string[] {
  const lines: string[] = [];
  const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
  if (finite(fit.view_turn_deg)) {
    const nearFar = finite(fit.view_distance_ratio) ? `; farthest ${fit.view_distance_ratio.toFixed(1)} times as far as nearest` : "";
    lines.push(`Views: turned ${fit.view_turn_deg.toFixed(0)}° apart${neededWords(needs?.view_turn_deg, "°", "or more")}${nearFar}`);
  }
  if (finite(fit.held_out_px)) lines.push(`Frames left out: predicted to ${fit.held_out_px.toFixed(1)} px${neededWords(needs?.held_out_px, " px", "or less")}`);
  // Clicks on one frame: said, since it is why the fit cannot pass yet.
  else if (fit.held_out_px === null) lines.push("Frames left out: none yet, the clicks are on one frame");
  return lines;
}

/** The words a fit is graded with. */
export type FitGrade = "pass" | "review";

/** A fit's grade as the label shows it; null for a fit the backend did not grade, or graded with a word this page
 * does not know. */
export function gradeLabel(fit: HandFit): "PASS" | "REVIEW" | null {
  if (fit.grade === "pass") return "PASS";
  return fit.grade === "review" ? "REVIEW" : null;
}

/** The `fingertip_sigma_mm` a backend gives clicks that leave the hand free in some direction. */
export const FINGERTIPS_NOT_HELD_MM = 1000;

/** How firmly a fit's clicks hold the hand, in words, with what an install needs when the backend says; null for a
 * fit that carries no such figure. The figure is shown so that the operator sees it fall as clicks are added. */
export function fingertipsHeldWords(fit: HandFit, installWithinMm: number | undefined): string | null {
  const spread = fit.fingertip_sigma_mm;
  if (typeof spread !== "number" || !Number.isFinite(spread)) return null;
  const needed = typeof installWithinMm === "number" ? ` (needs ${installWithinMm} mm or less)` : "";
  if (spread >= FINGERTIPS_NOT_HELD_MM) return `Fingertips not held by these clicks${needed}`;
  return `Fingertips held to ±${spread < 10 ? spread.toFixed(1) : spread.toFixed(0)} mm${needed}`;
}

/**
 * The figure of the requirement that holds a fit, in words, beside what a pass needs of it; null where the backend
 * names no requirement, one that has no figure, or the fingertip figure itself (`fingertipsHeldWords`).
 */
function heldByWords(fit: HandFit, session: Pick<GloveSession, "pass_needs" | "review_above_rms_px">): string | null {
  const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
  const needs = session.pass_needs;
  if (fit.held_by === "frames" && finite(fit.frames)) return `Clicked on ${fit.frames} ${fit.frames === 1 ? "frame" : "frames"}${neededWords(needs?.frames, "", "or more")}`;
  if (fit.held_by === "clicks" && finite(fit.clicks)) return `Fitted on ${fit.clicks} ${fit.clicks === 1 ? "click" : "clicks"}${neededWords(needs?.clicks, "", "or more")}`;
  // To a tenth: a turn just under what a pass needs must not read as the need itself.
  if (fit.held_by === "view_turn_deg" && finite(fit.view_turn_deg)) return `Frames turned ${fit.view_turn_deg.toFixed(1)}° apart${neededWords(needs?.view_turn_deg, "°", "or more")}`;
  if (fit.held_by === "held_out_px" && finite(fit.held_out_px)) return `Frames left out predicted to ${fit.held_out_px.toFixed(1)} px${neededWords(needs?.held_out_px, " px", "or less")}`;
  if (fit.held_by === "rms_px" && finite(fit.rms_px)) return `Clicks matched to ${fit.rms_px.toFixed(1)} px${neededWords(session.review_above_rms_px, " px", "or less")}`;
  return null;
}

/**
 * The one figure on a hand's face: how firmly the clicks hold its fingertips, unless that is within what an
 * install needs and the backend names another requirement as the one that holds the fit; then that requirement's
 * figure, so the figure shown is the one the sentence beside it is about. Null for a fit with no figure to show.
 */
export function faceFigureWords(fit: HandFit, session: Pick<GloveSession, "install_within_fingertip_mm" | "pass_needs" | "review_above_rms_px">): string | null {
  const held = fingertipsHeldWords(fit, session.install_within_fingertip_mm);
  const within = session.install_within_fingertip_mm;
  // The backend's own figure against the backend's own limit: which figure to show, not a grade of the fit.
  const spreadMet = typeof fit.fingertip_sigma_mm === "number" && typeof within === "number" && fit.fingertip_sigma_mm <= within;
  if (fit.grade !== "review" || !spreadMet) return held;
  return heldByWords(fit, session) ?? held;
}

/** `GET /api/calibration/glove/session`, and the reply to creating, fitting, resetting and installing it. */
export interface GloveSession {
  /** What tells this session from one built after it; absent from a backend that does not tell them apart. */
  id?: string;
  /** The take the frames come from, relative to the recording output. */
  take: string;
  /** How many frames were sampled; a sample's index runs from zero to one less. */
  samples: number;
  /** The frames' width and height in pixels, which every overlay coordinate is in. */
  image_size_wh: [number, number];
  /** The fingers' names in the order a click's `finger` and a hand's `tips_px` index them. */
  fingers: string[];
  /** Pairs of indices into a hand's `joints_px` to join with a line. */
  bones: [number, number][];
  /**
   * Whether the fit began from the station's installed offsets or, with none to build on, from the nominal
   * mounting of a controller on a glove: the same start every time, which only says how a hand is first drawn.
   */
  start: "installed" | "nominal";
  /** The hands the operator may still turn by hand: those that start from no installed offsets and are not fitted
   * yet. Absent from a backend that turns none. */
  turnable?: HandSide[];
  /** Each hand's offset as it stands; the overlays are computed with these. */
  offsets: Record<HandSide, HandOffset>;
  /** Each hand's latest fit, or null while it has none. */
  fits: Record<HandSide, HandFit | null>;
  /** The `rms_px` above which a fit does not pass, in pixels of this session's pictures; absent from a backend
   * that does not say. */
  review_above_rms_px?: number;
  /** The largest `fingertip_sigma_mm` a fit may have and be installed; absent from a backend with no such rule. */
  install_within_fingertip_mm?: number;
  /** Everything a hand's fit needs to pass; absent from a backend that does not say. */
  pass_needs?: PassNeeds;
  /** Whether the offsets may be installed, and the reason when they may not. */
  install: { allowed: boolean; reason: string | null };
  /** Whether the offsets as they stand were installed. */
  installed: boolean;
  /**
   * Why the session can no longer be fitted or installed, as a sentence for the operator: what it was built from
   * changed under it. Null or absent while it can. A read of the session looks again; the calibration overview
   * repeats what was last found.
   */
  stale?: string | null;
  /** What an install did about the recording batch that was open; only on the reply to an install. */
  recording_batch?: InstallBatchOutcome;
  /** What the operator should know before placing a click, one sentence each: a glove skeleton whose joints are
   * not in the expected order, installed offsets the fit does not start from. Nothing here stops a fit. Absent
   * from a backend that has none to give. */
  warnings?: string[];
  /** Which description of the head camera the session projects the hands with; absent from a backend that does not say. */
  camera?: {
    /** Whether it is the corrected picture's camera, as for a take recorded corrected, and not the installed lens calibration. */
    rectified?: boolean;
    /** The lens model of that description. */
    model?: LensModel;
  };
}

/** A frame of reference drawn as three short axes from its origin; a point with no pixel is null. */
export interface AxesPx {
  /** Where the frame's origin lands in the picture. */
  origin: PixelPoint | null;
  /** The end of the x axis. */
  x: PixelPoint | null;
  /** The end of the y axis. */
  y: PixelPoint | null;
  /** The end of the z axis. */
  z: PixelPoint | null;
}

/** One hand projected into a sampled frame with the session's current offsets. */
export interface HandOverlay {
  /** Whether the hand was tracked in this frame; nothing else is read when it was not. */
  valid: boolean;
  /** Each skeleton joint, or null where it has no pixel. */
  joints_px: (PixelPoint | null)[];
  /** Each fingertip in the order of the session's `fingers`, or null where it has no pixel. */
  tips_px: (PixelPoint | null)[];
  /** The wrist as the current offsets place it. */
  wrist_axes_px?: AxesPx | null;
  /** The controller as it was tracked, before any offset. */
  controller_axes_px?: AxesPx | null;
}

/** `GET /api/calibration/glove/session/samples/{i}`. */
export interface GloveSample {
  /** The sample's index in the session. */
  index: number;
  /** The frame's index in the take's video. */
  frame_index: number;
  /** Each hand as the current offsets project it; one that is absent or null was not tracked. */
  overlay: Partial<Record<HandSide, HandOverlay | null>>;
}

/**
 * A quarter turn of a drawn hand in place: `roll` about its own length, which leaves the fingers pointing where they
 * did and faces the palm another way, and `swing` end over end, which points the fingers another way.
 */
export type HandTurn = "roll" | "swing";

/** Where one fingertip really is in one sampled frame, as the operator clicked it. */
export interface GloveClick {
  /** The sample the click was placed on. */
  sample: number;
  /** The hand the fingertip belongs to. */
  side: HandSide;
  /** The finger, as an index into the session's `fingers`. */
  finger: number;
  /** Pixels across. */
  u: number;
  /** Pixels down. */
  v: number;
}

/** What the tool reads of `GET /api/calibration`. */
export interface GloveOverview {
  /** Whether the head camera's intrinsics are installed and readable. */
  headIntrinsics: boolean;
  /** Whether the head camera's position on the headset is installed and readable. */
  headExtrinsics: boolean;
  /** Whether wrist offsets are installed on the station at all, whether or not a fit can start from them. */
  wristOffsets: boolean;
  /** The calibration recording as it stands, or null when none was started since the backend started. */
  recording: CalibrationRecording | null;
  /** The labelling session as it stands, or null when there is none. */
  session: GloveSession | null;
}

const ROOT = "/api/calibration";

/** Why the backend says a session can no longer be fitted or installed, or null while it can. */
export function staleReason(session: GloveSession): string | null {
  return typeof session.stale === "string" && session.stale !== "" ? session.stale : null;
}

/**
 * A failed install of the wrist offsets that says more than why. The station's file is put in place before the
 * calibration log is written, so an install can fail with the offsets installed: the refusal then says so, and
 * what that meant for the recording batch.
 */
export class GloveInstallRefusal extends SettingsHttpError {
  /** Whether the refusal says the offsets were installed all the same. */
  readonly installed: boolean;
  /** What became of the recording batch for offsets that went in; null when the refusal does not say. */
  readonly recordingBatch: InstallBatchOutcome | null;

  /** Keep the public reason, the status it came with, and what the refusal says of the install. */
  constructor(message: string, status: number, installed: boolean, recordingBatch: InstallBatchOutcome | null) {
    super(message, status);
    this.installed = installed;
    this.recordingBatch = recordingBatch;
  }
}

/** A refusal's body as fields to read, empty when it is not a JSON object, and its public reason, or the HTTP
 * status when it gave none. */
async function refusalOf(response: Response): Promise<{ detail: string; body: Record<string, unknown> }> {
  let body: Record<string, unknown> = {};
  try {
    body = recordOf(await response.json());
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  return { detail: typeof body.detail === "string" ? body.detail : `HTTP ${response.status}`, body };
}

/** The backend's public reason for a refusal, or the HTTP status when it gave none. */
async function failureOf(response: Response): Promise<SettingsHttpError> {
  return new SettingsHttpError((await refusalOf(response)).detail, response.status);
}

/** A refused install, with whether its body says the offsets went in and what became of the batch. */
async function installFailureOf(response: Response): Promise<GloveInstallRefusal> {
  const { detail, body } = await refusalOf(response);
  const batch = body.recording_batch;
  return new GloveInstallRefusal(detail, response.status, body.installed === true, typeof batch === "object" && batch !== null ? (batch as InstallBatchOutcome) : null);
}

/** A value as a record, empty when it is not one, so a malformed body fails its field checks instead of throwing. */
function recordOf(value: unknown): Record<string, unknown> {
  return (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
}

/** Checks the session fields the labelling page reads without guarding. */
function parseSession(value: unknown): GloveSession {
  const record = recordOf(value);
  const size = record.image_size_wh;
  const sized = Array.isArray(size) && typeof size[0] === "number" && typeof size[1] === "number";
  const listed = Array.isArray(record.fingers) && Array.isArray(record.bones);
  const stated = typeof record.fits === "object" && record.fits !== null && typeof record.install === "object" && record.install !== null;
  if (typeof record.samples !== "number" || !sized || !listed || !stated) throw new SettingsParseError("glove labelling session is malformed");
  const { warnings } = record;
  // Listed on the page without looking, so anything that is not a list of sentences reads as none.
  const sentences = Array.isArray(warnings) && warnings.every((warning) => typeof warning === "string") ? (warnings as string[]) : [];
  return { ...(value as GloveSession), warnings: sentences };
}

/** Checks that the overlay is there and that a tracked hand carries the points the picture draws. */
function parseSample(value: unknown): GloveSample {
  const overlay = recordOf(value).overlay;
  if (typeof overlay !== "object" || overlay === null) throw new SettingsParseError("glove sample is malformed");
  for (const side of HAND_SIDES) {
    const hand = recordOf((overlay as Record<string, unknown>)[side]);
    // Only a tracked hand is drawn, so only a tracked hand has to be drawable.
    if (hand.valid === true && !(Array.isArray(hand.joints_px) && Array.isArray(hand.tips_px))) throw new SettingsParseError("glove sample is malformed");
  }
  return value as GloveSample;
}

/** Whether the overview lists a calibration file as installed and readable. */
function installed(files: unknown[], name: string): boolean {
  return files.some((file) => {
    const entry = recordOf(file);
    // A file that is there but cannot be read is as good as missing to the fit.
    return entry.name === name && entry.present === true && entry.readable !== false;
  });
}

/** Takes from the overview what this tool needs and leaves the other tools' parts unread. */
function parseOverview(value: unknown): GloveOverview {
  const record = recordOf(value);
  if (!Array.isArray(record.files)) throw new SettingsParseError("calibration overview is malformed");
  const session = record.glove_session ?? null;
  return {
    headIntrinsics: installed(record.files, HEAD_INTRINSICS_FILE),
    headExtrinsics: installed(record.files, HEAD_EXTRINSICS_FILE),
    // There at all, readable or not: a fit that does not start from a file that is there has another reason
    // than none being installed.
    wristOffsets: record.files.some((file) => {
      const entry = recordOf(file);
      return entry.name === WRIST_OFFSETS_FILE && entry.present === true;
    }),
    recording: (record.recording ?? null) as CalibrationRecording | null,
    session: session === null ? null : parseSession(session),
  };
}

/** Reads one JSON body under the read bound, with the credential. */
function readJson(path: string, controlToken: string, signal: AbortSignal | undefined): Promise<unknown> {
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch(path, { signal: bounded, headers: { "X-Control-Token": controlToken } });
    if (!response.ok) throw await failureOf(response);
    return response.json();
  });
}

/** Sends one change and parses the session every change answers with. A field left undefined is not sent. `refusal`
 * makes the error a refused change is thrown as; the backend's reason with its status unless the caller reads more. */
function changeSession(path: string, controlToken: string, body: unknown, refusal: (response: Response) => Promise<Error> = failureOf): Promise<GloveSession> {
  // Given a change's bound: building a session decodes video, and a fit runs a solver.
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (signal) => {
    const response = await fetch(path, { method: "POST", signal, headers: { "content-type": "application/json", "X-Control-Token": controlToken }, body: JSON.stringify(body) });
    if (!response.ok) throw await refusal(response);
    return parseSession(await response.json());
  });
}

/** Read whether the headset is calibrated, and the recording and labelling session a reopened tool resumes. */
export async function fetchGloveOverview(controlToken: string, signal?: AbortSignal): Promise<GloveOverview> {
  return parseOverview(await readJson(ROOT, controlToken, signal));
}

/** Build the labelling session from a take, replacing any earlier one; null means the take the tool recorded last. */
export function createGloveSession(controlToken: string, take: string | null): Promise<GloveSession> {
  return changeSession(`${ROOT}/glove/session`, controlToken, { take, samples: GLOVE_SESSION_SAMPLES });
}

/** Read the labelling session as it stands; rejects with a 404 `SettingsHttpError` when there is none. */
export async function fetchGloveSession(controlToken: string, signal?: AbortSignal): Promise<GloveSession> {
  return parseSession(await readJson(`${ROOT}/glove/session`, controlToken, signal));
}

/** The query a sample read names its session with, so that a session built since refuses it with a 409; none without an id. */
function naming(session: string | undefined): string {
  return session === undefined ? "" : `?session=${encodeURIComponent(session)}`;
}

/** Read one sample's hands as the session's current offsets project them; `session` is the id of the session meant. */
export async function fetchGloveSample(controlToken: string, index: number, signal?: AbortSignal, session?: string): Promise<GloveSample> {
  return parseSample(await readJson(`${ROOT}/glove/session/samples/${index}${naming(session)}`, controlToken, signal));
}

/**
 * Read one sample's frame as recorded; `session` is the id of the session meant. It is fetched, not linked,
 * because an image element cannot send the token.
 */
export function fetchGloveFrame(controlToken: string, index: number, signal?: AbortSignal, session?: string): Promise<Blob> {
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch(`${ROOT}/glove/session/samples/${index}/frame${naming(session)}`, { signal: bounded, headers: { "X-Control-Token": controlToken } });
    if (!response.ok) throw await failureOf(response);
    return response.blob();
  });
}

/**
 * Fit each hand that has enough clicks. The browser owns the click list, so all of it is sent every time.
 * `session` is the id of the session the clicks were placed on: one built since refuses them with a 409.
 */
export function fitGloveSession(controlToken: string, clicks: GloveClick[], session?: string): Promise<GloveSession> {
  return changeSession(`${ROOT}/glove/session/fit`, controlToken, { clicks, session });
}

/** Turn one hand a quarter turn in place before it is fitted, when it is drawn the wrong way round; `session` as for a fit. */
export function turnGloveHand(controlToken: string, side: HandSide, about: HandTurn, session?: string): Promise<GloveSession> {
  return changeSession(`${ROOT}/glove/session/turn`, controlToken, { side, about, session });
}

/** Return the session to the offsets it started from and forget its fits; `session` as for a fit. */
export function resetGloveSession(controlToken: string, session?: string): Promise<GloveSession> {
  return changeSession(`${ROOT}/glove/session/reset`, controlToken, { session });
}

/** Install the session's offsets as the station's wrist offsets, stamped with the operator's name; `session` as for
 * a fit. Rejects with a `GloveInstallRefusal`, which says when the offsets went in although the install failed. */
export function installGloveOffsets(controlToken: string, operator: string, session?: string): Promise<GloveSession> {
  return changeSession(`${ROOT}/glove/session/install`, controlToken, { operator, session }, installFailureOf);
}
