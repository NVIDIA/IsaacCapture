// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The rectification tool's calls about kept takes (`/api/calibration/rectification/...`): the folders a take is
 * chosen from, what a take holds, one frame of it in up to three views, and the corrected copy of a take as a job
 * that is started, read and cancelled.
 *
 * Every call carries the run's control token. The backend decides everything and words every refusal; what is
 * here checks the parts of a reply the page reads without guarding, and nothing more. On a station that left the
 * recordings browser switched off, the take calls and the start of a copy are refused in one sentence, which the
 * copy's own state carries too (`browsing_off`).
 */
import type { LensModel, RectificationFigures } from "./calibrationTypes";
import { CHANGE_TIMEOUT_MS, READ_TIMEOUT_MS, withTimeout } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

const ROOT = "/api/calibration/rectification";

/** One folder of the recording output, as the take chooser lists it. */
export interface TakeFolder {
  /** The folder's name. */
  name: string;
  /** Whether the folder is a take that can be opened, and not a folder that holds takes or a take that still waits. */
  take: boolean;
  /** What the recorder made of a take that can be opened: kept, flagged or quarantined. Null or absent when no record of its session says. */
  outcome?: string | null;
  /** When the folder last changed, in seconds since the epoch. */
  mtime: number;
}

/** `GET .../takes?path=`: the folders under one folder of the recording output. */
export interface TakeListing {
  /** The folder listed, relative to the recording output; empty for the output itself. */
  path: string;
  /** Its folders; files are not listed. */
  entries: TakeFolder[];
}

/** How a take's video was recorded: as the camera delivered it, already corrected, or nobody can say. */
export type TakeRecorded = "as_received" | "corrected" | "unknown";

/** One camera video of a take, in `GET .../take`. */
export interface TakeCamera {
  /** The camera's name, which is its video's name. */
  camera: string;
  /** How many frames the take holds of it. */
  frames: number;
  /** The time from its first frame to its last, in seconds. */
  duration_s: number;
  /** How its video was recorded. */
  recorded: TakeRecorded;
  /** Why that is unknown, as a sentence; null otherwise. */
  recorded_note: string | null;
  /** The station role whose files in the take's session describe the camera; null when nothing tells, and for a
   * video recorded corrected, which needs no lens to be shown. */
  role: string | null;
  /** What told the role: a file of the take's session stamped for the camera, or the station's roles as they are now. */
  role_told_by: "take" | "station" | null;
}

/** A lens calibration file, as far as it states each fact in a form the page can show. */
export interface TakeLens {
  /** The file's base name. */
  file: string;
  /** The lens model it was solved with. */
  model: LensModel | null;
  /** Its solve error in pixels. */
  rms_px: number | null;
  /** When it was made, as the station wrote it. */
  calibrated_at: string | null;
  /** The camera it was solved for. */
  camera: string | null;
  /** Why the file cannot be used though the session holds it; absent or null for one that was read. */
  problem?: string | null;
}

/** `GET .../take?take=`: what a kept take holds. */
export interface TakeDescription {
  /** The take, relative to the recording output. */
  take: string;
  /** Its camera videos. */
  cameras: TakeCamera[];
  /** For each camera role, the lens calibration the take's own session holds; null where it holds none. */
  lenses: Record<string, TakeLens | null>;
  /** Where a corrected copy of the take goes, and whether one is there already: a copy is never replaced. */
  copy: {
    /** The copy's place, relative to the recording output; null for a take whose copy has no place there. */
    name: string | null;
    /** Whether something is there already. */
    exists: boolean;
    /** Why no copy of the take can be written from the page, in the sentence its start is refused with; null
     * when one can. */
    problem: string | null;
  };
}

/** The views of a frame: as recorded, corrected to the lens's whole view, and in the stored framing. */
export type TakeViewName = "recorded" | "corrected" | "stored";

/** The views in the order they are shown. */
export const TAKE_VIEWS: readonly TakeViewName[] = ["recorded", "corrected", "stored"];

/** One view of a frame that could be made. */
export interface TakeViewPicture {
  /** The picture as base64 JPEG, no larger than the size asked for. */
  jpeg: string;
  /** The picture's own width and height in pixels, before it was shrunk for sending. */
  size_wh: [number, number];
  /** What the planner says of the view, or what the take's own record says of a video recorded corrected; null
   * when that record does not describe the video. */
  figures?: RectificationFigures | null;
  /** What the planner warns of in the stored framing, one sentence each. */
  warnings?: string[];
  /** Whether the part the stored framing keeps is outlined on the whole view. */
  outlined?: boolean;
  /** Whether the stored framing is the picture as recorded: the take was recorded already corrected. */
  same_as_recorded?: boolean;
  /** Why the take's record does not describe its video, as a sentence; null or absent when it does. */
  problem?: string | null;
}

/** One view of a frame that cannot be shown, with the backend's sentence for why. */
export interface TakeViewUnavailable {
  /** Why the view cannot be shown. */
  unavailable: string;
}

/** One view of a frame: a picture, or why there is none. */
export type TakeView = TakeViewPicture | TakeViewUnavailable;

/** `POST .../take/frame`: one frame of a take in the views asked for. */
export interface TakeFrame {
  /** The take, relative to the recording output. */
  take: string;
  /** The camera. */
  camera: string;
  /** The role the views were made for; null when none was given. */
  role: string | null;
  /** The frame's number, from zero. */
  frame: number;
  /** How many frames the take holds of the camera. */
  frames: number;
  /** When the frame was captured, in seconds since the camera's first frame. */
  time_s: number;
  /** The time from the first frame to the last, in seconds. */
  duration_s: number;
  /** The video's frame rate. */
  fps: number;
  /** How the video was recorded. */
  recorded: TakeRecorded;
  /** One sentence that says what is shown and what it rests on. */
  headline: string;
  /** The calibration the headline names; null when it names none. */
  calibration: TakeLens | null;
  /** The views asked for. */
  views: Partial<Record<TakeViewName, TakeView>>;
}

/** The picture a copy's videos are corrected into, and the stored framing a frame is shown in. */
export interface CopyGeometry {
  /** The corrected picture's width and height in pixels; both even. */
  output_size_wh: [number, number];
  /** How much of the camera's view is kept, from 0 to 1. */
  balance: number;
  /** A scale on the field of view. */
  fov_scale: number;
  /** Whether pixels with no source pixel are allowed. */
  allow_border: boolean;
  /** A stated camera matrix; null leaves the view to the balance and the scale. */
  K: number[][] | null;
  /** The oversample; null gives each camera what its own reduction needs. */
  oversample: number | null;
}

/** The body of `POST .../take/frame`. */
export interface TakeFrameRequest {
  /** The take, relative to the recording output. */
  take: string;
  /** The camera. */
  camera: string;
  /** The role whose files in the take's session describe the camera; null when none is chosen. */
  role: string | null;
  /** The frame's number, from zero. */
  frame: number;
  /** The views wanted. */
  views: TakeViewName[];
  /** The longer side each view is sent at, at most. */
  max_side: number;
  /** The stored framing, for a take recorded as received. */
  geometry: CopyGeometry;
}

/** One video encoder a copy can be written with. */
export interface CopyEncoder {
  /** The encoder's name, as a request names it. */
  name: string;
  /** The qualities it takes and the one it gets when none is chosen; null for an encoder with none to set. */
  quality: {
    /** The best picture. */
    min: number;
    /** The smallest file. */
    max: number;
    /** What a copy is written at when no quality is chosen. */
    default: number;
  } | null;
  /** Why it cannot be used on the backend's computer, as a sentence; null when it can. */
  problem: string | null;
}

/** What a copy can be asked for. */
export interface CopyOptions {
  /** Every encoder. */
  encoders: CopyEncoder[];
  /** The encoder a copy gets when none is chosen. */
  encoder: string;
  /** The picture a copy gets when none is chosen. */
  geometry: CopyGeometry;
}

/** Where a copy stands. */
export type CopyState = "idle" | "running" | "done" | "failed" | "cancelled";

/** What became of one camera that a copy was asked for. */
export interface CopyCameraResult {
  /** The camera. */
  camera: string;
  /** The role it was corrected as. */
  role: string;
  /** Whether its video was written corrected. */
  rectified: boolean;
  /** Why it was left out, as a sentence. */
  reason?: string;
  /** How many frames were written. */
  frames?: number;
  /** The video's size as recorded. */
  source_size_wh?: [number, number];
  /** The corrected video's size. */
  size_wh?: [number, number];
  /** The corrected picture's field of view across and down, in degrees. */
  field_of_view_deg?: [number, number];
  /** The calibration file it was corrected with. */
  calibration_file?: string;
  /** Whose that file is: the take's own session's, or the station's as it is now. */
  calibration_source?: "session" | "station";
  /** What else the operator should know of it, one sentence each. */
  notes?: string[];
}

/** The copy the backend holds: being written, or how the last one ended. */
export interface CopyJob {
  /** Where it stands; `idle` when there has been none. */
  state: CopyState;
  /** What tells this copy from another. */
  id?: string;
  /** The take being copied, relative to the recording output. */
  take?: string;
  /** Each camera asked for, with its role. */
  cameras?: Record<string, string>;
  /** The encoder. */
  encoder?: string;
  /** The quality; null for an encoder with none. */
  quality?: number | null;
  /** How much is written, from 0 to 1; null while that cannot be told. */
  progress?: number | null;
  /** What the copy is doing or came to, as the backend words it. */
  message?: string;
  /** Whether the copy is held while a take is being recorded. */
  paused?: boolean;
  /** The camera being written; null before the first frame. The message says the same in words. */
  camera?: string | null;
  /** How many frames of that camera are written. */
  frame?: number;
  /** How many frames its video declares; zero when its container does not say. */
  frames?: number;
  /** Why it failed, as a sentence. */
  error?: string;
  /** What was written, once it is done. */
  result?: {
    /** The copy's place, relative to the recording output. */
    copy: string;
    /** The encoder it was written with. */
    encoder: string;
    /** The quality it was written at; null for an encoder with none. */
    quality: number | null;
    /** What became of each camera asked for. */
    cameras: CopyCameraResult[];
  };
}

/** `GET .../copy`, and the reply to starting and cancelling a copy. */
export interface CopyOverview {
  /** The copy the backend holds. */
  job: CopyJob;
  /** What a copy can be asked for. */
  options: CopyOptions;
  /**
   * Why no take can be chosen, looked through or copied on this station, as the backend's sentence: its recordings
   * may not be browsed over the web. Null or absent where they may. The take routes and the start of a copy answer
   * with the same sentence.
   */
  browsing_off?: string | null;
}

/** The body of `POST .../copy`. */
export interface CopyRequest {
  /** The take, relative to the recording output. */
  take: string;
  /** Each camera video to correct, with the role whose calibration corrects it. */
  cameras: Record<string, string>;
  /** The picture the videos are corrected into. */
  geometry: CopyGeometry;
  /** The encoder. */
  encoder: string;
  /** The quality; null for an encoder with none to set. */
  quality: number | null;
}

const RECORDED: readonly unknown[] = ["as_received", "corrected", "unknown"];
const COPY_STATES: readonly unknown[] = ["idle", "running", "done", "failed", "cancelled"];

/** A value as an object to read fields from; anything else reads as an object with none. */
function fieldsOf(value: unknown): Record<string, unknown> {
  return (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
}

/** Whether a value is a list of objects, each of which passes `sound`. */
function listOf(value: unknown, sound: (entry: Record<string, unknown>) => boolean): boolean {
  return Array.isArray(value) && value.every((entry) => typeof entry === "object" && entry !== null && sound(entry as Record<string, unknown>));
}

/** Whether a value is a width and a height. */
function isSize(value: unknown): boolean {
  return Array.isArray(value) && value.length === 2 && value.every((side) => typeof side === "number");
}

/** Checks the folders' names and which of them are takes. */
export function parseTakeListing(value: unknown): TakeListing {
  const record = fieldsOf(value);
  // What became of a take is words or nothing; a backend that does not say leaves the key out.
  const outcomeSound = (outcome: unknown) => outcome === undefined || outcome === null || typeof outcome === "string";
  if (typeof record.path !== "string" || !listOf(record.entries, (entry) => typeof entry.name === "string" && typeof entry.take === "boolean" && outcomeSound(entry.outcome))) throw new SettingsParseError("take listing is malformed");
  return value as TakeListing;
}

/** Checks each camera's name, frames and how it was recorded, and where a copy goes or why it has no place. */
export function parseTakeDescription(value: unknown): TakeDescription {
  const record = fieldsOf(value);
  const copy = fieldsOf(record.copy);
  const cameraSound = (camera: Record<string, unknown>) => typeof camera.camera === "string" && typeof camera.frames === "number" && RECORDED.includes(camera.recorded);
  // A backend that states no problem has none; a copy with no place must say why.
  const problem = copy.problem ?? null;
  const placed = typeof copy.name === "string" && problem === null;
  const refused = copy.name === null && typeof problem === "string";
  if (typeof record.take !== "string" || !listOf(record.cameras, cameraSound) || !(placed || refused) || typeof copy.exists !== "boolean") throw new SettingsParseError("take description is malformed");
  return {
    ...(value as TakeDescription),
    lenses: fieldsOf(record.lenses) as Record<string, TakeLens | null>,
    copy: { name: copy.name as string | null, exists: copy.exists, problem: problem as string | null },
  };
}

/** Whether one view is a picture with its size, or a sentence for why there is none. */
function viewSound(view: unknown): boolean {
  const record = fieldsOf(view);
  return typeof record.unavailable === "string" || (typeof record.jpeg === "string" && isSize(record.size_wh));
}

/** Checks where the frame lies in the take, the sentence that says what is shown, and each view sent. */
export function parseTakeFrame(value: unknown): TakeFrame {
  const record = fieldsOf(value);
  const numbers = [record.frame, record.frames, record.time_s, record.duration_s].every((number) => typeof number === "number");
  const views = record.views;
  if (!numbers || typeof record.headline !== "string" || !RECORDED.includes(record.recorded) || typeof views !== "object" || views === null || !Object.values(views).every(viewSound)) {
    throw new SettingsParseError("take frame is malformed");
  }
  return value as TakeFrame;
}

/** Checks the job's state, and the encoders and the picture the copy's controls are built from. */
export function parseCopyOverview(value: unknown): CopyOverview {
  const record = fieldsOf(value);
  const job = fieldsOf(record.job);
  const options = fieldsOf(record.options);
  const geometry = fieldsOf(options.geometry);
  const optionsSound = listOf(options.encoders, (encoder) => typeof encoder.name === "string") && typeof options.encoder === "string" && isSize(geometry.output_size_wh) && typeof geometry.balance === "number" && typeof geometry.fov_scale === "number";
  // A finished copy is shown from its result, camera by camera.
  const resultSound = job.state !== "done" || (typeof fieldsOf(job.result).copy === "string" && listOf(fieldsOf(job.result).cameras, (camera) => typeof camera.camera === "string"));
  if (!COPY_STATES.includes(job.state) || !optionsSound || !resultSound) throw new SettingsParseError("corrected copy is malformed");
  return value as CopyOverview;
}

/** The backend's public reason for a refusal, or the HTTP status when it gave none; the status is kept either way. */
async function failureOf(response: Response): Promise<SettingsHttpError> {
  let detail: unknown;
  try {
    detail = fieldsOf(await response.json()).detail;
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  return new SettingsHttpError(typeof detail === "string" ? detail : `HTTP ${response.status}`, response.status);
}

/** Read one route with the credential, under a read's bound, and parse the reply. */
function read<T>(path: string, controlToken: string, signal: AbortSignal | undefined, parse: (value: unknown) => T): Promise<T> {
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch(`${ROOT}${path}`, { signal: bounded, headers: { "X-Control-Token": controlToken } });
    if (!response.ok) throw await failureOf(response);
    return parse(await response.json());
  });
}

/** Send one body with the credential, under the bound given, and parse the reply. */
function send<T>(path: string, controlToken: string, body: unknown, bound: number, signal: AbortSignal | undefined, parse: (value: unknown) => T): Promise<T> {
  return withTimeout(signal, bound, async (bounded) => {
    const response = await fetch(`${ROOT}${path}`, { method: "POST", signal: bounded, headers: { "content-type": "application/json", "X-Control-Token": controlToken }, body: JSON.stringify(body) });
    if (!response.ok) throw await failureOf(response);
    return parse(await response.json());
  });
}

/** Read the folders under `path` of the recording output, each marked as a take that can be opened or not. */
export function fetchTakes(controlToken: string, path: string, signal?: AbortSignal): Promise<TakeListing> {
  return read(`/takes?path=${encodeURIComponent(path)}`, controlToken, signal, parseTakeListing);
}

/** Read what a kept take holds: its cameras, how each was recorded, and the calibration its session froze. */
export function fetchTake(controlToken: string, take: string, signal?: AbortSignal): Promise<TakeDescription> {
  return read(`/take?take=${encodeURIComponent(take)}`, controlToken, signal, parseTakeDescription);
}

/** Read one frame of a take in the views asked for. It changes nothing, and is given a read's bound: the backend
 * keeps the video open between frames. */
export function fetchTakeFrame(controlToken: string, request: TakeFrameRequest, signal?: AbortSignal): Promise<TakeFrame> {
  return send("/take/frame", controlToken, request, READ_TIMEOUT_MS, signal, parseTakeFrame);
}

/** Read the copy the backend holds and what a copy can be asked for. */
export function fetchCopy(controlToken: string, signal?: AbortSignal): Promise<CopyOverview> {
  return read("/copy", controlToken, signal, parseCopyOverview);
}

/** Start writing a corrected copy of a take; rejects with the backend's reason when one cannot start now. */
export function startCopy(controlToken: string, request: CopyRequest): Promise<CopyOverview> {
  return send("/copy", controlToken, request, CHANGE_TIMEOUT_MS, undefined, parseCopyOverview);
}

/** Tell the copy being written to stop; it is gone from disk once its job no longer says it is running. */
export function cancelCopy(controlToken: string): Promise<CopyOverview> {
  return send("/copy/cancel", controlToken, {}, CHANGE_TIMEOUT_MS, undefined, parseCopyOverview);
}
