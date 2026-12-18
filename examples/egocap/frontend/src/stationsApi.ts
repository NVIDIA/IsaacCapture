// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The station registry (`/api/stations`), the calibration files that follow its camera roles
 * (`/api/camera-roles`), and the station's uptime for today (`/api/station-uptime`).
 *
 * Reading either needs nothing, though the uptime's notes are left empty for a read without the run's control
 * token; every change carries that token, as recording commands do.
 */
import { CHANGE_TIMEOUT_MS, READ_TIMEOUT_MS, withTimeout } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

/** One station as the backend lists it. */
export interface StationRecord {
  id: string;
  name: string;
  camera_type: string | null;
  /** Which offered camera fills each role; null where unassigned. Every role is present. */
  camera_roles: Record<string, string | null>;
  /** Why this station cannot record yet, most important first; empty when it can. */
  problems: string[];
  /** The tracking devices that must be connected before a take, by id; absent or empty when it requires none. A
   * name the backend read from its file and does not know is listed as it was written. */
  required_devices?: string[];
  /** The required devices the capture session here does not report, and so cannot be connected here; absent from a
   * backend that does not say, empty while the capture session has reported no devices yet. */
  unreported_devices?: string[];
  /** The port label the station stated for a camera, by camera name; absent from a backend that keeps none. */
  camera_labels?: Record<string, string>;
}

/** One camera of the run or the session, as the Station tab lists it. */
export interface StationCamera {
  /** The stream id, which is also the capture session's name for the camera: what a role's assignment names. */
  name: string;
  /** Whether the launcher bridges it, so that its picture reaches the page as live video. */
  bridged: boolean;
  /** Whether the capture session offers it now. */
  offered: boolean;
  /** The device as the sender knows it, such as "Argus device 0"; null when that is not known. */
  device: string | null;
  /** The role this run was started with for it; null for none. */
  launched_role: string | null;
  /** What the recorder's video source has observed of it in the video room; absent when it observed nothing
   * (no recordable stream, or a backend that does not say). */
  video?: CameraVideo;
}

/** What was observed of one camera in the video room. Every field is null while no room is joined, which says
 * nothing of whether the camera is missing. */
export interface CameraVideo {
  /** Whether the camera's track is subscribed; false while a requested subscription is not yet confirmed, which
   * does not by itself show a fault at the sender. */
  subscribed: boolean | null;
  /** The frames received in this join. */
  frames_received: number | null;
  /** Seconds since the frame count was last seen to grow; null until a frame has arrived. */
  last_frame_age_s: number | null;
}

/** What the backend says of the roles against the run that is up and against the lens files. */
export interface CameraAssignmentState {
  /** Whether the roles were changed after the capture stack started, so that a new start would differ. */
  restart_needed: boolean;
  /** The backend's sentence for that, shown as it is; null when no restart is needed. */
  restart_note: string | null;
  /** The backend's sentences about a role's lens file and the camera now in the role, shown as they are. */
  lens_notes: string[];
  /** What the change this listing answers did to the calibration files, one backend sentence each; empty in a
   * plain read, absent from a backend that moves none. */
  moved?: string[];
  /** The lens files of assigned roles, and the head position file, that name no camera, each waiting to be
   * confirmed; absent from a backend that asks for none. */
  unconfirmed?: UnconfirmedLens[];
  /** The backend's sentence while a move of the lens files is not finished; null or absent otherwise. */
  half_done?: string | null;
}

/** A lens file, or the head position file, that names no camera, under a role a camera fills. It is a warning and
 * holds nothing; the operator confirms it as that camera's here, or calibrates again. */
export interface UnconfirmedLens {
  /** The file's name, which a confirmation names. */
  file: string;
  /** The role the file belongs to. */
  role: string;
  /** The camera now in that role, by stream id: confirming stamps the file for it. */
  camera: string;
  /** The backend's sentence for what confirming says, shown as it is. */
  ask: string;
  /** Which file it is: a role's lens file, or where the head camera sits on the headset. Absent from a backend
   * that lists lens files only. */
  kind?: "lens" | "head_position";
}

/** One file's confirmation as it is sent: the file, and the camera the page showed as the one in its role. The
 * backend refuses it when another camera fills that role by then. */
export interface LensConfirmation {
  /** The file's name. */
  file: string;
  /** The stream id of the camera the operator confirmed the file for. */
  camera: string;
}

/** The operator's answer about a file that names no camera under a role that changes hands: `stay` leaves it under
 * its role's name, still naming no camera and still warned of; `follow` says it was made with the camera that had
 * the role, so that it is recorded as that camera's and goes with it. `stay` is what applies with no answer. */
export type UnnamedAnswer = "stay" | "follow";

/** The answers a change of the roles in effect, or its dry run, carries, by file name. */
export type UnnamedAnswers = Record<string, UnnamedAnswer>;

/** One question the dry run asks: a file that names no camera under a role the change takes from its camera. */
export interface UnnamedAsk {
  /** The file's name, which the answer is sent under. */
  file: string;
  /** The role the file is under. */
  role: string;
  /** The camera that has the role until the change, by stream id: `follow` records the file as this camera's. */
  camera: string;
  /** The backend's question, shown as it is. */
  question: string;
  /** Which file it is: a role's lens file, which `follow` sends after its camera, or where the head camera sits on
   * the headset, which never moves. Absent from a backend that does not say; the file is then taken for a lens. */
  kind?: "lens" | "head_position";
}

/** The reply to the dry run of a change of camera roles: what saving it would do to the calibration files. */
export interface RolesPreview {
  /** One backend sentence for each thing the save would do with the answers the dry run was sent, in order; empty
   * when it would do nothing. */
  will: string[];
  /** Why the backend would refuse the save, as its sentence; null when it would not. */
  refusal: string | null;
  /** What the change asks the operator, one for each file that names no camera under a role that changes hands;
   * absent from a backend that asks nothing. */
  asks?: UnnamedAsk[];
}

/** A tracking device a station can require. */
export interface TrackingDevice {
  /** The name a station stores for it. */
  id: string;
  /** The name the operator reads. */
  name: string;
}

/** What was observed of the video room as a whole; fields are null while no room is joined. */
export interface RoomVideo {
  joined?: boolean;
  /** Whether the join found a checked first frame of every camera and a usable clock mapping. */
  prepared?: boolean;
  feeding?: boolean;
  stage?: string | null;
  /** What the join is waiting for, or null. */
  waiting?: string | null;
  /** Why the cameras' clocks cannot be mapped yet, or null. */
  timing_problem?: string | null;
}

/** `GET /api/stations`, and the reply to every registry change. */
export interface StationListing {
  stations: StationRecord[];
  /** The id of the station in use, or null when none is: the deployment's own station label then applies. */
  selected: string | null;
  roles: string[];
  camera_types: string[];
  /** The tracking devices a station can require, in the order they are listed; absent from a backend that holds a take for none. */
  tracking_devices?: TrackingDevice[];
  /** The station label recordings carry right now. */
  label: string;
  /** Why the station in use cannot change now (a take is being recorded), or null. */
  locked_reason: string | null;
  /** Set when the saved registry could not be read. */
  warning?: string;
  /** The video room's state, once for all cameras; absent from a backend that does not stand in the room. */
  video?: RoomVideo;
  /** Every camera the run bridges, then every other one the session offers or a station names; absent from a
   * backend that lists none. */
  cameras?: StationCamera[];
  /** What a change of the roles means for the run that is up; absent from a backend that does not say. */
  assignment?: CameraAssignmentState;
}

/** The fields a station can be created or changed with; a role change may name only some roles. */
export interface StationChange {
  name?: string;
  camera_type?: string | null;
  camera_roles?: Record<string, string | null>;
  /** Every tracking device the station requires, by id: the list replaces the saved one, and an empty list requires none. */
  required_devices?: string[];
  /** Port labels by camera name; only the cameras named are changed, and null or an empty text removes a label. */
  camera_labels?: Record<string, string | null>;
}

/** The backend's public reason for a refusal, or the HTTP status when it gave none. */
async function failureOf(response: Response): Promise<SettingsHttpError> {
  let detail = `HTTP ${response.status}`;
  let halfDone = false;
  try {
    const body = (await response.json()) as { detail?: unknown; half_done?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
    // Said by the one 503 after which the change may still be carried out.
    halfDone = body.half_done === true;
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  return new SettingsHttpError(detail, response.status, halfDone);
}

/** Checks the fields the page reads without guarding; the rest is trusted, since the two halves ship together. */
function parseListing(value: unknown): StationListing {
  const record = (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
  if (!Array.isArray(record.stations) || !Array.isArray(record.roles) || typeof record.label !== "string") {
    throw new SettingsParseError("station listing is malformed");
  }
  return value as StationListing;
}

/** Sends one request and parses the listing every station route answers with. */
function listingFrom(path: string, init: RequestInit): Promise<StationListing> {
  // A change is given longer than a read: putting another station in use ends the recording batch first.
  const bound = init.method === undefined ? READ_TIMEOUT_MS : CHANGE_TIMEOUT_MS;
  return withTimeout(init.signal ?? undefined, bound, async (signal) => {
    const response = await fetch(path, { ...init, signal });
    if (!response.ok) throw await failureOf(response);
    return parseListing(await response.json());
  });
}

/** Checks the dry run's answer in full: its sentences are all the page shows of it. */
function parsePreview(value: unknown): RolesPreview {
  const record = (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
  const sentences = Array.isArray(record.will) && record.will.every((line) => typeof line === "string");
  // A backend that asks nothing sends no `asks`; one that sends them is read in full, since an answer is sent
  // under the file's name and the camera is named to the operator.
  const asked = record.asks === undefined || (Array.isArray(record.asks) && record.asks.every(isUnnamedAsk));
  if (!sentences || !asked || (record.refusal !== null && typeof record.refusal !== "string")) throw new SettingsParseError("the preview of a role change is malformed");
  const answer = { will: record.will as string[], refusal: record.refusal as string | null };
  return record.asks === undefined ? answer : { ...answer, asks: (record.asks as UnnamedAsk[]).map(askOf) };
}

/** One question with the fields the page reads, and its kind where the backend names one the page knows. What the
 * backend repeats of the request's own answer is left out: the page shows the answer it sent. */
function askOf({ file, role, camera, question, kind }: UnnamedAsk): UnnamedAsk {
  return kind === "lens" || kind === "head_position" ? { file, role, camera, question, kind } : { file, role, camera, question };
}

/** Whether a value is one question of the dry run, with every field the page shows or sends. */
function isUnnamedAsk(value: unknown): value is UnnamedAsk {
  const ask = (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
  return [ask.file, ask.role, ask.camera, ask.question].every((field) => typeof field === "string");
}

/** A request body with the operator's answers, where there are any: with none the field is left out, and the
 * backend leaves every file that names no camera where it is. */
function withUnnamed<T extends object>(body: T, unnamed: UnnamedAnswers | undefined): T & { unnamed?: UnnamedAnswers } {
  return unnamed === undefined || Object.keys(unnamed).length === 0 ? body : { ...body, unnamed };
}

/** The headers of a change: the credential, and the JSON type when a body follows. */
function changeHeaders(controlToken: string, withBody: boolean): Record<string, string> {
  return withBody ? { "content-type": "application/json", "X-Control-Token": controlToken } : { "X-Control-Token": controlToken };
}

/** Load the registry. No credential is sent: the page reads the headset's address from the start-of-day flow. */
export function fetchStations(signal?: AbortSignal): Promise<StationListing> {
  return listingFrom("/api/stations", { signal });
}

/** Add a station. */
export function addStation(controlToken: string, fields: StationChange): Promise<StationListing> {
  return listingFrom("/api/stations", { method: "POST", headers: changeHeaders(controlToken, true), body: JSON.stringify(fields) });
}

/** Change the named fields of one station. `unnamed` carries the operator's answers about files that name no
 * camera, as the dry run on screen was asked with them; the backend refuses an answer for a file it does not ask about. */
export function updateStation(controlToken: string, id: string, changes: StationChange, unnamed?: UnnamedAnswers): Promise<StationListing> {
  return listingFrom(`/api/stations/${encodeURIComponent(id)}`, { method: "PUT", headers: changeHeaders(controlToken, true), body: JSON.stringify(withUnnamed(changes, unnamed)) });
}

/** Delete one station. */
export function deleteStation(controlToken: string, id: string): Promise<StationListing> {
  return listingFrom(`/api/stations/${encodeURIComponent(id)}`, { method: "DELETE", headers: changeHeaders(controlToken, false) });
}

/** Put a station in use, or none for null, with the operator's answers about files that name no camera. */
export function selectStation(controlToken: string, id: string | null, unnamed?: UnnamedAnswers): Promise<StationListing> {
  return listingFrom("/api/stations/select", { method: "POST", headers: changeHeaders(controlToken, true), body: JSON.stringify(withUnnamed({ id }, unnamed)) });
}

/** Ask what saving these roles would do to the calibration files, for a station by its id or for the Camera setup
 * with null. Nothing is changed by asking. The caller's signal abandons a question whose roles were edited again.
 * `unnamed` carries the operator's answers so far: the reply says what the save would do with them. */
export function previewCameraRoles(controlToken: string, station: string | null, cameraRoles: Record<string, string | null>, signal?: AbortSignal, unnamed?: UnnamedAnswers): Promise<RolesPreview> {
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch("/api/camera-roles/preview", { signal: bounded, method: "POST", headers: changeHeaders(controlToken, true), body: JSON.stringify(withUnnamed({ station, camera_roles: cameraRoles }, unnamed)) });
    if (!response.ok) throw await failureOf(response);
    return parsePreview(await response.json());
  });
}

/** Ask what putting a station in use, or none for null, would do to the calibration files: its roles, or the
 * Camera setup's, would then be the ones in effect. Deleting the station in use is asked about with null, since it
 * leaves none in use. Nothing is changed by asking. `unnamed` carries the operator's answers so far. */
export function previewStationInUse(controlToken: string, station: string | null, signal?: AbortSignal, unnamed?: UnnamedAnswers): Promise<RolesPreview> {
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch("/api/camera-roles/preview", { signal: bounded, method: "POST", headers: changeHeaders(controlToken, true), body: JSON.stringify(withUnnamed({ station, selecting: true }, unnamed)) });
    if (!response.ok) throw await failureOf(response);
    return parsePreview(await response.json());
  });
}

/** Say that each named file, which names no camera, was made with the camera named beside it, the one the page
 * showed in its role; the backend stamps the files and answers with the listing, or refuses them all when one of
 * those cameras no longer fills its file's role. */
export function confirmLensFiles(controlToken: string, files: readonly LensConfirmation[]): Promise<StationListing> {
  // Only the two fields of the contract are sent, whatever else the entries the page holds carry.
  const pairs = files.map(({ file, camera }) => ({ file, camera }));
  return listingFrom("/api/camera-roles/confirm-lens", { method: "POST", headers: changeHeaders(controlToken, true), body: JSON.stringify({ files: pairs }) });
}

export type UptimeState = "ready" | "recording" | "down";

/** One stretch of the day in which the station could not record. */
export interface UptimeBlocker {
  /** Why the station could not record, as it was first observed. */
  reason: string;
  /** Epoch seconds the stretch began. */
  start: number;
  /** Epoch seconds it ended; null while it is still open. */
  end: number | null;
  /** How long the stretch lasted inside the span the totals cover, up to now while it is open. */
  seconds: number;
}

/**
 * `GET /api/station-uptime`: whether the station in use can record right now, and today's timeline of it.
 * The backend keeps the timeline by itself; the totals and blockers cover the time between the first and the
 * last take of the day, so they are zero and empty before the first take.
 */
export interface StationUptime {
  /** The station these figures are for. */
  station: string;
  /** The local day they cover, as an ISO date. */
  date: string;
  /** What the station is doing now. */
  state: UptimeState;
  /** Why the station cannot record; set only while it is down. */
  reason: string | null;
  /** Epoch seconds the current state began; without it no elapsed time is shown. */
  since: number | null;
  /** Seconds the station could record or was recording, between the day's first and last take. */
  active_seconds: number;
  /** Seconds it could not, over the same span. */
  down_seconds: number;
  /** Each stretch it could not record in, oldest first. */
  blockers: UptimeBlocker[];
  /** The operator's notes for the day; empty in a reply to a read that carried no control token. */
  notes: string;
  /** Epoch seconds the figures were computed at. */
  as_of: number;
}

const UPTIME_STATES: readonly unknown[] = ["ready", "recording", "down"];

/** Checks the fields the status strip and the end-of-day dialog render from. */
export function parseUptime(value: unknown): StationUptime {
  const record = (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
  const numeric = typeof record.active_seconds === "number" && typeof record.down_seconds === "number" && typeof record.as_of === "number";
  if (!numeric || !UPTIME_STATES.includes(record.state) || !Array.isArray(record.blockers) || typeof record.notes !== "string") {
    throw new SettingsParseError("station uptime is malformed");
  }
  return value as StationUptime;
}

/** Load today's uptime for the station in use. No credential is sent, so the reply's notes are empty: the
 * end-of-day dialog reads them from the day report instead. */
export function fetchStationUptime(signal?: AbortSignal): Promise<StationUptime> {
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch("/api/station-uptime", { signal: bounded });
    if (!response.ok) throw await failureOf(response);
    return parseUptime(await response.json());
  });
}

/** Save the day's notes for `station`, the one they were written for; the backend refuses them with 409 when
 * another station is in use by now. Notes are all that can be set: the state is the backend's own. */
export function saveStationNotes(controlToken: string, station: string, notes: string): Promise<StationUptime> {
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (signal) => {
    const response = await fetch("/api/station-uptime", { method: "POST", signal, headers: changeHeaders(controlToken, true), body: JSON.stringify({ station, notes }) });
    if (!response.ok) throw await failureOf(response);
    return parseUptime(await response.json());
  });
}
