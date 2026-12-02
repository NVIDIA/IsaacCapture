// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The calibration tools' calls (`/api/calibration/...`): the overview, the calibration recording, the camera
 * solve and its install, and the rectification listing, preview and saved plans.
 *
 * Every call carries the run's control token, reads included: they return camera pictures and who calibrated
 * what. A read is given a read's bound and a change a change's, since starting or ending a take and installing
 * a calibration wait for the recorder or the disk. A rectification preview changes nothing but is given a
 * change's bound: it plans a correction and may decode a frame of a recorded take first.
 */
import type {
  BoardSpec,
  CalibrationFile,
  CalibrationOverview,
  CalibrationPart,
  CalibrationRecording,
  CalibrationRecordingRequest,
  CameraJob,
  CameraSolveRequest,
  InstallBatchOutcome,
  LiveCheckStatus,
  RectificationCamera,
  RectificationListing,
  RectificationPlanChange,
  RectificationPreview,
  RectificationPreviewRequest,
} from "./calibrationTypes";
import { CHANGE_TIMEOUT_MS, READ_TIMEOUT_MS, withTimeout } from "./requestTimeout";
import { sentence } from "./sentence";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

const ROOT = "/api/calibration";

const RECORDING_PHASES: readonly unknown[] = ["recording", "stopping", "saved", "failed"];
const RECORDING_TOOLS: readonly unknown[] = ["camera", "glove"];
const JOB_STATES: readonly unknown[] = ["idle", "running", "done", "failed"];

/** A refusal to save the rectification plans, with the camera role it is about when the backend names one. */
export class RectificationRefusal extends SettingsHttpError {
  /** The role whose plan was refused; null when the refusal is about no one camera, or the backend did not say. */
  readonly role: string | null;

  /** Keep the public reason, the status it came with, and the role it names. */
  constructor(message: string, status: number, role: string | null) {
    super(message, status);
    this.role = role;
  }
}

/**
 * A refused install of a camera calibration. An install of two parts can write the first and fail on the second:
 * the refusal then names what did go in, and what that meant for the recording batch.
 */
export class InstallRefusal extends SettingsHttpError {
  /** The files installed from the solve so far, by base name, when the refusal says; null when it does not. */
  readonly installed: string[] | null;
  /** What became of the recording batch for the part that went in; null when the refusal does not say. */
  readonly recordingBatch: InstallBatchOutcome | null;

  /** Keep the public reason, the status it came with, and what the refusal says was installed all the same. */
  constructor(message: string, status: number, installed: string[] | null, recordingBatch: InstallBatchOutcome | null) {
    super(message, status);
    this.installed = installed;
    this.recordingBatch = recordingBatch;
  }
}

/** A value as an object to read fields from; anything else reads as an object with none. */
function fieldsOf(value: unknown): Record<string, unknown> {
  return (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
}

/** Whether a value is a list of strings, which is all the page renders as text without looking. */
function isTextList(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((entry) => typeof entry === "string");
}

/** What a refusal's body says: the backend's public reason, or the HTTP status when it gave none, and the rest of
 * the body for a caller that reads more of it. A body that is not JSON has nothing more. */
async function refusalOf(response: Response): Promise<{ detail: string; body: Record<string, unknown> }> {
  let body: Record<string, unknown> = {};
  try {
    body = fieldsOf(await response.json());
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  return { detail: typeof body.detail === "string" ? body.detail : `HTTP ${response.status}`, body };
}

/** The backend's public reason for a refusal, or the HTTP status when it gave none; the status is kept either way. */
async function failureOf(response: Response): Promise<SettingsHttpError> {
  return new SettingsHttpError((await refusalOf(response)).detail, response.status);
}

/** Whether a value is a list of objects, each of which passes `sound`. */
function listOf(value: unknown, sound: (entry: Record<string, unknown>) => boolean): boolean {
  return Array.isArray(value) && value.every((entry) => typeof entry === "object" && entry !== null && sound(entry as Record<string, unknown>));
}

/** Checks what the recorder reads without guarding: the tool, the phase, the clock, and the guide's verdict and hints. */
export function parseRecording(value: unknown): CalibrationRecording {
  const record = fieldsOf(value);
  const guide = fieldsOf(record.guide);
  const stands = RECORDING_TOOLS.includes(record.tool) && RECORDING_PHASES.includes(record.phase) && typeof record.elapsed_s === "number";
  if (!stands || typeof guide.available !== "boolean" || typeof guide.ready !== "boolean" || !isTextList(guide.hints)) {
    throw new SettingsParseError("calibration recording is malformed");
  }
  return value as CalibrationRecording;
}

/** Checks the solve's state, and of a finished one the grade the result page is built around. */
export function parseJob(value: unknown): CameraJob {
  const record = fieldsOf(value);
  if (!JOB_STATES.includes(record.state)) throw new SettingsParseError("calibration job is malformed");
  // Only a finished solve carries a result; its figures are drawn one by one, each only when present.
  if (record.state === "done") {
    const result = fieldsOf(record.result);
    const grade = fieldsOf(result.grade);
    if (!isTextList(grade.feedback) || typeof result.install !== "object" || result.install === null || typeof result.picks !== "object" || result.picks === null) {
      throw new SettingsParseError("calibration result is malformed");
    }
  }
  return value as CameraJob;
}

/** Checks the parts the headset tool reads without guarding: the files, the cameras, the board it prefills from, and what is in progress. */
function parseOverview(value: unknown): CalibrationOverview {
  const record = fieldsOf(value);
  const board = fieldsOf(record.board);
  const squares = board.charuco_squares;
  const boardSound =
    Array.isArray(squares) && squares.length === 2 && squares.every((count) => typeof count === "number") && typeof board.square_length_m === "number" && typeof board.marker_length_m === "number" && typeof board.aruco_dict === "string";
  if (!listOf(record.files, (file) => typeof file.name === "string") || !listOf(record.cameras, (camera) => typeof camera.role === "string") || !boardSound) {
    throw new SettingsParseError("calibration overview is malformed");
  }
  parseJob(record.camera_job);
  if (record.recording !== null && record.recording !== undefined) parseRecording(record.recording);
  return { ...(value as CalibrationOverview), recording: (record.recording ?? null) as CalibrationRecording | null };
}

/** Whether a value is a width and a height. */
function isSize(value: unknown): boolean {
  return Array.isArray(value) && value.length === 2 && value.every((side) => typeof side === "number");
}

/** Whether a saved plan carries what the controls are filled from. Whether it is switched on must be said outright:
 * a plan taken for off is saved as none, and one taken for on is sent back as on. */
function planSound(plan: Record<string, unknown>): boolean {
  return typeof plan.enabled === "boolean" && isSize(plan.output_size_wh) && typeof plan.balance === "number" && typeof plan.fov_scale === "number";
}

/** One role's row with every part the page tells apart by `null` stated: a part the backend left out reads as
 * one it has none of, and a warning or a wait it did not state as none. */
function rectificationCamera(camera: Record<string, unknown>): RectificationCamera {
  /** A part that is an object, or null. */
  const part = (value: unknown) => (typeof value === "object" && value !== null ? value : null);
  return {
    ...camera,
    camera: typeof camera.camera === "string" ? camera.camera : null,
    intrinsics_file: typeof camera.intrinsics_file === "string" ? camera.intrinsics_file : "",
    installed: camera.installed === true,
    model: camera.model ?? null,
    plan: part(camera.plan),
    applied: part(camera.applied),
    stream: part(camera.stream),
    preview_source: camera.preview_source ?? null,
    restart_needed: camera.restart_needed === true,
    warnings: isTextList(camera.warnings) ? camera.warnings : [],
    plan_problem: typeof camera.plan_problem === "string" ? camera.plan_problem : null,
  } as RectificationCamera;
}

/** Checks each role's name and reasons, and a saved plan's fields. */
function parseRectification(value: unknown): RectificationListing {
  /** Whether one role's row carries what the page reads without guarding. */
  const sound = (camera: Record<string, unknown>) => {
    const plan = camera.plan ?? null;
    return typeof camera.role === "string" && isTextList(camera.problems) && (plan === null || planSound(fieldsOf(plan)));
  };
  const record = fieldsOf(value);
  if (!listOf(record.cameras, sound)) throw new SettingsParseError("rectification listing is malformed");
  return {
    cameras: (record.cameras as Array<Record<string, unknown>>).map(rectificationCamera),
    restart_needed: record.restart_needed === true,
    notes: isTextList(record.notes) ? record.notes : [],
    // Only a backend that says the file cannot be understood has Save let through with nothing changed.
    plan_file_usable: record.plan_file_usable !== false,
    streams_reported: record.streams_reported === true,
  };
}

/** Checks that both pictures came, with the figures and the warnings the page lists. */
function parsePreview(value: unknown): RectificationPreview {
  const record = fieldsOf(value);
  const tiles = fieldsOf(record.tiles);
  if (typeof tiles.received !== "string" || typeof tiles.corrected !== "string" || typeof record.figures !== "object" || record.figures === null || !isTextList(record.warnings)) {
    throw new SettingsParseError("rectification preview is malformed");
  }
  return value as RectificationPreview;
}

/** Takes the calibration files from the overview and leaves the rest unread: whatever else it holds, a tool that
 * only names the files must not fail on. */
function parseFiles(value: unknown): CalibrationFile[] {
  const files = fieldsOf(value).files;
  if (!listOf(files, (file) => typeof file.name === "string")) throw new SettingsParseError("calibration overview is malformed");
  return files as CalibrationFile[];
}

/** Read one route with the credential, under a read's bound, and hand the response to `take`. */
function read<T>(path: string, controlToken: string, signal: AbortSignal | undefined, take: (response: Response) => Promise<T>): Promise<T> {
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch(`${ROOT}${path}`, { signal: bounded, headers: { "X-Control-Token": controlToken } });
    if (!response.ok) throw await failureOf(response);
    return take(response);
  });
}

/** How a request with a body differs from a plain post: its method, the caller's signal, and what a refusal is made into. */
interface SendOptions {
  /** The method; a post unless the route replaces what it names. */
  method?: "POST" | "PUT";
  /** The caller's signal, for a request that changes nothing and can be abandoned. */
  signal?: AbortSignal;
  /** Makes the error a refusal is thrown as; the backend's reason with its status unless the caller reads more of it. */
  refusal?: (response: Response) => Promise<Error>;
}

/** Send one body with the credential, under a change's bound, and parse the reply. */
function change<T>(path: string, controlToken: string, body: unknown, parse: (value: unknown) => T, { method = "POST", signal, refusal = failureOf }: SendOptions = {}): Promise<T> {
  return withTimeout(signal, CHANGE_TIMEOUT_MS, async (bounded) => {
    const response = await fetch(`${ROOT}${path}`, {
      method,
      signal: bounded,
      headers: { "content-type": "application/json", "X-Control-Token": controlToken },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw await refusal(response);
    return parse(await response.json());
  });
}

/** Read what is installed, which camera fills each role, the board last used, and anything in progress. */
export function fetchCalibrationOverview(controlToken: string, signal?: AbortSignal): Promise<CalibrationOverview> {
  return read("", controlToken, signal, async (response) => parseOverview(await response.json()));
}

/** Start a calibration take; rejects with the backend's reason when a take cannot start now. */
export function startCalibrationRecording(controlToken: string, request: CalibrationRecordingRequest): Promise<CalibrationRecording> {
  return change("/recording", controlToken, request, parseRecording);
}

/** Read where the calibration recording stands and its newest guidance; rejects with a 404 `SettingsHttpError`
 * when none has been started since the backend started. `have` names the live picture the page already holds
 * (`preview.seq`): the reply then carries that picture's JPEG only once there is a newer one. */
export function fetchCalibrationRecording(controlToken: string, signal?: AbortSignal, have?: string): Promise<CalibrationRecording> {
  const path = have === undefined ? "/recording" : `/recording?have=${encodeURIComponent(have)}`;
  return read(path, controlToken, signal, async (response) => parseRecording(await response.json()));
}

/** Stop the calibration take and keep it. */
export function stopCalibrationRecording(controlToken: string): Promise<CalibrationRecording> {
  return change("/recording/stop", controlToken, {}, parseRecording);
}

/** Discard the calibration take. */
export function cancelCalibrationRecording(controlToken: string): Promise<CalibrationRecording> {
  return change("/recording/cancel", controlToken, {}, parseRecording);
}

/** Checks what the check's display reads without guarding: where it stands and what it says of itself. */
export function parseLiveCheck(value: unknown): LiveCheckStatus {
  const record = fieldsOf(value);
  const check = record.check;
  const sound = (record.phase === "checking" || record.phase === "stopped") && typeof record.note === "string";
  if (!sound || (check !== null && check !== undefined && !isTextList(fieldsOf(check).hints))) throw new SettingsParseError("calibration check is malformed");
  return value as LiveCheckStatus;
}

/** Start a live check of the installed head-camera calibration against the board described. Nothing is recorded. */
export function startCalibrationCheck(controlToken: string, request: { board: BoardSpec }): Promise<LiveCheckStatus> {
  return change("/check", controlToken, request, parseLiveCheck);
}

/** Read where the live check stands, after a look at the newest live picture; rejects with a 404
 * `SettingsHttpError` when no check runs. */
export function fetchCalibrationCheck(controlToken: string, signal?: AbortSignal): Promise<LiveCheckStatus> {
  return read("/check", controlToken, signal, async (response) => parseLiveCheck(await response.json()));
}

/** End the live check. It wrote nothing, so there is nothing to keep. */
export function stopCalibrationCheck(controlToken: string): Promise<LiveCheckStatus> {
  return change("/check/stop", controlToken, {}, parseLiveCheck);
}

/** Start solving a take in the background; the reply is the job to poll. */
export function startCameraSolve(controlToken: string, request: CameraSolveRequest): Promise<CameraJob> {
  return change("/camera/solve", controlToken, request, parseJob);
}

/** Read where the camera solve stands, and its result once it is done. */
export function fetchCameraJob(controlToken: string, signal?: AbortSignal): Promise<CameraJob> {
  return read("/camera/job", controlToken, signal, async (response) => parseJob(await response.json()));
}

/**
 * Fetch one frame the solve picked, with its detected corners drawn. An `<img>` cannot send the credential, so
 * the picture comes as a `Blob`: the caller makes an object URL of it and revokes that when done. `solve` is the
 * id of the solve the frame is meant to be of: a backend that names its solves refuses the read as a conflict
 * once it holds another.
 */
export function fetchPickedFrame(controlToken: string, index: number, signal?: AbortSignal, solve?: string): Promise<Blob> {
  const naming = solve === undefined ? "" : `?solve=${encodeURIComponent(solve)}`;
  return read(`/camera/job/picks/${index}${naming}`, controlToken, signal, (response) => response.blob());
}

/** Install parts of the finished solve on the station; the reply names the files installed. `solve` is the id of
 * the solve the operator reviewed, as for a picked frame; a field left undefined is not sent. Rejects with an
 * `InstallRefusal`, which names what a refused install wrote before it failed. */
export function installCameraCalibration(controlToken: string, operator: string, what: CalibrationPart[], solve?: string): Promise<CameraJob> {
  /** The refusal with what its body says was installed and what became of the recording batch. */
  const refusal = async (response: Response) => {
    const { detail, body } = await refusalOf(response);
    const batch = body.recording_batch;
    return new InstallRefusal(detail, response.status, isTextList(body.installed) ? body.installed : null, typeof batch === "object" && batch !== null ? (batch as InstallBatchOutcome) : null);
  };
  return change("/camera/install", controlToken, { operator, what, solve }, parseJob, { refusal });
}

/** Read the calibration files the station keeps, installed or not, with when each was made and how good it is. */
export function fetchCalibrationFiles(controlToken: string, signal?: AbortSignal): Promise<CalibrationFile[]> {
  return read("", controlToken, signal, async (response) => parseFiles(await response.json()));
}

/** Read, for each camera role, the calibration a correction rests on, what is saved for it and what this run applies. */
export function fetchRectification(controlToken: string, signal?: AbortSignal): Promise<RectificationListing> {
  return read("/rectification", controlToken, signal, async (response) => parseRectification(await response.json()));
}

/** For each camera the reply names, whether the run corrects it; a camera whose entry does not say is left out. */
function parseRunStreams(value: unknown): Record<string, boolean> {
  const said: Record<string, boolean> = {};
  for (const [camera, stream] of Object.entries(fieldsOf(fieldsOf(value).streams))) {
    const corrected = fieldsOf(stream).corrected;
    // Only a real true or false is taken: text such as "false" would pass for corrected.
    if (typeof corrected === "boolean") said[camera] = corrected;
  }
  return said;
}

/** Read, by camera name, whether this run's camera bridge corrects each camera it carries: true for a corrected
 * picture, false for one published as received. A camera the run says nothing of is absent. It is the
 * rectification listing's own word on the run, so the live tiles and the Rectification tool cannot disagree. */
export function fetchRunStreams(controlToken: string, signal?: AbortSignal): Promise<Record<string, boolean>> {
  return read("/rectification", controlToken, signal, async (response) => parseRunStreams(await response.json()));
}

/** Plan a correction of one role's picture with the geometry given and render a picture before and after; rejects
 * with the planner's own sentence and a 409 when it refuses the plan. Nothing is saved. */
export function previewRectification(controlToken: string, request: RectificationPreviewRequest, signal?: AbortSignal): Promise<RectificationPreview> {
  return change("/rectification/preview", controlToken, request, parsePreview, { signal });
}

/** Save every role's plan in one request and answer with the listing as it then stands; rejects with a
 * `RectificationRefusal` that names the role a refusal is about. Nothing is applied until the capture stack is
 * started again. */
export function saveRectificationPlans(controlToken: string, plans: RectificationPlanChange): Promise<RectificationListing> {
  /** The refusal with the role its body names. */
  const refusal = async (response: Response) => {
    const { detail, body } = await refusalOf(response);
    return new RectificationRefusal(detail, response.status, typeof body.role === "string" ? body.role : null);
  };
  return change("/rectification/plan", controlToken, plans, parseRectification, { method: "PUT", refusal });
}

/** When a calibration was made, as the date and time the station wrote; anything else is shown as it came. */
export function whenCalibrated(stamp: string): string {
  return /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(stamp) ? `${stamp.slice(0, 10)} ${stamp.slice(11, 16)}` : stamp;
}

/** A base64 JPEG from a calibration reply as something an `<img>` can show. */
export function jpegDataUrl(base64: string): string {
  return `data:image/jpeg;base64,${base64}`;
}

/**
 * A backend reason as a sentence of its own. Its reasons start in lower case, to be read mid-sentence too, and
 * are given a capital here. One that leads with a file's name is shown as sent: a capital would change the name.
 */
export function reasonSentence(reason: string): string {
  return /^[\w-]+\.[a-z][a-z0-9]*\b/i.test(reason) ? reason : sentence(reason);
}

/** What a tool that only needs the control token still needs entered in the recording panel, as a sentence; null
 * once it has it. A tool whose calls carry no operator name does not ask for one. */
export function missingControlToken(controlToken: string | null): string | null {
  return controlToken === null ? "Enter the control token in the recording panel to use this tool." : null;
}

/**
 * What a calibration tool still needs entered in the recording panel before it can do anything, as a sentence;
 * null once it has both. Every call needs the control token, and a calibration take and an installed file carry
 * the operator's name.
 */
export function missingCredentials(controlToken: string | null, operatorName: string | null): string | null {
  const needsOperator = operatorName === null || operatorName.trim() === "";
  if (controlToken === null && needsOperator) return "Enter the operator name and the control token in the recording panel to use this tool.";
  if (needsOperator) return "Enter the operator name in the recording panel to use this tool: calibration takes and installed files carry it.";
  return missingControlToken(controlToken);
}
