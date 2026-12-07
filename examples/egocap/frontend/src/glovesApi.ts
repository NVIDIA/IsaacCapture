// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The gloves' calls (`/api/gloves...`): an operator's calibration files, whose files capture runs with, and the
 * glove maker's guided calibration. An operator's two files can also be given to the station, and taken out of it:
 * downloaded by the browser, or copied into a folder of the computer the backend runs on.
 *
 * The backend decides everything and words every reason; the page shows what it is given. Every call carries the
 * run's control token, reads included: the answers name operators and their files. Every call also names the
 * operator the page is about, and every reply is the whole state as it stands for that operator; a refusal
 * carries that state beside its sentence, so the page never puts two answers together.
 *
 * Naming an operator does not make that operator the one capture runs for. Capture runs with the files of the
 * operator whose take was last asked for, and takes up another operator's when that operator's take is asked for.
 *
 * A page that shows a calibration reads the state with the calibration's id (`watch`). That read is also what
 * keeps the calibration going: the backend cancels one no page asks after, so a page that was closed cannot
 * leave the station without its cameras and tracking.
 */
import { CHANGE_TIMEOUT_MS, READ_TIMEOUT_MS, withTimeout } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

const ROOT = "/api/gloves";

/** How long a copy into a folder is waited for: longer than the backend gives a folder that is slow to take the
 * files, so that its own sentence for that is the one heard. */
const COPY_TIMEOUT_MS = 45_000;

/** A hand, as the backend names it. */
export type GloveSide = "left" | "right";

/** The hands in the order they are calibrated and listed. */
export const GLOVE_SIDES: readonly GloveSide[] = ["left", "right"];

/** An operator's two calibration files, by name. */
export interface GloveFiles {
  /** The left glove's file. */
  left: string;
  /** The right glove's file. */
  right: string;
}

/** One step of the calibration. Its instruction is the glove maker's software's, word for word; so is its name,
 * except for a step the station names in its own words. None of its words are the page's. */
export interface GloveStep {
  /** What names this step when the operator confirms it; the capture server refuses one that is no longer waiting. */
  token: string;
  /** The glove the step is for. */
  side: GloveSide;
  /** The step's place among that glove's steps, from zero. */
  index: number;
  /** How many steps that glove has. */
  count: number;
  /** The step's name as the page shows it: the station's own for a step it renames, else the software's; may be empty. */
  title: string;
  /** The software's own name for the step, where the backend sends it: another than `title` only for a step the
   * station renames. */
  software_title?: string;
  /** The software's instruction for the step. */
  instruction: string;
  /** `hold`: take the pose, then confirm. `motion`: confirming starts a timed reading while the operator moves. */
  mode: "hold" | "motion";
  /** How long a timed step reads the glove, in seconds; zero for a pose. */
  duration_seconds: number;
  /** A movement the software gives an estimate for and no end signal; then `mode` is `hold`. */
  continuous: boolean;
  /** The software's estimate of how long a continuous movement lasts, in seconds: guidance only. */
  estimated_seconds: number;
}

/** Whether the station names this step in its own words, so that `title` is not the glove software's. */
export function namedByStation(step: GloveStep): boolean {
  return typeof step.software_title === "string" && step.software_title !== step.title;
}

/** Where a calibration stands. The first six are under way; the last three are how one ended. */
export type GlovePhase = "starting" | "connecting" | "awaiting_step" | "capturing_step" | "saving" | "stopping" | "saved" | "cancelled" | "failed";

/** One guided calibration, as the backend reports it. */
export interface GloveCalibration {
  /** What tells this calibration from one started after it. */
  id: string;
  /** The operator it is for, as takes carry the name. */
  operator: string;
  /** The files it is saved as when it completes. */
  files: GloveFiles;
  /** Where it stands; a phase this page has no name for is shown as still working. */
  phase: GlovePhase | string;
  /** Whether it has not ended yet. */
  active: boolean;
  /** The hands whose gloves were found so far. */
  gloves: GloveSide[];
  /** The step waiting for the operator, or being read; null between steps and once it ended. */
  step: GloveStep | null;
  /** How long a timed step has been read so far, in seconds; null otherwise. */
  elapsed_seconds: number | null;
  /** Every step offered so far, in order. */
  offered: GloveStep[];
  /** How it ended, as the backend's sentence; null while it runs. */
  message: string | null;
  /** Whether a capture session runs again after it: true only once one does, not as soon as one is asked for. */
  capture_back: boolean;
}

/** `GET /api/gloves`, and the reply to every change: the gloves as they stand for the operator the page names. */
export interface GloveState {
  /** Whether this station's capture runs the glove plugin. */
  uses_gloves: boolean;
  /** Whether a missing glove calibration holds recording at this station. */
  required: boolean;
  /** The operator this view is about, as takes carry the name: the one the page named. Null only when the page
   * named none the backend can use and no operator is in use. */
  operator: string | null;
  /** The operator capture runs for: the one whose take was last asked for. Null until a take is asked for. */
  in_use: string | null;
  /** Whether the operator this view is about is the one capture runs for. */
  current: boolean;
  /** The two files that operator's calibration is kept as; null for a name too long to name files. */
  expected: GloveFiles | null;
  /** Whether that pair was there to load when it was last looked for; null when that is not known. */
  found: boolean | null;
  /** The files capture runs with, whoever's they are; null when it runs without any. */
  loaded: GloveFiles | null;
  /** Why that operator has no calibration that stands, as the backend's sentence; null when one does, and for an
   * operator capture does not run for whose files were not looked for yet. */
  problem: string | null;
  /** The backend's sentence for files that stay loaded although the capture server could not say which files it
   * has now; null otherwise. */
  note: string | null;
  /** What each glove said of the file it was given: a sentence for a hand whose glove refused it. Only the
   * operator capture runs for has any. */
  hands: Record<GloveSide, string | null>;
  /** A change of files that waits for a take to end, as a sentence; null when none waits. */
  waiting: string | null;
  /** What the backend is doing about capture that keeps it from running, as a sentence, with the reason while a
   * start is being asked for again; null otherwise. */
  capture: string | null;
  /** Whether a capture session is running now. */
  capture_running: boolean;
  /** Whether the backend can save a calibration's files; false where it was not told where they are kept. */
  can_save: boolean;
  /** The guided calibration started last, running or ended; null before the first. */
  calibration: GloveCalibration | null;
}

/** A refused change, with the state as it stood when it was refused, when the reply carries it. */
export class GloveRefusal extends SettingsHttpError {
  /** The state beside the refusal; null when the reply had none. */
  readonly gloves: GloveState | null;
  /** The hands whose files a copy found in its folder already, which is why it wrote nothing; none for any other refusal. */
  readonly exists: readonly GloveSide[];

  /** Keep the backend's sentence, the status it came with, the state beside it, and the files a copy found. */
  constructor(message: string, status: number, gloves: GloveState | null, exists: readonly GloveSide[] = []) {
    super(message, status);
    this.gloves = gloves;
    this.exists = exists;
  }
}

/** A value as an object to read fields from; anything else reads as an object with none. */
function fieldsOf(value: unknown): Record<string, unknown> {
  return (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
}

/** Whether a value is text (a name or a sentence) or the null that stands for none. A field that is absent is neither. */
function isTextOrNull(value: unknown): boolean {
  return value === null || typeof value === "string";
}

/** Whether a value names a pair of files, or is the null that stands for none. */
function isFilesOrNull(value: unknown): boolean {
  const files = fieldsOf(value);
  return value === null || (typeof files.left === "string" && typeof files.right === "string");
}

/** Whether a value is a step the dialog can show without guarding: its token, its hand, its place and its words. */
function isStep(value: unknown): boolean {
  const step = fieldsOf(value);
  const placed = typeof step.index === "number" && typeof step.count === "number";
  return typeof step.token === "string" && GLOVE_SIDES.includes(step.side as GloveSide) && placed && typeof step.title === "string" && typeof step.instruction === "string";
}

/** Checks what the dialog reads of a calibration without guarding. */
function isCalibration(value: unknown): boolean {
  const run = fieldsOf(value);
  const named = typeof run.id === "string" && typeof run.operator === "string" && typeof run.phase === "string" && typeof run.active === "boolean";
  const ended = Array.isArray(run.gloves) && isTextOrNull(run.message) && typeof run.capture_back === "boolean";
  return named && ended && Array.isArray(run.offered) && run.offered.every(isStep) && (run.step === null || isStep(run.step));
}

/**
 * Checks every field of the state before the page shows it. A reply that lacks one is refused whole: each says
 * whose files are meant or how capture stands, and a page that filled one in for itself would tell the operator
 * something the backend did not say.
 */
export function parseGloves(value: unknown): GloveState {
  const record = fieldsOf(value);
  const hands = fieldsOf(record.hands);
  const flags = [record.uses_gloves, record.required, record.current, record.capture_running, record.can_save].every((flag) => typeof flag === "boolean");
  const texts = [record.operator, record.in_use, record.problem, record.note, record.waiting, record.capture, hands.left, hands.right].every(isTextOrNull);
  const files = isFilesOrNull(record.expected) && isFilesOrNull(record.loaded) && (record.found === null || typeof record.found === "boolean");
  if (!flags || !texts || !files) throw new SettingsParseError("glove status is malformed");
  if (record.calibration !== null && !isCalibration(record.calibration)) throw new SettingsParseError("glove calibration is malformed");
  return value as GloveState;
}

/** What a refusal's reply says: the backend's sentence, or the HTTP status when it gave none, and the state beside it. */
async function refusalOf(response: Response): Promise<GloveRefusal> {
  let body: Record<string, unknown> = {};
  try {
    body = fieldsOf(await response.json());
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  let gloves: GloveState | null = null;
  try {
    gloves = body.gloves === undefined ? null : parseGloves(body.gloves);
  } catch {
    // A state that cannot be read is not shown; the sentence still is.
  }
  // Only the two hands are taken from it: the page asks about replacing by these names.
  const exists = GLOVE_SIDES.filter((side) => Array.isArray(body.exists) && body.exists.includes(side));
  return new GloveRefusal(typeof body.detail === "string" ? body.detail : `HTTP ${response.status}`, response.status, gloves, exists);
}

/** Read the gloves' state as it stands for `operator`, the page's. `watch` names the calibration this page is
 * showing, which keeps that calibration going. */
export function fetchGloves(controlToken: string, operator: string, signal?: AbortSignal, watch?: string | null): Promise<GloveState> {
  const query = `?operator=${encodeURIComponent(operator)}${watch ? `&watch=${encodeURIComponent(watch)}` : ""}`;
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch(`${ROOT}${query}`, { signal: bounded, headers: { "X-Control-Token": controlToken } });
    if (!response.ok) throw await refusalOf(response);
    return parseGloves(await response.json());
  });
}

/** Send one change and return the state it left. `keepalive` lets the request outlive a page that is closing. */
function change(path: string, controlToken: string, body: Record<string, unknown>, keepalive = false): Promise<GloveState> {
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (bounded) => {
    const response = await fetch(`${ROOT}${path}`, {
      method: "POST",
      signal: bounded,
      keepalive,
      headers: { "Content-Type": "application/json", "X-Control-Token": controlToken },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw await refusalOf(response);
    return parseGloves(await response.json());
  });
}

/** Have an operator's two files looked for afresh, for the page to show what was found. It does not make that
 * operator the one capture runs for: only a take that is asked for does. */
export function lookUpGloveFiles(controlToken: string, operator: string): Promise<GloveState> {
  return change("/operator", controlToken, { operator });
}

/** The most one calibration file may hold for the backend to take it; its own limit, said again here so that a
 * file chosen by mistake is refused before it is read into the page. */
export const GLOVE_FILE_MAX_BYTES = 1024 * 1024;

/** A file's bytes as base64 text, which is how a JSON body carries them. */
async function base64Of(file: File): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  // In pieces: one call with every byte as an argument overflows the call stack for a large file.
  for (let at = 0; at < bytes.length; at += 0x8000) binary += String.fromCharCode(...bytes.subarray(at, at + 0x8000));
  return btoa(binary);
}

/** Send two calibration files made with the glove maker's own software, to be stored as an operator's two files in
 * place of a guided calibration. Which hand a file is for is the caller's word, never read from its name; the
 * backend stores them as they are and uses a file's name for nothing but its extension. */
export async function sendGloveFiles(controlToken: string, operator: string, left: File, right: File): Promise<GloveState> {
  const [leftContent, rightContent] = await Promise.all([base64Of(left), base64Of(right)]);
  return change("/files", controlToken, { operator, left: { name: left.name, content: leftContent }, right: { name: right.name, content: rightContent } });
}

/** Start the guided calibration for an operator; the cameras and tracking pause until it has ended. */
export function startGloveCalibration(controlToken: string, operator: string): Promise<GloveState> {
  return change("/calibration", controlToken, { operator });
}

/** Start the step the operator confirmed, by its token; refused when that step is no longer the one waiting.
 * `operator` is the page's, whose view the reply is. */
export function confirmGloveStep(controlToken: string, operator: string, calibration: string, token: string): Promise<GloveState> {
  return change("/calibration/confirm", controlToken, { operator, calibration, token });
}

/** Cancel a calibration; nothing is saved. `operator` is the page's, whose view the reply is. With `leaving` the
 * request is sent so that it survives the page closing. */
export function cancelGloveCalibration(controlToken: string, operator: string, calibration: string, leaving = false): Promise<GloveState> {
  return change("/calibration/cancel", controlToken, { operator, calibration }, leaving);
}

/** One of an operator's calibration files as the station hands it out: the name to save it under, which the
 * backend makes from the operator's name and the hand, and its bytes as they are stored. */
export interface GloveFileOut {
  /** The hand the file is for. */
  side: GloveSide;
  /** The name to save it under. */
  name: string;
  /** The file's bytes. */
  bytes: Uint8Array<ArrayBuffer>;
}

/** Read one hand's file of an operator's. The request names the operator and the hand and nothing else. */
function fetchGloveFile(controlToken: string, operator: string, side: GloveSide): Promise<GloveFileOut> {
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (bounded) => {
    const response = await fetch(`${ROOT}/files/${side}?operator=${encodeURIComponent(operator)}`, { signal: bounded, headers: { "X-Control-Token": controlToken } });
    if (!response.ok) throw await refusalOf(response);
    const body = fieldsOf(await response.json());
    // The name is saved under in this browser, so only a plain calibration file's name is taken for one.
    if (typeof body.name !== "string" || !/^[A-Za-z0-9._-]+\.mcal$/.test(body.name) || typeof body.content !== "string") throw new SettingsParseError("glove calibration file is malformed");
    let binary: string;
    try {
      binary = atob(body.content);
    } catch {
      throw new SettingsParseError("glove calibration file is malformed");
    }
    return { side, name: body.name, bytes: Uint8Array.from(binary, (char) => char.charCodeAt(0)) };
  });
}

/** Read an operator's two calibration files to download them, the left glove's first: both, or the refusal of
 * the one that could not be read, so that half a pair is never saved. */
export function fetchGloveFiles(controlToken: string, operator: string): Promise<GloveFileOut[]> {
  return Promise.all(GLOVE_SIDES.map((side) => fetchGloveFile(controlToken, operator, side)));
}

/** Have the browser save one file the station handed out, under its name, where this browser keeps its downloads. */
export function saveInBrowser(file: GloveFileOut): void {
  const address = URL.createObjectURL(new Blob([file.bytes], { type: "application/octet-stream" }));
  const link = document.createElement("a");
  link.href = address;
  link.download = file.name;
  // In the document for the click: some browsers start no download from a link that is not.
  document.body.appendChild(link);
  link.click();
  link.remove();
  // After the click has been taken up: revoking at once can cancel the download it started.
  setTimeout(() => URL.revokeObjectURL(address), 0);
}

/** Where copies of an operator's two files were written on the station computer, and what they are called there. */
export interface GloveCopy extends GloveFiles {
  /** The folder, as the station computer names it once every link in the path is followed. */
  folder: string;
}

/**
 * Have the backend write copies of an operator's two files into `folder`, a folder of the computer the backend
 * runs on, both or neither. Files already there are left alone and the refusal names their hands
 * (`GloveRefusal.exists`), unless `replace` is set.
 */
export function copyGloveFiles(controlToken: string, operator: string, folder: string, replace: boolean): Promise<GloveCopy> {
  return withTimeout(undefined, COPY_TIMEOUT_MS, async (bounded) => {
    const response = await fetch(`${ROOT}/files/copy`, {
      method: "POST",
      signal: bounded,
      headers: { "Content-Type": "application/json", "X-Control-Token": controlToken },
      body: JSON.stringify({ operator, folder, replace }),
    });
    if (!response.ok) throw await refusalOf(response);
    const body = fieldsOf(await response.json());
    if (typeof body.folder !== "string" || typeof body.left !== "string" || typeof body.right !== "string") throw new SettingsParseError("glove calibration copy is malformed");
    return { folder: body.folder, left: body.left, right: body.right };
  });
}

const COPY_FOLDER_KEY = "egocap.gloveCopyFolder";

/** The folder last typed for a copy in this browser, or none. Storage can be blocked; that is not an error. */
export function loadCopyFolder(): string {
  try {
    return window.localStorage.getItem(COPY_FOLDER_KEY) ?? "";
  } catch {
    // storage blocked: the folder is typed again
    return "";
  }
}

/** Remember the folder a copy was written to, in this browser, so it need not be typed again. */
export function saveCopyFolder(folder: string): void {
  try {
    window.localStorage.setItem(COPY_FOLDER_KEY, folder);
  } catch {
    // storage blocked: the folder just is not remembered
  }
}
