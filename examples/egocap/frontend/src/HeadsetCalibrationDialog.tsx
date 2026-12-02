// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The camera calibration tool: choose a camera and describe the board, record a calibration take with live
 * guidance, have the backend solve it, and install what it found.
 *
 * The tools list opens it under two names, each set to its cameras (`subject`): Headset calibration is the head
 * camera, its intrinsics and its position on the headset; Wrist camera calibration is a wrist camera's intrinsics,
 * the left or the right chosen here. Each shows only what belongs to it: its cameras, its files, and a take or a
 * solve of its own. The backend keeps one take and one solve for the station, so what the other name left there
 * is not taken up; a take the other is recording is shown, so that it can be ended.
 *
 * The dialog decides nothing about a calibration. The backend solves and grades the take and says which parts
 * its install policy lets through; the dialog shows that and sends the operator's choices. Whatever is in
 * progress lives on the backend, so a dialog opened again finds the take being recorded or the solve that is
 * running or finished and carries on from there. A take that was kept and never solved is found too: Set up
 * offers to solve it, ahead of solving the last solved take again, and every solve is shown with the take it is of.
 * A backend that names the camera take it kept last has that take solved by its path, for the camera and the parts
 * it was recorded for. One that names only the calibration take recorded last leaves an earlier kept camera take
 * unnamed: that take is solved by asking for no take in particular, which the backend answers with the one it kept.
 *
 * The lens model is the operator's choice, preselected from the station's camera type. A camera whose video is
 * being corrected in this run cannot have its lens calibrated from it, so only its position is offered.
 *
 * Closing while a take is being recorded, or while one is being started, would leave it recording with nothing
 * in the tool to end it, so the dialog asks first, whichever way the close was asked for. Only when the backend
 * refuses to end the take does it let the operator leave regardless: the take is the recorder's like any
 * other, and the recording panel can end it too.
 */
import { useCallback, useEffect, useId, useReducer, useRef, useState, type ReactNode } from "react";
import { InstallRefusal, fetchCalibrationOverview, fetchCameraJob, fetchPickedFrame, installCameraCalibration, missingCredentials, reasonSentence, startCameraSolve, whenCalibrated } from "./calibrationApi";
import {
  CalibrationCheck,
  CalibrationRecorder,
  REAL_CALIBRATION_CHECK_BACKEND,
  REAL_CALIBRATION_RECORDER_BACKEND,
  type CalibrationCheckBackend,
  type CalibrationRecorderBackend,
} from "./CalibrationRecorder";
import {
  LENS_MODEL_NAMES,
  SUBJECT_ROLES,
  knownLensModel,
  lensModelName,
  subjectOfRole,
  type BoardSpec,
  type CalibrationCamera,
  type CalibrationDialogProps,
  type CalibrationFile,
  type CalibrationOverview,
  type CalibrationPart,
  type CalibrationRecording,
  type CameraJob,
  type CameraJobResult,
  type CameraRole,
  type CameraSolveMode,
  type CameraSolveRequest,
  type CameraSubject,
  type KeptCameraTake,
  type LensModel,
} from "./calibrationTypes";
import { sentence } from "./sentence";
import { ROLE_LABELS, SettingsHttpError } from "./settingsApi";
import { Card, LoadState, errorMessage, useAction, useEscapeToClose, useModalFocus, type Loaded } from "./settingsParts";

/** The calls the dialog makes; the page uses the real ones and tests pass fakes. */
export interface HeadsetCalibrationBackend {
  /** Reads what is installed, which camera fills each role, the board last used and anything in progress. */
  loadOverview: (controlToken: string, signal: AbortSignal) => Promise<CalibrationOverview>;
  /** The recorder's calls; the dialog itself uses them to end a take it is closed over. */
  recorder: CalibrationRecorderBackend;
  /** The live check's calls; the real routes when a caller's backend names none. */
  check?: CalibrationCheckBackend;
  /** Starts solving a take in the background and answers with the job. */
  solve: (controlToken: string, request: CameraSolveRequest) => Promise<CameraJob>;
  /** Reads where the solve stands, and its result once done. */
  loadJob: (controlToken: string, signal: AbortSignal) => Promise<CameraJob>;
  /** Fetches one frame the solve picked, with its detected corners drawn. `solve`, here and in an install, is the
   * id of the solve on screen when the backend names its solves: one that holds another refuses the call as a conflict. */
  loadPick: (controlToken: string, index: number, signal: AbortSignal, solve?: string) => Promise<Blob>;
  /** Installs parts of the finished solve and answers with the job, naming the files installed. */
  install: (controlToken: string, operator: string, what: CalibrationPart[], solve?: string) => Promise<CameraJob>;
}

/** The backend's own routes; the dialog uses these unless a test passes fakes. */
export const REAL_HEADSET_CALIBRATION_BACKEND: HeadsetCalibrationBackend = {
  loadOverview: fetchCalibrationOverview,
  recorder: REAL_CALIBRATION_RECORDER_BACKEND,
  check: REAL_CALIBRATION_CHECK_BACKEND,
  solve: startCameraSolve,
  loadJob: fetchCameraJob,
  loadPick: fetchPickedFrame,
  install: installCameraCalibration,
};

/** What the page gives the camera calibration tool. */
export interface HeadsetCalibrationDialogProps extends CalibrationDialogProps {
  /** Which cameras this opening is for: the head camera, or a wrist camera. The head camera when absent. */
  subject?: CameraSubject;
  /** The calls the dialog makes; the real routes unless a test passes fakes. */
  backend?: HeadsetCalibrationBackend;
}

/** The head camera's position on the headset, as the station's file for it is named. */
const HEAD_EXTRINSICS_FILE = "head_camera_extrinsics.json";

/** What differs between the two names the tool is opened under. */
interface SubjectWords {
  /** The tool's name, as the tools list and the dialog's title have it. */
  title: string;
  /** What the Camera card says it is for. */
  cameraLead: string;
  /** What Set up says when the station assigns no camera this tool calibrates. */
  noCamera: string;
  /** The kinds of calibration the station's ledger keeps that this tool installs. */
  ledgerKinds: readonly string[];
}

/** Each name's own words. */
export const SUBJECT_WORDS: Record<CameraSubject, SubjectWords> = {
  head: {
    title: "Headset calibration",
    cameraLead: "The head camera, and what to solve for it: its intrinsics, its position on the headset, or both.",
    noCamera: "No camera is assigned to the head camera role on this station. Assign one in Settings, on the Station tab, then open this tool again.",
    ledgerKinds: ["headset"],
  },
  wrist: {
    title: "Wrist camera calibration",
    cameraLead: "Which wrist camera to calibrate. A wrist camera is solved for its intrinsics.",
    noCamera: "No camera is assigned to a wrist camera role on this station. Assign one in Settings, on the Station tab, then open this tool again.",
    ledgerKinds: ["wrist_left_camera", "wrist_right_camera"],
  },
};

/** Whether a take or a solve of this role is this opening's own. One that names no role is the head camera's. */
function ownRole(role: CameraRole | null | undefined, subject: CameraSubject): boolean {
  return subjectOfRole(role) === subject;
}

/** The solve as this opening sees it: the one the backend holds when it is of this tool's cameras, else none. */
function ownJob(job: CameraJob, subject: CameraSubject): CameraJob {
  return job.state === "idle" || ownRole(job.role, subject) ? job : { state: "idle" };
}

/** The calibration files this opening installs, by name: its cameras' intrinsics and, for the head camera, its position. */
function ownFiles(overview: CalibrationOverview, subject: CameraSubject): string[] {
  const lenses = overview.cameras.filter((camera) => ownRole(camera.role, subject)).map((camera) => camera.intrinsics_file);
  return subject === "head" ? [...lenses, HEAD_EXTRINSICS_FILE] : lenses;
}

/** How long after one answer the solve is asked about again: its progress moves frame by frame, not faster. */
export const SOLVE_POLL_MS = 1_000;

/** Where the dialog is. Solve and Result are one place, told apart by whether the job is done. */
type Step = "setup" | "record" | "solve";

/** The steps as the operator sees them, in order. */
const STEPS: ReadonlyArray<[Step | "result", string]> = [
  ["setup", "Set up"],
  ["record", "Record"],
  ["solve", "Solve"],
  ["result", "Result"],
];

/** What can be solved, in the operator's words. */
const MODE_NAMES: Record<CameraSolveMode, string> = {
  both: "Intrinsics and position on the headset",
  intrinsic: "Intrinsics only",
  extrinsic: "Position on the headset only",
};

/** Each part of a solve, as it is titled and as its install button names it. */
const PARTS: ReadonlyArray<{ part: CalibrationPart; title: string; noun: string }> = [
  { part: "intrinsics", title: "Intrinsics", noun: "intrinsics" },
  { part: "extrinsics", title: "Position on the headset", noun: "position" },
];

/** The parts a solve names as installed from it, which is the one word on that: in the job as it is read, in the
 * reply to an install, and in a refusal that wrote one part before it failed. A calibration file's name ends with
 * the part it holds. */
function partsInstalled(job: CameraJob): CalibrationPart[] {
  const files = Array.isArray(job.installed) ? job.installed : [];
  return PARTS.map(({ part }) => part).filter((part) => files.some((name) => typeof name === "string" && name.endsWith(`${part}.json`)));
}

/** The backend's grades in the operator's words; each is also the suffix of its colour class. */
const GRADE_WORDS: Record<string, string> = { excellent: "Excellent", acceptable: "Acceptable", bad: "Needs repeating" };

/** The marker dictionaries boards are commonly printed from; the station's own is added when it is another. */
const DICTIONARIES: readonly string[] = [...[4, 5, 6, 7].flatMap((bits) => [50, 100, 250, 1000].map((count) => `DICT_${bits}X${bits}_${count}`)), "DICT_ARUCO_ORIGINAL"];

/** What the operator chose on Set up. Lengths are held as typed, in millimetres. */
interface SetupForm {
  /** The camera role to calibrate. */
  role: CameraRole;
  /** What to solve, for the head camera; a wrist camera is solved for intrinsics whatever this says. */
  mode: CameraSolveMode;
  /** The lens model the operator chose; null while the choice follows the chosen camera's default. */
  model: LensModel | null;
  /** Squares across the board. */
  squaresX: string;
  /** Squares down the board. */
  squaresY: string;
  /** Side of one square, in millimetres. */
  squareMm: string;
  /** Side of the marker inside a square, in millimetres. */
  markerMm: string;
  /** The marker dictionary. */
  dictionary: string;
}

/** A length in meters as millimetres to type over, without the noise a binary fraction leaves. */
function millimetres(meters: number): string {
  return String(Number((meters * 1000).toFixed(3)));
}

/** The overview's entry for the camera role the form holds; undefined for a role the station does not list. */
function cameraOf(form: SetupForm, overview: CalibrationOverview): CalibrationCamera | undefined {
  return overview.cameras.find((camera) => camera.role === form.role);
}

/** Whether the chosen camera's video is being corrected in this run, so that its lens cannot be calibrated from it. */
function rectifiedOf(form: SetupForm, overview: CalibrationOverview): boolean {
  return cameraOf(form, overview)?.rectified === true;
}

/** Whether the backend does not know if the chosen camera's video is being corrected in this run: it could not
 * read the launcher's report. Not the same as not corrected, and a lens is not calibrated on a guess. */
function rectificationUnknown(form: SetupForm, overview: CalibrationOverview): boolean {
  return cameraOf(form, overview)?.rectified === null;
}

/** What is solved for the chosen camera. Only the head camera has a position on the headset to solve, and of a
 * camera whose video is being corrected only that position can be solved. */
function modeOf(form: SetupForm, overview: CalibrationOverview): CameraSolveMode {
  if (form.role !== "ego") return "intrinsic";
  return rectifiedOf(form, overview) ? "extrinsic" : form.mode;
}

/** The lens model a take is recorded and solved for: the operator's choice, else the chosen camera's default. Null
 * leaves it to the backend: when no lens is solved, and when the backend named no default this page knows. */
function modelOf(form: SetupForm, overview: CalibrationOverview): LensModel | null {
  if (modeOf(form, overview) === "extrinsic") return null;
  return form.model ?? knownLensModel(cameraOf(form, overview)?.default_model);
}

/** The board the form describes, in meters, or why no printed board could be that. The backend checks the same. */
function boardOf(form: SetupForm): { board: BoardSpec } | { problem: string } {
  const squares: [number, number] = [Number(form.squaresX), Number(form.squaresY)];
  const square = Number(form.squareMm);
  const marker = Number(form.markerMm);
  // Fewer than three squares along a side leaves no inner corners to find.
  if (!squares.every((count) => Number.isInteger(count) && count >= 3)) return { problem: "The board needs at least 3 squares across and 3 down, as whole numbers." };
  if (!(square > 0) || !(marker > 0)) return { problem: "The square size and the marker size must be more than 0 mm." };
  // A marker filling its square has no white margin left to be told apart by.
  if (!(marker < square)) return { problem: "The marker must be smaller than the square it sits in." };
  return { board: { charuco_squares: squares, square_length_m: square / 1000, marker_length_m: marker / 1000, aruco_dict: form.dictionary } };
}

/** Whether a calibration file is installed and readable. */
function usable(file: CalibrationFile | undefined): boolean {
  return file !== undefined && file.present && file.readable !== false;
}

/** Whether the head camera's intrinsics are installed, which solving its position alone starts from. */
function headIntrinsicsInstalled(overview: CalibrationOverview): boolean {
  const head = overview.cameras.find((camera) => camera.role === "ego");
  return head !== undefined && usable(overview.files.find((file) => file.name === head.intrinsics_file));
}

/** Why the head camera's installed calibration cannot be checked live, in a sentence; null when it can. The
 * check holds live pictures against both of the head camera's files, so both must be installed and readable. */
function checkUnavailable(overview: CalibrationOverview): string | null {
  const installed = (name: string) => usable(overview.files.find((file) => file.name === name));
  if (overview.cameras.find((camera) => camera.role === "ego")?.camera == null) return "No camera is assigned to the head camera role.";
  return headIntrinsicsInstalled(overview) && installed("head_camera_extrinsics.json") ? null : "Install the head camera's intrinsics and its position on the headset first.";
}

/** Whether the overview shows a take being recorded right now. */
function recordingNow(overview: CalibrationOverview): boolean {
  return overview.recording !== null && (overview.recording.phase === "recording" || overview.recording.phase === "stopping");
}

/** A camera take that was kept, and the camera, the parts and the lens model it was recorded for; what a take
 * the backend named only by solving it was recorded for is absent. */
type KeptTake = KeptCameraTake;

/** Whether the overview says outright which camera take was kept last, or that none was. */
function namesKeptTake(overview: CalibrationOverview): boolean {
  return overview.last_camera_take !== undefined;
}

/** The camera take kept last, as far as the overview tells: the one it names, else the kept camera take its last
 * calibration recording is. Null when it names none, or when that recording is anything else. */
function keptIn(overview: CalibrationOverview): KeptTake | null {
  if (namesKeptTake(overview)) {
    const named = overview.last_camera_take;
    return named !== null && named !== undefined && typeof named.take === "string" ? named : null;
  }
  const { recording } = overview;
  if (recording === null || recording.tool !== "camera" || recording.phase !== "saved" || typeof recording.take !== "string") return null;
  return { take: recording.take, role: recording.role, mode: recording.mode, model: recording.model };
}

/** That take, when it was recorded for one of this opening's cameras: the other name's take is not offered here. */
function ownKeptIn(overview: CalibrationOverview, subject: CameraSubject): KeptTake | null {
  const saved = keptIn(overview);
  return saved !== null && ownRole(saved.role, subject) ? saved : null;
}

/** Whether the overview leaves open which camera take was kept last. One that does not name that take shows one
 * calibration recording, the one started last by either tool; when that is not a kept camera take, one may have
 * been kept before it. */
function hidesKeptTake(overview: CalibrationOverview): boolean {
  return !namesKeptTake(overview) && overview.recording !== null && keptIn(overview) === null;
}

/** Which camera, which lens model and which take a solve, or a kept take, is of, on one line. */
function subjectOf(of: { role?: CameraRole | null; model?: LensModel | null; take?: string | null }): string {
  const model = lensModelName(of.model);
  return [ROLE_LABELS[of.role ?? ""] ?? of.role, model === null ? null : `${model} lens model`, of.take].filter((part) => typeof part === "string").join(" · ");
}

/** What tells one solve from another on this page: the name the backend gives it, else what it is of and
 * everything it found, since a take solved again then differs only in its result. The files installed from it
 * are left out: installing does not make it another solve. */
function solveKey(job: CameraJob): string {
  return typeof job.id === "string" ? JSON.stringify({ id: job.id }) : JSON.stringify([job.role, job.mode, job.model ?? null, job.take, job.result]);
}

/** The choices the dialog opens with: what is in progress if anything is, else the first of its cameras and the board last used. */
function initialForm(overview: CalibrationOverview, subject: CameraSubject): SetupForm {
  const { board, recording } = overview;
  const job = ownJob(overview.camera_job, subject);
  // A take or a solve in progress was started with its own choices; the dialog carries on with those. One of
  // the other name's cameras is not this opening's to carry on with.
  const taken = recording !== null && recording.tool === "camera" && recordingNow(overview) && ownRole(recording.role, subject) ? recording : null;
  const inProgress = taken ?? (job.state === "idle" ? null : job);
  const role = inProgress?.role ?? overview.cameras.find((camera) => camera.camera !== null && ownRole(camera.role, subject))?.role ?? SUBJECT_ROLES[subject][0];
  return {
    role,
    mode: inProgress?.mode ?? "both",
    model: knownLensModel(inProgress?.model),
    squaresX: String(board.charuco_squares[0]),
    squaresY: String(board.charuco_squares[1]),
    squareMm: millimetres(board.square_length_m),
    markerMm: millimetres(board.marker_length_m),
    dictionary: board.aruco_dict,
  };
}

/** Where the dialog opens: on whatever the backend is in the middle of, so that reopening resumes it. A take
 * being recorded is shown whichever tool started it, since it can be ended here; a solve only when it is this
 * opening's own. */
function initialStep(overview: CalibrationOverview, subject: CameraSubject): Step {
  if (recordingNow(overview)) return "record";
  return ownJob(overview.camera_job, subject).state === "idle" ? "setup" : "solve";
}

/** Where to stand for a take the camera's position is solved from, in the calibration library's own words for it. */
const STAND_BACK = "Stand about a meter from the board with part of the room in the headset's view: close up, with the board filling its view, the headset loses its position.";

/** How to move while the take records, for what is being solved. */
function instructionsFor(mode: CameraSolveMode): string[] {
  const lines = ["Keep the board still on a flat surface: move the camera, never the board.", "Move slowly for 30 to 60 seconds, so the picture stays sharp."];
  // A lens alone is served by views from near and far. A take the position is solved from is not: the headset
  // has to keep its own position throughout, which it does not with the board filling its view.
  lines.push(mode === "intrinsic" ? "Come close to the board and go far from it." : STAND_BACK);
  // Only the intrinsics are solved from the rim of the picture.
  if (mode !== "extrinsic") lines.push("Take the board into every corner and along every edge of the picture.");
  lines.push("Tilt and roll the camera between views.");
  // The camera is placed on the headset from how the headset itself moved.
  if (mode !== "intrinsic") lines.push("Move and turn your head in every direction, not only side to side.");
  return lines;
}

/** How each quality figure the backend names reads; a file states the one that says how good it is. */
const QUALITY_WORDS: Record<string, (value: number) => string> = {
  rms_px: (value) => `error ${value.toFixed(2)} px`,
  position_spread_mm: (value) => `board spread ${value.toFixed(1)} mm`,
  n_samples: (value) => `${value} samples`,
};

/** A file's quality figures in words; one this page has no words for is shown under its own name. */
function qualityOf(quality: CalibrationFile["quality"]): string {
  return Object.entries(quality ?? {})
    .filter(([, value]) => typeof value === "number")
    .map(([name, value]) => (Object.hasOwn(QUALITY_WORDS, name) ? QUALITY_WORDS[name](value) : `${name.replace(/_/g, " ")} ${Number(value.toFixed(3))}`))
    .join(", ");
}

/** Each kind of calibration the station's ledger keeps, as the operator knows it. */
const KIND_NAMES: Record<string, string> = {
  headset: "Head camera calibration",
  wrist_left_camera: "Left wrist camera calibration",
  wrist_right_camera: "Right wrist camera calibration",
  wrist: "Controller–glove offset",
};

/** Who last installed each kind of calibration, and when, one line a kind. The ledger keeps one operator and one
 * time per kind, so nothing here says which of a kind's files that install wrote; it does say which of them an
 * install found already installed, since such an install changed nothing and must not read as a calibration. */
function lastInstalls(ledger: CalibrationOverview["ledger"]): string[] {
  return Object.entries(ledger ?? {}).flatMap(([kind, entry]) => {
    const stamp = typeof entry.at === "string" ? entry.at : entry.date;
    const facts = [typeof entry.operator === "string" && entry.operator !== "" ? `by ${entry.operator}` : null, typeof stamp === "string" ? `on ${whenCalibrated(stamp)}` : null].filter((fact) => fact !== null);
    // An entry that names neither says nothing worth a line.
    if (facts.length === 0) return [];
    const unchanged = Array.isArray(entry.unchanged) ? entry.unchanged.filter((name) => typeof name === "string") : [];
    const left = unchanged.length === 0 ? "" : ` ${unchanged.join(" and ")} ${unchanged.length === 1 ? "was already installed, and installing it" : "were already installed, and installing them"} again changed nothing.`;
    return [`${Object.hasOwn(KIND_NAMES, kind) ? KIND_NAMES[kind] : sentence(kind.replace(/_/g, " "))}: last installed ${facts.join(" ")}.${left}`];
  });
}

/** One installed file: whether it is there, when it was calibrated, how good it is, and why it is not trusted when it is not. */
function InstalledFile({ file }: { file: CalibrationFile }) {
  const facts = [typeof file.calibrated_at === "string" ? `calibrated ${whenCalibrated(file.calibrated_at)}` : null, qualityOf(file.quality) || null].filter((fact) => fact !== null);
  return (
    <li>
      <div className="settings-list-main settings-list-main--stacked">
        <span className="settings-list-name">{file.name}</span>
        <span className="settings-note">{!file.present ? "Not installed" : file.readable === false ? "Installed, but it cannot be read" : facts.length === 0 ? "Installed" : sentence(facts.join(" · "))}</span>
        {/* The backend's sentence, which leads with the file's name: a position or offsets file made with another
            tracking source reads like any other and is wrong here. */}
        {typeof file.problem === "string" && file.problem !== "" && <span className="settings-note tone-warning">{reasonSentence(file.problem.replace(/\.$/, ""))}.</span>}
      </div>
    </li>
  );
}

/** What Set up says of a camera whose video is being corrected in this run. `changeWaits` is whether a
 * rectification change is saved for this camera that the next start applies: one saved for another camera says
 * nothing of whether this one's correction was switched off. */
function rectifiedWords(role: CameraRole, changeWaits: boolean): string {
  return [
    "This camera's video is being corrected in this run, so its lens cannot be calibrated from it. To calibrate the lens, switch its correction off in the Rectification tool, or start the launcher with --no-rectify, and start the capture stack again.",
    // Only the head camera has anything left to solve: its position, which the corrected picture serves as well.
    role === "ego" ? "Its position on the headset can still be solved, from the corrected picture." : null,
    changeWaits ? "A rectification change is saved already: it takes effect when the capture stack is next started." : null,
  ]
    .filter((line) => line !== null)
    .join(" ");
}

/** Set up: the camera, what to solve and with which lens model, the board, how to move, and what is installed now. */
function SetupStep({
  overview,
  subject,
  form,
  onForm,
  problem,
  onContinue,
  solveLast,
  onSolveLast,
  check,
}: {
  overview: CalibrationOverview;
  /** Which cameras this opening is for; only they, and their files, are shown. */
  subject: CameraSubject;
  form: SetupForm;
  onForm: (form: SetupForm) => void;
  /** Why recording cannot start with these choices, or null when it can. */
  problem: string | null;
  onContinue: () => void;
  /** The action that solves a take without recording again, as its label and which take it is of; null when there is no such take. */
  solveLast: { label: string; about: string } | null;
  onSolveLast: () => void;
  /** The live check of the installed head-camera calibration, shown in a card of its own; null where the tool has none. */
  check: ReactNode | null;
}) {
  const id = useId();
  const words = SUBJECT_WORDS[subject];
  const assigned = overview.cameras.filter((camera) => camera.camera !== null && ownRole(camera.role, subject));
  // What this opening installs, and who last installed it: the other name's files are that tool's to show.
  const files = ownFiles(overview, subject);
  const ledger = Object.fromEntries(Object.entries(overview.ledger ?? {}).filter(([kind]) => words.ledgerKinds.includes(kind)));
  const chosen = cameraOf(form, overview);
  // A role carried over from a take or a solve may have lost its camera since; it is still what the form holds.
  const offered = chosen === undefined || chosen.camera !== null ? assigned : [...assigned, chosen];
  const hasIntrinsics = headIntrinsicsInstalled(overview);
  const mode = modeOf(form, overview);
  const rectified = rectifiedOf(form, overview);
  const defaultModel = knownLensModel(chosen?.default_model);
  // No lens is solved with the position alone, so there is no model to choose for it.
  const lensSolved = mode !== "extrinsic";
  const model = form.model ?? defaultModel;
  // Said before the take is recorded: the camera sends another size of picture than its lens file was solved at,
  // which most often means it was started in another picture mode. The backend says what that means for this take.
  const pictureNote = chosen?.picture_notes?.[lensSolved ? "lens" : "position"] ?? null;
  const dictionaries = DICTIONARIES.includes(form.dictionary) ? DICTIONARIES : [form.dictionary, ...DICTIONARIES];
  /** One board field, typed in the board's own units. */
  const boardField = (key: "squaresX" | "squaresY" | "squareMm" | "markerMm", label: string, step: string) => (
    <>
      <label htmlFor={`${id}-${key}`}>{label}</label>
      <input id={`${id}-${key}`} className="settings-input" type="number" inputMode="decimal" min="0" step={step} value={form[key]} onChange={(e) => onForm({ ...form, [key]: e.target.value })} />
    </>
  );
  // What the backend says of the run as a whole: a launcher's report it could not read, above all. Without that
  // report it does not know which camera's video is corrected, and nothing on this step may read as if none were.
  const runNotes = Array.isArray(overview.rectification?.notes) ? overview.rectification.notes.filter((note) => typeof note === "string") : [];
  return (
    <>
      {runNotes.map((note, index) => (
        <p key={`${index}:${note}`} className="calib-notice calib-notice--pending" role="note">
          {note}
        </p>
      ))}
      <Card title="Camera" lead={words.cameraLead}>
        {assigned.length === 0 ? (
          <p className="settings-note tone-warning">{words.noCamera}</p>
        ) : (
          <div className="settings-fields">
            <label htmlFor={`${id}-role`}>Camera</label>
            {/* Another camera may be of another type: the lens model goes back to following the camera's default. */}
            <select id={`${id}-role`} className="settings-input" value={form.role} onChange={(e) => onForm({ ...form, role: e.target.value as CameraRole, model: null })}>
              {offered.map((camera) => (
                <option key={camera.role} value={camera.role}>
                  {ROLE_LABELS[camera.role] ?? camera.role} — {camera.camera ?? "no camera assigned"}
                </option>
              ))}
            </select>
            {/* A wrist camera has no position on the headset, so for one there is nothing to choose and no choice is shown. */}
            {subject === "head" && (
              <>
                <label htmlFor={`${id}-mode`}>What to solve</label>
                <select
                  id={`${id}-mode`}
                  className="settings-input"
                  value={mode}
                  aria-describedby={rectified ? `${id}-mode-why ${id}-rectified` : `${id}-mode-why`}
                  onChange={(e) => onForm({ ...form, mode: e.target.value as CameraSolveMode })}
                >
                  {(Object.keys(MODE_NAMES) as CameraSolveMode[]).map((choice) => (
                    // The position alone is solved on top of installed intrinsics, so without them it is not offered;
                    // the intrinsics are not offered for a camera whose video is being corrected.
                    <option key={choice} value={choice} disabled={choice === "extrinsic" ? !hasIntrinsics : rectified}>
                      {MODE_NAMES[choice]}
                    </option>
                  ))}
                </select>
              </>
            )}
            <label htmlFor={`${id}-model`}>Lens model</label>
            <select
              id={`${id}-model`}
              className="settings-input"
              value={lensSolved ? (model ?? "") : ""}
              disabled={!lensSolved || rectified}
              aria-describedby={`${id}-model-why`}
              onChange={(e) => onForm({ ...form, model: knownLensModel(e.target.value) })}
            >
              {/* Nothing is preselected for the backend's choice unless the backend said what it would choose. */}
              {(!lensSolved || model === null) && <option value="">{lensSolved ? "Default for the station's camera type" : "Not solved"}</option>}
              {LENS_MODEL_NAMES.map(([choice, label]) => (
                <option key={choice} value={choice}>
                  {label}
                </option>
              ))}
            </select>
          </div>
        )}
        {assigned.length > 0 && (
          <p className="settings-note" id={`${id}-mode-why`}>
            {subject === "wrist"
              ? "A wrist camera is solved for intrinsics only: it has no position on the headset."
              : hasIntrinsics
                ? "Solving the position alone keeps the intrinsics that are installed."
                : "Solving the position alone needs the head camera's intrinsics installed first; until then, solve both."}
          </p>
        )}
        {assigned.length > 0 && (
          <p className="settings-note" id={`${id}-model-why`}>
            {lensSolved
              ? `A wide-angle lens needs the fisheye model; an ordinary lens the standard one.${defaultModel === null ? "" : ` ${lensModelName(defaultModel)} is the default for this station's camera type.`}`
              : "No lens is solved with the position alone, so there is no lens model to choose."}
          </p>
        )}
        {assigned.length > 0 && rectified && (
          <p className="settings-note tone-warning" id={`${id}-rectified`}>
            {rectifiedWords(form.role, chosen?.rectification_waits === true)}
          </p>
        )}
        {assigned.length > 0 && typeof pictureNote === "string" && pictureNote !== "" && <p className="settings-note tone-warning">Picture size changed: {pictureNote}.</p>}
      </Card>
      <Card title="Board" lead="The ChArUco board as printed. Measure a square and a marker on the print itself: a scaled print changes both.">
        <div className="settings-fields">
          {boardField("squaresX", "Squares across", "1")}
          {boardField("squaresY", "Squares down", "1")}
          {boardField("squareMm", "Square size (mm)", "any")}
          {boardField("markerMm", "Marker size (mm)", "any")}
          <label htmlFor={`${id}-dictionary`}>Marker dictionary</label>
          <select id={`${id}-dictionary`} className="settings-input" value={form.dictionary} onChange={(e) => onForm({ ...form, dictionary: e.target.value })}>
            {dictionaries.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </div>
      </Card>
      <Card title="How to move">
        <ul className="calib-instructions">
          {instructionsFor(mode).map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </Card>
      <Card title="Installed now" lead="The calibration files this tool installs. Installing a result replaces a file and archives the one it replaces.">
        <ul className="settings-list" aria-label="Installed calibration files">
          {overview.files
            .filter((file) => files.includes(file.name))
            .map((file) => (
              <InstalledFile key={file.name} file={file} />
            ))}
        </ul>
        {lastInstalls(ledger).map((line) => (
          <p key={line} className="settings-note">
            {line}
          </p>
        ))}
      </Card>
      {check !== null && (
        <Card title="Check the installed calibration" lead="Whether the head camera's installed lens and position still predict where a still board appears as you move your head. Nothing is solved, recorded or changed.">
          {check}
        </Card>
      )}
      <div className="settings-actions">
        {/* Held, never disabled: the overview is read again under the operator, and a problem it turns up must not
            take keyboard focus from the button it holds. */}
        <button type="button" className="settings-primary" aria-disabled={problem !== null} aria-describedby={`${id}-problem`} onClick={() => problem === null && onContinue()}>
          Continue to recording
        </button>
        {solveLast !== null && (
          <button type="button" className="settings-quiet" aria-disabled={problem !== null} aria-describedby={`${id}-problem ${id}-last`} onClick={() => problem === null && onSolveLast()}>
            {solveLast.label}
          </button>
        )}
        <span className="settings-note tone-warning" id={`${id}-problem`} role="status">
          {problem}
        </span>
      </div>
      {/* The button names no take, and "the last take" is not always the one last solved. */}
      {solveLast !== null && (
        <p className="settings-note" id={`${id}-last`}>
          {solveLast.about}
        </p>
      )}
    </>
  );
}

/** A figure with its unit, or null when the backend did not send a number there. */
function figure(value: unknown, digits: number, unit = ""): string | null {
  return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(digits)}${unit}` : null;
}

/** Several figures as one value, or null when any of them is missing: half a pair says nothing. */
function together(parts: Array<string | null>, join: string): string | null {
  return parts.every((part) => part !== null) ? parts.join(join) : null;
}

/** The names of the distortion coefficients, in OpenCV's order, for each lens model at the count it is solved with. */
const COEFFICIENT_NAMES: Record<LensModel, string[]> = { fisheye: ["k1", "k2", "k3", "k4"], pinhole: ["k1", "k2", "p1", "p2", "k3"] };

/** What the distortion row is called: with the coefficients' names when the model and their number say which they are. */
function distortionLabel(model: unknown, count: number): string {
  const known = knownLensModel(model);
  const names = known === null ? null : COEFFICIENT_NAMES[known];
  // A radial-tangential solve with more than five coefficients orders them differently: unnamed, not misnamed.
  return names !== null && names.length === count ? `Distortion (${names.join(", ")})` : "Distortion";
}

/** The intrinsics a solve found, as labelled figures. `asked` is the lens model the solve was asked for, shown
 * when the result itself names none. */
function intrinsicsRows(found: NonNullable<CameraJobResult["intrinsics"]>, asked: unknown): Array<[string, string | null]> {
  const size = Array.isArray(found.image_size_wh) ? found.image_size_wh : [];
  const model = found.model ?? asked;
  const coefficients = Array.isArray(found.dist_coeffs) ? found.dist_coeffs : [];
  const angles = found.field_angle_deg ?? {};
  return [
    ["Lens model", lensModelName(model)],
    ["Reprojection error", figure(found.rms_px, 2, " px")],
    ["Focal length", together([figure(found.fx, 1), figure(found.fy, 1, " px")], " × ")],
    ["Principal point", together([figure(found.cx, 1), figure(found.cy, 1, " px")], ", ")],
    [distortionLabel(model, coefficients.length), coefficients.length > 0 ? coefficients.map((value) => String(Number(Number(value).toFixed(4)))).join(", ") : null],
    ["Views", together([figure(found.views_used, 0, " used"), figure(found.views_removed, 0, " removed as outliers")], ", ")],
    ["Picture size", together([figure(size[0], 0), figure(size[1], 0)], " × ")],
    // The model is only trustworthy as far out as a corner was seen; the picture's own corner says how far it has to reach.
    ["Corners seen out to", figure(angles.seen, 1, "° from the optical axis")],
    ["Picture's own corner", angles.picture_corner === null ? "past what this lens model reaches" : figure(angles.picture_corner, 1, "° from the optical axis")],
  ];
}

/** The camera's position on the headset as a solve found it, as labelled figures. */
function extrinsicsRows(found: NonNullable<CameraJobResult["extrinsics"]>): Array<[string, string | null]> {
  const position = found.camera_position_mm ?? {};
  const turned = found.head_rotation_deg ?? {};
  return [
    ["Method", typeof found.best_method === "string" ? found.best_method : null],
    ["Board spread", figure(found.position_spread_mm, 1, " mm")],
    ["Pose fit", figure(found.pnp_rms_px, 2, " px")],
    ["Views", figure(found.views, 0)],
    ["Camera position", together([figure(position.forward, 1, " mm forward"), figure(position.left, 1, " mm left"), figure(position.up, 1, " mm up")], ", ")],
    ["Head rotation", together([figure(turned.mean, 1, "° mean"), figure(turned.min, 1, "° least"), figure(turned.max, 1, "° most")], ", ")],
    // Said only when the take itself showed a lag: the recorded times are otherwise used as they are.
    ["Camera lag", found.camera_lag_found === true ? figure(found.camera_lag_ms, 0, " ms, found from this take") : null],
  ];
}

/** A grade as a word in its own colour; nothing when that part was not graded. */
function Grade({ grade }: { grade: string | null | undefined }) {
  if (typeof grade !== "string") return null;
  // A grade this page has no word for is shown as the backend named it, in no colour of its own.
  const known = Object.hasOwn(GRADE_WORDS, grade);
  return <span className={`calib-grade calib-grade--${known ? grade : "unknown"}`}>{known ? GRADE_WORDS[grade] : sentence(grade)}</span>;
}

/** One picked frame. It is fetched only once it scrolls into view: a solve picks dozens, and each is a request
 * that carries the credential, so an `<img>` cannot load it by itself. */
function PickedFrame({ index, controlToken, loadPick, solve }: { index: number; controlToken: string; loadPick: HeadsetCalibrationBackend["loadPick"]; solve: string | undefined }) {
  const holder = useRef<HTMLLIElement>(null);
  // Where the browser cannot say what is in view, every frame counts as in view.
  const [inView, setInView] = useState(typeof IntersectionObserver === "undefined");
  const [picture, setPicture] = useState<{ url: string } | { failure: string } | null>(null);
  useEffect(() => {
    if (inView || holder.current === null) return;
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) setInView(true);
    });
    observer.observe(holder.current);
    return () => observer.disconnect();
  }, [inView]);
  useEffect(() => {
    if (!inView) return;
    const controller = new AbortController();
    let url: string | null = null;
    // Asked of the solve on screen by name, where the backend names its solves: a frame of another is refused.
    (solve === undefined ? loadPick(controlToken, index, controller.signal) : loadPick(controlToken, index, controller.signal, solve)).then(
      (blob) => {
        if (controller.signal.aborted) return;
        url = URL.createObjectURL(blob);
        setPicture({ url });
      },
      (error: unknown) => {
        if (!controller.signal.aborted) setPicture({ failure: errorMessage(error) });
      },
    );
    // An object URL holds its picture in memory until it is revoked.
    return () => {
      controller.abort();
      if (url !== null) URL.revokeObjectURL(url);
    };
  }, [inView, controlToken, index, loadPick, solve]);
  return (
    <li ref={holder} className="calib-pick">
      {picture !== null && "url" in picture ? (
        <img src={picture.url} alt={`Picked frame ${index + 1}, with the corners found in it`} />
      ) : (
        <span className="calib-pick-empty" title={picture === null ? undefined : picture.failure}>
          {picture === null ? index + 1 : "Unavailable"}
        </span>
      )}
    </li>
  );
}

/** One solved part: its grade, its figures, and its install button or why the policy holds it back. */
function SolvedPart({
  title,
  noun,
  grade,
  rows,
  decision,
  installed,
  busy,
  failure,
  note,
  onInstall,
}: {
  title: string;
  /** What the install button calls the part. */
  noun: string;
  grade: string | null | undefined;
  rows: Array<[string, string | null]>;
  /** Whether the policy lets the part be installed; absent when the backend did not say. */
  decision: { allowed: boolean; reason: string | null } | undefined;
  /** Whether the solve names the part as installed from it, by this dialog or before it was opened. */
  installed: boolean;
  /** Whether an install of this part is on its way. */
  busy: boolean;
  /** Why the last install of this part was refused, or null. */
  failure: string | null;
  /** What else installing this part does, or null. */
  note: string | null;
  onInstall: () => void;
}) {
  return (
    <section className="settings-card" aria-label={title}>
      <h3>
        {title} <Grade grade={grade} />
      </h3>
      <dl className="kv-list calib-figures">
        {rows
          .filter(([, value]) => value !== null)
          .map(([label, value]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
      </dl>
      <div className="settings-actions">
        {installed || decision?.allowed === true ? (
          // Marked busy while it installs and spent once it has, never disabled or removed: either would drop
          // keyboard focus out of the dialog.
          <button type="button" className={installed ? "settings-quiet" : "settings-primary"} aria-busy={busy} aria-disabled={busy || installed} onClick={() => !installed && onInstall()}>
            {installed ? "✓ Installed" : busy ? "Installing…" : `Install ${noun}`}
          </button>
        ) : (
          <span className="settings-note tone-warning">Not installable: {decision?.reason ?? "the install policy does not allow it"}</span>
        )}
        {failure !== null && (
          <span className="settings-note tone-warning" role="alert">
            Not installed: {failure}
          </span>
        )}
      </div>
      {note !== null && decision?.allowed === true && !installed && <p className="settings-note">{note}</p>}
    </section>
  );
}

/** What an install meant for the takes recorded next. */
interface BatchWord {
  /** The backend's sentence for the operator. */
  note: string;
  /** Whether the operator has to start a new batch for the install to reach those takes. */
  needed: boolean;
}

/** What the reply to an install says of the takes recorded next; null when it says nothing. */
function batchWordOf(reply: CameraJob): BatchWord | null {
  const carried = reply.recording_batch;
  return typeof carried?.note === "string" ? { note: carried.note, needed: carried.new_batch_needed === true } : null;
}

/** That word on the page. A batch holds the calibration files it opened with, so takes carry an install only from
 * a batch opened after it: the backend says whether it started one, or the operator has to. */
function BatchNote({ batch }: { batch: BatchWord }) {
  return (
    <p className={`settings-note ${batch.needed ? "tone-warning" : "tone-positive"}`} role={batch.needed ? "alert" : undefined}>
      {batch.note}
    </p>
  );
}

/** What became of an install that found another solve on the backend than the one on screen: nothing was sent, or
 * the files were written from the solve that had taken its place, or from the solve on screen itself. */
type ReplacedInstall = "nothing" | "replacement" | "shown";

/** What the dialog says of each. */
const REPLACED_WORDS: Record<ReplacedInstall, string> = {
  nothing: "Nothing was installed: the backend no longer holds the solve that was shown here, because another was started since. What it holds now is shown instead.",
  replacement: "The solve that was shown here was replaced just before it was installed: what was installed is from the solve shown now.",
  shown: "Installed from the solve that was shown here. Another solve was started while it was being installed and is shown now: nothing is installed from that one.",
};

/** The same, where the solve that took its place is of the other name's cameras and so is not shown here. */
const REPLACED_ELSEWHERE_WORDS: Record<ReplacedInstall, string> = {
  nothing: "Nothing was installed: the backend no longer holds the solve that was shown here, because another was started since.",
  replacement: "The solve that was shown here was replaced just before it was installed: what was installed is from the solve that took its place.",
  shown: "Installed from the solve that was shown here. Another solve was started while it was being installed: nothing is installed from that one.",
};

/** Result: the grades, each part's figures and install, the advice, and the frames the solve picked. */
function ResultStep({
  job,
  result,
  controlToken,
  operatorName,
  backend,
  onJob,
  onReplaced,
}: {
  job: CameraJob;
  result: CameraJobResult;
  controlToken: string;
  operatorName: string;
  backend: HeadsetCalibrationBackend;
  /** Given the job as an install left it: as it answered, or with the files a refused one wrote all the same. */
  onJob: (job: CameraJob) => void;
  /** Given what the backend holds once that is another solve than the one shown here, and what became of the install. */
  onReplaced: (job: CameraJob, install: ReplacedInstall) => void;
}) {
  const [installing, setInstalling] = useState<CalibrationPart | null>(null);
  const [failure, setFailure] = useState<{ part: CalibrationPart; message: string } | null>(null);
  // What the last install here meant for the takes recorded next; null when the backend said nothing.
  const [batch, setBatch] = useState<BatchWord | null>(null);
  // What the last install here left wrong on the station, in the backend's sentence; null when it left nothing.
  const [warning, setWarning] = useState<string | null>(null);
  // Read from the job, never kept here: a dialog opened again shows a part installed before as installed, and
  // does not offer to archive the station's file and end the batch a second time.
  const installed = partsInstalled(job);
  // The read an install begins with, abandoned when the result leaves the page.
  const check = useRef<AbortController | null>(null);
  useEffect(() => () => check.current?.abort(), []);
  /** Install one part; a refusal installs nothing and is shown beside that part. */
  const install = (part: CalibrationPart) => {
    if (installing !== null) return;
    setInstalling(part);
    setFailure(null);
    const shown = solveKey(job);
    const controller = new AbortController();
    check.current = controller;
    /** Install the part from the solve on screen, or hand over the solve the backend holds in its place. */
    const fromShownSolve = async () => {
      // The backend installs from whichever solve it holds when asked, and it holds one for the whole station:
      // another browser may have had a take solved since this result was read.
      const held = await backend.loadJob(controlToken, controller.signal);
      if (solveKey(held) !== shown) return onReplaced(held, "nothing");
      let next: CameraJob;
      try {
        next = job.id === undefined ? await backend.install(controlToken, operatorName, [part]) : await backend.install(controlToken, operatorName, [part], job.id);
      } catch (error) {
        // Asked of the solve on screen by name, the install is refused as a conflict when another took its place
        // after the look above. Any other conflict is the install policy's, and is shown as it came.
        if (job.id === undefined || !(error instanceof SettingsHttpError && error.status === 409)) throw error;
        const now = await backend.loadJob(controlToken, controller.signal).catch(() => null);
        if (now === null || solveKey(now) === shown) throw error;
        return onReplaced(now, "nothing");
      }
      // The backend writes from the solve it holds when the install arrives, and answers with the one it holds
      // once the files are written. A solve that took the shown one's place before the install lists the part's
      // file as installed; one started while the files were written lists nothing of this install.
      if (solveKey(next) !== shown) return onReplaced(next, partsInstalled(next).includes(part) ? "replacement" : "shown");
      // A position solved together with intrinsics is installed with them, so the reply can name both.
      setBatch(batchWordOf(next));
      setWarning(typeof next.warning === "string" && next.warning !== "" ? next.warning : null);
      onJob(next);
    };
    fromShownSolve()
      .catch((error: unknown) => {
        // An install of two parts can write the first and fail on the second. The refusal names what went in,
        // which is installed whatever became of the rest; its own sentence says what that meant for the batch.
        if (error instanceof InstallRefusal && error.installed !== null) onJob({ ...job, installed: error.installed });
        setFailure({ part, message: errorMessage(error) });
      })
      .finally(() => setInstalling(null));
  };
  const { grade, picks } = result;
  const images = typeof picks.images === "number" ? picks.images : 0;
  const installedFiles = Array.isArray(job.installed) ? job.installed : [];
  // Both parts from one solve belong together: the position is only right for the intrinsics it was solved with.
  const solvedTogether = result.intrinsics !== null && result.intrinsics !== undefined && result.extrinsics !== null && result.extrinsics !== undefined;
  const rows: Record<CalibrationPart, Array<[string, string | null]> | null> = {
    intrinsics: result.intrinsics === null || result.intrinsics === undefined ? null : intrinsicsRows(result.intrinsics, job.model),
    extrinsics: result.extrinsics === null || result.extrinsics === undefined ? null : extrinsicsRows(result.extrinsics),
  };
  return (
    <>
      <section className="settings-card calib-verdict" aria-label="Result">
        <h3>
          Result <Grade grade={grade.overall} />
        </h3>
        <p className="settings-lead">{subjectOf(job)}</p>
        {/* A result is of one take, and the page shows the last solve whichever take was kept since. */}
        {typeof job.take !== "string" && <p className="settings-note tone-warning">The backend did not say which take this result is of.</p>}
        {typeof grade.field_of_view === "string" && <p className="calib-fov">{grade.field_of_view}</p>}
        {/* A solve of both parts can end with the intrinsics alone; the position then has no card to say why. */}
        {typeof result.extrinsics_problem === "string" && <p className="settings-note tone-warning">The camera's position on the headset was not solved: {result.extrinsics_problem}</p>}
        {grade.feedback.length > 0 && (
          <ul className="calib-feedback" aria-label="What to improve">
            {grade.feedback.map((line, index) => (
              <li key={`${index}:${line}`}>{line}</li>
            ))}
          </ul>
        )}
        {installedFiles.length > 0 && (
          <p className="settings-note tone-positive" role="status">
            Installed on this station from this solve: {installedFiles.join(", ")}.
          </p>
        )}
        {batch !== null && <BatchNote batch={batch} />}
        {warning !== null && (
          <p className="settings-note tone-warning" role="alert">
            {reasonSentence(warning)}.
          </p>
        )}
      </section>
      {PARTS.map(({ part, title, noun }) => {
        const partRows = rows[part];
        // A part the mode did not solve has nothing to show or install.
        if (partRows === null) return null;
        return (
          <SolvedPart
            key={part}
            title={title}
            noun={noun}
            grade={grade[part]}
            rows={partRows}
            decision={result.install[part]}
            installed={installed.includes(part)}
            busy={installing === part}
            failure={failure?.part === part ? failure.message : null}
            note={part === "extrinsics" && solvedTogether && !installed.includes("intrinsics") ? "Installing the position also installs these intrinsics: it is only right for the camera matrix it was solved with." : null}
            onInstall={() => install(part)}
          />
        );
      })}
      <Card title="Picked frames" lead={[figure(picks.found, 0), figure(picks.wanted, 0)].every((part) => part !== null) ? `The solve found the board near ${picks.found} of the ${picks.wanted} places it looked. Each frame is shown with the corners found in it.` : undefined}>
        {images === 0 ? (
          <p className="settings-note">No picked frame is available to show.</p>
        ) : (
          // A row that scrolls sideways holds no control to tab to, and a frame is fetched only once it scrolls
          // into view: the row itself takes focus, so the arrow keys reach every frame.
          <ol className="calib-picks" aria-label="Picked frames" tabIndex={0}>
            {Array.from({ length: images }, (_, index) => (
              <PickedFrame key={index} index={index} controlToken={controlToken} loadPick={backend.loadPick} solve={job.id} />
            ))}
          </ol>
        )}
      </Card>
      {Array.isArray(result.log) && result.log.length > 0 && (
        <details className="calib-log">
          <summary>Solve log</summary>
          <ul>
            {result.log.map((line, index) => (
              <li key={`${index}:${line}`}>{line}</li>
            ))}
          </ul>
        </details>
      )}
    </>
  );
}

/** What Set up says of the solve it offers to run again. */
function lastSolveOf(job: CameraJob): string {
  return `The last solve was of: ${subjectOf(job) || "the last take kept"}.`;
}

/** What Set up says when a camera take may have been kept that the overview does not name. */
const KEPT_UNNAMED =
  "This page is shown only the calibration take recorded last, which is not a camera take that was kept. The backend solves the camera take it kept last, for the camera chosen above, and the solve says which take that is.";

/** Calibrate a station camera: set up, record a take with guidance, solve it, and install what the policy allows. */
export function HeadsetCalibrationDialog({ onClose, controlToken, operatorName, subject = "head", backend = REAL_HEADSET_CALIBRATION_BACKEND }: HeadsetCalibrationDialogProps) {
  const dialogRef = useModalFocus(true);
  const { title } = SUBJECT_WORDS[subject];
  const missing = missingCredentials(controlToken, operatorName);
  const [overview, setOverview] = useState<Loaded<CalibrationOverview>>({ kind: "loading" });
  // Bumped to read the overview again: after an install, on going back to Set up, and when the operator asks
  // after a failed read.
  const [reads, readAgain] = useReducer((n: number) => n + 1, 0);
  // Only the first overview places the dialog and fills the form; later ones must not undo the operator's choices.
  const placed = useRef(false);
  const [step, setStep] = useState<Step>("setup");
  const [form, setForm] = useState<SetupForm | null>(null);
  // The solve as last heard of; null until the overview answers, and while a solve is being asked for.
  const [job, setJob] = useState<CameraJob | null>(null);
  const [solveStart, runSolveStart] = useAction();
  const [jobFailure, setJobFailure] = useState<string | null>(null);
  // The other name of this tool whose solve the station was last found to hold in place of one of this
  // opening's cameras; null while the solve it holds is this opening's own, or it holds none.
  const [solveElsewhere, setSolveElsewhere] = useState<CameraSubject | null>(null);
  /**
   * Take a solve the backend answered with. The station holds one solve, whichever tool or browser started it:
   * one of the other name's cameras is never shown here, with its figures and its install buttons, but said to
   * have taken the place of this opening's.
   */
  const takeJob = useCallback(
    (next: CameraJob) => {
      const own = ownJob(next, subject);
      setSolveElsewhere(own === next ? null : subjectOfRole(next.role));
      setJob(own);
    },
    [subject],
  );
  // What became of an install that found another solve in place of the one on screen, and what it meant for the
  // takes recorded next; null otherwise.
  const [replaced, setReplaced] = useState<{ words: string; batch: BatchWord | null } | null>(null);
  // The take the last solve was asked for, so that a refused start can be tried again for the same take.
  const lastTake = useRef<string | null>(null);
  // The newest kept camera take the dialog knows of: from the overview, kept here since it was read, or named
  // by the backend when it was left to choose the take to solve.
  const [kept, setKept] = useState<KeptTake | null>(null);
  // Whether the overview the dialog opened on left open which camera take was kept last. Decided at the opening:
  // of what is recorded afterwards, the dialog sees its own takes end and reads the overview again.
  const [keptHidden, setKeptHidden] = useState(false);
  // The kept take the form's camera and parts were last set from, so that is done once for each.
  const aligned = useRef<string | null>(null);
  const [recording, setRecording] = useState(false);
  // Whether a start is on its way: there is no take to end yet, but the backend starts one whatever the page does.
  const [starting, setStarting] = useState(false);
  // Whether the header is asking what to do with the take being recorded instead of offering Close.
  const [confirming, setConfirming] = useState(false);
  // The take being ended from that question, and why the last attempt was refused.
  const [ending, setEnding] = useState<{ busy: boolean; failure: string | null }>({ busy: false, failure: null });
  // Set once the operator chose to end the take and close: a take saved on the way out is not solved.
  const leaving = useRef(false);
  const closeButton = useRef<HTMLButtonElement>(null);
  const keepButton = useRef<HTMLButtonElement>(null);
  const { loadOverview, loadJob } = backend;

  /** Close, or ask first while a take is being recorded or started. */
  const requestClose = useCallback(() => {
    if (recording || starting) setConfirming(true);
    else onClose();
  }, [recording, starting, onClose]);
  /** Answer the question with the choice that changes nothing. */
  const keepRecording = useCallback(() => {
    setConfirming(false);
    // A refusal belongs to the question it was shown in.
    setEnding((current) => ({ ...current, failure: null }));
  }, []);
  // Escape asks to close like the button does; over the question it answers "keep recording", never "discard".
  useEscapeToClose(true, confirming ? keepRecording : requestClose);
  // A take that ended by itself, or a start that was refused, leaves nothing to ask about.
  if (confirming && !recording && !starting && !ending.busy) setConfirming(false);
  useEffect(() => {
    if (!confirming) return;
    // The question replaces Close in the header: focus goes to its safe answer, and afterwards back to where the
    // operator was, or to Close when that control is gone.
    // Never scrolling: the question is in the header, and the take's live picture must stay where it is.
    const previous = document.activeElement;
    keepButton.current?.focus({ preventScroll: true });
    return () => {
      if (previous instanceof HTMLElement && previous.isConnected && previous !== document.body) previous.focus({ preventScroll: true });
      else closeButton.current?.focus({ preventScroll: true });
    };
  }, [confirming]);

  useEffect(() => {
    if (controlToken === null || missing !== null) return;
    const controller = new AbortController();
    loadOverview(controlToken, controller.signal).then(
      (value) => {
        if (controller.signal.aborted) return;
        setOverview({ kind: "loaded", value });
        // Every read may show a take kept since the last: by another browser, or ended from the recording panel.
        const saved = ownKeptIn(value, subject);
        if (saved !== null) setKept(saved);
        if (placed.current) return;
        placed.current = true;
        setForm(initialForm(value, subject));
        setJob(ownJob(value.camera_job, subject));
        setStep(initialStep(value, subject));
        setKeptHidden(hidesKeptTake(value));
        // The close is guarded from here on: the recorder's own look comes later and can fail.
        setRecording(recordingNow(value));
      },
      (error: unknown) => {
        if (controller.signal.aborted) return;
        // An overview already on screen stays: what could not be read again is only its newer state.
        const message = errorMessage(error);
        setOverview((current) => (current.kind === "loaded" ? current : { kind: "error", message }));
      },
    );
    return () => controller.abort();
  }, [controlToken, missing, loadOverview, reads, subject]);

  const shownStep = step === "solve" && job?.state === "done" ? "result" : step;
  useEffect(() => {
    // A control that was pressed can go with what it did: a step that moves on, a solve that starts, a result
    // that is replaced. Keyboard focus then falls to the page behind, and the dialog takes it back. Checked after
    // every render, since no list of the renders that remove a control stays complete. The dialog's own scroll
    // is left where it is.
    if (document.activeElement === document.body) dialogRef.current?.focus({ preventScroll: true });
  });

  const solving = step === "solve" && job?.state === "running";
  useEffect(() => {
    if (!solving || controlToken === null) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    /** Ask where the solve stands; while it runs, ask again an interval after the answer, never before it. */
    const read = () => {
      loadJob(controlToken, controller.signal).then(
        (next) => {
          if (controller.signal.aborted) return;
          setJobFailure(null);
          takeJob(next);
          if (next.state === "running") timer = setTimeout(read, SOLVE_POLL_MS);
        },
        (error: unknown) => {
          if (controller.signal.aborted) return;
          // The solve runs on whether or not it can be asked about, so the asking goes on too.
          setJobFailure(errorMessage(error));
          timer = setTimeout(read, SOLVE_POLL_MS);
        },
      );
    };
    read();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [solving, controlToken, loadJob, takeJob]);

  // A kept take that the solve the dialog knows of is not of has not been solved.
  const waiting = kept !== null && kept.take !== job?.take ? kept : null;
  useEffect(() => {
    // Set up offers to solve that take with the form's choices, so the form is given the camera and the parts
    // the take was recorded for. Once for each take, and only on Set up: after that they are the operator's to
    // change, and on another step they are what the next take there is recorded with.
    if (step !== "setup" || waiting === null || aligned.current === waiting.take) return;
    aligned.current = waiting.take;
    setForm((current) => {
      if (current === null) return current;
      const role = waiting.role ?? current.role;
      // A take that says no lens model leaves the operator's choice for its camera, and another camera's default.
      return { ...current, role, mode: waiting.mode ?? current.mode, model: knownLensModel(waiting.model) ?? (role === current.role ? current.model : null) };
    });
  }, [step, waiting]);
  // No kept take is known here while the backend may hold one. Only the backend can say which take that is.
  const unnamed = kept === null && keptHidden;

  const checked = form === null ? null : boardOf(form);
  // A take found in progress was started with the station's board, whatever the form holds by now.
  const board = checked !== null && "board" in checked ? checked.board : overview.kind === "loaded" ? overview.value.board : null;

  /** Ask the backend to solve a take with the choices on Set up, and show the solve from then on. */
  const startSolve = (take: string | null) => {
    if (controlToken === null || form === null || board === null || overview.kind !== "loaded" || solveStart.busy) return;
    const request: CameraSolveRequest = { role: form.role, mode: modeOf(form, overview.value), take, camera_latency_ms: null, board, model: modelOf(form, overview.value) };
    lastTake.current = take;
    setJob(null);
    setSolveElsewhere(null);
    setJobFailure(null);
    setReplaced(null);
    setStep("solve");
    runSolveStart(async () => {
      const started = await backend.solve(controlToken, request);
      takeJob(started);
      // Asked for no take in particular, the backend solves the camera take it kept last, and its answer names it.
      if (take === null && typeof started.take === "string") setKept({ take: started.take });
    });
  };

  /** End the take being recorded and close; a refusal, or a take that was not kept, leaves the dialog open to say so. */
  const endAndClose = (end: (token: string) => Promise<CalibrationRecording>, wanted: CalibrationRecording["phase"]) => {
    // A take that is only being started cannot be ended yet: the backend would refuse, and say nothing is recording.
    if (controlToken === null || ending.busy || !recording) return;
    leaving.current = true;
    setEnding({ busy: true, failure: null });
    end(controlToken).then(
      (reply) => {
        setEnding({ busy: false, failure: null });
        if (reply.phase === wanted) return onClose();
        // Asked to keep a take the recorder then rejected: the recorder says why, so the dialog stays to show it.
        leaving.current = false;
        setConfirming(false);
      },
      (error: unknown) => {
        leaving.current = false;
        setEnding({ busy: false, failure: errorMessage(error) });
      },
    );
  };

  /** Take the job an install answered with, and read the overview again: Set up lists what is installed. */
  const installedJob = (next: CameraJob) => {
    takeJob(next);
    // What an earlier install came to is no longer the last word on this solve.
    setReplaced(null);
    readAgain();
  };

  /** Show what the backend holds in place of the solve that was on screen, and say what became of the install. */
  const replacedJob = (next: CameraJob, install: ReplacedInstall) => {
    takeJob(next);
    // An install that went through says what it meant for the takes recorded next, whichever solve it was from.
    const words = ownJob(next, subject) === next ? REPLACED_WORDS : REPLACED_ELSEWHERE_WORDS;
    setReplaced({ words: words[install], batch: batchWordOf(next) });
    // Set up lists what is installed, and something was.
    if (install !== "nothing") readAgain();
  };

  /** Go back to Set up, and read the overview again: a take may have been kept since it was last read. */
  const backToSetup = () => {
    setReplaced(null);
    setStep("setup");
    readAgain();
  };

  /** Go to Record, to record a take with the choices on Set up. */
  const toRecord = () => {
    setReplaced(null);
    setStep("record");
  };

  /** The body: what to enter first, the overview's state, or the step the dialog is on. */
  const body = () => {
    if (missing !== null || controlToken === null || operatorName === null) return <p className="settings-note settings-note--hint">{missing}</p>;
    if (overview.kind !== "loaded" || form === null) {
      return (
        <>
          <LoadState state={overview} what="Calibration" />
          {overview.kind === "error" && (
            <div className="settings-actions">
              <button type="button" className="settings-quiet" onClick={readAgain}>
                Read again
              </button>
            </div>
          )}
        </>
      );
    }
    const mode = modeOf(form, overview.value);
    const model = modelOf(form, overview.value);
    if (step === "setup") {
      const noCamera = !overview.value.cameras.some((camera) => camera.camera !== null && camera.role === form.role);
      const problem = noCamera
        ? "No camera is assigned to this role."
        : checked !== null && "problem" in checked
          ? checked.problem
          : mode === "extrinsic" && !headIntrinsicsInstalled(overview.value)
            ? "Solving the position alone needs the head camera's intrinsics installed first."
            : // The backend refuses a lens solve from corrected video; a wrist camera has nothing else to solve.
              mode !== "extrinsic" && rectifiedOf(form, overview.value)
              ? "This camera's lens cannot be calibrated while its video is being corrected."
              : // Nor from video that may be corrected for all the backend was told: the note above says what to do.
                mode !== "extrinsic" && rectificationUnknown(form, overview.value)
                ? "This camera's lens cannot be calibrated while it is not known whether its video is being corrected."
                : null;
      const finished = job !== null && (job.state === "done" || job.state === "failed") ? job : null;
      // A take kept and never solved comes first: solving the last solved take again would leave it out of reach.
      // A solve that names no take leaves the choice to the backend, which takes the last camera take it kept:
      // that reaches a kept take the page cannot name, so the take solved before is not offered as the last then.
      const solveLast =
        waiting !== null
          ? { label: "Solve the last take", take: waiting.take, about: `The last take kept has not been solved: ${subjectOf(waiting)}.` }
          : unnamed
            ? { label: "Solve the last take", take: null, about: finished === null ? KEPT_UNNAMED : `${lastSolveOf(finished)} ${KEPT_UNNAMED}` }
            : finished !== null
              ? { label: "Solve the last take again", take: finished.take ?? null, about: lastSolveOf(finished) }
              : null;
      // The check is of the head camera's files, so only the head camera's tool has it. It looks at the board the
      // form describes.
      const headCheck = subject !== "head" ? null : (
        <CalibrationCheck
          board={checked !== null && "board" in checked ? checked.board : null}
          controlToken={controlToken}
          unavailable={checkUnavailable(overview.value)}
          videoRoom={overview.value.cameras.find((camera) => camera.role === "ego")?.video_room === true}
          backend={backend.check ?? REAL_CALIBRATION_CHECK_BACKEND}
        />
      );
      return (
        <SetupStep
          overview={overview.value}
          subject={subject}
          form={form}
          onForm={setForm}
          problem={problem}
          onContinue={toRecord}
          solveLast={solveLast}
          onSolveLast={() => solveLast !== null && startSolve(solveLast.take)}
          check={headCheck}
        />
      );
    }
    if (step === "record") {
      return (
        <>
          <CalibrationRecorder
            request={{ tool: "camera", role: form.role, mode, board: board ?? overview.value.board, operator: operatorName, model }}
            controlToken={controlToken}
            instructions={instructionsFor(mode)}
            onSaved={(take) => {
              // Recorded with the form's choices, which it therefore already matches.
              aligned.current = take;
              setKept({ take, role: form.role, mode, model });
              if (!leaving.current) startSolve(take);
            }}
            onRecordingChange={setRecording}
            onStartingChange={setStarting}
            takeInProgress={recording}
            // The header is asking what to do with the take: S, W and A are no answers to that.
            keysHeld={confirming}
            backend={backend.recorder}
          />
          <div className="settings-actions">
            {/* Not while a take records or starts: leaving would take the recorder, the tool's way to end it, away.
                Held, never disabled: a take can start while the button has keyboard focus. */}
            <button type="button" className="settings-quiet" aria-disabled={recording || starting} onClick={() => !recording && !starting && backToSetup()}>
              Back to set up
            </button>
          </div>
        </>
      );
    }
    const result = job?.state === "done" ? job.result : undefined;
    const solvedOf = job === null ? "" : subjectOf(job);
    return (
      <>
        {replaced !== null && (
          <>
            <p className="settings-note tone-warning" role="alert">
              {replaced.words}
            </p>
            {replaced.batch !== null && <BatchNote batch={replaced.batch} />}
          </>
        )}
        {job !== null && job.state !== "running" && waiting !== null && (
          // Said before the solve below, which is the last one and of an earlier take than the one kept last.
          <p className="settings-note tone-warning">The last take kept has not been solved: {subjectOf(waiting)}. Back to set up offers to solve it.</p>
        )}
        {solveStart.busy && <p className="settings-note">Starting the solve…</p>}
        {solveStart.failure !== null && (
          <p className="settings-note tone-warning" role="alert">
            The solve did not start: {solveStart.failure}
          </p>
        )}
        {job?.state === "running" && (
          <Card title="Solving" lead="The backend is looking for the board in the take and solving from the views it picks. This can be left open or closed: the solve carries on either way.">
            {solvedOf !== "" && <p className="settings-lead">{solvedOf}</p>}
            <progress className="calib-progress" aria-label="Solve progress" max={1} value={typeof job.progress === "number" ? job.progress : undefined} />
            <p className="settings-note" role="status">
              {job.message ?? "Solving…"}
            </p>
            {jobFailure !== null && <p className="settings-note tone-warning">The progress is not updating: {jobFailure}</p>}
          </Card>
        )}
        {job?.state === "failed" && (
          <>
            {/* Which take failed: a reopened dialog shows the last solve, which need not be of the last take. */}
            {solvedOf !== "" && <p className="settings-lead">{solvedOf}</p>}
            <p className="settings-note tone-warning" role="alert">
              The solve failed: {job.error ?? "the backend gave no reason"}
            </p>
          </>
        )}
        {job?.state === "idle" &&
          (solveElsewhere === null ? (
            <p className="settings-note tone-warning">No solve is running or finished on the backend any more.</p>
          ) : (
            // The station holds one solve. It is shown, and installed from, in the tool whose cameras it is of.
            <p className="settings-note tone-warning" role="alert">
              The backend no longer holds this tool's solve: a solve started from {SUBJECT_WORDS[solveElsewhere].title} has taken its place, and is shown there. Record again or go back to set up to solve here.
            </p>
          ))}
        {job !== null && result !== undefined && (
          // Keyed by the solve, so nothing a part's install left on screen is carried over to another solve's result.
          <ResultStep key={solveKey(job)} job={job} result={result} controlToken={controlToken} operatorName={operatorName} backend={backend} onJob={installedJob} onReplaced={replacedJob} />
        )}
        {job?.state !== "running" && !solveStart.busy && (
          <div className="settings-actions">
            {solveStart.failure !== null && (
              <button type="button" className="settings-primary" onClick={() => startSolve(lastTake.current)}>
                Try the solve again
              </button>
            )}
            <button type="button" className="settings-quiet" onClick={toRecord}>
              Record again
            </button>
            <button type="button" className="settings-quiet" onClick={backToSetup}>
              Back to set up
            </button>
          </div>
        )}
      </>
    );
  };

  // What the question is about. Only a start that has yet to answer is worded as one: while a stop or a discard
  // asked for here is on its way, the recorder can see the take end before the answer comes, and the question
  // is still about that take.
  const unstarted = starting && !recording;
  const asking = unstarted ? "A calibration take is starting" : "A calibration take is being recorded";
  return (
    <>
      <div className="settings-backdrop" onClick={requestClose} aria-hidden="true" />
      <div ref={dialogRef} tabIndex={-1} className="settings-modal calib-modal" role="dialog" aria-modal="true" aria-label={title}>
        <div className="settings-content">
          <header className="settings-content-header">
            <h3>{title}</h3>
            {confirming ? (
              <div className="wrap-up-discard calib-close-guard" role="group" aria-label={asking}>
                <span role="alert">{unstarted ? `${asking}: it can be stopped or discarded once it is recording.` : `${asking}.`}</span>
                {/* Marked busy or held, not disabled or left out: a disabled button gives up keyboard focus, and one
                    that appears as the take starts would move the others under the pointer. */}
                <button type="button" className="settings-primary" aria-busy={ending.busy} aria-disabled={ending.busy || !recording} onClick={() => endAndClose(backend.recorder.stop, "saved")}>
                  Stop and keep
                </button>
                <button type="button" className="settings-danger" aria-busy={ending.busy} aria-disabled={ending.busy || !recording} onClick={() => endAndClose(backend.recorder.cancel, "failed")}>
                  Discard
                </button>
                <button ref={keepButton} type="button" className="settings-quiet" onClick={keepRecording}>
                  Keep recording
                </button>
                {ending.failure !== null && (
                  <>
                    <span className="settings-note tone-warning">The take was not ended: {ending.failure}</span>
                    {/* A backend that cannot end the take must not hold the operator in the dialog: the take is the
                        recorder's like any other, so the recording panel behind can still stop or discard it. */}
                    <button type="button" className="settings-quiet" title="A take that is still recording can be ended from the recording panel." onClick={onClose}>
                      Close anyway
                    </button>
                  </>
                )}
              </div>
            ) : (
              <button ref={closeButton} type="button" className="settings-quiet" onClick={requestClose}>
                Close
              </button>
            )}
          </header>
          <div className="settings-content-body">
            {missing === null && (
              <ol className="calib-steps" aria-label="Steps">
                {STEPS.map(([id, label]) => (
                  <li key={id} className={id === shownStep ? "calib-step calib-step--on" : "calib-step"} aria-current={id === shownStep ? "step" : undefined}>
                    {label}
                  </li>
                ))}
              </ol>
            )}
            {body()}
          </div>
        </div>
      </div>
    </>
  );
}
