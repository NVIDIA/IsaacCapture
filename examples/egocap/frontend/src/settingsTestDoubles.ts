// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Settings bodies for tests, as the backend sends them: a development default with one camera, its operator
 * settings, task files, calibration tools, and an in-memory station registry. */
import { createElement, type ReactNode } from "react";
import { SettingsHttpError, type EffectiveSettings, type OperatorSettings, type OperatorSettingsChange, type TaskFileContents, type TaskFileListing, type ToolInfo } from "./settingsApi";
import type { CameraAssignmentState, LensConfirmation, RolesPreview, StationCamera, StationChange, StationListing, StationRecord, UnconfirmedLens, UnnamedAnswers, UnnamedAsk } from "./stationsApi";

/** The operator settings of a site with no camera type or roles chosen, no task file, and calibration not required. */
export const OPERATOR_SETTINGS_FIXTURE: OperatorSettings = {
  camera_type: null,
  camera_types: ["sensing_gmsl", "oak_d"],
  camera_roles: { ego: null, wrist_left: null, wrist_right: null },
  roles: ["ego", "wrist_left", "wrist_right"],
  task_file: null,
  preselected_task: null,
  require_calibration: false,
  auto_align: true,
  auto_align_available: true,
};

/** A registry with no stations: the configuration-free default, where the deployment's own label applies. */
export const STATIONS_FIXTURE: StationListing = {
  stations: [],
  selected: null,
  roles: ["ego", "wrist_left", "wrist_right"],
  camera_types: ["sensing_gmsl", "oak_d"],
  tracking_devices: [
    { id: "headset", name: "Headset" },
    { id: "controller_left", name: "Left controller" },
    { id: "controller_right", name: "Right controller" },
    { id: "glove_left", name: "Left glove" },
    { id: "glove_right", name: "Right glove" },
  ],
  label: "Station 01",
  locked_reason: null,
};

/** Three cameras a run bridges, each started in the role the station below gives it. */
export const CAMERAS_FIXTURE: StationCamera[] = [
  { name: "cam_a", bridged: true, offered: true, device: "Argus device 0", launched_role: "ego" },
  { name: "cam_b", bridged: true, offered: true, device: "Argus device 1", launched_role: "wrist_left" },
  { name: "cam_c", bridged: true, offered: true, device: "Argus device 2", launched_role: "wrist_right" },
];

/** A station whose three roles are filled by those cameras, each with the port label typed for it. */
export const ASSIGNED_STATION_FIXTURE: StationRecord = {
  id: "st_1",
  name: "Bench A",
  camera_type: "sensing_gmsl",
  camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" },
  camera_labels: { cam_a: "J1", cam_b: "J2", cam_c: "J3" },
  problems: [],
};

/** A registry as a backend that lists cameras sends it: that station in use, its cameras, and nothing to restart for. */
export const ASSIGNMENT_LISTING_FIXTURE: StationListing = {
  ...STATIONS_FIXTURE,
  stations: [ASSIGNED_STATION_FIXTURE],
  selected: "st_1",
  label: "Bench A",
  cameras: CAMERAS_FIXTURE,
  assignment: { restart_needed: false, restart_note: null, lens_notes: [] },
};

/** Stands in for a camera's live picture, so a test or a harness needs no video: an image named after the camera. */
export function fakePicture(camera: string, large: boolean): ReactNode {
  return createElement("div", { role: "img", "aria-label": `${large ? "Large picture" : "Picture"} of ${camera}` });
}

/** A task-file directory holding one catalog, with nothing imported. */
export const TASK_FILES_FIXTURE: TaskFileListing = { files: ["Kitchen.csv"], imported: [] };

/** That catalog's contents: two tasks of one studio. */
export const KITCHEN_FIXTURE: TaskFileContents = {
  name: "Kitchen.csv",
  format: "studio_csv",
  tasks: [
    { name: "wash_cup", instruction: "Wash the cup in the sink.", studio: "A", scenario: "Sink" },
    { name: "pour_water", instruction: "Pour water into the cup.", studio: "A", scenario: "Counter" },
  ],
};

/** The calibration tools as the backend lists them: this build can launch every one, and the two that calibrate
 * cameras name the camera roles they are for. */
export const TOOLS_FIXTURE: ToolInfo[] = [
  {
    id: "headset_calibration",
    name: "Headset calibration",
    description: "Record a ChArUco board with live guidance, then solve, grade and install the head camera's intrinsics and its position on the headset.",
    applies_to: null,
    camera_roles: ["ego"],
    available: true,
    unavailable_reason: null,
  },
  {
    id: "wrist_camera_calibration",
    name: "Wrist camera calibration",
    description: "Record a ChArUco board with live guidance, then solve, grade and install a wrist camera's intrinsics; the left or the right camera is chosen in the tool.",
    applies_to: null,
    camera_roles: ["wrist_left", "wrist_right"],
    available: true,
    unavailable_reason: null,
  },
  {
    id: "rectification",
    name: "Rectification",
    description: "Choose, preview and save how each camera's picture is corrected; the camera bridge applies it when the capture stack is next started.",
    applies_to: null,
    camera_roles: null,
    available: true,
    unavailable_reason: null,
  },
];

/** Operator settings of a station with a head camera and a left wrist camera, and no right wrist camera. */
export const OPERATOR_WITH_CAMERAS_FIXTURE: OperatorSettings = { ...OPERATOR_SETTINGS_FIXTURE, camera_roles: { ego: "head_cam", wrist_left: "left_cam", wrist_right: null } };

/** A complete `/api/settings` body: a development default with one camera. */
export const SETTINGS_FIXTURE: EffectiveSettings = {
  capture: {
    server_url: "ws://127.0.0.1:8082",
    station_label: "Station 01",
    profile_label: "Headset and hands",
    sources: ["head", "controllers", "hands"],
    plugins: [],
    cameras: [{ name: "head_human_camera", type: "human" }],
  },
  preview: { camera_sample_hz: 10, tracking_sample_hz: 10 },
  station: {
    path: null,
    error: null,
    id: null,
    operator_name: null,
    auto_fill_operator_name: false,
    task_description: null,
    data_dir: null,
  },
  recording: { output_root: "/var/egocap/recordings" },
  quality_checks: {
    error: null,
    defaults_file: "data_check_config.yaml",
    defaults_sha256: "<sha-256 of the defaults file>",
    station_overrides: { "guardrails.gloves_expected": true },
    notices: [],
    effective: {
      guardrails: {
        enabled: true,
        quarantine: true,
        camera_min_fps_enabled: true,
        camera_min_fps_ratio: 0.86,
        freeze_enabled: true,
        freeze_seconds: 1,
        gloves_expected: true,
        tracking_gap_seconds: 1,
        tracking_gap_marks_bad: false,
      },
      duration: { default: { min_duration_s: 1, max_duration_s: 600 }, marks_bad: false },
    },
  },
  visualization: {
    error: null,
    enabled: true,
    host: "127.0.0.1",
    port: 8085,
    public_url: null,
    device: "pico-4-ultra",
    head_model: null,
    head_model_scale: 1,
  },
  recordings_browser: { enabled: false },
  task_files: { dir: "/repo/examples/egocap/data/taskfiles", available: true },
  origins: { allowed: [], trusted_hostnames: null },
};

/** The calibration files of a made-up station, as far as the camera roles touch them. */
export interface FakeCalibrationFiles {
  /** The camera each role's lens file names; null for a file that names no camera. A role left out has no lens file. */
  lens: Record<string, string | null>;
  /** The camera the head position file was solved for; absent or null when there is no such file. */
  head?: string | null;
  /** Whether there is a head position file that names no camera; `head` is then left out. */
  headUnstamped?: boolean;
}

/** Every role's lens file stamped for the camera the assigned station gives the role, and the head position for its head camera. */
export const STAMPED_FILES_FIXTURE: FakeCalibrationFiles = { lens: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, head: "cam_a" };

/** The same files with a left wrist lens file that names no camera, which waits to be confirmed. */
export const UNSTAMPED_WRIST_FILES_FIXTURE: FakeCalibrationFiles = { lens: { ego: "cam_a", wrist_left: null, wrist_right: "cam_c" }, head: "cam_a" };

/** Both wrists' lens files naming no camera: two files wait to be confirmed. */
export const UNSTAMPED_WRISTS_FILES_FIXTURE: FakeCalibrationFiles = { lens: { ego: "cam_a", wrist_left: null, wrist_right: null }, head: "cam_a" };

/** The left wrist's lens file names no camera, and the right wrist's file is a second copy of the left wrist
 * camera's lens. Taking the right wrist's camera away would send that copy after its camera, onto the file that
 * names none: the backend refuses that until the file is confirmed, the one refusal a confirmation lifts. */
export const UNSTAMPED_IN_THE_WAY_FILES_FIXTURE: FakeCalibrationFiles = { lens: { ego: "cam_a", wrist_left: null, wrist_right: "cam_b" }, head: "cam_a" };

/** Every lens file stamped, and a head position file that names no camera: it is listed as unconfirmed, a warning. */
export const UNSTAMPED_HEAD_FILES_FIXTURE: FakeCalibrationFiles = { lens: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, headUnstamped: true };

/** What the fake registry is started with beside its listing. */
export interface FakeRegistryOptions {
  /** The station's calibration files. With them the registry answers a dry run, moves the files with a change of
   * the roles in effect and keeps the listing's `assignment`; without them it says of every change that nothing moves. */
  files?: FakeCalibrationFiles;
  /** The Camera setup saved with the operator settings, whose roles are in effect while no station is in use. */
  setup?: Partial<Pick<OperatorSettings, "camera_type" | "camera_roles" | "camera_labels">>;
}

/** The lens file of each role, by the names the backend's sentences use. */
const LENS_FILE: Record<string, string> = { ego: "head_camera_intrinsics.json", wrist_left: "left_wrist_camera_intrinsics.json", wrist_right: "right_wrist_camera_intrinsics.json" };

/** The head position file, by the name the backend's sentences use. */
const HEAD_FILE = "head_camera_extrinsics.json";

/** A role as the backend's sentences name it. */
const ROLE_WORDS: Record<string, string> = { ego: "head", wrist_left: "left wrist", wrist_right: "right wrist" };

/** The backend's sentence for roles that differ from what the run was started with. */
export const RESTART_NOTE_FIXTURE = "the camera roles were changed after the capture stack started; start the capture stack again before recording";

/** The backend's sentence while a move of the lens files was interrupted and is still to be finished. */
export const HALF_DONE_FIXTURE =
  "the lens files were being moved to follow a change of the camera roles and the move is not finished; no take is recorded until the backend has finished it";

/** A camera named by itself in one of the backend's sentences: its stream id in quotes, then its port label in
 * brackets where the station stated one, as in `'cam_b' (port label 'J2')`. */
function quotedCamera(camera: string, labels: Record<string, string>): string {
  return labels[camera] === undefined ? `'${camera}'` : `'${camera}' (port label '${labels[camera]}')`;
}

/** What a file that names no camera is recorded as: a lens file as its camera's lens, the head position file as
 * where its camera sits. */
function recordedAs(file: string): string {
  return file === HEAD_FILE ? "the head position" : "the lens";
}

/** The backend's forecast sentence for a file that names no camera and is answered "follow": the change first
 * records it as the camera's that fills the role now. `camera` is the camera as the backend names one by itself
 * (`'cam_b'`, or `'cam_b' (port label 'J2')`), and `role` the role's id. */
export function recordsUnstamped(file: string, camera: string, role: string): string {
  return `${file} names no camera: it is recorded as ${recordedAs(file)} of ${camera}, which fills the ${ROLE_WORDS[role] ?? role} role now`;
}

/** The same in the past tense, as the reply to the change says it in `assignment.moved`. */
export function recordedUnstamped(file: string, camera: string, role: string): string {
  return `${file} named no camera: it was recorded as ${recordedAs(file)} of ${camera}, which filled the ${ROLE_WORDS[role] ?? role} role until this change`;
}

/** The backend's question about a file that names no camera under a role that changes hands, as the dry run's
 * `asks` carry it. `camera` is the camera that had the role, as the backend names one by itself; `newHead` says,
 * for the head position file, whether the head role gets another camera (takes are then held for it). */
export function unnamedQuestion(file: string, camera: string, role: string, newHead = true): string {
  const words = ROLE_WORDS[role] ?? role;
  const asked = `Was ${file} made with ${camera}, the camera in the ${words} role until now? Then let it follow that camera: `;
  const wrongWay = `If the cameras were only assigned the wrong way round and the file was right for the ${words} role all along, `;
  if (file !== HEAD_FILE) return `${asked}it is recorded as that camera's lens and goes where the camera goes. ${wrongWay}leave it where it is`;
  return `${asked}it is recorded as where that camera sits on the headset${newHead ? ", and takes are held until the headset calibration is run again for the new head camera" : ""}. ${wrongWay}leave it as it is`;
}

/** The backend's forecast sentence for a file that names no camera and stays, the default: nothing is recorded in
 * it. `keepsWarning` is whether its role has a camera after the change, so that it is still listed and warned of. */
export function staysUnnamed(file: string, role: string, keepsWarning = true): string {
  const where = file === HEAD_FILE ? "where it is" : `under the ${ROLE_WORDS[role] ?? role} role`;
  return `${file} names no camera: it stays ${where}, with no camera recorded in it${keepsWarning ? ", and keeps its warning" : ""}`;
}

/** The same in the past tense, as the reply to the change says it in `assignment.moved`. */
export function stayedUnnamed(file: string, role: string, keepsWarning = true): string {
  const where = file === HEAD_FILE ? "where it is" : `under the ${ROLE_WORDS[role] ?? role} role`;
  return `${file} named no camera: it stayed ${where}, with no camera recorded in it${keepsWarning ? ", and keeps its warning" : ""}`;
}

/** The backend's refusal (400, of a change and of its dry run alike) of an answer for a file the change does not
 * ask about. */
export function notAskedAbout(file: string): string {
  return `${file} is not asked about by this change, so the answer given for it does not apply; nothing was changed. Look again at what the change does`;
}

/** The backend's refusal (400) of answers that are not an object of file name to one of the two words. */
export const UNNAMED_SHAPE_FIXTURE = 'unnamed must be an object of calibration file name to "stay" or "follow"';

/** The backend's refusal of a change that would move the lens of `camera` onto `file`, which names no camera and
 * stays; `old` is the camera that had that file's role. Answering "follow" for the file lifts it. */
export function staysInTheWay(file: string, camera: string, old: string): string {
  return `${file} names no camera and stays where it is, so the lens of '${camera}' cannot move to its name; either answer that ${file} was made with '${old}' and let it follow that camera, or confirm on Settings, Station whose lens it is, and then make this change`;
}

/** The backend's refusal of a confirmation whose camera is not the one now in the file's role: nothing is confirmed. */
export function confirmedForOtherCamera(file: string, shown: string, inRole: string, role: string): string {
  return `${file} was shown as ${recordedAs(file)} of '${shown}', and '${inRole}' fills the ${ROLE_WORDS[role] ?? role} role now; nothing was confirmed`;
}

/** The backend's refusal of a confirmation that names anything but files that wait, each with a camera. */
export const NOT_WAITING_FIXTURE = "files must name calibration files that wait to be confirmed, each with the camera it is confirmed for";

/** The backend's sentence for a move that no start can finish: the listing's `half_done` carries it, and it says
 * what to do by hand. */
export const MOVE_COPIES_LOST_FIXTURE =
  "the lens files were being moved to follow a change of the camera roles, and the copies prepared for the move are gone, so it cannot be finished; no take is recorded. Remove role_change_journal.json from the calibration directory and start the backend again: the saved camera roles stay as they are, every file the move took from its place is in the calibration history, and a file that names another camera than the one in its role holds takes until that camera is calibrated again";

/** What the stand-in says a change of roles does to the files: the sentences before and after, the questions, the
 * refusal, and the files as they then are. */
interface FakePlan extends RolesPreview {
  /** The questions the change asks, each with the answer the request gave. */
  asks: FakeAsk[];
  /** The `will` sentences in the past tense. */
  did: string[];
  /** Whether the change writes, moves or sets aside a file; a file that only stays changes nothing. */
  touches: boolean;
  /** The calibration files once the change is made. */
  files: FakeCalibrationFiles;
}

/** The backend's refusal of a change that leaves a question about a file that names no camera unanswered. */
export function choiceNeeded(files: readonly string[]): string {
  const names = files.length > 1 ? `${files.slice(0, -1).join(", ")} and ${files[files.length - 1]}` : files[0];
  return `${names} ${files.length === 1 ? "names" : "name"} no camera, so it cannot be told which camera each belongs to. Choose for each whether it moves with the camera that had its role or stays where it is; the change is saved once that is chosen`;
}

/** One question as the backend sends it: with the file's kind, and the answer the request gave for it. */
type FakeAsk = UnnamedAsk & { kind: "lens" | "head_position"; answer: "stay" | "follow" };

/** The roles in the order the backend asks about their lens files. */
const ASK_ORDER = ["ego", "wrist_left", "wrist_right"];

/** Plan a change of the roles in effect over the made-up files, by the backend's rule. A file that names no camera
 * under a role that changes hands is asked about, and `unnamed` holds the answers: with none the change is refused;
 * with "stay" it stays as it is; with "follow" it is first recorded as the lens, or head position, of the camera that had the
 * role. Then a stamped lens file follows its camera, one whose camera fills no role is set aside when another
 * camera takes its role, a spare copy of a lens the camera's role already holds is set aside too, and the head
 * position file stays where it is. A file that still names no camera never moves, and refuses a file that would
 * land on it. An answer for a file that is not asked about is refused as the backend refuses it (400). Cameras are
 * named with the port labels in `labels`, as the backend names them where the station stated one. */
function planFakeMove(files: FakeCalibrationFiles, before: Record<string, string | null>, after: Record<string, string | null>, labels: Record<string, string> = {}, unnamed: unknown = undefined): FakePlan {
  /** A camera named by itself, as the backend's sentences do: quoted, with its port label where one is stated. */
  const alone = (camera: string) => quotedCamera(camera, labels);
  /** The camera a file names, as it follows the file's name in brackets. */
  const of = (camera: string) => (labels[camera] === undefined ? `(camera '${camera}')` : `(camera '${camera}', port label '${labels[camera]}')`);
  // Absent, null and {} answer nothing; anything else must be an object of the two words.
  const given = (unnamed ?? {}) as Record<string, unknown>;
  if (typeof given !== "object" || Array.isArray(given) || Object.values(given).some((word) => word !== "stay" && word !== "follow")) throw new SettingsHttpError(UNNAMED_SHAPE_FIXTURE, 400);
  const answers = given as UnnamedAnswers;
  const will: string[] = [];
  const did: string[] = [];
  let refusal: string | null = null;
  let stayed = 0;
  /** Whether a role's camera becomes another camera or none. */
  const changesHands = (role: string) => (before[role] ?? null) !== null && (before[role] ?? null) !== (after[role] ?? null);
  /** One question, with the answer the request gave. */
  const askOf = (file: string, role: string, kind: FakeAsk["kind"]): FakeAsk => {
    const camera = before[role] as string;
    return { file, role, camera, kind, answer: answers[file] ?? "stay", question: unnamedQuestion(file, alone(camera), role, (after[role] ?? null) !== null) };
  };
  const asks: FakeAsk[] = ASK_ORDER.filter((role) => files.lens[role] === null && changesHands(role)).map((role) => askOf(LENS_FILE[role], role, "lens"));
  if (files.headUnstamped === true && changesHands("ego")) asks.push(askOf(HEAD_FILE, "ego", "head_position"));
  const unasked = Object.keys(answers).find((file) => !asks.some((ask) => ask.file === file));
  if (unasked !== undefined) throw new SettingsHttpError(notAskedAbout([...Object.values(LENS_FILE), HEAD_FILE].includes(unasked) ? unasked : "that file"), 400);
  /** Say that a file that names no camera stays, in both tenses. */
  const stay = (ask: FakeAsk) => {
    const keepsWarning = (after[ask.role] ?? null) !== null;
    will.push(staysUnnamed(ask.file, ask.role, keepsWarning));
    did.push(stayedUnnamed(ask.file, ask.role, keepsWarning));
    stayed += 1;
  };
  /** Record a file that names no camera as `camera`'s, the one that fills `role` until the change, in both tenses. */
  const record = (file: string, camera: string, role: string) => {
    will.push(recordsUnstamped(file, alone(camera), role));
    did.push(recordedUnstamped(file, alone(camera), role));
  };
  // A file answered "follow" is first recorded as the camera's that had the role, and is from then on a stamped
  // file like any other; one that stays keeps naming no camera.
  const stamps = { ...files.lens };
  for (const ask of asks.filter((one) => one.kind === "lens")) {
    if (ask.answer === "stay") {
      stay(ask);
      continue;
    }
    // Two files naming one camera cannot both follow it.
    const twin = Object.keys(files.lens).find((other) => other !== ask.role && files.lens[other] === ask.camera);
    if (twin !== undefined) refusal ??= `${ask.file} names no camera and would be recorded as the lens of '${ask.camera}', which ${LENS_FILE[twin]} already names, so neither can follow it; calibrate the lens of the camera in one of those roles, then save again`;
    record(ask.file, ask.camera, ask.role);
    stamps[ask.role] = ask.camera;
  }
  let headStamp = files.head ?? null;
  const headBefore = before.ego ?? null;
  const headAsk = asks.find((one) => one.kind === "head_position");
  // The head position file is said after the lens files, as it is asked about after them, and before the moves.
  if (headAsk !== undefined && headAsk.answer === "follow") {
    record(HEAD_FILE, headAsk.camera, "ego");
    headStamp = headAsk.camera;
  } else if (headAsk !== undefined) stay(headAsk);
  const lens: Record<string, string | null> = {};
  const roleOf = (camera: string) => Object.keys(after).find((role) => after[role] === camera);
  for (const [role, stamp] of Object.entries(stamps)) {
    const destination = stamp === null ? undefined : roleOf(stamp);
    if (stamp === null || destination === role || (destination === undefined && (after[role] ?? null) === null)) {
      // An unstamped file, a file whose camera keeps the role, and one whose role is left empty all stay.
      lens[role] = stamp;
    } else if (destination === undefined) {
      will.push(`${LENS_FILE[role]} ${of(stamp)} is set aside in the calibration history: '${stamp}' fills no role`);
      did.push(`${LENS_FILE[role]} ${of(stamp)} was set aside in the calibration history: '${stamp}' fills no role`);
    } else if (stamps[destination] === stamp) {
      // The camera's role already holds its lens: this one is a spare copy, which is set aside.
      will.push(`${LENS_FILE[role]} ${of(stamp)} is set aside in the calibration history: '${stamp}' has its lens under ${LENS_FILE[destination]}`);
      did.push(`${LENS_FILE[role]} ${of(stamp)} was set aside in the calibration history: '${stamp}' has its lens under ${LENS_FILE[destination]}`);
    } else {
      // A file that still names no camera cannot be told to make way, so the whole change is refused: one that was
      // asked about and stays, one whose role no camera filled, and one whose role keeps its camera.
      if (stamps[destination] === null) {
        const words = ROLE_WORDS[destination] ?? destination;
        if (changesHands(destination)) refusal ??= staysInTheWay(LENS_FILE[destination], stamp, before[destination] as string);
        refusal ??=
          (before[destination] ?? null) === null
            ? `${LENS_FILE[destination]} names no camera and no camera fills its role, so it cannot make way for the lens of '${stamp}'; first give the ${words} role to the camera that file was made with and save, then make this change`
            : `${LENS_FILE[destination]} names no camera, so it cannot make way for the lens of '${stamp}'; confirm whose lens that file is on Settings, Station, or calibrate the lens of the camera now in its role, then save again`;
      }
      will.push(`${LENS_FILE[role]} ${of(stamp)} moves to ${LENS_FILE[destination]}`);
      did.push(`${LENS_FILE[role]} ${of(stamp)} moved to ${LENS_FILE[destination]}`);
      lens[destination] = stamp;
    }
  }
  for (const [role, camera] of Object.entries(after)) {
    // A role that changes hands and ends without a lens file needs one made for its camera.
    if (camera === null || camera === (before[role] ?? null) || role in lens) continue;
    will.push(`the ${ROLE_WORDS[role] ?? role} will have no lens file: calibrate the lens of ${alone(camera)}`);
    did.push(`the ${ROLE_WORDS[role] ?? role} has no lens file: calibrate the lens of ${alone(camera)}`);
  }
  const head = after.ego ?? null;
  if (headStamp !== null && head !== null && head !== headStamp && head !== headBefore) {
    // The head position describes one camera's mounting: it never moves, and the new head camera needs its own.
    // The backend names the camera the file is stamped for bare, and the new head camera with its port label.
    const rest = `it is where camera '${headStamp}' sits on the headset. Run the headset calibration again for ${alone(head)} before recording`;
    will.push(`${HEAD_FILE} stays: ${rest}`);
    did.push(`${HEAD_FILE} stayed: ${rest}`);
  }
  // A refusal by the files still carries the questions: answering "follow" may lift it.
  if (refusal !== null) return { will: [], did: [], refusal, asks, touches: false, files };
  // A question with no answer refuses the change, as the backend does: nothing is assumed for such a file.
  const open = asks.filter((ask) => answers[ask.file] === undefined).map((ask) => ask.file);
  if (open.length > 0) return { will: [], did: [], refusal: choiceNeeded(open), asks, touches: false, files };
  // The head position file keeps its state unless the change recorded its camera.
  const { head: _stamped, headUnstamped: _unstamped, ...rest } = files;
  const position = headStamp !== null ? { head: headStamp } : files.headUnstamped === true ? { headUnstamped: true } : {};
  return { will, did, refusal, asks, touches: did.length > stayed, files: { ...rest, lens, ...position } };
}

/** The files of assigned roles that name no camera, each waiting to be confirmed: a role's lens file, and for the
 * head role the head position file too. They are warnings and hold nothing, with one camera assigned as with several. */
function fakeUnconfirmed(files: FakeCalibrationFiles, roles: Record<string, string | null>): UnconfirmedLens[] {
  const assigned = Object.entries(roles).filter((entry): entry is [string, string] => entry[1] !== null);
  return assigned.flatMap(([role, camera]) => {
    const words = ROLE_WORDS[role] ?? role;
    const lens: UnconfirmedLens = { file: LENS_FILE[role], role, camera, ask: `Confirming says that ${LENS_FILE[role]} was made with the camera now in the ${words} role. If unsure, calibrate the lens again instead`, kind: "lens" };
    const position: UnconfirmedLens = { file: HEAD_FILE, role, camera, ask: `Confirming says that ${HEAD_FILE} was made with the camera now in the head role. If unsure, run the headset calibration again instead`, kind: "head_position" };
    return [...(files.lens[role] === null ? [lens] : []), ...(role === "ego" && files.headUnstamped === true ? [position] : [])];
  });
}

/** The backend's standing note for a file that names no camera, as `assignment.lens_notes` holds it: a warning
 * that says what to do, and holds nothing. */
export function unconfirmedNote(file: string): string {
  if (file === HEAD_FILE) return `${file} names no camera; confirm on Settings, Station that it is where the camera in the head role sits on the headset, or run the headset calibration again`;
  return `${file} names no camera; confirm on Settings, Station that it is the lens of the camera in this role, or calibrate that camera's lens`;
}

/** An in-memory station registry that answers like the backend's, so a change shows up in the next listing. With
 * `options.files` it also answers the dry run of a role change and of putting another station in use, with its
 * questions (`asks`) about files that name no camera; takes the answers (`unnamed`) with a dry run and with a
 * change, leaving such a file as it is for "stay" (it stays listed in `assignment.unconfirmed`) and recording and
 * moving it for "follow"; moves the made-up calibration files with the roles in effect; lets a file that names no
 * camera be confirmed for the camera the page showed; and can leave a move half-done. A file whose `camera` entry
 * is not a camera's name is not modelled. */
export function fakeStationRegistry(initial: StationListing = STATIONS_FIXTURE, options: FakeRegistryOptions = {}) {
  let listing = initial;
  let nextId = initial.stations.length + 1;
  let files = options.files;
  let setup = { camera_type: null, camera_roles: { ego: null, wrist_left: null, wrist_right: null }, camera_labels: {}, ...options.setup };
  // Whether the next change that moves a file is to stop half-way; then the sentence the listing says of the move
  // left half-done, and how a start finishes it.
  let interruptNext = false;
  let halfDone: { sentence: string; finish: () => string[] } | null = null;
  /** The roles the files follow: the station in use's, else the Camera setup's. */
  const rolesInEffect = (): Record<string, string | null> => listing.stations.find((station) => station.id === listing.selected)?.camera_roles ?? setup.camera_roles;
  /** The port labels the backend's sentences name the cameras by: those of whoever holds the roles in effect. */
  const labelsInEffect = (): Record<string, string> => listing.stations.find((station) => station.id === listing.selected)?.camera_labels ?? setup.camera_labels;
  /** Whether two assignments give some role another camera. */
  const differ = (one: Record<string, string | null>, other: Record<string, string | null>) => [...new Set([...Object.keys(one), ...Object.keys(other)])].some((role) => (one[role] ?? null) !== (other[role] ?? null));
  /** What the listing says of the roles in effect against the run and the files, after a change that did `moved`. */
  const judged = (moved: string[]): CameraAssignmentState | undefined => {
    if (files === undefined) return listing.assignment;
    const roles = rolesInEffect();
    const head = roles.ego ?? null;
    const restart = (listing.cameras ?? []).some((camera) => camera.bridged && camera.launched_role !== (Object.keys(roles).find((role) => roles[role] === camera.name) ?? null));
    const unconfirmed = fakeUnconfirmed(files, roles);
    const headNote = files.head !== undefined && files.head !== null && head !== null && head !== files.head ? [`${HEAD_FILE} was solved for camera '${files.head}', and '${head}' fills the role now; calibrate this camera to replace it`] : [];
    return {
      restart_needed: restart,
      restart_note: restart ? RESTART_NOTE_FIXTURE : null,
      // As the backend does: each file that waits to be confirmed has a note of its own, which starts with its name.
      lens_notes: [...headNote, ...unconfirmed.map((entry) => unconfirmedNote(entry.file))],
      moved,
      unconfirmed,
      half_done: halfDone?.sentence ?? null,
    };
  };
  /** Make one change of the registry or the Camera setup; when it changes the roles in effect the files follow, or
   * the change is refused with nothing changed, or, when told to, it stops half-way. */
  const changing = (change: () => void, unnamed?: unknown): void => {
    const before = rolesInEffect();
    const [keptListing, keptSetup] = [listing, setup];
    change();
    if (files === undefined) return;
    /** Put the registry and the setup back as they were before the change. */
    const undo = () => {
      [listing, setup] = [keptListing, keptSetup];
    };
    // While a move is half-done the backend refuses every other change of the roles in effect.
    if (halfDone !== null && differ(before, rolesInEffect())) {
      undo();
      throw new SettingsHttpError(halfDone.sentence, 400);
    }
    let plan: FakePlan;
    try {
      plan = planFakeMove(files, before, rolesInEffect(), labelsInEffect(), unnamed);
    } catch (refused) {
      // An answer the change does not ask about: nothing is changed.
      undo();
      throw refused;
    }
    if (plan.refusal !== null) {
      undo();
      throw new SettingsHttpError(plan.refusal, 400);
    }
    if (interruptNext && plan.touches) {
      // Past the point of no return and not finished: the roles are still the old ones, the listing says so, and
      // the answer is a 503. The backend's next start carries the change out.
      const [nextListing, nextSetup] = [listing, setup];
      interruptNext = false;
      undo();
      halfDone = {
        sentence: HALF_DONE_FIXTURE,
        finish: () => {
          // As the backend's start does: only the roles and which station is in use are taken from the change;
          // whatever else the registry holds by then stays, a station the change would have deleted included.
          const roles = new Map(nextListing.stations.map((station) => [station.id, station.camera_roles]));
          listing = { ...listing, selected: nextListing.selected, stations: listing.stations.map((station) => ({ ...station, camera_roles: roles.get(station.id) ?? station.camera_roles })) };
          setup = { ...setup, camera_roles: nextSetup.camera_roles };
          files = plan.files;
          return plan.did;
        },
      };
      listing = { ...listing, assignment: judged([]) };
      throw new SettingsHttpError(HALF_DONE_FIXTURE, 503, true);
    }
    files = plan.files;
    listing = { ...listing, assignment: judged(plan.did) };
  };
  // A registry with files says from the start what the roles mean for them.
  if (files !== undefined) listing = { ...listing, assignment: judged([]) };
  /** Replace one station and return the listing, as every backend change does. */
  const replace = (id: string, change: (station: StationRecord) => StationRecord): StationListing => {
    listing = { ...listing, stations: listing.stations.map((station) => (station.id === id ? change(station) : station)) };
    return listing;
  };
  /** The label recordings carry: the station in use, else the deployment's own. */
  const relabel = (): StationListing => {
    const inUse = listing.stations.find((station) => station.id === listing.selected);
    listing = { ...listing, label: inUse?.name ?? STATIONS_FIXTURE.label };
    return listing;
  };
  /** The dry run's answer for the roles in effect becoming `after`, held by whoever states `labels`, with the
   * answers of the request. A refusal that is the station's own asks nothing. */
  const planned = (after: Record<string, string | null>, labels: Record<string, string>, unnamed?: unknown): RolesPreview => {
    if (files === undefined) return { will: [], refusal: null, asks: [] };
    const before = rolesInEffect();
    if (halfDone !== null && differ(before, after)) return { will: [], refusal: halfDone.sentence, asks: [] };
    const { will, refusal, asks } = planFakeMove(files, before, after, labels, unnamed);
    return { will, refusal, asks };
  };
  return {
    get listing() {
      // What a change did to the files is said in that change's reply only; a read says of none.
      return files === undefined || listing.assignment === undefined ? listing : { ...listing, assignment: { ...listing.assignment, moved: [] } };
    },
    set listing(next: StationListing) {
      listing = next;
    },
    /** The station in use, or null. */
    inUse: (): StationRecord | null => listing.stations.find((station) => station.id === listing.selected) ?? null,
    addStation: async (_token: string, fields: StationChange): Promise<StationListing> => {
      const station: StationRecord = {
        id: `st_${nextId++}`,
        name: fields.name ?? "",
        camera_type: fields.camera_type ?? null,
        camera_roles: { ego: null, wrist_left: null, wrist_right: null, ...fields.camera_roles },
        problems: [],
      };
      // A station is given labels only by a caller that states some, so that a record made without them has no such field.
      const stated = Object.entries(fields.camera_labels ?? {}).filter((entry): entry is [string, string] => entry[1] !== null && entry[1] !== "");
      if (stated.length > 0) station.camera_labels = Object.fromEntries(stated);
      listing = { ...listing, stations: [...listing.stations, station] };
      return listing;
    },
    /** Change a station. The answers about files that name no camera come as the last argument or, as on the
     * wire, as `unnamed` beside the station's fields; they are not stored. */
    updateStation: async (_token: string, id: string, fields: StationChange & { unnamed?: unknown }, unnamed?: UnnamedAnswers): Promise<StationListing> => {
      const { unnamed: beside, ...changes } = fields;
      changing(() => {
        // As the backend does: roles are merged, and a list of required devices replaces the saved one.
        replace(id, (station) => {
          const { camera_labels: relabelled, ...rest } = changes;
          const changed: StationRecord = { ...station, ...rest, camera_roles: { ...station.camera_roles, ...changes.camera_roles } };
          // Labels are merged too, and an empty or null one is removed; a change that names none leaves the record without the field it never had.
          if (relabelled !== undefined) {
            const merged = Object.entries({ ...station.camera_labels, ...relabelled }).filter((entry): entry is [string, string] => entry[1] !== null && entry[1] !== "");
            changed.camera_labels = Object.fromEntries(merged);
          }
          return changed;
        });
        relabel();
      }, unnamed ?? beside);
      return listing;
    },
    /** Delete a station. It takes no answers: deleting the one in use leaves every file that names no camera as it is. */
    deleteStation: async (_token: string, id: string): Promise<StationListing> => {
      changing(() => {
        listing = { ...listing, stations: listing.stations.filter((station) => station.id !== id), selected: listing.selected === id ? null : listing.selected };
        relabel();
      });
      return listing;
    },
    /** Put a station in use, or none for null, with the answers about files that name no camera. */
    selectStation: async (_token: string, id: string | null, unnamed?: UnnamedAnswers): Promise<StationListing> => {
      changing(() => {
        listing = { ...listing, selected: id };
        relabel();
      }, unnamed);
      return listing;
    },
    /** The dry run of a role change: what saving `cameraRoles` for the station (null for the Camera setup) would
     * do to the files with the answers in `unnamed`, and what it asks. */
    previewRoles: async (_token: string, station: string | null, cameraRoles: Record<string, string | null>, unnamed?: UnnamedAnswers): Promise<RolesPreview> => {
      // Only the roles in effect have files that follow: another station's roles move nothing and ask nothing,
      // so an answer given for them is refused.
      const after = station !== listing.selected ? rolesInEffect() : { ...rolesInEffect(), ...cameraRoles };
      return planned(after, labelsInEffect(), unnamed);
    },
    /** The dry run of putting a station in use, or none for null: what the files would do when its roles, or the
     * Camera setup's, come into effect. Deleting the station in use is asked about as putting none in use. */
    previewSelect: async (_token: string, station: string | null, unnamed?: UnnamedAnswers): Promise<RolesPreview> => {
      const chosen = listing.stations.find((candidate) => candidate.id === station);
      if (station !== null && chosen === undefined) throw new SettingsHttpError("no station has that id", 404);
      return planned(chosen?.camera_roles ?? setup.camera_roles, chosen?.camera_labels ?? setup.camera_labels, unnamed);
    },
    /** Stamp each named file that names no camera for the camera the page showed with it, and answer with the
     * listing. As the backend does, one file that does not wait, or one whose role another camera fills by now,
     * refuses the whole request. */
    confirmLens: async (_token: string, pairs: readonly LensConfirmation[]): Promise<StationListing> => {
      if (halfDone !== null) throw new SettingsHttpError(halfDone.sentence, 400);
      const waiting = files === undefined ? [] : fakeUnconfirmed(files, rolesInEffect());
      const confirmed = pairs.map((pair) => waiting.find((entry) => entry.file === pair.file));
      const named = new Set(pairs.map((pair) => pair.file));
      if (files === undefined || pairs.length === 0 || confirmed.includes(undefined) || named.size !== pairs.length) throw new SettingsHttpError(NOT_WAITING_FIXTURE, 400);
      const stamped = confirmed.filter((entry): entry is UnconfirmedLens => entry !== undefined);
      const moved = stamped.find((entry, index) => entry.camera !== pairs[index].camera);
      if (moved !== undefined) throw new SettingsHttpError(confirmedForOtherCamera(moved.file, pairs[stamped.indexOf(moved)].camera, moved.camera, moved.role), 400);
      const lenses = stamped.filter((entry) => entry.file !== HEAD_FILE);
      files = { ...files, lens: { ...files.lens, ...Object.fromEntries(lenses.map((entry) => [entry.role, entry.camera])) } };
      const position = stamped.find((entry) => entry.file === HEAD_FILE);
      if (position !== undefined) files = { ...files, head: position.camera, headUnstamped: false };
      listing = { ...listing, assignment: judged(stamped.map((entry) => `${entry.file} is confirmed as ${recordedAs(entry.file)} of camera ${quotedCamera(entry.camera, labelsInEffect())}`)) };
      return listing;
    },
    /** Make the next change that moves a file stop half-way, as a backend interrupted after it began the move
     * does: that change answers 503 with the half-done sentence and leaves the roles as they were, the listing
     * says `half_done`, and every further change of the roles in effect is refused until the move is finished. */
    interruptNextMove: (): void => {
      interruptNext = true;
    },
    /** Say `sentence` of the move left half-done from now on, as a backend start that could not end it does:
     * `MOVE_COPIES_LOST_FIXTURE`, for one, which tells the operator what to do by hand. Nothing without such a move. */
    leaveMoveStanding: (sentence: string): void => {
      if (halfDone === null) return;
      halfDone = { ...halfDone, sentence };
      listing = { ...listing, assignment: judged([]) };
    },
    /** Finish the move left half-done, as the backend's next start does, and answer with the first listing after
     * it, whose `assignment.moved` says what was moved. Without a half-done move it is a plain read. */
    finishInterruptedMove: (): StationListing => {
      const did = halfDone?.finish() ?? [];
      halfDone = null;
      relabel();
      listing = { ...listing, assignment: judged(did) };
      return listing;
    },
    /** The operator settings as the backend sends them, with the Camera setup this registry holds. */
    operatorSettings: (): OperatorSettings => ({ ...OPERATOR_SETTINGS_FIXTURE, ...setup }),
    /** Save a change of the Camera setup, as `PUT /api/operator-settings` does: roles and labels are merged, the
     * files follow the roles while no station is in use, with the answers in the change's `unnamed`, and the reply
     * says what was done. */
    saveOperator: async (_token: string, changes: OperatorSettingsChange): Promise<OperatorSettings> => {
      changing(() => {
        const labels = Object.entries({ ...setup.camera_labels, ...changes.camera_labels }).filter((entry): entry is [string, string] => entry[1] !== null && entry[1] !== "");
        setup = { camera_type: "camera_type" in changes ? (changes.camera_type ?? null) : setup.camera_type, camera_roles: { ...setup.camera_roles, ...changes.camera_roles }, camera_labels: Object.fromEntries(labels) };
      }, changes.unnamed);
      return { ...OPERATOR_SETTINGS_FIXTURE, ...setup, moved: listing.selected === null ? (listing.assignment?.moved ?? []) : [] };
    },
  };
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
