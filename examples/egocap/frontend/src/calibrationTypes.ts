// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The shapes the calibration tools exchange with the backend (`/api/calibration/...`) and with each other.
 * Kept apart from the calls so every tool dialog and the shared recorder agree on them without importing
 * one another.
 */

/** The calibration tools, by the id `GET /api/tools` lists each under and the page opens it by. */
export const CALIBRATION_TOOL_IDS = ["headset_calibration", "wrist_camera_calibration", "glove_calibration", "glove_offset", "rectification"] as const;

/** The id of one calibration tool. */
export type CalibrationToolId = (typeof CALIBRATION_TOOL_IDS)[number];

/** The ChArUco board a camera calibration looks for. */
export interface BoardSpec {
  /** Squares across and down, counting the squares themselves, not the inner corners. */
  charuco_squares: [number, number];
  /** Side of one square, in meters. */
  square_length_m: number;
  /** Side of the marker inside a square, in meters. */
  marker_length_m: number;
  /** The OpenCV ArUco dictionary the markers were printed from. */
  aruco_dict: string;
}

/** A station camera role. */
export type CameraRole = "ego" | "wrist_left" | "wrist_right";

/**
 * Which cameras one opening of the camera calibration tool is for. The tools list has an entry for each: Headset
 * calibration is the head camera, with its position on the headset; Wrist camera calibration is a wrist camera.
 */
export type CameraSubject = "head" | "wrist";

/** The roles each subject calibrates, in the order they are offered. */
export const SUBJECT_ROLES: Record<CameraSubject, readonly CameraRole[]> = { head: ["ego"], wrist: ["wrist_left", "wrist_right"] };

/** The subject a camera role belongs to; a role the backend did not name counts as the head camera's, which is
 * what a take or a solve was of before a wrist camera could be chosen. */
export function subjectOfRole(role: CameraRole | null | undefined): CameraSubject {
  return role !== null && role !== undefined && SUBJECT_ROLES.wrist.includes(role) ? "wrist" : "head";
}

/** What a camera calibration solves: intrinsics, the head camera's position on the headset, or both. */
export type CameraSolveMode = "both" | "intrinsic" | "extrinsic";

/**
 * The lens model a camera's intrinsics are solved with: OpenCV's fisheye model, for a wide-angle lens, or its
 * radial-tangential one, which the backend names `pinhole`.
 */
export type LensModel = "pinhole" | "fisheye";

/** The lens models in the order they are offered, each as the operator knows it. */
export const LENS_MODEL_NAMES: ReadonlyArray<[LensModel, string]> = [
  ["fisheye", "Fisheye"],
  ["pinhole", "Standard (radial-tangential)"],
];

/** A lens model the backend named, when it is one this page knows; null for anything else, absent included. */
export function knownLensModel(value: unknown): LensModel | null {
  return LENS_MODEL_NAMES.find(([model]) => model === value)?.[0] ?? null;
}

/** A lens model in the operator's words; one this page has no words for is shown as the backend named it. */
export function lensModelName(value: unknown): string | null {
  const known = LENS_MODEL_NAMES.find(([model]) => model === value);
  if (known !== undefined) return known[1];
  return typeof value === "string" && value !== "" ? value : null;
}

/** The body of `POST /api/calibration/recording`: what the calibration take is for. */
export type CalibrationRecordingRequest =
  | {
      /** A take of the camera calibration tool: Headset calibration's or Wrist camera calibration's, by its role. */
      tool: "camera";
      /** The camera role to calibrate. */
      role: CameraRole;
      /** What the take is to be solved for. */
      mode: CameraSolveMode;
      /** The board the take shows. */
      board: BoardSpec;
      /** The operator's name, which the take carries. */
      operator: string;
      /** The lens model the take is recorded for; null or absent leaves it to the default for the station's camera type. */
      model?: LensModel | null;
    }
  | {
      /** The controller–glove offset tool's take. */
      tool: "glove";
      /** The operator's name, which the take carries. */
      operator: string;
    };

/** Where a calibration recording stands. */
export type CalibrationRecordingPhase = "recording" | "stopping" | "saved" | "failed";

/**
 * Live guidance for the operator while the take records. `ready` and `hints` are always present; everything
 * else depends on the tool and is optional detail.
 */
export interface CalibrationGuide {
  /** False while the backend has no picture of the camera young enough to guide by; recording still works. */
  available: boolean;
  /** Why there is no guidance, when there is none. */
  unavailable_reason: string | null;
  /** Whether enough has been captured for the solve to work well. */
  ready: boolean;
  /** What to do next, most useful first. */
  hints: string[];
  /** Whether the recorder is storing a tracking row now, which needs the headset and both controllers tracked. */
  tracking_recorded?: boolean;
  /** Whether the headset is tracked now. */
  headset_tracked?: boolean;
  /** Whether each controller is tracked now, by side. */
  controllers_tracked?: { left?: boolean; right?: boolean };
  /** Views counted so far and how many the take needs; corners found in the newest picture and how many the board has. */
  views?: unknown;
  views_needed?: unknown;
  corners?: unknown;
  board_corners?: unknown;
  /**
   * The tool's own figures: what the counted views amount to, where in the picture the board was seen, and how the
   * head has moved. Each is the library's record as it stands and is read key by key, guarded, where it is drawn;
   * `tests/recording/unit/test_calibration_guidance.py` lists the keys read and holds the record to them.
   */
  evidence?: unknown;
  coverage?: unknown;
  head?: unknown;
  /**
   * The glove tool's figures: whether the head is tracked, each hand's state (tracked, delivering, in view, where
   * in the picture, how many observations) and how many observations a hand needs. Read guarded where they are drawn, like the camera tool's.
   */
  head_tracked?: unknown;
  hands?: unknown;
  needed?: unknown;
}

/** `GET /api/calibration/recording` and the replies of start, stop and cancel. */
export interface CalibrationRecording {
  /** The tool the take is for. */
  tool: "camera" | "glove";
  /** The role being calibrated, for the camera tool. */
  role?: CameraRole;
  /** The camera whose picture the guide follows. */
  camera?: string | null;
  /** What the take is to be solved for, for the camera tool. */
  mode?: CameraSolveMode;
  /** The lens model the take was started for, when the backend repeats it; a reopened tool then carries on with it. */
  model?: LensModel | null;
  /** Where the recording stands. */
  phase: CalibrationRecordingPhase;
  /** Seconds since the take started. */
  elapsed_s: number;
  /** What the operator should do next. */
  guide: CalibrationGuide;
  /**
   * The newest live picture with the guide's overlay drawn on it, at the size it is sent, or null without a live
   * picture. `seq` names the picture, where the backend names its pictures; a read that says which one the page
   * holds is answered without `jpeg` while that is still the newest.
   */
  preview: { jpeg?: string; width: number; height: number; seq?: string } | null;
  /** The saved take, relative to the recording output, once the phase is `saved`. */
  take: string | null;
  /** Why the take was not kept, once the phase is `failed`. */
  problem: string | null;
}

/** What the live check of the installed head-camera calibration knows after one picture. */
export interface LiveCheckRecord {
  /** `fixing` while the board's place is being fixed from the first good views, `checking` once it is. */
  phase: "fixing" | "checking";
  /** How many views the place has been fixed from so far, and how many it takes. */
  fixing: { views: number; views_needed: number };
  /** Whether this picture could be held against the calibration. */
  judged: boolean;
  /** Why it could not, as a sentence that says what to do; null when it could. */
  cannot_judge: string | null;
  /** This picture's error: how far the corners seen are from the corners the head pose predicts, in pixels. */
  error_px: number | null;
  /** The error over every view that tested the calibration, as a root mean square, and the largest of them. */
  rms_px: number | null;
  /** The largest error of a view that tested the calibration. */
  worst_px: number | null;
  /** Views that tested the calibration (the head had moved from where the place was fixed), and how many a verdict takes. */
  views: number;
  /** How many such views a verdict takes. */
  views_needed: number;
  /** The furthest the head has turned in one of them, in degrees, and how far a verdict takes. */
  head_turn_deg: number;
  /** How far the head must have turned in one of them for a verdict. */
  head_turn_needed_deg: number;
  /** How far the board, which never moved, seems to stand from view to view, in meters. */
  board_wander_m: number | null;
  /** How well the board's poses fit the picture, in pixels. */
  pose_fit_px: number | null;
  /** How far the camera sits from where its file has it, as the board's wander implies, in meters; null until the head has turned about two axes. */
  camera_offset_m?: number | null;
  /** How closely the views pin that offset, in meters. */
  camera_offset_uncertainty_m?: number | null;
  /** How far the camera's stored lag is off, as the wander implies, in seconds (positive: the pictures are older than the file says); null while no picture counted could show it. */
  camera_lag_off_s?: number | null;
  /** The grade's own limits for each graded figure: under the first it is excellent, over the second it needs repeating. */
  limits: { board_wander_m: [number, number]; pose_fit_px: [number, number]; camera_offset_m?: [number, number]; camera_lag_off_s?: [number, number] };
  /** Whether enough has been seen for a verdict. */
  enough: boolean;
  /** The verdict, in the solve's grades (`excellent`, `acceptable`, `bad`); null until the views can carry one. */
  verdict: string | null;
  /** Why views that are enough by their count still carry no verdict, as the backend's sentence; null otherwise. */
  no_verdict?: string | null;
  /** What the backend says beside a verdict, such as what it could not test. */
  notes?: string[];
  /** How often the check started over because the headset lost or leapt its position. */
  restarts: number;
  /** What to do next. */
  hints: string[];
}

/** `GET /api/calibration/check`, and the reply to starting or stopping the check. */
export interface LiveCheckStatus {
  /** `checking` while a check runs, `stopped` in the reply to stopping it. */
  phase: "checking" | "stopped";
  /** The camera being checked. */
  camera?: string;
  /** Whether the camera's video is corrected in this run, so the corrected camera's matrix is what is checked with. */
  corrected?: boolean;
  /** Seconds since the check started. */
  elapsed_s?: number;
  /** False while the check has no picture it can read. */
  available?: boolean;
  /** Why it has none. */
  unavailable_reason?: string | null;
  /** Whether the backend is in the LiveKit video room for this check: the camera reaches it no other way. */
  video_room?: boolean;
  /** What the check waits for before its first picture, in the backend's words, while the room is being joined; null when nothing is. */
  waiting?: string | null;
  /** What the last picture looked at found; null before the first. */
  check?: LiveCheckRecord | null;
  /** That picture, with the corners seen and the corners predicted drawn on it. */
  preview?: { jpeg: string; width: number; height: number } | null;
  /** What the check reads and that it writes nothing, in the backend's words. */
  note: string;
}

/** What a tool dialog is given by the page. */
export interface CalibrationDialogProps {
  /** Asked for when the operator closes the tool; the page returns to Settings. */
  onClose: () => void;
  /** The run's control token; null until the operator has entered it in the recording panel. */
  controlToken: string | null;
  /** The operator's name as entered in the recording panel; null until then. Calibration takes carry it. */
  operatorName: string | null;
}

/** One calibration file the station keeps, as the overview lists it. */
export interface CalibrationFile {
  /** The file's base name. */
  name: string;
  /** Whether the file is installed. */
  present: boolean;
  /** Whether an installed file could be read; absent for a file that is not installed. */
  readable?: boolean;
  /** When the calibration was made, as an ISO time; absent for a file that is missing or unreadable. */
  calibrated_at?: string;
  /** The figures that say how good the calibration is, by name; absent when the file states none. */
  quality?: Record<string, number>;
  /** Why an installed file is not trusted as it stands, as a sentence; absent when nothing is wrong with it. A
   * position or offsets file made with another tracking source is one. */
  problem?: string;
}

/** Who last installed one kind of calibration, and when. Kept by hand-editable JSON, so every field may be absent. */
export interface CalibrationLedgerEntry {
  /** The local day of the install, as an ISO date. */
  date?: string;
  /** The moment of the install, as an ISO time. */
  at?: string;
  /** The operator who installed it. */
  operator?: string;
  /**
   * The files installed under the kind on that day, by base name. `operator` and `at` are the kind's last install,
   * so the page states them for the kind and reads no file's installer or time from this list.
   */
  files?: string[];
  /**
   * The files of `files` that the last install found already installed and left as they were; absent when every
   * install noted here wrote its file. The page says of these that installing them again changed nothing.
   */
  unchanged?: string[];
}

/** One camera role as the station in use fills it. */
export interface CalibrationCamera {
  /** The role. */
  role: CameraRole;
  /** The camera the station assigns to the role; null when unassigned. */
  camera: string | null;
  /** Whether the backend holds a live picture of the camera now. A camera that reaches the page over LiveKit has
   * none until a take feeds the backend its picture, so this says nothing of the guidance during a take. */
  live: boolean;
  /** Whether the camera reaches the backend through the LiveKit video room, which a live check of it joins while it
   * runs; absent from a backend that does not say. */
  video_room?: boolean;
  /** The file the role's intrinsics are installed as. */
  intrinsics_file: string;
  /** The lens model a solve of this camera uses when the page names none; absent from a backend that does not say. */
  default_model?: LensModel;
  /** Whether this camera's video is being corrected in this run, so its lens cannot be calibrated from it. Null
   * when the launcher's report of the run could not be read: then neither is known. */
  rectified?: boolean | null;
  /** Whether a rectification choice saved for this camera differs from what this run applies to it, and starting
   * the capture stack again would apply it; absent from a backend that does not say. */
  rectification_waits?: boolean;
  /** What to know before a take when the camera sends another size of picture than its installed lens file was
   * solved at, in the backend's words; absent from a backend that does not say. */
  picture_notes?: PictureNotes;
}

/** What a camera's changed picture size means for each kind of take; null where there is nothing to say. */
export interface PictureNotes {
  /** For a take that solves the lens: its solve would replace a file made at another size. */
  lens: string | null;
  /** For a take that solves the position alone: it builds on a file made at another size, and cannot. */
  position: string | null;
}

/** The camera take the backend kept last, whatever was recorded after it, with what it was recorded for. */
export interface KeptCameraTake {
  /** The take, relative to the recording output. */
  take: string;
  /** The role it was recorded for. */
  role?: CameraRole;
  /** What it was recorded to solve. */
  mode?: CameraSolveMode;
  /** The lens model it was recorded for; null or absent when that was left to the default. */
  model?: LensModel | null;
}

/** Where the camera solve stands. */
export type CameraJobState = "idle" | "running" | "done" | "failed";

/** One part of a camera calibration, solved and installed on its own. */
export type CalibrationPart = "intrinsics" | "extrinsics";

/** Whether the install policy lets one solved part replace what the station has. */
export interface InstallDecision {
  /** Whether the part may be installed. */
  allowed: boolean;
  /** Why not, when it may not. */
  reason: string | null;
}

/** The solved intrinsics, as the result page shows them. Every figure is drawn only when present. */
export interface IntrinsicsFigures {
  /** Reprojection error of the solve, in pixels. */
  rms_px?: number;
  /** Focal length along x, in pixels. */
  fx?: number;
  /** Focal length along y, in pixels. */
  fy?: number;
  /** Principal point x, in pixels. */
  cx?: number;
  /** Principal point y, in pixels. */
  cy?: number;
  /** The lens model that was solved. */
  model?: LensModel;
  /** Distortion coefficients, in OpenCV's order for the model: four for a fisheye solve, five for a radial-tangential one. */
  dist_coeffs?: number[];
  /** Views the solve kept. */
  views_used?: number;
  /** Views the solve dropped as outliers. */
  views_removed?: number;
  /** The picture size the solve is for, as width and height. */
  image_size_wh?: [number, number];
  /** How far from the optical axis the solve can be trusted, in degrees. */
  field_angle_deg?: {
    /** The largest angle at which a corner the solve used was seen. */
    seen?: number;
    /** The angle of the picture's own corner under the solved model; null when the model does not reach it. */
    picture_corner?: number | null;
  };
}

/** The solved position of the head camera on the headset, as the result page shows it. */
export interface ExtrinsicsFigures {
  /** The hand-eye method whose answer was kept. */
  best_method?: string;
  /** How far the still board appears to wander under the solved pose, in millimetres. */
  position_spread_mm?: number;
  /** How well the board's poses fit the picture, in pixels. */
  pnp_rms_px?: number;
  /** Views the solve used. */
  views?: number;
  /** Where the camera sits from the headset's origin, in millimetres. */
  camera_position_mm?: { forward?: number; left?: number; up?: number };
  /** How far the head turned over the take, in degrees. */
  head_rotation_deg?: { mean?: number; min?: number; max?: number };
  /** How far the camera's pictures lag the head tracking under the solution, in milliseconds. */
  camera_lag_ms?: number;
  /** Whether that lag was found from the take itself, because it left the board clearly stiller than the recorded times. */
  camera_lag_found?: boolean;
}

/** What a finished camera solve found, graded. */
export interface CameraJobResult {
  /** The intrinsics; null when the mode did not solve them. */
  intrinsics: IntrinsicsFigures | null;
  /** The camera's position on the headset; null when the mode did not solve it, or could not. */
  extrinsics: ExtrinsicsFigures | null;
  /** Why a solve of both parts found the intrinsics but not the position; absent or null otherwise. */
  extrinsics_problem?: string | null;
  /** The grade of the whole solve and of each part, the field-of-view line, and advice for what fell short. */
  grade: {
    /** The worse of the parts; null when nothing was solved. */
    overall: string | null;
    /** The grade of the intrinsics; null when not solved. */
    intrinsics: string | null;
    /** The grade of the position; null when not solved. */
    extrinsics: string | null;
    /** One line saying how much of the picture the intrinsics hold over. */
    field_of_view?: string;
    /** One sentence of advice per figure that is not excellent. */
    feedback: string[];
  };
  /** Whether each part may be installed. */
  install: Partial<Record<CalibrationPart, InstallDecision>>;
  /** The frames the solve picked: how many it looked for, found, and can show. */
  picks: { wanted?: number; found?: number; images?: number };
  /** What the solve did, line by line. */
  log?: string[];
}

/** What an install did about the recording batch that was open: a batch holds the calibration files it opened with. */
export interface InstallBatchOutcome {
  /** Whether the install ended the batch, so the next take opens one that holds the installed files. */
  ended?: boolean;
  /** Whether a batch stays open that does not hold the installed files. */
  new_batch_needed?: boolean;
  /** What that means for the takes recorded next, as a sentence for the operator; null when no batch was open. */
  note?: string | null;
}

/** What a solve's job carries whatever its state. */
interface CameraJobFields {
  /** How far a running solve is, from 0 to 1. */
  progress?: number;
  /** What a running solve is doing. */
  message?: string;
  /** Why the solve failed, once the state is `failed`. */
  error?: string;
  /** The role that was solved. */
  role?: CameraRole;
  /** What was solved. */
  mode?: CameraSolveMode;
  /** The lens model the solve was asked for; null or absent when no lens was solved or the backend does not say. */
  model?: LensModel | null;
  /** The take that was solved, relative to the recording output. */
  take?: string;
  /** What the solve found, once the state is `done`. */
  result?: CameraJobResult;
  /** The files installed from this solve so far, by base name. */
  installed?: string[];
  /** What the install did about the recording batch; only on the reply to an install. */
  recording_batch?: InstallBatchOutcome;
  /** What the install left wrong on the station, as a sentence for the operator; only on the reply to an install that left something. */
  warning?: string | null;
}

/** A solve the backend holds: running, done or failed. */
export interface NamedCameraJob extends CameraJobFields {
  /** Where the solve stands. */
  state: Exclude<CameraJobState, "idle">;
  /**
   * What tells this solve from any other. An install and a picked frame are asked of this solve by name, and
   * refused as a conflict once the backend holds another.
   */
  id: string;
}

/** The job while the backend holds no solve; it has no name. */
export interface IdleCameraJob extends CameraJobFields {
  state: "idle";
  id?: undefined;
}

/** `GET /api/calibration/camera/job`, and the replies of starting a solve and installing its result. */
export type CameraJob = IdleCameraJob | NamedCameraJob;

/** The body of `POST /api/calibration/camera/solve`. */
export interface CameraSolveRequest {
  /** The role to solve. */
  role: CameraRole;
  /** What to solve. */
  mode: CameraSolveMode;
  /** The take to solve, relative to the recording output; null for the camera take the backend kept last, whatever
   * was recorded after it. */
  take: string | null;
  /** How far the camera's pictures lag the head tracking. Always null from this page, which has the solve find it
   * from the take; the backend also takes milliseconds, and the page has no control to state them. */
  camera_latency_ms: null;
  /** The board the take shows. */
  board: BoardSpec;
  /** The lens model to solve; null or absent leaves it to the default for the station's camera type. */
  model?: LensModel | null;
}

/** `GET /api/calibration`: what is installed, what the station offers, and anything in progress to resume. */
export interface CalibrationOverview {
  /** Every calibration file the station keeps, installed or not. */
  files: CalibrationFile[];
  /** Who last installed each kind of calibration; absent from a backend that keeps no ledger. */
  ledger?: Record<string, CalibrationLedgerEntry>;
  /** Each camera role and the camera that fills it. */
  cameras: CalibrationCamera[];
  /** The board last used on this station, else the default. */
  board: BoardSpec;
  /** The calibration recording last started since the backend started; null when there was none. */
  recording: CalibrationRecording | null;
  /** Where the camera solve stands. */
  camera_job: CameraJob;
  /** The glove tool's labelling session, which that tool reads for itself. */
  glove_session?: unknown;
  /** Whether a rectification change is saved that this run does not apply; absent from a backend that does not say. */
  rectification?: {
    /** Whether any camera's saved choice waits for the capture stack's next start: `rectification_waits` says which. */
    restart_needed?: boolean;
    /** Whether the backend holds the launcher's report of this run's camera streams. */
    streams_reported?: boolean;
    /** Sentences about the run as a whole, shown as they come: a report that could not be read, a role the
     * launcher and the station fill with different cameras. */
    notes?: string[];
  };
  /**
   * The camera take kept last, or null when none was kept since the backend started. Absent from a backend that
   * names only the calibration take recorded last (`recording`), which leaves an earlier kept camera take unnamed.
   */
  last_camera_take?: KeptCameraTake | null;
}

/** The geometry of a corrected picture, as the operator chooses it and the planner is given it. */
export interface RectificationGeometry {
  /** The corrected picture's width and height in pixels; both even. */
  output_size_wh: [number, number];
  /** How much of the camera's view is kept: 0 keeps only pixels the camera supplies, 1 the whole field of view. */
  balance: number;
  /** A scale on the field of view: above 1 widens it, below 1 narrows it. */
  fov_scale: number;
  /** Whether output pixels with no source pixel are allowed; refused when false and the plan would leave any. */
  allow_border: boolean;
  /** The corrected camera's matrix stated outright, as three rows of three; null leaves it to the balance and the scale. */
  K: number[][] | null;
  /** How many times larger than the published picture the correction is made, each way, before the camera bridge
   * shrinks it back: a whole number of at least 1. Absent from a choice saved before the key existed, which is 1. */
  oversample?: number;
}

/** One role's saved choice in `rectification/plan.json`. */
export interface RectificationPlan extends RectificationGeometry {
  /** Whether the camera bridge is to correct this camera's picture when the capture stack starts. */
  enabled: boolean;
}

/** The correction the camera bridge applies to one camera in this run. Its figures are drawn only when present. */
export interface RectificationApplied {
  /** Whether what is applied is what is saved now. */
  plan_matches: boolean;
  /** Whether it was built from the calibration that is installed now. */
  calibration_matches: boolean;
  /** The corrected picture's width and height in pixels. */
  output_size_wh?: [number, number];
  /** The balance it was planned with; null for a stated camera matrix, which took none. */
  balance?: number | null;
  /** The field-of-view scale it was planned with; null for a stated camera matrix, which took none. */
  fov_scale?: number | null;
  /** The oversample it was planned with: the correction is made that many times larger and shrunk to the output. */
  oversample?: number;
  /** Whether its view was a stated camera matrix, in place of one fitted from a balance and a scale, which it then has none of. */
  explicit_K?: boolean;
  /** That matrix, three rows of three numbers; null for a fitted view, and for a stated matrix the backend could not carry. */
  K?: number[][] | null;
  /** The share of the corrected picture with no source pixel, from 0 to 1. */
  outside_share?: number;
  /** The corrected picture's field of view across and down, in degrees. */
  field_of_view_deg?: [number, number];
}

/** What the launcher reported of one camera's stream when it started the camera bridge. */
export interface RectificationStream {
  /** The size of the picture the bridge receives from the camera. */
  source_size_wh?: [number, number];
  /** The whole number the bridge divides by before publishing: the received picture for a stream published as
   * received, the corrected picture (its oversample) for a corrected one. */
  divisor?: number;
  /** The size of the picture the bridge publishes, which is what is shown and recorded. */
  published_size_wh?: [number, number];
}

/** Where a preview's picture comes from: the live camera, or a frame of a recorded take. */
export type RectificationPreviewSource = "live" | "take";

/** One camera role in `GET /api/calibration/rectification`. */
export interface RectificationCamera {
  /** The role; one this page has no label for is shown as the backend named it. */
  role: string;
  /** The camera the station assigns to the role; null when unassigned. */
  camera: string | null;
  /** The file the role's intrinsics are installed as. */
  intrinsics_file: string;
  /** Whether that file is installed. */
  installed: boolean;
  /** The lens model of the installed calibration; null when none is installed or it states none. */
  model: LensModel | null;
  /** Why the installed calibration cannot be corrected with, one sentence each; empty when it can. */
  problems: string[];
  /** What is saved for the role; null when nothing is. */
  plan: RectificationPlan | null;
  /** What this run applies to the camera; null when its picture is not corrected in this run. */
  applied: RectificationApplied | null;
  /** The stream facts the launcher reported; null when it reported none for this camera. The camera bridge corrects
   * only a stream the launcher reported. */
  stream: RectificationStream | null;
  /** Where a preview's picture would come from; null when the backend has no picture of this camera to preview
   * with. Never the live camera for one whose video is corrected in this run. */
  preview_source: RectificationPreviewSource | null;
  /** Whether starting the capture stack again would change what is applied to this camera. False for a camera the
   * launcher does not bridge, and for a switched-on choice the capture stack will not start with. */
  restart_needed: boolean;
  /** What the planner warns of in the choice saved and switched on for the role, one sentence each; empty when
   * it warns of nothing, nothing is switched on, or no plan can be made. */
  warnings: string[];
  /** The planner's refusal of the choice saved and switched on for the role, as a sentence; null when it plans
   * it, or nothing is switched on. The calibration is sound: it is the choice that has to change. */
  plan_problem: string | null;
}

/** `GET /api/calibration/rectification`, and the reply to saving the plans. */
export interface RectificationListing {
  /** Every camera role, calibrated or not. */
  cameras: RectificationCamera[];
  /** Whether any camera's `restart_needed` is true. */
  restart_needed: boolean;
  /** Sentences about the station's rectification as a whole, shown as they come. None holds a control. */
  notes: string[];
  /** Whether the saved plan file could be understood. While false nothing is listed as saved, and a save replaces the file. */
  plan_file_usable: boolean;
  /** Whether the backend holds the launcher's report of this run's camera streams. Without it, what this run
   * applies is not known; with it, a camera with no `stream` is one the camera bridge does not carry. */
  streams_reported: boolean;
}

/** The body of `POST /api/calibration/rectification/preview`: one role and the geometry to try on it. */
export interface RectificationPreviewRequest extends RectificationGeometry {
  /** The role whose picture to correct. */
  role: string;
}

/** What the planner says of a plan it made. Every figure is drawn only when present. */
export interface RectificationFigures {
  /** The share of the corrected picture with no source pixel, from 0 to 1. */
  outside_share?: number;
  /** The corrected picture's field of view across and down, in degrees. */
  field_of_view_deg?: [number, number];
  /** How many source pixels one output pixel covers: well above 2, a single bilinear pass aliases. */
  source_pixels_per_output_pixel?: {
    /** At the centre of the corrected picture. */
    centre?: number;
    /** At the place where it is largest. */
    worst?: number;
  };
  /** The corrected camera's principal point, across and down, in pixels. */
  principal_point?: [number, number];
  /** The corrected camera's matrix, as three rows of three. */
  K?: number[][];
  /** The oversample the plan was made with. */
  oversample?: number;
  /** The size the correction is made at before the bridge shrinks it to the published size: that size times the oversample. */
  table_size_wh?: [number, number];
  /** The smallest oversample at which one pass of the correction skips no detail; 1 when one pass does. */
  suggested_oversample?: number;
}

/** The reply of `POST /api/calibration/rectification/preview`: one picture before and after, as base64 JPEG. */
export interface RectificationPreview {
  /** The picture as the bridge receives it with the area the corrected picture is taken from outlined, and corrected. */
  tiles: {
    /** As received, with the outline. */
    received: string;
    /** As corrected. */
    corrected: string;
  };
  /** The size of the received picture, as width and height. */
  received_size_wh?: [number, number];
  /** The size of the corrected picture, as width and height. */
  corrected_size_wh?: [number, number];
  /** What the planner says of the plan. */
  figures: RectificationFigures;
  /** What the planner warns of without refusing, one sentence each. */
  warnings: string[];
  /** Where the picture came from. */
  source: RectificationPreviewSource;
}

/** The body of `PUT /api/calibration/rectification/plan`: every role's plan. A role that is switched off is sent
 * with its geometry and `enabled: false`, which keeps the geometry for the day it is switched on; null removes
 * what is saved for a role. */
export interface RectificationPlanChange {
  /** Each role's plan by role. */
  cameras: Record<string, RectificationPlan | null>;
}
