// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Calibration bodies for tests, as the backend sends them, and in-memory backends that answer like the real one:
 * a take that is started, polled and then kept or discarded, a solve that runs and finishes, and rectification
 * plans that are previewed and saved.
 */
import { vi } from "vitest";
import type { CalibrationCheckBackend, CalibrationRecorderBackend } from "./CalibrationRecorder";
import type {
  BoardSpec,
  CalibrationGuide,
  CalibrationOverview,
  CalibrationPart,
  CalibrationRecording,
  CalibrationRecordingRequest,
  CameraJob,
  NamedCameraJob,
  CameraSolveRequest,
  KeptCameraTake,
  LiveCheckRecord,
  LiveCheckStatus,
  RectificationApplied,
  RectificationCamera,
  RectificationListing,
  RectificationPlan,
  RectificationPlanChange,
  RectificationPreview,
  RectificationPreviewRequest,
} from "./calibrationTypes";
import type { HeadsetCalibrationBackend } from "./HeadsetCalibrationDialog";
import type { RectificationBackend } from "./RectificationDialog";
import { RectificationRefusal } from "./calibrationApi";
import { SettingsHttpError } from "./settingsApi";

/** The default board: 14 by 9 squares of 40 mm with 30 mm markers. */
export const BOARD_FIXTURE: BoardSpec = { charuco_squares: [14, 9], square_length_m: 0.04, marker_length_m: 0.03, aruco_dict: "DICT_5X5_1000" };

/** Where a kept calibration take is, relative to the recording output. */
export const SAVED_TAKE = "session_20261124-101500_abc123/episode_3";

/** A guide as the backend sends it: the library's whole record, which holds more keys than the page's type names. */
function guideRecord<Record extends CalibrationGuide>(record: Record): CalibrationGuide {
  return record;
}

/**
 * The camera tool's guide part-way through a take that solves the lens under the radial-tangential model and the
 * position. The left three columns of a five by four grid are covered, the left two by two views or more, which
 * is short of what is asked of the picture, its edges and its corners; the counted views reach too little of the
 * picture and differ too little in tilt. The head has moved and turned past what is asked, its position is
 * pinned down, and its tracking, read from every head pose, was never lost, but has not been sound for as long
 * as is wanted.
 */
export const CAMERA_GUIDE_FIXTURE: CalibrationGuide = guideRecord({
  available: true,
  unavailable_reason: null,
  ready: false,
  hints: ["Take the board into the top-right and bottom-right corners of the picture.", "Tilt the board between views."],
  image_size_wh: [640, 480],
  board_visible: true,
  corners: 41,
  board_corners: 104,
  corner_points: [[311.5, 207.0]],
  sharpness: 412.0,
  blurred: false,
  views: 12,
  views_needed: 30,
  coverage: {
    columns: 5,
    rows: 4,
    cells: [
      [true, true, true, false, false],
      [true, true, true, false, false],
      [true, true, true, false, false],
      [true, true, true, false, false],
    ],
    fraction: 0.6,
    corners: { top_left: true, top_right: false, bottom_left: true, bottom_right: false },
    corner_reach: { top_left: 0.86, top_right: 0.412, bottom_left: 0.9, bottom_right: 0.38 },
    edge_fraction: 0.6,
    asked: { fraction: 0.8, edge_fraction: 0.8, corners: { top_left: true, top_right: true, bottom_left: true, bottom_right: true }, corner_reach: null },
    density: {
      columns: 5,
      rows: 4,
      counts: [
        [3, 2, 1, 0, 0],
        [4, 2, 1, 0, 0],
        [2, 2, 1, 0, 0],
        [2, 3, 1, 0, 0],
      ],
      fraction_twice: 0.4,
    },
  },
  evidence: { corner_coverage: 0.45, tilt_spread: 0.012, enough: false, asked: { corner_coverage: 0.75, tilt_spread: 0.03 } },
  head: {
    tracking: true,
    position_spread_m: 0.12,
    rotation_deg: 31.0,
    turn_spread_deg: [18.5, 9.2],
    uncertainty_per_wander: 0.9,
    enough: false,
    asked: { position_spread_m: 0.1, rotation_deg: 25, turn_spread_deg: [15, 8], uncertainty_per_wander: 1.25 },
    health: { state: "tracked", mm_per_degree: 6.4, lost_below_mm_per_degree: 2, dense: true, window_s: 2, lost_seconds_ago: null, losses: 0, stretches: 1, sound_seconds: 12.4, sound_seconds_wanted: 20 },
  },
  tracking_recorded: true,
  headset_tracked: true,
  controllers_tracked: { left: true, right: true },
});

/** The glove tool's guide part-way through a take: the left hand is seen, the right glove is not delivering. */
export const GLOVE_GUIDE_FIXTURE: CalibrationGuide = {
  available: true,
  unavailable_reason: null,
  ready: false,
  hints: ["The right glove is not delivering: check it is on and connected."],
  head_tracked: true,
  needed: 30,
  hands: {
    left: { controller_tracked: true, glove_present: true, in_view: true, pixel: [301.5, 212.0], observations: 18 },
    right: { controller_tracked: true, glove_present: false, in_view: false, pixel: null, observations: 4 },
  },
  tracking_recorded: true,
  headset_tracked: true,
  controllers_tracked: { left: true, right: true },
};

/** A head camera take being recorded for both intrinsics and position. */
export const CAMERA_RECORDING_FIXTURE: CalibrationRecording = {
  tool: "camera",
  role: "ego",
  camera: "head_cam",
  mode: "both",
  phase: "recording",
  elapsed_s: 12.4,
  guide: CAMERA_GUIDE_FIXTURE,
  preview: { jpeg: "Zm9v", width: 640, height: 480 },
  take: null,
  problem: null,
};

/** A glove take being recorded. */
export const GLOVE_RECORDING_FIXTURE: CalibrationRecording = {
  tool: "glove",
  camera: "head_cam",
  phase: "recording",
  elapsed_s: 7.9,
  guide: GLOVE_GUIDE_FIXTURE,
  preview: { jpeg: "YmFy", width: 640, height: 480 },
  take: null,
  problem: null,
};

/** The name the backend gave the fixtures' solve: one solve keeps its name from running to done or failed. */
export const SOLVE_ID_FIXTURE = "solve-1";

/** A solve part-way through its scan of the take. Every solve names what it is of, whatever its state. */
export const JOB_RUNNING_FIXTURE: NamedCameraJob = { state: "running", id: SOLVE_ID_FIXTURE, progress: 0.41, message: "Looking for the board: frame 740 of 1800", role: "ego", mode: "both", model: "pinhole", take: SAVED_TAKE };

/** A finished solve of the head camera with the radial-tangential lens model, both parts excellent and installable. */
export const JOB_DONE_FIXTURE: NamedCameraJob = {
  state: "done", id: SOLVE_ID_FIXTURE,
  progress: 1.0,
  message: "Solved",
  role: "ego",
  mode: "both",
  model: "pinhole",
  take: SAVED_TAKE,
  result: {
    intrinsics: {
      rms_px: 0.31,
      fx: 505.2,
      fy: 504.8,
      cx: 318.9,
      cy: 241.3,
      model: "pinhole",
      dist_coeffs: [-0.31, 0.12, 0.0, 0.0, -0.02],
      views_used: 28,
      views_removed: 2,
      image_size_wh: [640, 480],
      field_angle_deg: { seen: 36.9, picture_corner: 38.4 },
    },
    extrinsics: {
      best_method: "PARK",
      position_spread_mm: 2.9,
      pnp_rms_px: 0.4,
      views: 26,
      camera_position_mm: { forward: 78.0, left: 1.5, up: -21.0 },
      head_rotation_deg: { mean: 14.0, min: 2.1, max: 41.0 },
    },
    grade: { overall: "excellent", intrinsics: "excellent", extrinsics: "excellent", field_of_view: "Corners seen out to 37 degrees from the axis.", feedback: [] },
    install: { intrinsics: { allowed: true, reason: null }, extrinsics: { allowed: true, reason: null } },
    picks: { wanted: 30, found: 28, images: 3 },
    log: ["head_cam: 1800 frames of 640x480.", "Board found near 28 of 30 targets."],
  },
  installed: [],
};

/** A solve that could not be finished. */
export const JOB_FAILED_FIXTURE: NamedCameraJob = {
  state: "failed", id: SOLVE_ID_FIXTURE,
  progress: 0.9,
  message: "Failed",
  role: "ego",
  mode: "both",
  model: "pinhole",
  take: SAVED_TAKE,
  error: "the board was found in too few frames to solve from",
};

/** What a fisheye solve finds in place of the fixture's intrinsics: four coefficients, and corners seen less far
 * out than the picture's own corner lies. */
export const FISHEYE_INTRINSICS_FIXTURE: NonNullable<NonNullable<CameraJob["result"]>["intrinsics"]> = {
  rms_px: 0.42,
  fx: 612.4,
  fy: 611.9,
  cx: 958.1,
  cy: 541.7,
  model: "fisheye",
  dist_coeffs: [-0.0312, 0.0041, -0.0018, 0.0003],
  views_used: 52,
  views_removed: 3,
  image_size_wh: [1920, 1080],
  field_angle_deg: { seen: 58.3, picture_corner: 66.1 },
};

/** A station with head calibration installed, a head camera with a live picture, a left wrist camera without
 * one, and no right wrist camera. Its cameras take the radial-tangential lens model by default, and none has its
 * video corrected in this run or a rectification choice waiting for the next one. Nothing is in progress. */
export const OVERVIEW_FIXTURE: CalibrationOverview = {
  files: [
    { name: "head_camera_intrinsics.json", present: true, readable: true, calibrated_at: "2026-11-24T10:15:00-08:00", quality: { rms_px: 0.3124 } },
    { name: "head_camera_extrinsics.json", present: true, readable: true, calibrated_at: "2026-11-24T10:15:00-08:00", quality: { position_spread_mm: 2.871 } },
    { name: "left_wrist_camera_intrinsics.json", present: false },
    { name: "right_wrist_camera_intrinsics.json", present: false },
    { name: "wrist_calibration_offsets.json", present: true, readable: false },
  ],
  ledger: { headset: { date: "2026-11-24", at: "2026-11-24T10:15:00-08:00", operator: "alex", files: ["head_camera_intrinsics.json", "head_camera_extrinsics.json"] } },
  cameras: [
    { role: "ego", camera: "head_cam", live: true, intrinsics_file: "head_camera_intrinsics.json", default_model: "pinhole", rectified: false, rectification_waits: false },
    { role: "wrist_left", camera: "left_cam", live: false, intrinsics_file: "left_wrist_camera_intrinsics.json", default_model: "pinhole", rectified: false, rectification_waits: false },
    { role: "wrist_right", camera: null, live: false, intrinsics_file: "right_wrist_camera_intrinsics.json", default_model: "pinhole", rectified: false, rectification_waits: false },
  ],
  board: BOARD_FIXTURE,
  recording: null,
  camera_job: { state: "idle" },
  glove_session: null,
  rectification: { restart_needed: false },
};

/** The head camera's saved plan: the whole picture the camera supplies, at four by three. */
export const HEAD_PLAN_FIXTURE: RectificationPlan = { enabled: true, output_size_wh: [1920, 1440], balance: 0, fov_scale: 1, allow_border: false, K: null, oversample: 1 };

/** What this run applies to the head camera: the saved plan, built from the calibration installed now. */
export const HEAD_APPLIED_FIXTURE: RectificationApplied = {
  plan_matches: true,
  calibration_matches: true,
  output_size_wh: [1920, 1440],
  balance: 0,
  fov_scale: 1,
  oversample: 1,
  outside_share: 0,
  field_of_view_deg: [98.4, 81.7],
};

/**
 * A station the launcher reported, with a sound plan file: a head camera whose fisheye picture is corrected in
 * this run as saved, a left wrist camera the bridge does not carry and whose calibration is too poor to correct
 * with, and a right wrist role with no camera and no calibration. A corrected stream is published at the plan's
 * output size, undivided: the resize is part of the correction. The backend previews a corrected camera on a
 * recorded take of it, never on its live picture, which is the corrected one.
 */
export const RECTIFICATION_FIXTURE: RectificationListing = {
  cameras: [
    {
      role: "ego",
      camera: "head_cam",
      intrinsics_file: "head_camera_intrinsics.json",
      installed: true,
      model: "fisheye",
      problems: [],
      plan: HEAD_PLAN_FIXTURE,
      applied: HEAD_APPLIED_FIXTURE,
      stream: { source_size_wh: [3840, 2160], divisor: 1, published_size_wh: [1920, 1440] },
      preview_source: "take",
      plan_problem: null,
      restart_needed: false,
      warnings: [],
    },
    {
      role: "wrist_left",
      camera: "left_cam",
      intrinsics_file: "left_wrist_camera_intrinsics.json",
      installed: true,
      model: "pinhole",
      problems: ["solve quality 0.82 px is not good enough to correct a picture with"],
      plan: null,
      applied: null,
      stream: null,
      preview_source: null,
      plan_problem: null,
      restart_needed: false,
      warnings: [],
    },
    {
      role: "wrist_right",
      camera: null,
      intrinsics_file: "right_wrist_camera_intrinsics.json",
      installed: false,
      model: null,
      problems: [],
      plan: null,
      applied: null,
      stream: null,
      preview_source: null,
      plan_problem: null,
      restart_needed: false,
      warnings: [],
    },
  ],
  restart_needed: false,
  notes: [],
  plan_file_usable: true,
  streams_reported: true,
};

/** A head camera that is calibrated and streamed at half its size, with nothing saved and nothing applied; the
 * backend holds a live picture of it as it is received. */
export const UNCORRECTED_HEAD_FIXTURE: RectificationCamera = {
  ...RECTIFICATION_FIXTURE.cameras[0],
  plan: null,
  applied: null,
  stream: { source_size_wh: [3840, 2160], divisor: 2, published_size_wh: [1920, 1080] },
  preview_source: "live",
};

/** What the planner warns of where one pass of the correction skips source pixels, with the oversample that avoids it. */
export const ALIASING_WARNING = "one pass of the correction covers up to 2.4 source pixels a pixel: it skips detail there, so fine texture will shimmer; an oversample of 2 avoids it";

/** The oversample the fake planner suggests for the head camera's picture: the one its warning names. */
export const SUGGESTED_OVERSAMPLE = 2;

/** How many source pixels one pixel of the head camera's correction covers at an oversample of 1, at the centre and at the worst place. */
const SOURCE_PIXELS = { centre: 1.02, worst: 2.41 };

/** The head camera's preview on a frame of a recorded take, at an oversample of 1: the planner's figures, with
 * the oversample it suggests, and its warning. */
export const RECTIFICATION_PREVIEW_FIXTURE: RectificationPreview = {
  tiles: { received: "cmVjZWl2ZWQ=", corrected: "Y29ycmVjdGVk" },
  received_size_wh: [3840, 2160],
  corrected_size_wh: [1920, 1440],
  figures: {
    outside_share: 0.0312,
    field_of_view_deg: [98.4, 81.7],
    source_pixels_per_output_pixel: SOURCE_PIXELS,
    principal_point: [959.5, 719.5],
    K: [
      [830.2, 0, 959.5],
      [0, 830.2, 719.5],
      [0, 0, 1],
    ],
    oversample: 1,
    table_size_wh: [1920, 1440],
    suggested_oversample: SUGGESTED_OVERSAMPLE,
  },
  warnings: [ALIASING_WARNING],
  source: "take",
};

/** What the fake planner refuses a plan with when borders are not allowed and the balance asks for more than the camera supplies. */
export const BORDER_REFUSAL = "12.5% of the corrected picture has no source pixel: lower the balance or the field-of-view scale, or allow borders.";

/** What the fake planner refuses a role with whose calibration cannot be corrected with. */
export const UNUSABLE_REFUSAL = "this camera's calibration cannot be corrected with";

/** What the fake planner refuses an oversample with that is not a whole number it takes. */
export const OVERSAMPLE_REFUSAL = "the oversample must be a whole number from 1 to 8";


/** Whether a take is being written in this recording. */
function active(recording: CalibrationRecording | null): recording is CalibrationRecording {
  return recording !== null && (recording.phase === "recording" || recording.phase === "stopping");
}

/** A recorder backend over one in-memory recording, which a test can also set directly to move the take along.
 * Setting one recording after another tells a history: like the backend, it remembers the take each tool kept
 * last, whatever is recorded afterwards, though no reply of its own names that take. */
export function fakeRecorderBackend(initial: CalibrationRecording | null = null) {
  let recording: CalibrationRecording | null = null;
  const kept: Partial<Record<CalibrationRecording["tool"], string>> = {};
  let keptCamera: KeptCameraTake | null = null;
  /** Take the recording's next state, and note the take it kept if it kept one. */
  const become = <Next extends CalibrationRecording | null>(next: Next): Next => {
    recording = next;
    if (next !== null && next.phase === "saved" && typeof next.take === "string") {
      kept[next.tool] = next.take;
      if (next.tool === "camera") keptCamera = { take: next.take, role: next.role, mode: next.mode, model: next.model ?? null };
    }
    return next;
  };
  become(initial);
  return {
    /** The recording as the next poll answers it; null answers 404, as before any take was started. */
    get recording() {
      return recording;
    },
    set recording(next: CalibrationRecording | null) {
      become(next);
    },
    /** The take each tool kept last, by tool: what a solve or a fit that names no take is of. */
    kept,
    /** The camera take kept last with what it was recorded for; null while none was kept. */
    get keptCamera() {
      return keptCamera;
    },
    start: vi.fn(async (_token: string, request: CalibrationRecordingRequest) => {
      if (active(recording)) throw new SettingsHttpError("a take is in progress", 409);
      return become<CalibrationRecording>(request.tool === "camera" ? { ...CAMERA_RECORDING_FIXTURE, role: request.role, mode: request.mode, elapsed_s: 0 } : { ...GLOVE_RECORDING_FIXTURE, elapsed_s: 0 });
    }),
    poll: vi.fn(async (_token: string, _signal: AbortSignal) => {
      if (recording === null) throw new SettingsHttpError("no calibration recording was started", 404);
      return recording;
    }),
    stop: vi.fn(async (_token: string) => {
      if (!active(recording)) throw new SettingsHttpError("nothing is being recorded", 409);
      return become<CalibrationRecording>({ ...recording, phase: "saved", take: SAVED_TAKE });
    }),
    cancel: vi.fn(async (_token: string) => {
      if (!active(recording)) throw new SettingsHttpError("nothing is being recorded", 409);
      return become<CalibrationRecording>({ ...recording, phase: "failed", problem: "cancelled" });
    }),
  } satisfies CalibrationRecorderBackend & { recording: CalibrationRecording | null; kept: Partial<Record<CalibrationRecording["tool"], string>>; keptCamera: KeptCameraTake | null };
}

/** What the fake backend answers an install or a picked frame asked of another solve than the one it holds. */
export const SOLVE_REPLACED = "another solve has taken this one's place";

/**
 * A headset calibration backend over an in-memory take and solve. A started solve runs until a test sets `job`.
 * With `namesKeptTake` its overview names the camera take kept last (`last_camera_take`), as a backend does that
 * remembers it; without, the overview shows only the calibration take recorded last. An install or a picked frame
 * asked of a solve by its id is refused as a conflict when the solve held has another.
 */
export function fakeHeadsetBackend(overview: Partial<CalibrationOverview> = {}, { namesKeptTake = false }: { namesKeptTake?: boolean } = {}) {
  const recorder = fakeRecorderBackend(overview.recording ?? null);
  let job: CameraJob = overview.camera_job ?? OVERVIEW_FIXTURE.camera_job;
  /** How many solves were started here, which names each of them. */
  let started = 0;
  /** Refuse a call made for a solve that is no longer the one held. */
  const holding = (solve: string) => {
    if (solve !== job.id) throw new SettingsHttpError(SOLVE_REPLACED, 409);
  };
  return {
    recorder,
    /** The live check, which a test starts from Set up. */
    check: fakeCheckBackend(),
    /** The solve as the next read answers it. */
    get job() {
      return job;
    },
    set job(next: CameraJob) {
      job = next;
    },
    loadOverview: vi.fn(
      async (_token: string, _signal: AbortSignal): Promise<CalibrationOverview> => ({
        ...OVERVIEW_FIXTURE,
        ...overview,
        recording: recorder.recording,
        camera_job: job,
        ...(namesKeptTake ? { last_camera_take: recorder.keptCamera } : {}),
      }),
    ),
    solve: vi.fn(async (_token: string, request: CameraSolveRequest) => {
      // As the backend does: a solve asked for without a take is of the camera take kept last, whatever was
      // recorded after it, and is refused when none was kept.
      const take = request.take ?? recorder.kept.camera ?? null;
      if (take === null) throw new SettingsHttpError("record a calibration take first", 404);
      started += 1;
      job = { state: "running", id: `started-${started}`, progress: 0, message: "Reading the take", role: request.role, mode: request.mode, model: request.model ?? null, take };
      return job;
    }),
    loadJob: vi.fn(async (_token: string, _signal: AbortSignal) => job),
    loadPick: vi.fn(async (_token: string, index: number, _signal: AbortSignal, solve: string) => {
      holding(solve);
      return new Blob([`frame ${index}`], { type: "image/jpeg" });
    }),
    install: vi.fn(async (_token: string, _operator: string, what: CalibrationPart[], solve: string): Promise<CameraJob> => {
      holding(solve);
      // As the backend does: the head camera's parts are written under their own file names.
      job = { ...job, installed: [...(job.installed ?? []), ...what.map((part) => `head_camera_${part}.json`)] };
      // Only this reply says what became of the recording batch; here none was open.
      return { ...job, recording_batch: { ended: false, new_batch_needed: false, note: null } };
    }),
  } satisfies HeadsetCalibrationBackend & { job: CameraJob };
}

/** Whether a role's calibration can be corrected with. */
function correctable(camera: RectificationCamera | undefined): camera is RectificationCamera {
  return camera !== undefined && camera.installed && camera.problems.length === 0;
}

/** Whether what is saved for a camera is what this run applies to it. */
function appliedAsSaved(plan: RectificationPlan | null, applied: RectificationApplied | null): boolean {
  const saved = plan !== null && plan.enabled ? plan : null;
  if (saved === null || applied === null) return saved === null && applied === null;
  const stated = (saved.K ?? null) !== null;
  if (stated !== (applied.explicit_K === true) || JSON.stringify([saved.output_size_wh, saved.oversample ?? 1]) !== JSON.stringify([applied.output_size_wh, applied.oversample ?? 1])) return false;
  // A stated matrix is the whole view: the balance and the scale took no part in it.
  return stated ? JSON.stringify(saved.K) === JSON.stringify(applied.K ?? null) : saved.balance === applied.balance && saved.fov_scale === applied.fov_scale;
}

/** What the fake planner warns of in a plan that is saved with borders allowed. */
export const BORDER_WARNING = "part of the corrected picture has no source pixel and stays empty";

/** Whether starting the capture stack again would change what is applied to a camera, as the backend decides it:
 * never for a camera the launcher does not bridge, nor for a switched-on choice it will not start with. */
function waitsForRestart(camera: RectificationCamera): boolean {
  const on = camera.plan !== null && camera.plan.enabled;
  if (camera.stream === null || (on && !correctable(camera))) return false;
  return !appliedAsSaved(camera.plan, camera.applied) || (camera.applied !== null && !camera.applied.calibration_matches);
}

/**
 * A rectification backend over an in-memory listing, which a test can also set directly. Like the planner, a
 * preview or a switched-on plan is refused for a role whose calibration cannot be corrected with, for an
 * oversample it does not take, and when borders are not allowed while the balance asks for more than the camera
 * supplies; a stated matrix is the whole view, so the balance is not looked at with one. A plan that is switched off is kept unplanned. A preview answers at the oversample asked for, and warns
 * of skipped detail below the oversample it suggests. A save keeps every role's plan, replaces a plan file that
 * could not be understood, clears a camera's refused plan, and answers as the backend does: which cameras'
 * choices wait for a restart, and what the planner warns of in each saved one. Nothing it saves is applied.
 * `files` answers with the calibration files the overview lists.
 */
export function fakeRectificationBackend(initial: RectificationListing = RECTIFICATION_FIXTURE) {
  let listing = initial;
  /** The planner's refusal of a geometry for a role, or null when it plans. */
  const refusalOf = (role: string, geometry: Pick<RectificationPlan, "balance" | "allow_border" | "oversample"> & { K?: number[][] | null }): string | null => {
    if (!correctable(listing.cameras.find((camera) => camera.role === role))) return UNUSABLE_REFUSAL;
    const oversample = geometry.oversample ?? 1;
    if (!Number.isInteger(oversample) || oversample < 1 || oversample > 8) return OVERSAMPLE_REFUSAL;
    if ((geometry.K ?? null) !== null) return null;
    return !geometry.allow_border && geometry.balance > 0.5 ? BORDER_REFUSAL : null;
  };
  return {
    /** The listing as the next read answers it. */
    get listing() {
      return listing;
    },
    set listing(next: RectificationListing) {
      listing = next;
    },
    list: vi.fn(async (_token: string, _signal: AbortSignal) => listing),
    files: vi.fn(async (_token: string, _signal: AbortSignal) => OVERVIEW_FIXTURE.files),
    preview: vi.fn(async (_token: string, request: RectificationPreviewRequest, _signal: AbortSignal): Promise<RectificationPreview> => {
      const refusal = refusalOf(request.role, request);
      if (refusal !== null) throw new SettingsHttpError(refusal, 409);
      const oversample = request.oversample ?? 1;
      const [width, height] = request.output_size_wh;
      // The corrected picture is the size asked for, and a plan with borders leaves some of it without a source
      // pixel. The correction is made at that size times the oversample, where each of its pixels covers less
      // of the source: from the suggested oversample on, none is skipped and nothing is warned of.
      return {
        ...RECTIFICATION_PREVIEW_FIXTURE,
        corrected_size_wh: request.output_size_wh,
        figures: {
          ...RECTIFICATION_PREVIEW_FIXTURE.figures,
          outside_share: request.allow_border ? 0.125 : 0,
          source_pixels_per_output_pixel: { centre: SOURCE_PIXELS.centre / oversample, worst: SOURCE_PIXELS.worst / oversample },
          // A stated matrix is the corrected camera's, as it was sent.
          ...(request.K ? { K: request.K, principal_point: [request.K[0][2], request.K[1][2]] as [number, number] } : {}),
          oversample,
          table_size_wh: [width * oversample, height * oversample],
          suggested_oversample: SUGGESTED_OVERSAMPLE,
        },
        warnings: oversample >= SUGGESTED_OVERSAMPLE ? [] : RECTIFICATION_PREVIEW_FIXTURE.warnings,
      };
    }),
    save: vi.fn(async (_token: string, change: RectificationPlanChange): Promise<RectificationListing> => {
      // Every switched-on entry is planned before anything is written, and a refusal names the role it is about.
      for (const [role, plan] of Object.entries(change.cameras)) {
        const refusal = plan === null || !plan.enabled ? null : refusalOf(role, plan);
        if (refusal !== null) throw new RectificationRefusal(refusal, 409, role);
      }
      const cameras = listing.cameras.map((camera) => {
        const plan = change.cameras[camera.role] ?? null;
        // What was refused of the plan saved before is gone with it: every entry saved now was planned.
        const saved = { ...camera, plan, plan_problem: null, applied: camera.applied === null ? null : { ...camera.applied, plan_matches: appliedAsSaved(plan, camera.applied) } };
        return { ...saved, restart_needed: waitsForRestart(saved), warnings: plan !== null && plan.enabled && plan.allow_border ? [BORDER_WARNING] : [] };
      });
      // The file is written whole, so one that could not be understood is sound again, and its note is gone.
      listing = { ...listing, cameras, restart_needed: cameras.some((camera) => camera.restart_needed), plan_file_usable: true, notes: listing.plan_file_usable ? listing.notes : [] };
      return listing;
    }),
  } satisfies RectificationBackend & { listing: RectificationListing };
}

/** What the live check knows once it has seen enough of a true calibration: every figure inside the grade's limits. */
export const CHECK_RECORD_FIXTURE: LiveCheckRecord = {
  phase: "checking",
  fixing: { views: 0, views_needed: 5 },
  judged: true,
  cannot_judge: null,
  error_px: 0.62,
  rms_px: 0.71,
  worst_px: 1.34,
  views: 24,
  views_needed: 10,
  head_turn_deg: 41.5,
  head_turn_needed_deg: 15,
  board_wander_m: 0.0012,
  pose_fit_px: 0.21,
  camera_offset_m: 0.0008,
  camera_offset_uncertainty_m: 0.0011,
  camera_lag_off_s: 0.002,
  limits: { board_wander_m: [0.005, 0.01], pose_fit_px: [1, 2], camera_offset_m: [0.005, 0.01], camera_lag_off_s: [0.01, 0.02] },
  enough: true,
  verdict: "excellent",
  no_verdict: null,
  notes: [],
  restarts: 0,
  hints: ["Enough has been seen: the verdict is below. Go on moving to keep watching it, or stop the check."],
};

/** A check that has just been started: nothing looked at yet. */
export const CHECK_FIXTURE: LiveCheckStatus = {
  phase: "checking",
  camera: "head_cam",
  corrected: false,
  elapsed_s: 0,
  available: true,
  unavailable_reason: null,
  video_room: false,
  waiting: null,
  check: null,
  preview: null,
  note: "The check reads the installed head_camera_intrinsics.json and head_camera_extrinsics.json. It records nothing and changes no file.",
};

/** The same check of a camera that arrives over the video room, as the backend answers while it joins the room. */
export const CHECK_IN_ROOM_FIXTURE: LiveCheckStatus = {
  ...CHECK_FIXTURE,
  video_room: true,
  waiting: "Joining the video room to see this camera.",
  note: `${CHECK_FIXTURE.note} While it runs the backend is in the video room to see this camera, as it is during a take, and it leaves when the check ends.`,
};

/** A live check that answers like the real one: started, then polled with whatever `status` holds, then stopped. */
export function fakeCheckBackend(first: LiveCheckStatus = CHECK_FIXTURE) {
  const state = { status: first };
  const backend = {
    /** What the next poll answers; a test replaces it to move the check on. */
    state,
    start: vi.fn(async (_token: string, _request: { board: BoardSpec }) => state.status),
    poll: vi.fn(async (_token: string, _signal: AbortSignal) => state.status),
    stop: vi.fn(async (_token: string): Promise<LiveCheckStatus> => ({ phase: "stopped", note: first.note })),
  };
  return backend satisfies CalibrationCheckBackend;
}
