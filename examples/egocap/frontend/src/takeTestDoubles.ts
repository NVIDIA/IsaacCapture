// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Bodies of the rectification tool's take routes for tests, as the backend sends them, and an in-memory backend
 * that answers like the real one: folders that are walked, a take that is described, frames that follow the
 * slider, and a corrected copy that is started, runs, and ends or is cancelled.
 */
import { vi } from "vitest";
import { SettingsHttpError } from "./settingsApi";
import type { CopyGeometry, CopyJob, CopyOptions, CopyOverview, CopyRequest, TakeDescription, TakeFrame, TakeFrameRequest, TakeListing, TakeView } from "./takeApi";
import type { TakeBackend } from "./TakeTools";

/** The session the fixture take lies in, as its folder is named under the recording output. */
export const TAKE_SESSION = "session_20261124-101500_abc123";
/** A kept take, relative to the recording output. */
export const TAKE_NAME = `${TAKE_SESSION}/episode_3`;
/** Where that take's corrected copy goes. */
export const COPY_NAME = `${TAKE_SESSION}_rectified/episode_3`;

/** The recording output: two sessions, the newer one listed second by the backend, which orders by name. */
export const TAKE_ROOT_FIXTURE: TakeListing = {
  path: "",
  entries: [
    { name: "session_20261123-090000_older1", take: false, mtime: 1795510800 },
    { name: TAKE_SESSION, take: false, mtime: 1795601700 },
  ],
};

/** One session: two kept takes and a folder the recorder never finished. */
export const TAKE_SESSION_FIXTURE: TakeListing = {
  path: TAKE_SESSION,
  entries: [
    { name: "episode_2", take: true, mtime: 1795601400 },
    { name: "episode_3", take: true, mtime: 1795601700 },
    { name: "episode_4", take: false, mtime: 1795601800 },
  ],
};

/** A take of two cameras recorded as received: the session froze the head camera's lens, stamped for it, and
 * nothing for the wrist camera, whose role is the one the station gives it now. */
export const TAKE_DESCRIPTION_FIXTURE: TakeDescription = {
  take: TAKE_NAME,
  cameras: [
    { camera: "head_cam", frames: 300, duration_s: 9.967, recorded: "as_received", recorded_note: null, role: "ego", role_told_by: "take" },
    { camera: "left_cam", frames: 150, duration_s: 9.933, recorded: "as_received", recorded_note: null, role: "wrist_left", role_told_by: "station" },
  ],
  lenses: {
    ego: { file: "head_camera_intrinsics.json", model: "fisheye", rms_px: 0.31, calibrated_at: "2026-11-24T10:15:00+00:00", camera: "head_cam" },
    wrist_left: null,
    wrist_right: null,
  },
  copy: { name: COPY_NAME, exists: false, problem: null },
};

/** A take whose head camera was recorded already corrected. */
export const CORRECTED_DESCRIPTION_FIXTURE: TakeDescription = {
  take: TAKE_NAME,
  cameras: [{ camera: "head_cam", frames: 300, duration_s: 9.967, recorded: "corrected", recorded_note: null, role: null, role_told_by: null }],
  lenses: { ego: { file: "head_camera_lens_intrinsics.json", model: "fisheye", rms_px: 0.31, calibrated_at: "2026-11-24T10:15:00+00:00", camera: "head_cam" }, wrist_left: null, wrist_right: null },
  copy: { name: COPY_NAME, exists: false, problem: null },
};

/** The sentence a frame of the fixture take is headed with. */
export const TAKE_HEADLINE = "Corrected with the calibration frozen in this take's session: head_camera_intrinsics.json (fisheye lens model, error 0.31 px, calibrated 2026-11-24 10:15).";
/** The sentence a frame of a take recorded already corrected is headed with. */
export const CORRECTED_HEADLINE =
  "This take was recorded already corrected, with a correction built from head_camera_intrinsics.json (fisheye lens model, error 0.31 px, calibrated 2026-11-24 10:15): the picture as recorded is the stored framing.";
/** Why two views of a take recorded corrected cannot be shown, as the backend words it. */
export const LENS_VIEW_NOT_KEPT = "this take was recorded already corrected: the picture the lens delivered was not kept, and it cannot be made from the corrected one";
/** Why a camera whose role the take's session holds no file for is shown only as recorded. */
export const NO_SESSION_LENS =
  "this take's session holds no left_wrist_camera_intrinsics.json, so the left wrist camera's picture is shown only as recorded; the station's current calibration is not used here, because it may not be the one the take was recorded under";
/** What the planner warns of in a stored framing that reduces the picture a lot. */
export const SHIMMER_WARNING = "one pass of the correction covers up to 2.6 source pixels a pixel: it skips detail there, so fine texture will shimmer; an oversample of 2 avoids it";

/** The three views of one frame of a take recorded as received. */
const AS_RECEIVED_VIEWS: Record<string, TakeView> = {
  recorded: { jpeg: "UkVDT1JERUQ=", size_wh: [960, 720] },
  corrected: { jpeg: "V0hPTEU=", size_wh: [480, 360], figures: { field_of_view_deg: [128.4, 101.2], outside_share: 0.118 }, outlined: true },
  stored: {
    jpeg: "U1RPUkVE",
    size_wh: [640, 480],
    figures: {
      outside_share: 0,
      field_of_view_deg: [96.4, 77.9],
      source_pixels_per_output_pixel: { centre: 1.31, worst: 1.74 },
      principal_point: [321.5, 238.2],
      K: [
        [285.2, 0, 321.5],
        [0, 285.2, 238.2],
        [0, 0, 1],
      ],
      oversample: 1,
      table_size_wh: [640, 480],
      suggested_oversample: 1,
    },
    warnings: [],
  },
};

/** Frame 0 of the fixture take's head camera, in all three views. */
export const TAKE_FRAME_FIXTURE: TakeFrame = {
  take: TAKE_NAME,
  camera: "head_cam",
  role: "ego",
  frame: 0,
  frames: 300,
  time_s: 0,
  duration_s: 9.967,
  fps: 30,
  recorded: "as_received",
  headline: TAKE_HEADLINE,
  calibration: TAKE_DESCRIPTION_FIXTURE.lenses.ego,
  views: AS_RECEIVED_VIEWS,
};

/** A frame of a take recorded already corrected: the picture as recorded is the stored framing. */
export const CORRECTED_FRAME_FIXTURE: TakeFrame = {
  ...TAKE_FRAME_FIXTURE,
  role: null,
  recorded: "corrected",
  headline: CORRECTED_HEADLINE,
  views: {
    recorded: { jpeg: "UkVDT1JERUQ=", size_wh: [640, 480] },
    corrected: { unavailable: LENS_VIEW_NOT_KEPT },
    stored: { jpeg: "UkVDT1JERUQ=", size_wh: [640, 480], same_as_recorded: true, problem: null, figures: { outside_share: 0, field_of_view_deg: [96.4, 77.9], oversample: 2, table_size_wh: [1280, 960] } },
  },
};

/** The picture a copy gets when nothing is chosen. */
export const DEFAULT_GEOMETRY_FIXTURE: CopyGeometry = { output_size_wh: [640, 480], balance: 0, fov_scale: 1, allow_border: false, K: null, oversample: null };

/** What a copy can be asked for on a computer that has ffmpeg. */
export const COPY_OPTIONS_FIXTURE: CopyOptions = {
  encoders: [
    { name: "opencv_mp4v", quality: null, problem: null },
    { name: "ffmpeg_h264", quality: { min: 1, max: 51, default: 12 }, problem: null },
    { name: "ffmpeg_h264_nvenc", quality: { min: 1, max: 51, default: 12 }, problem: null },
  ],
  encoder: "ffmpeg_h264",
  geometry: DEFAULT_GEOMETRY_FIXTURE,
};

/** No copy has been asked for since the backend started. */
export const COPY_IDLE_FIXTURE: CopyJob = { state: "idle" };

/** A copy part-way through its first camera. */
export const COPY_RUNNING_FIXTURE: CopyJob = {
  state: "running",
  id: "c0ffee0123456789",
  take: TAKE_NAME,
  cameras: { head_cam: "ego" },
  encoder: "ffmpeg_h264",
  quality: 12,
  progress: 0.4,
  message: "Writing head_cam: frame 120 of 300",
  paused: false,
};

/** The same copy, held while a take is being recorded. */
export const COPY_PAUSED_FIXTURE: CopyJob = {
  ...COPY_RUNNING_FIXTURE,
  paused: true,
  message: "Paused while a take is being recorded: writing a copy would take the processor the recorder needs. It goes on when the take has ended.",
};

/** A copy that was written: the head camera with the take's own calibration, the wrist camera left out. */
export const COPY_DONE_FIXTURE: CopyJob = {
  ...COPY_RUNNING_FIXTURE,
  state: "done",
  cameras: { head_cam: "ego", left_cam: "wrist_left" },
  progress: 1,
  message: "Written",
  result: {
    copy: COPY_NAME,
    encoder: "ffmpeg_h264",
    quality: 12,
    cameras: [
      {
        camera: "head_cam",
        role: "ego",
        rectified: true,
        frames: 300,
        source_size_wh: [960, 720],
        size_wh: [640, 480],
        field_of_view_deg: [96.4, 77.9],
        calibration_file: "head_camera_intrinsics.json",
        calibration_source: "session",
        notes: ["the station's head_camera_intrinsics.json is another calibration by now; the take's own was used"],
      },
      { camera: "left_cam", role: "wrist_left", rectified: false, reason: "neither the take's session nor the station holds left_wrist_camera_intrinsics.json" },
    ],
  },
};

/** A copy the library refused. */
export const COPY_FAILED_FIXTURE: CopyJob = { ...COPY_RUNNING_FIXTURE, state: "failed", progress: 0, message: "episode_3 already exists; a rectified episode is never replaced", error: "episode_3 already exists; a rectified episode is never replaced" };

/** A copy that was cancelled. */
export const COPY_CANCELLED_FIXTURE: CopyJob = { ...COPY_RUNNING_FIXTURE, state: "cancelled", message: "Cancelled. Nothing was written." };

/** What the backend says on a station that left the browsing of its recordings switched off. */
export const BROWSING_OFF_FIXTURE = "recordings cannot be browsed on this station; whoever looks after it turns that on by setting EGOCAP_RECORDINGS_ENABLED=1 where the backend is started";

/** What the fake backend holds, for a test to change between requests. */
export interface FakeTakeState {
  /** The folders listed, by the path they are under. */
  listings: Record<string, TakeListing>;
  /** What the take holds. */
  description: TakeDescription;
  /** The frame every request is answered from, with the frame's number and time filled in. */
  frame: TakeFrame;
  /** The copy the backend holds. */
  job: CopyJob;
  /** What a copy can be asked for. */
  options: CopyOptions;
  /** Why the station's recordings may not be browsed, as the backend says it; null where they may. */
  browsingOff: string | null;
}

/** A backend that answers the take tools from memory. Its `state` is what the next request is answered from. */
export function fakeTakeBackend(initial: Partial<FakeTakeState> = {}) {
  const state: FakeTakeState = {
    listings: { "": TAKE_ROOT_FIXTURE, [TAKE_SESSION]: TAKE_SESSION_FIXTURE },
    description: TAKE_DESCRIPTION_FIXTURE,
    frame: TAKE_FRAME_FIXTURE,
    job: COPY_IDLE_FIXTURE,
    options: COPY_OPTIONS_FIXTURE,
    browsingOff: null,
    ...initial,
  };
  /** The copy and its options as every copy route answers. */
  const overview = (): CopyOverview => ({ job: state.job, options: state.options, browsing_off: state.browsingOff });
  /** Refuse, as the backend does, what a station that does not let its recordings be browsed does not do. */
  const heldToTheSwitch = () => {
    if (state.browsingOff !== null) throw new SettingsHttpError(state.browsingOff, 403);
  };
  return {
    state,
    takes: vi.fn(async (_token: string, path: string, _signal: AbortSignal): Promise<TakeListing> => {
      heldToTheSwitch();
      const listing = state.listings[path];
      if (listing === undefined) throw new SettingsHttpError("that folder is not in the recording output", 404);
      return listing;
    }),
    take: vi.fn(async (_token: string, _take: string, _signal: AbortSignal): Promise<TakeDescription> => {
      heldToTheSwitch();
      return state.description;
    }),
    frame: vi.fn(async (_token: string, request: TakeFrameRequest, _signal: AbortSignal): Promise<TakeFrame> => {
      heldToTheSwitch();
      const camera = state.description.cameras.find((row) => row.camera === request.camera);
      const frames = camera?.frames ?? state.frame.frames;
      if (request.frame >= frames) throw new SettingsHttpError(`frame must be from 0 to ${frames - 1}: the take holds ${frames} frames`, 400);
      // Only the views asked for are sent, each as the fixture holds it.
      const views = Object.fromEntries(request.views.filter((name) => name in state.frame.views).map((name) => [name, state.frame.views[name]]));
      return { ...state.frame, take: request.take, camera: request.camera, role: request.role, frame: request.frame, frames, time_s: request.frame / state.frame.fps, views };
    }),
    copy: vi.fn(async (_token: string, _signal: AbortSignal): Promise<CopyOverview> => overview()),
    startCopy: vi.fn(async (_token: string, request: CopyRequest): Promise<CopyOverview> => {
      heldToTheSwitch();
      if (state.job.state === "running") throw new SettingsHttpError("a corrected copy is already being written; wait for it, or cancel it", 409);
      state.job = { ...COPY_RUNNING_FIXTURE, take: request.take, cameras: request.cameras, encoder: request.encoder, quality: request.quality, progress: 0, message: "Reading the take" };
      return overview();
    }),
    cancelCopy: vi.fn(async (_token: string): Promise<CopyOverview> => {
      if (state.job.state !== "running") throw new SettingsHttpError("no corrected copy is being written", 409);
      state.job = { ...state.job, message: "Stopping" };
      return overview();
    }),
  } satisfies TakeBackend & { state: FakeTakeState };
}
