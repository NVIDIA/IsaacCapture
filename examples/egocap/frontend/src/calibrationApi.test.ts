// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The calibration calls: what each sends, how long it may take, the backend's own reason on a refusal, and a body of the wrong shape. */
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  InstallRefusal,
  RectificationRefusal,
  cancelCalibrationRecording,
  fetchCalibrationFiles,
  fetchCalibrationOverview,
  fetchCalibrationRecording,
  fetchCameraJob,
  fetchPickedFrame,
  fetchRectification,
  installCameraCalibration,
  jpegDataUrl,
  missingControlToken,
  missingCredentials,
  previewRectification,
  reasonSentence,
  saveRectificationPlans,
  fetchCalibrationCheck,
  parseLiveCheck,
  startCalibrationCheck,
  startCalibrationRecording,
  startCameraSolve,
  stopCalibrationCheck,
  stopCalibrationRecording,
  whenCalibrated,
} from "./calibrationApi";
import {
  BOARD_FIXTURE,
  BORDER_REFUSAL,
  CAMERA_RECORDING_FIXTURE,
  CHECK_FIXTURE,
  CHECK_RECORD_FIXTURE,
  FISHEYE_INTRINSICS_FIXTURE,
  GLOVE_RECORDING_FIXTURE,
  HEAD_APPLIED_FIXTURE,
  HEAD_PLAN_FIXTURE,
  JOB_DONE_FIXTURE,
  SOLVE_ID_FIXTURE,
  JOB_FAILED_FIXTURE,
  JOB_RUNNING_FIXTURE,
  OVERVIEW_FIXTURE,
  RECTIFICATION_FIXTURE,
  RECTIFICATION_PREVIEW_FIXTURE,
  SAVED_TAKE,
} from "./calibrationTestDoubles";
import { knownLensModel, lensModelName, type CameraSolveRequest, type RectificationPlanChange, type RectificationPreviewRequest } from "./calibrationTypes";
import { NO_ANSWER } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

/** A backend that accepts every request and never answers; the request ends only by being aborted. */
function stubSilentFetch() {
  const fn = vi.fn((_url: string, init?: RequestInit) => new Promise<Response>((_resolve, reject) => init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")))));
  vi.stubGlobal("fetch", fn);
  return fn;
}

const READ = { signal: expect.any(AbortSignal), headers: { "X-Control-Token": "tok" } };
/** What a change is sent with: the credential, the JSON type and the body. */
const change = (body: unknown, method = "POST") => ({ method, signal: expect.any(AbortSignal), headers: { "content-type": "application/json", "X-Control-Token": "tok" }, body: JSON.stringify(body) });

/** The head camera's saved geometry as a preview is asked for it. */
const PREVIEW_REQUEST: RectificationPreviewRequest = { role: "ego", output_size_wh: [1920, 1440], balance: 0.25, fov_scale: 1, allow_border: false, K: null, oversample: 1 };
/** Every role's plan as a save sends it: the head camera corrected, the wrist cameras not. */
const PLAN_CHANGE: RectificationPlanChange = { cameras: { ego: HEAD_PLAN_FIXTURE, wrist_left: null, wrist_right: null } };

describe("the calibration overview", () => {
  it("is read with the control token", async () => {
    const fn = stubFetch(200, OVERVIEW_FIXTURE);
    await expect(fetchCalibrationOverview("tok")).resolves.toEqual(OVERVIEW_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration", READ);
  });

  it("carries a recording and a solve in progress, so a dialog can resume them", async () => {
    stubFetch(200, { ...OVERVIEW_FIXTURE, recording: CAMERA_RECORDING_FIXTURE, camera_job: JOB_RUNNING_FIXTURE });
    const overview = await fetchCalibrationOverview("tok");
    expect(overview.recording?.phase).toBe("recording");
    expect(overview.camera_job.state).toBe("running");
  });

  it("reads a missing recording as none", async () => {
    const { recording: _recording, ...withoutRecording } = OVERVIEW_FIXTURE;
    stubFetch(200, withoutRecording);
    expect((await fetchCalibrationOverview("tok")).recording).toBeNull();
  });

  it("carries each camera's default lens model, whether its video is being corrected and whether a rectification change waits for it", async () => {
    stubFetch(200, { ...OVERVIEW_FIXTURE, cameras: [{ ...OVERVIEW_FIXTURE.cameras[0], default_model: "fisheye", rectified: true, rectification_waits: true }], rectification: { restart_needed: true } });
    const overview = await fetchCalibrationOverview("tok");
    const [head] = overview.cameras;
    expect([head.default_model, head.rectified, head.rectification_waits, overview.rectification?.restart_needed]).toEqual(["fisheye", true, true, true]);
  });

  it("carries a camera whose correction is not known as neither corrected nor not, with the backend's notes on the run and a file's problem", async () => {
    const note = "The launcher's report of this run's camera streams could not be read, so what this run applies to each camera is unknown and no take is recorded. Start the capture stack again.";
    const made = "head_camera_extrinsics.json was made with another tracking source or another tool: calibrate again";
    stubFetch(200, {
      ...OVERVIEW_FIXTURE,
      files: OVERVIEW_FIXTURE.files.map((file) => (file.name === "head_camera_extrinsics.json" ? { ...file, problem: made } : file)),
      cameras: OVERVIEW_FIXTURE.cameras.map((camera) => ({ ...camera, rectified: null })),
      rectification: { restart_needed: false, streams_reported: false, notes: [note] },
    });
    const overview = await fetchCalibrationOverview("tok");
    // Null is kept as null: read as false it would say the camera's video is not corrected.
    expect(overview.cameras.map((camera) => camera.rectified)).toEqual([null, null, null]);
    expect(overview.rectification).toEqual({ restart_needed: false, streams_reported: false, notes: [note] });
    expect(overview.files.map((file) => file.problem)).toEqual([undefined, made, undefined, undefined, undefined]);
  });

  it("takes an overview that says none of that, and one that names the camera take kept last", async () => {
    const { rectification: _rectification, ...older } = { ...OVERVIEW_FIXTURE, cameras: [{ role: "ego", camera: "head_cam", live: true, intrinsics_file: "head_camera_intrinsics.json" }] };
    stubFetch(200, older);
    const overview = await fetchCalibrationOverview("tok");
    expect([overview.cameras[0].default_model, overview.cameras[0].rectified, overview.cameras[0].rectification_waits, overview.rectification, overview.last_camera_take]).toEqual([undefined, undefined, undefined, undefined, undefined]);
    const kept = { take: SAVED_TAKE, role: "wrist_left", mode: "intrinsic", model: "fisheye" };
    stubFetch(200, { ...OVERVIEW_FIXTURE, last_camera_take: kept });
    expect((await fetchCalibrationOverview("tok")).last_camera_take).toEqual(kept);
    stubFetch(200, { ...OVERVIEW_FIXTURE, last_camera_take: null });
    expect((await fetchCalibrationOverview("tok")).last_camera_take).toBeNull();
  });

  it("hands the rectification tool the calibration files alone, whatever else the overview holds", async () => {
    const fn = stubFetch(200, { files: OVERVIEW_FIXTURE.files, camera_job: { state: "a state this page does not know" } });
    await expect(fetchCalibrationFiles("tok")).resolves.toEqual(OVERVIEW_FIXTURE.files);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration", READ);
    for (const body of [null, {}, { files: {} }, { files: [{ present: true }] }]) {
      stubFetch(200, body);
      await expect(fetchCalibrationFiles("tok")).rejects.toThrow(SettingsParseError);
    }
  });

  it("rejects an overview of the wrong shape", async () => {
    const bodies = [
      null,
      { ...OVERVIEW_FIXTURE, files: {} },
      { ...OVERVIEW_FIXTURE, files: [{ present: true }] },
      { ...OVERVIEW_FIXTURE, cameras: [null] },
      { ...OVERVIEW_FIXTURE, cameras: [{ camera: "head_cam" }] },
      { ...OVERVIEW_FIXTURE, board: { ...BOARD_FIXTURE, charuco_squares: [14] } },
      { ...OVERVIEW_FIXTURE, board: { ...BOARD_FIXTURE, square_length_m: "0.04" } },
      { ...OVERVIEW_FIXTURE, board: { ...BOARD_FIXTURE, aruco_dict: 5 } },
      { ...OVERVIEW_FIXTURE, camera_job: { state: "solving" } },
      { ...OVERVIEW_FIXTURE, camera_job: undefined },
      { ...OVERVIEW_FIXTURE, recording: { ...CAMERA_RECORDING_FIXTURE, phase: "paused" } },
    ];
    for (const body of bodies) {
      stubFetch(200, body);
      await expect(fetchCalibrationOverview("tok")).rejects.toThrow(SettingsParseError);
    }
  });
});

describe("the calibration recording", () => {
  it("starts a camera take with the role, the mode, the board in meters and the operator", async () => {
    const fn = stubFetch(200, CAMERA_RECORDING_FIXTURE);
    const request = { tool: "camera", role: "ego", mode: "both", board: BOARD_FIXTURE, operator: "alex" } as const;
    await expect(startCalibrationRecording("tok", request)).resolves.toEqual(CAMERA_RECORDING_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/recording", change(request));
  });

  it("names the lens model a camera take is for, or leaves it to the backend with null", async () => {
    const fn = stubFetch(200, CAMERA_RECORDING_FIXTURE);
    for (const model of ["fisheye", "pinhole", null] as const) {
      const request = { tool: "camera", role: "ego", mode: "both", board: BOARD_FIXTURE, operator: "alex", model } as const;
      await startCalibrationRecording("tok", request);
      expect(JSON.parse(fn.mock.lastCall?.[1]?.body as string).model).toBe(model);
    }
  });

  it("starts a glove take with the operator alone", async () => {
    const fn = stubFetch(200, GLOVE_RECORDING_FIXTURE);
    await expect(startCalibrationRecording("tok", { tool: "glove", operator: "alex" })).resolves.toEqual(GLOVE_RECORDING_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/recording", change({ tool: "glove", operator: "alex" }));
  });

  it("is polled with the control token", async () => {
    const fn = stubFetch(200, CAMERA_RECORDING_FIXTURE);
    await expect(fetchCalibrationRecording("tok", new AbortController().signal)).resolves.toEqual(CAMERA_RECORDING_FIXTURE);
    // The signal sent is the time bound's own; that the caller's reaches it is shown by abandoning a read.
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/recording", READ);
  });

  it("names the live picture the page holds when it is polled with one, so that it is not sent again", async () => {
    const named = { ...CAMERA_RECORDING_FIXTURE, preview: { width: 960, height: 540, seq: "20261124_101500 e7:12" } };
    const fn = stubFetch(200, named);
    // An answer that names the picture without its JPEG is read as it is: the recorder keeps the picture it holds.
    await expect(fetchCalibrationRecording("tok", new AbortController().signal, "20261124_101500 e7:12")).resolves.toEqual(named);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/recording?have=20261124_101500%20e7%3A12", READ);
  });

  it("is stopped and kept, or discarded, with an empty body", async () => {
    const saved = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: SAVED_TAKE };
    const fn = stubFetch(200, saved);
    await expect(stopCalibrationRecording("tok")).resolves.toEqual(saved);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/recording/stop", change({}));
    const discarded = { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "cancelled" };
    stubFetch(200, discarded);
    await expect(cancelCalibrationRecording("tok")).resolves.toEqual(discarded);
    expect(vi.mocked(fetch)).toHaveBeenLastCalledWith("/api/calibration/recording/cancel", change({}));
  });

  it("says with a 404 that no recording was started, and with the backend's reason why one cannot start", async () => {
    stubFetch(404, { detail: "no calibration recording was started" });
    await expect(fetchCalibrationRecording("tok")).rejects.toMatchObject({ message: "no calibration recording was started", status: 404 });
    stubFetch(409, { detail: "station setup holds a take: Left wrist: cam_left: no recent frame" });
    await expect(startCalibrationRecording("tok", { tool: "glove", operator: "alex" })).rejects.toThrow(new SettingsHttpError("station setup holds a take: Left wrist: cam_left: no recent frame", 409));
    stubFetch(403, { detail: "control token rejected" });
    await expect(stopCalibrationRecording("bad")).rejects.toMatchObject({ message: "control token rejected", status: 403 });
  });

  it("takes a guide that carries only its verdict and hints, whatever else the tool sends", async () => {
    const bare = { ...GLOVE_RECORDING_FIXTURE, guide: { available: false, unavailable_reason: "no live picture of head_cam", ready: false, hints: [] }, preview: null };
    stubFetch(200, bare);
    await expect(fetchCalibrationRecording("tok")).resolves.toEqual(bare);
  });

  it("rejects a recording of the wrong shape", async () => {
    const { guide } = CAMERA_RECORDING_FIXTURE;
    const bodies = [
      null,
      { ...CAMERA_RECORDING_FIXTURE, tool: "lens" },
      { ...CAMERA_RECORDING_FIXTURE, phase: "paused" },
      { ...CAMERA_RECORDING_FIXTURE, elapsed_s: "12" },
      { ...CAMERA_RECORDING_FIXTURE, guide: null },
      { ...CAMERA_RECORDING_FIXTURE, guide: { ...guide, available: "yes" } },
      { ...CAMERA_RECORDING_FIXTURE, guide: { ...guide, ready: undefined } },
      { ...CAMERA_RECORDING_FIXTURE, guide: { ...guide, hints: "tilt the board" } },
      { ...CAMERA_RECORDING_FIXTURE, guide: { ...guide, hints: [{ text: "tilt the board" }] } },
    ];
    for (const body of bodies) {
      stubFetch(200, body);
      await expect(fetchCalibrationRecording("tok")).rejects.toThrow(SettingsParseError);
    }
  });
});

describe("the camera solve", () => {
  it("is started for a take, a role, a mode and a board, and answers with the job", async () => {
    const fn = stubFetch(200, JOB_RUNNING_FIXTURE);
    const request = { role: "ego", mode: "both", take: SAVED_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE } as const;
    // The page has no control to state the lag, so its request type cannot carry one: the solve finds it.
    // @ts-expect-error -- a stated lag is not a request this page can make
    const stated: CameraSolveRequest = { ...request, camera_latency_ms: 40 };
    expect(stated.camera_latency_ms).toBe(40);
    await expect(startCameraSolve("tok", request)).resolves.toEqual(JOB_RUNNING_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/camera/solve", change(request));
  });

  it("names the lens model to solve, or leaves it to the backend with null", async () => {
    const fn = stubFetch(200, JOB_RUNNING_FIXTURE);
    for (const model of ["fisheye", "pinhole", null] as const) {
      await startCameraSolve("tok", { role: "ego", mode: "intrinsic", take: SAVED_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model });
      expect(JSON.parse(fn.mock.lastCall?.[1]?.body as string).model).toBe(model);
    }
  });

  it("shows a refusal to calibrate a camera whose video is being corrected as the backend worded it", async () => {
    const refusal = "this camera's video is being corrected; start the capture stack without rectification to calibrate its lens";
    stubFetch(409, { detail: refusal });
    await expect(startCameraSolve("tok", { role: "ego", mode: "both", take: null, camera_latency_ms: null, board: BOARD_FIXTURE, model: "fisheye" })).rejects.toMatchObject({ message: refusal, status: 409 });
    await expect(startCalibrationRecording("tok", { tool: "camera", role: "ego", mode: "intrinsic", board: BOARD_FIXTURE, operator: "alex", model: "fisheye" })).rejects.toMatchObject({ message: refusal, status: 409 });
  });

  it("takes a fisheye result: the model, four coefficients, and how far out the lens was seen", async () => {
    const fisheye = { ...JOB_DONE_FIXTURE, model: "fisheye", result: { ...JOB_DONE_FIXTURE.result, intrinsics: FISHEYE_INTRINSICS_FIXTURE } };
    stubFetch(200, fisheye);
    const job = await fetchCameraJob("tok");
    expect([job.model, job.result?.intrinsics?.model, job.result?.intrinsics?.dist_coeffs?.length, job.result?.intrinsics?.field_angle_deg]).toEqual(["fisheye", "fisheye", 4, { seen: 58.3, picture_corner: 66.1 }]);
    // The fixtures say nothing of the figure the fisheye solve has no use for.
    expect(Object.keys(JOB_DONE_FIXTURE.result?.intrinsics ?? {})).not.toContain("max_usable_alpha");
  });

  it("is polled with the control token, in every state", async () => {
    for (const job of [{ state: "idle" }, JOB_RUNNING_FIXTURE, JOB_DONE_FIXTURE, JOB_FAILED_FIXTURE]) {
      const fn = stubFetch(200, job);
      await expect(fetchCameraJob("tok")).resolves.toEqual(job);
      expect(fn).toHaveBeenLastCalledWith("/api/calibration/camera/job", READ);
    }
  });

  it("takes no solve without a name: an install and a picked frame are asked of a solve by it", async () => {
    for (const job of [JOB_RUNNING_FIXTURE, JOB_DONE_FIXTURE, JOB_FAILED_FIXTURE]) {
      const { id: _name, ...unnamed } = job;
      stubFetch(200, unnamed);
      await expect(fetchCameraJob("tok")).rejects.toThrow("calibration job is malformed");
      stubFetch(200, { ...job, id: 7 });
      await expect(fetchCameraJob("tok")).rejects.toThrow("calibration job is malformed");
    }
    // Only the job of a backend that holds no solve has none.
    stubFetch(200, { state: "idle" });
    await expect(fetchCameraJob("tok")).resolves.toEqual({ state: "idle" });
  });

  it("takes a result whose mode solved one part only", async () => {
    const intrinsicsOnly = { ...JOB_DONE_FIXTURE, mode: "intrinsic", result: { ...JOB_DONE_FIXTURE.result, extrinsics: null, grade: { ...JOB_DONE_FIXTURE.result?.grade, extrinsics: null } } };
    stubFetch(200, intrinsicsOnly);
    await expect(fetchCameraJob("tok")).resolves.toEqual(intrinsicsOnly);
  });

  it("installs the named parts for an operator and answers with the files installed", async () => {
    const installed = { ...JOB_DONE_FIXTURE, installed: ["head_camera_intrinsics.json", "head_camera_extrinsics.json"] };
    const fn = stubFetch(200, installed);
    await expect(installCameraCalibration("tok", "alex", ["intrinsics", "extrinsics"], SOLVE_ID_FIXTURE)).resolves.toEqual(installed);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/camera/install", change({ operator: "alex", what: ["intrinsics", "extrinsics"], solve: SOLVE_ID_FIXTURE }));
  });

  it("names the solve an install and a picked frame are meant for, when given its id", async () => {
    const fn = stubFetch(200, { ...JOB_DONE_FIXTURE, id: "solve-7" });
    expect((await installCameraCalibration("tok", "alex", ["intrinsics"], "solve-7")).id).toBe("solve-7");
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/camera/install", change({ operator: "alex", what: ["intrinsics"], solve: "solve-7" }));
    const picture = vi.fn(async (_url: string, _init?: RequestInit) => new Response(new TextEncoder().encode("jpeg bytes"), { status: 200, headers: { "content-type": "image/jpeg" } }));
    vi.stubGlobal("fetch", picture);
    await fetchPickedFrame("tok", 2, undefined, "solve 7&8");
    expect(picture).toHaveBeenLastCalledWith("/api/calibration/camera/job/picks/2?solve=solve%207%268", READ);
    // What a backend that holds another solve by then answers: a conflict, in its own words.
    stubFetch(409, { detail: "another solve has taken this one's place" });
    await expect(installCameraCalibration("tok", "alex", ["intrinsics"], "solve-7")).rejects.toMatchObject({ message: "another solve has taken this one's place", status: 409 });
    await expect(fetchPickedFrame("tok", 2, undefined, "solve-7")).rejects.toMatchObject({ status: 409 });
  });

  it("carries what an install did about the recording batch that was open", async () => {
    const note = "A new batch was started, so the takes recorded from now on carry this calibration.";
    stubFetch(200, { ...JOB_DONE_FIXTURE, installed: ["head_camera_intrinsics.json"], recording_batch: { ended: true, new_batch_needed: false, note } });
    const reply = await installCameraCalibration("tok", "alex", ["intrinsics"], SOLVE_ID_FIXTURE);
    expect([reply.recording_batch?.ended, reply.recording_batch?.new_batch_needed, reply.recording_batch?.note]).toEqual([true, false, note]);
  });

  it("surfaces why a solve cannot start or a part cannot be installed, with the status", async () => {
    stubFetch(409, { detail: "a solve is already running" });
    await expect(startCameraSolve("tok", { role: "ego", mode: "both", take: null, camera_latency_ms: null, board: BOARD_FIXTURE })).rejects.toMatchObject({ message: "a solve is already running", status: 409 });
    stubFetch(409, { detail: "Intrinsics are installed only when excellent, and this solve is acceptable at 0.72 px." });
    await expect(installCameraCalibration("tok", "alex", ["intrinsics"], SOLVE_ID_FIXTURE)).rejects.toThrow("Intrinsics are installed only when excellent, and this solve is acceptable at 0.72 px.");
    vi.stubGlobal("fetch", vi.fn(async () => new Response("gateway down", { status: 502 })));
    await expect(fetchCameraJob("tok")).rejects.toThrow(new SettingsHttpError("HTTP 502", 502));
  });

  it("carries what a refused install wrote before it failed; what became of the recording batch is in its sentence", async () => {
    const batch = { ended: true, new_batch_needed: false, note: "A new batch was started, so the takes recorded from now on carry this calibration." };
    const detail = `the calibration could not be written; head_camera_intrinsics.json was installed before that. ${batch.note}`;
    stubFetch(503, { detail, installed: ["head_camera_intrinsics.json"], recording_batch: batch });
    const partly = await installCameraCalibration("tok", "alex", ["extrinsics"], SOLVE_ID_FIXTURE).catch((error: unknown) => error);
    expect(partly).toBeInstanceOf(InstallRefusal);
    expect(partly).toMatchObject({ message: detail, status: 503, installed: ["head_camera_intrinsics.json"] });
    // The page shows the sentence, which says what became of the batch: the refusal carries no second copy of it.
    expect(partly).not.toHaveProperty("recordingBatch");
    // A refusal that wrote nothing names no file, and neither does one whose body is not what is expected.
    stubFetch(409, { detail: "this solve is already being installed" });
    await expect(installCameraCalibration("tok", "alex", ["intrinsics"], SOLVE_ID_FIXTURE)).rejects.toMatchObject({ status: 409, installed: null });
    stubFetch(503, { detail: "the calibration could not be written", installed: "head_camera_intrinsics.json", recording_batch: "ended" });
    await expect(installCameraCalibration("tok", "alex", ["intrinsics"], SOLVE_ID_FIXTURE)).rejects.toMatchObject({ status: 503, installed: null });
    vi.stubGlobal("fetch", vi.fn(async () => new Response("gateway down", { status: 502 })));
    await expect(installCameraCalibration("tok", "alex", ["intrinsics"], SOLVE_ID_FIXTURE)).rejects.toMatchObject({ message: "HTTP 502", status: 502, installed: null });
  });

  it("rejects a job of the wrong shape, and a finished one without the grade the result is built around", async () => {
    const { result } = JOB_DONE_FIXTURE;
    const bodies = [
      null,
      { state: "solving" },
      { ...JOB_DONE_FIXTURE, result: undefined },
      { ...JOB_DONE_FIXTURE, result: { ...result, grade: null } },
      { ...JOB_DONE_FIXTURE, result: { ...result, grade: { ...result?.grade, feedback: "none" } } },
      { ...JOB_DONE_FIXTURE, result: { ...result, install: null } },
      { ...JOB_DONE_FIXTURE, result: { ...result, picks: undefined } },
    ];
    for (const body of bodies) {
      stubFetch(200, body);
      await expect(fetchCameraJob("tok")).rejects.toThrow(SettingsParseError);
    }
  });

  it("fetches a picked frame with the control token and returns the picture as a blob", async () => {
    const fn = vi.fn(async (_url: string, _init?: RequestInit) => new Response(new TextEncoder().encode("jpeg bytes"), { status: 200, headers: { "content-type": "image/jpeg" } }));
    vi.stubGlobal("fetch", fn);
    const picture = await fetchPickedFrame("tok", 7, undefined, SOLVE_ID_FIXTURE);
    expect(picture.type).toBe("image/jpeg");
    expect(await picture.text()).toBe("jpeg bytes");
    expect(fn).toHaveBeenLastCalledWith(`/api/calibration/camera/job/picks/7?solve=${SOLVE_ID_FIXTURE}`, READ);
  });

  it("says a picked frame is not there with the backend's reason", async () => {
    stubFetch(404, { detail: "no such picked frame" });
    await expect(fetchPickedFrame("tok", 99, undefined, SOLVE_ID_FIXTURE)).rejects.toMatchObject({ message: "no such picked frame", status: 404 });
  });
});

describe("the rectification tool's calls", () => {
  it("lists every camera role with the control token", async () => {
    const fn = stubFetch(200, RECTIFICATION_FIXTURE);
    await expect(fetchRectification("tok")).resolves.toEqual(RECTIFICATION_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/rectification", READ);
  });

  it("reads a role with nothing saved, applied or streamed as one with none, and a listing that does not say so as needing no restart", async () => {
    stubFetch(200, { cameras: [{ role: "ego", problems: [] }] });
    await expect(fetchRectification("tok")).resolves.toEqual({
      cameras: [{ role: "ego", camera: null, intrinsics_file: "", installed: false, model: null, problems: [], plan: null, applied: null, stream: null, preview_source: null, plan_problem: null, restart_needed: false, warnings: [] }],
      restart_needed: false,
      // What is not said is read the way that promises least: no note, a sound plan file, no report of the streams.
      notes: [],
      plan_file_usable: true,
      streams_reported: false,
    });
    stubFetch(200, { ...RECTIFICATION_FIXTURE, restart_needed: true });
    expect((await fetchRectification("tok")).restart_needed).toBe(true);
  });

  it("carries the notes on the station, whether the plan file and the launcher's report were read, and each camera's wait and warnings", async () => {
    const [head, left, right] = RECTIFICATION_FIXTURE.cameras;
    const notes = ["The saved rectification choices are not used: plan.json is not valid JSON. Saving from this tool replaces the file with what its controls show."];
    const warning = "one pixel of the corrected picture covers up to 2.4 source pixels";
    stubFetch(200, { ...RECTIFICATION_FIXTURE, cameras: [{ ...head, restart_needed: true, warnings: [warning] }, left, right], restart_needed: true, notes, plan_file_usable: false, streams_reported: true });
    const listing = await fetchRectification("tok");
    expect([listing.notes, listing.plan_file_usable, listing.streams_reported]).toEqual([notes, false, true]);
    expect(listing.cameras.map((camera) => [camera.restart_needed, camera.warnings])).toEqual([
      [true, [warning]],
      [false, []],
      [false, []],
    ]);
    // Text the page lists without looking is never anything but text.
    stubFetch(200, { ...RECTIFICATION_FIXTURE, cameras: [{ ...head, warnings: "none", restart_needed: "yes" }], notes: [3], plan_file_usable: null, streams_reported: "yes" });
    const odd = await fetchRectification("tok");
    expect([odd.notes, odd.plan_file_usable, odd.streams_reported, odd.cameras[0].warnings, odd.cameras[0].restart_needed]).toEqual([[], true, false, [], false]);
  });

  it("carries whether the correction this run applies was a stated camera matrix, with the matrix when the backend can carry it", async () => {
    const [head, left, right] = RECTIFICATION_FIXTURE.cameras;
    const K = [
      [812.5, 0, 960],
      [0, 806.25, 720],
      [0, 0, 1],
    ];
    // As the backend sends a stated view: no balance and no scale, the matrix in their place.
    stubFetch(200, { ...RECTIFICATION_FIXTURE, cameras: [{ ...head, applied: { ...HEAD_APPLIED_FIXTURE, balance: null, fov_scale: null, explicit_K: true, K } }, left, right] });
    const stated = (await fetchRectification("tok")).cameras[0].applied;
    expect([stated?.explicit_K, stated?.K, stated?.balance, stated?.fov_scale]).toEqual([true, K, null, null]);
    stubFetch(200, { ...RECTIFICATION_FIXTURE, cameras: [{ ...head, applied: { ...HEAD_APPLIED_FIXTURE, explicit_K: false, K: null } }, left, right] });
    const fitted = (await fetchRectification("tok")).cameras[0].applied;
    expect([fitted?.explicit_K, fitted?.K, fitted?.balance]).toEqual([false, null, 0]);
  });

  it("carries the planner's refusal of a camera's saved choice, and reads anything but a sentence there as none", async () => {
    const [head, left, right] = RECTIFICATION_FIXTURE.cameras;
    const refused = "the oversample must be a whole number from 1 to 8";
    stubFetch(200, { ...RECTIFICATION_FIXTURE, cameras: [{ ...head, plan: { ...HEAD_PLAN_FIXTURE, oversample: 12 }, plan_problem: refused }, left, right] });
    const listing = await fetchRectification("tok");
    expect(listing.cameras.map((camera) => camera.plan_problem)).toEqual([refused, null, null]);
    // The saved choice comes as it is, with the oversample it states.
    expect(listing.cameras[0].plan?.oversample).toBe(12);
    const { plan_problem: _problem, ...unsaid } = head;
    stubFetch(200, { ...RECTIFICATION_FIXTURE, cameras: [unsaid, { ...left, plan_problem: true }, { ...right, plan_problem: ["no"] }] });
    expect((await fetchRectification("tok")).cameras.map((camera) => camera.plan_problem)).toEqual([null, null, null]);
  });

  it("posts the role and the geometry to try, and answers with both pictures and the planner's figures", async () => {
    const fn = stubFetch(200, RECTIFICATION_PREVIEW_FIXTURE);
    await expect(previewRectification("tok", PREVIEW_REQUEST)).resolves.toEqual(RECTIFICATION_PREVIEW_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/rectification/preview", change(PREVIEW_REQUEST));
    // Exactly the fields the route takes: a stated camera matrix goes as it is, or as null, and the oversample with it.
    expect(Object.keys(JSON.parse(fn.mock.lastCall?.[1]?.body as string)).sort()).toEqual(["K", "allow_border", "balance", "fov_scale", "output_size_wh", "oversample", "role"]);
    const K = [
      [812.5, 0, 960],
      [0, 806.25, 720],
      [0, 0, 1],
    ];
    await previewRectification("tok", { ...PREVIEW_REQUEST, K, oversample: 2 });
    expect(JSON.parse(fn.mock.lastCall?.[1]?.body as string)).toMatchObject({ K, oversample: 2 });
    // The figures say the oversample the pictures were made with, the size that is, and the one the planner suggests.
    const { oversample, table_size_wh, suggested_oversample } = (await previewRectification("tok", PREVIEW_REQUEST)).figures;
    expect([oversample, table_size_wh, suggested_oversample]).toEqual([1, [1920, 1440], 2]);
  });

  it("says in the planner's own words why a plan is refused, with the status", async () => {
    stubFetch(409, { detail: BORDER_REFUSAL });
    await expect(previewRectification("tok", PREVIEW_REQUEST)).rejects.toMatchObject({ message: BORDER_REFUSAL, status: 409 });
  });

  it("puts every role's plan in one request, null for a role with nothing to save, and answers with the listing", async () => {
    const saved = { ...RECTIFICATION_FIXTURE, restart_needed: true };
    const fn = stubFetch(200, saved);
    await expect(saveRectificationPlans("tok", PLAN_CHANGE)).resolves.toEqual(saved);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/rectification/plan", change(PLAN_CHANGE, "PUT"));
    expect(JSON.parse(fn.mock.lastCall?.[1]?.body as string)).toEqual({ cameras: { ego: { enabled: true, output_size_wh: [1920, 1440], balance: 0, fov_scale: 1, allow_border: false, K: null, oversample: 1 }, wrist_left: null, wrist_right: null } });
    // A role that is switched off goes with its geometry, which the backend keeps for the day it is switched on.
    const off: RectificationPlanChange = { cameras: { ego: { ...HEAD_PLAN_FIXTURE, enabled: false }, wrist_left: null, wrist_right: null } };
    await saveRectificationPlans("tok", off);
    expect(JSON.parse(fn.mock.lastCall?.[1]?.body as string).cameras.ego).toEqual({ enabled: false, output_size_wh: [1920, 1440], balance: 0, fov_scale: 1, allow_border: false, K: null, oversample: 1 });
  });

  it("names the role a refused save is about when the backend does, and none when it does not", async () => {
    stubFetch(409, { detail: BORDER_REFUSAL, role: "wrist_left" });
    const named = await saveRectificationPlans("tok", PLAN_CHANGE).catch((error: unknown) => error);
    expect(named).toBeInstanceOf(RectificationRefusal);
    expect(named).toMatchObject({ message: BORDER_REFUSAL, status: 409, role: "wrist_left" });
    stubFetch(403, { detail: "control token rejected" });
    await expect(saveRectificationPlans("bad", PLAN_CHANGE)).rejects.toMatchObject({ message: "control token rejected", status: 403, role: null });
    vi.stubGlobal("fetch", vi.fn(async () => new Response("gateway down", { status: 502 })));
    await expect(saveRectificationPlans("tok", PLAN_CHANGE)).rejects.toMatchObject({ message: "HTTP 502", status: 502, role: null });
  });

  it("rejects a listing or a preview of the wrong shape", async () => {
    const [head] = RECTIFICATION_FIXTURE.cameras;
    const listings = [
      null,
      { cameras: {} },
      { cameras: [null] },
      { cameras: [{ ...head, role: 3 }] },
      { cameras: [{ ...head, problems: null }] },
      { cameras: [{ ...head, plan: "on" }] },
      // Whether a plan is switched on is never guessed: taken for off it would be saved as none.
      { cameras: [{ ...head, plan: { ...HEAD_PLAN_FIXTURE, enabled: undefined } }] },
      { cameras: [{ ...head, plan: { ...HEAD_PLAN_FIXTURE, output_size_wh: [1920] } }] },
      { cameras: [{ ...head, plan: { ...HEAD_PLAN_FIXTURE, balance: "0" } }] },
      { cameras: [{ ...head, plan: { ...HEAD_PLAN_FIXTURE, fov_scale: null } }] },
    ];
    for (const body of listings) {
      stubFetch(200, body);
      await expect(fetchRectification("tok")).rejects.toThrow(SettingsParseError);
      await expect(saveRectificationPlans("tok", PLAN_CHANGE)).rejects.toThrow(SettingsParseError);
    }
    const { tiles } = RECTIFICATION_PREVIEW_FIXTURE;
    for (const body of [null, { tiles }, { ...RECTIFICATION_PREVIEW_FIXTURE, tiles: { received: tiles.received } }, { ...RECTIFICATION_PREVIEW_FIXTURE, tiles: { ...tiles, corrected: null } }, { ...RECTIFICATION_PREVIEW_FIXTURE, figures: null }, { ...RECTIFICATION_PREVIEW_FIXTURE, warnings: "none" }]) {
      stubFetch(200, body);
      await expect(previewRectification("tok", PREVIEW_REQUEST)).rejects.toThrow(SettingsParseError);
    }
  });
});

describe("how long a calibration call may take", () => {
  it("gives a read eight seconds", async () => {
    vi.useFakeTimers();
    for (const read of [() => fetchCalibrationOverview("tok"), () => fetchCalibrationFiles("tok"), () => fetchCalibrationRecording("tok"), () => fetchCameraJob("tok"), () => fetchPickedFrame("tok", 0, undefined, SOLVE_ID_FIXTURE), () => fetchRectification("tok")]) {
      stubSilentFetch();
      const settled = vi.fn();
      const outcome = read().then(settled, settled);
      await vi.advanceTimersByTimeAsync(7_999);
      expect(settled).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(1);
      await outcome;
      expect(settled).toHaveBeenCalledWith(new SettingsHttpError(NO_ANSWER));
    }
  });

  it("gives a change thirty seconds: a take is started and ended by the recorder, an install writes files, and a preview plans a correction", async () => {
    vi.useFakeTimers();
    const changes = [
      () => startCalibrationRecording("tok", { tool: "glove", operator: "alex" }),
      () => stopCalibrationRecording("tok"),
      () => cancelCalibrationRecording("tok"),
      () => startCameraSolve("tok", { role: "ego", mode: "both", take: null, camera_latency_ms: null, board: BOARD_FIXTURE }),
      () => installCameraCalibration("tok", "alex", ["intrinsics"], SOLVE_ID_FIXTURE),
      () => previewRectification("tok", PREVIEW_REQUEST),
      () => saveRectificationPlans("tok", PLAN_CHANGE),
    ];
    for (const send of changes) {
      stubSilentFetch();
      const settled = vi.fn();
      const outcome = send().then(settled, settled);
      await vi.advanceTimersByTimeAsync(29_999);
      expect(settled).not.toHaveBeenCalled();
      await vi.advanceTimersByTimeAsync(1);
      await outcome;
      expect(settled).toHaveBeenCalledWith(new SettingsHttpError(NO_ANSWER));
    }
  });

  it("lets the caller abandon every read and a preview, which stays an abort", async () => {
    vi.useFakeTimers();
    const reads: Array<[string, (signal: AbortSignal) => Promise<unknown>]> = [
      ["the overview", (signal) => fetchCalibrationOverview("tok", signal)],
      ["the recording", (signal) => fetchCalibrationRecording("tok", signal)],
      ["the solve", (signal) => fetchCameraJob("tok", signal)],
      ["a picked frame", (signal) => fetchPickedFrame("tok", 0, signal, SOLVE_ID_FIXTURE)],
      ["the calibration files", (signal) => fetchCalibrationFiles("tok", signal)],
      ["the rectification listing", (signal) => fetchRectification("tok", signal)],
      ["a rectification preview", (signal) => previewRectification("tok", PREVIEW_REQUEST, signal)],
    ];
    for (const [what, read] of reads) {
      stubSilentFetch();
      const caller = new AbortController();
      const settled = vi.fn();
      const outcome = read(caller.signal).then(settled, settled);
      await vi.advanceTimersByTimeAsync(1_000);
      expect(settled, what).not.toHaveBeenCalled();
      // Only the caller's own signal can end the read this early: its time bound is seconds away.
      caller.abort();
      await vi.advanceTimersByTimeAsync(0);
      expect(settled, what).toHaveBeenCalledTimes(1);
      expect(settled.mock.calls[0][0], what).toMatchObject({ name: "AbortError" });
      await outcome;
    }
  });
});

describe("what the page makes of a calibration reply", () => {
  it("turns a base64 JPEG into something an image can show", () => {
    expect(jpegDataUrl("Zm9v")).toBe("data:image/jpeg;base64,Zm9v");
  });

  it("shows when a calibration was made as the date and time the station wrote, and anything else as it came", () => {
    expect(whenCalibrated("2026-11-24T10:15:00-08:00")).toBe("2026-11-24 10:15");
    expect(whenCalibrated("yesterday")).toBe("yesterday");
  });

  it("names the lens models in the operator's words, and one it has no words for as the backend did", () => {
    expect([lensModelName("fisheye"), lensModelName("pinhole"), lensModelName("omnidirectional"), lensModelName(""), lensModelName(null), lensModelName(undefined)]).toEqual(["Fisheye", "Standard (radial-tangential)", "omnidirectional", null, null, null]);
    expect([knownLensModel("fisheye"), knownLensModel("pinhole"), knownLensModel("omnidirectional"), knownLensModel(undefined)]).toEqual(["fisheye", "pinhole", null, null]);
  });

  it("says what is still to be entered in the recording panel, and nothing once both are", () => {
    expect(missingCredentials(null, null)).toBe("Enter the operator name and the control token in the recording panel to use this tool.");
    expect(missingCredentials(null, "alex")).toBe("Enter the control token in the recording panel to use this tool.");
    expect(missingCredentials("tok", null)).toBe("Enter the operator name in the recording panel to use this tool: calibration takes and installed files carry it.");
    expect(missingCredentials("tok", "  ")).toMatch(/^Enter the operator name/);
    expect(missingCredentials("tok", "alex")).toBeNull();
  });

  it("asks a tool whose calls carry no operator name for the control token alone", () => {
    expect(missingControlToken(null)).toBe("Enter the control token in the recording panel to use this tool.");
    expect(missingControlToken("tok")).toBeNull();
  });

  it("gives a backend reason a capital, except one that leads with a file's name", () => {
    expect(reasonSentence("the solve error is 0.82 px, and rectification needs one under 0.5 px")).toBe("The solve error is 0.82 px, and rectification needs one under 0.5 px");
    for (const named of ["left_wrist_camera_intrinsics.json is not valid JSON", "head_camera_intrinsics.json: K is not numeric", "plan.json does not hold a JSON object", "rectification.json of this take cannot be read"]) {
      expect(reasonSentence(named)).toBe(named);
    }
    // A full stop further on does not make a file's name of the first word.
    expect(reasonSentence("one pixel covers 2.4 source pixels. a larger output avoids it")).toBe("One pixel covers 2.4 source pixels. a larger output avoids it");
    expect(reasonSentence("")).toBe("");
  });
});

describe("the live check of the installed head-camera calibration", () => {
  it("is started with the board alone, polled with the control token, and stopped with an empty body", async () => {
    const fn = stubFetch(200, CHECK_FIXTURE);
    await expect(startCalibrationCheck("tok", { board: BOARD_FIXTURE })).resolves.toEqual(CHECK_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/check", change({ board: BOARD_FIXTURE }));
    const found = { ...CHECK_FIXTURE, check: CHECK_RECORD_FIXTURE, preview: { jpeg: "AAAA", width: 640, height: 480 } };
    const polled = stubFetch(200, found);
    await expect(fetchCalibrationCheck("tok", new AbortController().signal)).resolves.toEqual(found);
    expect(polled).toHaveBeenLastCalledWith("/api/calibration/check", READ);
    const stopped = stubFetch(200, { phase: "stopped", note: CHECK_FIXTURE.note });
    await expect(stopCalibrationCheck("tok")).resolves.toEqual({ phase: "stopped", note: CHECK_FIXTURE.note });
    expect(stopped).toHaveBeenLastCalledWith("/api/calibration/check/stop", change({}));
  });

  it("surfaces the backend's reason with its status, so a check the backend lost can be told from a refusal", async () => {
    stubFetch(404, { detail: "no check is running" });
    await expect(fetchCalibrationCheck("tok")).rejects.toMatchObject({ message: "no check is running", status: 404 });
    stubFetch(409, { detail: "calibrate the headset first: head_camera_extrinsics.json could not be read" });
    await expect(startCalibrationCheck("tok", { board: BOARD_FIXTURE })).rejects.toMatchObject({ status: 409 });
  });

  it("rejects a reply that says neither where the check stands nor what it reads, or whose hints are no list", () => {
    for (const body of [null, {}, { phase: "checking" }, { phase: "recording", note: "x" }, { ...CHECK_FIXTURE, check: { hints: "move" } }]) {
      expect(() => parseLiveCheck(body)).toThrow("calibration check is malformed");
    }
    expect(parseLiveCheck({ ...CHECK_FIXTURE, check: undefined })).toMatchObject({ phase: "checking" });
  });
});
