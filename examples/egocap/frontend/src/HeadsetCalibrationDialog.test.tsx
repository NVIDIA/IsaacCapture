// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The headset calibration tool: setting up, recording, the solve and its result, resuming, and closing over a take. */
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import {
  BOARD_FIXTURE,
  CAMERA_RECORDING_FIXTURE,
  FISHEYE_INTRINSICS_FIXTURE,
  GLOVE_RECORDING_FIXTURE,
  JOB_DONE_FIXTURE,
  SOLVE_ID_FIXTURE,
  JOB_FAILED_FIXTURE,
  JOB_RUNNING_FIXTURE,
  OVERVIEW_FIXTURE,
  SAVED_TAKE,
  fakeHeadsetBackend,
  CHECK_FIXTURE,
} from "./calibrationTestDoubles";
import { CHECK_JOINS_ROOM } from "./CalibrationRecorder";
import type { CalibrationFile, CalibrationOverview, CalibrationRecording, CalibrationRecordingRequest, CameraJob, CameraJobResult, NamedCameraJob } from "./calibrationTypes";
import { InstallRefusal } from "./calibrationApi";
import { HeadsetCalibrationDialog, SOLVE_POLL_MS, SUBJECT_WORDS, type HeadsetCalibrationDialogProps } from "./HeadsetCalibrationDialog";
import { SettingsHttpError } from "./settingsApi";

beforeEach(() => {
  vi.useFakeTimers();
  // The test DOM has no object URLs; each picture gets one the test can recognise.
  let made = 0;
  URL.createObjectURL = vi.fn(() => `blob:frame-${made++}`);
  URL.revokeObjectURL = vi.fn();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  Reflect.deleteProperty(URL, "createObjectURL");
  Reflect.deleteProperty(URL, "revokeObjectURL");
});

/** Let pending requests settle, then advance the fake clock. */
async function settle(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

/** The dialog over a fake backend, once its overview has answered. */
async function renderDialog(overrides: Partial<HeadsetCalibrationDialogProps> = {}, backend = fakeHeadsetBackend()) {
  const props = { onClose: vi.fn(), controlToken: "tok" as string | null, operatorName: "alex" as string | null, backend, ...overrides };
  const utils = render(<HeadsetCalibrationDialog {...props} />);
  await settle();
  return { ...utils, props, backend };
}

const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
/** Whether a button is held: marked so, and never disabled, which would give up the keyboard focus it has. */
const held = (control: HTMLButtonElement) => {
  expect(control.disabled).toBe(false);
  return control.getAttribute("aria-disabled") === "true";
};
const field = (label: string) => screen.getByLabelText(label) as HTMLInputElement;
const select = (label: string) => screen.getByRole("combobox", { name: label }) as HTMLSelectElement;
const optionsOf = (label: string) => Array.from(select(label).options).map((option) => option.textContent);
const region = (name: string) => screen.getByRole("region", { name });
const currentStep = () => within(screen.getByRole("list", { name: "Steps" })).getAllByRole("listitem").find((item) => item.getAttribute("aria-current") === "step")?.textContent;
const problem = () => screen.getByRole("status").textContent;
const figuresOf = (name: string) => Object.fromEntries(Array.from(region(name).querySelectorAll(".calib-figures > div")).map((row) => [row.querySelector("dt")?.textContent, row.querySelector("dd")?.textContent]));
const backdrop = () => document.querySelector(".settings-backdrop") as HTMLElement;
const question = () => screen.queryByRole("group", { name: "A calibration take is being recorded" });
const startingQuestion = () => screen.queryByRole("group", { name: "A calibration take is starting" });
/** What Set up says of the take its "Solve the last take" button is for; null when it offers none. */
const solveLastNote = () => screen.queryByText(/^The last (take kept has not been solved|solve was of):/)?.textContent ?? null;

/** How a subject line names the lens model of the fixture station, which every lens solve there is of. */
const STANDARD = "Standard (radial-tangential) lens model";

/** A take solved before, and one kept after it. */
const OLD_TAKE = "session_20261124-090000_old111/episode_1";
const NEW_TAKE = "session_20261124-110000_new222/episode_7";

/** Go from Set up to a take being recorded. */
async function startRecording() {
  fireEvent.click(button("Continue to recording"));
  fireEvent.click(button("Start recording"));
  await settle();
}

/** Record a take and keep it, which starts the solve. */
async function recordAndKeep() {
  await startRecording();
  fireEvent.click(button("Stop and keep"));
  await settle();
}

/** The name of a solve started after the fixtures': the backend names every solve it starts. */
const OTHER_SOLVE = "solve-2";

/** A finished solve with other grades, install decisions or parts than the fixture's. */
function doneJob(result: Partial<CameraJobResult>, job: Partial<NamedCameraJob> = {}): NamedCameraJob {
  return { ...JOB_DONE_FIXTURE, ...job, result: { ...(JOB_DONE_FIXTURE.result as CameraJobResult), ...result } };
}

/** The station with a camera in every role, so the wrist tool has two to choose between. */
const BOTH_WRISTS = OVERVIEW_FIXTURE.cameras.map((camera) => (camera.role === "wrist_right" ? { ...camera, camera: "right_cam" } : camera));

/** The station without its head intrinsics installed. */
const WITHOUT_INTRINSICS: Partial<CalibrationOverview> = { files: OVERVIEW_FIXTURE.files.map((file) => (file.name === "head_camera_intrinsics.json" ? { name: file.name, present: false } : file)) };

describe("what the tool needs before it does anything", () => {
  it("says what to enter in the recording panel when the control token or the operator name is missing, and offers only Close", async () => {
    const cases: Array<[string | null, string | null, string]> = [
      [null, "alex", "Enter the control token in the recording panel to use this tool."],
      ["tok", null, "Enter the operator name in the recording panel to use this tool: calibration takes and installed files carry it."],
      [null, null, "Enter the operator name and the control token in the recording panel to use this tool."],
    ];
    for (const [controlToken, operatorName, words] of cases) {
      const { backend, props } = await renderDialog({ controlToken, operatorName });
      expect(screen.getByRole("dialog", { name: "Headset calibration" })).toBeTruthy();
      expect(screen.getByText(words)).toBeTruthy();
      expect(screen.getAllByRole("button").map((each) => each.textContent)).toEqual(["Close"]);
      expect(screen.queryByRole("list", { name: "Steps" })).toBeNull();
      expect(backend.loadOverview).not.toHaveBeenCalled();
      expect(backend.recorder.poll).not.toHaveBeenCalled();
      fireEvent.click(button("Close"));
      expect(props.onClose).toHaveBeenCalledTimes(1);
      cleanup();
    }
  });

  it("says why the station's calibration could not be read, and reads it again on request", async () => {
    const backend = fakeHeadsetBackend();
    backend.loadOverview.mockRejectedValueOnce(new SettingsHttpError("calibration is not available yet", 503));
    await renderDialog({}, backend);
    expect(screen.getByText("Calibration unavailable: calibration is not available yet")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Continue to recording" })).toBeNull();
    fireEvent.click(button("Read again"));
    await settle();
    expect(button("Continue to recording")).toBeTruthy();
  });
});

describe("Set up", () => {
  it("opens on Set up, the first of four steps, having read the station's calibration with the control token", async () => {
    const { backend } = await renderDialog();
    expect(backend.loadOverview).toHaveBeenCalledWith("tok", expect.any(AbortSignal));
    expect(within(screen.getByRole("list", { name: "Steps" })).getAllByRole("listitem").map((item) => item.textContent)).toEqual(["Set up", "Record", "Solve", "Result"]);
    expect(currentStep()).toBe("Set up");
    expect(Array.from(document.querySelectorAll(".settings-content-body > section")).map((card) => card.getAttribute("aria-label"))).toEqual(["Camera", "Board", "How to move", "Installed now", "Check the installed calibration"]);
  });

  it("offers the head camera alone, and every way of solving it", async () => {
    await renderDialog();
    expect(optionsOf("Camera")).toEqual(["Ego (head) — head_cam"]);
    expect(select("Camera").value).toBe("ego");
    expect(optionsOf("What to solve")).toEqual(["Intrinsics and position on the headset", "Intrinsics only", "Position on the headset only"]);
    expect(select("What to solve").value).toBe("both");
  });

  it("offers the position alone only while the head camera's intrinsics are installed, and says so otherwise", async () => {
    await renderDialog();
    expect(select("What to solve").options[2].disabled).toBe(false);
    expect(screen.getByText("Solving the position alone keeps the intrinsics that are installed.")).toBeTruthy();
    cleanup();
    await renderDialog({}, fakeHeadsetBackend(WITHOUT_INTRINSICS));
    expect(Array.from(select("What to solve").options).map((option) => option.disabled)).toEqual([false, false, true]);
    expect(screen.getByText("Solving the position alone needs the head camera's intrinsics installed first; until then, solve both.")).toBeTruthy();
  });

  it("does not offer the position alone on intrinsics that are installed but cannot be read", async () => {
    const files = OVERVIEW_FIXTURE.files.map((file) => (file.name === "head_camera_intrinsics.json" ? { name: file.name, present: true, readable: false } : file));
    await renderDialog({}, fakeHeadsetBackend({ files }));
    expect(Array.from(select("What to solve").options).map((option) => option.disabled)).toEqual([false, false, true]);
    expect(screen.getByText("Solving the position alone needs the head camera's intrinsics installed first; until then, solve both.")).toBeTruthy();
  });

  it("holds the start, with the reason, for a take found in progress that solves the position without installed intrinsics", async () => {
    // The intrinsics were removed after a position-only solve was started.
    const backend = fakeHeadsetBackend({ ...WITHOUT_INTRINSICS, camera_job: { ...JOB_FAILED_FIXTURE, role: "ego", mode: "extrinsic" } });
    await renderDialog({}, backend);
    fireEvent.click(button("Back to set up"));
    expect(select("What to solve").value).toBe("extrinsic");
    expect(problem()).toBe("Solving the position alone needs the head camera's intrinsics installed first.");
    expect(held(button("Continue to recording"))).toBe(true);
    expect(held(button("Solve the last take again"))).toBe(true);
  });

  it("prefills the board last used on the station, with its lengths in millimetres", async () => {
    await renderDialog({}, fakeHeadsetBackend({ board: { charuco_squares: [11, 8], square_length_m: 0.0425, marker_length_m: 0.03, aruco_dict: "DICT_APRILTAG_36h11" } }));
    expect([field("Squares across").value, field("Squares down").value, field("Square size (mm)").value, field("Marker size (mm)").value]).toEqual(["11", "8", "42.5", "30"]);
    // A dictionary the page does not list is still the station's, so it is offered and chosen.
    expect(select("Marker dictionary").value).toBe("DICT_APRILTAG_36h11");
    expect(optionsOf("Marker dictionary").slice(0, 2)).toEqual(["DICT_APRILTAG_36h11", "DICT_4X4_50"]);
    expect(optionsOf("Marker dictionary")).toContain("DICT_5X5_1000");
  });

  it("holds the start, with the reason, while the board described could not exist", async () => {
    await renderDialog();
    const start = button("Continue to recording");
    expect([held(start), problem()]).toEqual([false, ""]);
    expect(start.getAttribute("aria-describedby")).toBe(screen.getByRole("status").id);
    const invalid: Array<[string, string, string]> = [
      ["Squares across", "2", "The board needs at least 3 squares across and 3 down, as whole numbers."],
      ["Squares down", "4.5", "The board needs at least 3 squares across and 3 down, as whole numbers."],
      ["Squares down", "", "The board needs at least 3 squares across and 3 down, as whole numbers."],
      ["Square size (mm)", "0", "The square size and the marker size must be more than 0 mm."],
      ["Marker size (mm)", "-3", "The square size and the marker size must be more than 0 mm."],
      ["Marker size (mm)", "", "The square size and the marker size must be more than 0 mm."],
      ["Marker size (mm)", "40", "The marker must be smaller than the square it sits in."],
      ["Square size (mm)", "25", "The marker must be smaller than the square it sits in."],
    ];
    for (const [label, typed, reason] of invalid) {
      const before = field(label).value;
      fireEvent.change(field(label), { target: { value: typed } });
      expect([held(start), problem()]).toEqual([true, reason]);
      fireEvent.change(field(label), { target: { value: before } });
      expect([held(start), problem()]).toEqual([false, ""]);
    }
  });

  it("says how to move, for what is being solved", async () => {
    await renderDialog();
    const lines = () => within(region("How to move")).getAllByRole("listitem").map((line) => line.textContent);
    const standBack = "Stand about a meter from the board with part of the room in the headset's view: close up, with the board filling its view, the headset loses its position.";
    expect(lines()).toEqual([
      "Keep the board still on a flat surface: move the camera, never the board.",
      "Move slowly for 30 to 60 seconds, so the picture stays sharp.",
      // The position is solved too, so the headset has to keep its own: no coming close.
      standBack,
      "Take the board into every corner and along every edge of the picture.",
      "Tilt and roll the camera between views.",
      "Move and turn your head in every direction, not only side to side.",
    ]);
    // Only the intrinsics need the rim of the picture; only the position needs the head to move. A lens alone is
    // served by views from near and far.
    fireEvent.change(select("What to solve"), { target: { value: "intrinsic" } });
    expect(lines()).toEqual([
      "Keep the board still on a flat surface: move the camera, never the board.",
      "Move slowly for 30 to 60 seconds, so the picture stays sharp.",
      "Come close to the board and go far from it.",
      "Take the board into every corner and along every edge of the picture.",
      "Tilt and roll the camera between views.",
    ]);
    fireEvent.change(select("What to solve"), { target: { value: "extrinsic" } });
    expect(lines()).toEqual([
      "Keep the board still on a flat surface: move the camera, never the board.",
      "Move slowly for 30 to 60 seconds, so the picture stays sharp.",
      standBack,
      "Tilt and roll the camera between views.",
      "Move and turn your head in every direction, not only side to side.",
    ]);
  });

  it("lists each calibration file with whether it is installed, when it was calibrated, and how good it is", async () => {
    await renderDialog();
    const files = within(screen.getByRole("list", { name: "Installed calibration files" })).getAllByRole("listitem");
    expect(files.map((file) => [file.querySelector(".settings-list-name")?.textContent, file.querySelector(".settings-note")?.textContent])).toEqual([
      ["head_camera_intrinsics.json", "Calibrated 2026-11-24 10:15 · error 0.31 px"],
      ["head_camera_extrinsics.json", "Calibrated 2026-11-24 10:15 · board spread 2.9 mm"],
    ]);
    // The files of the other tools are theirs to show.
    expect(region("Installed now").querySelector(".settings-lead")?.textContent).toBe("The calibration files this tool installs. Installing a result replaces a file and archives the one it replaces.");
  });

  it("says a file that is installed and cannot be read is so", async () => {
    const files = OVERVIEW_FIXTURE.files.map((file) => (file.name === "head_camera_extrinsics.json" ? { name: file.name, present: true, readable: false } : file));
    await renderDialog({}, fakeHeadsetBackend({ files }));
    const rows = within(screen.getByRole("list", { name: "Installed calibration files" })).getAllByRole("listitem");
    expect(rows[1].querySelector(".settings-note")?.textContent).toBe("Installed, but it cannot be read");
  });

  it("says who last installed each kind of calibration and when, and credits no file to that operator", async () => {
    // alex installed both head files in the morning; blake installed a position-only solve that afternoon. The
    // ledger keeps one operator for the kind and lists both files under it.
    const ledger = {
      headset: { date: "2026-11-24", at: "2026-11-24T15:00:00-08:00", operator: "blake", files: ["head_camera_intrinsics.json", "head_camera_extrinsics.json"] },
      wrist_left_camera: { date: "2026-11-23", operator: "alex", files: ["left_wrist_camera_intrinsics.json"] },
      wrist_right_camera: { at: "2026-11-22T09:30:00-08:00", files: ["right_wrist_camera_intrinsics.json"] },
      wrist: { operator: "", files: ["wrist_calibration_offsets.json"] },
      lens_shading: { at: "last week", operator: "casey" },
    };
    await renderDialog({}, fakeHeadsetBackend({ ledger }));
    const card = region("Installed now");
    // Only the kind this tool installs: the wrist cameras' are said in their own tool.
    expect(Array.from(card.querySelectorAll(":scope > p.settings-note")).map((line) => line.textContent)).toEqual(["Head camera calibration: last installed by blake on 2026-11-24 15:00."]);
    // alex's intrinsics are not put down to blake: no file row names an installer at all.
    expect(screen.getByRole("list", { name: "Installed calibration files" }).textContent).not.toMatch(/installed by|blake|alex/);
    cleanup();
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ ledger }));
    expect(Array.from(region("Installed now").querySelectorAll(":scope > p.settings-note")).map((line) => line.textContent)).toEqual([
      "Left wrist camera calibration: last installed by alex on 2026-11-23.",
      "Right wrist camera calibration: last installed on 2026-11-22 09:30.",
    ]);
  });

  it("says of a file an install found already installed that installing it again changed nothing", async () => {
    // blake pressed Install on the solve alex had installed the day before: the ledger notes the press, and that
    // the file was left as it was. On the left wrist one file of the day's two was really replaced.
    const ledger = {
      headset: { date: "2026-11-25", at: "2026-11-25T11:00:00-08:00", operator: "blake", files: ["head_camera_intrinsics.json"], unchanged: ["head_camera_intrinsics.json"] },
      wrist: { date: "2026-11-25", operator: "alex", files: ["head_camera_intrinsics.json", "head_camera_extrinsics.json"], unchanged: ["head_camera_intrinsics.json", "head_camera_extrinsics.json"] },
      wrist_left_camera: { date: "2026-11-23", operator: "alex", files: ["left_wrist_camera_intrinsics.json"], unchanged: [] },
    };
    await renderDialog({}, fakeHeadsetBackend({ ledger }));
    const card = region("Installed now");
    expect(Array.from(card.querySelectorAll(":scope > p.settings-note")).map((line) => line.textContent)).toEqual([
      "Head camera calibration: last installed by blake on 2026-11-25 11:00. head_camera_intrinsics.json was already installed, and installing it again changed nothing.",
    ]);
    cleanup();
    // Two files found already installed are said together; an install that replaced its file says nothing more.
    const both = { headset: { date: "2026-11-25", operator: "alex", files: ["head_camera_intrinsics.json", "head_camera_extrinsics.json"], unchanged: ["head_camera_intrinsics.json", "head_camera_extrinsics.json"] } };
    await renderDialog({}, fakeHeadsetBackend({ ledger: both }));
    expect(Array.from(region("Installed now").querySelectorAll(":scope > p.settings-note")).map((line) => line.textContent)).toEqual([
      "Head camera calibration: last installed by alex on 2026-11-25. head_camera_intrinsics.json and head_camera_extrinsics.json were already installed, and installing them again changed nothing.",
    ]);
    cleanup();
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ ledger }));
    expect(Array.from(region("Installed now").querySelectorAll(":scope > p.settings-note")).map((line) => line.textContent)).toEqual(["Left wrist camera calibration: last installed by alex on 2026-11-23."]);
  });

  it("says nothing of installs on a station that keeps no ledger", async () => {
    await renderDialog({}, fakeHeadsetBackend({ ledger: undefined }));
    expect(region("Installed now").querySelectorAll(":scope > p.settings-note")).toHaveLength(0);
    expect(region("Installed now").textContent).not.toMatch(/last installed/);
  });

  it("shows an installed file that says nothing more about itself, a sample count, and a quality figure it has no words for", async () => {
    const files: CalibrationFile[] = [
      { name: "head_camera_intrinsics.json", present: true },
      { name: "head_camera_extrinsics.json", present: true, readable: true, calibrated_at: "yesterday", quality: { n_samples: 240 } },
      { name: "left_wrist_camera_intrinsics.json", present: true, readable: true, quality: { fit_score: 0.912345 } },
    ];
    const notes = () => Array.from(document.querySelectorAll('[aria-label="Installed calibration files"] .settings-note')).map((note) => note.textContent);
    await renderDialog({}, fakeHeadsetBackend({ files, ledger: undefined }));
    expect(notes()).toEqual(["Installed", "Calibrated yesterday · 240 samples"]);
    cleanup();
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ files, ledger: undefined }));
    expect(notes()).toEqual(["Fit score 0.912"]);
  });

  it("says on a file's row why it is not trusted as it stands, in the backend's sentence, and nothing on a row without one", async () => {
    const made = "head_camera_extrinsics.json was made with another tracking source or another tool: calibrate again";
    const files: CalibrationFile[] = OVERVIEW_FIXTURE.files.map((file) => (file.name === "head_camera_extrinsics.json" ? { ...file, problem: made } : file.name === "wrist_calibration_offsets.json" ? { ...file, problem: "" } : file));
    await renderDialog({}, fakeHeadsetBackend({ files }));
    const rows = Array.from(document.querySelectorAll('[aria-label="Installed calibration files"] > li'));
    const row = rows.find((each) => each.querySelector(".settings-list-name")?.textContent === "head_camera_extrinsics.json") as HTMLElement;
    // The file reads like any other, so its date and figure stay; the sentence leads with its name, as it was sent.
    expect(Array.from(row.querySelectorAll(".settings-note")).map((note) => [note.textContent, note.className])).toEqual([
      ["Calibrated 2026-11-24 10:15 · board spread 2.9 mm", "settings-note"],
      [`${made}.`, "settings-note tone-warning"],
    ]);
    expect(document.querySelectorAll('[aria-label="Installed calibration files"] .tone-warning')).toHaveLength(1);
  });

  it("says no camera is assigned to the head camera role when it has none, whatever the wrists have, and holds the start", async () => {
    await renderDialog({}, fakeHeadsetBackend({ cameras: OVERVIEW_FIXTURE.cameras.map((camera) => (camera.role === "ego" ? { ...camera, camera: null, live: false } : camera)) }));
    expect(screen.getByText("No camera is assigned to the head camera role on this station. Assign one in Settings, on the Station tab, then open this tool again.")).toBeTruthy();
    expect(screen.queryByRole("combobox", { name: "Camera" })).toBeNull();
    expect([held(button("Continue to recording")), problem()]).toEqual([true, "No camera is assigned to this role."]);
  });

  it("keeps keyboard focus on a start the overview, read again, turns out to hold, and starts nothing from it", async () => {
    const backend = fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE });
    await renderDialog({}, backend);
    // Going back to Set up reads the overview again; meanwhile the head camera lost its role in another browser.
    let answer: (overview: CalibrationOverview) => void = () => undefined;
    backend.loadOverview.mockImplementationOnce(() => new Promise<CalibrationOverview>((resolve) => (answer = resolve)));
    fireEvent.click(button("Back to set up"));
    const go = button("Continue to recording");
    const again = button("Solve the last take again");
    go.focus();
    expect([held(go), held(again)]).toEqual([false, false]);
    await act(async () => answer({ ...OVERVIEW_FIXTURE, camera_job: JOB_DONE_FIXTURE, cameras: OVERVIEW_FIXTURE.cameras.map((camera) => (camera.role === "ego" ? { ...camera, camera: null } : camera)) }));
    expect([held(go), held(again), problem()]).toEqual([true, true, "No camera is assigned to this role."]);
    expect(document.activeElement).toBe(go);
    // Held, a press does nothing: neither the recorder nor a solve is started.
    fireEvent.click(go);
    fireEvent.click(again);
    await settle();
    expect(currentStep()).toBe("Set up");
    expect(backend.solve).not.toHaveBeenCalled();
  });
});

describe("the lens model", () => {
  /** The fixture's cameras, the head camera's default lens model replaced. */
  const camerasWith = (head: Partial<CalibrationOverview["cameras"][number]>) => OVERVIEW_FIXTURE.cameras.map((camera) => (camera.role === "ego" ? { ...camera, ...head } : camera));
  const modelNote = () => document.getElementById(select("Lens model").getAttribute("aria-describedby") as string)?.textContent;

  it("is offered on Set up as fisheye or standard, the default for the station's camera type preselected", async () => {
    await renderDialog();
    expect(optionsOf("Lens model")).toEqual(["Fisheye", "Standard (radial-tangential)"]);
    expect([select("Lens model").value, select("Lens model").disabled]).toEqual(["pinhole", false]);
    expect(modelNote()).toBe("A wide-angle lens needs the fisheye model; an ordinary lens the standard one. Standard (radial-tangential) is the default for this station's camera type.");
    cleanup();
    await renderDialog({}, fakeHeadsetBackend({ cameras: camerasWith({ default_model: "fisheye" }) }));
    expect(select("Lens model").value).toBe("fisheye");
    expect(modelNote()).toMatch(/Fisheye is the default for this station's camera type\.$/);
  });

  it("is sent with the take and with its solve, as the operator chose it", async () => {
    const { backend } = await renderDialog();
    fireEvent.change(select("Lens model"), { target: { value: "fisheye" } });
    await recordAndKeep();
    expect(backend.recorder.start.mock.calls[0][1]).toMatchObject({ tool: "camera", role: "ego", mode: "both", model: "fisheye" });
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "ego", mode: "both", take: SAVED_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model: "fisheye" });
    // The solve under way says which lens model it is of.
    expect(within(region("Solving")).getByText(`Ego (head) · Fisheye lens model · ${SAVED_TAKE}`)).toBeTruthy();
  });

  it("follows the chosen camera's own default, and lets go of a choice made for another camera", async () => {
    const cameras = BOTH_WRISTS.map((camera) => (camera.role === "wrist_left" ? { ...camera, default_model: "fisheye" as const } : camera));
    const { backend } = await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ cameras }));
    expect(select("Lens model").value).toBe("fisheye");
    fireEvent.change(select("Camera"), { target: { value: "wrist_right" } });
    expect(select("Lens model").value).toBe("pinhole");
    fireEvent.change(select("Lens model"), { target: { value: "fisheye" } });
    fireEvent.change(select("Camera"), { target: { value: "wrist_left" } });
    fireEvent.change(select("Camera"), { target: { value: "wrist_right" } });
    expect(select("Lens model").value).toBe("pinhole");
    await startRecording();
    expect(backend.recorder.start.mock.calls[0][1]).toMatchObject({ role: "wrist_right", model: "pinhole" });
  });

  it("is not chosen when only the position is solved, and none is sent then", async () => {
    const { backend } = await renderDialog();
    fireEvent.change(select("Lens model"), { target: { value: "fisheye" } });
    fireEvent.change(select("What to solve"), { target: { value: "extrinsic" } });
    expect([select("Lens model").disabled, select("Lens model").selectedOptions[0].textContent]).toEqual([true, "Not solved"]);
    expect(modelNote()).toBe("No lens is solved with the position alone, so there is no lens model to choose.");
    // The choice comes back with a lens to solve.
    fireEvent.change(select("What to solve"), { target: { value: "both" } });
    expect([select("Lens model").disabled, select("Lens model").value]).toEqual([false, "fisheye"]);
    fireEvent.change(select("What to solve"), { target: { value: "extrinsic" } });
    await recordAndKeep();
    expect(backend.recorder.start.mock.calls[0][1]).toMatchObject({ mode: "extrinsic", model: null });
    expect(backend.solve.mock.calls[0][1]).toMatchObject({ mode: "extrinsic", model: null });
  });

  it("is left to the backend, and says so, when the backend names no default this page knows", async () => {
    for (const unnamed of [{ default_model: undefined }, { default_model: "omnidirectional" as never }]) {
      const { backend } = await renderDialog({}, fakeHeadsetBackend({ cameras: camerasWith(unnamed) }));
      expect(optionsOf("Lens model")).toEqual(["Default for the station's camera type", "Fisheye", "Standard (radial-tangential)"]);
      expect(select("Lens model").value).toBe("");
      expect(modelNote()).toBe("A wide-angle lens needs the fisheye model; an ordinary lens the standard one.");
      await startRecording();
      expect(backend.recorder.start.mock.calls[0][1]).toMatchObject({ model: null });
      cleanup();
    }
    // The operator can still say which it is, and then nothing is left to the backend.
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ cameras: camerasWith({ default_model: undefined }) }));
    fireEvent.change(select("Lens model"), { target: { value: "fisheye" } });
    expect(optionsOf("Lens model")).toEqual(["Fisheye", "Standard (radial-tangential)"]);
    await startRecording();
    expect(backend.recorder.start.mock.calls[0][1]).toMatchObject({ model: "fisheye" });
  });

  it("is carried on with for a solve found running, and for a take found being recorded when the backend repeats it", async () => {
    await renderDialog({}, fakeHeadsetBackend({ camera_job: { ...JOB_FAILED_FIXTURE, model: "fisheye" } }));
    fireEvent.click(button("Back to set up"));
    expect(select("Lens model").value).toBe("fisheye");
    cleanup();
    const recording: CalibrationRecording = { ...CAMERA_RECORDING_FIXTURE, model: "fisheye" };
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ recording }));
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(backend.solve.mock.calls[0][1]).toMatchObject({ take: SAVED_TAKE, model: "fisheye" });
  });

  it("is set from a kept, unsolved take that says which it was recorded for", async () => {
    const kept: CalibrationRecording = { ...CAMERA_RECORDING_FIXTURE, mode: "intrinsic", model: "fisheye", phase: "saved", take: NEW_TAKE };
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ recording: kept }));
    expect(select("Lens model").value).toBe("fisheye");
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Ego (head) · Fisheye lens model · ${NEW_TAKE}.`);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve.mock.calls[0][1]).toMatchObject({ mode: "intrinsic", take: NEW_TAKE, model: "fisheye" });
  });
});

describe("a camera whose video is being corrected in this run", () => {
  const RECTIFIED_WORDS = "This camera's video is being corrected in this run, so its lens cannot be calibrated from it. To calibrate the lens, switch its correction off in the Rectification tool, or start the launcher with --no-rectify, and start the capture stack again.";
  /** The fixture's cameras with the given role's video corrected. */
  const rectified = (role: string) => OVERVIEW_FIXTURE.cameras.map((camera) => (camera.role === role ? { ...camera, rectified: true } : camera));

  it("explains on Set up that its lens cannot be calibrated, and offers only its position on the headset", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ cameras: rectified("ego") }));
    const explained = screen.getByText(`${RECTIFIED_WORDS} Its position on the headset can still be solved, from the corrected picture.`);
    expect(explained.className).toBe("settings-note tone-warning");
    expect(select("What to solve").getAttribute("aria-describedby")?.split(" ")).toContain(explained.id);
    // Both ways of solving the lens are held; the position alone is chosen, since nothing else can be.
    expect(Array.from(select("What to solve").options).map((option) => [option.textContent, option.disabled])).toEqual([
      ["Intrinsics and position on the headset", true],
      ["Intrinsics only", true],
      ["Position on the headset only", false],
    ]);
    expect([select("What to solve").value, select("Lens model").disabled, problem()]).toEqual(["extrinsic", true, ""]);
    await recordAndKeep();
    expect(backend.recorder.start.mock.calls[0][1]).toMatchObject({ role: "ego", mode: "extrinsic", model: null });
    expect(backend.solve.mock.calls[0][1]).toMatchObject({ role: "ego", mode: "extrinsic", model: null });
  });

  it("says a rectification change saved for this camera waits for the capture stack, and says nothing over one saved for another camera", async () => {
    const waits = /A rectification change is saved already: it takes effect when the capture stack is next started\.$/;
    await renderDialog({}, fakeHeadsetBackend({ cameras: rectified("ego").map((camera) => (camera.role === "ego" ? { ...camera, rectification_waits: true } : camera)), rectification: { restart_needed: true } }));
    expect(screen.getByText(waits)).toBeTruthy();
    cleanup();
    // A change waits on the station, for the left wrist camera: read after "switch its correction off", the
    // sentence would say that was done for the head camera, whose correction is applied as saved.
    await renderDialog({}, fakeHeadsetBackend({ cameras: rectified("ego").map((camera) => (camera.role === "wrist_left" ? { ...camera, rectification_waits: true } : camera)), rectification: { restart_needed: true } }));
    expect(screen.getByText(`${RECTIFIED_WORDS} Its position on the headset can still be solved, from the corrected picture.`)).toBeTruthy();
    expect(screen.queryByText(waits)).toBeNull();
  });

  it("holds the start for a wrist camera, which has nothing but its lens to calibrate", async () => {
    const cameras = BOTH_WRISTS.map((camera) => (camera.role === "wrist_left" ? { ...camera, rectified: true } : camera));
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ cameras, camera_job: { ...JOB_FAILED_FIXTURE, role: "wrist_right", mode: "intrinsic" } }));
    fireEvent.click(button("Back to set up"));
    expect(screen.queryByText(RECTIFIED_WORDS)).toBeNull();
    fireEvent.change(select("Camera"), { target: { value: "wrist_left" } });
    // No word of a position for a camera that has none.
    expect(screen.getByText(RECTIFIED_WORDS)).toBeTruthy();
    expect(select("Lens model").disabled).toBe(true);
    expect(problem()).toBe("This camera's lens cannot be calibrated while its video is being corrected.");
    expect([held(button("Continue to recording")), held(button("Solve the last take again"))]).toEqual([true, true]);
    // Another camera is calibrated as usual.
    fireEvent.change(select("Camera"), { target: { value: "wrist_right" } });
    expect([problem(), held(button("Continue to recording"))]).toEqual(["", false]);
  });

  it("still needs the head camera's intrinsics installed to solve its position", async () => {
    await renderDialog({}, fakeHeadsetBackend({ ...WITHOUT_INTRINSICS, cameras: rectified("ego") }));
    expect(problem()).toBe("Solving the position alone needs the head camera's intrinsics installed first.");
    expect(held(button("Continue to recording"))).toBe(true);
  });

  it("does not take a camera for uncorrected when the launcher's report could not be read: it says what the backend says, and holds a lens take", async () => {
    const note = "The launcher's report of this run's camera streams could not be read, so what this run applies to each camera is unknown and no take is recorded. Start the capture stack again.";
    const cameras = OVERVIEW_FIXTURE.cameras.map((camera) => ({ ...camera, rectified: null }));
    await renderDialog({}, fakeHeadsetBackend({ cameras, camera_job: JOB_FAILED_FIXTURE, rectification: { restart_needed: false, streams_reported: false, notes: [note] } }));
    fireEvent.click(button("Back to set up"));
    // The backend's sentence leads the step, as it was sent.
    const said = screen.getByRole("note");
    expect([said.textContent, said.className]).toEqual([note, "calib-notice calib-notice--pending"]);
    // Ahead of every card of the step.
    expect(said.compareDocumentPosition(region("Camera")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // Nothing reads as if the video were corrected, and nothing as if it were not.
    expect(screen.queryByText(RECTIFIED_WORDS, { exact: false })).toBeNull();
    expect(Array.from(select("What to solve").options).map((option) => option.disabled)).toEqual([false, false, false]);
    expect(problem()).toBe("This camera's lens cannot be calibrated while it is not known whether its video is being corrected.");
    expect([held(button("Continue to recording")), held(button("Solve the last take again"))]).toEqual([true, true]);
    // The position is solved from whatever picture the camera gives, so that take is not held here.
    fireEvent.change(select("What to solve"), { target: { value: "extrinsic" } });
    expect([problem(), held(button("Continue to recording"))]).toEqual(["", false]);
  });

  it("shows every note the overview carries on the run, and none on a run it has nothing to say of", async () => {
    const notes = ["The launcher takes camera cam_b for the left wrist and applies that role's correction to it.", "plan.json leads a note that is shown as sent."];
    await renderDialog({}, fakeHeadsetBackend({ rectification: { restart_needed: false, streams_reported: true, notes } }));
    expect(screen.getAllByRole("note").map((note) => note.textContent)).toEqual(notes);
    expect([problem(), held(button("Continue to recording"))]).toEqual(["", false]);
    cleanup();
    await renderDialog({}, fakeHeadsetBackend({ rectification: { restart_needed: false, streams_reported: true, notes: [] } }));
    expect(screen.queryByRole("note")).toBeNull();
    cleanup();
    // A backend that sends no notes, or something else in their place, has none.
    await renderDialog({}, fakeHeadsetBackend({ rectification: { restart_needed: false, notes: "soon" as unknown as string[] } }));
    expect(screen.queryByRole("note")).toBeNull();
  });

  it("shows the backend's own refusal when a take or a solve of such a camera is asked for all the same", async () => {
    const refusal = "this camera's video is being corrected; start the capture stack without rectification to calibrate its lens";
    // The overview was read before the capture stack was started again with a correction.
    const backend = fakeHeadsetBackend({ camera_job: JOB_FAILED_FIXTURE });
    backend.recorder.start.mockRejectedValueOnce(new SettingsHttpError(refusal, 409));
    backend.solve.mockRejectedValueOnce(new SettingsHttpError(refusal, 409));
    await renderDialog({}, backend);
    fireEvent.click(button("Record again"));
    fireEvent.click(button("Start recording"));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe(`Not started: ${refusal}`);
    fireEvent.click(button("Back to set up"));
    await settle();
    fireEvent.click(button("Solve the last take again"));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe(`The solve did not start: ${refusal}`);
    // A take recorded corrected that is offered to a lens solve is refused in the backend's words as well.
    const corrected = "this take was recorded corrected: its lens cannot be solved from it";
    backend.solve.mockRejectedValueOnce(new SettingsHttpError(corrected, 409));
    fireEvent.click(button("Try the solve again"));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe(`The solve did not start: ${corrected}`);
  });
});

describe("the live check on Set up", () => {
  const card = () => region("Check the installed calibration");

  it("starts a check of the head camera against the board on the form, with nothing recorded, and stops it on the way to recording", async () => {
    const backend = fakeHeadsetBackend();
    const { check } = backend;
    await renderDialog({}, backend);
    expect(within(card()).getByText(/Nothing is solved, recorded or changed\./)).toBeTruthy();
    fireEvent.change(field("Square size (mm)"), { target: { value: "50" } });
    fireEvent.click(within(card()).getByRole("button", { name: "Start check" }));
    await settle();
    expect(check.start).toHaveBeenCalledWith("tok", { board: expect.objectContaining({ square_length_m: 0.05 }) });
    expect(within(card()).getByText(CHECK_FIXTURE.note)).toBeTruthy();
    // Nothing of a take was asked for: the recorder was not touched.
    expect(backend.recorder.start).not.toHaveBeenCalled();
    fireEvent.click(button("Continue to recording"));
    await settle();
    expect(check.stop).toHaveBeenCalledWith("tok");
  });

  it("says why there is nothing to check while a head camera file is not installed, and starts nothing", async () => {
    const backend = fakeHeadsetBackend(WITHOUT_INTRINSICS);
    const { check } = backend;
    await renderDialog({}, backend);
    expect(within(card()).getByText("Install the head camera's intrinsics and its position on the headset first.")).toBeTruthy();
    fireEvent.click(within(card()).getByRole("button", { name: "Start check" }));
    await settle();
    expect(check.start).not.toHaveBeenCalled();
  });

  it("says that the check joins the video room while it runs when the head camera reaches the backend that way, and only then", async () => {
    await renderDialog({}, fakeHeadsetBackend());
    expect(within(card()).queryByText(CHECK_JOINS_ROOM)).toBeNull();
    cleanup();
    // The backend says of the head camera that it arrives over the video room; a wrist camera that does is not what the check looks at.
    const inRoom = (role: string) => OVERVIEW_FIXTURE.cameras.map((camera) => ({ ...camera, video_room: camera.role === role }));
    await renderDialog({}, fakeHeadsetBackend({ cameras: inRoom("wrist_left") }));
    expect(within(card()).queryByText(CHECK_JOINS_ROOM)).toBeNull();
    cleanup();
    await renderDialog({}, fakeHeadsetBackend({ cameras: inRoom("ego") }));
    expect(within(card()).getByText(CHECK_JOINS_ROOM)).toBeTruthy();
  });
});

describe("a camera that sends another size of picture than its lens file was solved at", () => {
  const LENS = "head_camera_intrinsics.json was solved on a 640x480 picture, and this camera now sends 1280x960. A solve from this take replaces it with one for the new size: if the size changed by mistake, set the camera's picture mode back before recording";
  const POSITION = "head_camera_intrinsics.json is for a 640x480 picture, and this camera now sends 1280x960, so the camera's position cannot be solved against it. Solve the lens as well, or set the camera's picture mode back before recording";
  /** The fixture's cameras with the head camera's picture another size than its lens file's. */
  const resized = OVERVIEW_FIXTURE.cameras.map((camera) => (camera.role === "ego" ? { ...camera, picture_notes: { lens: LENS, position: POSITION } } : { ...camera, picture_notes: { lens: null, position: null } }));

  it("says so on Set up before anything is recorded, in the backend's words for the take chosen, and still lets it start", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ cameras: resized }));
    // A take that solves the lens would replace the file made at the other size.
    const said = screen.getByText(`Picture size changed: ${LENS}.`);
    expect(said.className).toBe("settings-note tone-warning");
    expect(screen.queryByText(`Picture size changed: ${POSITION}.`)).toBeNull();
    fireEvent.change(select("What to solve"), { target: { value: "intrinsic" } });
    expect(screen.getByText(`Picture size changed: ${LENS}.`)).toBeTruthy();
    // A take of the position alone builds on that file, and is told it cannot.
    fireEvent.change(select("What to solve"), { target: { value: "extrinsic" } });
    expect(screen.getByText(`Picture size changed: ${POSITION}.`)).toBeTruthy();
    expect(screen.queryByText(`Picture size changed: ${LENS}.`)).toBeNull();
    // It tells and holds nothing: the start is not a problem, and the take is recorded as chosen.
    expect(problem()).toBe("");
    await startRecording();
    expect(backend.recorder.start.mock.calls[0][1]).toMatchObject({ role: "ego", mode: "extrinsic" });
  });

  it("says nothing for a camera whose picture is the size of its file, and nothing when the backend does not say", async () => {
    await renderDialog({}, fakeHeadsetBackend({ cameras: resized }));
    fireEvent.change(select("Camera"), { target: { value: "wrist_left" } });
    expect(screen.queryByText(/Picture size changed/)).toBeNull();
    cleanup();
    await renderDialog();
    expect(screen.queryByText(/Picture size changed/)).toBeNull();
  });
});

describe("Record", () => {
  it("starts the take with the role, the mode, the operator and the board in meters", async () => {
    const { backend } = await renderDialog();
    fireEvent.change(field("Squares across"), { target: { value: "11" } });
    fireEvent.change(field("Square size (mm)"), { target: { value: "42.5" } });
    fireEvent.change(field("Marker size (mm)"), { target: { value: "31" } });
    fireEvent.change(select("Marker dictionary"), { target: { value: "DICT_6X6_250" } });
    fireEvent.change(select("What to solve"), { target: { value: "intrinsic" } });
    fireEvent.click(button("Continue to recording"));
    expect(currentStep()).toBe("Record");
    // The recorder shows how to move and starts nothing by itself.
    expect(within(screen.getByRole("list", { name: "How to record" })).getAllByRole("listitem")).toHaveLength(5);
    expect(backend.recorder.start).not.toHaveBeenCalled();
    fireEvent.click(button("Start recording"));
    await settle();
    expect(backend.recorder.start).toHaveBeenCalledWith("tok", {
      tool: "camera",
      role: "ego",
      mode: "intrinsic",
      board: { charuco_squares: [11, 9], square_length_m: 0.0425, marker_length_m: 0.031, aruco_dict: "DICT_6X6_250" },
      operator: "alex",
      model: "pinhole",
    });
  });

  it("goes back to Set up with the choices kept, but not while a take is being recorded", async () => {
    await renderDialog();
    fireEvent.change(field("Squares across"), { target: { value: "11" } });
    fireEvent.click(button("Continue to recording"));
    fireEvent.click(button("Back to set up"));
    expect(currentStep()).toBe("Set up");
    expect(field("Squares across").value).toBe("11");
    await startRecording();
    expect(held(button("Back to set up"))).toBe(true);
    // Held, it keeps the focus it has and a press leaves the recorder where it is.
    button("Back to set up").focus();
    fireEvent.click(button("Back to set up"));
    expect([currentStep(), document.activeElement === button("Back to set up")]).toEqual(["Record", true]);
  });

  it("stays on Record with the recorder's own word when the take was discarded or not kept", async () => {
    const { backend } = await renderDialog();
    await startRecording();
    fireEvent.click(button("Discard"));
    await settle();
    expect(currentStep()).toBe("Record");
    expect(screen.getByRole("alert").textContent).toBe("The take was discarded.");
    expect(backend.solve).not.toHaveBeenCalled();
    expect(held(button("Back to set up"))).toBe(false);
  });
});

describe("Solve", () => {
  it("starts the solve by itself once the take is kept, for that take and the choices on Set up", async () => {
    const { backend } = await renderDialog();
    fireEvent.change(field("Square size (mm)"), { target: { value: "42.5" } });
    await recordAndKeep();
    expect(backend.solve).toHaveBeenCalledTimes(1);
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "ego", mode: "both", take: SAVED_TAKE, camera_latency_ms: null, board: { ...BOARD_FIXTURE, square_length_m: 0.0425 }, model: "pinhole" });
    expect(currentStep()).toBe("Solve");
  });

  it("shows the solve's progress and what it is doing, read about once a second", async () => {
    const { backend } = await renderDialog();
    await recordAndKeep();
    const bar = screen.getByRole("progressbar", { name: "Solve progress" }) as HTMLProgressElement;
    expect([bar.value, bar.max]).toEqual([0, 1]);
    expect(within(region("Solving")).getByRole("status").textContent).toBe("Reading the take");
    expect(SOLVE_POLL_MS).toBe(1_000);
    const reads = backend.loadJob.mock.calls.length;
    expect(backend.loadJob).toHaveBeenLastCalledWith("tok", expect.any(AbortSignal));
    backend.job = JOB_RUNNING_FIXTURE;
    await settle(SOLVE_POLL_MS - 1);
    expect(backend.loadJob).toHaveBeenCalledTimes(reads);
    await settle(1);
    expect(backend.loadJob).toHaveBeenCalledTimes(reads + 1);
    expect(bar.value).toBeCloseTo(0.41);
    expect(within(region("Solving")).getByRole("status").textContent).toBe("Looking for the board: frame 740 of 1800");
    // Nothing on this step restarts or leaves the solve while it runs.
    expect(screen.queryByRole("button", { name: "Record again" })).toBeNull();
  });

  it("never has two reads of the solve in flight", async () => {
    const backend = fakeHeadsetBackend({ camera_job: JOB_RUNNING_FIXTURE });
    const reads: Array<(job: CameraJob) => void> = [];
    backend.loadJob.mockImplementation(() => new Promise<CameraJob>((resolve) => reads.push(resolve)));
    await renderDialog({}, backend);
    expect(reads).toHaveLength(1);
    await settle(5 * SOLVE_POLL_MS);
    expect(reads).toHaveLength(1);
    await act(async () => reads[0]({ ...JOB_RUNNING_FIXTURE, progress: 0.6 }));
    await settle(SOLVE_POLL_MS - 1);
    expect(reads).toHaveLength(1);
    await settle(1);
    expect(reads).toHaveLength(2);
  });

  it("says the progress is not updating when a read fails, and carries on reading", async () => {
    const backend = fakeHeadsetBackend({ camera_job: JOB_RUNNING_FIXTURE });
    backend.loadJob.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    await renderDialog({}, backend);
    expect(screen.getByText("The progress is not updating: the backend did not answer in time")).toBeTruthy();
    await settle(SOLVE_POLL_MS);
    expect(screen.queryByText(/The progress is not updating/)).toBeNull();
    expect(backend.loadJob).toHaveBeenCalledTimes(2);
  });

  it("says why the solve failed and offers to record again or go back", async () => {
    const { backend } = await renderDialog();
    await recordAndKeep();
    backend.job = JOB_FAILED_FIXTURE;
    await settle(SOLVE_POLL_MS);
    expect(screen.getByRole("alert").textContent).toBe("The solve failed: the board was found in too few frames to solve from");
    expect(currentStep()).toBe("Solve");
    const reads = backend.loadJob.mock.calls.length;
    await settle(3 * SOLVE_POLL_MS);
    expect(backend.loadJob).toHaveBeenCalledTimes(reads);
    fireEvent.click(button("Record again"));
    expect(currentStep()).toBe("Record");
    expect(button("Start recording")).toBeTruthy();
  });

  it("says why the solve did not start, and tries again for the same take on request", async () => {
    const backend = fakeHeadsetBackend();
    backend.solve.mockRejectedValueOnce(new SettingsHttpError("a take is being written; try again in a moment", 409));
    await renderDialog({}, backend);
    await recordAndKeep();
    expect(screen.getByRole("alert").textContent).toBe("The solve did not start: a take is being written; try again in a moment");
    expect(screen.getAllByRole("button").map((each) => each.textContent)).toEqual(["Close", "Try the solve again", "Record again", "Back to set up"]);
    fireEvent.click(button("Try the solve again"));
    await settle();
    expect(backend.solve).toHaveBeenCalledTimes(2);
    expect(backend.solve.mock.calls[1][1].take).toBe(SAVED_TAKE);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByRole("progressbar")).toBeTruthy();
  });

  it("keeps keyboard focus in the dialog when Try the solve again is pressed and goes away with its row", async () => {
    const backend = fakeHeadsetBackend();
    backend.solve.mockRejectedValueOnce(new SettingsHttpError("a take is being written; try again in a moment", 409));
    // The retry is held on its way, so the row of buttons is gone while the step is still Solve.
    backend.solve.mockImplementationOnce(() => new Promise(() => {}));
    await renderDialog({}, backend);
    await recordAndKeep();
    const dialog = screen.getByRole("dialog", { name: "Headset calibration" });
    const retry = button("Try the solve again");
    retry.focus();
    expect(document.activeElement).toBe(retry);
    fireEvent.click(retry);
    expect(screen.queryByRole("button", { name: "Try the solve again" })).toBeNull();
    expect(currentStep()).toBe("Solve");
    expect(document.activeElement).toBe(dialog);
    await settle(3 * SOLVE_POLL_MS);
    expect(document.activeElement).toBe(dialog);
  });

  it("says which camera and take a solve under way is of", async () => {
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ camera_job: { ...JOB_RUNNING_FIXTURE, role: "wrist_left", mode: "intrinsic", take: OLD_TAKE } }));
    expect(within(region("Solving")).getByText(`Left wrist · ${STANDARD} · ${OLD_TAKE}`)).toBeTruthy();
  });

  it("says so when the backend no longer has the solve it was following", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ camera_job: JOB_RUNNING_FIXTURE }));
    backend.job = { state: "idle" };
    await settle(SOLVE_POLL_MS);
    expect(screen.getByText("No solve is running or finished on the backend any more.")).toBeTruthy();
    expect(button("Back to set up")).toBeTruthy();
  });
});

describe("Result", () => {
  /** The dialog opened on a finished solve. */
  const renderResult = (job: CameraJob = JOB_DONE_FIXTURE) => renderDialog({}, fakeHeadsetBackend({ camera_job: job }));

  it("comes up by itself when the solve finishes", async () => {
    const { backend } = await renderDialog();
    await recordAndKeep();
    backend.job = JOB_DONE_FIXTURE;
    await settle(SOLVE_POLL_MS);
    expect(currentStep()).toBe("Result");
    expect(region("Result")).toBeTruthy();
    const reads = backend.loadJob.mock.calls.length;
    await settle(3 * SOLVE_POLL_MS);
    expect(backend.loadJob).toHaveBeenCalledTimes(reads);
  });

  it("shows the overall grade and each part's as a word in its own colour", async () => {
    await renderResult();
    const grades = () => ["Result", "Intrinsics", "Position on the headset"].map((name) => region(name).querySelector(".calib-grade")).map((grade) => [grade?.textContent, grade?.className]);
    expect(grades()).toEqual([
      ["Excellent", "calib-grade calib-grade--excellent"],
      ["Excellent", "calib-grade calib-grade--excellent"],
      ["Excellent", "calib-grade calib-grade--excellent"],
    ]);
    cleanup();
    await renderResult(doneJob({ grade: { overall: "bad", intrinsics: "acceptable", extrinsics: "bad", field_of_view: "Corners seen out to 37 degrees from the axis.", feedback: [] } }));
    expect(grades()).toEqual([
      ["Needs repeating", "calib-grade calib-grade--bad"],
      ["Acceptable", "calib-grade calib-grade--acceptable"],
      ["Needs repeating", "calib-grade calib-grade--bad"],
    ]);
  });

  it("shows a grade it has no word for as the backend named it", async () => {
    await renderResult(doneJob({ grade: { overall: "provisional", intrinsics: "excellent", extrinsics: null, field_of_view: "Corners seen out to 37 degrees from the axis.", feedback: [] } }));
    const overall = region("Result").querySelector(".calib-grade");
    expect([overall?.textContent, overall?.className]).toEqual(["Provisional", "calib-grade calib-grade--unknown"]);
    expect(region("Position on the headset").querySelector(".calib-grade")).toBeNull();
  });

  it("says how far the camera lagged the tracking only when the take itself showed it", async () => {
    await renderResult();
    expect(figuresOf("Position on the headset")).not.toHaveProperty("Camera lag");
    cleanup();
    const found = JOB_DONE_FIXTURE.result?.extrinsics ?? {};
    await renderResult(doneJob({ extrinsics: { ...found, camera_lag_ms: 80, camera_lag_found: true } }));
    expect(figuresOf("Position on the headset")["Camera lag"]).toBe("80 ms, found from this take");
    cleanup();
    // A lag the solve was given, or one it looked for and did not find, is not presented as a finding.
    await renderResult(doneJob({ extrinsics: { ...found, camera_lag_ms: 0, camera_lag_found: false } }));
    expect(figuresOf("Position on the headset")).not.toHaveProperty("Camera lag");
  });

  it("shows the solved intrinsics and the camera's position on the headset in figures", async () => {
    await renderResult();
    expect(figuresOf("Intrinsics")).toEqual({
      "Lens model": "Standard (radial-tangential)",
      "Reprojection error": "0.31 px",
      "Focal length": "505.2 × 504.8 px",
      "Principal point": "318.9, 241.3 px",
      "Distortion (k1, k2, p1, p2, k3)": "-0.31, 0.12, 0, 0, -0.02",
      Views: "28 used, 2 removed as outliers",
      "Picture size": "640 × 480",
      "Corners seen out to": "36.9° from the optical axis",
      "Picture's own corner": "38.4° from the optical axis",
    });
    expect(figuresOf("Position on the headset")).toEqual({
      Method: "PARK",
      "Board spread": "2.9 mm",
      "Pose fit": "0.40 px",
      Views: "26",
      "Camera position": "78.0 mm forward, 1.5 mm left, -21.0 mm up",
      "Head rotation": "14.0° mean, 2.1° least, 41.0° most",
    });
    expect(within(region("Result")).getByText(`Ego (head) · ${STANDARD} · ${SAVED_TAKE}`)).toBeTruthy();
  });

  it("shows a fisheye solve's model, its four coefficients, and how far out the lens was seen against the picture's own corner", async () => {
    await renderResult(doneJob({ intrinsics: FISHEYE_INTRINSICS_FIXTURE }, { model: "fisheye" }));
    expect(figuresOf("Intrinsics")).toEqual({
      "Lens model": "Fisheye",
      "Reprojection error": "0.42 px",
      "Focal length": "612.4 × 611.9 px",
      "Principal point": "958.1, 541.7 px",
      "Distortion (k1, k2, k3, k4)": "-0.0312, 0.0041, -0.0018, 0.0003",
      Views: "52 used, 3 removed as outliers",
      "Picture size": "1920 × 1080",
      "Corners seen out to": "58.3° from the optical axis",
      "Picture's own corner": "66.1° from the optical axis",
    });
    expect(within(region("Result")).getByText(`Ego (head) · Fisheye lens model · ${SAVED_TAKE}`)).toBeTruthy();
    // Nothing is said of a field-of-view scale: a fisheye solve has none.
    expect(region("Intrinsics").textContent).not.toMatch(/field-of-view scale/i);
  });

  it("says so when the picture's own corner lies past what the solved lens model reaches", async () => {
    await renderResult(doneJob({ intrinsics: { ...FISHEYE_INTRINSICS_FIXTURE, field_angle_deg: { seen: 71.2, picture_corner: null } } }, { model: "fisheye" }));
    expect([figuresOf("Intrinsics")["Corners seen out to"], figuresOf("Intrinsics")["Picture's own corner"]]).toEqual(["71.2° from the optical axis", "past what this lens model reaches"]);
  });

  it("names the coefficients only when the model and their number say which they are, and shows a model it has no words for as it came", async () => {
    const found = JOB_DONE_FIXTURE.result?.intrinsics ?? {};
    // Eight radial-tangential coefficients are in another order than five.
    await renderResult(doneJob({ intrinsics: { ...found, dist_coeffs: [0.1, 0.2, 0, 0, 0.3, 0.4, 0.5, 0.6] } }));
    expect(figuresOf("Intrinsics").Distortion).toBe("0.1, 0.2, 0, 0, 0.3, 0.4, 0.5, 0.6");
    cleanup();
    await renderResult(doneJob({ intrinsics: { ...found, model: "omnidirectional" as never } }));
    expect([figuresOf("Intrinsics")["Lens model"], figuresOf("Intrinsics").Distortion]).toEqual(["omnidirectional", "-0.31, 0.12, 0, 0, -0.02"]);
    cleanup();
    // A result that names no model is shown with the one the solve was asked for.
    const { model: _model, ...unnamed } = found;
    await renderResult(doneJob({ intrinsics: unnamed }, { model: "fisheye" }));
    expect(figuresOf("Intrinsics")["Lens model"]).toBe("Fisheye");
  });

  it("leaves out a figure the backend did not send", async () => {
    await renderResult(doneJob({ intrinsics: { rms_px: 0.31, fx: 505.2 }, extrinsics: { best_method: "PARK", camera_position_mm: { forward: 78.0 } } }, { model: null }));
    expect(figuresOf("Intrinsics")).toEqual({ "Reprojection error": "0.31 px" });
    expect(figuresOf("Position on the headset")).toEqual({ Method: "PARK" });
  });

  it("says so when the backend does not say which take a result is of", async () => {
    const { take: _take, ...unnamed } = JOB_DONE_FIXTURE;
    await renderResult(unnamed);
    expect(within(region("Result")).getByText("The backend did not say which take this result is of.")).toBeTruthy();
    expect(within(region("Result")).getByText(`Ego (head) · ${STANDARD}`)).toBeTruthy();
    cleanup();
    await renderResult();
    expect(screen.queryByText("The backend did not say which take this result is of.")).toBeNull();
  });

  it("shows the field-of-view line and each sentence of advice", async () => {
    const feedback = ["Intrinsics error is 0.72 px (excellent is under 0.5): record again moving more slowly.", "Corners were seen only out to 41 degrees while the picture's corner lies at 66: take the board into the corners of the picture."];
    await renderResult(doneJob({ grade: { overall: "acceptable", intrinsics: "acceptable", extrinsics: "excellent", field_of_view: "Corners seen out to 41 degrees from the axis.", feedback } }));
    expect(within(region("Result")).getByText("Corners seen out to 41 degrees from the axis.")).toBeTruthy();
    expect(within(screen.getByRole("list", { name: "What to improve" })).getAllByRole("listitem").map((line) => line.textContent)).toEqual(feedback);
    cleanup();
    await renderResult();
    expect(screen.queryByRole("list", { name: "What to improve" })).toBeNull();
  });

  it("shows only the part the mode solved", async () => {
    const intrinsicsOnly = doneJob({ extrinsics: null, grade: { overall: "excellent", intrinsics: "excellent", extrinsics: null, field_of_view: "Corners seen out to 37 degrees from the axis.", feedback: [] } }, { mode: "intrinsic" });
    await renderResult(intrinsicsOnly);
    expect(region("Intrinsics")).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Position on the headset" })).toBeNull();
    expect(screen.getAllByRole("button").map((each) => each.textContent)).toEqual(["Close", "Install intrinsics", "Record again", "Back to set up"]);
  });

  it("says why a solve of both parts found the intrinsics but not the camera's position", async () => {
    const reason = "the head barely moved during the take: move and turn it in every direction";
    await renderResult(doneJob({ extrinsics: null, extrinsics_problem: reason, grade: { overall: "excellent", intrinsics: "excellent", extrinsics: null, field_of_view: "Corners seen out to 37 degrees from the axis.", feedback: [] } }));
    expect(within(region("Result")).getByText(`The camera's position on the headset was not solved: ${reason}`)).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Position on the headset" })).toBeNull();
    expect(region("Intrinsics")).toBeTruthy();
  });

  it("shows the picked frames as thumbnails fetched with the control token, and lets go of them when it leaves", async () => {
    const { backend, unmount } = await renderResult();
    const strip = screen.getByRole("list", { name: "Picked frames" });
    expect(screen.getByText("The solve found the board near 28 of the 30 places it looked. Each frame is shown with the corners found in it.")).toBeTruthy();
    expect(backend.loadPick.mock.calls.map(([token, index]) => [token, index])).toEqual([["tok", 0], ["tok", 1], ["tok", 2]]);
    const pictures = within(strip).getAllByRole("img") as HTMLImageElement[];
    expect(pictures.map((picture) => [picture.getAttribute("src"), picture.alt])).toEqual([
      ["blob:frame-0", "Picked frame 1, with the corners found in it"],
      ["blob:frame-1", "Picked frame 2, with the corners found in it"],
      ["blob:frame-2", "Picked frame 3, with the corners found in it"],
    ]);
    expect(URL.revokeObjectURL).not.toHaveBeenCalled();
    unmount();
    expect(vi.mocked(URL.revokeObjectURL).mock.calls.map(([url]) => url).sort()).toEqual(["blob:frame-0", "blob:frame-1", "blob:frame-2"]);
  });

  it("fetches a picked frame only once it scrolls into view", async () => {
    /** An observer the test fires by hand, as the browser would when a frame scrolls into view. */
    class Observer {
      static all: Observer[] = [];
      targets: Element[] = [];
      constructor(readonly notify: (entries: Array<{ isIntersecting: boolean }>) => void) {
        Observer.all.push(this);
      }
      observe(target: Element) {
        this.targets.push(target);
      }
      disconnect() {
        this.targets = [];
      }
    }
    vi.stubGlobal("IntersectionObserver", Observer);
    const { backend } = await renderResult();
    const strip = screen.getByRole("list", { name: "Picked frames" });
    expect(within(strip).getAllByRole("listitem").map((frame) => frame.textContent)).toEqual(["1", "2", "3"]);
    expect(backend.loadPick).not.toHaveBeenCalled();
    // The second frame comes into view; a frame merely observed again while out of view stays unfetched.
    const second = Observer.all.find((observer) => observer.targets[0] === within(strip).getAllByRole("listitem")[1]) as Observer;
    await act(async () => Observer.all[0].notify([{ isIntersecting: false }]));
    await act(async () => second.notify([{ isIntersecting: true }]));
    await settle();
    expect(backend.loadPick.mock.calls.map(([, index]) => index)).toEqual([1]);
    expect(within(strip).getAllByRole("img")).toHaveLength(1);
    expect(second.targets).toEqual([]);
  });

  it("marks a picked frame that could not be fetched, without losing the others", async () => {
    const backend = fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE });
    backend.loadPick.mockImplementation(async (_token: string, index: number) => {
      if (index === 1) throw new SettingsHttpError("no such picked frame", 404);
      return new Blob([`frame ${index}`]);
    });
    await renderDialog({}, backend);
    const frames = within(screen.getByRole("list", { name: "Picked frames" })).getAllByRole("listitem");
    expect(frames.map((frame) => frame.querySelector("img") !== null)).toEqual([true, false, true]);
    expect([frames[1].textContent, frames[1].querySelector("span")?.title]).toEqual(["Unavailable", "no such picked frame"]);
  });

  it("says so when the solve has no picked frame to show", async () => {
    const { backend } = await renderResult(doneJob({ picks: { wanted: 30, found: 0, images: 0 } }));
    expect(screen.getByText("No picked frame is available to show.")).toBeTruthy();
    expect(backend.loadPick).not.toHaveBeenCalled();
  });

  it("installs each part the policy allows with the operator's name, and says which files were installed", async () => {
    const { backend } = await renderResult();
    const reads = backend.loadOverview.mock.calls.length;
    const install = within(region("Intrinsics")).getByRole("button", { name: "Install intrinsics" });
    install.focus();
    fireEvent.click(install);
    await settle();
    expect(backend.install).toHaveBeenCalledWith("tok", "alex", ["intrinsics"], SOLVE_ID_FIXTURE);
    // The button stays to hold focus and says the part is installed; pressing it again installs nothing.
    expect([install.textContent, install.getAttribute("aria-disabled"), document.activeElement === install]).toEqual(["✓ Installed", "true", true]);
    fireEvent.click(install);
    expect(backend.install).toHaveBeenCalledTimes(1);
    expect(within(region("Result")).getByRole("status").textContent).toBe("Installed on this station from this solve: head_camera_intrinsics.json.");
    // What is installed changed, so Set up's list is read again; the dialog stays on the result.
    expect(backend.loadOverview).toHaveBeenCalledTimes(reads + 1);
    expect(currentStep()).toBe("Result");
    fireEvent.click(within(region("Position on the headset")).getByRole("button", { name: "Install position" }));
    await settle();
    expect(backend.install).toHaveBeenLastCalledWith("tok", "alex", ["extrinsics"], SOLVE_ID_FIXTURE);
    expect(within(region("Result")).getByRole("status").textContent).toBe("Installed on this station from this solve: head_camera_intrinsics.json, head_camera_extrinsics.json.");
    // The pictures stay as they were: only the job's list of installed files changed.
    expect(backend.loadPick).toHaveBeenCalledTimes(3);
  });

  it("marks both parts installed when installing the position also installed the intrinsics it was solved with", async () => {
    const { backend } = await renderResult();
    const note = "Installing the position also installs these intrinsics: it is only right for the camera matrix it was solved with.";
    expect(within(region("Position on the headset")).getByText(note)).toBeTruthy();
    backend.install.mockResolvedValueOnce({ ...JOB_DONE_FIXTURE, installed: ["head_camera_intrinsics.json", "head_camera_extrinsics.json"] });
    fireEvent.click(within(region("Position on the headset")).getByRole("button", { name: "Install position" }));
    await settle();
    expect(backend.install).toHaveBeenCalledWith("tok", "alex", ["extrinsics"], SOLVE_ID_FIXTURE);
    // The intrinsics went in with it: their button is spent as well, and the note has nothing left to announce.
    expect(within(region("Intrinsics")).getByRole("button").textContent).toBe("✓ Installed");
    expect(within(region("Position on the headset")).getByRole("button").textContent).toBe("✓ Installed");
    expect(screen.queryByText(note)).toBeNull();
  });

  it("says what an install means for the takes recorded next, as the backend puts it", async () => {
    const { backend } = await renderResult();
    // No recording batch was open: there is nothing to say.
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(region("Result").querySelectorAll("p.settings-note")).toHaveLength(1);
    // A batch stays open that does not hold the files, because a take was being written: the operator has to act.
    const needed = "The batch that is open does not carry this calibration: start a new batch on the recording page, and the takes after it will.";
    backend.install.mockImplementationOnce(async () => ({ ...backend.job, installed: ["head_camera_intrinsics.json", "head_camera_extrinsics.json"], recording_batch: { ended: false, new_batch_needed: true, note: needed } }));
    fireEvent.click(button("Install position"));
    await settle();
    const warning = within(region("Result")).getByRole("alert");
    expect([warning.textContent, warning.className]).toEqual([needed, "settings-note tone-warning"]);
  });

  it("says so when an install started a new batch for the takes recorded next", async () => {
    const { backend } = await renderResult();
    const ended = "A new batch was started, so the takes recorded from now on carry this calibration.";
    backend.install.mockImplementationOnce(async () => ({ ...backend.job, installed: ["head_camera_intrinsics.json"], recording_batch: { ended: true, new_batch_needed: false, note: ended } }));
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(within(region("Result")).getByText(ended).className).toBe("settings-note tone-positive");
    expect(within(region("Result")).queryByRole("alert")).toBeNull();
  });

  it("says what an install left wrong on the station, in the backend's sentence, and nothing where the reply has none", async () => {
    const { backend } = await renderResult();
    const left = "head_camera_extrinsics.json was solved under another lens calibration than the one now installed: run the headset calibration again for the position";
    backend.install.mockImplementationOnce(async () => ({ ...backend.job, installed: ["head_camera_intrinsics.json"], warning: left }));
    fireEvent.click(button("Install intrinsics"));
    await settle();
    const said = within(region("Result")).getByRole("alert");
    expect(said.textContent).toBe(`${left}.`);
    expect(said.className).toBe("settings-note tone-warning");
  });

  it("drops the note on the position once the intrinsics were installed by themselves, and still offers the position", async () => {
    await renderResult();
    const note = "Installing the position also installs these intrinsics: it is only right for the camera matrix it was solved with.";
    expect(screen.getByText(note)).toBeTruthy();
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(screen.queryByText(note)).toBeNull();
    expect(within(region("Position on the headset")).getByRole("button", { name: "Install position" })).toBeTruthy();
  });

  it("has no note about intrinsics on a position that was solved alone", async () => {
    const positionOnly = doneJob({ intrinsics: null, grade: { overall: "excellent", intrinsics: null, extrinsics: "excellent", field_of_view: "No lens was solved.", feedback: [] } }, { mode: "extrinsic" });
    await renderResult(positionOnly);
    expect(within(region("Position on the headset")).getByRole("button", { name: "Install position" })).toBeTruthy();
    expect(screen.queryByText(/Installing the position also installs these intrinsics/)).toBeNull();
    expect(screen.queryByRole("region", { name: "Intrinsics" })).toBeNull();
  });

  it("keeps the result on screen when the station's calibration cannot be read again after an install", async () => {
    const backend = fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE });
    await renderDialog({}, backend);
    backend.loadOverview.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).toHaveBeenCalledTimes(1);
    expect(region("Result")).toBeTruthy();
    expect(within(region("Intrinsics")).getByRole("button").textContent).toBe("✓ Installed");
    expect(screen.queryByText(/Calibration unavailable/)).toBeNull();
  });

  it("installs nothing when the backend holds another solve than the one shown, and shows that one uninstalled", async () => {
    const { backend } = await renderResult();
    const dialog = screen.getByRole("dialog", { name: "Headset calibration" });
    // Another browser had another take of the head camera solved since this result was read.
    const other = doneJob({ extrinsics: null, grade: { overall: "excellent", intrinsics: "excellent", extrinsics: null, field_of_view: "Corners seen out to 37 degrees from the axis.", feedback: [] } }, { mode: "intrinsic", take: NEW_TAKE, id: OTHER_SOLVE });
    backend.job = other;
    const install = button("Install intrinsics");
    install.focus();
    fireEvent.click(install);
    await settle();
    expect(backend.loadJob).toHaveBeenCalledWith("tok", expect.any(AbortSignal));
    expect(backend.install).not.toHaveBeenCalled();
    expect(screen.getByRole("alert").textContent).toBe("Nothing was installed: the backend no longer holds the solve that was shown here, because another was started since. What it holds now is shown instead.");
    // The other solve's result, with nothing on it marked as installed and no file reported as written.
    expect(within(region("Result")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
    expect(within(region("Intrinsics")).getByRole("button").textContent).toBe("Install intrinsics");
    expect(screen.queryByRole("region", { name: "Position on the headset" })).toBeNull();
    expect(within(region("Result")).queryByRole("status")).toBeNull();
    // The button that was pressed went with the result it belonged to; focus stays in the dialog.
    expect(document.activeElement).toBe(dialog);
    // The notice goes when the operator moves on.
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("drops the notice once something is installed from the solve it showed instead", async () => {
    const { backend } = await renderResult();
    backend.job = { ...JOB_DONE_FIXTURE, take: NEW_TAKE, id: OTHER_SOLVE };
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(screen.getByRole("alert").textContent).toMatch(/^Nothing was installed/);
    // The operator reviews the solve now shown and installs from it: "nothing was installed" no longer holds.
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(within(region("Result")).getByRole("status").textContent).toBe("Installed on this station from this solve: head_camera_intrinsics.json.");
  });

  it("does not carry a part's installed mark over to the solve that took this one's place", async () => {
    const { backend } = await renderResult();
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(within(region("Intrinsics")).getByRole("button").textContent).toBe("✓ Installed");
    // Another take of the head camera was solved since: its intrinsics were never installed from this page.
    backend.job = { ...JOB_DONE_FIXTURE, take: NEW_TAKE, id: OTHER_SOLVE };
    fireEvent.click(button("Install position"));
    await settle();
    expect(backend.install).toHaveBeenCalledTimes(1);
    expect(within(region("Result")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
    expect(within(region("Intrinsics")).getByRole("button").textContent).toBe("Install intrinsics");
    expect(within(region("Position on the headset")).getByRole("button").textContent).toBe("Install position");
    expect(within(region("Result")).queryByRole("status")).toBeNull();
  });

  it("takes the same take solved again for another solve: its figures are not the ones that were reviewed", async () => {
    const { backend } = await renderResult();
    const found = JOB_DONE_FIXTURE.result?.intrinsics ?? {};
    backend.job = doneJob({ intrinsics: { ...found, rms_px: 0.44, fx: 512.7 } }, { id: OTHER_SOLVE });
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).not.toHaveBeenCalled();
    expect(screen.getByRole("alert").textContent).toMatch(/^Nothing was installed/);
    expect(figuresOf("Intrinsics")["Reprojection error"]).toBe("0.44 px");
  });

  it("shows whatever the backend holds when that is no longer a finished solve", async () => {
    const { backend } = await renderResult();
    backend.job = { ...JOB_RUNNING_FIXTURE, take: NEW_TAKE, id: OTHER_SOLVE };
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).not.toHaveBeenCalled();
    expect(currentStep()).toBe("Solve");
    expect(screen.getByRole("alert").textContent).toMatch(/^Nothing was installed/);
    expect(within(region("Solving")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
  });

  it("says so when the solve was replaced in the moment the install was sent, and shows the solve that was installed from", async () => {
    const { backend } = await renderResult();
    const reads = backend.loadOverview.mock.calls.length;
    // The backend still held this solve when asked, and another by the time the install arrived.
    const other = doneJob({ extrinsics: null, grade: { overall: "excellent", intrinsics: "excellent", extrinsics: null, field_of_view: "Corners seen out to 37 degrees from the axis.", feedback: [] } }, { mode: "intrinsic", take: NEW_TAKE, id: OTHER_SOLVE, installed: ["head_camera_intrinsics.json"] });
    backend.install.mockResolvedValueOnce(other);
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe("The solve that was shown here was replaced just before it was installed: what was installed is from the solve shown now.");
    expect(within(region("Result")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
    expect(within(region("Result")).getByRole("status").textContent).toBe("Installed on this station from this solve: head_camera_intrinsics.json.");
    // Something was installed, so Set up's list is read again.
    expect(backend.loadOverview).toHaveBeenCalledTimes(reads + 1);
  });

  it("says the solve that was shown was the one installed when another was started while it was being installed", async () => {
    const { backend } = await renderResult();
    const reads = backend.loadOverview.mock.calls.length;
    // The backend wrote the files from the solve it held when asked. By the time it answered, another browser had
    // started a solve, and the answer describes that one: nothing is installed from it.
    const started: CameraJob = { ...JOB_RUNNING_FIXTURE, mode: "intrinsic", take: NEW_TAKE, id: OTHER_SOLVE };
    const needed = "The batch that is open does not carry this calibration: start a new batch on the recording page, and the takes after it will.";
    backend.install.mockImplementationOnce(async () => {
      backend.job = started;
      return { ...started, recording_batch: { ended: false, new_batch_needed: true, note: needed } };
    });
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).toHaveBeenCalledTimes(1);
    // What the install meant for the takes recorded next is said as after any other install.
    expect(screen.getAllByRole("alert").map((alert) => [alert.textContent, alert.className])).toEqual([
      ["Installed from the solve that was shown here. Another solve was started while it was being installed and is shown now: nothing is installed from that one.", "settings-note tone-warning"],
      [needed, "settings-note tone-warning"],
    ]);
    expect(screen.queryByText(/is from the solve shown now|Nothing was installed/)).toBeNull();
    // Something was installed, so Set up's list is read again; the other solve is followed from here on.
    expect(backend.loadOverview).toHaveBeenCalledTimes(reads + 1);
    expect(currentStep()).toBe("Solve");
    expect(within(region("Solving")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
    backend.job = doneJob({ extrinsics: null, grade: { overall: "excellent", intrinsics: "excellent", extrinsics: null, field_of_view: "Corners seen out to 37 degrees from the axis.", feedback: [] } }, { mode: "intrinsic", take: NEW_TAKE, id: OTHER_SOLVE });
    await settle(SOLVE_POLL_MS);
    // Its result comes up with nothing marked or reported as installed, under the same notice.
    expect(within(region("Intrinsics")).getByRole("button").textContent).toBe("Install intrinsics");
    expect(within(region("Result")).queryByRole("status")).toBeNull();
    expect(screen.getAllByRole("alert")).toHaveLength(2);
    // The notice and the batch's line go when the operator moves on.
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("takes a finished solve that names no installed file of the part for one started during the install as well", async () => {
    const { backend } = await renderResult();
    const other = doneJob({}, { take: NEW_TAKE, id: OTHER_SOLVE, installed: ["head_camera_intrinsics.json"] });
    backend.install.mockImplementationOnce(async () => {
      backend.job = other;
      return { ...other, recording_batch: { ended: true, new_batch_needed: false, note: "A new batch was started, so the takes recorded from now on carry this calibration." } };
    });
    // The position was asked for; the other solve has only its intrinsics installed, by whoever started it.
    fireEvent.click(button("Install position"));
    await settle();
    expect(screen.getByRole("alert").textContent).toMatch(/^Installed from the solve that was shown here\./);
    expect(screen.getByText("A new batch was started, so the takes recorded from now on carry this calibration.").className).toBe("settings-note tone-positive");
    expect(within(region("Result")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
    expect(within(region("Position on the headset")).getByRole("button").textContent).toBe("Install position");
  });

  it("says why when the backend cannot be asked which solve it holds, and installs nothing", async () => {
    const { backend } = await renderResult();
    backend.loadJob.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).not.toHaveBeenCalled();
    expect(within(region("Intrinsics")).getByRole("alert").textContent).toBe("Not installed: the backend did not answer in time");
    expect(button("Install intrinsics")).toBeTruthy();
  });

  it("asks the install and the picked frames of the solve on screen by name", async () => {
    const { backend } = await renderResult({ ...JOB_DONE_FIXTURE, id: "solve-7" });
    expect(backend.loadPick.mock.calls.map(([token, index, , solve]) => [token, index, solve])).toEqual([["tok", 0, "solve-7"], ["tok", 1, "solve-7"], ["tok", 2, "solve-7"]]);
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).toHaveBeenCalledWith("tok", "alex", ["intrinsics"], "solve-7");
    expect(within(region("Intrinsics")).getByRole("button").textContent).toBe("✓ Installed");
  });

  it("installs nothing when a named solve is replaced between the look and the install, and shows the solve held instead", async () => {
    const { backend } = await renderResult({ ...JOB_DONE_FIXTURE, id: "solve-7" });
    // The same take solved again, to the same figures: only its name tells it from the one that was reviewed.
    const other: CameraJob = { ...JOB_DONE_FIXTURE, id: "solve-8" };
    backend.loadJob.mockImplementationOnce(async () => {
      const seen = backend.job;
      backend.job = other;
      return seen;
    });
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).toHaveBeenCalledTimes(1);
    expect(backend.job.installed).toEqual([]);
    expect(screen.getByRole("alert").textContent).toBe("Nothing was installed: the backend no longer holds the solve that was shown here, because another was started since. What it holds now is shown instead.");
    expect(within(region("Intrinsics")).getByRole("button").textContent).toBe("Install intrinsics");
    // The solve now on screen is installed by its own name.
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).toHaveBeenLastCalledWith("tok", "alex", ["intrinsics"], "solve-8");
    expect(within(region("Intrinsics")).getByRole("button").textContent).toBe("✓ Installed");
  });

  it("shows a conflict that is the install policy's as it came, when the named solve is still the one held", async () => {
    const backend = fakeHeadsetBackend({ camera_job: { ...JOB_DONE_FIXTURE, id: "solve-7" } });
    const reason = "The calibration directory changed since this solve was made. Solve the take again.";
    backend.install.mockRejectedValueOnce(new SettingsHttpError(reason, 409));
    backend.install.mockRejectedValueOnce(new SettingsHttpError(reason, 409));
    await renderDialog({}, backend);
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(within(region("Intrinsics")).getByRole("alert").textContent).toBe(`Not installed: ${reason}`);
    // The refusal stands as it came, too, when the backend cannot be asked which solve it holds by then.
    backend.loadJob.mockImplementationOnce(async () => backend.job).mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(within(region("Intrinsics")).getByRole("alert").textContent).toBe(`Not installed: ${reason}`);
  });

  it("gives the policy's reason in place of the button for a part that may not be installed", async () => {
    const reason = "Intrinsics are installed only when excellent, and this solve is acceptable at 0.72 px.";
    await renderResult(doneJob({ install: { intrinsics: { allowed: false, reason }, extrinsics: { allowed: true, reason: null } } }));
    expect(within(region("Intrinsics")).getByText(`Not installable: ${reason}`)).toBeTruthy();
    expect(within(region("Intrinsics")).queryByRole("button")).toBeNull();
    expect(within(region("Position on the headset")).getByRole("button", { name: "Install position" })).toBeTruthy();
  });

  it("offers no install for a part the backend gave no decision on", async () => {
    await renderResult(doneJob({ install: {} }));
    expect(within(region("Intrinsics")).getByText("Not installable: the install policy does not allow it")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Install/ })).toBeNull();
  });

  it("says why an install was refused, beside the part, and installs nothing", async () => {
    const backend = fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE });
    backend.install.mockRejectedValueOnce(new SettingsHttpError("the calibration directory could not be written", 409));
    await renderDialog({}, backend);
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(within(region("Intrinsics")).getByRole("alert").textContent).toBe("Not installed: the calibration directory could not be written");
    expect(within(region("Position on the headset")).queryByRole("alert")).toBeNull();
    expect(button("Install intrinsics")).toBeTruthy();
    expect(within(region("Result")).queryByRole("status")).toBeNull();
  });

  it("keeps the install button able to hold focus while it installs, and installs once", async () => {
    const backend = fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE });
    backend.install.mockImplementation(() => new Promise(() => {}));
    await renderDialog({}, backend);
    const install = button("Install intrinsics");
    install.focus();
    fireEvent.click(install);
    expect(install.textContent).toBe("Installing…");
    expect([install.disabled, install.getAttribute("aria-busy"), install.getAttribute("aria-disabled")]).toEqual([false, "true", "true"]);
    expect(document.activeElement).toBe(install);
    fireEvent.click(install);
    fireEvent.click(button("Install position"));
    // The install is sent once the backend has said it still holds this solve.
    await settle();
    expect(backend.install).toHaveBeenCalledTimes(1);
    expect(install.textContent).toBe("Installing…");
  });

  it("says which files an earlier opening already installed from this solve, and does not offer to install them again", async () => {
    const { backend } = await renderResult({ ...JOB_DONE_FIXTURE, installed: ["head_camera_intrinsics.json"] });
    expect(within(region("Result")).getByRole("status").textContent).toBe("Installed on this station from this solve: head_camera_intrinsics.json.");
    // A second install would archive the station's file and end the recording batch once more.
    const spent = within(region("Intrinsics")).getByRole("button");
    expect([spent.textContent, spent.getAttribute("aria-disabled")]).toEqual(["✓ Installed", "true"]);
    fireEvent.click(spent);
    await settle();
    expect(backend.install).not.toHaveBeenCalled();
    // The position is still to be installed, and no longer brings the intrinsics with it.
    expect(within(region("Position on the headset")).getByRole("button", { name: "Install position" })).toBeTruthy();
    expect(screen.queryByText(/Installing the position also installs these intrinsics/)).toBeNull();
  });

  it("shows a part as installed that went in before a later part of the same install failed, and reads the station's files again", async () => {
    const backend = fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE });
    await renderDialog({}, backend);
    const reads = backend.loadOverview.mock.calls.length;
    // Installing the position installs the intrinsics first; they were written, and the position could not be.
    const ended = "A new batch was started, so the takes recorded from now on carry this calibration.";
    const detail = `the calibration could not be written; head_camera_intrinsics.json was installed before that. ${ended}`;
    backend.install.mockImplementationOnce(async () => {
      backend.job = { ...backend.job, installed: ["head_camera_intrinsics.json"] };
      throw new InstallRefusal(detail, 503, ["head_camera_intrinsics.json"]);
    });
    fireEvent.click(button("Install position"));
    await settle();
    // The refusal stands under the part that did not go in, and says what became of the batch in its own words.
    expect(within(region("Position on the headset")).getByRole("alert").textContent).toBe(`Not installed: ${detail}`);
    expect(within(region("Position on the headset")).getByRole("button", { name: "Install position" })).toBeTruthy();
    expect(within(region("Result")).queryByText(ended)).toBeNull();
    // The part that did go in is installed, and is not offered again.
    const spent = within(region("Intrinsics")).getByRole("button");
    expect([spent.textContent, spent.getAttribute("aria-disabled")]).toEqual(["✓ Installed", "true"]);
    expect(within(region("Result")).getByRole("status").textContent).toBe("Installed on this station from this solve: head_camera_intrinsics.json.");
    expect(backend.loadOverview).toHaveBeenCalledTimes(reads + 1);
    // Set up lists the file as the station now has it.
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(currentStep()).toBe("Set up");
  });

  it("keeps the solve's log one click away", async () => {
    await renderResult();
    const log = document.querySelector("details.calib-log") as HTMLDetailsElement;
    expect(log.open).toBe(false);
    expect(log.querySelector("summary")?.textContent).toBe("Solve log");
    expect(Array.from(log.querySelectorAll("li")).map((line) => line.textContent)).toEqual(["head_cam: 1800 frames of 640x480.", "Board found near 28 of 30 targets."]);
  });

  it("records again with the same choices", async () => {
    const { backend } = await renderDialog();
    fireEvent.change(field("Square size (mm)"), { target: { value: "42.5" } });
    fireEvent.change(select("What to solve"), { target: { value: "intrinsic" } });
    await recordAndKeep();
    backend.job = JOB_DONE_FIXTURE;
    await settle(SOLVE_POLL_MS);
    fireEvent.click(button("Record again"));
    expect(currentStep()).toBe("Record");
    // The take that was just kept is not taken for a new one.
    fireEvent.click(button("Start recording"));
    await settle();
    expect(backend.recorder.start).toHaveBeenCalledTimes(2);
    expect(backend.recorder.start.mock.calls[1]).toEqual(backend.recorder.start.mock.calls[0]);
    expect(backend.recorder.start.mock.calls[1][1]).toMatchObject({ mode: "intrinsic", board: { square_length_m: 0.0425 } });
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(backend.solve).toHaveBeenCalledTimes(2);
  });
});

describe("opening the tool again", () => {
  it("resumes a solve that is still running", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ camera_job: JOB_RUNNING_FIXTURE }));
    expect(currentStep()).toBe("Solve");
    expect((screen.getByRole("progressbar") as HTMLProgressElement).value).toBeCloseTo(0.41);
    expect(backend.loadJob).toHaveBeenCalledTimes(1);
    expect(backend.solve).not.toHaveBeenCalled();
    backend.job = JOB_DONE_FIXTURE;
    await settle(SOLVE_POLL_MS);
    expect(currentStep()).toBe("Result");
  });

  it("opens on the result of a solve that finished, without asking about it again", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE }));
    expect(currentStep()).toBe("Result");
    expect(region("Intrinsics")).toBeTruthy();
    expect(backend.loadJob).not.toHaveBeenCalled();
  });

  it("opens on a solve that failed, with its reason", async () => {
    await renderDialog({}, fakeHeadsetBackend({ camera_job: JOB_FAILED_FIXTURE }));
    expect(currentStep()).toBe("Solve");
    expect(screen.getByRole("alert").textContent).toBe("The solve failed: the board was found in too few frames to solve from");
  });

  it("opens on a take that is being recorded, with the role and mode it was started with", async () => {
    const recording = { ...CAMERA_RECORDING_FIXTURE, role: "ego", mode: "extrinsic" } as const;
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ recording, camera_job: JOB_DONE_FIXTURE }));
    expect(currentStep()).toBe("Record");
    expect(screen.getByRole("timer").textContent).toBe("0:12");
    expect(held(button("Back to set up"))).toBe(true);
    fireEvent.click(button("Stop and keep"));
    await settle();
    // No lens is solved with the position alone, so no lens model is named for it.
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "ego", mode: "extrinsic", take: SAVED_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model: null });
  });

  it("shows a take the glove tool is recording so it can be ended, and solves nothing from it", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ recording: GLOVE_RECORDING_FIXTURE }));
    expect(currentStep()).toBe("Record");
    expect(screen.getByText(/This take was started from the controller–glove offset tool\./)).toBeTruthy();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(backend.solve).not.toHaveBeenCalled();
    expect(button("Start recording")).toBeTruthy();
  });

  it("offers on Set up to solve the last take again once a solve has finished, with the choices on Set up", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE }));
    fireEvent.click(button("Back to set up"));
    expect(currentStep()).toBe("Set up");
    fireEvent.change(field("Square size (mm)"), { target: { value: "42.5" } });
    fireEvent.click(button("Solve the last take again"));
    await settle();
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "ego", mode: "both", take: SAVED_TAKE, camera_latency_ms: null, board: { ...BOARD_FIXTURE, square_length_m: 0.0425 }, model: "pinhole" });
    expect(currentStep()).toBe("Solve");
    // The earlier result is gone until the new solve ends.
    expect(screen.queryByRole("region", { name: "Result" })).toBeNull();
  });

  it("offers it after a failed solve too, for the take that solve was of, and not on a station that has solved nothing", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ camera_job: { ...JOB_FAILED_FIXTURE, take: OLD_TAKE } }));
    fireEvent.click(button("Back to set up"));
    expect(solveLastNote()).toBe(`The last solve was of: Ego (head) · ${STANDARD} · ${OLD_TAKE}.`);
    fireEvent.click(button("Solve the last take again"));
    await settle();
    expect(backend.solve.mock.calls[0][1].take).toBe(OLD_TAKE);
    cleanup();
    await renderDialog();
    expect(screen.queryByRole("button", { name: /^Solve the last take/ })).toBeNull();
    expect(solveLastNote()).toBeNull();
  });

  it("leaves the take to the backend when the solve to run again names none", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ camera_job: { state: "failed", id: "solve-2", error: "the board was not found" } }));
    fireEvent.click(button("Back to set up"));
    expect(solveLastNote()).toBe("The last solve was of: the last take kept.");
    fireEvent.click(button("Solve the last take again"));
    await settle();
    expect(backend.solve.mock.calls[0][1].take).toBeNull();
  });

  it("offers to solve a take that was kept but never solved, by its path", async () => {
    const kept = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: SAVED_TAKE } as const;
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ recording: kept }));
    expect(currentStep()).toBe("Set up");
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Ego (head) · ${SAVED_TAKE}.`);
    expect(button("Solve the last take").getAttribute("aria-describedby")).toContain(screen.getByText(/^The last take kept has not been solved/).id);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve.mock.calls[0][1].take).toBe(SAVED_TAKE);
    cleanup();
    // A kept glove take is not a camera take to solve: it is neither named as the take waiting nor sent. A camera
    // take may have been kept before it, though, and that one is the backend's to pick.
    const glove = await renderDialog({}, fakeHeadsetBackend({ recording: { ...GLOVE_RECORDING_FIXTURE, phase: "saved", take: SAVED_TAKE } }));
    expect(screen.queryByText(/has not been solved/)).toBeNull();
    expect(screen.getByRole("dialog").textContent).not.toContain(SAVED_TAKE);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(glove.backend.solve.mock.calls[0][1].take).toBeNull();
  });

  it("opens Set up on the camera a kept, unsolved take was recorded for, and solves it for that camera", async () => {
    // A right wrist take kept over a close, on a station that has solved nothing yet; the left camera comes first.
    const kept = { ...CAMERA_RECORDING_FIXTURE, role: "wrist_right", camera: "right_cam", mode: "intrinsic", phase: "saved", take: NEW_TAKE } as const;
    const { backend } = await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ cameras: BOTH_WRISTS, recording: kept }));
    expect(select("Camera").value).toBe("wrist_right");
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Right wrist · ${NEW_TAKE}.`);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "wrist_right", mode: "intrinsic", take: NEW_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model: "pinhole" });
  });

  it.each(["intrinsic", "extrinsic"] as const)("opens Set up on the parts a kept, unsolved head camera take was recorded for: %s", async (mode) => {
    // The head camera is solved for both parts unless the form says otherwise, so only the take can have said this.
    const kept = { ...CAMERA_RECORDING_FIXTURE, role: "ego", mode, phase: "saved", take: NEW_TAKE } as const;
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ recording: kept }));
    expect([select("Camera").value, select("What to solve").value]).toEqual(["ego", mode]);
    fireEvent.click(button("Solve the last take"));
    await settle();
    // No lens is solved with the position alone, so no lens model is named for it.
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "ego", mode, take: NEW_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model: mode === "extrinsic" ? null : "pinhole" });
  });

  it("leaves the camera to the operator once it was set from the kept take", async () => {
    const kept = { ...CAMERA_RECORDING_FIXTURE, role: "wrist_right", camera: "right_cam", mode: "intrinsic", phase: "saved", take: NEW_TAKE } as const;
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ cameras: BOTH_WRISTS, recording: kept }));
    fireEvent.change(select("Camera"), { target: { value: "wrist_left" } });
    fireEvent.click(button("Continue to recording"));
    fireEvent.click(button("Back to set up"));
    await settle();
    // The take is still offered, but the form is not set from it a second time.
    expect(button("Solve the last take")).toBeTruthy();
    expect(select("Camera").value).toBe("wrist_left");
  });
});

describe("a take kept after the last solve", () => {
  /** Take B, recorded for the head camera's intrinsics alone and kept over a close, after take A was solved for both parts. */
  const KEPT_AFTER = { ...CAMERA_RECORDING_FIXTURE, role: "ego", mode: "intrinsic", phase: "saved", take: NEW_TAKE } as const;
  /** The solve of take A, as the backend still holds it. */
  const SOLVED_BEFORE: CameraJob = { ...JOB_DONE_FIXTURE, take: OLD_TAKE };
  const waitingNote = `The last take kept has not been solved: Ego (head) · ${NEW_TAKE}. Back to set up offers to solve it.`;

  it("opens on the earlier solve's result, says which take that is of, and that a later take is waiting", async () => {
    await renderDialog({}, fakeHeadsetBackend({ recording: KEPT_AFTER, camera_job: SOLVED_BEFORE }));
    expect(currentStep()).toBe("Result");
    expect(within(region("Result")).getByText(`Ego (head) · ${STANDARD} · ${OLD_TAKE}`)).toBeTruthy();
    // Said ahead of the result, which is long: nobody should take it for the kept take's before reading on.
    const note = screen.getByText(waitingNote);
    expect(note.compareDocumentPosition(region("Result")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("offers on Set up to solve the kept take, not the one solved before, with the camera and parts it was recorded for", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ recording: KEPT_AFTER, camera_job: SOLVED_BEFORE }));
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(screen.queryByRole("button", { name: "Solve the last take again" })).toBeNull();
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Ego (head) · ${NEW_TAKE}.`);
    expect([select("Camera").value, select("What to solve").value]).toEqual(["ego", "intrinsic"]);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve).toHaveBeenCalledTimes(1);
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "ego", mode: "intrinsic", take: NEW_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model: "pinhole" });
    // The solve under way is of the kept take, and says so; nothing is waiting any more.
    expect(within(region("Solving")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
    expect(screen.queryByText(/has not been solved/)).toBeNull();
    backend.job = { ...JOB_FAILED_FIXTURE, role: "ego", mode: "intrinsic", take: NEW_TAKE };
    await settle(SOLVE_POLL_MS);
    fireEvent.click(button("Back to set up"));
    await settle();
    // Once solved, the kept take is the one to solve again.
    expect(solveLastNote()).toBe(`The last solve was of: Ego (head) · ${STANDARD} · ${NEW_TAKE}.`);
    fireEvent.click(button("Solve the last take again"));
    await settle();
    expect(backend.solve.mock.calls[1][1].take).toBe(NEW_TAKE);
  });

  it("says so beside an earlier solve that failed, with the take that solve was of", async () => {
    await renderDialog({}, fakeHeadsetBackend({ recording: KEPT_AFTER, camera_job: { ...JOB_FAILED_FIXTURE, take: OLD_TAKE } }));
    expect(currentStep()).toBe("Solve");
    expect(screen.getByText(`Ego (head) · ${STANDARD} · ${OLD_TAKE}`)).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toBe("The solve failed: the board was found in too few frames to solve from");
    expect(screen.getByText(waitingNote)).toBeTruthy();
  });

  it("records again from the earlier result for that result's camera, not the kept take's", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ recording: KEPT_AFTER, camera_job: SOLVED_BEFORE }));
    fireEvent.click(button("Record again"));
    fireEvent.click(button("Start recording"));
    await settle();
    expect(backend.recorder.start.mock.calls[0][1]).toMatchObject({ role: "ego", mode: "both" });
  });

  it("does not take a take kept and solved here for one still waiting, whatever the overview read before it said", async () => {
    // An older take was kept and never solved; the operator records another instead, which is solved at once.
    const backend = fakeHeadsetBackend({ recording: { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: OLD_TAKE } });
    backend.recorder.stop.mockImplementation(async () => (backend.recorder.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: NEW_TAKE }));
    await renderDialog({}, backend);
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Ego (head) · ${OLD_TAKE}.`);
    await recordAndKeep();
    expect(backend.solve.mock.calls[0][1].take).toBe(NEW_TAKE);
    backend.job = { ...JOB_DONE_FIXTURE, take: NEW_TAKE };
    await settle(SOLVE_POLL_MS);
    expect(screen.queryByText(/has not been solved/)).toBeNull();
    // The overview cannot be read again, so what it said at the opening is all it says.
    backend.loadOverview.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(solveLastNote()).toBe(`The last solve was of: Ego (head) · ${STANDARD} · ${NEW_TAKE}.`);
    fireEvent.click(button("Solve the last take again"));
    await settle();
    expect(backend.solve.mock.calls[1][1].take).toBe(NEW_TAKE);
  });

  it("finds on the way back to Set up a take that another browser kept since the dialog opened", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ camera_job: SOLVED_BEFORE }));
    const reads = backend.loadOverview.mock.calls.length;
    backend.recorder.recording = KEPT_AFTER;
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(backend.loadOverview).toHaveBeenCalledTimes(reads + 1);
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Ego (head) · ${NEW_TAKE}.`);
    // The form is set to the parts the kept take was recorded for.
    expect(select("What to solve").value).toBe("intrinsic");
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve.mock.calls[0][1]).toMatchObject({ role: "ego", mode: "intrinsic", take: NEW_TAKE });
  });

  it("offers on Set up a take it kept whose solve did not start", async () => {
    const backend = fakeHeadsetBackend();
    backend.solve.mockRejectedValueOnce(new SettingsHttpError("finish the take being recorded first", 409));
    await renderDialog({}, backend);
    await recordAndKeep();
    // The take that did not start solving is the one "Try the solve again" is for: nothing else is waiting.
    expect(screen.queryByText(/has not been solved/)).toBeNull();
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Ego (head) · ${SAVED_TAKE}.`);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve.mock.calls[1][1].take).toBe(SAVED_TAKE);
  });
});

describe("a kept take that another calibration take was recorded after", () => {
  /** Take B, kept for the head camera after take A was solved. */
  const KEPT = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: NEW_TAKE } as const;
  /** What the overview shows instead of it: the one calibration take recorded last, which was not a kept camera take. */
  const RECORDED_AFTER: Array<[string, CalibrationRecording]> = [
    ["a camera take that was discarded", { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "cancelled" }],
    ["a glove take that was kept", { ...GLOVE_RECORDING_FIXTURE, phase: "saved", take: "session_20261124-113000_glv333/episode_2" }],
    ["a glove take that is being recorded", GLOVE_RECORDING_FIXTURE],
  ];
  const unnamedNote = "This page is shown only the calibration take recorded last, which is not a camera take that was kept. The backend solves the camera take it kept last, for the camera chosen above, and the solve says which take that is.";

  /** A backend that solved take A, then kept take B, then recorded `after`. */
  function backendAfter(after: CalibrationRecording, job: CameraJob = { ...JOB_DONE_FIXTURE, take: OLD_TAKE }) {
    const backend = fakeHeadsetBackend({ camera_job: job });
    backend.recorder.recording = KEPT;
    backend.recorder.recording = after;
    return backend;
  }

  it.each(RECORDED_AFTER)("is solved from Set up by leaving the choice of take to the backend, after %s", async (_what, after) => {
    const { backend } = await renderDialog({}, backendAfter(after));
    // A take found being recorded is shown first; ended here, it leaves the same history behind.
    if (currentStep() === "Record") {
      fireEvent.click(button("Discard"));
      await settle();
    }
    fireEvent.click(button("Back to set up"));
    await settle();
    // The take solved before is not passed off as the last one: which take is the last kept is the backend's to say.
    expect(screen.queryByRole("button", { name: "Solve the last take again" })).toBeNull();
    expect(screen.getByText(`The last solve was of: Ego (head) · ${STANDARD} · ${OLD_TAKE}. ${unnamedNote}`).id).toBe(button("Solve the last take").getAttribute("aria-describedby")?.split(" ")[1]);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve).toHaveBeenCalledTimes(1);
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "ego", mode: "both", take: null, camera_latency_ms: null, board: BOARD_FIXTURE, model: "pinhole" });
    // The solve is of the kept take, and says so.
    expect(within(region("Solving")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
  });

  it("is reached at a later opening after it was kept on the way out and another take was then recorded and discarded", async () => {
    const backend = fakeHeadsetBackend();
    backend.recorder.stop.mockImplementationOnce(async () => (backend.recorder.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: OLD_TAKE }));
    backend.recorder.stop.mockImplementationOnce(async () => (backend.recorder.recording = KEPT));
    // First opening: take A is kept and solved, then take B is recorded and kept by the question on closing.
    const first = await renderDialog({}, backend);
    await recordAndKeep();
    backend.job = { ...JOB_DONE_FIXTURE, take: OLD_TAKE };
    await settle(SOLVE_POLL_MS);
    fireEvent.click(button("Record again"));
    fireEvent.click(button("Start recording"));
    await settle();
    fireEvent.click(button("Close"));
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Stop and keep" }));
    await settle();
    expect(first.props.onClose).toHaveBeenCalledTimes(1);
    first.unmount();
    // Second opening: a third take is recorded and discarded, and the tool is closed without solving anything.
    const second = await renderDialog({}, backend);
    fireEvent.click(button("Record again"));
    fireEvent.click(button("Start recording"));
    await settle();
    fireEvent.click(within(region("Calibration recording")).getByRole("button", { name: "Discard" }));
    await settle();
    fireEvent.click(button("Close"));
    expect(second.props.onClose).toHaveBeenCalledTimes(1);
    second.unmount();
    expect(backend.solve).toHaveBeenCalledTimes(1);
    // Third opening: the overview shows the discarded take and the solve of take A. Take B is still solved.
    await renderDialog({}, backend);
    expect(within(region("Result")).getByText(`Ego (head) · ${STANDARD} · ${OLD_TAKE}`)).toBeTruthy();
    fireEvent.click(button("Back to set up"));
    await settle();
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve.mock.calls[1][1].take).toBeNull();
    expect(within(region("Solving")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
  });

  it("knows the take once the backend's solve has named it, and offers to solve that one again", async () => {
    const { backend } = await renderDialog({}, backendAfter(RECORDED_AFTER[0][1]));
    fireEvent.click(button("Back to set up"));
    await settle();
    fireEvent.click(button("Solve the last take"));
    await settle();
    backend.job = { ...JOB_FAILED_FIXTURE, take: NEW_TAKE };
    await settle(SOLVE_POLL_MS);
    expect(screen.queryByText(/has not been solved/)).toBeNull();
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(solveLastNote()).toBe(`The last solve was of: Ego (head) · ${STANDARD} · ${NEW_TAKE}.`);
    fireEvent.click(button("Solve the last take again"));
    await settle();
    expect(backend.solve.mock.calls[1][1].take).toBe(NEW_TAKE);
  });

  it("is offered on a station that has solved nothing too", async () => {
    const { backend } = await renderDialog({}, backendAfter(RECORDED_AFTER[1][1], { state: "idle" }));
    expect(currentStep()).toBe("Set up");
    expect(screen.getByText(unnamedNote)).toBeTruthy();
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve.mock.calls[0][1].take).toBeNull();
    expect(within(region("Solving")).getByText(`Ego (head) · ${STANDARD} · ${NEW_TAKE}`)).toBeTruthy();
  });

  it("says the backend's reason when no camera take was kept before the one recorded last", async () => {
    const { backend } = await renderDialog({}, fakeHeadsetBackend({ recording: RECORDED_AFTER[0][1] }));
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve.mock.calls[0][1].take).toBeNull();
    expect(screen.getByRole("alert").textContent).toBe("The solve did not start: record a calibration take first");
  });

  it("is not looked for where no calibration take had been recorded when the dialog opened and none was kept since", async () => {
    await renderDialog();
    await startRecording();
    fireEvent.click(button("Discard"));
    await settle();
    fireEvent.click(button("Back to set up"));
    await settle();
    // The overview now shows the discarded take, but nothing was kept before it: the dialog opened on a clean slate.
    expect(screen.queryByRole("button", { name: /^Solve the last take/ })).toBeNull();
    expect(screen.queryByText(unnamedNote)).toBeNull();
  });

  it("names the take when the dialog itself kept it before the other was recorded", async () => {
    const backend = fakeHeadsetBackend({ camera_job: { ...JOB_DONE_FIXTURE, take: OLD_TAKE } });
    backend.solve.mockRejectedValueOnce(new SettingsHttpError("finish the take being recorded first", 409));
    backend.recorder.stop.mockImplementationOnce(async () => (backend.recorder.recording = KEPT));
    await renderDialog({}, backend);
    fireEvent.click(button("Record again"));
    fireEvent.click(button("Start recording"));
    await settle();
    fireEvent.click(button("Stop and keep"));
    await settle();
    // The kept take's solve did not start; another take is recorded and discarded before going back.
    fireEvent.click(button("Record again"));
    fireEvent.click(button("Start recording"));
    await settle();
    fireEvent.click(button("Discard"));
    await settle();
    fireEvent.click(button("Back to set up"));
    await settle();
    // The dialog recorded it, so it also knows the lens model it was recorded for.
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Ego (head) · ${STANDARD} · ${NEW_TAKE}.`);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve.mock.calls[1][1].take).toBe(NEW_TAKE);
  });
});

describe("a backend that names the camera take kept last", () => {
  /** Take B, kept for the head camera's intrinsics alone with the fisheye model after take A was solved for both parts. */
  const KEPT = { ...CAMERA_RECORDING_FIXTURE, role: "ego", mode: "intrinsic", model: "fisheye", phase: "saved", take: NEW_TAKE } as const;
  const GLOVE_KEPT: CalibrationRecording = { ...GLOVE_RECORDING_FIXTURE, phase: "saved", take: "session_20261124-113000_glv333/episode_2" };

  /** A backend that solved take A, kept take B, then recorded `after`, and says in its overview which camera take it kept last. */
  function backendAfter(after: CalibrationRecording | null, job: CameraJob = { ...JOB_DONE_FIXTURE, take: OLD_TAKE }) {
    const backend = fakeHeadsetBackend({ camera_job: job }, { namesKeptTake: true });
    backend.recorder.recording = KEPT;
    if (after !== null) backend.recorder.recording = after;
    return backend;
  }

  it.each([
    ["a camera take that was discarded", { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "cancelled" } as CalibrationRecording],
    ["a glove take that was kept", GLOVE_KEPT],
  ])("solves that take by its path, for the camera, the parts and the lens model it was recorded for, after %s", async (_what, after) => {
    const { backend } = await renderDialog({}, backendAfter(after));
    // Said beside the earlier solve's result: the newest kept take is not the one that result is of.
    expect(screen.getByText(`The last take kept has not been solved: Ego (head) · Fisheye lens model · ${NEW_TAKE}. Back to set up offers to solve it.`)).toBeTruthy();
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Ego (head) · Fisheye lens model · ${NEW_TAKE}.`);
    expect(screen.queryByText(/^This page is shown only the calibration take recorded last/)).toBeNull();
    expect([select("Camera").value, select("What to solve").value, select("Lens model").value]).toEqual(["ego", "intrinsic", "fisheye"]);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve).toHaveBeenCalledTimes(1);
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "ego", mode: "intrinsic", take: NEW_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model: "fisheye" });
    expect(within(region("Solving")).getByText(`Ego (head) · Fisheye lens model · ${NEW_TAKE}`)).toBeTruthy();
  });

  it("offers nothing to solve where no camera take was kept, whatever calibration take was recorded last", async () => {
    const backend = fakeHeadsetBackend({}, { namesKeptTake: true });
    backend.recorder.recording = GLOVE_KEPT;
    await renderDialog({}, backend);
    expect(currentStep()).toBe("Set up");
    expect((await backend.loadOverview.mock.results[0].value).last_camera_take).toBeNull();
    expect(screen.queryByRole("button", { name: /^Solve the last take/ })).toBeNull();
    expect(solveLastNote()).toBeNull();
    expect(screen.queryByText(/^This page is shown only the calibration take recorded last/)).toBeNull();
  });

  it("offers the solved take again, by its path, once the take kept last is the one that was solved", async () => {
    const { backend } = await renderDialog({}, backendAfter(GLOVE_KEPT, { ...JOB_FAILED_FIXTURE, role: "ego", mode: "intrinsic", model: "fisheye", take: NEW_TAKE }));
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(solveLastNote()).toBe(`The last solve was of: Ego (head) · Fisheye lens model · ${NEW_TAKE}.`);
    fireEvent.click(button("Solve the last take again"));
    await settle();
    expect(backend.solve.mock.calls[0][1]).toMatchObject({ role: "ego", mode: "intrinsic", take: NEW_TAKE, model: "fisheye" });
  });

  it("finds on the way back to Set up a camera take kept since, though another take was recorded after it", async () => {
    const backend = fakeHeadsetBackend({ camera_job: { ...JOB_DONE_FIXTURE, take: OLD_TAKE } }, { namesKeptTake: true });
    await renderDialog({}, backend);
    backend.recorder.recording = KEPT;
    backend.recorder.recording = GLOVE_KEPT;
    fireEvent.click(button("Back to set up"));
    await settle();
    expect(solveLastNote()).toBe(`The last take kept has not been solved: Ego (head) · Fisheye lens model · ${NEW_TAKE}.`);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve.mock.calls[0][1].take).toBe(NEW_TAKE);
  });

  it("takes a named take that says nothing of what it was recorded for with the choices on Set up", async () => {
    const backend = fakeHeadsetBackend({ last_camera_take: { take: NEW_TAKE } });
    await renderDialog({}, backend);
    expect(solveLastNote()).toBe(`The last take kept has not been solved: ${NEW_TAKE}.`);
    fireEvent.click(button("Solve the last take"));
    await settle();
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "ego", mode: "both", take: NEW_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model: "pinhole" });
  });
});

describe("focus the tool moves by itself", () => {
  it("never lets the browser scroll: starting a take, asking before a close and answering leave the picture where it is", async () => {
    const focused = vi.spyOn(HTMLElement.prototype, "focus");
    await renderDialog();
    fireEvent.click(button("Continue to recording"));
    button("Start recording").focus();
    focused.mockClear();
    fireEvent.click(button("Start recording"));
    await settle();
    expect(document.activeElement).toBe(button("Stop and keep"));
    // The question that stands in for Close takes focus for its safe answer, and hands it back afterwards.
    fireEvent.click(button("Close"));
    expect(document.activeElement).toBe(button("Keep recording"));
    fireEvent.click(button("Keep recording"));
    expect(document.activeElement).toBe(button("Stop and keep"));
    expect(focused.mock.calls.length).toBeGreaterThanOrEqual(3);
    expect(focused.mock.calls).toEqual(focused.mock.calls.map(() => [{ preventScroll: true }]));
    focused.mockRestore();
  });
});

describe("the take keys under the question the tool asks before it closes over a take", () => {
  /** Press one key the way the keyboard does: on whatever has focus. */
  const press = (key: string) => fireEvent.keyDown(document.activeElement ?? document.body, { key });
  /** How often the recorder was asked to start, stop and discard. */
  const sent = (backend: ReturnType<typeof fakeHeadsetBackend>) => [backend.recorder.start.mock.calls.length, backend.recorder.stop.mock.calls.length, backend.recorder.cancel.mock.calls.length];

  it("ends nothing on W or A while the question is open: only its own buttons answer it", async () => {
    const { backend, props } = await renderDialog();
    await startRecording();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).not.toBeNull();
    expect(document.activeElement).toBe(button("Keep recording"));
    press("a");
    press("w");
    press("s");
    press("s");
    await settle();
    // The take records on, and the tool is still open.
    expect(sent(backend)).toEqual([1, 0, 0]);
    expect(props.onClose).not.toHaveBeenCalled();
    expect(screen.getByRole("timer")).toBeTruthy();
  });

  it("sends no discard beside a keep the question's own button has on its way", async () => {
    const { backend } = await renderDialog();
    await startRecording();
    backend.recorder.stop.mockImplementation(() => new Promise(() => {}));
    fireEvent.click(button("Close"));
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Stop and keep" }));
    press("a");
    await settle();
    expect(sent(backend)).toEqual([1, 1, 0]);
  });

  it("gives the keys back to the take's buttons once the operator chose to keep recording", async () => {
    const { backend } = await renderDialog();
    await startRecording();
    fireEvent.click(button("Close"));
    press("a");
    fireEvent.click(button("Keep recording"));
    expect(question()).toBeNull();
    press("a");
    await settle();
    expect(sent(backend)).toEqual([1, 0, 1]);
  });
});

describe("the two names the tool is opened under", () => {
  const cards = () => Array.from(document.querySelectorAll(".settings-content-body > section")).map((card) => card.getAttribute("aria-label"));
  const installedFiles = () => within(screen.getByRole("list", { name: "Installed calibration files" })).getAllByRole("listitem").map((file) => file.querySelector(".settings-list-name")?.textContent);
  /** A finished solve of the left wrist camera's lens. */
  const WRIST_SOLVED: CameraJob = { ...JOB_DONE_FIXTURE, role: "wrist_left", mode: "intrinsic", take: OLD_TAKE };
  /** A left wrist take that was kept and not solved. */
  const WRIST_KEPT = { ...CAMERA_RECORDING_FIXTURE, role: "wrist_left", camera: "left_cam", mode: "intrinsic", phase: "saved", take: NEW_TAKE } as const;

  it("is the headset calibration unless it is told otherwise: the head camera, its two files and the live check", async () => {
    await renderDialog();
    const dialog = screen.getByRole("dialog", { name: "Headset calibration" });
    expect(within(dialog).getByRole("heading", { name: "Headset calibration" })).toBeTruthy();
    expect(SUBJECT_WORDS.head.title).toBe("Headset calibration");
    expect(region("Camera").querySelector(".settings-lead")?.textContent).toBe("The head camera, and what to solve for it: its intrinsics, its position on the headset, or both.");
    expect(installedFiles()).toEqual(["head_camera_intrinsics.json", "head_camera_extrinsics.json"]);
    expect(cards()).toContain("Check the installed calibration");
    expect(dialog.textContent).not.toMatch(/wrist/i);
  });

  it("is the wrist camera calibration when opened as that: its title, the wrist cameras, their files, and no word of the headset's position", async () => {
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ cameras: BOTH_WRISTS }));
    const dialog = screen.getByRole("dialog", { name: "Wrist camera calibration" });
    expect(within(dialog).getByRole("heading", { name: "Wrist camera calibration" })).toBeTruthy();
    expect(SUBJECT_WORDS.wrist.title).toBe("Wrist camera calibration");
    expect(optionsOf("Camera")).toEqual(["Left wrist — left_cam", "Right wrist — right_cam"]);
    expect(select("Camera").value).toBe("wrist_left");
    expect(region("Camera").querySelector(".settings-lead")?.textContent).toBe("Which wrist camera to calibrate. A wrist camera is solved for its intrinsics.");
    // Nothing to choose about what is solved, so no choice is shown; the note says why.
    expect(screen.queryByRole("combobox", { name: "What to solve" })).toBeNull();
    expect(screen.getByText("A wrist camera is solved for intrinsics only: it has no position on the headset.")).toBeTruthy();
    expect(installedFiles()).toEqual(["left_wrist_camera_intrinsics.json", "right_wrist_camera_intrinsics.json"]);
    // The live check is of the head camera's files, and is the headset calibration's.
    expect(cards()).toEqual(["Camera", "Board", "How to move", "Installed now"]);
    expect(screen.queryByText(/no live guidance/i)).toBeNull();
  });

  it("offers only the wrist camera the station has, and records its take for intrinsics with the lens instructions", async () => {
    const { backend } = await renderDialog({ subject: "wrist" });
    expect(optionsOf("Camera")).toEqual(["Left wrist — left_cam"]);
    expect(within(region("How to move")).getAllByRole("listitem").map((line) => line.textContent)).toEqual([
      "Keep the board still on a flat surface: move the camera, never the board.",
      "Move slowly for 30 to 60 seconds, so the picture stays sharp.",
      "Come close to the board and go far from it.",
      "Take the board into every corner and along every edge of the picture.",
      "Tilt and roll the camera between views.",
    ]);
    await recordAndKeep();
    expect(backend.recorder.start).toHaveBeenCalledWith("tok", { tool: "camera", role: "wrist_left", mode: "intrinsic", board: BOARD_FIXTURE, operator: "alex", model: "pinhole" });
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "wrist_left", mode: "intrinsic", take: SAVED_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model: "pinhole" });
    expect(within(region("Solving")).getByText(`Left wrist · ${STANDARD} · ${SAVED_TAKE}`)).toBeTruthy();
  });

  it("says no camera is assigned to a wrist role when neither has one, whatever the head has, and holds the start", async () => {
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ cameras: OVERVIEW_FIXTURE.cameras.map((camera) => (camera.role === "ego" ? camera : { ...camera, camera: null, live: false })) }));
    expect(screen.getByText("No camera is assigned to a wrist camera role on this station. Assign one in Settings, on the Station tab, then open this tool again.")).toBeTruthy();
    expect(screen.queryByRole("combobox", { name: "Camera" })).toBeNull();
    expect([held(button("Continue to recording")), problem()]).toEqual([true, "No camera is assigned to this role."]);
  });

  it("does not take up the other name's solve: each opens on Set up and offers no solve of it again", async () => {
    await renderDialog({}, fakeHeadsetBackend({ camera_job: WRIST_SOLVED }));
    expect(currentStep()).toBe("Set up");
    expect(screen.queryByRole("button", { name: /^Solve the last take/ })).toBeNull();
    expect(select("Camera").value).toBe("ego");
    cleanup();
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE }));
    expect(currentStep()).toBe("Set up");
    expect(screen.queryByRole("button", { name: /^Solve the last take/ })).toBeNull();
    expect(select("Camera").value).toBe("wrist_left");
  });

  it("never shows a solve of the other name's cameras that the station comes to hold while it is open, nor its install buttons", async () => {
    const installs = () => screen.queryAllByRole("button", { name: /^Install / }).map((each) => each.textContent);
    // The wrist tool follows its own running solve; another browser's Headset calibration then solves the head camera.
    const wrist = fakeHeadsetBackend({ cameras: BOTH_WRISTS, camera_job: { ...JOB_RUNNING_FIXTURE, role: "wrist_left", mode: "intrinsic" } });
    await renderDialog({ subject: "wrist" }, wrist);
    expect(region("Solving")).toBeTruthy();
    wrist.job = JOB_DONE_FIXTURE;
    await settle(SOLVE_POLL_MS);
    expect(installs()).toEqual([]);
    expect(screen.queryByRole("region", { name: "Result" })).toBeNull();
    expect(screen.queryByRole("region", { name: "Position on the headset" })).toBeNull();
    expect(screen.getByRole("alert").textContent).toBe(
      "The backend no longer holds this tool's solve: a solve started from Headset calibration has taken its place, and is shown there. Record again or go back to set up to solve here.",
    );
    expect(currentStep()).toBe("Solve");
    // The way on is the tool's own: record again, or go back to set up.
    expect(button("Record again")).toBeTruthy();
    cleanup();
    // And the reverse: the headset tool never offers to install a wrist camera's solve.
    const head = fakeHeadsetBackend({ camera_job: JOB_RUNNING_FIXTURE });
    await renderDialog({}, head);
    head.job = { ...JOB_DONE_FIXTURE, role: "wrist_left", mode: "intrinsic", take: OLD_TAKE };
    await settle(SOLVE_POLL_MS);
    expect(installs()).toEqual([]);
    expect(screen.getByRole("alert").textContent).toMatch(/^The backend no longer holds this tool's solve: a solve started from Wrist camera calibration has taken its place/);
  });

  it("goes on showing its own solve as the station's solve changes from running to done", async () => {
    const backend = fakeHeadsetBackend({ cameras: BOTH_WRISTS, camera_job: { ...JOB_RUNNING_FIXTURE, role: "wrist_left", mode: "intrinsic" } });
    await renderDialog({ subject: "wrist" }, backend);
    backend.job = doneJob({ extrinsics: null }, { role: "wrist_left", mode: "intrinsic" });
    await settle(SOLVE_POLL_MS);
    expect(currentStep()).toBe("Result");
    expect(screen.getAllByRole("button", { name: /^Install / }).map((each) => each.textContent)).toEqual(["Install intrinsics"]);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("says nothing of a solve shown instead when an install found the other name's solve in place of its own", async () => {
    // The head tool shows its finished solve; before Install is pressed the station's solve becomes a wrist camera's.
    const backend = fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE });
    await renderDialog({}, backend);
    backend.job = { ...JOB_DONE_FIXTURE, role: "wrist_left", mode: "intrinsic", take: OLD_TAKE, id: OTHER_SOLVE };
    fireEvent.click(button("Install intrinsics"));
    await settle();
    expect(backend.install).not.toHaveBeenCalled();
    const said = screen.getAllByRole("alert").map((each) => each.textContent);
    expect(said[0]).toBe("Nothing was installed: the backend no longer holds the solve that was shown here, because another was started since.");
    expect(said[1]).toMatch(/a solve started from Wrist camera calibration has taken its place, and is shown there/);
    expect(screen.queryAllByRole("button", { name: /^Install / })).toEqual([]);
  });

  it("opens on its own solve, as before", async () => {
    await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ camera_job: WRIST_SOLVED }));
    expect(currentStep()).toBe("Result");
    expect(within(region("Result")).getByText(`Left wrist · ${STANDARD} · ${OLD_TAKE}`)).toBeTruthy();
  });

  it("does not offer to solve a take kept for the other name's camera, named by the backend or not", async () => {
    for (const namesKeptTake of [false, true]) {
      // A left wrist take is the last kept: the headset calibration has nothing of its own waiting.
      const wristKept = fakeHeadsetBackend({}, { namesKeptTake });
      wristKept.recorder.recording = WRIST_KEPT;
      await renderDialog({}, wristKept);
      expect([currentStep(), solveLastNote(), select("Camera").value, select("What to solve").value]).toEqual(["Set up", null, "ego", "both"]);
      expect(screen.queryByRole("button", { name: /^Solve the last take/ })).toBeNull();
      cleanup();
      // The same take is the wrist camera tool's to solve.
      await renderDialog({ subject: "wrist" }, wristKept);
      expect(solveLastNote()).toBe(`The last take kept has not been solved: Left wrist · ${NEW_TAKE}.`);
      cleanup();
      // And a head camera take is not the wrist camera tool's.
      const headKept = fakeHeadsetBackend({}, { namesKeptTake });
      headKept.recorder.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: NEW_TAKE };
      await renderDialog({ subject: "wrist" }, headKept);
      expect([currentStep(), solveLastNote()]).toEqual(["Set up", null]);
      expect(screen.queryByRole("button", { name: /^Solve the last take/ })).toBeNull();
      cleanup();
    }
  });

  it("shows a take the other name is recording so it can be ended, says whose it is, and solves nothing from it", async () => {
    const wristTake = { ...CAMERA_RECORDING_FIXTURE, role: "wrist_left", mode: "intrinsic" } as const;
    const head = await renderDialog({}, fakeHeadsetBackend({ recording: wristTake }));
    expect(currentStep()).toBe("Record");
    expect(screen.getByText("This take was started from the wrist camera calibration tool. Stop or discard it before recording here.")).toBeTruthy();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(head.backend.solve).not.toHaveBeenCalled();
    // What this tool records next is the head camera's, with its own choices.
    fireEvent.click(button("Start recording"));
    await settle();
    expect(head.backend.recorder.start.mock.calls[0][1]).toMatchObject({ role: "ego", mode: "both" });
    cleanup();
    const wrist = await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ recording: CAMERA_RECORDING_FIXTURE }));
    expect(currentStep()).toBe("Record");
    expect(screen.getByText("This take was started from the headset calibration tool. Stop or discard it before recording here.")).toBeTruthy();
    fireEvent.click(button("Discard"));
    await settle();
    fireEvent.click(button("Start recording"));
    await settle();
    expect(wrist.backend.recorder.start.mock.calls[0][1]).toMatchObject({ role: "wrist_left", mode: "intrinsic" });
  });

  it("carries on with its own take that is being recorded, for the wrist camera it was started with", async () => {
    const recording = { ...CAMERA_RECORDING_FIXTURE, role: "wrist_right", camera: "right_cam", mode: "intrinsic" } as const;
    const { backend } = await renderDialog({ subject: "wrist" }, fakeHeadsetBackend({ cameras: BOTH_WRISTS, recording }));
    expect(currentStep()).toBe("Record");
    expect(screen.queryByText(/This take was started from/)).toBeNull();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(backend.solve).toHaveBeenCalledWith("tok", { role: "wrist_right", mode: "intrinsic", take: SAVED_TAKE, camera_latency_ms: null, board: BOARD_FIXTURE, model: "pinhole" });
  });
});

describe("closing the tool", () => {
  it("closes at once on Escape, the backdrop and Close while no take is being recorded", async () => {
    const { props } = await renderDialog();
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.click(backdrop());
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(3);
    expect(question()).toBeNull();
  });

  it("closes without asking while a solve runs: the backend carries on with it", async () => {
    const { props } = await renderDialog({}, fakeHeadsetBackend({ camera_job: JOB_RUNNING_FIXTURE }));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("asks what to do with the take instead of closing while one is being recorded, whichever way the close is asked for", async () => {
    const { props, backend } = await renderDialog();
    await startRecording();
    const asks: Array<() => void> = [() => fireEvent.keyDown(button("Stop and keep"), { key: "Escape" }), () => fireEvent.click(backdrop()), () => fireEvent.click(button("Close"))];
    for (const ask of asks) {
      ask();
      expect(question()?.textContent).toBe("A calibration take is being recorded.Stop and keepDiscardKeep recording");
      // The question stands in for Close until it is answered.
      expect(screen.queryByRole("button", { name: "Close" })).toBeNull();
      fireEvent.click(button("Keep recording"));
      expect(question()).toBeNull();
    }
    expect(props.onClose).not.toHaveBeenCalled();
    expect(backend.recorder.stop).not.toHaveBeenCalled();
    expect(backend.recorder.cancel).not.toHaveBeenCalled();
    expect(screen.getByRole("timer")).toBeTruthy();
  });

  it("never ends the take on Escape: a second one takes the question away, and the backdrop leaves it", async () => {
    const { props, backend } = await renderDialog();
    await startRecording();
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.click(backdrop());
    expect(question()).not.toBeNull();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).toBeNull();
    expect(props.onClose).not.toHaveBeenCalled();
    expect(backend.recorder.stop).not.toHaveBeenCalled();
    expect(backend.recorder.cancel).not.toHaveBeenCalled();
  });

  it("puts focus on Keep recording, then back where the operator was", async () => {
    await renderDialog();
    await startRecording();
    const discard = within(region("Calibration recording")).getByRole("button", { name: "Discard" });
    discard.focus();
    fireEvent.keyDown(discard, { key: "Escape" });
    expect(document.activeElement).toBe(button("Keep recording"));
    fireEvent.click(button("Keep recording"));
    expect(document.activeElement).toBe(discard);
    // Close itself gives way to the question, so it cannot take focus back as the same element.
    const close = button("Close");
    close.focus();
    fireEvent.click(close);
    fireEvent.click(button("Keep recording"));
    expect(document.activeElement).toBe(button("Close"));
  });

  it("stops and keeps the take, then closes without starting a solve", async () => {
    const { props, backend } = await renderDialog();
    await startRecording();
    fireEvent.click(button("Close"));
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Stop and keep" }));
    await settle();
    expect(backend.recorder.stop).toHaveBeenCalledTimes(1);
    expect(backend.recorder.stop).toHaveBeenCalledWith("tok");
    expect(props.onClose).toHaveBeenCalledTimes(1);
    // The take is kept for "Solve the last take" at the next opening; nothing is solved behind a closed dialog.
    await settle(2 * SOLVE_POLL_MS);
    expect(backend.solve).not.toHaveBeenCalled();
  });

  it("discards the take, then closes", async () => {
    const { props, backend } = await renderDialog();
    await startRecording();
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Discard" }));
    await settle();
    expect(backend.recorder.cancel).toHaveBeenCalledWith("tok");
    expect(backend.recorder.stop).not.toHaveBeenCalled();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("stays open and says why when the take could not be ended", async () => {
    const backend = fakeHeadsetBackend();
    backend.recorder.cancel.mockRejectedValueOnce(new SettingsHttpError("control token rejected", 403));
    const { props } = await renderDialog({}, backend);
    await startRecording();
    fireEvent.click(button("Close"));
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Discard" }));
    await settle();
    expect(within(question() as HTMLElement).getByText("The take was not ended: control token rejected")).toBeTruthy();
    expect(props.onClose).not.toHaveBeenCalled();
    // The refusal, and the way out it brings, go with the question they were shown in.
    expect(question()?.textContent).toBe("A calibration take is being recorded.Stop and keepDiscardKeep recordingThe take was not ended: control token rejectedClose anyway");
    fireEvent.click(button("Keep recording"));
    fireEvent.click(button("Close"));
    expect(within(question() as HTMLElement).queryByText(/The take was not ended/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Close anyway" })).toBeNull();
    // A take kept after that is solved as usual: the dialog did not leave.
    fireEvent.click(button("Keep recording"));
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(backend.solve).toHaveBeenCalledTimes(1);
  });

  it("lets the operator leave a take the backend will not end, which the recording panel can still end", async () => {
    const backend = fakeHeadsetBackend();
    backend.recorder.stop.mockRejectedValue(new SettingsHttpError("the backend did not answer in time"));
    const { props } = await renderDialog({}, backend);
    await startRecording();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("button", { name: "Close anyway" })).toBeNull();
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Stop and keep" }));
    await settle();
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.click(button("Close anyway"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
    expect(backend.recorder.cancel).not.toHaveBeenCalled();
  });

  it("stays open to show why when the take it was asked to keep was not kept", async () => {
    const backend = fakeHeadsetBackend();
    backend.recorder.stop.mockImplementation(async () => {
      backend.recorder.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "the take was rejected: camera_min_fps:head_cam" };
      return backend.recorder.recording;
    });
    const { props } = await renderDialog({}, backend);
    await startRecording();
    fireEvent.click(button("Close"));
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Stop and keep" }));
    await settle(SOLVE_POLL_MS);
    expect(props.onClose).not.toHaveBeenCalled();
    expect(question()).toBeNull();
    expect(screen.getByRole("alert").textContent).toBe("The take was not kept: the take was rejected: camera_min_fps:head_cam");
    // Nothing is being recorded any more, so the next close just closes.
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("solves the next take as usual after a take it was asked to keep on the way out was not kept", async () => {
    const backend = fakeHeadsetBackend();
    backend.recorder.stop.mockImplementationOnce(async () => {
      backend.recorder.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "the take was rejected: camera_min_fps:head_cam" };
      return backend.recorder.recording;
    });
    const { props } = await renderDialog({}, backend);
    await startRecording();
    fireEvent.click(button("Close"));
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Stop and keep" }));
    // The recorder hears of the rejected take from its next poll.
    await settle(SOLVE_POLL_MS);
    expect(props.onClose).not.toHaveBeenCalled();
    // The dialog did not leave: a take recorded and kept now is this opening's to solve.
    fireEvent.click(button("Record again"));
    await settle();
    fireEvent.click(within(region("Calibration recording")).getByRole("button", { name: "Stop and keep" }));
    await settle();
    expect(backend.solve).toHaveBeenCalledTimes(1);
    expect(backend.solve.mock.calls[0][1].take).toBe(SAVED_TAKE);
    expect(currentStep()).toBe("Solve");
  });

  it("goes on asking about a take being recorded, not one that is starting, while its own stop is on its way and the take is seen to have ended", async () => {
    const backend = fakeHeadsetBackend();
    let answer: (reply: CalibrationRecording) => void = () => undefined;
    backend.recorder.stop.mockImplementationOnce(() => new Promise<CalibrationRecording>((resolve) => (answer = resolve)));
    const { props } = await renderDialog({}, backend);
    await startRecording();
    fireEvent.click(button("Close"));
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Stop and keep" }));
    // The recorder's own poll sees the take kept before the answer to the stop arrives.
    const kept: CalibrationRecording = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: SAVED_TAKE };
    backend.recorder.recording = kept;
    await settle(SOLVE_POLL_MS);
    expect(screen.getByText(`Take saved: ${SAVED_TAKE}`)).toBeTruthy();
    expect(startingQuestion()).toBeNull();
    expect(question()?.textContent).toBe("A calibration take is being recorded.Stop and keepDiscardKeep recording");
    expect(props.onClose).not.toHaveBeenCalled();
    await act(async () => answer(kept));
    await settle();
    expect(props.onClose).toHaveBeenCalledTimes(1);
    expect(backend.solve).not.toHaveBeenCalled();
  });

  it("keeps the question's buttons able to hold focus while the take is ended, and ends it once", async () => {
    const backend = fakeHeadsetBackend();
    backend.recorder.stop.mockImplementation(() => new Promise(() => {}));
    await renderDialog({}, backend);
    await startRecording();
    fireEvent.click(button("Close"));
    const group = within(question() as HTMLElement);
    const stop = group.getByRole("button", { name: "Stop and keep" }) as HTMLButtonElement;
    fireEvent.click(stop);
    expect([stop.disabled, stop.getAttribute("aria-busy"), stop.getAttribute("aria-disabled")]).toEqual([false, "true", "true"]);
    fireEvent.click(stop);
    fireEvent.click(group.getByRole("button", { name: "Discard" }));
    expect(backend.recorder.stop).toHaveBeenCalledTimes(1);
    expect(backend.recorder.cancel).not.toHaveBeenCalled();
  });

  it("asks instead of closing while a start is on its way, and offers nothing that cannot be done yet", async () => {
    const backend = fakeHeadsetBackend();
    let answer: () => void = () => undefined;
    const started = backend.recorder.start.getMockImplementation() as (token: string, request: CalibrationRecordingRequest) => Promise<CalibrationRecording>;
    backend.recorder.start.mockImplementationOnce((token, request) => new Promise<CalibrationRecording>((resolve) => (answer = () => resolve(started(token, request)))));
    const { props } = await renderDialog({}, backend);
    fireEvent.click(button("Continue to recording"));
    fireEvent.click(button("Start recording"));
    expect(button("Starting…")).toBeTruthy();
    // The backend starts the take whether or not the page waits, so there is no way back and no way out meanwhile.
    expect(held(button("Back to set up"))).toBe(true);
    const asks: Array<() => void> = [() => fireEvent.keyDown(window, { key: "Escape" }), () => fireEvent.click(backdrop()), () => fireEvent.click(button("Close"))];
    for (const ask of asks) {
      ask();
      expect(startingQuestion()?.textContent).toBe("A calibration take is starting: it can be stopped or discarded once it is recording.Stop and keepDiscardKeep recording");
      expect(question()).toBeNull();
      fireEvent.click(button("Keep recording"));
      expect(startingQuestion()).toBeNull();
    }
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.click(button("Close"));
    // There is no take to end yet: the backend would refuse, and say nothing is being recorded.
    const group = within(startingQuestion() as HTMLElement);
    expect([group.getByRole("button", { name: "Stop and keep" }).getAttribute("aria-disabled"), group.getByRole("button", { name: "Discard" }).getAttribute("aria-disabled")]).toEqual(["true", "true"]);
    fireEvent.click(group.getByRole("button", { name: "Stop and keep" }));
    fireEvent.click(group.getByRole("button", { name: "Discard" }));
    expect(backend.recorder.stop).not.toHaveBeenCalled();
    expect(backend.recorder.cancel).not.toHaveBeenCalled();
    expect(props.onClose).not.toHaveBeenCalled();
    // Once the take records, the same question is about a take that can be ended.
    await act(async () => answer());
    await settle();
    expect(startingQuestion()).toBeNull();
    const recordingGroup = within(question() as HTMLElement);
    expect(recordingGroup.getByRole("button", { name: "Stop and keep" }).getAttribute("aria-disabled")).toBe("false");
    fireEvent.click(recordingGroup.getByRole("button", { name: "Discard" }));
    await settle();
    expect(backend.recorder.cancel).toHaveBeenCalledTimes(1);
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("drops the question when the start it was asked over is refused, and then closes as usual", async () => {
    const backend = fakeHeadsetBackend();
    let refuse: (error: Error) => void = () => undefined;
    backend.recorder.start.mockImplementationOnce(() => new Promise<CalibrationRecording>((_resolve, reject) => (refuse = reject)));
    const { props } = await renderDialog({}, backend);
    fireEvent.click(button("Continue to recording"));
    fireEvent.click(button("Start recording"));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(startingQuestion()).not.toBeNull();
    await act(async () => refuse(new SettingsHttpError("station setup holds a take: Left wrist: cam_left: no recent frame", 409)));
    await settle();
    expect(startingQuestion()).toBeNull();
    expect(screen.getByRole("alert").textContent).toBe("Not started: station setup holds a take: Left wrist: cam_left: no recent frame");
    expect(held(button("Back to set up"))).toBe(false);
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("asks before closing over a take the overview showed, even while the recorder cannot read it", async () => {
    const backend = fakeHeadsetBackend({ recording: CAMERA_RECORDING_FIXTURE });
    backend.recorder.poll.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    const { props } = await renderDialog({}, backend);
    expect(currentStep()).toBe("Record");
    expect(screen.getByRole("alert").textContent).toBe("A take is being recorded, but where it stands could not be read: the backend did not answer in time. Asking again.");
    expect(screen.queryByRole("button", { name: "Start recording" })).toBeNull();
    expect(held(button("Back to set up"))).toBe(true);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).not.toBeNull();
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.click(button("Keep recording"));
    // The recorder asks again, and shows the take once it is answered.
    await settle(SOLVE_POLL_MS);
    expect(screen.getByRole("timer")).toBeTruthy();
    fireEvent.click(backdrop());
    expect(question()).not.toBeNull();
  });

  it("holds its close over a take in progress when React runs every effect twice, as the page does in development", async () => {
    // The page is rendered in StrictMode, which mounts, unmounts and mounts again: the recorder's word that no
    // take is being recorded, given as it leaves, must not be the last one.
    const backend = fakeHeadsetBackend({ recording: CAMERA_RECORDING_FIXTURE });
    const onClose = vi.fn();
    render(
      <StrictMode>
        <HeadsetCalibrationDialog onClose={onClose} controlToken="tok" operatorName="alex" backend={backend} />
      </StrictMode>,
    );
    await settle();
    expect(screen.getByRole("timer")).toBeTruthy();
    expect(held(button("Back to set up"))).toBe(true);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).not.toBeNull();
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Discard" }));
    await settle();
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("closes without asking once the take the overview showed turns out to have ended", async () => {
    // The overview said a take was being recorded; by the recorder's first look it had been kept elsewhere.
    const backend = fakeHeadsetBackend({ recording: CAMERA_RECORDING_FIXTURE });
    backend.recorder.poll.mockImplementation(async () => ({ ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: SAVED_TAKE }));
    const { props } = await renderDialog({}, backend);
    expect(button("Start recording")).toBeTruthy();
    expect(held(button("Back to set up"))).toBe(false);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("can be closed once the control token is gone, although a take was being recorded", async () => {
    // A backend that restarts interrupts the take and replaces the token; the page then clears the one it holds.
    const backend = fakeHeadsetBackend();
    const { props, rerender } = await renderDialog({}, backend);
    await startRecording();
    fireEvent.click(button("Close"));
    expect(question()).not.toBeNull();
    rerender(<HeadsetCalibrationDialog {...props} controlToken={null} />);
    await settle();
    // Nothing in the tool can end the take any more, so it holds nobody: the question goes, and Close closes.
    expect(question()).toBeNull();
    expect(screen.getByText("Enter the control token in the recording panel to use this tool.")).toBeTruthy();
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
    expect(backend.recorder.stop).not.toHaveBeenCalled();
  });

  it("lets go of a take whose backend restarted: the close no longer asks", async () => {
    const backend = fakeHeadsetBackend();
    const { props } = await renderDialog({}, backend);
    await startRecording();
    backend.recorder.poll.mockRejectedValue(new SettingsHttpError("control token rejected", 403));
    await settle(SOLVE_POLL_MS);
    expect(screen.getByRole("alert").textContent).toMatch(/^The take was not kept: the backend was restarted/);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("drops the question when the take ends by itself", async () => {
    const { backend, props } = await renderDialog();
    await startRecording();
    fireEvent.click(button("Close"));
    expect(question()).not.toBeNull();
    backend.recorder.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "the take was rejected: sustained_freeze" };
    await settle(SOLVE_POLL_MS);
    expect(question()).toBeNull();
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });
});

describe("keyboard focus in the headset calibration tool", () => {
  it("takes focus back when a step change removes the button that was pressed", async () => {
    const { backend } = await renderDialog();
    const dialog = screen.getByRole("dialog", { name: "Headset calibration" });
    button("Continue to recording").focus();
    fireEvent.click(button("Continue to recording"));
    expect(document.activeElement).toBe(dialog);
    // Within the recording, focus follows the buttons: from Start to Stop, so the take can be ended from the keyboard.
    button("Start recording").focus();
    fireEvent.click(button("Start recording"));
    await settle();
    expect(document.activeElement).toBe(button("Stop and keep"));
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(currentStep()).toBe("Solve");
    expect(document.activeElement).toBe(dialog);
    backend.job = JOB_FAILED_FIXTURE;
    await settle(SOLVE_POLL_MS);
    button("Back to set up").focus();
    fireEvent.click(button("Back to set up"));
    expect(document.activeElement).toBe(dialog);
  });

  it("takes focus back when the station's calibration is read after Read again was pressed", async () => {
    const backend = fakeHeadsetBackend();
    backend.loadOverview.mockRejectedValueOnce(new SettingsHttpError("calibration is not available yet", 503));
    await renderDialog({}, backend);
    button("Read again").focus();
    fireEvent.click(button("Read again"));
    await settle();
    expect(document.activeElement).toBe(screen.getByRole("dialog", { name: "Headset calibration" }));
  });

  it("lets the picked frames be reached with Tab, so the arrow keys can scroll to every frame", async () => {
    await renderDialog({}, fakeHeadsetBackend({ camera_job: JOB_DONE_FIXTURE }));
    const frames = screen.getByRole("list", { name: "Picked frames" });
    expect(frames.tabIndex).toBe(0);
    const last = button("Install position");
    last.focus();
    fireEvent.keyDown(last, { key: "Tab" });
    expect(document.activeElement).toBe(frames);
    fireEvent.keyDown(frames, { key: "Tab" });
    expect(document.activeElement).toBe(document.querySelector("details.calib-log > summary"));
    fireEvent.keyDown(document.activeElement as Element, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(frames);
  });

  it("takes focus when it opens, keeps it inside, and gives it back to the invoking control when it leaves", async () => {
    const trigger = document.createElement("button");
    document.body.appendChild(trigger);
    trigger.focus();
    const { unmount } = await renderDialog();
    const dialog = screen.getByRole("dialog", { name: "Headset calibration" });
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    expect(document.activeElement).toBe(dialog);
    trigger.focus();
    expect(document.activeElement).toBe(dialog);
    fireEvent.keyDown(dialog, { key: "Tab" });
    expect(document.activeElement).toBe(button("Close"));
    fireEvent.keyDown(document.activeElement as Element, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(button("Continue to recording"));
    unmount();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });
});
