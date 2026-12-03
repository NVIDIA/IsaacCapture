// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The rectification tool: what each camera's correction rests on and what this run applies, the controls, previewing, saving, and closing over unsaved choices. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { RectificationRefusal } from "./calibrationApi";
import {
  BORDER_REFUSAL,
  BORDER_WARNING,
  HEAD_APPLIED_FIXTURE,
  HEAD_PLAN_FIXTURE,
  OVERVIEW_FIXTURE,
  RECTIFICATION_FIXTURE,
  RECTIFICATION_PREVIEW_FIXTURE,
  UNCORRECTED_HEAD_FIXTURE,
  UNUSABLE_REFUSAL,
  fakeRectificationBackend,
} from "./calibrationTestDoubles";
import type { RectificationCamera, RectificationListing, RectificationPreview } from "./calibrationTypes";
import { RectificationDialog, statedMatrixFromText, type RectificationDialogProps } from "./RectificationDialog";
import { SettingsHttpError } from "./settingsApi";
import { fakeTakeBackend } from "./takeTestDoubles";

afterEach(cleanup);

function renderDialog(overrides: Partial<RectificationDialogProps> = {}, backend = fakeRectificationBackend()) {
  // The take tools answer from memory too: nothing here reaches for the network.
  const props = { onClose: vi.fn(), controlToken: "tok" as string | null, operatorName: "alex" as string | null, backend, takeBackend: fakeTakeBackend(), ...overrides };
  const utils = render(<RectificationDialog {...props} />);
  return { ...utils, props, backend };
}

const [HEAD, LEFT, RIGHT] = RECTIFICATION_FIXTURE.cameras;
/** A listing of the given camera roles on a station the launcher reported, with a sound plan file. As the backend
 * does, it says a restart is needed when any of its cameras does. */
const listingOf = (...cameras: RectificationCamera[]): RectificationListing => ({ ...RECTIFICATION_FIXTURE, cameras, restart_needed: cameras.some((camera) => camera.restart_needed) });
/** The dialog over a backend that lists only the given roles. */
const renderWith = (...cameras: RectificationCamera[]) => renderDialog({}, fakeRectificationBackend(listingOf(...cameras)));
/** A left wrist camera the bridge does not carry, with a calibration that can be corrected with and a live picture. */
const SOUND_LEFT: RectificationCamera = { ...UNCORRECTED_HEAD_FIXTURE, role: "wrist_left", camera: "left_cam", intrinsics_file: "left_wrist_camera_intrinsics.json", model: "pinhole", stream: null };

const dialog = () => screen.getByRole("dialog", { name: "Rectification" });
const card = (name: string) => screen.findByRole("region", { name });
const factsOf = (region: HTMLElement) => within(within(region).getByRole("list", { name: /: what its correction rests on$/ })).getAllByRole("listitem").map((fact) => fact.textContent);
const figuresOf = (region: HTMLElement) => Object.fromEntries(Array.from(region.querySelectorAll(".calib-figures > div")).map((line) => [line.querySelector("dt")?.textContent, line.querySelector("dd")?.textContent]));
const input = (region: HTMLElement, label: string) => within(region).getByLabelText(label) as HTMLInputElement;
const type = (region: HTMLElement, label: string, value: string) => fireEvent.change(input(region, label), { target: { value } });
const previewButton = (region: HTMLElement) => within(region).getByRole("button", { name: /^(Preview|Rendering…)$/ }) as HTMLButtonElement;
const saveButton = () => screen.getByRole("button", { name: /^(Save|Saving…)$/ }) as HTMLButtonElement;
/** What stands beside Save, and beside a card's Preview: the element each button is described by. */
const describedBy = (control: HTMLElement) => document.getElementById(control.getAttribute("aria-describedby") as string) as HTMLElement;
const held = (control: HTMLElement) => control.getAttribute("aria-disabled") === "true";
const backdrop = () => document.querySelector(".settings-backdrop") as HTMLElement;
const question = () => screen.queryByRole("group", { name: "Discard unsaved changes?" });
const tilesOf = (region: HTMLElement) => within(region).queryAllByRole("figure");
/** A camera matrix as a saved plan states it: its own focal length each way, no skew, a last row of 0 0 1. */
const STATED_K = [
  [812.5, 0, 960],
  [0, 806.25, 720],
  [0, 0, 1],
];
const MATRIX_LABELS = ["fx (px)", "fy (px)", "cx (px)", "cy (px)"];
/** What the four fields of a card's stated matrix hold, in the order fx, fy, cx, cy. */
const matrixOf = (region: HTMLElement) => MATRIX_LABELS.map((label) => input(region, label).value);
/** Which of a card's two views is chosen, by its label. */
const viewChosen = (region: HTMLElement) =>
  (within(region).getAllByRole("radio") as HTMLInputElement[])
    .filter((choice) => choice.checked)
    .map((choice) => choice.closest("label")?.textContent)
    .join("|");
/** Paste text into a field; says whether the browser was left to paste it as typed. */
const paste = (field: HTMLElement, text: string) => fireEvent.paste(field, { clipboardData: { getData: () => text } });

const NOTICE = "This tool chooses how each camera's picture is corrected. The correction is applied by the camera bridge when the capture stack starts; recordings then hold the corrected picture and say so.";
const HEAD_RESTS_ON = "Rests on head_camera_intrinsics.json: Fisheye lens model, error 0.31 px, calibrated 2026-11-24 10:15.";
const NOT_CORRECTED = "Not corrected in this run: its picture is shown and recorded as it is received.";
const NOT_BRIDGED = "The camera bridge does not carry this camera in this run, so a saved correction is not applied to it.";
const SAVED_NOT_APPLIED = "A correction is saved for this camera and not applied in this run.";
const TAKES_EFFECT = "takes effect when the capture stack is next started";
const MATRIX_NOTE =
  "The corrected camera's focal lengths and principal point, in pixels of the output size above. The matrix has no skew and its last row is 0 0 1. Paste four numbers (fx fy cx cy) or a whole 3 × 3 matrix into any of the fields. The balance and the field-of-view scale do not apply to a stated matrix.";
const OVERSAMPLE_NOTE =
  "With an oversample above 1 the correction is made that many times larger each way, and the camera bridge shrinks it to the output size: fine texture then does not shimmer where the corrected picture is much smaller than the camera's. The output size stays the size that is published and recorded.";
const WILL_NOT_START = "A correction is switched on for this camera, but its calibration cannot be used: the capture stack will not start with it. Switch it off, or calibrate the lens again.";
/** The banner at the top while what is saved for the named cameras waits for the capture stack. */
const banner = (names: string) => `Saved, not applied yet: what is saved for ${names} ${TAKES_EFFECT}. Until then each camera's picture is as this run corrects it.`;
const anyBanner = () => screen.queryByText(/^Saved, not applied yet/);

/** A preview that answers only when the test says so. */
function pendingPreview() {
  let answer: (preview: RectificationPreview) => void = () => undefined;
  let refuse: (error: Error) => void = () => undefined;
  const promise = new Promise<RectificationPreview>((resolve, reject) => {
    answer = resolve;
    refuse = reject;
  });
  return { promise, answer: (preview: RectificationPreview) => act(async () => answer(preview)), refuse: (error: Error) => act(async () => refuse(error)) };
}

describe("what the rectification tool is, and what it needs", () => {
  it("says at the top what it does, where the correction is applied, and that recordings then hold it", async () => {
    const { backend } = renderDialog();
    expect(dialog().getAttribute("aria-modal")).toBe("true");
    expect(within(dialog()).getByRole("heading", { name: "Rectification" })).toBeTruthy();
    await card("Ego (head)");
    expect(dialog().querySelector(".settings-content-body")?.firstElementChild?.textContent).toBe(NOTICE);
    expect(backend.list).toHaveBeenCalledWith("tok", expect.any(AbortSignal));
    expect(backend.files).toHaveBeenCalledWith("tok", expect.any(AbortSignal));
  });

  it("says to enter the control token in the recording panel while it is missing, and offers only Close", () => {
    for (const operatorName of ["alex", null]) {
      const { backend } = renderDialog({ controlToken: null, operatorName });
      expect(screen.getByText("Enter the control token in the recording panel to use this tool.")).toBeTruthy();
      expect(screen.getAllByRole("button").map((button) => button.textContent)).toEqual(["Close"]);
      expect(backend.list).not.toHaveBeenCalled();
      expect(backend.files).not.toHaveBeenCalled();
      // It still says what the tool is, so the operator knows what the credential is for.
      expect(screen.getByText(NOTICE)).toBeTruthy();
      cleanup();
    }
  });

  it("asks for no operator name: none of its calls carries one", async () => {
    for (const operatorName of [null, "  "]) {
      const { backend } = renderDialog({ operatorName });
      expect(await card("Ego (head)")).toBeTruthy();
      expect(screen.queryByText(/operator name/)).toBeNull();
      expect(backend.list).toHaveBeenCalledWith("tok", expect.any(AbortSignal));
      // The save is offered and sent like any other.
      type(await card("Ego (head)"), "Balance", "0.3");
      fireEvent.click(saveButton());
      await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
      cleanup();
    }
  });

  it("says why the listing could not be read, and reads it again on request", async () => {
    const backend = fakeRectificationBackend();
    backend.list.mockRejectedValueOnce(new SettingsHttpError("calibration is not available yet", 503));
    renderDialog({}, backend);
    expect(await screen.findByText("Rectification unavailable: calibration is not available yet")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Save" })).toBeNull();
    const again = screen.getByRole("button", { name: "Read again" });
    again.focus();
    fireEvent.click(again);
    expect(await card("Ego (head)")).toBeTruthy();
    expect(backend.list).toHaveBeenCalledTimes(2);
    // The button went with the failure; focus is back on the dialog, not on the page behind it.
    expect(document.activeElement).toBe(dialog());
  });

  it("says so when the station has no camera roles, and offers nothing to save", async () => {
    renderWith();
    expect(await screen.findByText("This station has no camera roles.")).toBeTruthy();
    // Nothing to save, so no Save; a kept take can still be opened.
    expect(screen.getAllByRole("button").map((button) => button.textContent)).toEqual(["Close", "Choose a take"]);
  });
});

describe("a camera's card", () => {
  it("has one card per camera role, in the backend's order, named with the camera that fills it", async () => {
    const { backend } = renderDialog();
    await card("Ego (head)");
    // The way into kept takes stands above the cameras' cards, which are as they were.
    expect(screen.getAllByRole("region").map((region) => region.getAttribute("aria-label"))).toEqual(["Recorded takes", "Ego (head)", "Left wrist", "Right wrist"]);
    expect(screen.getByRole("heading", { name: "Ego (head) — head_cam" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Right wrist" })).toBeTruthy();
    // Nothing is rendered until asked for.
    expect(screen.queryByRole("img")).toBeNull();
    expect(backend.preview).not.toHaveBeenCalled();
  });

  it("says what the correction rests on, what the bridge receives and publishes, and what this run applies", async () => {
    renderDialog();
    expect(factsOf(await card("Ego (head)"))).toEqual([
      HEAD_RESTS_ON,
      "The camera bridge receives 3840 × 2160 px and publishes 1920 × 1440 px.",
      "Corrected in this run to 1920 × 1440 px (balance 0, field-of-view scale 1): 98.4° across, 81.7° down, 0% of the picture without a source pixel.",
      "This is what is saved, built from the calibration installed now.",
    ]);
  });

  it("says a role is not calibrated yet and has no camera, and offers it no controls", async () => {
    renderDialog();
    const right = await card("Right wrist");
    expect(factsOf(right)).toEqual([
      "No camera is assigned to this role on the station in use.",
      "Not calibrated yet: right_wrist_camera_intrinsics.json is not installed. Calibrate this camera's lens with Wrist camera calibration first.",
      NOT_CORRECTED,
    ]);
    expect(within(right).queryByRole("checkbox")).toBeNull();
    expect(within(right).queryByRole("button")).toBeNull();
  });

  it("gives the reasons a calibration cannot be corrected with, as sentences, in place of the controls", async () => {
    const { backend } = renderDialog();
    const left = await card("Left wrist");
    expect(factsOf(left)).toEqual(["Rests on left_wrist_camera_intrinsics.json: Standard (radial-tangential) lens model.", NOT_CORRECTED, NOT_BRIDGED]);
    expect(within(within(left).getByRole("list", { name: "Why Left wrist cannot be corrected" })).getAllByRole("listitem").map((reason) => reason.textContent)).toEqual([
      "Solve quality 0.82 px is not good enough to correct a picture with",
    ]);
    expect(within(left).queryByRole("checkbox")).toBeNull();
    expect(within(left).queryByRole("button")).toBeNull();
    expect(backend.preview).not.toHaveBeenCalled();
  });

  it("shows a reason that leads with a file's name as it was sent, and does not say a file that cannot be read states no lens model", async () => {
    const unreadable = "left_wrist_camera_intrinsics.json is not valid JSON";
    const elsewhere = "left_wrist_camera_intrinsics.json was solved for camera 'cam_a', and 'left_cam' fills the role now; calibrate this camera to replace it";
    renderWith({ ...LEFT, model: null, problems: [unreadable, elsewhere, "the solve error is 0.90 px, and rectification needs one under 0.5 px"] });
    const left = await card("Left wrist");
    // A capital would change the file's name; a reason worded mid-sentence still gets one.
    expect(within(within(left).getByRole("list", { name: "Why Left wrist cannot be corrected" })).getAllByRole("listitem").map((reason) => reason.textContent)).toEqual([
      unreadable,
      elsewhere,
      "The solve error is 0.90 px, and rectification needs one under 0.5 px",
    ]);
    // The reasons say what is wrong with the file: the card says of it only that it is there.
    expect(factsOf(left)[0]).toBe("left_wrist_camera_intrinsics.json is installed.");
    cleanup();
    // What the station's file does state is still said of a calibration that names no model.
    const backend = fakeRectificationBackend(listingOf({ ...LEFT, model: null }));
    backend.files.mockResolvedValueOnce([{ name: "left_wrist_camera_intrinsics.json", present: true, readable: true, quality: { rms_px: 0.82 } }]);
    renderDialog({}, backend);
    await waitFor(async () => expect(factsOf(await card("Left wrist"))[0]).toBe("Rests on left_wrist_camera_intrinsics.json: error 0.82 px."));
  });

  it("says by how much the bridge divides a picture it publishes smaller, and that nothing is corrected", async () => {
    renderWith(UNCORRECTED_HEAD_FIXTURE);
    expect(factsOf(await card("Ego (head)"))).toEqual([HEAD_RESTS_ON, "The camera bridge receives 3840 × 2160 px and publishes 1920 × 1080 px, the picture divided by 2.", NOT_CORRECTED]);
  });

  it("says the bridge does not carry a camera the launcher did not report, and names a role it has no label for as the backend does", async () => {
    renderWith({ ...UNCORRECTED_HEAD_FIXTURE, role: "chest", stream: null, model: null, intrinsics_file: "chest_camera_intrinsics.json" });
    const chest = await card("chest");
    expect(factsOf(chest)).toEqual(["Rests on chest_camera_intrinsics.json: it states no lens model.", NOT_CORRECTED, NOT_BRIDGED]);
    // Said before anything is saved, as information: the switch is still offered, and warns once it is used.
    expect(chest.querySelector(".calib-rect-facts .tone-warning")).toBeNull();
    expect(within(chest).getByRole("checkbox", { name: "Correct this camera's picture" })).toBeTruthy();
  });

  it("says nothing of this run on a card when the launcher's report was not read, and shows the backend's note on that", async () => {
    const note = "This tool cannot tell what this run applies: the backend was given no report of the camera streams, as when it is not started by the launcher.";
    renderDialog({}, fakeRectificationBackend({ ...listingOf({ ...UNCORRECTED_HEAD_FIXTURE, stream: null, plan: HEAD_PLAN_FIXTURE }, RIGHT), streams_reported: false, notes: [note] }));
    // Neither that the camera is not corrected, nor that the bridge does not carry it, nor that what is saved waits.
    expect(factsOf(await card("Ego (head)"))).toEqual([HEAD_RESTS_ON]);
    expect(factsOf(await card("Right wrist"))).toHaveLength(2);
    expect(screen.getByText(note)).toBeTruthy();
    expect(anyBanner()).toBeNull();
  });

  it("still shows the cards when the calibration files cannot be read, and says the error and date are missing", async () => {
    const backend = fakeRectificationBackend();
    backend.files.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    await waitFor(() => expect(factsOf(head)[0]).toBe("Rests on head_camera_intrinsics.json: Fisheye lens model. Its error and date could not be read: the backend did not answer in time."));
    expect(previewButton(head)).toBeTruthy();
  });

  it("leaves out an error or a date the station's file does not state", async () => {
    const backend = fakeRectificationBackend();
    backend.files.mockResolvedValueOnce([{ name: "head_camera_intrinsics.json", present: true, readable: true, calibrated_at: "yesterday" }]);
    renderDialog({}, backend);
    await waitFor(async () => expect(factsOf(await card("Ego (head)"))[0]).toBe("Rests on head_camera_intrinsics.json: Fisheye lens model, calibrated yesterday."));
  });

  it("warns when what is saved is not what this run applies, and when the calibration was replaced since", async () => {
    renderWith({ ...HEAD, restart_needed: true, applied: { ...HEAD_APPLIED_FIXTURE, plan_matches: false, calibration_matches: false } });
    const head = await card("Ego (head)");
    expect(factsOf(head).slice(3)).toEqual([
      "What is saved for this camera is not what this run applies. What is saved takes effect when the capture stack is next started.",
      "The calibration installed now is not the one this run's correction was built from. The installed one is used when the capture stack is next started.",
    ]);
    expect(head.querySelectorAll(".calib-rect-facts .tone-warning")).toHaveLength(2);
    expect(head.querySelector(".calib-rect-facts .tone-positive")).toBeNull();
    cleanup();
    // With the correction switched off, the next start builds nothing from the calibration installed by then.
    renderWith({ ...HEAD, restart_needed: true, plan: { ...HEAD_PLAN_FIXTURE, enabled: false }, applied: { ...HEAD_APPLIED_FIXTURE, plan_matches: false, calibration_matches: false } });
    expect(factsOf(await card("Ego (head)")).slice(3)).toEqual([
      "What is saved for this camera is not what this run applies. What is saved takes effect when the capture stack is next started.",
      "The calibration installed now is not the one this run's correction was built from.",
    ]);
  });

  it("says a correction that is saved and not applied in this run waits for the capture stack", async () => {
    renderWith({ ...UNCORRECTED_HEAD_FIXTURE, plan: HEAD_PLAN_FIXTURE, restart_needed: true });
    expect(factsOf(await card("Ego (head)")).slice(2)).toEqual([NOT_CORRECTED, `${SAVED_NOT_APPLIED} It ${TAKES_EFFECT}.`]);
  });

  it("does not say a saved correction takes effect when its calibration cannot be used: the capture stack will not start with it", async () => {
    // Saved and switched on for a bridged camera whose lens was calibrated again, too poorly to correct with.
    const unusable = ["the solve error is 0.90 px, and rectification needs one under 0.5 px"];
    renderWith({ ...UNCORRECTED_HEAD_FIXTURE, plan: HEAD_PLAN_FIXTURE, problems: unusable });
    const head = await card("Ego (head)");
    expect(factsOf(head).slice(2)).toEqual([NOT_CORRECTED, SAVED_NOT_APPLIED]);
    expect(within(head).getByText(WILL_NOT_START)).toBeTruthy();
    expect(anyBanner()).toBeNull();
    expect(dialog().textContent).not.toContain(TAKES_EFFECT);
    cleanup();
    // The same for a camera this run corrects: neither what is saved nor the calibration installed now is promised.
    renderWith({ ...HEAD, problems: unusable, applied: { ...HEAD_APPLIED_FIXTURE, plan_matches: false, calibration_matches: false } });
    expect(factsOf(await card("Ego (head)")).slice(3)).toEqual([
      "What is saved for this camera is not what this run applies.",
      "The calibration installed now is not the one this run's correction was built from.",
    ]);
    expect(dialog().textContent).not.toContain(TAKES_EFFECT);
  });

  it("says a correction saved for a camera the bridge does not carry is not applied, and never that it takes effect", async () => {
    renderWith(HEAD, { ...SOUND_LEFT, plan: { ...HEAD_PLAN_FIXTURE, output_size_wh: [640, 480] } });
    const left = await card("Left wrist");
    expect(factsOf(left).slice(1)).toEqual([NOT_CORRECTED, NOT_BRIDGED]);
    // A warning now: a correction is switched on that nothing applies.
    expect(Array.from(left.querySelectorAll(".calib-rect-facts .tone-warning")).map((fact) => fact.textContent)).toEqual([NOT_BRIDGED]);
    expect(anyBanner()).toBeNull();
    expect(dialog().textContent).not.toContain(TAKES_EFFECT);
  });

  it("lists what the planner warns of in the correction that is saved, without a preview", async () => {
    const warning = "the corrected picture looks up to 63 degrees off the lens's axis, and the calibration saw the board only out to 40 degrees: beyond that the lens model is a guess";
    const { backend } = renderWith({ ...HEAD, warnings: [warning] });
    const head = await card("Ego (head)");
    expect(within(head).getByText("The planner warns of the correction saved for this camera:")).toBeTruthy();
    expect(within(within(head).getByRole("list", { name: "Ego (head): what the planner warns of in what is saved" })).getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "The corrected picture looks up to 63 degrees off the lens's axis, and the calibration saw the board only out to 40 degrees: beyond that the lens model is a guess",
    ]);
    expect(backend.preview).not.toHaveBeenCalled();
    // A warning takes no control away.
    expect(previewButton(head)).toBeTruthy();
    cleanup();
    renderDialog();
    expect(within(await card("Ego (head)")).queryByRole("list", { name: /what the planner warns of in what is saved$/ })).toBeNull();
  });

  it("shows only the figures this run's correction carries", async () => {
    renderWith({ ...HEAD, applied: { plan_matches: true, calibration_matches: true } });
    expect(factsOf(await card("Ego (head)"))[2]).toBe("Corrected in this run.");
    cleanup();
    renderWith({ ...HEAD, applied: { plan_matches: true, calibration_matches: true, output_size_wh: [1280, 960], outside_share: 0.0004 } });
    // A share too small to show still does not read as none.
    expect(factsOf(await card("Ego (head)"))[2]).toBe("Corrected in this run to 1280 × 960 px: under 0.1% of the picture without a source pixel.");
  });

  it("says in a banner for which cameras what is saved takes effect when the capture stack is next started", async () => {
    const waitingHead = { ...UNCORRECTED_HEAD_FIXTURE, plan: HEAD_PLAN_FIXTURE, restart_needed: true };
    // The left wrist's correction is saved too, and the bridge does not carry that camera: it is left out.
    renderWith(waitingHead, { ...SOUND_LEFT, plan: { ...HEAD_PLAN_FIXTURE, output_size_wh: [640, 480] } });
    await card("Ego (head)");
    expect(screen.getByText(banner("Ego (head)")).getAttribute("role")).toBe("status");
    cleanup();
    renderWith(waitingHead, { ...waitingHead, role: "wrist_left" }, { ...waitingHead, role: "wrist_right" });
    await card("Ego (head)");
    expect(screen.getByText(banner("Ego (head), Left wrist and Right wrist"))).toBeTruthy();
    cleanup();
    renderDialog();
    await card("Ego (head)");
    expect(anyBanner()).toBeNull();
  });

  it("shows the backend's notes on the station's rectification as they come, and holds no control over them", async () => {
    const notes = [
      "This run was started with rectification switched off: saved corrections are not applied until the capture stack is started without that option.",
      "plan.json leads a note that is shown as sent.",
    ];
    const { backend } = renderDialog({}, fakeRectificationBackend({ ...listingOf(UNCORRECTED_HEAD_FIXTURE), notes }));
    const head = await card("Ego (head)");
    expect(Array.from(dialog().querySelectorAll('[role="note"]')).map((note) => note.textContent)).toEqual(notes);
    // Every control is where it is without a note, and a change is saved as ever.
    expect(held(previewButton(head))).toBe(false);
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    // The notes are the listing's, and stand as long as the listing carries them.
    expect(dialog().querySelectorAll('[role="note"]')).toHaveLength(2);
  });
});

describe("a camera's controls", () => {
  it("opens on what is saved for the role", async () => {
    renderWith({ ...HEAD, plan: { enabled: true, output_size_wh: [1280, 960], balance: 0.35, fov_scale: 1.2, allow_border: true, K: null } });
    const head = await card("Ego (head)");
    expect((within(head).getByRole("checkbox", { name: "Correct this camera's picture" }) as HTMLInputElement).checked).toBe(true);
    expect([input(head, "Output width (px)").value, input(head, "Output height (px)").value, input(head, "Balance").value, input(head, "Field-of-view scale").value]).toEqual(["1280", "960", "0.35", "1.2"]);
    expect((within(head).getByRole("checkbox", { name: "Allow borders" }) as HTMLInputElement).checked).toBe(true);
    // The balance's number is shown beside its slider.
    expect(head.querySelector("output")?.textContent).toBe("0.35");
  });

  it("opens a role with nothing saved switched off, at the size its picture is published at", async () => {
    renderWith(UNCORRECTED_HEAD_FIXTURE);
    const head = await card("Ego (head)");
    expect((within(head).getByRole("checkbox", { name: "Correct this camera's picture" }) as HTMLInputElement).checked).toBe(false);
    expect([input(head, "Output width (px)").value, input(head, "Output height (px)").value, input(head, "Balance").value, input(head, "Field-of-view scale").value]).toEqual(["1920", "1080", "0", "1"]);
    expect((within(head).getByRole("checkbox", { name: "Allow borders" }) as HTMLInputElement).checked).toBe(false);
    cleanup();
    // With no stream reported either there is no size to start from, and none is made up.
    renderWith({ ...UNCORRECTED_HEAD_FIXTURE, stream: null });
    expect(input(await card("Ego (head)"), "Output width (px)").value).toBe("");
  });

  it("gives every number a label, a step and a lower bound, and the slider its ends in words", async () => {
    renderDialog();
    const head = await card("Ego (head)");
    const attributes = (label: string) => ["type", "min", "max", "step"].map((name) => input(head, label).getAttribute(name));
    expect(attributes("Output width (px)")).toEqual(["number", "2", null, "2"]);
    expect(attributes("Output height (px)")).toEqual(["number", "2", null, "2"]);
    expect(attributes("Field-of-view scale")).toEqual(["number", "0.05", null, "0.05"]);
    expect(attributes("Balance")).toEqual(["range", "0", "1", "0.01"]);
    const balance = input(head, "Balance");
    expect(describedBy(balance).textContent).toBe("0: only pixels the camera supplies1: the whole field of view");
    // A slider is moved with the keyboard by the browser itself; its number follows.
    fireEvent.change(balance, { target: { value: "0.4" } });
    expect([balance.getAttribute("aria-valuetext"), head.querySelector("output")?.textContent]).toEqual(["0.40", "0.40"]);
  });

  it("opens on a camera matrix the saved plan states, in fields to change, with the sliders set aside, and passes it on", async () => {
    const { backend } = renderWith({ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, K: STATED_K } });
    const head = await card("Ego (head)");
    expect(viewChosen(head)).toBe("Stated camera matrix");
    expect(matrixOf(head)).toEqual(["812.5", "806.25", "960", "720"]);
    expect([input(head, "Balance").disabled, input(head, "Field-of-view scale").disabled, input(head, "Output width (px)").disabled, input(head, "Oversample").disabled]).toEqual([true, true, false, false]);
    // What is saved is what the card opened with: nothing waits to be saved.
    expect(within(head).queryByText("Not saved")).toBeNull();
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    expect(backend.preview.mock.calls[0][1].K).toEqual(STATED_K);
    type(head, "Output width (px)", "1280");
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    expect(backend.save.mock.calls[0][1].cameras.ego).toEqual({ ...HEAD_PLAN_FIXTURE, output_size_wh: [1280, 1440], K: STATED_K });
  });

  it("opens a plan that leaves the view to the sliders as fitted, with no matrix fields", async () => {
    renderDialog();
    const head = await card("Ego (head)");
    expect(viewChosen(head)).toBe("Fitted from the balance and the field-of-view scale");
    expect(within(head).queryByRole("group", { name: "Ego (head): stated camera matrix" })).toBeNull();
    expect([input(head, "Balance").disabled, input(head, "Field-of-view scale").disabled]).toEqual([false, false]);
  });

  it("offers no number for a stated matrix: the fields open empty, and Preview and Save wait for all four", async () => {
    const { backend } = renderDialog();
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    expect(matrixOf(head)).toEqual(["", "", "", ""]);
    for (const label of MATRIX_LABELS) expect([input(head, label).placeholder, input(head, label).getAttribute("step"), input(head, label).getAttribute("min")]).toEqual(["", "any", null]);
    const waiting = "The stated camera matrix needs fx, fy, cx and cy as numbers, with fx and fy above 0.";
    expect([held(previewButton(head)), describedBy(previewButton(head)).textContent]).toEqual([true, waiting]);
    expect([held(saveButton()), describedBy(saveButton()).textContent]).toEqual([true, `Ego (head): ${waiting.charAt(0).toLowerCase()}${waiting.slice(1)}`]);
    type(head, "fx (px)", "812.5");
    type(head, "fy (px)", "806.25");
    type(head, "cx (px)", "960");
    // Three of four are not a camera yet, and neither is a focal length of nothing.
    expect(held(previewButton(head))).toBe(true);
    type(head, "cy (px)", "720");
    expect([held(previewButton(head)), describedBy(previewButton(head)).textContent, held(saveButton())]).toEqual([false, "", false]);
    type(head, "fy (px)", "0");
    expect(held(previewButton(head))).toBe(true);
    type(head, "fy (px)", "806.25");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    // The matrix has no skew, and its last row is 0 0 1.
    expect(backend.preview).toHaveBeenCalledWith("tok", { role: "ego", output_size_wh: [1920, 1440], balance: 0, fov_scale: 1, allow_border: false, K: STATED_K, oversample: 1 }, expect.any(AbortSignal));
    expect(figuresOf(head)["Principal point"]).toBe("960, 720 px");
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    expect(backend.save.mock.calls[0][1].cameras.ego).toEqual({ ...HEAD_PLAN_FIXTURE, K: STATED_K });
    // The reply's listing holds the matrix, and the card shows it as saved.
    await waitFor(() => expect(within(head).queryByText("Not saved")).toBeNull());
    expect([viewChosen(head), matrixOf(head)]).toEqual(["Stated camera matrix", ["812.5", "806.25", "960", "720"]]);
  });

  it("says what the four numbers are, and that the sliders do not apply to them", async () => {
    renderDialog();
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    const matrix = within(head).getByRole("group", { name: "Ego (head): stated camera matrix" });
    expect(within(matrix).getByText(MATRIX_NOTE)).toBeTruthy();
    expect([input(head, "Balance").disabled, input(head, "Field-of-view scale").disabled]).toEqual([true, true]);
  });

  it("is not held by a field-of-view scale that does not read, which a stated matrix has no use for and holds the field of", async () => {
    const { backend } = renderWith({ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, K: STATED_K } });
    const head = await card("Ego (head)");
    // Emptied while the view was fitted, then the view is stated: the field can no longer be put right.
    fireEvent.click(within(head).getByRole("radio", { name: "Fitted from the balance and the field-of-view scale" }));
    type(head, "Field-of-view scale", "");
    expect([held(previewButton(head)), describedBy(previewButton(head)).textContent]).toEqual([true, "The field-of-view scale must be a number above 0."]);
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    expect([input(head, "Field-of-view scale").disabled, held(previewButton(head)), describedBy(previewButton(head)).textContent]).toEqual([true, false, ""]);
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    // The scale that changes nothing goes with the matrix.
    expect(backend.preview.mock.calls[0][1]).toMatchObject({ K: STATED_K, fov_scale: 1 });
  });

  it("goes back to the fitted view with the balance it had, and sends no matrix then", async () => {
    const { backend } = renderWith({ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, balance: 0.35, K: STATED_K } });
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("radio", { name: "Fitted from the balance and the field-of-view scale" }));
    expect(within(head).queryByRole("group", { name: "Ego (head): stated camera matrix" })).toBeNull();
    expect([input(head, "Balance").disabled, input(head, "Balance").value]).toEqual([false, "0.35"]);
    expect(within(head).getByText("Not saved")).toBeTruthy();
    // The numbers are kept while the choice is not saved, should the operator switch back.
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    expect(matrixOf(head)).toEqual(["812.5", "806.25", "960", "720"]);
    expect(within(head).queryByText("Not saved")).toBeNull();
    fireEvent.click(within(head).getByRole("radio", { name: "Fitted from the balance and the field-of-view scale" }));
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    expect(backend.save.mock.calls[0][1].cameras.ego).toEqual({ ...HEAD_PLAN_FIXTURE, balance: 0.35, K: null });
    // Saved as fitted, the card holds what is saved: no matrix.
    await waitFor(() => expect(within(head).queryByText("Not saved")).toBeNull());
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    expect(matrixOf(head)).toEqual(["", "", "", ""]);
  });

  it("takes four numbers, or a whole matrix, pasted into any of the fields", async () => {
    renderDialog();
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    paste(input(head, "cx (px)"), "812.5 806.25 960 720");
    expect(matrixOf(head)).toEqual(["812.5", "806.25", "960", "720"]);
    paste(input(head, "fx (px)"), "[[700.5, 0, 640.25],\n [0, 699, 360.75],\n [0, 0, 1]]");
    expect(matrixOf(head)).toEqual(["700.5", "699", "640.25", "360.75"]);
    expect(within(head).queryByRole("alert")).toBeNull();
    expect(held(previewButton(head))).toBe(false);
  });

  it("does not take a pasted matrix with a skew or another last row, and says why", async () => {
    renderDialog();
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    paste(input(head, "fx (px)"), "700 0.5 640 0 700 360 0 0 1");
    expect(within(head).getByRole("alert").textContent).toBe("Not pasted: that matrix has a skew, or a last row other than 0 0 1, which a stated view cannot have.");
    // Dropping the skew without a word would correct with another camera than the one pasted.
    expect(matrixOf(head)).toEqual(["", "", "", ""]);
    paste(input(head, "fx (px)"), "700 0 640 0 700 360 0 0 1");
    expect(within(head).queryByRole("alert")).toBeNull();
    expect(matrixOf(head)).toEqual(["700", "700", "640", "360"]);
  });

  it("leaves a single pasted number to the field it was pasted into", async () => {
    renderDialog();
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    // Not prevented: the browser pastes it as typed.
    expect(paste(input(head, "fx (px)"), "812.5")).toBe(true);
    expect(paste(input(head, "fx (px)"), "812.5 806.25 960 720")).toBe(false);
  });

  it("shows the planner's refusal of a stated matrix it does not take", async () => {
    const backend = fakeRectificationBackend();
    backend.preview.mockRejectedValueOnce(new SettingsHttpError("the stated camera matrix puts the principal point outside the corrected picture", 409));
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    paste(input(head, "fx (px)"), "812.5 806.25 9600 720");
    fireEvent.click(previewButton(head));
    expect((await within(head).findByRole("alert")).textContent).toBe("The stated camera matrix puts the principal point outside the corrected picture");
  });
});

describe("reading a stated camera matrix out of pasted text", () => {
  it("reads four numbers as fx, fy, cx and cy, whatever stands between them", () => {
    for (const text of ["812.5 806.25 960 720", "812.5, 806.25, 960, 720", "fx=812.5 fy=806.25\ncx=960 cy=720", "[812.5; 806.25; 960; 720]"]) expect(statedMatrixFromText(text)).toEqual({ fx: 812.5, fy: 806.25, cx: 960, cy: 720 });
    expect(statedMatrixFromText("8.125e2 .5 -3 +4")).toEqual({ fx: 812.5, fy: 0.5, cx: -3, cy: 4 });
  });

  it("reads nine numbers as the matrix row by row", () => {
    expect(statedMatrixFromText("[[812.5, 0.0, 960.0], [0.0, 806.25, 720.0], [0.0, 0.0, 1.0]]")).toEqual({ fx: 812.5, fy: 806.25, cx: 960, cy: 720 });
    expect(statedMatrixFromText("812.5 0 960\n0 806.25 720\n0 0 1")).toEqual({ fx: 812.5, fy: 806.25, cx: 960, cy: 720 });
  });

  it("refuses nine numbers that are not a camera matrix without skew", () => {
    const problem = { problem: "that matrix has a skew, or a last row other than 0 0 1, which a stated view cannot have" };
    expect(statedMatrixFromText("812.5 0.1 960 0 806.25 720 0 0 1")).toEqual(problem);
    expect(statedMatrixFromText("812.5 0 960 0.1 806.25 720 0 0 1")).toEqual(problem);
    expect(statedMatrixFromText("812.5 0 960 0 806.25 720 0 0 2")).toEqual(problem);
    expect(statedMatrixFromText("812.5 0 960 0 806.25 720 0.001 0 1")).toEqual(problem);
  });

  it("reads nothing out of any other text, which is then pasted as typed", () => {
    for (const text of ["", "812.5", "812.5 806.25", "1 2 3 4 5", "no numbers here", "1 2 3 4 5 6 7 8 9 10"]) expect(statedMatrixFromText(text)).toBeNull();
  });
});

describe("the oversample", () => {
  it("opens on the oversample saved for the role, and on 1 for a choice that states none", async () => {
    renderWith({ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, oversample: 3 } });
    expect(input(await card("Ego (head)"), "Oversample").value).toBe("3");
    cleanup();
    const { oversample: _oversample, ...stated } = HEAD_PLAN_FIXTURE;
    renderWith({ ...HEAD, plan: stated }, SOUND_LEFT);
    expect(input(await card("Ego (head)"), "Oversample").value).toBe("1");
    expect(input(await card("Left wrist"), "Oversample").value).toBe("1");
  });

  it("is a whole number of at least 1, said in words beside it, and holds Preview and Save while it is not", async () => {
    renderDialog();
    const head = await card("Ego (head)");
    expect(["type", "min", "max", "step"].map((name) => input(head, "Oversample").getAttribute(name))).toEqual(["number", "1", null, "1"]);
    expect(within(head).getByText(OVERSAMPLE_NOTE)).toBeTruthy();
    for (const typed of ["0", "1.5", ""]) {
      type(head, "Oversample", typed);
      expect([held(previewButton(head)), describedBy(previewButton(head)).textContent, held(saveButton())]).toEqual([true, "The oversample must be a whole number of at least 1.", true]);
    }
    type(head, "Oversample", "2");
    expect([held(previewButton(head)), held(saveButton())]).toEqual([false, false]);
  });

  it("is sent with a preview and with a save, and the planner says how large it may be", async () => {
    const { backend } = renderDialog();
    const head = await card("Ego (head)");
    type(head, "Oversample", "9");
    fireEvent.click(previewButton(head));
    expect((await within(head).findByRole("alert")).textContent).toBe("The oversample must be a whole number from 1 to 8");
    expect(backend.preview.mock.calls[0][1].oversample).toBe(9);
    type(head, "Oversample", "2");
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    expect(backend.save.mock.calls[0][1].cameras.ego).toEqual({ ...HEAD_PLAN_FIXTURE, oversample: 2 });
    await waitFor(() => expect(within(head).queryByText("Not saved")).toBeNull());
    expect(input(head, "Oversample").value).toBe("2");
    expect(screen.getByText(banner("Ego (head)"))).toBeTruthy();
  });

  it("offers the oversample the planner suggests where its warning names one, and takes it into the control when asked", async () => {
    const { backend } = renderDialog();
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    const offer = within(head).getByText(/^The planner suggests an oversample of 2 for this view\./);
    expect(offer.className).toBe("settings-note tone-warning calib-rect-suggest");
    // At an oversample of 1 the correction is made at the size it is published at: nothing more to say of it.
    expect(figuresOf(head)["Corrected at"]).toBeUndefined();
    const take = within(head).getByRole("button", { name: "Set the oversample to 2" });
    take.focus();
    expect(held(take)).toBe(false);
    fireEvent.click(take);
    expect(input(head, "Oversample").value).toBe("2");
    // Taken, the button is held where it is, with the focus that pressed it.
    expect([held(take), document.activeElement]).toEqual([true, take]);
    // The pictures on screen are of the oversample before, and say so until the next preview.
    expect(within(head).getByText("These pictures are of other values than the controls hold now. Preview again to see what the controls give.")).toBeTruthy();
    expect(within(head).getByText("Not saved")).toBeTruthy();
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(backend.preview).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(figuresOf(head)["Corrected at"]).toBe("3840 × 2880 px, then shrunk by 2 to the output size"));
    expect(backend.preview.mock.calls[1][1].oversample).toBe(2);
    // The size that is published stays beside it, on the corrected picture.
    expect(tilesOf(head)[1].querySelector("figcaption")?.textContent).toBe("Corrected · 1920 × 1440 px");
    expect(figuresOf(head)["Source pixels per output pixel"]).toBe("0.51 at the centre, 1.21 at the worst place");
    // With the suggestion taken the planner warns of nothing, and nothing more is offered.
    expect(within(head).queryByRole("list", { name: "Ego (head): what the planner warns of" })).toBeNull();
    expect(within(head).queryByText(/^The planner suggests an oversample/)).toBeNull();
    expect(within(head).queryByRole("button", { name: /^Set the oversample/ })).toBeNull();
  });

  it("offers nothing for a preview that states no suggestion, or one no larger than the oversample previewed", async () => {
    const backend = fakeRectificationBackend();
    const { suggested_oversample: _suggested, ...unsuggested } = RECTIFICATION_PREVIEW_FIXTURE.figures;
    backend.preview.mockResolvedValueOnce({ ...RECTIFICATION_PREVIEW_FIXTURE, figures: unsuggested });
    backend.preview.mockResolvedValueOnce({ ...RECTIFICATION_PREVIEW_FIXTURE, figures: { ...RECTIFICATION_PREVIEW_FIXTURE.figures, oversample: 4, table_size_wh: [7680, 5760], suggested_oversample: 2 } });
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    expect(within(head).queryByText(/^The planner suggests an oversample/)).toBeNull();
    type(head, "Oversample", "4");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(figuresOf(head)["Corrected at"]).toBe("7680 × 5760 px, then shrunk by 4 to the output size"));
    expect(within(head).queryByText(/^The planner suggests an oversample/)).toBeNull();
  });

  it("says the size a corrected stream is made at beside the size it is published at, and the oversample this run applies", async () => {
    renderWith({ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, oversample: 2 }, applied: { ...HEAD_APPLIED_FIXTURE, oversample: 2 }, stream: { source_size_wh: [3840, 2160], divisor: 2, published_size_wh: [1920, 1440] } });
    const head = await card("Ego (head)");
    expect(factsOf(head).slice(1, 3)).toEqual([
      "The camera bridge receives 3840 × 2160 px and publishes 1920 × 1440 px, corrected at 3840 × 2880 px and shrunk by 2.",
      "Corrected in this run to 1920 × 1440 px (balance 0, field-of-view scale 1, oversample 2): 98.4° across, 81.7° down, 0% of the picture without a source pixel.",
    ]);
    cleanup();
    // A stream that is not corrected is divided as it is received, which is another thing.
    renderWith(UNCORRECTED_HEAD_FIXTURE);
    expect(factsOf(await card("Ego (head)"))[1]).toBe("The camera bridge receives 3840 × 2160 px and publishes 1920 × 1080 px, the picture divided by 2.");
    cleanup();
    // At an oversample of 1 a corrected stream is made at the size it is published at.
    renderDialog();
    expect(factsOf(await card("Ego (head)")).slice(1, 3)).toEqual([
      "The camera bridge receives 3840 × 2160 px and publishes 1920 × 1440 px.",
      "Corrected in this run to 1920 × 1440 px (balance 0, field-of-view scale 1): 98.4° across, 81.7° down, 0% of the picture without a source pixel.",
    ]);
  });
});

describe("a run whose correction was a stated camera matrix", () => {
  /** What the listing says of a run that applied the stated matrix: it has no balance and no scale. */
  const STATED_APPLIED = { ...HEAD_APPLIED_FIXTURE, balance: null, fov_scale: null, explicit_K: true, K: STATED_K };

  it("says so in place of a balance and a scale, with the matrix's four numbers", async () => {
    renderWith({ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, K: STATED_K }, applied: STATED_APPLIED });
    const head = await card("Ego (head)");
    expect(factsOf(head).slice(2)).toEqual([
      "Corrected in this run to 1920 × 1440 px (stated camera matrix: fx 812.5, fy 806.3, cx 960, cy 720): 98.4° across, 81.7° down, 0% of the picture without a source pixel.",
      "This is what is saved, built from the calibration installed now.",
    ]);
  });

  it("sets the oversample apart from the matrix's own commas", async () => {
    renderWith({ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, K: STATED_K, oversample: 2 }, applied: { ...STATED_APPLIED, oversample: 2 }, stream: { source_size_wh: [3840, 2160], divisor: 2, published_size_wh: [1920, 1440] } });
    expect(factsOf(await card("Ego (head)"))[2]).toBe("Corrected in this run to 1920 × 1440 px (stated camera matrix: fx 812.5, fy 806.3, cx 960, cy 720; oversample 2): 98.4° across, 81.7° down, 0% of the picture without a source pixel.");
  });

  it("says a stated camera matrix without its numbers when the backend could not carry them", async () => {
    for (const K of [null, undefined, [[812.5, 0, 960]], "soon"]) {
      renderWith({ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, K: STATED_K, oversample: 2 }, applied: { ...STATED_APPLIED, oversample: 2, K: K as number[][] | null } });
      expect(factsOf(await card("Ego (head)"))[2]).toBe("Corrected in this run to 1920 × 1440 px (stated camera matrix, oversample 2): 98.4° across, 81.7° down, 0% of the picture without a source pixel.");
      cleanup();
    }
  });

  it("does not show a matrix for a view that was fitted, whatever the record carries", async () => {
    renderWith({ ...HEAD, applied: { ...HEAD_APPLIED_FIXTURE, explicit_K: false, K: STATED_K } });
    expect(factsOf(await card("Ego (head)"))[2]).toBe("Corrected in this run to 1920 × 1440 px (balance 0, field-of-view scale 1): 98.4° across, 81.7° down, 0% of the picture without a source pixel.");
  });

  it("is what is saved once the same matrix is saved, and no longer once another is", async () => {
    const { backend } = renderWith({ ...HEAD, applied: STATED_APPLIED, restart_needed: true });
    const head = await card("Ego (head)");
    // The saved plan is fitted from the balance; this run applied a stated matrix.
    fireEvent.click(within(head).getByRole("radio", { name: "Stated camera matrix" }));
    paste(input(head, "fx (px)"), "812.5 806.25 960 720");
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(factsOf(head)[3]).toBe("This is what is saved, built from the calibration installed now."));
    type(head, "cx (px)", "961");
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(factsOf(head)[3]).toBe("What is saved for this camera is not what this run applies. What is saved takes effect when the capture stack is next started."));
  });
});

describe("a saved correction the planner refuses", () => {
  const REFUSED = "the oversample must be a whole number from 1 to 8";

  it("says so on the card in the planner's words, with what it means for the next start, and keeps the controls that change it", async () => {
    const { backend } = renderWith({ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, oversample: 12 }, plan_problem: REFUSED });
    const head = await card("Ego (head)");
    const said = within(head).getByText(`The planner refuses the correction saved for this camera: ${REFUSED}. The capture stack will not start with it. Change it and save, or switch it off.`);
    expect(said.className).toBe("settings-note tone-warning");
    // The calibration is sound: this is not one of its reasons, and every control is there to change the choice.
    expect(within(head).queryByRole("list", { name: "Why Ego (head) cannot be corrected" })).toBeNull();
    expect(input(head, "Oversample").value).toBe("12");
    type(head, "Oversample", "2");
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    // The reply's listing no longer refuses what is saved, and the sentence goes with it.
    await waitFor(() => expect(within(head).queryByText(/^The planner refuses the correction saved/)).toBeNull());
  });

  it("does not say the capture stack will not start for a camera the bridge does not carry", async () => {
    renderWith({ ...SOUND_LEFT, plan: { ...HEAD_PLAN_FIXTURE, oversample: 12 }, plan_problem: `${REFUSED}.` });
    const left = await card("Left wrist");
    // A refusal that comes with its full stop is not given a second one.
    expect(within(left).getByText(`The planner refuses the correction saved for this camera: ${REFUSED}. Change it and save, or switch it off.`)).toBeTruthy();
  });

  it("says nothing of the planner for a card it refuses nothing of", async () => {
    renderDialog();
    expect(within(await card("Ego (head)")).queryByText(/^The planner refuses/)).toBeNull();
  });
});

describe("previewing a correction", () => {
  it("sends the card's current values and shows the two pictures with their sizes", async () => {
    const { backend } = renderDialog();
    const head = await card("Ego (head)");
    type(head, "Output width (px)", "1280");
    type(head, "Output height (px)", "960");
    type(head, "Balance", "0.25");
    type(head, "Field-of-view scale", "1.1");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    expect(backend.preview).toHaveBeenCalledTimes(1);
    expect(backend.preview).toHaveBeenCalledWith("tok", { role: "ego", output_size_wh: [1280, 960], balance: 0.25, fov_scale: 1.1, allow_border: false, K: null, oversample: 1 }, expect.any(AbortSignal));
    expect(tilesOf(head).map((tile) => [tile.querySelector("figcaption")?.textContent, tile.querySelector("img")?.getAttribute("src"), tile.querySelector("img")?.alt])).toEqual([
      ["As received, with the area kept outlined · 3840 × 2160 px", "data:image/jpeg;base64,cmVjZWl2ZWQ=", "Ego (head): as received, with the area kept outlined"],
      ["Corrected · 1280 × 960 px", "data:image/jpeg;base64,Y29ycmVjdGVk", "Ego (head): corrected"],
    ]);
    expect(within(head).getByRole("group", { name: "Ego (head) preview" })).toBeTruthy();
  });

  it("shows the planner's figures, its warnings, and that the picture came from the live camera", async () => {
    // A camera that is not corrected in this run: its live picture is the picture as it is received.
    const backend = fakeRectificationBackend(listingOf(UNCORRECTED_HEAD_FIXTURE));
    backend.preview.mockResolvedValueOnce({ ...RECTIFICATION_PREVIEW_FIXTURE, figures: { ...RECTIFICATION_PREVIEW_FIXTURE.figures, outside_share: 0.125 }, source: "live" });
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("checkbox", { name: "Allow borders" }));
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    expect(figuresOf(head)).toEqual({
      "Without a source pixel": "12.5% of the corrected picture",
      "Field of view": "98.4° across, 81.7° down",
      "Source pixels per output pixel": "1.02 at the centre, 2.41 at the worst place",
      "Principal point": "959.5, 719.5 px",
    });
    // The planner's sentences start in lower case, to be read mid-sentence too; here each stands alone.
    expect(within(within(head).getByRole("list", { name: "Ego (head): what the planner warns of" })).getAllByRole("listitem").map((warning) => warning.textContent)).toEqual([
      "One pass of the correction covers up to 2.4 source pixels a pixel: it skips detail there, so fine texture will shimmer; an oversample of 2 avoids it",
    ]);
    expect(within(head).getByText("The picture is from the live camera.")).toBeTruthy();
  });

  it("says when the picture is a frame of a recorded take, and leaves out figures and warnings that did not come", async () => {
    const backend = fakeRectificationBackend();
    backend.preview.mockResolvedValueOnce({ tiles: RECTIFICATION_PREVIEW_FIXTURE.tiles, figures: { outside_share: 0 }, warnings: [], source: "take" });
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    expect(within(head).getByText("The picture is a frame of the newest recorded take that holds this camera's picture uncorrected: the backend has no live picture of it.")).toBeTruthy();
    expect(figuresOf(head)).toEqual({ "Without a source pixel": "0% of the corrected picture" });
    expect(within(head).queryByRole("list", { name: /what the planner warns of$/ })).toBeNull();
    // A picture with no size stated is captioned without one.
    expect(tilesOf(head).map((tile) => tile.querySelector("figcaption")?.textContent)).toEqual(["As received, with the area kept outlined", "Corrected"]);
  });

  it("shows a refusal in the planner's own words beside the controls, and clears the earlier preview", async () => {
    const { backend } = renderDialog();
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    // More than the camera supplies, with borders not allowed: the planner refuses.
    type(head, "Balance", "0.8");
    fireEvent.click(previewButton(head));
    const refusal = await within(head).findByRole("alert");
    expect(refusal.textContent).toBe(BORDER_REFUSAL);
    expect(refusal.closest('[role="group"]')?.getAttribute("aria-label")).toBe("Ego (head): correction");
    // The pictures of the earlier values are gone: they are not what these values give.
    expect(tilesOf(head)).toHaveLength(0);
    expect(figuresOf(head)).toEqual({});
    expect(backend.preview).toHaveBeenCalledTimes(2);
    // The refusal is about the values it was asked for: it goes as soon as the controls hold others, for good.
    type(head, "Balance", "0.2");
    expect(within(head).queryByRole("alert")).toBeNull();
    type(head, "Balance", "0.8");
    expect(within(head).queryByRole("alert")).toBeNull();
    type(head, "Balance", "0.2");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    expect(within(head).queryByRole("alert")).toBeNull();
  });

  it("starts a refusal the planner worded mid-sentence with a capital, and says a failed request for what it is", async () => {
    const backend = fakeRectificationBackend();
    backend.preview.mockRejectedValueOnce(new SettingsHttpError("the picture is 1280x720 but the calibration was solved at 1920x1080", 409));
    backend.preview.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    expect((await within(head).findByRole("alert")).textContent).toBe("The picture is 1280x720 but the calibration was solved at 1920x1080");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(within(head).getByRole("alert").textContent).toBe("The preview could not be rendered: the backend did not answer in time"));
    expect(tilesOf(head)).toHaveLength(0);
    // A refusal that leads with a file's name keeps the name as it is written.
    const elsewhere = "head_camera_intrinsics.json was solved for camera 'cam_a', and 'head_cam' fills the role now; calibrate this camera to replace it";
    backend.preview.mockRejectedValueOnce(new SettingsHttpError(elsewhere, 409));
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(within(head).getByRole("alert").textContent).toBe(elsewhere));
  });

  it("holds Preview, with the reason, while a value could not be planned with, and sends nothing", async () => {
    const { backend } = renderDialog();
    const head = await card("Ego (head)");
    const preview = previewButton(head);
    expect([held(preview), describedBy(preview).textContent]).toEqual([false, ""]);
    const invalid: Array<[string, string, string]> = [
      ["Output width (px)", "1921", "The output width and height must be even, positive whole numbers."],
      ["Output width (px)", "0", "The output width and height must be even, positive whole numbers."],
      ["Output height (px)", "-1440", "The output width and height must be even, positive whole numbers."],
      ["Output height (px)", "720.5", "The output width and height must be even, positive whole numbers."],
      ["Output height (px)", "", "The output width and height must be even, positive whole numbers."],
      ["Field-of-view scale", "0", "The field-of-view scale must be a number above 0."],
      ["Field-of-view scale", "-1", "The field-of-view scale must be a number above 0."],
      ["Field-of-view scale", "", "The field-of-view scale must be a number above 0."],
    ];
    for (const [label, typed, reason] of invalid) {
      const before = input(head, label).value;
      type(head, label, typed);
      expect([held(preview), describedBy(preview).textContent], `${label} = "${typed}"`).toEqual([true, reason]);
      fireEvent.click(preview);
      type(head, label, before);
      expect(held(preview)).toBe(false);
    }
    expect(backend.preview).not.toHaveBeenCalled();
    // Each field names the same reason, so it is read out where the value is typed.
    expect(input(head, "Output width (px)").getAttribute("aria-describedby")).toBe(preview.getAttribute("aria-describedby"));
  });

  it("holds Preview for a camera the backend has no uncorrected picture of, and says what gives it one", async () => {
    // In a run that corrects the camera every take of it is corrected, and so is its live picture.
    const { backend } = renderWith({ ...HEAD, preview_source: null });
    const preview = previewButton(await card("Ego (head)"));
    expect([held(preview), describedBy(preview).textContent]).toEqual([
      true,
      "No picture to preview with: there is no live picture of this camera as it is received, and no recorded take that holds its picture uncorrected. Record a take with the capture stack started without rectification.",
    ]);
    fireEvent.click(preview);
    expect(backend.preview).not.toHaveBeenCalled();
  });

  it("previews a camera that is switched off, so a correction can be tried before it is switched on", async () => {
    const { backend } = renderWith(UNCORRECTED_HEAD_FIXTURE);
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    expect(backend.preview.mock.calls[0][1]).toEqual({ role: "ego", output_size_wh: [1920, 1080], balance: 0, fov_scale: 1, allow_border: false, K: null, oversample: 1 });
  });

  it("never has two previews of a camera on their way, and never shows an answer for values the operator has moved on from", async () => {
    const backend = fakeRectificationBackend();
    const first = pendingPreview();
    const second = pendingPreview();
    backend.preview.mockImplementationOnce(() => first.promise).mockImplementationOnce(() => second.promise);
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    // Asked again with other values while the first is still on its way: nothing more is sent yet.
    type(head, "Balance", "0.3");
    fireEvent.click(previewButton(head));
    type(head, "Balance", "0.45");
    fireEvent.click(previewButton(head));
    expect(backend.preview).toHaveBeenCalledTimes(1);
    // The slow first answer is for values that are no longer wanted: it is dropped, and the newest values are sent.
    await first.answer({ ...RECTIFICATION_PREVIEW_FIXTURE, tiles: { received: "b2xk", corrected: "b2xk" } });
    expect(tilesOf(head)).toHaveLength(0);
    expect(backend.preview).toHaveBeenCalledTimes(2);
    expect(backend.preview.mock.calls.map(([, request]) => request.balance)).toEqual([0, 0.45]);
    expect(previewButton(head).textContent).toBe("Rendering…");
    await second.answer({ ...RECTIFICATION_PREVIEW_FIXTURE, tiles: { received: "bmV3", corrected: "bmV3" } });
    expect(tilesOf(head).map((tile) => tile.querySelector("img")?.getAttribute("src"))).toEqual(["data:image/jpeg;base64,bmV3", "data:image/jpeg;base64,bmV3"]);
    expect(previewButton(head).textContent).toBe("Preview");
    // Those pictures are of the values on the card.
    expect(within(head).queryByText(/^These pictures are of other values/)).toBeNull();
  });

  it("drops a refusal that answers for values the operator has moved on from, too", async () => {
    const backend = fakeRectificationBackend();
    const first = pendingPreview();
    backend.preview.mockImplementationOnce(() => first.promise);
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    type(head, "Balance", "0.1");
    fireEvent.click(previewButton(head));
    await first.refuse(new SettingsHttpError(BORDER_REFUSAL, 409));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    expect(within(head).queryByRole("alert")).toBeNull();
    expect(backend.preview.mock.calls.map(([, request]) => request.balance)).toEqual([0, 0.1]);
  });

  it("previews each camera by itself: one camera's request does not wait for another's", async () => {
    const backend = fakeRectificationBackend(listingOf(HEAD, { ...UNCORRECTED_HEAD_FIXTURE, role: "wrist_left", camera: "left_cam" }));
    const slow = pendingPreview();
    backend.preview.mockImplementationOnce(() => slow.promise);
    renderDialog({}, backend);
    fireEvent.click(previewButton(await card("Ego (head)")));
    const left = await card("Left wrist");
    fireEvent.click(previewButton(left));
    await waitFor(() => expect(tilesOf(left)).toHaveLength(2));
    expect(backend.preview.mock.calls.map(([, request]) => request.role)).toEqual(["ego", "wrist_left"]);
  });

  it("keeps Preview able to hold focus while the pictures render", async () => {
    const backend = fakeRectificationBackend();
    const pending = pendingPreview();
    backend.preview.mockImplementationOnce(() => pending.promise);
    renderDialog({}, backend);
    const preview = previewButton(await card("Ego (head)"));
    preview.focus();
    fireEvent.click(preview);
    expect([preview.textContent, preview.disabled, preview.getAttribute("aria-busy"), held(preview)]).toEqual(["Rendering…", false, "true", false]);
    await pending.answer(RECTIFICATION_PREVIEW_FIXTURE);
    expect([preview.textContent, preview.getAttribute("aria-busy")]).toEqual(["Preview", "false"]);
    expect(document.activeElement).toBe(preview);
  });

  it("marks the pictures as of other values once the controls change, until they hold those values again", async () => {
    renderDialog();
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    const stale = () => within(head).queryByText("These pictures are of other values than the controls hold now. Preview again to see what the controls give.");
    expect(stale()).toBeNull();
    type(head, "Balance", "0.3");
    expect(stale()).not.toBeNull();
    expect(head.querySelector(".calib-rect-preview--stale")).not.toBeNull();
    // Values that cannot be planned with are other values as well.
    type(head, "Balance", "0");
    type(head, "Output width (px)", "");
    expect(stale()).not.toBeNull();
    type(head, "Output width (px)", "1920");
    expect(stale()).toBeNull();
    // Switching the correction on or off changes nothing about what the pictures show.
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    expect(stale()).toBeNull();
  });

  it("abandons a preview it is closed over", async () => {
    const backend = fakeRectificationBackend();
    const signals: AbortSignal[] = [];
    backend.preview.mockImplementation((_token, _request, signal) => {
      signals.push(signal);
      return new Promise<RectificationPreview>(() => {});
    });
    const { unmount } = renderDialog({}, backend);
    fireEvent.click(previewButton(await card("Ego (head)")));
    expect(signals[0].aborted).toBe(false);
    unmount();
    expect(signals[0].aborted).toBe(true);
  });
});

describe("saving the plans", () => {
  const savedNote = () => describedBy(saveButton());

  it("holds Save while the controls show what is saved, and says so", async () => {
    const { backend } = renderDialog();
    await card("Ego (head)");
    expect([held(saveButton()), saveButton().disabled, savedNote().textContent]).toEqual([true, false, "Nothing to save: the controls show what is saved."]);
    fireEvent.click(saveButton());
    expect(backend.save).not.toHaveBeenCalled();
    expect(screen.queryByText("Not saved")).toBeNull();
  });

  it("sends every role's plan in one request, null for a role with nothing to save, and shows the listing the reply carries", async () => {
    const { backend } = renderDialog();
    const head = await card("Ego (head)");
    type(head, "Output width (px)", "1280");
    type(head, "Output height (px)", "960");
    type(head, "Balance", "0.25");
    type(head, "Field-of-view scale", "1.1");
    // The card and the Save bar both say what is waiting.
    expect(within(head).getByText("Not saved")).toBeTruthy();
    expect([held(saveButton()), savedNote().textContent]).toEqual([false, "Not saved yet: Ego (head)."]);
    fireEvent.click(saveButton());
    await waitFor(() => expect(savedNote().textContent).toBe("✓ Saved. What is saved for Ego (head) takes effect when the capture stack is next started."));
    expect(backend.save).toHaveBeenCalledTimes(1);
    // A role whose calibration cannot be corrected with, or that has none, has no controls and nothing to keep.
    expect(backend.save).toHaveBeenCalledWith("tok", {
      cameras: { ego: { enabled: true, output_size_wh: [1280, 960], balance: 0.25, fov_scale: 1.1, allow_border: false, K: null, oversample: 1 }, wrist_left: null, wrist_right: null },
    });
    // The reply's listing is what the cards now show: the saved plan differs from what this run applies.
    expect(factsOf(head)[3]).toBe("What is saved for this camera is not what this run applies. What is saved takes effect when the capture stack is next started.");
    expect(screen.getByText(banner("Ego (head)"))).toBeTruthy();
    expect(within(head).queryByText("Not saved")).toBeNull();
    expect(held(saveButton())).toBe(true);
    expect([input(head, "Output width (px)").value, input(head, "Balance").value]).toEqual(["1280", "0.25"]);
  });

  it("saves a role that is switched off with its geometry, which keeps it for the day the role is switched on", async () => {
    const { backend } = renderDialog();
    const head = await card("Ego (head)");
    type(head, "Balance", "0.3");
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    expect(backend.save.mock.calls[0][1]).toEqual({ cameras: { ego: { ...HEAD_PLAN_FIXTURE, enabled: false, balance: 0.3 }, wrist_left: null, wrist_right: null } });
    // The next start stops correcting the camera.
    await waitFor(() => expect(savedNote().textContent).toBe("✓ Saved. What is saved for Ego (head) takes effect when the capture stack is next started."));
    // The controls show what is saved, switch and values both, so there is nothing more to save.
    expect([input(head, "Balance").value, held(saveButton())]).toEqual(["0.3", true]);
    expect(within(head).queryByText("Not saved")).toBeNull();
    // Switched on again, the camera is saved with the values kept for it.
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(2));
    expect(backend.save.mock.calls[1][1].cameras.ego).toEqual({ ...HEAD_PLAN_FIXTURE, balance: 0.3 });
  });

  it("opens on a switched-off choice the plan file keeps, and saving another camera sends it on unchanged", async () => {
    const kept = { enabled: false, output_size_wh: [960, 720] as [number, number], balance: 0.3, fov_scale: 1, allow_border: false, K: null };
    const { backend } = renderWith({ ...UNCORRECTED_HEAD_FIXTURE, plan: kept }, SOUND_LEFT);
    const head = await card("Ego (head)");
    expect([input(head, "Output width (px)").value, input(head, "Balance").value]).toEqual(["960", "0.3"]);
    expect(held(saveButton())).toBe(true);
    const left = await card("Left wrist");
    fireEvent.click(within(left).getByRole("checkbox", { name: "Correct this camera's picture" }));
    type(left, "Output width (px)", "640");
    type(left, "Output height (px)", "480");
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    // A choice written before the oversample existed is sent on with the oversample it was made with, which is 1.
    expect(backend.save.mock.calls[0][1].cameras).toEqual({ ego: { ...kept, oversample: 1 }, wrist_left: { ...HEAD_PLAN_FIXTURE, output_size_wh: [640, 480] } });
    // A value changed on the switched-off camera is a change to what is kept for it.
    type(head, "Balance", "0.5");
    expect([held(saveButton()), savedNote().textContent]).toEqual([false, "Not saved yet: Ego (head)."]);
  });

  it("keeps what is saved for a switched-off camera when one of its fields does not read", async () => {
    const kept = { enabled: false, output_size_wh: [960, 720] as [number, number], balance: 0.3, fov_scale: 1, allow_border: false, K: null, oversample: 2 };
    const { backend } = renderWith({ ...UNCORRECTED_HEAD_FIXTURE, plan: kept }, { ...SOUND_LEFT, plan: { ...HEAD_PLAN_FIXTURE, output_size_wh: [640, 480] } });
    // An odd width is no size, and an emptied scale no scale: neither card describes a geometry now.
    type(await card("Ego (head)"), "Output width (px)", "961");
    const left = await card("Left wrist");
    fireEvent.click(within(left).getByRole("checkbox", { name: "Correct this camera's picture" }));
    type(left, "Field-of-view scale", "");
    expect(held(saveButton())).toBe(false);
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    // Null would remove the role's entry. The head keeps its entry as saved, and the wrist, switched off in the
    // same edit, keeps its saved values and is saved as switched off.
    expect(backend.save.mock.calls[0][1].cameras).toEqual({ ego: kept, wrist_left: { ...HEAD_PLAN_FIXTURE, output_size_wh: [640, 480], enabled: false } });
  });

  it("sends nothing for a switched-off role whose controls hold no size, and its controls' values once they hold one", async () => {
    // The bridge does not carry the left wrist camera, so its card opens with no size to start from.
    const { backend } = renderWith(HEAD, SOUND_LEFT);
    const head = await card("Ego (head)");
    type(head, "Balance", "0.3");
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    expect(backend.save.mock.calls[0][1].cameras.wrist_left).toBeNull();
    const left = await card("Left wrist");
    type(left, "Output width (px)", "640");
    type(left, "Output height (px)", "480");
    expect(savedNote().textContent).toBe("Not saved yet: Left wrist.");
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(2));
    expect(backend.save.mock.calls[1][1].cameras.wrist_left).toEqual({ ...HEAD_PLAN_FIXTURE, enabled: false, output_size_wh: [640, 480] });
  });

  it("says a save that is what this run already applies needs no restart", async () => {
    // The plan was switched off since the capture stack started; switching it back on restores what is applied.
    const { backend } = renderWith({ ...HEAD, plan: null, restart_needed: true, applied: { ...HEAD_APPLIED_FIXTURE, plan_matches: false } });
    const head = await card("Ego (head)");
    expect(screen.getByText(banner("Ego (head)"))).toBeTruthy();
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    fireEvent.click(saveButton());
    await waitFor(() => expect(savedNote().textContent).toBe("✓ Saved. It is what this run applies."));
    expect(backend.save.mock.calls[0][1].cameras.ego).toEqual(HEAD_PLAN_FIXTURE);
    expect(anyBanner()).toBeNull();
    expect(factsOf(head)[3]).toBe("This is what is saved, built from the calibration installed now.");
  });

  it("says a correction saved for a camera the bridge does not carry is not applied, in place of that it takes effect", async () => {
    const { backend } = renderWith(HEAD, SOUND_LEFT);
    const left = await card("Left wrist");
    fireEvent.click(within(left).getByRole("checkbox", { name: "Correct this camera's picture" }));
    type(left, "Output width (px)", "640");
    type(left, "Output height (px)", "480");
    fireEvent.click(saveButton());
    await waitFor(() => expect(savedNote().textContent).toBe("✓ Saved. The camera bridge does not carry Left wrist in this run, so what is saved for it is not applied."));
    expect(backend.listing.restart_needed).toBe(false);
    expect(anyBanner()).toBeNull();
    expect(factsOf(left).slice(1)).toEqual([NOT_CORRECTED, NOT_BRIDGED]);
    expect(dialog().textContent).not.toContain(TAKES_EFFECT);
    // Saved beside a change that does wait, only the camera whose change waits is named.
    type(await card("Ego (head)"), "Balance", "0.3");
    fireEvent.click(saveButton());
    await waitFor(() => expect(savedNote().textContent).toBe("✓ Saved. What is saved for Ego (head) takes effect when the capture stack is next started."));
    expect(screen.getByText(banner("Ego (head)"))).toBeTruthy();
  });

  it("says only that a change was saved when the launcher's report was not read: what this run applies is not known", async () => {
    renderDialog({}, fakeRectificationBackend({ ...listingOf({ ...UNCORRECTED_HEAD_FIXTURE, stream: null }), streams_reported: false }));
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    type(head, "Output width (px)", "1920");
    type(head, "Output height (px)", "1080");
    fireEvent.click(saveButton());
    await waitFor(() => expect(savedNote().textContent).toBe("✓ Saved."));
    expect(anyBanner()).toBeNull();
  });

  it("shows the planner's warnings for what was saved as soon as the save answers", async () => {
    renderWith(UNCORRECTED_HEAD_FIXTURE);
    const head = await card("Ego (head)");
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    fireEvent.click(within(head).getByRole("checkbox", { name: "Allow borders" }));
    fireEvent.click(saveButton());
    await waitFor(() => expect(savedNote().textContent).toMatch(/^✓ Saved\./));
    // No preview was asked for: the warning came with the listing the save answered with.
    expect(tilesOf(head)).toHaveLength(0);
    expect(within(within(head).getByRole("list", { name: "Ego (head): what the planner warns of in what is saved" })).getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "Part of the corrected picture has no source pixel and stays empty",
    ]);
    expect(BORDER_WARNING.charAt(0)).toBe("p");
  });

  it("offers Save with nothing changed while the plan file cannot be understood, so one press replaces it", async () => {
    const note = "The saved rectification choices are not used: plan.json is not valid JSON. Saving from this tool replaces the file with what its controls show.";
    const damaged = (...cameras: RectificationCamera[]) => fakeRectificationBackend({ ...listingOf(...cameras), plan_file_usable: false, notes: [note] });
    const { backend } = renderDialog({}, damaged(UNCORRECTED_HEAD_FIXTURE, LEFT, RIGHT));
    await card("Ego (head)");
    expect(screen.getByText(note)).toBeTruthy();
    expect([held(saveButton()), savedNote().textContent]).toEqual([false, "The saved plan file cannot be used: Save replaces it with what the controls show."]);
    expect(screen.queryByText("Not saved")).toBeNull();
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    expect(backend.save.mock.calls[0][1].cameras).toEqual({ ego: { ...HEAD_PLAN_FIXTURE, enabled: false, output_size_wh: [1920, 1080] }, wrist_left: null, wrist_right: null });
    await waitFor(() => expect(savedNote().textContent).toBe("✓ Saved. It is what this run applies."));
    // The file is sound again: the note is gone, and Save is held until something changes.
    expect(screen.queryByText(note)).toBeNull();
    expect(held(saveButton())).toBe(true);
    cleanup();
    // On a station where no camera has a calibration there is no control at all, and Save is offered all the same.
    const bare = renderDialog({}, damaged(LEFT, RIGHT));
    await card("Left wrist");
    expect(screen.queryByRole("checkbox")).toBeNull();
    expect(held(saveButton())).toBe(false);
    fireEvent.click(saveButton());
    await waitFor(() => expect(bare.backend.save).toHaveBeenCalledTimes(1));
    expect(bare.backend.save.mock.calls[0][1].cameras).toEqual({ wrist_left: null, wrist_right: null });
    await waitFor(() => expect(screen.queryByText(note)).toBeNull());
  });

  it("holds Save, naming the camera and the reason, while a value is invalid", async () => {
    const { backend } = renderDialog();
    const head = await card("Ego (head)");
    const cases: Array<[string, string, string]> = [
      ["Output width (px)", "1281", "Ego (head): the output width and height must be even, positive whole numbers."],
      ["Output height (px)", "0", "Ego (head): the output width and height must be even, positive whole numbers."],
      ["Output height (px)", "", "Ego (head): the output width and height must be even, positive whole numbers."],
      ["Field-of-view scale", "0", "Ego (head): the field-of-view scale must be a number above 0."],
    ];
    for (const [label, typed, reason] of cases) {
      const before = input(head, label).value;
      type(head, label, typed);
      expect([held(saveButton()), savedNote().textContent], `${label} = "${typed}"`).toEqual([true, reason]);
      fireEvent.click(saveButton());
      type(head, label, before);
    }
    expect(backend.save).not.toHaveBeenCalled();
    // A camera that is switched off is saved as not corrected, whatever its other controls hold.
    type(head, "Output width (px)", "1281");
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    expect([held(saveButton()), savedNote().textContent]).toEqual([false, "Not saved yet: Ego (head)."]);
  });

  it("names the camera a refusal is about, in the planner's words, and saves nothing", async () => {
    const { backend } = renderWith(HEAD, { ...UNCORRECTED_HEAD_FIXTURE, role: "wrist_left", camera: "left_cam" });
    const left = await card("Left wrist");
    fireEvent.click(within(left).getByRole("checkbox", { name: "Correct this camera's picture" }));
    type(left, "Balance", "0.8");
    fireEvent.click(saveButton());
    const refusal = await screen.findByRole("alert");
    expect(refusal.textContent).toBe(`Not saved — Left wrist: ${BORDER_REFUSAL}`);
    expect(refusal).toBe(savedNote());
    expect(backend.listing.cameras[1].plan).toBeNull();
    expect(within(left).getByText("Not saved")).toBeTruthy();
    // Changing a value lets go of the refusal: it was about other values.
    type(left, "Balance", "0.2");
    expect(screen.queryByRole("alert")).toBeNull();
    fireEvent.click(saveButton());
    await waitFor(() => expect(savedNote().textContent).toMatch(/^✓ Saved\./));
  });

  it("takes a refusal that names no camera for the only camera that was planned, and names none for any other failure", async () => {
    const backend = fakeRectificationBackend();
    backend.save.mockRejectedValueOnce(new SettingsHttpError(BORDER_REFUSAL, 409));
    backend.save.mockRejectedValueOnce(new RectificationRefusal("control token rejected", 403, null));
    backend.save.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    type(head, "Balance", "0.3");
    fireEvent.click(saveButton());
    expect((await screen.findByRole("alert")).textContent).toBe(`Not saved — Ego (head): ${BORDER_REFUSAL}`);
    fireEvent.click(saveButton());
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("Not saved: control token rejected"));
    fireEvent.click(saveButton());
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("Not saved: the backend did not answer in time"));
  });

  it("does not guess which camera a refusal is about when more than one was planned", async () => {
    const backend = fakeRectificationBackend(listingOf(HEAD, { ...UNCORRECTED_HEAD_FIXTURE, role: "wrist_left", camera: "left_cam", plan: HEAD_PLAN_FIXTURE }));
    backend.save.mockRejectedValueOnce(new SettingsHttpError(BORDER_REFUSAL, 409));
    renderDialog({}, backend);
    type(await card("Ego (head)"), "Balance", "0.3");
    fireEvent.click(saveButton());
    expect((await screen.findByRole("alert")).textContent).toBe(`Not saved: ${BORDER_REFUSAL}`);
  });

  it("keeps Save able to hold focus while it saves, and sends once", async () => {
    const backend = fakeRectificationBackend();
    let finish: (listing: RectificationListing) => void = () => undefined;
    backend.save.mockImplementationOnce(() => new Promise<RectificationListing>((resolve) => (finish = resolve)));
    renderDialog({}, backend);
    type(await card("Ego (head)"), "Balance", "0.3");
    const save = saveButton();
    save.focus();
    fireEvent.click(save);
    expect([save.textContent, save.disabled, save.getAttribute("aria-busy"), held(save), savedNote().textContent]).toEqual(["Saving…", false, "true", true, ""]);
    fireEvent.click(save);
    expect(backend.save).toHaveBeenCalledTimes(1);
    await act(async () => finish({ ...RECTIFICATION_FIXTURE, cameras: [{ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, balance: 0.3 } }, LEFT, RIGHT], restart_needed: true }));
    expect([save.textContent, save.getAttribute("aria-busy")]).toEqual(["Save", "false"]);
    expect(document.activeElement).toBe(save);
  });

  it("keeps a value changed while the save was on its way, as a change still to be saved", async () => {
    const backend = fakeRectificationBackend();
    let finish: (listing: RectificationListing) => void = () => undefined;
    backend.save.mockImplementationOnce(() => new Promise<RectificationListing>((resolve) => (finish = resolve)));
    renderDialog({}, backend);
    const head = await card("Ego (head)");
    type(head, "Balance", "0.3");
    fireEvent.click(saveButton());
    type(head, "Balance", "0.4");
    await act(async () => finish({ ...RECTIFICATION_FIXTURE, cameras: [{ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, balance: 0.3 } }, LEFT, RIGHT], restart_needed: true }));
    expect(input(head, "Balance").value).toBe("0.4");
    expect([held(saveButton()), savedNote().textContent]).toEqual([false, "Not saved yet: Ego (head)."]);
    expect(within(head).getByText("Not saved")).toBeTruthy();
  });

  it("lets a correction saved for a camera whose calibration can no longer be used be switched off, and holds Save until it is", async () => {
    // The launcher bridges this camera, so the capture stack will not start while the correction stays on.
    const { backend } = renderWith({ ...LEFT, plan: HEAD_PLAN_FIXTURE, stream: UNCORRECTED_HEAD_FIXTURE.stream }, HEAD);
    const left = await card("Left wrist");
    expect(within(left).getByText(WILL_NOT_START)).toBeTruthy();
    // Nothing of it can be planned, so only the switch is offered.
    expect(within(left).queryByLabelText("Output width (px)")).toBeNull();
    expect(within(left).queryByRole("button")).toBeNull();
    // Another camera's change cannot be saved either while this one would be refused.
    type(await card("Ego (head)"), "Balance", "0.3");
    expect([held(saveButton()), savedNote().textContent]).toEqual([true, "Left wrist: its calibration cannot be used, so its correction has to be switched off."]);
    fireEvent.click(saveButton());
    expect(backend.save).not.toHaveBeenCalled();
    fireEvent.click(within(left).getByRole("checkbox", { name: "Correct this camera's picture" }));
    expect(held(saveButton())).toBe(false);
    fireEvent.click(saveButton());
    await waitFor(() => expect(backend.save).toHaveBeenCalledTimes(1));
    // Switched off, its choice is kept for the day its calibration can be used again.
    expect(backend.save.mock.calls[0][1].cameras).toEqual({ wrist_left: { ...HEAD_PLAN_FIXTURE, enabled: false }, ego: { ...HEAD_PLAN_FIXTURE, balance: 0.3 } });
    // With no correction switched on for it any more, there is nothing left to switch.
    await waitFor(() => expect(within(left).queryByRole("checkbox")).toBeNull());
    expect(screen.queryByText(UNUSABLE_REFUSAL)).toBeNull();
  });

  it("does not say the capture stack will not start over a camera the bridge does not carry: the launcher plans only what it bridges", async () => {
    renderWith({ ...LEFT, plan: HEAD_PLAN_FIXTURE }, HEAD);
    const left = await card("Left wrist");
    expect(within(left).getByText("A correction is switched on for this camera, but its calibration cannot be used. Switch it off, or calibrate the lens again.")).toBeTruthy();
    expect(dialog().textContent).not.toContain("will not start");
    // The save is refused for such a choice all the same, so Save is held until it is switched off.
    type(await card("Ego (head)"), "Balance", "0.3");
    expect([held(saveButton()), savedNote().textContent]).toEqual([true, "Left wrist: its calibration cannot be used, so its correction has to be switched off."]);
  });
});

describe("closing the rectification tool", () => {
  /** Every way the operator can ask the dialog to close. */
  const CLOSE_REQUESTS: Array<() => void> = [() => fireEvent.click(screen.getByRole("button", { name: "Close" })), () => fireEvent.keyDown(window, { key: "Escape" }), () => fireEvent.click(backdrop())];

  it("closes on Escape, the backdrop and Close while nothing is unsaved", async () => {
    const { props } = renderDialog();
    await card("Ego (head)");
    for (const request of CLOSE_REQUESTS) request();
    expect(props.onClose).toHaveBeenCalledTimes(3);
    expect(question()).toBeNull();
  });

  it("closes without asking over a preview, which changed nothing", async () => {
    const { props } = renderDialog();
    const head = await card("Ego (head)");
    fireEvent.click(previewButton(head));
    await waitFor(() => expect(tilesOf(head)).toHaveLength(2));
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("asks before closing over unsaved changes, however the close is asked for", async () => {
    for (const request of CLOSE_REQUESTS) {
      const { props } = renderDialog();
      type(await card("Ego (head)"), "Balance", "0.3");
      request();
      expect(props.onClose).not.toHaveBeenCalled();
      expect(question()?.textContent).toBe("Discard unsaved changes?DiscardKeep editing");
      expect(screen.queryByRole("button", { name: "Close" })).toBeNull();
      cleanup();
    }
  });

  it("closes once the operator says to discard, and never on Escape over the question", async () => {
    const { props } = renderDialog();
    const head = await card("Ego (head)");
    type(head, "Balance", "0.3");
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).toBeNull();
    expect(props.onClose).not.toHaveBeenCalled();
    // The value is still there to be saved.
    expect(input(head, "Balance").value).toBe("0.3");
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    expect(question()).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    fireEvent.click(screen.getByRole("button", { name: "Discard" }));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("puts focus on Keep editing, then back where the operator was", async () => {
    renderDialog();
    const balance = input(await card("Ego (head)"), "Balance");
    type(await card("Ego (head)"), "Balance", "0.3");
    balance.focus();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Keep editing" }));
    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    expect(document.activeElement).toBe(balance);
  });

  it("no longer asks once the changes are saved, and drops the question when a save lands under it", async () => {
    const backend = fakeRectificationBackend();
    let finish: (listing: RectificationListing) => void = () => undefined;
    backend.save.mockImplementationOnce(() => new Promise<RectificationListing>((resolve) => (finish = resolve)));
    const { props } = renderDialog({}, backend);
    type(await card("Ego (head)"), "Balance", "0.3");
    fireEvent.click(saveButton());
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(question()).not.toBeNull();
    await act(async () => finish({ ...RECTIFICATION_FIXTURE, cameras: [{ ...HEAD, plan: { ...HEAD_PLAN_FIXTURE, balance: 0.3 } }, LEFT, RIGHT], restart_needed: true }));
    expect(question()).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("asks over values changed on a camera that stays switched off: they are saved with it, for the day it is switched on", async () => {
    const { props } = renderWith(UNCORRECTED_HEAD_FIXTURE);
    const head = await card("Ego (head)");
    type(head, "Balance", "0.3");
    expect(within(head).getByText("Not saved")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(props.onClose).not.toHaveBeenCalled();
    expect(question()).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    // Put back as it opened, the card holds nothing to save, and switching it on and off again changes nothing.
    type(head, "Balance", "0");
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    fireEvent.click(within(head).getByRole("checkbox", { name: "Correct this camera's picture" }));
    expect(within(head).queryByText("Not saved")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("takes focus when it opens, keeps it inside, and gives it back to the invoking control when it leaves", async () => {
    const trigger = document.createElement("button");
    document.body.appendChild(trigger);
    trigger.focus();
    const { unmount } = renderDialog();
    expect(document.activeElement).toBe(dialog());
    await card("Ego (head)");
    trigger.focus();
    expect(document.activeElement).toBe(dialog());
    unmount();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });
});

describe("the fake rectification backend", () => {
  it("answers like the planner: a role that cannot be corrected, and borders that are not allowed, are refused by name", async () => {
    const backend = fakeRectificationBackend();
    const signal = new AbortController().signal;
    await expect(backend.preview("tok", { role: "wrist_left", ...HEAD_PLAN_FIXTURE }, signal)).rejects.toMatchObject({ message: UNUSABLE_REFUSAL, status: 409 });
    await expect(backend.save("tok", { cameras: { ego: { ...HEAD_PLAN_FIXTURE, balance: 0.9 }, wrist_left: null } })).rejects.toMatchObject({ message: BORDER_REFUSAL, role: "ego" });
    // Nothing was written by the refused save.
    expect(backend.listing).toBe(RECTIFICATION_FIXTURE);
    expect(await backend.files("tok", signal)).toBe(OVERVIEW_FIXTURE.files);
  });
});
