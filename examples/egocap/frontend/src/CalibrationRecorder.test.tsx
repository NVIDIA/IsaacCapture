// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The calibration recorder: starting a take, following it, what the guide shows for each tool, and ending it. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { CalibrationCheck, CalibrationRecorder, CHECK_JOINS_ROOM, CHECK_POLL_MS, HINTS_SHOWN, RECORDER_POLL_MS, RECORDER_RETRY_MS, type CalibrationCheckProps, type CalibrationRecorderProps } from "./CalibrationRecorder";
import {
  BOARD_FIXTURE,
  CAMERA_GUIDE_FIXTURE,
  CAMERA_RECORDING_FIXTURE,
  CHECK_FIXTURE,
  CHECK_IN_ROOM_FIXTURE,
  CHECK_RECORD_FIXTURE,
  GLOVE_RECORDING_FIXTURE,
  SAVED_TAKE,
  fakeCheckBackend,
  fakeRecorderBackend,
} from "./calibrationTestDoubles";
import type { CalibrationRecording, CalibrationRecordingRequest, LiveCheckRecord, LiveCheckStatus } from "./calibrationTypes";
import type { PendingTakeControls } from "./PendingTakesCard";
import { earlierTake, pendingTake, rejectedDataTake, takeResult } from "./recordingTestDoubles";
import type { PendingTake, RecordingCommandResult } from "./recordingTypes";
import { SECOND_PRESS_MS } from "./secondPress";
import { SettingsHttpError } from "./settingsApi";
import { PendingTakesContext } from "./WaitingTake";

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

/** Let pending requests settle, then advance the fake clock. */
async function settle(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

const CAMERA_REQUEST: CalibrationRecordingRequest = { tool: "camera", role: "ego", mode: "both", board: BOARD_FIXTURE, operator: "alex" };
const GLOVE_REQUEST: CalibrationRecordingRequest = { tool: "glove", operator: "alex" };

/** The recorder over a fake backend, once its first look for a take in progress has answered. */
async function renderRecorder(overrides: Partial<CalibrationRecorderProps> = {}, backend = fakeRecorderBackend()) {
  const props = { request: CAMERA_REQUEST, controlToken: "tok", instructions: ["Keep the board still.", "Move slowly."], onSaved: vi.fn(), onRecordingChange: vi.fn(), onStartingChange: vi.fn(), backend, ...overrides };
  const utils = render(<CalibrationRecorder {...props} />);
  await settle();
  return { ...utils, props, backend };
}

/** The recorder with a take started from its own button. */
async function renderRecording(overrides: Partial<CalibrationRecorderProps> = {}, backend = fakeRecorderBackend()) {
  const rendered = await renderRecorder(overrides, backend);
  fireEvent.click(button("Start recording"));
  await settle();
  return rendered;
}

/** A backend whose polls answer only when the test lets them. */
function withHeldPolls(backend = fakeRecorderBackend()) {
  const polls: Array<{ answer: (recording: CalibrationRecording) => void; fail: (error: Error) => void; signal: AbortSignal }> = [];
  backend.poll = vi.fn((_token: string, signal: AbortSignal) => new Promise<CalibrationRecording>((answer, fail) => polls.push({ answer, fail, signal })));
  return { backend, polls };
}

const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const buttons = () => screen.getAllByRole("button").map((each) => each.textContent);
/** Each measure of a group, as its name, its figure and how full its bar is; null for a measure without a bar. */
const measures = (group: string) =>
  within(screen.getByRole("region", { name: group }))
    .getAllByRole("listitem")
    .map((row) => [row.querySelector(".calib-measure-name")?.textContent, row.querySelector(".calib-measure-figure")?.textContent, (row.querySelector("progress") as HTMLProgressElement | null)?.value ?? null]);
/** The hints listed under a heading, in order. */
const hintsUnder = (name: string) =>
  within(screen.getByRole("list", { name }))
    .getAllByRole("listitem")
    .map((hint) => hint.textContent);
/** The measures shown as met, by name, in order: of one group, or of them all. */
const met = (group?: string) => Array.from((group === undefined ? document : screen.getByRole("region", { name: group })).querySelectorAll(".calib-measure--met")).map((row) => row.querySelector(".calib-measure-name")?.textContent ?? "");
/** The parts under a measure that is made of several, each with whether it is reached. */
const parts = () => Array.from(document.querySelectorAll(".calib-measure-part")).map((part) => [part.textContent, part.classList.contains("calib-measure-part--met")]);
/** What the head's figures are said to be taken over; null while nothing is said. */
const basis = () => screen.getByRole("region", { name: "Head" }).querySelector(".calib-measures-basis")?.textContent ?? null;
/** What is said of the head tracking under the measures, in order. */
const notes = () => Array.from(document.querySelectorAll(".calib-health")).map((note) => note.textContent);
/** Each device the take needs, as its words and whether it is there. */
const devices = () => within(screen.getByRole("list", { name: "Devices" })).getAllByRole("listitem").map((chip) => [chip.textContent, !chip.classList.contains("calib-device--lost")]);

describe("before a take", () => {
  it("looks once for a take in progress, then offers to start one under the instructions", async () => {
    const { backend, props } = await renderRecorder();
    expect(backend.poll).toHaveBeenCalledTimes(1);
    expect(backend.poll).toHaveBeenCalledWith("tok", expect.any(AbortSignal));
    expect(within(screen.getByRole("list", { name: "How to record" })).getAllByRole("listitem").map((line) => line.textContent)).toEqual(["Keep the board still.", "Move slowly."]);
    expect(buttons()).toEqual(["Start recording"]);
    // With nothing being recorded there is nothing to follow.
    await settle(10 * RECORDER_POLL_MS);
    expect(backend.poll).toHaveBeenCalledTimes(1);
    expect(props.onRecordingChange).not.toHaveBeenCalled();
    expect(props.onSaved).not.toHaveBeenCalled();
  });

  it("does not take up an earlier take that was already kept or discarded", async () => {
    for (const ended of [{ phase: "saved", take: SAVED_TAKE }, { phase: "failed", problem: "cancelled" }] as const) {
      const { props } = await renderRecorder({}, fakeRecorderBackend({ ...CAMERA_RECORDING_FIXTURE, ...ended }));
      expect(buttons()).toEqual(["Start recording"]);
      expect(screen.queryByRole("alert")).toBeNull();
      expect(props.onSaved).not.toHaveBeenCalled();
      expect(props.onRecordingChange).not.toHaveBeenCalled();
      cleanup();
    }
  });

  it("shows the backend's reason when a take cannot start, and leaves Start available", async () => {
    const backend = fakeRecorderBackend();
    backend.start.mockRejectedValue(new SettingsHttpError("station setup holds a take: Left wrist: cam_left: no recent frame", 409));
    const { props } = await renderRecorder({}, backend);
    fireEvent.click(button("Start recording"));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe("Not started: station setup holds a take: Left wrist: cam_left: no recent frame");
    expect(buttons()).toEqual(["Start recording"]);
    expect(props.onRecordingChange).not.toHaveBeenCalled();
    // The next attempt clears the reason while it is on its way.
    backend.start.mockImplementation(() => new Promise(() => {}));
    fireEvent.click(button("Start recording"));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("keeps Start able to hold focus while a start is on its way, and sends it once", async () => {
    const backend = fakeRecorderBackend();
    backend.start.mockImplementation(() => new Promise(() => {}));
    await renderRecorder({}, backend);
    const start = button("Start recording");
    start.focus();
    fireEvent.click(start);
    expect(start.textContent).toBe("Starting…");
    expect([start.disabled, start.getAttribute("aria-busy"), start.getAttribute("aria-disabled")]).toEqual([false, "true", "true"]);
    expect(document.activeElement).toBe(start);
    fireEvent.click(start);
    expect(backend.start).toHaveBeenCalledTimes(1);
  });

  it("says a start is on its way from the press until the take records, and not that a take is being recorded before one is", async () => {
    const backend = fakeRecorderBackend();
    let answer: (recording: CalibrationRecording) => void = () => undefined;
    backend.start.mockImplementation(() => new Promise<CalibrationRecording>((resolve) => (answer = resolve)));
    const { props } = await renderRecorder({}, backend);
    expect(props.onStartingChange).not.toHaveBeenCalled();
    fireEvent.click(button("Start recording"));
    // Until the backend answers there is no take to end, but the start can no longer be called back.
    expect(vi.mocked(props.onStartingChange).mock.calls).toEqual([[true]]);
    expect(props.onRecordingChange).not.toHaveBeenCalled();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, elapsed_s: 0 };
    await act(async () => answer(backend.recording as CalibrationRecording));
    // The take is reported before the start is called over, so a dialog is never told of neither.
    expect(vi.mocked(props.onRecordingChange).mock.invocationCallOrder[0]).toBeLessThan(vi.mocked(props.onStartingChange).mock.invocationCallOrder[1]);
    expect(vi.mocked(props.onStartingChange).mock.calls).toEqual([[true], [false]]);
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true]]);
  });

  it("says the start is over when it was refused", async () => {
    const backend = fakeRecorderBackend();
    backend.start.mockRejectedValue(new SettingsHttpError("station setup holds a take: Left wrist: cam_left: no recent frame", 409));
    const { props } = await renderRecorder({}, backend);
    fireEvent.click(button("Start recording"));
    await settle();
    expect(vi.mocked(props.onStartingChange).mock.calls).toEqual([[true], [false]]);
    expect(props.onRecordingChange).not.toHaveBeenCalled();
  });

  it("takes back what it said of a start on its way when it leaves the page", async () => {
    const backend = fakeRecorderBackend();
    backend.start.mockImplementation(() => new Promise(() => {}));
    const { props, unmount } = await renderRecorder({}, backend);
    fireEvent.click(button("Start recording"));
    unmount();
    expect(vi.mocked(props.onStartingChange).mock.calls).toEqual([[true], [false]]);
  });

  it("works for a dialog that does not listen for a start on its way", async () => {
    const { props } = await renderRecording({ onStartingChange: undefined });
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true]]);
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
  });

  it("shows a calibration take that is already being recorded when that is why a start was refused", async () => {
    const { backend, props } = await renderRecorder();
    // Started from another browser since this recorder last looked.
    backend.recording = CAMERA_RECORDING_FIXTURE;
    fireEvent.click(button("Start recording"));
    await settle();
    expect(backend.start).toHaveBeenCalledTimes(1);
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    expect(props.onRecordingChange).toHaveBeenCalledWith(true);
  });
});

describe("a take found in progress", () => {
  it("is picked up when the recorder opens, with its guide and the buttons that end it", async () => {
    const { props, backend } = await renderRecorder({}, fakeRecorderBackend(CAMERA_RECORDING_FIXTURE));
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    expect(screen.getByRole("timer").textContent).toBe("0:12");
    expect(props.onRecordingChange).toHaveBeenCalledTimes(1);
    expect(props.onRecordingChange).toHaveBeenCalledWith(true);
    expect(backend.start).not.toHaveBeenCalled();
  });

  it("counts as being recorded from the moment the recorder opens when the dialog already knows of it", async () => {
    const { backend, polls } = withHeldPolls(fakeRecorderBackend(CAMERA_RECORDING_FIXTURE));
    const { props } = await renderRecorder({ takeInProgress: true }, backend);
    // Before the first look has answered: the dialog's guard is held, and no take is offered beside the one it knows.
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true]]);
    expect(screen.getByRole("status").textContent).toBe("Reading the take that is being recorded…");
    expect(screen.queryByRole("button")).toBeNull();
    await act(async () => polls[0].answer(CAMERA_RECORDING_FIXTURE));
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true]]);
  });

  it("says no take is being recorded after all when the dialog's word was out of date", async () => {
    // The take ended between the dialog's overview and the recorder's first look.
    const { props } = await renderRecorder({ takeInProgress: true }, fakeRecorderBackend({ ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: SAVED_TAKE }));
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true], [false]]);
    expect(buttons()).toEqual(["Start recording"]);
    expect(props.onSaved).not.toHaveBeenCalled();
  });

  it("keeps a take the dialog knows of counted as recording while it cannot be read, says why, and asks until it can", async () => {
    const backend = fakeRecorderBackend(CAMERA_RECORDING_FIXTURE);
    backend.poll.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    backend.poll.mockRejectedValueOnce(new SettingsHttpError("HTTP 502", 502));
    const { props } = await renderRecorder({ takeInProgress: true }, backend);
    expect(screen.getByRole("alert").textContent).toBe("A take is being recorded, but where it stands could not be read: the backend did not answer in time. Asking again.");
    // Offering to start a take would deny the one being recorded, and the dialog must go on asking before it closes.
    expect(screen.queryByRole("button")).toBeNull();
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true]]);
    expect(backend.poll).toHaveBeenCalledTimes(1);
    // A read that failed is asked again after the longer pause, not at the pace of the live picture.
    await settle(RECORDER_RETRY_MS - 1);
    expect(backend.poll).toHaveBeenCalledTimes(1);
    await settle(1);
    expect(backend.poll).toHaveBeenCalledTimes(2);
    expect(screen.getByRole("alert").textContent).toBe("A take is being recorded, but where it stands could not be read: HTTP 502. Asking again.");
    await settle(RECORDER_RETRY_MS);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true]]);
  });

  it("lets go of a take the dialog knew of when the backend has restarted since", async () => {
    for (const refusal of [new SettingsHttpError("control token rejected", 403), new SettingsHttpError("no calibration recording has been started", 404)]) {
      const backend = fakeRecorderBackend(CAMERA_RECORDING_FIXTURE);
      backend.poll.mockRejectedValue(refusal);
      const { props } = await renderRecorder({ takeInProgress: true }, backend);
      expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true], [false]]);
      expect(buttons()).toEqual(["Start recording"]);
      await settle(5 * RECORDER_POLL_MS);
      expect(backend.poll).toHaveBeenCalledTimes(1);
      cleanup();
    }
  });

  it("does not ask again after a failed look when no take was known of", async () => {
    const backend = fakeRecorderBackend();
    backend.poll.mockRejectedValue(new SettingsHttpError("the backend did not answer in time"));
    const { props } = await renderRecorder({}, backend);
    await settle(5 * RECORDER_POLL_MS);
    expect(backend.poll).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(buttons()).toEqual(["Start recording"]);
    expect(props.onRecordingChange).not.toHaveBeenCalled();
  });

  it("is another tool's when it is of the other camera tool's cameras, and this tool's own when it is of its own", async () => {
    const wristTake: CalibrationRecording = { ...CAMERA_RECORDING_FIXTURE, role: "wrist_left", mode: "intrinsic" };
    // Found from the headset calibration: the wrist camera tool's take, shown so it can be ended and not handed on.
    const head = await renderRecorder({}, fakeRecorderBackend(wristTake));
    expect(screen.getByText("This take was started from the wrist camera calibration tool. Stop or discard it before recording here.")).toBeTruthy();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(head.props.onSaved).not.toHaveBeenCalled();
    expect(buttons()).toEqual(["Start recording"]);
    cleanup();
    // Found from the wrist camera tool, set to either wrist camera, it is that tool's own.
    const wrist = await renderRecorder({ request: { ...CAMERA_REQUEST, role: "wrist_right", mode: "intrinsic" } }, fakeRecorderBackend(wristTake));
    expect(screen.queryByText(/This take was started from/)).toBeNull();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(wrist.props.onSaved).toHaveBeenCalledWith(SAVED_TAKE);
    cleanup();
    // And the head camera's take, found from the wrist camera tool, is the headset calibration's.
    await renderRecorder({ request: { ...CAMERA_REQUEST, role: "wrist_left", mode: "intrinsic" } }, fakeRecorderBackend(CAMERA_RECORDING_FIXTURE));
    expect(screen.getByText("This take was started from the headset calibration tool. Stop or discard it before recording here.")).toBeTruthy();
  });

  it("is shown but not handed on when the other tool started it", async () => {
    const { props, backend } = await renderRecorder({ request: GLOVE_REQUEST }, fakeRecorderBackend(CAMERA_RECORDING_FIXTURE));
    expect(screen.getByText("This take was started from the headset calibration tool. Stop or discard it before recording here.")).toBeTruthy();
    expect(props.onRecordingChange).toHaveBeenCalledWith(true);
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(backend.stop).toHaveBeenCalledTimes(1);
    // The take was kept, but it is the camera tool's: this tool is back where it began.
    expect(props.onSaved).not.toHaveBeenCalled();
    expect(props.onRecordingChange).toHaveBeenLastCalledWith(false);
    expect(buttons()).toEqual(["Start recording"]);
    expect(screen.queryByText(/Take saved/)).toBeNull();
  });
});

describe("while the take records", () => {
  it("starts the take with what the tool asked for and says a take is being recorded", async () => {
    const { backend, props } = await renderRecording();
    expect(backend.start).toHaveBeenCalledWith("tok", CAMERA_REQUEST);
    expect(props.onRecordingChange).toHaveBeenCalledTimes(1);
    expect(props.onRecordingChange).toHaveBeenCalledWith(true);
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    // The guide's one instruction leads from here on; the list was for before the take.
    expect(screen.queryByRole("list", { name: "How to record" })).toBeNull();
  });

  it("leads with the one thing to do now, and lists what comes after it", async () => {
    const { backend } = await renderRecording();
    const lead = screen.getByRole("status");
    expect(lead.textContent).toBe(CAMERA_GUIDE_FIXTURE.hints[0]);
    expect(lead.className).toBe("calib-lead calib-lead--go");
    expect(hintsUnder("After that")).toEqual(CAMERA_GUIDE_FIXTURE.hints.slice(1));
    // The last thing to do needs no list after it.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, hints: ["Tilt the board between views."] } };
    await settle(RECORDER_POLL_MS);
    expect(screen.getByRole("status").textContent).toBe("Tilt the board between views.");
    expect(screen.queryByRole("list", { name: "After that" })).toBeNull();
  });

  it("shows the live picture with the guide's overlay and the elapsed time on it", async () => {
    const { backend } = await renderRecording();
    const picture = screen.getByRole("img") as HTMLImageElement;
    expect(picture.getAttribute("src")).toBe("data:image/jpeg;base64,Zm9v");
    expect(picture.alt).toBe("Live picture from head_cam, with what the guide found drawn on it");
    expect(document.querySelector(".calib-clock")?.textContent).toBe("Recording · 0:00");
    expect(document.querySelector(".calib-preview .calib-clock")).not.toBeNull();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, elapsed_s: 75.2, preview: { jpeg: "bmV3", width: 640, height: 480 } };
    await settle(RECORDER_POLL_MS);
    expect(screen.getByRole("timer").textContent).toBe("1:15");
    expect(screen.getByRole("img").getAttribute("src")).toBe("data:image/jpeg;base64,bmV3");
  });

  it("says plainly whether enough has been captured", async () => {
    const { backend } = await renderRecording();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, hints: [] } };
    await settle(RECORDER_POLL_MS);
    const verdict = screen.getByRole("status");
    expect(verdict.textContent).toBe("Not ready yet: keep going.");
    expect(verdict.className).toBe("calib-lead calib-lead--go");
    // A ready take has nothing left to do, so the guide sends no hint with it.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, ready: true, hints: [] } };
    await settle(RECORDER_POLL_MS);
    expect(screen.getByRole("status").textContent).toBe("Ready: enough has been captured. Stop and keep the take.");
    expect(screen.getByRole("status").className).toBe("calib-lead calib-lead--ready");
    expect(screen.queryByRole("list", { name: "What to do next" })).toBeNull();
  });

  it("holds the views against the number wanted, the corners in view against the board's own, and the views' tilt against what is needed", async () => {
    await renderRecording();
    expect(measures("Board")).toEqual([
      ["Views of the board", "12 of 30", 0.4],
      ["Corners in view now", "41 of 104", 41 / 104],
      // The guide's own figure has no unit an operator knows: it is given as the guide's hint gives it.
      ["Tilt between the counted views", "40% of what is needed", 0.012 / 0.03],
    ]);
  });

  it("draws how often each part of the picture was sampled over the live picture, and holds the picture's figures against what the guide asks of them", async () => {
    await renderRecording();
    const density = document.querySelector(".calib-preview .calib-density") as HTMLElement;
    // A picture of the figures beside it, which say the same in words.
    expect(density.getAttribute("aria-hidden")).toBe("true");
    expect([density.style.gridTemplateColumns, density.style.gridTemplateRows]).toEqual(["repeat(5, 1fr)", "repeat(4, 1fr)"]);
    // Row by row from the top, each area with the number of views that sampled it.
    expect(Array.from(density.children).map((cell) => cell.textContent)).toEqual(["3", "2", "1", "0", "0", "4", "2", "1", "0", "0", "2", "2", "1", "0", "0", "2", "3", "1", "0", "0"]);
    expect(Array.from(density.children).slice(0, 5).map((cell) => cell.className)).toEqual([
      "calib-density-cell calib-density-cell--twice",
      "calib-density-cell calib-density-cell--twice",
      "calib-density-cell calib-density-cell--once",
      "calib-density-cell calib-density-cell--none",
      "calib-density-cell calib-density-cell--none",
    ]);
    expect(document.querySelector(".calib-preview figcaption")?.textContent).toBe("Each area of the picture shows how many views of the board sampled it.");
    expect(measures("Picture")).toEqual([
      ["Picture covered", "60% of at least 80%", 0.6 / 0.8],
      // The guide's verdict does not use this one, so it is a figure with nothing to be held against.
      ["Picture sampled twice", "40%", null],
      ["Corners of the picture", "2 of 4", 0.5],
      ["Edges of the picture", "60% of at least 80%", 0.6 / 0.8],
      ["Picture the counted views reach", "45% of at least 75%", 0.45 / 0.75],
    ]);
    // Under this lens model a corner is reached once its area is covered: nothing is asked of how far in.
    expect(document.querySelector(".calib-measure-parts")).toBeNull();
    expect([met("Board"), met("Picture")]).toEqual([[], []]);
  });

  it("shows each corner's reach against how far in the guide asks, where the lens model asks it", async () => {
    const { backend } = await renderRecording();
    const coverage = CAMERA_GUIDE_FIXTURE.coverage as Record<string, Record<string, unknown>>;
    const floors = { top_left: 0.82, top_right: 0.82, bottom_left: 0.82, bottom_right: 0.82 };
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, coverage: { ...coverage, corner_reach: { top_left: 0.86, top_right: 0.819, bottom_left: 0.9, bottom_right: 0.38 }, asked: { ...coverage.asked, corner_reach: floors } } } };
    await settle(RECORDER_POLL_MS);
    expect(measures("Picture")[3]).toEqual(["Reach into each corner", "at least 82% of the way", 0.38 / 0.82]);
    // Two to a row, as the corners sit in the picture. A corner a hair short of its floor does not read as there.
    expect(parts()).toEqual([
      ["Top left 86%", true],
      ["Top right 81%", false],
      ["Bottom left 90%", true],
      ["Bottom right 38%", false],
    ]);
    // Floors that differ are said corner by corner, and whether a corner is reached is the guide's word.
    backend.recording = {
      ...CAMERA_RECORDING_FIXTURE,
      guide: { ...CAMERA_GUIDE_FIXTURE, coverage: { ...coverage, corners: { top_left: true, top_right: true, bottom_left: true, bottom_right: true }, corner_reach: { top_left: 0.86, top_right: 0.9, bottom_left: 0.9, bottom_right: 0.84 }, asked: { ...coverage.asked, corner_reach: { ...floors, bottom_right: 0.9 } } } },
    };
    await settle(RECORDER_POLL_MS);
    expect(measures("Picture")[3]).toEqual(["Reach into each corner", "", 0.84 / 0.9]);
    expect(parts()).toEqual([
      ["Top left 86% of 82%", true],
      ["Top right 90% of 82%", true],
      ["Bottom left 90% of 82%", true],
      ["Bottom right 84% of 90%", true],
    ]);
    expect(measures("Picture")[2]).toEqual(["Corners of the picture", "4 of 4", 1]);
  });

  it("shows the picture's figures alone for a take that asks nothing of where the board was seen", async () => {
    const { backend } = await renderRecording();
    const coverage = CAMERA_GUIDE_FIXTURE.coverage as Record<string, unknown>;
    // As for a take the position alone is solved from: no lens, so no evidence and nothing asked of the coverage.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, mode: "extrinsic", guide: { ...CAMERA_GUIDE_FIXTURE, evidence: null, coverage: { ...coverage, asked: { fraction: null, edge_fraction: null, corners: null, corner_reach: null } } } };
    await settle(RECORDER_POLL_MS);
    expect(measures("Picture")).toEqual([
      ["Picture covered", "60%", null],
      ["Picture sampled twice", "40%", null],
      ["Corners of the picture", "2 of 4", null],
      ["Edges of the picture", "60%", null],
    ]);
    expect(measures("Board").map(([name]) => name)).toEqual(["Views of the board", "Corners in view now"]);
    // A guide that does not say what it asks is read the same way: the page keeps no floor of its own.
    const { asked: _asked, ...unasked } = coverage;
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, evidence: { corner_coverage: 0.45, tilt_spread: 0.012, enough: false }, coverage: unasked } };
    await settle(RECORDER_POLL_MS);
    expect(measures("Picture").map(([, figure, bar]) => [figure, bar])).toEqual([
      ["60%", null],
      ["40%", null],
      ["2 of 4", null],
      ["60%", null],
      ["45%", null],
    ]);
    expect(measures("Board").map(([name]) => name)).toEqual(["Views of the board", "Corners in view now"]);
  });

  it("leaves the tilt out where the lens model does not measure it", async () => {
    const { backend } = await renderRecording();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, evidence: { corner_coverage: 0.45, tilt_spread: null, enough: false, asked: { corner_coverage: 0.75, tilt_spread: null } } } };
    await settle(RECORDER_POLL_MS);
    expect(measures("Board").map(([name]) => name)).toEqual(["Views of the board", "Corners in view now"]);
    expect(measures("Picture")[4]).toEqual(["Picture the counted views reach", "45% of at least 75%", 0.45 / 0.75]);
  });

  it("takes the guide's word for whether the counted views are enough, which stands with a figure a little under what is asked", async () => {
    const { backend } = await renderRecording();
    // Both figures reached what is asked and have slipped a little since: the guide keeps its verdict.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, evidence: { corner_coverage: 0.7, tilt_spread: 0.027, enough: true, asked: { corner_coverage: 0.75, tilt_spread: 0.03 } } } };
    await settle(RECORDER_POLL_MS);
    expect(measures("Board")[2]).toEqual(["Tilt between the counted views", "90% of what is needed", 0.027 / 0.03]);
    expect(measures("Picture")[4]).toEqual(["Picture the counted views reach", "70% of at least 75%", 0.7 / 0.75]);
    // Met, with bars that are honestly a little short of full.
    expect(met()).toEqual(expect.arrayContaining(["Tilt between the counted views", "Picture the counted views reach"]));
    // Without the guide's verdict a figure is met only where it stands at what is asked.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, evidence: { corner_coverage: 0.7, tilt_spread: 0.031, enough: false, asked: { corner_coverage: 0.75, tilt_spread: 0.03 } } } };
    await settle(RECORDER_POLL_MS);
    expect(met().filter((name) => /counted views/.test(name))).toEqual(["Tilt between the counted views"]);
  });

  it("leaves the density off a picture that is not there, and off a guide that sends none", async () => {
    const { backend } = await renderRecording();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, preview: null };
    await settle(RECORDER_POLL_MS);
    expect(document.querySelector(".calib-density")).toBeNull();
    expect(document.querySelector(".calib-preview figcaption")).toBeNull();
    const { density: _density, ...coverage } = CAMERA_GUIDE_FIXTURE.coverage as Record<string, unknown>;
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, coverage } };
    await settle(RECORDER_POLL_MS);
    expect(document.querySelector(".calib-density")).toBeNull();
    expect(measures("Picture").map(([name]) => name)).toEqual(["Picture covered", "Corners of the picture", "Edges of the picture", "Picture the counted views reach"]);
  });

  it("holds each head figure against what the guide asks of it, and the seconds of sound tracking against those wanted", async () => {
    await renderRecording();
    expect(measures("Head")).toEqual([
      ["Head moved", "12 of at least 10 cm", 1],
      ["Head turned", "31 of at least 25°", 1],
      ["Turned about two axes", "18.5° and 9.2° of at least 15° and 8°", 1],
      // The one figure that has to come down: its bar fills as it falls to what is asked.
      ["Position uncertainty", "0.9 of at most 1.25 times the board's wander", 1],
      ["Sound head tracking, seconds", "12.4 of 20", 0.62],
    ]);
    expect(met("Head")).toEqual(["Head moved", "Head turned", "Turned about two axes", "Position uncertainty"]);
    // The figures are of the whole take, so nothing is said of what they are taken over.
    expect(basis()).toBeNull();
  });

  it("takes the guide's word for whether the head has moved enough, which stands with a figure a little under what is asked", async () => {
    const { backend } = await renderRecording();
    const head = { ...(CAMERA_GUIDE_FIXTURE.head as Record<string, unknown>), position_spread_m: 0.09, enough: true };
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, head } };
    await settle(RECORDER_POLL_MS);
    expect(measures("Head")[0]).toEqual(["Head moved", "9 of at least 10 cm", 0.09 / 0.1]);
    expect(met()).toContain("Head moved");
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, head: { ...head, enough: false } } };
    await settle(RECORDER_POLL_MS);
    expect(met()).not.toContain("Head moved");
  });

  it("lets the head figures fall back once the tracking is split, and says what they are then taken over", async () => {
    const { backend } = await renderRecording();
    // As after the position was found again in another place: the figures are of the longest stretch, which is short.
    const head = {
      ...(CAMERA_GUIDE_FIXTURE.head as Record<string, unknown>),
      position_spread_m: 0.034,
      rotation_deg: 4.4,
      turn_spread_deg: [3.1, 0.6],
      uncertainty_per_wander: null,
      health: { state: "tracked", mm_per_degree: 6.4, lost_below_mm_per_degree: 2, dense: true, window_s: 2, lost_seconds_ago: 7.6, losses: 2, stretches: 2, sound_seconds: 3.2, sound_seconds_wanted: 20 },
    };
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, head } };
    await settle(RECORDER_POLL_MS);
    expect(measures("Head")).toEqual([
      ["Head moved", "3.4 of at least 10 cm", 0.034 / 0.1],
      ["Head turned", "4.4 of at least 25°", 4.4 / 25],
      ["Turned about two axes", "3.1° and 0.6° of at least 15° and 8°", 0.6 / 8],
      ["Position uncertainty", "not pinned down yet; at most 1.25 asked", 0],
      ["Sound head tracking, seconds", "3.2 of 20", 0.16],
      // When and how often, as a figure: what a loss costs is the guide's to say, in its hints.
      ["Position lost", "8 s ago; 2 times in this take", null],
    ]);
    expect(met("Head")).toEqual([]);
    expect(basis()).toBe("Over the longest of 2 stretches of tracking");
    expect(notes()).toEqual(["Head tracking: tracked, its position moving 6.4 mm for each degree turned; under 2 mm it counts as lost."]);
  });

  it("says when the position was last lost and how often, and leaves what that costs to the guide's hints", async () => {
    const { backend } = await renderRecording();
    const fixture = CAMERA_GUIDE_FIXTURE.head as Record<string, Record<string, unknown>>;
    /** The take with the head tracking's record changed, and the guide's hints as given. */
    const during = async (health: Record<string, unknown>, hints: string[] = CAMERA_GUIDE_FIXTURE.hints) => {
      backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, hints, head: { ...fixture, health: { ...fixture.health, ...health } } } };
      await settle(RECORDER_POLL_MS);
    };
    const lossRow = () => measures("Head").find(([name]) => name === "Position lost");
    // Never lost: nothing to say.
    expect(lossRow()).toBeUndefined();
    await during({ lost_seconds_ago: 12.2, losses: 1 });
    expect(lossRow()).toEqual(["Position lost", "12 s ago; once in this take", null]);
    // Not split, so the figures are still of the whole take.
    expect(basis()).toBeNull();
    await during({ state: "lost", mm_per_degree: 0.9, lost_seconds_ago: 0, losses: 3 });
    expect(lossRow()).toEqual(["Position lost", "now; 3 times in this take", null]);
    // A guide that does not say how often says only when.
    await during({ lost_seconds_ago: 12.2, losses: undefined });
    expect(lossRow()).toEqual(["Position lost", "12 s ago", null]);
    // The guide's own sentence on what the loss cost is shown as the guide sent it, and the page adds none of its own.
    const guides = "Keep going with the board in view: 8 of the 23 seconds of sound head tracking needed are in. The headset's position was last lost 12 s ago: what was recorded meanwhile does not count.";
    await during({ lost_seconds_ago: 12.2, losses: 1 }, [guides]);
    expect(screen.getByRole("status").textContent).toBe(guides);
    expect(screen.getByRole("region", { name: "Calibration recording" }).textContent?.match(/does not count|counts for|only the longest stretch/g)).toEqual(["does not count"]);
  });

  it("says how the head tracking itself is doing, and stops the operator when the position is lost", async () => {
    const { backend } = await renderRecording();
    expect(notes()).toEqual(["Head tracking: tracked, its position moving 6.4 mm for each degree turned; under 2 mm it counts as lost."]);
    /** The take with the head tracking in another state, the guide's hints as they are. */
    const during = async (health: Record<string, unknown>, guide: Record<string, unknown> = {}) => {
      const head = { ...(CAMERA_GUIDE_FIXTURE.head as Record<string, unknown>), health: { ...((CAMERA_GUIDE_FIXTURE.head as Record<string, Record<string, unknown>>).health), ...health } };
      backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, ...guide, head } };
      await settle(RECORDER_POLL_MS);
    };
    await during({ state: "still", mm_per_degree: null });
    expect(notes()).toEqual(["Head tracking: the head turned too little in the last 2 s to tell whether its position is followed."]);
    expect(document.querySelector(".calib-health.tone-critical")).toBeNull();
    expect(screen.getByRole("status").className).toBe("calib-lead calib-lead--go");
    const lostHint = "The headset has lost its position: look around the room until it finds it again, then go on from about a meter back from the board, with part of the room in view.";
    await during({ state: "lost", mm_per_degree: 0.9, lost_seconds_ago: 0, losses: 1 }, { hints: [lostHint] });
    // The state and its figure; what to do about it is the guide's hint, which leads and reads as a stop.
    expect(notes()).toEqual(["Head tracking: lost, its position moving 0.9 mm for each degree turned; under 2 mm it counts as lost."]);
    // Under a millimetre the figure is given finely enough to be told from a floor of a quarter.
    await during({ state: "lost", mm_per_degree: 0.118, lost_below_mm_per_degree: 0.25, dense: false, lost_seconds_ago: 0, losses: 1 }, { hints: [lostHint] });
    expect(notes()).toEqual(["Head tracking: lost, its position moving 0.12 mm for each degree turned; under 0.25 mm it counts as lost. That is the coarse figure, from one head pose a picture: it shows only a position that stands still."]);
    expect(document.querySelector(".calib-health.tone-critical")?.textContent).toMatch(/^Head tracking: lost/);
    expect(screen.getByRole("status").textContent).toBe(lostHint);
    expect(screen.getByRole("status").className).toBe("calib-lead calib-lead--stop");
    // Lost with nothing to measure it by, as within a leap: the state alone.
    await during({ state: "lost", mm_per_degree: null, lost_seconds_ago: 0, losses: 1 }, { hints: [lostHint] });
    expect(notes()).toEqual(["Head tracking: lost."]);
    // A guide that does not say what the figure must stay above shows the figure alone.
    await during({ lost_below_mm_per_degree: undefined });
    expect(notes()).toEqual(["Head tracking: tracked, its position moving 6.4 mm for each degree turned."]);
    // A head pose that is not arriving is said with why the head's movement is not counted, and not twice.
    const fixture = CAMERA_GUIDE_FIXTURE.head as Record<string, Record<string, unknown>>;
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, headset_tracked: false, tracking_recorded: false, head: { ...fixture, tracking: false, health: { ...fixture.health, state: "no_pose", mm_per_degree: null } } } };
    await settle(RECORDER_POLL_MS);
    expect(notes()).toEqual(["Head tracking is not arriving, so head movement is not counted."]);
    expect(screen.getByRole("status").className).toBe("calib-lead calib-lead--stop");
    // A state this page has no words for is left unsaid, not guessed at.
    await during({ state: "dreaming" });
    expect(notes()).toEqual([]);
  });

  it("says the figure is the coarse one where the guide reads one head pose a picture, and that it shows only a position that stands still", async () => {
    const { backend } = await renderRecording();
    const fixture = CAMERA_GUIDE_FIXTURE.head as Record<string, Record<string, unknown>>;
    const coarse = { ...fixture.health, dense: false, mm_per_degree: 1.6, lost_below_mm_per_degree: 0.25 };
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, head: { ...fixture, health: coarse } } };
    await settle(RECORDER_POLL_MS);
    // Far above its floor, and no proof of tracking: said in one sentence beside it.
    expect(notes()).toEqual(["Head tracking: tracked, its position moving 1.6 mm for each degree turned; under 0.25 mm it counts as lost. That is the coarse figure, from one head pose a picture: it shows only a position that stands still."]);
    // With no figure there is nothing to qualify.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, head: { ...fixture, health: { ...coarse, state: "still", mm_per_degree: null } } } };
    await settle(RECORDER_POLL_MS);
    expect(notes()).toEqual(["Head tracking: the head turned too little in the last 2 s to tell whether its position is followed."]);
    // Read from every head pose, nothing more is said.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, head: { ...fixture, health: { ...coarse, dense: true, lost_below_mm_per_degree: 2 } } } };
    await settle(RECORDER_POLL_MS);
    expect(notes()).toEqual(["Head tracking: tracked, its position moving 1.6 mm for each degree turned; under 2 mm it counts as lost."]);
  });

  it("shows the head figures alone for a guide that does not say what it asks of them", async () => {
    const { backend } = await renderRecording();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, head: { tracking: true, position_spread_m: 0.034, rotation_deg: 4.4, enough: false } } };
    await settle(RECORDER_POLL_MS);
    // Without what is asked there is nothing to hold a figure against, and the page keeps no floor of its own.
    expect(measures("Head")).toEqual([
      ["Head moved", "3.4 cm", null],
      ["Head turned", "4.4°", null],
    ]);
    expect(notes()).toEqual([]);
  });

  it("says when head tracking is not arriving", async () => {
    const { backend } = await renderRecording();
    // As the backend sends it when the headset is lost: no row is recorded, and the headset is the device missing.
    const lost = { tracking_recorded: false, headset_tracked: false, controllers_tracked: { left: true, right: true } };
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, ...lost, head: { tracking: false, position_spread_m: 0, rotation_deg: 0, enough: false } } };
    await settle(RECORDER_POLL_MS);
    expect(notes()).toEqual(["Head tracking is not arriving, so head movement is not counted."]);
    expect(devices()).toEqual([
      ["Headset not tracked", false],
      ["Left controller tracked", true],
      ["Right controller tracked", true],
    ]);
    expect(screen.getByRole("status").className).toBe("calib-lead calib-lead--stop");
  });

  it("does not blame the headset for head motion that is not counted because a controller is not tracked", async () => {
    const { backend } = await renderRecording();
    // The backend counts head motion only while a tracking row is recorded, which needs both controllers as well.
    const head = { tracking: false, position_spread_m: 0.12, rotation_deg: 31.0, enough: true };
    const during = (controllers: { left: boolean; right: boolean }) => ({ ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, head, tracking_recorded: false, headset_tracked: true, controllers_tracked: controllers } });
    backend.recording = during({ left: false, right: true });
    await settle(RECORDER_POLL_MS);
    // What was already moved stays in view; only its counting has stopped, and for the reason the first hint gives.
    expect(measures("Head")).toEqual([
      ["Head moved", "12 cm", null],
      ["Head turned", "31°", null],
    ]);
    expect(notes()).toEqual(["Head movement is not counted while the left controller is not tracked."]);
    expect(devices()).toEqual([
      ["Headset tracked", true],
      ["Left controller not tracked", false],
      ["Right controller tracked", true],
    ]);
    backend.recording = during({ left: true, right: false });
    await settle(RECORDER_POLL_MS);
    expect(notes()).toEqual(["Head movement is not counted while the right controller is not tracked."]);
    backend.recording = during({ left: false, right: false });
    await settle(RECORDER_POLL_MS);
    expect(notes()).toEqual(["Head movement is not counted while the controllers are not tracked."]);
    // Every device tracked and still no row: the recorder alone decides what a row needs.
    backend.recording = during({ left: true, right: true });
    await settle(RECORDER_POLL_MS);
    expect(notes()).toEqual(["Head movement is not counted while no tracking is being recorded."]);
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, head: { tracking: false }, tracking_recorded: false, headset_tracked: true, controllers_tracked: { left: false, right: true } } };
    await settle(RECORDER_POLL_MS);
    expect(screen.queryByRole("region", { name: "Head" })).toBeNull();
    expect(notes()).toEqual(["Head movement is not counted while the left controller is not tracked."]);
  });

  it("names the headset when a guide says head tracking is missing and nothing of the devices", async () => {
    const { backend } = await renderRecording();
    const { tracking_recorded: _recorded, headset_tracked: _headset, controllers_tracked: _controllers, ...withoutDevices } = CAMERA_GUIDE_FIXTURE;
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...withoutDevices, head: { tracking: false, position_spread_m: 0.12, rotation_deg: 31.0, enough: true } } };
    await settle(RECORDER_POLL_MS);
    expect(notes()).toEqual(["Head tracking is not arriving, so head movement is not counted."]);
    expect(screen.queryByRole("list", { name: "Devices" })).toBeNull();
  });

  it("leaves out the head's motion for a take that needs none", async () => {
    const { backend } = await renderRecording();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, mode: "intrinsic", guide: { ...CAMERA_GUIDE_FIXTURE, head: null } };
    await settle(RECORDER_POLL_MS);
    expect(screen.queryByRole("region", { name: "Head" })).toBeNull();
    expect(notes()).toEqual([]);
    expect(measures("Board").map(([name]) => name)).toEqual(["Views of the board", "Corners in view now", "Tilt between the counted views"]);
  });

  it("holds each hand of the glove tool against the times it has to be seen, and says which devices are there", async () => {
    await renderRecording({ request: GLOVE_REQUEST });
    expect(measures("Hands")).toEqual([
      ["Left hand seen", "18 of 30", 0.6],
      ["Right hand seen", "4 of 30", 4 / 30],
    ]);
    expect(devices()).toEqual([
      ["Headset tracked", true],
      ["Left controller tracked", true],
      ["Right controller tracked", true],
      ["Left glove delivering", true],
      ["Right glove not delivering", false],
      ["Left hand in view", true],
      ["Right hand out of view", false],
    ]);
    expect(Array.from(document.querySelectorAll(".calib-device--lost")).map((chip) => chip.textContent)).toEqual(["Right glove not delivering", "Right hand out of view"]);
    // No board, no picture grid and no head figures in a glove take.
    expect(screen.queryByRole("region", { name: "Board" })).toBeNull();
    expect(screen.queryByRole("region", { name: "Picture" })).toBeNull();
    expect(document.querySelector(".calib-density")).toBeNull();
    expect(screen.getByRole("status").textContent).toBe("The right glove is not delivering: check it is on and connected.");
    expect(screen.queryByRole("list", { name: "After that" })).toBeNull();
  });

  it("draws only the glove details that came", async () => {
    const backend = fakeRecorderBackend();
    await renderRecording({ request: GLOVE_REQUEST }, backend);
    backend.recording = { ...GLOVE_RECORDING_FIXTURE, guide: { available: true, unavailable_reason: null, ready: false, hints: [], head_tracked: false, hands: { left: { in_view: true, observations: 2 }, right: {} } } };
    await settle(RECORDER_POLL_MS);
    // Without the number needed there is nothing to hold the count against.
    expect(measures("Hands")).toEqual([["Left hand seen", "2", null]]);
    expect(devices()).toEqual([
      ["Headset not tracked", false],
      ["Left hand in view", true],
    ]);
  });

  it("shows only the first few hints, which the backend lists most useful first", async () => {
    const { backend } = await renderRecording();
    const hints = ["one", "two", "three", "four", "five"];
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { ...CAMERA_GUIDE_FIXTURE, hints } };
    await settle(RECORDER_POLL_MS);
    expect(screen.getByRole("status").textContent).toBe("one");
    expect(hintsUnder("After that")).toEqual(hints.slice(1, HINTS_SHOWN));
  });

  it("shows the lead alone for a guide that sends nothing else it can read", async () => {
    const backend = fakeRecorderBackend();
    await renderRecording({}, backend);
    // A key the page does not know (`hands`) rides along, as it would from a backend that sends more.
    const unreadable = { available: true, unavailable_reason: null, ready: false, hints: ["Show the board to the camera."], coverage: "soon", views: "many", head: 3, hands: [] };
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: unreadable };
    await settle(RECORDER_POLL_MS);
    expect(screen.getByRole("status").textContent).toBe("Show the board to the camera.");
    expect(screen.queryByRole("list", { name: "After that" })).toBeNull();
    expect(document.querySelector(".calib-measures")).toBeNull();
    expect(document.querySelector(".calib-density")).toBeNull();
    expect(notes()).toEqual([]);
  });

  it("says why there is no live guidance, and that the take is still being recorded", async () => {
    const backend = fakeRecorderBackend();
    await renderRecording({}, backend);
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, guide: { available: false, unavailable_reason: "left_cam reaches the page over LiveKit, so the backend has no picture of it.", ready: false, hints: [] }, preview: null };
    await settle(RECORDER_POLL_MS);
    expect(screen.getByRole("status").textContent).toBe(
      "No live guidance: left_cam reaches the page over LiveKit, so the backend has no picture of it. The take is still being recorded: follow the instructions, then stop and keep it.",
    );
    expect(screen.getByRole("status").className).toBe("calib-lead calib-lead--warning");
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.getByText("No live picture")).toBeTruthy();
    expect(screen.queryByRole("list", { name: "What to do next" })).toBeNull();
    // The instructions it points to are back in view: nothing live stands in for them.
    expect(hintsUnder("How to record")).toEqual(["Keep the board still.", "Move slowly."]);
    // Recording still works: the take can be kept.
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
  });

  it("asks again a short pause after each answer, so the live picture is several a second", async () => {
    const { backend } = await renderRecording();
    expect(RECORDER_POLL_MS).toBe(80);
    const before = backend.poll.mock.calls.length;
    await settle(RECORDER_POLL_MS - 1);
    expect(backend.poll).toHaveBeenCalledTimes(before);
    await settle(1);
    expect(backend.poll).toHaveBeenCalledTimes(before + 1);
    await settle(RECORDER_POLL_MS);
    expect(backend.poll).toHaveBeenCalledTimes(before + 2);
  });

  it("never has two polls in flight: the next is due an interval after the last one answered", async () => {
    const { backend, polls } = withHeldPolls(fakeRecorderBackend(CAMERA_RECORDING_FIXTURE));
    await renderRecorder({}, backend);
    await act(async () => polls[0].answer(CAMERA_RECORDING_FIXTURE));
    // The take is now shown and followed; this poll is slower than several intervals.
    expect(polls).toHaveLength(2);
    await settle(10 * RECORDER_POLL_MS);
    expect(polls).toHaveLength(2);
    expect(polls[1].signal.aborted).toBe(false);
    await act(async () => polls[1].answer({ ...CAMERA_RECORDING_FIXTURE, elapsed_s: 20 }));
    expect(screen.getByRole("timer").textContent).toBe("0:20");
    await settle(RECORDER_POLL_MS - 1);
    expect(polls).toHaveLength(2);
    await settle(1);
    expect(polls).toHaveLength(3);
  });

  it("says the guidance is not updating when a poll fails, and carries on asking", async () => {
    const { backend } = await renderRecording();
    backend.poll.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    await settle(RECORDER_POLL_MS);
    expect(screen.getByText("The guidance is not updating: the backend did not answer in time")).toBeTruthy();
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    // After a read that failed, the next is not sent at the live picture's pace: a backend in trouble is given room.
    const asked = backend.poll.mock.calls.length;
    expect(RECORDER_RETRY_MS).toBe(350);
    await settle(RECORDER_RETRY_MS - 1);
    expect(backend.poll).toHaveBeenCalledTimes(asked);
    await settle(1);
    expect(backend.poll).toHaveBeenCalledTimes(asked + 1);
    expect(screen.queryByText(/The guidance is not updating/)).toBeNull();
    // Answered again, it is back to the short pause.
    await settle(RECORDER_POLL_MS);
    expect(backend.poll).toHaveBeenCalledTimes(asked + 2);
  });

  it("names the live picture it holds in each read, and goes on showing it when the backend names it back without sending it", async () => {
    const backend = fakeRecorderBackend();
    const named = (seq: string, jpeg?: string): CalibrationRecording => ({ ...CAMERA_RECORDING_FIXTURE, preview: { ...(jpeg === undefined ? {} : { jpeg }), width: 960, height: 540, seq } });
    backend.start.mockImplementation(async () => (backend.recording = named("take-1:1", "Zmlyc3Q=")));
    await renderRecorder({}, backend);
    fireEvent.click(button("Start recording"));
    await settle();
    const shown = () => (screen.getByRole("img") as HTMLImageElement).src;
    expect(shown()).toBe("data:image/jpeg;base64,Zmlyc3Q=");
    // The first read after the start names the picture the start sent.
    expect(backend.poll.mock.calls.at(-1)).toEqual(["tok", expect.any(AbortSignal), "take-1:1"]);
    // Named back and not sent: the picture stays, with whatever else the answer says.
    backend.recording = { ...named("take-1:1"), elapsed_s: 14 };
    await settle(RECORDER_POLL_MS);
    expect(shown()).toBe("data:image/jpeg;base64,Zmlyc3Q=");
    expect(screen.getByRole("timer").textContent).toBe("0:14");
    // A newer picture is sent whole, is shown, and is the one named from then on.
    backend.recording = named("take-1:2", "c2Vjb25k");
    await settle(RECORDER_POLL_MS);
    expect(shown()).toBe("data:image/jpeg;base64,c2Vjb25k");
    await settle(RECORDER_POLL_MS);
    expect(backend.poll.mock.calls.at(-1)).toEqual(["tok", expect.any(AbortSignal), "take-1:2"]);
    // A picture named that the recorder does not hold has nothing to stand in for it.
    backend.recording = named("take-1:9");
    await settle(RECORDER_POLL_MS);
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.getByText("No live picture")).toBeTruthy();
  });

  it("names no picture to a backend that names none, and reads as before", async () => {
    const { backend } = await renderRecording();
    await settle(RECORDER_POLL_MS);
    expect(backend.poll.mock.calls.at(-1)).toEqual(["tok", expect.any(AbortSignal)]);
    expect((screen.getByRole("img") as HTMLImageElement).src).toBe("data:image/jpeg;base64,Zm9v");
  });

  it("ends the take as lost when the backend no longer knows of it", async () => {
    const { backend, props } = await renderRecording();
    // A backend with no recording answers 404.
    backend.recording = null;
    await settle(RECORDER_POLL_MS);
    expect(screen.getByRole("alert").textContent).toBe("The take was not kept: the backend no longer has this recording");
    expect(buttons()).toEqual(["Record again"]);
    expect(props.onRecordingChange).toHaveBeenLastCalledWith(false);
    const polled = backend.poll.mock.calls.length;
    await settle(5 * RECORDER_POLL_MS);
    expect(backend.poll).toHaveBeenCalledTimes(polled);
  });

  it("ends the take as lost when the backend stops taking the control token, which is how a restart shows", async () => {
    const { backend, props } = await renderRecording();
    // A restarted backend has a new token: the token is checked before the recording is looked for, so the
    // answer is 403 and never 404.
    backend.poll.mockRejectedValue(new SettingsHttpError("control token rejected", 403));
    await settle(RECORDER_POLL_MS);
    expect(screen.getByRole("alert").textContent).toBe(
      "The take was not kept: the backend was restarted, which interrupts a take, and no longer takes this control token. Close this tool and enter the new control token in the recording panel",
    );
    expect(screen.queryByText(/The guidance is not updating/)).toBeNull();
    expect(screen.queryByRole("timer")).toBeNull();
    // The dialog is told, so it stops guarding its close for a take nothing here can end.
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true], [false]]);
    const polled = backend.poll.mock.calls.length;
    await settle(5 * RECORDER_POLL_MS);
    expect(backend.poll).toHaveBeenCalledTimes(polled);
  });

  it("tells the dialog no take is being recorded when it leaves the page over one", async () => {
    // The page takes the recorder away when the control token or the operator's name is cleared.
    const { props, unmount } = await renderRecording();
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true]]);
    unmount();
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true], [false]]);
  });

  it("tells the dialog nothing more when it leaves with no take being recorded", async () => {
    const { props, unmount } = await renderRecording();
    fireEvent.click(button("Discard"));
    await settle();
    unmount();
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true], [false]]);
    expect(props.onStartingChange).toHaveBeenLastCalledWith(false);
  });

  it("stops asking and abandons its poll when it leaves", async () => {
    const { backend, polls } = withHeldPolls(fakeRecorderBackend(CAMERA_RECORDING_FIXTURE));
    const { unmount } = await renderRecorder({}, backend);
    await act(async () => polls[0].answer(CAMERA_RECORDING_FIXTURE));
    unmount();
    expect(polls[1].signal.aborted).toBe(true);
    await settle(5 * RECORDER_POLL_MS);
    expect(polls).toHaveLength(2);
  });
});

describe("keyboard focus in the recorder", () => {
  it("moves from the button that started the take to the one that stops it, and on to Record again", async () => {
    await renderRecorder();
    const start = button("Start recording");
    start.focus();
    fireEvent.click(start);
    await settle();
    expect(document.activeElement).toBe(button("Stop and keep"));
    button("Discard").focus();
    fireEvent.click(button("Discard"));
    await settle();
    expect(document.activeElement).toBe(button("Record again"));
  });

  it("leaves focus alone when it was not on the recorder's buttons", async () => {
    const outside = document.createElement("button");
    document.body.appendChild(outside);
    const { backend } = await renderRecorder();
    // Focus was on the recorder, then the operator moved it elsewhere, then it was lost with that control.
    button("Start recording").focus();
    outside.focus();
    fireEvent.click(button("Start recording"));
    await settle();
    expect(document.activeElement).toBe(outside);
    outside.remove();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "the take was rejected" };
    await settle(RECORDER_POLL_MS);
    expect(button("Record again")).toBeTruthy();
    expect(document.activeElement).toBe(document.body);
  });
});

// The test run is a Node process; only the one call made of it is described, in place of Node's own types.
declare const process: { getBuiltinModule: (id: "node:fs") => { readFileSync: (path: URL, encoding: "utf8") => string } };

describe("keeping the live picture in view", () => {
  // A test run answers a stylesheet import with nothing, so the rules are read from the file itself.
  const stylesheet = process.getBuiltinModule("node:fs").readFileSync(new URL(import.meta.url.replace(/[^/]+$/, "styles.css")), "utf8");
  /** The page's stylesheet, in force until the test ends. */
  const withStylesheet = () => {
    const style = document.createElement("style");
    style.textContent = stylesheet;
    document.head.appendChild(style);
    return () => style.remove();
  };

  it("moves focus to the button that stops the take without letting the browser scroll it into view", async () => {
    const focused = vi.spyOn(HTMLElement.prototype, "focus");
    await renderRecorder();
    const start = button("Start recording");
    start.focus();
    focused.mockClear();
    fireEvent.click(start);
    await settle();
    expect(document.activeElement).toBe(button("Stop and keep"));
    // Every focus the recorder moved by itself asked the browser not to scroll.
    expect(focused.mock.calls.length).toBeGreaterThan(0);
    expect(focused.mock.calls).toEqual(focused.mock.calls.map(() => [{ preventScroll: true }]));
    focused.mockClear();
    fireEvent.click(button("Discard"));
    await settle();
    expect(document.activeElement).toBe(button("Record again"));
    expect(focused.mock.calls).toEqual([[{ preventScroll: true }]]);
    focused.mockRestore();
  });

  it("draws the picture and the buttons that end the take in one column, beside the measures and not under them", async () => {
    await renderRecording();
    const stage = document.querySelector(".calib-live-columns > .calib-stage") as HTMLElement;
    const guide = document.querySelector(".calib-live-columns > .calib-guide") as HTMLElement;
    expect(stage.querySelector(".calib-picture img")).not.toBeNull();
    expect(Array.from(stage.querySelectorAll("button")).map((each) => each.textContent)).toEqual(["Stop and keep", "Discard"]);
    // The buttons come straight after the picture, and nothing of the long list of measures is in their column.
    expect(stage.querySelector(".calib-preview")?.nextElementSibling).toBe(button("Stop and keep").parentElement);
    expect(guide.querySelector("button")).toBeNull();
    expect(stage.querySelector(".calib-measures")).toBeNull();
    expect(stage.compareDocumentPosition(guide) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("says beside the buttons, in the same column, why a take could not be ended", async () => {
    const { backend } = await renderRecording();
    backend.stop.mockRejectedValueOnce(new SettingsHttpError("the recorder is busy", 409));
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(document.querySelector(".calib-stage [role='alert']")?.textContent).toBe("Not stopped: the recorder is busy");
  });

  it("gives the picture's box the picture's own shape, and none where the backend sent no size", async () => {
    const { backend } = await renderRecording();
    const box = () => document.querySelector(".calib-picture") as HTMLElement;
    // The fixture's picture is 640 by 480.
    expect(Number(box().style.getPropertyValue("--calib-aspect"))).toBeCloseTo(640 / 480);
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, preview: { jpeg: "Zm9v", width: 1920, height: 1080 } };
    await settle(RECORDER_POLL_MS);
    expect(Number(box().style.getPropertyValue("--calib-aspect"))).toBeCloseTo(16 / 9);
    for (const preview of [null, { jpeg: "Zm9v", width: 0, height: 480 }]) {
      backend.recording = { ...CAMERA_RECORDING_FIXTURE, preview };
      await settle(RECORDER_POLL_MS);
      expect(box().style.getPropertyValue("--calib-aspect")).toBe("");
    }
  });

  it("pins that column where the dialog scrolls, and draws the picture no taller than the window leaves room for", async () => {
    const remove = withStylesheet();
    try {
      await renderRecording();
      const stage = getComputedStyle(document.querySelector(".calib-stage") as HTMLElement);
      expect([stage.position, stage.top]).toEqual(["sticky", "0px"]);
      // The rule that bounds the picture's height by the window's, through the picture's own shape.
      expect(stylesheet).toMatch(/\.calib-picture \{[^}]*width: min\(100%, calc\(var\(--calib-room\) \* var\(--calib-aspect, 1\.7778\)\)\);/);
      expect(stylesheet).toMatch(/\.calib-live \{[^}]*--calib-room: max\(180px, calc\(94vh - 340px\)\);/);
    } finally {
      remove();
    }
  });
});

describe("ending the take", () => {
  it("stops and keeps the take, then hands its path on exactly once", async () => {
    const { backend, props, rerender } = await renderRecording();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(backend.stop).toHaveBeenCalledWith("tok");
    expect(props.onSaved).toHaveBeenCalledTimes(1);
    expect(props.onSaved).toHaveBeenCalledWith(SAVED_TAKE);
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true], [false]]);
    expect(screen.getByRole("status").textContent).toBe(`Take saved: ${SAVED_TAKE}`);
    expect(screen.queryByRole("button")).toBeNull();
    // Neither time, nor a dialog that renders again and passes a new function as it does, hands it on twice.
    const polled = backend.poll.mock.calls.length;
    await settle(5 * RECORDER_POLL_MS);
    rerender(<CalibrationRecorder {...props} instructions={["Keep the board still."]} onSaved={(take) => props.onSaved(take)} />);
    await settle();
    rerender(<CalibrationRecorder {...props} onSaved={(take) => props.onSaved(take)} />);
    await settle();
    expect(props.onSaved).toHaveBeenCalledTimes(1);
    expect(backend.poll).toHaveBeenCalledTimes(polled);
  });

  it("hands on a take that another browser stopped and kept", async () => {
    const { backend, props } = await renderRecording();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "stopping" };
    await settle(RECORDER_POLL_MS);
    // The backend does not say whether the other browser is keeping the take or discarding it, so neither is claimed.
    expect(document.querySelector(".calib-clock")?.textContent).toMatch(/^Ending · /);
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    // Nothing is left to stop or discard while the take is being ended.
    expect([button("Stop and keep").getAttribute("aria-disabled"), button("Discard").getAttribute("aria-disabled")]).toEqual(["true", "true"]);
    expect([button("Stop and keep").getAttribute("aria-busy"), button("Discard").getAttribute("aria-busy")]).toEqual(["false", "false"]);
    fireEvent.click(button("Discard"));
    fireEvent.click(button("Stop and keep"));
    expect(backend.cancel).not.toHaveBeenCalled();
    expect(backend.stop).not.toHaveBeenCalled();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: SAVED_TAKE };
    await settle(RECORDER_POLL_MS);
    expect(props.onSaved).toHaveBeenCalledTimes(1);
    expect(props.onSaved).toHaveBeenCalledWith(SAVED_TAKE);
    expect(backend.stop).not.toHaveBeenCalled();
  });

  it("does not let a poll sent before the stop put the take back to recording", async () => {
    const { backend, polls } = withHeldPolls(fakeRecorderBackend(CAMERA_RECORDING_FIXTURE));
    const { props } = await renderRecorder({}, backend);
    await act(async () => polls[0].answer(CAMERA_RECORDING_FIXTURE));
    // A poll is on its way when the take is stopped; it answers after the stop did, with the older picture.
    fireEvent.click(button("Stop and keep"));
    await settle();
    await act(async () => polls[1].answer(CAMERA_RECORDING_FIXTURE));
    await settle(5 * RECORDER_POLL_MS);
    expect(screen.getByRole("status").textContent).toBe(`Take saved: ${SAVED_TAKE}`);
    expect(props.onSaved).toHaveBeenCalledTimes(1);
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true], [false]]);
    expect(polls).toHaveLength(2);
  });

  it("discards the take, says so, and records again on request", async () => {
    const { backend, props } = await renderRecording();
    fireEvent.click(button("Discard"));
    await settle();
    expect(backend.cancel).toHaveBeenCalledWith("tok");
    expect(screen.getByRole("alert").textContent).toBe("The take was discarded.");
    expect(props.onSaved).not.toHaveBeenCalled();
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true], [false]]);
    expect(buttons()).toEqual(["Record again"]);
    fireEvent.click(button("Record again"));
    await settle();
    expect(backend.start).toHaveBeenCalledTimes(2);
    expect(backend.start).toHaveBeenLastCalledWith("tok", CAMERA_REQUEST);
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    expect(props.onRecordingChange).toHaveBeenLastCalledWith(true);
  });

  it("hands on, once, a take kept after an earlier one was discarded", async () => {
    const backend = fakeRecorderBackend();
    const { props } = await renderRecording({}, backend);
    fireEvent.click(button("Discard"));
    await settle();
    fireEvent.click(button("Record again"));
    await settle();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(props.onSaved).toHaveBeenCalledTimes(1);
    expect(props.onSaved).toHaveBeenCalledWith(SAVED_TAKE);
  });

  it("hands on a second kept take that it started itself after a first one was kept", async () => {
    const { backend, props, rerender } = await renderRecording();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(props.onSaved).toHaveBeenCalledTimes(1);
    // A kept take leaves no button to record again; one comes back when the recorder is given the other tool's
    // request, for which the kept take is not its own.
    rerender(<CalibrationRecorder {...props} request={GLOVE_REQUEST} />);
    await settle();
    fireEvent.click(button("Start recording"));
    await settle();
    expect(backend.start).toHaveBeenLastCalledWith("tok", GLOVE_REQUEST);
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(props.onSaved).toHaveBeenCalledTimes(2);
  });

  it("hands on a second kept take that it found being recorded after a first one was kept", async () => {
    const { backend, props, rerender } = await renderRecording();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(props.onSaved).toHaveBeenCalledTimes(1);
    // Another browser starts a take; the recorder looks again when its control token changes.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, elapsed_s: 3 };
    rerender(<CalibrationRecorder {...props} controlToken="tok-2" />);
    await settle();
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(backend.stop).toHaveBeenLastCalledWith("tok-2");
    expect(props.onSaved).toHaveBeenCalledTimes(2);
  });

  it("says a take is being discarded, not stopped, while its own discard is on its way", async () => {
    const backend = fakeRecorderBackend();
    backend.cancel.mockImplementation(() => new Promise(() => {}));
    await renderRecording({}, backend);
    fireEvent.click(button("Discard"));
    // The backend reports the same phase for a take being kept and one being thrown away.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "stopping" };
    await settle(RECORDER_POLL_MS);
    expect(buttons()).toEqual(["Stop and keep", "Discarding…"]);
    expect(document.querySelector(".calib-clock")?.textContent).toMatch(/^Discarding · /);
    expect([button("Stop and keep").getAttribute("aria-disabled"), button("Stop and keep").getAttribute("aria-busy")]).toEqual(["true", "false"]);
  });

  it("says a take is being stopped while its own stop is on its way", async () => {
    const backend = fakeRecorderBackend();
    backend.stop.mockImplementation(() => new Promise(() => {}));
    await renderRecording({}, backend);
    fireEvent.click(button("Stop and keep"));
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "stopping" };
    await settle(RECORDER_POLL_MS);
    expect(buttons()).toEqual(["Stopping…", "Discard"]);
    expect(document.querySelector(".calib-clock")?.textContent).toMatch(/^Stopping · /);
  });

  it("shows why the recorder did not keep the take, and offers to record again", async () => {
    const backend = fakeRecorderBackend();
    backend.stop.mockImplementation(async () => {
      backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "the take was rejected: camera_min_fps:head_cam" };
      return backend.recording;
    });
    const { props } = await renderRecording({}, backend);
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe("The take was not kept: the take was rejected: camera_min_fps:head_cam");
    expect(buttons()).toEqual(["Record again"]);
    expect(props.onSaved).not.toHaveBeenCalled();
    expect(props.onRecordingChange).toHaveBeenLastCalledWith(false);
  });

  it("says so when a kept take comes back without its path, and hands nothing on", async () => {
    const backend = fakeRecorderBackend();
    backend.stop.mockImplementation(async () => (backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: null }));
    const { props } = await renderRecording({}, backend);
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe("The take was kept, but the backend did not say where.");
    expect(props.onSaved).not.toHaveBeenCalled();
    expect(buttons()).toEqual(["Record again"]);
  });

  it("keeps the take recording and says why when it could not be stopped or discarded", async () => {
    const backend = fakeRecorderBackend();
    backend.stop.mockRejectedValueOnce(new SettingsHttpError("the recorder is busy", 409));
    backend.cancel.mockRejectedValueOnce(new SettingsHttpError("control token rejected", 403));
    const { props } = await renderRecording({}, backend);
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe("Not stopped: the recorder is busy");
    fireEvent.click(button("Discard"));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe("Not discarded: control token rejected");
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    expect(vi.mocked(props.onRecordingChange).mock.calls).toEqual([[true]]);
  });

  it("keeps the buttons able to hold focus while the take is being stopped, and sends the stop once", async () => {
    const backend = fakeRecorderBackend();
    backend.stop.mockImplementation(() => new Promise(() => {}));
    await renderRecording({}, backend);
    const stop = button("Stop and keep");
    stop.focus();
    fireEvent.click(stop);
    expect(stop.textContent).toBe("Stopping…");
    expect([stop.disabled, stop.getAttribute("aria-busy"), stop.getAttribute("aria-disabled")]).toEqual([false, "true", "true"]);
    expect([button("Discard").disabled, button("Discard").getAttribute("aria-disabled")]).toEqual([false, "true"]);
    expect(document.activeElement).toBe(stop);
    fireEvent.click(stop);
    fireEvent.click(button("Discard"));
    expect(backend.stop).toHaveBeenCalledTimes(1);
    expect(backend.cancel).not.toHaveBeenCalled();
  });
});

describe("the take keys", () => {
  /** Press one key once, the way the keyboard does: on whatever has focus. */
  const once = (key: string, init: KeyboardEventInit = {}) => fireEvent.keyDown(document.activeElement ?? document.body, { key, ...init });
  /** Use a key as an operator does: S twice in quick succession, which is how a start is made; W and A once. */
  const press = (key: string, init: KeyboardEventInit = {}) => {
    once(key, init);
    if (key === "s") once(key, init);
  };
  /** How often the backend was asked to start, stop and discard. */
  const asked = (backend: ReturnType<typeof fakeRecorderBackend>) => [backend.start.mock.calls.length, backend.stop.mock.calls.length, backend.cancel.mock.calls.length];
  /** The keys drawn on the page, each with the button it comes straight after. */
  const keysBeside = () => Array.from(document.querySelectorAll("kbd.take-key")).map((key) => [key.previousElementSibling?.textContent, key.textContent]);
  /** The standing line that says the start key takes two presses; null where it is not shown. */
  const twice = () => screen.queryByText("Press S twice to start");

  it("shows S beside Start recording, and W and A beside Stop and keep and Discard", async () => {
    await renderRecorder();
    expect(keysBeside()).toEqual([["Start recording", "s"]]);
    // The key's two presses are said in words straight after it.
    expect(twice()?.previousElementSibling?.textContent).toBe("s");
    expect(button("Start recording").getAttribute("aria-keyshortcuts")).toBe("s");
    fireEvent.click(button("Start recording"));
    await settle();
    expect(keysBeside()).toEqual([
      ["Stop and keep", "w"],
      ["Discard", "a"],
    ]);
    // No start key is shown while the take records, so nothing is said about one.
    expect(twice()).toBeNull();
    expect([button("Stop and keep").getAttribute("aria-keyshortcuts"), button("Discard").getAttribute("aria-keyshortcuts")]).toEqual(["w", "a"]);
    // A key adds nothing to its button's name.
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
  });

  it("starts nothing on one press of S, says at the button that a second press starts, and starts on that press", async () => {
    const { backend } = await renderRecorder();
    const again = () => screen.queryByText("Press S again to start");
    once("s");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
    // Said straight after the key beside Start recording, where the operator is looking.
    expect(again()?.previousElementSibling?.textContent).toBe("s");
    // It takes the standing line's place, so nothing beside the button moves.
    expect(twice()).toBeNull();
    expect(again()?.getAttribute("role")).toBe("status");
    once("s");
    await settle();
    expect(asked(backend)).toEqual([1, 0, 0]);
    expect(again()).toBeNull();
  });

  it("starts nothing when the second press comes too late, or is only the key held down", async () => {
    const { backend } = await renderRecorder();
    once("s");
    await settle(SECOND_PRESS_MS);
    expect(screen.queryByText("Press S again to start")).toBeNull();
    once("s");
    for (let n = 0; n < 4; n += 1) once("s", { repeat: true });
    await settle(SECOND_PRESS_MS);
    expect(asked(backend)).toEqual([0, 0, 0]);
  });

  it("forgets a first press when Start recording is held in between: by a start already on its way, or by the tool's question", async () => {
    // A click starts the take while a first press waits: the second press must not find a start to make.
    const backend = fakeRecorderBackend();
    let answer: (recording: CalibrationRecording) => void = () => undefined;
    backend.start.mockImplementationOnce(() => new Promise<CalibrationRecording>((resolve) => (answer = resolve)));
    const { rerender, props } = await renderRecorder({}, backend);
    once("s");
    fireEvent.click(button("Start recording"));
    expect(screen.queryByText("Press S again to start")).toBeNull();
    once("s");
    await act(async () => answer({ ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "the take held no board" }));
    // The start came to nothing and Record again is offered: the press made meanwhile was not kept for it.
    expect(asked(backend)).toEqual([1, 0, 0]);
    once("s");
    expect(screen.getByText("Press S again to start")).toBeTruthy();
    // The tool asks a question of its own between the two presses: the first is forgotten with the question.
    rerender(<CalibrationRecorder {...props} keysHeld />);
    expect(screen.queryByText("Press S again to start")).toBeNull();
    rerender(<CalibrationRecorder {...props} keysHeld={false} />);
    once("s");
    await settle();
    expect(asked(backend)).toEqual([1, 0, 0]);
  });

  it("starts on one click of Start recording, as before", async () => {
    const { backend } = await renderRecorder();
    fireEvent.click(button("Start recording"));
    await settle();
    expect(asked(backend)).toEqual([1, 0, 0]);
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
  });

  it("starts the take on S before one is recorded, where W and A have no button and do nothing", async () => {
    const { backend } = await renderRecorder();
    press("w");
    press("a");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
    press("s");
    await settle();
    expect(backend.start).toHaveBeenCalledWith("tok", CAMERA_REQUEST);
    expect(asked(backend)).toEqual([1, 0, 0]);
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
  });

  it("stops and keeps the take on W while it records, where S has no button and does nothing", async () => {
    const { backend, props } = await renderRecording();
    press("s");
    await settle();
    expect(asked(backend)).toEqual([1, 0, 0]);
    press("w");
    await settle();
    expect(asked(backend)).toEqual([1, 1, 0]);
    expect(props.onSaved).toHaveBeenCalledWith(SAVED_TAKE);
  });

  it("discards the take on A while it records, and records again on S", async () => {
    const { backend, props } = await renderRecording();
    press("a");
    await settle();
    expect(asked(backend)).toEqual([1, 0, 1]);
    expect(screen.getByRole("alert").textContent).toBe("The take was discarded.");
    expect(props.onSaved).not.toHaveBeenCalled();
    expect(keysBeside()).toEqual([["Record again", "s"]]);
    expect(twice()?.previousElementSibling?.textContent).toBe("s");
    press("s");
    await settle();
    expect(asked(backend)).toEqual([2, 0, 1]);
  });

  it("does nothing on any key once the take is saved and handed on", async () => {
    const { backend } = await renderRecording();
    press("w");
    await settle();
    expect(screen.queryByRole("button")).toBeNull();
    for (const key of ["s", "w", "a"]) press(key);
    await settle();
    expect(asked(backend)).toEqual([1, 1, 0]);
  });

  it("does nothing on any key while a take the dialog knows of is still to be read", async () => {
    const { backend } = withHeldPolls();
    await renderRecorder({ takeInProgress: true }, backend);
    expect(screen.getByRole("status").textContent).toBe("Reading the take that is being recorded…");
    for (const key of ["s", "w", "a"]) press(key);
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
  });

  it("sends a start once however often S is pressed while it is on its way", async () => {
    const backend = fakeRecorderBackend();
    backend.start.mockImplementation(() => new Promise(() => {}));
    await renderRecorder({}, backend);
    press("s");
    press("s");
    fireEvent.click(button("Starting…"));
    expect(backend.start).toHaveBeenCalledTimes(1);
  });

  it("sends one end however the keys are pressed while it is on its way, as the held buttons do", async () => {
    const backend = fakeRecorderBackend();
    await renderRecording({}, backend);
    backend.stop.mockImplementation(() => new Promise(() => {}));
    press("w");
    press("w");
    press("a");
    expect(asked(backend)).toEqual([1, 1, 0]);
  });

  it("ends nothing from the keys while another browser is already ending the take", async () => {
    const { backend } = await renderRecording();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "stopping" };
    await settle(RECORDER_POLL_MS);
    press("w");
    press("a");
    expect(asked(backend)).toEqual([1, 0, 0]);
  });

  it("presses nothing from the keys while the tool around it is asking a question of its own, and leaves the buttons as they are", async () => {
    // Before a take: S starts nothing while the tool asks.
    const before = await renderRecorder({ keysHeld: true });
    press("s");
    await settle();
    expect(asked(before.backend)).toEqual([0, 0, 0]);
    cleanup();
    // While a take records: neither W nor A ends it under the question; the buttons still do.
    const { backend, rerender, props } = await renderRecording();
    rerender(<CalibrationRecorder {...props} keysHeld />);
    press("w");
    press("a");
    await settle();
    expect(asked(backend)).toEqual([1, 0, 0]);
    expect([button("Stop and keep").getAttribute("aria-disabled"), button("Discard").getAttribute("aria-disabled")]).toEqual(["false", "false"]);
    // The question answered, the keys are the buttons' again.
    rerender(<CalibrationRecorder {...props} keysHeld={false} />);
    press("a");
    await settle();
    expect(asked(backend)).toEqual([1, 0, 1]);
  });

  it("takes no key typed into a text field, pressed with a modifier, or repeated by a held key", async () => {
    const field = document.createElement("input");
    document.body.appendChild(field);
    const { backend } = await renderRecorder();
    field.focus();
    press("s");
    field.remove();
    for (const held of [{ ctrlKey: true }, { metaKey: true }, { altKey: true }, { shiftKey: true }, { repeat: true }]) press("s", held);
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
  });

  it("takes no key while the 3D view owns the keyboard", async () => {
    const view = document.createElement("iframe");
    document.body.appendChild(view);
    const { backend } = await renderRecorder();
    view.focus();
    press("s");
    view.remove();
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
  });

  it("takes the keys with focus on its own sound checkbox", async () => {
    const { backend } = await renderRecorder();
    screen.getByRole("checkbox").focus();
    press("s");
    await settle();
    expect(asked(backend)).toEqual([1, 0, 0]);
  });

  it("keeps each key from a listener the page added for the same key", async () => {
    const page = vi.fn();
    window.addEventListener("keydown", page);
    const { backend } = await renderRecorder();
    for (const key of ["s", "s", "w", "a"]) fireEvent.keyDown(window, { key });
    await settle();
    for (const key of ["s", "w", "a"]) press(key);
    await settle();
    window.removeEventListener("keydown", page);
    expect(page).not.toHaveBeenCalled();
    // One take was started, and then stopped: each press acted once, here.
    expect(asked(backend)).toEqual([1, 1, 0]);
  });
});

describe("a take that holds the recorder", () => {
  const WAITS = "an interrupted take is waiting; recover or discard it on the recording page first";
  /** The page's takes and commands around the recorder, as the page provides them around a tool. */
  function pageWith(takes: PendingTake[], overrides: Partial<Pick<PendingTakeControls, "lastResult" | "blockedReason">> = {}) {
    const ok: RecordingCommandResult = { outcome: "ok", reason: null };
    return { takes, lastResult: null, blockedReason: null, recover: vi.fn(async (_take: PendingTake) => ok), discard: vi.fn(async (_take: PendingTake) => ok), ...overrides };
  }
  /** The recorder inside a page that hands it those takes. */
  async function renderInPage(page: PendingTakeControls, backend = fakeRecorderBackend()) {
    const props = { request: CAMERA_REQUEST, controlToken: "tok", instructions: [], onSaved: vi.fn(), onRecordingChange: vi.fn(), backend };
    const tree = (controls: PendingTakeControls) => (
      <PendingTakesContext.Provider value={controls}>
        <CalibrationRecorder {...props} />
      </PendingTakesContext.Provider>
    );
    const utils = render(tree(page));
    await settle();
    return { backend, show: (next: PendingTakeControls) => utils.rerender(tree(next)) };
  }
  const waitingTake = () => screen.queryByRole("region", { name: "Take holding the recorder" });

  it("shows the take that would have a start refused, with the page's buttons for it, beside Start recording", async () => {
    await renderInPage(pageWith([pendingTake()]));
    expect(within(waitingTake() as HTMLElement).getByRole("heading").textContent).toMatch(/^Take 1 was interrupted and is waiting/);
    expect(buttons()).toEqual(["Discard take 1", "Start recording"]);
  });

  it("shows nothing of it without a page around, where no take holds the recorder, and for takes that hold nothing", async () => {
    await renderRecorder();
    expect(waitingTake()).toBeNull();
    cleanup();
    await renderInPage(pageWith([]));
    expect(waitingTake()).toBeNull();
    cleanup();
    await renderInPage(pageWith([rejectedDataTake(), earlierTake()]));
    expect(waitingTake()).toBeNull();
    expect(buttons()).toEqual(["Start recording"]);
  });

  it("clears the way from the tool: the refused start, the discard through the page's command, and a start that then works", async () => {
    const backend = fakeRecorderBackend();
    backend.start.mockRejectedValueOnce(new SettingsHttpError(WAITS, 409));
    const page = pageWith([pendingTake()], { lastResult: takeResult("interrupted") });
    const { show } = await renderInPage(page, backend);
    fireEvent.click(button("Start recording"));
    await settle();
    // The refusal sends the operator to the recording page; the same two buttons are right here.
    expect(screen.getByText(`Not started: ${WAITS}`)).toBeTruthy();
    fireEvent.click(button("Discard take 1"));
    fireEvent.click(within(screen.getByRole("alertdialog", { name: "Discard take 1?" })).getByRole("button", { name: "Discard take 1" }));
    expect(page.discard).toHaveBeenCalledWith(page.takes[0]);
    await settle();
    // The page's next snapshot has the take gone; the tool says what became of it and starts its own.
    show({ ...page, takes: [], lastResult: takeResult("discarded") });
    expect(within(waitingTake() as HTMLElement).getByRole("heading").textContent).toMatch(/^Take 1 discarded/);
    fireEvent.click(button("Start recording"));
    await settle();
    expect(backend.start).toHaveBeenCalledTimes(2);
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    // While the tool's own take records, nothing is said of takes that wait.
    expect(waitingTake()).toBeNull();
  });

  it("shows it again once the tool's own take was interrupted, where Record again is offered", async () => {
    const page = pageWith([]);
    const { backend, show } = await renderInPage(page);
    fireEvent.click(button("Start recording"));
    await settle();
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "the take was interrupted and waits unfinished; recover or discard it on the recording page to go on" };
    show({ ...page, takes: [pendingTake()], lastResult: takeResult("interrupted") });
    await settle(RECORDER_POLL_MS);
    expect(screen.getByText(/^The take was not kept: the take was interrupted and waits unfinished/)).toBeTruthy();
    expect(buttons()).toEqual(["Discard take 1", "Record again"]);
  });

  it("starts no take of its own, by key or by button, while a Recover it sent for the waiting take is on its way", async () => {
    const sealed = pendingTake({ phase: "SEALED", recoverable: true, recoverNote: "Recover runs the checks on this take and finishes it." });
    const page = pageWith([sealed]);
    let answer: (reply: RecordingCommandResult) => void = () => undefined;
    page.recover.mockImplementation(() => new Promise<RecordingCommandResult>((resolve) => (answer = resolve)));
    const { backend } = await renderInPage(page);
    fireEvent.click(button("Recover take 1"));
    // The recorder is busy with that take: Start is held, as the page holds every other action meanwhile.
    expect(button("Start recording").getAttribute("aria-disabled")).toBe("true");
    fireEvent.keyDown(document.body, { key: "s" });
    fireEvent.keyDown(document.body, { key: "s" });
    fireEvent.click(button("Start recording"));
    await settle();
    expect(backend.start).not.toHaveBeenCalled();
    // Answered, the start is the tool's again.
    await act(async () => answer({ outcome: "ok", reason: null }));
    expect(button("Start recording").getAttribute("aria-disabled")).toBe("false");
    fireEvent.click(button("Start recording"));
    await settle();
    expect(backend.start).toHaveBeenCalledTimes(1);
  });

  it("gives the take keys to nothing while the discard question is open, and Escape there keeps the take", async () => {
    const page = pageWith([pendingTake()]);
    const { backend } = await renderInPage(page);
    fireEvent.click(button("Discard take 1"));
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "s" });
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "s" });
    await settle();
    expect(backend.start).not.toHaveBeenCalled();
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "Escape" });
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(page.discard).not.toHaveBeenCalled();
    // With the question answered, S is Start recording's again.
    fireEvent.keyDown(document.body, { key: "s" });
    fireEvent.keyDown(document.body, { key: "s" });
    await settle();
    expect(backend.start).toHaveBeenCalledTimes(1);
  });
});

describe("the take's cues", () => {
  /** A browser with a voice; what it was asked to say is returned as it is said. */
  function withVoice() {
    const said: string[] = [];
    vi.stubGlobal("speechSynthesis", { getVoices: () => [{}], cancel: vi.fn(), speak: (utterance: { text: string }) => said.push(utterance.text) });
    vi.stubGlobal(
      "SpeechSynthesisUtterance",
      class {
        text: string;
        constructor(text: string) {
          this.text = text;
        }
      },
    );
    return said;
  }
  const cues = () => screen.getByRole("checkbox", { name: "Make a sound when a take starts, is kept or is discarded" }) as HTMLInputElement;

  it("says that a take started and that it was kept, each once", async () => {
    const said = withVoice();
    await renderRecorder();
    expect(said).toEqual([]);
    fireEvent.click(button("Start recording"));
    await settle();
    expect(said).toEqual(["Recording"]);
    // Following the take says nothing more.
    await settle(5 * RECORDER_POLL_MS);
    expect(said).toEqual(["Recording"]);
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(said).toEqual(["Recording", "Take kept"]);
    await settle(5 * RECORDER_POLL_MS);
    expect(said).toEqual(["Recording", "Take kept"]);
  });

  it("says that a take was discarded, and each take's turns again when another is recorded", async () => {
    const said = withVoice();
    await renderRecording();
    fireEvent.click(button("Discard"));
    await settle();
    expect(said).toEqual(["Recording", "Take discarded"]);
    fireEvent.click(button("Record again"));
    await settle();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(said).toEqual(["Recording", "Take discarded", "Recording", "Take kept"]);
  });

  it("does not say a take found being recorded has started, and does say how it ended", async () => {
    const said = withVoice();
    const backend = fakeRecorderBackend(CAMERA_RECORDING_FIXTURE);
    await renderRecorder({}, backend);
    expect(buttons()).toEqual(["Stop and keep", "Discard"]);
    expect(said).toEqual([]);
    // Kept from another browser: the poll is what says so here.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "saved", take: SAVED_TAKE };
    await settle(RECORDER_POLL_MS);
    expect(said).toEqual(["Take kept"]);
  });

  it("says nothing of a take that was neither kept nor discarded, nor of one a refused start never began", async () => {
    const said = withVoice();
    const backend = fakeRecorderBackend();
    backend.start.mockRejectedValueOnce(new SettingsHttpError("station setup holds a take", 409));
    await renderRecorder({}, backend);
    fireEvent.click(button("Start recording"));
    await settle();
    expect(said).toEqual([]);
    fireEvent.click(button("Start recording"));
    await settle();
    // The recorder gave the take up for its own reason, which is on the page: no cue claims it was discarded.
    backend.recording = { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "the disk is full" };
    await settle(RECORDER_POLL_MS);
    expect(screen.getByRole("alert").textContent).toBe("The take was not kept: the disk is full");
    expect(said).toEqual(["Recording"]);
  });

  it("is silent once the operator switched the cues off, and keeps that choice for the next time the tool is opened", async () => {
    const said = withVoice();
    const { unmount } = await renderRecorder();
    expect(cues().checked).toBe(true);
    fireEvent.click(cues());
    expect(cues().checked).toBe(false);
    fireEvent.click(button("Start recording"));
    await settle();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(said).toEqual([]);
    unmount();
    await renderRecorder();
    expect(cues().checked).toBe(false);
    // Switched on again, the next take is heard.
    fireEvent.click(cues());
    fireEvent.click(button("Start recording"));
    await settle();
    expect(said).toEqual(["Recording"]);
  });

  it("offers the choice before, during and after a take", async () => {
    await renderRecorder();
    expect(cues()).toBeTruthy();
    fireEvent.click(button("Start recording"));
    await settle();
    expect(cues()).toBeTruthy();
    fireEvent.click(button("Stop and keep"));
    await settle();
    expect(cues()).toBeTruthy();
  });
});

describe("the live check of the installed head-camera calibration", () => {
  /** The check over a fake backend. */
  async function renderCheck(overrides: Partial<CalibrationCheckProps> = {}, backend = fakeCheckBackend()) {
    const props: CalibrationCheckProps = { board: BOARD_FIXTURE, controlToken: "tok", backend, ...overrides };
    const utils = render(<CalibrationCheck {...props} />);
    await settle();
    return { ...utils, backend };
  }
  /** A check that is running, with what the next polls answer. */
  async function renderChecking(found: Partial<LiveCheckRecord> | null = {}, status: Partial<LiveCheckStatus> = {}) {
    const backend = fakeCheckBackend();
    const rendered = await renderCheck({}, backend);
    fireEvent.click(button("Start check"));
    await settle();
    backend.state.status = { ...CHECK_FIXTURE, preview: { jpeg: "AAAA", width: 640, height: 480 }, check: found === null ? null : { ...CHECK_RECORD_FIXTURE, ...found }, ...status };
    await settle(CHECK_POLL_MS);
    return rendered;
  }
  const lead = () => screen.getByRole("status");

  it("says before it starts what it does and that nothing is solved or recorded, and starts with the board on the form", async () => {
    const { backend } = await renderCheck();
    expect(screen.getByText(/^Checks the installed head camera calibration against the live picture, without solving or recording anything\./)).toBeTruthy();
    expect(screen.queryByRole("status")).toBeNull();
    fireEvent.click(button("Start check"));
    await settle();
    expect(backend.start).toHaveBeenCalledWith("tok", { board: BOARD_FIXTURE });
    // From then on it says what the backend says it reads, and that it writes nothing.
    expect(screen.getByText("The check reads the installed head_camera_intrinsics.json and head_camera_extrinsics.json. It records nothing and changes no file.")).toBeTruthy();
    expect(lead().textContent).toBe("Waiting for the first picture.");
    expect(buttons()).toEqual(["Stop check"]);
  });

  it("reports the error in pixels as it goes, the figures a verdict takes, and the verdict in the solve's grades", async () => {
    await renderChecking();
    expect(lead().textContent).toBe("Enough has been seen: the verdict is below. Go on moving to keep watching it, or stop the check.");
    expect(lead().className).toContain("calib-lead--ready");
    // The rows of the list that are measures: a graded figure's limits are rows under it.
    expect(measures("Error of the prediction").filter(([name]) => name !== undefined)).toEqual([
      ["This picture", "0.62 px", null],
      ["Over the check", "0.71 px", null],
      ["Largest", "1.34 px", null],
      ["Views with the head moved", "24 of 10", 1],
      ["Head turned", "41.5 of at least 15°", 1],
      ["Board appears to move", "1.2 mm", null],
      ["Board pose fits the picture to", "0.21 px", null],
      ["Camera appears to sit off by", "0.8 mm", null],
      ["Camera lag appears off by", "2 ms", null],
    ]);
    // Each graded figure has the grade's two limits under it.
    const limits = Array.from(within(screen.getByRole("region", { name: "Error of the prediction" })).getAllByRole("list")).flatMap((list) => (list.className === "calib-measure-parts" ? [within(list).getAllByRole("listitem").map((item) => item.textContent)] : []));
    expect(limits).toEqual([
      ["Excellent under 5 mm", "Needs repeating over 10 mm"],
      ["Excellent under 1 px", "Needs repeating over 2 px"],
      ["Excellent under 5 mm", "Needs repeating over 10 mm"],
      ["Excellent under 10 ms", "Needs repeating over 20 ms"],
    ]);
    expect(screen.getByText("Verdict: Excellent. Graded on how far the board appears to move, the camera place and lag that implies, and how well the board's poses fit, each against a solve's own limit.")).toBeTruthy();
    expect((screen.getByRole("img") as HTMLImageElement).alt).toBe("Live picture, with the board's corners as seen and as predicted from the head pose");
    expect(screen.getByText("Dots are the corners seen. Rings are where the head pose and the installed calibration say they should be.")).toBeTruthy();
  });

  it("names a calibration that is off as needing repeating, and gives no verdict before the head has moved enough", async () => {
    await renderChecking({ verdict: "bad", rms_px: 14.2, board_wander_m: 0.016 });
    expect(screen.getByText("Verdict: Needs repeating. Graded on how far the board appears to move, the camera place and lag that implies, and how well the board's poses fit, each against a solve's own limit.")).toBeTruthy();
    // Having seen enough is not shown as good news when what was seen is a calibration that is off.
    expect(lead().className).toContain("calib-lead--warning");
    cleanup();
    await renderChecking({ enough: false, verdict: null, views: 3, head_turn_deg: 6, hints: ["Turn and tilt your head, and step to the side, keeping the board in view. The board must not move."] });
    expect(screen.getByText("No verdict yet: it takes views from a head that has moved.")).toBeTruthy();
    expect(lead().className).toContain("calib-lead--go");
    expect(measures("Error of the prediction").slice(3, 5)).toEqual([
      ["Views with the head moved", "3 of 10", 0.3],
      ["Head turned", "6 of at least 15°", 0.4],
    ]);
  });

  it("says in the backend's words why enough views still give no verdict, and goes on showing the pixel error", async () => {
    const reason = "No verdict yet: your head has turned about one axis only, so the camera's place along that axis is not tested.";
    const todo = "Nod and tilt your head as well as turning it, keeping the board in view. The board must not move.";
    await renderChecking({ enough: false, verdict: null, no_verdict: reason, hints: [todo], rms_px: 9.8, camera_offset_m: null, camera_lag_off_s: null });
    expect(screen.getByText(reason)).toBeTruthy();
    expect(screen.queryByText(/^Verdict:/)).toBeNull();
    // What to do is the lead, and the error measured so far is still there to be read.
    expect(lead().textContent).toBe(todo);
    expect(lead().className).toContain("calib-lead--go");
    expect(measures("Error of the prediction")[1]).toEqual(["Over the check", "9.8 px", null]);
    // Nothing is implied of the camera's place or lag yet, so neither is shown.
    expect(measures("Error of the prediction").map(([name]) => name)).not.toContain("Camera appears to sit off by");
  });

  it("shows the camera place and lag the board's wander implies, and what the backend says beside a verdict", async () => {
    const untested = "The camera's lag is not tested yet: it shows only in pictures taken while your head moves. Keep moving slowly with the board in view to test it.";
    await renderChecking({ verdict: "acceptable", camera_offset_m: 0.0098, camera_lag_off_s: null, notes: [untested] });
    expect(measures("Error of the prediction").find(([name]) => name === "Camera appears to sit off by")).toEqual(["Camera appears to sit off by", "9.8 mm", null]);
    expect(measures("Error of the prediction").map(([name]) => name)).not.toContain("Camera lag appears off by");
    expect(screen.getByText(untested)).toBeTruthy();
    cleanup();
    // A lag is shown by how far it is off, whichever way.
    await renderChecking({ verdict: "bad", camera_lag_off_s: -0.031 });
    expect(measures("Error of the prediction").find(([name]) => name === "Camera lag appears off by")).toEqual(["Camera lag appears off by", "31 ms", null]);
  });

  it("shows how far the board's place is fixed while it is being fixed", async () => {
    await renderChecking({ phase: "fixing", fixing: { views: 2, views_needed: 5 }, error_px: null, rms_px: null, worst_px: null, views: 0, camera_offset_m: null, camera_lag_off_s: null, board_wander_m: null, pose_fit_px: null, enough: false, verdict: null, hints: ["Keep the board in view and still while the check fixes where it stands."] });
    expect(lead().textContent).toBe("Keep the board in view and still while the check fixes where it stands.");
    expect(measures("Error of the prediction")).toEqual([["Views to fix where the board stands", "2 of 5", 0.4]]);
  });

  it("says why a picture cannot be judged, in the backend's sentence, as the first thing", async () => {
    await renderChecking({ judged: false, cannot_judge: "The headset has lost its position: look around the room until it finds it again. The check starts over from where the board stands then.", restarts: 2 });
    expect(lead().textContent).toMatch(/^The headset has lost its position/);
    expect(lead().className).toContain("calib-lead--stop");
    expect(screen.getByText("The check started over 2 times: the headset lost or changed its position.")).toBeTruthy();
    cleanup();
    await renderChecking({ judged: false, cannot_judge: "The board is not found in the picture: point the camera at it, and move slowly.", restarts: 1 });
    expect(lead().textContent).toBe("The board is not found in the picture: point the camera at it, and move slowly.");
    expect(screen.getByText("The check started over once: the headset lost or changed its position.")).toBeTruthy();
  });

  it("says there is nothing to judge without a live picture, and which matrix it uses for a corrected camera", async () => {
    await renderChecking(null, { available: false, unavailable_reason: "there is no live picture from this camera", preview: null });
    expect(lead().textContent).toBe("Nothing to judge: there is no live picture from this camera.");
    expect(lead().className).toContain("calib-lead--warning");
    expect(screen.getByText("No live picture")).toBeTruthy();
    cleanup();
    // A picture of another size than the calibration describes is shown as it came, with no caption of marks that are not drawn.
    const otherSize = "this camera sends a 1280x720 picture, and the installed calibration is for 640x480, so it cannot be checked on this picture: set the camera's picture mode back, or calibrate again";
    await renderChecking(null, { available: false, unavailable_reason: otherSize });
    expect(lead().textContent).toBe(`Nothing to judge: ${otherSize}.`);
    expect(screen.getByRole("img")).toBeTruthy();
    expect(screen.queryByText(/^Dots are the corners seen/)).toBeNull();
    cleanup();
    await renderChecking({}, { corrected: true });
    expect(screen.getByText(/^Dots are the corners seen/)).toBeTruthy();
    expect(screen.getByText("This camera's video is corrected in this run, so the corrected camera's matrix is used.")).toBeTruthy();
  });

  it("stops from the same button, keeps keyboard focus on it, and says again what the check did not do", async () => {
    const { backend } = await renderChecking();
    const stop = button("Stop check");
    stop.focus();
    fireEvent.click(stop);
    await settle();
    expect(backend.stop).toHaveBeenCalledWith("tok");
    expect(document.activeElement).toBe(button("Start check"));
    expect(screen.queryByRole("status")).toBeNull();
    expect(screen.getByText(CHECK_FIXTURE.note)).toBeTruthy();
    // Stopped, it is not asked about any more.
    const polls = backend.poll.mock.calls.length;
    await settle(3 * CHECK_POLL_MS);
    expect(backend.poll).toHaveBeenCalledTimes(polls);
  });

  it("asks again only after each answer, and stops the check when the tool moves on", async () => {
    const backend = fakeCheckBackend();
    let answer: (status: LiveCheckStatus) => void = () => {};
    backend.poll = vi.fn(() => new Promise<LiveCheckStatus>((resolve) => (answer = resolve)));
    const { unmount } = await renderCheck({}, backend);
    fireEvent.click(button("Start check"));
    await settle(CHECK_POLL_MS);
    await settle(5 * CHECK_POLL_MS);
    expect(backend.poll).toHaveBeenCalledTimes(1);
    await act(async () => answer(CHECK_FIXTURE));
    await settle(CHECK_POLL_MS);
    expect(backend.poll).toHaveBeenCalledTimes(2);
    unmount();
    expect(backend.stop).toHaveBeenCalledWith("tok");
  });

  it("holds the start, with the reason, while the board cannot exist or the check has nothing to check", async () => {
    const { backend } = await renderCheck({ board: null });
    expect(button("Start check").getAttribute("aria-disabled")).toBe("true");
    expect(screen.getByText("Describe the board as printed first.")).toBeTruthy();
    fireEvent.click(button("Start check"));
    await settle();
    expect(backend.start).not.toHaveBeenCalled();
    cleanup();
    await renderCheck({ unavailable: "Install the head camera's intrinsics and its position on the headset first." }, backend);
    expect(screen.getByText("Install the head camera's intrinsics and its position on the headset first.")).toBeTruthy();
    fireEvent.click(button("Start check"));
    await settle();
    expect(backend.start).not.toHaveBeenCalled();
  });

  it("shows the backend's reason for a refused start and stays ready to start", async () => {
    const backend = fakeCheckBackend();
    backend.start = vi.fn(async () => {
      throw new SettingsHttpError("the backend holds no live picture of this camera, so its calibration cannot be checked live: a camera that reaches the page over LiveKit is seen by the backend only while a take records", 409);
    });
    await renderCheck({}, backend);
    fireEvent.click(button("Start check"));
    await settle();
    expect(screen.getByRole("alert").textContent).toMatch(/^Not started: the backend holds no live picture of this camera/);
    expect(buttons()).toEqual(["Start check"]);
  });

  it("says when a read failed without ending the check, and ends it when the backend no longer has it", async () => {
    const backend = fakeCheckBackend();
    backend.poll = vi.fn<typeof backend.poll>().mockResolvedValueOnce(CHECK_FIXTURE).mockRejectedValue(new SettingsHttpError("the backend did not answer in time"));
    await renderCheck({}, backend);
    fireEvent.click(button("Start check"));
    await settle();
    await settle(CHECK_POLL_MS);
    expect(screen.queryByRole("alert")).toBeNull();
    await settle(CHECK_POLL_MS);
    await settle();
    expect(screen.getByRole("alert").textContent).toBe("The check is not updating: the backend did not answer in time");
    // The check goes on being asked about: one read that failed ends nothing.
    expect(buttons()).toEqual(["Stop check"]);
    const polls = backend.poll.mock.calls.length;
    await settle(CHECK_POLL_MS);
    expect(backend.poll.mock.calls.length).toBeGreaterThan(polls);
  });

  it("stops following a check the backend no longer has, and says to start it again", async () => {
    const backend = fakeCheckBackend();
    backend.poll = vi.fn(async () => {
      throw new SettingsHttpError("no check is running", 404);
    });
    await renderCheck({}, backend);
    fireEvent.click(button("Start check"));
    await settle();
    await settle(CHECK_POLL_MS);
    await settle();
    expect(screen.getByRole("alert").textContent).toBe("Not started: the backend no longer has this check. Start it again");
    expect(buttons()).toEqual(["Start check"]);
  });

  it("says in the backend's words what became of a check the backend ended, and takes the words away at the next start", async () => {
    const backend = fakeCheckBackend();
    backend.poll = vi.fn(async () => {
      throw new SettingsHttpError("the check ended because a take started: the two never run together", 404);
    });
    await renderCheck({}, backend);
    fireEvent.click(button("Start check"));
    await settle();
    await settle(CHECK_POLL_MS);
    await settle();
    expect(screen.getByRole("alert").textContent).toBe("The check ended because a take started: the two never run together.");
    expect(buttons()).toEqual(["Start check"]);
    fireEvent.click(button("Start check"));
    await settle();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("says before the start that a camera in the video room is joined there for the check, and not of any other camera", async () => {
    await renderCheck();
    expect(screen.queryByText(CHECK_JOINS_ROOM)).toBeNull();
    cleanup();
    const backend = fakeCheckBackend(CHECK_IN_ROOM_FIXTURE);
    await renderCheck({ videoRoom: true }, backend);
    expect(CHECK_JOINS_ROOM).toBe(
      "This camera reaches the backend through the video room. While the check runs, the backend joins the room to see it, as it does for a take, and leaves when the check ends. A take that starts ends the check.",
    );
    expect(screen.getByText(CHECK_JOINS_ROOM)).toBeTruthy();
    fireEvent.click(button("Start check"));
    await settle();
    // While it runs the backend's own note says where it is, so the page's sentence gives way to it.
    expect(screen.queryByText(CHECK_JOINS_ROOM)).toBeNull();
    expect(screen.getByText(CHECK_IN_ROOM_FIXTURE.note)).toBeTruthy();
    // On its way into the room it says what it waits for, as a step under way and not as a fault.
    expect(lead().textContent).toBe("Joining the video room to see this camera.");
    expect(lead().className).toContain("calib-lead--go");
    backend.state.status = { ...CHECK_IN_ROOM_FIXTURE, waiting: "Pictures are arriving: waiting for the camera sender's clock to be matched to this computer's, so that each picture's time can be placed among the head poses." };
    await settle(CHECK_POLL_MS);
    expect(lead().textContent).toMatch(/^Pictures are arriving: waiting for the camera sender's clock/);
    // In the room and looking: the lead is the check's own again.
    backend.state.status = { ...CHECK_IN_ROOM_FIXTURE, waiting: null, check: CHECK_RECORD_FIXTURE };
    await settle(CHECK_POLL_MS);
    expect(lead().textContent).toBe(CHECK_RECORD_FIXTURE.hints[0]);
    // Stopped, the sentence is back for the next start.
    fireEvent.click(button("Stop check"));
    await settle();
    expect(screen.getByText(CHECK_JOINS_ROOM)).toBeTruthy();
  });
});
