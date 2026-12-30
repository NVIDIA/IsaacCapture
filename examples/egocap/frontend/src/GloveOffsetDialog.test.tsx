// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The controller–glove offset tool: what it needs before it starts, its steps from a recorded take to installed offsets, and when it will not close. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { missingCredentials } from "./calibrationApi";
import type { CalibrationRecorderProps } from "./CalibrationRecorder";
import { GLOVE_RECORDING_FIXTURE } from "./calibrationTestDoubles";
import type { CalibrationRecording } from "./calibrationTypes";
import { GLOVE_RECORDING_INSTRUCTIONS, GloveOffsetDialog, type GloveOffsetDialogProps } from "./GloveOffsetDialog";
import type { GloveOverview, GloveSession } from "./gloveOffsetApi";
import {
  BATCH_NOT_ENDED,
  GLOVE_OVERVIEW_FIXTURE,
  GLOVE_SESSION_FIXTURE,
  GLOVE_SESSION_FROM_INSTALLED,
  GLOVE_SESSION_ID,
  GLOVE_TAKE,
  HEADSET_CHANGED,
  NO_OFFSET_WORDS,
  SESSION_REPLACED,
  UNTRUSTED_OFFSETS_WARNING,
  fakeGloveBackend,
  outlastRenderSlice,
  stubObjectUrls,
} from "./gloveOffsetTestDoubles";
import { SettingsHttpError } from "./settingsApi";

/** The take the stand-in recorder reports as saved. */
const SAVED_TAKE = "session_20261124-113000_def456/episode_2";

/** A take another browser prepares a session from while this one is labelling. */
const OTHER_TAKE = "session_20261124-140000_fed789/episode_1";

/** Set by a test that needs the recorder itself, to see the dialog and the recorder agree about a take. */
const recorderUnderTest = vi.hoisted(() => ({ real: false }));

// The shared recorder is another component's business: unless a test asks for the recorder itself, this stand-in
// shows what it was given and lets a test say what the recorder would report.
vi.mock("./CalibrationRecorder", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./CalibrationRecorder")>();
  const StandIn = (props: CalibrationRecorderProps) => (
    <div data-testid="recorder" data-request={JSON.stringify(props.request)} data-token={props.controlToken} data-take-in-progress={String(props.takeInProgress)}>
      <ul aria-label="Recorder instructions">
        {props.instructions.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      <button type="button" onClick={() => props.onRecordingChange(true)}>
        recorder: recording
      </button>
      <button type="button" onClick={() => props.onRecordingChange(false)}>
        recorder: not recording
      </button>
      <button type="button" onClick={() => props.onStartingChange?.(true)}>
        recorder: starting
      </button>
      <button type="button" onClick={() => props.onStartingChange?.(false)}>
        recorder: not starting
      </button>
      <button type="button" onClick={() => props.onSaved("session_20261124-113000_def456/episode_2")}>
        recorder: saved
      </button>
    </div>
  );
  return { ...actual, CalibrationRecorder: (props: CalibrationRecorderProps) => (recorderUnderTest.real ? <actual.CalibrationRecorder {...props} /> : <StandIn {...props} />) };
});

beforeEach(() => {
  stubObjectUrls();
});
afterEach(() => {
  cleanup();
  recorderUnderTest.real = false;
});

type FakeBackend = ReturnType<typeof fakeGloveBackend>;

function renderDialog(overrides: Partial<GloveOffsetDialogProps> = {}, backend: FakeBackend = fakeGloveBackend()) {
  const props: GloveOffsetDialogProps = { onClose: vi.fn(), controlToken: "tok", operatorName: "alex", backend, ...overrides };
  const utils = render(<GloveOffsetDialog {...props} />);
  return { props, backend, ...utils };
}

const dialog = () => screen.getByRole("dialog", { name: "Controller–glove offset" });
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const buttonNames = () => within(dialog()).getAllByRole("button").map((control) => control.textContent);
const backdrop = () => document.querySelector(".settings-backdrop") as HTMLElement;
const region = (name: string) => screen.findByRole("region", { name });
const question = () => screen.queryByRole("group", { name: "Close with unfinished work?" });
const refusal = () => screen.queryByText("A take is being recorded. Stop or discard it before closing.");
const startingRefusal = () => screen.queryByText("A take is starting. Wait for it, then stop or discard it before closing.");
/** What the question says over a fit that was never installed and no click left to fit. */
const FIT_STAYS = "Close without installing the fit? It stays on this station and can be continued.CloseKeep working";
/** Every way the operator can ask the dialog to close. */
const CLOSE_REQUESTS: Array<() => void> = [() => fireEvent.click(button("Close")), () => fireEvent.keyDown(window, { key: "Escape" }), () => fireEvent.click(backdrop())];
const tip = (name: string) => screen.getByRole("button", { name: `${name} fingertip` });
const hint = () => document.querySelector(".settings-note--hint")?.textContent;

/** A calibration recording of this tool as the overview carries it. */
function gloveRecording(phase: CalibrationRecording["phase"], take: string | null = null): CalibrationRecording {
  return { tool: "glove", phase, elapsed_s: 12.4, guide: { available: true, unavailable_reason: null, ready: false, hints: [] }, preview: null, take, problem: null };
}

/** Open the tool, record a take and wait for its first frame to be ready to label. */
async function toLabelling(backend: FakeBackend = fakeGloveBackend(), overrides: Partial<GloveOffsetDialogProps> = {}) {
  const rendered = renderDialog(overrides, backend);
  fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
  fireEvent.click(button("recorder: saved"));
  await screen.findByRole("button", { name: "Left index fingertip" });
  return rendered;
}

/** A fingertip's button in the picker beside the picture. */
const pick = (name: string) => screen.getByRole("button", { name: new RegExp(`^Pick ${name.toLowerCase()}, `) });
/** Whether any fingertip is picked, so the next click on the picture places it. */
const anyPicked = () => screen.getAllByRole("button", { name: /^Pick / }).some((control) => control.getAttribute("aria-pressed") === "true");

/**
 * Place one click: pick a fingertip, click the picture on the middle of a pixel given in image pixels, and let go
 * of the fingertip the labelling picked next, as an operator does who places one fingertip and then does something else.
 */
function placeTip(name: string, u: number, v: number) {
  const svg = screen.getByRole("group", { name: "Hands and clicks" });
  // jsdom lays nothing out: the picture is given a box the image's own size at the page's corner.
  svg.getBoundingClientRect = () => ({ left: 0, top: 0, width: 640, height: 480, right: 640, bottom: 480, x: 0, y: 0, toJSON: () => ({}) });
  fireEvent.click(pick(name));
  fireEvent.click(svg, { clientX: u + 0.5, clientY: v + 0.5 });
  if (anyPicked()) fireEvent.keyDown(window, { key: "Escape" });
}

/** Place the three clicks a fit of the left hand needs. */
function placeThreeLeft() {
  placeTip("Left thumb", 150, 190);
  placeTip("Left index", 180, 190);
  placeTip("Left middle", 210, 190);
}

describe("what the tool needs before it starts", () => {
  it("asks for the control token and the operator's name, with nothing but Close, and reads nothing", () => {
    const { backend, props } = renderDialog({ controlToken: null, operatorName: null });
    // The sentence is the one every calibration tool shows, so only what it must say is checked here.
    expect(hint()).toBe(missingCredentials(null, null));
    expect(hint()).toMatch(/operator name.*control token.*recording panel/);
    expect(buttonNames()).toEqual(["Close"]);
    expect(backend.overview).not.toHaveBeenCalled();
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("asks only for what is missing, and counts a blank operator name as missing", () => {
    const { backend, unmount } = renderDialog({ operatorName: "   " });
    expect(hint()).toMatch(/operator name.*recording panel/);
    expect(hint()).not.toMatch(/control token/);
    expect(buttonNames()).toEqual(["Close"]);
    expect(backend.overview).not.toHaveBeenCalled();
    unmount();
    renderDialog({ controlToken: null });
    expect(hint()).toMatch(/control token.*recording panel/);
    expect(hint()).not.toMatch(/operator name/);
    expect(buttonNames()).toEqual(["Close"]);
  });

  it("says nothing is missing once the token and the name are entered", async () => {
    renderDialog();
    await region("Before you start");
    expect(hint()).toBeUndefined();
  });

  it("says to calibrate the headset first, and why, with nothing but Close", async () => {
    const overview: GloveOverview = { ...GLOVE_OVERVIEW_FIXTURE, headIntrinsics: true, headExtrinsics: false };
    const { backend } = renderDialog({}, fakeGloveBackend({ overview }));
    const card = await region("Calibrate the headset first");
    expect(backend.overview).toHaveBeenCalledWith("tok", expect.any(AbortSignal));
    expect(card.textContent).toContain("The fit projects the gloves into the head camera's picture");
    expect(card.textContent).toContain("Not installed on this station: head_camera_extrinsics.json.");
    expect(buttonNames()).toEqual(["Close"]);
  });

  it("names both head camera files when neither is installed", async () => {
    renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, headIntrinsics: false, headExtrinsics: false } }));
    expect((await region("Calibrate the headset first")).textContent).toContain("Not installed on this station: head_camera_intrinsics.json, head_camera_extrinsics.json.");
  });

  it("shows why the calibration status is unavailable and reads it again when asked", async () => {
    const backend = fakeGloveBackend();
    backend.overview.mockRejectedValueOnce(new SettingsHttpError("control token rejected", 403));
    renderDialog({}, backend);
    expect(screen.getByText("Loading…")).toBeTruthy();
    expect(await screen.findByText(/The calibration status is unavailable: control token rejected/)).toBeTruthy();
    fireEvent.click(button("Read again"));
    await region("Before you start");
    expect(backend.overview).toHaveBeenCalledTimes(2);
  });

  it("abandons the overview read once it is closed, and takes no answer to it", async () => {
    const backend = fakeGloveBackend();
    let fail: (reason: Error) => void = () => undefined;
    backend.overview.mockImplementation(() => new Promise<GloveOverview>((_resolve, reject) => (fail = reject)));
    const { unmount } = renderDialog({}, backend);
    const signal = backend.overview.mock.calls[0][1];
    expect(signal.aborted).toBe(false);
    unmount();
    // The request itself is called off, not only its answer ignored.
    expect(signal.aborted).toBe(true);
    await act(async () => fail(new SettingsHttpError("offline")));
    expect(screen.queryByText(/unavailable/)).toBeNull();
  });

  it("keeps the newer overview when an older read answers after it, whatever the older one says", async () => {
    const late: Array<(read: { answer: (overview: GloveOverview) => void; fail: (reason: Error) => void }) => void> = [
      (read) => read.fail(new SettingsHttpError("offline")),
      (read) => read.answer({ ...GLOVE_OVERVIEW_FIXTURE, headIntrinsics: false }),
    ];
    for (const answerLate of late) {
      const backend = fakeGloveBackend();
      const reads: Array<{ answer: (overview: GloveOverview) => void; fail: (reason: Error) => void }> = [];
      backend.overview.mockImplementation(() => new Promise<GloveOverview>((answer, fail) => reads.push({ answer, fail })));
      const { props, rerender, unmount } = renderDialog({}, backend);
      // Another token is another read, begun while the first is still on its way.
      rerender(<GloveOffsetDialog {...props} controlToken="tok-2" />);
      expect(backend.overview.mock.calls.map((call) => [call[0], call[1].aborted])).toEqual([
        ["tok", true],
        ["tok-2", false],
      ]);
      await act(async () => reads[1].answer(GLOVE_OVERVIEW_FIXTURE));
      expect(await region("Before you start")).toBeTruthy();
      await act(async () => answerLate(reads[0]));
      expect(screen.getByRole("region", { name: "Before you start" })).toBeTruthy();
      expect(screen.queryByText(/unavailable/)).toBeNull();
      expect(screen.queryByRole("region", { name: "Calibrate the headset first" })).toBeNull();
      unmount();
    }
  });
});

describe("before you start", () => {
  it("says how to record and offers only to record when there is nothing to continue", async () => {
    renderDialog();
    const card = await region("Before you start");
    expect(within(within(card).getByRole("list", { name: "How to record" })).getAllByRole("listitem").map((line) => line.textContent)).toEqual([
      "Put both gloves on and check that both are tracked.",
      "Hold both hands where the head camera can see them, fingers open.",
      // What a fit needs of the take: each hand turned differently from frame to frame, and seen near and far.
      "Turn and tilt each whole hand slowly: palm down, palm up, thumb up, fingers pointing up, and hold each a moment.",
      "Do it near the headset and again at arm's length.",
      "Record for 30 to 60 seconds.",
    ]);
    expect(buttonNames()).toEqual(["Close", "Record a take"]);
  });

  it("offers to continue labelling next to recording a new take when a session is open", async () => {
    const session = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 3.1, clicks: 9 }, right: null } };
    const { backend } = renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, session } }));
    const card = await region("Before you start");
    expect(within(card).getByText(`A labelling session of ${GLOVE_TAKE} is open on this station.`)).toBeTruthy();
    expect(buttonNames()).toEqual(["Close", "Continue labelling", "Record a new take"]);
    fireEvent.click(button("Continue labelling"));
    await screen.findByRole("button", { name: "Left index fingertip" });
    // The session is read as it stands now, not taken from an overview as old as the dialog.
    expect(backend.session).toHaveBeenCalledWith("tok");
    expect(backend.createSession).not.toHaveBeenCalled();
    expect(within(screen.getByRole("list", { name: "Hands" })).getAllByRole("listitem")[0].textContent).toContain(`Details0 clicks placedRMS 3.1 px over 9 clicks${NO_OFFSET_WORDS}`);
    expect(screen.getByText(/This session was fitted before the tool was closed. That fit is kept, its clicks are not/)).toBeTruthy();
  });

  it("tells the labelling surface whether offsets are installed at all, so it says they were not started from only when some are", async () => {
    const notStartedFrom = "The offsets installed on this station could not be started from.";
    renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, session: GLOVE_SESSION_FIXTURE } }));
    fireEvent.click(await screen.findByRole("button", { name: "Continue labelling" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(screen.getByText("Starts from how a controller is usually worn.")).toBeTruthy();
    expect(screen.queryByText(notStartedFrom)).toBeNull();
    cleanup();
    // Offsets that are there and were not started from, with no word from the session on why.
    renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, wristOffsets: true, session: GLOVE_SESSION_FIXTURE } }));
    fireEvent.click(await screen.findByRole("button", { name: "Continue labelling" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(screen.getByText(notStartedFrom)).toBeTruthy();
    cleanup();
    // With the session's warning saying why, nothing of the page's stands beside it.
    const session = { ...GLOVE_SESSION_FIXTURE, warnings: [UNTRUSTED_OFFSETS_WARNING] };
    renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, wristOffsets: true, session } }));
    fireEvent.click(await screen.findByRole("button", { name: "Continue labelling" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(screen.getByText(UNTRUSTED_OFFSETS_WARNING)).toBeTruthy();
    expect(screen.queryByText(notStartedFrom)).toBeNull();
  });

  it("says nothing about an earlier fit when the session continued has none", async () => {
    renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, session: GLOVE_SESSION_FIXTURE } }));
    fireEvent.click(await screen.findByRole("button", { name: "Continue labelling" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(screen.getByText(`Frames from ${GLOVE_TAKE}.`)).toBeTruthy();
  });

  it("says a session that is over cannot be continued, and prepares its take's frames again though it is the take recorded last", async () => {
    const DIRECTORY_CHANGED = "The calibration directory changed since this session was prepared. Prepare the frames again.";
    const over = { ...GLOVE_SESSION_FIXTURE, stale: DIRECTORY_CHANGED, install: { allowed: false, reason: DIRECTORY_CHANGED } };
    // The session is of the take recorded last, so "Label the last take" is not offered for it.
    const overview: GloveOverview = { ...GLOVE_OVERVIEW_FIXTURE, session: over, recording: gloveRecording("saved", GLOVE_TAKE) };
    const { backend } = renderDialog({}, fakeGloveBackend({ overview }));
    const card = await region("Before you start");
    expect(within(card).getByText(`${DIRECTORY_CHANGED} The labelling session of ${GLOVE_TAKE} can no longer be fitted or installed.`).className).toContain("tone-warning");
    expect(within(card).queryByText(/is open on this station/)).toBeNull();
    expect(buttonNames()).toEqual(["Close", "Prepare the frames again", "Record a new take"]);
    fireEvent.click(button("Prepare the frames again"));
    expect(backend.createSession).toHaveBeenCalledWith("tok", GLOVE_TAKE);
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(backend.session).not.toHaveBeenCalled();
  });

  it("keeps Continue labelling focusable and busy while the session is read, and shows why it could not be", async () => {
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, session: GLOVE_SESSION_FIXTURE } });
    let fail: (reason: Error) => void = () => undefined;
    backend.session.mockImplementation(() => new Promise<GloveSession>((_resolve, reject) => (fail = reject)));
    renderDialog({}, backend);
    const resume = await screen.findByRole("button", { name: "Continue labelling" });
    resume.focus();
    fireEvent.click(resume);
    expect([resume.textContent, (resume as HTMLButtonElement).disabled, resume.getAttribute("aria-busy")]).toEqual(["Opening…", false, "true"]);
    expect(document.activeElement).toBe(resume);
    fireEvent.click(resume);
    expect(backend.session).toHaveBeenCalledTimes(1);
    await act(async () => fail(new SettingsHttpError("there is no labelling session", 404)));
    expect(screen.getByText("Not opened: there is no labelling session")).toBeTruthy();
    expect(resume.textContent).toBe("Continue labelling");
    expect(document.activeElement).toBe(resume);
  });

  it("holds the other actions while the session is read, so no take is started that the labelling would then cover", async () => {
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("saved", SAVED_TAKE), session: GLOVE_SESSION_FIXTURE } });
    let answer: (session: GloveSession) => void = () => undefined;
    let fail: (reason: Error) => void = () => undefined;
    backend.session.mockImplementationOnce(() => new Promise<GloveSession>((_resolve, reject) => (fail = reject))).mockImplementationOnce(() => new Promise<GloveSession>((resolve) => (answer = resolve)));
    renderDialog({}, backend);
    const others = () => [button("Label the last take"), button("Record a new take")];
    fireEvent.click(await screen.findByRole("button", { name: "Continue labelling" }));
    // Held, not disabled: they keep their place in the tab order while the read is on its way.
    expect(others().map((control) => [control.disabled, control.getAttribute("aria-disabled")])).toEqual([
      [false, "true"],
      [false, "true"],
    ]);
    others().forEach((control) => fireEvent.click(control));
    expect(screen.queryByTestId("recorder")).toBeNull();
    expect(backend.createSession).not.toHaveBeenCalled();
    // A read that failed gives them back.
    await act(async () => fail(new SettingsHttpError("there is no labelling session", 404)));
    expect(others().map((control) => control.getAttribute("aria-disabled"))).toEqual(["false", "false"]);
    fireEvent.click(button("Continue labelling"));
    others().forEach((control) => fireEvent.click(control));
    await act(async () => answer(GLOVE_SESSION_FIXTURE));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(screen.queryByTestId("recorder")).toBeNull();
    expect(backend.createSession).not.toHaveBeenCalled();
  });

  it("offers to label the take recorded last when no session was built from it", async () => {
    const { backend } = renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("saved", SAVED_TAKE) } }));
    const card = await region("Before you start");
    expect(within(card).getByText(`The take recorded last, ${SAVED_TAKE}, has not been labelled.`)).toBeTruthy();
    expect(buttonNames()).toEqual(["Close", "Label the last take", "Record a new take"]);
    fireEvent.click(button("Label the last take"));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(backend.createSession).toHaveBeenCalledWith("tok", SAVED_TAKE);
  });

  it("does not offer the last take again once the open session is of it, nor another tool's take", async () => {
    const { unmount } = renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("saved", GLOVE_TAKE), session: GLOVE_SESSION_FIXTURE } }));
    await region("Before you start");
    expect(buttonNames()).toEqual(["Close", "Continue labelling", "Record a new take"]);
    unmount();
    renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: { ...gloveRecording("saved", SAVED_TAKE), tool: "camera" } } }));
    await region("Before you start");
    expect(buttonNames()).toEqual(["Close", "Record a take"]);
  });

  it("offers both the open session and a later take that was never labelled", async () => {
    renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("saved", SAVED_TAKE), session: GLOVE_SESSION_FIXTURE } }));
    await region("Before you start");
    expect(buttonNames()).toEqual(["Close", "Continue labelling", "Label the last take", "Record a new take"]);
  });

  it("goes straight to the recorder when a take of this tool is still being recorded", async () => {
    renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("recording") } }));
    expect(await screen.findByTestId("recorder")).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Before you start" })).toBeNull();
  });

  it("stays on the first step when the take being recorded is another tool's or already failed", async () => {
    const { unmount } = renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: { ...gloveRecording("recording"), tool: "camera" } } }));
    await region("Before you start");
    unmount();
    renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("failed") } }));
    await region("Before you start");
    expect(screen.queryByTestId("recorder")).toBeNull();
  });
});

describe("recording the take", () => {
  it("hands the shared recorder the glove request, the token and the instructions", async () => {
    renderDialog({ operatorName: " alex " });
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    const recorder = screen.getByTestId("recorder");
    expect(JSON.parse(recorder.dataset.request as string)).toEqual({ tool: "glove", operator: "alex" });
    expect(recorder.dataset.token).toBe("tok");
    expect(within(recorder).getAllByRole("listitem").map((line) => line.textContent)).toEqual(GLOVE_RECORDING_INSTRUCTIONS);
  });

  it("goes back to the first step, but offers no way back while a take is being recorded", async () => {
    renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: recording"));
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    fireEvent.click(button("recorder: not recording"));
    fireEvent.click(button("Back"));
    expect(await region("Before you start")).toBeTruthy();
  });

  it("reads the overview again on the way back, so a take recorded meanwhile is offered", async () => {
    const backend = fakeGloveBackend();
    renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    backend.overview.mockResolvedValue({ ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("saved", SAVED_TAKE) });
    fireEvent.click(button("Back"));
    expect(await screen.findByRole("button", { name: "Label the last take" })).toBeTruthy();
    expect(backend.overview).toHaveBeenCalledTimes(2);
  });

  it("refuses to close by the button, Escape or the backdrop while a take is being recorded, and says what to do", async () => {
    const { props } = renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: recording"));
    const asks: Array<() => void> = [() => fireEvent.click(button("Close")), () => fireEvent.keyDown(window, { key: "Escape" }), () => fireEvent.click(backdrop())];
    for (const ask of asks) {
      ask();
      expect(refusal()?.getAttribute("role")).toBe("alert");
      expect(props.onClose).not.toHaveBeenCalled();
      // The recorder is where the take is stopped or discarded; the dialog only says so.
      expect(question()).toBeNull();
      fireEvent.click(button("recorder: not recording"));
      expect(refusal()).toBeNull();
      fireEvent.click(button("recorder: recording"));
    }
    fireEvent.click(button("recorder: not recording"));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("closes without asking before anything is recorded", async () => {
    const { props } = renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(backdrop());
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("holds the close and the way back while a start is on its way, and says the take is starting", async () => {
    const { props } = renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: starting"));
    // The backend starts the take whether or not the page waits: leaving now would leave it recording unwatched.
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    for (const ask of CLOSE_REQUESTS) {
      ask();
      expect(startingRefusal()?.getAttribute("role")).toBe("alert");
      // Nothing can be stopped or discarded yet, so the dialog does not say a take is being recorded.
      expect(refusal()).toBeNull();
      expect(props.onClose).not.toHaveBeenCalled();
      expect(question()).toBeNull();
    }
    // A start that was refused leaves nothing to wait for.
    fireEvent.click(button("recorder: not starting"));
    expect(startingRefusal()).toBeNull();
    expect(button("Back")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("goes on holding the close when the start that was on its way becomes a take being recorded", async () => {
    const { props } = renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: starting"));
    fireEvent.click(button("Close"));
    fireEvent.click(button("recorder: recording"));
    fireEvent.click(button("recorder: not starting"));
    expect(startingRefusal()).toBeNull();
    expect(refusal()).not.toBeNull();
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    fireEvent.click(backdrop());
    expect(props.onClose).not.toHaveBeenCalled();
  });

  it("offers to close anyway once it has refused over a take being recorded, since one the tool cannot end must not hold the operator in it", async () => {
    const { props } = renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: recording"));
    // Not before the operator was told what closing leaves behind.
    expect(screen.queryByRole("button", { name: "Close anyway" })).toBeNull();
    fireEvent.click(button("Close"));
    expect(props.onClose).not.toHaveBeenCalled();
    const anyway = button("Close anyway");
    expect(anyway.title).toBe("The take keeps recording; end it from the recording panel.");
    expect(refusal()?.contains(anyway)).toBe(true);
    fireEvent.click(anyway);
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("offers no way out while a start is on its way, which answers or is given up before long", async () => {
    const { props } = renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: starting"));
    fireEvent.click(button("Close"));
    expect(startingRefusal()).not.toBeNull();
    expect(screen.queryByRole("button", { name: "Close anyway" })).toBeNull();
    // Once the take is there the tool may be unable to end it, and the way out comes with the refusal.
    fireEvent.click(button("recorder: recording"));
    fireEvent.click(button("recorder: not starting"));
    fireEvent.click(button("Close anyway"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("takes the way out away with the refusal when the take ends", async () => {
    renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: recording"));
    fireEvent.click(button("Close"));
    button("Close anyway").focus();
    fireEvent.click(button("recorder: not recording"));
    expect(screen.queryByRole("button", { name: "Close anyway" })).toBeNull();
    // The button went with the refusal; the focus it held stays in the dialog.
    expect(document.activeElement).toBe(dialog());
    // A refusal belongs to the take it was about: the next take starts without one.
    fireEvent.click(button("recorder: recording"));
    expect(refusal()).toBeNull();
  });

  it("closes at once when the recorder is gone with the control token, and forgets what it last said", async () => {
    const { props, rerender } = renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: recording"));
    fireEvent.click(button("Close"));
    expect(refusal()).not.toBeNull();
    // A restarted backend takes the token with it: the recorder leaves without saying the take ended.
    rerender(<GloveOffsetDialog {...props} controlToken={null} />);
    expect(screen.queryByTestId("recorder")).toBeNull();
    expect(refusal()).toBeNull();
    expect(buttonNames()).toEqual(["Close"]);
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
    // With the token entered again the recorder starts over, and so does what the dialog holds for it.
    rerender(<GloveOffsetDialog {...props} controlToken="tok-2" />);
    expect(await screen.findByTestId("recorder")).toBeTruthy();
    expect(button("Back")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(2);
  });

  it("forgets a start that was on its way when the recorder is gone with the operator's name", async () => {
    const { props, rerender } = renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: starting"));
    rerender(<GloveOffsetDialog {...props} operatorName="  " />);
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
    rerender(<GloveOffsetDialog {...props} />);
    expect(await screen.findByTestId("recorder")).toBeTruthy();
    expect(button("Back")).toBeTruthy();
  });

  it("tells the recorder of a take the overview says is being recorded, and not of one when the operator chose to record", async () => {
    const { unmount } = renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("recording") } }));
    expect((await screen.findByTestId("recorder")).dataset.takeInProgress).toBe("true");
    unmount();
    renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    expect(screen.getByTestId("recorder").dataset.takeInProgress).toBe("false");
  });

  it("holds its close on the overview's word from the render that shows the recorder, until the recorder gives its own", async () => {
    const { props } = renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("recording") } }));
    await screen.findByTestId("recorder");
    // The stand-in recorder has said nothing: only the overview read knows of the take.
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(refusal()).not.toBeNull();
    expect(button("Close anyway")).toBeTruthy();
    expect(props.onClose).not.toHaveBeenCalled();
    // The recorder's word takes the overview's place, whichever it is.
    fireEvent.click(button("recorder: recording"));
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    fireEvent.click(button("recorder: not recording"));
    expect(button("Back")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("tells the recorder of no take when the record step is come back to after the take the overview spoke of was saved", async () => {
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("recording") } });
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("too few frames show a hand", 409));
    renderDialog({}, backend);
    expect((await screen.findByTestId("recorder")).dataset.takeInProgress).toBe("true");
    fireEvent.click(button("recorder: saved"));
    fireEvent.click(await screen.findByRole("button", { name: "Record again" }));
    // The overview is as old as the dialog: the take it saw being recorded is the one that was just saved.
    expect(screen.getByTestId("recorder").dataset.takeInProgress).toBe("false");
    expect(button("Back")).toBeTruthy();
  });

  it("tells the recorder of no take when it is shown again once the control token is entered again", async () => {
    const { props, backend, rerender } = renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("recording") } }));
    expect((await screen.findByTestId("recorder")).dataset.takeInProgress).toBe("true");
    rerender(<GloveOffsetDialog {...props} controlToken={null} />);
    expect(screen.queryByTestId("recorder")).toBeNull();
    rerender(<GloveOffsetDialog {...props} controlToken="tok-2" />);
    // What the overview found went with the recorder that was told of it: this one looks for itself.
    expect(screen.getByTestId("recorder").dataset.takeInProgress).toBe("false");
    expect(button("Back")).toBeTruthy();
    // Nor does the overview, read again under the new token, speak for a recorder that is already open.
    await waitFor(() => expect(backend.overview).toHaveBeenCalledTimes(2));
    await act(async () => undefined);
    expect(screen.getByTestId("recorder").dataset.takeInProgress).toBe("false");
    expect(button("Back")).toBeTruthy();
  });
});

describe("with the recorder itself", () => {
  /** The dialog on its record step over the real recorder, whose start answers only when the test settles it. */
  async function toRecorder(backend: FakeBackend = fakeGloveBackend()) {
    recorderUnderTest.real = true;
    const start = backend.recorder.start.getMockImplementation() as (token: string, request: Parameters<FakeBackend["recorder"]["start"]>[1]) => Promise<CalibrationRecording>;
    let settle: { begin: () => void; refuse: (reason: Error) => void } = { begin: () => undefined, refuse: () => undefined };
    backend.recorder.start.mockImplementation(async (token, request) => {
      await new Promise<void>((begin, refuse) => (settle = { begin, refuse }));
      return start(token, request);
    });
    const rendered = renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    return { ...rendered, begin: () => act(async () => settle.begin()), refuse: (reason: Error) => act(async () => settle.refuse(reason)) };
  }

  it("cannot be closed or left with Back while the recorder shows Starting, until the start is refused", async () => {
    const { props, backend, refuse } = await toRecorder();
    fireEvent.click(button("Start recording"));
    expect(button("Starting…")).toBeTruthy();
    expect(backend.recorder.start).toHaveBeenCalledWith("tok", { tool: "glove", operator: "alex" });
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    for (const ask of CLOSE_REQUESTS) {
      ask();
      expect(props.onClose).not.toHaveBeenCalled();
      expect(startingRefusal()).not.toBeNull();
    }
    await refuse(new SettingsHttpError("station setup is not complete", 409));
    expect(screen.getByText("Not started: station setup is not complete")).toBeTruthy();
    expect(startingRefusal()).toBeNull();
    expect(button("Back")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("holds the close without a gap from the start being sent to the take being recorded", async () => {
    const { props, begin } = await toRecorder();
    fireEvent.click(button("Start recording"));
    fireEvent.click(button("Close"));
    expect(startingRefusal()).not.toBeNull();
    await begin();
    expect(button("Stop and keep")).toBeTruthy();
    // A hold that lapsed between the two would have taken the refusal away, and nothing brings it back unasked.
    expect(startingRefusal()).toBeNull();
    expect(refusal()).not.toBeNull();
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).not.toHaveBeenCalled();
  });

  it("is held from the moment it opens over a take the overview says is being recorded, before the recorder has read it", async () => {
    recorderUnderTest.real = true;
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("recording") } });
    // The recorder's own look for the take does not answer.
    backend.recorder.poll.mockImplementation(() => new Promise<CalibrationRecording>(() => undefined));
    // Whether the way back was on the page, each time the page changed with the recorder on it.
    const wayBack: boolean[] = [];
    const observer = new MutationObserver(() => {
      if (screen.queryByText("Reading the take that is being recorded…") !== null) wayBack.push(screen.queryByRole("button", { name: "Back" }) !== null);
    });
    observer.observe(document.body, { childList: true, subtree: true });
    const { props } = renderDialog({}, backend);
    expect(await screen.findByText("Reading the take that is being recorded…")).toBeTruthy();
    observer.disconnect();
    // Held on the overview's word in the very render that shows the recorder: the recorder says what it holds
    // only in an effect after it.
    expect(wayBack.length).toBeGreaterThan(0);
    expect(wayBack).not.toContain(true);
    expect(screen.queryByRole("button", { name: "Start recording" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).not.toHaveBeenCalled();
    expect(refusal()).not.toBeNull();
  });

  it("lets go when the recorder finds that the take the overview spoke of has ended", async () => {
    recorderUnderTest.real = true;
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("recording") } });
    backend.recorder.recording = { ...GLOVE_RECORDING_FIXTURE, phase: "failed", problem: "cancelled" };
    const { props } = renderDialog({}, backend);
    expect(await screen.findByRole("button", { name: "Start recording" })).toBeTruthy();
    // Back returns once the recorder has said that nothing is being recorded after all.
    expect(await screen.findByRole("button", { name: "Back" })).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("answers Escape as the render on screen would, before that render's effects have run", async () => {
    recorderUnderTest.real = true;
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("recording") } });
    backend.recorder.recording = { ...GLOVE_RECORDING_FIXTURE, phase: "failed", problem: "cancelled" };
    // Every render of the dialog is slow, so each one's effects run in a later task than the render itself.
    const recorder = backend.recorder;
    Object.defineProperty(backend, "recorder", {
      get: () => {
        outlastRenderSlice();
        return recorder;
      },
    });
    const { props } = renderDialog({}, backend);
    // Escape is pressed the moment the way back is on the page, which says that nothing holds the close any more.
    const observer = new MutationObserver(() => {
      if (screen.queryByRole("button", { name: "Back" }) === null) return;
      observer.disconnect();
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    observer.observe(document.body, { childList: true, subtree: true });
    await waitFor(() => expect(props.onClose).toHaveBeenCalledTimes(1));
    observer.disconnect();
    expect(refusal()).toBeNull();
  });

  it("offers to start a take, and the way back, when the record step is come back to after the take it opened over was saved", async () => {
    recorderUnderTest.real = true;
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, recording: gloveRecording("recording") } });
    backend.recorder.recording = GLOVE_RECORDING_FIXTURE;
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("too few frames show a hand", 409));
    const { props } = renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Stop and keep" }));
    expect(await screen.findByText("The frames could not be prepared: too few frames show a hand")).toBeTruthy();
    // From here the recorder's reads do not answer: what it shows is what it was told as it opened.
    backend.recorder.poll.mockImplementation(() => new Promise<CalibrationRecording>(() => undefined));
    fireEvent.click(button("Record again"));
    // The take the overview saw being recorded is the one that was saved: nothing is being recorded now.
    expect(screen.queryByText("Reading the take that is being recorded…")).toBeNull();
    expect(button("Start recording")).toBeTruthy();
    expect(button("Back")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(refusal()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });
});

describe("the camera the hands are projected with", () => {
  /** The words under the label step's heading, for a session that says this of its camera. */
  async function takeLine(camera: GloveSession["camera"]) {
    const backend = fakeGloveBackend({ session: { ...GLOVE_SESSION_FIXTURE, camera } });
    await toLabelling(backend);
    return document.querySelector(".glove-take")?.textContent;
  }

  it("is the corrected picture's for a take recorded corrected", async () => {
    expect(await takeLine({ rectified: true, model: "pinhole" })).toBe(`Frames from ${SAVED_TAKE}. This take was recorded corrected, so the hands are projected with the corrected picture's camera.`);
  });

  it("is the head camera as calibrated otherwise, with its lens model", async () => {
    expect(await takeLine({ rectified: false, model: "fisheye" })).toBe(`Frames from ${SAVED_TAKE}. The hands are projected with the head camera as calibrated, with the Fisheye lens model.`);
    cleanup();
    expect(await takeLine({ rectified: false })).toBe(`Frames from ${SAVED_TAKE}. The hands are projected with the head camera as calibrated.`);
  });

  it("is not spoken of when the session does not say", async () => {
    expect(await takeLine(undefined)).toBe(`Frames from ${SAVED_TAKE}.`);
    cleanup();
    expect(await takeLine({})).toBe(`Frames from ${SAVED_TAKE}.`);
  });
});

describe("preparing the frames", () => {
  /** Have the next build go through on the backend and its answer never arrive, as a long take outlasts the request. */
  function buildOnUnanswered(backend: FakeBackend) {
    const carryOut = backend.createSession.getMockImplementation() as FakeBackend["createSession"];
    backend.createSession.mockImplementationOnce(async (token, take) => {
      await carryOut(token, take);
      throw new SettingsHttpError("the backend did not answer in time");
    });
  }

  it("builds the session from the saved take, says the frames are being prepared, then shows the first frame", async () => {
    const backend = fakeGloveBackend();
    let finish: (session: GloveSession) => void = () => undefined;
    backend.createSession.mockImplementation(() => new Promise<GloveSession>((resolve) => (finish = resolve)));
    renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: saved"));
    expect(backend.createSession).toHaveBeenCalledWith("tok", SAVED_TAKE);
    expect(screen.getByRole("status").textContent).toBe("Preparing the frames to label: reading the take and picking frames with a hand in view…");
    expect(screen.queryByTestId("recorder")).toBeNull();
    expect(buttonNames()).toEqual(["Close"]);
    await act(async () => finish({ ...GLOVE_SESSION_FIXTURE, take: SAVED_TAKE }));
    expect(screen.getByText(`Frames from ${SAVED_TAKE}.`)).toBeTruthy();
    expect(await screen.findByRole("button", { name: "Left index fingertip" })).toBeTruthy();
    expect(screen.getByText("Frame 1 of 40")).toBeTruthy();
  });

  it("shows the backend's reason when the frames cannot be prepared, and records again from there", async () => {
    const backend = fakeGloveBackend();
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("too few frames show a hand", 409));
    renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: saved"));
    expect((await screen.findByRole("alert")).textContent).toBe("The frames could not be prepared: too few frames show a hand");
    expect(buttonNames()).toEqual(["Close", "Record again", "Try again"]);
    fireEvent.click(button("Record again"));
    expect(screen.getByTestId("recorder")).toBeTruthy();
  });

  it("prepares the same take again when asked, since a silent backend may only have been slow", async () => {
    const backend = fakeGloveBackend();
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    // The backend holds no session, after the build that never answered and when the operator tries again.
    backend.session.mockRejectedValueOnce(new SettingsHttpError("no labelling session", 404)).mockRejectedValueOnce(new SettingsHttpError("no labelling session", 404));
    renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: saved"));
    expect((await screen.findByRole("alert")).textContent).toBe("The frames could not be prepared: the backend did not answer in time");
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(backend.createSession.mock.calls).toEqual([
      ["tok", SAVED_TAKE],
      ["tok", SAVED_TAKE],
    ]);
  });

  it("goes on to label the session a build left when the build's own answer never arrived", async () => {
    const backend = fakeGloveBackend();
    // The backend built on after the page stopped waiting, and holds the session by the time it is asked.
    buildOnUnanswered(backend);
    renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: saved"));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(screen.queryByText(/could not be prepared/)).toBeNull();
    expect(backend.createSession).toHaveBeenCalledTimes(1);
    expect(backend.session).toHaveBeenCalledTimes(1);
    expect(screen.getByText(`Frames from ${SAVED_TAKE}.`)).toBeTruthy();
  });

  it("does not open a session of another take after a build that never answered, at once or on the next try", async () => {
    const backend = fakeGloveBackend();
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    // Another browser prepared a session meanwhile: new to this page, and of a take that was not asked for.
    const other = backend.replaceSession(OTHER_TAKE);
    renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: saved"));
    expect((await screen.findByRole("alert")).textContent).toBe("The frames could not be prepared: the backend did not answer in time");
    expect(screen.queryByText(`Frames from ${OTHER_TAKE}.`)).toBeNull();
    // The next try finds the same session, takes it for no sign of the build either, and builds the take asked for.
    expect((await backend.session("tok")).id).toBe(other.id);
    fireEvent.click(button("Try again"));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(screen.getByText(`Frames from ${SAVED_TAKE}.`)).toBeTruthy();
    expect(backend.createSession.mock.calls).toEqual([
      ["tok", SAVED_TAKE],
      ["tok", SAVED_TAKE],
    ]);
  });

  it("finds on the next try the session a slow build left meanwhile, and does not build it a second time", async () => {
    const backend = fakeGloveBackend();
    buildOnUnanswered(backend);
    // Still building when the page asks after its failed request: no session yet.
    backend.session.mockRejectedValueOnce(new SettingsHttpError("no labelling session", 404));
    renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: saved"));
    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(backend.createSession).toHaveBeenCalledTimes(1);
  });

  it("takes a session the backend held before the build for no sign that the build went through", async () => {
    // The overview found the session the backend holds; a build that never answered leaves it the one held.
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, session: GLOVE_SESSION_FIXTURE } });
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Record a new take" }));
    fireEvent.click(button("recorder: saved"));
    expect((await screen.findByRole("alert")).textContent).toBe("The frames could not be prepared: the backend did not answer in time");
    // A refusal says the build was not made: the session is not asked after.
    backend.session.mockClear();
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("too few frames show a hand", 409));
    fireEvent.click(button("Record again"));
    fireEvent.click(button("recorder: saved"));
    expect((await screen.findByRole("alert")).textContent).toBe("The frames could not be prepared: too few frames show a hand");
    expect(backend.session).not.toHaveBeenCalled();
  });

  it("can be closed after a take was saved even if the recorder never said it stopped recording", async () => {
    const { props } = renderDialog();
    fireEvent.click(await screen.findByRole("button", { name: "Record a take" }));
    fireEvent.click(button("recorder: recording"));
    fireEvent.click(button("Close"));
    expect(refusal()).not.toBeNull();
    fireEvent.click(button("recorder: saved"));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(refusal()).toBeNull();
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });
});

describe("closing over unfinished work", () => {
  it("closes without asking while no click was placed and nothing was fitted", async () => {
    const { props } = await toLabelling();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("asks before closing over clicks that were never fitted, however the close is asked for", async () => {
    const { props } = await toLabelling();
    placeTip("Left index", 180, 190);
    const asks: Array<() => void> = [() => fireEvent.keyDown(window, { key: "Escape" }), () => fireEvent.click(backdrop()), () => fireEvent.click(button("Close"))];
    for (const ask of asks) {
      ask();
      expect(question()?.textContent).toBe("Discard the clicks that are not fitted?DiscardKeep working");
      // The question stands in for Close until it is answered.
      expect(screen.queryByRole("button", { name: "Close" })).toBeNull();
      fireEvent.click(button("Keep working"));
      expect(question()).toBeNull();
    }
    expect(props.onClose).not.toHaveBeenCalled();
    // The click is still there.
    expect(screen.getByText("1 frame with clicks")).toBeTruthy();
  });

  it("closes once the operator says to discard, and never on Escape over the question", async () => {
    const { props } = await toLabelling();
    placeTip("Left index", 180, 190);
    fireEvent.click(button("Close"));
    fireEvent.click(backdrop());
    expect(question()).not.toBeNull();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).toBeNull();
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.click(button("Close"));
    fireEvent.click(button("Discard"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("puts focus on Keep working, then back where the operator was, or on Close when that is gone", async () => {
    await toLabelling();
    placeTip("Left index", 180, 190);
    const next = button("Next");
    next.focus();
    fireEvent.keyDown(next, { key: "Escape" });
    expect(document.activeElement).toBe(button("Keep working"));
    fireEvent.click(button("Keep working"));
    expect(document.activeElement).toBe(next);
    const close = button("Close");
    close.focus();
    fireEvent.click(close);
    fireEvent.click(button("Keep working"));
    expect(document.activeElement).toBe(button("Close"));
  });

  it("asks over a fit that was never installed, and no longer once it is installed", async () => {
    const { props, backend } = await toLabelling();
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    fireEvent.click(button("Close"));
    // Nothing is discarded: the fit stays with the session on the backend, and the question says so.
    expect(question()?.textContent).toBe(FIT_STAYS);
    fireEvent.click(button("Keep working"));
    fireEvent.click(button("Install"));
    await screen.findByText("✓ wrist_calibration_offsets.json was installed.");
    expect(backend.install).toHaveBeenCalledWith("tok", "alex", GLOVE_SESSION_ID);
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("takes turning a hand for no unfinished work, and leaves a fit that is not installed as unfinished as it was", async () => {
    const { props, backend } = await toLabelling();
    fireEvent.click(button("Roll the right hand"));
    await waitFor(() => expect(backend.turn).toHaveBeenCalledWith("tok", "right", "roll", GLOVE_SESSION_ID));
    await waitFor(() => expect(button("Roll the right hand").getAttribute("aria-busy")).toBe("false"));
    // A turned hand is where the session now starts: there is nothing of it to lose.
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
    cleanup();

    const again = await toLabelling();
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    fireEvent.click(button("Swing the right hand"));
    await waitFor(() => expect(again.backend.turn).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(button("Swing the right hand").getAttribute("aria-busy")).toBe("false"));
    // The left hand's fit is still not installed, and closing still says so.
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe(FIT_STAYS);
    expect(again.props.onClose).not.toHaveBeenCalled();
  });

  it("keeps saying that an earlier fit is kept without its clicks after a hand is turned", async () => {
    const session = { ...GLOVE_SESSION_FIXTURE, turnable: ["right" as const], fits: { left: { rms_px: 3.1, clicks: 9 }, right: null } };
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, session } });
    renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Continue labelling" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    const carried = /This session was fitted before the tool was closed. That fit is kept, its clicks are not/;
    expect(screen.getByText(carried)).toBeTruthy();
    fireEvent.click(button("Roll the right hand"));
    await waitFor(() => expect(backend.turn).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(button("Roll the right hand").getAttribute("aria-busy")).toBe("false"));
    expect(screen.getByText(carried)).toBeTruthy();
  });

  it("asks over both when clicks were placed after a fit that is not installed", async () => {
    await toLabelling();
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    placeTip("Left ring", 240, 190);
    fireEvent.click(button("Close"));
    // Only the clicks go with the dialog.
    expect(question()?.textContent).toBe("Discard the clicks that are not fitted? The fit stays on this station, not installed.DiscardKeep working");
  });

  it("closes over a fit that is not installed without touching it, so the session can be continued with it", async () => {
    const { props, backend } = await toLabelling();
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe(FIT_STAYS);
    // The answer that closes is not styled or named as one that destroys anything.
    const close = within(question() as HTMLElement).getByRole("button", { name: "Close" });
    expect(close.className).toBe("settings-quiet");
    fireEvent.click(close);
    expect(props.onClose).toHaveBeenCalledTimes(1);
    expect(backend.reset).not.toHaveBeenCalled();
    expect((await backend.session("tok")).fits.left).toEqual({ rms_px: 4.26, clicks: 3, frames: 1 });
  });

  it("asks over the clicks of a hand the fit left alone, though the other hand was fitted and installed", async () => {
    const { props } = await toLabelling(fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED }));
    placeThreeLeft();
    placeTip("Right thumb", 390, 190);
    placeTip("Right index", 420, 190);
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    // Two clicks are too few for the right hand: the fit did not use them.
    expect(within(screen.getByRole("list", { name: "Hands" })).getAllByRole("listitem")[1].textContent).toContain("2 clicks placednot fitted yet");
    fireEvent.click(button("Install"));
    await screen.findByText("✓ wrist_calibration_offsets.json was installed.");
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe("Discard the clicks that are not fitted?DiscardKeep working");
    expect(props.onClose).not.toHaveBeenCalled();
  });

  it("no longer asks over a hand's clicks once a later fit used them", async () => {
    const { props } = await toLabelling(fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED }));
    placeThreeLeft();
    placeTip("Right thumb", 390, 190);
    placeTip("Right index", 420, 190);
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    placeTip("Right middle", 450, 190);
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(screen.getAllByText("RMS 4.3 px over 3 clicks on 1 frame")).toHaveLength(2));
    fireEvent.click(button("Install"));
    await screen.findByText("✓ wrist_calibration_offsets.json was installed.");
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("does not ask over a hand's fitted clicks when a later fit leaves that hand alone", async () => {
    const { props } = await toLabelling(fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED }));
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    // Two of the left hand's fitted clicks stay; the next fit has too few of them to fit that hand again.
    fireEvent.click(button("Undo"));
    placeTip("Right thumb", 390, 190);
    placeTip("Right index", 420, 190);
    placeTip("Right middle", 450, 190);
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(screen.getAllByText("RMS 4.3 px over 3 clicks on 1 frame")).toHaveLength(2));
    fireEvent.click(button("Install"));
    await screen.findByText("✓ wrist_calibration_offsets.json was installed.");
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("asks again over a fitted click that was corrected after the fit", async () => {
    await toLabelling(fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED }));
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    fireEvent.click(button("Install"));
    await screen.findByText("✓ wrist_calibration_offsets.json was installed.");
    // The same fingertip on the same frame, somewhere else: a click the fit never saw.
    placeTip("Left index", 185, 195);
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe("Discard the clicks that are not fitted?DiscardKeep working");
  });

  it("holds Install over a click corrected after the fit until it is fitted, so the offsets installed are the ones the clicks give", async () => {
    const backend = fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED });
    await toLabelling(backend);
    placeThreeLeft();
    // The clicks of a hand with no fit hold nothing: its face says it is not fitted yet.
    expect(button("Install").getAttribute("aria-disabled")).toBe("false");
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    expect(button("Install").getAttribute("aria-disabled")).toBe("false");
    expect(screen.queryByText(/clicks its fit did not use/)).toBeNull();
    // The same fingertip on the same frame, somewhere else: the fit on the backend still rests on the old click.
    placeTip("Left index", 185, 195);
    expect(button("Install").getAttribute("aria-disabled")).toBe("true");
    expect(screen.getByText("A fitted hand has clicks its fit did not use. Press Fit to use them, or remove them, before installing.")).toBeTruthy();
    fireEvent.click(button("Install"));
    await act(async () => {});
    expect(backend.install).not.toHaveBeenCalled();
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(button("Install").getAttribute("aria-disabled")).toBe("false"));
    fireEvent.click(button("Install"));
    await screen.findByText("✓ wrist_calibration_offsets.json was installed.");
    expect(backend.install).toHaveBeenCalledTimes(1);
  });

  it("holds Install when a correction that was fitted is undone, since the fit rests on the correction and not on the click put back", async () => {
    const backend = fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED });
    await toLabelling(backend);
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    placeTip("Left index", 185, 195);
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(button("Install").getAttribute("aria-disabled")).toBe("false"));
    // Undo puts back the very click the first fit covered; the fit the backend holds is the second one's.
    fireEvent.click(button("Undo"));
    expect(button("Install").getAttribute("aria-disabled")).toBe("true");
    expect(screen.getByText("A fitted hand has clicks its fit did not use. Press Fit to use them, or remove them, before installing.")).toBeTruthy();
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe("Discard the clicks that are not fitted? The fit stays on this station, not installed.DiscardKeep working");
    fireEvent.click(button("Keep working"));
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(button("Install").getAttribute("aria-disabled")).toBe("false"));
    expect(backend.fit.mock.calls.map(([, sent]) => sent.find((placed) => placed.finger === 1)?.u)).toEqual([180, 185, 180]);
  });

  it("lets Install go on when a correction that was never fitted is undone, since the click put back is the one the fit used", async () => {
    await toLabelling(fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED }));
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    placeTip("Left index", 185, 195);
    expect(button("Install").getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(button("Undo"));
    expect(button("Install").getAttribute("aria-disabled")).toBe("false");
    expect(screen.queryByText(/clicks its fit did not use/)).toBeNull();
  });

  it("still asks over clicks placed after the offsets were installed", async () => {
    const { props } = await toLabelling(fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED }));
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    fireEvent.click(button("Install"));
    await screen.findByText("✓ wrist_calibration_offsets.json was installed.");
    placeTip("Left ring", 240, 190);
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe("Discard the clicks that are not fitted?DiscardKeep working");
    expect(props.onClose).not.toHaveBeenCalled();
  });

  it("closes without asking after a reset, which leaves no click and no fit", async () => {
    const { props } = await toLabelling();
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    fireEvent.click(button("Reset"));
    fireEvent.click(within(screen.getByRole("group", { name: "Reset the fit?" })).getByRole("button", { name: "Reset" }));
    await waitFor(() => expect(screen.queryByRole("group", { name: "Reset the fit?" })).toBeNull());
    fireEvent.click(button("Close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("asks over a continued session's fit that was never installed, and not over one that was", async () => {
    const fitted = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 3.1, clicks: 9 }, right: null } };
    const first = renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, session: fitted } }));
    fireEvent.click(await screen.findByRole("button", { name: "Continue labelling" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe(FIT_STAYS);
    first.unmount();
    const second = renderDialog({}, fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, session: { ...fitted, installed: true } } }));
    fireEvent.click(await screen.findByRole("button", { name: "Continue labelling" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    fireEvent.click(button("Close"));
    expect(second.props.onClose).toHaveBeenCalledTimes(1);
  });

  it("does not ask over the fit once the offsets were installed, though the install answered that the batch could not be ended", async () => {
    const { props, backend } = await toLabelling();
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    const carryOut = backend.install.getMockImplementation() as FakeBackend["install"];
    backend.install.mockImplementationOnce(async (token, operator, held) => {
      await carryOut(token, operator, held);
      throw new SettingsHttpError(BATCH_NOT_ENDED, 500);
    });
    fireEvent.click(button("Install"));
    // The backend's sentence as it is, beside the word that the file was installed: neither under "Not installed".
    expect((await screen.findByRole("alert")).textContent).toBe(BATCH_NOT_ENDED);
    expect(screen.getByText("✓ wrist_calibration_offsets.json was installed.")).toBeTruthy();
    expect(screen.queryByText(/^Not installed/)).toBeNull();
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("takes the question away when an install that was on its way lands", async () => {
    const backend = fakeGloveBackend();
    await toLabelling(backend);
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    let finish: (session: GloveSession) => void = () => undefined;
    backend.install.mockImplementation(() => new Promise<GloveSession>((resolve) => (finish = resolve)));
    fireEvent.click(button("Install"));
    fireEvent.click(button("Close"));
    expect(question()).not.toBeNull();
    await act(async () => finish({ ...GLOVE_SESSION_FIXTURE, installed: true, install: { allowed: true, reason: null } }));
    expect(question()).toBeNull();
    expect(button("Close")).toBeTruthy();
  });
});

describe("a session that another one replaced", () => {
  const banner = () => screen.queryByText(/^This labelling session was replaced/);
  const bannerText = () => banner()?.textContent;
  const rows = () => within(screen.getByRole("list", { name: "Hands" })).getAllByRole("listitem").map((row) => row.textContent);

  /** Label the left hand, then have another browser prepare a session, and fit: the backend refuses the clicks. */
  async function toRefusedFit(take: string) {
    const backend = fakeGloveBackend();
    const rendered = await toLabelling(backend);
    placeThreeLeft();
    backend.replaceSession(take);
    fireEvent.click(button("Fit"));
    await screen.findByText(`Not fitted: ${SESSION_REPLACED}`);
    return rendered;
  }

  it("says so when a fit is refused for it, and names the take of the session that took its place", async () => {
    const { backend } = await toRefusedFit(OTHER_TAKE);
    // The fit named the session the clicks were placed on, which is how the backend could refuse them.
    expect(backend.fit).toHaveBeenCalledWith("tok", expect.any(Array), GLOVE_SESSION_ID);
    const told = await screen.findByRole("alert");
    expect(told.textContent).toBe(`This labelling session was replaced by a newer one of ${OTHER_TAKE}. Nothing placed here can be fitted or installed any more. Open the current session`);
    expect(told).toBe(banner());
    // The session is read to tell a replaced one from any other conflict.
    expect(backend.session).toHaveBeenCalledTimes(1);
    // Nothing was fitted, and the labelling surface still shows what was placed.
    expect(rows()[0]).toContain("3 clicks placednot fitted yet");
  });

  it("says so when a frame of it is asked for, before anything is fitted to another session's frames", async () => {
    const backend = fakeGloveBackend();
    await toLabelling(backend);
    placeTip("Left index", 180, 190);
    backend.replaceSession(OTHER_TAKE);
    fireEvent.click(button("Next"));
    expect(await screen.findByText(`The frame is unavailable: ${SESSION_REPLACED}`)).toBeTruthy();
    await waitFor(() => expect(bannerText()).toBe(`This labelling session was replaced by a newer one of ${OTHER_TAKE}. Nothing placed here can be fitted or installed any more. Open the current session`));
    // The other session's picture is not shown under this one's clicks.
    expect(screen.queryByRole("img")).toBeNull();
    fireEvent.click(button("Open the current session"));
    expect(await screen.findByText(`Frames from ${OTHER_TAKE}.`)).toBeTruthy();
    expect(await screen.findByRole("img", { name: "Frame 1 as recorded" })).toBeTruthy();
    expect(backend.frame).toHaveBeenLastCalledWith("tok", 0, expect.any(AbortSignal), `${GLOVE_SESSION_ID}-replaced-1`);
  });

  it("opens the current session when asked, with none of the clicks placed on the one it replaced", async () => {
    const { backend } = await toRefusedFit(OTHER_TAKE);
    fireEvent.click(await screen.findByRole("button", { name: "Open the current session" }));
    expect(await screen.findByText(`Frames from ${OTHER_TAKE}.`)).toBeTruthy();
    expect(banner()).toBeNull();
    expect(screen.getByText("No frame has clicks yet")).toBeTruthy();
    expect(rows()[0]).toContain("0 clicks placed");
    // Changes now name the session that was opened.
    await screen.findByRole("button", { name: "Left index fingertip" });
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    expect(backend.fit).toHaveBeenLastCalledWith("tok", expect.any(Array), `${GLOVE_SESSION_ID}-replaced-1`);
  });

  it("starts the labelling surface over for the current session even when it is of the same take", async () => {
    await toRefusedFit(SAVED_TAKE);
    expect(screen.getByText(`Frames from ${SAVED_TAKE}.`)).toBeTruthy();
    fireEvent.click(button("Next"));
    fireEvent.click(button("Next"));
    expect(screen.getByText("Frame 3 of 40")).toBeTruthy();
    fireEvent.click(await screen.findByRole("button", { name: "Open the current session" }));
    // Another session of the same take may have sampled other frames: nothing of the old one carries over.
    await waitFor(() => expect(banner()).toBeNull());
    expect(screen.getByText("Frame 1 of 40")).toBeTruthy();
    expect(screen.queryByText(`Not fitted: ${SESSION_REPLACED}`)).toBeNull();
  });

  it("keeps the button focusable and busy while the current session is read, and shows why it could not be opened", async () => {
    const { backend } = await toRefusedFit(OTHER_TAKE);
    const open = await screen.findByRole("button", { name: "Open the current session" });
    let fail: (reason: Error) => void = () => undefined;
    backend.session.mockImplementation(() => new Promise<GloveSession>((_resolve, reject) => (fail = reject)));
    open.focus();
    fireEvent.click(open);
    expect([open.textContent, (open as HTMLButtonElement).disabled, open.getAttribute("aria-busy"), open.getAttribute("aria-disabled")]).toEqual(["Opening…", false, "true", "true"]);
    expect(document.activeElement).toBe(open);
    fireEvent.click(open);
    expect(backend.session).toHaveBeenCalledTimes(2);
    await act(async () => fail(new SettingsHttpError("the backend did not answer in time")));
    expect(bannerText()).toMatch(/Open the current session Not opened: the backend did not answer in time$/);
    expect(open.textContent).toBe("Open the current session");
    expect(document.activeElement).toBe(open);
  });

  it("asks only over the clicks when it is closed, since the fit it held went with it", async () => {
    const backend = fakeGloveBackend();
    const { props } = await toLabelling(backend);
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe(FIT_STAYS);
    fireEvent.click(button("Keep working"));
    backend.replaceSession(OTHER_TAKE);
    fireEvent.click(button("Install"));
    await screen.findByText(`Not installed: ${SESSION_REPLACED}`);
    await waitFor(() => expect(banner()).not.toBeNull());
    // No fit of this session is left on the station to speak of, and no click is waiting to be fitted.
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("is not what an ordinary conflict means: the session is read, found to be the same, and nothing more is said", async () => {
    const backend = fakeGloveBackend();
    await toLabelling(backend);
    placeThreeLeft();
    backend.fit.mockRejectedValueOnce(new SettingsHttpError("a fit or an install of this session is still running; try again in a moment", 409));
    fireEvent.click(button("Fit"));
    await screen.findByText("Not fitted: a fit or an install of this session is still running; try again in a moment");
    await waitFor(() => expect(backend.session).toHaveBeenCalledTimes(1));
    await act(async () => undefined);
    expect(banner()).toBeNull();
  });

  it("says nothing when the session cannot be read after the refusal, which the labelling surface already shows", async () => {
    const backend = fakeGloveBackend();
    await toLabelling(backend);
    placeThreeLeft();
    backend.replaceSession(OTHER_TAKE);
    backend.session.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    fireEvent.click(button("Fit"));
    await screen.findByText(`Not fitted: ${SESSION_REPLACED}`);
    await waitFor(() => expect(backend.session).toHaveBeenCalledTimes(1));
    await act(async () => undefined);
    expect(banner()).toBeNull();
  });

  it("is not looked for when the backend gives its sessions no id to tell them apart", async () => {
    const { id: _id, ...unnamed } = GLOVE_SESSION_FIXTURE;
    const backend = fakeGloveBackend({ session: unnamed });
    await toLabelling(backend);
    placeThreeLeft();
    backend.fit.mockRejectedValueOnce(new SettingsHttpError("a fit or an install of this session is still running; try again in a moment", 409));
    fireEvent.click(button("Fit"));
    await screen.findByText("Not fitted: a fit or an install of this session is still running; try again in a moment");
    expect(backend.session).not.toHaveBeenCalled();
  });
});

describe("a session whose sources changed under it", () => {
  const OFFSETS_CHANGED = "The installed wrist offsets changed since this session was prepared. Prepare the frames again.";
  const BUSY = "a fit or an install of this session is still running; try again in a moment";
  /** What the dialog says of such a session, after the backend's reason. */
  const NOTHING_LEFT = "Nothing placed here can be fitted or installed any more. Prepare the frames again";
  // The word that a session was replaced ends alike, so this one is told by how it does not begin.
  const banner = () => screen.queryByText(/^(?!This labelling session was replaced).* Nothing placed here can be fitted or installed any more\.$/);
  const replacedBanner = () => screen.queryByText(/^This labelling session was replaced/);
  const rows = () => within(screen.getByRole("list", { name: "Hands" })).getAllByRole("listitem").map((row) => row.textContent);

  /** Label the left hand, have the headset calibration change, and fit: the backend refuses the clicks. */
  async function toRefusedFit() {
    const backend = fakeGloveBackend();
    const rendered = await toLabelling(backend);
    placeThreeLeft();
    backend.goStale();
    fireEvent.click(button("Fit"));
    await screen.findByText(`Not fitted: ${HEADSET_CHANGED}`);
    return rendered;
  }

  it("says why when a fit is refused for it, and prepares the frames of the same take again when asked", async () => {
    const { backend } = await toRefusedFit();
    const told = await screen.findByRole("alert");
    expect(told.textContent).toBe(`${HEADSET_CHANGED} ${NOTHING_LEFT}`);
    expect(told).toBe(banner());
    // The session is read to learn that it is over: the refusal alone is a conflict like any other.
    expect(backend.session).toHaveBeenCalledTimes(1);
    expect(backend.createSession).toHaveBeenCalledTimes(1);
    fireEvent.click(within(told).getByRole("button", { name: "Prepare the frames again" }));
    // The take already recorded, by name: not the one recorded last, and not a new one.
    expect(backend.createSession).toHaveBeenCalledTimes(2);
    expect(backend.createSession).toHaveBeenLastCalledWith("tok", SAVED_TAKE);
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(banner()).toBeNull();
    expect(screen.getByText(`Frames from ${SAVED_TAKE}.`)).toBeTruthy();
    // None of the clicks placed on the session that ended are carried over, and the new one can be fitted.
    expect(screen.getByText("No frame has clicks yet")).toBeTruthy();
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    expect(screen.queryByText(/^Not fitted:/)).toBeNull();
  });

  it("says why when an install is refused for it", async () => {
    const backend = fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED });
    await toLabelling(backend);
    backend.goStale(OFFSETS_CHANGED);
    fireEvent.click(button("Install"));
    await screen.findByText(`Not installed: ${OFFSETS_CHANGED}`);
    expect((await screen.findByRole("alert")).textContent).toBe(`${OFFSETS_CHANGED} ${NOTHING_LEFT}`);
    // The session as it was read is the one shown: it offers no install, and says why.
    expect(button("Install").getAttribute("aria-disabled")).toBe("true");
  });

  it("says so as soon as such a session is continued, and closes over its fit without asking", async () => {
    const fitted = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 3.1, clicks: 9, frames: 6 }, right: null } };
    const backend = fakeGloveBackend({ overview: { ...GLOVE_OVERVIEW_FIXTURE, session: fitted } });
    backend.goStale();
    const { props } = renderDialog({}, backend);
    fireEvent.click(await screen.findByRole("button", { name: "Continue labelling" }));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(banner()?.textContent).toBe(`${HEADSET_CHANGED} ${NOTHING_LEFT}`);
    // That fit can no longer be installed, so closing leaves nothing of it unfinished.
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("asks only over the clicks when it is closed, since its fit can no longer be installed", async () => {
    const backend = fakeGloveBackend();
    const { props } = await toLabelling(backend);
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    // A click of the hand with no fit: it is not fitted and does not hold Install, which is how the page learns.
    placeTip("Right thumb", 390, 190);
    backend.goStale();
    fireEvent.click(button("Install"));
    await screen.findByText(`Not installed: ${HEADSET_CHANGED}`);
    await waitFor(() => expect(banner()).not.toBeNull());
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe("Discard the clicks that are not fitted?DiscardKeep working");
    fireEvent.click(button("Discard"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("says why the frames could not be prepared again, and leaves the way to record another take", async () => {
    const { backend } = await toRefusedFit();
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("the take holds no frames of the head camera", 409));
    fireEvent.click(await screen.findByRole("button", { name: "Prepare the frames again" }));
    expect(await screen.findByText("The frames could not be prepared: the take holds no frames of the head camera")).toBeTruthy();
    expect(buttonNames()).toEqual(["Close", "Record again", "Try again"]);
    fireEvent.click(button("Try again"));
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(backend.createSession.mock.calls.slice(1)).toEqual([
      ["tok", SAVED_TAKE],
      ["tok", SAVED_TAKE],
    ]);
  });

  it("closes without asking once its frames are being prepared again, are refused, or another take is to be recorded: its fit went with it", async () => {
    const backend = fakeGloveBackend();
    const { props } = await toLabelling(backend);
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    backend.goStale();
    fireEvent.click(button("Install"));
    await screen.findByText(`Not installed: ${HEADSET_CHANGED}`);
    // The build is refused: the session that ended is all there was, and its fit can no longer be installed.
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("the take holds no frames of the head camera", 409));
    fireEvent.click(await screen.findByRole("button", { name: "Prepare the frames again" }));
    await screen.findByText("The frames could not be prepared: the take holds no frames of the head camera");
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("does not ask over the clicks of a session that ended while its frames are prepared again or another take is recorded", async () => {
    const backend = fakeGloveBackend();
    const { props } = await toLabelling(backend);
    placeThreeLeft();
    backend.goStale();
    fireEvent.click(button("Fit"));
    await screen.findByText(`Not fitted: ${HEADSET_CHANGED}`);
    // On the session itself the clicks are still there to be looked at, and closing asks.
    fireEvent.click(button("Close"));
    expect(question()?.textContent).toBe("Discard the clicks that are not fitted?DiscardKeep working");
    fireEvent.click(button("Keep working"));
    // While the frames are prepared, on the card that says they could not be, and on the record step, no click
    // can be reached or kept any more.
    let finish: (session: GloveSession) => void = () => undefined;
    backend.createSession.mockImplementationOnce(() => new Promise<GloveSession>((resolve) => (finish = resolve)));
    backend.createSession.mockRejectedValueOnce(new SettingsHttpError("the take holds no frames of the head camera", 409));
    fireEvent.click(await screen.findByRole("button", { name: "Prepare the frames again" }));
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(1);
    await act(async () => finish({ ...GLOVE_SESSION_FIXTURE, take: SAVED_TAKE }));
    // The session that replaces it starts with no click of the one that ended.
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(screen.getByText("No frame has clicks yet")).toBeTruthy();
    backend.goStale();
    placeThreeLeft();
    fireEvent.click(button("Fit"));
    fireEvent.click(await screen.findByRole("button", { name: "Prepare the frames again" }));
    await screen.findByText("The frames could not be prepared: the take holds no frames of the head camera");
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    fireEvent.click(button("Record again"));
    fireEvent.click(button("Close"));
    expect(question()).toBeNull();
    expect(props.onClose).toHaveBeenCalledTimes(3);
  });

  it("gives way to the word that another session took its place, which leaves nothing to prepare again", async () => {
    const { backend } = await toRefusedFit();
    await waitFor(() => expect(banner()).not.toBeNull());
    backend.replaceSession(OTHER_TAKE);
    fireEvent.click(button("Fit"));
    await screen.findByText(`Not fitted: ${SESSION_REPLACED}`);
    await waitFor(() => expect(replacedBanner()).not.toBeNull());
    expect(banner()).toBeNull();
    expect(screen.queryByRole("button", { name: "Prepare the frames again" })).toBeNull();
    expect(button("Open the current session")).toBeTruthy();
  });

  it("keeps what a later fit answered when the look after an earlier refusal answers late", async () => {
    const backend = fakeGloveBackend();
    await toLabelling(backend);
    placeThreeLeft();
    const looks: Array<(session: GloveSession) => void> = [];
    backend.session.mockImplementation(() => new Promise<GloveSession>((resolve) => looks.push(resolve)));
    backend.fit.mockRejectedValueOnce(new SettingsHttpError(BUSY, 409));
    fireEvent.click(button("Fit"));
    await screen.findByText(`Not fitted: ${BUSY}`);
    expect(looks).toHaveLength(1);
    fireEvent.click(button("Fit"));
    await screen.findByText("RMS 4.3 px over 3 clicks on 1 frame");
    // The read was sent before that fit: what it says of the session is older than the fit's own answer.
    await act(async () => looks[0]({ ...GLOVE_SESSION_FIXTURE, take: SAVED_TAKE, stale: HEADSET_CHANGED, install: { allowed: false, reason: HEADSET_CHANGED } }));
    expect(banner()).toBeNull();
    expect(rows()[0]).toContain("RMS 4.3 px over 3 clicks on 1 frame");
  });
});

describe("Escape while labelling", () => {
  it("cancels a selected fingertip instead of closing, and closes on the next one", async () => {
    const { props } = await toLabelling();
    fireEvent.click(tip("Left index"));
    expect(tip("Left index").getAttribute("aria-pressed")).toBe("true");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(tip("Left index").getAttribute("aria-pressed")).toBe("false");
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("cancels a selection without raising the discard question over unfitted clicks", async () => {
    await toLabelling();
    placeTip("Left index", 180, 190);
    fireEvent.click(tip("Left thumb"));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).toBeNull();
    expect(tip("Left thumb").getAttribute("aria-pressed")).toBe("false");
  });

  it("lets go of the fingertip the labelling picked after a click before it asks about closing over that click", async () => {
    const { props } = await toLabelling();
    fireEvent.keyDown(window, { key: "2" });
    const svg = screen.getByRole("group", { name: "Hands and clicks" });
    svg.getBoundingClientRect = () => ({ left: 0, top: 0, width: 640, height: 480, right: 640, bottom: 480, x: 0, y: 0, toJSON: () => ({}) });
    fireEvent.click(svg, { clientX: 180.5, clientY: 190.5 });
    // The hand's next fingertip is picked for the next click, and Escape is the labelling's while it is.
    expect(pick("Left middle").getAttribute("aria-pressed")).toBe("true");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(anyPicked()).toBe(false);
    expect(question()).toBeNull();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()?.textContent).toBe("Discard the clicks that are not fitted?DiscardKeep working");
    expect(props.onClose).not.toHaveBeenCalled();
  });

  it("takes the reset question away instead of closing", async () => {
    const { props } = await toLabelling();
    fireEvent.click(button("Reset"));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("group", { name: "Reset the fit?" })).toBeNull();
    expect(props.onClose).not.toHaveBeenCalled();
  });
});

describe("focus", () => {
  it("starts on the dialog and returns to the control that opened it", () => {
    const opener = document.createElement("button");
    document.body.append(opener);
    opener.focus();
    const { unmount } = renderDialog();
    expect(document.activeElement).toBe(dialog());
    unmount();
    expect(document.activeElement).toBe(opener);
    opener.remove();
  });

  it("stays inside the dialog when a step ends and takes the focused control with it", async () => {
    renderDialog();
    const record = await screen.findByRole("button", { name: "Record a take" });
    record.focus();
    fireEvent.click(record);
    expect(document.activeElement).toBe(dialog());
    const saved = button("recorder: saved");
    saved.focus();
    fireEvent.click(saved);
    expect(document.activeElement).toBe(dialog());
    await screen.findByRole("button", { name: "Left index fingertip" });
    expect(dialog().contains(document.activeElement)).toBe(true);
  });
});
