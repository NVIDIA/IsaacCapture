// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The cameras-first operator page: the status bar, the camera stage, the control dock and the side drawer that
 * holds the hand view, the 3D view and raw data. useCaptureSession is mocked so each test controls the snapshot directly.
 */
import { afterEach, describe, expect, it, vi, type Mock } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import App from "./App";
import { CAMERA_RECORDING_FIXTURE, OVERVIEW_FIXTURE, RECTIFICATION_FIXTURE } from "./calibrationTestDoubles";
import type { CalibrationDialogProps } from "./calibrationTypes";
import type { PreviewSnapshot } from "./captureProtocol";
import { DAY_REPORT_FIXTURE, UPTIME_FIXTURE } from "./dayReportTestDoubles";
import { GLOVES_MISSING } from "./glovesTestDoubles";
import { ABSENT_HAND, handDisplay, handSample, syntheticHand } from "./handTestDoubles";
import { CAMERA_STOPPED, HEADSET_FROZEN, RECOVER_RUNS_CHECKS, SESSION, earlierTake, pendingTake, takeResult } from "./recordingTestDoubles";
import type { RecordingSnapshot } from "./recordingTypes";
import { OPERATOR_SETTINGS_FIXTURE, OPERATOR_WITH_CAMERAS_FIXTURE, STATIONS_FIXTURE, TOOLS_FIXTURE } from "./settingsTestDoubles";
import { SETUP_HELD, SETUP_READY } from "./setupTestDoubles";
import { ENDED_SENTENCE, UPLOAD_ANSWERS } from "./uploadTestDoubles";
import { UPLOAD_IDLE_REFRESH_MS } from "./useUploadStatus";
import { useCaptureSession, type CaptureSessionState } from "./useCaptureSession";

vi.mock("./useCaptureSession", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./useCaptureSession")>();
  return { ...actual, useCaptureSession: vi.fn() };
});

// The glove tool has its own tests; the page's part is only to mount it and what it hands it, shown here as text.
vi.mock("./GloveOffsetDialog", async () => {
  const { createElement } = await import("react");
  return {
    GloveOffsetDialog: ({ onClose, controlToken, operatorName }: CalibrationDialogProps) =>
      createElement("div", { role: "dialog", "aria-label": "Controller–glove offset" }, createElement("p", null, `token ${controlToken} operator ${operatorName}`), createElement("button", { type: "button", onClick: onClose }, "Close")),
  };
});

/** The window's width as the test environment gives it; a test that changes it gets this back afterwards. */
const DEFAULT_WINDOW_WIDTH = window.innerWidth;

/** Sets the width the page reads from the window. */
function windowWidth(width: number) {
  Object.defineProperty(window, "innerWidth", { configurable: true, value: width });
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.unstubAllGlobals();
  // Here and not at the end of a test, where a failed assertion would skip it and leave the width to the next.
  windowWidth(DEFAULT_WINDOW_WIDTH);
});

function snapshot(overrides: Partial<PreviewSnapshot> = {}): PreviewSnapshot {
  return {
    version: 1,
    type: 3,
    backend_instance_id: "b1",
    revision: 1,
    station_label: "Station",
    profile_label: "Profile",
    connecting: false,
    started: { session_id: "s1", running: true, mode: 0, streams: [] },
    status: { session_id: "s1", type: 3, running: true, startup_stage: null, message: null, status: null },
    stopped: null,
    error_message: null,
    binary_generation: 1,
    tracking: null,
    cameras: [],
    visualization: null,
    ...overrides,
  };
}

function recording(overrides: Partial<RecordingSnapshot> = {}): RecordingSnapshot {
  return {
    batchId: "b1",
    episodePhase: "IDLE",
    currentEpisodeId: null,
    currentEpisodeElapsedMs: null,
    currentEpisodeEnding: false,
    taskText: "Place the object",
    taskDetails: "",
    defaultOperator: null,
    autoFillOperatorName: false,
    practice: false,
    savedCount: 3,
    flaggedCount: 0,
    quarantinedCount: 0,
    rejectedCount: 0,
    lastResult: null,
    pendingTakes: [],
    checkingTakes: [],
    checkedTakes: [],
    readyToRecord: true,
    notReadyReason: null,
    revision: 1,
    ...overrides,
  };
}

/** Set what the capture session reports from the next render on. */
function stubSession(overrides: Partial<CaptureSessionState> = {}) {
  (useCaptureSession as unknown as Mock).mockReturnValue({
    phase: "connected",
    snapshot: snapshot(),
    receivedAtMs: Date.now(),
    receivedAtMonotonic: performance.now(),
    diagnostic: null,
    trackingSample: null,
    recordingSnapshot: recording(),
    recordingSnapshotReceivedAtMonotonic: performance.now(),
    retry: vi.fn(),
    sendRecordingCommand: vi.fn().mockRejectedValue(new Error("not connected")),
    operatorToken: "op",
    setOperatorToken: vi.fn(),
    clearOperatorToken: vi.fn(),
    controlToken: "token",
    setControlToken: vi.fn(),
    clearControlToken: vi.fn(),
    ...overrides,
  });
}

function mount(overrides: Partial<CaptureSessionState> = {}) {
  stubSession(overrides);
  return render(<App />);
}

describe("operator page layout", () => {
  it("puts the status bar, the camera stage, the controls and the side panel on one page", () => {
    const { container } = mount();
    expect(screen.getByRole("region", { name: "Operator status" })).not.toBeNull();
    expect(container.querySelector(".op-stage .camera-grid")).not.toBeNull();
    expect(container.querySelector(".op-dock .recording-panel")).not.toBeNull();
    expect(container.querySelector(".op-body > .op-main")).not.toBeNull();
    expect(container.querySelector(".op-body > .op-sidebar")).not.toBeNull();
    expect(screen.getByRole("separator", { name: "Resize side panel" })).not.toBeNull();
  });

  it("shows the side panel until it is closed, the 3D view above the details under the hand view, with no drawer over the page", () => {
    const { container } = mount({ snapshot: snapshot({ visualization: { status: "ready", url: "http://lab:8085/", diagnostic: null } }) });
    const panels = Array.from(container.querySelectorAll(".op-sidebar .op-panel")).map((p) => p.getAttribute("aria-label"));
    expect(panels).toEqual(["Hand view", "3D view", "Details"]);
    expect(container.querySelector(".op-sidebar iframe")).not.toBeNull();
    expect(screen.getByText("Tracking data")).not.toBeNull();
    expect(screen.queryByRole("button", { name: "Details" })).toBeNull();
    expect(screen.queryByRole("group", { name: "More views" })).toBeNull();
  });

  it("shows no sidebar or divider while the feed is unavailable", () => {
    const { container } = mount({ phase: "unavailable", snapshot: null, recordingSnapshot: null });
    expect(container.querySelector(".op-sidebar")).toBeNull();
    expect(screen.queryByRole("separator")).toBeNull();
  });

  it("offers no button for a side panel that is not there while the feed is unavailable", () => {
    window.localStorage.setItem("egocap.sidebar", "closed");
    const { container } = mount({ phase: "unavailable", snapshot: null, recordingSnapshot: null });
    expect(screen.queryByRole("button", { name: /side panel/ })).toBeNull();
    expect(container.querySelector(".op-rail")).toBeNull();
    expect(container.querySelector(".op-body")?.className).not.toContain("op-body--sidebar-closed");
  });

  it("frames the cameras in red only for a live take", () => {
    const live = mount({ recordingSnapshot: recording({ episodePhase: "RECORDING", currentEpisodeElapsedMs: 5000 }) });
    expect(live.container.querySelector(".op-stage")?.className).toContain("op-stage--recording");
    cleanup();
    const idle = mount();
    expect(idle.container.querySelector(".op-stage")?.className).not.toContain("op-stage--recording");
    cleanup();
    const stale = mount({
      phase: "reconnecting",
      recordingSnapshot: recording({ episodePhase: "RECORDING", currentEpisodeElapsedMs: 5000 }),
    });
    expect(stale.container.querySelector(".op-stage")?.className).not.toContain("op-stage--recording");
    expect(screen.getByText("NO FEED")).not.toBeNull();
  });

  it("says SET UP, not READY, until an operator and control token are entered", () => {
    mount({ operatorToken: null, controlToken: null });
    expect(screen.getByText("SET UP")).not.toBeNull();
    expect(screen.queryByText("READY")).toBeNull();
  });

  it("shows SAVING at once when Stop is pressed, before the backend finishes", async () => {
    mount({
      recordingSnapshot: recording({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 8000 }),
      sendRecordingCommand: vi.fn().mockReturnValue(new Promise(() => {})), // the backend is still writing the take
    });
    expect(screen.getByText("REC")).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /^Stop\/Save/ }));
    await waitFor(() => expect(screen.getByText("SAVING")).not.toBeNull());
    expect(screen.queryByText("REC")).toBeNull();
  });
});

/** The side panel's sections, top to bottom. */
const sidePanels = (container: HTMLElement) => Array.from(container.querySelectorAll(".op-sidebar .op-panel")).map((panel) => panel.getAttribute("aria-label"));

describe("hand view on the recording screen", () => {
  const hands = () => handSample(handDisplay(syntheticHand("left")), handDisplay(syntheticHand("right")));

  it("leads the side panel, in a panel of its own, and draws nothing on the camera stage", () => {
    const { container } = mount({ trackingSample: hands() });
    expect(sidePanels(container)).toEqual(["Hand view", "3D view", "Details"]);
    expect(screen.getByRole("complementary", { name: "Hand view, 3D view and details" })).not.toBeNull();
    expect(screen.getByRole("img", { name: "Both hands as the gloves report them. Left hand tracked; right hand tracked." })).not.toBeNull();
    expect(container.querySelector(".op-stage svg")).toBeNull();
    expect(container.querySelector(".op-stage .hand-view")).toBeNull();
  });

  it("says which glove sends nothing", () => {
    mount({ trackingSample: handSample(ABSENT_HAND, handDisplay(syntheticHand("right"))) });
    expect(screen.getByRole("img", { name: "Both hands as the gloves report them. The left glove sends nothing; right hand tracked." })).not.toBeNull();
    expect(screen.getByText("No data from the left glove")).not.toBeNull();
  });

  it("does not draw hands from a feed that is no longer live", () => {
    mount({ phase: "reconnecting", trackingSample: hands() });
    expect(screen.getByRole("img", { name: /No current tracking data for the left hand; none for the right hand\.$/ })).not.toBeNull();
    expect(screen.queryByText(/No data from the (left|right) glove/)).toBeNull();
  });

  it("hides from its own button, remembers that, and hands focus to the side panel it was in", () => {
    const { container } = mount({ trackingSample: hands() });
    // One live region speaks for the side panel, and it is outside the panel, which leaves the page when closed.
    expect(container.querySelectorAll(".op-body [role='status']")).toHaveLength(1);
    expect(container.querySelector(".op-sidebar [role='status']")).toBeNull();
    expect(container.querySelector(".op-rail [role='status']")?.textContent).toBe("");
    const hide = screen.getByRole("button", { name: "Hide the hand view" });
    hide.focus();
    fireEvent.click(hide);
    expect(sidePanels(container)).toEqual(["3D view", "Details"]);
    expect(container.querySelector(".hand-view")).toBeNull();
    expect(window.localStorage.getItem("egocap.handView")).toBe("off");
    // The button is gone with the panel: focus is on the side panel, not dropped to the top of the page.
    expect(document.activeElement).toBe(screen.getByRole("complementary", { name: "3D view and details" }));
    expect(container.querySelector(".op-rail [role='status']")?.textContent).toBe("The hand view is hidden. Show it again in Settings, under Display.");
    // The rest of the page is as it was.
    expect(container.querySelector(".op-stage .camera-grid")).not.toBeNull();
    expect(container.querySelector(".op-dock .recording-panel")).not.toBeNull();
  });

  it("stays hidden on the next load, and comes back from Settings, Display", () => {
    window.localStorage.setItem("egocap.handView", "off");
    const { container } = mount({ trackingSample: hands() });
    expect(sidePanels(container)).toEqual(["3D view", "Details"]);
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    const dialog = screen.getByRole("dialog", { name: "Settings" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Display" }));
    const setting = within(dialog).getByRole("checkbox", { name: "Show the hand view" }) as HTMLInputElement;
    expect(setting.checked).toBe(false);
    fireEvent.click(setting);
    expect(setting.checked).toBe(true);
    // The page behind the dialog follows at once, and the choice is remembered.
    expect(sidePanels(container)).toEqual(["Hand view", "3D view", "Details"]);
    expect(window.localStorage.getItem("egocap.handView")).toBe("on");
    fireEvent.click(setting);
    expect(sidePanels(container)).toEqual(["3D view", "Details"]);
    expect(window.localStorage.getItem("egocap.handView")).toBe("off");
  });

  it("shows the setting switched off after Hide was pressed", () => {
    mount({ trackingSample: hands() });
    fireEvent.click(screen.getByRole("button", { name: "Hide the hand view" }));
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Display" }));
    expect((screen.getByRole("checkbox", { name: "Show the hand view" }) as HTMLInputElement).checked).toBe(false);
  });
});

describe("opening and closing the side panel", () => {
  const ready = () => snapshot({ visualization: { status: "ready", url: "http://lab:8085/", diagnostic: null } });
  const closeButton = () => screen.getByRole("button", { name: "Close side panel" });
  const openButton = () => screen.getByRole("button", { name: "Open side panel" });
  const said = (container: HTMLElement) => container.querySelector(".op-rail [role='status']")?.textContent;
  const widthOf = (container: HTMLElement) => (container.querySelector(".op-body") as HTMLElement).style.getPropertyValue("--op-sidebar-width");

  it("is open by default, with a button on its edge that names the panel it closes", () => {
    const { container } = mount({ snapshot: ready() });
    expect(container.querySelector(".op-body")?.className).not.toContain("op-body--sidebar-closed");
    expect(screen.queryByRole("button", { name: "Open side panel" })).toBeNull();
    expect(closeButton().getAttribute("aria-expanded")).toBe("true");
    expect(document.getElementById(closeButton().getAttribute("aria-controls") ?? "")).toBe(container.querySelector(".op-sidebar"));
    // The button sits on the boundary, ahead of the divider and the panel it closes.
    expect(container.querySelector(".op-body > .op-main + .op-rail + .op-sidebar")).not.toBeNull();
    expect(container.querySelector(".op-rail > .op-sidebar-toggle")).toBe(closeButton());
    // The arrow is decoration: the button is named by its words alone.
    expect(closeButton().querySelector("[aria-hidden='true']")?.textContent).toBe("»");
  });

  it("closes from its button: the panel, its divider and the 3D view leave the page, and the main column is marked full width", () => {
    const { container } = mount({ snapshot: ready(), trackingSample: handSample(handDisplay(syntheticHand("left")), handDisplay(syntheticHand("right"))) });
    expect(container.querySelector(".op-sidebar iframe")).not.toBeNull();
    fireEvent.click(closeButton());
    expect(container.querySelector(".op-body")?.className).toContain("op-body--sidebar-closed");
    // Gone for a screen reader too: no landmark, no divider, nothing left inside the hidden element.
    expect(screen.queryByRole("complementary")).toBeNull();
    expect(screen.queryByRole("separator")).toBeNull();
    const panel = container.querySelector(".op-sidebar") as HTMLElement;
    expect(panel.hidden).toBe(true);
    expect(panel.childElementCount).toBe(0);
    // The 3D view is not kept alive behind a closed panel.
    expect(container.querySelector("iframe")).toBeNull();
    expect(container.querySelector(".hand-view")).toBeNull();
    // The rest of the page is as it was.
    expect(container.querySelector(".op-stage .camera-grid")).not.toBeNull();
    expect(container.querySelector(".op-dock .recording-panel")).not.toBeNull();
    expect(screen.getByRole("region", { name: "Operator status" })).not.toBeNull();
    // The same button now opens it, and still names an element that exists.
    expect(screen.queryByRole("button", { name: "Close side panel" })).toBeNull();
    expect(openButton().getAttribute("aria-expanded")).toBe("false");
    expect(document.getElementById(openButton().getAttribute("aria-controls") ?? "")).toBe(panel);
    expect(openButton().querySelector("[aria-hidden='true']")?.textContent).toBe("«");
  });

  it("opens again from the same place, with the hand view, the 3D view and the details back in order", () => {
    const { container } = mount({ snapshot: ready() });
    fireEvent.click(closeButton());
    fireEvent.click(openButton());
    expect(container.querySelector(".op-body")?.className).not.toContain("op-body--sidebar-closed");
    expect((container.querySelector(".op-sidebar") as HTMLElement).hidden).toBe(false);
    expect(sidePanels(container)).toEqual(["Hand view", "3D view", "Details"]);
    expect(container.querySelector(".op-sidebar iframe")).not.toBeNull();
    expect(screen.getByRole("complementary", { name: "Hand view, 3D view and details" })).not.toBeNull();
    expect(screen.getByRole("separator", { name: "Resize side panel" })).not.toBeNull();
    expect(closeButton().getAttribute("aria-expanded")).toBe("true");
  });

  it("moves focus to the button that undoes the change, when closing and when opening", () => {
    mount();
    const settings = screen.getByRole("button", { name: "Settings" });
    settings.focus();
    fireEvent.click(closeButton());
    expect(document.activeElement).toBe(openButton());
    settings.focus();
    fireEvent.click(openButton());
    expect(document.activeElement).toBe(closeButton());
  });

  it("says what happened in a polite status line, and nothing before the operator acts", () => {
    const { container } = mount();
    expect(container.querySelector(".op-rail [role='status']")).not.toBeNull();
    expect(said(container)).toBe("");
    fireEvent.click(closeButton());
    expect(said(container)).toBe("The side panel is closed. The cameras take the full width.");
    fireEvent.click(openButton());
    expect(said(container)).toBe("The side panel is open.");
  });

  it("remembers the choice in this browser and starts closed on the next load, without announcing it", () => {
    const first = mount();
    fireEvent.click(closeButton());
    expect(window.localStorage.getItem("egocap.sidebar")).toBe("closed");
    first.unmount();
    const { container } = mount({ snapshot: ready() });
    expect(container.querySelector(".op-body")?.className).toContain("op-body--sidebar-closed");
    expect(screen.queryByRole("complementary")).toBeNull();
    expect(container.querySelector("iframe")).toBeNull();
    expect(said(container)).toBe("");
    fireEvent.click(openButton());
    expect(window.localStorage.getItem("egocap.sidebar")).toBe("open");
  });

  it("still opens and closes when the browser blocks storage, starting open", () => {
    const blocked = () => {
      throw new Error("blocked");
    };
    const getItem = vi.spyOn(Storage.prototype, "getItem").mockImplementation(blocked);
    const setItem = vi.spyOn(Storage.prototype, "setItem").mockImplementation(blocked);
    try {
      const { container } = mount();
      expect(container.querySelector(".op-body")?.className).not.toContain("op-body--sidebar-closed");
      fireEvent.click(closeButton());
      expect(container.querySelector(".op-body")?.className).toContain("op-body--sidebar-closed");
      fireEvent.click(openButton());
      expect(screen.getByRole("complementary", { name: "Hand view, 3D view and details" })).not.toBeNull();
    } finally {
      getItem.mockRestore();
      setItem.mockRestore();
    }
  });

  it("keeps the chosen width while closed and gives it back on opening", () => {
    windowWidth(1600);
    const { container } = mount();
    fireEvent.keyDown(screen.getByRole("separator", { name: "Resize side panel" }), { key: "ArrowLeft", shiftKey: true });
    expect(widthOf(container)).toBe("556px");
    fireEvent.click(closeButton());
    expect(window.localStorage.getItem("egocap.sidebarWidth")).toBe("556");
    fireEvent.click(openButton());
    expect(widthOf(container)).toBe("556px");
    expect(screen.getByRole("separator", { name: "Resize side panel" }).getAttribute("aria-valuenow")).toBe("556");
  });

  it("opens at the remembered width when it was closed on the last load", () => {
    windowWidth(1600);
    window.localStorage.setItem("egocap.sidebarWidth", "620");
    window.localStorage.setItem("egocap.sidebar", "closed");
    const { container } = mount();
    fireEvent.click(openButton());
    expect(widthOf(container)).toBe("620px");
  });

  it("refits a closed panel's width to a smaller window, so it opens leaving the main column its room", () => {
    windowWidth(1600);
    const { container } = mount();
    fireEvent.keyDown(screen.getByRole("separator", { name: "Resize side panel" }), { key: "End" });
    fireEvent.click(closeButton());
    windowWidth(1200);
    fireEvent(window, new Event("resize"));
    fireEvent.click(openButton());
    expect(widthOf(container)).toBe("640px"); // 1200 - 560
    // The refit is the window's doing, not the operator's choice.
    expect(window.localStorage.getItem("egocap.sidebarWidth")).toBe("1000");
  });

  it("leaves the hand view's own setting alone: shown stays shown and hidden stays hidden across a close and open", () => {
    const { container } = mount();
    fireEvent.click(closeButton());
    expect(window.localStorage.getItem("egocap.handView")).toBeNull();
    fireEvent.click(openButton());
    expect(sidePanels(container)).toEqual(["Hand view", "3D view", "Details"]);
    fireEvent.click(screen.getByRole("button", { name: "Hide the hand view" }));
    fireEvent.click(closeButton());
    expect(window.localStorage.getItem("egocap.handView")).toBe("off");
    fireEvent.click(openButton());
    expect(sidePanels(container)).toEqual(["3D view", "Details"]);
    expect(window.localStorage.getItem("egocap.handView")).toBe("off");
    expect(screen.getByRole("complementary", { name: "3D view and details" })).not.toBeNull();
  });

  it("opens and closes from Settings, Display, with the page behind following at once and focus staying in the dialog", () => {
    const { container } = mount();
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    const dialog = screen.getByRole("dialog", { name: "Settings" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Display" }));
    const setting = within(dialog).getByRole("checkbox", { name: "Show the side panel" }) as HTMLInputElement;
    expect(setting.checked).toBe(true);
    setting.focus();
    fireEvent.click(setting);
    expect(setting.checked).toBe(false);
    expect(container.querySelector(".op-body")?.className).toContain("op-body--sidebar-closed");
    expect((container.querySelector(".op-sidebar") as HTMLElement).hidden).toBe(true);
    expect(window.localStorage.getItem("egocap.sidebar")).toBe("closed");
    expect(said(container)).toBe("The side panel is closed. The cameras take the full width.");
    // The dialog owns focus: the page's button does not take it.
    expect(dialog.contains(document.activeElement)).toBe(true);
    fireEvent.click(setting);
    expect(setting.checked).toBe(true);
    expect(container.querySelector(".op-body")?.className).not.toContain("op-body--sidebar-closed");
    expect(window.localStorage.getItem("egocap.sidebar")).toBe("open");
    // The hand view's switch beside it is a separate setting.
    expect((within(dialog).getByRole("checkbox", { name: "Show the hand view" }) as HTMLInputElement).checked).toBe(true);
  });

  it("shows the setting switched off after the panel was closed from its button", () => {
    mount();
    fireEvent.click(closeButton());
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Display" }));
    expect((screen.getByRole("checkbox", { name: "Show the side panel" }) as HTMLInputElement).checked).toBe(false);
  });

  it("leaves the recording shortcuts working while the panel is closed and its button has focus", () => {
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    mount({ sendRecordingCommand: send, recordingSnapshot: recording({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 0 }) });
    fireEvent.click(closeButton());
    expect(document.activeElement).toBe(openButton());
    fireEvent.keyDown(window, { key: "w" });
    expect(send).toHaveBeenCalledTimes(1);
    // Closing and opening are layout only: neither sends a command.
    fireEvent.click(openButton());
    expect(send).toHaveBeenCalledTimes(1);
  });

  describe("Space, the voice shortcut, after the button was used", () => {
    /** A recognizer that does nothing: its presence is what makes the page offer voice commands. */
    class SilentRecognition {
      continuous = false;
      interimResults = false;
      lang = "";
      onstart = null;
      onspeechstart = null;
      onresult = null;
      onerror = null;
      onend = null;
      start(): void {}
      stop(): void {}
    }
    const voice = () => screen.getByRole("button", { name: /^voice:/i }).getAttribute("aria-pressed");
    const isClosed = (container: HTMLElement) => (container.querySelector(".op-body")?.className ?? "").includes("op-body--sidebar-closed");

    /** A press with a mouse or a finger, as a browser delivers it: the button takes focus, then a click that
     * counts one press. */
    function pointerClick(button: HTMLElement) {
      button.focus();
      fireEvent.click(button, { detail: 1 });
    }

    /** A key pressed and let go where focus is, with what a browser does by itself: Enter or Space on a focused
     * button presses it (a click that counts no pointer press), unless the page took the key for itself. */
    function pressKey(key: " " | "Enter") {
      const target = document.activeElement ?? document.body;
      const untaken = fireEvent.keyDown(target, { key });
      fireEvent.keyUp(target, { key });
      if (untaken && target instanceof HTMLButtonElement) fireEvent.click(target, { detail: 0 });
    }

    function mountWithVoice() {
      vi.stubGlobal("SpeechRecognition", SilentRecognition);
      return mount();
    }

    it("switches voice and leaves the panel closed after a pointer click on Close", () => {
      const { container } = mountWithVoice();
      expect(voice()).toBe("false");
      pointerClick(closeButton());
      expect(isClosed(container)).toBe(true);
      pressKey(" ");
      expect(voice()).toBe("true");
      expect(isClosed(container)).toBe(true);
      // And off again: the key is the page's, press after press.
      pressKey(" ");
      expect(voice()).toBe("false");
      expect(isClosed(container)).toBe(true);
    });

    it("switches voice and leaves the panel open after a pointer click on the edge tab", () => {
      window.localStorage.setItem("egocap.sidebar", "closed");
      const { container } = mountWithVoice();
      pointerClick(openButton());
      expect(isClosed(container)).toBe(false);
      pressKey(" ");
      expect(voice()).toBe("true");
      expect(isClosed(container)).toBe(false);
    });

    it("leaves focus on no button after a pointer click, so the next key is the page's", () => {
      mountWithVoice();
      pointerClick(closeButton());
      expect(document.activeElement).toBe(document.body);
      pointerClick(openButton());
      expect(document.activeElement).toBe(document.body);
    });

    it("stays a button for someone who reached it with Tab: Enter and Space press it, and voice is left alone", () => {
      const { container } = mountWithVoice();
      closeButton().focus();
      pressKey("Enter");
      expect(isClosed(container)).toBe(true);
      // Focus stays on the button that undoes what was just done.
      expect(document.activeElement).toBe(openButton());
      pressKey(" ");
      expect(isClosed(container)).toBe(false);
      expect(document.activeElement).toBe(closeButton());
      pressKey(" ");
      expect(isClosed(container)).toBe(true);
      expect(voice()).toBe("false");
    });

    it("switches voice while the divider has focus, which no key but its own moves", () => {
      const { container } = mountWithVoice();
      const divider = screen.getByRole("separator", { name: "Resize side panel" });
      const width = widthOf(container);
      divider.focus();
      pressKey(" ");
      expect(voice()).toBe("true");
      expect(isClosed(container)).toBe(false);
      expect(widthOf(container)).toBe(width);
    });
  });

  it("keeps the red frame of a live take around the cameras while closed", () => {
    const { container } = mount({ recordingSnapshot: recording({ episodePhase: "RECORDING", currentEpisodeElapsedMs: 5000 }) });
    fireEvent.click(closeButton());
    expect(container.querySelector(".op-stage")?.className).toContain("op-stage--recording");
  });
});

/** Answer the routes a test names and leave every other request unanswered, as a backend that is still starting would. */
function stubRoutes(routes: Record<string, unknown>) {
  const fetched = vi.fn(async (url: string, _init?: RequestInit) => (url in routes ? new Response(JSON.stringify(routes[url]), { status: 200 }) : new Response("{}", { status: 503 })));
  vi.stubGlobal("fetch", fetched);
  return fetched;
}

/** How many times a route has been read. */
const readsOf = (fetched: ReturnType<typeof stubRoutes>, route: string) => fetched.mock.calls.filter(([url]) => url === route).length;

describe("the last take's outcome on the page", () => {
  /** A snapshot with an interrupted take of the open session that can be recovered. */
  const held = () => {
    const take = pendingTake({ phase: "SEALED", recoverable: true, recoverNote: RECOVER_RUNS_CHECKS, durationMs: 2000 });
    return recording({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false, lastResult: takeResult("interrupted"), pendingTakes: [take] });
  };

  it("is drawn above the cameras, between the status and the stage, and takes no room while there is none", () => {
    const { container } = mount();
    const slot = container.querySelector(".op-main > .op-outcome") as HTMLElement;
    expect(slot.childElementCount).toBe(0);
    expect(slot.nextElementSibling?.className).toContain("op-stage");
    cleanup();
    const flagged = mount({ recordingSnapshot: recording({ flaggedCount: 1, lastResult: takeResult("flagged") }) });
    const drawn = flagged.container.querySelector(".op-main > .op-outcome") as HTMLElement;
    expect(within(drawn).getByRole("heading").textContent).toBe("Take 1 kept, but flagged0:02");
    expect(within(drawn).getByText(HEADSET_FROZEN)).not.toBeNull();
    // Not in the dock as well: the outcome is said in one place.
    expect(flagged.container.querySelector(".op-dock .take-outcome")).toBeNull();
  });

  it("offers Recover and Discard for the interrupted take where the outcome is, and sends Recover on the session's socket", async () => {
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { container } = mount({ sendRecordingCommand: send, recordingSnapshot: held() });
    const drawn = container.querySelector(".op-outcome") as HTMLElement;
    expect(within(drawn).getByText(CAMERA_STOPPED)).not.toBeNull();
    fireEvent.click(within(drawn).getByRole("button", { name: "Recover take 1" }));
    expect(send).toHaveBeenCalledWith("recover_pending", { batch_id: "b1", episode_id: `${SESSION}/episode_1` });
    // The status bar shows the command at once, before the backend's snapshot changes.
    expect(await screen.findByText("RECOVERING")).not.toBeNull();
  });

  it("makes the page behind the discard question inert, and sends Discard only after the answer", async () => {
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { container } = mount({ sendRecordingCommand: send, recordingSnapshot: held() });
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    const question = screen.getByRole("alertdialog", { name: "Discard take 1?" });
    await waitFor(() => expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(true));
    expect(container.querySelector(".op-body")?.contains(question)).toBe(false);
    // The recording shortcuts are suspended: New batch would leave the take behind.
    fireEvent.keyDown(window, { key: "r" });
    expect(send).not.toHaveBeenCalled();
    fireEvent.click(within(question).getByRole("button", { name: "Discard take 1" }));
    expect(send).toHaveBeenCalledWith("discard_pending", { batch_id: "b1", episode_id: `${SESSION}/episode_1` });
    await waitFor(() => expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(false));
  });

  it("opens End of day from the line about earlier sessions, where their takes are rows with the same two commands", async () => {
    stubRoutes({ "/api/day-report": DAY_REPORT_FIXTURE });
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    mount({ sendRecordingCommand: send, recordingSnapshot: recording({ pendingTakes: [earlierTake()] }) });
    fireEvent.click(screen.getByRole("button", { name: "Review in End of day" }));
    const dialog = screen.getByRole("dialog", { name: "End of day" });
    const card = within(dialog).getByRole("region", { name: "Takes waiting for a decision" });
    expect(within(card).getByText(RECOVER_RUNS_CHECKS)).not.toBeNull();
    fireEvent.click(within(card).getByRole("button", { name: "Recover take 7" }));
    // The batch is the current one, also for a take of an earlier session.
    expect(send).toHaveBeenCalledWith("recover_pending", { batch_id: "b1", episode_id: "session_20260308-170200_def456/episode_7" });
    await waitFor(() => expect(within(card).getByRole("button", { name: "Recover take 7" }).getAttribute("aria-busy")).toBe("false"));
  });

  it("holds the two commands in End of day while a take is being recorded, and says why", async () => {
    stubRoutes({ "/api/day-report": DAY_REPORT_FIXTURE, "/api/setup": SETUP_READY });
    mount({ recordingSnapshot: recording({ episodePhase: "RECORDING", currentEpisodeId: "e2", currentEpisodeElapsedMs: 0, pendingTakes: [earlierTake()] }) });
    fireEvent.click(await screen.findByRole("button", { name: /Step 4, Wrap up/ }));
    const card = await screen.findByRole("region", { name: "Takes waiting for a decision" });
    expect((within(card).getByRole("button", { name: "Discard take 7" }) as HTMLButtonElement).disabled).toBe(true);
    expect(within(card).getByText("Finish the take being recorded first")).not.toBeNull();
  });
});

describe("upload's line in the header", () => {
  it("shows the backend's words beside a shape, read with the control token, and opens the Upload tab", async () => {
    const fetched = stubRoutes({ "/api/upload": UPLOAD_ANSWERS.paused_recording });
    mount();
    const line = await screen.findByRole("button", { name: "Upload paused while recording" });
    expect(line.querySelector("svg")?.getAttribute("class")).toBe("outcome-icon upload-mark upload-mark--paused");
    expect(line.closest("header")?.className).toBe("app-header");
    const [, init] = fetched.mock.calls.find(([url]) => url === "/api/upload") ?? [];
    expect((init?.headers as Record<string, string>)["X-Control-Token"]).toBe("token");
    fireEvent.click(line);
    const settings = screen.getByRole("dialog", { name: "Settings" });
    expect(within(settings).getByRole("button", { name: "Upload" }).getAttribute("aria-current")).toBe("page");
    expect(await within(settings).findByRole("heading", { name: "Uploading is paused while a take is being recorded." })).toBeTruthy();
  });

  it("says that takes are held, with the attention shape and the backend's words, and opens the tab that says what to do", async () => {
    stubRoutes({ "/api/upload": UPLOAD_ANSWERS.takes_held });
    mount();
    const line = await screen.findByRole("button", { name: "Upload needs attention: 3 takes held" });
    // The shape is the mark's own outline, beside the words: neither is the colour alone.
    expect(line.className).toBe("upload-line upload-line--attention");
    expect(line.querySelector("svg")?.getAttribute("class")).toBe("outcome-icon upload-mark upload-mark--attention");
    expect(line.querySelector(".upload-line-text")?.textContent).toBe("Upload needs attention: 3 takes held");
    fireEvent.click(line);
    const settings = screen.getByRole("dialog", { name: "Settings" });
    expect(await within(settings).findByRole("heading", { name: "3 takes are held: a file in them cannot be sent as it is." })).toBeTruthy();
    expect(within(within(settings).getByRole("list", { name: "What to check" })).getAllByRole("listitem")).toHaveLength(3);
  });

  it("ends an upload's line with the held takes while others are being sent", async () => {
    stubRoutes({ "/api/upload": UPLOAD_ANSWERS.held_while_uploading });
    mount();
    const line = await screen.findByRole("button", { name: "Uploading: 22 of 38 takes; 2 takes held" });
    expect(line.className).toBe("upload-line upload-line--active");
  });

  it("is not drawn without the control token, or while upload's state cannot be read", async () => {
    const fetched = stubRoutes({ "/api/upload": UPLOAD_ANSWERS.waiting });
    mount({ controlToken: null });
    await waitFor(() => expect(readsOf(fetched, "/api/station-uptime")).toBe(1));
    expect(readsOf(fetched, "/api/upload")).toBe(0);
    expect(document.querySelector(".upload-line")).toBeNull();
    cleanup();
    const unanswered = stubRoutes({});
    mount();
    await waitFor(() => expect(readsOf(unanswered, "/api/upload")).toBe(1));
    expect(document.querySelector(".upload-line")).toBeNull();
  });

  it("is read every few seconds, every second while something is sent, and at once when a dialog closes", async () => {
    vi.useFakeTimers();
    try {
      const routes: Record<string, unknown> = { "/api/upload": UPLOAD_ANSWERS.waiting };
      const fetched = stubRoutes(routes);
      mount();
      await act(async () => void (await vi.advanceTimersByTimeAsync(0)));
      expect(screen.getByRole("button", { name: "Upload off: 2 batches waiting" })).toBeTruthy();
      routes["/api/upload"] = UPLOAD_ANSWERS.uploading;
      await act(async () => void (await vi.advanceTimersByTimeAsync(UPLOAD_IDLE_REFRESH_MS - 1)));
      expect(readsOf(fetched, "/api/upload")).toBe(1);
      await act(async () => void (await vi.advanceTimersByTimeAsync(1)));
      expect(screen.getByRole("button", { name: "Uploading: 22 of 38 takes" })).toBeTruthy();
      await act(async () => void (await vi.advanceTimersByTimeAsync(1_000)));
      expect(readsOf(fetched, "/api/upload")).toBe(3);
      // Settings opened and closed: the line is read at each, not at its next turn.
      fireEvent.click(screen.getByRole("button", { name: "Settings" }));
      await act(async () => void (await vi.advanceTimersByTimeAsync(0)));
      expect(readsOf(fetched, "/api/upload")).toBe(4);
      routes["/api/upload"] = UPLOAD_ANSWERS.up_to_date;
      fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Close" }));
      await act(async () => void (await vi.advanceTimersByTimeAsync(0)));
      expect(screen.getByRole("button", { name: "Upload up to date" })).toBeTruthy();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("upload's form and question over the page", () => {
  it("suspend the recording shortcuts and keep the page behind them inert, whichever control has focus", async () => {
    stubRoutes({ "/api/upload": UPLOAD_ANSWERS.waiting });
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { container } = mount({ sendRecordingCommand: send });
    fireEvent.click(await screen.findByRole("button", { name: "Upload off: 2 batches waiting" }));
    const settings = screen.getByRole("dialog", { name: "Settings" });
    // The Forget key question, opened over Settings.
    fireEvent.click(await within(settings).findByRole("button", { name: "Forget key" }));
    const question = screen.getByRole("alertdialog", { name: "Forget this station's access key?" });
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(true);
    expect(container.querySelector(".op-body")?.contains(question)).toBe(false);
    for (const key of ["a", "w", "s", "r", "t", " "]) fireEvent.keyDown(document.activeElement as Element, { key });
    fireEvent.click(within(question).getByRole("button", { name: "Keep the key" }));
    // The key form: a letter typed into a key box is a letter of the key, never a command.
    fireEvent.click(within(settings).getByRole("button", { name: "Replace key" }));
    const secret = within(settings).getByLabelText("Secret key");
    secret.focus();
    for (const key of ["a", "w", "s", "r", "t", " "]) {
      fireEvent.keyDown(secret, { key });
      fireEvent.keyDown(window, { key });
    }
    expect(send).not.toHaveBeenCalled();
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(true);
  });
});

describe("upload at the end of the day, on the page", () => {
  it("tells upload the day is ending when the report is saved, not when End of day opens, and goes to the Upload tab from its card", async () => {
    const fetched = stubRoutes({
      "/api/setup": SETUP_READY,
      "/api/day-report": DAY_REPORT_FIXTURE,
      "/api/day-report/save": { ...DAY_REPORT_FIXTURE, saved: { report: "bench_a_2026-03-09_report.json", activity_log: "bench_a_2026-03-09_activity.json" } },
      "/api/upload": UPLOAD_ANSWERS.uploading,
      "/api/upload/end-of-day": { ...UPLOAD_ANSWERS.uploading, ended_open_batch: true, ended_sentence: ENDED_SENTENCE },
    });
    mount();
    fireEvent.click(await screen.findByRole("button", { name: /Wrap up/ }));
    const dialog = screen.getByRole("dialog", { name: "End of day" });
    // Before the report is saved the card says what saving will do, and nothing was sent.
    expect(await within(dialog).findByText(/^Saving the report ends the open batch/)).toBeTruthy();
    expect(readsOf(fetched, "/api/upload/end-of-day")).toBe(0);
    fireEvent.click(await within(dialog).findByRole("button", { name: "Save report" }));
    expect(await within(dialog).findByText(ENDED_SENTENCE, { exact: false })).toBeTruthy();
    const [, init] = fetched.mock.calls.find(([url]) => url === "/api/upload/end-of-day") ?? [];
    expect([init?.method, (init?.headers as Record<string, string>)["X-Control-Token"], init?.body]).toEqual(["POST", "token", "{}"]);
    expect(readsOf(fetched, "/api/upload/end-of-day")).toBe(1);
    // The report was saved before the command was sent.
    const order = fetched.mock.calls.map(([url]) => url).filter((url) => url === "/api/day-report/save" || url === "/api/upload/end-of-day");
    expect(order).toEqual(["/api/day-report/save", "/api/upload/end-of-day"]);
    fireEvent.click(within(dialog).getByRole("button", { name: "Open Upload" }));
    expect(screen.queryByRole("dialog", { name: "End of day" })).toBeNull();
    const settings = screen.getByRole("dialog", { name: "Settings" });
    expect(within(settings).getByRole("button", { name: "Upload" }).getAttribute("aria-current")).toBe("page");
    expect(await within(settings).findByRole("region", { name: "Upload state" })).toBeTruthy();
  });
});

describe("station uptime in the status strip", () => {
  it("shows the station's read-only chip beside its name once today's uptime is read", async () => {
    stubRoutes({ "/api/station-uptime": UPTIME_FIXTURE });
    const { container } = mount();
    const chip = await screen.findByRole("img", { name: /^Station down for 5m 00s: Left wrist/ });
    expect(chip.textContent).toBe("Down · 5m 00s");
    expect(container.querySelector(".status-strip .status-station + .station-uptime")).not.toBeNull();
    expect(container.querySelector(".station-uptime")?.textContent).toBe("Down · 5m 00sactive 2h 05m · down 17m · 2 blockers");
    // Active and down time are the backend's to decide: the strip offers nothing to press.
    expect(container.querySelector(".status-strip button")).toBeNull();
  });

  it("reads the uptime again as soon as a take starts, is held or is saved, not on the chip's own timer", async () => {
    const fetched = stubRoutes({ "/api/station-uptime": UPTIME_FIXTURE });
    const { rerender } = mount();
    await waitFor(() => expect(readsOf(fetched, "/api/station-uptime")).toBe(1));
    const changes: Array<Partial<RecordingSnapshot>> = [
      { episodePhase: "RECORDING", currentEpisodeElapsedMs: 0 },
      { readyToRecord: false, notReadyReason: "Left wrist: cam_left: no recent frame" },
      { savedCount: 4 },
    ];
    for (const [index, change] of changes.entries()) {
      stubSession({ recordingSnapshot: recording(change) });
      rerender(<App />);
      await waitFor(() => expect(readsOf(fetched, "/api/station-uptime")).toBe(index + 2));
    }
    // A snapshot that changes none of them is no reason to read.
    stubSession({ recordingSnapshot: recording({ savedCount: 4, revision: 9 }) });
    rerender(<App />);
    await screen.findByRole("img", { name: /^Station down/ });
    expect(readsOf(fetched, "/api/station-uptime")).toBe(4);
  });

  it("shows no chip while the uptime cannot be read", async () => {
    const fetched = stubRoutes({});
    const { container } = mount();
    await waitFor(() => expect(readsOf(fetched, "/api/station-uptime")).toBe(1));
    expect(container.querySelector(".station-uptime")).toBeNull();
  });
});

describe("start-of-day rail", () => {
  it("shows four steps under the header and reads the flow with the control token", async () => {
    const fetched = stubRoutes({ "/api/setup": SETUP_HELD });
    const { container } = mount();
    await screen.findByRole("button", { name: /Step 2, Devices: needs attention/ });
    expect(container.querySelector(".app-header + .step-rail")).not.toBeNull();
    expect(Array.from(container.querySelectorAll(".step-rail .step-label")).map((label) => label.firstChild?.textContent)).toEqual(["Station", "Devices", "Record", "Wrap up"]);
    const [, init] = fetched.mock.calls.find(([url]) => url === "/api/setup") ?? [];
    expect(new Headers(init?.headers).get("X-Control-Token")).toBe("token");
  });

  it("opens Settings on the Devices tab over a page that takes no input, and reads the flow again on close", async () => {
    const fetched = stubRoutes({ "/api/setup": SETUP_HELD });
    const { container } = mount();
    const devices = await screen.findByRole("button", { name: /Step 2, Devices: needs attention/ });
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(false);
    fireEvent.click(devices);
    const dialog = screen.getByRole("dialog", { name: "Settings" });
    expect(dialog.querySelector(".settings-tab--on")?.textContent).toBe("Devices");
    // The page's own read is shown at once; the tab then reads the flow itself.
    expect(within(dialog).getByRole("status").textContent).toBe("Recording is held: Left wrist: cam_left: no recent frame.");
    // The page behind a dialog is inert, which is also what suspends the recording shortcuts.
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(true);
    await waitFor(() => expect(readsOf(fetched, "/api/setup")).toBe(2));
    fireEvent.click(within(dialog).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(false);
    // Closing reads the flow again, so a fix made while the dialog was open shows on the rail at once.
    await waitFor(() => expect(readsOf(fetched, "/api/setup")).toBe(3));
  });

  it("opens Settings on the Station tab for the station step, as the only dialog", async () => {
    stubRoutes({ "/api/setup": SETUP_HELD });
    mount();
    fireEvent.click(await screen.findByRole("button", { name: /Step 1, Station/ }));
    const settings = screen.getByRole("dialog", { name: "Settings" });
    expect(settings.querySelector(".settings-tab--on")?.textContent).toBe("Station");
    expect(screen.getAllByRole("dialog")).toHaveLength(1);
  });

  it("gives Settings the flow, so the station in use shows where its headset connects", async () => {
    const station = { id: "st_1", name: "Bench A", camera_type: "oak_d", camera_roles: { ego: null, wrist_left: null, wrist_right: null }, problems: [] };
    stubRoutes({
      "/api/setup": { ...SETUP_READY, headset: { address: "10.0.0.42", saved: "10.0.0.7", changed: true } },
      "/api/stations": { ...STATIONS_FIXTURE, stations: [station], selected: "st_1", label: "Bench A" },
      "/api/operator-settings": OPERATOR_SETTINGS_FIXTURE,
      "/api/tools": { tools: [] },
      "/api/task-files": { files: [], imported: [] },
    });
    mount();
    fireEvent.click(await screen.findByRole("button", { name: /Step 1, Station/ }));
    const stations = await screen.findByRole("region", { name: "Stations" });
    expect(within(stations).getByText("This host's address changed from 10.0.0.7 to 10.0.0.42. Enter the new one in the headset.")).toBeTruthy();
    fireEvent.click(within(stations).getByRole("button", { name: "Edit" }));
    expect(within(stations).getByText("Headset connects to 10.0.0.42")).toBeTruthy();
  });

  it("shows Record as a step that opens nothing and takes no focus", async () => {
    stubRoutes({ "/api/setup": SETUP_READY });
    const { container } = mount();
    await screen.findByRole("button", { name: /Step 1, Station/ });
    expect(screen.queryByRole("button", { name: /Step 3/ })).toBeNull();
    const record = container.querySelectorAll(".step-rail-item")[2].firstElementChild as HTMLElement;
    expect(record.textContent).toBe("3Record: to do");
    expect(record.getAttribute("aria-current")).toBe("step");
    const focused = document.activeElement;
    fireEvent.click(record);
    expect(document.activeElement).toBe(focused);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(false);
  });

  it("opens the end-of-day report from the last step", async () => {
    stubRoutes({ "/api/setup": SETUP_READY });
    const { container } = mount();
    fireEvent.click(await screen.findByRole("button", { name: /Step 4, Wrap up/ }));
    expect(screen.getByRole("dialog", { name: "End of day" })).not.toBeNull();
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(false);
  });

  it("moves focus into the end-of-day report when it opens and back to the Wrap up step when it closes", async () => {
    stubRoutes({ "/api/setup": SETUP_READY });
    mount();
    const wrapUp = await screen.findByRole("button", { name: /Step 4, Wrap up/ });
    wrapUp.focus();
    fireEvent.click(wrapUp);
    const dialog = screen.getByRole("dialog", { name: "End of day" });
    expect(document.activeElement).toBe(dialog);
    // Focus sent to the page behind is brought back into the dialog.
    wrapUp.focus();
    expect(document.activeElement).toBe(dialog);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.activeElement).toBe(wrapUp);
  });

  it("starts the end-of-day report afresh at every opening", async () => {
    const fetched = stubRoutes({ "/api/setup": SETUP_READY, "/api/day-report": DAY_REPORT_FIXTURE });
    mount();
    const wrapUp = await screen.findByRole("button", { name: /Step 4, Wrap up/ });
    fireEvent.click(wrapUp);
    fireEvent.change(await screen.findByLabelText("Notes"), { target: { value: "half a thought" } });
    // Unsaved notes hold the dialog open until the operator says to discard them.
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    fireEvent.click(screen.getByRole("button", { name: "Discard" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    fireEvent.click(wrapUp);
    // A new dialog: it shows nothing of the last one until its own report arrives.
    expect(screen.queryByLabelText("Notes")).toBeNull();
    expect(((await screen.findByLabelText("Notes")) as HTMLTextAreaElement).value).toBe("left glove battery");
    expect(readsOf(fetched, "/api/day-report")).toBe(2);
  });

  it("suspends the recording shortcuts while the end-of-day report is open", async () => {
    stubRoutes({ "/api/setup": SETUP_READY });
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    mount({ sendRecordingCommand: send, recordingSnapshot: recording({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 0 }) });
    fireEvent.click(await screen.findByRole("button", { name: /Step 4, Wrap up/ }));
    for (const key of ["a", "w", "s", "r", "t", " "]) fireEvent.keyDown(window, { key });
    expect(send).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    fireEvent.keyDown(window, { key: "w" });
    expect(send).toHaveBeenCalledTimes(1);
  });

  it("shows no rail while the flow cannot be read", async () => {
    const fetched = stubRoutes({});
    const { container } = mount();
    await waitFor(() => expect(readsOf(fetched, "/api/setup")).toBe(1));
    expect(container.querySelector(".step-rail")).toBeNull();
  });
});

describe("the operator's glove calibration", () => {
  it("asks the backend nothing about the gloves for having the operator's name and the control token: whose files capture runs with changes with a take", async () => {
    const fetched = stubRoutes({});
    mount({ operatorToken: "Alex", controlToken: "token" });
    await waitFor(() => expect(fetched).toHaveBeenCalled());
    expect(fetched.mock.calls.filter(([url]) => url.startsWith("/api/gloves"))).toEqual([]);
  });

  it("says why capture is not there while the backend itself restarts it, in the backend's words", () => {
    const restarting = "capture is restarting to load the operator's glove calibration";
    const { container } = mount({ snapshot: snapshot({ connecting: true, started: null, status: null, binary_generation: null, error_message: restarting }) });
    expect(container.querySelector(".status-headline")?.textContent).toBe(`Connecting to capture server — ${restarting}`);
  });

  it("says capture is unavailable, with the backend's reason, while the gloves are being calibrated", () => {
    const calibrating = "the gloves are being calibrated, so the cameras and tracking are paused; they come back when it is finished or cancelled";
    const { container } = mount({ snapshot: snapshot({ connecting: false, started: null, status: null, binary_generation: null, error_message: calibrating }) });
    expect(container.querySelector(".status-headline")?.textContent).toBe(`Capture unavailable — ${calibrating}`);
  });
});

describe("calibration tools", () => {
  /** What Settings and the tools read, with every tool available. */
  const ROUTES = {
    "/api/setup": SETUP_READY,
    "/api/stations": STATIONS_FIXTURE,
    "/api/operator-settings": OPERATOR_WITH_CAMERAS_FIXTURE,
    "/api/tools": { tools: TOOLS_FIXTURE },
    "/api/task-files": { files: [], imported: [] },
    "/api/calibration": OVERVIEW_FIXTURE,
    "/api/calibration/rectification": RECTIFICATION_FIXTURE,
  };

  /** The named tool's Open button, once the Devices tab of the open Settings dialog lists the tools. */
  async function openButtonOf(name: string) {
    const tools = await screen.findByRole("region", { name: "Calibration tools" });
    const row = within(tools).getAllByRole("listitem").find((item) => item.querySelector(".settings-list-name")?.textContent === name) as HTMLElement;
    return within(row).getByRole("button", { name: "Open" });
  }

  /**
   * Have every effect of what is on the page run, so that a look at focus sees where the list's arrival leaves
   * it whenever the hand-over runs: React may run a render's effects in a later task than the one that put the
   * render on the page, and on a busy machine a look straight after the list appears can come between the two.
   * It always runs them before it renders again, so rendering again waits for exactly that, however long the
   * machine takes. That focus arrives with the list itself is shown where the Settings dialog is tested alone.
   */
  const settleEffects = (rerender: ReturnType<typeof mount>["rerender"]) => rerender(<App />);

  /** Open Settings on the Devices tab and press the named tool's Open button. */
  async function openTool(name: string) {
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Devices" }));
    fireEvent.click(await openButtonOf(name));
  }

  it("opens a tool in place of Settings, over a page that takes no input, and gives it the control token", async () => {
    const fetched = stubRoutes(ROUTES);
    const { container } = mount();
    await openTool("Headset calibration");
    expect(screen.getAllByRole("dialog").map((dialog) => dialog.getAttribute("aria-label"))).toEqual(["Headset calibration"]);
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(true);
    // The tool reads the station's calibration itself, with the page's control token.
    expect(await screen.findByRole("button", { name: "Continue to recording" })).toBeTruthy();
    const [, init] = fetched.mock.calls.find(([url]) => url === "/api/calibration") ?? [];
    expect(new Headers(init?.headers).get("X-Control-Token")).toBe("token");
  });

  it("opens the wrist camera calibration as an entry of its own: the same tool, set to the wrist cameras", async () => {
    stubRoutes(ROUTES);
    mount({ controlToken: "token", operatorToken: "alex" });
    await openTool("Wrist camera calibration");
    const tool = screen.getByRole("dialog", { name: "Wrist camera calibration" });
    expect(screen.getAllByRole("dialog")).toHaveLength(1);
    // Only the wrist camera the station has is offered, and nothing of the head camera's.
    const camera = (await within(tool).findByRole("combobox", { name: "Camera" })) as HTMLSelectElement;
    expect(Array.from(camera.options).map((option) => option.textContent)).toEqual(["Left wrist — left_cam"]);
    expect(within(tool).queryByRole("combobox", { name: "What to solve" })).toBeNull();
    expect(within(tool).queryByRole("region", { name: "Check the installed calibration" })).toBeNull();
    // Closed, it hands focus back to its own entry, not the headset calibration's.
    fireEvent.click(within(tool).getByRole("button", { name: "Close" }));
    expect(screen.getByRole("dialog", { name: "Settings" }).querySelector(".settings-tab--on")?.textContent).toBe("Devices");
    cleanup();
    // The headset calibration, opened from its entry, offers the head camera alone.
    stubRoutes(ROUTES);
    mount({ controlToken: "token", operatorToken: "alex" });
    await openTool("Headset calibration");
    const head = (await within(screen.getByRole("dialog", { name: "Headset calibration" })).findByRole("combobox", { name: "Camera" })) as HTMLSelectElement;
    expect(Array.from(head.options).map((option) => option.textContent)).toEqual(["Ego (head) — head_cam"]);
  });

  it("goes back to Settings on the Devices tab, focus on the tool's Open button, when the tool is closed, and to the page when Settings is", async () => {
    stubRoutes(ROUTES);
    const { container, rerender } = mount();
    const settingsButton = screen.getByRole("button", { name: "Settings" });
    settingsButton.focus();
    await openTool("Rectification");
    const tool = screen.getByRole("dialog", { name: "Rectification" });
    expect(document.activeElement).toBe(tool);
    expect(await within(tool).findByRole("region", { name: "Ego (head)" })).toBeTruthy();
    fireEvent.click(within(tool).getByRole("button", { name: "Close" }));
    const settings = screen.getByRole("dialog", { name: "Settings" });
    expect(screen.getAllByRole("dialog")).toHaveLength(1);
    expect(settings.querySelector(".settings-tab--on")?.textContent).toBe("Devices");
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(true);
    // The dialog holds focus until the tab lists the tools again; then it is back on the control the tool was opened from.
    expect(document.activeElement).toBe(settings);
    const reopenedFrom = await openButtonOf("Rectification");
    settleEffects(rerender);
    expect(document.activeElement).toBe(reopenedFrom);
    fireEvent.click(within(settings).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(false);
    // Focus is back on the control the first dialog was opened from.
    expect(document.activeElement).toBe(settingsButton);
  });

  it("hands focus to a tool's Open button only when Settings is reopened by closing that tool", async () => {
    stubRoutes(ROUTES);
    const { rerender } = mount();
    await openTool("Headset calibration");
    fireEvent.click(within(screen.getByRole("dialog", { name: "Headset calibration" })).getByRole("button", { name: "Close" }));
    const reopenedFrom = await openButtonOf("Headset calibration");
    settleEffects(rerender);
    expect(document.activeElement).toBe(reopenedFrom);
    fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Close" }));
    // Opened from the page, on the same tab, Settings keeps focus on itself as any opening does.
    fireEvent.click(await screen.findByRole("button", { name: /Step 2, Devices/ }));
    const settings = screen.getByRole("dialog", { name: "Settings" });
    await openButtonOf("Headset calibration");
    // Looked at once the list's effects have run, so that focus left where it was is not just focus not yet moved.
    settleEffects(rerender);
    expect(document.activeElement).toBe(settings);
  });

  it("closes a tool on Escape like any dialog, back to Settings", async () => {
    stubRoutes(ROUTES);
    mount();
    await openTool("Headset calibration");
    await screen.findByRole("button", { name: "Continue to recording" });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.getAllByRole("dialog").map((dialog) => dialog.getAttribute("aria-label"))).toEqual(["Settings"]);
  });

  it("hands the glove tool the control token and the operator's name, and a way back to Settings", async () => {
    stubRoutes(ROUTES);
    mount({ controlToken: "token", operatorToken: "alex" });
    await openTool("Controller–glove offset");
    const tool = screen.getByRole("dialog", { name: "Controller–glove offset" });
    expect(screen.getAllByRole("dialog")).toHaveLength(1);
    expect(within(tool).getByText("token token operator alex")).toBeTruthy();
    fireEvent.click(within(tool).getByRole("button", { name: "Close" }));
    expect(screen.getByRole("dialog", { name: "Settings" }).querySelector(".settings-tab--on")?.textContent).toBe("Devices");
  });

  it("opens a tool without an operator name or a control token, which then says what to enter", async () => {
    const fetched = stubRoutes(ROUTES);
    mount({ controlToken: null, operatorToken: null });
    await openTool("Headset calibration");
    const tool = screen.getByRole("dialog", { name: "Headset calibration" });
    expect(within(tool).getByText("Enter the operator name and the control token in the recording panel to use this tool.")).toBeTruthy();
    expect(readsOf(fetched, "/api/calibration")).toBe(0);
    cleanup();
    mount({ controlToken: "token", operatorToken: null });
    await openTool("Rectification");
    // No call of the rectification tool carries an operator name, so it asks for none and reads its listing.
    const rectification = screen.getByRole("dialog", { name: "Rectification" });
    expect(await within(rectification).findByRole("region", { name: "Ego (head)" })).toBeTruthy();
    expect(within(rectification).queryByText(/^Enter the operator name/)).toBeNull();
  });

  it("mounts a tool only while it is open, so each opening reads the station's calibration afresh", async () => {
    const fetched = stubRoutes(ROUTES);
    mount();
    await openTool("Headset calibration");
    await waitFor(() => expect(readsOf(fetched, "/api/calibration")).toBe(1));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Headset calibration" })).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog", { name: "Headset calibration" })).toBeNull();
    expect(readsOf(fetched, "/api/calibration")).toBe(1);
    fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Close" }));
    await openTool("Headset calibration");
    await waitFor(() => expect(readsOf(fetched, "/api/calibration")).toBe(2));
  });

  it("reads the flow again when a tool closes, so the rail shows at once what an installed calibration changed", async () => {
    // Read at each request, so what the backend answers can change while the tool is open.
    const routes: Record<string, unknown> = { ...ROUTES, "/api/setup": SETUP_HELD };
    stubRoutes(routes);
    mount();
    await screen.findByRole("button", { name: /Step 2, Devices: needs attention/ });
    await openTool("Rectification");
    routes["/api/setup"] = SETUP_READY;
    fireEvent.click(within(screen.getByRole("dialog", { name: "Rectification" })).getByRole("button", { name: "Close" }));
    // The Devices tab reads the flow for its own list; only the page's read reaches the rail.
    expect(await screen.findByRole("button", { name: /Step 2, Devices: done/ })).toBeTruthy();
  });

  it("opens the glove calibration in place of Settings with the token and the operator's name, takes no recording shortcut meanwhile, and goes back to Settings", async () => {
    const glove = { ...TOOLS_FIXTURE[0], id: "glove_calibration", name: "Glove calibration" };
    const fetched = stubRoutes({ ...ROUTES, "/api/tools": { tools: [...TOOLS_FIXTURE, glove] }, "/api/gloves?operator=Alex": GLOVES_MISSING });
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { container } = mount({ controlToken: "token", operatorToken: "Alex", sendRecordingCommand: send });
    await openTool("Glove calibration");
    const tool = screen.getByRole("dialog", { name: "Glove calibration" });
    expect(screen.getAllByRole("dialog")).toHaveLength(1);
    expect(container.querySelector(".op-body")?.hasAttribute("inert")).toBe(true);
    // The tool reads the gloves' state itself, with the page's control token, for the page's operator.
    expect(await within(tool).findByRole("region", { name: "Glove calibration for Alex" })).toBeTruthy();
    const [, init] = fetched.mock.calls.find(([url]) => url === "/api/gloves?operator=Alex") ?? [];
    expect(new Headers(init?.headers).get("X-Control-Token")).toBe("token");
    // It also has that operator's files looked for as it opens.
    const [, looked] = fetched.mock.calls.find(([url]) => url === "/api/gloves/operator") ?? [];
    expect([new Headers(looked?.headers).get("X-Control-Token"), JSON.parse(looked?.body as string)]).toEqual(["token", { operator: "Alex" }]);
    for (const key of ["a", "w", "s", "r", "t", " "]) fireEvent.keyDown(window, { key });
    expect(send).not.toHaveBeenCalled();
    fireEvent.click(within(tool).getByRole("button", { name: "Close" }));
    expect(screen.getByRole("dialog", { name: "Settings" }).querySelector(".settings-tab--on")?.textContent).toBe("Devices");
  });

  it("suspends the recording shortcuts while a tool is open", async () => {
    stubRoutes(ROUTES);
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    mount({ sendRecordingCommand: send, recordingSnapshot: recording({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 0 }) });
    await openTool("Headset calibration");
    for (const key of ["a", "w", "s", "r", "t", " "]) fireEvent.keyDown(window, { key });
    expect(send).not.toHaveBeenCalled();
    // Back in Settings they stay suspended; only the page itself takes them.
    fireEvent.click(within(screen.getByRole("dialog", { name: "Headset calibration" })).getByRole("button", { name: "Close" }));
    fireEvent.keyDown(window, { key: "w" });
    expect(send).not.toHaveBeenCalled();
    fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Close" }));
    fireEvent.keyDown(window, { key: "w" });
    expect(send).toHaveBeenCalledTimes(1);
  });
});

describe("the take keys while a calibration tool records", () => {
  /** What Settings and the headset tool read; the take itself is whatever the backend last answered a start with. */
  const routes = (): Record<string, unknown> => ({
    "/api/setup": SETUP_READY,
    "/api/stations": STATIONS_FIXTURE,
    "/api/operator-settings": OPERATOR_WITH_CAMERAS_FIXTURE,
    "/api/tools": { tools: TOOLS_FIXTURE },
    "/api/task-files": { files: [], imported: [] },
    "/api/calibration": OVERVIEW_FIXTURE,
    "/api/calibration/recording": CAMERA_RECORDING_FIXTURE,
    "/api/calibration/recording/stop": { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "the take held no board" },
    "/api/calibration/recording/cancel": { ...CAMERA_RECORDING_FIXTURE, phase: "failed", problem: "cancelled" },
  });
  /** The calibration take's commands sent so far, by route, in order. */
  const sent = (fetched: ReturnType<typeof stubRoutes>) => fetched.mock.calls.filter(([url, init]) => url.startsWith("/api/calibration/recording") && init?.method === "POST").map(([url]) => url);

  /** The headset tool on its Record step, over a page whose own take is being recorded. */
  async function onRecordStep(send: Mock) {
    mount({ controlToken: "token", operatorToken: "alex", sendRecordingCommand: send, recordingSnapshot: recording({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 0 }) });
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Devices" }));
    const tools = await screen.findByRole("region", { name: "Calibration tools" });
    const row = within(tools).getAllByRole("listitem").find((item) => item.querySelector(".settings-list-name")?.textContent === "Headset calibration") as HTMLElement;
    fireEvent.click(within(row).getByRole("button", { name: "Open" }));
    fireEvent.click(await screen.findByRole("button", { name: "Continue to recording" }));
    return screen.findByRole("button", { name: "Start recording" });
  }

  it("starts, stops and discards the tool's take, and sends the page's recorder nothing", async () => {
    // The first look for a take in progress finds none. From then on a look is answered with the take as the
    // last command left it, as a backend answers: recording after a start, ended after a stop or a discard.
    // A look that always said "recording" would bring the ended take back between two presses of a key.
    const answers = routes();
    const fetched = vi.fn(async (url: string, init?: RequestInit) => {
      const [path] = url.split("?");
      if (path === "/api/calibration/recording" && init?.method !== "POST") {
        const commands = fetched.mock.calls.filter(([asked, how]) => asked.startsWith("/api/calibration/recording") && how?.method === "POST");
        if (commands.length === 0) return new Response(JSON.stringify({ detail: "no calibration recording has been started" }), { status: 404 });
        return new Response(JSON.stringify(answers[commands[commands.length - 1][0]]), { status: 200 });
      }
      return url in answers ? new Response(JSON.stringify(answers[url]), { status: 200 }) : new Response("{}", { status: 503 });
    });
    vi.stubGlobal("fetch", fetched);
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    await onRecordStep(send);
    // W and A have no button yet: nothing is sent anywhere, the page's recorder included, though it is recording.
    fireEvent.keyDown(document.body, { key: "w" });
    fireEvent.keyDown(document.body, { key: "a" });
    expect([sent(fetched), send.mock.calls]).toEqual([[], []]);
    // One press of S starts nothing anywhere; the second, straight after it, starts the tool's take.
    fireEvent.keyDown(document.body, { key: "s" });
    expect([sent(fetched), send.mock.calls]).toEqual([[], []]);
    fireEvent.keyDown(document.body, { key: "s" });
    expect(await screen.findByRole("button", { name: "Stop and keep" })).toBeTruthy();
    fireEvent.keyDown(document.body, { key: "a" });
    expect(await screen.findByRole("button", { name: "Record again" })).toBeTruthy();
    fireEvent.keyDown(document.body, { key: "s" });
    fireEvent.keyDown(document.body, { key: "s" });
    expect(await screen.findByRole("button", { name: "Stop and keep" })).toBeTruthy();
    fireEvent.keyDown(document.body, { key: "w" });
    await screen.findByText("The take was not kept: the take held no board");
    expect(sent(fetched)).toEqual(["/api/calibration/recording", "/api/calibration/recording/cancel", "/api/calibration/recording", "/api/calibration/recording/stop"]);
    expect(send).not.toHaveBeenCalled();
  });

  it("gives the keys back to the recording page once the tool and Settings are closed", async () => {
    // No take is being recorded: the look for one goes unanswered, and the tool offers to start one.
    const answers = routes();
    delete answers["/api/calibration/recording"];
    stubRoutes(answers);
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    await onRecordStep(send);
    fireEvent.click(within(screen.getByRole("dialog", { name: "Headset calibration" })).getByRole("button", { name: "Close" }));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Close" }));
    fireEvent.keyDown(document.body, { key: "w" });
    expect(send).toHaveBeenCalledTimes(1);
  });
});

describe("an interrupted take while a calibration tool is open", () => {
  const WAITS = "an interrupted take is waiting; recover or discard it on the recording page first";
  /** What Settings and the headset tool read. The recorder refuses a calibration take while `refusing` is set, and
   * has one to read about once a start was accepted. */
  function station(state: { refusing: boolean; started?: boolean }) {
    const answers: Record<string, unknown> = {
      "/api/setup": SETUP_READY,
      "/api/stations": STATIONS_FIXTURE,
      "/api/operator-settings": OPERATOR_WITH_CAMERAS_FIXTURE,
      "/api/tools": { tools: TOOLS_FIXTURE },
      "/api/task-files": { files: [], imported: [] },
      "/api/calibration": OVERVIEW_FIXTURE,
    };
    const fetched = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === "/api/calibration/recording" && init?.method === "POST") {
        if (state.refusing) return new Response(JSON.stringify({ detail: WAITS }), { status: 409 });
        state.started = true;
        return new Response(JSON.stringify(CAMERA_RECORDING_FIXTURE), { status: 200 });
      }
      // Until a calibration take was started in this run, a look for one finds none.
      if (url.startsWith("/api/calibration/recording")) {
        return state.started === true ? new Response(JSON.stringify(CAMERA_RECORDING_FIXTURE), { status: 200 }) : new Response(JSON.stringify({ detail: "no calibration recording has been started" }), { status: 404 });
      }
      return url in answers ? new Response(JSON.stringify(answers[url]), { status: 200 }) : new Response("{}", { status: 503 });
    });
    vi.stubGlobal("fetch", fetched);
    return fetched;
  }
  /** The recorder with an interrupted take of the open session, which can only be discarded. */
  const interrupted = () => recording({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false, lastResult: takeResult("interrupted"), pendingTakes: [pendingTake()] });

  /** Open the headset tool from Settings and go to its Record step. */
  async function toRecordStep() {
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Settings" })).getByRole("button", { name: "Devices" }));
    const tools = await screen.findByRole("region", { name: "Calibration tools" });
    const row = within(tools).getAllByRole("listitem").find((item) => item.querySelector(".settings-list-name")?.textContent === "Headset calibration") as HTMLElement;
    fireEvent.click(within(row).getByRole("button", { name: "Open" }));
    fireEvent.click(await screen.findByRole("button", { name: "Continue to recording" }));
    return screen.getByRole("dialog", { name: "Headset calibration" });
  }

  it("is cleared from the tool: the page's own Discard is offered in the dialog, sends the page's command, and the start then works without closing it", async () => {
    const state = { refusing: true };
    station(state);
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { container, rerender } = mount({ controlToken: "token", operatorToken: "alex", sendRecordingCommand: send, recordingSnapshot: interrupted() });
    const tool = await toRecordStep();
    // The page's own buttons for the take are behind the tool, on a page that takes no input: the dead end.
    const behind = container.querySelector(".op-body") as HTMLElement;
    expect(behind.hasAttribute("inert")).toBe(true);
    expect(within(behind).getByRole("button", { name: "Discard take 1", hidden: true })).toBeTruthy();
    // The tool names the take and offers the same button.
    const waiting = within(tool).getByRole("region", { name: "Take holding the recorder" });
    expect(within(waiting).getByRole("heading").textContent).toMatch(/^Take 1 was interrupted and is waiting/);
    expect(within(waiting).getByText(CAMERA_STOPPED)).toBeTruthy();
    fireEvent.click(within(tool).getByRole("button", { name: "Start recording" }));
    expect(await within(tool).findByText(`Not started: ${WAITS}`)).toBeTruthy();
    fireEvent.click(within(waiting).getByRole("button", { name: "Discard take 1" }));
    const question = screen.getByRole("alertdialog", { name: "Discard take 1?" });
    // Escape over the question keeps the take and leaves the tool open.
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "Escape" });
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(screen.getByRole("dialog", { name: "Headset calibration" })).toBeTruthy();
    expect(send).not.toHaveBeenCalled();
    expect(question.isConnected).toBe(false);
    fireEvent.click(within(waiting).getByRole("button", { name: "Discard take 1" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard take 1" }));
    // The same command, for the same take and batch, on the page's own connection.
    expect(send).toHaveBeenCalledTimes(1);
    expect(send).toHaveBeenCalledWith("discard_pending", { batch_id: "b1", episode_id: `${SESSION}/episode_1` });
    // The recorder lets go of the take; the page's next snapshot says so, and the tool is still open.
    state.refusing = false;
    stubSession({ controlToken: "token", operatorToken: "alex", sendRecordingCommand: send, recordingSnapshot: recording({ lastResult: takeResult("discarded") }) });
    rerender(<App />);
    await act(async () => {});
    // The tool says what became of the take, in the page's words for a result, and offers nothing more for it.
    const cleared = within(screen.getByRole("dialog", { name: "Headset calibration" })).getByRole("region", { name: "Take holding the recorder" });
    expect(within(cleared).getByRole("heading").textContent).toMatch(/^Take 1 discarded/);
    expect(within(cleared).queryByRole("button")).toBeNull();
    fireEvent.click(within(screen.getByRole("dialog", { name: "Headset calibration" })).getByRole("button", { name: "Start recording" }));
    expect(await screen.findByRole("button", { name: "Stop and keep" })).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Take holding the recorder" })).toBeNull();
  });

  it("offers Recover in the tool for a take that can be finished, and sends the page's Recover for it", async () => {
    station({ refusing: true });
    const send = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const sealed = pendingTake({ phase: "SEALED", recoverable: true, recoverNote: RECOVER_RUNS_CHECKS, durationMs: 2000 });
    const held = recording({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false, lastResult: takeResult("interrupted"), pendingTakes: [sealed] });
    mount({ controlToken: "token", operatorToken: "alex", sendRecordingCommand: send, recordingSnapshot: held });
    const tool = await toRecordStep();
    const waiting = within(tool).getByRole("region", { name: "Take holding the recorder" });
    fireEvent.click(within(waiting).getByRole("button", { name: "Recover take 1" }));
    expect(send).toHaveBeenCalledWith("recover_pending", { batch_id: "b1", episode_id: `${SESSION}/episode_1` });
  });
});

describe("resizing the side panel", () => {
  const widthOf = (container: HTMLElement) =>
    (container.querySelector(".op-body") as HTMLElement).style.getPropertyValue("--op-sidebar-width");
  const handle = () => screen.getByRole("separator", { name: "Resize side panel" });

  it("starts at the default width and describes itself to assistive tech", () => {
    windowWidth(1600);
    const { container } = mount();
    expect(widthOf(container)).toBe("460px");
    expect(handle().getAttribute("aria-valuenow")).toBe("460");
    expect(handle().getAttribute("aria-valuemin")).toBe("400");
    expect(handle().getAttribute("aria-valuemax")).toBe("1000");
    expect(handle().getAttribute("aria-orientation")).toBe("vertical");
  });

  it("starts at the remembered width", () => {
    windowWidth(1600);
    window.localStorage.setItem("egocap.sidebarWidth", "620");
    const { container } = mount();
    expect(widthOf(container)).toBe("620px");
  });

  it("widens the panel with ArrowLeft, narrows it with ArrowRight, and takes bigger steps with Shift", () => {
    windowWidth(1600);
    const { container } = mount();
    fireEvent.keyDown(handle(), { key: "ArrowLeft" });
    expect(widthOf(container)).toBe("484px");
    fireEvent.keyDown(handle(), { key: "ArrowLeft", shiftKey: true });
    expect(widthOf(container)).toBe("580px");
    fireEvent.keyDown(handle(), { key: "ArrowRight" });
    expect(widthOf(container)).toBe("556px");
  });

  it("jumps to the limits with Home and End, and never past them", () => {
    windowWidth(1600);
    const { container } = mount();
    fireEvent.keyDown(handle(), { key: "Home" });
    expect(widthOf(container)).toBe("400px");
    fireEvent.keyDown(handle(), { key: "ArrowRight", shiftKey: true });
    expect(widthOf(container)).toBe("400px");
    fireEvent.keyDown(handle(), { key: "End" });
    expect(widthOf(container)).toBe("1000px");
    fireEvent.keyDown(handle(), { key: "ArrowLeft", shiftKey: true });
    expect(widthOf(container)).toBe("1000px");
  });

  it("ignores other keys", () => {
    windowWidth(1600);
    const { container } = mount();
    fireEvent.keyDown(handle(), { key: "a" });
    expect(widthOf(container)).toBe("460px");
  });

  it("resets to the default on double-click", () => {
    windowWidth(1600);
    const { container } = mount();
    fireEvent.keyDown(handle(), { key: "End" });
    fireEvent.doubleClick(handle());
    expect(widthOf(container)).toBe("460px");
  });

  it("follows the pointer while dragging: pulling left widens the panel, and the page marks the drag", () => {
    windowWidth(1600);
    const { container } = mount();
    const body = container.querySelector(".op-body") as HTMLElement;
    fireEvent.pointerDown(handle(), { pointerId: 1, clientX: 1140 });
    expect(body.className).toContain("op-body--resizing");
    fireEvent.pointerMove(handle(), { pointerId: 1, clientX: 1000 });
    expect(widthOf(container)).toBe("600px"); // 1600 - 1000: the divider is now 600 px from the right edge
    fireEvent.pointerMove(handle(), { pointerId: 1, clientX: 1300 });
    expect(widthOf(container)).toBe("400px"); // pushed right past the minimum: held there
    fireEvent.pointerUp(handle(), { pointerId: 1 });
    expect(body.className).not.toContain("op-body--resizing");
  });

  it("ends a drag the panel is closed under: the 3D view takes the pointer again and the width is remembered", () => {
    windowWidth(1600);
    const { container } = mount();
    const body = container.querySelector(".op-body") as HTMLElement;
    fireEvent.pointerDown(handle(), { pointerId: 1, clientX: 1140 });
    fireEvent.pointerMove(handle(), { pointerId: 1, clientX: 1000 });
    expect(body.className).toContain("op-body--resizing");
    // The divider goes with the panel, so no pointer-up will ever reach it.
    fireEvent.click(screen.getByRole("button", { name: "Close side panel" }));
    expect(screen.queryByRole("separator", { name: "Resize side panel" })).toBeNull();
    expect(body.className).not.toContain("op-body--resizing");
    expect(window.localStorage.getItem("egocap.sidebarWidth")).toBe("600");
    // Reopened, a key press on the divider is saved at once again.
    fireEvent.click(screen.getByRole("button", { name: "Open side panel" }));
    fireEvent.keyDown(handle(), { key: "ArrowLeft" });
    expect(window.localStorage.getItem("egocap.sidebarWidth")).toBe("624");
  });

  it("ignores pointer movement when no drag started", () => {
    windowWidth(1600);
    const { container } = mount();
    fireEvent.pointerMove(handle(), { pointerId: 1, clientX: 900 });
    expect(widthOf(container)).toBe("460px");
  });

  it("remembers the width once a drag ends, not on every move", () => {
    windowWidth(1600);
    const setItem = vi.spyOn(Storage.prototype, "setItem");
    mount();
    setItem.mockClear();
    fireEvent.pointerDown(handle(), { pointerId: 1, clientX: 1140 });
    fireEvent.pointerMove(handle(), { pointerId: 1, clientX: 1000 });
    fireEvent.pointerMove(handle(), { pointerId: 1, clientX: 900 });
    expect(setItem).not.toHaveBeenCalled();
    fireEvent.pointerUp(handle(), { pointerId: 1 });
    expect(window.localStorage.getItem("egocap.sidebarWidth")).toBe("700");
  });

  it("does not overwrite the remembered width when the window refits", () => {
    windowWidth(1600);
    window.localStorage.setItem("egocap.sidebarWidth", "900");
    mount();
    windowWidth(1000);
    fireEvent(window, new Event("resize"));
    expect(window.localStorage.getItem("egocap.sidebarWidth")).toBe("900");
  });

  it("refits to a smaller window so the main column keeps its room", () => {
    windowWidth(1600);
    const { container } = mount();
    fireEvent.keyDown(handle(), { key: "End" });
    expect(widthOf(container)).toBe("1000px");
    windowWidth(1200);
    fireEvent(window, new Event("resize"));
    expect(widthOf(container)).toBe("640px"); // 1200 - 560
  });
});

/** The Node process the tests run in, as far as reading a file needs it; the page's own types do not describe it. */
declare const process: { getBuiltinModule: (id: "node:fs") => { readFileSync: (path: URL, encoding: "utf8") => string } };

describe("the side panel's edge under the page's stylesheet", () => {
  // A test run answers a stylesheet import with nothing, so the rules are read from the file itself.
  const stylesheet = process.getBuiltinModule("node:fs").readFileSync(new URL(import.meta.url.replace(/[^/]+$/, "styles.css")), "utf8");

  it("stands beside the main column, never over its edge, where the column's scrollbar is", () => {
    const rules = Array.from(stylesheet.matchAll(/^ *\.op-rail \{\n([^}]*)\}/gm), (rule) => rule[1]);
    expect(rules.length).toBeGreaterThan(0);
    // A negative margin is what would pull the rail over the column.
    for (const rule of rules) expect(rule).not.toMatch(/margin[^;]*[ (]-\d/);
    // The room comes out of the column's own padding instead.
    expect(stylesheet).toMatch(/^\.op-main:has\(\+ \.op-rail\) \{\n {2}padding-right: calc\(var\(--space-4\) - var\(--space-3\)\);\n\}/m);
  });
});
