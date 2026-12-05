// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Devices tab: the verdict, the live checklist and how often it is read, the calibration requirement, and the calibration tools. */
import type { ComponentType, ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { ADVISORY_NOTE, DEVICES_REFRESH_MS, DevicesTab, REQUIREMENT_HELP, noCameraReason, type DevicesTabProps } from "./DevicesTab";
import { SettingsHttpError } from "./settingsApi";
import { OPERATOR_SETTINGS_FIXTURE, OPERATOR_WITH_CAMERAS_FIXTURE, TOOLS_FIXTURE } from "./settingsTestDoubles";
import type { SetupStatus } from "./setupApi";
import { SETUP_ADVISED, SETUP_DEVICE_REQUIRED, SETUP_HELD, SETUP_READY, SETUP_UNCALIBRATED } from "./setupTestDoubles";

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

/** Let the pending read settle, then advance the fake clock. */
async function settle(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

/** The tools at a station with a head camera and a left wrist camera: every tool can be opened. */
const TOOLS: DevicesTabProps["stationSetup"] = { kind: "loaded", value: { tools: TOOLS_FIXTURE, operator: OPERATOR_WITH_CAMERAS_FIXTURE } };

/** The tab over a backend whose answer a test can swap between reads, inside `wrapper` when one is given. */
async function renderTab(first: SetupStatus | Error, overrides: Partial<DevicesTabProps> = {}, wrapper?: ComponentType<{ children: ReactNode }>) {
  const state = { answer: first };
  const loadSetup = vi.fn(async () => {
    if (state.answer instanceof Error) throw state.answer;
    return state.answer;
  });
  const saveRequireCalibration = vi.fn(async (_required: boolean) => undefined);
  const onOpenTool = vi.fn();
  const props: DevicesTabProps = { setup: null, controlToken: "tok", loadSetup, stationSetup: TOOLS, saveRequireCalibration, onOpenTool, ...overrides };
  const utils = render(<DevicesTab {...props} />, { wrapper });
  await settle();
  return { state, loadSetup, saveRequireCalibration, onOpenTool, rerender: (next: Partial<DevicesTabProps>) => utils.rerender(<DevicesTab {...props} {...next} />) };
}

/** The dialog's station setup with the calibration requirement as saved. */
const withRequirement = (required: boolean): DevicesTabProps["stationSetup"] => ({ kind: "loaded", value: { tools: TOOLS_FIXTURE, operator: { ...OPERATOR_WITH_CAMERAS_FIXTURE, require_calibration: required } } });
const requirement = () => within(screen.getByRole("region", { name: "Calibration requirement" })).getByRole("checkbox") as HTMLInputElement;

const rowsOf = (group: string) => within(screen.getByRole("region", { name: group })).getAllByRole("listitem").map((row) => row.textContent);

describe("the verdict", () => {
  it("says recording is held and why while a required device fails", async () => {
    await renderTab(SETUP_HELD);
    const verdict = screen.getByRole("status");
    expect(verdict.textContent).toBe("Recording is held: Left wrist: cam_left: no recent frame.");
    expect(verdict.className).toContain("setup-verdict--held");
  });

  it("says station setup allows recording once nothing fails", async () => {
    await renderTab(SETUP_READY);
    const verdict = screen.getByRole("status");
    expect(verdict.textContent).toBe("Station setup allows recording.");
    expect(verdict.className).toContain("setup-verdict--clear");
  });

  it("says the checks only advise while no station is in use", async () => {
    await renderTab({ ...SETUP_READY, enforced: false });
    const verdict = screen.getByRole("status");
    expect(verdict.textContent).toBe("No station is in use, so these checks advise and do not hold recording.");
    expect(verdict.className).toBe("setup-verdict");
  });
});

describe("a tracking device the station requires", () => {
  it("fails in the list with why it holds here, beside one that only warns, and is what the verdict names", async () => {
    await renderTab(SETUP_DEVICE_REQUIRED);
    expect(screen.getByRole("status").textContent).toBe("Recording is held: Left glove: disconnected; this station requires it.");
    expect(rowsOf("Tracking")).toEqual([
      "✓Pico headset passed",
      "!Left controllerDisconnectedAdvisory: does not hold recording.",
      "✗Left glove failedDisconnected; this station requires it",
      "✗Right glove failedNot reported by the capture session; this station requires it",
    ]);
    const rows = within(screen.getByRole("region", { name: "Tracking" })).getAllByRole("listitem");
    expect(rows.map((row) => row.className)).toEqual(["check-row check-row--pass", "check-row check-row--warn", "check-row check-row--fail", "check-row check-row--fail"]);
  });
});

describe("a tracking device", () => {
  const gloves = (required: boolean): SetupStatus => ({
    ...SETUP_READY,
    checks: [
      { id: "device:0", group: "tracking", label: "Headset", status: "pass", detail: null, reported_as: "OpenXR headset" },
      { id: "device:1", group: "tracking", label: "Left glove", status: required ? "fail" : "warn", detail: required ? "disconnected; this station requires it" : "disconnected", reported_as: "Left Manus glove" },
      { id: "device:2", group: "tracking", label: "Right glove", status: "pass", detail: null, reported_as: "Right Manus glove" },
      { id: "device:3", group: "tracking", label: "Waist tracker", status: "pass", detail: null, reported_as: null },
    ],
  });

  it("has the station's name whether or not it is required, with the capture session's name beside it", async () => {
    const { state } = await renderTab(gloves(false));
    const names = () =>
      within(screen.getByRole("region", { name: "Tracking" }))
        .getAllByRole("listitem")
        .map((row) => [row.querySelector(".check-label")?.firstChild?.textContent, row.querySelector(".check-source")?.lastChild?.textContent ?? null]);
    const named = [
      ["Headset", "OpenXR headset"],
      ["Left glove", "Left Manus glove"],
      ["Right glove", "Right Manus glove"],
      // A device the session alone names has one name, and no second line repeats it.
      ["Waist tracker", null],
    ];
    expect(names()).toEqual(named);
    // Requiring the device changes its outcome and its reason, never what the row is called.
    state.answer = gloves(true);
    await settle(DEVICES_REFRESH_MS);
    expect(names()).toEqual(named);
    expect(rowsOf("Tracking")[1]).toBe("✗Left glove failed, which the capture session calls Left Manus gloveDisconnected; this station requires it");
  });

  it("shows no second name for a check from a backend that sends none", async () => {
    await renderTab(SETUP_DEVICE_REQUIRED);
    expect(document.querySelector(".check-source")).toBeNull();
  });
});

describe("a check whose outcome this page does not know", () => {
  it("is shown as unrecognised with its reason, never as passed or not needed", async () => {
    const [first, ...rest] = SETUP_READY.checks.filter((check) => check.group === "system");
    await renderTab({ ...SETUP_READY, checks: [{ ...first, status: "unknown", detail: "waiting for the vendor service" }, ...rest] });
    const row = within(screen.getByRole("region", { name: "System" })).getAllByRole("listitem")[0];
    expect(row.className).toBe("check-row check-row--unknown");
    expect(row.querySelector(".check-mark")?.textContent).toBe("?");
    expect(row.querySelector(".visually-hidden")?.textContent).toBe(" outcome not recognised by this page");
    expect(row.querySelector(".check-detail")?.textContent).toBe("Waiting for the vendor service");
  });
});

describe("a check that only warns", () => {
  it("has its own mark and colour class, its reason, and says in view that it does not hold recording", async () => {
    await renderTab(SETUP_ADVISED);
    expect(rowsOf("System")).toEqual(["!Camera calibrationMissing head_intrinsics.json, head_extrinsics.jsonAdvisory: does not hold recording.", "✓Free disk space passed211.3 GB free"]);
    const advised = within(screen.getByRole("region", { name: "System" })).getAllByRole("listitem")[0];
    expect(advised.className).toBe("check-row check-row--warn");
    // Said once, in view: an advisory row has no hidden word that would be read out beside it.
    expect(within(advised).getByText(ADVISORY_NOTE)).toBeTruthy();
    expect(advised.querySelector(".visually-hidden")).toBeNull();
    // No other outcome carries the note.
    expect(screen.getAllByText(ADVISORY_NOTE)).toHaveLength(1);
  });

  it("says the same of a LiveKit camera whose frames no page reports, whose finding names the recorder as what checks next", async () => {
    const unseen = "not checked here: keep this page in view with the control token entered; the recorder checks this camera itself when a take starts";
    const checks = SETUP_READY.checks.map((check) => (check.id === "camera:ego" ? { ...check, status: "warn" as const, detail: unseen } : check));
    await renderTab({ ...SETUP_READY, checks });
    expect(rowsOf("Cameras")[0]).toBe(`!Ego (head): cam_head${unseen.charAt(0).toUpperCase()}${unseen.slice(1)}Advisory: does not hold recording.`);
    expect(screen.getByRole("status").textContent).toBe("Station setup allows recording.");
  });

  it("leaves the verdict saying recording is allowed", async () => {
    await renderTab(SETUP_ADVISED);
    const verdict = screen.getByRole("status");
    expect(verdict.textContent).toBe("Station setup allows recording.");
    expect(verdict.className).toContain("setup-verdict--clear");
  });
});

describe("the calibration requirement", () => {
  it("is off by default, beside the checklist, with what Off means", async () => {
    await renderTab(SETUP_ADVISED);
    const card = screen.getByRole("region", { name: "Calibration requirement" });
    expect(card.previousElementSibling?.getAttribute("aria-label")).toBe("Checklist");
    expect(within(card).getByLabelText("Require calibration files before recording")).toBe(requirement());
    expect(requirement().checked).toBe(false);
    expect(requirement().disabled).toBe(false);
    expect(within(card).getByText(REQUIREMENT_HELP.off).id).toBe(requirement().getAttribute("aria-describedby"));
    expect(REQUIREMENT_HELP.off).toBe("Off: missing calibration is shown as a warning and does not hold recording.");
  });

  it("says what On means once the choice is saved as on, and nothing of Off", async () => {
    await renderTab(SETUP_UNCALIBRATED, { stationSetup: withRequirement(true) });
    expect(requirement().checked).toBe(true);
    const help = document.getElementById(requirement().getAttribute("aria-describedby") ?? "");
    expect(help?.textContent).toBe(REQUIREMENT_HELP.on);
    expect(REQUIREMENT_HELP.on).toBe("On: recording is held while calibration this station needs is missing.");
    expect(screen.queryByText(REQUIREMENT_HELP.off)).toBeNull();
  });

  it("describes the position the box shows while a new choice is on its way, and the saved one again if it is refused", async () => {
    let refuse: (reason: Error) => void = () => undefined;
    const saveRequireCalibration = vi.fn(() => new Promise<void>((_resolve, reject) => (refuse = reject)));
    await renderTab(SETUP_ADVISED, { saveRequireCalibration });
    fireEvent.click(requirement());
    expect(requirement().checked).toBe(true);
    expect(screen.getByText(REQUIREMENT_HELP.on)).toBeTruthy();
    refuse(new SettingsHttpError("control token is invalid"));
    await settle();
    expect(requirement().checked).toBe(false);
    expect(screen.getByText(REQUIREMENT_HELP.off)).toBeTruthy();
    expect(screen.queryByText(REQUIREMENT_HELP.on)).toBeNull();
  });

  it("saves the new choice and reads the checklist again at once", async () => {
    const { state, loadSetup, saveRequireCalibration, rerender } = await renderTab(SETUP_ADVISED);
    expect(loadSetup).toHaveBeenCalledTimes(1);
    state.answer = SETUP_UNCALIBRATED;
    fireEvent.click(requirement());
    expect(saveRequireCalibration).toHaveBeenCalledWith(true);
    // The dialog then carries the saved value; no timer has run.
    rerender({ stationSetup: withRequirement(true) });
    await settle();
    expect(loadSetup).toHaveBeenCalledTimes(2);
    expect(requirement().checked).toBe(true);
    expect(screen.getByRole("status").textContent).toBe("Recording is held: Camera calibration: missing head_intrinsics.json, head_extrinsics.json.");
    expect(rowsOf("System")[0]).toBe("✗Camera calibration failedMissing head_intrinsics.json, head_extrinsics.json");
  });

  it("shows why a save was refused and goes back to the saved choice", async () => {
    const saveRequireCalibration = vi.fn(async () => {
      throw new SettingsHttpError("control token is invalid");
    });
    const { loadSetup } = await renderTab(SETUP_ADVISED, { saveRequireCalibration });
    fireEvent.click(requirement());
    expect(requirement().checked).toBe(true); // shown while the save is on its way
    await settle();
    expect(requirement().checked).toBe(false);
    expect(within(screen.getByRole("region", { name: "Calibration requirement" })).getByText("Not saved: control token is invalid")).toBeTruthy();
    expect(loadSetup).toHaveBeenCalledTimes(1);
  });

  it("cannot be changed without the control token, and says where to enter it", async () => {
    const { saveRequireCalibration } = await renderTab(SETUP_ADVISED, { controlToken: null, stationSetup: withRequirement(true) });
    expect(requirement().checked).toBe(true);
    expect(requirement().disabled).toBe(true);
    expect(within(screen.getByRole("region", { name: "Calibration requirement" })).getByText(/Enter the control token in the recording panel/)).toBeTruthy();
    expect(saveRequireCalibration).not.toHaveBeenCalled();
  });

  it("is absent until the dialog's station setup has loaded", async () => {
    await renderTab(SETUP_READY, { stationSetup: { kind: "loading" } });
    expect(screen.queryByRole("region", { name: "Calibration requirement" })).toBeNull();
  });
});

describe("the checklist", () => {
  it("groups the checks as Tracking, Cameras and System, each with its outcome and reason", async () => {
    await renderTab(SETUP_HELD);
    const checklist = screen.getByRole("region", { name: "Checklist" });
    expect(within(checklist).getAllByRole("heading", { level: 4 }).map((heading) => heading.textContent)).toEqual(["Tracking", "Cameras", "System"]);
    expect(rowsOf("Tracking")).toEqual(["✓Pico headset passed"]);
    expect(rowsOf("Cameras")).toEqual([
      "✓Ego (head): cam_head passed",
      "✗Left wrist: cam_left failedNo recent frame",
      "–Right wrist not neededNot used by this station",
    ]);
    expect(rowsOf("System")).toEqual(["–Camera calibration not neededMock capture has nothing to calibrate", "✓Free disk space passed211.3 GB free"]);
    // The outcome word is for a screen reader; the mark carries it on screen.
    const failed = within(screen.getByRole("region", { name: "Cameras" })).getAllByRole("listitem")[1];
    expect(failed.className).toBe("check-row check-row--fail");
    expect(failed.querySelector(".check-mark")?.getAttribute("aria-hidden")).toBe("true");
    expect(failed.querySelector(".visually-hidden")?.textContent).toBe(" failed");
  });

  it("leaves out a group the station has nothing in", async () => {
    await renderTab({ ...SETUP_READY, checks: SETUP_READY.checks.filter((check) => check.group !== "tracking") });
    expect(screen.queryByRole("region", { name: "Tracking" })).toBeNull();
    expect(screen.getByRole("region", { name: "Cameras" })).toBeTruthy();
    expect(screen.getByRole("region", { name: "System" })).toBeTruthy();
  });

  it("says so when the backend reports no checks at all", async () => {
    await renderTab({ ...SETUP_READY, checks: [] });
    expect(within(screen.getByRole("region", { name: "Checklist" })).getByText("Nothing is being checked yet.")).toBeTruthy();
  });

  it("is read every two seconds with the control token, so a fixed device shows by itself", async () => {
    const { state, loadSetup } = await renderTab(SETUP_HELD);
    expect(DEVICES_REFRESH_MS).toBe(2_000);
    expect(loadSetup).toHaveBeenCalledTimes(1);
    expect(loadSetup).toHaveBeenLastCalledWith(expect.any(AbortSignal), "tok");
    state.answer = SETUP_READY;
    await settle(1_999);
    expect(loadSetup).toHaveBeenCalledTimes(1);
    await settle(1);
    expect(loadSetup).toHaveBeenCalledTimes(2);
    expect(screen.getByRole("status").textContent).toBe("Station setup allows recording.");
    expect(rowsOf("Cameras")[1]).toBe("✓Left wrist: cam_left passed");
    await settle(DEVICES_REFRESH_MS);
    expect(loadSetup).toHaveBeenCalledTimes(3);
  });

  it("stops reading once the tab is no longer shown", async () => {
    const { loadSetup } = await renderTab(SETUP_READY);
    cleanup();
    await settle(3 * DEVICES_REFRESH_MS);
    expect(loadSetup).toHaveBeenCalledTimes(1);
  });

  it("offers nothing that runs a test", async () => {
    await renderTab(SETUP_HELD);
    expect(within(screen.getByRole("region", { name: "Checklist" })).queryByRole("button")).toBeNull();
    expect(screen.getAllByRole("button").map((button) => button.textContent)).toEqual(["Open", "Open", "Open", "Open"]);
  });

  it("does not fall back to the page's older flow once its own read has answered and then fails", async () => {
    const { state } = await renderTab(SETUP_READY, { setup: SETUP_HELD });
    expect(screen.getByRole("status").textContent).toBe("Station setup allows recording.");
    state.answer = new Error("offline");
    await settle(DEVICES_REFRESH_MS);
    expect(screen.queryByRole("status")).toBeNull();
    expect(screen.queryByRole("region", { name: "Checklist" })).toBeNull();
    expect(screen.getByText("The checks are unavailable: the backend did not answer.")).toBeTruthy();
    // The next read that answers brings the list back.
    state.answer = SETUP_HELD;
    await settle(DEVICES_REFRESH_MS);
    expect(screen.getByRole("status").textContent).toBe("Recording is held: Left wrist: cam_left: no recent frame.");
  });

  it("shows the page's flow until its own read answers, and says so when neither has one", async () => {
    await renderTab(new Error("offline"), { setup: SETUP_HELD });
    expect(screen.getByRole("status").textContent).toBe("Recording is held: Left wrist: cam_left: no recent frame.");
    cleanup();
    await renderTab(new Error("offline"));
    expect(screen.queryByRole("status")).toBeNull();
    expect(screen.getByText("The checks are unavailable: the backend did not answer.")).toBeTruthy();
  });
});

describe("the calibration tools", () => {
  /** The dialog's station setup with other tools than the fixture's, on a station of the given camera type and cameras. */
  const withTools = (tools: typeof TOOLS_FIXTURE, cameraType: string | null = null, cameraRoles = OPERATOR_WITH_CAMERAS_FIXTURE.camera_roles): DevicesTabProps["stationSetup"] => ({
    kind: "loaded",
    value: { tools, operator: { camera_type: cameraType, camera_roles: cameraRoles, require_calibration: false } },
  });
  /** Each tool's line in the list: its name, what is said under it, and whether it can be opened. */
  const rows = () =>
    within(screen.getByRole("region", { name: "Calibration tools" }))
      .getAllByRole("listitem")
      .map((row) => [row.querySelector(".settings-list-name")?.textContent, row.querySelector(".settings-note")?.textContent, !(within(row).getByRole("button", { name: "Open" }) as HTMLButtonElement).disabled]);

  it("lists the headset calibration and the wrist camera calibration as two entries, then the controller–glove offset and the rectification tool, each with its description and an Open button", async () => {
    await renderTab(SETUP_READY);
    const tools = screen.getByRole("region", { name: "Calibration tools" });
    expect(within(tools).getAllByRole("listitem").map((row) => row.querySelector(".settings-list-name")?.textContent)).toEqual([
      "Headset calibration",
      "Wrist camera calibration",
      "Controller–glove offset",
      "Rectification",
    ]);
    expect(within(tools).getByText(TOOLS_FIXTURE[0].description).textContent).toMatch(/the head camera's intrinsics and its position on the headset\.$/);
    expect(within(tools).getByText(TOOLS_FIXTURE[1].description).textContent).toMatch(/a wrist camera's intrinsics; the left or the right camera is chosen in the tool\.$/);
    // The last tool chooses and saves a correction; it is no longer a preview only.
    expect(within(tools).getByText(TOOLS_FIXTURE[3].description).textContent).toMatch(/^Choose, preview and save how each camera's picture is corrected/);
    const buttons = within(tools).getAllByRole("button", { name: "Open" }) as HTMLButtonElement[];
    expect(buttons.map((button) => button.disabled)).toEqual([false, false, false, false]);
    expect(buttons.slice(0, 2).map((button) => button.getAttribute("aria-describedby"))).toEqual(["tool-headset_calibration-why", "tool-wrist_camera_calibration-why"]);
  });

  it("offers the wrist camera calibration where the station has one wrist camera, either one", async () => {
    for (const cameraRoles of [
      { ego: "head_cam", wrist_left: "left_cam", wrist_right: null },
      { ego: "head_cam", wrist_left: null, wrist_right: "right_cam" },
    ]) {
      await renderTab(SETUP_READY, { stationSetup: withTools(TOOLS_FIXTURE, null, cameraRoles) });
      expect(rows().map(([, , opens]) => opens)).toEqual([true, true, true, true]);
      cleanup();
    }
  });

  it("says that a station without a wrist camera has none to calibrate, and does not open that tool", async () => {
    const { onOpenTool } = await renderTab(SETUP_READY, { stationSetup: withTools(TOOLS_FIXTURE, null, { ego: "head_cam", wrist_left: null, wrist_right: null }) });
    expect(rows()[1]).toEqual([
      "Wrist camera calibration",
      `${TOOLS_FIXTURE[1].description} — this station assigns no camera to the Left wrist or the Right wrist role; assign one on the Station tab to use this tool.`,
      false,
    ]);
    expect(rows().map(([, , opens]) => opens)).toEqual([true, false, true, true]);
    for (const button of screen.getAllByRole("button", { name: "Open" })) fireEvent.click(button);
    expect(onOpenTool.mock.calls).toEqual([["headset_calibration"], ["glove_offset"], ["rectification"]]);
  });

  it("says that a station without a head camera has none to calibrate, and does not open the headset calibration", async () => {
    await renderTab(SETUP_READY, { stationSetup: withTools(TOOLS_FIXTURE, null, { ego: null, wrist_left: "left_cam", wrist_right: null }) });
    expect(rows()[0]).toEqual([
      "Headset calibration",
      `${TOOLS_FIXTURE[0].description} — this station assigns no camera to the Ego (head) role; assign one on the Station tab to use this tool.`,
      false,
    ]);
    expect(rows().map(([, , opens]) => opens)).toEqual([false, true, true, true]);
  });

  it("offers a tool that is not about one camera, and a tool of a backend that names no roles, whatever cameras the station has", async () => {
    const unnamed = TOOLS_FIXTURE.map(({ camera_roles: _roles, ...tool }) => tool);
    await renderTab(SETUP_READY, { stationSetup: withTools(unnamed, null, OPERATOR_SETTINGS_FIXTURE.camera_roles) });
    expect(rows().map(([, , opens]) => opens)).toEqual([true, true, true, true]);
    cleanup();
    await renderTab(SETUP_READY, { stationSetup: withTools(TOOLS_FIXTURE, null, OPERATOR_SETTINGS_FIXTURE.camera_roles) });
    expect(rows().map(([, , opens]) => opens)).toEqual([false, false, true, true]);
    expect(noCameraReason(TOOLS_FIXTURE[2], OPERATOR_SETTINGS_FIXTURE.camera_roles)).toBeNull();
  });

  it("gives the backend's own reason before the station's cameras when this build cannot launch a tool", async () => {
    const tools = TOOLS_FIXTURE.map((tool, index) => (index === 1 ? { ...tool, available: false, unavailable_reason: "the calibration directory is not writable" } : tool));
    await renderTab(SETUP_READY, { stationSetup: withTools(tools, null, OPERATOR_SETTINGS_FIXTURE.camera_roles) });
    expect(rows()[1][1]).toBe(`${TOOLS_FIXTURE[1].description} — the calibration directory is not writable.`);
  });

  it("asks the page to open the tool whose Open button is pressed, by its id", async () => {
    const { onOpenTool } = await renderTab(SETUP_READY);
    const buttons = within(screen.getByRole("region", { name: "Calibration tools" })).getAllByRole("button", { name: "Open" });
    for (const button of buttons) fireEvent.click(button);
    expect(onOpenTool.mock.calls).toEqual([["headset_calibration"], ["wrist_camera_calibration"], ["glove_offset"], ["rectification"]]);
  });

  it("says why a tool this build cannot launch is unavailable, and does not open it", async () => {
    const tools = TOOLS_FIXTURE.map((tool, index) => (index === 0 ? { ...tool, available: false, unavailable_reason: "the calibration directory is not writable" } : tool));
    const { onOpenTool } = await renderTab(SETUP_READY, { stationSetup: withTools(tools) });
    expect(screen.getByText(`${TOOLS_FIXTURE[0].description} — the calibration directory is not writable.`)).toBeTruthy();
    const buttons = screen.getAllByRole("button", { name: "Open" }) as HTMLButtonElement[];
    expect(buttons.map((button) => button.disabled)).toEqual([true, false, false, false]);
    fireEvent.click(buttons[0]);
    expect(onOpenTool).not.toHaveBeenCalled();
  });

  it("does not open a tool that is for another camera type than the station's, and says which it is for", async () => {
    const tools = TOOLS_FIXTURE.map((tool, index) => (index === 3 ? { ...tool, applies_to: "sensing_gmsl" } : tool));
    await renderTab(SETUP_READY, { stationSetup: withTools(tools, "oak_d") });
    const buttons = screen.getAllByRole("button", { name: "Open" }) as HTMLButtonElement[];
    expect(buttons.map((button) => button.disabled)).toEqual([false, false, false, true]);
    expect(screen.getByText(`${TOOLS_FIXTURE[3].description} — for SENSING GMSL cameras stations.`)).toBeTruthy();
  });

  it("says why the tools cannot be listed and still shows the checklist", async () => {
    await renderTab(SETUP_READY, { stationSetup: { kind: "error", message: "tools are not available yet" } });
    expect(screen.getByText("Calibration tools unavailable: tools are not available yet")).toBeTruthy();
    expect(screen.getByRole("region", { name: "Checklist" })).toBeTruthy();
    cleanup();
    await renderTab(SETUP_READY, { stationSetup: { kind: "loading" } });
    expect(screen.getByText("Loading…")).toBeTruthy();
  });
});

describe("coming back from a calibration tool", () => {
  /** A dialog around the tab, with a control of its own, as Settings has. */
  const Dialog = ({ children }: { children: ReactNode }) => (
    <div role="dialog" tabIndex={-1} aria-label="Settings">
      <button type="button">Close</button>
      {children}
    </div>
  );

  /** The tab in a dialog that holds focus, as Settings does on opening, while the tools are still being read. */
  async function renderInDialog(overrides: Partial<DevicesTabProps>) {
    const view = await renderTab(SETUP_READY, { stationSetup: { kind: "loading" }, ...overrides }, Dialog);
    const dialog = screen.getByRole("dialog");
    dialog.focus();
    return { dialog, ...view };
  }

  const openButtons = () => within(screen.getByRole("region", { name: "Calibration tools" })).getAllByRole("button", { name: "Open" });

  it("puts focus on the Open button of the tool the operator came back from, once the tools are listed", async () => {
    const { dialog, rerender } = await renderInDialog({ focusTool: "glove_offset" });
    expect(document.activeElement).toBe(dialog);
    rerender({ stationSetup: TOOLS });
    expect(document.activeElement).toBe(openButtons()[2]);
  });

  it("does so once: a later change to the station setup leaves focus where it then is", async () => {
    const { dialog, rerender } = await renderInDialog({ focusTool: "glove_offset" });
    rerender({ stationSetup: TOOLS });
    dialog.focus();
    rerender({ stationSetup: withRequirement(true) });
    expect(document.activeElement).toBe(dialog);
  });

  it("leaves focus on the dialog when there is no tool to go back to, or it is not listed or cannot be opened", async () => {
    const unavailable = TOOLS_FIXTURE.map((tool) => (tool.id === "glove_offset" ? { ...tool, available: false, unavailable_reason: "the calibration directory is not writable" } : tool));
    const cases: Array<Partial<DevicesTabProps>> = [
      { stationSetup: TOOLS },
      { stationSetup: TOOLS, focusTool: null },
      { stationSetup: TOOLS, focusTool: "a_tool_this_build_lacks" },
      { stationSetup: { kind: "loaded", value: { tools: unavailable, operator: OPERATOR_WITH_CAMERAS_FIXTURE } }, focusTool: "glove_offset" },
      // A camera tool at a station that has since lost its cameras cannot be opened either.
      { stationSetup: { kind: "loaded", value: { tools: TOOLS_FIXTURE, operator: OPERATOR_SETTINGS_FIXTURE } }, focusTool: "wrist_camera_calibration" },
    ];
    for (const listed of cases) {
      const { dialog, rerender } = await renderInDialog({ focusTool: listed.focusTool });
      rerender(listed);
      expect(openButtons()).toHaveLength(4);
      expect(document.activeElement).toBe(dialog);
      cleanup();
    }
  });

  it("leaves focus where the operator has moved it while the tools were being read", async () => {
    const { rerender } = await renderInDialog({ focusTool: "glove_offset" });
    const close = screen.getByRole("button", { name: "Close" });
    close.focus();
    rerender({ stationSetup: TOOLS });
    expect(openButtons()).toHaveLength(4);
    expect(document.activeElement).toBe(close);
  });
});
