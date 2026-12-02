// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Settings dialog around the camera assignment: keyboard focus and Escape with the identify flow open, the room
 * it joins or does not join, and the Camera setup card of a site without stations. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { LiveKitStreamDescriptor } from "./captureProtocol";
import { FakeRoom } from "./livekitTestDoubles";
import { SettingsPanel, type SettingsBackend, type SettingsPanelProps } from "./SettingsPanel";
import {
  ASSIGNED_STATION_FIXTURE,
  ASSIGNMENT_LISTING_FIXTURE,
  CAMERAS_FIXTURE,
  KITCHEN_FIXTURE,
  SETTINGS_FIXTURE,
  STAMPED_FILES_FIXTURE,
  TASK_FILES_FIXTURE,
  TOOLS_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  fakePicture,
  fakeStationRegistry,
  type FakeRegistryOptions,
} from "./settingsTestDoubles";
import { SETUP_READY } from "./setupTestDoubles";
import type { StationListing, StationRecord } from "./stationsApi";

vi.mock("livekit-client", async () => {
  const doubles = await import("./livekitTestDoubles");
  return {
    Room: doubles.FakeRoom,
    RoomEvent: {
      TrackSubscribed: "TrackSubscribed",
      TrackUnsubscribed: "TrackUnsubscribed",
      ParticipantDisconnected: "ParticipantDisconnected",
      Reconnecting: "Reconnecting",
      Reconnected: "Reconnected",
      Disconnected: "Disconnected",
      DataReceived: "DataReceived",
    },
    Track: { Kind: { Video: "video", Audio: "audio" } },
  };
});

/** The three cameras of the listing as the capture session offers their video. */
const STREAMS: LiveKitStreamDescriptor[] = ["cam_a", "cam_b", "cam_c"].map((name, index) => ({ kind: "livekit_camera", stream_id: 16 + index, name, url: "wss://lk", room: "r", publisher: "sender", track: `sensing-camera-${index}`, timestamp_basis: 4 }));
const SPARE: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: { ego: null, wrist_left: null, wrist_right: null }, problems: [] };
const NO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null, label: "Station 01" };
const SETUP = { camera_type: "sensing_gmsl", camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, camera_labels: { cam_a: "J1", cam_b: "J2", cam_c: "J3" } };
const RESTART = "The camera roles were changed after the capture stack started; start the capture stack again before recording.";

/** The dialog's backend over an in-memory registry. */
function backendOver(initial: StationListing, options: FakeRegistryOptions = {}, overrides: Partial<SettingsBackend> = {}) {
  const registry = fakeStationRegistry(initial, options);
  const unused = async (): Promise<never> => {
    throw new Error("not part of this test");
  };
  const backend = {
    addStation: vi.fn(registry.addStation),
    updateStation: vi.fn(registry.updateStation),
    deleteStation: vi.fn(registry.deleteStation),
    selectStation: vi.fn(registry.selectStation),
    previewRoles: vi.fn(registry.previewRoles),
    confirmLens: vi.fn(registry.confirmLens),
    loadSetup: async () => SETUP_READY,
    loadDeployment: async () => SETTINGS_FIXTURE,
    loadStationSetup: vi.fn(async () => ({ operator: registry.operatorSettings(), tools: TOOLS_FIXTURE, taskFiles: TASK_FILES_FIXTURE, stations: registry.listing })),
    loadTaskFile: async () => KITCHEN_FIXTURE,
    saveOperator: vi.fn(registry.saveOperator),
    importTaskFile: unused,
    removeTaskFile: unused,
    ...overrides,
  };
  return { backend, registry };
}

/** The dialog on its Station tab, once the registry has loaded. */
async function openStationTab(backend: SettingsBackend, props: Partial<SettingsPanelProps> = {}) {
  const onClose = vi.fn();
  render(<SettingsPanel open onClose={onClose} sidebarWidth={460} sidebarDefault={460} onResetSidebar={vi.fn()} sidebarOpen onSidebarOpen={vi.fn()} handViewShown onHandViewShown={vi.fn()} controlToken="tok" onOpenTool={vi.fn()} renderPicture={fakePicture} backend={backend} {...props} />);
  await screen.findByRole("region", { name: "Stations" });
  return { onClose };
}

/** Lets a token request and a room connection answer, had they been made. */
async function settled(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const dialog = () => screen.getByRole("dialog", { name: "Settings" });
const flow = () => screen.getByRole("group", { name: "Identify cameras" });
const flowOpen = () => screen.queryByRole("group", { name: "Identify cameras" }) !== null;
/** Press Tab as the dialog hears it, and say where focus went. */
function tab(shiftKey = false): HTMLElement {
  fireEvent.keyDown(document, { key: "Tab", shiftKey });
  return document.activeElement as HTMLElement;
}

beforeEach(() => {
  FakeRoom.reset();
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({ status: 200, ok: true, json: async () => ({ token: "tok" }) })),
  );
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("keyboard focus in the identify flow inside the Settings dialog", () => {
  it("goes from each step's heading to that step's first button with one Tab", async () => {
    await openStationTab(backendOver(ASSIGNMENT_LISTING_FIXTURE).backend);
    fireEvent.click(button("Edit"));
    fireEvent.click(button("Identify cameras"));
    expect(document.activeElement).toBe(within(flow()).getByRole("heading", { name: "Camera 1 of 3" }));
    const first = tab();
    expect(first.textContent).toBe("Ego (head)");
    expect(flow().contains(first)).toBe(true);
    expect(tab().textContent).toBe("Left wrist");
    fireEvent.click(button("Left wrist"));
    expect(document.activeElement).toBe(within(flow()).getByRole("heading", { name: "Camera 2 of 3" }));
    expect(tab().textContent).toBe("Ego (head)");
    // The last check: its heading leads to the first camera's Redo.
    fireEvent.click(button("Right wrist"));
    fireEvent.click(button("Not one of these"));
    expect(document.activeElement).toBe(within(flow()).getByRole("heading", { name: "Check the cameras" }));
    expect(tab().getAttribute("aria-label")).toBe("Redo cam_a");
  });

  it("goes back with Shift+Tab to the control before the flow, and stays inside the dialog", async () => {
    await openStationTab(backendOver(ASSIGNMENT_LISTING_FIXTURE).backend);
    fireEvent.click(button("Edit"));
    fireEvent.click(button("Identify cameras"));
    const before = tab(true);
    expect(dialog().contains(before)).toBe(true);
    expect(flow().contains(before)).toBe(false);
    expect(before).toBe(screen.getByRole("radio", { name: "Use Bench A" }));
    // And forward again from there, into the flow.
    expect(tab().textContent).toBe("Ego (head)");
  });
});

describe("Escape with the identify flow open inside the Settings dialog", () => {
  /** The editor with a label typed and not saved, the flow open and one camera answered. */
  async function midFlow() {
    const { backend } = backendOver(ASSIGNMENT_LISTING_FIXTURE);
    const { onClose } = await openStationTab(backend);
    fireEvent.click(button("Edit"));
    fireEvent.change(screen.getByLabelText("Port label of cam_a"), { target: { value: "typed, not saved" } });
    fireEvent.click(button("Identify cameras"));
    fireEvent.click(button("Right wrist"));
    return { backend, onClose };
  }
  /** What must hold after that Escape: the flow is gone with nothing taken from it, and the rest is as it was. */
  function expectOnlyTheFlowClosed(backend: SettingsBackend, onClose: () => void) {
    expect(flowOpen()).toBe(false);
    expect(onClose).not.toHaveBeenCalled();
    expect(screen.getByRole("group", { name: "Edit Bench A" })).toBeTruthy();
    expect((screen.getByLabelText("Port label of cam_a") as HTMLInputElement).value).toBe("typed, not saved");
    expect((screen.getByLabelText("Role of cam_a") as HTMLSelectElement).value).toBe("ego");
    expect(document.activeElement).toBe(button("Identify cameras"));
    expect(backend.updateStation).not.toHaveBeenCalled();
  }

  it("cancels the flow and leaves Settings open, with focus on the flow's heading", async () => {
    const { backend, onClose } = await midFlow();
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expectOnlyTheFlowClosed(backend, onClose);
  });

  it("cancels the flow and leaves Settings open, with focus on a control of the dialog outside the flow", async () => {
    const { backend, onClose } = await midFlow();
    const outside = tab(true);
    expect(flow().contains(outside)).toBe(false);
    fireEvent.keyDown(outside, { key: "Escape" });
    expectOnlyTheFlowClosed(backend, onClose);
  });

  it("cancels the flow and leaves Settings open, with focus on a Settings tab button or on nothing", async () => {
    const first = await midFlow();
    button("Station").focus();
    fireEvent.keyDown(button("Station"), { key: "Escape" });
    expectOnlyTheFlowClosed(first.backend, first.onClose);
    cleanup();
    const second = await midFlow();
    (document.activeElement as HTMLElement).blur();
    fireEvent.keyDown(document.body, { key: "Escape" });
    expectOnlyTheFlowClosed(second.backend, second.onClose);
  });

  it("is the dialog's again once the flow and the editor are closed", async () => {
    const { onClose } = await midFlow();
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    // Focus is on the editor's Identify button: this Escape closes the editor, as before.
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(screen.queryByRole("group", { name: "Edit Bench A" })).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("keeps the flow's place and its focus when the listed cameras change under it", async () => {
    const two: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, SPARE] };
    const { backend, registry } = backendOver(two);
    // The stack was started again with two cameras while Settings was open: the next listing says so.
    backend.selectStation = vi.fn(async (token: string, id: string | null) => {
      const answered = await registry.selectStation(token, id);
      registry.listing = { ...answered, cameras: CAMERAS_FIXTURE.slice(0, 2) };
      return registry.listing;
    });
    const { onClose } = await openStationTab(backend);
    fireEvent.click(screen.getAllByRole("button", { name: "Edit" })[0]);
    fireEvent.click(button("Identify cameras"));
    fireEvent.click(button("Ego (head)"));
    fireEvent.click(button("Left wrist"));
    const heading = screen.getByRole("heading", { name: "Camera 3 of 3" });
    fireEvent.click(screen.getByRole("radio", { name: "Use Cart B" }));
    await waitFor(() => expect(backend.loadStationSetup).toHaveBeenCalledTimes(2));
    await settled();
    expect(screen.getByRole("heading", { name: "Camera 3 of 3" })).toBe(heading);
    fireEvent.click(button("Right wrist"));
    expect(within(flow()).getByText("J3 · cam_c is no longer listed, so it is given no role here.")).toBeTruthy();
    expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Check the cameras" }));
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(flowOpen()).toBe(false);
    expect(onClose).not.toHaveBeenCalled();
  });
});

describe("Escape with a lens file's confirmation open inside the Settings dialog", () => {
  it("backs out of the confirmation and leaves Settings open", async () => {
    const { backend } = backendOver(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    const { onClose } = await openStationTab(backend);
    fireEvent.click(button("This is J2 · cam_b's lens"));
    button("Close").focus();
    fireEvent.keyDown(button("Close"), { key: "Escape" });
    expect(onClose).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
    expect(document.activeElement).toBe(button("This is J2 · cam_b's lens"));
    expect(backend.confirmLens).not.toHaveBeenCalled();
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

describe("the room the Station tab joins for its pictures", () => {
  it("is not joined by an editor that lists no camera, though the session offers streams", async () => {
    const captureOnly = CAMERAS_FIXTURE.map((camera) => ({ ...camera, bridged: false, device: null, launched_role: null }));
    await openStationTab(backendOver({ ...ASSIGNMENT_LISTING_FIXTURE, cameras: captureOnly }).backend, { liveKitStreams: STREAMS, renderPicture: undefined });
    fireEvent.click(button("Edit"));
    await settled();
    expect(screen.getByLabelText("Ego (head)")).toBeTruthy();
    expect(FakeRoom.instances).toHaveLength(0);
    expect(fetch).not.toHaveBeenCalled();
  });

  it("is not joined by an editor of a backend that lists no cameras at all", async () => {
    await openStationTab(backendOver({ ...ASSIGNMENT_LISTING_FIXTURE, cameras: undefined }).backend, { liveKitStreams: STREAMS, renderPicture: undefined });
    fireEvent.click(button("Edit"));
    await settled();
    expect(FakeRoom.instances).toHaveLength(0);
  });

  it("is not joined while a stand-in draws the pictures", async () => {
    await openStationTab(backendOver(ASSIGNMENT_LISTING_FIXTURE).backend, { liveKitStreams: STREAMS });
    fireEvent.click(button("Edit"));
    await settled();
    expect(screen.getByRole("img", { name: "Picture of cam_a" })).toBeTruthy();
    expect(FakeRoom.instances).toHaveLength(0);
  });

  it("is joined once by the Camera setup card of a site without stations, and left when the dialog closes", async () => {
    const view = await openStationTab(backendOver(NO_STATIONS, { setup: SETUP }).backend, { liveKitStreams: STREAMS, renderPicture: undefined });
    await settled();
    expect(FakeRoom.instances).toHaveLength(1);
    expect(within(screen.getByRole("region", { name: "Camera setup" })).getAllByText("Waiting for camera")).toHaveLength(3);
    expect(FakeRoom.instances[0].localParticipant.publishData).not.toHaveBeenCalled();
    fireEvent.click(button("Close"));
    expect(view.onClose).toHaveBeenCalledTimes(1);
  });
});

describe("the Camera setup card inside the Settings dialog", () => {
  const setupCard = () => within(screen.getByRole("region", { name: "Camera setup" }));
  const stationsCard = () => within(screen.getByRole("region", { name: "Stations" }));

  it("lists the run's cameras, and after a save reads the listing again and says what it means for the run, once", async () => {
    const { backend } = backendOver(NO_STATIONS, { files: STAMPED_FILES_FIXTURE, setup: SETUP });
    await openStationTab(backend);
    expect(setupCard().getByRole("list", { name: "Cameras" })).toBeTruthy();
    expect(screen.queryByText(RESTART)).toBeNull();
    fireEvent.click(setupCard().getByRole("button", { name: "Swap wrists" }));
    await setupCard().findByText("Saving will:");
    expect(backend.previewRoles).toHaveBeenCalledWith("tok", null, { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" });
    fireEvent.click(setupCard().getByRole("button", { name: "Save camera setup" }));
    await waitFor(() => expect(backend.loadStationSetup).toHaveBeenCalledTimes(2));
    expect(backend.saveOperator).toHaveBeenCalledWith("tok", { camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" } });
    expect((await setupCard().findByText(RESTART)).className).toContain("tone-warning");
    expect(stationsCard().queryByText(RESTART)).toBeNull();
    expect(setupCard().getByText("left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') moved to right_wrist_camera_intrinsics.json.")).toBeTruthy();
    expect((setupCard().getByLabelText("Role of cam_b") as HTMLSelectElement).value).toBe("wrist_right");
  });

  it("does not read the listing again for a save that changes no role", async () => {
    const { backend } = backendOver(NO_STATIONS, { files: STAMPED_FILES_FIXTURE, setup: SETUP });
    await openStationTab(backend);
    fireEvent.change(setupCard().getByLabelText("Port label of cam_a"), { target: { value: "port A" } });
    fireEvent.click(setupCard().getByRole("button", { name: "Save camera setup" }));
    await waitFor(() => expect(backend.saveOperator).toHaveBeenCalledWith("tok", { camera_labels: { cam_a: "port A" } }));
    await settled();
    expect(backend.loadStationSetup).toHaveBeenCalledTimes(1);
  });

  it("hands its roles and its port labels to the first station added", async () => {
    const { backend, registry } = backendOver(NO_STATIONS, { files: STAMPED_FILES_FIXTURE, setup: SETUP });
    await openStationTab(backend);
    fireEvent.change(screen.getByLabelText("New station name"), { target: { value: "Bench A" } });
    fireEvent.click(button("Add station"));
    await waitFor(() => expect(screen.queryByRole("region", { name: "Camera setup" })).toBeNull());
    expect(backend.addStation).toHaveBeenCalledWith("tok", { ...SETUP, name: "Bench A" });
    expect(registry.inUse()).toMatchObject({ name: "Bench A", camera_roles: SETUP.camera_roles, camera_labels: SETUP.camera_labels });
    expect(stationsCard().getByText("Ego (head): J1 · cam_a; Left wrist: J2 · cam_b; Right wrist: J3 · cam_c")).toBeTruthy();
  });

  it("lets a lens file that names no camera be confirmed there, and shows it in neither card afterwards", async () => {
    const { backend } = backendOver(NO_STATIONS, { files: UNSTAMPED_WRIST_FILES_FIXTURE, setup: SETUP });
    await openStationTab(backend);
    expect(stationsCard().queryByRole("region", { name: "Lens files that name no camera" })).toBeNull();
    fireEvent.click(setupCard().getByRole("button", { name: "This is J2 · cam_b's lens" }));
    fireEvent.click(setupCard().getByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(screen.queryByRole("region", { name: "Lens files that name no camera" })).toBeNull());
    expect(backend.confirmLens).toHaveBeenCalledWith("tok", [{ file: "left_wrist_camera_intrinsics.json", camera: "cam_b" }]);
    expect(await setupCard().findByText("left_wrist_camera_intrinsics.json is confirmed as the lens of camera 'cam_b' (port label 'J2').")).toBeTruthy();
  });
});

describe("where the Station tab says that the live pictures cannot be had", () => {
  const UNAVAILABLE = "Live pictures unavailable: LiveKit signing credentials are not configured";
  /** The dialog over a backend whose video room cannot be joined, with no stand-in for the pictures. */
  async function openWithoutVideo(initial: StationListing, options: FakeRegistryOptions = {}) {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ status: 503, ok: false, json: async () => ({ detail: "LiveKit signing credentials are not configured" }) })),
    );
    await openStationTab(backendOver(initial, options).backend, { liveKitStreams: STREAMS, renderPicture: undefined });
  }
  /** The element's own class names and those of the elements before and after it. */
  const neighbours = (element: HTMLElement) => [element.previousElementSibling?.className, element.className, element.nextElementSibling?.className];

  it("says it once in a station's editor, between the fields and the camera list it is about", async () => {
    await openWithoutVideo(ASSIGNMENT_LISTING_FIXTURE);
    fireEvent.click(button("Edit"));
    const line = await screen.findByText(UNAVAILABLE);
    expect(neighbours(line)).toEqual(["settings-fields", "settings-note tone-warning camera-pictures-note", "camera-assign"]);
    expect(screen.getByRole("group", { name: "Edit Bench A" }).contains(line)).toBe(true);
    expect(screen.getAllByText(UNAVAILABLE)).toHaveLength(1);
  });

  it("says it inside each step of the identify flow, under the step's heading, so that it is part of what the step brings into view", async () => {
    await openWithoutVideo(ASSIGNMENT_LISTING_FIXTURE);
    fireEvent.click(button("Edit"));
    await screen.findByText(UNAVAILABLE);
    fireEvent.click(button("Identify cameras"));
    const order = () => Array.from(flow().children).map((child) => `${child.tagName.toLowerCase()}.${child.className}`);
    expect(order().slice(0, 4)).toEqual(["h4.camera-identify-heading", "p.camera-identify-camera", "p.settings-note tone-warning camera-pictures-note", "div.camera-picture camera-picture--large"]);
    expect(within(flow()).getByText(UNAVAILABLE)).toBeTruthy();
    expect(screen.getAllByText(UNAVAILABLE)).toHaveLength(1);
    fireEvent.click(button("Ego (head)"));
    fireEvent.click(button("Left wrist"));
    fireEvent.click(button("Right wrist"));
    expect(order().slice(0, 3)).toEqual(["h4.camera-identify-heading", "p.settings-note tone-warning camera-pictures-note", "ul.camera-identify-check"]);
    expect(screen.getAllByText(UNAVAILABLE)).toHaveLength(1);
  });

  it("says it in the Camera setup card under the camera type, not on top of it", async () => {
    await openWithoutVideo(NO_STATIONS, { setup: SETUP });
    const line = await screen.findByText(UNAVAILABLE);
    expect(neighbours(line)).toEqual(["settings-fields", "settings-note tone-warning camera-pictures-note", "camera-assign"]);
    expect(screen.getByRole("region", { name: "Camera setup" }).contains(line)).toBe(true);
    expect(screen.getAllByText(UNAVAILABLE)).toHaveLength(1);
  });
});
