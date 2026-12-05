// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Settings dialog over a backend that lists the run's cameras: the live pictures it joins a room for, and the
 * identify flow inside the dialog. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import type { LiveKitStreamDescriptor } from "./captureProtocol";
import { FakeRoom } from "./livekitTestDoubles";
import { SettingsPanel, type SettingsBackend } from "./SettingsPanel";
import { ASSIGNMENT_LISTING_FIXTURE, KITCHEN_FIXTURE, OPERATOR_SETTINGS_FIXTURE, SETTINGS_FIXTURE, TASK_FILES_FIXTURE, TOOLS_FIXTURE, fakeStationRegistry } from "./settingsTestDoubles";
import { SETUP_READY } from "./setupTestDoubles";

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
const STREAMS: LiveKitStreamDescriptor[] = ["cam_a", "cam_b", "cam_c"].map((name, index) => ({
  kind: "livekit_camera",
  stream_id: 16 + index,
  name,
  url: "wss://lk",
  room: "r",
  publisher: "sender",
  track: `sensing-camera-${index}`,
  timestamp_basis: 4,
}));

/** A backend whose registry holds the station with its cameras; nothing else of it is asked for here. */
function backendWithCameras(): SettingsBackend {
  const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE);
  const unused = async (): Promise<never> => {
    throw new Error("not part of this test");
  };
  return {
    addStation: registry.addStation,
    updateStation: registry.updateStation,
    deleteStation: registry.deleteStation,
    selectStation: registry.selectStation,
    loadSetup: async () => SETUP_READY,
    loadDeployment: async () => SETTINGS_FIXTURE,
    loadStationSetup: async () => ({ operator: OPERATOR_SETTINGS_FIXTURE, tools: TOOLS_FIXTURE, taskFiles: TASK_FILES_FIXTURE, stations: registry.listing }),
    loadTaskFile: async () => KITCHEN_FIXTURE,
    saveOperator: unused,
    importTaskFile: unused,
    removeTaskFile: unused,
  };
}

/** The dialog on its Station tab, once the registry has loaded. */
async function openStationTab(liveKitStreams: LiveKitStreamDescriptor[] | "not given" = STREAMS) {
  const onClose = vi.fn();
  render(
    <SettingsPanel
      open
      onClose={onClose}
      sidebarWidth={460}
      sidebarDefault={460}
      onResetSidebar={vi.fn()}
      sidebarOpen
      onSidebarOpen={vi.fn()}
      handViewShown
      onHandViewShown={vi.fn()}
      controlToken="tok"
      onOpenTool={vi.fn()}
      liveKitStreams={liveKitStreams === "not given" ? undefined : liveKitStreams}
      backend={backendWithCameras()}
    />,
  );
  await screen.findByRole("region", { name: "Stations" });
  return { onClose };
}

/** Lets the token request and the room connection answer. */
async function settled(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;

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

describe("the Station tab's live pictures", () => {
  it("joins the cameras' room only while a station's editor shows them", async () => {
    await openStationTab();
    await settled();
    expect(FakeRoom.instances).toHaveLength(0);
    fireEvent.click(button("Edit"));
    await settled();
    expect(FakeRoom.instances).toHaveLength(1);
    // Connected, with nothing published yet by the stand-in room: each camera's picture says what it waits for.
    expect(within(screen.getByRole("list", { name: "Cameras" })).getAllByText("Waiting for camera")).toHaveLength(3);
    fireEvent.click(button("Cancel"));
    expect(FakeRoom.instances[0].disconnect).toHaveBeenCalled();
    await settled();
    expect(FakeRoom.instances).toHaveLength(1);
  });

  it("joins no room for a page that was given no streams, and says each picture's place has none", async () => {
    await openStationTab("not given");
    fireEvent.click(button("Edit"));
    await settled();
    expect(FakeRoom.instances).toHaveLength(0);
    expect(screen.getAllByText("No live picture here")).toHaveLength(3);
  });

  it("keeps one room through the identify flow", async () => {
    await openStationTab();
    fireEvent.click(button("Edit"));
    await settled();
    fireEvent.click(button("Identify cameras"));
    await settled();
    expect(FakeRoom.instances).toHaveLength(1);
    expect(FakeRoom.instances[0].disconnect).not.toHaveBeenCalled();
    expect(within(screen.getByRole("group", { name: "Identify cameras" })).getAllByText("Waiting for camera")).toHaveLength(1);
  });
});

describe("the identify flow inside the Settings dialog", () => {
  it("keeps keyboard focus inside the dialog, and Escape closes only the flow", async () => {
    const { onClose } = await openStationTab();
    fireEvent.click(button("Edit"));
    fireEvent.click(button("Identify cameras"));
    const dialog = screen.getByRole("dialog", { name: "Settings" });
    expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Camera 1 of 3" }));
    expect(dialog.contains(document.activeElement)).toBe(true);
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(onClose).not.toHaveBeenCalled();
    expect(screen.queryByRole("group", { name: "Identify cameras" })).toBeNull();
    expect(screen.getByRole("group", { name: "Edit Bench A" })).toBeTruthy();
    expect(document.activeElement).toBe(button("Identify cameras"));
  });

  it("leaves the dialog's Tab order with only the flow's own buttons in the editor", async () => {
    await openStationTab();
    fireEvent.click(button("Edit"));
    fireEvent.click(button("Identify cameras"));
    const editor = screen.getByRole("group", { name: "Edit Bench A" });
    expect(within(editor).getAllByRole("button").map((control) => control.textContent)).toEqual(["Ego (head)", "Left wrist", "Right wrist", "Not one of these", "Back", "Cancel"]);
    expect(within(editor).queryAllByRole("textbox")).toHaveLength(0);
    expect(within(editor).queryAllByRole("combobox")).toHaveLength(0);
  });
});
