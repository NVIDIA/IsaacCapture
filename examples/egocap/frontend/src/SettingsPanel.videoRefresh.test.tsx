// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The mounted Settings dialog keeps the video observations of the Station tab current while it is open. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { SettingsPanel, type SettingsBackend } from "./SettingsPanel";
import type { CameraVideo, RoomVideo, StationListing, StationRecord } from "./stationsApi";
import { ASSIGNED_STATION_FIXTURE, ASSIGNMENT_LISTING_FIXTURE, CAMERAS_FIXTURE, KITCHEN_FIXTURE, OPERATOR_SETTINGS_FIXTURE, SETTINGS_FIXTURE, TASK_FILES_FIXTURE, TOOLS_FIXTURE, fakeStationRegistry } from "./settingsTestDoubles";
import { SETUP_READY } from "./setupTestDoubles";

const REFRESH_MS = 2000;
const STALE_WARNING = "The video status could not be read again; what is shown may be out of date.";

/** A listing whose cameras and room carry the given observations. */
function listingWith(videos: Record<string, CameraVideo | undefined>, room?: RoomVideo): StationListing {
  return { ...ASSIGNMENT_LISTING_FIXTURE, cameras: CAMERAS_FIXTURE.map((camera) => ({ ...camera, video: videos[camera.name] })), video: room };
}

const frames = (count: number, age: number | null): CameraVideo => ({ subscribed: true, frames_received: count, last_frame_age_s: age });

function backendOf(loadStations: SettingsBackend["loadStations"], initial: StationListing = ASSIGNMENT_LISTING_FIXTURE, selected?: (answered: StationListing) => StationListing): SettingsBackend {
  const registry = fakeStationRegistry(initial);
  const unused = async (): Promise<never> => {
    throw new Error("not part of this test");
  };
  return {
    addStation: registry.addStation,
    updateStation: registry.updateStation,
    deleteStation: registry.deleteStation,
    selectStation: async (token, id, unnamed) => {
      const answered = await registry.selectStation(token, id, unnamed);
      registry.listing = selected?.(answered) ?? answered;
      return registry.listing;
    },
    loadSetup: async () => SETUP_READY,
    loadDeployment: async () => SETTINGS_FIXTURE,
    loadStationSetup: async () => ({ operator: OPERATOR_SETTINGS_FIXTURE, tools: TOOLS_FIXTURE, taskFiles: TASK_FILES_FIXTURE, stations: registry.listing }),
    loadStations,
    loadTaskFile: async () => KITCHEN_FIXTURE,
    saveOperator: unused,
    importTaskFile: unused,
    removeTaskFile: unused,
  };
}

function panel(backend: SettingsBackend, open = true) {
  return (
    <SettingsPanel
      open={open}
      onClose={vi.fn()}
      sidebarWidth={460}
      sidebarDefault={460}
      onResetSidebar={vi.fn()}
      sidebarOpen
      onSidebarOpen={vi.fn()}
      handViewShown
      onHandViewShown={vi.fn()}
      controlToken="tok"
      onOpenTool={vi.fn()}
      backend={backend}
    />
  );
}

/** Mounts the dialog on its Station tab once the setup has loaded, with fake timers running. */
async function mount(backend: SettingsBackend) {
  const view = render(panel(backend));
  await advance(0);
  expect(screen.getByRole("region", { name: "Stations" })).toBeTruthy();
  return view;
}

async function advance(ms: number): Promise<void> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

const SPARE: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: { ego: null, wrist_left: null, wrist_right: null }, problems: [] };

const text = () => document.body.textContent ?? "";

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("the Station tab's video status while the dialog stays open", () => {
  it("updates a camera's line after a refresh without reopening the dialog or saving anything", async () => {
    const reads = [listingWith({ cam_a: frames(3, 0.4) }), listingWith({ cam_a: frames(90, 0.2) })];
    const loadStations = vi.fn(async () => reads.shift() ?? listingWith({ cam_a: frames(90, 0.2) }));
    const backend = backendOf(loadStations);
    await mount(backend);
    // The camera lines are drawn in the station editor.
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    expect(text()).not.toContain("Video: 3 frames");
    await advance(REFRESH_MS);
    expect(text()).toContain("Video: 3 frames, last one 0.4 s ago");
    await advance(REFRESH_MS);
    expect(text()).toContain("Video: 90 frames, last one 0.2 s ago");
    expect(text()).not.toContain("Video: 3 frames");
    expect(loadStations).toHaveBeenCalledTimes(2);
  });

  it("shows the stale warning when a read fails, keeps the last values, and clears it when a read succeeds", async () => {
    let next: () => Promise<StationListing> = async () => listingWith({ cam_a: frames(5, 1) });
    await mount(backendOf(vi.fn(() => next())));
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    await advance(REFRESH_MS);
    expect(text()).toContain("Video: 5 frames, last one 1 s ago");
    expect(text()).not.toContain(STALE_WARNING);
    next = async () => {
      throw new Error("offline");
    };
    await advance(REFRESH_MS);
    expect(text()).toContain(STALE_WARNING);
    expect(text()).toContain("Video: 5 frames, last one 1 s ago");
    next = async () => listingWith({ cam_a: frames(9, 0.5) });
    await advance(REFRESH_MS);
    expect(text()).not.toContain(STALE_WARNING);
    expect(text()).toContain("Video: 9 frames, last one 0.5 s ago");
  });

  it("shows what the room waits for, and the timing problem when it waits for nothing", async () => {
    let room: RoomVideo = { joined: true, waiting: "reconnecting to the video room" };
    await mount(backendOf(vi.fn(async () => listingWith({}, room))));
    await advance(REFRESH_MS);
    expect(text()).toContain("Video room: reconnecting to the video room");
    room = { joined: true, waiting: null, timing_problem: "the publisher did not answer clock-sync requests" };
    await advance(REFRESH_MS);
    expect(text()).not.toContain("Video room:");
    expect(text()).toContain("Video timing: the publisher did not answer clock-sync requests");
  });

  it("keeps an unsaved edit in the station editor across a refresh", async () => {
    const loadStations = vi.fn(async () => listingWith({ cam_a: frames(1, 0.1) }));
    await mount(backendOf(loadStations));
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.change(screen.getByLabelText("Port label of cam_a"), { target: { value: "typed, not saved" } });
    await advance(REFRESH_MS);
    expect(loadStations).toHaveBeenCalledTimes(1);
    expect(text()).toContain("Video: 1 frames, last one 0.1 s ago");
    expect((screen.getByLabelText("Port label of cam_a") as HTMLInputElement).value).toBe("typed, not saved");
    expect(screen.getByRole("group", { name: "Edit Bench A" })).toBeTruthy();
  });

  it("stops reading when the dialog closes and never applies a read that answers after the close", async () => {
    let answer: ((listing: StationListing) => void) | undefined;
    const loadStations = vi.fn(
      () =>
        new Promise<StationListing>((resolve) => {
          answer = resolve;
        }),
    );
    const backend = backendOf(loadStations);
    const view = await mount(backend);
    await advance(REFRESH_MS);
    expect(loadStations).toHaveBeenCalledTimes(1);
    view.rerender(panel(backend, false));
    await advance(0);
    await act(async () => {
      answer?.(listingWith({ cam_a: frames(77, 0.1) }));
    });
    await advance(REFRESH_MS * 5);
    expect(loadStations).toHaveBeenCalledTimes(1);
    // Reopened, the late answer is not shown: the observations start again from what is read next.
    view.rerender(panel(backend, true));
    await advance(0);
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    expect(text()).not.toContain("77 frames");
  });

  it("does not poll a backend that cannot list the stations again", async () => {
    const backend = backendOf(undefined);
    await mount(backend);
    await advance(REFRESH_MS * 5);
    expect(text()).not.toContain(STALE_WARNING);
  });

  it.each([
    ["no longer reports the camera's video", listingWith({})],
    ["no longer lists the camera", { ...listingWith({}), cameras: CAMERAS_FIXTURE.slice(1).map((camera) => ({ ...camera })) }],
  ])("shows no room or camera line once a successful read %s, keeping the station rows", async (_name, empty) => {
    const seeded = listingWith({ cam_a: frames(4, 0.3) }, { joined: true, waiting: "reconnecting to the video room", timing_problem: "the clocks drift" });
    await mount(backendOf(vi.fn(async () => empty), seeded));
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    expect(text()).toContain("Video room: reconnecting to the video room");
    expect(text()).toContain("Video: 4 frames, last one 0.3 s ago");
    await advance(REFRESH_MS);
    expect(text()).not.toContain("Video room:");
    expect(text()).not.toContain("Video timing:");
    expect(text()).not.toContain("Video: 4 frames");
    expect(text()).not.toContain(STALE_WARNING);
    expect(screen.getByLabelText("Port label of cam_a")).toBeTruthy();
    expect(screen.getByRole("group", { name: "Edit Bench A" })).toBeTruthy();
  });

  it("never applies a read that answers late after a saved station listing superseded the one it started under", async () => {
    const two: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, SPARE] };
    const answers: Array<(listing: StationListing) => void> = [];
    let first = true;
    const loadStations = vi.fn(() => {
      if (!first) return Promise.resolve(listingWith({ cam_a: frames(2, 0.2) }));
      first = false;
      return new Promise<StationListing>((resolve) => answers.push(resolve));
    });
    const backend = backendOf(loadStations, two, (answered) => ({ ...answered, cameras: listingWith({ cam_a: frames(2, 0.2) }).cameras }));
    await mount(backend);
    await advance(REFRESH_MS);
    expect(loadStations).toHaveBeenCalledTimes(1);
    // Saving another station in use returns a new listing while the first read is still unanswered.
    fireEvent.click(screen.getByRole("radio", { name: "Use Cart B" }));
    await advance(0);
    fireEvent.click(screen.getAllByRole("button", { name: "Edit" })[0]);
    expect(text()).toContain("Video: 2 frames, last one 0.2 s ago");
    await act(async () => {
      answers[0](listingWith({ cam_a: frames(77, 0.1) }, { joined: true, waiting: "an old room" }));
    });
    await advance(0);
    expect(text()).not.toContain("77 frames");
    expect(text()).not.toContain("an old room");
    expect(text()).toContain("Video: 2 frames, last one 0.2 s ago");
  });
});
