// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** A station's editor says what a save of changed roles will do to the calibration files before it is pressed, and the card what it did. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { PREVIEW_DELAY_MS } from "./SaveForecast";
import {
  ASSIGNED_STATION_FIXTURE,
  ASSIGNMENT_LISTING_FIXTURE,
  CAMERAS_FIXTURE,
  STAMPED_FILES_FIXTURE,
  UNSTAMPED_IN_THE_WAY_FILES_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  fakePicture,
  fakeStationRegistry,
  type FakeCalibrationFiles,
} from "./settingsTestDoubles";
import { StationsCard, type StationsBackend } from "./StationsCard";
import type { RolesPreview, StationListing, StationRecord } from "./stationsApi";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

const SPARE: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: { ego: null, wrist_left: null, wrist_right: null }, problems: [] };
const TWO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, SPARE] };
const PENDING = "Checking what saving will do to the calibration files…";
const LEFT_TO_RIGHT = "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') moves to right_wrist_camera_intrinsics.json.";
const RIGHT_TO_LEFT = "right_wrist_camera_intrinsics.json (camera 'cam_c', port label 'J3') moves to left_wrist_camera_intrinsics.json.";

/** The card over a registry that holds made-up calibration files, re-rendered with each listing it answers with. */
function renderCard(initial: StationListing = ASSIGNMENT_LISTING_FIXTURE, files: FakeCalibrationFiles | null = STAMPED_FILES_FIXTURE, overrides: Partial<StationsBackend> = {}) {
  const registry = fakeStationRegistry(initial, { files: files ?? undefined });
  const backend = {
    addStation: vi.fn(registry.addStation),
    updateStation: vi.fn(registry.updateStation),
    deleteStation: vi.fn(registry.deleteStation),
    selectStation: vi.fn(registry.selectStation),
    previewRoles: vi.fn(registry.previewRoles),
    confirmLens: vi.fn(registry.confirmLens),
    ...overrides,
  };
  const outside: { deliver: (listing: StationListing) => void } = { deliver: () => undefined };
  function Harness() {
    const [listing, setListing] = useState(registry.listing);
    outside.deliver = setListing;
    return <StationsCard listing={listing} controlToken="tok" backend={backend} inherited={{}} cameraSources={CAMERAS_FIXTURE.map((camera) => camera.name)} headset={null} renderPicture={fakePicture} onListing={setListing} />;
  }
  render(<Harness />);
  return { backend, registry, outside };
}

const rows = () => Array.from(screen.getByRole("list", { name: "Stations" }).children) as HTMLElement[];
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const editor = (name = "Bench A") => screen.getByRole("group", { name: `Edit ${name}` });
const roleOf = (camera: string) => screen.getByLabelText(`Role of ${camera}`) as HTMLSelectElement;
/** The live region above Save that says what saving will do. */
const forecast = () => within(editor()).getByRole("status", { name: "What saving will do" });
const forecastLines = () => within(forecast()).queryAllByRole("listitem").map((line) => line.textContent);
/** Open a station's editor from its row. */
function edit(row = 0) {
  fireEvent.click(within(rows()[row]).getByRole("button", { name: "Edit" }));
}
/** Long enough for a dry run to have been asked, had one been due. */
const quiet = () => act(async () => void (await new Promise((resolve) => setTimeout(resolve, 400))));

describe("what saving a station's changed roles will do", () => {
  it("is said above Save as the backend wrote it, each sentence with a full stop, before anything is saved", async () => {
    const { backend } = renderCard();
    edit();
    expect(forecast().textContent).toBe("");
    fireEvent.click(button("Swap wrists"));
    expect(within(forecast()).getByText(PENDING)).toBeTruthy();
    expect(await within(forecast()).findByText("Saving will:")).toBeTruthy();
    expect(forecastLines()).toEqual([LEFT_TO_RIGHT, RIGHT_TO_LEFT]);
    expect(within(forecast()).queryByText(PENDING)).toBeNull();
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
    expect(backend.previewRoles).toHaveBeenCalledWith("tok", "st_1", { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" });
    expect(backend.updateStation).not.toHaveBeenCalled();
    expect(button("Save").disabled).toBe(false);
    // Read before the button is reached: the region comes first in the editor.
    expect(forecast().compareDocumentPosition(button("Save")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("says what stays behind when the head role goes to another camera", async () => {
    renderCard();
    edit();
    fireEvent.change(roleOf("cam_b"), { target: { value: "ego" } });
    await within(forecast()).findByText("Saving will:");
    expect(forecastLines()).toEqual([
      "head_camera_intrinsics.json (camera 'cam_a', port label 'J1') is set aside in the calibration history: 'cam_a' fills no role.",
      "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') moves to head_camera_intrinsics.json.",
      "head_camera_extrinsics.json stays: it is where camera 'cam_a' sits on the headset. Run the headset calibration again for 'cam_b' (port label 'J2') before recording.",
    ]);
  });

  it("says that nothing moves when the backend names nothing", async () => {
    renderCard();
    edit();
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    expect(await within(forecast()).findByText("Saving will move no calibration file.")).toBeTruthy();
    expect(forecastLines()).toEqual([]);
    expect(button("Save").disabled).toBe(false);
  });

  it("asks once for the roles as they stand after quick changes, and again when they change later", async () => {
    const { backend } = renderCard();
    edit();
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    fireEvent.change(roleOf("cam_b"), { target: { value: "" } });
    fireEvent.change(roleOf("cam_b"), { target: { value: "wrist_right" } });
    await within(forecast()).findByText("Saving will:");
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
    expect(backend.previewRoles).toHaveBeenCalledWith("tok", "st_1", { ego: "cam_a", wrist_left: null, wrist_right: "cam_b" });
    fireEvent.change(roleOf("cam_c"), { target: { value: "wrist_left" } });
    await waitFor(() => expect(forecastLines()).toEqual([LEFT_TO_RIGHT, RIGHT_TO_LEFT]));
    expect(backend.previewRoles).toHaveBeenCalledTimes(2);
  });

  it("drops an answer that arrives after the roles were changed again", async () => {
    const answers: Array<(answer: RolesPreview) => void> = [];
    const previewRoles = vi.fn(() => new Promise<RolesPreview>((resolve) => answers.push(resolve)));
    renderCard(ASSIGNMENT_LISTING_FIXTURE, STAMPED_FILES_FIXTURE, { previewRoles });
    edit();
    fireEvent.click(button("Swap wrists"));
    await waitFor(() => expect(answers).toHaveLength(1));
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    await waitFor(() => expect(answers).toHaveLength(2));
    await act(async () => answers[1]({ will: ["the newer answer"], refusal: null }));
    await act(async () => answers[0]({ will: ["the older answer"], refusal: "the older refusal" }));
    expect(forecastLines()).toEqual(["the newer answer."]);
    expect(button("Save").disabled).toBe(false);
  });

  it("says nothing while the roles are as saved: a new name or port label is no question for the files", async () => {
    const { backend } = renderCard();
    edit();
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Bench Z" } });
    fireEvent.change(screen.getByLabelText("Port label of cam_a"), { target: { value: "port A" } });
    await quiet();
    expect(backend.previewRoles).not.toHaveBeenCalled();
    expect(forecast().textContent).toBe("");
    // Roles put back as they were are no change either: what was said of the swap goes away.
    fireEvent.click(button("Swap wrists"));
    await within(forecast()).findByText("Saving will:");
    fireEvent.click(button("Swap wrists"));
    expect(forecast().textContent).toBe("");
  });

  it("asks nothing for a station that is not in use: its files do not follow until it is", async () => {
    const { backend } = renderCard(TWO_STATIONS);
    edit(1);
    fireEvent.change(roleOf("cam_a"), { target: { value: "wrist_left" } });
    await quiet();
    expect(backend.previewRoles).not.toHaveBeenCalled();
    expect(within(editor("Cart B")).queryByRole("status")).toBeNull();
    expect(button("Save").disabled).toBe(false);
  });

  it("asks for the role dropdowns of a station whose cameras are not bridged too, naming every role", async () => {
    const captureOnly = CAMERAS_FIXTURE.map((camera) => ({ ...camera, bridged: false, device: null, launched_role: null }));
    const { backend } = renderCard({ ...ASSIGNMENT_LISTING_FIXTURE, cameras: captureOnly });
    edit();
    fireEvent.change(within(editor()).getByLabelText("Right wrist"), { target: { value: "" } });
    expect(await within(forecast()).findByText("Saving will move no calibration file.")).toBeTruthy();
    expect(backend.previewRoles).toHaveBeenCalledWith("tok", "st_1", { ego: "cam_a", wrist_left: "cam_b", wrist_right: null });
  });

  it("shows a refusal as a warning, disables Save and says why in words", async () => {
    // No camera fills the left wrist, whose lens file names none: nobody can be recorded for it.
    const leftEmpty: StationRecord = { ...ASSIGNED_STATION_FIXTURE, camera_roles: { ego: "cam_a", wrist_left: null, wrist_right: "cam_c" } };
    const { backend } = renderCard({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [leftEmpty] }, UNSTAMPED_WRIST_FILES_FIXTURE);
    edit();
    // The right wrist's stamped lens would have to land on the left wrist's file, which names no camera.
    fireEvent.change(roleOf("cam_c"), { target: { value: "wrist_left" } });
    const refusal = await within(forecast()).findByText(
      "left_wrist_camera_intrinsics.json names no camera and no camera fills its role, so it cannot make way for the lens of 'cam_c'; first give the left wrist role to the camera that file was made with and save, then make this change.",
    );
    expect(refusal.className).toContain("tone-warning");
    expect(within(forecast()).getByText("Save is disabled: these roles would be refused. Change them, or do what the sentence above says.")).toBeTruthy();
    expect(button("Save").disabled).toBe(true);
    // The name field's Enter is a save as well, and is held with the button.
    fireEvent.keyDown(screen.getByLabelText("Name"), { key: "Enter" });
    await quiet();
    expect(backend.updateStation).not.toHaveBeenCalled();
    expect(editor()).toBeTruthy();
    // Other roles are another question: Save comes back with their answer.
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    expect(await within(forecast()).findByText("Saving will move no calibration file.")).toBeTruthy();
    expect(within(forecast()).queryByText(/Save is disabled/)).toBeNull();
    expect(button("Save").disabled).toBe(false);
  });

  it("says that it could not be read when the dry run fails, and leaves Save usable", async () => {
    const previewRoles = vi.fn(async () => {
      throw new Error("offline");
    });
    const { backend } = renderCard(ASSIGNMENT_LISTING_FIXTURE, STAMPED_FILES_FIXTURE, { previewRoles });
    edit();
    fireEvent.click(button("Swap wrists"));
    const unread = await within(forecast()).findByText("What saving will do to the calibration files could not be read. The save itself is still checked.");
    expect(unread.className).toContain("tone-warning");
    expect(button("Save").disabled).toBe(false);
    fireEvent.click(button("Save"));
    await waitFor(() => expect(backend.updateStation).toHaveBeenCalledTimes(1));
  });

  it("is left out where the backend answers no dry run", () => {
    renderCard(ASSIGNMENT_LISTING_FIXTURE, STAMPED_FILES_FIXTURE, { previewRoles: undefined });
    edit();
    fireEvent.click(button("Swap wrists"));
    expect(within(editor()).queryByRole("status")).toBeNull();
    expect(button("Save").disabled).toBe(false);
  });
});

describe("what a change did to the calibration files", () => {
  const LEFT_MOVED = "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') moved to right_wrist_camera_intrinsics.json.";
  const RIGHT_MOVED = "right_wrist_camera_intrinsics.json (camera 'cam_c', port label 'J3') moved to left_wrist_camera_intrinsics.json.";
  const done = () => within(screen.getByRole("status", { name: "What the last change did" }));
  const doneLines = () => done().queryAllByRole("listitem").map((line) => line.textContent);

  it("is said after the save as the backend sent it, and stays when the listing is read again", async () => {
    const { registry, outside } = renderCard();
    expect(doneLines()).toEqual([]);
    edit();
    fireEvent.click(button("Swap wrists"));
    await within(forecast()).findByText("Saving will:");
    fireEvent.click(button("Save"));
    await waitFor(() => expect(screen.queryByRole("group")).toBeNull());
    expect(done().getByText("Done:")).toBeTruthy();
    expect(doneLines()).toEqual([LEFT_MOVED, RIGHT_MOVED]);
    // The dialog reads the registry again after every change; that read says of no move.
    act(() => outside.deliver(registry.listing));
    expect(registry.listing.assignment?.moved).toEqual([]);
    expect(doneLines()).toEqual([LEFT_MOVED, RIGHT_MOVED]);
  });

  it("is replaced by what the next change did, which may be nothing", async () => {
    renderCard();
    edit();
    fireEvent.click(button("Swap wrists"));
    // Save waits for the dry run's answer.
    await within(forecast()).findByText("Saving will:");
    fireEvent.click(button("Save"));
    await waitFor(() => expect(doneLines()).toHaveLength(2));
    edit();
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Bench Z" } });
    fireEvent.click(button("Save"));
    await waitFor(() => expect(screen.queryByRole("group")).toBeNull());
    expect(doneLines()).toEqual([]);
    expect(done().queryByText("Done:")).toBeNull();
  });

  it("is said for putting another station in use, whose roles the files then follow", async () => {
    const swapped: StationRecord = { ...SPARE, camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" } };
    renderCard({ ...TWO_STATIONS, stations: [ASSIGNED_STATION_FIXTURE, swapped] });
    fireEvent.click(screen.getByRole("radio", { name: "Use Cart B" }));
    // The station now in use stated no port label, so the backend names the cameras by their stream ids alone.
    await waitFor(() =>
      expect(doneLines()).toEqual([
        "left_wrist_camera_intrinsics.json (camera 'cam_b') moved to right_wrist_camera_intrinsics.json.",
        "right_wrist_camera_intrinsics.json (camera 'cam_c') moved to left_wrist_camera_intrinsics.json.",
      ]),
    );
  });

  it("shows what a listing says was finished at the backend's start", () => {
    const finished = "the lens files were moved to follow the camera roles: the move that was interrupted is finished";
    renderCard({ ...ASSIGNMENT_LISTING_FIXTURE, assignment: { restart_needed: false, restart_note: null, lens_notes: [], moved: [finished] } }, null);
    expect(doneLines()).toEqual([`${finished}.`]);
  });
});

describe("the identify flow when the listing stops bridging cameras while it is open", () => {
  it("stays open on the cameras it started with, and on Cancel gives focus to the editor's first field", () => {
    const { registry, outside } = renderCard();
    edit();
    fireEvent.click(button("Identify cameras"));
    fireEvent.click(button("Ego (head)"));
    // The stack was stopped: the next listing bridges nothing, and the editor is back to its role dropdowns.
    act(() => outside.deliver({ ...registry.listing, cameras: CAMERAS_FIXTURE.map((camera) => ({ ...camera, bridged: false })) }));
    expect(screen.getByRole("heading", { name: "Camera 2 of 3" })).toBe(document.activeElement);
    fireEvent.click(button("Cancel"));
    expect(screen.queryByRole("button", { name: "Identify cameras" })).toBeNull();
    expect(within(editor()).getByLabelText("Ego (head)")).toBeTruthy();
    expect(document.activeElement).toBe(screen.getByLabelText("Name"));
  });
});

describe("when the dry run is asked", () => {
  it("waits until the roles have stood still for a moment, so that a run of choices asks once", async () => {
    vi.useFakeTimers();
    const { backend } = renderCard();
    edit();
    /** Let that much time pass, and what it sets off answer. */
    const pass = (ms: number) => act(async () => void (await vi.advanceTimersByTimeAsync(ms)));
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    await pass(PREVIEW_DELAY_MS - 50);
    expect(backend.previewRoles).not.toHaveBeenCalled();
    // A second choice before the moment is over starts the wait again.
    fireEvent.change(roleOf("cam_b"), { target: { value: "wrist_right" } });
    await pass(PREVIEW_DELAY_MS - 50);
    expect(backend.previewRoles).not.toHaveBeenCalled();
    expect(within(forecast()).getByText(PENDING)).toBeTruthy();
    await pass(50);
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
    expect(backend.previewRoles).toHaveBeenCalledWith("tok", "st_1", { ego: "cam_a", wrist_left: null, wrist_right: "cam_b" });
    expect(within(forecast()).getByText("Saving will:")).toBeTruthy();
    // Nothing more is asked while the roles stay as they are.
    await pass(5 * PREVIEW_DELAY_MS);
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
  });

  it("asks nothing once the editor is closed before the moment is over", async () => {
    vi.useFakeTimers();
    const { backend } = renderCard();
    edit();
    fireEvent.click(button("Swap wrists"));
    fireEvent.click(button("Cancel"));
    await act(async () => void (await vi.advanceTimersByTimeAsync(5 * PREVIEW_DELAY_MS)));
    expect(backend.previewRoles).not.toHaveBeenCalled();
  });
});

describe("what the dry run's answer rests on changing while the editor is open", () => {
  // The right wrist's file is a second lens of the left wrist's camera. With the right wrist's camera taken away it
  // would follow that camera onto the left wrist's file, which names none and cannot make way until it is confirmed.
  const REFUSAL = /^left_wrist_camera_intrinsics.json names no camera, so it cannot make way for the lens of 'cam_b';/;

  it("asks again after a lens file was confirmed: the refusal that rested on it goes, and Save comes back", async () => {
    const { backend } = renderCard(ASSIGNMENT_LISTING_FIXTURE, UNSTAMPED_IN_THE_WAY_FILES_FIXTURE);
    edit();
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    await within(forecast()).findByText(REFUSAL);
    expect(button("Save").disabled).toBe(true);
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
    // The operator does what the refusal says, without touching the roles.
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    await within(forecast()).findByText("Saving will:");
    expect(backend.previewRoles).toHaveBeenCalledTimes(2);
    expect(backend.previewRoles).toHaveBeenLastCalledWith("tok", "st_1", { ego: "cam_a", wrist_left: "cam_b", wrist_right: null });
    expect(within(forecast()).queryByText(REFUSAL)).toBeNull();
    expect(within(forecast()).queryByText(/Save is disabled/)).toBeNull();
    expect(forecastLines()).toEqual(["right_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') is set aside in the calibration history: 'cam_b' has its lens under left_wrist_camera_intrinsics.json."]);
    expect(button("Save").disabled).toBe(false);
  });

  it("does not go on showing the old answer while the new one is on its way", async () => {
    const { backend } = renderCard(ASSIGNMENT_LISTING_FIXTURE, UNSTAMPED_IN_THE_WAY_FILES_FIXTURE);
    edit();
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    await within(forecast()).findByText(REFUSAL);
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(backend.confirmLens).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(within(forecast()).queryByText(REFUSAL)).toBeNull());
    expect(within(forecast()).getByText(PENDING)).toBeTruthy();
    // The refusal no longer holds Save; the answer that is on its way does, until it is there.
    expect(within(forecast()).queryByText(/Save is disabled/)).toBeNull();
    expect(button("Save").disabled).toBe(true);
    await within(forecast()).findByText("Saving will:");
    expect(button("Save").disabled).toBe(false);
  });

  it("asks again when a listing arrives that says something else of the files, and not for one that says the same", async () => {
    const { backend, registry, outside } = renderCard();
    edit();
    fireEvent.click(button("Swap wrists"));
    await within(forecast()).findByText("Saving will:");
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
    // The dialog's own read after a change: the same roles, labels and notes, in a new object.
    act(() => outside.deliver(JSON.parse(JSON.stringify(registry.listing)) as StationListing));
    await quiet();
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
    expect(forecastLines()).toEqual([LEFT_TO_RIGHT, RIGHT_TO_LEFT]);
    // A lens was calibrated meanwhile: the listing's notes say something else.
    const noted = registry.listing;
    act(() => outside.deliver({ ...noted, assignment: { ...noted.assignment!, lens_notes: ["head_camera_intrinsics.json was replaced"] } }));
    await waitFor(() => expect(backend.previewRoles).toHaveBeenCalledTimes(2));
    // Another browser gave a station a label: the cameras are named otherwise in the backend's sentences.
    act(() => outside.deliver({ ...noted, stations: noted.stations.map((station) => ({ ...station, camera_labels: { cam_a: "P1" } })) }));
    await waitFor(() => expect(backend.previewRoles).toHaveBeenCalledTimes(3));
  });

  it("does not ask again for a listing that differs only in what the last change moved", async () => {
    const { backend, registry, outside } = renderCard();
    edit();
    fireEvent.click(button("Swap wrists"));
    await within(forecast()).findByText("Saving will:");
    // The reply to a change says what it moved, and the read that follows says nothing: neither is news of the files.
    act(() => outside.deliver({ ...registry.listing, assignment: { ...registry.listing.assignment!, moved: ["something was moved"] } }));
    await quiet();
    act(() => outside.deliver({ ...registry.listing, assignment: { ...registry.listing.assignment!, moved: [] } }));
    await quiet();
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
  });

  it("asks again after any change the card made, whether or not the listing it answered with reads differently", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    // A backend whose listing reads the same after the confirmation as before it.
    const confirmLens = vi.fn(async () => registry.listing);
    const { backend } = renderCard(ASSIGNMENT_LISTING_FIXTURE, UNSTAMPED_WRIST_FILES_FIXTURE, { confirmLens });
    edit();
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    await within(forecast()).findByText("Saving will move no calibration file.");
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(backend.previewRoles).toHaveBeenCalledTimes(2));
  });
});
