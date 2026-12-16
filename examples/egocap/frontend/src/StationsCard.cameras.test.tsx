// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** A station's editor over a backend that lists the run's cameras: the camera list, the identify flow and what a change means for the run. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { SettingsHttpError } from "./settingsApi";
import { ASSIGNED_STATION_FIXTURE, ASSIGNMENT_LISTING_FIXTURE, CAMERAS_FIXTURE, fakePicture, fakeStationRegistry } from "./settingsTestDoubles";
import { StationsCard, type StationsBackend } from "./StationsCard";
import type { StationListing, StationRecord } from "./stationsApi";

afterEach(cleanup);

const SPARE: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: { ego: null, wrist_left: null, wrist_right: null }, problems: [] };
const TWO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, SPARE] };
const RESTART_NOTE = "The camera roles were changed after the capture stack started; start it again to record with them";
const LENS_NOTE = "The lens file of the left wrist was solved for cam_b, and cam_c now fills that role.";

/** The card over an in-memory registry, with stand-in pictures, re-rendered with each listing the backend answers with. */
function renderCard(initial: StationListing = ASSIGNMENT_LISTING_FIXTURE, overrides: Partial<StationsBackend> = {}) {
  const registry = fakeStationRegistry(initial);
  const backend: StationsBackend = {
    addStation: vi.fn(registry.addStation),
    updateStation: vi.fn(registry.updateStation),
    deleteStation: vi.fn(registry.deleteStation),
    selectStation: vi.fn(registry.selectStation),
    ...overrides,
  };
  function Harness() {
    const [listing, setListing] = useState(initial);
    return (
      <StationsCard
        listing={listing}
        controlToken="tok"
        backend={backend}
        inherited={{}}
        cameraSources={(initial.cameras ?? []).map((camera) => camera.name)}
        headset={null}
        renderPicture={fakePicture}
        onListing={setListing}
      />
    );
  }
  render(<Harness />);
  return { backend, registry };
}

/** The stations' own rows: an open editor's camera rows are list items inside one of them. */
const rows = () => Array.from(screen.getByRole("list", { name: "Stations" }).children) as HTMLElement[];
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const editor = (name = "Bench A") => screen.getByRole("group", { name: `Edit ${name}` });
const roleOf = (camera: string) => screen.getByLabelText(`Role of ${camera}`) as HTMLSelectElement;
const labelOf = (camera: string) => screen.getByLabelText(`Port label of ${camera}`) as HTMLInputElement;
const panel = () => screen.getByRole("group", { name: "Identify cameras" });
const press = (name: string) => fireEvent.click(within(panel()).getByRole("button", { name }));
/** Open a station's editor from its row. */
function edit(row = 0) {
  fireEvent.click(within(rows()[row]).getByRole("button", { name: "Edit" }));
}
/** Save the open editor and wait for it to close. */
async function saveAndClose() {
  fireEvent.click(button("Save"));
  await waitFor(() => expect(screen.queryByRole("group")).toBeNull());
}

describe("a station's editor when the run bridges cameras", () => {
  it("lists the cameras in place of the role dropdowns, and keeps the camera type", () => {
    renderCard();
    edit();
    expect(within(editor()).getByRole("list", { name: "Cameras" })).toBeTruthy();
    expect(within(editor()).getByLabelText("Camera type")).toBeTruthy();
    expect(within(editor()).queryByLabelText("Ego (head)")).toBeNull();
    expect(within(editor()).queryByLabelText("Left wrist")).toBeNull();
    expect(within(editor()).queryByText(/The session offers no cameras yet/)).toBeNull();
    expect([roleOf("cam_a").value, roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["ego", "wrist_left", "wrist_right"]);
    expect([labelOf("cam_a").value, labelOf("cam_b").value, labelOf("cam_c").value]).toEqual(["J1", "J2", "J3"]);
    expect(within(editor()).getByRole("img", { name: "Picture of cam_a" })).toBeTruthy();
    expect(button("Save").disabled).toBe(true); // nothing changed yet
  });

  it("keeps the role dropdowns while no listed camera is bridged", () => {
    const captureOnly = CAMERAS_FIXTURE.map((camera) => ({ ...camera, bridged: false, device: null, launched_role: null }));
    renderCard({ ...ASSIGNMENT_LISTING_FIXTURE, cameras: captureOnly });
    edit();
    expect((within(editor()).getByLabelText("Ego (head)") as HTMLSelectElement).value).toBe("cam_a");
    expect(within(editor()).queryByRole("list", { name: "Cameras" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Identify cameras" })).toBeNull();
    expect(screen.queryByLabelText(/Port label/)).toBeNull();
  });

  it("lists a camera a saved role names beside the listed ones, so it can be cleared", async () => {
    const stale = { ...ASSIGNED_STATION_FIXTURE, camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_gone" } };
    const { backend } = renderCard({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [stale] });
    edit();
    expect(within(roleOf("cam_gone").closest("li") as HTMLElement).getByText("Not in this session")).toBeTruthy();
    fireEvent.change(roleOf("cam_gone"), { target: { value: "" } });
    await saveAndClose();
    expect(backend.updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: null } });
  });

  it("saves a moved role as one request naming every role", async () => {
    const { backend } = renderCard();
    edit();
    fireEvent.change(roleOf("cam_c"), { target: { value: "wrist_left" } });
    expect(roleOf("cam_b").value).toBe("");
    await saveAndClose();
    expect(backend.updateStation).toHaveBeenCalledTimes(1);
    expect(backend.updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: null } });
  });

  it("sends a port label only when it changed, and removes one that was emptied", async () => {
    const { backend } = renderCard();
    edit();
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Bench Z" } });
    // Spaces around a label are not a change of it.
    fireEvent.change(labelOf("cam_c"), { target: { value: " J3 " } });
    await saveAndClose();
    expect(backend.updateStation).toHaveBeenLastCalledWith("tok", "st_1", { name: "Bench Z" });
    edit();
    fireEvent.change(labelOf("cam_a"), { target: { value: " port A " } });
    fireEvent.change(labelOf("cam_b"), { target: { value: "" } });
    await saveAndClose();
    expect(backend.updateStation).toHaveBeenLastCalledWith("tok", "st_1", { camera_labels: { cam_a: "port A", cam_b: null } });
    expect(rows()[0].textContent).toContain("Ego (head): port A · cam_a; Left wrist: cam_b; Right wrist: J3 · cam_c");
  });

  it("saves roles and labels together in one request", async () => {
    const { backend } = renderCard();
    edit();
    fireEvent.change(roleOf("cam_a"), { target: { value: "" } });
    fireEvent.change(labelOf("cam_a"), { target: { value: "port A" } });
    await saveAndClose();
    expect(backend.updateStation).toHaveBeenCalledTimes(1);
    expect(backend.updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_roles: { ego: null, wrist_left: "cam_b", wrist_right: "cam_c" }, camera_labels: { cam_a: "port A" } });
  });

  it("swaps the wrists in the list", async () => {
    const { backend } = renderCard();
    edit();
    fireEvent.click(button("Swap wrists"));
    expect([roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["wrist_right", "wrist_left"]);
    await saveAndClose();
    expect(backend.updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" } });
  });

  it("discards the list's draft on Cancel", () => {
    const { backend } = renderCard();
    edit();
    fireEvent.change(roleOf("cam_a"), { target: { value: "" } });
    fireEvent.change(labelOf("cam_a"), { target: { value: "port A" } });
    fireEvent.click(button("Cancel"));
    expect(backend.updateStation).not.toHaveBeenCalled();
    edit();
    expect(roleOf("cam_a").value).toBe("ego");
    expect(labelOf("cam_a").value).toBe("J1");
  });

  it("shows the backend's refusal beside what was chosen, and keeps the editor open", async () => {
    const updateStation = vi.fn(async () => {
      throw new SettingsHttpError("camera 'cam_a' cannot fill both ego and wrist_left");
    });
    renderCard(ASSIGNMENT_LISTING_FIXTURE, { updateStation });
    edit();
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    fireEvent.click(button("Save"));
    expect(await within(editor()).findByText("Not saved: camera 'cam_a' cannot fill both ego and wrist_left")).toBeTruthy();
    expect(roleOf("cam_c").value).toBe("");
  });

  it("shows each station's port labels before the stream ids in its row, and the stream ids alone for a station without labels", () => {
    renderCard({ ...TWO_STATIONS, stations: [ASSIGNED_STATION_FIXTURE, { ...SPARE, camera_roles: { ego: "cam_a", wrist_left: null, wrist_right: null } }] });
    expect(within(rows()[0]).getByText("Ego (head): J1 · cam_a; Left wrist: J2 · cam_b; Right wrist: J3 · cam_c")).toBeTruthy();
    expect(within(rows()[1]).getByText("Ego (head): cam_a · Left wrist: — · Right wrist: —")).toBeTruthy();
  });
});

describe("the identify flow in a station's editor", () => {
  it("opens in place of the editor's fields, with keyboard focus on its first heading", () => {
    renderCard();
    edit();
    expect(button("Identify cameras").disabled).toBe(false);
    fireEvent.click(button("Identify cameras"));
    expect(editor().contains(panel())).toBe(true);
    expect(document.activeElement).toBe(within(panel()).getByRole("heading", { name: "Camera 1 of 3" }));
    expect(within(panel()).getByRole("img", { name: "Large picture of cam_a" })).toBeTruthy();
    // Only the flow is in the editor until it is left: nothing can be saved half-way.
    expect(screen.queryByLabelText("Name")).toBeNull();
    expect(screen.queryByRole("button", { name: "Save" })).toBeNull();
    expect(screen.queryByRole("list", { name: "Cameras" })).toBeNull();
  });

  it("writes the roles into the editor's draft, returns focus to its button, and Save then sends them", async () => {
    const { backend } = renderCard();
    edit();
    fireEvent.click(button("Identify cameras"));
    press("Right wrist");
    press("Ego (head)");
    press("Not one of these");
    press("Use these roles");
    expect(screen.queryByRole("group", { name: "Identify cameras" })).toBeNull();
    expect(document.activeElement).toBe(button("Identify cameras"));
    expect([roleOf("cam_a").value, roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["wrist_right", "ego", ""]);
    expect(backend.updateStation).not.toHaveBeenCalled();
    await saveAndClose();
    expect(backend.updateStation).toHaveBeenCalledTimes(1);
    expect(backend.updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_roles: { ego: "cam_b", wrist_left: null, wrist_right: "cam_a" } });
  });

  it("keeps what was typed in the editor before the flow was opened", () => {
    renderCard();
    edit();
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Bench Z" } });
    fireEvent.change(labelOf("cam_a"), { target: { value: "port A" } });
    fireEvent.click(button("Identify cameras"));
    // The label typed a moment ago names the camera in the flow too.
    expect(panel().querySelector(".camera-identify-camera")?.textContent).toBe("port A · cam_a · Argus device 0");
    press("Cancel");
    expect((screen.getByLabelText("Name") as HTMLInputElement).value).toBe("Bench Z");
    expect(labelOf("cam_a").value).toBe("port A");
  });

  it("changes nothing on Cancel and returns focus to its button", () => {
    renderCard();
    edit();
    fireEvent.click(button("Identify cameras"));
    press("Left wrist");
    press("Cancel");
    expect(screen.queryByRole("group", { name: "Identify cameras" })).toBeNull();
    expect(document.activeElement).toBe(button("Identify cameras"));
    expect([roleOf("cam_a").value, roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["ego", "wrist_left", "wrist_right"]);
    expect(button("Save").disabled).toBe(true);
  });

  it("closes only itself on Escape: the editor stays, and the dialog does not see the key", () => {
    renderCard();
    const dialogSawKey = vi.fn();
    window.addEventListener("keydown", dialogSawKey);
    edit();
    fireEvent.click(button("Identify cameras"));
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(screen.queryByRole("group", { name: "Identify cameras" })).toBeNull();
    expect(editor()).toBeTruthy();
    expect(document.activeElement).toBe(button("Identify cameras"));
    // With the flow gone, the next Escape is the editor's.
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(screen.queryByRole("group")).toBeNull();
    window.removeEventListener("keydown", dialogSawKey);
    expect(dialogSawKey).not.toHaveBeenCalled();
  });

  it("steps through the bridged cameras only", () => {
    const usb = { name: "cam_usb", bridged: false, offered: true, device: null, launched_role: null };
    renderCard({ ...ASSIGNMENT_LISTING_FIXTURE, cameras: [...CAMERAS_FIXTURE.slice(0, 2), usb] });
    edit();
    expect(within(roleOf("cam_usb").closest("li") as HTMLElement).getByText("No live picture here")).toBeTruthy();
    fireEvent.click(button("Identify cameras"));
    expect(within(panel()).getByRole("heading", { name: "Camera 1 of 2" })).toBeTruthy();
  });
});

describe("what a change of the roles means for the run that is up", () => {
  const changed: StationListing = { ...TWO_STATIONS, assignment: { restart_needed: true, restart_note: RESTART_NOTE, lens_notes: [LENS_NOTE] } };

  it("says the backend's sentences as warnings on the row of the station in use, each ending in a full stop", () => {
    renderCard(changed);
    const restart = within(rows()[0]).getByText(`${RESTART_NOTE}.`);
    const lens = within(rows()[0]).getByText(LENS_NOTE);
    expect(restart.className).toContain("settings-note tone-warning");
    expect(lens.className).toContain("settings-note tone-warning");
    expect(within(rows()[1]).queryByText(LENS_NOTE)).toBeNull();
  });

  it("starts the restart note with a capital, as the backend writes its reasons to be read mid-sentence too, and leaves a lens note that starts with a file name as written", () => {
    const reason = "the camera roles were changed after the capture stack started; start the capture stack again before recording";
    const file = "left_wrist_camera_intrinsics.json was solved for camera 'cam_b', and 'cam_c' fills the role now; calibrate this camera to replace it";
    renderCard({ ...TWO_STATIONS, assignment: { restart_needed: true, restart_note: reason, lens_notes: [file] } });
    expect(within(rows()[0]).getByText("The camera roles were changed after the capture stack started; start the capture stack again before recording.")).toBeTruthy();
    expect(within(rows()[0]).getByText(`${file}.`)).toBeTruthy();
  });

  it("says them under the editor of the station in use, once, and under no other station's", () => {
    renderCard(changed);
    edit(0);
    expect(within(editor()).getByText(`${RESTART_NOTE}.`).className).toContain("tone-warning");
    expect(within(editor()).getByText(LENS_NOTE).className).toContain("tone-warning");
    expect(screen.getAllByText(LENS_NOTE)).toHaveLength(1);
    edit(1);
    expect(within(editor("Cart B")).queryByText(LENS_NOTE)).toBeNull();
    expect(within(rows()[0]).getByText(LENS_NOTE)).toBeTruthy();
  });

  it("says nothing of a restart that is not needed, and still says the lens notes", () => {
    renderCard({ ...changed, assignment: { restart_needed: false, restart_note: RESTART_NOTE, lens_notes: [LENS_NOTE] } });
    expect(screen.queryByText(`${RESTART_NOTE}.`)).toBeNull();
    expect(screen.getByText(LENS_NOTE)).toBeTruthy();
  });

  it("says them under the list while no station is in use", () => {
    renderCard({ ...changed, selected: null });
    expect(rows().some((row) => row.textContent?.includes(LENS_NOTE))).toBe(false);
    expect(screen.getByText(LENS_NOTE).className).toContain("tone-warning");
  });

  it("shows the sentence the backend answers a save with", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE);
    const updateStation = vi.fn(async (...args: Parameters<StationsBackend["updateStation"]>) => ({
      ...(await registry.updateStation(...args)),
      assignment: { restart_needed: true, restart_note: RESTART_NOTE, lens_notes: [] },
    }));
    renderCard(ASSIGNMENT_LISTING_FIXTURE, { updateStation });
    expect(screen.queryByText(`${RESTART_NOTE}.`)).toBeNull();
    edit();
    fireEvent.click(button("Swap wrists"));
    await saveAndClose();
    expect(within(rows()[0]).getByText(`${RESTART_NOTE}.`)).toBeTruthy();
  });
});
