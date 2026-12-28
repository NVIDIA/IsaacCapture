// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Stations card and lens files that name no camera: each is confirmed as its camera's in two deliberate steps. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { SettingsHttpError } from "./settingsApi";
import {
  ASSIGNED_STATION_FIXTURE,
  ASSIGNMENT_LISTING_FIXTURE,
  CAMERAS_FIXTURE,
  HALF_DONE_FIXTURE,
  UNSTAMPED_WRISTS_FILES_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  fakePicture,
  fakeStationRegistry,
  unconfirmedNote,
  type FakeCalibrationFiles,
} from "./settingsTestDoubles";
import { StationsCard, type StationsBackend, type StationsCardProps } from "./StationsCard";
import type { StationListing } from "./stationsApi";

afterEach(cleanup);

const LEFT = "left_wrist_camera_intrinsics.json";
const RIGHT = "right_wrist_camera_intrinsics.json";
const ASK_LEFT = `Confirming says that ${LEFT} was made with the camera now in the left wrist role. If unsure, calibrate the lens again instead.`;
const NOTE_LEFT = `${LEFT} names no camera; confirm on Settings, Station that it is the lens of the camera in this role, or calibrate that camera's lens.`;
const NOTE_RIGHT = `${unconfirmedNote(RIGHT)}.`;

/** The card over a registry whose made-up lens files include unstamped ones. */
function renderCard(files: FakeCalibrationFiles = UNSTAMPED_WRIST_FILES_FIXTURE, initial: StationListing = ASSIGNMENT_LISTING_FIXTURE, props: Partial<StationsCardProps> = {}, overrides: Partial<StationsBackend> = {}) {
  const registry = fakeStationRegistry(initial, { files });
  const backend = {
    addStation: vi.fn(registry.addStation),
    updateStation: vi.fn(registry.updateStation),
    deleteStation: vi.fn(registry.deleteStation),
    selectStation: vi.fn(registry.selectStation),
    previewRoles: vi.fn(registry.previewRoles),
    confirmLens: vi.fn(registry.confirmLens),
    ...overrides,
  };
  function Harness() {
    const [listing, setListing] = useState(registry.listing);
    return (
      <StationsCard listing={listing} controlToken="tok" backend={backend} inherited={{}} cameraSources={CAMERAS_FIXTURE.map((camera) => camera.name)} headset={null} renderPicture={fakePicture} onListing={setListing} {...props} />
    );
  }
  render(<Harness />);
  return { backend, registry };
}

const waiting = () => screen.getByRole("region", { name: "Lens files that name no camera" });
const entries = () => within(waiting()).getAllByRole("listitem");
const button = (name: string) => within(waiting()).getByRole("button", { name }) as HTMLButtonElement;
const buttons = () => within(waiting()).getAllByRole("button").map((control) => control.textContent);
const done = () => within(screen.getByRole("status", { name: "What the last change did" })).queryAllByRole("listitem").map((line) => line.textContent);

describe("a lens file that names no camera", () => {
  it("is shown with the backend's note for the file and, under it, a button that names the camera by its port label and stream id", () => {
    renderCard();
    expect(entries()).toHaveLength(1);
    const note = within(entries()[0]).getByText(NOTE_LEFT);
    expect(note.className).toContain("tone-warning");
    expect(note.compareDocumentPosition(button("This is J2 · cam_b's lens")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(buttons()).toEqual(["This is J2 · cam_b's lens"]);
    // What confirming says is for the step that confirms, not before.
    expect(within(waiting()).queryByText(/^Confirming says/)).toBeNull();
  });

  it("says the file's note once: not also among the notes of the station's row or of its editor", () => {
    renderCard({ ...UNSTAMPED_WRIST_FILES_FIXTURE, head: "cam_c" });
    const row = screen.getByRole("list", { name: "Stations" }).children[0] as HTMLElement;
    // Another lens note of the listing stays where the notes are said.
    expect(within(row).getByText(/^head_camera_extrinsics.json was solved for camera 'cam_c'/)).toBeTruthy();
    expect(within(row).queryByText(NOTE_LEFT)).toBeNull();
    expect(screen.getAllByText(NOTE_LEFT)).toHaveLength(1);
    fireEvent.click(within(row).getByRole("button", { name: "Edit" }));
    expect(within(screen.getByRole("group", { name: "Edit Bench A" })).getByText(/^head_camera_extrinsics.json was solved/)).toBeTruthy();
    expect(screen.getAllByText(NOTE_LEFT)).toHaveLength(1);
  });

  it("is named by its file alone where the listing holds no note for it", () => {
    const { registry } = renderCard();
    cleanup();
    const bare: StationListing = { ...registry.listing, assignment: { ...registry.listing.assignment!, lens_notes: [] } };
    render(<StationsCard listing={bare} controlToken="tok" backend={registry} inherited={{}} cameraSources={[]} headset={null} onListing={vi.fn()} />);
    expect(entries()[0].querySelector(".settings-note")?.textContent).toBe(LEFT);
    expect(buttons()).toEqual(["This is J2 · cam_b's lens"]);
  });

  it("names the camera by its stream id alone where the station stated no label", () => {
    renderCard(UNSTAMPED_WRIST_FILES_FIXTURE, { ...ASSIGNMENT_LISTING_FIXTURE, stations: [{ ...ASSIGNED_STATION_FIXTURE, camera_labels: {} }] });
    expect(buttons()).toEqual(["This is cam_b's lens"]);
  });

  it("is confirmed in two steps: the press asks, and Confirm beside the sentence sends the file", async () => {
    const { backend } = renderCard();
    fireEvent.click(button("This is J2 · cam_b's lens"));
    expect(backend.confirmLens).not.toHaveBeenCalled();
    expect(buttons()).toEqual(["Confirm", "Cancel"]);
    expect(document.activeElement).toBe(button("Confirm"));
    // What confirming says appears with the two answers, in the file's own entry, under its note.
    expect(button("Confirm").closest("li")).toBe(within(waiting()).getByText(ASK_LEFT).closest("li"));
    expect(within(entries()[0]).getByText(NOTE_LEFT)).toBeTruthy();
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(screen.queryByRole("region", { name: "Lens files that name no camera" })).toBeNull());
    expect(backend.confirmLens).toHaveBeenCalledTimes(1);
    expect(backend.confirmLens).toHaveBeenCalledWith("tok", [{ file: LEFT, camera: "cam_b" }]);
    expect(done()).toEqual([`${LEFT} is confirmed as the lens of camera 'cam_b' (port label 'J2').`]);
    // The buttons are gone with the file; focus is on what was done, not on nothing.
    await waitFor(() => expect(document.activeElement).not.toBe(document.body));
    expect((document.activeElement as HTMLElement).textContent).toContain("is confirmed as the lens");
  });

  it("is left as it was on Cancel, with focus back on the button that asked", () => {
    const { backend } = renderCard();
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Cancel"));
    expect(buttons()).toEqual(["This is J2 · cam_b's lens"]);
    expect(document.activeElement).toBe(button("This is J2 · cam_b's lens"));
    expect(backend.confirmLens).not.toHaveBeenCalled();
  });

  it("is left as it was on Escape, which nothing around the card sees", () => {
    const { backend } = renderCard();
    const dialogSawKey = vi.fn();
    window.addEventListener("keydown", dialogSawKey);
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    window.removeEventListener("keydown", dialogSawKey);
    expect(dialogSawKey).not.toHaveBeenCalled();
    expect(buttons()).toEqual(["This is J2 · cam_b's lens"]);
    expect(document.activeElement).toBe(button("This is J2 · cam_b's lens"));
    expect(backend.confirmLens).not.toHaveBeenCalled();
  });

  it("shows the backend's refusal as text and keeps the question open, with focus on Confirm", async () => {
    const confirmLens = vi.fn(async () => {
      throw new SettingsHttpError("finish or discard the current take before changing the station in use", 400);
    });
    renderCard(UNSTAMPED_WRIST_FILES_FIXTURE, ASSIGNMENT_LISTING_FIXTURE, {}, { confirmLens });
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    const refusal = await within(waiting()).findByText("Not confirmed: finish or discard the current take before changing the station in use");
    expect(refusal.className).toContain("tone-warning");
    expect(buttons()).toEqual(["Confirm", "Cancel"]);
    expect(document.activeElement).toBe(button("Confirm"));
  });

  it("cannot be confirmed without the control token, nor while a take locks the station", () => {
    renderCard(UNSTAMPED_WRIST_FILES_FIXTURE, ASSIGNMENT_LISTING_FIXTURE, { controlToken: null });
    expect(button("This is J2 · cam_b's lens").disabled).toBe(true);
    expect(screen.getByText(/Enter the control token in the recording panel/)).toBeTruthy();
    cleanup();
    renderCard(UNSTAMPED_WRIST_FILES_FIXTURE, { ...ASSIGNMENT_LISTING_FIXTURE, locked_reason: "a take is being recorded" });
    expect(button("This is J2 · cam_b's lens").disabled).toBe(true);
    expect(screen.getByText("A take is being recorded.")).toBeTruthy();
  });

  it("is only described where the backend takes no confirmation", () => {
    renderCard(UNSTAMPED_WRIST_FILES_FIXTURE, ASSIGNMENT_LISTING_FIXTURE, {}, { confirmLens: undefined });
    expect(within(waiting()).getByText(NOTE_LEFT)).toBeTruthy();
    expect(within(waiting()).queryByRole("button")).toBeNull();
  });
});

describe("several lens files that name no camera", () => {
  it("can be confirmed one by one or all at once, the step for all listing each file with its camera", async () => {
    const { backend } = renderCard(UNSTAMPED_WRISTS_FILES_FIXTURE);
    expect(entries().map((entry) => entry.querySelector(".settings-note")?.textContent)).toEqual([NOTE_LEFT, NOTE_RIGHT]);
    expect(buttons()).toEqual(["This is J2 · cam_b's lens", "This is J3 · cam_c's lens", "Confirm all of these files"]);
    fireEvent.click(button("Confirm all of these files"));
    expect(backend.confirmLens).not.toHaveBeenCalled();
    expect(within(waiting()).getByText(`Confirming says that each of these files was made with the camera now in its role: ${LEFT} (J2 · cam_b) and ${RIGHT} (J3 · cam_c). If unsure, calibrate the lenses again instead.`)).toBeTruthy();
    // One sentence says it for all of them: no file's own sentence is stacked on it.
    expect(within(waiting()).getAllByText(/^Confirming says/)).toHaveLength(1);
    // One question at a time: the files' own buttons wait for this one's answer.
    expect(buttons()).toEqual(["Confirm all", "Cancel"]);
    expect(document.activeElement).toBe(button("Confirm all"));
    fireEvent.click(button("Confirm all"));
    await waitFor(() => expect(screen.queryByRole("region", { name: "Lens files that name no camera" })).toBeNull());
    expect(backend.confirmLens).toHaveBeenCalledWith("tok", [
      { file: LEFT, camera: "cam_b" },
      { file: RIGHT, camera: "cam_c" },
    ]);
    expect(done()).toEqual([`${LEFT} is confirmed as the lens of camera 'cam_b' (port label 'J2').`, `${RIGHT} is confirmed as the lens of camera 'cam_c' (port label 'J3').`]);
  });

  it("keeps the other file waiting after one is confirmed, with focus on what was done", async () => {
    const { backend } = renderCard(UNSTAMPED_WRISTS_FILES_FIXTURE);
    fireEvent.click(button("This is J3 · cam_c's lens"));
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(buttons()).toEqual(["This is J2 · cam_b's lens"]));
    expect(backend.confirmLens).toHaveBeenCalledWith("tok", [{ file: RIGHT, camera: "cam_c" }]);
    await waitFor(() => expect(document.activeElement).not.toBe(document.body));
    expect((document.activeElement as HTMLElement).className).toBe("role-files");
  });

  it("goes back from the step for all to the button that asked, on Cancel", () => {
    renderCard(UNSTAMPED_WRISTS_FILES_FIXTURE);
    fireEvent.click(button("Confirm all of these files"));
    fireEvent.click(button("Cancel"));
    expect(document.activeElement).toBe(button("Confirm all of these files"));
  });
});

describe("where the Stations card says what the roles mean for the files", () => {
  it("says a move that is not finished as a warning", () => {
    const { registry } = renderCard();
    cleanup();
    const halfDone: StationListing = { ...registry.listing, assignment: { ...registry.listing.assignment!, half_done: HALF_DONE_FIXTURE } };
    render(<StationsCard listing={halfDone} controlToken="tok" backend={registry} inherited={{}} cameraSources={[]} headset={null} onListing={vi.fn()} />);
    const warning = screen.getByText("The lens files were being moved to follow a change of the camera roles and the move is not finished; no take is recorded until the backend has finished it.");
    expect(warning.className).toContain("tone-warning");
  });

  it("names a camera of the camera setup by the setup's label while no station is in use", () => {
    const files: FakeCalibrationFiles = UNSTAMPED_WRIST_FILES_FIXTURE;
    const registry = fakeStationRegistry({ ...ASSIGNMENT_LISTING_FIXTURE, selected: null }, { files, setup: { camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" } } });
    render(
      <StationsCard listing={registry.listing} controlToken="tok" backend={registry} inherited={{ camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, camera_labels: { cam_b: "P2" } }} cameraSources={[]} headset={null} onListing={vi.fn()} />,
    );
    expect(buttons()).toEqual(["This is P2 · cam_b's lens"]);
  });

  it("leaves all of it to the card below when told that card says it", () => {
    const note = "the camera roles were changed after the capture stack started; start the capture stack again before recording";
    const registry = fakeStationRegistry({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null }, { files: UNSTAMPED_WRIST_FILES_FIXTURE, setup: { camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" } } });
    const listing = registry.listing;
    expect(listing.assignment?.restart_note).toBe(note);
    const view = render(<StationsCard listing={listing} controlToken="tok" backend={registry} inherited={{}} cameraSources={[]} headset={null} onListing={vi.fn()} />);
    expect(screen.getByText("The camera roles were changed after the capture stack started; start the capture stack again before recording.")).toBeTruthy();
    expect(screen.getByRole("region", { name: "Lens files that name no camera" })).toBeTruthy();
    view.rerender(<StationsCard listing={listing} controlToken="tok" backend={registry} inherited={{}} cameraSources={[]} headset={null} rolesSaidBelow onListing={vi.fn()} />);
    expect(screen.queryByText(/start the capture stack again/)).toBeNull();
    expect(screen.queryByRole("region", { name: "Lens files that name no camera" })).toBeNull();
    expect(screen.queryByRole("status")).toBeNull();
  });
});
