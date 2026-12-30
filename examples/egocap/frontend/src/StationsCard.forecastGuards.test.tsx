// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** No change of the roles in effect goes out past its forecast: a Delete question left open, a dry run asked
 * again, a dry run that could not be read over a file that names no camera, and the first station put in use. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { CameraSetupCard } from "./CameraSetupCard";
import { SettingsHttpError, type OperatorSettingsChange } from "./settingsApi";
import {
  ASSIGNED_STATION_FIXTURE,
  ASSIGNMENT_LISTING_FIXTURE,
  CAMERAS_FIXTURE,
  STAMPED_FILES_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  fakePicture,
  fakeStationRegistry,
  choiceNeeded,
  type FakeCalibrationFiles,
  type FakeRegistryOptions,
} from "./settingsTestDoubles";
import { StationsCard, type StationsBackend } from "./StationsCard";
import type { RolesPreview, StationChange, StationListing, StationRecord } from "./stationsApi";

afterEach(cleanup);

const LEFT = "left_wrist_camera_intrinsics.json";
const CROSSED: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" }, problems: [] };
const SAME: StationRecord = { id: "st_3", name: "Desk C", camera_type: null, camera_roles: { ...ASSIGNED_STATION_FIXTURE.camera_roles }, problems: [] };
const THREE: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, CROSSED, SAME] };
const CHECKING = "Checking what putting Cart B in use will do to the calibration files…";
const UNREAD = "What putting Cart B in use will do to the calibration files could not be read.";
const HELD = (name: string) => `${name} is held until it can be read: a calibration file here names no camera, and this change may ask about it.`;

/** The card over a registry with made-up calibration files, re-rendered with each listing it answers with. */
function renderCard(initial: StationListing, files: FakeCalibrationFiles, overrides: Partial<StationsBackend> = {}, setup?: FakeRegistryOptions["setup"], inherited: StationChange = {}) {
  const registry = fakeStationRegistry(initial, { files, setup });
  const backend = {
    addStation: vi.fn(registry.addStation),
    updateStation: vi.fn(registry.updateStation),
    deleteStation: vi.fn(registry.deleteStation),
    selectStation: vi.fn(registry.selectStation),
    previewRoles: vi.fn(registry.previewRoles),
    previewSelect: vi.fn(registry.previewSelect),
    confirmLens: vi.fn(registry.confirmLens),
    ...overrides,
  };
  const outside: { deliver: (listing: StationListing) => void } = { deliver: () => undefined };
  function Harness() {
    const [listing, setListing] = useState(registry.listing);
    outside.deliver = setListing;
    return <StationsCard listing={listing} controlToken="tok" backend={backend} inherited={inherited} cameraSources={CAMERAS_FIXTURE.map((camera) => camera.name)} headset={null} renderPicture={fakePicture} onListing={setListing} />;
  }
  render(<Harness />);
  return { backend, registry, deliver: (listing: StationListing) => act(async () => outside.deliver(listing)) };
}

const rows = () => Array.from(screen.getByRole("list", { name: "Stations" }).children) as HTMLElement[];
const radio = (name: string) => screen.getByRole("radio", { name }) as HTMLInputElement;
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const region = (what: string) => screen.getByRole("status", { name: `What ${what} will do` });
const lines = (what: string) => within(region(what)).queryAllByRole("listitem").map((line) => line.textContent);
const settle = () => act(async () => void (await new Promise((resolve) => setTimeout(resolve, 20))));
/** A dry run of the station in use whose answers the test gives when it chooses. */
function heldSelects() {
  const answers: Array<{ resolve: (preview: RolesPreview) => void; reject: (error: unknown) => void }> = [];
  const previewSelect = vi.fn(() => new Promise<RolesPreview>((resolve, reject) => answers.push({ resolve, reject })));
  return { previewSelect, answers };
}

describe("a Delete question left open while its station is put in use", () => {
  it("asks the dry run at the second press, as the first press would by then, and deletes nothing unasked", async () => {
    const { backend } = renderCard(THREE, UNSTAMPED_WRIST_FILES_FIXTURE);
    // Desk C is not in use: its Delete offers the two buttons alone.
    fireEvent.click(within(rows()[2]).getByRole("button", { name: "Delete" }));
    expect(backend.previewSelect).not.toHaveBeenCalled();
    // With them open, Desk C is put in use; its roles are the same, so that goes straight ahead.
    fireEvent.click(radio("Use Desk C"));
    await waitFor(() => expect(radio("Use Desk C").checked).toBe(true));
    await waitFor(() => expect(button("Delete Desk C").disabled).toBe(false));
    vi.mocked(backend.previewSelect).mockClear();
    fireEvent.click(button("Delete Desk C"));
    // Deleting it now leaves no station in use: that is asked about, and shown, before anything is deleted.
    expect(backend.previewSelect).toHaveBeenCalledWith("tok", null);
    await settle();
    expect(backend.deleteStation).not.toHaveBeenCalled();
    // A file here names no camera and a deletion carries no answer: the dry run refuses, and Delete is held.
    expect(lines("deleting Desk C")).toEqual([]);
    expect(within(region("deleting Desk C")).getByText(`${choiceNeeded([LEFT])}.`)).toBeTruthy();
    expect(within(rows()[2]).getAllByRole("button").map((control) => control.textContent)).toEqual(["Delete Desk C", "Keep"]);
    expect(button("Delete Desk C").disabled).toBe(true);
    expect(backend.deleteStation).not.toHaveBeenCalled();
  });

  it("still deletes a station that is not in use on Delete and Keep alone", async () => {
    const { backend } = renderCard(THREE, UNSTAMPED_WRIST_FILES_FIXTURE);
    fireEvent.click(within(rows()[2]).getByRole("button", { name: "Delete" }));
    fireEvent.click(button("Delete Desk C"));
    await waitFor(() => expect(backend.deleteStation).toHaveBeenCalledWith("tok", "st_3"));
    expect(backend.previewSelect).not.toHaveBeenCalled();
  });
});

describe("an open question whose dry run is asked again", () => {
  it("takes the old answer down and holds Confirm, in words, until the new answer is in; the keyboard returns to Confirm with it", async () => {
    const held = heldSelects();
    const { backend, registry, deliver } = renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: held.previewSelect });
    fireEvent.click(radio("Use Cart B"));
    await act(async () => held.answers[0].resolve({ will: ["the answer as it was"], refusal: null }));
    expect(lines("putting Cart B in use")).toEqual(["the answer as it was."]);
    expect(document.activeElement).toBe(button("Confirm"));
    // What the answer rests on changes under the open question.
    const noted = registry.listing;
    await deliver({ ...noted, assignment: { ...noted.assignment!, lens_notes: ["head_camera_intrinsics.json was replaced"] } });
    expect(held.previewSelect).toHaveBeenCalledTimes(2);
    expect(lines("putting Cart B in use")).toEqual([]);
    expect(within(region("putting Cart B in use")).getByText(CHECKING)).toBeTruthy();
    expect(within(region("putting Cart B in use")).getByText("Confirm waits for this answer.")).toBeTruthy();
    expect(button("Confirm").disabled).toBe(true);
    // The keyboard is not left on a disabled button, and stays inside the question.
    expect(document.activeElement).toBe(button("Cancel"));
    fireEvent.click(button("Confirm"));
    await settle();
    expect(backend.selectStation).not.toHaveBeenCalled();
    await act(async () => held.answers[1].resolve({ will: ["the answer as it now stands"], refusal: null }));
    expect(lines("putting Cart B in use")).toEqual(["the answer as it now stands."]);
    expect(button("Confirm").disabled).toBe(false);
    expect(document.activeElement).toBe(button("Confirm"));
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_2"));
  });

  it("says nothing of a waiting button before the first answer, when there is none", async () => {
    const held = heldSelects();
    renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: held.previewSelect });
    fireEvent.click(radio("Use Cart B"));
    expect(region("putting Cart B in use").textContent).toBe(CHECKING);
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
  });
});

describe("a dry run that could not be read while the listing says a file names no camera", () => {
  const offline = () => Promise.reject(new SettingsHttpError("boom", 500));

  it("holds Confirm, says why without claiming the change is checked, leaves the keyboard on Cancel, and offers to check again", async () => {
    let fail = true;
    const { backend } = renderCard(THREE, UNSTAMPED_WRIST_FILES_FIXTURE);
    const previewSelect = vi.mocked(backend.previewSelect!);
    const real = previewSelect.getMockImplementation()!;
    previewSelect.mockImplementation((...args) => (fail ? offline() : real(...args)));
    fireEvent.click(radio("Use Cart B"));
    const confirm = (await screen.findByRole("button", { name: "Confirm" })) as HTMLButtonElement;
    expect(Array.from(region("putting Cart B in use").querySelectorAll("p")).map((line) => line.textContent)).toEqual([UNREAD, HELD("Confirm")]);
    expect(region("putting Cart B in use").textContent).not.toContain("still checked");
    expect(confirm.disabled).toBe(true);
    expect(document.activeElement).toBe(button("Cancel"));
    fireEvent.click(confirm);
    await settle();
    expect(backend.selectStation).not.toHaveBeenCalled();
    // Asked again once the backend answers: the forecast is shown and Confirm comes back.
    fail = false;
    fireEvent.click(within(region("putting Cart B in use")).getByRole("button", { name: "Check again" }));
    await within(region("putting Cart B in use")).findByText(/names no camera and stays where it is|Putting Cart B in use will:/);
    expect(backend.previewSelect).toHaveBeenCalledTimes(2);
    expect(within(region("putting Cart B in use")).queryByText(UNREAD)).toBeNull();
  });

  it("holds Delete of the station in use the same way", async () => {
    const { backend } = renderCard(THREE, UNSTAMPED_WRIST_FILES_FIXTURE, { previewSelect: vi.fn(offline) });
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Delete" }));
    const press = (await screen.findByRole("button", { name: "Delete Bench A" })) as HTMLButtonElement;
    expect(Array.from(region("deleting Bench A").querySelectorAll("p")).map((line) => line.textContent)).toEqual(["What deleting Bench A will do to the calibration files could not be read.", HELD("Delete")]);
    expect(press.disabled).toBe(true);
    expect(document.activeElement).toBe(button("Keep"));
    fireEvent.click(press);
    await settle();
    expect(backend.deleteStation).not.toHaveBeenCalled();
  });

  it("holds Confirm for a rejected control token too, which is said as that", async () => {
    renderCard(THREE, UNSTAMPED_WRIST_FILES_FIXTURE, { previewSelect: vi.fn(() => Promise.reject(new SettingsHttpError("control token rejected", 403))) });
    fireEvent.click(radio("Use Cart B"));
    const confirm = (await screen.findByRole("button", { name: "Confirm" })) as HTMLButtonElement;
    expect(Array.from(region("putting Cart B in use").querySelectorAll("p")).map((line) => line.textContent)).toEqual([
      "The control token was not accepted, so what putting Cart B in use will do to the calibration files could not be read. Enter the control token in the recording panel again.",
      HELD("Confirm"),
    ]);
    expect(confirm.disabled).toBe(true);
  });

  it("holds the editor's Save, gives the keyboard no dead button, and asks again on Check again", async () => {
    let fail = true;
    const { backend } = renderCard(THREE, UNSTAMPED_WRIST_FILES_FIXTURE);
    const previewRoles = vi.mocked(backend.previewRoles!);
    const real = previewRoles.getMockImplementation()!;
    previewRoles.mockImplementation((...args) => (fail ? offline() : real(...args)));
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Edit" }));
    fireEvent.click(button("Swap wrists"));
    const saving = region("saving");
    await within(saving).findByText("What saving will do to the calibration files could not be read.");
    expect(within(saving).getByText(HELD("Save"))).toBeTruthy();
    expect(saving.textContent).not.toContain("still checked");
    expect(button("Save").disabled).toBe(true);
    fireEvent.click(button("Save"));
    fireEvent.keyDown(screen.getByLabelText("Name"), { key: "Enter" });
    await settle();
    expect(backend.updateStation).not.toHaveBeenCalled();
    fail = false;
    fireEvent.click(within(saving).getByRole("button", { name: "Check again" }));
    await waitFor(() => expect(backend.previewRoles).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(within(saving).queryByText(HELD("Save"))).toBeNull());
  });

  it("holds Save camera setup the same way", async () => {
    const NO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null, label: "Station 01" };
    const registry = fakeStationRegistry(NO_STATIONS, { files: UNSTAMPED_WRIST_FILES_FIXTURE, setup: { camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" } } });
    const save = vi.fn((changes: OperatorSettingsChange) => registry.saveOperator("tok", changes).then((saved) => saved.moved));
    render(<CameraSetupCard operator={registry.operatorSettings()} listing={registry.listing} cameraSources={[]} controlToken="tok" renderPicture={fakePicture} backend={{ previewRoles: vi.fn(offline) }} save={save} />);
    fireEvent.click(button("Swap wrists"));
    await within(region("saving")).findByText(HELD("Save"));
    expect(button("Save camera setup").disabled).toBe(true);
    fireEvent.click(button("Save camera setup"));
    await settle();
    expect(save).not.toHaveBeenCalled();
  });

  it("leaves the change live, and says it is still checked, where every file names its camera", async () => {
    const { backend } = renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: vi.fn(offline) });
    fireEvent.click(radio("Use Cart B"));
    const confirm = (await screen.findByRole("button", { name: "Confirm" })) as HTMLButtonElement;
    expect(region("putting Cart B in use").textContent).toBe(`${UNREAD} The change itself is still checked.`);
    expect(confirm.disabled).toBe(false);
    fireEvent.click(confirm);
    await waitFor(() => expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_2"));
  });
});

describe("the first station, which is put in use when it is added", () => {
  const NO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null, label: "Station 01" };
  const SETUP = { camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" } };

  /** Type a name and press Add station. */
  function addStation(name: string) {
    fireEvent.change(screen.getByLabelText("New station name"), { target: { value: name } });
    fireEvent.click(button("Add station"));
  }

  it("asks the dry run like any other, and goes straight ahead when it names nothing", async () => {
    const { backend } = renderCard(NO_STATIONS, UNSTAMPED_WRIST_FILES_FIXTURE, {}, SETUP, SETUP);
    addStation("Bench A");
    await waitFor(() => expect(radio("Use Bench A").checked).toBe(true));
    expect(backend.previewSelect).toHaveBeenCalledWith("tok", "st_1");
    expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_1");
    expect(vi.mocked(backend.previewSelect!).mock.invocationCallOrder[0]).toBeLessThan(vi.mocked(backend.selectStation).mock.invocationCallOrder[0]);
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
    expect((screen.getByLabelText("New station name") as HTMLInputElement).value).toBe("");
  });

  it("shows the forecast in the new station's row, and changes nothing until Confirm, where its roles differ from the ones in effect", async () => {
    // The Camera setup the station takes over was changed since it was read: the station's wrists are the other way round.
    const stale = { camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" } };
    const { backend } = renderCard(NO_STATIONS, UNSTAMPED_WRIST_FILES_FIXTURE, {}, SETUP, stale);
    addStation("Bench A");
    await screen.findByRole("button", { name: "Confirm" });
    expect(backend.selectStation).not.toHaveBeenCalled();
    expect(radio("Use no station").checked).toBe(true);
    expect(rows()[0].contains(region("putting Bench A in use"))).toBe(true);
    expect(region("putting Bench A in use").textContent).toContain(`${LEFT} names no camera and stays where it is`);
    fireEvent.click(button("Cancel"));
    await settle();
    expect(backend.selectStation).not.toHaveBeenCalled();
  });

  it("is put in use at once, as before, where no dry run can be had", async () => {
    const { backend } = renderCard(NO_STATIONS, STAMPED_FILES_FIXTURE, { previewSelect: undefined }, SETUP, SETUP);
    addStation("Bench A");
    await waitFor(() => expect(radio("Use Bench A").checked).toBe(true));
    expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_1");
  });
});
