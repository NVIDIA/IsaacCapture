// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Changing which station is in use moves calibration files as a save of roles does, so the Stations card asks the
 * backend's dry run first and shows its answer with two buttons: before another station, before none, and before
 * the station in use is deleted. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { SettingsHttpError } from "./settingsApi";
import {
  ASSIGNED_STATION_FIXTURE,
  ASSIGNMENT_LISTING_FIXTURE,
  CAMERAS_FIXTURE,
  STAMPED_FILES_FIXTURE,
  UNSTAMPED_HEAD_FILES_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  fakePicture,
  fakeStationRegistry,
  type FakeCalibrationFiles,
} from "./settingsTestDoubles";
import { StationsCard, type StationsBackend } from "./StationsCard";
import type { RolesPreview, StationListing, StationRecord } from "./stationsApi";

afterEach(cleanup);

/** A second station whose wrists are the other way round, so that putting it in use moves both wrist lenses. */
const CROSSED: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" }, problems: [] };
/** A third station with the roles of the one in use: putting it in use moves nothing. */
const SAME: StationRecord = { id: "st_3", name: "Desk C", camera_type: null, camera_roles: { ...ASSIGNED_STATION_FIXTURE.camera_roles }, problems: [] };
const THREE: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, CROSSED, SAME] };
const LEFT_TO_RIGHT = "left_wrist_camera_intrinsics.json (camera 'cam_b') moves to right_wrist_camera_intrinsics.json.";
const RIGHT_TO_LEFT = "right_wrist_camera_intrinsics.json (camera 'cam_c') moves to left_wrist_camera_intrinsics.json.";
const REFUSAL = "finish or discard the current take before changing the station in use";

/** The card over a registry with made-up calibration files, re-rendered with each listing it answers with. */
function renderCard(initial: StationListing = THREE, files: FakeCalibrationFiles = STAMPED_FILES_FIXTURE, overrides: Partial<StationsBackend> = {}) {
  const registry = fakeStationRegistry(initial, { files });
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
    return <StationsCard listing={listing} controlToken="tok" backend={backend} inherited={{}} cameraSources={CAMERAS_FIXTURE.map((camera) => camera.name)} headset={null} renderPicture={fakePicture} onListing={setListing} />;
  }
  render(<Harness />);
  return { backend, registry, deliver: (listing: StationListing) => act(async () => outside.deliver(listing)) };
}

const rows = () => Array.from(screen.getByRole("list", { name: "Stations" }).children) as HTMLElement[];
const radio = (name: string) => screen.getByRole("radio", { name }) as HTMLInputElement;
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
/** The live region that says what the change asked about will do. */
const forecast = (what: string) => screen.getByRole("status", { name: `What ${what} will do` });
const lines = (what: string) => within(forecast(what)).queryAllByRole("listitem").map((line) => line.textContent);
const done = () => within(screen.getByRole("status", { name: "What the last change did" })).queryAllByRole("listitem").map((line) => line.textContent);
/** Let what was asked answer. */
const settle = () => act(async () => void (await new Promise((resolve) => setTimeout(resolve, 20))));
/** A dry run whose answer the test gives when it chooses. */
function heldPreview() {
  let answer: (preview: RolesPreview) => void = () => undefined;
  let fail: (error: unknown) => void = () => undefined;
  const previewSelect = vi.fn(
    () =>
      new Promise<RolesPreview>((resolve, reject) => {
        answer = resolve;
        fail = reject;
      }),
  );
  return { previewSelect, answer: (preview: RolesPreview) => act(async () => answer(preview)), fail: (error: unknown) => act(async () => fail(error)) };
}

describe("putting another station in use", () => {
  it("asks the dry run first and shows its answer in the station's row with Confirm and Cancel; nothing is changed until Confirm", async () => {
    const { backend } = renderCard();
    fireEvent.click(radio("Use Cart B"));
    expect(backend.previewSelect).toHaveBeenCalledWith("tok", "st_2");
    expect(backend.selectStation).not.toHaveBeenCalled();
    expect(within(forecast("putting Cart B in use")).getByText("Checking what putting Cart B in use will do to the calibration files…")).toBeTruthy();
    expect(await within(forecast("putting Cart B in use")).findByText("Putting Cart B in use will:")).toBeTruthy();
    expect(lines("putting Cart B in use")).toEqual([LEFT_TO_RIGHT, RIGHT_TO_LEFT]);
    // In place: the answer and its two buttons stand in the row of the station asked about, under its own line.
    expect(rows()[1].contains(forecast("putting Cart B in use"))).toBe(true);
    expect(within(rows()[1]).getAllByRole("button").map((control) => control.textContent)).toEqual(["Edit", "Delete", "Confirm", "Cancel"]);
    expect(forecast("putting Cart B in use").compareDocumentPosition(button("Confirm")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(document.activeElement).toBe(button("Confirm"));
    expect(backend.selectStation).not.toHaveBeenCalled();
    expect(radio("Use Bench A").checked).toBe(true);
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(radio("Use Cart B").checked).toBe(true));
    expect(backend.selectStation).toHaveBeenCalledTimes(1);
    expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_2");
    expect(done()).toEqual(["left_wrist_camera_intrinsics.json (camera 'cam_b') moved to right_wrist_camera_intrinsics.json.", "right_wrist_camera_intrinsics.json (camera 'cam_c') moved to left_wrist_camera_intrinsics.json."]);
    // The question is gone, and the keyboard is back on the radio that was pressed.
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(radio("Use Cart B")));
  });

  it("goes straight ahead when the dry run names nothing and refuses nothing", async () => {
    const { backend } = renderCard();
    fireEvent.click(radio("Use Desk C"));
    await waitFor(() => expect(radio("Use Desk C").checked).toBe(true));
    expect(backend.previewSelect).toHaveBeenCalledWith("tok", "st_3");
    expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_3");
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
  });

  it("changes nothing on Cancel, and gives the keyboard back to the radio that was pressed", async () => {
    const { backend } = renderCard();
    fireEvent.click(radio("Use Cart B"));
    fireEvent.click(await screen.findByRole("button", { name: "Confirm" }).then(() => button("Cancel")));
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
    expect(screen.queryByRole("status", { name: "What putting Cart B in use will do" })).toBeNull();
    expect(document.activeElement).toBe(radio("Use Cart B"));
    await settle();
    expect(backend.selectStation).not.toHaveBeenCalled();
    expect(radio("Use Bench A").checked).toBe(true);
  });

  it("changes nothing on Escape, which nothing around the card sees, while the question is open and while it is still being asked", async () => {
    const held = heldPreview();
    const { backend } = renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: held.previewSelect });
    const dialogSawKey = vi.fn();
    window.addEventListener("keydown", dialogSawKey);
    // Still being asked: Escape drops the question, and the late answer does nothing.
    fireEvent.click(radio("Use Cart B"));
    fireEvent.keyDown(document.body, { key: "Escape" });
    await held.answer({ will: [], refusal: null });
    expect(backend.selectStation).not.toHaveBeenCalled();
    expect(screen.queryByRole("status", { name: "What putting Cart B in use will do" })).toBeNull();
    // Open: Escape closes it with focus back on the radio.
    fireEvent.click(radio("Use Cart B"));
    await held.answer({ will: ["something moves"], refusal: null });
    expect(document.activeElement).toBe(button("Confirm"));
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    window.removeEventListener("keydown", dialogSawKey);
    expect(dialogSawKey).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
    expect(document.activeElement).toBe(radio("Use Cart B"));
    expect(backend.selectStation).not.toHaveBeenCalled();
  });

  it("disables Confirm on a refusal, says why in words, and puts the keyboard on Cancel", async () => {
    const held = heldPreview();
    const { backend } = renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: held.previewSelect });
    fireEvent.click(radio("Use Cart B"));
    await held.answer({ will: [], refusal: REFUSAL });
    const refusal = within(forecast("putting Cart B in use")).getByText(`${REFUSAL}.`);
    expect(refusal.className).toContain("tone-warning");
    expect(within(forecast("putting Cart B in use")).getByText("Confirm is disabled: this change would be refused. Do what the sentence above says, or cancel.")).toBeTruthy();
    expect(button("Confirm").disabled).toBe(true);
    expect(document.activeElement).toBe(button("Cancel"));
    fireEvent.click(button("Confirm"));
    await settle();
    expect(backend.selectStation).not.toHaveBeenCalled();
  });

  it("says that the dry run failed and still lets the operator go ahead: the change itself is checked", async () => {
    const held = heldPreview();
    const { backend } = renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: held.previewSelect });
    fireEvent.click(radio("Use Cart B"));
    await held.fail(new Error("offline"));
    const unread = within(forecast("putting Cart B in use")).getByText("What putting Cart B in use will do to the calibration files could not be read. The change itself is still checked.");
    expect(unread.className).toContain("tone-warning");
    expect(button("Confirm").disabled).toBe(false);
    expect(document.activeElement).toBe(button("Confirm"));
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_2"));
  });

  it("words a rejected control token as that, not as an answer that could not be read", async () => {
    const held = heldPreview();
    renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: held.previewSelect });
    fireEvent.click(radio("Use Cart B"));
    await held.fail(new SettingsHttpError("control token rejected", 403));
    expect(within(forecast("putting Cart B in use")).getByText("The control token was not accepted, so what putting Cart B in use will do to the calibration files could not be read. Enter the control token in the recording panel again.")).toBeTruthy();
  });

  it("shows only the answer for the radio pressed last", async () => {
    const answers: Array<(preview: RolesPreview) => void> = [];
    const previewSelect = vi.fn(() => new Promise<RolesPreview>((resolve) => answers.push(resolve)));
    const { backend } = renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect });
    fireEvent.click(radio("Use Cart B"));
    fireEvent.click(radio("Use Desk C"));
    // The older question's answer, which names nothing, must not put Cart B in use.
    await act(async () => answers[0]({ will: [], refusal: null }));
    expect(backend.selectStation).not.toHaveBeenCalled();
    await act(async () => answers[1]({ will: ["the answer for Desk C"], refusal: null }));
    expect(lines("putting Desk C in use")).toEqual(["the answer for Desk C."]);
    expect(screen.queryByRole("status", { name: "What putting Cart B in use will do" })).toBeNull();
  });

  it("keeps Confirm in place, busy and focused, while the change is on its way", async () => {
    let answer: (listing: StationListing) => void = () => undefined;
    const selectStation = vi.fn(() => new Promise<StationListing>((resolve) => (answer = resolve)));
    const { registry } = renderCard(THREE, STAMPED_FILES_FIXTURE, { selectStation });
    fireEvent.click(radio("Use Cart B"));
    fireEvent.click(await screen.findByRole("button", { name: "Confirm" }));
    const busy = button("Changing…");
    expect(busy.getAttribute("aria-busy")).toBe("true");
    expect(busy.disabled).toBe(false);
    expect(document.activeElement).toBe(busy);
    expect(button("Cancel").disabled).toBe(true);
    // A second press sends nothing more.
    fireEvent.click(busy);
    expect(selectStation).toHaveBeenCalledTimes(1);
    await act(async () => answer(await registry.selectStation("tok", "st_2")));
    await waitFor(() => expect(document.activeElement).toBe(radio("Use Cart B")));
  });

  it("acts at the press where the backend answers no such dry run", async () => {
    const { backend } = renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: undefined });
    fireEvent.click(radio("Use Cart B"));
    expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_2");
    await waitFor(() => expect(radio("Use Cart B").checked).toBe(true));
  });
});

describe("putting no station in use", () => {
  it("asks the dry run for no station and shows its answer in the No station row", async () => {
    const setup = { camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" } };
    const registry = fakeStationRegistry(THREE, { files: STAMPED_FILES_FIXTURE, setup });
    const backend = { ...registry, previewSelect: vi.fn(registry.previewSelect), selectStation: vi.fn(registry.selectStation) };
    function Harness() {
      const [listing, setListing] = useState(registry.listing);
      return <StationsCard listing={listing} controlToken="tok" backend={backend} inherited={setup} cameraSources={[]} headset={null} onListing={setListing} />;
    }
    render(<Harness />);
    fireEvent.click(radio("Use no station"));
    expect(backend.previewSelect).toHaveBeenCalledWith("tok", null);
    expect(await within(forecast("using no station")).findByText("Using no station will:")).toBeTruthy();
    expect(lines("using no station")).toEqual([LEFT_TO_RIGHT, RIGHT_TO_LEFT]);
    expect(rows()[3].contains(forecast("using no station"))).toBe(true);
    expect(document.activeElement).toBe(button("Confirm"));
    expect(backend.selectStation).not.toHaveBeenCalled();
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(radio("Use no station").checked).toBe(true));
    expect(backend.selectStation).toHaveBeenCalledWith("tok", null);
  });
});

describe("deleting the station in use", () => {
  it("asks what leaving no station in use will do, and says it above Delete and Keep", async () => {
    const setup = { camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" } };
    const registry = fakeStationRegistry(THREE, { files: STAMPED_FILES_FIXTURE, setup });
    const backend = { ...registry, previewSelect: vi.fn(registry.previewSelect), deleteStation: vi.fn(registry.deleteStation) };
    function Harness() {
      const [listing, setListing] = useState(registry.listing);
      return <StationsCard listing={listing} controlToken="tok" backend={backend} inherited={setup} cameraSources={[]} headset={null} onListing={setListing} />;
    }
    render(<Harness />);
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Delete" }));
    expect(backend.previewSelect).toHaveBeenCalledWith("tok", null);
    expect(await within(forecast("deleting Bench A")).findByText("Deleting Bench A leaves no station in use, which will:")).toBeTruthy();
    expect(lines("deleting Bench A")).toEqual([LEFT_TO_RIGHT, RIGHT_TO_LEFT]);
    expect(within(rows()[0]).getAllByRole("button").map((control) => control.textContent)).toEqual(["Delete Bench A", "Keep"]);
    expect(forecast("deleting Bench A").compareDocumentPosition(button("Delete Bench A")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(document.activeElement).toBe(button("Delete Bench A"));
    expect(backend.deleteStation).not.toHaveBeenCalled();
    fireEvent.click(button("Delete Bench A"));
    await waitFor(() => expect(rows()).toHaveLength(3));
    expect(backend.deleteStation).toHaveBeenCalledWith("tok", "st_1");
    expect(done()).toHaveLength(2);
    // The row is gone: the keyboard goes to what is in use now, not to nothing.
    await waitFor(() => expect(document.activeElement).toBe(radio("Use no station")));
  });

  it("still asks for the two presses when nothing will move, and says so", async () => {
    const { backend } = renderCard();
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Delete" }));
    expect(await within(forecast("deleting Bench A")).findByText("Deleting Bench A leaves no station in use, which will move no calibration file.")).toBeTruthy();
    expect(backend.deleteStation).not.toHaveBeenCalled();
    expect(button("Delete Bench A").disabled).toBe(false);
    expect(document.activeElement).toBe(button("Delete Bench A"));
  });

  it("keeps the station on Keep and on Escape, with the keyboard back on Delete", async () => {
    const { backend } = renderCard();
    const remove = () => within(rows()[0]).getByRole("button", { name: "Delete" });
    fireEvent.click(remove());
    fireEvent.click(await screen.findByRole("button", { name: "Keep" }));
    expect(document.activeElement).toBe(remove());
    fireEvent.click(remove());
    await screen.findByRole("button", { name: "Keep" });
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(screen.queryByRole("button", { name: "Keep" })).toBeNull();
    expect(document.activeElement).toBe(remove());
    expect(backend.deleteStation).not.toHaveBeenCalled();
  });

  it("disables Delete on a refusal and says why in words, with the keyboard on Keep", async () => {
    const held = heldPreview();
    const { backend } = renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: held.previewSelect });
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Delete" }));
    await held.answer({ will: [], refusal: REFUSAL });
    expect(within(forecast("deleting Bench A")).getByText(`${REFUSAL}.`).className).toContain("tone-warning");
    expect(within(forecast("deleting Bench A")).getByText("Delete is disabled: this change would be refused. Do what the sentence above says, or keep the station. A choice for a file that names no camera cannot be made here: put another station, or none, in use first.")).toBeTruthy();
    expect(button("Delete Bench A").disabled).toBe(true);
    expect(document.activeElement).toBe(button("Keep"));
    expect(backend.deleteStation).not.toHaveBeenCalled();
  });

  it("says that the dry run failed and still lets the station be deleted", async () => {
    const held = heldPreview();
    const { backend } = renderCard(THREE, STAMPED_FILES_FIXTURE, { previewSelect: held.previewSelect });
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Delete" }));
    await held.fail(new Error("offline"));
    expect(within(forecast("deleting Bench A")).getByText("What deleting Bench A will do to the calibration files could not be read. The deletion itself is still checked.")).toBeTruthy();
    fireEvent.click(button("Delete Bench A"));
    await waitFor(() => expect(backend.deleteStation).toHaveBeenCalledWith("tok", "st_1"));
  });
});

describe("deleting a station that is not in use", () => {
  it("asks no dry run: no file follows its roles, and the two presses are all there is", async () => {
    const { backend } = renderCard();
    fireEvent.click(within(rows()[1]).getByRole("button", { name: "Delete" }));
    expect(backend.previewSelect).not.toHaveBeenCalled();
    expect(screen.queryByRole("status", { name: "What deleting Cart B will do" })).toBeNull();
    expect(within(rows()[1]).getAllByRole("button").map((control) => control.textContent)).toEqual(["Delete Cart B", "Keep"]);
    fireEvent.click(button("Delete Cart B"));
    await waitFor(() => expect(rows()).toHaveLength(3));
    expect(backend.deleteStation).toHaveBeenCalledWith("tok", "st_2");
    expect(backend.previewSelect).not.toHaveBeenCalled();
  });
});

describe("a question that is open while the listing changes under it", () => {
  it("asks the dry run again and shows the new answer, with its buttons and the keyboard where they were", async () => {
    const { backend, registry, deliver } = renderCard();
    fireEvent.click(radio("Use Cart B"));
    await screen.findByRole("button", { name: "Confirm" });
    expect(backend.previewSelect).toHaveBeenCalledTimes(1);
    // The same listing read again is no news: nothing is asked.
    await deliver(JSON.parse(JSON.stringify(registry.listing)) as StationListing);
    expect(backend.previewSelect).toHaveBeenCalledTimes(1);
    // A lens was calibrated meanwhile: the listing says something else of the files.
    vi.mocked(backend.previewSelect).mockResolvedValueOnce({ will: ["the answer as it now stands"], refusal: null });
    const noted = registry.listing;
    await deliver({ ...noted, assignment: { ...noted.assignment!, lens_notes: ["head_camera_intrinsics.json was replaced"] } });
    await waitFor(() => expect(lines("putting Cart B in use")).toEqual(["the answer as it now stands."]));
    expect(backend.previewSelect).toHaveBeenCalledTimes(2);
    expect(backend.previewSelect).toHaveBeenLastCalledWith("tok", "st_2");
    expect(document.activeElement).toBe(button("Confirm"));
    expect(backend.selectStation).not.toHaveBeenCalled();
  });

  it("does not put the station in use unasked when the answer asked again names nothing", async () => {
    const { backend, registry, deliver } = renderCard();
    fireEvent.click(radio("Use Cart B"));
    await screen.findByRole("button", { name: "Confirm" });
    vi.mocked(backend.previewSelect).mockResolvedValueOnce({ will: [], refusal: null });
    const noted = registry.listing;
    await deliver({ ...noted, assignment: { ...noted.assignment!, lens_notes: ["head_camera_intrinsics.json was replaced"] } });
    expect(await within(forecast("putting Cart B in use")).findByText("Putting Cart B in use will move no calibration file.")).toBeTruthy();
    expect(backend.selectStation).not.toHaveBeenCalled();
    expect(button("Confirm").disabled).toBe(false);
  });

  it("is closed when its station is no longer listed, and the keyboard goes to the radio of no station", async () => {
    const { backend, registry, deliver } = renderCard();
    fireEvent.click(radio("Use Cart B"));
    await screen.findByRole("button", { name: "Confirm" });
    // Another browser deleted Cart B.
    const listing = registry.listing;
    await deliver({ ...listing, stations: listing.stations.filter((station) => station.id !== "st_2") });
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
    expect(screen.queryByRole("status", { name: "What putting Cart B in use will do" })).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(radio("Use no station")));
    expect(backend.selectStation).not.toHaveBeenCalled();
  });
});

describe("a file that names no camera under a role that changes hands", () => {
  it("is said in the answer before another station is put in use, as the backend wrote it: it stays where it would be in the way, and nothing is recorded", async () => {
    renderCard(THREE, UNSTAMPED_WRIST_FILES_FIXTURE);
    fireEvent.click(radio("Use Cart B"));
    // The right wrist's lens would move onto the left wrist's file, which names no camera and stays: refused, in words.
    expect(await within(forecast("putting Cart B in use")).findByText(/^left_wrist_camera_intrinsics.json names no camera and stays where it is, so the lens of 'cam_c' cannot move to its name; /)).toBeTruthy();
    expect(lines("putting Cart B in use")).toEqual([]);
    expect(button("Confirm").disabled).toBe(true);
  });

  it("is said above Save in the editor of the station in use, for the head position file: answered to stay, it stays where it is", async () => {
    renderCard(THREE, { ...UNSTAMPED_HEAD_FILES_FIXTURE });
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Edit" }));
    fireEvent.change(screen.getByLabelText("Role of cam_b"), { target: { value: "ego" } });
    const saving = screen.getByRole("status", { name: "What saving will do" });
    // Unanswered, the change is held; the operator says that the file stays.
    await within(saving).findByText(/^head_camera_extrinsics\.json names no camera, so it cannot be told/);
    expect((screen.getByRole("button", { name: "Save" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("radio", { name: "Leave it where it is" }));
    await within(saving).findByText("Saving will:");
    expect(within(saving).getAllByRole("listitem").map((line) => line.textContent)).toEqual([
      "head_camera_extrinsics.json names no camera: it stays where it is, with no camera recorded in it, and keeps its warning.",
      "head_camera_intrinsics.json (camera 'cam_a', port label 'J1') is set aside in the calibration history: 'cam_a' fills no role.",
      "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') moves to head_camera_intrinsics.json.",
    ]);
    expect((screen.getByRole("button", { name: "Save" }) as HTMLButtonElement).disabled).toBe(false);
  });
});
