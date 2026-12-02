// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** A file that names no camera is never recorded by the way: where its role changes hands every forecast asks, with
 * "Leave it where it is" chosen, and the change carries the answers the forecast on screen was asked with. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { CameraSetupCard } from "./CameraSetupCard";
import type { OperatorSettingsChange } from "./settingsApi";
import {
  ASSIGNED_STATION_FIXTURE,
  ASSIGNMENT_LISTING_FIXTURE,
  CAMERAS_FIXTURE,
  UNSTAMPED_HEAD_FILES_FIXTURE,
  UNSTAMPED_WRISTS_FILES_FIXTURE,
  fakePicture,
  fakeStationRegistry,
  recordedUnstamped,
  recordsUnstamped,
  stayedUnnamed,
  staysInTheWay,
  staysUnnamed,
  unnamedQuestion,
  type FakeCalibrationFiles,
} from "./settingsTestDoubles";
import { StationsCard, type StationsBackend } from "./StationsCard";
import type { StationListing, StationRecord } from "./stationsApi";

afterEach(cleanup);

const LEFT = "left_wrist_camera_intrinsics.json";
const RIGHT = "right_wrist_camera_intrinsics.json";
const HEAD_POSITION = "head_camera_extrinsics.json";
const SWAPPED = { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" };
const CROSSED: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: SWAPPED, problems: [] };
const TWO: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, CROSSED] };
const STAY = "Leave it where it is";
const FOLLOW_B = "It was made with J2 · cam_b: record that and move it with the camera";
const FOLLOW_C = "It was made with J3 · cam_c: record that and move it with the camera";
/** A camera as the backend names one by itself where the station in use states its port label. */
const B = "'cam_b' (port label 'J2')";
const C = "'cam_c' (port label 'J3')";

/** The card over a registry with made-up calibration files, re-rendered with each listing it answers with. */
function renderCard(initial: StationListing = TWO, files: FakeCalibrationFiles = UNSTAMPED_WRISTS_FILES_FIXTURE) {
  const registry = fakeStationRegistry(initial, { files });
  const backend = {
    addStation: vi.fn(registry.addStation),
    updateStation: vi.fn(registry.updateStation),
    deleteStation: vi.fn(registry.deleteStation),
    selectStation: vi.fn(registry.selectStation),
    previewRoles: vi.fn(registry.previewRoles),
    previewSelect: vi.fn(registry.previewSelect),
    confirmLens: vi.fn(registry.confirmLens),
  } satisfies StationsBackend;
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
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const stationRadio = (name: string) => screen.getByRole("radio", { name }) as HTMLInputElement;
const region = (what: string) => screen.getByRole("status", { name: `What ${what} will do` });
const lines = (what: string) => within(region(what)).queryAllByRole("listitem").map((line) => line.textContent);
const done = () => within(screen.getByRole("status", { name: "What the last change did" })).queryAllByRole("listitem").map((line) => line.textContent);
/** The pair of answers under one of the backend's questions, which names the group. */
const question = (asked: string) => screen.getByRole("group", { name: `${asked}.` });
const answer = (asked: string, name: string) => within(question(asked)).getByRole("radio", { name }) as HTMLInputElement;
const answersOf = (asked: string) => (within(question(asked)).getAllByRole("radio") as HTMLInputElement[]).map((radio) => [radio.parentElement?.textContent, radio.checked]);
const ASK_LEFT = unnamedQuestion(LEFT, B, "wrist_left");
const ASK_RIGHT = unnamedQuestion(RIGHT, C, "wrist_right");

/** Open the editor of the station in use and exchange its wrists. */
async function swapInEditor() {
  fireEvent.click(within(rows()[0]).getByRole("button", { name: "Edit" }));
  fireEvent.click(button("Swap wrists"));
  await within(region("saving")).findByText("Saving will:");
}

describe("a station's editor, over files that name no camera", () => {
  it("asks about each file with the backend's question and two answers, 'Leave it where it is' chosen, and says that the files stay", async () => {
    const { backend } = renderCard();
    await swapInEditor();
    expect(backend.previewRoles).toHaveBeenLastCalledWith("tok", "st_1", SWAPPED);
    expect(lines("saving")).toEqual([`${staysUnnamed(LEFT, "wrist_left")}.`, `${staysUnnamed(RIGHT, "wrist_right")}.`]);
    expect(answersOf(ASK_LEFT)).toEqual([
      [STAY, true],
      [FOLLOW_B, false],
    ]);
    expect(answersOf(ASK_RIGHT)).toEqual([
      [STAY, true],
      [FOLLOW_C, false],
    ]);
    // The questions stand between the forecast and Save, outside the live region.
    expect(region("saving").contains(question(ASK_LEFT))).toBe(false);
    expect(region("saving").compareDocumentPosition(question(ASK_LEFT)) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(question(ASK_RIGHT).compareDocumentPosition(button("Save")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // The two answers of one question are one radio group to the keyboard, and each question is its own.
    const [stay, follow] = within(question(ASK_LEFT)).getAllByRole("radio") as HTMLInputElement[];
    expect(stay.name).toBe(follow.name);
    expect(answer(ASK_RIGHT, STAY).name).not.toBe(stay.name);
  });

  it("saves with no answer by default: nothing is recorded, and the files still wait to be confirmed", async () => {
    const { backend, registry } = renderCard();
    await swapInEditor();
    fireEvent.click(button("Save"));
    await waitFor(() => expect(backend.updateStation).toHaveBeenCalledTimes(1));
    // Exactly the changes: no answer goes with them.
    expect(backend.updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_roles: SWAPPED });
    await waitFor(() => expect(done()).toEqual([`${stayedUnnamed(LEFT, "wrist_left")}.`, `${stayedUnnamed(RIGHT, "wrist_right")}.`]));
    expect(registry.listing.assignment?.unconfirmed?.map((entry) => [entry.file, entry.camera])).toEqual([
      [LEFT, "cam_c"],
      [RIGHT, "cam_b"],
    ]);
  });

  it("asks the dry run again with a changed answer, holding Save in words and keeping the question under the keyboard, and saves with the answers the forecast was asked with", async () => {
    const { backend, registry } = renderCard();
    await swapInEditor();
    const follow = answer(ASK_LEFT, FOLLOW_B);
    follow.focus();
    fireEvent.click(follow);
    // At once: the old sentences are gone, Save waits, and the radio that was pressed is still there and focused.
    expect(lines("saving")).toEqual([]);
    expect(within(region("saving")).getByText("Checking what saving will do to the calibration files…")).toBeTruthy();
    expect(within(region("saving")).getByText("Save waits for this answer.")).toBeTruthy();
    expect(button("Save").disabled).toBe(true);
    expect(document.activeElement).toBe(follow);
    expect(answer(ASK_LEFT, FOLLOW_B).checked).toBe(true);
    await waitFor(() => expect(backend.previewRoles).toHaveBeenLastCalledWith("tok", "st_1", SWAPPED, { [LEFT]: "follow" }));
    // One file follows onto the name of the other, which stays: the backend refuses, and the questions stay to be answered.
    expect(await within(region("saving")).findByText(`${staysInTheWay(RIGHT, "cam_b", "cam_c")}.`)).toBeTruthy();
    expect(button("Save").disabled).toBe(true);
    fireEvent.click(answer(ASK_RIGHT, FOLLOW_C));
    await waitFor(() => expect(backend.previewRoles).toHaveBeenLastCalledWith("tok", "st_1", SWAPPED, { [LEFT]: "follow", [RIGHT]: "follow" }));
    await within(region("saving")).findByText("Saving will:");
    expect(lines("saving").slice(0, 2)).toEqual([`${recordsUnstamped(LEFT, B, "wrist_left")}.`, `${recordsUnstamped(RIGHT, C, "wrist_right")}.`]);
    expect(button("Save").disabled).toBe(false);
    fireEvent.click(button("Save"));
    await waitFor(() => expect(backend.updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_roles: SWAPPED }, { [LEFT]: "follow", [RIGHT]: "follow" }));
    await waitFor(() => expect(done().slice(0, 2)).toEqual([`${recordedUnstamped(LEFT, B, "wrist_left")}.`, `${recordedUnstamped(RIGHT, C, "wrist_right")}.`]));
    // Recorded and moved: nothing waits any more.
    expect(registry.listing.assignment?.unconfirmed).toEqual([]);
  });

  it("takes an answer back: 'Leave it where it is' again asks with no answer and saves with none", async () => {
    const { backend } = renderCard();
    await swapInEditor();
    fireEvent.click(answer(ASK_LEFT, FOLLOW_B));
    await within(region("saving")).findByText(`${staysInTheWay(RIGHT, "cam_b", "cam_c")}.`);
    fireEvent.click(answer(ASK_LEFT, STAY));
    await within(region("saving")).findByText("Saving will:");
    expect(backend.previewRoles).toHaveBeenLastCalledWith("tok", "st_1", SWAPPED);
    fireEvent.click(button("Save"));
    await waitFor(() => expect(backend.updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_roles: SWAPPED }));
  });

  it("drops the answers with the question they were given to: other roles, and the same roles chosen again, start from 'Leave it where it is'", async () => {
    const { backend } = renderCard();
    await swapInEditor();
    fireEvent.click(answer(ASK_LEFT, FOLLOW_B));
    await within(region("saving")).findByText(`${staysInTheWay(RIGHT, "cam_b", "cam_c")}.`);
    // Back to the saved roles: nothing is asked, and no question is left on screen.
    fireEvent.click(button("Swap wrists"));
    expect(screen.queryByRole("group", { name: `${ASK_LEFT}.` })).toBeNull();
    fireEvent.click(button("Swap wrists"));
    await within(region("saving")).findByText("Saving will:");
    expect(backend.previewRoles).toHaveBeenLastCalledWith("tok", "st_1", SWAPPED);
    expect(answer(ASK_LEFT, STAY).checked).toBe(true);
  });

  it("words the answer for the head position file without a move: it never moves", async () => {
    const { backend } = renderCard(TWO, UNSTAMPED_HEAD_FILES_FIXTURE);
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Edit" }));
    fireEvent.change(screen.getByLabelText("Role of cam_b"), { target: { value: "ego" } });
    await within(region("saving")).findByText("Saving will:");
    const asked = unnamedQuestion(HEAD_POSITION, "'cam_a' (port label 'J1')", "ego");
    expect(answersOf(asked)).toEqual([
      [STAY, true],
      ["It was made with J1 · cam_a: record that", false],
    ]);
    expect(lines("saving")).toContain(`${staysUnnamed(HEAD_POSITION, "ego")}.`);
    fireEvent.click(answer(asked, "It was made with J1 · cam_a: record that"));
    await waitFor(() => expect(lines("saving")[0]).toBe(`${recordsUnstamped(HEAD_POSITION, "'cam_a' (port label 'J1')", "ego")}.`));
    expect(backend.previewRoles).toHaveBeenLastCalledWith("tok", "st_1", { ego: "cam_b", wrist_left: null, wrist_right: "cam_c" }, { [HEAD_POSITION]: "follow" });
  });
});

describe("another station put in use, and none, over files that name no camera", () => {
  /** The questions as the backend asks them of a station that states no port label. */
  const ASK_LEFT_BARE = unnamedQuestion(LEFT, "'cam_b'", "wrist_left");
  const ASK_RIGHT_BARE = unnamedQuestion(RIGHT, "'cam_c'", "wrist_right");

  it("asks in the row, with 'Leave it where it is' chosen, and Confirm sends no answer", async () => {
    const { backend } = renderCard();
    fireEvent.click(stationRadio("Use Cart B"));
    await screen.findByRole("button", { name: "Confirm" });
    expect(lines("putting Cart B in use")).toEqual([`${staysUnnamed(LEFT, "wrist_left")}.`, `${staysUnnamed(RIGHT, "wrist_right")}.`]);
    // The camera is named as the page names the cameras of the roles in effect, by the label of the station in use.
    expect(answersOf(ASK_LEFT_BARE)).toEqual([
      [STAY, true],
      [FOLLOW_B, false],
    ]);
    expect(rows()[1].contains(question(ASK_RIGHT_BARE))).toBe(true);
    expect(question(ASK_RIGHT_BARE).compareDocumentPosition(button("Confirm")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(stationRadio("Use Cart B").checked).toBe(true));
    expect(backend.selectStation).toHaveBeenCalledTimes(1);
    expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_2");
    expect(done()).toEqual([`${stayedUnnamed(LEFT, "wrist_left")}.`, `${stayedUnnamed(RIGHT, "wrist_right")}.`]);
  });

  it("asks again with a changed answer, with Confirm held in words meanwhile, and Confirm sends the answers on screen", async () => {
    const { backend } = renderCard();
    fireEvent.click(stationRadio("Use Cart B"));
    await screen.findByRole("button", { name: "Confirm" });
    const follow = answer(ASK_LEFT_BARE, FOLLOW_B);
    follow.focus();
    fireEvent.click(follow);
    expect(lines("putting Cart B in use")).toEqual([]);
    expect(within(region("putting Cart B in use")).getByText("Confirm waits for this answer.")).toBeTruthy();
    expect(button("Confirm").disabled).toBe(true);
    expect(document.activeElement).toBe(follow);
    fireEvent.click(button("Confirm"));
    expect(backend.previewSelect).toHaveBeenLastCalledWith("tok", "st_2", { [LEFT]: "follow" });
    await within(region("putting Cart B in use")).findByText(`${staysInTheWay(RIGHT, "cam_b", "cam_c")}.`);
    expect(button("Confirm").disabled).toBe(true);
    fireEvent.click(answer(ASK_RIGHT_BARE, FOLLOW_C));
    await within(region("putting Cart B in use")).findByText("Putting Cart B in use will:");
    expect(lines("putting Cart B in use").slice(0, 2)).toEqual([`${recordsUnstamped(LEFT, "'cam_b'", "wrist_left")}.`, `${recordsUnstamped(RIGHT, "'cam_c'", "wrist_right")}.`]);
    expect(backend.selectStation).not.toHaveBeenCalled();
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(stationRadio("Use Cart B").checked).toBe(true));
    expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_2", { [LEFT]: "follow", [RIGHT]: "follow" });
  });

  it("never sends an answer for a file the forecast no longer asks about: asked again after the listing changed, it starts from no answer", async () => {
    const { backend, registry, deliver } = renderCard();
    fireEvent.click(stationRadio("Use Cart B"));
    await screen.findByRole("button", { name: "Confirm" });
    fireEvent.click(answer(ASK_LEFT_BARE, FOLLOW_B));
    await within(region("putting Cart B in use")).findByText(`${staysInTheWay(RIGHT, "cam_b", "cam_c")}.`);
    // The left wrist's file was confirmed from another browser: it is asked about no more.
    const confirmed = await registry.confirmLens("tok", [{ file: LEFT, camera: "cam_b" }]);
    await deliver(confirmed);
    await waitFor(() => expect(backend.previewSelect).toHaveBeenCalledTimes(3));
    // Asked with no answer at all: the one given was for a question that is gone.
    expect(backend.previewSelect).toHaveBeenLastCalledWith("tok", "st_2");
    await waitFor(() => expect(screen.queryByRole("group", { name: `${ASK_LEFT_BARE}.` })).toBeNull());
    expect(answer(ASK_RIGHT_BARE, STAY).checked).toBe(true);
    // The confirmed lens would now land on the right wrist's file, which stays: answering for that file lifts it.
    expect(within(region("putting Cart B in use")).getByText(`${staysInTheWay(RIGHT, "cam_b", "cam_c")}.`)).toBeTruthy();
    fireEvent.click(answer(ASK_RIGHT_BARE, FOLLOW_C));
    await within(region("putting Cart B in use")).findByText("Putting Cart B in use will:");
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(backend.selectStation).toHaveBeenCalledTimes(1));
    expect(backend.selectStation).toHaveBeenCalledWith("tok", "st_2", { [RIGHT]: "follow" });
  });

  it("asks before no station is put in use, and sends the one answer given", async () => {
    const { backend } = renderCard();
    fireEvent.click(stationRadio("Use no station"));
    await screen.findByRole("button", { name: "Confirm" });
    // The Camera setup assigns nothing here, so the files' roles are left with no camera and list no file.
    expect(lines("using no station")).toEqual([`${staysUnnamed(LEFT, "wrist_left", false)}.`, `${staysUnnamed(RIGHT, "wrist_right", false)}.`]);
    fireEvent.click(answer(ASK_LEFT_BARE, FOLLOW_B));
    await waitFor(() => expect(lines("using no station")[0]).toBe(`${recordsUnstamped(LEFT, "'cam_b'", "wrist_left")}.`));
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(backend.selectStation).toHaveBeenCalledWith("tok", null, { [LEFT]: "follow" }));
  });

  it("asks nothing before the station in use is deleted: the forecast says the files stay, and the deletion carries no answer", async () => {
    const { backend } = renderCard();
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Delete" }));
    await screen.findByRole("button", { name: "Delete Bench A" });
    expect(lines("deleting Bench A")).toEqual([`${staysUnnamed(LEFT, "wrist_left", false)}.`, `${staysUnnamed(RIGHT, "wrist_right", false)}.`]);
    expect(screen.queryAllByRole("radio", { name: STAY })).toEqual([]);
    fireEvent.click(button("Delete Bench A"));
    await waitFor(() => expect(backend.deleteStation).toHaveBeenCalledWith("tok", "st_1"));
    expect(backend.selectStation).not.toHaveBeenCalled();
  });
});

describe("the Camera setup card, over files that name no camera", () => {
  const NO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null, label: "Station 01" };
  const SETUP = { camera_type: "sensing_gmsl", camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, camera_labels: { cam_b: "J2" } };

  /** The card over a registry whose Camera setup holds the roles in effect. */
  function renderSetup() {
    const registry = fakeStationRegistry(NO_STATIONS, { files: UNSTAMPED_WRISTS_FILES_FIXTURE, setup: SETUP });
    const previewRoles = vi.fn(registry.previewRoles);
    const save = vi.fn((changes: OperatorSettingsChange) => registry.saveOperator("tok", changes).then((saved) => saved.moved));
    render(<CameraSetupCard operator={registry.operatorSettings()} listing={registry.listing} cameraSources={[]} controlToken="tok" renderPicture={fakePicture} backend={{ previewRoles }} save={save} />);
    return { previewRoles, save };
  }
  const ASK_LEFT_SETUP = unnamedQuestion(LEFT, B, "wrist_left");
  const ASK_RIGHT_SETUP = unnamedQuestion(RIGHT, "'cam_c'", "wrist_right");

  it("asks with 'Leave it where it is' chosen and saves with no answer", async () => {
    const { previewRoles, save } = renderSetup();
    fireEvent.click(button("Swap wrists"));
    await within(region("saving")).findByText("Saving will:");
    expect(previewRoles).toHaveBeenLastCalledWith("tok", null, SWAPPED);
    expect(answersOf(ASK_LEFT_SETUP)).toEqual([
      [STAY, true],
      [FOLLOW_B, false],
    ]);
    // A camera with no port label is named by its stream id alone.
    expect(answersOf(ASK_RIGHT_SETUP)[1]).toEqual(["It was made with cam_c: record that and move it with the camera", false]);
    fireEvent.click(button("Save camera setup"));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
    expect(save).toHaveBeenCalledWith({ camera_roles: SWAPPED });
  });

  it("asks again with the answers, holds Save camera setup meanwhile, and saves with the answers on screen", async () => {
    const { previewRoles, save } = renderSetup();
    fireEvent.click(button("Swap wrists"));
    await within(region("saving")).findByText("Saving will:");
    fireEvent.click(answer(ASK_LEFT_SETUP, FOLLOW_B));
    expect(button("Save camera setup").disabled).toBe(true);
    expect(within(region("saving")).getByText("Save waits for this answer.")).toBeTruthy();
    fireEvent.click(answer(ASK_RIGHT_SETUP, "It was made with cam_c: record that and move it with the camera"));
    await waitFor(() => expect(previewRoles).toHaveBeenLastCalledWith("tok", null, SWAPPED, { [LEFT]: "follow", [RIGHT]: "follow" }));
    await within(region("saving")).findByText("Saving will:");
    fireEvent.click(button("Save camera setup"));
    await waitFor(() => expect(save).toHaveBeenCalledWith({ camera_roles: SWAPPED, unnamed: { [LEFT]: "follow", [RIGHT]: "follow" } }));
  });
});
