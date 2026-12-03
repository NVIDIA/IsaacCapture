// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** A change of the camera roles that fails: the listing is read again, and a change the backend began and could not
 * finish (503) is not called "not saved", since the backend's next start may still carry it out. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { CameraSetupCard } from "./CameraSetupCard";
import { SettingsHttpError, type OperatorSettingsChange } from "./settingsApi";
import {
  ASSIGNED_STATION_FIXTURE,
  ASSIGNMENT_LISTING_FIXTURE,
  CAMERAS_FIXTURE,
  HALF_DONE_FIXTURE,
  STAMPED_FILES_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  fakePicture,
  fakeStationRegistry,
  type FakeCalibrationFiles,
} from "./settingsTestDoubles";
import { StationsCard, type StationsBackend } from "./StationsCard";
import type { StationListing, StationRecord } from "./stationsApi";

afterEach(cleanup);

const CROSSED: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" }, problems: [] };
const TWO: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, CROSSED] };
/** The half-done sentence as the page shows a backend sentence that stands by itself. */
const HALF_DONE_SHOWN = `T${HALF_DONE_FIXTURE.slice(1)}.`;

/** The card over a registry with made-up files; `onReload` reads the registry again, as the dialog does. */
function renderCard(initial: StationListing = TWO, files: FakeCalibrationFiles = STAMPED_FILES_FIXTURE, overrides: Partial<StationsBackend> = {}) {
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
  const onReload = vi.fn(() => outside.deliver(registry.listing));
  function Harness() {
    const [listing, setListing] = useState(registry.listing);
    outside.deliver = setListing;
    return <StationsCard listing={listing} controlToken="tok" backend={backend} inherited={{}} cameraSources={CAMERAS_FIXTURE.map((camera) => camera.name)} headset={null} renderPicture={fakePicture} onListing={setListing} onReload={onReload} />;
  }
  render(<Harness />);
  return { backend, registry, onReload };
}

const rows = () => Array.from(screen.getByRole("list", { name: "Stations" }).children) as HTMLElement[];
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const radio = (name: string) => screen.getByRole("radio", { name }) as HTMLInputElement;
const editor = () => screen.getByRole("group", { name: "Edit Bench A" });
const forecast = () => within(editor()).getByRole("status", { name: "What saving will do" });
const standing = () => document.querySelector(".role-files") as HTMLElement;
/** Open the editor of the station in use, exchange its wrists and wait for what the save will do. */
async function swapInEditor() {
  fireEvent.click(within(rows()[0]).getByRole("button", { name: "Edit" }));
  fireEvent.click(button("Swap wrists"));
  await within(forecast()).findByText("Saving will:");
}

describe("a save of roles that the backend began and could not finish", () => {
  it("shows the backend's sentence as it is, without Not saved, reads the listing again and shows its standing warning", async () => {
    const { registry, onReload, backend } = renderCard();
    await swapInEditor();
    registry.interruptNextMove();
    fireEvent.click(button("Save"));
    await waitFor(() => expect(onReload).toHaveBeenCalledTimes(1));
    expect(backend.updateStation).toHaveBeenCalledTimes(1);
    // Beside Save: what the backend said, as a sentence of its own. The roles may yet be saved by the next start.
    const said = await within(editor()).findByText(HALF_DONE_SHOWN);
    expect(said.className).toContain("tone-warning");
    expect(editor().textContent).not.toContain("Not saved");
    // The listing read again says the move is half-done: the card's standing warning is on screen.
    expect(within(standing()).getByText(HALF_DONE_SHOWN).className).toContain("tone-warning");
    // The draft is kept: the operator sees what was asked for.
    expect((screen.getByLabelText("Role of cam_b") as HTMLSelectElement).value).toBe("wrist_right");
  });

  it("drops the answer that stood above Save, and asks again: the backend now refuses those roles", async () => {
    const { registry, backend } = renderCard();
    await swapInEditor();
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
    registry.interruptNextMove();
    fireEvent.click(button("Save"));
    await waitFor(() => expect(within(forecast()).queryByText("Saving will:")).toBeNull());
    // Asked again against the backend as it now stands, which refuses a change of roles while the move is half-done.
    expect(await within(forecast()).findByText(`${HALF_DONE_FIXTURE}.`)).toBeTruthy();
    expect(vi.mocked(backend.previewRoles).mock.calls.length).toBeGreaterThan(1);
    expect(button("Save").disabled).toBe(true);
    expect(within(forecast()).getByText("Save is disabled: these roles would be refused. Change them, or do what the sentence above says.")).toBeTruthy();
  });
});

describe("a save of roles that is refused", () => {
  it("still says Not saved with the backend's reason, and reads the listing again", async () => {
    const updateStation = vi.fn(async () => {
      throw new SettingsHttpError("finish or discard the current take before changing the station in use", 400);
    });
    const { onReload } = renderCard(TWO, STAMPED_FILES_FIXTURE, { updateStation });
    await swapInEditor();
    fireEvent.click(button("Save"));
    expect(await within(editor()).findByText("Not saved: finish or discard the current take before changing the station in use")).toBeTruthy();
    expect(onReload).toHaveBeenCalledTimes(1);
  });
});

describe("putting another station in use, or deleting the one in use, that the backend could not finish", () => {
  it("reads the listing again and shows its standing warning, once, without Not saved", async () => {
    const { registry, onReload } = renderCard();
    registry.interruptNextMove();
    fireEvent.click(radio("Use Cart B"));
    fireEvent.click(await screen.findByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(onReload).toHaveBeenCalledTimes(1));
    // The card's own line would repeat the standing warning right under it, so the sentence is said once.
    await waitFor(() => expect(within(standing()).getByText(HALF_DONE_SHOWN)).toBeTruthy());
    expect(screen.getAllByText(HALF_DONE_SHOWN)).toHaveLength(1);
    expect(document.body.textContent).not.toContain("Not saved");
    expect(radio("Use Bench A").checked).toBe(true);
    // The question is closed and the keyboard is back on the radio that was pressed.
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(radio("Use Cart B")));
  });

  it("says the backend's sentence as it is under the card where the listing does not say it", async () => {
    const selectStation = vi.fn(async (): Promise<StationListing> => {
      throw new SettingsHttpError("the move of the lens files stopped and a backend start ends it", 503, true);
    });
    renderCard(TWO, STAMPED_FILES_FIXTURE, { selectStation });
    fireEvent.click(radio("Use Cart B"));
    fireEvent.click(await screen.findByRole("button", { name: "Confirm" }));
    const said = await screen.findByText("The move of the lens files stopped and a backend start ends it.");
    expect(said.className).toContain("tone-warning");
    expect(document.body.textContent).not.toContain("Not saved");
  });

  it("says Not saved for a 503 that began no move: a registry that could not be written changed nothing", async () => {
    const selectStation = vi.fn(async (): Promise<StationListing> => {
      throw new SettingsHttpError("could not save the station registry", 503);
    });
    renderCard(TWO, STAMPED_FILES_FIXTURE, { selectStation });
    fireEvent.click(radio("Use Cart B"));
    fireEvent.click(await screen.findByRole("button", { name: "Confirm" }));
    const said = await screen.findByText("Not saved: could not save the station registry");
    expect(said.className).toContain("tone-warning");
    expect(radio("Use Bench A").checked).toBe(true);
  });

  it("says Not saved for a refusal, and reads the listing again for a delete too", async () => {
    const refused = async (): Promise<StationListing> => {
      throw new SettingsHttpError("recover or discard the interrupted take first", 400);
    };
    const { onReload } = renderCard(TWO, STAMPED_FILES_FIXTURE, { deleteStation: vi.fn(refused) });
    fireEvent.click(within(rows()[0]).getByRole("button", { name: "Delete" }));
    fireEvent.click(await screen.findByRole("button", { name: "Delete Bench A" }));
    expect(await screen.findByText("Not saved: recover or discard the interrupted take first")).toBeTruthy();
    expect(onReload).toHaveBeenCalledTimes(1);
    expect(rows()).toHaveLength(3);
  });
});

describe("a confirmation while a move is half-done", () => {
  it("is answered with the backend's sentence as it is when the answer is a 503", async () => {
    const confirmLens = vi.fn(async () => {
      throw new SettingsHttpError(HALF_DONE_FIXTURE, 503, true);
    });
    const { onReload } = renderCard(ASSIGNMENT_LISTING_FIXTURE, UNSTAMPED_WRIST_FILES_FIXTURE, { confirmLens });
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    expect(await within(standing()).findByText(HALF_DONE_SHOWN)).toBeTruthy();
    expect(standing().textContent).not.toContain("Not confirmed");
    expect(onReload).toHaveBeenCalledTimes(1);
  });
});

describe("a Camera setup save that fails", () => {
  const NO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null, label: "Station 01" };
  const SETUP = { camera_type: "sensing_gmsl", camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, camera_labels: { cam_a: "J1", cam_b: "J2", cam_c: "J3" } };

  /** The Camera setup card over a registry with no station; `onReload` reads the listing again, as the dialog does. */
  function renderSetup() {
    const registry = fakeStationRegistry(NO_STATIONS, { files: STAMPED_FILES_FIXTURE, setup: SETUP });
    const backend = { previewRoles: vi.fn(registry.previewRoles), confirmLens: vi.fn(registry.confirmLens) };
    const save = vi.fn((changes: OperatorSettingsChange) => registry.saveOperator("tok", changes).then((saved) => saved.moved));
    const outside: { deliver: (listing: StationListing) => void } = { deliver: () => undefined };
    const onReload = vi.fn(() => outside.deliver(registry.listing));
    function Harness() {
      const [listing, setListing] = useState(registry.listing);
      outside.deliver = setListing;
      return <CameraSetupCard operator={registry.operatorSettings()} listing={listing} cameraSources={[]} controlToken="tok" renderPicture={fakePicture} backend={backend} save={save} onListing={setListing} onReload={onReload} />;
    }
    render(<Harness />);
    return { registry, backend, save, onReload };
  }
  const card = () => within(screen.getByRole("region", { name: "Camera setup" }));
  const setupForecast = () => card().getByRole("status", { name: "What saving will do" });

  it("shows a 503's sentence as it is, reads the listing again for its standing warning, and drops the old answer", async () => {
    const { registry, onReload } = renderSetup();
    fireEvent.click(card().getByRole("button", { name: "Swap wrists" }));
    await within(setupForecast()).findByText("Saving will:");
    registry.interruptNextMove();
    fireEvent.click(card().getByRole("button", { name: "Save camera setup" }));
    await waitFor(() => expect(onReload).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(card().getAllByText(HALF_DONE_SHOWN)).toHaveLength(2));
    expect(screen.getByRole("region", { name: "Camera setup" }).textContent).not.toContain("Not saved");
    await waitFor(() => expect(within(setupForecast()).queryByText("Saving will:")).toBeNull());
    expect(await within(setupForecast()).findByText(`${HALF_DONE_FIXTURE}.`)).toBeTruthy();
    expect((card().getByLabelText("Role of cam_b") as HTMLSelectElement).value).toBe("wrist_right");
  });

  it("says Not saved for a refusal, and reads the listing again", async () => {
    const { save, onReload } = renderSetup();
    save.mockImplementation(async () => {
      throw new SettingsHttpError("finish or discard the current take before changing the station in use", 400);
    });
    fireEvent.click(card().getByRole("button", { name: "Swap wrists" }));
    await within(setupForecast()).findByText("Saving will:");
    fireEvent.click(card().getByRole("button", { name: "Save camera setup" }));
    expect(await card().findByText("Not saved: finish or discard the current take before changing the station in use")).toBeTruthy();
    expect(onReload).toHaveBeenCalledTimes(1);
  });
});
