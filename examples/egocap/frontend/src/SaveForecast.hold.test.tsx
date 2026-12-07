// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Save waits for the dry run's answer, in a station's editor and in the Camera setup card; a rejected control token
 * is said as that; and the backend's sentences may repeat. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { CameraSetupCard } from "./CameraSetupCard";
import { PREVIEW_DELAY_MS } from "./SaveForecast";
import { SettingsHttpError, type OperatorSettingsChange } from "./settingsApi";
import { ASSIGNMENT_LISTING_FIXTURE, CAMERAS_FIXTURE, STAMPED_FILES_FIXTURE, UNSTAMPED_WRIST_FILES_FIXTURE, fakePicture, fakeStationRegistry, type FakeCalibrationFiles } from "./settingsTestDoubles";
import { StationsCard, type StationsBackend } from "./StationsCard";
import type { RolesPreview, StationListing } from "./stationsApi";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

const PENDING = "Checking what saving will do to the calibration files…";
const WAITS = "Save waits for this answer.";

/** The Stations card with the editor of the station in use open, over a registry with made-up files. */
function renderEditor(files: FakeCalibrationFiles = STAMPED_FILES_FIXTURE, overrides: Partial<StationsBackend> = {}) {
  const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files });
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
    return <StationsCard listing={listing} controlToken="tok" backend={backend} inherited={{}} cameraSources={CAMERAS_FIXTURE.map((camera) => camera.name)} headset={null} renderPicture={fakePicture} onListing={setListing} />;
  }
  render(<Harness />);
  fireEvent.click(screen.getByRole("button", { name: "Edit" }));
  return { backend, registry };
}

const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const editor = () => screen.getByRole("group", { name: "Edit Bench A" });
const forecast = () => screen.getByRole("status", { name: "What saving will do" });
/** A dry run whose answers the test gives when it chooses. */
function heldPreviews() {
  const answers: Array<{ resolve: (preview: RolesPreview) => void; reject: (error: unknown) => void }> = [];
  const previewRoles = vi.fn(() => new Promise<RolesPreview>((resolve, reject) => answers.push({ resolve, reject })));
  return { previewRoles, answers };
}

describe("Save in a station's editor while the dry run has not answered", () => {
  it("is held from the change of roles on, through the moment before the question is sent, and says why", async () => {
    vi.useFakeTimers();
    const { backend } = renderEditor();
    fireEvent.click(button("Swap wrists"));
    // Not asked yet: the roles have to stand still first. Save is held all the same.
    expect(backend.previewRoles).not.toHaveBeenCalled();
    expect(within(forecast()).getByText(PENDING)).toBeTruthy();
    expect(within(forecast()).getByText(WAITS)).toBeTruthy();
    expect(button("Save").disabled).toBe(true);
    fireEvent.click(button("Save"));
    fireEvent.keyDown(screen.getByLabelText("Name"), { key: "Enter" });
    await act(async () => void (await vi.advanceTimersByTimeAsync(PREVIEW_DELAY_MS - 50)));
    expect(backend.updateStation).not.toHaveBeenCalled();
    expect(editor()).toBeTruthy();
    // Answered: Save is the operator's again, and the reason is gone.
    await act(async () => void (await vi.advanceTimersByTimeAsync(100)));
    expect(within(forecast()).getByText("Saving will:")).toBeTruthy();
    expect(within(forecast()).queryByText(WAITS)).toBeNull();
    expect(button("Save").disabled).toBe(false);
  });

  it("is held while the question is on its way, and released by an answer that could not be read", async () => {
    const held = heldPreviews();
    const { backend } = renderEditor(STAMPED_FILES_FIXTURE, { previewRoles: held.previewRoles });
    fireEvent.click(button("Swap wrists"));
    await waitFor(() => expect(held.answers).toHaveLength(1));
    expect(button("Save").disabled).toBe(true);
    await act(async () => held.answers[0].reject(new Error("offline")));
    expect(within(forecast()).getByText("What saving will do to the calibration files could not be read. The save itself is still checked.")).toBeTruthy();
    expect(button("Save").disabled).toBe(false);
    fireEvent.click(button("Save"));
    await waitFor(() => expect(backend.updateStation).toHaveBeenCalledTimes(1));
  });

  it("is not held for a change that asks nothing: a name, a port label, or a station without a dry run", () => {
    renderEditor();
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Bench Z" } });
    fireEvent.change(screen.getByLabelText("Port label of cam_a"), { target: { value: "port A" } });
    expect(button("Save").disabled).toBe(false);
    cleanup();
    renderEditor(STAMPED_FILES_FIXTURE, { previewRoles: undefined });
    fireEvent.click(button("Swap wrists"));
    expect(button("Save").disabled).toBe(false);
  });

  it("gives the keyboard to the region that says why when Save is taken away under it", async () => {
    const updateStation = vi.fn(async (): Promise<StationListing> => {
      throw new SettingsHttpError("refused for now", 400);
    });
    renderEditor(STAMPED_FILES_FIXTURE, { updateStation });
    fireEvent.click(button("Swap wrists"));
    await within(forecast()).findByText("Saving will:");
    button("Save").focus();
    fireEvent.click(button("Save"));
    await within(editor()).findByText("Not saved: refused for now");
    // The failed save asks the dry run again. Save is held meanwhile, and a disabled button cannot keep the keyboard.
    expect(button("Save").disabled).toBe(true);
    expect(document.activeElement).toBe(forecast());
    // Still inside the editor, so Escape closes the editor and not the dialog around it.
    expect(editor().contains(document.activeElement)).toBe(true);
  });
});

describe("the editor's Save while a confirmation is on its way", () => {
  it("is held until the confirmation has answered", async () => {
    let answer: (listing: StationListing) => void = () => undefined;
    const confirmLens = vi.fn(() => new Promise<StationListing>((resolve) => (answer = resolve)));
    const { backend, registry } = renderEditor(UNSTAMPED_WRIST_FILES_FIXTURE, { confirmLens });
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Bench Z" } });
    expect(button("Save").disabled).toBe(false);
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    expect(button("Save").disabled).toBe(true);
    fireEvent.keyDown(screen.getByLabelText("Name"), { key: "Enter" });
    expect(backend.updateStation).not.toHaveBeenCalled();
    await act(async () => answer(registry.listing));
    await waitFor(() => expect(button("Save").disabled).toBe(false));
  });
});

describe("a dry run refused for its control token", () => {
  it("says that the token was not accepted, not that the answer could not be read", async () => {
    const previewRoles = vi.fn(async (): Promise<RolesPreview> => {
      throw new SettingsHttpError("control token rejected", 403);
    });
    renderEditor(STAMPED_FILES_FIXTURE, { previewRoles });
    fireEvent.click(button("Swap wrists"));
    const said = await within(forecast()).findByText("The control token was not accepted, so what saving will do to the calibration files could not be read. Enter the control token in the recording panel again.");
    expect(said.className).toContain("tone-warning");
    expect(within(forecast()).queryByText(/The save itself is still checked/)).toBeNull();
    expect(button("Save").disabled).toBe(false);
  });
});

describe("sentences the backend repeats", () => {
  it("are each shown, with no two list entries sharing a key", async () => {
    const errors = vi.spyOn(console, "error").mockImplementation(() => undefined);
    const previewRoles = vi.fn(async () => ({ will: ["the same sentence", "the same sentence"], refusal: null }));
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: STAMPED_FILES_FIXTURE });
    const repeated: StationListing = { ...registry.listing, assignment: { ...registry.listing.assignment!, moved: ["moved twice", "moved twice"], lens_notes: ["a note said twice", "a note said twice"] } };
    render(<StationsCard listing={repeated} controlToken="tok" backend={{ ...registry, previewRoles }} inherited={{}} cameraSources={[]} headset={null} renderPicture={fakePicture} onListing={vi.fn()} />);
    expect(within(screen.getByRole("status", { name: "What the last change did" })).getAllByRole("listitem")).toHaveLength(2);
    expect(screen.getAllByText("a note said twice.")).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.click(button("Swap wrists"));
    await within(forecast()).findByText("Saving will:");
    expect(within(forecast()).getAllByRole("listitem")).toHaveLength(2);
    expect(within(editor()).getAllByText("a note said twice.")).toHaveLength(2);
    const sameKey = errors.mock.calls.filter((call) => String(call[0]).includes("same key"));
    errors.mockRestore();
    expect(sameKey).toEqual([]);
  });
});

describe("Save camera setup while the dry run has not answered", () => {
  const NO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null, label: "Station 01" };
  const SETUP = { camera_type: "sensing_gmsl", camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, camera_labels: {} };

  it("is held, says why, and comes back with the answer", async () => {
    const registry = fakeStationRegistry(NO_STATIONS, { files: STAMPED_FILES_FIXTURE, setup: SETUP });
    const held = heldPreviews();
    const save = vi.fn((changes: OperatorSettingsChange) => registry.saveOperator("tok", changes).then((saved) => saved.moved));
    render(<CameraSetupCard operator={registry.operatorSettings()} listing={registry.listing} cameraSources={[]} controlToken="tok" renderPicture={fakePicture} backend={{ previewRoles: held.previewRoles }} save={save} />);
    fireEvent.click(button("Swap wrists"));
    expect(within(forecast()).getByText(WAITS)).toBeTruthy();
    expect(button("Save camera setup").disabled).toBe(true);
    await waitFor(() => expect(held.answers).toHaveLength(1));
    expect(button("Save camera setup").disabled).toBe(true);
    await act(async () => held.answers[0].resolve({ will: [], refusal: null }));
    expect(within(forecast()).queryByText(WAITS)).toBeNull();
    expect(button("Save camera setup").disabled).toBe(false);
    fireEvent.click(button("Save camera setup"));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(1));
  });
});
