// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Camera setup card of a site without stations, over a backend that lists the run's cameras: the station
 * editor's camera list, port labels, identify flow and what a save does to the calibration files. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { CameraSetupCard, type CameraSetupCardProps } from "./CameraSetupCard";
import {
  ASSIGNMENT_LISTING_FIXTURE,
  CAMERAS_FIXTURE,
  OPERATOR_SETTINGS_FIXTURE,
  STAMPED_FILES_FIXTURE,
  UNSTAMPED_IN_THE_WAY_FILES_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  fakePicture,
  fakeStationRegistry,
  type FakeCalibrationFiles,
  type FakeRegistryOptions,
} from "./settingsTestDoubles";
import type { OperatorSettingsChange } from "./settingsApi";
import type { StationListing } from "./stationsApi";

afterEach(cleanup);

const NO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null, label: "Station 01" };
const SETUP = { camera_type: "sensing_gmsl", camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, camera_labels: { cam_a: "J1", cam_b: "J2", cam_c: "J3" } };
const RESTART = "The camera roles were changed after the capture stack started; start the capture stack again before recording.";

/** The card over a registry with no station, whose Camera setup and made-up files answer as the backend does. */
function renderSetup(files: FakeCalibrationFiles | null = STAMPED_FILES_FIXTURE, initial: StationListing = NO_STATIONS, props: Partial<CameraSetupCardProps> = {}, setup: FakeRegistryOptions["setup"] = SETUP) {
  const registry = fakeStationRegistry(initial, { files: files ?? undefined, setup });
  const backend = { previewRoles: vi.fn(registry.previewRoles), confirmLens: vi.fn(registry.confirmLens) };
  const save = vi.fn((changes: OperatorSettingsChange) => registry.saveOperator("tok", changes));
  function Harness() {
    const [listing, setListing] = useState(registry.listing);
    const [operator, setOperator] = useState(registry.operatorSettings());
    return (
      <CameraSetupCard
        operator={operator}
        listing={listing}
        cameraSources={CAMERAS_FIXTURE.map((camera) => camera.name)}
        controlToken="tok"
        renderPicture={fakePicture}
        backend={backend}
        // As the dialog does: the saved setup is shown, and the listing is read again for what it now says of the roles.
        save={(changes) =>
          save(changes).then((saved) => {
            setOperator(saved);
            setListing(registry.listing);
            return saved.moved;
          })
        }
        onListing={setListing}
        {...props}
      />
    );
  }
  render(<Harness />);
  return { backend, save, registry };
}

const card = () => screen.getByRole("region", { name: "Camera setup" });
const button = (name: string) => within(card()).getByRole("button", { name }) as HTMLButtonElement;
const roleOf = (camera: string) => within(card()).getByLabelText(`Role of ${camera}`) as HTMLSelectElement;
const labelOf = (camera: string) => within(card()).getByLabelText(`Port label of ${camera}`) as HTMLInputElement;
const panel = () => within(card()).getByRole("group", { name: "Identify cameras" });
const press = (name: string) => fireEvent.click(within(panel()).getByRole("button", { name }));
const forecast = () => within(card()).getByRole("status", { name: "What saving will do" });
const forecastLines = () => within(forecast()).queryAllByRole("listitem").map((line) => line.textContent);
const done = () => within(within(card()).getByRole("status", { name: "What the last change did" })).queryAllByRole("listitem").map((line) => line.textContent);

describe("the Camera setup card when the run bridges cameras", () => {
  it("lists the cameras with their pictures and port labels in place of the role dropdowns, and keeps the camera type", () => {
    renderSetup();
    expect(within(card()).getByRole("list", { name: "Cameras" })).toBeTruthy();
    expect((within(card()).getByLabelText("Camera type") as HTMLSelectElement).value).toBe("sensing_gmsl");
    expect(within(card()).queryByLabelText("Ego (head)")).toBeNull();
    expect([roleOf("cam_a").value, roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["ego", "wrist_left", "wrist_right"]);
    expect([labelOf("cam_a").value, labelOf("cam_b").value, labelOf("cam_c").value]).toEqual(["J1", "J2", "J3"]);
    expect(within(card()).getByRole("img", { name: "Picture of cam_a" })).toBeTruthy();
    expect(button("Save camera setup").disabled).toBe(true);
  });

  it("saves the roles, every one named, and the changed port labels with the operator settings in one change", async () => {
    const { save, registry } = renderSetup();
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    fireEvent.change(labelOf("cam_a"), { target: { value: " port A " } });
    fireEvent.change(labelOf("cam_b"), { target: { value: "" } });
    // Save waits for the dry run's answer.
    await within(forecast()).findByText("Saving will move no calibration file.");
    fireEvent.click(button("Save camera setup"));
    await waitFor(() => expect(button("Save camera setup").disabled).toBe(true));
    expect(save).toHaveBeenCalledTimes(1);
    expect(save).toHaveBeenCalledWith({ camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: null }, camera_labels: { cam_a: "port A", cam_b: null } });
    expect(registry.operatorSettings().camera_labels).toEqual({ cam_a: "port A", cam_c: "J3" });
    // What was saved is what the card now shows and starts from: nothing is left to save.
    expect([labelOf("cam_a").value, labelOf("cam_b").value]).toEqual(["port A", ""]);
    fireEvent.change(labelOf("cam_a"), { target: { value: "port A " } });
    expect(button("Save camera setup").disabled).toBe(true);
  });

  it("swaps the wrists in the list", () => {
    renderSetup();
    fireEvent.click(button("Swap wrists"));
    expect([roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["wrist_right", "wrist_left"]);
  });

  it("does nothing on Enter in a port label box: a save is the button's", async () => {
    const { save } = renderSetup();
    fireEvent.change(labelOf("cam_a"), { target: { value: "port A" } });
    fireEvent.keyDown(labelOf("cam_a"), { key: "Enter" });
    await act(async () => void (await new Promise((resolve) => setTimeout(resolve, 20))));
    expect(save).not.toHaveBeenCalled();
    expect(labelOf("cam_a").value).toBe("port A");
  });

  it("follows port labels saved elsewhere while its own draft is untouched", () => {
    const view = render(<CameraSetupCard operator={{ ...OPERATOR_SETTINGS_FIXTURE, ...SETUP }} listing={NO_STATIONS} cameraSources={[]} controlToken="tok" renderPicture={fakePicture} save={vi.fn(async () => undefined)} />);
    view.rerender(
      <CameraSetupCard operator={{ ...OPERATOR_SETTINGS_FIXTURE, ...SETUP, camera_labels: { cam_a: "P1" } }} listing={NO_STATIONS} cameraSources={[]} controlToken="tok" renderPicture={fakePicture} save={vi.fn(async () => undefined)} />,
    );
    expect([labelOf("cam_a").value, labelOf("cam_b").value]).toEqual(["P1", ""]);
    expect(button("Save camera setup").disabled).toBe(true);
  });

  it("is read-only without the control token", () => {
    renderSetup(STAMPED_FILES_FIXTURE, NO_STATIONS, { controlToken: null });
    expect(roleOf("cam_a").disabled).toBe(true);
    expect(labelOf("cam_a").readOnly).toBe(true);
    expect(button("Identify cameras").disabled).toBe(true);
    expect(button("Save camera setup").disabled).toBe(true);
  });
});

describe("the identify flow in the Camera setup card", () => {
  it("steps through the cameras in the card, fills the roles into its draft and returns focus to its button", async () => {
    const { save } = renderSetup();
    fireEvent.click(button("Identify cameras"));
    expect(document.activeElement).toBe(within(panel()).getByRole("heading", { name: "Camera 1 of 3" }));
    // Only the flow is in the card until it is left.
    expect(within(card()).queryByRole("button", { name: "Save camera setup" })).toBeNull();
    press("Right wrist");
    press("Ego (head)");
    press("Not one of these");
    expect(within(panel()).getByText("Use these roles fills them in for the camera setup. Nothing is stored until Save.")).toBeTruthy();
    press("Use these roles");
    expect(within(card()).queryByRole("group", { name: "Identify cameras" })).toBeNull();
    expect(document.activeElement).toBe(button("Identify cameras"));
    expect([roleOf("cam_a").value, roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["wrist_right", "ego", ""]);
    expect(save).not.toHaveBeenCalled();
    // Save waits for the dry run's answer.
    await within(forecast()).findByText("Saving will:");
    fireEvent.click(button("Save camera setup"));
    await waitFor(() => expect(save).toHaveBeenCalledWith({ camera_roles: { ego: "cam_b", wrist_left: null, wrist_right: "cam_a" } }));
  });

  it("closes on Escape with nothing changed", () => {
    renderSetup();
    fireEvent.click(button("Identify cameras"));
    press("Left wrist");
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(within(card()).queryByRole("group", { name: "Identify cameras" })).toBeNull();
    expect(document.activeElement).toBe(button("Identify cameras"));
    expect([roleOf("cam_a").value, roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["ego", "wrist_left", "wrist_right"]);
  });
});

describe("what saving the Camera setup does to the calibration files", () => {
  it("is asked for the camera setup, said above Save before it is saved, and said again as done after", async () => {
    const { backend } = renderSetup();
    expect(forecast().textContent).toBe("");
    fireEvent.click(button("Swap wrists"));
    await within(forecast()).findByText("Saving will:");
    expect(backend.previewRoles).toHaveBeenCalledWith("tok", null, { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" });
    expect(forecastLines()).toEqual([
      "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') moves to right_wrist_camera_intrinsics.json.",
      "right_wrist_camera_intrinsics.json (camera 'cam_c', port label 'J3') moves to left_wrist_camera_intrinsics.json.",
    ]);
    expect(forecast().compareDocumentPosition(button("Save camera setup")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(done()).toEqual([]);
    fireEvent.click(button("Save camera setup"));
    await waitFor(() => expect(done()).toHaveLength(2));
    expect(done()).toEqual([
      "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') moved to right_wrist_camera_intrinsics.json.",
      "right_wrist_camera_intrinsics.json (camera 'cam_c', port label 'J3') moved to left_wrist_camera_intrinsics.json.",
    ]);
    // Saved: nothing more is about to happen, and the run was started with the roles as they were.
    expect(forecast().textContent).toBe("");
    expect(within(card()).getByText(RESTART).className).toContain("tone-warning");
  });

  it("disables Save while the backend would refuse the roles, and says why", async () => {
    // No camera fills the left wrist, whose lens file names none: nobody can be recorded for it, so it cannot make way.
    renderSetup(UNSTAMPED_WRIST_FILES_FIXTURE, NO_STATIONS, {}, { ...SETUP, camera_roles: { ego: "cam_a", wrist_left: null, wrist_right: "cam_c" } });
    fireEvent.change(roleOf("cam_c"), { target: { value: "wrist_left" } });
    expect((await within(forecast()).findByText(/^left_wrist_camera_intrinsics.json names no camera and no camera fills its role, so it cannot make way/)).className).toContain("tone-warning");
    expect(within(forecast()).getByText("Save is disabled: these roles would be refused. Change them, or do what the sentence above says.")).toBeTruthy();
    expect(button("Save camera setup").disabled).toBe(true);
  });

  it("asks again after a lens file was confirmed, so that the refusal that rested on it goes and Save comes back", async () => {
    // The right wrist's file is a second lens of the left wrist's camera: it would follow that camera onto the
    // left wrist's file, which names none and so cannot make way until it is confirmed.
    const { backend } = renderSetup(UNSTAMPED_IN_THE_WAY_FILES_FIXTURE);
    fireEvent.change(roleOf("cam_c"), { target: { value: "" } });
    await within(forecast()).findByText(/^left_wrist_camera_intrinsics.json names no camera, so it cannot make way/);
    expect(backend.previewRoles).toHaveBeenCalledTimes(1);
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    await within(forecast()).findByText("Saving will:");
    expect(backend.previewRoles).toHaveBeenCalledTimes(2);
    expect(within(forecast()).queryByText(/names no camera|Save is disabled/)).toBeNull();
    expect(button("Save camera setup").disabled).toBe(false);
  });

  it("shows why the backend refused the save itself", async () => {
    const save = vi.fn(async () => {
      throw new Error("finish or discard the current take before changing the station in use");
    });
    renderSetup(STAMPED_FILES_FIXTURE, NO_STATIONS, { save });
    fireEvent.click(button("Swap wrists"));
    // Save waits for the dry run's answer.
    await within(forecast()).findByText("Saving will:");
    fireEvent.click(button("Save camera setup"));
    expect(await within(card()).findByText("Not saved: finish or discard the current take before changing the station in use")).toBeTruthy();
    expect([roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["wrist_right", "wrist_left"]);
  });
});

describe("what the listing says of the Camera setup's roles", () => {
  it("says the restart note and the lens notes in the card, as warnings", () => {
    const lens = "head_camera_extrinsics.json was solved for camera 'cam_a', and 'cam_b' fills the role now; calibrate this camera to replace it";
    renderSetup(null, { ...NO_STATIONS, assignment: { restart_needed: true, restart_note: "the camera roles were changed after the capture stack started; start the capture stack again before recording", lens_notes: [lens] } });
    expect(within(card()).getByText(RESTART).className).toContain("tone-warning");
    expect(within(card()).getByText(`${lens}.`).className).toContain("tone-warning");
  });

  it("lets a lens file that names no camera be confirmed, naming the camera by the setup's label", async () => {
    const { backend } = renderSetup(UNSTAMPED_WRIST_FILES_FIXTURE);
    const waiting = within(within(card()).getByRole("region", { name: "Lens files that name no camera" }));
    fireEvent.click(waiting.getByRole("button", { name: "This is J2 · cam_b's lens" }));
    fireEvent.click(waiting.getByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(within(card()).queryByRole("region", { name: "Lens files that name no camera" })).toBeNull());
    expect(backend.confirmLens).toHaveBeenCalledWith("tok", [{ file: "left_wrist_camera_intrinsics.json", camera: "cam_b" }]);
    expect(done()).toEqual(["left_wrist_camera_intrinsics.json is confirmed as the lens of camera 'cam_b' (port label 'J2')."]);
  });

  it("says why nothing can be confirmed or saved while a take locks the roles", () => {
    renderSetup(UNSTAMPED_WRIST_FILES_FIXTURE, { ...NO_STATIONS, locked_reason: "a take is being recorded" });
    expect((within(card()).getByRole("button", { name: "This is J2 · cam_b's lens" }) as HTMLButtonElement).disabled).toBe(true);
    expect(within(card()).getByText("A take is being recorded.")).toBeTruthy();
  });
});

describe("the Camera setup card when no listed camera is bridged", () => {
  it("renders the role dropdowns and nothing of the camera list, as before", () => {
    const captureOnly = CAMERAS_FIXTURE.map((camera) => ({ ...camera, bridged: false, device: null, launched_role: null }));
    renderSetup(null, { ...NO_STATIONS, cameras: captureOnly, assignment: undefined }, { backend: undefined });
    expect((within(card()).getByLabelText("Ego (head)") as HTMLSelectElement).value).toBe("cam_a");
    expect(within(card()).queryByRole("list", { name: "Cameras" })).toBeNull();
    expect(within(card()).queryByRole("button", { name: "Identify cameras" })).toBeNull();
    expect(within(card()).queryByLabelText(/Port label/)).toBeNull();
    expect(within(card()).queryByRole("status")).toBeNull();
    expect(Array.from(card().children).map((child) => `${child.tagName.toLowerCase()}.${child.className}`)).toEqual(["h3.", "p.settings-lead", "div.settings-fields", "div.settings-actions"]);
  });

  it("renders the same without a listing at all", () => {
    render(<CameraSetupCard operator={{ ...OPERATOR_SETTINGS_FIXTURE, ...SETUP }} cameraSources={["cam_a", "cam_b", "cam_c"]} controlToken="tok" save={vi.fn(async () => undefined)} />);
    expect(Array.from(card().children).map((child) => `${child.tagName.toLowerCase()}.${child.className}`)).toEqual(["h3.", "p.settings-lead", "div.settings-fields", "div.settings-actions"]);
  });
});
