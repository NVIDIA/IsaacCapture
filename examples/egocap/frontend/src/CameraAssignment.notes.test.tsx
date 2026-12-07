// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The camera list: what it says a run was started with, and what Enter in a port label box does. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { useState } from "react";
import { CameraAssignment } from "./CameraAssignment";
import { ASSIGNMENT_LISTING_FIXTURE, CAMERAS_FIXTURE, fakePicture, fakeStationRegistry } from "./settingsTestDoubles";
import { StationsCard } from "./StationsCard";
import type { StationCamera } from "./stationsApi";

afterEach(cleanup);

const ROLES = ["ego", "wrist_left", "wrist_right"];
const rowOf = (camera: string) => screen.getByLabelText(`Role of ${camera}`).closest("li") as HTMLLIElement;

describe("what the camera list says a run was started with", () => {
  /** The list with every role empty in the draft, so that any role a camera was started with differs from it. */
  function renderList(cameras: StationCamera[], alsoNamed: string[] = []) {
    render(<CameraAssignment cameras={cameras} alsoNamed={alsoNamed} roles={ROLES} cameraRoles={{ ego: null, wrist_left: null, wrist_right: null }} onRoles={vi.fn()} labels={{}} onLabel={vi.fn()} disabled={false} renderPicture={fakePicture} onIdentify={vi.fn()} />);
  }

  it("is said of a camera the run bridges only: a camera of the capture session alone was started with nothing", () => {
    // The backend names a role for a bridged camera only; a listing that names one for another camera is not repeated.
    const captureOnly: StationCamera = { name: "cam_usb", bridged: false, offered: true, device: null, launched_role: "wrist_right" };
    renderList([CAMERAS_FIXTURE[0], captureOnly]);
    expect(within(rowOf("cam_a")).getByText("Started as Ego (head)")).toBeTruthy();
    expect(within(rowOf("cam_usb")).queryByText(/^Started/)).toBeNull();
  });

  it("is not said of a camera that only a saved role names", () => {
    renderList(CAMERAS_FIXTURE.slice(0, 1), ["cam_gone"]);
    expect(within(rowOf("cam_gone")).queryByText(/^Started/)).toBeNull();
  });

  it("is not said of a camera of the capture session with no role in the run or the draft", () => {
    renderList([{ name: "cam_usb", bridged: false, offered: true, device: null, launched_role: null }]);
    expect(within(rowOf("cam_usb")).queryByText(/^Started/)).toBeNull();
  });
});

describe("Enter in a Port label box", () => {
  it("saves nothing and leaves the station's editor open: a save is the Save button's", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE);
    const updateStation = vi.fn(registry.updateStation);
    function Harness() {
      const [listing, setListing] = useState(ASSIGNMENT_LISTING_FIXTURE);
      return <StationsCard listing={listing} controlToken="tok" backend={{ ...registry, updateStation }} inherited={{}} cameraSources={[]} headset={null} renderPicture={fakePicture} onListing={setListing} />;
    }
    render(<Harness />);
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    const label = screen.getByLabelText("Port label of cam_a") as HTMLInputElement;
    fireEvent.change(label, { target: { value: "port A" } });
    fireEvent.keyDown(label, { key: "Enter" });
    fireEvent.keyUp(label, { key: "Enter" });
    await act(async () => void (await new Promise((resolve) => setTimeout(resolve, 20))));
    expect(updateStation).not.toHaveBeenCalled();
    expect(screen.getByRole("group", { name: "Edit Bench A" })).toBeTruthy();
    expect(label.value).toBe("port A");
    expect(document.body.contains(label)).toBe(true);
    // The name field's Enter is the save it always was.
    fireEvent.keyDown(screen.getByLabelText("Name"), { key: "Enter" });
    await act(async () => void (await new Promise((resolve) => setTimeout(resolve, 20))));
    expect(updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_labels: { cam_a: "port A" } });
  });
});
