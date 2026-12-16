// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The identify flow: one camera at a time, a role for each, then a last check of all of them. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { CameraIdentify } from "./CameraIdentify";
import { CAMERAS_FIXTURE, fakePicture } from "./settingsTestDoubles";
import type { StationCamera } from "./stationsApi";

afterEach(cleanup);

const ROLES = ["ego", "wrist_left", "wrist_right"];
const LABELS = { cam_a: "J1", cam_b: "J2", cam_c: "J3" };
const NONE = { ego: null, wrist_left: null, wrist_right: null };

interface FlowOptions {
  cameras?: StationCamera[];
  cameraRoles?: Record<string, string | null>;
  labels?: Record<string, string>;
}

function renderFlow(options: FlowOptions = {}) {
  const onUse = vi.fn();
  const onClose = vi.fn();
  render(
    <CameraIdentify cameras={options.cameras ?? CAMERAS_FIXTURE} roles={ROLES} cameraRoles={options.cameraRoles ?? NONE} labels={options.labels ?? LABELS} renderPicture={fakePicture} onUse={onUse} onClose={onClose} />,
  );
  return { onUse, onClose };
}

const panel = () => screen.getByRole("group", { name: "Identify cameras" });
const heading = () => within(panel()).getByRole("heading");
const press = (name: string) => fireEvent.click(within(panel()).getByRole("button", { name }));
const button = (name: string) => within(panel()).getByRole("button", { name }) as HTMLButtonElement;
/** One camera's entry of the last check, by its stream id. */
const checked = (camera: string) => within(panel()).getByRole("img", { name: `Picture of ${camera}` }).closest("li") as HTMLLIElement;
/** The line naming the camera on screen: its label, stream id and device. */
const cameraOnScreen = () => panel().querySelector(".camera-identify-camera")?.textContent;
const checkedRoles = () => within(within(panel()).getByRole("list", { name: "Cameras and their roles" })).getAllByRole("listitem").map((entry) => entry.querySelector(".camera-identify-role")?.textContent);

describe("the identify flow, one camera at a time", () => {
  it("opens on the first camera, large, with its label, stream id and device, and takes keyboard focus", () => {
    renderFlow();
    expect(heading().textContent).toBe("Camera 1 of 3");
    expect(document.activeElement).toBe(heading());
    expect(cameraOnScreen()).toBe("J1 · cam_a · Argus device 0");
    expect(within(panel()).getByRole("img", { name: "Large picture of cam_a" })).toBeTruthy();
    expect(within(panel()).getAllByRole("img")).toHaveLength(1);
    expect(within(panel()).getAllByRole("button").map((control) => control.textContent)).toEqual(["Ego (head)", "Left wrist", "Right wrist", "Not one of these", "Back", "Cancel"]);
  });

  it("shows the stream id and device alone for a camera with no label", () => {
    renderFlow({ labels: {} });
    expect(cameraOnScreen()).toBe("cam_a · Argus device 0");
  });

  it("goes on to the next camera after a role, and moves focus to its heading", () => {
    renderFlow();
    press("Ego (head)");
    expect(heading().textContent).toBe("Camera 2 of 3");
    expect(document.activeElement).toBe(heading());
    expect(within(panel()).getByRole("img", { name: "Large picture of cam_b" })).toBeTruthy();
    expect(cameraOnScreen()).toBe("J2 · cam_b · Argus device 1");
  });

  it("skips a camera that is none of the roles", () => {
    renderFlow();
    press("Not one of these");
    expect(heading().textContent).toBe("Camera 2 of 3");
    press("Ego (head)");
    press("Left wrist");
    expect(checkedRoles()).toEqual(["No role", "Ego (head)", "Left wrist"]);
  });

  it("goes back a camera, and not before the first", () => {
    renderFlow();
    expect(button("Back").disabled).toBe(true);
    press("Ego (head)");
    press("Left wrist");
    expect(heading().textContent).toBe("Camera 3 of 3");
    press("Back");
    expect(heading().textContent).toBe("Camera 2 of 3");
    expect(document.activeElement).toBe(heading());
    // What was chosen on the way stays chosen until the camera is given something else.
    expect(within(panel()).getByText("Chosen for this camera: Left wrist.")).toBeTruthy();
    press("Back");
    expect(heading().textContent).toBe("Camera 1 of 3");
  });

  it("says which roles earlier cameras of this pass hold, and that giving one again moves it", () => {
    renderFlow();
    expect(within(panel()).queryByText(/Already given/)).toBeNull();
    press("Ego (head)");
    expect(within(panel()).getByText("Already given: Ego (head) to J1 · cam_a. Giving a role again moves it to this camera.")).toBeTruthy();
  });
});

describe("the last check of the identify flow", () => {
  it("shows every camera's picture with its role in words, and takes keyboard focus", () => {
    renderFlow();
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    expect(heading().textContent).toBe("Check the cameras");
    expect(document.activeElement).toBe(heading());
    expect(within(panel()).getAllByRole("img").map((picture) => picture.getAttribute("aria-label"))).toEqual(["Picture of cam_a", "Picture of cam_b", "Picture of cam_c"]);
    expect(checkedRoles()).toEqual(["Ego (head)", "Left wrist", "Right wrist"]);
    expect(checked("cam_b").textContent).toContain("J2 · cam_b · Argus device 1");
    expect(within(panel()).getByText("Use these roles fills them in for this station. Nothing is stored until Save.")).toBeTruthy();
  });

  it("gives a role an earlier camera held to the camera on screen, and says the earlier one has none", () => {
    renderFlow();
    press("Left wrist");
    press("Left wrist");
    press("Right wrist");
    expect(checkedRoles()).toEqual(["No role", "Left wrist", "Right wrist"]);
    expect(within(checked("cam_a")).getByText("Left wrist was given to J2 · cam_b instead.")).toBeTruthy();
    expect(within(checked("cam_b")).queryByText(/instead/)).toBeNull();
  });

  it("redoes one camera from its own step and comes back to the check", () => {
    renderFlow();
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    press("Redo cam_b");
    expect(heading().textContent).toBe("Camera 2 of 3");
    expect(document.activeElement).toBe(heading());
    expect(within(panel()).getByRole("img", { name: "Large picture of cam_b" })).toBeTruthy();
    press("Not one of these");
    expect(heading().textContent).toBe("Check the cameras");
    expect(checkedRoles()).toEqual(["Ego (head)", "No role", "Right wrist"]);
  });

  it("leaves a redone camera as it was on Back", () => {
    renderFlow();
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    press("Redo cam_c");
    expect(button("Back").disabled).toBe(false);
    press("Back");
    expect(heading().textContent).toBe("Check the cameras");
    expect(checkedRoles()).toEqual(["Ego (head)", "Left wrist", "Right wrist"]);
  });

  it("no longer says a role went elsewhere once the camera that lost it has a role again", () => {
    renderFlow();
    press("Left wrist");
    press("Left wrist");
    press("Right wrist");
    press("Redo cam_a");
    press("Ego (head)");
    expect(checkedRoles()).toEqual(["Ego (head)", "Left wrist", "Right wrist"]);
    expect(within(panel()).queryByText(/instead/)).toBeNull();
  });

  it("hands the roles to the editor on Use these roles", () => {
    const { onUse, onClose } = renderFlow({ cameraRoles: { ego: "cam_c", wrist_left: "cam_a", wrist_right: "cam_b" } });
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    expect(onUse).not.toHaveBeenCalled();
    press("Use these roles");
    expect(onUse).toHaveBeenCalledTimes(1);
    expect(onUse).toHaveBeenCalledWith({ ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" });
    expect(onClose).not.toHaveBeenCalled();
  });

  it("leaves a role empty that no camera was given, on a station with fewer cameras than roles", () => {
    const { onUse } = renderFlow({ cameras: CAMERAS_FIXTURE.slice(0, 2), cameraRoles: { ego: "cam_b", wrist_left: "cam_a", wrist_right: null } });
    expect(heading().textContent).toBe("Camera 1 of 2");
    press("Ego (head)");
    press("Not one of these");
    press("Use these roles");
    expect(onUse).toHaveBeenCalledWith({ ego: "cam_a", wrist_left: null, wrist_right: null });
  });

  it("leaves a role with a camera that was not shown, says so, and takes it when a shown camera is given it", () => {
    const captureOnly = { ego: "cam_usb", wrist_left: null, wrist_right: null };
    const first = renderFlow({ cameras: CAMERAS_FIXTURE.slice(0, 2), cameraRoles: captureOnly });
    press("Left wrist");
    press("Right wrist");
    expect(within(panel()).getByText("Ego (head) stays with cam_usb, which is not shown here.")).toBeTruthy();
    press("Use these roles");
    expect(first.onUse).toHaveBeenCalledWith({ ego: "cam_usb", wrist_left: "cam_a", wrist_right: "cam_b" });
    cleanup();
    const second = renderFlow({ cameras: CAMERAS_FIXTURE.slice(0, 2), cameraRoles: captureOnly });
    press("Ego (head)");
    press("Left wrist");
    expect(within(panel()).queryByText(/stays with/)).toBeNull();
    press("Use these roles");
    expect(second.onUse).toHaveBeenCalledWith({ ego: "cam_a", wrist_left: "cam_b", wrist_right: null });
  });
});

describe("leaving the identify flow", () => {
  it("closes on Cancel, from a camera and from the check, handing over nothing", () => {
    const { onUse, onClose } = renderFlow();
    press("Cancel");
    expect(onClose).toHaveBeenCalledTimes(1);
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    press("Cancel");
    expect(onClose).toHaveBeenCalledTimes(2);
    expect(onUse).not.toHaveBeenCalled();
  });

  it("closes on Escape without letting the editor or the dialog see the key", () => {
    const outside = vi.fn();
    const onUse = vi.fn();
    const onClose = vi.fn();
    window.addEventListener("keydown", outside);
    render(
      <div onKeyDown={outside}>
        <CameraIdentify cameras={CAMERAS_FIXTURE} roles={ROLES} cameraRoles={NONE} labels={LABELS} renderPicture={fakePicture} onUse={onUse} onClose={onClose} />
      </div>,
    );
    fireEvent.keyDown(heading(), { key: "Escape" });
    fireEvent.keyDown(button("Left wrist"), { key: "Escape" });
    window.removeEventListener("keydown", outside);
    expect(onClose).toHaveBeenCalledTimes(2);
    expect(outside).not.toHaveBeenCalled();
    expect(onUse).not.toHaveBeenCalled();
  });

  it("can hold keyboard focus itself, so a press on its background keeps Escape inside it", () => {
    renderFlow();
    expect(panel().tabIndex).toBe(-1);
  });
});
