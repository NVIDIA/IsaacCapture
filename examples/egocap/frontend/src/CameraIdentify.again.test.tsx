// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The identify flow when a camera is answered a second time, and when the listed cameras change under it. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { CameraIdentify } from "./CameraIdentify";
import { CAMERAS_FIXTURE, fakePicture } from "./settingsTestDoubles";
import type { StationCamera } from "./stationsApi";

afterEach(() => {
  cleanup();
  // A test that renders into a container of its own leaves it behind.
  document.body.replaceChildren();
});

const ROLES = ["ego", "wrist_left", "wrist_right"];
const LABELS = { cam_a: "J1", cam_b: "J2", cam_c: "J3" };
const NONE = { ego: null, wrist_left: null, wrist_right: null };
const SAVED = { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" };
const cam = (name: string): StationCamera => ({ name, bridged: true, offered: true, device: null, launched_role: null });
const FOUR = [cam("c1"), cam("c2"), cam("c3"), cam("c4")];

/** The flow, with a way to hand it the cameras a later listing holds. */
function renderFlow(cameras: StationCamera[] = CAMERAS_FIXTURE, cameraRoles: Record<string, string | null> = NONE, labels: Record<string, string> = LABELS) {
  const onUse = vi.fn();
  const onClose = vi.fn();
  const flow = (listed: StationCamera[]) => <CameraIdentify cameras={listed} roles={ROLES} cameraRoles={cameraRoles} labels={labels} renderPicture={fakePicture} onUse={onUse} onClose={onClose} />;
  const view = render(flow(cameras));
  return { onUse, onClose, relist: (listed: StationCamera[]) => view.rerender(flow(listed)) };
}

const panel = () => screen.getByRole("group", { name: "Identify cameras" });
const heading = () => within(panel()).getByRole("heading");
const press = (name: string) => fireEvent.click(within(panel()).getByRole("button", { name }));
const cameraOnScreen = () => panel().querySelector(".camera-identify-camera")?.textContent;
const checkList = () => within(within(panel()).getByRole("list", { name: "Cameras and their roles" })).getAllByRole("listitem");
const checkedRoles = () => checkList().map((entry) => entry.querySelector(".camera-identify-role")?.textContent);
/** What each camera of the check says beside its role and name, in words. */
const checkedNotes = () => checkList().map((entry) => Array.from(entry.querySelectorAll(".settings-note")).map((note) => note.textContent));
/** The flow's own lines, apart from what each camera of the check says. */
const notes = () =>
  Array.from(panel().children)
    .filter((child) => child.classList.contains("settings-note"))
    .map((note) => note.textContent);

describe("a camera answered again in the identify flow", () => {
  it("gives the role it had taken back to the camera it was taken from, after Back", () => {
    const { onUse } = renderFlow(CAMERAS_FIXTURE, SAVED);
    press("Left wrist"); // cam_a
    press("Left wrist"); // cam_b, by mistake: it takes the role from cam_a
    press("Back");
    expect(heading().textContent).toBe("Camera 2 of 3");
    press("Right wrist"); // cam_b, corrected
    press("Ego (head)"); // cam_c
    expect(checkedRoles()).toEqual(["Left wrist", "Right wrist", "Ego (head)"]);
    expect(checkedNotes()).toEqual([[], [], []]);
    press("Use these roles");
    expect(onUse).toHaveBeenCalledWith({ ego: "cam_c", wrist_left: "cam_a", wrist_right: "cam_b" });
  });

  it("gives it back after Redo too", () => {
    renderFlow();
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    press("Redo cam_c");
    press("Ego (head)");
    expect(checkedRoles()).toEqual(["No role", "Left wrist", "Ego (head)"]);
    expect(checkedNotes()[0]).toEqual(["Ego (head) was given to J3 · cam_c instead."]);
    press("Redo cam_c");
    press("Right wrist");
    expect(checkedRoles()).toEqual(["Ego (head)", "Left wrist", "Right wrist"]);
    expect(checkedNotes()).toEqual([[], [], []]);
  });

  it("gives it back when the second answer is none of the roles", () => {
    renderFlow();
    press("Left wrist");
    press("Left wrist");
    press("Back");
    press("Not one of these");
    press("Right wrist");
    expect(checkedRoles()).toEqual(["Left wrist", "No role", "Right wrist"]);
  });

  it("changes nothing when the same role is answered again", () => {
    renderFlow();
    press("Left wrist");
    press("Left wrist");
    press("Back");
    press("Left wrist");
    press("Right wrist");
    expect(checkedRoles()).toEqual(["No role", "Left wrist", "Right wrist"]);
    expect(checkedNotes()[0]).toEqual(["Left wrist was given to J2 · cam_b instead."]);
  });

  it("does not give it back once another camera has been given that role since", () => {
    renderFlow(FOUR, NONE, {});
    press("Ego (head)"); // c1
    press("Ego (head)"); // c2 takes it from c1
    press("Ego (head)"); // c3 takes it from c2
    press("Not one of these"); // c4
    press("Redo c2");
    press("Left wrist");
    // The role is c3's, who was given it after c2: it does not go back to c1.
    expect(checkedRoles()).toEqual(["No role", "Left wrist", "Ego (head)", "No role"]);
    expect(checkedNotes()[0]).toEqual(["Ego (head) was given to c3 instead."]);
  });

  it("does not give it back to a camera that has been answered again since", () => {
    renderFlow();
    press("Left wrist"); // cam_a
    press("Left wrist"); // cam_b takes it
    press("Right wrist"); // cam_c
    press("Redo cam_a");
    press("Ego (head)"); // cam_a has an answer of its own now
    press("Redo cam_b");
    press("Not one of these");
    expect(checkedRoles()).toEqual(["Ego (head)", "No role", "Right wrist"]);
    expect(checkedNotes()).toEqual([[], [], []]);
  });

  it("returns the role one camera at a time along a chain of takers", () => {
    const { onUse } = renderFlow(FOUR, NONE, {});
    press("Ego (head)");
    press("Ego (head)");
    press("Ego (head)");
    press("Ego (head)");
    expect(checkedRoles()).toEqual(["No role", "No role", "No role", "Ego (head)"]);
    press("Redo c4");
    press("Left wrist");
    expect(checkedRoles()).toEqual(["No role", "No role", "Ego (head)", "Left wrist"]);
    press("Redo c3");
    press("Right wrist");
    expect(checkedRoles()).toEqual(["No role", "Ego (head)", "Right wrist", "Left wrist"]);
    press("Use these roles");
    expect(onUse).toHaveBeenCalledWith({ ego: "c2", wrist_left: "c4", wrist_right: "c3" });
  });
});

describe("a camera that lost its role in the identify flow", () => {
  it("says so on the check for every such camera, naming the camera that has the role now", () => {
    renderFlow(FOUR, NONE, {});
    press("Ego (head)");
    press("Ego (head)");
    press("Ego (head)");
    press("Ego (head)");
    expect(checkedNotes()).toEqual([["Ego (head) was given to c4 instead."], ["Ego (head) was given to c4 instead."], ["Ego (head) was given to c4 instead."], []]);
  });

  it("says it had the role and has none now when no camera holds that role any more", () => {
    renderFlow();
    press("Left wrist"); // cam_a
    press("Left wrist"); // cam_b takes it
    press("Left wrist"); // cam_c takes it
    press("Redo cam_b");
    press("Right wrist"); // cam_b has an answer of its own
    press("Redo cam_c");
    press("Not one of these"); // nobody is the left wrist now, and cam_b is not handed it back
    expect(checkedRoles()).toEqual(["No role", "Right wrist", "No role"]);
    expect(checkedNotes()).toEqual([["Had Left wrist; it has none now."], [], []]);
  });

  it("says it on that camera's own step as well", () => {
    renderFlow();
    press("Left wrist");
    press("Left wrist");
    press("Back");
    press("Back");
    expect(heading().textContent).toBe("Camera 1 of 3");
    expect(notes()).toContain("Chosen for this camera: No role.");
    expect(notes()).toContain("Left wrist was given to J2 · cam_b instead.");
  });

  it("says which camera a role is taken from when that camera is not shown", () => {
    const { onUse } = renderFlow(CAMERAS_FIXTURE.slice(0, 2), { ego: "cam_usb", wrist_left: null, wrist_right: null });
    press("Ego (head)");
    press("Left wrist");
    expect(notes()).toContain("Ego (head) is taken from cam_usb, which is not shown here.");
    press("Use these roles");
    expect(onUse).toHaveBeenCalledWith({ ego: "cam_a", wrist_left: "cam_b", wrist_right: null });
  });
});

describe("the listed cameras changing while the identify flow is open", () => {
  it("steps through the cameras as they were when it opened, whatever leaves the list", () => {
    const { relist, onUse } = renderFlow([...CAMERAS_FIXTURE, cam("cam_d")], SAVED, {});
    press("Ego (head)"); // cam_a
    expect(cameraOnScreen()).toContain("cam_b");
    relist([CAMERAS_FIXTURE[1], CAMERAS_FIXTURE[2], cam("cam_d")]); // cam_a is gone
    expect(heading().textContent).toBe("Camera 2 of 4");
    expect(cameraOnScreen()).toContain("cam_b");
    expect(document.activeElement).toBe(heading());
    press("Left wrist"); // cam_b
    press("Right wrist"); // cam_c
    press("Not one of these"); // cam_d
    expect(heading().textContent).toBe("Check the cameras");
    // Only the cameras still listed are checked and given a role; the one that left keeps what it had.
    expect(checkList().map((entry) => entry.querySelector(".camera-assign-name")?.textContent)).toEqual(["cam_b · Argus device 1", "cam_c · Argus device 2", "cam_d"]);
    expect(within(panel()).getByText("cam_a is no longer listed, so it is given no role here.").className).toContain("tone-warning");
    expect(notes()).toContain("Ego (head) stays with cam_a, which is not shown here.");
    press("Use these roles");
    expect(onUse).toHaveBeenCalledWith({ ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" });
  });

  it("does not hand over a role answered for a camera that has left the list", () => {
    const { relist, onUse } = renderFlow();
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    relist(CAMERAS_FIXTURE.slice(0, 2));
    expect(document.activeElement).toBe(heading());
    expect(checkedRoles()).toEqual(["Ego (head)", "Left wrist"]);
    expect(within(panel()).getByText("J3 · cam_c is no longer listed, so it is given no role here.")).toBeTruthy();
    press("Use these roles");
    expect(onUse).toHaveBeenCalledWith({ ego: "cam_a", wrist_left: "cam_b", wrist_right: null });
  });

  it("does not ask for a camera that joined the list, and says that it was not shown", () => {
    const { relist, onUse } = renderFlow([cam("cam_b"), cam("cam_c")], { ego: null, wrist_left: null, wrist_right: "cam_a" }, {});
    press("Ego (head)"); // cam_b
    relist([cam("cam_a"), cam("cam_b"), cam("cam_c")]);
    expect(heading().textContent).toBe("Camera 2 of 2");
    expect(cameraOnScreen()).toContain("cam_c");
    press("Left wrist");
    expect(checkedRoles()).toEqual(["Ego (head)", "Left wrist"]);
    expect(within(panel()).getByText("cam_a was not listed when this started, so it was not shown. Identify the cameras again to give it a role.").className).toContain("tone-warning");
    press("Use these roles");
    expect(onUse).toHaveBeenCalledWith({ ego: "cam_b", wrist_left: "cam_c", wrist_right: "cam_a" });
  });

  it("names several cameras that left or joined in one sentence each", () => {
    const { relist } = renderFlow(FOUR, NONE, {});
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    press("Not one of these");
    relist([cam("c1"), cam("c5"), cam("c6")]);
    expect(within(panel()).getByText("c2, c3 and c4 are no longer listed, so they are given no role here.")).toBeTruthy();
    expect(within(panel()).getByText("c5 and c6 were not listed when this started, so they were not shown. Identify the cameras again to give them a role.")).toBeTruthy();
  });

  it("says nothing of the list while the same cameras are listed, in a later listing too", () => {
    const { relist } = renderFlow();
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    relist(CAMERAS_FIXTURE.map((camera) => ({ ...camera })).reverse());
    expect(within(panel()).queryByText(/no longer listed|not listed when/)).toBeNull();
    expect(checkedRoles()).toEqual(["Ego (head)", "Left wrist", "Right wrist"]);
  });
});

describe("the room a camera's step is fitted into", () => {
  /** The flow inside something that scrolls and shows `height` pixels at once, as the dialog's body does. */
  function renderInScroller(height: number) {
    const scroller = document.createElement("div");
    scroller.style.overflowY = "auto";
    Object.defineProperty(scroller, "clientHeight", { configurable: true, get: () => height });
    document.body.appendChild(scroller);
    render(<CameraIdentify cameras={CAMERAS_FIXTURE} roles={ROLES} cameraRoles={NONE} labels={LABELS} renderPicture={fakePicture} onUse={vi.fn()} onClose={vi.fn()} />, { container: scroller });
    return scroller;
  }
  const room = () => panel().style.getPropertyValue("--identify-room");

  it("is what the scrolling part around it shows at once, stated to the stylesheet on every step of one camera", () => {
    renderInScroller(560);
    expect(panel().className).toBe("camera-identify camera-identify--step");
    expect(room()).toBe("560px");
    press("Ego (head)");
    expect(room()).toBe("560px");
  });

  it("follows the window when it is resized", () => {
    const scroller = renderInScroller(560);
    Object.defineProperty(scroller, "clientHeight", { configurable: true, get: () => 480 });
    fireEvent(window, new Event("resize"));
    expect(room()).toBe("480px");
  });

  it("is not stated where too little is shown for a picture to be left: the step then scrolls as it is", () => {
    const scroller = renderInScroller(300);
    expect(room()).toBe("");
    Object.defineProperty(scroller, "clientHeight", { configurable: true, get: () => 560 });
    fireEvent(window, new Event("resize"));
    expect(room()).toBe("560px");
    Object.defineProperty(scroller, "clientHeight", { configurable: true, get: () => 300 });
    fireEvent(window, new Event("resize"));
    expect(room()).toBe("");
  });

  it("is not stated where nothing around the flow scrolls, and does not bind the check of all cameras", () => {
    renderFlow();
    expect(room()).toBe("");
    cleanup();
    renderInScroller(560);
    press("Ego (head)");
    press("Left wrist");
    press("Right wrist");
    // The check lists every camera and may be taller than the dialog shows: it is not one camera's step.
    expect(panel().className).toBe("camera-identify");
  });
});
