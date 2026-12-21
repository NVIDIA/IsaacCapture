// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The camera list of a station's editor: one row per camera, with its picture, port label and role. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { useState } from "react";
import { CameraAssignment, NO_PICTURE_NOTE, cameraLine, roleName, videoLine } from "./CameraAssignment";
import { CAMERAS_FIXTURE, fakePicture } from "./settingsTestDoubles";
import type { StationCamera } from "./stationsApi";

afterEach(cleanup);

const ROLES = ["ego", "wrist_left", "wrist_right"];
const ASSIGNED = { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" };
const LABELS = { cam_a: "J1", cam_b: "J2", cam_c: "J3" };

interface ListOptions {
  cameras?: StationCamera[];
  alsoNamed?: string[];
  roles?: Record<string, string | null>;
  labels?: Record<string, string>;
  disabled?: boolean;
  pictures?: boolean;
}

/** The list over a draft held as the editor holds it, so a choice shows in the next render. */
function renderList(options: ListOptions = {}) {
  const onIdentify = vi.fn();
  const seen: { roles: Record<string, string | null>; labels: Record<string, string> } = { roles: {}, labels: {} };
  function Harness() {
    const [roles, setRoles] = useState<Record<string, string | null>>(options.roles ?? ASSIGNED);
    const [labels, setLabels] = useState<Record<string, string>>(options.labels ?? LABELS);
    seen.roles = roles;
    seen.labels = labels;
    return (
      <CameraAssignment
        cameras={options.cameras ?? CAMERAS_FIXTURE}
        alsoNamed={options.alsoNamed ?? []}
        roles={ROLES}
        cameraRoles={roles}
        onRoles={setRoles}
        labels={labels}
        onLabel={(camera, label) => setLabels((current) => ({ ...current, [camera]: label }))}
        disabled={options.disabled ?? false}
        renderPicture={options.pictures === false ? undefined : fakePicture}
        onIdentify={onIdentify}
      />
    );
  }
  render(<Harness />);
  return { onIdentify, seen };
}

const roleOf = (camera: string) => screen.getByLabelText(`Role of ${camera}`) as HTMLSelectElement;
const labelOf = (camera: string) => screen.getByLabelText(`Port label of ${camera}`) as HTMLInputElement;
const rowOf = (camera: string) => roleOf(camera).closest("li") as HTMLLIElement;
const rowNames = () => within(screen.getByRole("list", { name: "Cameras" })).getAllByRole("listitem").map((row) => row.querySelector(".camera-assign-name")?.textContent);

describe("a camera in words", () => {
  it("puts the port label before the stream id and the device, and invents none", () => {
    expect(cameraLine("cam_a", "J1", "Argus device 0")).toBe("J1 · cam_a · Argus device 0");
    expect(cameraLine("cam_a", undefined, "Argus device 0")).toBe("cam_a · Argus device 0");
    expect(cameraLine("cam_a", "  ", null)).toBe("cam_a");
    expect(cameraLine("cam_a", "J1")).toBe("J1 · cam_a");
  });

  it("names a role as the operator reads it, and the lack of one", () => {
    expect(roleName("wrist_left")).toBe("Left wrist");
    expect(roleName("chest")).toBe("chest");
    expect(roleName(null)).toBe("No role");
  });
});

describe("what the video room has shown of a camera, in words", () => {
  it("says nothing for a backend that does not report it", () => {
    expect(videoLine(undefined)).toBeNull();
  });

  it("says the camera is not in the room yet while nothing is observed, which is not a missing camera", () => {
    expect(videoLine({ subscribed: null, frames_received: null, last_frame_age_s: null })).toBe("Video: not in the room yet");
  });

  it("says a camera whose track is not subscribed is waiting for the subscription, not that its sender is at fault", () => {
    expect(videoLine({ subscribed: false, frames_received: 0, last_frame_age_s: null })).toBe("Video: waiting for the video subscription");
  });

  it("says no frame yet for a subscribed camera that has delivered none", () => {
    expect(videoLine({ subscribed: true, frames_received: 0, last_frame_age_s: null })).toBe("Video: no frame yet");
  });

  it("says a positive count whose age is not known yet, rather than that no frame arrived", () => {
    expect(videoLine({ subscribed: true, frames_received: 3, last_frame_age_s: null })).toBe("Video: 3 frames, age not known yet");
  });

  it("says the frames received and the age of the last, without calling a stale one a failure", () => {
    expect(videoLine({ subscribed: true, frames_received: 120, last_frame_age_s: 0.4 })).toBe("Video: 120 frames, last one 0.4 s ago");
    expect(videoLine({ subscribed: true, frames_received: 120, last_frame_age_s: 45 })).toBe("Video: 120 frames, last one 45 s ago");
  });
});

describe("the camera list", () => {
  it("shows the video line of a camera that has one, and nothing for a camera that has none", () => {
    const withVideo: StationCamera = { ...CAMERAS_FIXTURE[0], video: { subscribed: true, frames_received: 5, last_frame_age_s: 0.2 } };
    renderList({ cameras: [withVideo, CAMERAS_FIXTURE[1]] });
    expect(within(rowOf("cam_a")).getByText("Video: 5 frames, last one 0.2 s ago").classList.contains("settings-note")).toBe(true);
    expect(within(rowOf("cam_b")).queryByText(/^Video:/)).toBeNull();
  });

  it("lists every camera in the order given, with its label, stream id and device", () => {
    renderList();
    expect(rowNames()).toEqual(["J1 · cam_a · Argus device 0", "J2 · cam_b · Argus device 1", "J3 · cam_c · Argus device 2"]);
    // The label is the prominent part of the line.
    expect(rowOf("cam_a").querySelector(".camera-assign-name strong")?.textContent).toBe("J1");
  });

  it("shows the stream id and device alone for a camera with no label", () => {
    renderList({ labels: { cam_b: "J2" } });
    expect(rowNames()).toEqual(["cam_a · Argus device 0", "J2 · cam_b · Argus device 1", "cam_c · Argus device 2"]);
    expect(rowOf("cam_a").querySelector(".camera-assign-name strong")?.textContent).toBe("cam_a");
  });

  it("shows each bridged camera's picture, small", () => {
    renderList();
    expect(within(rowOf("cam_b")).getByRole("img", { name: "Picture of cam_b" })).toBeTruthy();
    expect(screen.queryByRole("img", { name: /Large picture/ })).toBeNull();
  });

  it("says there is no live picture for a camera that is not bridged, and when no picture can be drawn", () => {
    const captureOnly: StationCamera = { name: "cam_usb", bridged: false, offered: true, device: null, launched_role: null };
    renderList({ cameras: [...CAMERAS_FIXTURE, captureOnly] });
    expect(within(rowOf("cam_usb")).getByText(NO_PICTURE_NOTE)).toBeTruthy();
    expect(within(rowOf("cam_usb")).queryByRole("img")).toBeNull();
    expect(rowOf("cam_usb").querySelector(".camera-assign-name")?.textContent).toBe("cam_usb");
    cleanup();
    renderList({ pictures: false });
    expect(screen.getAllByText("No live picture here")).toHaveLength(3);
  });

  it("offers no role and then every role, by the names the operator reads", () => {
    renderList();
    expect(Array.from(roleOf("cam_a").options).map((option) => option.textContent)).toEqual(["No role", "Ego (head)", "Left wrist", "Right wrist"]);
    expect([roleOf("cam_a").value, roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["ego", "wrist_left", "wrist_right"]);
  });

  it("moves a role another camera holds, leaving that camera with no role", () => {
    const { seen } = renderList();
    fireEvent.change(roleOf("cam_c"), { target: { value: "wrist_left" } });
    expect(seen.roles).toEqual({ ego: "cam_a", wrist_left: "cam_c", wrist_right: null });
    expect([roleOf("cam_b").value, roleOf("cam_c").value]).toEqual(["", "wrist_left"]);
  });

  it("clears a camera's role with No role", () => {
    const { seen } = renderList();
    fireEvent.change(roleOf("cam_a"), { target: { value: "" } });
    expect(seen.roles).toEqual({ ego: null, wrist_left: "cam_b", wrist_right: "cam_c" });
  });

  it("takes a port label of at most 24 characters and shows it in the line as it is typed", () => {
    const { seen } = renderList({ labels: {} });
    expect(labelOf("cam_a").maxLength).toBe(24);
    expect(labelOf("cam_a").value).toBe("");
    fireEvent.change(labelOf("cam_a"), { target: { value: "port A" } });
    expect(seen.labels).toEqual({ cam_a: "port A" });
    expect(rowOf("cam_a").querySelector(".camera-assign-name")?.textContent).toBe("port A · cam_a · Argus device 0");
  });

  it("says in words which role the run started a camera with when the draft gives it another", () => {
    renderList({ roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: null } });
    expect(within(rowOf("cam_a")).queryByText(/^Started/)).toBeNull();
    expect(within(rowOf("cam_b")).getByText("Started as Left wrist")).toBeTruthy();
    expect(within(rowOf("cam_c")).getByText("Started as Right wrist")).toBeTruthy();
    cleanup();
    renderList({ cameras: CAMERAS_FIXTURE.map((camera) => ({ ...camera, launched_role: null })), roles: { ego: "cam_a", wrist_left: null, wrist_right: null } });
    expect(within(rowOf("cam_a")).getByText("Started with no role")).toBeTruthy();
    expect(within(rowOf("cam_b")).queryByText(/^Started/)).toBeNull();
  });

  it("keeps a camera a saved role names in the list, marked as not in this session, so it can be cleared", () => {
    const { seen } = renderList({ cameras: CAMERAS_FIXTURE.slice(0, 2), alsoNamed: ["cam_b", "cam_gone"], roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_gone" }, labels: {} });
    expect(rowNames()).toEqual(["cam_a · Argus device 0", "cam_b · Argus device 1", "cam_gone"]);
    expect(within(rowOf("cam_gone")).getByText("Not in this session")).toBeTruthy();
    expect(within(rowOf("cam_gone")).getByText("No live picture here")).toBeTruthy();
    expect(within(rowOf("cam_a")).queryByText("Not in this session")).toBeNull();
    fireEvent.change(roleOf("cam_gone"), { target: { value: "" } });
    expect(seen.roles.wrist_right).toBeNull();
  });

  it("marks a listed camera the session does not offer now", () => {
    renderList({ cameras: [CAMERAS_FIXTURE[0], { ...CAMERAS_FIXTURE[1], offered: false }] });
    expect(within(rowOf("cam_b")).getByText("Not in this session")).toBeTruthy();
  });

  it("opens the identify flow from its button, which a save in flight holds", () => {
    const { onIdentify } = renderList();
    fireEvent.click(screen.getByRole("button", { name: "Identify cameras" }));
    expect(onIdentify).toHaveBeenCalledTimes(1);
    cleanup();
    renderList({ disabled: true });
    expect((screen.getByRole("button", { name: "Identify cameras" }) as HTMLButtonElement).disabled).toBe(true);
    expect(roleOf("cam_a").disabled).toBe(true);
    // Read-only, not disabled: a label box holding keyboard focus keeps it while the save is on its way.
    expect(labelOf("cam_a").disabled).toBe(false);
    expect(labelOf("cam_a").readOnly).toBe(true);
  });

  it("offers no identify flow when no listed camera has a picture to show", () => {
    renderList({ cameras: [{ name: "cam_usb", bridged: false, offered: true, device: null, launched_role: null }], roles: { ego: null, wrist_left: null, wrist_right: null }, labels: {} });
    expect((screen.getByRole("button", { name: "Identify cameras" }) as HTMLButtonElement).disabled).toBe(true);
  });
});
