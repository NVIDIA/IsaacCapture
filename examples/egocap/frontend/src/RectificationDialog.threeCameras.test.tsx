// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The rectification tool over a run whose launcher bridges all three cameras: a card for each role, each with its own camera, stream and correction. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, within } from "@testing-library/react";
import { HEAD_APPLIED_FIXTURE, HEAD_PLAN_FIXTURE, RECTIFICATION_FIXTURE, fakeRectificationBackend } from "./calibrationTestDoubles";
import type { RectificationCamera, RectificationListing } from "./calibrationTypes";
import { RectificationDialog } from "./RectificationDialog";
import { fakeTakeBackend } from "./takeTestDoubles";

afterEach(cleanup);

const [HEAD] = RECTIFICATION_FIXTURE.cameras;
/** The left wrist camera, bridged and corrected to a smaller picture than the head's, with a view of its own. */
const LEFT: RectificationCamera = {
  ...HEAD,
  role: "wrist_left",
  camera: "left_wrist",
  intrinsics_file: "left_wrist_camera_intrinsics.json",
  model: "pinhole",
  plan: { ...HEAD_PLAN_FIXTURE, output_size_wh: [640, 480], balance: 0.2 },
  applied: { ...HEAD_APPLIED_FIXTURE, output_size_wh: [640, 480], balance: 0.2, field_of_view_deg: [71.5, 56.2] },
  stream: { source_size_wh: [1280, 960], divisor: 1, published_size_wh: [640, 480] },
};
/** The right wrist camera, bridged and published as it is received: nothing is saved for it. */
const RIGHT: RectificationCamera = {
  ...HEAD,
  role: "wrist_right",
  camera: "right_wrist",
  intrinsics_file: "right_wrist_camera_intrinsics.json",
  plan: null,
  applied: null,
  stream: { source_size_wh: [1280, 960], divisor: 2, published_size_wh: [640, 480] },
  preview_source: "take",
};
const THREE_BRIDGED: RectificationListing = { ...RECTIFICATION_FIXTURE, cameras: [{ ...HEAD, camera: "head" }, LEFT, RIGHT] };

const card = (name: string) => screen.findByRole("region", { name });
const factsOf = (region: HTMLElement) => within(within(region).getByRole("list", { name: /: what its correction rests on$/ })).getAllByRole("listitem").map((fact) => fact.textContent);
const renderOver = (listing: RectificationListing) =>
  render(<RectificationDialog onClose={vi.fn()} controlToken="tok" operatorName="alex" backend={fakeRectificationBackend(listing)} takeBackend={fakeTakeBackend()} />);

const SAVED_AND_BUILT = "This is what is saved, built from the calibration installed now.";
const NOT_CORRECTED = "Not corrected in this run: its picture is shown and recorded as it is received.";

describe("a run that bridges the head camera and both wrist cameras", () => {
  it("shows a card for each role under the camera the launcher bridges as it", async () => {
    renderOver(THREE_BRIDGED);
    for (const [name, camera] of [
      ["Ego (head)", "head"],
      ["Left wrist", "left_wrist"],
      ["Right wrist", "right_wrist"],
    ]) {
      expect(within(await card(name)).getByRole("heading", { level: 3 }).textContent).toBe(`${name} — ${camera}`);
    }
    expect(screen.queryByText("No camera is assigned to this role on the station in use.")).toBeNull();
  });

  it("says of each camera its own stream and its own correction, and which one is published as received", async () => {
    renderOver(THREE_BRIDGED);
    expect(factsOf(await card("Ego (head)")).slice(1)).toEqual([
      "The camera bridge receives 3840 × 2160 px and publishes 1920 × 1440 px.",
      "Corrected in this run to 1920 × 1440 px (balance 0, field-of-view scale 1): 98.4° across, 81.7° down, 0% of the picture without a source pixel.",
      SAVED_AND_BUILT,
    ]);
    expect(factsOf(await card("Left wrist")).slice(1)).toEqual([
      "The camera bridge receives 1280 × 960 px and publishes 640 × 480 px.",
      "Corrected in this run to 640 × 480 px (balance 0.2, field-of-view scale 1): 71.5° across, 56.2° down, 0% of the picture without a source pixel.",
      SAVED_AND_BUILT,
    ]);
    expect(factsOf(await card("Right wrist")).slice(1)).toEqual(["The camera bridge receives 1280 × 960 px and publishes 640 × 480 px, the picture divided by 2.", NOT_CORRECTED]);
  });

  it("names each camera's own calibration file as what its correction rests on", async () => {
    renderOver(THREE_BRIDGED);
    expect(factsOf(await card("Ego (head)"))[0]).toContain("head_camera_intrinsics.json");
    expect(factsOf(await card("Left wrist"))[0]).toContain("left_wrist_camera_intrinsics.json");
    expect(factsOf(await card("Right wrist"))[0]).toContain("right_wrist_camera_intrinsics.json");
  });

  it("says a change saved for one wrist waits for a restart on that camera's card and not on the others'", async () => {
    const waiting: RectificationCamera = { ...LEFT, restart_needed: true, applied: { ...HEAD_APPLIED_FIXTURE, output_size_wh: [960, 720], plan_matches: false } };
    renderOver({ ...THREE_BRIDGED, cameras: [THREE_BRIDGED.cameras[0], waiting, RIGHT], restart_needed: true });
    const said = /^What is saved for this camera is not what this run applies\./;
    expect(factsOf(await card("Left wrist")).some((fact) => said.test(fact ?? ""))).toBe(true);
    expect(factsOf(await card("Ego (head)")).some((fact) => said.test(fact ?? ""))).toBe(false);
    expect(factsOf(await card("Right wrist")).some((fact) => said.test(fact ?? ""))).toBe(false);
  });
});
