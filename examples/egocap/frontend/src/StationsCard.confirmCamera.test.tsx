// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** A confirmation names its camera: the page sends each file with the camera it showed in the question, keeps that
 * camera on screen while the question is open, and closes the question when the listing gives the role another one. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { SettingsHttpError } from "./settingsApi";
import {
  ASSIGNMENT_LISTING_FIXTURE,
  CAMERAS_FIXTURE,
  UNSTAMPED_HEAD_FILES_FIXTURE,
  UNSTAMPED_WRISTS_FILES_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  confirmedForOtherCamera,
  fakePicture,
  fakeStationRegistry,
  unconfirmedNote,
  type FakeCalibrationFiles,
} from "./settingsTestDoubles";
import { StationsCard, type StationsBackend } from "./StationsCard";
import type { StationListing } from "./stationsApi";

afterEach(cleanup);

/** Where a test delivers a listing the card did not ask for, as the dialog's own read does. */
const outside: { deliver: (listing: StationListing) => void } = { deliver: () => undefined };

const LEFT = "left_wrist_camera_intrinsics.json";
const RIGHT = "right_wrist_camera_intrinsics.json";
const HEAD_POSITION = "head_camera_extrinsics.json";

/** The listing as it reads once the left wrist's role is cam_c's while its file still names no camera. */
function withLeftWristOf(listing: StationListing, camera: string): StationListing {
  const unconfirmed = (listing.assignment?.unconfirmed ?? []).map((entry) => (entry.file === LEFT ? { ...entry, camera } : entry));
  return { ...listing, assignment: { ...listing.assignment!, unconfirmed } };
}

/** The card over a registry whose made-up files include some that name no camera; a test can deliver a listing the
 * card did not ask for, and `onReload` reads the registry again as the dialog does. */
function renderCard(files: FakeCalibrationFiles = UNSTAMPED_WRIST_FILES_FIXTURE, overrides: Partial<StationsBackend> = {}) {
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
  const onReload = vi.fn(() => outside.deliver(registry.listing));
  function Harness() {
    const [listing, setListing] = useState(registry.listing);
    outside.deliver = setListing;
    return <StationsCard listing={listing} controlToken="tok" backend={backend} inherited={{}} cameraSources={CAMERAS_FIXTURE.map((camera) => camera.name)} headset={null} renderPicture={fakePicture} onListing={setListing} onReload={onReload} />;
  }
  render(<Harness />);
  return { backend, registry, onReload, deliver: (listing: StationListing) => act(() => outside.deliver(listing)) };
}

const block = () => document.querySelector(".role-files") as HTMLElement;
const waiting = () => screen.getByRole("region", { name: /files that name no camera$/ });
const button = (name: string) => within(block()).getByRole("button", { name }) as HTMLButtonElement;
const buttons = () => within(block()).queryAllByRole("button").map((control) => control.textContent);
const done = () => within(screen.getByRole("status", { name: "What the last change did" })).queryAllByRole("listitem").map((line) => line.textContent);

describe("what a confirmation sends", () => {
  it("is each file with the camera the question showed", async () => {
    const { backend } = renderCard();
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(done()).toHaveLength(1));
    expect(backend.confirmLens).toHaveBeenCalledWith("tok", [{ file: LEFT, camera: "cam_b" }]);
  });

  it("is every file of the question for all, each with its camera", async () => {
    const { backend } = renderCard(UNSTAMPED_WRISTS_FILES_FIXTURE);
    fireEvent.click(button("Confirm all of these files"));
    fireEvent.click(button("Confirm all"));
    await waitFor(() => expect(done()).toHaveLength(2));
    expect(backend.confirmLens).toHaveBeenCalledWith("tok", [
      { file: LEFT, camera: "cam_b" },
      { file: RIGHT, camera: "cam_c" },
    ]);
  });
});

describe("the open question", () => {
  it("names the camera the file will be recorded for, beside the backend's sentence", () => {
    renderCard();
    fireEvent.click(button("This is J2 · cam_b's lens"));
    expect(within(waiting()).getByText("Confirm records it as the lens of J2 · cam_b.")).toBeTruthy();
    expect(within(waiting()).getByText(/^Confirming says that left_wrist_camera_intrinsics.json was made with the camera now in the left wrist role/)).toBeTruthy();
  });

  it("is closed, with nothing sent, when a listing gives the role another camera, and says so", async () => {
    const { backend, registry, deliver } = renderCard();
    fireEvent.click(button("This is J2 · cam_b's lens"));
    expect(document.activeElement).toBe(button("Confirm"));
    // The listing this page reads next gives the left wrist to cam_c, with the file still naming no camera.
    await deliver(withLeftWristOf(registry.listing, "cam_c"));
    expect(buttons()).toEqual(["This is J3 · cam_c's lens"]);
    const closed = within(block()).getByText("Nothing was confirmed: the camera in the Left wrist role is now J3 · cam_c, not J2 · cam_b.");
    expect(closed.className).toContain("tone-warning");
    // The two buttons are gone: the keyboard is on the block that says why, not on nothing.
    expect(document.activeElement).toBe(block());
    expect(backend.confirmLens).not.toHaveBeenCalled();
    // The line goes when the operator asks again, now for the camera on screen.
    fireEvent.click(button("This is J3 · cam_c's lens"));
    expect(within(block()).queryByText(/^Nothing was confirmed/)).toBeNull();
    expect(within(waiting()).getByText("Confirm records it as the lens of J3 · cam_c.")).toBeTruthy();
  });

  it("is closed when its file no longer waits, and says so", async () => {
    const { backend, registry, deliver } = renderCard(UNSTAMPED_WRISTS_FILES_FIXTURE);
    fireEvent.click(button("This is J2 · cam_b's lens"));
    // Another page confirmed the left wrist's file meanwhile.
    const listing = registry.listing;
    const others = listing.assignment!.unconfirmed!.filter((entry) => entry.file !== LEFT);
    await deliver({ ...listing, assignment: { ...listing.assignment!, unconfirmed: others, lens_notes: [unconfirmedNote(RIGHT)] } });
    expect(buttons()).toEqual(["This is J3 · cam_c's lens"]);
    expect(within(block()).getByText(`Nothing was confirmed: ${LEFT} no longer waits to be confirmed.`)).toBeTruthy();
    expect(document.activeElement).toBe(block());
    expect(backend.confirmLens).not.toHaveBeenCalled();
  });

  it("for all keeps the cameras it was opened with, and is closed when a listing gives one of the roles another camera", async () => {
    const { backend, registry, deliver } = renderCard(UNSTAMPED_WRISTS_FILES_FIXTURE);
    fireEvent.click(button("Confirm all of these files"));
    const sentence = `Confirming says that each of these files was made with the camera now in its role: ${LEFT} (J2 · cam_b) and ${RIGHT} (J3 · cam_c). If unsure, calibrate the lenses again instead.`;
    expect(within(waiting()).getByText(sentence)).toBeTruthy();
    const listing = registry.listing;
    const crossed = listing.assignment!.unconfirmed!.map((entry) => ({ ...entry, camera: entry.file === LEFT ? "cam_c" : "cam_b" }));
    await deliver({ ...listing, assignment: { ...listing.assignment!, unconfirmed: crossed } });
    expect(within(block()).queryByText(sentence)).toBeNull();
    expect(within(block()).getByText("Nothing was confirmed: the camera in the Left wrist role is now J3 · cam_c, not J2 · cam_b.")).toBeTruthy();
    expect(within(block()).getByText("Nothing was confirmed: the camera in the Right wrist role is now J2 · cam_b, not J3 · cam_c.")).toBeTruthy();
    expect(buttons()).toEqual(["This is J3 · cam_c's lens", "This is J2 · cam_b's lens", "Confirm all of these files"]);
    expect(backend.confirmLens).not.toHaveBeenCalled();
  });

  it("stays open through a listing that says the same of its file", async () => {
    const { registry, deliver } = renderCard();
    fireEvent.click(button("This is J2 · cam_b's lens"));
    await deliver(JSON.parse(JSON.stringify(registry.listing)) as StationListing);
    expect(buttons()).toEqual(["Confirm", "Cancel"]);
    expect(within(block()).queryByText(/^Nothing was confirmed/)).toBeNull();
  });
});

describe("a confirmation the backend refuses because the role's camera changed", () => {
  it("shows the backend's refusal as text, reads the listing again, and closes the question for the camera that left", async () => {
    // The role went to cam_c after this page's look, and this page has not read the listing since.
    const confirmLens = vi.fn(async () => {
      throw new SettingsHttpError(confirmedForOtherCamera(LEFT, "cam_b", "cam_c", "wrist_left"), 400);
    });
    const { registry, onReload } = renderCard(UNSTAMPED_WRIST_FILES_FIXTURE, { confirmLens });
    onReload.mockImplementation(() => outside.deliver(withLeftWristOf(registry.listing, "cam_c")));
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    const refusal = await within(block()).findByText(`Not confirmed: ${confirmedForOtherCamera(LEFT, "cam_b", "cam_c", "wrist_left")}`);
    expect(refusal.className).toContain("tone-warning");
    expect(confirmLens).toHaveBeenCalledWith("tok", [{ file: LEFT, camera: "cam_b" }]);
    expect(onReload).toHaveBeenCalledTimes(1);
    // The fresh listing names the camera now in the role: the question for the other one is closed, and nothing was stamped.
    await waitFor(() => expect(buttons()).toEqual(["This is J3 · cam_c's lens"]));
    expect(within(block()).getByText("Nothing was confirmed: the camera in the Left wrist role is now J3 · cam_c, not J2 · cam_b.")).toBeTruthy();
    expect(done()).toEqual([]);
  });
});

describe("the head position file among the files that name no camera", () => {
  it("is listed with the backend's note, and its button and question say whose position it is", async () => {
    const { backend } = renderCard(UNSTAMPED_HEAD_FILES_FIXTURE);
    expect(waiting().getAttribute("aria-label")).toBe("Calibration files that name no camera");
    expect(within(waiting()).getByText(`${unconfirmedNote(HEAD_POSITION)}.`).className).toContain("tone-warning");
    expect(buttons()).toEqual(["This is J1 · cam_a's position on the headset"]);
    fireEvent.click(button("This is J1 · cam_a's position on the headset"));
    expect(within(waiting()).getByText("Confirm records it as the position of J1 · cam_a on the headset.")).toBeTruthy();
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(done()).toEqual([`${HEAD_POSITION} is confirmed as the head position of camera 'cam_a' (port label 'J1').`]));
    expect(backend.confirmLens).toHaveBeenCalledWith("tok", [{ file: HEAD_POSITION, camera: "cam_a" }]);
  });

  it("is confirmed with the lens files in the question for all, which then speaks of calibrations", () => {
    renderCard({ ...UNSTAMPED_WRIST_FILES_FIXTURE, head: undefined, headUnstamped: true });
    fireEvent.click(button("Confirm all of these files"));
    expect(
      within(waiting()).getByText(`Confirming says that each of these files was made with the camera now in its role: ${HEAD_POSITION} (J1 · cam_a) and ${LEFT} (J2 · cam_b). If unsure, run the calibrations again instead.`),
    ).toBeTruthy();
  });
});

describe("what the page says of a file that names no camera", () => {
  it("never says that takes are held for it: it is a warning with what to do", () => {
    renderCard({ ...UNSTAMPED_WRISTS_FILES_FIXTURE, head: undefined, headUnstamped: true });
    fireEvent.click(button("Confirm all of these files"));
    expect(block().textContent).not.toMatch(/held|hold|cannot record|no take/i);
  });

  it("is shown as sent with one camera assigned too", () => {
    const registry = fakeStationRegistry({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [{ ...ASSIGNMENT_LISTING_FIXTURE.stations[0], camera_roles: { ego: null, wrist_left: "cam_b", wrist_right: null } }] }, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    render(<StationsCard listing={registry.listing} controlToken="tok" backend={registry} inherited={{}} cameraSources={[]} headset={null} onListing={vi.fn()} />);
    expect(buttons()).toEqual(["This is J2 · cam_b's lens"]);
    expect(within(waiting()).getByText(`${unconfirmedNote(LEFT)}.`)).toBeTruthy();
  });
});

describe("a confirmation refused for another reason", () => {
  it("keeps the question open with the refusal as text, and reads the listing again", async () => {
    const confirmLens = vi.fn(async () => {
      throw new SettingsHttpError("finish or discard the current take before changing the station in use", 400);
    });
    const { onReload } = renderCard(UNSTAMPED_WRIST_FILES_FIXTURE, { confirmLens });
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    expect(await within(block()).findByText("Not confirmed: finish or discard the current take before changing the station in use")).toBeTruthy();
    expect(buttons()).toEqual(["Confirm", "Cancel"]);
    expect(onReload).toHaveBeenCalledTimes(1);
  });
});
