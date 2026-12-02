// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The in-memory registry with made-up calibration files: the states a harness shows the camera assignment in. */
import { describe, expect, it } from "vitest";
import { SettingsHttpError } from "./settingsApi";
import {
  ASSIGNED_STATION_FIXTURE,
  ASSIGNMENT_LISTING_FIXTURE,
  HALF_DONE_FIXTURE,
  MOVE_COPIES_LOST_FIXTURE,
  NOT_WAITING_FIXTURE,
  STAMPED_FILES_FIXTURE,
  STATIONS_FIXTURE,
  UNSTAMPED_HEAD_FILES_FIXTURE,
  UNSTAMPED_IN_THE_WAY_FILES_FIXTURE,
  UNSTAMPED_WRISTS_FILES_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  confirmedForOtherCamera,
  fakeStationRegistry,
  recordedUnstamped,
  recordsUnstamped,
  unconfirmedNote,
} from "./settingsTestDoubles";
import type { StationListing, StationRecord } from "./stationsApi";

const SWAPPED = { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" };
const LEFT = "left_wrist_camera_intrinsics.json";
const RIGHT = "right_wrist_camera_intrinsics.json";
const HEAD_POSITION = "head_camera_extrinsics.json";

describe("the fake registry with calibration files", () => {
  it("answers the dry run of a swap with two moves, and changes nothing by it", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: STAMPED_FILES_FIXTURE });
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({
      will: [`${LEFT} (camera 'cam_b', port label 'J2') moves to ${RIGHT}`, `${RIGHT} (camera 'cam_c', port label 'J3') moves to ${LEFT}`],
      refusal: null,
    });
    expect(registry.inUse()?.camera_roles).toEqual({ ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" });
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toMatchObject({ will: { length: 2 } });
  });

  it("answers a save of the swap with what was moved and the restart note, and a later read with nothing moved", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: STAMPED_FILES_FIXTURE });
    const answered = await registry.updateStation("tok", "st_1", { camera_roles: SWAPPED });
    expect(answered.assignment).toMatchObject({
      restart_needed: true,
      moved: [`${LEFT} (camera 'cam_b', port label 'J2') moved to ${RIGHT}`, `${RIGHT} (camera 'cam_c', port label 'J3') moved to ${LEFT}`],
      unconfirmed: [],
      half_done: null,
    });
    expect(registry.listing.assignment?.moved).toEqual([]);
    // The files followed: the same roles asked again move nothing.
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: null });
  });

  it("answers a head role given to another camera with the sentence about the head position", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: STAMPED_FILES_FIXTURE });
    const { will } = await registry.previewRoles("tok", "st_1", { ego: "cam_b", wrist_left: null, wrist_right: "cam_c" });
    expect(will[will.length - 1]).toBe("head_camera_extrinsics.json stays: it is where camera 'cam_a' sits on the headset. Run the headset calibration again for 'cam_b' (port label 'J2') before recording");
  });

  it("lists a lens file that names no camera with what confirming says, and stamps it when confirmed", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    expect(registry.listing.assignment?.unconfirmed).toEqual([
      { file: LEFT, role: "wrist_left", camera: "cam_b", ask: `Confirming says that ${LEFT} was made with the camera now in the left wrist role. If unsure, calibrate the lens again instead`, kind: "lens" },
    ]);
    // The file's standing note is among the lens notes, and starts with the file's name.
    expect(registry.listing.assignment?.lens_notes).toEqual([`${LEFT} names no camera; confirm on Settings, Station that it is the lens of the camera in this role, or calibrate that camera's lens`]);
    const answered = await registry.confirmLens("tok", [{ file: LEFT, camera: "cam_b" }]);
    expect(answered.assignment).toMatchObject({ unconfirmed: [], lens_notes: [], moved: [`${LEFT} is confirmed as the lens of camera 'cam_b' (port label 'J2')`] });
    await expect(registry.confirmLens("tok", [{ file: LEFT, camera: "cam_b" }])).rejects.toThrow(new SettingsHttpError(NOT_WAITING_FIXTURE, 400));
    expect(fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRISTS_FILES_FIXTURE }).listing.assignment?.unconfirmed).toHaveLength(2);
  });

  it("refuses a change that would land a lens on a file that names no camera and whose role no camera fills, in the dry run and in the save, changing nothing", async () => {
    const leftEmpty: StationRecord = { ...ASSIGNED_STATION_FIXTURE, camera_roles: { ego: "cam_a", wrist_left: null, wrist_right: "cam_c" } };
    const registry = fakeStationRegistry({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [leftEmpty] }, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    // No camera in the role: the file is listed as waiting for nobody, and nobody can be recorded for it.
    expect(registry.listing.assignment?.unconfirmed).toEqual([]);
    const refusal = `${LEFT} names no camera and no camera fills its role, so it cannot make way for the lens of 'cam_c'; first give the left wrist role to the camera that file was made with and save, then make this change`;
    const roles = { ego: "cam_a", wrist_left: "cam_c", wrist_right: null };
    await expect(registry.previewRoles("tok", "st_1", roles)).resolves.toEqual({ will: [], refusal });
    await expect(registry.updateStation("tok", "st_1", { camera_roles: roles })).rejects.toThrow(new SettingsHttpError(refusal, 400));
    expect(registry.inUse()?.camera_roles).toEqual(leftEmpty.camera_roles);
  });

  it("records a file that names no camera as the camera's that has its role, before that role changes hands, and then moves it as a stamped file", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    const roles = { ego: "cam_a", wrist_left: "cam_c", wrist_right: null };
    const recorded = `${LEFT} names no camera: it is recorded as the lens of 'cam_b' (port label 'J2'), which fills the left wrist role now`;
    expect(recordsUnstamped(LEFT, "'cam_b' (port label 'J2')", "wrist_left")).toBe(recorded);
    await expect(registry.previewRoles("tok", "st_1", roles)).resolves.toEqual({
      will: [recorded, `${LEFT} (camera 'cam_b', port label 'J2') is set aside in the calibration history: 'cam_b' fills no role`, `${RIGHT} (camera 'cam_c', port label 'J3') moves to ${LEFT}`],
      refusal: null,
    });
    // The dry run changed nothing: the file still waits.
    expect(registry.listing.assignment?.unconfirmed).toHaveLength(1);
    const saved = await registry.updateStation("tok", "st_1", { camera_roles: roles });
    expect(saved.assignment?.moved?.[0]).toBe(`${LEFT} named no camera: it was recorded as the lens of 'cam_b' (port label 'J2'), which filled the left wrist role until this change`);
    expect(saved.assignment?.moved?.[0]).toBe(recordedUnstamped(LEFT, "'cam_b' (port label 'J2')", "wrist_left"));
    expect(saved.assignment?.unconfirmed).toEqual([]);
    // A role that loses its camera is a change of hands too: the file is recorded, and then stays under the empty role.
    const cleared = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    await expect(cleared.previewRoles("tok", "st_1", { ego: "cam_a", wrist_left: null, wrist_right: "cam_c" })).resolves.toEqual({ will: [recorded], refusal: null });
  });

  it("records a head position file that names no camera when the head role changes hands, and then says that it stays", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_HEAD_FILES_FIXTURE });
    expect(registry.listing.assignment?.unconfirmed).toEqual([
      { file: HEAD_POSITION, role: "ego", camera: "cam_a", ask: `Confirming says that ${HEAD_POSITION} was made with the camera now in the head role. If unsure, run the headset calibration again instead`, kind: "head_position" },
    ]);
    expect(registry.listing.assignment?.lens_notes).toEqual([`${HEAD_POSITION} names no camera; confirm on Settings, Station that it is where the camera in the head role sits on the headset, or run the headset calibration again`]);
    expect(unconfirmedNote(HEAD_POSITION)).toBe(registry.listing.assignment?.lens_notes[0]);
    const { will } = await registry.previewRoles("tok", "st_1", { ego: "cam_b", wrist_left: null, wrist_right: "cam_c" });
    expect(will).toEqual([
      `${HEAD_POSITION} names no camera: it is recorded as the head position of 'cam_a' (port label 'J1'), which fills the head role now`,
      "head_camera_intrinsics.json (camera 'cam_a', port label 'J1') is set aside in the calibration history: 'cam_a' fills no role",
      `${LEFT} (camera 'cam_b', port label 'J2') moves to head_camera_intrinsics.json`,
      `${HEAD_POSITION} stays: it is where camera 'cam_a' sits on the headset. Run the headset calibration again for 'cam_b' (port label 'J2') before recording`,
    ]);
    // Confirmed instead, it is stamped for the camera named with it and no longer waits.
    const answered = await registry.confirmLens("tok", [{ file: HEAD_POSITION, camera: "cam_a" }]);
    expect(answered.assignment).toMatchObject({ unconfirmed: [], moved: [`${HEAD_POSITION} is confirmed as the head position of camera 'cam_a' (port label 'J1')`] });
  });

  it("lists a file that names no camera with one camera assigned too: it warns and waits, and holds nothing", () => {
    const one: StationRecord = { ...ASSIGNED_STATION_FIXTURE, camera_roles: { ego: null, wrist_left: "cam_b", wrist_right: null } };
    const registry = fakeStationRegistry({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [one] }, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    expect(registry.listing.assignment?.unconfirmed?.map((entry) => entry.file)).toEqual([LEFT]);
    expect(registry.listing.assignment?.lens_notes.join(" ")).not.toMatch(/held|hold/);
  });

  it("refuses a confirmation that names another camera than the one now in the file's role, a file that does not wait, or one named twice, confirming none", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRISTS_FILES_FIXTURE });
    const other = confirmedForOtherCamera(LEFT, "cam_c", "cam_b", "wrist_left");
    expect(other).toBe(`${LEFT} was shown as the lens of 'cam_c', and 'cam_b' fills the left wrist role now; nothing was confirmed`);
    await expect(
      registry.confirmLens("tok", [
        { file: RIGHT, camera: "cam_c" },
        { file: LEFT, camera: "cam_c" },
      ]),
    ).rejects.toThrow(new SettingsHttpError(other, 400));
    for (const pairs of [[], [{ file: "head_camera_intrinsics.json", camera: "cam_a" }], [{ file: LEFT, camera: "cam_b" }, { file: LEFT, camera: "cam_b" }]]) {
      await expect(registry.confirmLens("tok", pairs)).rejects.toThrow(new SettingsHttpError(NOT_WAITING_FIXTURE, 400));
    }
    expect(registry.listing.assignment?.unconfirmed).toHaveLength(2);
  });

  it("refuses a spare lens that would follow its camera onto a file that names none, until that file is confirmed", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_IN_THE_WAY_FILES_FIXTURE });
    const roles = { ego: "cam_a", wrist_left: "cam_b", wrist_right: null };
    await expect(registry.previewRoles("tok", "st_1", roles)).resolves.toEqual({
      will: [],
      refusal: `${LEFT} names no camera, so it cannot make way for the lens of 'cam_b'; confirm whose lens that file is on Settings, Station, or calibrate the lens of the camera now in its role, then save again`,
    });
    await registry.confirmLens("tok", [{ file: LEFT, camera: "cam_b" }]);
    await expect(registry.previewRoles("tok", "st_1", roles)).resolves.toEqual({
      will: [`${RIGHT} (camera 'cam_b', port label 'J2') is set aside in the calibration history: 'cam_b' has its lens under ${LEFT}`],
      refusal: null,
    });
  });

  it("answers the dry run of putting another station in use, or none, with what its roles would do, and changes nothing by it", async () => {
    const crossed: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: SWAPPED, problems: [] };
    const two: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, crossed] };
    const registry = fakeStationRegistry(two, { files: STAMPED_FILES_FIXTURE });
    // The station that would be in use states no label, so the cameras are named by their stream ids alone.
    await expect(registry.previewSelect("tok", "st_2")).resolves.toEqual({ will: [`${LEFT} (camera 'cam_b') moves to ${RIGHT}`, `${RIGHT} (camera 'cam_c') moves to ${LEFT}`], refusal: null });
    // No station: the Camera setup's roles come into effect, here none, so every file stays under its emptied role.
    await expect(registry.previewSelect("tok", null)).resolves.toEqual({ will: [], refusal: null });
    await expect(registry.previewSelect("tok", "st_1")).resolves.toEqual({ will: [], refusal: null });
    expect(registry.listing.selected).toBe("st_1");
    await expect(registry.previewSelect("tok", "st_9")).rejects.toThrow(SettingsHttpError);
    // A registry without files says of every change that nothing moves.
    await expect(fakeStationRegistry(two).previewSelect("tok", "st_2")).resolves.toEqual({ will: [], refusal: null });
  });

  it("leaves a move half-done when told to: a 503, the roles as they were, every other change refused, until a start finishes it", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: STAMPED_FILES_FIXTURE });
    registry.interruptNextMove();
    await expect(registry.updateStation("tok", "st_1", { camera_roles: SWAPPED })).rejects.toMatchObject({ message: HALF_DONE_FIXTURE, status: 503 });
    expect(registry.inUse()?.camera_roles).toEqual(ASSIGNED_STATION_FIXTURE.camera_roles);
    expect(registry.listing.assignment?.half_done).toBe(HALF_DONE_FIXTURE);
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: HALF_DONE_FIXTURE });
    await expect(registry.previewSelect("tok", null)).resolves.toEqual({ will: [], refusal: HALF_DONE_FIXTURE });
    await expect(registry.updateStation("tok", "st_1", { camera_roles: SWAPPED })).rejects.toMatchObject({ message: HALF_DONE_FIXTURE, status: 400 });
    // A change that leaves the roles in effect alone is still taken.
    await expect(registry.updateStation("tok", "st_1", { name: "Bench Z" })).resolves.toMatchObject({ label: "Bench Z" });
    // A start that cannot end the move says what to do by hand, in the same field.
    registry.leaveMoveStanding(MOVE_COPIES_LOST_FIXTURE);
    expect(registry.listing.assignment?.half_done).toBe(MOVE_COPIES_LOST_FIXTURE);
    // A start that finishes it: the roles are the ones the change asked for, and the first listing says what was moved.
    const finished = registry.finishInterruptedMove();
    expect(finished.assignment).toMatchObject({ half_done: null, moved: [`${LEFT} (camera 'cam_b', port label 'J2') moved to ${RIGHT}`, `${RIGHT} (camera 'cam_c', port label 'J3') moved to ${LEFT}`] });
    expect(registry.inUse()?.camera_roles).toEqual(SWAPPED);
    // Only the roles are the change's: the name saved meanwhile stays.
    expect(registry.inUse()?.name).toBe("Bench Z");
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: null });
  });

  it("moves the files with the Camera setup's roles while no station is in use, and says so in the save's reply", async () => {
    const setup = { camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, camera_labels: { cam_a: "J1" } };
    const registry = fakeStationRegistry({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null }, { files: STAMPED_FILES_FIXTURE, setup });
    expect(registry.operatorSettings()).toMatchObject(setup);
    await expect(registry.previewRoles("tok", null, SWAPPED)).resolves.toMatchObject({ will: { length: 2 } });
    const saved = await registry.saveOperator("tok", { camera_roles: SWAPPED, camera_labels: { cam_a: null, cam_b: "J2" } });
    expect(saved).toMatchObject({ camera_roles: SWAPPED, camera_labels: { cam_b: "J2" }, moved: [`${LEFT} (camera 'cam_b', port label 'J2') moved to ${RIGHT}`, `${RIGHT} (camera 'cam_c') moved to ${LEFT}`] });
    expect(saved.camera_labels).toEqual({ cam_b: "J2" });
    expect(registry.listing.assignment?.restart_needed).toBe(true);
  });

  it("sets a spare copy of a lens aside, naming the file the camera's lens is under", async () => {
    // The left wrist's file is a second copy of the head camera's lens.
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: { lens: { ego: "cam_a", wrist_left: "cam_a", wrist_right: "cam_c" } } });
    const roles = { ego: "cam_a", wrist_left: null, wrist_right: "cam_c" };
    await expect(registry.previewRoles("tok", "st_1", roles)).resolves.toEqual({
      will: [`${LEFT} (camera 'cam_a', port label 'J1') is set aside in the calibration history: 'cam_a' has its lens under head_camera_intrinsics.json`],
      refusal: null,
    });
    const answered = await registry.updateStation("tok", "st_1", { camera_roles: roles });
    expect(answered.assignment?.moved).toEqual([`${LEFT} (camera 'cam_a', port label 'J1') was set aside in the calibration history: 'cam_a' has its lens under head_camera_intrinsics.json`]);
  });

  it("names a camera with its port label where the holder of the roles stated one, and by its stream id alone where not", async () => {
    const labelled = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: STAMPED_FILES_FIXTURE });
    const head = await labelled.previewRoles("tok", "st_1", { ego: "cam_b", wrist_left: null, wrist_right: "cam_c" });
    expect(head.will).toEqual([
      "head_camera_intrinsics.json (camera 'cam_a', port label 'J1') is set aside in the calibration history: 'cam_a' fills no role",
      "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') moves to head_camera_intrinsics.json",
      "head_camera_extrinsics.json stays: it is where camera 'cam_a' sits on the headset. Run the headset calibration again for 'cam_b' (port label 'J2') before recording",
    ]);
    const saved = await labelled.updateStation("tok", "st_1", { camera_roles: { ego: "cam_b", wrist_left: null, wrist_right: "cam_c" } });
    expect(saved.assignment?.moved?.[2]).toBe("head_camera_extrinsics.json stayed: it is where camera 'cam_a' sits on the headset. Run the headset calibration again for 'cam_b' (port label 'J2') before recording");
    const bare = fakeStationRegistry({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [{ ...ASSIGNMENT_LISTING_FIXTURE.stations[0], camera_labels: { cam_c: "J3" } }] }, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    await expect(bare.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({
      will: [`${LEFT} names no camera: it is recorded as the lens of 'cam_b', which fills the left wrist role now`, `${LEFT} (camera 'cam_b') moves to ${RIGHT}`, `${RIGHT} (camera 'cam_c', port label 'J3') moves to ${LEFT}`],
      refusal: null,
    });
    expect((await bare.confirmLens("tok", [{ file: LEFT, camera: "cam_b" }])).assignment?.moved).toEqual([`${LEFT} is confirmed as the lens of camera 'cam_b'`]);
    const swapped = await bare.updateStation("tok", "st_1", { camera_roles: SWAPPED });
    expect(swapped.assignment?.moved).toEqual([`${LEFT} (camera 'cam_b') moved to ${RIGHT}`, `${RIGHT} (camera 'cam_c', port label 'J3') moved to ${LEFT}`]);
  });

  it("answers as it always did when it is given no files", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE);
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: null });
    const answered = await registry.updateStation("tok", "st_1", { camera_roles: SWAPPED });
    expect(answered.assignment).toBe(ASSIGNMENT_LISTING_FIXTURE.assignment);
    expect(registry.listing).toBe(answered);
    const plain = fakeStationRegistry();
    expect(plain.listing).toBe(STATIONS_FIXTURE);
    expect((await plain.addStation("tok", { name: "Bench A" })).stations[0]).toEqual({ id: "st_1", name: "Bench A", camera_type: null, camera_roles: { ego: null, wrist_left: null, wrist_right: null }, problems: [] });
  });
});
