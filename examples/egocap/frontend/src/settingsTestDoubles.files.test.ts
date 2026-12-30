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
  UNNAMED_SHAPE_FIXTURE,
  notAskedAbout,
  recordedUnstamped,
  recordsUnstamped,
  stayedUnnamed,
  staysInTheWay,
  staysUnnamed,
  choiceNeeded,
  unconfirmedNote,
  unnamedQuestion,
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
      asks: [],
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
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: null, asks: [] });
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
    await expect(registry.previewRoles("tok", "st_1", roles)).resolves.toEqual({ will: [], refusal, asks: [] });
    await expect(registry.updateStation("tok", "st_1", { camera_roles: roles })).rejects.toThrow(new SettingsHttpError(refusal, 400));
    expect(registry.inUse()?.camera_roles).toEqual(leftEmpty.camera_roles);
  });

  it("asks about a file that names no camera under a role that changes hands, refuses the change until it is answered, leaves it as it is when answered 'stay', and records and moves it only when answered 'follow'", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    const roles = { ego: "cam_a", wrist_left: "cam_c", wrist_right: null };
    const old = "'cam_b' (port label 'J2')";
    const recorded = `${LEFT} names no camera: it is recorded as the lens of ${old}, which fills the left wrist role now`;
    expect(recordsUnstamped(LEFT, old, "wrist_left")).toBe(recorded);
    const question = `Was ${LEFT} made with ${old}, the camera in the left wrist role until now? Then let it follow that camera: it is recorded as that camera's lens and goes where the camera goes. If the cameras were only assigned the wrong way round and the file was right for the left wrist role all along, leave it where it is`;
    expect(unnamedQuestion(LEFT, old, "wrist_left")).toBe(question);
    const ask = { file: LEFT, role: "wrist_left", camera: "cam_b", kind: "lens", question };
    // Unanswered or answered "stay", the right wrist's lens cannot move onto the file: refused, still asking.
    const inTheWay = `${LEFT} names no camera and stays where it is, so the lens of 'cam_c' cannot move to its name; either answer that ${LEFT} was made with 'cam_b' and let it follow that camera, or confirm on Settings, Station whose lens it is, and then make this change`;
    expect(staysInTheWay(LEFT, "cam_c", "cam_b")).toBe(inTheWay);
    await expect(registry.previewRoles("tok", "st_1", roles)).resolves.toEqual({ will: [], refusal: inTheWay, asks: [{ ...ask, answer: "stay" }] });
    await expect(registry.previewRoles("tok", "st_1", roles, { [LEFT]: "stay" })).resolves.toMatchObject({ refusal: inTheWay });
    await expect(registry.updateStation("tok", "st_1", { camera_roles: roles })).rejects.toThrow(new SettingsHttpError(inTheWay, 400));
    // Answered "follow": recorded as the camera's that had the role, and then a stamped file like any other.
    await expect(registry.previewRoles("tok", "st_1", roles, { [LEFT]: "follow" })).resolves.toEqual({
      will: [recorded, `${LEFT} (camera 'cam_b', port label 'J2') is set aside in the calibration history: 'cam_b' fills no role`, `${RIGHT} (camera 'cam_c', port label 'J3') moves to ${LEFT}`],
      refusal: null,
      asks: [{ ...ask, answer: "follow" }],
    });
    // The dry run changed nothing: the file still waits.
    expect(registry.listing.assignment?.unconfirmed).toHaveLength(1);
    const saved = await registry.updateStation("tok", "st_1", { camera_roles: roles }, { [LEFT]: "follow" });
    expect(saved.assignment?.moved?.[0]).toBe(`${LEFT} named no camera: it was recorded as the lens of ${old}, which filled the left wrist role until this change`);
    expect(saved.assignment?.moved?.[0]).toBe(recordedUnstamped(LEFT, old, "wrist_left"));
    expect(saved.assignment?.unconfirmed).toEqual([]);
    // A role that loses its camera is a change of hands too, and is asked about: with no answer the change is
    // refused. Answered "stay", the file stays under the emptied role, which lists no file, so the sentence
    // promises no warning; the change is made and nothing is recorded.
    const cleared = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    const emptied = { ego: "cam_a", wrist_left: null, wrist_right: "cam_c" };
    const stays = `${LEFT} names no camera: it stays under the left wrist role, with no camera recorded in it`;
    expect(staysUnnamed(LEFT, "wrist_left", false)).toBe(stays);
    const unanswered = `${LEFT} names no camera, so it cannot be told which camera each belongs to. Choose for each whether it moves with the camera that had its role or stays where it is; the change is saved once that is chosen`;
    expect(choiceNeeded([LEFT])).toBe(unanswered);
    expect(choiceNeeded([LEFT, RIGHT])).toBe(unanswered.replace(`${LEFT} names`, `${LEFT} and ${RIGHT} name`));
    await expect(cleared.previewRoles("tok", "st_1", emptied)).resolves.toMatchObject({ will: [], refusal: unanswered, asks: [{ file: LEFT }] });
    await expect(cleared.updateStation("tok", "st_1", { camera_roles: emptied })).rejects.toThrow(new SettingsHttpError(unanswered, 400));
    await expect(cleared.previewRoles("tok", "st_1", emptied, { [LEFT]: "stay" })).resolves.toEqual({ will: [stays], refusal: null, asks: [{ ...ask, answer: "stay" }] });
    await expect(cleared.previewRoles("tok", "st_1", emptied, { [LEFT]: "follow" })).resolves.toMatchObject({ will: [recorded], refusal: null });
    const left = await cleared.updateStation("tok", "st_1", { camera_roles: emptied }, { [LEFT]: "stay" });
    expect(left.assignment?.moved).toEqual([`${LEFT} named no camera: it stayed under the left wrist role, with no camera recorded in it`]);
    expect(stayedUnnamed(LEFT, "wrist_left", false)).toBe(left.assignment?.moved?.[0]);
    // Given back to a camera, the file is listed again, still naming none.
    const back = await cleared.updateStation("tok", "st_1", { camera_roles: { wrist_left: "cam_b" } });
    expect(back.assignment?.unconfirmed?.map((entry) => [entry.file, entry.camera])).toEqual([[LEFT, "cam_b"]]);
  });

  it("asks about a head position file that names no camera when the head role changes hands: it stays where it is, or is recorded and then said to stay for its camera", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_HEAD_FILES_FIXTURE });
    expect(registry.listing.assignment?.unconfirmed).toEqual([
      { file: HEAD_POSITION, role: "ego", camera: "cam_a", ask: `Confirming says that ${HEAD_POSITION} was made with the camera now in the head role. If unsure, run the headset calibration again instead`, kind: "head_position" },
    ]);
    expect(registry.listing.assignment?.lens_notes).toEqual([`${HEAD_POSITION} names no camera; confirm on Settings, Station that it is where the camera in the head role sits on the headset, or run the headset calibration again`]);
    expect(unconfirmedNote(HEAD_POSITION)).toBe(registry.listing.assignment?.lens_notes[0]);
    const roles = { ego: "cam_b", wrist_left: null, wrist_right: "cam_c" };
    const moves = ["head_camera_intrinsics.json (camera 'cam_a', port label 'J1') is set aside in the calibration history: 'cam_a' fills no role", `${LEFT} (camera 'cam_b', port label 'J2') moves to head_camera_intrinsics.json`];
    await expect(registry.previewRoles("tok", "st_1", roles)).resolves.toMatchObject({ will: [], refusal: choiceNeeded([HEAD_POSITION]) });
    const stayed = await registry.previewRoles("tok", "st_1", roles, { [HEAD_POSITION]: "stay" });
    expect(stayed.will).toEqual([`${HEAD_POSITION} names no camera: it stays where it is, with no camera recorded in it, and keeps its warning`, ...moves]);
    expect(stayed.asks).toEqual([
      {
        file: HEAD_POSITION,
        role: "ego",
        camera: "cam_a",
        kind: "head_position",
        answer: "stay",
        question: `Was ${HEAD_POSITION} made with 'cam_a' (port label 'J1'), the camera in the head role until now? Then let it follow that camera: it is recorded as where that camera sits on the headset, and takes are held until the headset calibration is run again for the new head camera. If the cameras were only assigned the wrong way round and the file was right for the head role all along, leave it as it is`,
      },
    ]);
    const { will } = await registry.previewRoles("tok", "st_1", roles, { [HEAD_POSITION]: "follow" });
    expect(will).toEqual([
      `${HEAD_POSITION} names no camera: it is recorded as the head position of 'cam_a' (port label 'J1'), which fills the head role now`,
      ...moves,
      `${HEAD_POSITION} stays: it is where camera 'cam_a' sits on the headset. Run the headset calibration again for 'cam_b' (port label 'J2') before recording`,
    ]);
    // With no new head camera nothing is held for one, and the question does not say so.
    const none = await registry.previewRoles("tok", "st_1", { ego: null });
    expect(none.asks?.[0].question).toBe(unnamedQuestion(HEAD_POSITION, "'cam_a' (port label 'J1')", "ego", false));
    expect(none.asks?.[0].question).not.toContain("takes are held");
    // Confirmed instead, it is stamped for the camera named with it and no longer waits.
    const answered = await registry.confirmLens("tok", [{ file: HEAD_POSITION, camera: "cam_a" }]);
    expect(answered.assignment).toMatchObject({ unconfirmed: [], moved: [`${HEAD_POSITION} is confirmed as the head position of camera 'cam_a' (port label 'J1')`] });
  });

  it("models the wrist swap over two files that name no camera as a harness shows it: the question with 'stay', the same with 'follow', and the listing after each save", async () => {
    const stay = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRISTS_FILES_FIXTURE });
    const asked = await stay.previewRoles("tok", "st_1", SWAPPED);
    expect(asked.asks?.map((ask) => [ask.file, ask.camera])).toEqual([
      [LEFT, "cam_b"],
      [RIGHT, "cam_c"],
    ]);
    expect(asked).toMatchObject({ refusal: choiceNeeded([LEFT, RIGHT]), will: [] });
    const stays = { [LEFT]: "stay", [RIGHT]: "stay" } as const;
    await expect(stay.previewRoles("tok", "st_1", SWAPPED, stays)).resolves.toMatchObject({ refusal: null, will: [staysUnnamed(LEFT, "wrist_left"), staysUnnamed(RIGHT, "wrist_right")] });
    // Saved with both answered to stay: the roles are exchanged, no file changed, and both still wait under their names.
    const stayed = await stay.updateStation("tok", "st_1", { camera_roles: SWAPPED }, stays);
    expect(stayed.assignment?.moved).toEqual([stayedUnnamed(LEFT, "wrist_left"), stayedUnnamed(RIGHT, "wrist_right")]);
    expect(stayed.assignment?.unconfirmed?.map((entry) => [entry.file, entry.camera])).toEqual([
      [LEFT, "cam_c"],
      [RIGHT, "cam_b"],
    ]);
    expect(stayed.assignment?.lens_notes).toEqual([unconfirmedNote(LEFT), unconfirmedNote(RIGHT)]);
    // With "follow" for both: each is recorded as its old camera's, and the two exchange names.
    const follow = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRISTS_FILES_FIXTURE });
    const answers = { [LEFT]: "follow", [RIGHT]: "follow" } as const;
    const B = "'cam_b' (port label 'J2')";
    const C = "'cam_c' (port label 'J3')";
    await expect(follow.previewRoles("tok", "st_1", SWAPPED, answers)).resolves.toMatchObject({
      refusal: null,
      will: [recordsUnstamped(LEFT, B, "wrist_left"), recordsUnstamped(RIGHT, C, "wrist_right"), `${LEFT} (camera 'cam_b', port label 'J2') moves to ${RIGHT}`, `${RIGHT} (camera 'cam_c', port label 'J3') moves to ${LEFT}`],
      asks: [{ answer: "follow" }, { answer: "follow" }],
    });
    // The answers also come as on the wire, beside the station's fields.
    const followed = await follow.updateStation("tok", "st_1", { camera_roles: SWAPPED, unnamed: answers });
    expect(followed.assignment?.moved?.slice(0, 2)).toEqual([recordedUnstamped(LEFT, B, "wrist_left"), recordedUnstamped(RIGHT, C, "wrist_right")]);
    expect(followed.assignment).toMatchObject({ unconfirmed: [], lens_notes: [] });
    expect(follow.inUse()).not.toHaveProperty("unnamed");
    // One file following onto the name of the other, which stays, is refused.
    const one = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRISTS_FILES_FIXTURE });
    await expect(one.previewRoles("tok", "st_1", SWAPPED, { [LEFT]: "follow" })).resolves.toMatchObject({ will: [], refusal: staysInTheWay(RIGHT, "cam_b", "cam_c") });
  });

  it("refuses an answer for a file the change does not ask about, and answers of another shape, in the dry run and in every change, changing nothing", async () => {
    const crossed: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: SWAPPED, problems: [] };
    const registry = fakeStationRegistry({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, crossed] }, { files: UNSTAMPED_WRIST_FILES_FIXTURE });
    const notAsked = new SettingsHttpError(`${RIGHT} is not asked about by this change, so the answer given for it does not apply; nothing was changed. Look again at what the change does`, 400);
    expect(notAskedAbout(RIGHT)).toBe(notAsked.message);
    // The right wrist's file names its camera; either word for it is refused.
    await expect(registry.previewRoles("tok", "st_1", SWAPPED, { [RIGHT]: "follow" })).rejects.toThrow(notAsked);
    await expect(registry.previewRoles("tok", "st_1", SWAPPED, { [RIGHT]: "stay" })).rejects.toThrow(notAsked);
    await expect(registry.previewSelect("tok", "st_2", { [RIGHT]: "follow" })).rejects.toThrow(notAsked);
    await expect(registry.updateStation("tok", "st_1", { camera_roles: SWAPPED }, { [RIGHT]: "follow" })).rejects.toThrow(notAsked);
    await expect(registry.selectStation("tok", "st_2", { [RIGHT]: "follow" })).rejects.toThrow(notAsked);
    // A change that leaves the roles in effect alone asks nothing: a station not in use, a name.
    await expect(registry.updateStation("tok", "st_2", { camera_roles: { wrist_left: null } }, { [LEFT]: "follow" })).rejects.toThrow(new SettingsHttpError(notAskedAbout(LEFT), 400));
    await expect(registry.previewRoles("tok", "st_2", { wrist_left: null }, { [LEFT]: "follow" })).rejects.toThrow(new SettingsHttpError(notAskedAbout(LEFT), 400));
    await expect(registry.selectStation("tok", "st_2", { "notes.txt": "follow" })).rejects.toThrow(new SettingsHttpError(notAskedAbout("that file"), 400));
    await expect(registry.previewSelect("tok", "st_2", { [LEFT]: "maybe" } as never)).rejects.toThrow(new SettingsHttpError(UNNAMED_SHAPE_FIXTURE, 400));
    expect(registry.listing.selected).toBe("st_1");
    expect(registry.inUse()?.camera_roles).toEqual(ASSIGNED_STATION_FIXTURE.camera_roles);
    expect(registry.listing.stations[1].camera_roles).toEqual(SWAPPED);
    // The Camera setup's save takes the answers in its change, as on the wire.
    const setup = fakeStationRegistry({ ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null }, { files: UNSTAMPED_WRISTS_FILES_FIXTURE, setup: { camera_roles: ASSIGNED_STATION_FIXTURE.camera_roles } });
    const saved = await setup.saveOperator("tok", { camera_roles: SWAPPED, unnamed: { [LEFT]: "follow", [RIGHT]: "follow" } });
    expect(saved.moved?.[0]).toBe(recordedUnstamped(LEFT, "'cam_b'", "wrist_left"));
    expect(saved).not.toHaveProperty("unnamed");
    await expect(setup.saveOperator("tok", { camera_roles: SWAPPED, unnamed: { [LEFT]: "follow" } })).rejects.toThrow(new SettingsHttpError(notAskedAbout(LEFT), 400));
  });

  it("does not take a change that only leaves files as they are for a move to interrupt", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: UNSTAMPED_WRISTS_FILES_FIXTURE });
    registry.interruptNextMove();
    // Nothing is written where each file is answered to stay, so there is no move to stop half-way.
    await expect(registry.updateStation("tok", "st_1", { camera_roles: SWAPPED }, { [LEFT]: "stay", [RIGHT]: "stay" })).resolves.toMatchObject({ assignment: { half_done: null } });
    // The next change that writes a file is the one that stops.
    await expect(registry.updateStation("tok", "st_1", { camera_roles: ASSIGNED_STATION_FIXTURE.camera_roles }, { [LEFT]: "follow", [RIGHT]: "follow" })).rejects.toMatchObject({ status: 503 });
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
      asks: [],
    });
    await registry.confirmLens("tok", [{ file: LEFT, camera: "cam_b" }]);
    await expect(registry.previewRoles("tok", "st_1", roles)).resolves.toEqual({
      will: [`${RIGHT} (camera 'cam_b', port label 'J2') is set aside in the calibration history: 'cam_b' has its lens under ${LEFT}`],
      refusal: null,
      asks: [],
    });
  });

  it("answers the dry run of putting another station in use, or none, with what its roles would do, and changes nothing by it", async () => {
    const crossed: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: SWAPPED, problems: [] };
    const two: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, crossed] };
    const registry = fakeStationRegistry(two, { files: STAMPED_FILES_FIXTURE });
    // The station that would be in use states no label, so the cameras are named by their stream ids alone.
    await expect(registry.previewSelect("tok", "st_2")).resolves.toEqual({ will: [`${LEFT} (camera 'cam_b') moves to ${RIGHT}`, `${RIGHT} (camera 'cam_c') moves to ${LEFT}`], refusal: null, asks: [] });
    // No station: the Camera setup's roles come into effect, here none, so every file stays under its emptied role.
    await expect(registry.previewSelect("tok", null)).resolves.toEqual({ will: [], refusal: null, asks: [] });
    await expect(registry.previewSelect("tok", "st_1")).resolves.toEqual({ will: [], refusal: null, asks: [] });
    expect(registry.listing.selected).toBe("st_1");
    await expect(registry.previewSelect("tok", "st_9")).rejects.toThrow(SettingsHttpError);
    // A registry without files says of every change that nothing moves.
    await expect(fakeStationRegistry(two).previewSelect("tok", "st_2")).resolves.toEqual({ will: [], refusal: null, asks: [] });
  });

  it("leaves a move half-done when told to: a 503, the roles as they were, every other change refused, until a start finishes it", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE, { files: STAMPED_FILES_FIXTURE });
    registry.interruptNextMove();
    await expect(registry.updateStation("tok", "st_1", { camera_roles: SWAPPED })).rejects.toMatchObject({ message: HALF_DONE_FIXTURE, status: 503 });
    expect(registry.inUse()?.camera_roles).toEqual(ASSIGNED_STATION_FIXTURE.camera_roles);
    expect(registry.listing.assignment?.half_done).toBe(HALF_DONE_FIXTURE);
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: HALF_DONE_FIXTURE, asks: [] });
    await expect(registry.previewSelect("tok", null)).resolves.toEqual({ will: [], refusal: HALF_DONE_FIXTURE, asks: [] });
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
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: null, asks: [] });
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
      asks: [],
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
    await expect(bare.previewRoles("tok", "st_1", SWAPPED, { [LEFT]: "follow" })).resolves.toMatchObject({
      will: [`${LEFT} names no camera: it is recorded as the lens of 'cam_b', which fills the left wrist role now`, `${LEFT} (camera 'cam_b') moves to ${RIGHT}`, `${RIGHT} (camera 'cam_c', port label 'J3') moves to ${LEFT}`],
      refusal: null,
    });
    expect((await bare.confirmLens("tok", [{ file: LEFT, camera: "cam_b" }])).assignment?.moved).toEqual([`${LEFT} is confirmed as the lens of camera 'cam_b'`]);
    const swapped = await bare.updateStation("tok", "st_1", { camera_roles: SWAPPED });
    expect(swapped.assignment?.moved).toEqual([`${LEFT} (camera 'cam_b') moved to ${RIGHT}`, `${RIGHT} (camera 'cam_c', port label 'J3') moved to ${LEFT}`]);
  });

  it("answers as it always did when it is given no files", async () => {
    const registry = fakeStationRegistry(ASSIGNMENT_LISTING_FIXTURE);
    await expect(registry.previewRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: null, asks: [] });
    const answered = await registry.updateStation("tok", "st_1", { camera_roles: SWAPPED });
    expect(answered.assignment).toBe(ASSIGNMENT_LISTING_FIXTURE.assignment);
    expect(registry.listing).toBe(answered);
    const plain = fakeStationRegistry();
    expect(plain.listing).toBe(STATIONS_FIXTURE);
    expect((await plain.addStation("tok", { name: "Bench A" })).stations[0]).toEqual({ id: "st_1", name: "Bench A", camera_type: null, camera_roles: { ego: null, wrist_left: null, wrist_right: null }, problems: [] });
  });
});
