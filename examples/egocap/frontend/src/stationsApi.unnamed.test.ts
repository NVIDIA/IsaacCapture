// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The operator's answers about files that name no camera on the wire: `unnamed` with a dry run and with every
 * change of the roles in effect, and the dry run's questions (`asks`). */
import { afterEach, describe, expect, it, vi } from "vitest";
import { REAL_SETTINGS_BACKEND } from "./SettingsPanel";
import { SettingsParseError, saveOperatorSettings } from "./settingsApi";
import { ASSIGNMENT_LISTING_FIXTURE, OPERATOR_SETTINGS_FIXTURE, unnamedQuestion } from "./settingsTestDoubles";
import { previewCameraRoles, previewStationInUse, selectStation, updateStation } from "./stationsApi";

afterEach(() => vi.unstubAllGlobals());

function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async () => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

/** The JSON body of the last request. */
const sent = (fn: ReturnType<typeof stubFetch>) => JSON.parse((fn.mock.calls[fn.mock.calls.length - 1] as unknown as [string, RequestInit])[1].body as string) as unknown;
const LEFT = "left_wrist_camera_intrinsics.json";
const SWAPPED = { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" };
const FOLLOW = { [LEFT]: "follow" } as const;
const ASK = { file: LEFT, role: "wrist_left", camera: "cam_b", kind: "lens", question: unnamedQuestion(LEFT, "'cam_b'", "wrist_left") };

describe("the dry run's questions", () => {
  it("are returned with the fields the page reads, without the answer the backend repeats", async () => {
    stubFetch(200, { will: [], refusal: null, asks: [{ ...ASK, answer: "stay" }] });
    await expect(previewCameraRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: null, asks: [ASK] });
    stubFetch(200, { will: [], refusal: null, asks: [{ ...ASK, kind: "head_position", answer: "follow" }] });
    await expect(previewStationInUse("tok", null)).resolves.toEqual({ will: [], refusal: null, asks: [{ ...ASK, kind: "head_position" }] });
  });

  it("are an empty list as sent, and absent from a backend that asks nothing", async () => {
    stubFetch(200, { will: [], refusal: null, asks: [] });
    await expect(previewCameraRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: null, asks: [] });
    stubFetch(200, { will: [], refusal: null });
    await expect(previewCameraRoles("tok", "st_1", SWAPPED)).resolves.toEqual({ will: [], refusal: null });
  });

  it("are refused as malformed when one lacks its file, role, camera or question, or when they are no list", async () => {
    const { question: _dropped, ...noQuestion } = ASK;
    for (const asks of ["none", [null], [noQuestion], [{ ...ASK, file: 7 }], [{ ...ASK, camera: null }]]) {
      stubFetch(200, { will: [], refusal: null, asks });
      await expect(previewStationInUse("tok", "st_2")).rejects.toThrow(SettingsParseError);
    }
  });
});

describe("the operator's answers", () => {
  it("go with the dry run of roles and of the station in use as `unnamed`, and are left out when there are none", async () => {
    const fn = stubFetch(200, { will: [], refusal: null, asks: [] });
    await previewCameraRoles("tok", "st_1", SWAPPED, undefined, FOLLOW);
    expect(sent(fn)).toEqual({ station: "st_1", camera_roles: SWAPPED, unnamed: FOLLOW });
    await previewStationInUse("tok", "st_2", undefined, FOLLOW);
    expect(sent(fn)).toEqual({ station: "st_2", selecting: true, unnamed: FOLLOW });
    await previewCameraRoles("tok", "st_1", SWAPPED, undefined, {});
    expect(sent(fn)).toEqual({ station: "st_1", camera_roles: SWAPPED });
    await previewStationInUse("tok", "st_2");
    expect(sent(fn)).toEqual({ station: "st_2", selecting: true });
  });

  it("go with a station's save beside its fields and with the station put in use, and are left out when there are none", async () => {
    const fn = stubFetch(200, ASSIGNMENT_LISTING_FIXTURE);
    await updateStation("tok", "st_1", { camera_roles: SWAPPED }, FOLLOW);
    expect(sent(fn)).toEqual({ camera_roles: SWAPPED, unnamed: FOLLOW });
    await updateStation("tok", "st_1", { camera_roles: SWAPPED });
    expect(sent(fn)).toEqual({ camera_roles: SWAPPED });
    await selectStation("tok", "st_2", FOLLOW);
    expect(sent(fn)).toEqual({ id: "st_2", unnamed: FOLLOW });
    await selectStation("tok", null);
    expect(sent(fn)).toEqual({ id: null });
  });

  it("go with the Camera setup's save beside its roles", async () => {
    const fn = stubFetch(200, OPERATOR_SETTINGS_FIXTURE);
    await saveOperatorSettings("tok", { camera_roles: SWAPPED, unnamed: FOLLOW });
    expect(sent(fn)).toEqual({ camera_roles: SWAPPED, unnamed: FOLLOW });
  });

  it("reach the wire through the dialog's own backend calls", async () => {
    const fn = stubFetch(200, { will: [], refusal: null, asks: [] });
    await REAL_SETTINGS_BACKEND.previewRoles?.("tok", null, SWAPPED, FOLLOW);
    expect(sent(fn)).toEqual({ station: null, camera_roles: SWAPPED, unnamed: FOLLOW });
    await REAL_SETTINGS_BACKEND.previewSelect?.("tok", "st_2", FOLLOW);
    expect(sent(fn)).toEqual({ station: "st_2", selecting: true, unnamed: FOLLOW });
    await REAL_SETTINGS_BACKEND.previewSelect?.("tok", "st_2");
    expect(sent(fn)).toEqual({ station: "st_2", selecting: true });
  });
});
