// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The calls about the calibration files that follow the camera roles: the dry run of a change, and confirming an unstamped lens file. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { SettingsHttpError, SettingsParseError, fetchOperatorSettings, saveOperatorSettings } from "./settingsApi";
import { ASSIGNMENT_LISTING_FIXTURE, OPERATOR_SETTINGS_FIXTURE } from "./settingsTestDoubles";
import { confirmLensFiles, previewCameraRoles, previewStationInUse } from "./stationsApi";

afterEach(() => vi.unstubAllGlobals());

function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async () => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

const JSON_AUTH = { "content-type": "application/json", "X-Control-Token": "tok" };
const SWAPPED = { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" };

describe("the dry run of a change of camera roles", () => {
  it("names the station and every role with the control token, and returns the backend's sentences", async () => {
    const answer = { will: ["left_wrist_camera_intrinsics.json (camera 'cam_b') moves to right_wrist_camera_intrinsics.json"], refusal: null };
    const fn = stubFetch(200, answer);
    await expect(previewCameraRoles("tok", "st_1", SWAPPED)).resolves.toEqual(answer);
    expect(fn).toHaveBeenLastCalledWith("/api/camera-roles/preview", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: JSON.stringify({ station: "st_1", camera_roles: SWAPPED }) });
  });

  it("names no station for the camera setup", async () => {
    const fn = stubFetch(200, { will: [], refusal: null });
    await previewCameraRoles("tok", null, SWAPPED);
    expect(JSON.parse((fn.mock.calls[0] as unknown as [string, RequestInit])[1].body as string)).toEqual({ station: null, camera_roles: SWAPPED });
  });

  it("returns a refusal as the backend wrote it", async () => {
    const refusal = "right_wrist_camera_intrinsics.json names no camera, so it cannot make way for the lens of 'cam_b'; confirm whose lens that file is on Settings, Station, or calibrate the lens of the camera now in its role, then save again";
    stubFetch(200, { will: [], refusal });
    await expect(previewCameraRoles("tok", null, SWAPPED)).resolves.toEqual({ will: [], refusal });
  });

  it("can be abandoned by its caller", async () => {
    const controller = new AbortController();
    vi.stubGlobal(
      "fetch",
      vi.fn((_url: string, init: RequestInit) => new Promise((_resolve, reject) => init.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError"))))),
    );
    const asked = previewCameraRoles("tok", null, SWAPPED, controller.signal);
    controller.abort();
    await expect(asked).rejects.toMatchObject({ name: "AbortError" });
  });

  it("surfaces the backend's reason when the request itself is refused, and rejects an answer of the wrong shape", async () => {
    stubFetch(403, { detail: "the control token is missing or wrong" });
    await expect(previewCameraRoles("tok", "st_1", SWAPPED)).rejects.toThrow(new SettingsHttpError("the control token is missing or wrong", 403));
    for (const body of [null, {}, { will: "nothing", refusal: null }, { will: [1], refusal: null }, { will: [], refusal: 7 }, { will: [] }]) {
      stubFetch(200, body);
      await expect(previewCameraRoles("tok", "st_1", SWAPPED)).rejects.toThrow(SettingsParseError);
    }
  });
});

describe("the dry run of putting a station in use", () => {
  it("names the station with selecting and no roles, with the control token, and returns the backend's sentences", async () => {
    const answer = { will: ["left_wrist_camera_intrinsics.json (camera 'cam_b') moves to right_wrist_camera_intrinsics.json"], refusal: null };
    const fn = stubFetch(200, answer);
    await expect(previewStationInUse("tok", "st_2")).resolves.toEqual(answer);
    expect(fn).toHaveBeenLastCalledWith("/api/camera-roles/preview", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: JSON.stringify({ station: "st_2", selecting: true }) });
  });

  it("names no station for putting none in use, which is also what deleting the station in use leaves", async () => {
    const fn = stubFetch(200, { will: [], refusal: null });
    await previewStationInUse("tok", null);
    expect(JSON.parse((fn.mock.calls[0] as unknown as [string, RequestInit])[1].body as string)).toEqual({ station: null, selecting: true });
  });

  it("surfaces a rejected token with its status, and rejects an answer of the wrong shape", async () => {
    stubFetch(403, { detail: "control token rejected" });
    await expect(previewStationInUse("tok", "st_2")).rejects.toMatchObject({ message: "control token rejected", status: 403 });
    stubFetch(200, { will: "nothing", refusal: null });
    await expect(previewStationInUse("tok", "st_2")).rejects.toThrow(SettingsParseError);
  });
});

describe("confirming a file that names no camera", () => {
  it("names each file with the camera the page showed, with the control token, and returns the listing", async () => {
    const fn = stubFetch(200, ASSIGNMENT_LISTING_FIXTURE);
    await expect(confirmLensFiles("tok", [{ file: "left_wrist_camera_intrinsics.json", camera: "cam_b" }])).resolves.toEqual(ASSIGNMENT_LISTING_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/camera-roles/confirm-lens", {
      signal: expect.any(AbortSignal),
      method: "POST",
      headers: JSON_AUTH,
      body: JSON.stringify({ files: [{ file: "left_wrist_camera_intrinsics.json", camera: "cam_b" }] }),
    });
  });

  it("sends the file and the camera of each entry and nothing else of it", async () => {
    const fn = stubFetch(200, ASSIGNMENT_LISTING_FIXTURE);
    const entry = { file: "left_wrist_camera_intrinsics.json", role: "wrist_left", camera: "cam_b", ask: "Confirming says" };
    await confirmLensFiles("tok", [entry]);
    expect(JSON.parse((fn.mock.calls[0] as unknown as [string, RequestInit])[1].body as string)).toEqual({ files: [{ file: "left_wrist_camera_intrinsics.json", camera: "cam_b" }] });
  });

  it("surfaces the backend's refusal", async () => {
    stubFetch(400, { detail: "finish or discard the current take before changing the station in use" });
    await expect(confirmLensFiles("tok", [{ file: "left_wrist_camera_intrinsics.json", camera: "cam_b" }])).rejects.toThrow(new SettingsHttpError("finish or discard the current take before changing the station in use", 400));
  });
});

describe("a refused save of the operator settings", () => {
  it("keeps the status it was refused with, so that a change the backend could not finish can be told from a refusal", async () => {
    stubFetch(503, { detail: "the lens files were being moved" });
    await expect(saveOperatorSettings("tok", { camera_roles: SWAPPED })).rejects.toMatchObject({ message: "the lens files were being moved", status: 503 });
    stubFetch(400, { detail: "no" });
    await expect(saveOperatorSettings("tok", { camera_roles: SWAPPED })).rejects.toMatchObject({ message: "no", status: 400 });
  });
});

describe("the camera setup's port labels and what a save of it moved", () => {
  it("reads the labels and the moved files where the backend sends them, and tolerates a backend that sends neither", async () => {
    const sent = { ...OPERATOR_SETTINGS_FIXTURE, camera_labels: { cam_a: "J1" }, moved: ["left_wrist_camera_intrinsics.json (camera 'cam_b') moved to right_wrist_camera_intrinsics.json"] };
    stubFetch(200, sent);
    await expect(saveOperatorSettings("tok", { camera_labels: { cam_a: "J1", cam_b: null } })).resolves.toEqual(sent);
    stubFetch(200, OPERATOR_SETTINGS_FIXTURE);
    await expect(fetchOperatorSettings()).resolves.toEqual(OPERATOR_SETTINGS_FIXTURE);
  });

  it("sends a label change as given, a removed label as null", async () => {
    const fn = stubFetch(200, OPERATOR_SETTINGS_FIXTURE);
    await saveOperatorSettings("tok", { camera_labels: { cam_a: "J1", cam_b: null } });
    expect(JSON.parse((fn.mock.calls[0] as unknown as [string, RequestInit])[1].body as string)).toEqual({ camera_labels: { cam_a: "J1", cam_b: null } });
  });

  it("rejects labels or moved files of the wrong shape", async () => {
    for (const body of [{ ...OPERATOR_SETTINGS_FIXTURE, camera_labels: ["J1"] }, { ...OPERATOR_SETTINGS_FIXTURE, camera_labels: "J1" }, { ...OPERATOR_SETTINGS_FIXTURE, moved: "nothing" }]) {
      stubFetch(200, body);
      await expect(fetchOperatorSettings()).rejects.toThrow(SettingsParseError);
    }
  });
});
