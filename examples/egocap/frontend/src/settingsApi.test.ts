// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The settings fetch: the happy path, the backend's own error detail, and a body of the wrong shape. */
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  fetchSettings,
  fetchTaskFile,
  fetchTaskFiles,
  fetchOperatorSettings,
  importTaskFile,
  parseSettings,
  removeTaskFile,
  saveOperatorSettings,
  SettingsHttpError,
  SettingsParseError,
} from "./settingsApi";
import { SETTINGS_FIXTURE } from "./settingsTestDoubles";

afterEach(() => vi.unstubAllGlobals());

function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async () => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

describe("fetchSettings", () => {
  it("asks the backend once and returns the parsed body", async () => {
    const fn = stubFetch(200, SETTINGS_FIXTURE);
    await expect(fetchSettings(undefined, "tok")).resolves.toEqual(SETTINGS_FIXTURE);
    expect(fn).toHaveBeenCalledTimes(1);
    expect(fn).toHaveBeenCalledWith("/api/settings", { signal: undefined, headers: { "X-Control-Token": "tok" } });
  });

  it("surfaces the backend's detail when it is not ready", async () => {
    stubFetch(503, { detail: "settings are not resolved yet" });
    await expect(fetchSettings()).rejects.toThrow(new SettingsHttpError("settings are not resolved yet"));
  });

  it("falls back to the status code when the error body is not JSON", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("gateway down", { status: 502 })));
    await expect(fetchSettings()).rejects.toThrow(new SettingsHttpError("HTTP 502"));
  });
});

describe("parseSettings", () => {
  it("rejects a non-object body and a body missing a group", () => {
    expect(() => parseSettings(null)).toThrow(SettingsParseError);
    expect(() => parseSettings("x")).toThrow(SettingsParseError);
    const { origins: _dropped, ...withoutOrigins } = SETTINGS_FIXTURE;
    expect(() => parseSettings(withoutOrigins)).toThrow(new SettingsParseError("settings.origins is missing"));
  });
});

describe("task catalog calls", () => {
  it("imports browser content with the control token, and reads the listing back", async () => {
    const fn = stubFetch(200, { files: ["Kitchen.csv", "Mid.csv"], imported: ["Mid.csv"], file: { name: "Mid.csv", format: "mid_train_csv", tasks: [] } });
    const result = await importTaskFile("tok", { name: "Mid.csv", content: "a,b" });
    expect(result.imported).toEqual(["Mid.csv"]);
    expect(result.file.name).toBe("Mid.csv");
    const [url, init] = fn.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/task-files/import");
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("X-Control-Token")).toBe("tok");
    expect(JSON.parse(init.body as string)).toEqual({ name: "Mid.csv", content: "a,b" });
    await importTaskFile("tok", { name: "G.csv", content: "a,b" });
    expect(JSON.parse((fn.mock.calls[1] as unknown as [string, RequestInit])[1].body as string)).toEqual({ name: "G.csv", content: "a,b" });
  });

  it("removes an imported catalog with DELETE and the token in a header", async () => {
    const fn = stubFetch(200, { files: ["Kitchen.csv"], imported: [] });
    await expect(removeTaskFile("tok", "Mid.csv")).resolves.toEqual({ files: ["Kitchen.csv"], imported: [] });
    const [url, init] = fn.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/task-files/Mid.csv");
    expect(init.method).toBe("DELETE");
    expect(init.headers).toEqual({ "X-Control-Token": "tok" });
    expect(init.body).toBeUndefined();
  });

  const SAVED = {
    camera_type: "sensing_gmsl",
    camera_types: ["sensing_gmsl"],
    camera_roles: { ego: null, wrist_left: null, wrist_right: null },
    roles: ["ego", "wrist_left", "wrist_right"],
    task_file: "Kitchen.csv",
    preselected_task: null,
    require_calibration: false,
  };

  it("saves only the operator-setting fields it is given", async () => {
    const fn = stubFetch(200, SAVED);
    await saveOperatorSettings("tok", { task_file: "Kitchen.csv" });
    const [, init] = fn.mock.calls[0] as unknown as [string, RequestInit];
    expect(init.method).toBe("PUT");
    expect(new Headers(init.headers).get("X-Control-Token")).toBe("tok");
    expect(JSON.parse(init.body as string)).toEqual({ task_file: "Kitchen.csv" });
  });

  it("saves the switch for automatic time alignment, reads it as sent, and refuses one that is no switch", async () => {
    const fn = stubFetch(200, { ...SAVED, auto_align: false, auto_align_available: true });
    const saved = await saveOperatorSettings("tok", { auto_align: false });
    expect([saved.auto_align, saved.auto_align_available]).toEqual([false, true]);
    const [, init] = fn.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(init.body as string)).toEqual({ auto_align: false });
    // A backend with no such switch sends none, and always aligns.
    stubFetch(200, SAVED);
    expect((await fetchOperatorSettings()).auto_align).toBeUndefined();
    stubFetch(200, { ...SAVED, auto_align: "off" });
    await expect(fetchOperatorSettings()).rejects.toThrow(SettingsParseError);
  });

  it("saves the camera setup and the calibration requirement as operator settings", async () => {
    const fn = stubFetch(200, { ...SAVED, require_calibration: true });
    const saved = await saveOperatorSettings("tok", { camera_type: "sensing_gmsl", camera_roles: { wrist_left: "cam_left" }, require_calibration: true });
    expect(saved.require_calibration).toBe(true);
    const [, init] = fn.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(init.body as string)).toEqual({ camera_type: "sensing_gmsl", camera_roles: { wrist_left: "cam_left" }, require_calibration: true });
  });

  it("marks a failed save as a move left half-done only when the answer's body says so", async () => {
    stubFetch(503, { detail: "could not save operator settings" });
    await expect(saveOperatorSettings("tok", { camera_roles: { wrist_left: "cam_left" } })).rejects.toMatchObject({ status: 503, halfDone: false });
    stubFetch(503, { detail: "the move is not finished", half_done: true });
    await expect(saveOperatorSettings("tok", { camera_roles: { wrist_left: "cam_left" } })).rejects.toMatchObject({ message: "the move is not finished", status: 503, halfDone: true });
  });

  it("rejects operator settings that do not say whether calibration is required", async () => {
    const { require_calibration: _dropped, ...without } = SAVED;
    for (const body of [without, { ...SAVED, require_calibration: "yes" }]) {
      stubFetch(200, body);
      await expect(fetchOperatorSettings()).rejects.toThrow(SettingsParseError);
    }
  });

  it("rejects a malformed listing or catalog", async () => {
    stubFetch(200, { files: "nope" });
    await expect(fetchTaskFiles()).rejects.toThrow(SettingsParseError);
    stubFetch(200, { name: 3 });
    await expect(fetchTaskFile("Kitchen.csv")).rejects.toThrow(SettingsParseError);
  });
});
