// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The gloves' calls: what each sends, the operator each names, the state it reads back, the backend's own sentence and state on a refusal, and a reply it cannot show. */
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  GLOVE_FILE_MAX_BYTES,
  GloveRefusal,
  cancelGloveCalibration,
  confirmGloveStep,
  copyGloveFiles,
  fetchGloveFiles,
  fetchGloves,
  loadCopyFolder,
  lookUpGloveFiles,
  namedByStation,
  parseGloves,
  saveCopyFolder,
  saveInBrowser,
  sendGloveFiles,
  startGloveCalibration,
} from "./glovesApi";
import { GLOVES_ELSEWHERE, GLOVES_LOADED, GLOVES_MISSING, KEPT, RUN_WAITING, STALE_STEP, TAKE_FIRST, withRun } from "./glovesTestDoubles";
import { SettingsParseError } from "./settingsApi";

afterEach(() => vi.unstubAllGlobals());

function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

/** The body of the one request a stub saw, as the backend would parse it. */
const sent = (fn: ReturnType<typeof stubFetch>) => JSON.parse(fn.mock.calls[0][1]?.body as string);

/** A state without one of its fields, as a backend that does not send it would reply. */
function without(field: string, state: object = GLOVES_MISSING): Record<string, unknown> {
  const { [field]: _dropped, ...rest } = state as Record<string, unknown>;
  return rest;
}

describe("reading the gloves' state", () => {
  it("carries the control token and the page's operator in every read, and names the calibration the page is showing when there is one", async () => {
    const fn = stubFetch(200, GLOVES_LOADED);
    await expect(fetchGloves("tok", "Alex")).resolves.toEqual(GLOVES_LOADED);
    expect(fn).toHaveBeenCalledWith("/api/gloves?operator=Alex", { signal: expect.any(AbortSignal), headers: { "X-Control-Token": "tok" } });
    await fetchGloves("tok", "Alex", undefined, null);
    expect(fn.mock.calls[1][0]).toBe("/api/gloves?operator=Alex");
    await fetchGloves("tok", "José & Kim", new AbortController().signal, "c 1/2");
    expect(fn.mock.calls[2][0]).toBe("/api/gloves?operator=Jos%C3%A9%20%26%20Kim&watch=c%201%2F2");
  });

  it("reads another operator's view as it is sent: whose it is, who capture runs for, and whether the files were found", async () => {
    stubFetch(200, GLOVES_ELSEWHERE);
    const state = await fetchGloves("tok", "Sam");
    expect([state.operator, state.in_use, state.current, state.found]).toEqual(["Sam", "Alex", false, true]);
    expect([state.expected, state.loaded]).toEqual([
      { left: "Sam_left.mcal", right: "Sam_right.mcal" },
      { left: "Alex_left.mcal", right: "Alex_right.mcal" },
    ]);
  });

  it("reads a calibration with every step the glove software has offered", async () => {
    stubFetch(200, withRun({}));
    const state = await fetchGloves("tok", "Alex");
    expect(state.calibration).toEqual(RUN_WAITING);
    expect(state.calibration?.offered.map((step) => step.title)).toEqual(["Flat hand", "Fist"]);
  });

  it("surfaces the backend's sentence with its status, or the status when it gave none", async () => {
    stubFetch(403, { detail: "control token rejected" });
    const refused = await fetchGloves("wrong", "Alex").catch((error: unknown) => error);
    expect(refused).toBeInstanceOf(GloveRefusal);
    expect([(refused as GloveRefusal).message, (refused as GloveRefusal).status, (refused as GloveRefusal).gloves]).toEqual(["control token rejected", 403, null]);
    vi.stubGlobal("fetch", vi.fn(async () => new Response("gateway down", { status: 502 })));
    await expect(fetchGloves("tok", "Alex")).rejects.toThrow(new GloveRefusal("HTTP 502", 502, null));
  });
});

describe("a step the station names in its own words", () => {
  const { step } = RUN_WAITING;

  it("is one whose name is another than the glove software's own", () => {
    if (step === null) throw new Error("the fixture waits at a step");
    expect(namedByStation({ ...step, title: "Touch your inner knuckle with your thumb", software_title: "Touch your knuckles with your thumb" })).toBe(true);
    // A step shown under the software's own name, and a step of a backend that does not send that name.
    expect(namedByStation({ ...step, software_title: step.title })).toBe(false);
    expect(namedByStation(step)).toBe(false);
  });

  it("reads back with both names", () => {
    if (step === null) throw new Error("the fixture waits at a step");
    const renamed = { ...step, title: "Touch your inner knuckle with your thumb", software_title: "Touch your knuckles with your thumb" };
    const read = parseGloves(withRun({ step: renamed, offered: [renamed] }));
    expect([read.calibration?.step?.title, read.calibration?.step?.software_title]).toEqual([renamed.title, renamed.software_title]);
  });
});

describe("a reply the page cannot show", () => {
  it("refuses a reply that lacks any one field of the state, the ones that say whose files are meant included", () => {
    const fields = Object.keys(GLOVES_MISSING).filter((field) => field !== "calibration");
    expect(fields).toEqual(expect.arrayContaining(["operator", "in_use", "current", "expected", "found", "loaded", "problem", "note", "hands", "waiting", "capture", "capture_running", "can_save"]));
    for (const field of fields) {
      expect(() => parseGloves(without(field)), field).toThrow(new SettingsParseError("glove status is malformed"));
    }
    expect(() => parseGloves(without("calibration"))).toThrow(new SettingsParseError("glove calibration is malformed"));
  });

  it("refuses a body that is no state, and a field in a form it does not show", () => {
    const misformed: Array<Record<string, unknown>> = [
      { uses_gloves: "yes" },
      { current: "yes" },
      { capture_running: null },
      { can_save: 1 },
      { operator: 7 },
      { in_use: ["Alex"] },
      { found: "yes" },
      { expected: { left: "Alex_left.mcal" } },
      { loaded: "Alex_left.mcal" },
      { problem: false },
      { note: 7 },
      { waiting: {} },
      { capture: true },
      { hands: null },
      { hands: { left: null } },
      { hands: { left: 7, right: null } },
    ];
    for (const malformed of [null, [], "text", ...misformed.map((field) => ({ ...GLOVES_MISSING, ...field }))]) {
      expect(() => parseGloves(malformed), JSON.stringify(malformed)).toThrow(new SettingsParseError("glove status is malformed"));
    }
  });

  it("refuses a calibration it could not show without guarding", () => {
    const runs = [
      { id: 7 },
      { ...RUN_WAITING, offered: "none" },
      { ...RUN_WAITING, offered: [{ token: "t" }] },
      { ...RUN_WAITING, step: { token: "t", side: "middle" } },
      { ...RUN_WAITING, active: "yes" },
      { ...RUN_WAITING, gloves: "left" },
      { ...RUN_WAITING, capture_back: "soon" },
      without("message", RUN_WAITING),
      without("capture_back", RUN_WAITING),
    ];
    for (const run of runs) {
      expect(() => parseGloves({ ...GLOVES_MISSING, calibration: run }), JSON.stringify(run)).toThrow(new SettingsParseError("glove calibration is malformed"));
    }
  });

  it("reads every field that may be null as null, and a sentence as it was sent", () => {
    const nobody = { ...GLOVES_MISSING, operator: null, in_use: null, current: false, expected: null, found: null, problem: null };
    expect(parseGloves(nobody)).toEqual(nobody);
    const kept = { ...GLOVES_LOADED, found: null, note: KEPT, hands: { left: null, right: "the right glove did not accept Alex_right.mcal" } };
    expect(parseGloves(kept)).toEqual(kept);
    expect(parseGloves(withRun({ step: null })).calibration?.step).toBeNull();
  });
});

describe("changing", () => {
  it("has an operator's files looked up, naming the operator", async () => {
    const fn = stubFetch(200, GLOVES_LOADED);
    await expect(lookUpGloveFiles("tok", "Alex")).resolves.toEqual(GLOVES_LOADED);
    const [url, init] = fn.mock.calls[0];
    expect([url, init?.method, init?.keepalive]).toEqual(["/api/gloves/operator", "POST", false]);
    expect(new Headers(init?.headers).get("X-Control-Token")).toBe("tok");
    expect(sent(fn)).toEqual({ operator: "Alex" });
  });

  it("sends the two files made with the glove software by hand, each with its name and its bytes in base64", async () => {
    const fn = stubFetch(200, GLOVES_LOADED);
    const left = new File([new Uint8Array([0, 255, 16, 128])], "anything.mcal");
    const right = new File(["right hand"], "C:\\exports\\other.mcal");
    await expect(sendGloveFiles("tok", "Alex", left, right)).resolves.toEqual(GLOVES_LOADED);
    const [url, init] = fn.mock.calls[0];
    expect([url, init?.method]).toEqual(["/api/gloves/files", "POST"]);
    expect(new Headers(init?.headers).get("X-Control-Token")).toBe("tok");
    expect(sent(fn)).toEqual({ operator: "Alex", left: { name: "anything.mcal", content: "AP8QgA==" }, right: { name: "C:\\exports\\other.mcal", content: btoa("right hand") } });
  });

  it("sends a file of the largest size the backend takes whole", async () => {
    const fn = stubFetch(200, GLOVES_LOADED);
    const whole = new File([new Uint8Array(GLOVE_FILE_MAX_BYTES).fill(7)], "left.mcal");
    await sendGloveFiles("tok", "Alex", whole, new File(["r"], "right.mcal"));
    const content: string = sent(fn).left.content;
    expect(content.length).toBe(Math.ceil(GLOVE_FILE_MAX_BYTES / 3) * 4);
    expect(atob(content).length).toBe(GLOVE_FILE_MAX_BYTES);
  });

  it("passes on the backend's sentence and state when the files are refused", async () => {
    stubFetch(400, { detail: TAKE_FIRST, gloves: GLOVES_MISSING });
    const refused = await sendGloveFiles("tok", "Alex", new File(["l"], "l.mcal"), new File(["r"], "r.mcal")).catch((error: unknown) => error);
    expect(refused).toBeInstanceOf(GloveRefusal);
    expect([(refused as GloveRefusal).message, (refused as GloveRefusal).gloves]).toEqual([TAKE_FIRST, GLOVES_MISSING]);
  });

  it("starts a calibration for an operator", async () => {
    const fn = stubFetch(200, withRun({ phase: "starting", step: null, offered: [] }));
    const state = await startGloveCalibration("tok", "Alex");
    expect(state.calibration?.phase).toBe("starting");
    expect([fn.mock.calls[0][0], sent(fn)]).toEqual(["/api/gloves/calibration", { operator: "Alex" }]);
  });

  it("confirms a step by the calibration's id and the step's token, and names the page's operator", async () => {
    const fn = stubFetch(200, withRun({}));
    await confirmGloveStep("tok", "Sam", "c1", "left-1");
    expect([fn.mock.calls[0][0], sent(fn)]).toEqual(["/api/gloves/calibration/confirm", { operator: "Sam", calibration: "c1", token: "left-1" }]);
  });

  it("cancels a calibration, naming the page's operator, in a request that outlives the page when the page is leaving", async () => {
    const fn = stubFetch(200, GLOVES_MISSING);
    await cancelGloveCalibration("tok", "Sam", "c1");
    await cancelGloveCalibration("tok", "Sam", "c1", true);
    expect(fn.mock.calls.map(([url, init]) => [url, init?.keepalive, JSON.parse(init?.body as string)])).toEqual([
      ["/api/gloves/calibration/cancel", false, { operator: "Sam", calibration: "c1" }],
      ["/api/gloves/calibration/cancel", true, { operator: "Sam", calibration: "c1" }],
    ]);
  });

  it("keeps the state a refusal carries beside its sentence, and does without one it cannot read", async () => {
    stubFetch(409, { detail: STALE_STEP, gloves: withRun({}) });
    const stale = (await confirmGloveStep("tok", "Alex", "c1", "left-0").catch((error: unknown) => error)) as GloveRefusal;
    expect([stale.message, stale.status]).toEqual([STALE_STEP, 409]);
    expect(stale.gloves?.calibration?.step?.token).toBe("left-1");
    // A state that lacks a field is no more shown beside a refusal than as a reply.
    stubFetch(409, { detail: TAKE_FIRST, gloves: without("in_use") });
    const unread = (await startGloveCalibration("tok", "Alex").catch((error: unknown) => error)) as GloveRefusal;
    expect([unread.message, unread.gloves]).toEqual([TAKE_FIRST, null]);
  });
});

describe("taking an operator's files out", () => {
  const NOTHING = "there is no whole glove calibration for Sam in this station's glove calibration folder, so there are no files to download or copy";
  const EXISTS = "a left file is for Alex already in that folder; nothing was replaced";

  /** Answer each hand's download from `files`, or with `refuse` for the hand it names. */
  function stubDownloads(files: Record<string, { name: unknown; content: unknown }>, refuse: { side: string; status: number; body: unknown } | null = null) {
    const fn = vi.fn(async (url: string, _init?: RequestInit) => {
      const side = new URL(url, "http://backend").pathname.split("/").pop() ?? "";
      if (refuse?.side === side) return new Response(JSON.stringify(refuse.body), { status: refuse.status });
      return new Response(JSON.stringify({ side, ...files[side] }), { status: 200 });
    });
    vi.stubGlobal("fetch", fn);
    return fn;
  }
  const PAIR = { left: { name: "Jos.e9-_left.mcal", content: "AP8QgA==" }, right: { name: "Jos.e9-_right.mcal", content: btoa("right hand") } };

  it("reads each hand's file by the operator and the hand alone, with the token, and gives the bytes as they are", async () => {
    const fn = stubDownloads(PAIR);
    const files = await fetchGloveFiles("tok", "José & Kim");
    expect(fn.mock.calls.map(([url]) => url)).toEqual(["/api/gloves/files/left?operator=Jos%C3%A9%20%26%20Kim", "/api/gloves/files/right?operator=Jos%C3%A9%20%26%20Kim"]);
    for (const [, init] of fn.mock.calls) expect([init?.method, init?.body, new Headers(init?.headers).get("X-Control-Token")]).toEqual([undefined, undefined, "tok"]);
    expect(files.map((file) => [file.side, file.name, Array.from(file.bytes)])).toEqual([
      ["left", "Jos.e9-_left.mcal", [0, 255, 16, 128]],
      ["right", "Jos.e9-_right.mcal", Array.from(new TextEncoder().encode("right hand"))],
    ]);
  });

  it("gives neither file when one hand's is refused, with the backend's sentence and state", async () => {
    stubDownloads(PAIR, { side: "right", status: 404, body: { detail: NOTHING, gloves: GLOVES_MISSING } });
    const refused = await fetchGloveFiles("tok", "Sam").catch((error: unknown) => error);
    expect(refused).toBeInstanceOf(GloveRefusal);
    expect([(refused as GloveRefusal).message, (refused as GloveRefusal).status, (refused as GloveRefusal).gloves, (refused as GloveRefusal).exists]).toEqual([NOTHING, 404, GLOVES_MISSING, []]);
  });

  it.each([
    ["a name that is a path", { name: "../Alex_left.mcal", content: "AAAA" }],
    ["a name with a folder in it", { name: "carry/Alex_left.mcal", content: "AAAA" }],
    ["a name that is no calibration file's", { name: "Alex_left.exe", content: "AAAA" }],
    ["no name", { name: null, content: "AAAA" }],
    ["no bytes", { name: "Alex_left.mcal", content: null }],
    ["bytes that are not base64", { name: "Alex_left.mcal", content: "not base64!" }],
  ])("refuses a downloaded file with %s", async (_what, left) => {
    stubDownloads({ ...PAIR, left });
    await expect(fetchGloveFiles("tok", "Alex")).rejects.toBeInstanceOf(SettingsParseError);
  });

  it("has the browser save a file under its name, from an address it gives up afterwards", () => {
    vi.useFakeTimers();
    const created = vi.fn((_blob: Blob) => "blob:made-up");
    const revoked = vi.fn();
    // This test environment's URL has neither function, so they are given to it for the length of the test.
    const address = URL as unknown as Record<string, unknown>;
    Object.assign(address, { createObjectURL: created, revokeObjectURL: revoked });
    const clicked: Array<[string, string, boolean]> = [];
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      clicked.push([this.getAttribute("href") ?? "", this.download, document.body.contains(this)]);
    });
    try {
      saveInBrowser({ side: "left", name: "Alex_left.mcal", bytes: new Uint8Array([0, 255, 16]) });
      expect(clicked).toEqual([["blob:made-up", "Alex_left.mcal", true]]);
      const blob = created.mock.calls[0][0];
      expect([blob.size, blob.type]).toEqual([3, "application/octet-stream"]);
      // Nothing of it stays in the page, and the address is given up only after the click was taken.
      expect(document.querySelector("a[download]")).toBeNull();
      expect(revoked).not.toHaveBeenCalled();
      vi.runAllTimers();
      expect(revoked).toHaveBeenCalledWith("blob:made-up");
    } finally {
      click.mockRestore();
      vi.useRealTimers();
      delete address.createObjectURL;
      delete address.revokeObjectURL;
    }
  });

  it("asks for a copy by the operator, the folder and whether to replace, and reads where the copies went", async () => {
    const fn = stubFetch(200, { folder: "/media/stick", left: "Alex_left.mcal", right: "Alex_right.mcal" });
    await expect(copyGloveFiles("tok", "Alex", "/media/link-to-stick", false)).resolves.toEqual({ folder: "/media/stick", left: "Alex_left.mcal", right: "Alex_right.mcal" });
    const [url, init] = fn.mock.calls[0];
    expect([url, init?.method, new Headers(init?.headers).get("X-Control-Token")]).toEqual(["/api/gloves/files/copy", "POST", "tok"]);
    expect(sent(fn)).toEqual({ operator: "Alex", folder: "/media/link-to-stick", replace: false });
    const again = stubFetch(200, { folder: "/media/stick", left: "Alex_left.mcal", right: "Alex_right.mcal" });
    await copyGloveFiles("tok", "Alex", "/media/stick", true);
    expect(sent(again).replace).toBe(true);
  });

  it("says whose files a copy found in the folder already, and takes only the two hands for that", async () => {
    stubFetch(409, { detail: EXISTS, gloves: GLOVES_LOADED, exists: ["left", "thumb", 7] });
    const refused = (await copyGloveFiles("tok", "Alex", "/media/stick", false).catch((error: unknown) => error)) as GloveRefusal;
    expect(refused).toBeInstanceOf(GloveRefusal);
    expect([refused.message, refused.status, refused.gloves, refused.exists]).toEqual([EXISTS, 409, GLOVES_LOADED, ["left"]]);
    stubFetch(409, { detail: TAKE_FIRST, exists: "left" });
    expect(((await copyGloveFiles("tok", "Alex", "/media/stick", false).catch((error: unknown) => error)) as GloveRefusal).exists).toEqual([]);
  });

  it("refuses a reply to a copy that does not say where the copies went", async () => {
    stubFetch(200, { left: "Alex_left.mcal", right: "Alex_right.mcal" });
    await expect(copyGloveFiles("tok", "Alex", "/media/stick", false)).rejects.toBeInstanceOf(SettingsParseError);
  });

  it("remembers the folder of a copy in this browser, and does without where the browser keeps nothing", () => {
    window.localStorage.clear();
    expect(loadCopyFolder()).toBe("");
    saveCopyFolder("/media/stick");
    expect([loadCopyFolder(), window.localStorage.getItem("egocap.gloveCopyFolder")]).toEqual(["/media/stick", "/media/stick"]);
    const blocked = () => {
      throw new Error("storage is blocked");
    };
    const get = vi.spyOn(Storage.prototype, "getItem").mockImplementation(blocked);
    const set = vi.spyOn(Storage.prototype, "setItem").mockImplementation(blocked);
    try {
      expect(loadCopyFolder()).toBe("");
      expect(() => saveCopyFolder("/srv/other")).not.toThrow();
    } finally {
      get.mockRestore();
      set.mockRestore();
    }
    window.localStorage.clear();
  });
});
