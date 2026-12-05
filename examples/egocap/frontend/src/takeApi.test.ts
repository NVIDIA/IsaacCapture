// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The take calls: what each sends, how long it may take, the backend's own reason on a refusal, and a body of the wrong shape. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { CHANGE_TIMEOUT_MS, NO_ANSWER, READ_TIMEOUT_MS } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";
import { TAKE_VIEWS, cancelCopy, fetchCopy, fetchTake, fetchTakeFrame, fetchTakes, parseCopyOverview, parseTakeDescription, parseTakeFrame, parseTakeListing, startCopy, type CopyRequest, type TakeFrameRequest } from "./takeApi";
import {
  BROWSING_OFF_FIXTURE,
  COPY_DONE_FIXTURE,
  COPY_IDLE_FIXTURE,
  COPY_OPTIONS_FIXTURE,
  COPY_RUNNING_FIXTURE,
  CORRECTED_FRAME_FIXTURE,
  DEFAULT_GEOMETRY_FIXTURE,
  TAKE_DESCRIPTION_FIXTURE,
  TAKE_FRAME_FIXTURE,
  TAKE_NAME,
  TAKE_ROOT_FIXTURE,
  TAKE_SESSION,
  TAKE_SESSION_FIXTURE,
} from "./takeTestDoubles";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async (_url: string, _init?: RequestInit) => new Response(typeof body === "string" ? body : JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

/** A backend that accepts every request and never answers; the request ends only by being aborted. */
function stubSilentFetch() {
  const fn = vi.fn((_url: string, init?: RequestInit) => new Promise<Response>((_resolve, reject) => init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")))));
  vi.stubGlobal("fetch", fn);
  return fn;
}

const ROOT = "/api/calibration/rectification";
const READ = { signal: expect.any(AbortSignal), headers: { "X-Control-Token": "tok" } };
/** What a request with a body is sent with: the credential, the JSON type and the body. */
const sent = (body: unknown) => ({ method: "POST", signal: expect.any(AbortSignal), headers: { "content-type": "application/json", "X-Control-Token": "tok" }, body: JSON.stringify(body) });
const FRAME_REQUEST: TakeFrameRequest = { take: TAKE_NAME, camera: "head_cam", role: "ego", frame: 12, views: [...TAKE_VIEWS], max_side: 480, geometry: DEFAULT_GEOMETRY_FIXTURE };
const COPY_REQUEST: CopyRequest = { take: TAKE_NAME, cameras: { head_cam: "ego" }, geometry: DEFAULT_GEOMETRY_FIXTURE, encoder: "ffmpeg_h264", quality: 12 };
const OVERVIEW = { job: COPY_IDLE_FIXTURE, options: COPY_OPTIONS_FIXTURE };

describe("what each take call sends and reads", () => {
  it("lists the folders under a path of the recording output, the path spelled so that any name survives the address", async () => {
    const fetchFn = stubFetch(200, TAKE_SESSION_FIXTURE);
    expect(await fetchTakes("tok", TAKE_SESSION)).toEqual(TAKE_SESSION_FIXTURE);
    expect(fetchFn).toHaveBeenCalledWith(`${ROOT}/takes?path=${TAKE_SESSION}`, READ);
    stubFetch(200, TAKE_ROOT_FIXTURE);
    expect(await fetchTakes("tok", "")).toEqual(TAKE_ROOT_FIXTURE);
    const spaced = stubFetch(200, { path: "a studio/day 1&2", entries: [] });
    await fetchTakes("tok", "a studio/day 1&2");
    expect(spaced.mock.calls[0][0]).toBe(`${ROOT}/takes?path=a%20studio%2Fday%201%262`);
  });

  it("reads what a take holds", async () => {
    const fetchFn = stubFetch(200, TAKE_DESCRIPTION_FIXTURE);
    expect(await fetchTake("tok", TAKE_NAME)).toEqual(TAKE_DESCRIPTION_FIXTURE);
    expect(fetchFn).toHaveBeenCalledWith(`${ROOT}/take?take=${encodeURIComponent(TAKE_NAME)}`, READ);
    // A backend that states no lenses is read as one whose session holds none.
    const { lenses: _lenses, ...bare } = TAKE_DESCRIPTION_FIXTURE;
    stubFetch(200, bare);
    expect((await fetchTake("tok", TAKE_NAME)).lenses).toEqual({});
  });

  it("reads one frame with the views, the size and the stored framing asked for", async () => {
    const fetchFn = stubFetch(200, { ...TAKE_FRAME_FIXTURE, frame: 12 });
    expect((await fetchTakeFrame("tok", FRAME_REQUEST)).frame).toBe(12);
    expect(fetchFn).toHaveBeenCalledWith(`${ROOT}/take/frame`, sent(FRAME_REQUEST));
    stubFetch(200, CORRECTED_FRAME_FIXTURE);
    expect((await fetchTakeFrame("tok", FRAME_REQUEST)).views.corrected).toEqual(CORRECTED_FRAME_FIXTURE.views.corrected);
  });

  it("reads, starts and cancels the corrected copy, each answered with the job and what a copy can be asked for", async () => {
    const read = stubFetch(200, OVERVIEW);
    expect(await fetchCopy("tok")).toEqual(OVERVIEW);
    expect(read).toHaveBeenCalledWith(`${ROOT}/copy`, READ);
    const running = { job: COPY_RUNNING_FIXTURE, options: COPY_OPTIONS_FIXTURE };
    const started = stubFetch(200, running);
    expect(await startCopy("tok", COPY_REQUEST)).toEqual(running);
    expect(started).toHaveBeenCalledWith(`${ROOT}/copy`, sent(COPY_REQUEST));
    const cancelled = stubFetch(200, running);
    await cancelCopy("tok");
    expect(cancelled).toHaveBeenCalledWith(`${ROOT}/copy/cancel`, sent({}));
    stubFetch(200, { job: COPY_DONE_FIXTURE, options: COPY_OPTIONS_FIXTURE });
    expect((await fetchCopy("tok")).job.result?.cameras).toHaveLength(2);
  });
});

describe("a refusal, and a backend that does not answer", () => {
  it("carries the backend's own reason and the status it came with", async () => {
    stubFetch(404, { detail: "that folder is not in the recording output" });
    const refusal = await fetchTakes("tok", "nowhere").catch((error: unknown) => error);
    expect(refusal).toBeInstanceOf(SettingsHttpError);
    expect((refusal as SettingsHttpError).message).toBe("that folder is not in the recording output");
    expect((refusal as SettingsHttpError).status).toBe(404);
    stubFetch(409, { detail: "finish the take being recorded first" });
    await expect(startCopy("tok", COPY_REQUEST)).rejects.toThrow("finish the take being recorded first");
    stubFetch(400, { detail: "frame must be from 0 to 299: the take holds 300 frames" });
    await expect(fetchTakeFrame("tok", FRAME_REQUEST)).rejects.toThrow("frame must be from 0 to 299: the take holds 300 frames");
  });

  it("carries the one sentence of a station that left the browsing of its recordings switched off", async () => {
    for (const call of [() => fetchTakes("tok", ""), () => fetchTake("tok", TAKE_NAME), () => fetchTakeFrame("tok", FRAME_REQUEST), () => startCopy("tok", COPY_REQUEST)]) {
      stubFetch(403, { detail: BROWSING_OFF_FIXTURE });
      const refusal = await call().catch((error: unknown) => error);
      expect((refusal as SettingsHttpError).message).toBe(BROWSING_OFF_FIXTURE);
      expect((refusal as SettingsHttpError).status).toBe(403);
    }
    // The copy's state is still read there, and says the same.
    stubFetch(200, { ...OVERVIEW, browsing_off: BROWSING_OFF_FIXTURE });
    expect((await fetchCopy("tok")).browsing_off).toBe(BROWSING_OFF_FIXTURE);
    stubFetch(200, { ...OVERVIEW, browsing_off: null });
    expect((await fetchCopy("tok")).browsing_off).toBeNull();
  });

  it("falls back to the status when a refusal has no reason or is not JSON", async () => {
    stubFetch(500, "<html>upstream</html>");
    await expect(fetchCopy("tok")).rejects.toThrow("HTTP 500");
    stubFetch(503, { detail: ["not", "text"] });
    await expect(fetchTake("tok", TAKE_NAME)).rejects.toThrow("HTTP 503");
  });

  it("gives a read and a frame a read's bound and a start a change's bound", async () => {
    vi.useFakeTimers();
    stubSilentFetch();
    const listing = fetchTakes("tok", "").catch((error: unknown) => error);
    const frame = fetchTakeFrame("tok", FRAME_REQUEST).catch((error: unknown) => error);
    const start = startCopy("tok", COPY_REQUEST).catch((error: unknown) => error);
    let started = false;
    void start.then(() => (started = true));
    await vi.advanceTimersByTimeAsync(READ_TIMEOUT_MS);
    expect(((await listing) as Error).message).toBe(NO_ANSWER);
    expect(((await frame) as Error).message).toBe(NO_ANSWER);
    expect(started).toBe(false);
    await vi.advanceTimersByTimeAsync(CHANGE_TIMEOUT_MS - READ_TIMEOUT_MS);
    expect(((await start) as Error).message).toBe(NO_ANSWER);
  });

  it("leaves a request the caller abandoned as an abort, not as a backend that did not answer", async () => {
    stubSilentFetch();
    const controller = new AbortController();
    const frame = fetchTakeFrame("tok", FRAME_REQUEST, controller.signal).catch((error: unknown) => error);
    controller.abort();
    expect(((await frame) as Error).name).toBe("AbortError");
  });
});

describe("a body of the wrong shape", () => {
  it("refuses a listing without a path, or whose entries do not say which are takes", () => {
    expect(() => parseTakeListing({ entries: [] })).toThrow(SettingsParseError);
    expect(() => parseTakeListing({ path: "", entries: [{ name: "episode_0" }] })).toThrow("take listing is malformed");
    expect(() => parseTakeListing({ path: "", entries: "none" })).toThrow("take listing is malformed");
    expect(() => parseTakeListing(null)).toThrow("take listing is malformed");
    expect(parseTakeListing(TAKE_ROOT_FIXTURE)).toBe(TAKE_ROOT_FIXTURE);
  });

  it("reads what became of a listed take as words or nothing, and refuses anything else", () => {
    const listed = { path: "s", entries: [{ name: "episode_0", take: true, outcome: "flagged", mtime: 1 }, { name: "episode_1", take: true, outcome: null, mtime: 2 }] };
    expect(parseTakeListing(listed)).toBe(listed);
    expect(() => parseTakeListing({ path: "s", entries: [{ name: "episode_0", take: true, outcome: 3, mtime: 1 }] })).toThrow("take listing is malformed");
  });

  it("refuses a description without its take, its cameras or where a copy goes", () => {
    expect(() => parseTakeDescription({ ...TAKE_DESCRIPTION_FIXTURE, take: 3 })).toThrow("take description is malformed");
    expect(() => parseTakeDescription({ ...TAKE_DESCRIPTION_FIXTURE, cameras: [{ camera: "head_cam", frames: 3, recorded: "raw" }] })).toThrow("take description is malformed");
    expect(() => parseTakeDescription({ ...TAKE_DESCRIPTION_FIXTURE, cameras: [{ camera: "head_cam", recorded: "as_received" }] })).toThrow("take description is malformed");
    expect(() => parseTakeDescription({ ...TAKE_DESCRIPTION_FIXTURE, copy: { name: "x" } })).toThrow("take description is malformed");
    expect(() => parseTakeDescription({ ...TAKE_DESCRIPTION_FIXTURE, copy: null })).toThrow("take description is malformed");
    // A copy with no place has no name, and then says why; one that says neither is malformed.
    expect(() => parseTakeDescription({ ...TAKE_DESCRIPTION_FIXTURE, copy: { name: null, exists: false, problem: null } })).toThrow("take description is malformed");
    expect(() => parseTakeDescription({ ...TAKE_DESCRIPTION_FIXTURE, copy: { name: null, exists: false, problem: 3 } })).toThrow("take description is malformed");
  });

  it("reads why a take's copy has no place under the recording output, and a description that says nothing of it", () => {
    const why = "this take lies directly in the recording output and not in a session's folder, so there is no place beside a session for its copy; the rectify command can be told where to write one";
    expect(parseTakeDescription({ ...TAKE_DESCRIPTION_FIXTURE, copy: { name: null, exists: false, problem: why } }).copy).toEqual({ name: null, exists: false, problem: why });
    // An older backend states no problem: none is read.
    expect(parseTakeDescription({ ...TAKE_DESCRIPTION_FIXTURE, copy: { name: "s_rectified/episode_0", exists: true } }).copy).toEqual({ name: "s_rectified/episode_0", exists: true, problem: null });
  });

  it("refuses a frame that does not say where it lies, what is shown, or what each view is", () => {
    expect(() => parseTakeFrame({ ...TAKE_FRAME_FIXTURE, frame: "12" })).toThrow("take frame is malformed");
    expect(() => parseTakeFrame({ ...TAKE_FRAME_FIXTURE, headline: null })).toThrow("take frame is malformed");
    expect(() => parseTakeFrame({ ...TAKE_FRAME_FIXTURE, recorded: "raw" })).toThrow("take frame is malformed");
    expect(() => parseTakeFrame({ ...TAKE_FRAME_FIXTURE, views: null })).toThrow("take frame is malformed");
    expect(() => parseTakeFrame({ ...TAKE_FRAME_FIXTURE, views: { recorded: { jpeg: "AAAA" } } })).toThrow("take frame is malformed");
    expect(() => parseTakeFrame({ ...TAKE_FRAME_FIXTURE, views: { stored: { unavailable: 4 } } })).toThrow("take frame is malformed");
    // A reply with no view at all is sound: none was asked for that could be answered.
    expect(parseTakeFrame({ ...TAKE_FRAME_FIXTURE, views: {} }).views).toEqual({});
  });

  it("refuses a copy without a known state, without what a copy can be asked for, or done without its result", () => {
    expect(() => parseCopyOverview({ job: { state: "queued" }, options: COPY_OPTIONS_FIXTURE })).toThrow("corrected copy is malformed");
    expect(() => parseCopyOverview({ job: COPY_IDLE_FIXTURE })).toThrow("corrected copy is malformed");
    expect(() => parseCopyOverview({ job: COPY_IDLE_FIXTURE, options: { ...COPY_OPTIONS_FIXTURE, encoders: [{ quality: null }] } })).toThrow("corrected copy is malformed");
    expect(() => parseCopyOverview({ job: COPY_IDLE_FIXTURE, options: { ...COPY_OPTIONS_FIXTURE, geometry: { output_size_wh: [640] } } })).toThrow("corrected copy is malformed");
    expect(() => parseCopyOverview({ job: { ...COPY_DONE_FIXTURE, result: undefined }, options: COPY_OPTIONS_FIXTURE })).toThrow("corrected copy is malformed");
    expect(() => parseCopyOverview({ job: { ...COPY_DONE_FIXTURE, result: { copy: "x", cameras: [{}] } }, options: COPY_OPTIONS_FIXTURE })).toThrow("corrected copy is malformed");
    expect(parseCopyOverview(OVERVIEW)).toBe(OVERVIEW);
  });
});
