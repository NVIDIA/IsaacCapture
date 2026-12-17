// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** What the page tells the backend of its LiveKit preview: the request, and when it is and is not sent. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderHook } from "@testing-library/react";
import { SIGHT_REPORT_MS, reportLiveKitPreview, useLiveKitSightReports, type LiveKitSight } from "./livekitSightings";

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  Object.defineProperty(document, "hidden", { configurable: true, value: false });
});

/** Put the tab out of view or back in it, as the browser reports it. */
function hide(hidden: boolean): void {
  Object.defineProperty(document, "hidden", { configurable: true, value: hidden });
}

/** The hook over a recorded sender; `finish` ends the report that is on its way. */
function reporter(controlToken: string | null) {
  const sent: Array<{ token: string; streams: Record<string, LiveKitSight> }> = [];
  const pending: Array<() => void> = [];
  const report = vi.fn((token: string, streams: Record<string, LiveKitSight>) => {
    sent.push({ token, streams });
    return new Promise<void>((resolve) => pending.push(resolve));
  });
  const hook = renderHook(({ token }) => useLiveKitSightReports(token, report), { initialProps: { token: controlToken } });
  /** Let the report on its way be answered. */
  const finish = async () => {
    pending.splice(0).forEach((resolve) => resolve());
    await vi.advanceTimersByTimeAsync(0);
  };
  return { sent, finish, note: (name: string, sight: LiveKitSight | null) => hook.result.current(name, sight), rerender: (token: string | null) => hook.rerender({ token }), unmount: hook.unmount };
}

describe("reportLiveKitPreview", () => {
  it("posts this page's id and what it sees of each stream, with the control token", async () => {
    const fetchFn = vi.fn(async (_path: string, _init: RequestInit) => ({ ok: true, status: 200, json: async () => ({}) }));
    vi.stubGlobal("fetch", fetchFn);
    await reportLiveKitPreview("tok", { "Head left": "receiving", "Left wrist": "silent" });
    await reportLiveKitPreview("tok", { "Head left": "no_track" });
    const [path, init] = fetchFn.mock.calls[0];
    expect(path).toBe("/api/setup/livekit-preview");
    expect(init.method).toBe("POST");
    expect(init.headers).toEqual({ "content-type": "application/json", "X-Control-Token": "tok" });
    const first = JSON.parse(init.body as string);
    expect(first.streams).toEqual({ "Head left": "receiving", "Left wrist": "silent" });
    // One page keeps one id, so its newer report replaces its older one at the backend.
    expect(first.page).toMatch(/^page-[a-z0-9]+$/);
    expect(JSON.parse(fetchFn.mock.calls[1][1].body as string).page).toBe(first.page);
  });

  it("resolves when the backend cannot be reached: the next report follows anyway", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new TypeError("Failed to fetch");
      }),
    );
    await expect(reportLiveKitPreview("tok", { "Head left": "receiving" })).resolves.toBeUndefined();
  });
});

describe("useLiveKitSightReports", () => {
  it("reports what the tiles last said, every interval, and drops a tile that has nothing to say", async () => {
    const { sent, finish, note } = reporter("tok");
    note("Head left", "receiving");
    note("Left wrist", "no_track");
    await vi.advanceTimersByTimeAsync(SIGHT_REPORT_MS);
    expect(sent).toEqual([{ token: "tok", streams: { "Head left": "receiving", "Left wrist": "no_track" } }]);
    await finish();
    note("Left wrist", null);
    note("Head left", "silent");
    await vi.advanceTimersByTimeAsync(SIGHT_REPORT_MS);
    expect(sent[1].streams).toEqual({ "Head left": "silent" });
  });

  it("sends nothing without the control token, and starts once it is entered", async () => {
    const { sent, note, rerender } = reporter(null);
    note("Head left", "receiving");
    await vi.advanceTimersByTimeAsync(3 * SIGHT_REPORT_MS);
    expect(sent).toEqual([]);
    rerender("tok");
    await vi.advanceTimersByTimeAsync(SIGHT_REPORT_MS);
    expect(sent).toHaveLength(1);
  });

  it("sends nothing while no LiveKit tile has anything to say", async () => {
    const { sent } = reporter("tok");
    await vi.advanceTimersByTimeAsync(3 * SIGHT_REPORT_MS);
    expect(sent).toEqual([]);
  });

  it("keeps one report on its way at a time", async () => {
    const { sent, finish, note } = reporter("tok");
    note("Head left", "receiving");
    await vi.advanceTimersByTimeAsync(3 * SIGHT_REPORT_MS);
    expect(sent).toHaveLength(1);
    await finish();
    await vi.advanceTimersByTimeAsync(SIGHT_REPORT_MS);
    expect(sent).toHaveLength(2);
  });

  it("is silent while the tab is hidden, and for one interval after it returns", async () => {
    const { sent, finish, note } = reporter("tok");
    note("Head left", "receiving");
    hide(true);
    // A hidden tab presents no frames, so its tile would call a live camera silent.
    note("Head left", "silent");
    await vi.advanceTimersByTimeAsync(3 * SIGHT_REPORT_MS);
    expect(sent).toEqual([]);
    hide(false);
    await vi.advanceTimersByTimeAsync(SIGHT_REPORT_MS);
    expect(sent).toEqual([]);
    note("Head left", "receiving");
    await vi.advanceTimersByTimeAsync(SIGHT_REPORT_MS);
    expect(sent).toEqual([{ token: "tok", streams: { "Head left": "receiving" } }]);
    await finish();
  });

  it("starts silent for one interval when the page was opened out of view", async () => {
    hide(true);
    const { sent, note } = reporter("tok");
    note("Head left", "silent");
    hide(false);
    await vi.advanceTimersByTimeAsync(SIGHT_REPORT_MS);
    expect(sent).toEqual([]);
    await vi.advanceTimersByTimeAsync(SIGHT_REPORT_MS);
    expect(sent).toHaveLength(1);
  });

  it("stops when the component goes away", async () => {
    const { sent, note, unmount } = reporter("tok");
    note("Head left", "receiving");
    unmount();
    await vi.advanceTimersByTimeAsync(3 * SIGHT_REPORT_MS);
    expect(sent).toEqual([]);
  });
});
