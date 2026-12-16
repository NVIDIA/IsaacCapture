// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The upload status hook: when it reads, how often, what a failed read leaves, and that a command's answer is
 * never replaced by a read sent before it. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, renderHook } from "@testing-library/react";
import { SettingsHttpError } from "./settingsApi";
import { UPLOAD_NOT_REACHED, UploadHttpError, type UploadStatus } from "./uploadApi";
import { uploadAnswer } from "./uploadTestDoubles";
import { UPLOAD_BUSY_REFRESH_MS, UPLOAD_IDLE_REFRESH_MS, uploadIsBusy, useUploadStatus } from "./useUploadStatus";

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

/** Let pending reads settle, then advance the fake clock. */
async function settle(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

/** A reader that answers with each of `answers` in turn, the last one from then on. */
function reader(...answers: Array<UploadStatus | Error>) {
  return vi.fn(async (_controlToken: string, _signal?: AbortSignal) => {
    const next = answers.length > 1 ? (answers.shift() as UploadStatus | Error) : answers[0];
    if (next instanceof Error) throw next;
    return next;
  });
}

describe("useUploadStatus", () => {
  it("reads nothing without the control token", async () => {
    const load = reader(uploadAnswer("waiting"));
    const { result } = renderHook(() => useUploadStatus(null, { load }));
    await settle(UPLOAD_IDLE_REFRESH_MS * 3);
    expect(result.current.status).toBeNull();
    expect(load).not.toHaveBeenCalled();
  });

  it("reads once the token is known, then every few seconds while nothing runs", async () => {
    const load = reader(uploadAnswer("waiting"));
    const { result } = renderHook(() => useUploadStatus("tok", { load }));
    expect(result.current.status).toBeNull();
    await settle();
    expect(result.current.status?.state).toBe("waiting");
    expect(load).toHaveBeenLastCalledWith("tok", expect.any(AbortSignal));
    await settle(UPLOAD_IDLE_REFRESH_MS - 1);
    expect(load).toHaveBeenCalledTimes(1);
    await settle(1);
    expect(load).toHaveBeenCalledTimes(2);
  });

  it("reads once a second while a test or an upload runs, and slows down again when it has ended", async () => {
    const load = reader(uploadAnswer("uploading"), uploadAnswer("testing"), uploadAnswer("up_to_date"));
    renderHook(() => useUploadStatus("tok", { load }));
    await settle();
    await settle(UPLOAD_BUSY_REFRESH_MS);
    expect(load).toHaveBeenCalledTimes(2);
    await settle(UPLOAD_BUSY_REFRESH_MS);
    expect(load).toHaveBeenCalledTimes(3);
    await settle(UPLOAD_BUSY_REFRESH_MS);
    expect(load).toHaveBeenCalledTimes(3);
    await settle(UPLOAD_IDLE_REFRESH_MS);
    expect(load).toHaveBeenCalledTimes(4);
  });

  it("says which states are worth reading every second", () => {
    expect(["testing", "queued", "uploading", "paused_recording", "trying_again", "settling"].map((state) => uploadIsBusy(uploadAnswer("waiting", { state })))).toEqual([true, true, true, true, true, true]);
    expect(["waiting", "paused", "stopped", "up_to_date", "not_set_up", "held", "takes_held"].map((state) => uploadIsBusy(uploadAnswer("waiting", { state })))).toEqual([false, false, false, false, false, false, false]);
    // Held takes are nothing to watch by themselves; beside an upload, the upload is.
    expect([uploadIsBusy(uploadAnswer("takes_held")), uploadIsBusy(uploadAnswer("held_while_uploading"))]).toEqual([false, true]);
    expect(uploadIsBusy(null)).toBe(false);
  });

  it("reads as often as its caller asks, and again at once when the key changes", async () => {
    const load = reader(uploadAnswer("waiting"));
    const { rerender } = renderHook(({ key }) => useUploadStatus("tok", { load, intervalMs: 1_000, refreshKey: key }), { initialProps: { key: 1 } });
    await settle();
    await settle(1_000);
    expect(load).toHaveBeenCalledTimes(2);
    rerender({ key: 2 });
    await settle();
    expect(load).toHaveBeenCalledTimes(3);
  });

  it("keeps the last status beside the reason when a read fails, and reads again", async () => {
    const load = reader(uploadAnswer("waiting"), new SettingsHttpError("the backend did not answer in time"), uploadAnswer("up_to_date"));
    const { result } = renderHook(() => useUploadStatus("tok", { load }));
    await settle();
    await settle(UPLOAD_IDLE_REFRESH_MS);
    expect(result.current).toMatchObject({ status: { state: "waiting" }, failure: "the backend did not answer in time" });
    await settle(UPLOAD_IDLE_REFRESH_MS);
    expect(result.current).toMatchObject({ status: { state: "up_to_date" }, failure: null });
  });

  it("says why when the first read fails", async () => {
    const load = reader(new UploadHttpError("control token rejected", 403));
    const { result } = renderHook(() => useUploadStatus("tok", { load }));
    await settle();
    expect(result.current).toMatchObject({ status: null, failure: "control token rejected" });
  });

  it("says fixed words, never an error's own message, when a read fails for a reason nobody worded", async () => {
    const load = reader(new TypeError("Failed to fetch https://storage.example.com"));
    const { result } = renderHook(() => useUploadStatus("tok", { load }));
    await settle();
    expect(result.current).toMatchObject({ status: null, failure: UPLOAD_NOT_REACHED });
  });

  it("shows a command's answer at once and drops a read that was sent before it", async () => {
    const pending: Array<(status: UploadStatus) => void> = [];
    const load = vi.fn((_controlToken: string, _signal?: AbortSignal) => new Promise<UploadStatus>((resolve) => pending.push(resolve)));
    const { result } = renderHook(() => useUploadStatus("tok", { load }));
    // The first read is on its way when a command answers.
    act(() => result.current.adopt(uploadAnswer("uploading")));
    expect(result.current.status?.state).toBe("uploading");
    // The read answers with the station as it was before the command: it is not shown, and is asked for again.
    pending[0](uploadAnswer("waiting"));
    await settle();
    expect(result.current.status?.state).toBe("uploading");
    expect(load).toHaveBeenCalledTimes(2);
    pending[1](uploadAnswer("up_to_date"));
    await settle();
    expect(result.current.status?.state).toBe("up_to_date");
  });

  it("shows nothing read under another token, and stops when it is taken away", async () => {
    const load = reader(uploadAnswer("waiting"));
    const { result, rerender, unmount } = renderHook(({ token }: { token: string | null }) => useUploadStatus(token, { load }), { initialProps: { token: "tok" as string | null } });
    await settle();
    expect(result.current.status).not.toBeNull();
    rerender({ token: "other" });
    expect(result.current.status).toBeNull();
    await settle();
    expect(load).toHaveBeenLastCalledWith("other", expect.any(AbortSignal));
    expect(result.current.status).not.toBeNull();
    rerender({ token: null });
    expect(result.current.status).toBeNull();
    const reads = load.mock.calls.length;
    await settle(UPLOAD_IDLE_REFRESH_MS * 2);
    unmount();
    await settle(UPLOAD_IDLE_REFRESH_MS * 2);
    expect(load).toHaveBeenCalledTimes(reads);
  });

  it("drops an answer that arrives after its reader is gone", async () => {
    const pending: Array<(status: UploadStatus) => void> = [];
    const failing: Array<(error: Error) => void> = [];
    const load = vi.fn(
      (_controlToken: string, _signal?: AbortSignal) =>
        new Promise<UploadStatus>((resolve, reject) => {
          pending.push(resolve);
          failing.push(reject);
        }),
    );
    const { result, rerender } = renderHook(({ key }) => useUploadStatus("tok", { load, refreshKey: key }), { initialProps: { key: 1 } });
    rerender({ key: 2 });
    pending[0](uploadAnswer("uploading"));
    await settle();
    expect(result.current.status).toBeNull();
    rerender({ key: 3 });
    failing[1](new Error("late"));
    await settle();
    expect(result.current).toMatchObject({ status: null, failure: null });
  });
});
