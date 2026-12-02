// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, renderHook, waitFor } from "@testing-library/react";
import { CameraGrid } from "./CameraGrid";
import { fetchRunStreams } from "./calibrationApi";
import type { LiveKitStreamDescriptor, PreviewSnapshot } from "./captureProtocol";
import { LiveKitCameraTile } from "./LiveKitCameraTile";
import { STREAMS, FakeRoom } from "./livekitTestDoubles";
import { SettingsHttpError } from "./settingsApi";
import { AS_RECEIVED_MEANS, CORRECTED_MEANS, CORRECTION_RETRY_MS, CorrectionMark, useStreamCorrections } from "./streamCorrection";

vi.mock("livekit-client", async () => {
  const doubles = await import("./livekitTestDoubles");
  return {
    Room: doubles.FakeRoom,
    RoomEvent: {
      TrackSubscribed: "TrackSubscribed",
      TrackUnsubscribed: "TrackUnsubscribed",
      ParticipantDisconnected: "ParticipantDisconnected",
      Reconnecting: "Reconnecting",
      Reconnected: "Reconnected",
      Disconnected: "Disconnected",
      DataReceived: "DataReceived",
    },
    Track: { Kind: { Video: "video", Audio: "audio" } },
  };
});

const LISTING = "/api/calibration/rectification";
const HEAD = { ...STREAMS[0], stream_id: 16, name: "head_camera", track: "head" };
const LEFT = { ...STREAMS[0], stream_id: 17, name: "left_wrist_camera", track: "wrist-left" };
const RIGHT = { ...STREAMS[0], stream_id: 18, name: "right_wrist_camera", track: "wrist-right" };

function snapshot(offered: LiveKitStreamDescriptor[], backend = "b1"): PreviewSnapshot {
  return {
    version: 1,
    type: 3,
    backend_instance_id: backend,
    revision: 1,
    station_label: "Station",
    profile_label: "Profile",
    connecting: false,
    started: { session_id: "s1", running: true, mode: 0, streams: offered },
    status: null,
    stopped: null,
    error_message: null,
    binary_generation: 1,
    tracking: null,
    cameras: [],
    visualization: null,
  } as PreviewSnapshot;
}

/** Answers the rectification listing with `listing` and every other call with a LiveKit token. */
function stubBackend(listing: unknown, status = 200): ReturnType<typeof vi.fn> {
  const fn = vi.fn(async (path: string) => (path === LISTING ? { status, ok: status === 200, json: async () => listing } : { status: 200, ok: true, json: async () => ({ token: "tok" }) }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

function listingCalls(fetchFn: ReturnType<typeof vi.fn>): unknown[][] {
  return fetchFn.mock.calls.filter(([path]) => path === LISTING);
}

/** Each tile's name with the words of its mark, or null for a tile without one. */
function marks(container: HTMLElement): Record<string, string | null> {
  const tiles = Array.from(container.querySelectorAll(".camera-tile figcaption"));
  return Object.fromEntries(tiles.map((caption) => [caption.firstChild?.textContent ?? "", caption.querySelector(".camera-correction")?.textContent ?? null]));
}

function grid(offered: LiveKitStreamDescriptor[], controlToken: string | null, roles: Record<string, string | null> | null = null, backend = "b1") {
  return <CameraGrid snapshot={snapshot(offered, backend)} live={false} receivedAtMonotonic={null} controlToken={controlToken} cameraRoles={roles} />;
}

beforeEach(() => FakeRoom.reset());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("the mark beside a camera's name", () => {
  it("says Corrected with what that means", () => {
    const { container } = render(<CorrectionMark corrected={true} />);
    const mark = container.querySelector(".camera-correction");
    expect(mark?.textContent).toBe("Corrected");
    expect(mark?.getAttribute("title")).toBe("This camera's picture is corrected before it is shown and recorded.");
    expect(mark?.getAttribute("title")).toBe(CORRECTED_MEANS);
    expect(mark?.className).toContain("camera-correction--corrected");
  });

  it("says As received with what that means", () => {
    const { container } = render(<CorrectionMark corrected={false} />);
    const mark = container.querySelector(".camera-correction");
    expect(mark?.textContent).toBe("As received");
    expect(mark?.getAttribute("title")).toBe("This camera's picture is shown and recorded as the camera sends it.");
    expect(mark?.getAttribute("title")).toBe(AS_RECEIVED_MEANS);
    expect(mark?.className).not.toContain("camera-correction--corrected");
  });

  it("is not drawn when the run does not say", () => {
    expect(render(<CorrectionMark corrected={null} />).container.innerHTML).toBe("");
  });

  it("sits in the tile's caption after the name, and a tile told nothing has none", () => {
    const tile = (corrected?: boolean | null) => render(<LiveKitCameraTile name="head_camera" track={null} phase="connected" primary={true} corrected={corrected} />).container;
    expect(Array.from(tile(true).querySelector("figcaption")?.childNodes ?? []).map((node) => node.textContent)).toEqual(["head_camera", "Corrected"]);
    expect(tile(false).querySelector("figcaption")?.textContent).toBe("head_cameraAs received");
    expect(tile(null).querySelector("figcaption")?.textContent).toBe("head_camera");
    expect(tile().querySelector(".camera-correction")).toBeNull();
  });
});

describe("what the backend says of this run's camera streams", () => {
  it("is read by camera from the rectification listing, with the control token", async () => {
    const fetchFn = stubBackend({ streams: { head_camera: { corrected: true }, left_wrist_camera: { corrected: false } } });
    expect(await fetchRunStreams("control")).toEqual({ head_camera: true, left_wrist_camera: false });
    const [path, init] = listingCalls(fetchFn)[0] as [string, RequestInit];
    expect(path).toBe(LISTING);
    expect((init.headers as Record<string, string>)["X-Control-Token"]).toBe("control");
  });

  it("never takes a saved correction, or anything but a stated true, for a corrected picture", async () => {
    // A correction saved and switched on for the head camera, which this run did not start with.
    const saved = { role: "ego", camera: "head_camera", plan: { enabled: true }, applied: null, problems: [] };
    stubBackend({ cameras: [saved], streams_reported: true, streams: { head_camera: { corrected: false } } });
    expect(await fetchRunStreams("control")).toEqual({ head_camera: false });
    // A backend that names no stream says nothing of any camera, whatever is saved.
    stubBackend({ cameras: [saved], streams_reported: false });
    expect(await fetchRunStreams("control")).toEqual({});
    stubBackend({ cameras: [saved], streams: { head_camera: { corrected: "true" }, left_wrist_camera: {}, right_wrist_camera: null } });
    expect(await fetchRunStreams("control")).toEqual({});
    stubBackend({ streams: ["head_camera"] });
    expect(await fetchRunStreams("control")).toEqual({});
  });
});

describe("the live tiles", () => {
  it("mark each of three cameras as this run treats it, with and without camera roles", async () => {
    stubBackend({ streams: { head_camera: { corrected: true }, left_wrist_camera: { corrected: false }, right_wrist_camera: { corrected: true } } });
    const said = { head_camera: "Corrected", left_wrist_camera: "As received", right_wrist_camera: "Corrected" };
    const plain = render(grid([HEAD, LEFT, RIGHT], "control"));
    await waitFor(() => expect(marks(plain.container)).toEqual(said));
    cleanup();
    const roles = { ego: "head_camera", wrist_left: "left_wrist_camera", wrist_right: "right_wrist_camera" };
    const assigned = render(grid([HEAD, LEFT, RIGHT], "control", roles));
    await waitFor(() => expect(marks(assigned.container)).toEqual(said));
  });

  it("mark one camera, and two", async () => {
    stubBackend({ streams: { head_camera: { corrected: true }, left_wrist_camera: { corrected: false } } });
    const one = render(grid([HEAD], "control"));
    await waitFor(() => expect(marks(one.container)).toEqual({ head_camera: "Corrected" }));
    cleanup();
    const two = render(grid([HEAD, LEFT], "control"));
    await waitFor(() => expect(marks(two.container)).toEqual({ head_camera: "Corrected", left_wrist_camera: "As received" }));
  });

  it("show no mark for a camera the run says nothing of, or for a run that says nothing", async () => {
    // The run bridges the head camera only: the wrist camera is not in its report.
    const fetchFn = stubBackend({ streams: { head_camera: { corrected: false } } });
    const partly = render(grid([HEAD, LEFT], "control"));
    await waitFor(() => expect(marks(partly.container)).toEqual({ head_camera: "As received", left_wrist_camera: null }));
    cleanup();
    // No launcher report: a correction that is saved and switched on is still no mark.
    stubBackend({ cameras: [{ role: "ego", camera: "head_camera", plan: { enabled: true }, applied: null, problems: [] }], streams_reported: false, streams: {} });
    const unknown = render(grid([HEAD, LEFT], "control"));
    await waitFor(() => expect(listingCalls(vi.mocked(fetch) as unknown as ReturnType<typeof vi.fn>)).toHaveLength(1));
    await new Promise((r) => setTimeout(r, 0));
    expect(marks(unknown.container)).toEqual({ head_camera: null, left_wrist_camera: null });
    expect(listingCalls(fetchFn)).toHaveLength(1);
  });

  it("ask nothing without the control token, or on a page with no bridged camera", async () => {
    const fetchFn = stubBackend({ streams: { head_camera: { corrected: true } } });
    const { container, rerender } = render(grid([HEAD], null));
    await new Promise((r) => setTimeout(r, 20));
    expect(listingCalls(fetchFn)).toEqual([]);
    expect(marks(container)).toEqual({ head_camera: null });
    rerender(grid([HEAD], "control"));
    await waitFor(() => expect(marks(container)).toEqual({ head_camera: "Corrected" }));
    cleanup();
    fetchFn.mockClear();
    render(grid([], "control"));
    await new Promise((r) => setTimeout(r, 20));
    expect(listingCalls(fetchFn)).toEqual([]);
  });
});

describe("reading the run's streams", () => {
  it("asks once for a run, and again when the backend is another run", async () => {
    const answers = [{ head_camera: true }, { head_camera: false }];
    const read = vi.fn(async () => answers.shift() ?? {});
    const { result, rerender } = renderHook(({ run }) => useStreamCorrections("control", run, read), { initialProps: { run: "b1" } });
    await waitFor(() => expect(result.current).toEqual({ head_camera: true }));
    rerender({ run: "b1" });
    expect(read).toHaveBeenCalledTimes(1);
    rerender({ run: "b2" });
    // What the earlier run said is not shown for the new one while its answer is awaited.
    expect(result.current).toEqual({});
    await waitFor(() => expect(result.current).toEqual({ head_camera: false }));
    expect(read).toHaveBeenCalledTimes(2);
  });

  it("asks again after a pause when the backend did not answer, and shows nothing until it does", async () => {
    vi.useFakeTimers();
    const read = vi.fn<typeof fetchRunStreams>().mockRejectedValueOnce(new SettingsHttpError("calibration is not ready", 503)).mockResolvedValue({ head_camera: true });
    const { result } = renderHook(() => useStreamCorrections("control", "b1", read));
    await vi.advanceTimersByTimeAsync(CORRECTION_RETRY_MS - 1);
    expect(read).toHaveBeenCalledTimes(1);
    expect(result.current).toEqual({});
    await act(() => vi.advanceTimersByTimeAsync(1));
    expect(read).toHaveBeenCalledTimes(2);
    expect(result.current).toEqual({ head_camera: true });
  });

  it("does not ask again with a control token the backend refused, or after the page left", async () => {
    vi.useFakeTimers();
    const refused = vi.fn<typeof fetchRunStreams>().mockRejectedValue(new SettingsHttpError("control token rejected", 403));
    renderHook(() => useStreamCorrections("wrong", "b1", refused));
    await vi.advanceTimersByTimeAsync(3 * CORRECTION_RETRY_MS);
    expect(refused).toHaveBeenCalledTimes(1);
    const failing = vi.fn<typeof fetchRunStreams>().mockRejectedValue(new Error("offline"));
    const { unmount } = renderHook(() => useStreamCorrections("control", "b1", failing));
    await vi.advanceTimersByTimeAsync(0);
    unmount();
    await vi.advanceTimersByTimeAsync(3 * CORRECTION_RETRY_MS);
    expect(failing).toHaveBeenCalledTimes(1);
  });

  it("drops an answer that arrives after the page left", async () => {
    let answer: (streams: Record<string, boolean>) => void = () => {};
    const read = vi.fn(() => new Promise<Record<string, boolean>>((resolve) => (answer = resolve)));
    const { result, unmount } = renderHook(() => useStreamCorrections("control", "b1", read));
    unmount();
    answer({ head_camera: true });
    await new Promise((r) => setTimeout(r, 0));
    expect(result.current).toEqual({});
  });
});
