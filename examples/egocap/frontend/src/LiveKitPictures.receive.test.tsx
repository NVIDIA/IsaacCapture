// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Station tab's connection to the video room sends nothing: no clock exchange, which only the recording screen's latency needs. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, renderHook } from "@testing-library/react";
import { LiveKitPictures } from "./LiveKitPictures";
import { FakeRoom, STREAMS } from "./livekitTestDoubles";
import { useLiveKitPreview } from "./useLiveKitPreview";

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

beforeEach(() => {
  FakeRoom.reset();
  vi.useFakeTimers();
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => ({ status: 200, ok: true, json: async () => ({ token: "tok" }) })),
  );
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

/** Lets the room connect, then lets as many seconds pass as a clock exchange would need to be sent several times. */
async function connectedFor(ms: number): Promise<FakeRoom> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
  expect(FakeRoom.instances).toHaveLength(1);
  expect(FakeRoom.instances[0].connect).toHaveBeenCalledTimes(1);
  return FakeRoom.instances[0];
}

describe("the Station tab's pictures", () => {
  it("publish nothing and listen for no data message, however long the editor stays open", async () => {
    render(<LiveKitPictures streams={STREAMS}>{(picture) => <div>{picture("Head left", false)}</div>}</LiveKitPictures>);
    const room = await connectedFor(5_000);
    expect(room.localParticipant.publishData).not.toHaveBeenCalled();
    expect(room.listenerCount("DataReceived")).toBe(0);
  });
});

describe("useLiveKitPreview", () => {
  it("keeps no clock and sends no clock exchange when told to", async () => {
    const { result } = renderHook(() => useLiveKitPreview(STREAMS, { clockSync: false }));
    const room = await connectedFor(5_000);
    expect(result.current.phase).toBe("connected");
    expect(result.current.clock).toBeNull();
    expect(room.localParticipant.publishData).not.toHaveBeenCalled();
    expect(room.listenerCount("DataReceived")).toBe(0);
  });

  it("exchanges clock messages with the publisher unless told otherwise, as the recording screen needs", async () => {
    const { result } = renderHook(() => useLiveKitPreview(STREAMS));
    const room = await connectedFor(2_500);
    expect(result.current.clock).not.toBeNull();
    expect(room.localParticipant.publishData.mock.calls.length).toBeGreaterThanOrEqual(2);
    expect(room.listenerCount("DataReceived")).toBe(1);
  });

  it("joins the room again when the choice changes, and then sends nothing", async () => {
    const { rerender } = renderHook(({ clockSync }) => useLiveKitPreview(STREAMS, { clockSync }), { initialProps: { clockSync: true } });
    await connectedFor(100);
    rerender({ clockSync: false });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_000);
    });
    expect(FakeRoom.instances).toHaveLength(2);
    expect(FakeRoom.instances[0].disconnect).toHaveBeenCalled();
    expect(FakeRoom.instances[1].localParticipant.publishData).not.toHaveBeenCalled();
  });
});
