// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The live pictures of the Station tab: one receive-only room for all of them, and words where there is none. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, screen } from "@testing-library/react";
import { LiveKitPictures } from "./LiveKitPictures";
import { FakeRoom, STREAMS, fakeTrack, participant } from "./livekitTestDoubles";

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

function stubFetch(): ReturnType<typeof vi.fn> {
  const fn = vi.fn(async () => ({ status: 200, ok: true, json: async () => ({ token: "tok" }) }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

/** Lets the token request and the room connection answer. */
async function settled(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

beforeEach(() => FakeRoom.reset());
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("LiveKitPictures", () => {
  it("joins no room and says there is no live picture while no stream is offered", async () => {
    const fetched = stubFetch();
    render(<LiveKitPictures streams={[]}>{(picture) => <div>{picture("cam_a", false)}</div>}</LiveKitPictures>);
    await settled();
    expect(screen.getByText("No live picture here")).toBeTruthy();
    expect(FakeRoom.instances).toHaveLength(0);
    expect(fetched).not.toHaveBeenCalled();
  });

  it("joins the room once for every picture, and says so for a camera with no stream", async () => {
    stubFetch();
    const { container } = render(
      <LiveKitPictures streams={STREAMS}>
        {(picture) => (
          <div>
            {picture("Head left", true)}
            {picture("Head right", false)}
            {picture("cam_usb", false)}
          </div>
        )}
      </LiveKitPictures>,
    );
    await settled();
    expect(FakeRoom.instances).toHaveLength(1);
    expect(screen.getAllByText("Waiting for camera")).toHaveLength(2);
    expect(screen.getAllByText("No live picture here")).toHaveLength(1);
    // Only the picture asked for large is drawn as a main view.
    expect(Array.from(container.querySelectorAll(".camera-tile")).map((tile) => tile.className.includes("camera-tile--primary"))).toEqual([true, false]);
  });

  it("shows a camera's track once the camera host has published it", async () => {
    stubFetch();
    const track = fakeTrack();
    FakeRoom.seed = [["orin", participant("orin", [{ name: "left", track }])]];
    render(<LiveKitPictures streams={STREAMS}>{(picture) => <div>{picture("Head left", true)}</div>}</LiveKitPictures>);
    await settled();
    expect(screen.getByLabelText("Head left").tagName).toBe("VIDEO");
    expect(track.attach).toHaveBeenCalledTimes(1);
  });

  it("says once, in words, why the video cannot be had", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({ status: 503, ok: false, json: async () => ({ detail: "LiveKit signing credentials are not configured" }) })),
    );
    render(
      <LiveKitPictures streams={STREAMS}>
        {(picture) => (
          <div>
            {picture("Head left", false)}
            {picture("Head right", false)}
          </div>
        )}
      </LiveKitPictures>,
    );
    await settled();
    expect(screen.getByText("Live pictures unavailable: LiveKit signing credentials are not configured").className).toContain("tone-warning");
    expect(screen.getAllByText("Disconnected")).toHaveLength(2);
    expect(FakeRoom.instances).toHaveLength(0);
  });

  it("leaves the room when the editor that shows the pictures closes", async () => {
    stubFetch();
    const { unmount } = render(<LiveKitPictures streams={STREAMS}>{(picture) => <div>{picture("Head left", false)}</div>}</LiveKitPictures>);
    await settled();
    unmount();
    expect(FakeRoom.instances[0].disconnect).toHaveBeenCalled();
  });
});
