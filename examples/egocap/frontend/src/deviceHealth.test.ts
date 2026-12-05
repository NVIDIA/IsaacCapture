// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The operator health chips: short names, tones, reasons only for problems, and a retained feed never looks healthy. */
import { describe, expect, it } from "vitest";
import { renderHook } from "@testing-library/react";
import { DeviceState, StatusReason } from "./captureStatus";
import type { CaptureStatusResponse } from "./captureStatus";
import { NO_HAND_DEVICES, chipsNeedingAttention, deriveHealthChips, deviceChipLabel, deviceTone, handDevices, retainedTone, useHandDevices } from "./deviceHealth";

const device = (id: string, status: number, error = "", reason = 0) => ({
  id,
  path: `/${id}`,
  type: "headset",
  description: `desc of ${id}`,
  provider_id: "p",
  status,
  reason,
  error,
});
const camera = (stream_id: number, name: string, status: number, error = "", reason = 0) => ({
  name,
  stream_id,
  status,
  reason,
  error,
  intrinsics: null,
});
const response = (devices: unknown[], cameras: unknown[]) =>
  ({ status: { providers: [], devices, cameras } }) as unknown as CaptureStatusResponse;

describe("deviceChipLabel", () => {
  it.each([
    ["openxr/headset", "Headset"],
    ["openxr/controller/left", "Controller L"],
    ["openxr/controller/right", "Controller R"],
    ["manus/hand/left", "Glove L"],
    ["manus/hand/right", "Glove R"],
  ])("names %s as %s", (id, label) => {
    expect(deviceChipLabel({ id, description: "ignored" })).toBe(label);
  });

  it("keeps an unrecognised device's own description so a new kind never vanishes", () => {
    expect(deviceChipLabel({ id: "acme/tracker", description: "Acme tracker" })).toBe("Acme tracker");
    expect(deviceChipLabel({ id: "acme/tracker", description: "" })).toBe("acme/tracker");
  });
});

describe("deriveHealthChips", () => {
  it("lists devices then cameras, and gives a healthy one no detail", () => {
    const chips = deriveHealthChips(
      response([device("openxr/headset", DeviceState.CONNECTED)], [camera(1, "head", DeviceState.CONNECTED)]),
      true,
    );
    expect(chips.map((c) => [c.label, c.tone, c.detail])).toEqual([
      ["Headset", "positive", null],
      ["head", "positive", null],
    ]);
  });

  it("carries a problem's own error, falling back to the reason, and tones it by severity", () => {
    const [lost, flaky, failed] = deriveHealthChips(
      response(
        [
          device("openxr/controller/left", DeviceState.DISCONNECTED, "controller pose lost"),
          device("manus/hand/left", DeviceState.DEGRADED, "", 4),
        ],
        [camera(2, "left_wrist", DeviceState.FAILED, "stream closed")],
      ),
      true,
    );
    expect(lost).toMatchObject({ tone: "critical", detail: "controller pose lost" });
    expect(flaky.tone).toBe("warning");
    expect(flaky.detail).not.toBeNull(); // the reason label stands in for a missing error
    expect(failed).toMatchObject({ tone: "critical", detail: "stream closed" });
  });

  it("never shows a retained (stale or final) response as healthy, but still flags real faults", () => {
    const chips = deriveHealthChips(
      response(
        [device("openxr/headset", DeviceState.CONNECTED), device("manus/hand/right", DeviceState.FAILED, "dongle gone")],
        [],
      ),
      false,
    );
    expect(chips.map((c) => c.tone)).toEqual(["neutral", "critical"]);
  });

  it("is empty before anything is reported", () => {
    expect(deriveHealthChips(null, true)).toEqual([]);
    expect(deriveHealthChips(response([], []), true)).toEqual([]);
  });
});

describe("chipsNeedingAttention", () => {
  it("keeps warnings and faults only", () => {
    const chips = deriveHealthChips(
      response(
        [
          device("openxr/headset", DeviceState.CONNECTED),
          device("openxr/controller/left", DeviceState.DEGRADED),
          device("openxr/controller/right", DeviceState.DISABLED),
        ],
        [camera(1, "head", DeviceState.UNAVAILABLE)],
      ),
      true,
    );
    expect(chipsNeedingAttention(chips).map((c) => c.label)).toEqual(["Controller L", "head"]);
  });
});

describe("tones", () => {
  it("maps every DeviceState and falls back to neutral", () => {
    expect(deviceTone(DeviceState.CONNECTED)).toBe("positive");
    expect(deviceTone(DeviceState.DEGRADED)).toBe("warning");
    expect(deviceTone(DeviceState.FAILED)).toBe("critical");
    expect(deviceTone(DeviceState.DISABLED)).toBe("neutral");
    expect(retainedTone("positive", false)).toBe("neutral");
    expect(retainedTone("critical", false)).toBe("critical");
    expect(retainedTone("positive", true)).toBe("positive");
  });
});

describe("handDevices", () => {
  const hand = (side: string, status: number, reason = 0) => ({ ...device(`manus/hand/${side}`, status, "", reason), path: `/hand/${side}` });

  it("finds each hand's device by the capture session's path and says whether it delivers", () => {
    const found = handDevices(response([device("openxr/headset", DeviceState.CONNECTED), hand("left", DeviceState.DISCONNECTED, StatusReason.NO_HARDWARE_SIGNAL), hand("right", DeviceState.CONNECTED)], []));
    expect(found).toEqual({ left: { delivering: false, state: "disconnected" }, right: { delivering: true, state: "connected" } });
  });

  it("takes a degraded glove to deliver only where the reason is a refused calibration file", () => {
    const degraded = (reason: number) => handDevices(response([hand("left", DeviceState.DEGRADED, reason)], [])).left;
    expect(degraded(StatusReason.CALIBRATION_FAILED)).toEqual({ delivering: true, state: "degraded" });
    // No current data, a device error, and a reason this page was told nothing about.
    for (const reason of [StatusReason.NO_CURRENT_DATA, StatusReason.DEVICE_ERROR, StatusReason.NONE, 999]) {
      expect(degraded(reason)).toEqual({ delivering: false, state: "degraded" });
    }
  });

  it("takes no other state to deliver", () => {
    for (const status of [DeviceState.FAILED, DeviceState.UNAVAILABLE, DeviceState.INITIALIZING, DeviceState.UNKNOWN, DeviceState.DISABLED]) {
      expect(handDevices(response([hand("right", status)], [])).right?.delivering).toBe(false);
    }
  });

  it("knows nothing of a hand the capture status reports no device for, or before any status has arrived", () => {
    expect(handDevices(response([device("openxr/headset", DeviceState.CONNECTED), hand("left", DeviceState.CONNECTED)], [])).right).toBeNull();
    expect(handDevices(null)).toEqual(NO_HAND_DEVICES);
    // A device of another kind on a path that only looks alike is nobody's hand.
    const both = { ...device("acme/hands", DeviceState.DISCONNECTED), path: "/hand/both" };
    const pathless = { ...device("acme/hand/left", DeviceState.DISCONNECTED), path: null };
    expect(handDevices(response([both, pathless], []))).toEqual(NO_HAND_DEVICES);
  });
});

describe("useHandDevices", () => {
  const hand = (side: string, status: number) => ({ ...device(`manus/hand/${side}`, status), path: `/hand/${side}` });

  it("hands back the same object for every status message that says the same of both hands", () => {
    const message = () => response([device("openxr/headset", DeviceState.CONNECTED), hand("left", DeviceState.CONNECTED), hand("right", DeviceState.DISCONNECTED)], []);
    const view = renderHook(({ status }) => useHandDevices(status), { initialProps: { status: message() } });
    const first = view.result.current;
    expect(first).toEqual(handDevices(message()));
    // A new message, a new object, the same hands: whatever draws the hands has nothing to redraw.
    view.rerender({ status: message() });
    expect(view.result.current).toBe(first);
    // A glove that comes back is a change.
    view.rerender({ status: response([hand("left", DeviceState.CONNECTED), hand("right", DeviceState.CONNECTED)], []) });
    expect(view.result.current).not.toBe(first);
    expect(view.result.current.right?.delivering).toBe(true);
    view.rerender({ status: null as unknown as CaptureStatusResponse });
    expect(view.result.current).toEqual(NO_HAND_DEVICES);
  });
});
