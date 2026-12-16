// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** When a take is taking data, and how its clock runs, by the backend's snapshot. */
import { afterEach, describe, expect, it, vi } from "vitest";

import { recordingSnapshot } from "./recordingTestDoubles";
import { takeElapsedMs, takingData } from "./takeClock";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("takingData", () => {
  it("is true from the take's first data until it is stopped, whatever the recorder's own phase", () => {
    expect(takingData(null)).toBe(false);
    expect(takingData(recordingSnapshot())).toBe(false);
    // Held from the press, before the recorder has opened the take's files.
    expect(takingData(recordingSnapshot({ episodePhase: "IDLE", currentEpisodeElapsedMs: 0 }))).toBe(true);
    expect(takingData(recordingSnapshot({ episodePhase: "RECORDING", currentEpisodeElapsedMs: 4000 }))).toBe(true);
    // Stopped and being finished: the recorder's phase can still read RECORDING while the take drains.
    expect(takingData(recordingSnapshot({ episodePhase: "RECORDING", currentEpisodeElapsedMs: 4000, currentEpisodeEnding: true }))).toBe(false);
  });
});

describe("takeElapsedMs", () => {
  it("counts on from the backend's figure while the take takes data, and stands still once it was stopped", () => {
    vi.spyOn(performance, "now").mockReturnValue(10_500);
    const running = recordingSnapshot({ episodePhase: "RECORDING", currentEpisodeElapsedMs: 4000 });
    expect(takeElapsedMs(running, 10_000)).toBe(4500);
    expect(takeElapsedMs({ ...running, currentEpisodeEnding: true }, 10_000)).toBe(4000);
  });

  it("is null with no take, no snapshot, or no time of receipt", () => {
    expect(takeElapsedMs(null, 10_000)).toBeNull();
    expect(takeElapsedMs(recordingSnapshot(), 10_000)).toBeNull();
    expect(takeElapsedMs(recordingSnapshot({ currentEpisodeElapsedMs: 4000 }), null)).toBeNull();
  });
});
