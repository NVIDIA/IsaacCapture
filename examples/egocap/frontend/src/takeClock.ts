// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * What the backend's recording snapshot says of the take's data and its clock, read in one place by everything
 * that shows a take: the recorder holds a take's data from the press that started it, before its files are open,
 * and stops taking data at the press that ended it, before the take is sealed and checked. What is shown as
 * recording, and when the clock runs, follows those two facts and no guess of the page's own.
 */

import type { RecordingSnapshot } from "./recordingTypes";

/** Whether the recorder is taking a take's data as of this snapshot: it began and has not been stopped. */
export function takingData(snapshot: RecordingSnapshot | null): boolean {
  return snapshot !== null && snapshot.currentEpisodeElapsedMs !== null && !snapshot.currentEpisodeEnding;
}

/**
 * The elapsed time of the take in progress, or null when there is none. While the take takes data the backend's
 * own monotonic figure is advanced by the local time since this browser received it, so it stays right under clock
 * drift; once the take was stopped the figure stands still at what the backend said.
 */
export function takeElapsedMs(snapshot: RecordingSnapshot | null, receivedAtMonotonic: number | null): number | null {
  if (snapshot === null || snapshot.currentEpisodeElapsedMs === null || receivedAtMonotonic === null) return null;
  if (snapshot.currentEpisodeEnding) return snapshot.currentEpisodeElapsedMs;
  return snapshot.currentEpisodeElapsedMs + (performance.now() - receivedAtMonotonic);
}
