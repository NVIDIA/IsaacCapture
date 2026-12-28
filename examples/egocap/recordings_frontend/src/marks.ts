// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The marks a listing entry carries about how a take's video was recorded: whether each camera's video holds the
 * corrected picture. The fact is the backend's, from the take's own records; nothing here reads a file's name.
 */

import type { HowRecorded, RecordingEntry } from "./api.ts";

/** One mark, as it is drawn: its words, what they mean, and which of the three it is. */
export interface RecordedMark {
  /** The camera the mark is about; null on a camera's own video, whose row already names it. */
  camera: string | null;
  kind: HowRecorded;
  text: string;
  title: string;
}

const WORDS: Record<HowRecorded, { text: string; title: string }> = {
  corrected: { text: "Corrected", title: "This camera's video in this take holds the corrected picture." },
  as_received: { text: "As received", title: "This camera's video in this take holds the picture as the camera sent it." },
  unknown: { text: "Not known", title: "Whether this camera's video was recorded corrected cannot be told from the take's records." },
};

/** What the backend said, held to the three answers it gives: anything else is not known, never corrected. */
function kindOf(recorded: unknown): HowRecorded {
  return recorded === "corrected" || recorded === "as_received" ? recorded : "unknown";
}

/** One mark for a camera, or for a video's own row when `camera` is null. */
function markFor(camera: string | null, recorded: unknown): RecordedMark {
  const kind = kindOf(recorded);
  return { camera, kind, ...WORDS[kind] };
}

/**
 * The marks of one listing entry: one per camera for a take's folder, one for a camera's video inside a take, and
 * none for anything else, which the backend says nothing of.
 */
export function recordedMarks(entry: RecordingEntry): RecordedMark[] {
  if (Array.isArray(entry.cameras)) {
    return entry.cameras.filter((camera) => typeof camera?.name === "string").map((camera) => markFor(camera.name, camera.recorded));
  }
  return entry.recorded === undefined ? [] : [markFor(null, entry.recorded)];
}
