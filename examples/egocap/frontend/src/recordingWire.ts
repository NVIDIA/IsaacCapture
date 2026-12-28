// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Converts the frontend's typed recording values into the exact flat,
 * snake_case payload shapes backend/egocap_web/recording_command.py's
 * validators require. This is the one place that boundary is crossed --
 * RecordingActions callers never build a wire payload by hand. There is no
 * `open_session`/`close_session` payload builder here -- this component
 * never sends those actions, only `new_batch`.
 */
import type { RecordingBatchIdentity, RecordingEpisodeIdentity } from "./recordingTypes";

/** Wire payload for `set_task`: a flat batch id, task text and optional free-text details, not a nested object. */
export function setTaskPayload(target: RecordingBatchIdentity, taskText: string, details = ""): Record<string, unknown> {
  return { batch_id: target.batchId, task: taskText, details };
}

/** Wire payload for the batch-only action (`start_episode`). */
export function batchTargetPayload(target: RecordingBatchIdentity): Record<string, unknown> {
  return { batch_id: target.batchId };
}

/** Wire payload for `new_batch`: the batch that ends, and whether the one that starts is a practice batch. Always
 * said, so that the backend never has to guess what the operator chose. */
export function newBatchPayload(target: RecordingBatchIdentity, practice: boolean): Record<string, unknown> {
  return { batch_id: target.batchId, practice };
}

/** Wire payload for episode-targeted actions: `stop_episode`/`discard_episode` for the take being recorded, and
 * `recover_pending`/`discard_pending` for a pending one, whose id is the one `pending_takes` lists it under. The
 * batch is the current one in every case, also for a take of an earlier session. */
export function episodeTargetPayload(target: RecordingEpisodeIdentity): Record<string, unknown> {
  return { batch_id: target.batchId, episode_id: target.episodeId };
}
