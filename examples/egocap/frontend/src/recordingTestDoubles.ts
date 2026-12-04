// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Recording snapshots, take results and pending takes for tests, worded as the backend words them. */
import type { EpisodeResultSummary, PendingTake, RecordingSnapshot, ShownOutcome } from "./recordingTypes";

/** The session every fixture take belongs to. */
export const SESSION = "session_20260309-081500_abc123";

/** A frozen headset stream, as the backend says it: the stream, what was measured against which limit, what to check. */
export const HEADSET_FROZEN = "The headset did not move for 2.0 s (limit 1 s). Check that the headset and both controllers are on, charged and in view.";

/** A frozen glove stream. */
export const GLOVE_FROZEN = "The left glove did not move for 1.8 s (limit 1 s). Check the glove's battery and connection.";

/** A camera below its minimum rate. */
export const CAMERA_SLOW =
  "Camera head_human_camera averaged 15.5 fps, below the minimum of 25.8 fps (0.86 of 30 fps). Check the camera's cable and the load on this PC, then record the take again.";

/** A camera that recorded too few frames for the take's length, while its rate over its own frames was not what failed. */
export const CAMERA_SHORT =
  "Camera head_human_camera recorded 31 frames; a take of 3.0 s holds about 90. Check the camera's cable and the load on this PC, then record the take again.";

/** Why Record is refused while the recorder cannot write to the recordings folder. The backend can also give it
 * while a take is being recorded, and does not interrupt that take for it. */
export const RECORDER_CANNOT_WRITE =
  "The recorder has not been able to write to the recordings folder for a few seconds. Check the recordings disk; if this stays, finish any take in progress and restart the backend.";

/** The recorder's note on a take during which it could not write for a while; a kept take can carry it. */
export const WRITE_STALLED_NOTE =
  "The recorder could not write to the recordings folder for a few seconds during this take. If another PC shares that folder, check there that the take was not treated as left behind.";

/** A failed storage-integrity check. */
export const INTEGRITY_FAILED = "The recorded data failed an integrity check: manus_glove: required source has no rows.";

/** A capture source lost during a take. */
export const CAMERA_STOPPED = "A capture source stopped while the take was recording: camera 'head_human_camera' is stale or has no sample yet.";

/** Two warnings of a take with dropped frames. */
export const DROP_WARNINGS = [
  "Camera head_human_camera dropped 29 frames within 2 s (29 in the whole take).",
  "Camera head_human_camera averaged 15.5 fps, 48% below its declared 30 fps.",
];

/** The backend's two sentences for a take whose video encoder outlived a kill: why it waits, and the way out. */
export const ENCODER_NOT_STOPPED = "A video encoder of this take was still running when the take was stopped. Discard the take again; if that fails, restart the backend.";
export const RESTART_NOTE =
  "A video encoder of this take was still running after it was killed, so the take was kept. Discard tries again to stop it and removes the take. If that fails, restart the backend; the take is then listed among the takes waiting for a decision, where it can be discarded.";
/** The backend's two sentences for a take whose encoder did not confirm it finished the video: a discard ends it. */
export const NOT_FINISHED = "Finishing the take failed part-way; see the backend log.";
export const DISCARD_STOPS_ENCODER = "A video encoder of this take did not confirm that it stopped, so the take cannot be finished. Discard removes the take and stops the encoder.";
/** What Recover would do to a take cut off while it was being written. */
export const ONLY_DISCARD = "This take was cut off while it was being written, so it is incomplete. It can only be discarded.";

/** What Recover would do to a sealed take. */
export const RECOVER_RUNS_CHECKS = "Recover runs the checks on this take and finishes it.";

/** What a complete take needs while other cameras or settings are accepted than the ones it was recorded with. */
export const NEEDS_SAME_STATION = "This take can be finished once the station is set up as when it was recorded: the same cameras and settings.";

/** What is said of a complete take while no camera has been accepted. */
export const NOT_KNOWN_YET = "Whether this take can be finished is known once the cameras are connected.";

/** Why a take the integrity check rejected waits, and what can be done with it. */
export const INTEGRITY_KEPT = "This take failed its integrity check; its data was kept on disk.";
export const INTEGRITY_NOTE = "This take failed its integrity check and cannot be recovered. Discard removes its data.";

/** Why a record found in a folder it was not written for is listed, and that nothing is done with it. */
export const MISPLACED = "This take's record was written for another session: its folder was copied or renamed by hand.";
export const MISPLACED_NOTE = `Nothing is done with this take from this page. On the recordings disk, delete its folder if it is a copy, or give the folder back the name ${SESSION} if it was renamed.`;

/** The fields of a result that differ by outcome, as the backend sends them. */
const BY_OUTCOME: Record<ShownOutcome, Partial<EpisodeResultSummary>> = {
  kept: { qcDecision: "PASSED" },
  flagged: { qcDecision: "FLAGGED_BAD", reasons: [HEADSET_FROZEN] },
  quarantined: { qcDecision: "FLAGGED_BAD", reasons: [HEADSET_FROZEN], location: `_quarantine/${SESSION}/episode_1` },
  rejected: { qcDecision: "REJECTED_CAMERA", reasons: [CAMERA_SLOW], warnings: DROP_WARNINGS, location: null },
  rejected_data_kept: { qcDecision: "SKIPPED", reasons: [INTEGRITY_FAILED], location: `${SESSION}/episode_1.pending` },
  discarded: { location: null, durationMs: 0 },
  interrupted: { reasons: [CAMERA_STOPPED], issues: [CAMERA_STOPPED], location: `${SESSION}/episode_1.pending`, durationMs: 1000 },
  checking: { location: `${SESSION}/episode_1.pending` },
  unknown: { reportedAs: "archived" },
};

/** The result of take 1 of the fixture session, ended as `outcome`. */
export function takeResult(outcome: ShownOutcome, overrides: Partial<EpisodeResultSummary> = {}): EpisodeResultSummary {
  return {
    episodeId: `${SESSION}/episode_1`,
    outcome,
    reportedAs: outcome,
    qcDecision: null,
    reasons: [],
    warnings: [],
    location: `${SESSION}/episode_1`,
    issues: [],
    earlierSession: false,
    durationMs: 2000,
    alignment: null,
    ...BY_OUTCOME[outcome],
    ...overrides,
  };
}

/** Take 1 of the fixture session, cut off while it was being written and holding Record. */
export function pendingTake(overrides: Partial<PendingTake> = {}): PendingTake {
  return {
    episodeId: `${SESSION}/episode_1`,
    sessionId: SESSION,
    index: 1,
    phase: "WRITING",
    recoverable: false,
    recoverableKnown: true,
    discardable: true,
    needsRestart: false,
    blocksNewBatch: false,
    current: true,
    reason: CAMERA_STOPPED,
    recoverNote: ONLY_DISCARD,
    task: "Pour water.",
    operator: "alex",
    durationMs: 0,
    unreadable: null,
    ...overrides,
  };
}

/** The same take as the backend lists it when a video encoder of it outlived a kill: Discard tries again. */
export function takeHeldByEncoder(overrides: Partial<PendingTake> = {}): PendingTake {
  return pendingTake({ needsRestart: true, blocksNewBatch: true, reason: ENCODER_NOT_STOPPED, recoverNote: RESTART_NOTE, ...overrides });
}

/** The same take as the backend lists it when its encoder did not confirm that it finished the video: Discard
 * removes it, and until then its session cannot be closed. */
export function takeWithVideoInDoubt(overrides: Partial<PendingTake> = {}): PendingTake {
  return pendingTake({ blocksNewBatch: true, reason: NOT_FINISHED, recoverNote: DISCARD_STOPS_ENCODER, ...overrides });
}

/** The same session's take 2, rejected by the integrity check with its data kept: it holds nothing. */
export function rejectedDataTake(overrides: Partial<PendingTake> = {}): PendingTake {
  return pendingTake({ episodeId: `${SESSION}/episode_2`, index: 2, phase: "REJECTED", current: false, reason: INTEGRITY_KEPT, recoverNote: INTEGRITY_NOTE, durationMs: 2000, ...overrides });
}

/** A record found in a session folder that was copied by hand: neither command is offered for it. */
export function misplacedTake(overrides: Partial<PendingTake> = {}): PendingTake {
  const sessionId = `${SESSION}_copy`;
  return pendingTake({ episodeId: `${sessionId}/episode_1`, sessionId, current: false, discardable: false, reason: MISPLACED, recoverNote: MISPLACED_NOTE, ...overrides });
}

/** A take an earlier session left behind: sealed, so it can be recovered, and holding nothing. */
export function earlierTake(overrides: Partial<PendingTake> = {}): PendingTake {
  const sessionId = "session_20260308-170200_def456";
  return pendingTake({
    episodeId: `${sessionId}/episode_7`,
    sessionId,
    index: 7,
    phase: "SEALED",
    recoverable: true,
    current: false,
    reason: "Finishing the take failed part-way; see the backend log.",
    recoverNote: RECOVER_RUNS_CHECKS,
    durationMs: 12_000,
    ...overrides,
  });
}

/** An idle batch with a task set and nothing recorded. */
export function recordingSnapshot(overrides: Partial<RecordingSnapshot> = {}): RecordingSnapshot {
  return {
    batchId: "b1",
    episodePhase: "IDLE",
    currentEpisodeId: null,
    currentEpisodeElapsedMs: null,
    currentEpisodeEnding: false,
    taskText: "Pour water.",
    taskDetails: "",
    defaultOperator: null,
    autoFillOperatorName: false,
    practice: false,
    savedCount: 0,
    flaggedCount: 0,
    quarantinedCount: 0,
    rejectedCount: 0,
    lastResult: null,
    pendingTakes: [],
    checkingTakes: [],
    checkedTakes: [],
    readyToRecord: true,
    notReadyReason: null,
    revision: 1,
    ...overrides,
  };
}

/** A snapshot holding an interrupted take of the open session: Record is held until it is resolved. */
export function heldSnapshot(take: PendingTake = pendingTake(), overrides: Partial<RecordingSnapshot> = {}): RecordingSnapshot {
  return recordingSnapshot({
    episodePhase: "RECOVERY_REQUIRED",
    readyToRecord: false,
    lastResult: takeResult("interrupted", { episodeId: take.episodeId }),
    pendingTakes: [take],
    ...overrides,
  });
}

/** The backend's own shape of one take's result (`backend/egocap_web/take_outcome.py`): a kept take. */
export function wireResult(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    episode_id: `${SESSION}/episode_1`,
    disposition: "KEPT",
    outcome: "kept",
    qc_decision: "PASSED",
    reasons: [],
    warnings: [],
    media_removed: false,
    location: `${SESSION}/episode_1`,
    issues: [],
    duration_ms: 2000,
    ...overrides,
  };
}

/** The backend's own shape of one pending take. */
export function wirePendingTake(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    episode_id: `${SESSION}/episode_1`,
    session_id: SESSION,
    index: 1,
    phase: "WRITING",
    recoverable: false,
    recoverable_known: true,
    discardable: true,
    current: true,
    reason: CAMERA_STOPPED,
    recover_note: ONLY_DISCARD,
    task: "Pour water.",
    operator: "alex",
    duration_ms: 0,
    ...overrides,
  };
}

/** The backend's own shape of a recording snapshot (`backend/egocap_web/recording_command.py`). */
export function wireSnapshot(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    batch_id: "b1",
    episode_phase: "IDLE",
    current_episode_id: null,
    current_episode_elapsed_ms: null,
    current_episode_ending: false,
    task_text: "Pour water.",
    task_details: "",
    default_operator: null,
    auto_fill_operator_name: false,
    saved_count: 0,
    flagged_count: 0,
    quarantined_count: 0,
    rejected_count: 0,
    last_result: null,
    pending_takes: [],
    ready_to_record: true,
    not_ready_reason: null,
    revision: 1,
    ...overrides,
  };
}
