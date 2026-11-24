// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The narrow shape the real backend command handlers (backend/egocap_web/
 * recording_command.py) publish and accept today -- in-memory batch/task/
 * episode bookkeeping, no actual RecordingService call yet, but a real
 * working round trip, not a stub.
 *
 * A recording "batch" (the group of episodes sharing one batch id) is a
 * concept scoped entirely to this module and its backend counterpart --
 * it is NOT the capture preview's own connection/session; that stays
 * entirely separate (see useCaptureSession.ts).
 *
 * This component is the live recording strip only (`s`/`w`/`a`/`t`/`r` for
 * record/stop/discard/task/new batch) -- it collects the operator name but
 * does not select instruction modes/catalogs or configure a batch; the
 * batch's own identity and current task text are supplied by the backend's
 * recording-command snapshot, not chosen here.
 */

/** Where the backend's current episode currently is, once one exists. */
export type RecordingEpisodePhase =
  | "IDLE"
  | "STARTING"
  | "RECORDING"
  | "STOPPING"
  | "FINALIZING"
  | "RECOVERY_REQUIRED";

/** What became of a take, in the backend's own outcome words (`backend/egocap_web/take_outcome.py`):
 * `flagged` and `quarantined` were both marked bad by the capture checks, the first left with its session and the
 * second set apart; `rejected` lost its media, `rejected_data_kept` did not; `interrupted` waits to be recovered
 * or discarded. */
export type TakeOutcome = "kept" | "flagged" | "quarantined" | "rejected" | "rejected_data_kept" | "discarded" | "interrupted" | "checking";

/** A take's outcome as the page shows it: one the backend named, or `unknown` when its report is not one this
 * page can vouch for. Nothing but a report that says `kept` and agrees with itself is ever shown as kept. */
export type ShownOutcome = TakeOutcome | "unknown";

/** Identifies one backend recording batch -- distinct from the preview
 * page's own capture session ID, which is a different resource entirely. */
export interface RecordingBatchIdentity {
  batchId: string;
}

/** Identifies one episode within a specific batch, so a command can never
 * silently apply to a different, later episode. */
export interface RecordingEpisodeIdentity {
  batchId: string;
  episodeId: string;
}

/** Whether the last take has its time-aligned copy, in the backend's words. It goes on changing after the take's
 * outcome is final: the copy is made in the background. */
export interface TakeAlignmentSummary {
  /** `waiting`, `aligning`, `aligned`, `failed`, `refused` or `not_needed`, or a word this page does not know. */
  state: string;
  /** The backend's word for the state; null when it sent none. */
  word: string | null;
  /** Why, in one sentence, for a take that failed, was refused or is not needed; null otherwise. */
  reason: string | null;
  /** For a failed take: how often it was tried and when it is tried next; null otherwise. */
  note: string | null;
}

/** What became of the take that last ended, or of the pending take that was last recovered or discarded. Every
 * sentence in it was composed by the backend and is shown as it arrived. */
export interface EpisodeResultSummary {
  /** `<session id>/episode_<N>`: the same id a pending take of `pendingTakes` carries. */
  episodeId: string;
  /** What to show. */
  outcome: ShownOutcome;
  /** The backend's own words for the outcome, shown as they came when `outcome` is `unknown`. */
  reportedAs: string;
  /** What the capture checks decided, as sent (`PASSED`, `SKIPPED`, ...); null when nothing was decided. */
  qcDecision: string | null;
  /** The findings that decided the outcome, one sentence each: which stream, what was measured against which
   * limit, what to check. Empty for a kept or discarded take. */
  reasons: readonly string[];
  /** Findings that never decide, one sentence each. */
  warnings: readonly string[];
  /** Where the take's data is, relative to the recording output; null once its media is gone. Never a full path. */
  location: string | null;
  /** The recorder's own notes on the take, as fixed sentences; usually none. */
  issues: readonly string[];
  /** True for a take of an earlier session that was recovered or discarded from the page: its number alone
   * could be read as a take of the open batch, so its session is named with it. */
  earlierSession: boolean;
  /** This episode's final duration (ms), frozen at the moment it ended --
   * so a just-finished take's duration stays visible/accounted for
   * instead of the elapsed display simply vanishing the instant
   * recording stops. Carried on this existing fact rather than a second
   * parallel completion record. */
  durationMs: number;
  /** Whether the take's time-aligned copy was made; null for a take with none to make (one that was not kept),
   * and from a station that does not time-align its takes. */
  alignment: TakeAlignmentSummary | null;
}

/** How far a waiting take got, in the backend's words: cut off while it was being written; written but not judged;
 * judged but not finished; rejected by the integrity check with its data kept on disk. */
export type PendingPhase = "WRITING" | "SEALED" | "CHECKED" | "REJECTED";

/** A take that waits for the operator: the unresolved one of the session open for recording, which holds Record;
 * one the integrity check rejected whose data is still on disk; or what an earlier session of this station left
 * behind, which can also be a record found in a folder it was not written for. Only the first holds Record. */
export interface PendingTake {
  /** `<session id>/episode_<N>`: the id both commands take. For a record found in a folder it was not written
   * for, that folder's name. "" for a row this page could not read at all. */
  episodeId: string;
  /** The session the take was recorded in. */
  sessionId: string;
  /** The take's index in its session. */
  index: number;
  /** How far it got; null for a row this page could not read. */
  phase: PendingPhase | null;
  /** Whether Recover is offered. It can change with no command, once the cameras the take was recorded with are
   * accepted again. */
  recoverable: boolean;
  /** False while no camera has been accepted: the take's settings cannot be compared with anything yet, so
   * `recoverable`, false then, is not a finding and nothing is said either way beyond the backend's note. */
  recoverableKnown: boolean;
  /** Whether Discard is offered. False for a record nothing may act on from the page. */
  discardable: boolean;
  /** True for a take whose video encoder outlived a kill when the take was last discarded. Discard is still
   * offered, since the backend tries again; when that fails too, the backend has to be restarted. */
  needsRestart: boolean;
  /** True while the backend holds a video encoder of the take at all: its session cannot be closed, so no new
   * batch can be started until the take is discarded or the backend restarted. */
  blocksNewBatch: boolean;
  /** True for the take of the open session, which holds Record until it is resolved. */
  current: boolean;
  /** Why the take waits, in one backend sentence. */
  reason: string;
  /** What Recover would do, or why it is not offered, in the backend's words. For a take the camera check
   * rejected, Recover removes its media, so this is shown beside the buttons. */
  recoverNote: string;
  /** The task the take was recorded for. */
  task: string;
  /** The operator who recorded it. */
  operator: string;
  /** Its recorded length; 0 for a take cut off while it was being written, whose length is not known. */
  durationMs: number;
  /** What this page could not read of the row, in the backend's own words; null for a row it read whole. A row
   * it could not read is shown as such, and neither command is offered for it. */
  unreadable: string | null;
}

/** Longest task details the backend accepts (it rejects anything longer). */
export const MAX_TASK_DETAILS_CHARS = 1000;

/**
 * Authoritative recording facts, published by the backend's RecordingContext
 * over the existing WS. `null` until the first one actually arrives --
 * RecordingPanel must render that honestly, never a fabricated state. Once
 * a snapshot exists, `batchId` always names a real, live batch -- there is
 * no closed/terminal batch state; `new_batch` rotates the id in place.
 * `taskText` is the currently committed next-task instruction text and
 * `taskDetails` its optional free-text details (props, setup); these two are
 * the only task-related facts this component renders or edits. Any other
 * task metadata (mode, catalog, library selection) belongs to the separate
 * batch-setup screen, not here.
 */
export interface RecordingSnapshot {
  batchId: string;
  episodePhase: RecordingEpisodePhase;
  currentEpisodeId: string | null;
  /** How many ms had elapsed in the current episode as of the moment the
   * backend produced THIS snapshot, or null while idle -- monotonic
   * (time.monotonic()-derived), not wall-clock, so it stays correct
   * regardless of clock drift between the backend's machine and this
   * browser. Pair with useCaptureSession's own recordingSnapshotReceivedAtMonotonic
   * (performance.now() at receipt) to keep counting locally between
   * snapshots, so a refresh/reconnect/new tab shows genuine elapsed time
   * instead of inventing a local basis from whenever that viewer happened
   * to observe "recording". */
  currentEpisodeElapsedMs: number | null;
  /** True from the instant the current take stopped taking data until its result is known: it is being drained,
   * sealed and checked (or removed), and `currentEpisodeElapsedMs` stands still. See takeClock.ts. */
  currentEpisodeEnding: boolean;
  taskText: string | null;
  /** Optional free-text details the operator attached to the task; "" when none. */
  taskDetails: string;
  /** The station's configured default operator name (from the deployment's station
   * YAML), or null when unconfigured -- a PREFILL hint only, applied at most once to
   * the entry field when nothing is already stored for this browser; never itself
   * authorizes a command. See useCaptureSession's operatorToken. */
  defaultOperator: string | null;
  /** Whether defaultOperator may be used to prefill the entry field's DRAFT text at
   * all -- off by default (station YAML's auto_fill_operator_name). Even when true,
   * this never means auto-commit: the operator still has to press "Set operator". */
  autoFillOperatorName: boolean;
  /** Whether this batch was started as a practice batch: every take recorded in it is marked as practice in its
   * own record and is never uploaded. Set when the batch starts and the same for as long as it lasts; false from
   * a backend that does not say. */
  practice: boolean;
  /** Good takes of this batch: those the checks kept. A take marked bad or rejected is counted below instead. */
  savedCount: number;
  /** Takes of this batch the checks marked bad and left with their session. */
  flaggedCount: number;
  /** Takes of this batch the checks marked bad and set apart in quarantine. */
  quarantinedCount: number;
  /** Takes of this batch that were rejected, with their media removed or their data kept. */
  rejectedCount: number;
  /** What became of the take that last ended or was last resolved; null in a batch with none yet. */
  lastResult: EpisodeResultSummary | null;
  /** The batch's takes that are safe on disk and whose checks have not ended, in the order recorded. Record is
   * offered while they are checked; each one's outcome follows. */
  checkingTakes: readonly string[];
  /** The outcomes that came in after Record was offered again and were not simply "kept", oldest first, for the
   * whole batch: a take rejected while the next one was recorded is still said here. */
  checkedTakes: readonly EpisodeResultSummary[];
  /** Every take that waits for the operator: first the open session's unresolved one, then its takes the
   * integrity check rejected with their data kept, then what earlier sessions of this station left behind, which
   * can be many and of any day. */
  pendingTakes: readonly PendingTake[];
  /** Whether the backend would currently ADMIT a start_episode command
   * (no episode already active and a task is set) -- not a real observed
   * device/capture-source readiness signal. */
  readyToRecord: boolean;
  /** Why the backend would refuse a take right now, when station setup or a capture source is the cause;
   * null when ready, and null when only the task is missing. */
  notReadyReason: string | null;
  /** The backend's count of accepted commands. Compared only within one
   * socket, so a snapshot older than one already applied can be dropped;
   * it restarts from 0 with the backend process. */
  revision: number;
}

/** The exact action names the backend's command handlers recognize --
 * matches the keys of backend/egocap_web/recording_command.py's
 * _PAYLOAD_VALIDATORS exactly. Kept narrow rather than a bare string so a typo is a compile
 * error. No `open_session`/`close_session` here -- this component never
 * opens or closes anything, it only rotates to a fresh batch. */
export type RecordingActionName =
  | "set_task"
  | "start_episode"
  | "stop_episode"
  | "discard_episode"
  | "new_batch"
  | "recover_pending"
  | "discard_pending"
  | "run_network_check";

/** The real, awaited result of one recording command: the backend's own
 * handler accepted it ("ok") or rejected it with a real, specific reason
 * ("rejected") -- e.g. no matching batch, an episode already active, no
 * active episode to stop/discard. `reason` is always non-null exactly when
 * `outcome` is `"rejected"`. This is a narrow union (not a bare string) so
 * a future new outcome is added deliberately, not silently accepted. */
export interface RecordingCommandResult {
  outcome: "ok" | "rejected";
  reason: string | null;
}

/** Everything this component can ask the backend to do, each named with
 * the exact identity it would act on -- never "whatever is current by the
 * time this resolves." An absent handler disables the corresponding
 * control rather than silently doing nothing. Each returns a promise of
 * the real reply (or rejects on disconnect/timeout) so a caller can track
 * "is this still in flight" and show the real outcome, never infer success
 * from mere receipt. There is no `onCloseSession` -- `onNewBatch` replaces
 * it; this component never closes/opens anything. */
export interface RecordingActions {
  onSetTask?: (target: RecordingBatchIdentity, taskText: string, details: string) => Promise<RecordingCommandResult>;
  onStartEpisode?: (target: RecordingBatchIdentity) => Promise<RecordingCommandResult>;
  onStopEpisode?: (target: RecordingEpisodeIdentity) => Promise<RecordingCommandResult>;
  onDiscardEpisode?: (target: RecordingEpisodeIdentity) => Promise<RecordingCommandResult>;
  /** Ends the batch and starts the next one, as a practice batch when `practice` is true and as a real one
   * otherwise. What a batch is cannot be changed once it has started. The page sends `false` from a practice
   * batch only through End practice, after its question was answered. */
  onNewBatch?: (target: RecordingBatchIdentity, practice: boolean) => Promise<RecordingCommandResult>;
  /** Finishes a pending take: runs its checks if they did not run, then keeps, quarantines, rejects or closes it
   * as they decide. "ok" means the step ran; what became of the take is the next snapshot's `lastResult`. */
  onRecoverPending?: (target: RecordingEpisodeIdentity) => Promise<RecordingCommandResult>;
  /** Removes a pending take's unfinished data for good. Callers ask the operator first. */
  onDiscardPending?: (target: RecordingEpisodeIdentity) => Promise<RecordingCommandResult>;
  /** Asks CaptureServer to run its camera delivery check again; the result arrives in the capture status. */
  onRunNetworkCheck?: (target: RecordingBatchIdentity) => Promise<RecordingCommandResult>;
}
