// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * One pure source of truth for whether each recording action is currently
 * allowed, and why not when it isn't. Both a control's disabled state and
 * its click/shortcut handler call the same function, so a stale click can
 * never slip past a guard the button itself was supposedly enforcing.
 */

import type { RecordingPhase } from "./recordingUiReducer";
import { sentence } from "./sentence";
import type { RecordingActions, RecordingSnapshot } from "./recordingTypes";
import { RESTART_THE_BACKEND, interruptedTakeHolds, newBatchHeldBy, takeNeedingRestart } from "./takeOutcomeText";

export type RecordingActionKind = "startEpisode" | "stopEpisode" | "discardEpisode" | "taskEdit" | "newBatch" | "resolvePending";

export interface Eligibility {
  allowed: boolean;
  /** Always non-null when `allowed` is false; always null when `allowed` is true. */
  reason: string | null;
}

/** Shorthand for an always-allowed result. */
function eligible(): Eligibility {
  return { allowed: true, reason: null };
}

/** Shorthand for a disallowed result carrying its own visible reason. */
function blocked(reason: string): Eligibility {
  return { allowed: false, reason };
}

/** Which action kind, if any, `phase` represents an in-flight command for. */
const BUSY_KIND: Partial<Record<RecordingPhase, RecordingActionKind>> = {
  starting: "startEpisode",
  stopping: "stopEpisode",
  discarding: "discardEpisode",
  savingTask: "taskEdit",
  restarting: "newBatch",
  recovering: "resolvePending",
  discardingPending: "resolvePending",
};

/** Why a new batch waits while takes of this one are still being checked. */
export const NEW_BATCH_AFTER_CHECKS = "Takes are still being checked -- a new batch can be started once their outcomes are shown";

/** Why nothing can be sent before an operator name is entered. */
export const NO_OPERATOR_REASON = "Enter an operator name before using recording controls";

/** Why nothing can be sent before the control token is entered. */
export const NO_CONTROL_TOKEN_REASON = "Enter the recording control token before using recording controls";

/** Computes every action's current eligibility from the real snapshot, the
 * actually-supplied handler props, and the recording interaction phase --
 * any phase other than idle/recording means one command is already in
 * flight and blocks every other action. New batch is stricter: it
 * is only available while actually idle (not even while recording). */
export function computeEligibility(
  snapshot: RecordingSnapshot | null,
  actions: RecordingActions,
  phase: RecordingPhase,
): Record<RecordingActionKind, Eligibility> {
  const connected = snapshot !== null;
  const episodePhase = snapshot?.episodePhase ?? null;
  const busyKind = BUSY_KIND[phase];
  const busy = phase !== "idle" && phase !== "recording";
  // A take the backend cannot let go of holds Record until the backend is restarted. And while the backend
  // holds an encoder of a take at all, a new batch cannot close its session. Neither is sent.
  const needsRestart = snapshot !== null && takeNeedingRestart(snapshot.pendingTakes) !== null;
  const newBatchHeld = snapshot === null ? null : newBatchHeldBy(snapshot.pendingTakes);

  function result(kind: RecordingActionKind, compute: () => Eligibility): Eligibility {
    // A command's real outcome is unresolved -- block everything until an
    // actual observed snapshot resolves it, never a guess from local state.
    if (phase === "uncertain") return blocked("Previous command's outcome is unknown -- waiting to confirm");
    if (busy) return blocked(kind === busyKind ? "Already in progress" : "Another action is still in progress");
    return compute();
  }

  return {
    startEpisode: result("startEpisode", () => {
      if (!connected) return blocked("Recording backend not connected yet");
      if (actions.onStartEpisode === undefined) return blocked("Start is not available yet");
      // The more specific reason first: while an episode is active, "already active" is the true one.
      if (needsRestart) return blocked(RESTART_THE_BACKEND);
      // The header's own sentence, so the button's reason and the header never say two things of one take.
      if (episodePhase === "RECOVERY_REQUIRED") return blocked(interruptedTakeHolds(snapshot.pendingTakes));
      if (episodePhase !== "IDLE") return blocked("An episode is already active");
      if (snapshot.taskText === null || snapshot.taskText.trim() === "") return blocked("Set a task first");
      // The backend's own reason (station setup, a stale source) when it gave one.
      if (!snapshot.readyToRecord) return blocked(snapshot.notReadyReason !== null ? sentence(snapshot.notReadyReason) : "Required sources not ready");
      return eligible();
    }),
    stopEpisode: result("stopEpisode", () => {
      if (!connected) return blocked("Recording backend not connected yet");
      if (actions.onStopEpisode === undefined) return blocked("Stop/save is not available yet");
      if (episodePhase !== "RECORDING") return blocked("No active recording to stop");
      if (snapshot.currentEpisodeId === null) return blocked("No active episode to stop");
      return eligible();
    }),
    discardEpisode: result("discardEpisode", () => {
      if (!connected) return blocked("Recording backend not connected yet");
      if (actions.onDiscardEpisode === undefined) return blocked("Discard is not available yet");
      // Only the stable RECORDING state is a safe, well-defined point for an
      // operator-triggered discard; STARTING/STOPPING/FINALIZING are already
      // backend-owned transitions in flight, and an interrupted take
      // (RECOVERY_REQUIRED) is resolved by resolvePending below, which asks first.
      if (episodePhase !== "RECORDING") return blocked("No active episode to discard");
      if (snapshot.currentEpisodeId === null) return blocked("No active episode to discard");
      return eligible();
    }),
    taskEdit: result("taskEdit", () => {
      if (!connected) return blocked("Recording backend not connected yet");
      if (actions.onSetTask === undefined) return blocked("Task editing is not available yet");
      // Editing the next task stays allowed between takes, including while
      // a prior take is checking/finalizing -- only an actively RECORDING
      // take blocks it, since its own context is already frozen.
      if (episodePhase === "RECORDING") return blocked("Cannot edit task while recording");
      return eligible();
    }),
    // Recover and Discard of a pending take, of the open session or of an earlier one.
    resolvePending: result("resolvePending", () => {
      if (!connected) return blocked("Recording backend not connected yet");
      if (actions.onRecoverPending === undefined || actions.onDiscardPending === undefined) return blocked("Recover and Discard are not available yet");
      // The backend refuses both while a take is being recorded or finished.
      if (episodePhase !== "IDLE" && episodePhase !== "RECOVERY_REQUIRED") return blocked("Finish the take being recorded first");
      return eligible();
    }),
    // Deliberately NOT routed through result()'s busy check -- new batch is
    // unavailable while actually recording too (a take must be stopped or
    // discarded first, never implicitly), not just while another command
    // is in flight.
    newBatch: (() => {
      if (!connected) return blocked("Recording backend not connected yet");
      if (actions.onNewBatch === undefined) return blocked("New batch is not available yet");
      if (phase === "uncertain") return blocked("Previous command's outcome is unknown -- waiting to confirm");
      if (phase === "recording") return blocked("Stop/save or discard the current take first");
      if (phase !== "idle") return blocked("Another action is still in progress");
      if (newBatchHeld !== null) return blocked(newBatchHeld);
      // The backend refuses it too: a new batch clears what is shown of the batch's takes, and a take whose
      // outcome is not in yet would lose it there. Offered again with the snapshot that brings the outcome.
      if (snapshot.checkingTakes.length > 0) return blocked(NEW_BATCH_AFTER_CHECKS);
      return eligible();
    })(),
  };
}

/** `eligibility` as this browser may use it: nothing is sent without an operator name and the control token,
 * whatever the snapshot allows. The backend enforces both itself; this only keeps the page from sending a command
 * it knows will be refused, for buttons and keyboard shortcuts alike. */
export function withOperatorGate(
  eligibility: Record<RecordingActionKind, Eligibility>,
  operatorToken: string | null,
  controlToken: string | null,
): Record<RecordingActionKind, Eligibility> {
  const missing = operatorToken === null ? NO_OPERATOR_REASON : controlToken === null ? NO_CONTROL_TOKEN_REASON : null;
  if (missing === null) return eligibility;
  const kinds = Object.keys(eligibility) as RecordingActionKind[];
  return Object.fromEntries(kinds.map((kind) => [kind, blocked(missing)])) as Record<RecordingActionKind, Eligibility>;
}
