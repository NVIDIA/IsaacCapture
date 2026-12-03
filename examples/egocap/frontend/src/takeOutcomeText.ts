// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The page's own words for what became of a take: the outcome's name, the headline over it and the one sentence
 * of what follows from it. Why a take ended as it did is never worded here: those sentences are composed by the
 * backend (`backend/egocap_web/take_outcome.py`) and shown as they arrive, so the page after a take, the list of
 * pending takes and the day's summary cannot disagree.
 */

import type { EpisodeResultSummary, PendingTake, ShownOutcome } from "./recordingTypes";

/** The mark drawn beside an outcome's word. Each has its own outline, so an outcome is never told by colour alone. */
export type OutcomeShape = "kept" | "flagged" | "quarantined" | "rejected" | "discarded" | "pending" | "recording" | "unknown";

/** How one outcome is named and marked. */
export interface OutcomeView {
  /** The outcome in a word or two, where there is no room for a sentence. */
  word: string;
  /** The mark drawn beside the word. */
  shape: OutcomeShape;
  /** What follows "Take N" in the headline over the take's result. */
  headline: string;
}

/** Each outcome's name, mark and headline. */
export const OUTCOME_VIEW: Record<ShownOutcome, OutcomeView> = {
  kept: { word: "Kept", shape: "kept", headline: "kept" },
  flagged: { word: "Flagged", shape: "flagged", headline: "kept, but flagged" },
  quarantined: { word: "Quarantined", shape: "quarantined", headline: "quarantined" },
  rejected: { word: "Rejected", shape: "rejected", headline: "rejected, and its media removed" },
  rejected_data_kept: { word: "Rejected", shape: "rejected", headline: "rejected, its data left on disk" },
  discarded: { word: "Discarded", shape: "discarded", headline: "discarded" },
  interrupted: { word: "Interrupted", shape: "pending", headline: "interrupted" },
  checking: { word: "Checking", shape: "pending", headline: "is being checked" },
  unknown: { word: "Unknown", shape: "unknown", headline: "outcome not recognised" },
};

/** The episode number at the end of a take's id or of where its data is; a pending take's folder ends `.pending`. */
const EPISODE_NUMBER = /(?:^|\/)episode_(\d+)(?:\.pending)?$/;

/** The number a take goes by: the one of where its data is, as the day's summary numbers it (a routed take by
 * its slot in its group), else the one of its id. A name of another shape is shown whole. */
export function takeNumber(episodeId: string, location: string | null = null): string {
  const found = (location === null ? null : EPISODE_NUMBER.exec(location)) ?? EPISODE_NUMBER.exec(episodeId);
  return found === null ? episodeId : found[1];
}

/** The headline over a take's result, such as "Take 3 kept, but flagged". A take of an earlier session carries
 * its session's name, as its row among the waiting takes did. */
export function outcomeHeadline(result: EpisodeResultSummary): string {
  const session = result.episodeId.includes("/") ? result.episodeId.slice(0, result.episodeId.lastIndexOf("/")) : null;
  const of = result.earlierSession && session !== null ? ` · ${session}` : "";
  const take = `Take ${takeNumber(result.episodeId, result.location)}${of}`;
  // An unrecognised outcome is set off from the take's name, so it cannot be read as one of the known endings.
  return result.outcome === "unknown" ? `${take}: ${OUTCOME_VIEW.unknown.headline}` : `${take} ${OUTCOME_VIEW[result.outcome].headline}`;
}

/** What follows from a take's outcome, in one sentence; null where the headline and the backend's reasons say it all. */
export function outcomeEffect(result: EpisodeResultSummary): string | null {
  switch (result.outcome) {
    case "kept":
      // Kept without a verdict is still kept, but it must not pass for a take the checks looked at.
      return result.qcDecision === "PASSED" ? null : "The capture checks did not run on this take.";
    case "flagged":
      return "It stays with its session, marked bad, and is not time-aligned.";
    case "quarantined":
      return "It is set aside in the quarantine folder, apart from its session, and is not time-aligned.";
    case "checking":
      return "Its data is safe on disk. You can record the next take; this take's outcome is shown when its checks have ended.";
    case "unknown":
      return `The backend reported "${result.reportedAs}", which this page does not know. Do not count this take as kept; see the backend log.`;
    default:
      return null;
  }
}

/** A count with its noun, as in "2 warnings". */
export function counted(count: number, noun: string): string {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

/** True for a take Recover is never offered for: the backend holds a video encoder of it, so it cannot be
 * finished. Wherever the page says how such a take is let go of, it names Discard alone. */
export function onlyDiscarded(take: PendingTake): boolean {
  return take.blocksNewBatch;
}

/** What follows from `take` holding Record: until when it is held, which for a take whose encoder outlived a kill
 * is another discard or, when that fails, the backend's restart. */
export function holdsRecordWords(take: PendingTake): string {
  if (take.needsRestart) return "Record is held until this take is discarded or the backend is restarted.";
  return onlyDiscarded(take) ? "Record is held until this take is discarded." : "Record is held until this take is recovered or discarded.";
}

/** What the header and the Record button's reason say while an interrupted take holds Record: how it is let go
 * of. Only the open session's take holds Record, and one Recover is never offered for is said to be discarded. */
export function interruptedTakeHolds(pendingTakes: readonly PendingTake[]): string {
  const discardOnly = pendingTakes.some((take) => take.current && onlyDiscarded(take));
  return `An interrupted take is holding Record -- ${discardOnly ? "discard it" : "recover or discard it"}`;
}

/** What is said wherever a take, a new batch or a tool's start is held back by a take only a restart lets go of. */
export const RESTART_THE_BACKEND = "A video encoder was still running when the take was stopped -- discard the take again; if that fails, restart the backend";

/** Why no new batch can be started while the backend holds an encoder of a take that a discard would stop. */
export const DISCARD_BEFORE_NEW_BATCH = "Discard the interrupted take first -- its video encoder did not confirm that it stopped, so a new batch cannot close its session";

/** The open session's take that only a restart of the backend lets go of; null when the one holding Record, if
 * any, can be recovered or discarded. */
export function takeNeedingRestart(takes: readonly PendingTake[]): PendingTake | null {
  return takes.find((take) => take.current && take.needsRestart) ?? null;
}

/** Why a new batch cannot be started now for a take whose encoder the backend holds; null when none stands in
 * the way. A new batch sent all the same could not close that take's session, and would leave it failed. */
export function newBatchHeldBy(takes: readonly PendingTake[]): string | null {
  if (takeNeedingRestart(takes) !== null) return RESTART_THE_BACKEND;
  return takes.some((take) => take.current && take.blocksNewBatch) ? DISCARD_BEFORE_NEW_BATCH : null;
}
