// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The page's own words for what became of a take: the outcome's name, the headline over it and the one sentence
 * of what follows from it. Why a take ended as it did is never worded here: those sentences are composed by the
 * backend (`backend/egocap_web/take_outcome.py`) and shown as they arrive, so the page after a take, the list of
 * pending takes and the day's summary cannot disagree.
 */

import type { EpisodeResultSummary, ShownOutcome } from "./recordingTypes";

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
