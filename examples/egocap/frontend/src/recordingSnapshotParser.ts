// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Reads the backend's recording snapshot (`backend/egocap_web/recording_command.py`) into the page's typed
 * `RecordingSnapshot`. It is the backend's own data, but still untrusted input to this browser: a field of the
 * wrong shape must never reach render.
 *
 * Three rules, one for each way a snapshot can be wrong:
 *
 * - A snapshot whose structure is broken is refused whole (null), and the page keeps what it had.
 * - A take's result whose words this page does not know, or whose words contradict each other, is kept and shown
 *   as `unknown` with the backend's own word. Dropping the snapshot there would leave the previous take's
 *   outcome on screen, which can read as "kept" for a take that was not.
 * - A waiting take with a value this page does not know, or without a field it expects, costs that one row its
 *   buttons, never the panel: the row is kept, marked unreadable with what was wrong, and offers nothing.
 */

import type { EpisodeResultSummary, PendingPhase, PendingTake, RecordingSnapshot, TakeAlignmentSummary, TakeOutcome } from "./recordingTypes";

/** Thrown by the field checks below; never escapes `parseRecordingSnapshot`. */
class InvalidRecordingSnapshot extends Error {}

/** Raises unless `value` is a string. */
function requireString(value: unknown): string {
  if (typeof value !== "string") throw new InvalidRecordingSnapshot();
  return value;
}

/** Raises unless `value` is a string or null. */
function requireNullableString(value: unknown): string | null {
  return value === null ? null : requireString(value);
}

/** Raises unless `value` is one of `allowed`'s members. */
function requireEnum<T extends string>(value: unknown, allowed: ReadonlySet<T>): T {
  if (typeof value !== "string" || !allowed.has(value as T)) throw new InvalidRecordingSnapshot();
  return value as T;
}

/** Raises unless `value` is a nonnegative safe integer. */
function requireNonNegativeSafeInt(value: unknown): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) throw new InvalidRecordingSnapshot();
  return value;
}

/** Raises unless `value` is a boolean. */
function requireBoolean(value: unknown): boolean {
  if (typeof value !== "boolean") throw new InvalidRecordingSnapshot();
  return value;
}

/** Raises unless `value` is a nonnegative safe integer or null. */
function requireNullableNonNegativeSafeInt(value: unknown): number | null {
  if (value === null) return null;
  return requireNonNegativeSafeInt(value);
}

/** Raises unless `value` is an array of strings. */
function requireStrings(value: unknown): string[] {
  if (!Array.isArray(value) || !value.every((item) => typeof item === "string")) throw new InvalidRecordingSnapshot();
  return value;
}

/** A count a backend that predates it does not send: none, rather than dropping the snapshot. */
function countOrZero(value: unknown): number {
  return value === undefined ? 0 : requireNonNegativeSafeInt(value);
}

/** The sentences of a list the backend sent, or none when it sent no such list or one of another shape. */
function sentences(value: unknown): string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string") ? value : [];
}

const EPISODE_PHASES = new Set<RecordingSnapshot["episodePhase"]>([
  "IDLE",
  "STARTING",
  "RECORDING",
  "STOPPING",
  "FINALIZING",
  "RECOVERY_REQUIRED",
]);

/** What the backend sends with each outcome word: the recorder's disposition, and whether the take's media is
 * gone. A result whose outcome disagrees with either is not one this page understands. */
const OUTCOME_FACTS: Record<TakeOutcome, { disposition: string; mediaRemoved: boolean }> = {
  kept: { disposition: "KEPT", mediaRemoved: false },
  flagged: { disposition: "KEPT", mediaRemoved: false },
  quarantined: { disposition: "QUARANTINED", mediaRemoved: false },
  rejected: { disposition: "REJECTED", mediaRemoved: true },
  rejected_data_kept: { disposition: "REJECTED", mediaRemoved: false },
  discarded: { disposition: "DISCARDED", mediaRemoved: true },
  interrupted: { disposition: "RECOVERY_REQUIRED", mediaRemoved: false },
  checking: { disposition: "CHECKING", mediaRemoved: false },
};

/** What the capture checks can have decided about a kept take: it passed, or nothing was measured. */
const KEPT_DECISIONS: ReadonlySet<unknown> = new Set([null, "PASSED", "SKIPPED"]);

/** A field's value as it is named in an `unknown` outcome's words. */
function said(value: unknown): string {
  return value === undefined ? "missing" : String(value);
}

/** Whether `word` is one of the backend's outcome words. */
function isOutcome(word: unknown): word is TakeOutcome {
  return typeof word === "string" && Object.prototype.hasOwnProperty.call(OUTCOME_FACTS, word);
}

/** What the page shows for the judgement fields of a take's result: the backend's outcome when every field
 * agrees with it, else `unknown` with the backend's own words. Never raises: a result that cannot be vouched for
 * is shown as such, not dropped. */
function shownOutcome(r: Record<string, unknown>): Pick<EpisodeResultSummary, "outcome" | "reportedAs" | "qcDecision"> {
  const disposition = typeof r.disposition === "string" ? r.disposition : null;
  const qcDecision = typeof r.qc_decision === "string" ? r.qc_decision : null;
  const word = typeof r.outcome === "string" ? r.outcome : null;
  // No outcome word: a backend that predates it, or a broken report. Its disposition alone does not say whether
  // the checks marked the take bad, so it is not turned into an outcome here.
  if (word === null) return { outcome: "unknown", reportedAs: disposition ?? "nothing readable", qcDecision };
  if (!isOutcome(word)) return { outcome: "unknown", reportedAs: word, qcDecision };
  const facts = OUTCOME_FACTS[word];
  const contradictions = [
    r.disposition !== facts.disposition && `disposition ${said(r.disposition)}`,
    r.media_removed !== facts.mediaRemoved && `media removed: ${said(r.media_removed)}`,
    // Only the claim of success is held to the checks' decision: a take they marked bad or rejected is not kept.
    word === "kept" && !KEPT_DECISIONS.has(r.qc_decision) && `decision ${said(r.qc_decision)}`,
  ].filter((found): found is string => typeof found === "string");
  if (contradictions.length > 0) return { outcome: "unknown", reportedAs: `${word} (${contradictions.join(", ")})`, qcDecision };
  return { outcome: word, reportedAs: word, qcDecision };
}

/** Raises unless `value` is null or an episode result with its structural fields in place; see the module
 * comment for how its judgement fields are read. */
/** The last take's alignment as sent. Never refuses the snapshot: a backend that does not time-align sends
 * none, and one whose answer is of another shape is read as having none. */
function parseAlignment(value: unknown): TakeAlignmentSummary | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const a = value as Record<string, unknown>;
  if (typeof a.state !== "string") return null;
  const text = (item: unknown): string | null => (typeof item === "string" && item !== "" ? item : null);
  return { state: a.state, word: text(a.word), reason: text(a.reason), note: text(a.note) };
}

function parseEpisodeResult(value: unknown): EpisodeResultSummary | null {
  if (value === null) return null;
  if (typeof value !== "object") throw new InvalidRecordingSnapshot();
  const r = value as Record<string, unknown>;
  return {
    episodeId: requireString(r.episode_id),
    ...shownOutcome(r),
    reasons: sentences(r.reasons),
    warnings: sentences(r.warnings),
    location: typeof r.location === "string" ? r.location : null,
    issues: requireStrings(r.issues),
    // Absent from a backend that does not say: then the take is shown as one of the open batch, as before.
    earlierSession: r.earlier_session === true,
    // Frozen at the moment the take ended, so its length stays on screen after the live clock stops.
    durationMs: requireNonNegativeSafeInt(r.duration_ms),
    alignment: parseAlignment(r.alignment),
  };
}

const PENDING_PHASES: ReadonlySet<string> = new Set<PendingPhase>(["WRITING", "SEALED", "CHECKED", "REJECTED"]);

/** A row for something in the list of waiting takes that is not a take record at all. */
function unreadableTake(what: string): PendingTake {
  return {
    episodeId: "",
    sessionId: "",
    index: 0,
    phase: null,
    recoverable: false,
    recoverableKnown: true,
    discardable: false,
    needsRestart: false,
    blocksNewBatch: false,
    current: false,
    reason: "",
    recoverNote: "",
    task: "",
    operator: "",
    durationMs: 0,
    unreadable: what,
  };
}

/** One waiting take. Never raises: see the module comment for what happens to a row that cannot be read whole. */
function parsePendingTake(value: unknown): PendingTake {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return unreadableTake("not a take record");
  const r = value as Record<string, unknown>;
  // What was not as expected, each named with the backend's own word for it.
  const unread: string[] = [];
  /** The field's value when it is of the expected kind, else `fallback`, noting what was found. */
  const read = <T>(key: string, expected: (found: unknown) => found is T, fallback: T): T => {
    const found = r[key];
    if (expected(found)) return found;
    unread.push(`${key} ${said(found)}`);
    return fallback;
  };
  const isText = (found: unknown): found is string => typeof found === "string";
  const isFlag = (found: unknown): found is boolean => typeof found === "boolean";
  const isCount = (found: unknown): found is number => typeof found === "number" && Number.isSafeInteger(found) && found >= 0;
  const isPhase = (found: unknown): found is PendingPhase => typeof found === "string" && PENDING_PHASES.has(found);
  const take = {
    episodeId: read("episode_id", isText, ""),
    sessionId: read("session_id", isText, ""),
    index: read("index", isCount, 0),
    phase: read<PendingPhase | null>("phase", isPhase, null),
    recoverable: read("recoverable", isFlag, false),
    recoverableKnown: read("recoverable_known", isFlag, true),
    discardable: read("discardable", isFlag, false),
    // Both absent from a backend that predates them, which offers its two commands for every take.
    needsRestart: r.needs_restart === true,
    blocksNewBatch: r.blocks_new_batch === true,
    current: read("current", isFlag, false),
    reason: read("reason", isText, ""),
    recoverNote: read("recover_note", isText, ""),
    task: read("task", isText, ""),
    operator: read("operator", isText, ""),
    durationMs: read("duration_ms", isCount, 0),
  };
  if (unread.length === 0) return { ...take, unreadable: null };
  // Nothing is offered for a row the page cannot vouch for, least of all a discard, which cannot be undone.
  return { ...take, recoverable: false, discardable: false, unreadable: unread.join(", ") };
}

/** The waiting takes: none for a backend that predates the list, and one unreadable row for a list of another
 * shape, so the operator sees that something waits which this page cannot show. */
function parsePendingTakes(value: unknown): PendingTake[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) return [unreadableTake("the list of waiting takes is not a list")];
  return value.map(parsePendingTake);
}

/** A list of takes' results, or the snapshot is broken: an outcome that cannot be read is never dropped quietly. */
function requireResults(value: unknown): EpisodeResultSummary[] {
  if (!Array.isArray(value)) throw new InvalidRecordingSnapshot();
  return value.map((item) => {
    const result = parseEpisodeResult(item);
    if (result === null) throw new InvalidRecordingSnapshot();
    return result;
  });
}

/** Converts the backend's snake_case recording snapshot into a `RecordingSnapshot`, or null when its structure
 * is broken. */
export function parseRecordingSnapshot(raw: unknown): RecordingSnapshot | null {
  if (typeof raw !== "object" || raw === null) return null;
  const r = raw as Record<string, unknown>;
  try {
    return {
      batchId: requireString(r.batch_id),
      episodePhase: requireEnum(r.episode_phase, EPISODE_PHASES),
      currentEpisodeId: requireNullableString(r.current_episode_id),
      currentEpisodeElapsedMs: requireNullableNonNegativeSafeInt(r.current_episode_elapsed_ms),
      // Absent from a backend that predates it: the take is then taken to go on until its result arrives.
      currentEpisodeEnding: r.current_episode_ending === undefined ? false : requireBoolean(r.current_episode_ending),
      taskText: requireNullableString(r.task_text),
      // Absent from a backend that predates task details: treat as none rather than dropping the snapshot.
      taskDetails: r.task_details === undefined ? "" : requireString(r.task_details),
      defaultOperator: requireNullableString(r.default_operator),
      autoFillOperatorName: requireBoolean(r.auto_fill_operator_name),
      // Only a plain "yes" is a practice batch; a backend that predates practice batches sends none.
      practice: r.practice === true,
      savedCount: requireNonNegativeSafeInt(r.saved_count),
      flaggedCount: countOrZero(r.flagged_count),
      quarantinedCount: countOrZero(r.quarantined_count),
      rejectedCount: countOrZero(r.rejected_count),
      lastResult: parseEpisodeResult(r.last_result),
      // Both absent from a backend that waits for the checks before it answers a stop.
      checkingTakes: r.checking_takes === undefined ? [] : requireStrings(r.checking_takes),
      checkedTakes: r.checked_takes === undefined ? [] : requireResults(r.checked_takes),
      pendingTakes: parsePendingTakes(r.pending_takes),
      readyToRecord: requireBoolean(r.ready_to_record),
      // Absent from a backend that predates the reason: treat as none rather than dropping the snapshot.
      notReadyReason: r.not_ready_reason === undefined ? null : requireNullableString(r.not_ready_reason),
      revision: requireNonNegativeSafeInt(r.revision),
    };
  } catch (err) {
    if (err instanceof InvalidRecordingSnapshot) return null;
    throw err;
  }
}
