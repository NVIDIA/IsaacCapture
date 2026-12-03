// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The recording snapshot as the page reads it: every outcome the backend sends, the pending takes, and above all
 * what happens to a report the page does not understand. Nothing but an agreeing "kept" may come out as kept.
 */
import { describe, expect, it } from "vitest";
import { parseRecordingSnapshot } from "./recordingSnapshotParser";
import {
  CAMERA_SLOW,
  CAMERA_STOPPED,
  DROP_WARNINGS,
  HEADSET_FROZEN,
  INTEGRITY_FAILED,
  INTEGRITY_KEPT,
  INTEGRITY_NOTE,
  MISPLACED,
  MISPLACED_NOTE,
  NOT_KNOWN_YET,
  ONLY_DISCARD,
  SESSION,
  wirePendingTake,
  wireResult,
  wireSnapshot,
} from "./recordingTestDoubles";

/** The parsed result of a snapshot whose last result is `result`. */
function lastResultOf(result: Record<string, unknown>) {
  const snapshot = parseRecordingSnapshot(wireSnapshot({ last_result: result }));
  if (snapshot === null || snapshot.lastResult === null) throw new Error("the snapshot or its last result did not parse");
  return snapshot.lastResult;
}

describe("the recording snapshot's take result", () => {
  it("reads a kept take with its decision, its warnings and where its data is", () => {
    expect(lastResultOf(wireResult({ warnings: DROP_WARNINGS }))).toEqual({
      episodeId: `${SESSION}/episode_1`,
      outcome: "kept",
      reportedAs: "kept",
      qcDecision: "PASSED",
      reasons: [],
      warnings: DROP_WARNINGS,
      location: `${SESSION}/episode_1`,
      issues: [],
      earlierSession: false,
      durationMs: 2000,
      alignment: null,
    });
    expect(lastResultOf(wireResult({ earlier_session: true }))?.earlierSession).toBe(true);
  });

  it("reads whether the last take's time-aligned copy was made, in the backend's sentences", () => {
    const failed = { state: "failed", word: "Failed", reason: "Alignment took too long and was stopped.", attempts: 2, next_try_at: "2026-03-09T14:04:00+00:00", note: "Tried 2 times, last at 14:02. Next try at 14:04.", again: true };
    expect(lastResultOf(wireResult({ alignment: failed })).alignment).toEqual({ state: "failed", word: "Failed", reason: failed.reason, note: failed.note });
    expect(lastResultOf(wireResult({ alignment: { state: "aligned", word: "Aligned", reason: null, note: null } })).alignment).toEqual({ state: "aligned", word: "Aligned", reason: null, note: null });
  });

  it("keeps the snapshot when the alignment is absent, null or of another shape, and reads it as none", () => {
    for (const sent of [undefined, null, "aligned", ["aligned"], { word: "Aligned" }, { state: 3 }]) {
      expect(lastResultOf(wireResult({ alignment: sent })).alignment).toBeNull();
    }
  });

  it.each([
    ["flagged", { disposition: "KEPT", qc_decision: "FLAGGED_BAD", reasons: [HEADSET_FROZEN] }],
    ["quarantined", { disposition: "QUARANTINED", qc_decision: "FLAGGED_BAD", reasons: [HEADSET_FROZEN], location: `_quarantine/${SESSION}/episode_1` }],
    ["rejected", { disposition: "REJECTED", qc_decision: "REJECTED_CAMERA", reasons: [CAMERA_SLOW], media_removed: true, location: null }],
    ["rejected_data_kept", { disposition: "REJECTED", qc_decision: "SKIPPED", reasons: [INTEGRITY_FAILED], location: `${SESSION}/episode_1.pending` }],
    ["discarded", { disposition: "DISCARDED", qc_decision: null, media_removed: true, location: null, duration_ms: 0 }],
    ["interrupted", { disposition: "RECOVERY_REQUIRED", qc_decision: null, reasons: [CAMERA_STOPPED], issues: [CAMERA_STOPPED], location: `${SESSION}/episode_1.pending` }],
  ] as const)("reads a %s take as that outcome, with the backend's sentences untouched", (outcome, fields) => {
    const result = lastResultOf(wireResult({ outcome, ...fields }));
    expect(result.outcome).toBe(outcome);
    expect(result.reportedAs).toBe(outcome);
    expect(result.reasons).toEqual("reasons" in fields ? fields.reasons : []);
    expect(result.location).toBe("location" in fields ? fields.location : `${SESSION}/episode_1`);
  });

  it("reads a kept take the checks did not look at as kept, with the decision that says so", () => {
    expect(lastResultOf(wireResult({ qc_decision: "SKIPPED" }))).toMatchObject({ outcome: "kept", qcDecision: "SKIPPED" });
    expect(lastResultOf(wireResult({ qc_decision: null }))).toMatchObject({ outcome: "kept", qcDecision: null });
  });

  it("shows an outcome word it does not know as unknown with that word, and keeps the rest of the snapshot", () => {
    const snapshot = parseRecordingSnapshot(wireSnapshot({ saved_count: 3, last_result: wireResult({ outcome: "archived" }) }));
    expect(snapshot?.savedCount).toBe(3);
    expect(snapshot?.lastResult).toMatchObject({ outcome: "unknown", reportedAs: "archived" });
  });

  it("shows a disposition it does not know as unknown, never as the outcome sent with it", () => {
    expect(lastResultOf(wireResult({ disposition: "ARCHIVED" }))).toMatchObject({ outcome: "unknown", reportedAs: "kept (disposition ARCHIVED)" });
  });

  it("shows a result without an outcome word as unknown with its disposition: a disposition alone does not say the take passed", () => {
    const { outcome: _none, qc_decision: _noDecision, reasons: _noReasons, warnings: _noWarnings, media_removed: _unsaid, location: _nowhere, ...older } = wireResult();
    expect(lastResultOf(older)).toEqual({
      episodeId: `${SESSION}/episode_1`,
      outcome: "unknown",
      reportedAs: "KEPT",
      qcDecision: null,
      reasons: [],
      warnings: [],
      location: null,
      issues: [],
      earlierSession: false,
      durationMs: 2000,
      alignment: null,
    });
  });

  it.each([
    ["the recorder rejected it", { disposition: "REJECTED" }, "kept (disposition REJECTED)"],
    ["the recorder left it pending", { disposition: "RECOVERY_REQUIRED" }, "kept (disposition RECOVERY_REQUIRED)"],
    ["its media was removed", { media_removed: true }, "kept (media removed: true)"],
    ["it does not say whether its media was removed", { media_removed: undefined }, "kept (media removed: missing)"],
    ["the checks marked it bad", { qc_decision: "FLAGGED_BAD" }, "kept (decision FLAGGED_BAD)"],
    ["the checks rejected its camera", { qc_decision: "REJECTED_CAMERA" }, "kept (decision REJECTED_CAMERA)"],
    ["a check could not run", { qc_decision: "ERROR" }, "kept (decision ERROR)"],
    ["it carries no decision field", { qc_decision: undefined }, "kept (decision missing)"],
    ["the disposition is missing", { disposition: undefined }, "kept (disposition missing)"],
  ])("never shows a take as kept when %s", (_why, fields, reportedAs) => {
    expect(lastResultOf(wireResult(fields))).toMatchObject({ outcome: "unknown", reportedAs });
  });

  it("shows a known outcome whose own facts disagree with it as unknown", () => {
    expect(lastResultOf(wireResult({ outcome: "rejected", disposition: "REJECTED", qc_decision: "REJECTED_CAMERA", media_removed: false }))).toMatchObject({
      outcome: "unknown",
      reportedAs: "rejected (media removed: false)",
    });
    expect(lastResultOf(wireResult({ outcome: "quarantined", disposition: "KEPT", qc_decision: "FLAGGED_BAD" }))).toMatchObject({
      outcome: "unknown",
      reportedAs: "quarantined (disposition KEPT)",
    });
  });

  it("shows a result with nothing readable about its outcome as unknown, saying so", () => {
    expect(lastResultOf({ episode_id: "e", issues: [], duration_ms: 0, outcome: 7, disposition: null })).toMatchObject({ outcome: "unknown", reportedAs: "nothing readable" });
  });

  it("drops reasons or warnings of the wrong shape rather than the snapshot", () => {
    expect(lastResultOf(wireResult({ reasons: "slow camera", warnings: [1, 2] }))).toMatchObject({ outcome: "kept", reasons: [], warnings: [] });
  });

  it.each([
    ["no episode id", { episode_id: undefined }],
    ["a duration that is not a count", { duration_ms: -1 }],
    ["notes that are not a list of sentences", { issues: "none" }],
  ])("refuses the whole snapshot when the result has %s", (_what, fields) => {
    expect(parseRecordingSnapshot(wireSnapshot({ last_result: wireResult(fields) }))).toBeNull();
    expect(parseRecordingSnapshot(wireSnapshot({ last_result: "KEPT" }))).toBeNull();
  });
});

describe("the recording snapshot's counts and pending takes", () => {
  it("reads the four counts of the batch", () => {
    const snapshot = parseRecordingSnapshot(wireSnapshot({ saved_count: 5, flagged_count: 1, quarantined_count: 2, rejected_count: 3 }));
    expect(snapshot).toMatchObject({ savedCount: 5, flaggedCount: 1, quarantinedCount: 2, rejectedCount: 3 });
  });

  it("reads a snapshot without the new fields: no count beyond the saved one, and no pending take", () => {
    const { flagged_count: _f, quarantined_count: _q, rejected_count: _r, pending_takes: _p, ...older } = wireSnapshot({ saved_count: 2 });
    expect(parseRecordingSnapshot(older)).toMatchObject({ savedCount: 2, flaggedCount: 0, quarantinedCount: 0, rejectedCount: 0, pendingTakes: [] });
  });

  it("reads whether the take stopped taking data, and takes it to go on when the backend does not say", () => {
    expect(parseRecordingSnapshot(wireSnapshot({ current_episode_elapsed_ms: 900, current_episode_ending: true }))).toMatchObject({ currentEpisodeEnding: true });
    const { current_episode_ending: _e, ...older } = wireSnapshot({ current_episode_elapsed_ms: 900 });
    expect(parseRecordingSnapshot(older)).toMatchObject({ currentEpisodeElapsedMs: 900, currentEpisodeEnding: false });
    // A value of the wrong shape breaks the snapshot's structure, like any other field.
    expect(parseRecordingSnapshot(wireSnapshot({ current_episode_ending: "yes" }))).toBeNull();
  });

  it("reads each pending take with why it waits and what Recover would do", () => {
    const snapshot = parseRecordingSnapshot(wireSnapshot({ episode_phase: "RECOVERY_REQUIRED", ready_to_record: false, pending_takes: [wirePendingTake()] }));
    expect(snapshot?.pendingTakes).toEqual([
      {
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
      },
    ]);
  });

  it("reads a take the integrity check rejected with its data kept: it holds nothing and only Discard is offered", () => {
    const rejected = wirePendingTake({ phase: "REJECTED", current: false, reason: INTEGRITY_KEPT, recover_note: INTEGRITY_NOTE, duration_ms: 2000 });
    expect(parseRecordingSnapshot(wireSnapshot({ pending_takes: [rejected] }))?.pendingTakes[0]).toMatchObject({
      phase: "REJECTED",
      current: false,
      recoverable: false,
      discardable: true,
      recoverNote: INTEGRITY_NOTE,
      unreadable: null,
    });
  });

  it("reads a complete take whose recovery is not known yet as exactly that, not as one that cannot be recovered", () => {
    const waiting = wirePendingTake({ phase: "CHECKED", current: false, recoverable_known: false, recover_note: NOT_KNOWN_YET });
    expect(parseRecordingSnapshot(wireSnapshot({ pending_takes: [waiting] }))?.pendingTakes[0]).toMatchObject({ recoverable: false, recoverableKnown: false, discardable: true, unreadable: null });
  });

  it("reads a take the backend cannot let go of while it runs, and takes no word of it for a take that can be resolved", () => {
    const held = wirePendingTake({ needs_restart: true, blocks_new_batch: true });
    expect(parseRecordingSnapshot(wireSnapshot({ pending_takes: [held] }))?.pendingTakes[0]).toMatchObject({ needsRestart: true, blocksNewBatch: true, recoverable: false, discardable: true, unreadable: null });
    // A take whose encoder a discard stops holds a new batch back and is offered Discard.
    const inDoubt = wirePendingTake({ needs_restart: false, blocks_new_batch: true });
    expect(parseRecordingSnapshot(wireSnapshot({ pending_takes: [inDoubt] }))?.pendingTakes[0]).toMatchObject({ needsRestart: false, blocksNewBatch: true, discardable: true, unreadable: null });
    // A backend that predates the fields says nothing of them, and its row is read whole.
    expect(parseRecordingSnapshot(wireSnapshot({ pending_takes: [wirePendingTake()] }))?.pendingTakes[0]).toMatchObject({ needsRestart: false, blocksNewBatch: false, discardable: true, unreadable: null });
  });

  it("reads a record found in a folder it was not written for: neither command is offered", () => {
    const misplaced = wirePendingTake({ episode_id: `${SESSION}_copy/episode_1`, session_id: `${SESSION}_copy`, current: false, discardable: false, reason: MISPLACED, recover_note: MISPLACED_NOTE });
    expect(parseRecordingSnapshot(wireSnapshot({ pending_takes: [misplaced] }))?.pendingTakes[0]).toMatchObject({ recoverable: false, discardable: false, reason: MISPLACED, unreadable: null });
  });

  it.each([
    ["a phase it has never seen", { phase: "VERIFIED" }, "phase VERIFIED"],
    ["no phase", { phase: undefined }, "phase missing"],
    ["no word on whether its recovery is known", { recoverable_known: undefined }, "recoverable_known missing"],
    ["no word on whether it may be discarded", { discardable: undefined }, "discardable missing"],
    ["a recoverable that is not yes or no", { recoverable: "yes" }, "recoverable yes"],
    ["no note of what Recover would do", { recover_note: null }, "recover_note null"],
    ["several things wrong at once", { phase: "VERIFIED", discardable: undefined }, "phase VERIFIED, discardable missing"],
  ])("keeps the panel when a waiting take has %s: that one row is marked unreadable and offers nothing", (_what, fields, unreadable) => {
    // The row would otherwise offer both commands; next to it is a row that is fine.
    const broken = wirePendingTake({ phase: "SEALED", recoverable: true, ...fields });
    const fine = wirePendingTake({ episode_id: `${SESSION}/episode_2`, index: 2, current: false });
    const snapshot = parseRecordingSnapshot(wireSnapshot({ saved_count: 4, last_result: wireResult(), pending_takes: [broken, fine] }));
    expect(snapshot).toMatchObject({ savedCount: 4, lastResult: { outcome: "kept" } });
    expect(snapshot?.pendingTakes[0]).toMatchObject({ episodeId: `${SESSION}/episode_1`, recoverable: false, discardable: false, unreadable });
    expect(snapshot?.pendingTakes[1]).toMatchObject({ episodeId: `${SESSION}/episode_2`, discardable: true, unreadable: null });
  });

  it("keeps a row it could not read at all, so the operator sees that something waits", () => {
    const snapshot = parseRecordingSnapshot(wireSnapshot({ pending_takes: ["session_x/episode_0", wirePendingTake({ episode_id: undefined })] }));
    expect(snapshot?.pendingTakes.map((take) => [take.episodeId, take.unreadable, take.recoverable, take.discardable])).toEqual([
      ["", "not a take record", false, false],
      ["", "episode_id missing", false, false],
    ]);
  });

  it("shows one unreadable row for a list of waiting takes that is not a list, and keeps the rest of the snapshot", () => {
    const snapshot = parseRecordingSnapshot(wireSnapshot({ saved_count: 2, pending_takes: { count: 1 } }));
    expect(snapshot?.savedCount).toBe(2);
    expect(snapshot?.pendingTakes).toMatchObject([{ episodeId: "", unreadable: "the list of waiting takes is not a list", discardable: false }]);
  });

  it.each([
    ["a count that is not a number", { flagged_count: "1" }],
    ["a negative count", { rejected_count: -1 }],
  ])("refuses a snapshot with %s", (_what, fields) => {
    expect(parseRecordingSnapshot(wireSnapshot(fields))).toBeNull();
  });

  it("takes a batch for a practice batch only when the backend says so outright", () => {
    expect(parseRecordingSnapshot(wireSnapshot({ practice: true }))?.practice).toBe(true);
    expect(parseRecordingSnapshot(wireSnapshot({ practice: false }))?.practice).toBe(false);
    // A backend that predates practice batches says nothing, and any other word is not a yes.
    expect(parseRecordingSnapshot(wireSnapshot())?.practice).toBe(false);
    for (const word of ["true", 1, null, {}]) expect(parseRecordingSnapshot(wireSnapshot({ practice: word }))?.practice).toBe(false);
  });
});

describe("the recording snapshot's takes that are checked after Record is offered again", () => {
  const checking = wireResult({ disposition: "CHECKING", outcome: "checking", qc_decision: null, location: `${SESSION}/episode_1.pending` });

  it("reads a take that is being checked as checking, never as kept", () => {
    expect(lastResultOf(checking)).toMatchObject({ outcome: "checking", qcDecision: null });
    // The word with another disposition is not one this page understands.
    expect(lastResultOf({ ...checking, disposition: "KEPT" }).outcome).toBe("unknown");
  });

  it("reads which takes are being checked and the outcomes that came in afterwards", () => {
    const rejected = wireResult({ disposition: "REJECTED", outcome: "rejected", qc_decision: "REJECTED_CAMERA", media_removed: true, location: null });
    const snapshot = parseRecordingSnapshot(wireSnapshot({ last_result: checking, checking_takes: [`${SESSION}/episode_1`], checked_takes: [rejected] }));
    expect(snapshot?.checkingTakes).toEqual([`${SESSION}/episode_1`]);
    expect(snapshot?.checkedTakes).toMatchObject([{ outcome: "rejected", location: null }]);
  });

  it("takes a backend that sends neither list to have no such take, and drops a snapshot whose lists are broken", () => {
    expect(parseRecordingSnapshot(wireSnapshot({}))).toMatchObject({ checkingTakes: [], checkedTakes: [] });
    expect(parseRecordingSnapshot(wireSnapshot({ checking_takes: "one" }))).toBeNull();
    expect(parseRecordingSnapshot(wireSnapshot({ checked_takes: [null] }))).toBeNull();
    expect(parseRecordingSnapshot(wireSnapshot({ checked_takes: {} }))).toBeNull();
  });
});
