// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * What the recording screen says about a take that has ended: one headline and mark per outcome, the backend's
 * sentences as they arrived, and the pending take's two buttons. A take that was not kept must not read as kept.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { TakeOutcomeArea, type PendingTakeCommands } from "./TakeOutcomeBanner";
import {
  CAMERA_SHORT,
  CAMERA_SLOW,
  CAMERA_STOPPED,
  DISCARD_STOPS_ENCODER,
  DROP_WARNINGS,
  ENCODER_NOT_STOPPED,
  HEADSET_FROZEN,
  INTEGRITY_FAILED,
  INTEGRITY_NOTE,
  MISPLACED,
  MISPLACED_NOTE,
  NEEDS_SAME_STATION,
  NOT_KNOWN_YET,
  ONLY_DISCARD,
  RECOVER_RUNS_CHECKS,
  RESTART_NOTE,
  SESSION,
  WRITE_STALLED_NOTE,
  earlierTake,
  heldSnapshot,
  misplacedTake,
  pendingTake,
  recordingSnapshot,
  rejectedDataTake,
  takeHeldByEncoder,
  takeResult,
  takeWithVideoInDoubt,
} from "./recordingTestDoubles";
import type { RecordingSnapshot, ShownOutcome } from "./recordingTypes";
import { outcomeHeadline, takeNumber } from "./takeOutcomeText";

afterEach(cleanup);

/** Commands that can be sent, recording what the buttons ask for. */
function commands(overrides: Partial<PendingTakeCommands> = {}): PendingTakeCommands {
  return { blockedReason: null, busy: null, feedback: null, onRecover: vi.fn(), onDiscard: vi.fn(), ...overrides };
}

function area(snapshot: RecordingSnapshot | null, given: PendingTakeCommands = commands(), onReviewEarlier?: () => void) {
  render(<TakeOutcomeArea snapshot={snapshot} commands={given} onReviewEarlier={onReviewEarlier} />);
  return given;
}

/** The last take's block: its headline, its mark, and every line of text under the headline. */
function lastTake() {
  const block = screen.getByRole("region", { name: "Last take" });
  return {
    block,
    headline: within(block).getByRole("heading").textContent,
    mark: block.className.replace("take-outcome take-outcome--", ""),
    lines: Array.from(block.querySelectorAll(".take-outcome-body li, .take-outcome-body p")).map((line) => line.textContent),
  };
}

describe("the outcome of the last take", () => {
  it("shows nothing before the first snapshot, and nothing for a batch with no take yet", () => {
    area(null);
    area(recordingSnapshot());
    expect(document.querySelector(".take-outcome-area")).toBeNull();
  });

  it("says a kept take was kept, with its length and nothing more", () => {
    area(recordingSnapshot({ savedCount: 1, lastResult: takeResult("kept") }));
    expect(lastTake()).toMatchObject({ headline: "Take 1 kept0:02", mark: "kept", lines: [] });
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("says under a kept take whether its time-aligned copy was made, and why not when it was not", () => {
    const failed = { state: "failed", word: "Failed", reason: "Alignment took too long and was stopped.", note: "Tried once, last at 14:02. Next try at 14:03." };
    area(recordingSnapshot({ savedCount: 1, lastResult: takeResult("kept", { alignment: failed }) }));
    expect(lastTake().lines).toEqual(["Time-aligned copy: failed. Alignment took too long and was stopped. Tried once, last at 14:02. Next try at 14:03."]);
    // Told by the word and marked by the colour: a kept take without its copy must not pass for a finished one.
    expect(lastTake().block.querySelector(".take-outcome-alignment")?.className).toContain("tone-warning");
    cleanup();
    area(recordingSnapshot({ savedCount: 1, lastResult: takeResult("kept", { alignment: { state: "aligned", word: "Aligned", reason: null, note: null } }) }));
    expect(lastTake().lines).toEqual(["Time-aligned copy: aligned"]);
    expect(lastTake().block.querySelector(".take-outcome-alignment")?.className).not.toContain("tone-warning");
    cleanup();
    // A practice take is not aligned by intent: said in the backend's sentence, and not in the warning colour.
    const practice = { state: "not_needed", word: "Not needed", reason: "This take was recorded in a practice batch, and practice takes are not time-aligned.", note: null };
    area(recordingSnapshot({ savedCount: 1, lastResult: takeResult("kept", { alignment: practice }) }));
    expect(lastTake().lines).toEqual(["Time-aligned copy: not needed. This take was recorded in a practice batch, and practice takes are not time-aligned."]);
    expect(lastTake().block.querySelector(".take-outcome-alignment")?.className).not.toContain("tone-warning");
    cleanup();
    // A state this page does not know is shown as the backend sent it.
    area(recordingSnapshot({ savedCount: 1, lastResult: takeResult("kept", { alignment: { state: "parked", word: null, reason: null, note: null } }) }));
    expect(lastTake().lines).toEqual(["Time-aligned copy: parked"]);
  });

  it("keeps a kept take's warnings a keypress away, in the backend's words", () => {
    area(recordingSnapshot({ lastResult: takeResult("kept", { warnings: DROP_WARNINGS }) }));
    const warnings = lastTake().block.querySelector("details") as HTMLDetailsElement;
    expect(warnings.querySelector("summary")?.textContent).toBe("2 warnings");
    expect(Array.from(warnings.querySelectorAll("li")).map((line) => line.textContent)).toEqual(DROP_WARNINGS);
  });

  it("does not pass off a kept take the checks never looked at as one that passed them", () => {
    area(recordingSnapshot({ lastResult: takeResult("kept", { qcDecision: "SKIPPED" }) }));
    expect(lastTake()).toMatchObject({ headline: "Take 1 kept0:02", lines: ["The capture checks did not run on this take."] });
  });

  it("says a flagged take was kept but flagged, why in the backend's sentence, and what that means for it", () => {
    area(recordingSnapshot({ flaggedCount: 1, lastResult: takeResult("flagged") }));
    expect(lastTake()).toMatchObject({
      headline: "Take 1 kept, but flagged0:02",
      mark: "flagged",
      lines: [HEADSET_FROZEN, "It stays with its session, marked bad, and is not time-aligned."],
    });
  });

  it("says a quarantined take was set aside, why, and where it is", () => {
    area(recordingSnapshot({ quarantinedCount: 1, lastResult: takeResult("quarantined") }));
    expect(lastTake()).toMatchObject({
      headline: "Take 1 quarantined0:02",
      mark: "quarantined",
      lines: [HEADSET_FROZEN, "It is set aside in the quarantine folder, apart from its session, and is not time-aligned.", `Location: _quarantine/${SESSION}/episode_1`],
    });
  });

  it("says a rejected take's media was removed, with the camera, its rate and the limit as the backend gave them", () => {
    area(recordingSnapshot({ rejectedCount: 1, lastResult: takeResult("rejected") }));
    const last = lastTake();
    expect(last).toMatchObject({ headline: "Take 1 rejected, and its media removed0:02", mark: "rejected" });
    expect(last.lines[0]).toBe(CAMERA_SLOW);
    expect(last.block.querySelector("details summary")?.textContent).toBe("2 warnings");
  });

  it("says a take rejected by the integrity check left its data on disk, and where", () => {
    area(recordingSnapshot({ rejectedCount: 1, lastResult: takeResult("rejected_data_kept") }));
    expect(lastTake()).toMatchObject({
      headline: "Take 1 rejected, its data left on disk0:02",
      mark: "rejected",
      lines: [INTEGRITY_FAILED, `Location: ${SESSION}/episode_1.pending`],
    });
  });

  it("says a discarded take was discarded", () => {
    area(recordingSnapshot({ lastResult: takeResult("discarded") }));
    expect(lastTake()).toMatchObject({ headline: "Take 1 discarded0:00", mark: "discarded", lines: [] });
  });

  it("shows an outcome it does not recognise as unknown with the backend's own words, and warns against counting it as kept", () => {
    area(recordingSnapshot({ lastResult: takeResult("unknown", { reportedAs: "kept (disposition REJECTED)" }) }));
    expect(lastTake()).toMatchObject({
      headline: "Take 1: outcome not recognised0:02",
      mark: "unknown",
      lines: ['The backend reported "kept (disposition REJECTED)", which this page does not know. Do not count this take as kept; see the backend log.'],
    });
  });

  it("names the session of a take that an earlier session left behind", () => {
    area(recordingSnapshot({ lastResult: takeResult("discarded", { earlierSession: true }) }));
    expect(lastTake().headline).toBe(`Take 1 · ${SESSION} discarded0:00`);
    expect(outcomeHeadline(takeResult("kept", { earlierSession: true }))).toBe(`Take 1 · ${SESSION} kept`);
    expect(outcomeHeadline(takeResult("kept"))).toBe("Take 1 kept");
  });

  it.each(["flagged", "quarantined", "rejected", "rejected_data_kept", "discarded", "interrupted", "unknown"] as const)("never draws a %s take with the kept take's mark or headline", (outcome: ShownOutcome) => {
    const kept = outcomeHeadline(takeResult("kept"));
    area(recordingSnapshot({ lastResult: takeResult(outcome) }));
    const last = lastTake();
    expect(last.mark).not.toBe("kept");
    expect(last.headline?.startsWith(`${kept}0:`)).toBe(false);
    // The mark is drawn, not only coloured.
    expect(last.block.querySelector("svg.take-outcome-icon")).not.toBeNull();
  });

  it("shows a recorder note that is not already a reason, such as an encoder that did not stop, labelled as a note", () => {
    const note = "A video encoder did not confirm that it finished this take's video, so the take was not saved. Discard the take; that also stops the encoder.";
    area(recordingSnapshot({ lastResult: takeResult("kept", { issues: [note] }) }));
    expect(within(lastTake().block).getByRole("list", { name: "Recorder notes" }).textContent).toBe(`Recorder note: ${note}`);
  });

  it("shows a kept take as kept when it carries the recorder's note that it could not write for a while", () => {
    area(recordingSnapshot({ savedCount: 1, lastResult: takeResult("kept", { issues: [WRITE_STALLED_NOTE] }) }));
    const last = lastTake();
    expect(last).toMatchObject({ headline: "Take 1 kept0:02", mark: "kept" });
    expect(within(last.block).getByRole("list", { name: "Recorder notes" }).textContent).toBe(`Recorder note: ${WRITE_STALLED_NOTE}`);
  });

  it("gives an interrupted take's reasons in the order sent when the recorder's own note comes first", () => {
    const partWay = "Finishing the take failed part-way; see the backend log.";
    area(heldSnapshot(pendingTake(), { lastResult: takeResult("interrupted", { reasons: [WRITE_STALLED_NOTE, partWay], issues: [WRITE_STALLED_NOTE, partWay] }) }));
    expect(lastTake().lines.slice(0, 2)).toEqual([WRITE_STALLED_NOTE, partWay]);
  });

  it("shows a camera rejected for too few frames in the backend's sentence, as it shows one rejected for its rate", () => {
    area(recordingSnapshot({ rejectedCount: 1, lastResult: takeResult("rejected", { reasons: [CAMERA_SHORT], warnings: [] }) }));
    const last = lastTake();
    expect(last).toMatchObject({ headline: "Take 1 rejected, and its media removed0:02", mark: "rejected" });
    expect(last.lines[0]).toBe(CAMERA_SHORT);
  });

  it("does not repeat an interrupted take's reason as a note", () => {
    area(heldSnapshot());
    expect(within(lastTake().block).queryByRole("list", { name: "Recorder notes" })).toBeNull();
  });

  it("numbers a routed take by its slot where its data is, as the day's summary does", () => {
    area(recordingSnapshot({ lastResult: takeResult("kept", { episodeId: `${SESSION}/episode_9`, location: "Kitchen/2026-03-09-08-15-00/episode_4" }) }));
    expect(lastTake().headline).toBe("Take 4 kept0:02");
  });

  it("makes way for the next take as soon as it starts", () => {
    area(recordingSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e2", lastResult: takeResult("flagged") }));
    expect(document.querySelector(".take-outcome-area")).toBeNull();
  });

  it("announces the outcome without announcing the buttons beside it", () => {
    area(heldSnapshot());
    const announced = lastTake().block.querySelector('[role="status"]') as HTMLElement;
    expect(announced.textContent).toContain("Take 1 interrupted");
    expect(announced.querySelector("button")).toBeNull();
  });
});

describe("an interrupted take on the recording screen", () => {
  it("says why it was interrupted, that it holds Record, and what Recover would do, with the buttons it is given", () => {
    area(heldSnapshot(pendingTake({ phase: "SEALED", recoverable: true, recoverNote: RECOVER_RUNS_CHECKS, durationMs: 2000 })));
    const last = lastTake();
    expect(last).toMatchObject({ headline: "Take 1 interrupted0:01", mark: "pending" });
    expect(last.lines).toEqual([CAMERA_STOPPED, "Record is held until this take is recovered or discarded."]);
    const actions = within(last.block).getByRole("group", { name: "Take 1: what can be done" });
    expect(within(actions).getByText(RECOVER_RUNS_CHECKS)).toBeTruthy();
    expect(within(actions).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1", "Recover take 1"]);
  });

  it("draws only the buttons the backend gives the take: no Recover for one cut off while it was written", () => {
    area(heldSnapshot());
    const actions = screen.getByRole("group", { name: "Take 1: what can be done" });
    expect(within(actions).getByText(ONLY_DISCARD)).toBeTruthy();
    // Not a disabled Recover: a button that is not offered is not drawn.
    expect(within(actions).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1"]);
    expect(within(actions).getByRole("button").className).toBe("recording-button recording-button--discard");
  });

  it.each([
    ["no camera has been accepted yet", { recoverableKnown: false, recoverNote: NOT_KNOWN_YET }, NOT_KNOWN_YET],
    ["other cameras or settings are accepted now", { recoverNote: NEEDS_SAME_STATION }, NEEDS_SAME_STATION],
  ])("says only what the backend says of a complete take that cannot be finished while %s, and does not put Discard forward", (_when, fields, note) => {
    area(recordingSnapshot({ lastResult: takeResult("interrupted", { episodeId: earlierTake().episodeId }), pendingTakes: [earlierTake({ phase: "CHECKED", recoverable: false, ...fields })] }));
    const actions = screen.getByRole("group", { name: "Take 7: what can be done" });
    // The backend's note, and no sentence of the page's own about whether the take can be recovered.
    expect(Array.from(actions.querySelectorAll("p")).map((line) => line.textContent)).toEqual([note]);
    // No Recover that looks refused for good, and Discard there but small and plain.
    expect(within(actions).queryByRole("button", { name: /Recover/ })).toBeNull();
    expect(within(actions).getByRole("button", { name: "Discard take 7" }).className).toBe("recording-button recording-button--secondary recording-button--small pending-take-discard--aside");
  });

  it("offers Discard alone, with the backend's note, for the take the integrity check rejected with its data kept", () => {
    const rejected = rejectedDataTake();
    area(recordingSnapshot({ rejectedCount: 1, lastResult: takeResult("rejected_data_kept", { episodeId: rejected.episodeId, location: `${rejected.episodeId}.pending` }), pendingTakes: [rejected] }));
    const last = lastTake();
    expect(last.headline).toBe("Take 2 rejected, its data left on disk0:02");
    // It holds nothing, so nothing says Record is held.
    expect(last.lines).toEqual([INTEGRITY_FAILED, `Location: ${rejected.episodeId}.pending`]);
    const actions = within(last.block).getByRole("group", { name: "Take 2: what can be done" });
    expect(within(actions).getByText(INTEGRITY_NOTE)).toBeTruthy();
    expect(within(actions).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 2"]);
  });

  it("offers Discard for a take whose encoder did not confirm it finished, and says nothing of a restart", () => {
    area(heldSnapshot(takeWithVideoInDoubt()));
    const last = lastTake();
    // Recover is not offered for it, so the line names Discard alone.
    expect(last.lines[last.lines.length - 1]).toBe("Record is held until this take is discarded.");
    const actions = within(last.block).getByRole("group", { name: "Take 1: what can be done" });
    expect(Array.from(actions.querySelectorAll("p")).map((line) => line.textContent)).toEqual([DISCARD_STOPS_ENCODER]);
    expect(within(actions).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1"]);
    expect(last.block.textContent).not.toContain("restart");
  });

  it("offers Discard alone for a take whose video encoder outlived a kill, and says a restart ends it when that fails", () => {
    const held = takeHeldByEncoder();
    area(heldSnapshot(held, { lastResult: takeResult("interrupted", { episodeId: held.episodeId, reasons: [ENCODER_NOT_STOPPED], issues: [ENCODER_NOT_STOPPED] }) }));
    const last = lastTake();
    // Not "recovered or discarded": it is never recovered, and a restart is the way out when Discard fails.
    expect(last.lines).toEqual([ENCODER_NOT_STOPPED, "Record is held until this take is discarded or the backend is restarted."]);
    const actions = within(last.block).getByRole("group", { name: "Take 1: what can be done" });
    expect(Array.from(actions.querySelectorAll("p")).map((line) => line.textContent)).toEqual([RESTART_NOTE]);
    expect(within(actions).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1"]);
  });

  it("says the same of a take that failed to start with an encoder left running, which has no result of its own", () => {
    // The last result is still the take before it.
    area(recordingSnapshot({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false, lastResult: takeResult("discarded"), pendingTakes: [takeHeldByEncoder({ episodeId: `${SESSION}/episode_4` })] }));
    const held = screen.getByRole("region", { name: "Take holding Record" });
    expect(Array.from(held.querySelectorAll(".take-outcome-body li, .take-outcome-body p")).map((line) => line.textContent)).toEqual([ENCODER_NOT_STOPPED, "Record is held until this take is discarded or the backend is restarted."]);
    expect(within(held).getByText(RESTART_NOTE)).toBeTruthy();
    expect(within(held).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 4"]);
  });

  it("offers nothing for a record found in a folder it was not written for, and shows the backend's sentence", () => {
    const misplaced = misplacedTake();
    area(recordingSnapshot({ lastResult: takeResult("interrupted", { episodeId: misplaced.episodeId, reasons: [MISPLACED], issues: [MISPLACED] }), pendingTakes: [misplaced] }));
    const actions = screen.getByRole("group", { name: "Take 1: what can be done" });
    expect(within(actions).getByText(MISPLACED_NOTE)).toBeTruthy();
    expect(within(actions).queryByRole("button")).toBeNull();
  });

  it("offers nothing for a take it could not read, and says what it could not read in the backend's own word", () => {
    const unread = pendingTake({ phase: null, recoverable: false, discardable: false, unreadable: "phase VERIFIED" });
    area(heldSnapshot(unread, { lastResult: null }));
    const held = screen.getByRole("region", { name: "Take holding Record" });
    // All the page knows is that the backend says it holds Record: it does not call it interrupted.
    expect(within(held).getByRole("heading").textContent).toBe("Take 1 is holding Record");
    expect(held.className).toBe("take-outcome take-outcome--unknown");
    expect(within(held).getByText("This page could not read this take as the backend sent it (phase VERIFIED), so it offers nothing for it. See the backend log.")).toBeTruthy();
    expect(within(held).queryByRole("button")).toBeNull();
  });

  it("hands Recover and Discard the take they are for", () => {
    const take = pendingTake({ recoverable: true, recoverNote: RECOVER_RUNS_CHECKS });
    const given = area(heldSnapshot(take));
    fireEvent.click(screen.getByRole("button", { name: "Recover take 1" }));
    expect(given.onRecover).toHaveBeenCalledWith(take);
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    expect(given.onDiscard).toHaveBeenCalledWith(take);
  });

  it("says in words why the two cannot be sent, not only in a tooltip", () => {
    const given = area(heldSnapshot(pendingTake({ recoverable: true })), commands({ blockedReason: "Enter an operator name before using recording controls" }));
    expect(screen.getByText("Enter an operator name before using recording controls")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    expect(given.onDiscard).not.toHaveBeenCalled();
  });

  it("shows which of the two is running, holding both buttons without disabling them", () => {
    const given = area(heldSnapshot(), commands({ blockedReason: "Already in progress", busy: { episodeId: `${SESSION}/episode_1`, action: "discard" } }));
    const running = screen.getByRole("button", { name: "Discarding…" });
    expect(running.getAttribute("aria-busy")).toBe("true");
    fireEvent.click(running);
    expect(given.onDiscard).not.toHaveBeenCalled();
    // The reason it is blocked is the running command itself, so it is not said twice.
    expect(screen.queryByText("Already in progress")).toBeNull();
  });

  it("shows the backend's refusal beside the take it was for", () => {
    const refused = "This take was cut off while it was being written and cannot be recovered; discard it.";
    area(heldSnapshot(), commands({ feedback: { episodeId: `${SESSION}/episode_1`, text: refused } }));
    expect(within(screen.getByRole("group", { name: "Take 1: what can be done" })).getByRole("alert").textContent).toBe(refused);
  });

  it("keeps the open session's take and its buttons on screen when the last result is about another take", () => {
    const resolved = takeResult("discarded", { episodeId: earlierTake().episodeId });
    area(heldSnapshot(pendingTake({ phase: "SEALED", recoverable: true, recoverNote: RECOVER_RUNS_CHECKS }), { lastResult: resolved }));
    const held = screen.getByRole("region", { name: "Take holding Record" });
    expect(within(held).getByRole("heading").textContent).toBe("Take 1 interrupted");
    expect(within(held).getByText(CAMERA_STOPPED)).toBeTruthy();
    expect(within(held).getByText("Record is held until this take is recovered or discarded.")).toBeTruthy();
    expect(within(held).getAllByRole("button")).toHaveLength(2);
    expect(lastTake().headline).toBe("Take 7 discarded0:00");
  });

  it("offers the two buttons for an earlier session's take that was interrupted again, without saying it holds Record", () => {
    const again = earlierTake();
    area(recordingSnapshot({ lastResult: takeResult("interrupted", { episodeId: again.episodeId, reasons: [again.reason], issues: [again.reason] }), pendingTakes: [again] }));
    const last = lastTake();
    expect(last.lines).toEqual([again.reason]);
    expect(within(last.block).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 7", "Recover take 7"]);
    expect(document.querySelector(".take-outcome-earlier")).toBeNull();
  });
});

describe("takes that wait and hold nothing", () => {
  it("are counted in one line with a way to the list", () => {
    const review = vi.fn();
    area(recordingSnapshot({ pendingTakes: [earlierTake()] }), commands(), review);
    expect(document.querySelector(".take-outcome-earlier span")?.textContent).toBe("1 take is waiting for a decision.");
    fireEvent.click(screen.getByRole("button", { name: "Review in End of day" }));
    expect(review).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("button", { name: /Recover take/ })).toBeNull();
  });

  it("are counted together, as other takes, beside the take shown with its buttons", () => {
    area(heldSnapshot(pendingTake(), { pendingTakes: [pendingTake(), earlierTake(), earlierTake({ episodeId: "session_20260307-090000_aaa111/episode_2", sessionId: "session_20260307-090000_aaa111", index: 2 })] }));
    expect(document.querySelector(".take-outcome-earlier span")?.textContent).toBe("2 other takes are waiting for a decision.");
    expect(screen.getByRole("button", { name: "Discard take 1" })).toBeTruthy();
  });

  it("count a rejected take of the open session whose data was kept, once the last result is about a later take", () => {
    area(recordingSnapshot({ savedCount: 1, lastResult: takeResult("kept", { episodeId: `${SESSION}/episode_3`, location: `${SESSION}/episode_3` }), pendingTakes: [rejectedDataTake()] }));
    expect(lastTake().headline).toBe("Take 3 kept0:02");
    // Not "of an earlier session": it is of this one, and the line does not say why a take waits.
    expect(document.querySelector(".take-outcome-earlier span")?.textContent).toBe("1 take is waiting for a decision.");
  });

  it("count a row the page could not read, so the operator is led to it", () => {
    area(recordingSnapshot({ pendingTakes: [pendingTake({ episodeId: "", current: false, discardable: false, phase: null, unreadable: "not a take record" })] }));
    expect(document.querySelector(".take-outcome-earlier span")?.textContent).toBe("1 take is waiting for a decision.");
  });

  it("have no button when there is nowhere to review them", () => {
    area(recordingSnapshot({ pendingTakes: [earlierTake()] }));
    expect(screen.queryByRole("button")).toBeNull();
  });
});

describe("a take's number", () => {
  it("comes from its id, or from where its data is when that is given", () => {
    expect(takeNumber(`${SESSION}/episode_12`)).toBe("12");
    expect(takeNumber(`${SESSION}/episode_12`, `${SESSION}/episode_12.pending`)).toBe("12");
    expect(takeNumber(`${SESSION}/episode_12`, `_quarantine/${SESSION}/episode_12`)).toBe("12");
    expect(takeNumber(`${SESSION}/episode_12`, "Kitchen/2026-03-09-08-15-00/episode_3")).toBe("3");
    // A name of another shape is shown whole rather than guessed at.
    expect(takeNumber("e1")).toBe("e1");
  });
});

describe("a take that is checked after Record is offered again", () => {
  const second = `${SESSION}/episode_2`;

  it("says the take is being checked, that its data is safe and that the next take can be recorded", () => {
    area(recordingSnapshot({ lastResult: takeResult("checking"), checkingTakes: [`${SESSION}/episode_1`] }));
    const { block } = lastTake();
    expect(within(block).getByRole("heading").textContent).toContain("Take 1 is being checked");
    expect(block.textContent).toContain("Its data is safe on disk. You can record the next take");
    // The take shown is the one being checked: it is not counted a second time below.
    expect(screen.queryByText(/still being checked/)).toBeNull();
  });

  it("shows a take rejected while the next one is recorded, and keeps it until it is marked seen", () => {
    const rejected = takeResult("rejected");
    const recording = recordingSnapshot({ episodePhase: "RECORDING", currentEpisodeId: second, lastResult: rejected, checkedTakes: [rejected] });
    area(recording);
    const block = screen.getByRole("region", { name: "Take checked afterwards" });
    expect(within(block).getByRole("heading").textContent).toContain("Take 1 rejected, and its media removed");
    expect(block.textContent).toContain(CAMERA_SLOW);
    // The last take's own block is not drawn while a take is recorded.
    expect(screen.queryByRole("region", { name: "Last take" })).toBeNull();

    fireEvent.click(within(block).getByRole("button", { name: "Seen" }));
    expect(screen.queryByRole("region", { name: "Take checked afterwards" })).toBeNull();
  });

  it("keeps an earlier take's bad outcome beside the result of the take after it, and not twice beside its own", () => {
    const quarantined = takeResult("quarantined");
    area(recordingSnapshot({ lastResult: takeResult("checking", { episodeId: second, location: `${second}.pending` }), checkingTakes: [second], checkedTakes: [quarantined] }));
    expect(within(screen.getByRole("region", { name: "Take checked afterwards" })).getByRole("heading").textContent).toContain("Take 1 quarantined");
    expect(within(lastTake().block).getByRole("heading").textContent).toContain("Take 2 is being checked");
    cleanup();

    area(recordingSnapshot({ lastResult: quarantined, checkedTakes: [quarantined] }));
    expect(screen.queryByRole("region", { name: "Take checked afterwards" })).toBeNull();
    expect(within(lastTake().block).getByRole("heading").textContent).toContain("Take 1 quarantined");
  });

  it("counts the earlier takes still being checked, also while a take is recorded", () => {
    area(recordingSnapshot({ episodePhase: "RECORDING", currentEpisodeId: `${SESSION}/episode_3`, checkingTakes: [`${SESSION}/episode_1`, second] }));
    expect(screen.getByText("2 earlier takes are still being checked.")).not.toBeNull();
    cleanup();
    area(recordingSnapshot({ lastResult: takeResult("checking", { episodeId: second, location: `${second}.pending` }), checkingTakes: [`${SESSION}/episode_1`, second] }));
    expect(screen.getByText("1 earlier take is still being checked.")).not.toBeNull();
  });
});
