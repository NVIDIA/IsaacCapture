// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Recover and Discard for a pending take, as the recording panel runs them: through the same state machine as
 * every other command, with the question before a discard as a dialog of the page that holds focus and suspends
 * the recording shortcuts.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { deriveRecIndicator } from "./OperatorBar";
import { RecordingPanel, type RecordingPanelProps } from "./RecordingPanel";
import { DISCARD_STOPS_ENCODER, RECOVER_RUNS_CHECKS, SESSION, earlierTake, heldSnapshot, pendingTake, recordingSnapshot, takeHeldByEncoder, takeResult, takeWithVideoInDoubt } from "./recordingTestDoubles";
import type { RecordingActions, RecordingCommandResult } from "./recordingTypes";
import { RecordingCommandUncertainError } from "./useCaptureSession";

afterEach(cleanup);

const OK: RecordingCommandResult = { outcome: "ok", reason: null };
const TARGET = { batchId: "b1", episodeId: `${SESSION}/episode_1` };
/** A take of the open session that can be recovered. */
const SEALED = pendingTake({ phase: "SEALED", recoverable: true, recoverNote: RECOVER_RUNS_CHECKS, durationMs: 2000 });

/** Every action answering "ok" at once. */
function actions(overrides: Partial<RecordingActions> = {}): Required<RecordingActions> {
  const ok = () => vi.fn(async () => OK);
  return { onSetTask: ok(), onStartEpisode: ok(), onStopEpisode: ok(), onDiscardEpisode: ok(), onNewBatch: ok(), onRecoverPending: ok(), onDiscardPending: ok(), ...overrides } as Required<RecordingActions>;
}

/** A command the test settles by hand, to look at the panel while it is on its way. */
function deferred() {
  let settle: (reply: RecordingCommandResult) => void = () => undefined;
  let fail: (error: Error) => void = () => undefined;
  const send = vi.fn(
    () =>
      new Promise<RecordingCommandResult>((resolve, reject) => {
        settle = resolve;
        fail = reject;
      }),
  );
  return { send, settle: (reply: RecordingCommandResult) => act(async () => settle(reply)), fail: (error: Error) => act(async () => fail(error)) };
}

function panel(overrides: Partial<RecordingPanelProps> = {}) {
  const props: RecordingPanelProps = {
    recordingSnapshot: heldSnapshot(SEALED),
    actions: actions(),
    operatorToken: "alex",
    setOperatorToken: vi.fn(),
    clearOperatorToken: vi.fn(),
    controlToken: "<test-token>",
    setControlToken: vi.fn(),
    clearControlToken: vi.fn(),
    ...overrides,
  };
  const view = render(<RecordingPanel {...props} />);
  return { props, update: (next: Partial<RecordingPanelProps>) => view.rerender(<RecordingPanel {...props} {...next} />) };
}

const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement;

describe("recovering a pending take", () => {
  it("sends Recover for that take of the current batch, shows it running, and blocks every other control meanwhile", async () => {
    const recover = deferred();
    const onPhaseChange = vi.fn();
    panel({ actions: actions({ onRecoverPending: recover.send }), onPhaseChange });
    fireEvent.click(button("Recover take 1"));
    expect(recover.send).toHaveBeenCalledWith(TARGET);
    expect(onPhaseChange).toHaveBeenLastCalledWith("recovering");
    expect(button("Recovering…").getAttribute("aria-busy")).toBe("true");
    expect(button(/new batch \(r\)/i).disabled).toBe(true);
    expect(button(/edit task \(t\)/i).title).toBe("Another action is still in progress");
    // A second press while it runs sends nothing.
    fireEvent.click(button("Recovering…"));
    expect(recover.send).toHaveBeenCalledTimes(1);
    await recover.settle(OK);
    expect(onPhaseChange).toHaveBeenLastCalledWith("idle");
  });

  it("shows what became of the take from the snapshot that follows, not from the reply's ok", async () => {
    const { update } = panel();
    await act(async () => fireEvent.click(button("Recover take 1")));
    // "ok" only says the step ran: here the checks rejected the take.
    update({ recordingSnapshot: recordingSnapshot({ rejectedCount: 1, lastResult: takeResult("rejected") }) });
    expect(within(screen.getByRole("region", { name: "Last take" })).getByRole("heading").textContent).toBe("Take 1 rejected, and its media removed0:02");
    expect(screen.queryByRole("button", { name: /Recover take/ })).toBeNull();
  });

  it("shows the backend's refusal beside the take, where the button was pressed", async () => {
    const refused = "This take can be finished once the station is set up as when it was recorded: the same cameras and settings.";
    panel({ actions: actions({ onRecoverPending: vi.fn(async (): Promise<RecordingCommandResult> => ({ outcome: "rejected", reason: refused })) }) });
    await act(async () => fireEvent.click(button("Recover take 1")));
    expect(within(screen.getByRole("group", { name: "Take 1: what can be done" })).getByRole("alert").textContent).toBe(refused);
    // Said once: the panel's own feedback line stays empty.
    expect(document.querySelector(".recording-feedback")).toBeNull();
    expect(button("Recover take 1").getAttribute("aria-busy")).toBe("false");
  });

  it("falls back to the panel's feedback line when the take the answer was for is no longer shown", async () => {
    const { update } = panel({ actions: actions({ onRecoverPending: vi.fn(async (): Promise<RecordingCommandResult> => ({ outcome: "rejected", reason: "That take is no longer pending." })) }) });
    await act(async () => fireEvent.click(button("Recover take 1")));
    update({ recordingSnapshot: recordingSnapshot({ lastResult: takeResult("discarded") }) });
    expect(document.querySelector(".recording-feedback")?.textContent).toBe("That take is no longer pending.");
  });

  it("treats a lost reply as an unknown outcome: everything stays blocked until a snapshot says what happened", async () => {
    const recover = deferred();
    const onPhaseChange = vi.fn();
    const { update } = panel({ actions: actions({ onRecoverPending: recover.send }), onPhaseChange });
    fireEvent.click(button("Recover take 1"));
    await recover.fail(new RecordingCommandUncertainError("connection lost before a reply arrived"));
    expect(onPhaseChange).toHaveBeenLastCalledWith("uncertain");
    expect(within(screen.getByRole("group", { name: "Take 1: what can be done" })).getByRole("alert").textContent).toBe("connection lost before a reply arrived");
    expect(button("Recover take 1").disabled).toBe(true);
    expect(button("Discard take 1").disabled).toBe(true);
    // The next snapshot shows the take was in fact kept.
    update({ recordingSnapshot: recordingSnapshot({ savedCount: 1, lastResult: takeResult("kept"), revision: 2 }) });
    expect(onPhaseChange).toHaveBeenLastCalledWith("idle");
    expect(within(screen.getByRole("region", { name: "Last take" })).getByRole("heading").textContent).toBe("Take 1 kept0:02");
  });

  it("draws no Recover for a take that cannot be recovered, and no Discard for one that may not be discarded", () => {
    const { update } = panel({ recordingSnapshot: heldSnapshot() });
    expect(screen.queryByRole("button", { name: "Recover take 1" })).toBeNull();
    expect(button("Discard take 1").disabled).toBe(false);
    update({ recordingSnapshot: heldSnapshot(pendingTake({ discardable: false })) });
    expect(screen.queryByRole("button", { name: /take 1/ })).toBeNull();
  });

  it.each([
    ["an operator name", { operatorToken: null }, "Enter an operator name before using recording controls"],
    ["the control token", { controlToken: null }, "Enter the recording control token before using recording controls"],
  ])("sends neither command without %s, and says why in words", (_what, missing, reason) => {
    const given = actions();
    panel({ actions: given, ...missing });
    const group = screen.getByRole("group", { name: "Take 1: what can be done" });
    expect(within(group).getByText(reason)).toBeTruthy();
    expect(button("Recover take 1").disabled).toBe(true);
    expect(button("Discard take 1").disabled).toBe(true);
  });

  it("holds both buttons while the page has no handler for them", () => {
    panel({ actions: { onNewBatch: vi.fn(async () => OK) } });
    expect(button("Discard take 1").disabled).toBe(true);
    expect(screen.getByText("Recover and Discard are not available yet")).toBeTruthy();
  });
});

describe("discarding a pending take", () => {
  it("asks first, naming the take and what is removed, and sends nothing until answered", () => {
    const given = actions();
    const onModalChange = vi.fn();
    panel({ actions: given, onModalChange });
    fireEvent.click(button("Discard take 1"));
    const question = screen.getByRole("alertdialog", { name: "Discard take 1?" });
    expect(within(question).getByText("This removes the take's recorded video and tracking data from this station. It cannot be undone.")).toBeTruthy();
    expect(Array.from(question.querySelectorAll("dd")).map((fact) => fact.textContent)).toEqual([SESSION, "Pour water.", "alex", "0:02"]);
    expect(within(question).getByText(RECOVER_RUNS_CHECKS)).toBeTruthy();
    expect(given.onDiscardPending).not.toHaveBeenCalled();
    expect(onModalChange).toHaveBeenLastCalledWith(true);
    // The question is outside the panel, so it stays usable while the page behind it is inert.
    expect(document.querySelector(".recording-panel")?.contains(question)).toBe(false);
  });

  it("moves focus to the safe answer, holds it inside the question, and returns it to the button when the take is kept", () => {
    const given = actions();
    const onModalChange = vi.fn();
    panel({ actions: given, onModalChange });
    const discard = button("Discard take 1");
    discard.focus();
    fireEvent.click(discard);
    const question = screen.getByRole("alertdialog");
    const keep = within(question).getByRole("button", { name: "Keep the take" });
    const confirm = within(question).getByRole("button", { name: "Discard take 1" });
    expect(document.activeElement).toBe(keep);
    fireEvent.keyDown(keep, { key: "Tab" });
    expect(document.activeElement).toBe(confirm);
    fireEvent.keyDown(confirm, { key: "Tab" });
    expect(document.activeElement).toBe(keep);
    // Focus sent to the page behind comes back.
    button(/new batch \(r\)/i).focus();
    expect(question.contains(document.activeElement)).toBe(true);
    fireEvent.click(keep);
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(given.onDiscardPending).not.toHaveBeenCalled();
    expect(onModalChange).toHaveBeenLastCalledWith(false);
    expect(document.activeElement).toBe(discard);
  });

  it("keeps the take on Escape and on a click outside the question", () => {
    const given = actions();
    panel({ actions: given });
    fireEvent.click(button("Discard take 1"));
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(screen.queryByRole("alertdialog")).toBeNull();
    fireEvent.click(button("Discard take 1"));
    fireEvent.click(document.querySelector(".discard-take-backdrop") as Element);
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(given.onDiscardPending).not.toHaveBeenCalled();
  });

  it("suspends the recording shortcuts while the question is open, wherever focus is", () => {
    const given = actions();
    panel({ actions: given });
    fireEvent.click(button("Discard take 1"));
    // New batch would leave the take behind in an earlier session; the task editor would take the keyboard.
    for (const key of ["r", "t", "s", "w", "a"]) fireEvent.keyDown(window, { key });
    expect(given.onNewBatch).not.toHaveBeenCalled();
    expect(screen.queryByLabelText("Task name")).toBeNull();
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Keep the take" }));
    // With the question answered the shortcuts work again.
    fireEvent.keyDown(window, { key: "t" });
    expect(screen.getByLabelText("Task name")).toBeTruthy();
  });

  it("sends Discard for that take once the operator confirms, and shows it running", async () => {
    const discard = deferred();
    const onPhaseChange = vi.fn();
    panel({ actions: actions({ onDiscardPending: discard.send }), onPhaseChange });
    fireEvent.click(button("Discard take 1"));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard take 1" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(discard.send).toHaveBeenCalledWith(TARGET);
    expect(onPhaseChange).toHaveBeenLastCalledWith("discardingPending");
    expect(button("Discarding…").getAttribute("aria-busy")).toBe("true");
    await discard.settle(OK);
    expect(onPhaseChange).toHaveBeenLastCalledWith("idle");
  });

  it("closes the question when another viewer resolves the take meanwhile", () => {
    const given = actions();
    const { update } = panel({ actions: given });
    fireEvent.click(button("Discard take 1"));
    update({ recordingSnapshot: recordingSnapshot({ savedCount: 1, lastResult: takeResult("kept"), revision: 2 }) });
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(given.onDiscardPending).not.toHaveBeenCalled();
  });

  it("never uses the browser's own confirm for a pending take", () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    panel();
    fireEvent.click(button("Discard take 1"));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard take 1" }));
    expect(confirm).not.toHaveBeenCalled();
    confirm.mockRestore();
  });
});

describe("where the last take's outcome is drawn", () => {
  it("is the panel itself when the page gives no place for it", () => {
    panel({ recordingSnapshot: recordingSnapshot({ lastResult: takeResult("flagged") }) });
    expect(document.querySelector(".recording-panel .take-outcome")).not.toBeNull();
  });

  it("is the place the page gives, and nowhere while that place is not there yet", () => {
    const slot = document.createElement("div");
    document.body.append(slot);
    const { update } = panel({ recordingSnapshot: recordingSnapshot({ lastResult: takeResult("flagged") }), outcomeSlot: null });
    expect(document.querySelector(".take-outcome")).toBeNull();
    update({ outcomeSlot: slot });
    expect(slot.querySelector(".take-outcome")).not.toBeNull();
    expect(document.querySelector(".recording-panel .take-outcome")).toBeNull();
    slot.remove();
  });

  it("counts the takes of earlier sessions and opens their list when asked", () => {
    const onReviewEarlier = vi.fn();
    panel({ recordingSnapshot: recordingSnapshot({ pendingTakes: [earlierTake()] }), onReviewEarlier });
    fireEvent.click(button("Review in End of day"));
    expect(onReviewEarlier).toHaveBeenCalledTimes(1);
  });
});

describe("a take whose video encoder did not stop", () => {
  const RESTART = "A video encoder was still running when the take was stopped -- discard the take again; if that fails, restart the backend";

  it("offers Discard for a take whose encoder a discard stops, and holds New batch until it is discarded", () => {
    const given = actions();
    panel({ recordingSnapshot: heldSnapshot(takeWithVideoInDoubt()), actions: given });
    expect(screen.getByText(DISCARD_STOPS_ENCODER)).toBeTruthy();
    expect(button("Discard take 1").disabled).toBe(false);
    expect(screen.queryByRole("button", { name: /^Recover take/ })).toBeNull();
    // A new batch could not close the take's session; the reason says what would let it.
    expect([button(/new batch \(r\)/i).disabled, button(/new batch \(r\)/i).title]).toEqual([true, "Discard the interrupted take first -- its video encoder did not confirm that it stopped, so a new batch cannot close its session"]);
    fireEvent.keyDown(window, { key: "r" });
    expect(given.onNewBatch).not.toHaveBeenCalled();
    // Record is held in the header's words for a take that can only be discarded: nothing says to recover it,
    // and nothing says to restart.
    expect(button(/record \(s\)/i).title).toBe("An interrupted take is holding Record -- discard it");
    expect(document.body.textContent).not.toContain("restart");
  });

  it("gives Record the header's sentence for an interrupted take, whether it can be recovered or only discarded", () => {
    for (const [take, said] of [
      [SEALED, "An interrupted take is holding Record -- recover or discard it"],
      [takeWithVideoInDoubt(), "An interrupted take is holding Record -- discard it"],
    ] as const) {
      const snapshot = heldSnapshot(take);
      panel({ recordingSnapshot: snapshot });
      // One sentence in both places: the header's hint is what the button gives as its reason.
      expect(deriveRecIndicator(snapshot, true).hint).toBe(said);
      expect(button(/record \(s\)/i).title).toBe(said);
      cleanup();
    }
  });

  it("holds Record and New batch for a take whose encoder outlived a kill, sends neither by key, and offers Discard", () => {
    const given = actions();
    panel({ recordingSnapshot: heldSnapshot(takeHeldByEncoder()), actions: given });
    // A new batch cannot close the session of such a take: the backend would refuse it and fail the session.
    for (const name of [/record \(s\)/i, /new batch \(r\)/i]) expect([button(name).disabled, button(name).title]).toEqual([true, RESTART]);
    for (const key of ["s", "s", "r"]) fireEvent.keyDown(window, { key });
    expect(given.onStartEpisode).not.toHaveBeenCalled();
    expect(given.onNewBatch).not.toHaveBeenCalled();
    expect(button("Discard take 1").disabled).toBe(false);
    expect(screen.queryByRole("button", { name: /^Recover take/ })).toBeNull();
  });

  it("still offers New batch for an interrupted take that can be resolved", () => {
    panel({ recordingSnapshot: heldSnapshot(pendingTake()) });
    expect(button(/new batch \(r\)/i).disabled).toBe(false);
  });
});
