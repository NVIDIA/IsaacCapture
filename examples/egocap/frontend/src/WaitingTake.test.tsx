// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The take that holds the recorder, as a calibration tool shows it: the page's own Recover and Discard for it. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import type { PendingTakeControls } from "./PendingTakesCard";
import { CAMERA_STOPPED, DISCARD_STOPS_ENCODER, ENCODER_NOT_STOPPED, NOT_FINISHED, ONLY_DISCARD, RECOVER_RUNS_CHECKS, RESTART_NOTE, SESSION, earlierTake, pendingTake, rejectedDataTake, takeHeldByEncoder, takeResult, takeWithVideoInDoubt } from "./recordingTestDoubles";
import type { PendingTake, RecordingCommandResult } from "./recordingTypes";
import { HELD_UNTIL_DISCARDED, HELD_UNTIL_RESTART, HOLDS_THE_RECORDER, WaitingTake, takeHoldingRecorder } from "./WaitingTake";

afterEach(cleanup);

/** The page's takes and commands, each command a spy that answers as told. */
function controlsOf(takes: PendingTake[], overrides: Partial<Pick<PendingTakeControls, "lastResult" | "blockedReason">> = {}) {
  const ok: RecordingCommandResult = { outcome: "ok", reason: null };
  return { takes, lastResult: null, blockedReason: null, recover: vi.fn(async (_take: PendingTake) => ok), discard: vi.fn(async (_take: PendingTake) => ok), ...overrides };
}

function renderWaiting(controls: PendingTakeControls) {
  const onQuestionChange = vi.fn();
  const utils = render(<WaitingTake controls={controls} onQuestionChange={onQuestionChange} />);
  return { ...utils, onQuestionChange, show: (next: PendingTakeControls) => utils.rerender(<WaitingTake controls={next} onQuestionChange={onQuestionChange} />) };
}

const block = () => screen.getByRole("region", { name: "Take holding the recorder" });
const question = () => screen.queryByRole("alertdialog");
/** Let the answer to a command arrive. */
const settle = () => act(async () => {});

describe("the take that holds the recorder", () => {
  it("is the open session's unresolved take, and no other take that waits", () => {
    const held = pendingTake();
    expect(takeHoldingRecorder(controlsOf([rejectedDataTake(), earlierTake(), held]))).toBe(held);
    // Takes that hold nothing, a row the page could not read, no takes and no page are not it.
    expect(takeHoldingRecorder(controlsOf([rejectedDataTake(), earlierTake()]))).toBeNull();
    expect(takeHoldingRecorder(controlsOf([pendingTake({ episodeId: "", unreadable: "a row with no id" })]))).toBeNull();
    expect(takeHoldingRecorder(controlsOf([]))).toBeNull();
    expect(takeHoldingRecorder(null)).toBeNull();
  });

  it("draws nothing while no take holds the recorder", () => {
    const { container } = renderWaiting(controlsOf([rejectedDataTake(), earlierTake()]));
    expect(container.childElementCount).toBe(0);
  });

  it("names the take, says why it waits in the backend's sentence, and offers the page's Discard for one that can only be discarded", () => {
    renderWaiting(controlsOf([pendingTake()]));
    expect(within(block()).getByRole("heading").textContent).toBe(`Take 1 was interrupted and is waiting${SESSION} · Pour water. · alex`);
    expect(within(block()).getByText(CAMERA_STOPPED)).toBeTruthy();
    expect(HOLDS_THE_RECORDER).toEqual({
      take: "The recorder starts no take, this tool's included, until this one is recovered or discarded. These are the recording page's own buttons for it.",
      calibration: "No glove calibration starts until this take is recovered or discarded. These are the recording page's own buttons for it.",
    });
    expect(within(block()).getByText(HOLDS_THE_RECORDER.take)).toBeTruthy();
    // The backend's note of what can be done, and only the button the backend allows.
    expect(within(block()).getByText(ONLY_DISCARD)).toBeTruthy();
    expect(within(block()).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1"]);
  });

  it("says in a tool that records no take that it is the glove calibration the take holds back", () => {
    render(<WaitingTake controls={controlsOf([pendingTake()])} holds="calibration" onQuestionChange={vi.fn()} />);
    expect(within(block()).getByText(HOLDS_THE_RECORDER.calibration)).toBeTruthy();
    expect(block().textContent).not.toContain("this tool's included");
  });

  it.each(["take", "calibration"] as const)("offers the page's Discard for a take whose video encoder outlived a kill, and says the %s waits for it or for a restart", (holds) => {
    render(<WaitingTake controls={controlsOf([takeHeldByEncoder()])} holds={holds} onQuestionChange={vi.fn()} />);
    expect(HELD_UNTIL_RESTART).toEqual({
      take: "The recorder starts no take, this tool's included, until this one is discarded or the backend is restarted. Discard is the recording page's own button for it.",
      calibration: "No glove calibration starts until this take is discarded or the backend is restarted. Discard is the recording page's own button for it.",
    });
    // The backend's two sentences, and the tool's own of what it holds back.
    expect(Array.from(block().querySelectorAll("p")).map((line) => line.textContent)).toEqual([ENCODER_NOT_STOPPED, HELD_UNTIL_RESTART[holds], RESTART_NOTE]);
    expect(within(block()).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1"]);
    expect(block().textContent).not.toContain("recovered or discarded");
  });

  it("offers the page's Discard for a take whose encoder a discard stops, with the backend's note, and no word of a restart", () => {
    renderWaiting(controlsOf([takeWithVideoInDoubt()]));
    expect(HELD_UNTIL_DISCARDED).toEqual({
      take: "The recorder starts no take, this tool's included, until this one is discarded. Discard is the recording page's own button for it.",
      calibration: "No glove calibration starts until this take is discarded. Discard is the recording page's own button for it.",
    });
    expect(Array.from(block().querySelectorAll("p")).map((line) => line.textContent)).toEqual([NOT_FINISHED, HELD_UNTIL_DISCARDED.take, DISCARD_STOPS_ENCODER]);
    expect(within(block()).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1"]);
    expect(block().textContent).not.toContain("restart");
    // Recover is not among the buttons, so no sentence names it.
    expect(block().textContent).not.toContain("recovered");
  });

  it("offers Recover as well for a take that can be finished, and sends it for that take", async () => {
    const take = pendingTake({ phase: "SEALED", recoverable: true, recoverNote: RECOVER_RUNS_CHECKS, durationMs: 12_000 });
    const controls = controlsOf([take]);
    renderWaiting(controls);
    expect(within(block()).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1", "Recover take 1"]);
    fireEvent.click(screen.getByRole("button", { name: "Recover take 1" }));
    expect(controls.recover).toHaveBeenCalledWith(take);
    expect(screen.getByRole("button", { name: "Recovering…" }).getAttribute("aria-busy")).toBe("true");
    // One command at a time: a second press, and a discard, wait for the first to answer.
    fireEvent.click(screen.getByRole("button", { name: "Recovering…" }));
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    expect(question()).toBeNull();
    expect(controls.recover).toHaveBeenCalledTimes(1);
    await settle();
    expect(controls.discard).not.toHaveBeenCalled();
  });

  it("asks before it discards, keeps the take on the safe answer, and sends Discard only on the other", async () => {
    const take = pendingTake();
    const controls = controlsOf([take]);
    const { onQuestionChange } = renderWaiting(controls);
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    const asked = screen.getByRole("alertdialog", { name: "Discard take 1?" });
    expect(onQuestionChange).toHaveBeenLastCalledWith(true);
    // The question is the page's own, outside the tool's box.
    expect(block().contains(asked)).toBe(false);
    fireEvent.click(within(asked).getByRole("button", { name: "Keep the take" }));
    expect(question()).toBeNull();
    expect(onQuestionChange).toHaveBeenLastCalledWith(false);
    expect(controls.discard).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard take 1" }));
    expect(controls.discard).toHaveBeenCalledWith(take);
    expect(question()).toBeNull();
    await settle();
  });

  it("asks the page's rule again when the question is answered, and sends no Discard the page would by then refuse", async () => {
    const take = pendingTake();
    const controls = controlsOf([take]);
    const { show } = renderWaiting(controls);
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    // While the question is open the page comes to hold both commands, as it does while a take is being recorded.
    show({ ...controls, blockedReason: "Finish the take being recorded first" });
    expect(question()).not.toBeNull();
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard take 1" }));
    await settle();
    expect(controls.discard).not.toHaveBeenCalled();
    // The question is answered and gone; the take still waits, with the page's reason beside its held button.
    expect(question()).toBeNull();
    expect((screen.getByRole("button", { name: "Discard take 1" }) as HTMLButtonElement).disabled).toBe(true);
    expect(within(block()).getByText(/Finish the take being recorded first/)).toBeTruthy();
  });

  it("tells the tool while a command it sent is on its way, and that it is not once the answer came or the tool left", async () => {
    const take = pendingTake({ phase: "SEALED", recoverable: true, recoverNote: RECOVER_RUNS_CHECKS });
    const controls = controlsOf([take]);
    let answer: (reply: RecordingCommandResult) => void = () => undefined;
    controls.recover.mockImplementation(() => new Promise<RecordingCommandResult>((resolve) => (answer = resolve)));
    const onCommandChange = vi.fn();
    const { unmount } = render(<WaitingTake controls={controls} onQuestionChange={vi.fn()} onCommandChange={onCommandChange} />);
    expect(onCommandChange).toHaveBeenLastCalledWith(false);
    fireEvent.click(screen.getByRole("button", { name: "Recover take 1" }));
    expect(onCommandChange).toHaveBeenLastCalledWith(true);
    await act(async () => answer({ outcome: "ok", reason: null }));
    expect(onCommandChange).toHaveBeenLastCalledWith(false);
    // Leaving while one is on its way tells the tool as well.
    fireEvent.click(screen.getByRole("button", { name: "Recover take 1" }));
    expect(onCommandChange).toHaveBeenLastCalledWith(true);
    unmount();
    expect(onCommandChange).toHaveBeenLastCalledWith(false);
  });

  it("answers Escape over the question by keeping the take, before the tool under it hears the key", () => {
    const tool = vi.fn();
    window.addEventListener("keydown", tool);
    const controls = controlsOf([pendingTake()]);
    renderWaiting(controls);
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "Escape" });
    expect(question()).toBeNull();
    expect(controls.discard).not.toHaveBeenCalled();
    // The tool's own Escape, which closes it, never ran for that press; with no question open it does.
    expect(tool).not.toHaveBeenCalled();
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(tool).toHaveBeenCalledTimes(1);
    window.removeEventListener("keydown", tool);
  });

  it("holds both buttons with the page's own reason while the page may send neither command", () => {
    const controls = controlsOf([pendingTake({ phase: "SEALED", recoverable: true, recoverNote: RECOVER_RUNS_CHECKS })], { blockedReason: "Enter the control token in the recording panel" });
    renderWaiting(controls);
    expect(within(block()).getAllByRole("button").map((button) => (button as HTMLButtonElement).disabled)).toEqual([true, true]);
    expect(within(block()).getByText(/Enter the control token in the recording panel/)).toBeTruthy();
  });

  it("shows the backend's sentence when it refuses, or why the answer is not known, beside the take", async () => {
    const take = pendingTake({ phase: "SEALED", recoverable: true, recoverNote: RECOVER_RUNS_CHECKS });
    const controls = controlsOf([take]);
    controls.recover.mockResolvedValueOnce({ outcome: "rejected", reason: "This take can be finished once the station is set up as when it was recorded." });
    renderWaiting(controls);
    fireEvent.click(screen.getByRole("button", { name: "Recover take 1" }));
    await settle();
    expect(within(block()).getByText(/This take can be finished once the station is set up as when it was recorded\./)).toBeTruthy();
    controls.recover.mockResolvedValueOnce({ outcome: "rejected", reason: null });
    fireEvent.click(screen.getByRole("button", { name: "Recover take 1" }));
    await settle();
    expect(within(block()).getByText(/The backend refused and gave no reason\./)).toBeTruthy();
    controls.recover.mockRejectedValueOnce(new Error("not connected"));
    fireEvent.click(screen.getByRole("button", { name: "Recover take 1" }));
    await settle();
    expect(within(block()).getByText(/not connected/)).toBeTruthy();
    // The take still waits: its buttons are back.
    expect(within(block()).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1", "Recover take 1"]);
  });

  it("says what became of the take once it was resolved from here, and nothing of a take that ended before", async () => {
    const take = pendingTake();
    const controls = controlsOf([take], { lastResult: takeResult("interrupted") });
    const { show } = renderWaiting(controls);
    // The last result is the interruption itself: it is not shown as something resolved here.
    expect(block().querySelector(".take-outcome-body")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard take 1" }));
    await settle();
    // The page's next snapshot: the take is gone, and its result is the last.
    show({ ...controls, takes: [], lastResult: takeResult("discarded") });
    expect(within(block()).getByRole("heading").textContent).toMatch(/^Take 1 discarded/);
    expect(screen.queryByRole("button")).toBeNull();
    cleanup();
    // A tool opened after a take was discarded elsewhere has nothing to say of it.
    expect(renderWaiting(controlsOf([], { lastResult: takeResult("discarded") })).container.childElementCount).toBe(0);
  });

  it("drops the question when another viewer resolved the take meanwhile", () => {
    const controls = controlsOf([pendingTake()]);
    const { show, onQuestionChange } = renderWaiting(controls);
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    expect(question()).not.toBeNull();
    show({ ...controls, takes: [] });
    expect(question()).toBeNull();
    expect(onQuestionChange).toHaveBeenLastCalledWith(false);
  });

  it("tells the tool the question is closed when it leaves with the question open", () => {
    const { onQuestionChange, unmount } = renderWaiting(controlsOf([pendingTake()]));
    fireEvent.click(screen.getByRole("button", { name: "Discard take 1" }));
    unmount();
    expect(onQuestionChange).toHaveBeenLastCalledWith(false);
  });
});
