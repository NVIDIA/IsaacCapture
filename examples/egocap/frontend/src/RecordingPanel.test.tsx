// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Component-level tests for RecordingPanel: the honest no-backend default
 * (never a fabricated success state), buttons/shortcuts sharing the same
 * eligibility guard, the inline task editor seeding from the supplied
 * current task text (not local form state, since there is none), Save
 * showing its real outcome instead of silently doing nothing, Discard
 * acting immediately with no confirmation dialog, and New batch's
 * stricter idle-only guard plus preserved task text on success.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { END_PRACTICE_QUESTION, RecordingPanel } from "./RecordingPanel";
import { RecordingCommandUncertainError } from "./useCaptureSession";
import type { RecordingActions, RecordingSnapshot } from "./recordingTypes";
import { RECORDER_CANNOT_WRITE, takeResult } from "./recordingTestDoubles";
import { SECOND_PRESS_MS, pressTwiceWords } from "./secondPress";

afterEach(() => {
  cleanup();
});

// Required props every test needs but most don't care about -- spread
// first so a test exercising the operator or control-token gate itself can
// still override any of these with an explicit prop after the spread.
const defaultOperatorProps = {
  operatorToken: "<test-operator>",
  setOperatorToken: vi.fn(),
  clearOperatorToken: vi.fn(),
  controlToken: "<test-token>",
  setControlToken: vi.fn(),
  clearControlToken: vi.fn(),
};

function activeSnapshot(overrides: Partial<RecordingSnapshot> = {}): RecordingSnapshot {
  return {
    batchId: "b1",
    episodePhase: "IDLE",
    currentEpisodeId: null,
    currentEpisodeElapsedMs: null,
    currentEpisodeEnding: false,
    taskText: "Pour water into the cup.",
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
    revision: 0,
    ...overrides,
  };
}

function statusText(): string {
  return document.querySelector(".recording-status")?.textContent ?? "";
}

describe("RecordingPanel", () => {
  it("with no recording backend connected, every control is disabled -- with no hardcoded banner describing WHY (that's never this component's call)", () => {
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={null} />);

    // No special "not connected" banner -- a backend-implementation detail
    // the frontend must never know or render; see recordingEligibility's
    // own per-control reasons instead (checked below via title).
    expect(screen.queryByText(/not connected/i)).toBeNull();
    expect(screen.queryByText(/no data is recorded/i)).toBeNull();
    for (const name of [/record \(s\)/i, /stop\/save \(w\)/i, /discard \(a\)/i, /edit task \(t\)/i, /new batch \(r\)/i]) {
      expect((screen.getByRole("button", { name }) as HTMLButtonElement).disabled).toBe(true);
    }
  });

  it("keeps Stop/Save and Discard for the take being recorded while the backend is not ready for another take", async () => {
    const onStopEpisode = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const onDiscardEpisode = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    // The backend can say it is not ready while a take goes on (it could not write to the recordings folder for
    // a moment); it does not interrupt the take, so the take must still be stoppable from the page.
    const recording = activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "ep-1", currentEpisodeElapsedMs: 3000, readyToRecord: false, notReadyReason: RECORDER_CANNOT_WRITE });
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={recording} actions={{ onStartEpisode: vi.fn(), onStopEpisode, onDiscardEpisode }} />);
    const stop = screen.getByRole("button", { name: /stop\/save \(w\)/i }) as HTMLButtonElement;
    expect(stop.disabled).toBe(false);
    expect((screen.getByRole("button", { name: /discard \(a\)/i }) as HTMLButtonElement).disabled).toBe(false);
    // Nothing on the panel says the take failed or waits to be recovered.
    expect(statusText()).toContain("Recording");
    expect(statusText()).not.toContain("Recovery required");
    expect(screen.queryByRole("region", { name: "Last take" })).toBeNull();
    await act(async () => {
      fireEvent.keyDown(window, { key: "w" });
    });
    expect(onStopEpisode).toHaveBeenCalledWith({ batchId: "b1", episodeId: "ep-1" });
  });

  it("gives the backend's reason on Record once that take is over and the backend is still not ready", () => {
    const idle = activeSnapshot({ readyToRecord: false, notReadyReason: RECORDER_CANNOT_WRITE });
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={idle} actions={{ onStartEpisode: vi.fn() }} />);
    const record = screen.getByRole("button", { name: /record \(s\)/i }) as HTMLButtonElement;
    expect(record.disabled).toBe(true);
    expect(record.title).toBe(RECORDER_CANNOT_WRITE);
  });

  it("with every action wired but no backend snapshot, Edit task is disabled too and the status line invents no values", () => {
    const noop = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={null}
        actions={{ onSetTask: noop, onStartEpisode: noop, onStopEpisode: noop, onDiscardEpisode: noop, onNewBatch: noop }}
      />,
    );
    for (const name of [/record \(s\)/i, /stop\/save \(w\)/i, /discard \(a\)/i, /edit task \(t\)/i, /new batch \(r\)/i]) {
      expect((screen.getByRole("button", { name }) as HTMLButtonElement).disabled).toBe(true);
    }
    const status = document.querySelector(".recording-status")?.textContent ?? "";
    expect(status).toContain("Episode: —");
    expect(status).toContain("Task: —");
    expect(status).toContain("Saved: —");
    expect(status).not.toMatch(/unset|Saved: 0/);
  });

  it("while an episode is recording, Record explains that one is already active, not that sources are not ready", () => {
    const noop = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1", readyToRecord: false })}
        actions={{ onStartEpisode: noop }}
      />,
    );
    const record = screen.getByRole("button", { name: /record \(s\)/i }) as HTMLButtonElement;
    expect(record.disabled).toBe(true);
    expect(record.title).toBe("An episode is already active");
  });

  it("with no task set, Record says to set a task first", () => {
    const noop = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ taskText: "", readyToRecord: false })}
        actions={{ onStartEpisode: noop }}
      />,
    );
    const record = screen.getByRole("button", { name: /record \(s\)/i }) as HTMLButtonElement;
    expect(record.disabled).toBe(true);
    expect(record.title).toBe("Set a task first");
  });

  it("with a whitespace-only task, Record still says to set a task first", () => {
    const noop = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ taskText: "   ", readyToRecord: false })}
        actions={{ onStartEpisode: noop }}
      />,
    );
    const record = screen.getByRole("button", { name: /record \(s\)/i }) as HTMLButtonElement;
    expect(record.disabled).toBe(true);
    expect(record.title).toBe("Set a task first");
  });

  it("with a task set but sources not ready, Record explains that, not the task gate", () => {
    const noop = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ readyToRecord: false })}
        actions={{ onStartEpisode: noop }}
      />,
    );
    const record = screen.getByRole("button", { name: /record \(s\)/i }) as HTMLButtonElement;
    expect(record.disabled).toBe(true);
    expect(record.title).toBe("Required sources not ready");
  });

  it("Record gives the backend's own reason when it has one", () => {
    const noop = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ readyToRecord: false, notReadyReason: "station 'Bench A': no camera is assigned to the ego (head) role" })}
        actions={{ onStartEpisode: noop }}
      />,
    );
    const record = screen.getByRole("button", { name: /record \(s\)/i }) as HTMLButtonElement;
    expect(record.disabled).toBe(true);
    expect(record.title).toBe("Station 'Bench A': no camera is assigned to the ego (head) role");
  });

  it("after an interrupted take, Record points to recovering or discarding it, not to New batch", () => {
    const noop = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false })}
        actions={{ onStartEpisode: noop, onNewBatch: noop }}
      />,
    );
    expect((screen.getByRole("button", { name: /record \(s\)/i }) as HTMLButtonElement).title).toBe(
      "An interrupted take is holding Record -- recover or discard it",
    );
    expect((screen.getByRole("button", { name: /new batch \(r\)/i }) as HTMLButtonElement).disabled).toBe(false);
    expect(document.querySelector(".recording-status")?.textContent ?? "").toContain("Recovery required");
  });

  it("there is no End session/Quit control at all", () => {
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} />);
    expect(screen.queryByRole("button", { name: /end session/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /quit/i })).toBeNull();
  });

  it("one click on Record, and S pressed twice, both go through the same eligibility guard to the same target", async () => {
    const onStartEpisode = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onStartEpisode }} />);

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /record \(s\)/i }));
    });
    expect(onStartEpisode).toHaveBeenCalledTimes(1);
    expect(onStartEpisode).toHaveBeenCalledWith({ batchId: "b1" });
    // That take is over; the next is started by key.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ revision: 2 })} actions={{ onStartEpisode }} />);

    await act(async () => {
      fireEvent.keyDown(window, { key: "s" });
      fireEvent.keyDown(window, { key: "s" });
    });
    expect(onStartEpisode).toHaveBeenCalledTimes(2);
    expect(onStartEpisode).toHaveBeenLastCalledWith({ batchId: "b1" });
  });

  it("Discard acts immediately -- no confirmation dialog appears", async () => {
    const onDiscardEpisode = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1" })}
        actions={{ onDiscardEpisode }}
      />,
    );

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /discard \(a\)/i }));
    });
    expect(onDiscardEpisode).toHaveBeenCalledWith({ batchId: "b1", episodeId: "e1" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("New batch is disabled while recording, with the specific guidance reason, and its 'r' shortcut no-ops too", async () => {
    const onNewBatch = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1" })}
        actions={{ onNewBatch }}
      />,
    );

    const newBatchButton = screen.getByRole("button", { name: /new batch \(r\)/i }) as HTMLButtonElement;
    expect(newBatchButton.disabled).toBe(true);
    expect(newBatchButton.title).toMatch(/stop\/save or discard the current take first/i);

    fireEvent.keyDown(window, { key: "r" });
    expect(onNewBatch).not.toHaveBeenCalled();
  });

  it("a successful New batch preserves task text and resets totals via the next observed snapshot", async () => {
    const onNewBatch = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { rerender } = render(
      <RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ savedCount: 3 })} actions={{ onNewBatch }} />,
    );

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /new batch \(r\)/i }));
      rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ batchId: "b2" })} actions={{ onNewBatch }} />);
    });

    expect(onNewBatch).toHaveBeenCalledWith({ batchId: "b1" }, false);
    expect(statusText()).toMatch(/Saved: 0/);
    expect(statusText()).toMatch(/Pour water into the cup\./);
  });

  it("the inline task editor seeds from the supplied current task text, and Escape cancels back to it", () => {
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ taskText: "Fold the towel." })} actions={{ onSetTask: vi.fn() }} />);

    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    const input = screen.getByDisplayValue("Fold the towel.") as HTMLInputElement;

    fireEvent.change(input, { target: { value: "something unsaved" } });
    fireEvent.keyDown(input, { key: "Escape" });

    expect(screen.queryByDisplayValue("something unsaved")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    expect(screen.getByDisplayValue("Fold the towel.")).not.toBeNull();
  });

  it("an unsaved task-edit draft survives a batch change, with a visible context-change indication", async () => {
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask: vi.fn() }} />);

    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    const input = screen.getByDisplayValue("Pour water into the cup.") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "still typing" } });

    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ batchId: "b2" })} actions={{ onSetTask: vi.fn() }} />);

    expect(screen.getByDisplayValue("still typing")).not.toBeNull(); // not silently discarded/committed
    expect(screen.getByText(/batch changed since you started editing/i)).not.toBeNull();
  });

  it("without a backend snapshot Edit task cannot open, so there is no Save that could do nothing", () => {
    const onSetTask = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={null} actions={{ onSetTask }} />);

    const edit = screen.getByRole("button", { name: /edit task \(t\)/i }) as HTMLButtonElement;
    expect(edit.disabled).toBe(true);
    fireEvent.click(edit);
    expect(screen.queryByRole("button", { name: /^save$/i })).toBeNull();
    expect(onSetTask).not.toHaveBeenCalled();
  });

  it("a successful Stop/Save is not mislabeled as a stale/discarded target", async () => {
    const onStopEpisode = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { rerender } = render(
      <RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1" })} actions={{ onStopEpisode }} />,
    );

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /stop\/save \(w\)/i }));
      // The backend's own reply clears the episode -- this is the command's
      // OWN success changing the snapshot, not a different actor.
      rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ savedCount: 1 })} actions={{ onStopEpisode }} />);
    });

    expect(screen.queryByText(/target changed/i)).toBeNull();
    expect(screen.queryByText(/discarded/i)).toBeNull();
  });

  it("another viewer's command is reflected via an observed snapshot change, without this viewer sending anything", () => {
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} />);
    expect(statusText()).toMatch(/^Idle/);

    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e9" })} />);
    expect(statusText()).toMatch(/^Recording/);
  });

  it("the elapsed-time display derives from the backend's own monotonic figure, ticks live, and freezes a final duration once stopped", async () => {
    // A real backend-supplied MONOTONIC timing fact (paired with this
    // browser's own receipt-time performance.now()), not a shared
    // wall-clock basis -- safe across machines/clock drift.
    vi.useFakeTimers();
    try {
      const onStartEpisode = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
      const onStopEpisode = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
      const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onStartEpisode, onStopEpisode }} />);

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: /record \(s\)/i }));
        rerender(
          <RecordingPanel {...defaultOperatorProps}
            recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 0 })}
            recordingSnapshotReceivedAtMonotonic={performance.now()}
            actions={{ onStartEpisode, onStopEpisode }}
          />,
        );
      });
      expect(statusText()).toMatch(/Elapsed: 0:00/);

      await act(async () => {
        await vi.advanceTimersByTimeAsync(3000);
      });
      expect(statusText()).toMatch(/Elapsed: 0:03/);

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: /stop\/save \(w\)/i }));
        rerender(
          <RecordingPanel {...defaultOperatorProps}
            recordingSnapshot={activeSnapshot({
              practice: false,
              savedCount: 1,
              lastResult: takeResult("kept", { episodeId: "e1", durationMs: 3000 }),
            })}
            recordingSnapshotReceivedAtMonotonic={performance.now()}
            actions={{ onStartEpisode, onStopEpisode }}
          />,
        );
      });
      // The finished episode's own duration stays visible/accounted for,
      // instead of the elapsed display simply vanishing the instant recording stops.
      expect(statusText()).toMatch(/Elapsed: 0:03/);

      await act(async () => {
        await vi.advanceTimersByTimeAsync(3000);
      });
      // Frozen, not still ticking, once idle again.
      expect(statusText()).toMatch(/Elapsed: 0:03/);
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows the take as recording from the press, while the start is still being answered, and falls back when it is refused", async () => {
    let refuse: (result: { outcome: "rejected"; reason: string }) => void = () => {};
    const onStartEpisode = vi.fn().mockReturnValue(new Promise((resolve) => (refuse = resolve)));
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onStartEpisode }} />);
    const badge = () => document.querySelector(".recording-phase-badge") as HTMLElement;
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /record \(s\)/i }));
    });
    // Nothing is held yet (a take that waits for video from a room, say): the start is only under way.
    expect(badge().textContent).toBe("Starting…");
    expect(statusText()).not.toMatch(/Elapsed/);
    // The backend says it holds the take's data, before the recorder has an episode: the take is being recorded.
    const held = activeSnapshot({ currentEpisodeElapsedMs: 20, readyToRecord: false });
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={held} recordingSnapshotReceivedAtMonotonic={performance.now()} actions={{ onStartEpisode }} />);
    expect(badge().textContent).toBe("Recording");
    expect(badge().className).toContain("recording-phase-badge--recording");
    expect(statusText()).toMatch(/Recording.*Elapsed: 0:00/);
    // The start is refused after all: the panel says what the backend says, with the refusal.
    await act(async () => {
      rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} recordingSnapshotReceivedAtMonotonic={performance.now()} actions={{ onStartEpisode }} />);
      refuse({ outcome: "rejected", reason: "Capture stopped being ready while the take was starting; try again." });
    });
    expect(badge().textContent).toBe("Idle");
    expect(screen.getByText("Capture stopped being ready while the take was starting; try again.")).not.toBeNull();
    expect(statusText()).not.toMatch(/Elapsed/);
  });

  describe("a Stop or a Discard pressed while the take's start is not answered yet", () => {
    type Answer = { outcome: "ok"; reason: null } | { outcome: "rejected"; reason: string };

    /** Presses Record and shows the take as held from the press, its start command still unanswered. */
    async function pressedAndHeld(actions: Pick<RecordingActions, "onStopEpisode" | "onDiscardEpisode">) {
      let answer: (result: Answer) => void = () => {};
      const all: RecordingActions = { onStartEpisode: vi.fn().mockReturnValue(new Promise<Answer>((resolve) => (answer = resolve))), ...actions };
      const view = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={all} />);
      const show = (snapshot: RecordingSnapshot) =>
        view.rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={snapshot} recordingSnapshotReceivedAtMonotonic={performance.now()} actions={all} />);
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: /record \(s\)/i }));
      });
      return { show, answer: (result: Answer) => answer(result) };
    }
    const held = () => activeSnapshot({ currentEpisodeElapsedMs: 20, readyToRecord: false });
    const started = () => activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 900, readyToRecord: false });
    const button = (name: RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement;
    const badge = () => document.querySelector(".recording-phase-badge")?.textContent;

    it("sends the Stop once the start is answered, and says meanwhile that it was pressed", async () => {
      const onStopEpisode = vi.fn().mockReturnValue(new Promise(() => {}));
      const { show, answer } = await pressedAndHeld({ onStopEpisode });
      // Before the backend holds any data the page does not say REC, and the keys are not live.
      expect(button(/stop\/save \(w\)/i).disabled).toBe(true);
      fireEvent.keyDown(window, { key: "w" });
      expect(screen.queryByText(/Stop pressed/)).toBeNull();

      show(held());
      expect(badge()).toBe("Recording");
      expect(button(/stop\/save \(w\)/i).disabled).toBe(false);
      expect(button(/discard \(a\)/i).disabled).toBe(false);
      await act(async () => {
        fireEvent.keyDown(window, { key: "w" });
      });
      expect(screen.getByRole("status").textContent).toBe("Stop pressed: the take is saved as soon as it has started.");
      expect(onStopEpisode).not.toHaveBeenCalled();

      // The answer comes before the snapshot that names the take: the press waits for the name.
      await act(async () => {
        answer({ outcome: "ok", reason: null });
      });
      expect(onStopEpisode).not.toHaveBeenCalled();
      await act(async () => {
        show(started());
      });
      expect(onStopEpisode).toHaveBeenCalledTimes(1);
      expect(onStopEpisode).toHaveBeenCalledWith({ batchId: "b1", episodeId: "e1" });
      expect(badge()).toBe("Saving…");
      expect(screen.queryByText(/Stop pressed/)).toBeNull();
    });

    it("sends the Discard once the start is answered", async () => {
      const onStopEpisode = vi.fn();
      const onDiscardEpisode = vi.fn().mockReturnValue(new Promise(() => {}));
      const { show, answer } = await pressedAndHeld({ onStopEpisode, onDiscardEpisode });
      show(held());
      await act(async () => {
        fireEvent.click(button(/discard \(a\)/i));
      });
      expect(screen.getByRole("status").textContent).toBe("Discard pressed: the take is discarded as soon as it has started.");
      expect(onDiscardEpisode).not.toHaveBeenCalled();
      await act(async () => {
        show(started());
        answer({ outcome: "ok", reason: null });
      });
      expect(onDiscardEpisode).toHaveBeenCalledTimes(1);
      expect(onDiscardEpisode).toHaveBeenCalledWith({ batchId: "b1", episodeId: "e1" });
      expect(onStopEpisode).not.toHaveBeenCalled();
    });

    it.each([
      ["Stop then Discard saves the take", "w", "a", "stop"],
      ["Discard then Stop discards the take", "a", "w", "discard"],
    ])("keeps the first of two presses, as on a take whose start is answered: %s", async (_name, first, second, sent) => {
      const onStopEpisode = vi.fn().mockReturnValue(new Promise(() => {}));
      const onDiscardEpisode = vi.fn().mockReturnValue(new Promise(() => {}));
      const { show, answer } = await pressedAndHeld({ onStopEpisode, onDiscardEpisode });
      show(held());
      await act(async () => {
        fireEvent.keyDown(window, { key: first });
      });
      await act(async () => {
        fireEvent.keyDown(window, { key: second });
      });
      expect(screen.getByRole("status").textContent).toMatch(sent === "stop" ? /^Stop pressed/ : /^Discard pressed/);
      await act(async () => {
        show(started());
        answer({ outcome: "ok", reason: null });
      });
      expect(onStopEpisode).toHaveBeenCalledTimes(sent === "stop" ? 1 : 0);
      expect(onDiscardEpisode).toHaveBeenCalledTimes(sent === "discard" ? 1 : 0);
    });

    it("does not send the press to another take that is being recorded when the start is refused", async () => {
      const onStopEpisode = vi.fn();
      const onDiscardEpisode = vi.fn();
      const { show, answer } = await pressedAndHeld({ onStopEpisode, onDiscardEpisode });
      show(held());
      await act(async () => {
        fireEvent.keyDown(window, { key: "a" });
      });
      // The start is refused, and the snapshot at that instant shows a take this page did not start.
      await act(async () => {
        show(activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "another", currentEpisodeElapsedMs: 300, readyToRecord: false }));
      });
      await act(async () => {
        answer({ outcome: "rejected", reason: "Another recording command is still running; try again in a moment." });
      });
      expect(document.querySelector(".recording-phase-badge")?.textContent).toBe("Recording");
      expect(onDiscardEpisode).not.toHaveBeenCalled();
      expect(onStopEpisode).not.toHaveBeenCalled();
      expect(screen.queryByText(/Discard pressed/)).toBeNull();
    });

    it("drops the press with a start that is refused after all", async () => {
      const onStopEpisode = vi.fn();
      const { show, answer } = await pressedAndHeld({ onStopEpisode });
      show(held());
      await act(async () => {
        fireEvent.keyDown(window, { key: "w" });
      });
      await act(async () => {
        show(activeSnapshot());
        answer({ outcome: "rejected", reason: "Capture stopped being ready while the take was starting; try again." });
      });
      expect(badge()).toBe("Idle");
      expect(screen.queryByText(/Stop pressed/)).toBeNull();
      // A later take is not stopped by the press made on the one that never started.
      await act(async () => {
        show(started());
      });
      expect(onStopEpisode).not.toHaveBeenCalled();
    });
  });

  it("does not offer New batch while a take of this batch is still being checked, and offers it with the outcome", () => {
    const onNewBatch = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const checking = activeSnapshot({ lastResult: takeResult("checking"), checkingTakes: [takeResult("checking").episodeId] });
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={checking} actions={{ onNewBatch }} />);
    const newBatch = () => screen.getByRole("button", { name: /new batch \(r\)/i }) as HTMLButtonElement;
    expect(newBatch().disabled).toBe(true);
    expect(newBatch().title).toBe("Takes are still being checked -- a new batch can be started once their outcomes are shown");
    fireEvent.keyDown(window, { key: "r" });
    expect(onNewBatch).not.toHaveBeenCalled();
    // The outcome is in: the batch can be closed.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ rejectedCount: 1, checkedTakes: [takeResult("rejected")] })} actions={{ onNewBatch }} />);
    expect(newBatch().disabled).toBe(false);
  });

  it("says Saving from the press that stops the take, holds its clock still, and returns to recording when the stop is refused", async () => {
    vi.useFakeTimers();
    try {
      let answer: (result: { outcome: "rejected"; reason: string }) => void = () => {};
      const onStopEpisode = vi.fn().mockReturnValue(new Promise((resolve) => (answer = resolve)));
      const recording = activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 7000, readyToRecord: false });
      const { rerender } = render(
        <RecordingPanel {...defaultOperatorProps} recordingSnapshot={recording} recordingSnapshotReceivedAtMonotonic={performance.now()} actions={{ onStopEpisode }} />,
      );
      const badge = () => document.querySelector(".recording-phase-badge") as HTMLElement;
      await act(async () => {
        fireEvent.keyDown(window, { key: "w" });
      });
      expect(badge().textContent).toBe("Saving…");
      // The backend says the take took its last data at the press: the clock stands where it stood.
      rerender(
        <RecordingPanel
          {...defaultOperatorProps}
          recordingSnapshot={{ ...recording, currentEpisodeEnding: true }}
          recordingSnapshotReceivedAtMonotonic={performance.now()}
          actions={{ onStopEpisode }}
        />,
      );
      await act(async () => {
        await vi.advanceTimersByTimeAsync(4000);
      });
      expect(statusText()).toMatch(/Saving….*Elapsed: 0:07/);
      // Refused: the backend takes back that the take is ending, and the panel says it goes on, with the reason.
      await act(async () => {
        rerender(
          <RecordingPanel
            {...defaultOperatorProps}
            recordingSnapshot={{ ...recording, currentEpisodeEnding: false }}
            recordingSnapshotReceivedAtMonotonic={performance.now()}
            actions={{ onStopEpisode }}
          />,
        );
        answer({ outcome: "rejected", reason: "The take is still being written; try again in a moment." });
      });
      expect(badge().textContent).toBe("Recording");
      expect(screen.getByText("The take is still being written; try again in a moment.")).not.toBeNull();
      // The clock runs again, and the stop can be pressed again.
      await act(async () => {
        await vi.advanceTimersByTimeAsync(2000);
      });
      expect(statusText()).toMatch(/Recording.*Elapsed: 0:09/);
      expect((screen.getByRole("button", { name: /stop\/save \(w\)/i }) as HTMLButtonElement).disabled).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows another browser's take as stopping while it is finished, not as idle", () => {
    const ended = activeSnapshot({ episodePhase: "FINALIZING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 7000, currentEpisodeEnding: true, readyToRecord: false });
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={ended} recordingSnapshotReceivedAtMonotonic={performance.now()} />);
    expect(statusText()).toMatch(/Stopping….*Elapsed: 0:07/);
  });

  it("a fresh viewer (reconnect mid-episode) shows real elapsed time from the backend's monotonic figure, immune to wall-clock mismatch", () => {
    // Regression for: elapsed time must never be computed from when THIS
    // viewer happened to first observe "recording", and must never rely
    // on a shared wall clock between backend and browser -- simulate a
    // browser whose wall clock is wildly different from reality; the
    // backend-supplied monotonic figure must still produce the correct
    // elapsed time regardless.
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2030-01-01T00:00:00Z"));
    try {
      render(
        <RecordingPanel {...defaultOperatorProps}
          recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 45_000 })}
          recordingSnapshotReceivedAtMonotonic={performance.now()}
        />,
      );
      expect(statusText()).toMatch(/Elapsed: 0:45/);
    } finally {
      vi.useRealTimers();
    }
  });

  it("a snapshot change observed while editingTask is reconciled once Escape exits it, not stuck stale", () => {
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask: vi.fn() }} />);

    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    const input = screen.getByDisplayValue("Pour water into the cup.") as HTMLInputElement;

    // Another viewer starts recording while this tab is mid-edit -- the
    // snapshot prop change is ignored by the reducer right now (editingTask
    // is not a stable phase), but must still be picked up once this tab
    // leaves editingTask, not stay stuck on stale "Idle" forever.
    rerender(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e9" })}
        actions={{ onSetTask: vi.fn() }}
      />,
    );

    fireEvent.keyDown(input, { key: "Escape" });
    expect(statusText()).toMatch(/^Recording/);
  });

  it("a rejection reconciles to the latest known fact instead of blindly reapplying a now-stale previousPhase", async () => {
    let resolveStart: (result: { outcome: "ok" | "rejected"; reason: string | null }) => void = () => {};
    const onStartEpisode = vi.fn(
      () =>
        new Promise<{ outcome: "ok" | "rejected"; reason: string | null }>((resolve) => {
          resolveStart = resolve;
        }),
    );
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onStartEpisode }} />);

    fireEvent.click(screen.getByRole("button", { name: /record \(s\)/i }));
    expect(statusText()).toMatch(/^Starting/);

    // Another viewer wins the race and starts recording first -- this
    // tab's snapshot prop updates while its own start_episode is still
    // pending (a non-stable phase), so the reducer ignores it for now.
    rerender(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e9" })}
        actions={{ onStartEpisode }}
      />,
    );

    // This tab's own request is rejected (an episode is already active).
    await act(async () => {
      resolveStart({ outcome: "rejected", reason: "an episode is already active" });
    });

    // Must reconcile to the real current fact (Recording), not revert to
    // the stale "Idle" this command's own previousPhase would blindly apply.
    expect(statusText()).toMatch(/^Recording/);
  });

  it("a timed-out command lands on a genuine 'unknown' state that blocks every action until a real observed snapshot resolves it", async () => {
    const actions = {
      onStartEpisode: vi.fn().mockRejectedValue(new RecordingCommandUncertainError("timed out waiting for a reply")),
      onStopEpisode: vi.fn(),
      onDiscardEpisode: vi.fn(),
      onSetTask: vi.fn(),
      onNewBatch: vi.fn(),
    };
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={actions} />);

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /record \(s\)/i }));
    });

    // Never silently reverts to idle/recording on an unresolved outcome.
    expect(statusText()).toMatch(/^Outcome unknown/);
    for (const name of [/record \(s\)/i, /stop\/save \(w\)/i, /discard \(a\)/i, /edit task \(t\)/i, /new batch \(r\)/i]) {
      const button = screen.getByRole("button", { name }) as HTMLButtonElement;
      expect(button.disabled).toBe(true);
      expect(button.title).toMatch(/outcome is unknown/i);
    }

    // The command actually succeeded on the backend -- a real observed
    // snapshot (e.g. from the active-resolution fresh-state read) is what
    // resolves the uncertainty, never a timer or a guess.
    rerender(
      <RecordingPanel {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1" })}
        actions={actions}
      />,
    );
    expect(statusText()).toMatch(/^Recording/);
  });

  it("a timed-out save counts as applied only when the snapshot shows both the task and the details", async () => {
    const onSetTask = vi.fn().mockRejectedValue(new RecordingCommandUncertainError("timed out waiting for a reply"));
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} />);
    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    // Only the details change: the task text in the draft stays what is already committed.
    fireEvent.change(screen.getByLabelText("Task description (optional)"), { target: { value: "Blue cup" } });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Save" }));
    });
    expect(statusText()).toMatch(/^Outcome unknown/);

    // The task text matches but the details are still the old ones: the save did not take effect.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} />);
    expect(statusText()).toMatch(/^Editing task/);
    expect((screen.getByLabelText("Task description (optional)") as HTMLInputElement).value).toBe("Blue cup");
  });

  it("Edit task offers an optional details field and saves it together with the task", async () => {
    const onSetTask = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ taskDetails: "Blue cup" })} actions={{ onSetTask }} />,
    );
    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    // The editor opens on what is committed, details included.
    const details = screen.getByLabelText("Task description (optional)") as HTMLInputElement;
    expect(details.value).toBe("Blue cup");
    fireEvent.change(details, { target: { value: "Left hand, blue cup" } });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Save" }));
    });
    expect(onSetTask).toHaveBeenCalledWith({ batchId: "b1" }, "Pour water into the cup.", "Left hand, blue cup");
  });

  it("Enter that confirms IME composition does not save the task", () => {
    const onSetTask = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} />);
    fireEvent.click(screen.getByRole("button", { name: /edit task/i }));
    fireEvent.keyDown(screen.getByLabelText("Task name"), { key: "Enter", isComposing: true });
    expect(onSetTask).not.toHaveBeenCalled();
  });

  it("Enter in the details field saves and Escape cancels, like the task field", async () => {
    const onSetTask = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} />);
    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    const details = screen.getByLabelText("Task description (optional)");
    fireEvent.change(details, { target: { value: "notes" } });
    await act(async () => {
      fireEvent.keyDown(details, { key: "Enter" });
    });
    expect(onSetTask).toHaveBeenCalledWith({ batchId: "b1" }, "Pour water into the cup.", "notes");
    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    fireEvent.keyDown(screen.getByLabelText("Task description (optional)"), { key: "Escape" });
    expect(screen.queryByLabelText("Task description (optional)")).toBeNull();
  });

  it("the status line shows committed details only when there are some", () => {
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{}} />);
    expect(screen.queryByText(/Description:/)).toBeNull();
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ taskDetails: "Blue cup" })} actions={{}} />);
    expect(screen.getByText("Description: Blue cup")).not.toBeNull();
  });

  it("a timed-out task save that did NOT actually take effect returns to editingTask with the draft intact, not silently losing the retry", async () => {
    const onSetTask = vi.fn().mockRejectedValue(new RecordingCommandUncertainError("timed out waiting for a reply"));
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} />);

    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    const input = screen.getByDisplayValue("Pour water into the cup.");
    fireEvent.change(input, { target: { value: "Fold the towel." } });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Save" }));
    });
    expect(statusText()).toMatch(/^Outcome unknown/);

    // A real observed snapshot arrives whose task text is still the OLD
    // text -- the save genuinely did not take effect.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} />);

    // Back in editingTask with the user's draft intact, not idle with the
    // retry opportunity silently lost.
    expect(statusText()).toMatch(/^Editing task/);
    expect((screen.getByDisplayValue("Fold the towel.") as HTMLInputElement).value).toBe("Fold the towel.");
  });

  it("a timed-out task save that DID actually take effect resolves to idle, confirmed by the matching observed task text", async () => {
    const onSetTask = vi.fn().mockRejectedValue(new RecordingCommandUncertainError("timed out waiting for a reply"));
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} />);

    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    const input = screen.getByDisplayValue("Pour water into the cup.");
    fireEvent.change(input, { target: { value: "Fold the towel." } });
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Save" }));
    });
    expect(statusText()).toMatch(/^Outcome unknown/);

    // The observed snapshot's task text now matches the draft exactly --
    // the save DID take effect before its reply was lost.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ taskText: "Fold the towel." })} actions={{ onSetTask }} />);

    expect(statusText()).toMatch(/^Idle/);
    expect(statusText()).toMatch(/Fold the towel\./);
  });

  it("with no operator set, every control is disabled and shortcuts cannot fire, regardless of what the backend snapshot allows", () => {
    const onStartEpisode = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onStartEpisode }} operatorToken={null} setOperatorToken={vi.fn()} />,
    );

    for (const name of [/record \(s\)/i, /stop\/save \(w\)/i, /discard \(a\)/i, /edit task \(t\)/i, /new batch \(r\)/i]) {
      expect((screen.getByRole("button", { name }) as HTMLButtonElement).disabled).toBe(true);
    }
    fireEvent.keyDown(window, { key: "s" });
    fireEvent.keyDown(window, { key: "s" });
    expect(onStartEpisode).not.toHaveBeenCalled();
    expect(screen.getByLabelText(/operator/i)).not.toBeNull();
  });

  it("entering an operator name and submitting calls setOperatorToken with the trimmed value", () => {
    const setOperatorToken = vi.fn();
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} operatorToken={null} setOperatorToken={setOperatorToken} />);

    fireEvent.change(screen.getByLabelText(/operator/i), { target: { value: "  Alice  " } });
    fireEvent.click(screen.getByRole("button", { name: /set operator/i }));
    expect(setOperatorToken).toHaveBeenCalledWith("Alice");
  });

  it("with an operator set, New operator calls clearOperatorToken and returns the panel to requiring entry", () => {
    const clearOperatorToken = vi.fn();
    const operatorName = "Alice";
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} operatorToken={operatorName} clearOperatorToken={clearOperatorToken} />);

    expect(screen.getByText(/operator: alice/i)).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /new operator/i }));
    expect(clearOperatorToken).toHaveBeenCalled();
  });

  it("the operator entry field caps input at 128 characters", () => {
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} operatorToken={null} />);
    expect((screen.getByLabelText(/operator/i) as HTMLInputElement).maxLength).toBe(128);
  });

  it("clearing the operator mid task-edit stops Save from sending a command with no operator", () => {
    const onSetTask = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { rerender } = render(
      <RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} operatorToken="<Alice>" />,
    );

    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    // "New operator" clears the token while the editor stays open -- the
    // local interaction phase is unaffected by that, only operatorToken is.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} operatorToken={null} />);

    // Save is disabled, but Enter in the input calls the same submit
    // handler directly -- exercise that path, not just the button.
    const input = screen.getByDisplayValue("Pour water into the cup.") as HTMLInputElement;
    fireEvent.keyDown(input, { key: "Enter" });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(onSetTask).not.toHaveBeenCalled();
  });

  it("with no control token entered, every control is disabled and shortcuts cannot fire, regardless of what the backend snapshot allows", () => {
    // All five actions wired with real handlers -- if only onStartEpisode
    // were supplied, stop/discard/task-edit/new-batch would already be
    // disabled just because they have no handler, not because the token
    // gate actually blocks them. Wiring all five isolates the gate.
    const noop = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(
      <RecordingPanel
        {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot()}
        actions={{
          onStartEpisode: noop,
          onStopEpisode: noop,
          onDiscardEpisode: noop,
          onSetTask: noop,
          onNewBatch: noop,
        }}
        controlToken={null}
      />,
    );

    for (const name of [/record \(s\)/i, /stop\/save \(w\)/i, /discard \(a\)/i, /edit task \(t\)/i, /new batch \(r\)/i]) {
      expect((screen.getByRole("button", { name }) as HTMLButtonElement).disabled).toBe(true);
    }
    fireEvent.keyDown(window, { key: "s" });
    fireEvent.keyDown(window, { key: "s" });
    expect(noop).not.toHaveBeenCalled();
    expect(screen.getByLabelText(/control token/i)).not.toBeNull();
  });

  it("takes the control token in a box no browser reads as a login: a text box drawn as dots, in no form, with no name", () => {
    vi.stubGlobal("CSS", { supports: () => true });
    try {
      const { container } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} controlToken={null} />);
      const box = screen.getByLabelText(/control token/i) as HTMLInputElement;
      expect(box.type).toBe("text");
      expect(box.getAttribute("autocomplete")).toBe("off");
      expect(box.getAttribute("name")).toBeNull();
      // Nor does its id say what it holds.
      expect(box.id).not.toMatch(/token|secret|pass|key|credential/i);
      expect(box.style.getPropertyValue("-webkit-text-security") || (box.style as unknown as Record<string, string>).WebkitTextSecurity).toBe("disc");
      expect(box.closest("form")).toBeNull();
      expect(container.querySelector('input[type="password"]')).toBeNull();
      expect((screen.getByRole("button", { name: "Set control token" }) as HTMLButtonElement).type).toBe("button");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("falls back to a password box marked as a one-time code where the dots cannot be drawn, still in no form", () => {
    vi.stubGlobal("CSS", { supports: () => false });
    try {
      render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} controlToken={null} />);
      const box = screen.getByLabelText(/control token/i) as HTMLInputElement;
      expect(box.type).toBe("password");
      expect(box.getAttribute("autocomplete")).toBe("one-time-code");
      expect(box.getAttribute("name")).toBeNull();
      expect(box.closest("form")).toBeNull();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("never writes the typed control token into the page's markup, and empties the box as it hands the token on", () => {
    const setControlToken = vi.fn();
    const { container } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} controlToken={null} setControlToken={setControlToken} />);
    const box = screen.getByLabelText(/control token/i) as HTMLInputElement;
    const button = screen.getByRole("button", { name: "Set control token" }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    fireEvent.change(box, { target: { value: "marker-control-token" } });
    expect(button.disabled).toBe(false);
    expect(container.outerHTML).not.toContain("marker-control-token");
    fireEvent.click(button);
    expect(setControlToken).toHaveBeenCalledExactlyOnceWith("marker-control-token");
    expect(box.value).toBe("");
    expect(container.outerHTML).not.toContain("marker-control-token");
  });

  it("sets the control token on Enter, and sets nothing for a box that holds only spaces", () => {
    const setControlToken = vi.fn();
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} controlToken={null} setControlToken={setControlToken} />);
    const box = screen.getByLabelText(/control token/i) as HTMLInputElement;
    fireEvent.change(box, { target: { value: "   " } });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(setControlToken).not.toHaveBeenCalled();
    fireEvent.change(box, { target: { value: "typed-token" } });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(setControlToken).toHaveBeenCalledExactlyOnceWith("typed-token");
  });

  it("does not set the control token on the Enter that confirms an input method's composition", () => {
    const setControlToken = vi.fn();
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} controlToken={null} setControlToken={setControlToken} />);
    const box = screen.getByLabelText(/control token/i) as HTMLInputElement;
    fireEvent.change(box, { target: { value: "half-composed" } });
    fireEvent.keyDown(box, { key: "Enter", isComposing: true });
    // Some browsers report the composing Enter by its key code alone.
    fireEvent.keyDown(box, { key: "Enter", keyCode: 229 });
    expect(setControlToken).not.toHaveBeenCalled();
    expect(box.value).toBe("half-composed");
    fireEvent.keyDown(box, { key: "Enter" });
    expect(setControlToken).toHaveBeenCalledExactlyOnceWith("half-composed");
  });

  it("lets nothing be copied, cut or dragged out of the control token's box", () => {
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} controlToken={null} />);
    const box = screen.getByLabelText(/control token/i) as HTMLInputElement;
    fireEvent.change(box, { target: { value: "typed-token" } });
    // fireEvent returns false when the handler prevented the event's default.
    expect(fireEvent.copy(box)).toBe(false);
    expect(fireEvent.cut(box)).toBe(false);
    expect(fireEvent.dragStart(box)).toBe(false);
    expect(box.value).toBe("typed-token");
  });

  it("clicking Clear calls clearControlToken, and the entry form reappears empty", () => {
    const clearControlToken = vi.fn();
    const { rerender } = render(
      <RecordingPanel {...defaultOperatorProps} clearControlToken={clearControlToken} recordingSnapshot={activeSnapshot()} controlToken="<real-token>" />,
    );

    fireEvent.click(screen.getByRole("button", { name: /clear/i }));
    expect(clearControlToken).toHaveBeenCalledTimes(1);

    // A real parent would now pass controlToken={null} once state settles.
    rerender(<RecordingPanel {...defaultOperatorProps} clearControlToken={clearControlToken} recordingSnapshot={activeSnapshot()} controlToken={null} />);
    expect((screen.getByLabelText(/control token/i) as HTMLInputElement).value).toBe("");
  });

  it("a token that becomes null externally (not via the Clear button) still resets a stale draft", () => {
    // An unsubmitted draft is in the box, a token arrives from elsewhere (which takes the box off the page),
    // and the token is cleared from outside again (the backend restarted). The box that comes back is a new
    // one and empty by itself; what the panel's reset is for is the button beside it, which must not stay
    // enabled over an empty box.
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} controlToken={null} />);
    fireEvent.change(screen.getByLabelText(/control token/i), { target: { value: "stale-draft" } });
    expect((screen.getByLabelText(/control token/i) as HTMLInputElement).value).toBe("stale-draft");

    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} controlToken="<some-token>" />);
    expect(screen.queryByLabelText(/control token/i)).toBeNull();

    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} controlToken={null} />);
    expect((screen.getByLabelText(/control token/i) as HTMLInputElement).value).toBe("");
    expect((screen.getByRole("button", { name: "Set control token" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("clearing the control token mid task-edit stops Save from sending a command with no credential", async () => {
    const onSetTask = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { rerender } = render(
      <RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} controlToken="<real-token>" />,
    );

    fireEvent.click(screen.getByRole("button", { name: /edit task \(t\)/i }));
    // Clearing the token happens while the editor stays open -- the local
    // interaction phase is unaffected by that, only controlToken is.
    rerender(
      <RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onSetTask }} controlToken={null} />,
    );

    // Save is disabled, but Enter in the input calls the same submit
    // handler directly -- exercise that path, not just the button.
    const input = screen.getByDisplayValue("Pour water into the cup.") as HTMLInputElement;
    fireEvent.keyDown(input, { key: "Enter" });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(onSetTask).not.toHaveBeenCalled();
  });

  it("a station default operator arriving while the user is mid-entry never overwrites their draft", () => {
    const setOperatorToken = vi.fn();
    const { rerender } = render(
      <RecordingPanel
        {...defaultOperatorProps}
        operatorToken={null}
        setOperatorToken={setOperatorToken}
        recordingSnapshot={activeSnapshot({ defaultOperator: null, autoFillOperatorName: true })}
      />,
    );
    const input = screen.getByLabelText("Operator") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "Alex" } });

    // The station's default arrives only now, after the user already started typing.
    rerender(
      <RecordingPanel
        {...defaultOperatorProps}
        operatorToken={null}
        setOperatorToken={setOperatorToken}
        recordingSnapshot={activeSnapshot({ defaultOperator: "Susan Calvin", autoFillOperatorName: true, revision: 1 })}
      />,
    );

    expect(setOperatorToken).not.toHaveBeenCalled();
    expect(input.value).toBe("Alex");
  });

  it("a deliberately cleared operator entry is never auto-refilled by a later-arriving default", () => {
    const setOperatorToken = vi.fn();
    const { rerender } = render(
      <RecordingPanel
        {...defaultOperatorProps}
        operatorToken={null}
        setOperatorToken={setOperatorToken}
        recordingSnapshot={activeSnapshot({ defaultOperator: null, autoFillOperatorName: true })}
      />,
    );
    const input = screen.getByLabelText("Operator") as HTMLInputElement;
    // Types then deletes it back to blank -- a deliberate clear, not an untouched field.
    fireEvent.change(input, { target: { value: "Alex" } });
    fireEvent.change(input, { target: { value: "" } });

    rerender(
      <RecordingPanel
        {...defaultOperatorProps}
        operatorToken={null}
        setOperatorToken={setOperatorToken}
        recordingSnapshot={activeSnapshot({ defaultOperator: "Susan Calvin", autoFillOperatorName: true, revision: 1 })}
      />,
    );

    expect(setOperatorToken).not.toHaveBeenCalled();
    expect(input.value).toBe("");
  });

  it("a station default operator only prefills the DRAFT, never commits, when the station opts in", () => {
    const setOperatorToken = vi.fn();
    const { rerender } = render(
      <RecordingPanel
        {...defaultOperatorProps}
        operatorToken={null}
        setOperatorToken={setOperatorToken}
        recordingSnapshot={activeSnapshot({ defaultOperator: null, autoFillOperatorName: true })}
      />,
    );

    rerender(
      <RecordingPanel
        {...defaultOperatorProps}
        operatorToken={null}
        setOperatorToken={setOperatorToken}
        recordingSnapshot={activeSnapshot({ defaultOperator: "Susan Calvin", autoFillOperatorName: true, revision: 1 })}
      />,
    );

    // Never auto-committed -- the operator still has to press "Set operator".
    expect(setOperatorToken).not.toHaveBeenCalled();
    expect((screen.getByLabelText("Operator") as HTMLInputElement).value).toBe("Susan Calvin");
  });

  it("a station default operator is never applied at all when the station has not opted in (off by default)", () => {
    const setOperatorToken = vi.fn();
    const { rerender } = render(
      <RecordingPanel
        {...defaultOperatorProps}
        operatorToken={null}
        setOperatorToken={setOperatorToken}
        recordingSnapshot={activeSnapshot({ defaultOperator: null, autoFillOperatorName: false })}
      />,
    );

    rerender(
      <RecordingPanel
        {...defaultOperatorProps}
        operatorToken={null}
        setOperatorToken={setOperatorToken}
        recordingSnapshot={activeSnapshot({ defaultOperator: "Susan Calvin", autoFillOperatorName: false, revision: 1 })}
      />,
    );

    expect(setOperatorToken).not.toHaveBeenCalled();
    expect((screen.getByLabelText("Operator") as HTMLInputElement).value).toBe("");
  });
});

describe("a take is started by pressing S twice", () => {
  /** The panel over an idle recorder that would accept a start, with every command a spy. */
  function renderIdle(overrides: Partial<Parameters<typeof RecordingPanel>[0]> = {}) {
    const actions = {
      onStartEpisode: vi.fn().mockResolvedValue({ outcome: "ok", reason: null }),
      onStopEpisode: vi.fn().mockResolvedValue({ outcome: "ok", reason: null }),
      onDiscardEpisode: vi.fn().mockResolvedValue({ outcome: "ok", reason: null }),
      onSetTask: vi.fn().mockResolvedValue({ outcome: "ok", reason: null }),
      onNewBatch: vi.fn().mockResolvedValue({ outcome: "ok", reason: null }),
    };
    const props = { ...defaultOperatorProps, recordingSnapshot: activeSnapshot(), actions, ...overrides };
    const utils = render(<RecordingPanel {...props} />);
    return { actions, show: (next: Partial<Parameters<typeof RecordingPanel>[0]>) => utils.rerender(<RecordingPanel {...props} {...next} />) };
  }
  /** One press of S, as the keyboard sends it. */
  const s = (init: KeyboardEventInit = {}) => fireEvent.keyDown(window, { key: "s", ...init });
  /** What the Record button area says while a first press waits for its second; null while none does. */
  const again = () => document.querySelector(".recording-press-again")?.textContent ?? null;

  afterEach(() => vi.useRealTimers());

  it("forgets a first press when the task editor opens, so one press after it is closed starts nothing", () => {
    const { actions } = renderIdle();
    s();
    expect(again()).toBe("Press S again to start");
    // T opens the editor and Escape closes it, both well inside the time a second press counts.
    fireEvent.keyDown(window, { key: "t" });
    expect(again()).toBeNull();
    fireEvent.keyDown(screen.getByLabelText("Task name"), { key: "Escape" });
    expect(screen.queryByLabelText("Task name")).toBeNull();
    s();
    expect(actions.onStartEpisode).not.toHaveBeenCalled();
    expect(again()).toBe("Press S again to start");
    s();
    expect(actions.onStartEpisode).toHaveBeenCalledTimes(1);
  });

  it("says under the buttons that S is pressed twice, until a first press takes the line's place and after it is forgotten", () => {
    vi.useFakeTimers();
    renderIdle();
    /** The line that stands under the three buttons; null while a first press waits. */
    const standing = () => document.querySelector(".recording-press-twice");
    expect(standing()?.textContent).toBe(pressTwiceWords("to start"));
    // It stands, and is not announced: only the line a press brings is a status.
    expect(standing()?.getAttribute("role")).toBeNull();
    expect(standing()?.previousElementSibling?.classList.contains("recording-actions--primary")).toBe(true);
    s();
    expect([standing(), again()]).toEqual([null, "Press S again to start"]);
    act(() => {
      vi.advanceTimersByTime(SECOND_PRESS_MS);
    });
    expect([standing()?.textContent, again()]).toEqual(["Press S twice to start", null]);
  });

  it("starts nothing on one press, and says under Record that a second press starts", () => {
    const { actions } = renderIdle();
    expect(again()).toBeNull();
    s();
    expect(actions.onStartEpisode).not.toHaveBeenCalled();
    expect(again()).toBe("Press S again to start");
    expect(document.querySelector(".recording-press-again")?.getAttribute("role")).toBe("status");
    // Said straight under the three buttons, before the divider.
    expect(document.querySelector(".recording-actions--primary")?.nextElementSibling?.className).toContain("recording-press-again");
  });

  it("starts exactly one take on two presses inside the time, through the handler the button uses", async () => {
    const { actions } = renderIdle();
    await act(async () => {
      s();
      s();
    });
    expect(actions.onStartEpisode).toHaveBeenCalledTimes(1);
    expect(actions.onStartEpisode).toHaveBeenCalledWith({ batchId: "b1" });
    expect(again()).toBeNull();
  });

  it("starts none on two presses the time has passed between, and the second of them waits for its own", async () => {
    vi.useFakeTimers();
    const { actions } = renderIdle();
    s();
    act(() => {
      vi.advanceTimersByTime(SECOND_PRESS_MS);
    });
    expect(again()).toBeNull();
    s();
    expect(actions.onStartEpisode).not.toHaveBeenCalled();
    expect(again()).toBe("Press S again to start");
    act(() => {
      vi.advanceTimersByTime(SECOND_PRESS_MS - 1);
    });
    await act(async () => {
      s();
    });
    expect(actions.onStartEpisode).toHaveBeenCalledTimes(1);
  });

  it("starts none from a held key: its repeats are neither a first press nor a second", () => {
    const { actions } = renderIdle();
    for (let n = 0; n < 6; n += 1) s({ repeat: true });
    expect(again()).toBeNull();
    s();
    for (let n = 0; n < 6; n += 1) s({ repeat: true });
    expect(actions.onStartEpisode).not.toHaveBeenCalled();
    expect(again()).toBe("Press S again to start");
  });

  it("starts none when the recorder stops accepting a start between the two presses, also once it accepts one again", () => {
    const { actions, show } = renderIdle();
    s();
    // A source goes stale: Record is held, and the first press is forgotten with it.
    show({ recordingSnapshot: activeSnapshot({ readyToRecord: false, notReadyReason: RECORDER_CANNOT_WRITE, revision: 2 }) });
    expect(again()).toBeNull();
    s();
    show({ recordingSnapshot: activeSnapshot({ revision: 3 }) });
    s();
    expect(actions.onStartEpisode).not.toHaveBeenCalled();
    // The press made once Record was back is a first press.
    expect(again()).toBe("Press S again to start");
  });

  it("starts none when a dialog opens between the two presses, or the second is typed into a field or pressed with a modifier", () => {
    const { actions, show } = renderIdle();
    s();
    show({ interactionBlocked: true });
    s();
    show({ interactionBlocked: false });
    expect(again()).toBeNull();
    // A first press, then a second that is a chord, then one typed into the operator's own text.
    s();
    s({ ctrlKey: true });
    const field = document.body.appendChild(document.createElement("input"));
    field.focus();
    s();
    field.remove();
    expect(actions.onStartEpisode).not.toHaveBeenCalled();
  });

  it("starts nothing by key while Record is held, and waits for no second press then", () => {
    const { actions } = renderIdle({ recordingSnapshot: activeSnapshot({ taskText: "", readyToRecord: false }) });
    s();
    s();
    expect(actions.onStartEpisode).not.toHaveBeenCalled();
    expect(again()).toBeNull();
  });

  it("starts on one click of Record, which shows the key once like the buttons beside it", async () => {
    const { actions } = renderIdle();
    const record = screen.getByRole("button", { name: /record \(s\)/i });
    expect(record.textContent).toBe("Record (s)");
    expect(Array.from(record.querySelectorAll("kbd")).map((key) => key.textContent)).toEqual(["s"]);
    await act(async () => {
      fireEvent.click(record);
    });
    expect(actions.onStartEpisode).toHaveBeenCalledTimes(1);
  });

  it("leaves stopping, discarding, the task editor and a new batch at one press", async () => {
    const { actions, show } = renderIdle();
    await act(async () => {
      fireEvent.keyDown(window, { key: "r" });
    });
    expect(actions.onNewBatch).toHaveBeenCalledTimes(1);
    show({ recordingSnapshot: activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 0, revision: 2 }) });
    await act(async () => {
      fireEvent.keyDown(window, { key: "w" });
    });
    expect(actions.onStopEpisode).toHaveBeenCalledTimes(1);
    show({ recordingSnapshot: activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e2", currentEpisodeElapsedMs: 0, revision: 3 }) });
    await act(async () => {
      fireEvent.keyDown(window, { key: "a" });
    });
    expect(actions.onDiscardEpisode).toHaveBeenCalledTimes(1);
    show({ recordingSnapshot: activeSnapshot({ revision: 4 }) });
    fireEvent.keyDown(window, { key: "t" });
    expect(document.querySelector(".recording-task-editor-input")).not.toBeNull();
  });
});

describe("Settings owns recording shortcuts", () => {
  it.each(["IDLE", "RECORDING"] as const)("blocks commands with %s behind the modal, then restores shortcuts", (episodePhase) => {
    const command = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const actions = { onSetTask: command, onStartEpisode: command, onStopEpisode: command, onDiscardEpisode: command, onNewBatch: command };
    const recordingSnapshot = activeSnapshot({ episodePhase, currentEpisodeId: episodePhase === "RECORDING" ? "e1" : null });
    const { rerender } = render(<><button>Settings tab</button><RecordingPanel {...defaultOperatorProps} recordingSnapshot={recordingSnapshot} actions={actions} interactionBlocked /></>);
    screen.getByRole("button", { name: "Settings tab" }).focus();
    for (const key of ["s", "s", "w", "a", "r", "t"]) fireEvent.keyDown(window, { key });
    (document.activeElement as HTMLElement).blur();
    for (const key of ["s", "s", "w", "a", "r", "t"]) fireEvent.keyDown(window, { key });
    expect(command).not.toHaveBeenCalled();
    expect(document.querySelector(".recording-task-editor-input")).toBeNull();
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={recordingSnapshot} actions={actions} interactionBlocked={false} />);
    // W stops on one press; a start is S twice.
    for (const key of episodePhase === "RECORDING" ? ["w"] : ["s", "s"]) fireEvent.keyDown(window, { key });
    expect(command).toHaveBeenCalledTimes(1);
  });

  it("starts a practice batch from its own button, and a real one from New batch and the r key", async () => {
    const onNewBatch = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot()} actions={{ onNewBatch }} />);
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "New practice batch" }));
    });
    expect(onNewBatch).toHaveBeenLastCalledWith({ batchId: "b1" }, true);
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /new batch \(r\)/i }));
    });
    expect(onNewBatch).toHaveBeenLastCalledWith({ batchId: "b1" }, false);
    await act(async () => {
      fireEvent.keyDown(window, { key: "r" });
    });
    expect(onNewBatch).toHaveBeenLastCalledWith({ batchId: "b1" }, false);
    expect(onNewBatch).toHaveBeenCalledTimes(3);
  });

  it("holds the practice button for the same reasons as New batch", () => {
    const onNewBatch = vi.fn();
    render(
      <RecordingPanel
        {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 0 })}
        actions={{ onNewBatch }}
      />,
    );
    const practice = screen.getByRole("button", { name: "New practice batch" }) as HTMLButtonElement;
    expect(practice.disabled).toBe(true);
    expect(practice.title).toMatch(/stop\/save or discard the current take first/i);
    fireEvent.click(practice);
    expect(onNewBatch).not.toHaveBeenCalled();
  });

  it("says for as long as the batch is a practice batch that its takes are never uploaded", () => {
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ practice: true, savedCount: 2 })} actions={{}} />);
    const chip = screen.getByRole("status");
    expect(chip.textContent).toBe("Practice batchTakes recorded now stay on this station and are never uploaded. New batch starts another practice batch.End practice");
    // The batch's own count says what it counts.
    expect(statusText()).toMatch(/Practice takes saved: 2/);
    // While a take of the batch is recorded the mark stands as it did.
    rerender(
      <RecordingPanel
        {...defaultOperatorProps}
        recordingSnapshot={activeSnapshot({ practice: true, savedCount: 2, episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 0 })}
        actions={{}}
      />,
    );
    expect(document.querySelector(".practice-chip")).not.toBeNull();
    // A real batch has no such mark, and its count is the plain one.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ savedCount: 2 })} actions={{}} />);
    expect(document.querySelector(".practice-chip")).toBeNull();
    expect(statusText()).toMatch(/Saved: 2/);
    expect(statusText()).not.toMatch(/Practice/);
    // Before the first snapshot nothing is claimed either way.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={null} actions={{}} />);
    expect(document.querySelector(".practice-chip")).toBeNull();
  });

  it("keeps practice on New batch and the r key, and offers no second way to start practice while in it", async () => {
    const onNewBatch = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ practice: true })} actions={{ onNewBatch }} />);
    expect(screen.queryByRole("button", { name: "New practice batch" })).toBeNull();
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /new batch \(r\)/i }));
    });
    expect(onNewBatch).toHaveBeenLastCalledWith({ batchId: "b1" }, true);
    await act(async () => {
      fireEvent.keyDown(window, { key: "r" });
    });
    expect(onNewBatch).toHaveBeenLastCalledWith({ batchId: "b1" }, true);
    // No press so far said that practice ends.
    expect(onNewBatch.mock.calls.every(([, practice]) => practice === true)).toBe(true);
  });

  it("ends practice only after its question is answered, and says what follows before it is", async () => {
    const onNewBatch = vi.fn().mockResolvedValue({ outcome: "ok", reason: null });
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ practice: true })} actions={{ onNewBatch }} />);
    fireEvent.click(screen.getByRole("button", { name: "End practice" }));
    // The first press only asks.
    expect(onNewBatch).not.toHaveBeenCalled();
    expect(screen.getByText(END_PRACTICE_QUESTION)).not.toBeNull();
    expect(END_PRACTICE_QUESTION).toMatch(/Takes recorded from now on are data: they are uploaded/);
    // Staying sends nothing and takes the question away.
    fireEvent.click(screen.getByRole("button", { name: "Stay in practice" }));
    expect(onNewBatch).not.toHaveBeenCalled();
    expect(screen.queryByText(END_PRACTICE_QUESTION)).toBeNull();
    // The r key, pressed while the question stands, still starts a practice batch and nothing else.
    fireEvent.click(screen.getByRole("button", { name: "End practice" }));
    await act(async () => {
      fireEvent.keyDown(window, { key: "r" });
    });
    expect(onNewBatch).toHaveBeenLastCalledWith({ batchId: "b1" }, true);
    // The answer is what ends practice.
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "End practice and record data" }));
    });
    expect(onNewBatch).toHaveBeenLastCalledWith({ batchId: "b1" }, false);
    expect(onNewBatch.mock.calls.filter(([, practice]) => practice === false)).toHaveLength(1);
    // In the real batch that follows there is no mark and no question, and a later practice batch starts unasked.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ batchId: "b2" })} actions={{ onNewBatch }} />);
    expect(document.querySelector(".practice-chip")).toBeNull();
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ batchId: "b3", practice: true })} actions={{ onNewBatch }} />);
    expect(screen.queryByText(END_PRACTICE_QUESTION)).toBeNull();
  });

  it("holds the way out of practice while a take is being recorded", () => {
    const onNewBatch = vi.fn();
    const recording = activeSnapshot({ practice: true, episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 0 });
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={recording} actions={{ onNewBatch }} />);
    const end = screen.getByRole("button", { name: "End practice" }) as HTMLButtonElement;
    expect(end.disabled).toBe(true);
    expect(end.title).toMatch(/stop\/save or discard the current take first/i);
    // Asked while idle, the answer is held too once a take runs.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ practice: true })} actions={{ onNewBatch }} />);
    fireEvent.click(screen.getByRole("button", { name: "End practice" }));
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={recording} actions={{ onNewBatch }} />);
    const answer = screen.getByRole("button", { name: "End practice and record data" }) as HTMLButtonElement;
    expect(answer.disabled).toBe(true);
    fireEvent.click(answer);
    expect(onNewBatch).not.toHaveBeenCalled();
  });

  it("holds New practice batch and the way out of practice while a take is still being checked", () => {
    const onNewBatch = vi.fn();
    const held = "Takes are still being checked -- a new batch can be started once their outcomes are shown";
    const checked = { lastResult: takeResult("checking"), checkingTakes: [takeResult("checking").episodeId] };
    // A real batch: the practice button starts a new batch, and waits for the outcomes as New batch does.
    const { rerender } = render(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot(checked)} actions={{ onNewBatch }} />);
    const practice = screen.getByRole("button", { name: "New practice batch" }) as HTMLButtonElement;
    expect([practice.disabled, practice.title]).toEqual([true, held]);
    fireEvent.click(practice);
    // A practice batch: ending practice is a new batch too. Asked while idle, the answer is held as well.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ practice: true })} actions={{ onNewBatch }} />);
    fireEvent.click(screen.getByRole("button", { name: "End practice" }));
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ practice: true, ...checked })} actions={{ onNewBatch }} />);
    const answer = screen.getByRole("button", { name: "End practice and record data" }) as HTMLButtonElement;
    expect([answer.disabled, answer.title]).toEqual([true, held]);
    fireEvent.click(answer);
    expect(onNewBatch).not.toHaveBeenCalled();
    // The outcome is shown: both are offered again.
    rerender(<RecordingPanel {...defaultOperatorProps} recordingSnapshot={activeSnapshot({ practice: true, lastResult: takeResult("kept") })} actions={{ onNewBatch }} />);
    expect((screen.getByRole("button", { name: "End practice and record data" }) as HTMLButtonElement).disabled).toBe(false);
  });
});
