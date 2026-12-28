// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The operator status bar: the recording indicator's rules, the timer, counts, last result and device health. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, screen, within } from "@testing-library/react";
import { DeviceState } from "./captureStatus";
import type { CaptureStatusResponse } from "./captureStatus";
import { OperatorBar, STILL_RECORDING, deriveRecIndicator } from "./OperatorBar";
import type { RecordingSnapshot } from "./recordingTypes";
import { CAMERA_SLOW, DROP_WARNINGS, RECORDER_CANNOT_WRITE, pendingTake, takeHeldByEncoder, takeResult, takeWithVideoInDoubt } from "./recordingTestDoubles";

afterEach(cleanup);

function snap(overrides: Partial<RecordingSnapshot> = {}): RecordingSnapshot {
  return {
    batchId: "b1",
    episodePhase: "IDLE",
    currentEpisodeId: null,
    currentEpisodeElapsedMs: null,
    currentEpisodeEnding: false,
    taskText: "Place the object",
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
    revision: 1,
    ...overrides,
  };
}

describe("deriveRecIndicator", () => {
  it("waits for the first snapshot rather than inventing a state", () => {
    expect(deriveRecIndicator(null, true)).toMatchObject({ label: "WAITING", variant: "idle" });
  });

  it("labels a stale feed as such, whatever the retained snapshot says", () => {
    expect(deriveRecIndicator(snap({ episodePhase: "RECORDING" }), false)).toMatchObject({ label: "NO FEED", variant: "stale" });
  });

  it.each([
    ["RECORDING", "REC", "recording"],
    ["STARTING", "STARTING", "busy"],
    ["STOPPING", "STOPPING", "busy"],
    ["FINALIZING", "SAVING", "busy"],
    ["RECOVERY_REQUIRED", "RECOVERY", "warning"],
  ] as const)("shows backend phase %s as %s", (episodePhase, label, variant) => {
    expect(deriveRecIndicator(snap({ episodePhase }), true)).toMatchObject({ label, variant });
  });

  it("tells the operator to recover or discard an interrupted take, not to start a new batch", () => {
    expect(deriveRecIndicator(snap({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false }), true).hint).toBe("An interrupted take is holding Record -- recover or discard it");
  });

  it("tells the operator to discard again, and to restart the backend if that fails, when the take's encoder outlived a kill", () => {
    const held = snap({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false, pendingTakes: [takeHeldByEncoder()] });
    expect(deriveRecIndicator(held, true)).toEqual({ label: "RECOVERY", variant: "warning", hint: "A video encoder was still running when the take was stopped -- discard the take again; if that fails, restart the backend" });
    // A take whose encoder a discard stops is never offered Recover: nothing says to restart, nor to recover.
    const discardable = snap({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false, pendingTakes: [takeWithVideoInDoubt()] });
    expect(deriveRecIndicator(discardable, true)).toMatchObject({ label: "RECOVERY", hint: "An interrupted take is holding Record -- discard it" });
    // Only the open session's take holds Record: an earlier session's row changes nothing here.
    const earlier = snap({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false, pendingTakes: [pendingTake(), takeHeldByEncoder({ current: false })] });
    expect(deriveRecIndicator(earlier, true).hint).toBe("An interrupted take is holding Record -- recover or discard it");
  });

  it("shows a pending take being resolved at once, before the backend's snapshot changes", () => {
    const held = snap({ episodePhase: "RECOVERY_REQUIRED", readyToRecord: false });
    expect(deriveRecIndicator(held, true, undefined, "recovering")).toMatchObject({ label: "RECOVERING", variant: "busy" });
    expect(deriveRecIndicator(held, true, undefined, "discardingPending")).toMatchObject({ label: "DISCARDING", variant: "busy" });
  });

  it("is READY only when the backend would admit a take and this browser may start one", () => {
    expect(deriveRecIndicator(snap(), true)).toMatchObject({ label: "READY", variant: "ready" });
    expect(deriveRecIndicator(snap({ readyToRecord: false }), true)).toMatchObject({ label: "NOT READY" });
    expect(deriveRecIndicator(snap({ readyToRecord: false, taskText: "" }), true).hint).toContain("Set a task");
  });

  it("says why a take would be refused, ahead of a missing task", () => {
    const blocked = { readyToRecord: false, notReadyReason: "select a station before recording" };
    expect(deriveRecIndicator(snap(blocked), true)).toMatchObject({ label: "NOT READY", hint: "Select a station before recording" });
    expect(deriveRecIndicator(snap({ ...blocked, taskText: "" }), true).hint).toBe("Select a station before recording");
  });

  it("stays REC while a take goes on although the backend is not ready for another, and says the take goes on before the backend's reason", () => {
    const recording = snap({ episodePhase: "RECORDING", readyToRecord: false, notReadyReason: RECORDER_CANNOT_WRITE });
    // Not NOT READY, not a warning: the backend does not interrupt the take for it.
    expect(deriveRecIndicator(recording, true)).toEqual({ label: "REC", variant: "recording", hint: `${STILL_RECORDING} ${RECORDER_CANNOT_WRITE}` });
    // Once the take is over the same reason is why Record is refused, as sent.
    expect(deriveRecIndicator({ ...recording, episodePhase: "IDLE" }, true)).toEqual({ label: "NOT READY", variant: "idle", hint: RECORDER_CANNOT_WRITE });
    // A take that goes on with nothing to report says nothing.
    expect(deriveRecIndicator(snap({ episodePhase: "RECORDING", readyToRecord: false }), true).hint).toBeNull();
  });

  it("asks for whatever setup is missing instead of claiming READY", () => {
    const none = deriveRecIndicator(snap(), true, { operatorSet: false, controlTokenSet: false });
    expect(none).toMatchObject({ label: "SET UP", variant: "warning" });
    expect(none.hint).toBe("Enter an operator name and the control token below");
    expect(deriveRecIndicator(snap(), true, { operatorSet: false, controlTokenSet: true }).hint).toBe("Enter an operator name below");
    expect(deriveRecIndicator(snap(), true, { operatorSet: true, controlTokenSet: false }).hint).toBe("Enter the control token below");
  });

  it("shows a take as recording from the press that started it, while its start is still being answered", () => {
    // The recorder holds the take's data before it has opened its files: the snapshot says so with the take's clock.
    const held = snap({ currentEpisodeElapsedMs: 40, readyToRecord: false });
    expect(deriveRecIndicator(held, true, undefined, "starting")).toMatchObject({ label: "REC", variant: "recording" });
    expect(deriveRecIndicator(snap({ ...held, episodePhase: "STARTING" }), true, undefined, "starting").label).toBe("REC");
    // Another browser's page, with no command of its own in flight, shows the same take the same way.
    expect(deriveRecIndicator(held, true).label).toBe("REC");
    expect(deriveRecIndicator(snap({ ...held, episodePhase: "STARTING" }), true).label).toBe("REC");
    // A take that waits for video from a room holds nothing yet, and is not said to be recording.
    expect(deriveRecIndicator(snap({ episodePhase: "STARTING", readyToRecord: false }), true, undefined, "starting").label).toBe("STARTING");
  });

  it("shows a take as stopping from the press that ended it, in another browser too", () => {
    const ended = snap({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 9000, currentEpisodeEnding: true, readyToRecord: false });
    expect(deriveRecIndicator(ended, true)).toMatchObject({ label: "STOPPING", variant: "busy" });
    expect(deriveRecIndicator(snap({ ...ended, episodePhase: "FINALIZING" }), true).label).toBe("SAVING");
    // The browser that discards it says so, not that the take is being saved.
    expect(deriveRecIndicator(ended, true, undefined, "discarding").label).toBe("DISCARDING");
  });

  it("shows a command in flight at once, since the backend's phase only changes when it finishes", () => {
    const recording = snap({ episodePhase: "RECORDING" });
    // The take ended at the press: what the command waits for is its sealing and its checks.
    expect(deriveRecIndicator(recording, true, undefined, "stopping")).toMatchObject({ label: "SAVING", variant: "busy", hint: "Do not unplug anything yet" });
    expect(deriveRecIndicator(snap(), true, undefined, "starting").label).toBe("STARTING");
    expect(deriveRecIndicator(recording, true, undefined, "discarding").label).toBe("DISCARDING");
    expect(deriveRecIndicator(snap(), true, undefined, "restarting").label).toBe("NEW BATCH");
    expect(deriveRecIndicator(recording, true, undefined, "uncertain")).toMatchObject({ label: "UNKNOWN", variant: "warning" });
    // editing a task is not a take-level command, so it leaves the indicator alone
    expect(deriveRecIndicator(recording, true, undefined, "editingTask").label).toBe("REC");
  });

  it("lets a stale feed win over an in-flight command", () => {
    expect(deriveRecIndicator(snap(), false, undefined, "stopping").label).toBe("NO FEED");
  });
});

const device = (id: string, status: number, error = "") => ({
  id,
  path: `/${id}`,
  type: "headset",
  description: id,
  provider_id: "p",
  status,
  reason: 0,
  error,
});
const status = (devices: unknown[], cameras: unknown[] = []) =>
  ({ status: { providers: [], devices, cameras } }) as unknown as CaptureStatusResponse;

function bar(props: Partial<Parameters<typeof OperatorBar>[0]> = {}) {
  return render(
    <OperatorBar
      response={status([device("openxr/headset", DeviceState.CONNECTED)])}
      live={true}
      recordingSnapshot={snap()}
      recordingSnapshotReceivedAtMonotonic={performance.now()}
      operatorName="op"
      hasControlToken={true}
      pendingPhase="idle"
      {...props}
    />,
  );
}

describe("OperatorBar", () => {
  it("shows the state, the task and the count of kept takes", () => {
    bar({ recordingSnapshot: snap({ savedCount: 12 }) });
    const region = screen.getByRole("region", { name: "Operator status" });
    expect(within(region).getByText("READY")).not.toBeNull();
    expect(within(region).getByText("Place the object")).not.toBeNull();
    expect(within(region).getByText("12")).not.toBeNull();
    expect(within(region).getByText("kept")).not.toBeNull();
    // Nothing was flagged, quarantined or rejected, so no such count is drawn.
    expect(within(region).queryByRole("list", { name: "Takes of this batch that were not kept" })).toBeNull();
  });

  it("counts flagged, quarantined and rejected takes beside the kept ones, each under its own mark", () => {
    bar({ recordingSnapshot: snap({ savedCount: 4, flaggedCount: 1, quarantinedCount: 2, rejectedCount: 3 }) });
    const marked = within(screen.getByRole("list", { name: "Takes of this batch that were not kept" })).getAllByRole("listitem");
    expect(marked.map((item) => item.textContent)).toEqual(["1 flagged", "2 quarantined", "3 rejected"]);
    expect(marked.map((item) => item.querySelector(".outcome-mark")?.className)).toEqual([
      "outcome-mark outcome-mark--flagged",
      "outcome-mark outcome-mark--quarantined",
      "outcome-mark outcome-mark--rejected",
    ]);
    // Each count carries a drawn mark, so the kind does not rest on its colour.
    expect(marked.every((item) => item.querySelector("svg.outcome-icon") !== null)).toBe(true);
  });

  it("leaves out a kind of take the batch has none of", () => {
    bar({ recordingSnapshot: snap({ quarantinedCount: 1 }) });
    expect(within(screen.getByRole("list", { name: "Takes of this batch that were not kept" })).getAllByRole("listitem").map((item) => item.textContent)).toEqual(["1 quarantined"]);
  });

  it("shows the task details under the task, and nothing when there are none", () => {
    const { unmount } = bar();
    expect(document.querySelector(".op-task-details")).toBeNull();
    unmount();
    bar({ recordingSnapshot: snap({ taskDetails: "Left hand, blue cup" }) });
    expect(screen.getByText("Left hand, blue cup")).not.toBeNull();
  });

  it("flags an unset task rather than leaving a blank", () => {
    bar({ recordingSnapshot: snap({ taskText: "", readyToRecord: false }) });
    expect(screen.getByText("No task set")).not.toBeNull();
  });

  it("counts up the take in progress and shows nothing while idle", () => {
    const { rerender } = bar({
      recordingSnapshot: snap({ episodePhase: "RECORDING", currentEpisodeElapsedMs: 42_000 }),
      recordingSnapshotReceivedAtMonotonic: performance.now(),
    });
    expect(screen.getByText("REC")).not.toBeNull();
    expect(screen.getByText("0:42")).not.toBeNull();
    rerender(
      <OperatorBar
        response={null}
        live={true}
        recordingSnapshot={snap()}
        recordingSnapshotReceivedAtMonotonic={performance.now()}
        operatorName="op"
        hasControlToken={true}
        pendingPhase="idle"
      />,
    );
    expect(screen.queryByText("0:42")).toBeNull();
  });

  it("keeps REC and its clock on screen beside the backend's reason it is not ready, while the take goes on", () => {
    bar({ recordingSnapshot: snap({ episodePhase: "RECORDING", currentEpisodeElapsedMs: 42_000, readyToRecord: false, notReadyReason: RECORDER_CANNOT_WRITE }) });
    const region = screen.getByRole("region", { name: "Operator status" });
    expect(within(region).getByText("REC")).not.toBeNull();
    expect(within(region).getByText("0:42")).not.toBeNull();
    expect(within(region).getByText(`Still recording. ${RECORDER_CANNOT_WRITE}`)).not.toBeNull();
    expect(region.querySelector(".op-rec")?.className).toBe("op-rec op-rec--recording");
  });

  it("holds the take's clock still from the press that stopped it, while the take is saved", async () => {
    vi.useFakeTimers();
    try {
      const ended = snap({ episodePhase: "RECORDING", currentEpisodeId: "e1", currentEpisodeElapsedMs: 42_000, currentEpisodeEnding: true, readyToRecord: false });
      bar({ recordingSnapshot: ended, pendingPhase: "stopping" });
      const region = screen.getByRole("region", { name: "Operator status" });
      expect(within(region).getByText("SAVING")).not.toBeNull();
      expect(within(region).getByText("0:42")).not.toBeNull();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000);
      });
      expect(within(region).getByText("0:42")).not.toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows no running timer next to NO FEED", () => {
    bar({
      live: false,
      recordingSnapshot: snap({ episodePhase: "RECORDING", currentEpisodeElapsedMs: 42_000 }),
      recordingSnapshotReceivedAtMonotonic: performance.now(),
    });
    expect(screen.getByText("NO FEED")).not.toBeNull();
    expect(screen.queryByText("0:42")).toBeNull();
  });

  it("summarises the last take in its outcome's word and mark and its length, with the reasons a hover away", () => {
    bar({ recordingSnapshot: snap({ lastResult: takeResult("rejected", { durationMs: 41_000 }) }) });
    const last = document.querySelector(".op-last") as HTMLElement;
    expect(last.querySelector(".op-last-value")?.textContent).toBe("Rejected · 0:41");
    expect(last.querySelector(".outcome-mark")?.className).toBe("outcome-mark outcome-mark--rejected");
    expect(last.getAttribute("title")).toBe(CAMERA_SLOW);
  });

  it.each([
    ["kept", "Kept · 0:02", "kept"],
    ["flagged", "Flagged · 0:02", "flagged"],
    ["quarantined", "Quarantined · 0:02", "quarantined"],
    ["rejected_data_kept", "Rejected · 0:02", "rejected"],
    ["discarded", "Discarded · 0:00", "discarded"],
    ["interrupted", "Interrupted · 0:01", "pending"],
  ] as const)("names a %s take as such, under that outcome's mark", (outcome, line, shape) => {
    bar({ recordingSnapshot: snap({ lastResult: takeResult(outcome) }) });
    const value = document.querySelector(".op-last-value") as HTMLElement;
    expect(value.textContent).toBe(line);
    expect(value.querySelector(".outcome-mark")?.className).toBe(`outcome-mark outcome-mark--${shape}`);
  });

  it("names a take whose outcome it does not recognise as unknown with the backend's word, never as kept", () => {
    bar({ recordingSnapshot: snap({ lastResult: takeResult("unknown", { reportedAs: "kept (disposition REJECTED)" }) }) });
    const value = document.querySelector(".op-last-value") as HTMLElement;
    expect(value.textContent).toBe("Unknown (kept (disposition REJECTED)) · 0:02");
    expect(value.querySelector(".outcome-mark")?.className).toBe("outcome-mark outcome-mark--unknown");
  });

  it("counts a kept take's warnings without calling them reasons", () => {
    bar({ recordingSnapshot: snap({ lastResult: takeResult("kept", { warnings: DROP_WARNINGS }) }) });
    expect(document.querySelector(".op-last-value")?.textContent).toBe("Kept · 0:02 · 2 warnings");
    expect(document.querySelector(".op-last")?.getAttribute("title")).toBeNull();
  });

  it("never says all devices are fine from a stale feed", () => {
    bar({ live: false });
    expect(screen.queryByText("All devices OK")).toBeNull();
    expect(screen.getByText("Last known: no faults")).not.toBeNull();
  });

  it("says every device is fine, or counts the ones that are not and lists them first", () => {
    const { unmount } = bar();
    expect(screen.getByText("All devices OK")).not.toBeNull();
    unmount();
    bar({
      response: status(
        [device("openxr/headset", DeviceState.CONNECTED), device("manus/hand/left", DeviceState.DISCONNECTED, "glove asleep")],
        [],
      ),
    });
    expect(screen.getByText("1 need attention")).not.toBeNull();
    const chips = within(screen.getByRole("list", { name: "Device health" })).getAllByRole("listitem");
    expect(chips[0].textContent).toContain("Glove L");
    expect(chips[0].textContent).toContain("glove asleep");
    expect(chips[1].textContent).toBe("Headset");
  });

  it("says so when no device has been reported yet", () => {
    bar({ response: null });
    expect(screen.getByText("none reported yet")).not.toBeNull();
  });

  it("says beside the recording state that the batch is a practice batch, and counts its kept takes as practice", () => {
    const { rerender } = bar({ recordingSnapshot: snap({ practice: true, savedCount: 3 }) });
    expect(screen.getByRole("status").textContent).toBe("Practice batch: not uploaded");
    expect(document.querySelector(".op-saved")?.textContent).toBe("3practice kept");
    rerender(
      <OperatorBar
        response={null}
        live={true}
        recordingSnapshot={snap({ savedCount: 3 })}
        recordingSnapshotReceivedAtMonotonic={performance.now()}
        operatorName="op"
        hasControlToken={true}
        pendingPhase="idle"
      />,
    );
    expect(screen.queryByRole("status")).toBeNull();
    expect(document.querySelector(".op-saved")?.textContent).toBe("3kept");
    // With no snapshot yet nothing is said.
    bar({ recordingSnapshot: null });
    expect(screen.queryByRole("status")).toBeNull();
  });
});
