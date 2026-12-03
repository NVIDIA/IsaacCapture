// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The operator's status bar: what the take is doing, what the task is, how many takes of the batch were kept and how
 * many were not, how the last one went, and whether every device and camera is healthy. Read-only -- the recording controls themselves stay in
 * RecordingPanel, which this bar never duplicates -- and derived only from the backend's own recording snapshot and
 * capture status, so it can never claim a state those facts do not support.
 */

import { useEffect, useReducer } from "react";

import type { CaptureStatusResponse } from "./captureStatus";
import { chipsNeedingAttention, deriveHealthChips, type HealthChip } from "./deviceHealth";
import { formatElapsed } from "./formatElapsed";
import { OutcomeMark } from "./outcomeMarks";
import type { EpisodeResultSummary, RecordingSnapshot } from "./recordingTypes";
import type { RecordingPhase } from "./recordingUiReducer";
import { sentence } from "./sentence";
import { takeElapsedMs, takingData } from "./takeClock";
import { OUTCOME_VIEW, RESTART_THE_BACKEND, counted, onlyDiscarded, takeNeedingRestart, type OutcomeShape } from "./takeOutcomeText";

/** How the recording indicator is drawn. */
export type RecVariant = "recording" | "busy" | "ready" | "idle" | "warning" | "stale";

export interface RecIndicator {
  /** The big word: REC, READY, SAVING, ... */
  label: string;
  variant: RecVariant;
  /** A short sentence of why, when the state needs one. */
  hint: string | null;
}

/** What the operator has entered in this browser. Recording is refused until both are set, whatever the backend's
 * own readiness says, so READY must not be claimed without them. */
export interface OperatorSetup {
  operatorSet: boolean;
  controlTokenSet: boolean;
}

/** What the indicator says first when the backend gives a reason it is not ready while a take is being recorded. */
export const STILL_RECORDING = "Still recording.";

/** The recording indicator for one backend snapshot. ``live`` is false when the feed is stale or finished, in which
 * case the snapshot is last-known state and is labelled so rather than shown as current. */
export function deriveRecIndicator(
  snapshot: RecordingSnapshot | null,
  live: boolean,
  setup: OperatorSetup = { operatorSet: true, controlTokenSet: true },
  pendingPhase: RecordingPhase = "idle",
): RecIndicator {
  if (snapshot === null) return { label: "WAITING", variant: "idle", hint: "Waiting for the recording service" };
  if (!live) return { label: "NO FEED", variant: "stale", hint: "Showing the last known state" };
  // The recorder holds a take's data from the press that started it, while it still opens the take's files: the
  // take is being recorded from then, whatever is still in flight.
  const recording: RecIndicator = { label: "REC", variant: "recording", hint: null };
  // A command this browser has sent and not yet seen answered. The backend's phase only changes once it finishes
  // (a stop can take seconds to write the take), so without this the bar would keep saying REC after Stop.
  switch (pendingPhase) {
    case "starting":
      return takingData(snapshot) ? recording : { label: "STARTING", variant: "busy", hint: null };
    case "stopping":
      // The take ended at the press; what goes on is its sealing and its checks.
      return { label: "SAVING", variant: "busy", hint: "Do not unplug anything yet" };
    case "discarding":
      return { label: "DISCARDING", variant: "busy", hint: null };
    case "restarting":
      return { label: "NEW BATCH", variant: "busy", hint: null };
    case "recovering":
      return { label: "RECOVERING", variant: "busy", hint: "Finishing the interrupted take" };
    case "discardingPending":
      return { label: "DISCARDING", variant: "busy", hint: null };
    case "uncertain":
      return { label: "UNKNOWN", variant: "warning", hint: "The last command's outcome is unknown -- wait for the status to settle" };
    default:
      break;
  }
  // Another browser's take, or this one's before its page has caught up: recorded from its press, and stopped
  // from the press that ended it, in the backend's own words.
  if (snapshot.currentEpisodeEnding && snapshot.episodePhase === "RECORDING") return { label: "STOPPING", variant: "busy", hint: null };
  if (takingData(snapshot) && (snapshot.episodePhase === "IDLE" || snapshot.episodePhase === "STARTING")) return recording;
  switch (snapshot.episodePhase) {
    case "RECORDING":
      // The backend can stop being ready for another take while this one goes on: its recordings folder stopped
      // taking writes for a moment, say. It does not interrupt the take for that, so the indicator stays REC with
      // its clock, and says the take goes on before it gives the backend's reason, which reads like a failure.
      return { label: "REC", variant: "recording", hint: snapshot.notReadyReason !== null ? `${STILL_RECORDING} ${sentence(snapshot.notReadyReason)}` : null };
    case "STARTING":
      return { label: "STARTING", variant: "busy", hint: null };
    case "STOPPING":
      return { label: "STOPPING", variant: "busy", hint: null };
    case "FINALIZING":
      return { label: "SAVING", variant: "busy", hint: "Do not unplug anything yet" };
    case "RECOVERY_REQUIRED":
      // A take whose encoder outlived a kill is not one to recover: the sentence says what ends it.
      if (takeNeedingRestart(snapshot.pendingTakes) !== null) return { label: "RECOVERY", variant: "warning", hint: RESTART_THE_BACKEND };
      // Nor is one whose encoder the backend still holds: Recover is never offered for it.
      if (snapshot.pendingTakes.some((take) => take.current && onlyDiscarded(take))) return { label: "RECOVERY", variant: "warning", hint: "An interrupted take is holding Record -- discard it" };
      return { label: "RECOVERY", variant: "warning", hint: "An interrupted take is holding Record -- recover or discard it" };
    case "IDLE": {
      if (!snapshot.readyToRecord) {
        // The backend's reason first: station setup and capture come before the task in the operator's order.
        const reason = snapshot.notReadyReason !== null ? sentence(snapshot.notReadyReason) : null;
        return { label: "NOT READY", variant: "idle", hint: reason ?? (snapshot.taskText ? null : "Set a task to enable Record") };
      }
      // The backend would admit a take, but this browser may not be allowed to start one yet.
      if (!setup.operatorSet || !setup.controlTokenSet) {
        const missing = [!setup.operatorSet && "an operator name", !setup.controlTokenSet && "the control token"].filter(Boolean);
        return { label: "SET UP", variant: "warning", hint: `Enter ${missing.join(" and ")} below` };
      }
      return { label: "READY", variant: "ready", hint: null };
    }
    default: {
      // A phase added to the backend must be handled above; the compiler flags it here, and at runtime stay honest.
      const unhandled: never = snapshot.episodePhase;
      return { label: "UNKNOWN", variant: "warning", hint: `Unrecognised recording phase: ${String(unhandled)}` };
    }
  }
}

interface OperatorBarProps {
  response: CaptureStatusResponse | null;
  /** False when the feed is stale or finished: everything shown is then last-known, never current. */
  live: boolean;
  recordingSnapshot: RecordingSnapshot | null;
  recordingSnapshotReceivedAtMonotonic: number | null;
  /** The operator name this browser has entered, or null. */
  operatorName: string | null;
  /** Whether this browser has entered the recording control token. */
  hasControlToken: boolean;
  /** The recording panel's own in-flight phase (see RecordingPanel's onPhaseChange). */
  pendingPhase: RecordingPhase;
}

/** One device or camera chip: its name, a tone dot, and the reason only when something is wrong. */
function HealthChipView({ chip }: { chip: HealthChip }) {
  const unhealthy = chip.tone === "warning" || chip.tone === "critical";
  return (
    <li className={`op-chip op-chip--${chip.tone}`} title={chip.detail ?? `${chip.label}: ${chip.state}`}>
      <span className="op-chip-dot" aria-hidden="true" />
      <span className="op-chip-label">{chip.label}</span>
      {/* A healthy device is just its name; only a problem spends space on the reason. */}
      {unhealthy && <span className="op-chip-state">{chip.detail ?? chip.state}</span>}
    </li>
  );
}

/** The last take in a line for the bar: its outcome's word and its length. Why it ended so is written out above
 * the cameras; here only a kept take says more, since its warnings are the one thing its word does not hint at.
 * An unrecognised outcome carries the backend's own word, so it is never read as one of the known endings. */
function lastTakeLine(last: EpisodeResultSummary): string {
  const word = last.outcome === "unknown" ? `Unknown (${last.reportedAs})` : OUTCOME_VIEW[last.outcome].word;
  const warnings = last.outcome === "kept" && last.warnings.length > 0 && counted(last.warnings.length, "warning");
  return [word, formatElapsed(last.durationMs), warnings].filter(Boolean).join(" · ");
}

/** The batch's takes that were not kept, by what became of them; a kind with none is left out. */
function notKept(snapshot: RecordingSnapshot | null): { shape: OutcomeShape; text: string }[] {
  if (snapshot === null) return [];
  const counts: [OutcomeShape, number, string][] = [
    ["flagged", snapshot.flaggedCount, "flagged"],
    ["quarantined", snapshot.quarantinedCount, "quarantined"],
    ["rejected", snapshot.rejectedCount, "rejected"],
  ];
  return counts.filter(([, count]) => count > 0).map(([shape, count, word]) => ({ shape, text: `${count} ${word}` }));
}

/** The read-only status bar above the cameras: recording state, task, counts, last take and device health. */
export function OperatorBar({
  response,
  live,
  recordingSnapshot,
  recordingSnapshotReceivedAtMonotonic,
  operatorName,
  hasControlToken,
  pendingPhase,
}: OperatorBarProps) {
  // Re-render once a second while a take is running so the timer advances; released as soon as it is not.
  const [, tick] = useReducer((n: number) => n + 1, 0);
  const running = live && takingData(recordingSnapshot);
  useEffect(() => {
    if (!running) return undefined;
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, [running]);

  const rec = deriveRecIndicator(recordingSnapshot, live, { operatorSet: operatorName !== null, controlTokenSet: hasControlToken }, pendingPhase);
  // A retained snapshot cannot vouch that the take is still running, so a stale feed shows no clock.
  const elapsedMs = live ? takeElapsedMs(recordingSnapshot, recordingSnapshotReceivedAtMonotonic) : null;
  const chips = deriveHealthChips(response, live);
  const problems = chipsNeedingAttention(chips);
  const task = recordingSnapshot?.taskText ?? "";
  const details = recordingSnapshot?.taskDetails ?? "";
  const last = recordingSnapshot?.lastResult ?? null;
  const marked = notKept(recordingSnapshot);
  const practice = recordingSnapshot?.practice === true;

  return (
    <section className="op-bar" aria-label="Operator status">
      <div className={`op-rec op-rec--${rec.variant}`}>
        <span className="op-rec-dot" aria-hidden="true" />
        <div className="op-rec-text">
          <span className="op-rec-label" aria-live="polite">
            {rec.label}
          </span>
          {rec.hint !== null && <span className="op-rec-hint">{rec.hint}</span>}
        </div>
        {elapsedMs !== null && <span className="op-rec-time">{formatElapsed(elapsedMs)}</span>}
        {/* Beside the recording state itself, for as long as the batch is a practice batch: whoever looks at the
            bar to see whether a take runs also sees that it is not real data. */}
        {practice && (
          <span className="op-practice" role="status" title="Takes recorded now stay on this station and are never uploaded.">
            Practice batch: not uploaded
          </span>
        )}
      </div>

      <div className="op-task">
        <span className="op-kicker">Task</span>
        <p className={`op-task-text${task === "" ? " op-task-text--unset" : ""}`}>{task === "" ? "No task set" : task}</p>
        {details !== "" && (
          <p className="op-task-details" title={details}>
            {details}
          </p>
        )}
      </div>

      <div className="op-counts">
        {/* Good takes only: one the checks marked bad or rejected is counted beside it, under its own mark. */}
        <div className="op-saved">
          <span className="op-saved-count">{recordingSnapshot?.savedCount ?? "—"}</span>
          <span className="op-kicker">{practice ? "practice kept" : "kept"}</span>
        </div>
        {marked.length > 0 && (
          <ul className="op-marked" aria-label="Takes of this batch that were not kept">
            {marked.map(({ shape, text }) => (
              <li key={shape}>
                <OutcomeMark shape={shape}>{text}</OutcomeMark>
              </li>
            ))}
          </ul>
        )}
        {last !== null && (
          // The reasons are written out above the cameras; here they are only a hover away as well.
          <div className="op-last" title={last.reasons.length > 0 ? last.reasons.join(" ") : undefined}>
            <span className="op-kicker">Last take</span>
            <span className="op-last-value">
              <OutcomeMark shape={OUTCOME_VIEW[last.outcome].shape}>{lastTakeLine(last)}</OutcomeMark>
            </span>
          </div>
        )}
      </div>

      <div className="op-health">
        <span className="op-kicker">
          {chips.length === 0
            ? "Devices"
            : problems.length > 0
              ? `${problems.length} need attention`
              : // A retained feed cannot vouch for the devices now, so it never claims they are fine.
                live
                ? "All devices OK"
                : "Last known: no faults"}
        </span>
        {chips.length === 0 ? (
          <span className="op-health-empty">none reported yet</span>
        ) : (
          <ul className="op-chips" aria-label="Device health">
            {/* Problems first, so a fault is never buried behind a row of healthy chips. */}
            {[...problems, ...chips.filter((c) => !problems.includes(c))].map((chip) => (
              <HealthChipView key={chip.key} chip={chip} />
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
