// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The takes that wait for the operator, as rows at the top of the day's summary: the open session's and everything
 * earlier sessions of this station left behind, of any day. Which takes wait is the backend's to say (an
 * interrupted one, one whose data a failed integrity check left on disk, a record found in a folder it was not
 * written for), so nothing here assumes why. Each row says why the take waits and what Recover would do, in the
 * backend's sentences, and carries the buttons the backend allows for it. What became of a take resolved here is
 * shown under the rows, from the same result the recording screen shows.
 */

import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { DiscardTakeDialog } from "./DiscardTakeDialog";
import { formatElapsed } from "./formatElapsed";
import { OutcomeIcon, OutcomeMark } from "./outcomeMarks";
import { PendingTakeActions, type PendingAction } from "./PendingTakeActions";
import type { EpisodeResultSummary, PendingTake, RecordingCommandResult } from "./recordingTypes";
import { Card, errorMessage } from "./settingsParts";
import { TakeResultBody } from "./TakeOutcomeBanner";
import { OUTCOME_VIEW, takeNumber, type OutcomeShape } from "./takeOutcomeText";

/** The pending takes and the two commands, as the page hands them to the day's summary. */
export interface PendingTakeControls {
  /** Every take waiting, from the recording snapshot. */
  takes: readonly PendingTake[];
  /** What became of the take that last ended or was last resolved, from the same snapshot. */
  lastResult: EpisodeResultSummary | null;
  /** Why neither command can be sent now; null when they can. */
  blockedReason: string | null;
  /** Sends Recover for a take and resolves with the backend's reply. */
  recover: (take: PendingTake) => Promise<RecordingCommandResult>;
  /** Sends Discard for a take and resolves with the backend's reply. The card asks the operator first. */
  discard: (take: PendingTake) => Promise<RecordingCommandResult>;
}

export interface PendingTakesCardProps {
  /** The takes and commands; null while the recording backend has not reported, and nothing is drawn then. */
  pending: PendingTakeControls | null;
  /** Told after a take was recovered or discarded, so the day's counts are read again. */
  onResolved: () => void;
  /** Told when the question before a discard opens and closes, so the dialog under it leaves Escape to it. */
  onQuestionChange: (open: boolean) => void;
}

/** The mark and word a row carries, from what the backend sent about it. A row the page could not read is marked
 * unknown; one nothing may be done with from the page says so rather than "pending". */
function markOf(take: PendingTake): { shape: OutcomeShape; word: string } {
  if (take.unreadable !== null) return { shape: "unknown", word: "Unknown" };
  if (take.phase === "REJECTED") return { shape: "rejected", word: "Rejected, data kept" };
  if (!take.recoverable && !take.discardable) return { shape: "discarded", word: "Left alone" };
  return { shape: "pending", word: "Pending" };
}

/** The facts that tell one pending take from another: its length, task and operator. */
function factsOf(take: PendingTake): string {
  // A take cut off while it was being written has no known length.
  return [take.durationMs > 0 && formatElapsed(take.durationMs), take.task, take.operator].filter(Boolean).join(" · ");
}

/** List the pending takes with Recover and Discard, and what became of the one resolved last. */
export function PendingTakesCard({ pending, onResolved, onQuestionChange }: PendingTakesCardProps) {
  // One command at a time, as the connection allows: the take it is for, and which of the two.
  const [busy, setBusy] = useState<{ episodeId: string; action: PendingAction } | null>(null);
  const [feedback, setFeedback] = useState<{ episodeId: string; text: string } | null>(null);
  const [question, setQuestion] = useState<PendingTake | null>(null);
  // The take resolved from this card, so its result is shown here and not one of a take that ended before.
  const [resolved, setResolved] = useState<string | null>(null);
  useEffect(() => {
    onQuestionChange(question !== null);
  }, [question, onQuestionChange]);
  // Closing the card with the question open must not leave the dialog under it deaf to Escape.
  useEffect(() => () => onQuestionChange(false), [onQuestionChange]);
  if (pending === null) return null;
  const result = pending.lastResult !== null && pending.lastResult.episodeId === resolved ? pending.lastResult : null;
  if (pending.takes.length === 0 && result === null) return null;

  /** Send one of the two commands for a take and show the backend's answer beside it. */
  const run = (take: PendingTake, action: PendingAction) => {
    setBusy({ episodeId: take.episodeId, action });
    setFeedback(null);
    (action === "recover" ? pending.recover : pending.discard)(take).then(
      (reply) => {
        setBusy(null);
        if (reply.outcome === "rejected") {
          setFeedback({ episodeId: take.episodeId, text: reply.reason ?? "The backend refused and gave no reason." });
          return;
        }
        // "ok" says the step ran; what became of the take arrives with the snapshot and is shown below.
        setResolved(take.episodeId);
        onResolved();
      },
      (error: unknown) => {
        setBusy(null);
        setFeedback({ episodeId: take.episodeId, text: errorMessage(error) });
      },
    );
  };

  return (
    <Card title="Takes waiting for a decision" lead="Each has data on disk that the recorder neither finished nor removed. Its row says why it waits and what can be done; Discard removes a take's recorded data for good.">
      {pending.takes.length > 0 && (
        <ul className="pending-takes" aria-label="Takes waiting to be recovered or discarded">
          {pending.takes.map((take, position) => (
            // A row the page could not read may have no id of its own.
            <li key={take.episodeId === "" ? `unread:${position}` : take.episodeId} className="pending-take">
              <div className="pending-take-facts">
                <OutcomeMark shape={markOf(take).shape}>{markOf(take).word}</OutcomeMark>
                <span className="pending-take-name">{take.episodeId === "" ? "A take the backend listed" : `Take ${takeNumber(take.episodeId)} · ${take.sessionId}`}</span>
                <span className="settings-note">{factsOf(take)}</span>
                {take.current && <span className="pending-take-holds">Holds Record</span>}
              </div>
              {take.reason !== "" && <p className="pending-take-reason">{take.reason}</p>}
              <PendingTakeActions
                take={take}
                // One command runs at a time; the other rows wait for it.
                blockedReason={pending.blockedReason ?? (busy !== null && busy.episodeId !== take.episodeId ? "Another take is being resolved" : null)}
                busy={busy?.episodeId === take.episodeId ? busy.action : null}
                feedback={feedback?.episodeId === take.episodeId ? feedback.text : null}
                onRecover={() => run(take, "recover")}
                onDiscard={() => setQuestion(take)}
              />
            </li>
          ))}
        </ul>
      )}
      {result !== null && (
        <section className={`take-outcome take-outcome--${OUTCOME_VIEW[result.outcome].shape}`} aria-label="Take just resolved">
          <OutcomeIcon shape={OUTCOME_VIEW[result.outcome].shape} className="take-outcome-icon" />
          <TakeResultBody result={result} />
        </section>
      )}
      {/* Outside the dialog under it, whose box would otherwise clip and position the question. */}
      {question !== null &&
        createPortal(
          <DiscardTakeDialog
            take={question}
            onDiscard={() => {
              setQuestion(null);
              run(question, "discard");
            }}
            onKeep={() => setQuestion(null)}
          />,
          document.body,
        )}
    </Card>
  );
}
