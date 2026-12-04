// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * What became of the last take, above the cameras, where the operator is looking when a take ends: its outcome in
 * a headline with its own mark, then why, in the backend's sentences. It stays until the next take starts.
 *
 * A take that waits for the operator carries its buttons here when it is the take the result is about. The
 * unresolved take of the open session holds Record, so it is always shown, also when the last result is about
 * another take. Every other take that waits holds nothing: those are counted in one line that opens the day's
 * summary, which lists them.
 */

import { useState } from "react";

import { formatElapsed } from "./formatElapsed";
import { OutcomeIcon } from "./outcomeMarks";
import { PendingTakeActions, type PendingAction } from "./PendingTakeActions";
import type { EpisodeResultSummary, PendingTake, RecordingSnapshot, TakeAlignmentSummary } from "./recordingTypes";
import { OUTCOME_VIEW, counted, holdsRecordWords, outcomeEffect, outcomeHeadline, takeNumber } from "./takeOutcomeText";

/** The two commands as the place showing a pending take is given them. */
export interface PendingTakeCommands {
  /** Why neither command can be sent now; null when they can. */
  blockedReason: string | null;
  /** The take one of the two is running for, and which; null when neither is running. */
  busy: { episodeId: string; action: PendingAction } | null;
  /** What the backend last answered to one of the two that it refused, with the take it was for. */
  feedback: { episodeId: string; text: string } | null;
  /** Sends Recover for a take. */
  onRecover: (take: PendingTake) => void;
  /** Asks to discard a take; the question comes before anything is removed. */
  onDiscard: (take: PendingTake) => void;
}

/** The two buttons of one take, given the commands of the place showing it. */
function ActionsFor({ take, commands }: { take: PendingTake; commands: PendingTakeCommands }) {
  return (
    <PendingTakeActions
      take={take}
      blockedReason={commands.blockedReason}
      busy={commands.busy?.episodeId === take.episodeId ? commands.busy.action : null}
      feedback={commands.feedback?.episodeId === take.episodeId ? commands.feedback.text : null}
      onRecover={() => commands.onRecover(take)}
      onDiscard={() => commands.onDiscard(take)}
    />
  );
}

/** Whether the take's time-aligned copy was made, under its outcome: the backend's word for the state, and for a
 * take left without its copy the reason and when it is tried next. In the warning colour only then, with the
 * word saying which it is, so that a kept take whose copy is missing does not pass for a finished one. */
function AlignmentLine({ alignment }: { alignment: TakeAlignmentSummary }) {
  const attention = alignment.state === "failed" || alignment.state === "refused";
  const said = [alignment.reason, alignment.note].filter((part): part is string => part !== null).join(" ");
  return (
    <p className={attention ? "take-outcome-effect take-outcome-alignment tone-warning" : "take-outcome-effect take-outcome-alignment"}>
      Time-aligned copy: {(alignment.word ?? alignment.state).toLowerCase()}
      {said !== "" && `. ${said}`}
    </p>
  );
}


/** The result's own text: headline, the backend's reasons, what follows from the outcome, the recorder's notes,
 * where the data is when that is somewhere unusual, and the warnings behind a disclosure. `holdsRecord` is what is
 * said of a take that still holds Record; null for one that does not. */
export function TakeResultBody({ result, holdsRecord = null }: { result: EpisodeResultSummary; holdsRecord?: string | null }) {
  const effect = outcomeEffect(result);
  // The recorder's notes are an interrupted take's reasons already; only a note not yet said is added. A note
  // stays with a take after it is recovered, so it is labelled: beside "kept" it must not read as the outcome's reason.
  const notes = result.issues.filter((note) => !result.reasons.includes(note));
  // A kept take is where every kept take is. One set aside, or left behind by a failed check, is not.
  const showLocation = result.location !== null && (result.outcome === "quarantined" || result.outcome === "rejected_data_kept");
  return (
    // Announced when it changes. The buttons beside it are kept out of the announcement.
    <div className="take-outcome-body" role="status">
      <h2 className="take-outcome-headline">
        {outcomeHeadline(result)}
        <span className="take-outcome-length">{formatElapsed(result.durationMs)}</span>
      </h2>
      {result.reasons.length > 0 && (
        <ul className="take-outcome-reasons">
          {result.reasons.map((reason, index) => (
            <li key={`${index}:${reason}`}>{reason}</li>
          ))}
        </ul>
      )}
      {effect !== null && <p className="take-outcome-effect">{effect}</p>}
      {holdsRecord !== null && <p className="take-outcome-effect">{holdsRecord}</p>}
      {result.alignment !== null && <AlignmentLine alignment={result.alignment} />}
      {notes.length > 0 && (
        <ul className="take-outcome-notes" aria-label="Recorder notes">
          {notes.map((note, index) => (
            <li key={`${index}:${note}`}>Recorder note: {note}</li>
          ))}
        </ul>
      )}
      {showLocation && (
        <p className="take-outcome-where">
          Location: <code>{result.location}</code>
        </p>
      )}
      {result.warnings.length > 0 && (
        // A disclosure, not a tooltip: it opens from the keyboard and on a touch screen.
        <details className="take-outcome-warnings">
          <summary>{counted(result.warnings.length, "warning")}</summary>
          <ul>
            {result.warnings.map((warning, index) => (
              <li key={`${index}:${warning}`}>{warning}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

/** The last take's result, with its two buttons when it is still waiting to be recovered or discarded. */
function ResultBlock({ result, pending, commands }: { result: EpisodeResultSummary; pending: PendingTake | null; commands: PendingTakeCommands }) {
  const { shape } = OUTCOME_VIEW[result.outcome];
  return (
    <section className={`take-outcome take-outcome--${shape}`} aria-label="Last take">
      <OutcomeIcon shape={shape} className="take-outcome-icon" />
      <TakeResultBody result={result} holdsRecord={pending?.current === true ? holdsRecordWords(pending) : null} />
      {pending !== null && <ActionsFor take={pending} commands={commands} />}
    </section>
  );
}

/** The outcome of a take that was checked after Record was offered again, with the button that puts it away. */
function LaterBlock({ result, onSeen }: { result: EpisodeResultSummary; onSeen: () => void }) {
  const { shape } = OUTCOME_VIEW[result.outcome];
  return (
    <section className={`take-outcome take-outcome--${shape}`} aria-label="Take checked afterwards">
      <OutcomeIcon shape={shape} className="take-outcome-icon" />
      <TakeResultBody result={result} />
      <button type="button" className="recording-button recording-button--secondary recording-button--small" onClick={onSeen}>
        Seen
      </button>
    </section>
  );
}

/** The open session's unresolved take when the last result is about another take: it still holds Record. */
function HeldBlock({ take, commands }: { take: PendingTake; commands: PendingTakeCommands }) {
  // A row the page could not read is not called interrupted: all it knows is that the backend says it holds Record.
  const name = take.episodeId === "" ? "A take" : `Take ${takeNumber(take.episodeId)}`;
  const shape = take.unreadable === null ? "pending" : "unknown";
  return (
    <section className={`take-outcome take-outcome--${shape}`} aria-label="Take holding Record">
      <OutcomeIcon shape={shape} className="take-outcome-icon" />
      <div className="take-outcome-body" role="status">
        <h2 className="take-outcome-headline">
          {take.unreadable === null ? `${name} ${OUTCOME_VIEW.interrupted.headline}` : `${name} is holding Record`}
          {/* A take cut off while it was being written has no known length. */}
          {take.durationMs > 0 && <span className="take-outcome-length">{formatElapsed(take.durationMs)}</span>}
        </h2>
        {take.reason !== "" && (
          <ul className="take-outcome-reasons">
            <li>{take.reason}</li>
          </ul>
        )}
        <p className="take-outcome-effect">{holdsRecordWords(take)}</p>
      </div>
      <ActionsFor take={take} commands={commands} />
    </section>
  );
}

export interface TakeOutcomeAreaProps {
  /** The backend's recording facts; null before the first arrives, and nothing is drawn then. */
  snapshot: RecordingSnapshot | null;
  /** Recover and Discard for a pending take shown here. */
  commands: PendingTakeCommands;
  /** Opens the day's summary, which lists every take that waits; absent, their line has no button. */
  onReviewEarlier?: () => void;
}

/** Everything the recording screen says about takes that have ended: the open session's unresolved take, the last
 * result, and how many other takes wait. Nothing while a take is being recorded. */
export function TakeOutcomeArea({ snapshot, commands, onReviewEarlier }: TakeOutcomeAreaProps) {
  // The outcomes the operator has said were seen, by take. Kept by the page: a reload shows them again.
  const [seen, setSeen] = useState<ReadonlySet<string>>(new Set());
  if (snapshot === null) return null;
  const between = snapshot.episodePhase === "IDLE" || snapshot.episodePhase === "RECOVERY_REQUIRED";
  const shown = between ? snapshot.lastResult : null;
  // An outcome that came in after Record was offered again stays until it is marked seen, whatever is being
  // recorded: a take rejected during the next one must not pass unnoticed. Not twice beside the last result.
  const later = snapshot.checkedTakes.filter((result) => !seen.has(result.episodeId) && result.episodeId !== shown?.episodeId);
  const waiting = snapshot.checkingTakes.filter((episodeId) => episodeId !== shown?.episodeId).length;
  const afterwards = (
    <>
      {later.map((result) => (
        <LaterBlock key={result.episodeId} result={result} onSeen={() => setSeen((before) => new Set([...before, result.episodeId]))} />
      ))}
      {waiting > 0 && (
        <p className="take-outcome-earlier" role="status">
          <OutcomeIcon shape="pending" />
          <span>{waiting === 1 ? "1 earlier take is still being checked." : `${waiting} earlier takes are still being checked.`}</span>
        </p>
      )}
    </>
  );
  // Once the next take starts, the screen is about that take, but for what its predecessors turned out to be.
  if (!between) return later.length > 0 || waiting > 0 ? <div className="take-outcome-area">{afterwards}</div> : null;
  const last = snapshot.lastResult;
  // A row with no id is one the page could not read: it is nobody's result.
  const lastPending = last === null ? null : (snapshot.pendingTakes.find((take) => take.episodeId !== "" && take.episodeId === last.episodeId) ?? null);
  const held = snapshot.pendingTakes.find((take) => take.current && take !== lastPending) ?? null;
  // The rest hold nothing: a rejected take with its data kept, what earlier sessions left, a row that was not read.
  const others = snapshot.pendingTakes.filter((take) => take !== lastPending && take !== held).length;
  if (last === null && held === null && others === 0 && later.length === 0 && waiting === 0) return null;
  // "Other" only when a waiting take is shown above, so the count is not read as including that one.
  const other = held !== null || lastPending !== null ? "other " : "";
  return (
    <div className="take-outcome-area">
      {afterwards}
      {held !== null && <HeldBlock take={held} commands={commands} />}
      {last !== null && <ResultBlock result={last} pending={lastPending} commands={commands} />}
      {others > 0 && (
        <p className="take-outcome-earlier">
          <OutcomeIcon shape="pending" />
          <span>{others === 1 ? `1 ${other}take is waiting for a decision.` : `${others} ${other}takes are waiting for a decision.`}</span>
          {onReviewEarlier !== undefined && (
            <button type="button" className="recording-button recording-button--secondary recording-button--small" onClick={onReviewEarlier}>
              Review in End of day
            </button>
          )}
        </p>
      )}
    </div>
  );
}
