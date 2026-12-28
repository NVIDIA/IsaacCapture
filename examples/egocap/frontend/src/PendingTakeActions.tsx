// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * What can be done with one take that waits: the backend's own sentence of what Recover would do or what the take
 * needs, and the buttons the backend allows for it. Used where the take of the open session is shown on the
 * recording screen and in the day's list of takes waiting.
 *
 * Which buttons a take gets is the backend's decision, sent with the take: Recover only when it can be finished
 * now, Discard only when the take may be removed. The page adds no verdict of its own. A button that is not
 * offered is not drawn, so a take whose recovery is only not known yet does not show a Recover that looks refused.
 */

import { useId } from "react";
import type { PendingTake } from "./recordingTypes";
import { takeNumber } from "./takeOutcomeText";

/** Which of the two commands is running for a take. */
export type PendingAction = "recover" | "discard";

export interface PendingTakeActionsProps {
  /** The take the buttons act on. */
  take: PendingTake;
  /** Why neither command can be sent now; null when they can. */
  blockedReason: string | null;
  /** Which of the two is running for this take; null when neither. */
  busy: PendingAction | null;
  /** What the backend answered when it refused the last of the two for this take, or why its outcome is unknown. */
  feedback: string | null;
  /** Sends Recover for the take. */
  onRecover: () => void;
  /** Asks to discard the take; the caller puts the question before anything is removed. */
  onDiscard: () => void;
}

/** The note of what Recover would do, the buttons the take is given, and what the backend last answered. */
export function PendingTakeActions({ take, blockedReason, busy, feedback, onRecover, onDiscard }: PendingTakeActionsProps) {
  const noteId = useId();
  const number = takeNumber(take.episodeId);
  const blocked = blockedReason !== null;
  const offered = take.recoverable || take.discardable;
  // A complete take that cannot be finished right now (other cameras connected, or none yet): its note says what
  // it needs, so Discard is drawn small and plain there, not as the way out.
  const discardIsAside = !take.recoverable && (take.phase === "SEALED" || take.phase === "CHECKED");
  /** Run `action` unless one of the two is already on its way. A running button is held, not disabled: disabling
   * the control that has focus would drop focus out of the dialog it may sit in. */
  const unlessBusy = (action: () => void) => () => {
    if (busy === null) action();
  };
  return (
    <div className="pending-take-actions" role="group" aria-label={take.episodeId === "" ? "A take that could not be read" : `Take ${number}: what can be done`}>
      {take.unreadable !== null && (
        <p className="pending-take-unreadable">
          This page could not read this take as the backend sent it ({take.unreadable}), so it offers nothing for it. See the backend log.
        </p>
      )}
      {take.recoverNote !== "" && (
        <p id={noteId} className="pending-take-note">
          {take.recoverNote}
        </p>
      )}
      {offered && (
        <div className="pending-take-buttons">
          {take.discardable && (
            <button
              type="button"
              className={discardIsAside ? "recording-button recording-button--secondary recording-button--small pending-take-discard--aside" : "recording-button recording-button--discard"}
              disabled={blocked}
              aria-disabled={busy !== null}
              aria-busy={busy === "discard"}
              aria-describedby={noteId}
              onClick={unlessBusy(onDiscard)}
            >
              {busy === "discard" ? "Discarding…" : `Discard take ${number}`}
            </button>
          )}
          {take.recoverable && (
            <button type="button" className="recording-button recording-button--recover" disabled={blocked} aria-disabled={busy !== null} aria-busy={busy === "recover"} aria-describedby={noteId} onClick={unlessBusy(onRecover)}>
              {busy === "recover" ? "Recovering…" : `Recover take ${number}`}
            </button>
          )}
        </div>
      )}
      {/* Shown as text: a reason kept in a tooltip needs a mouse to read. */}
      {offered && blocked && busy === null && <p className="pending-take-blocked">{blockedReason}</p>}
      {feedback !== null && (
        <p className="pending-take-feedback" role="alert">
          {feedback}
        </p>
      )}
    </div>
  );
}
