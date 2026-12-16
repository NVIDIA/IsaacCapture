// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The one question asked before a pending take is discarded. Discarding removes recorded media for good, so the
 * dialog names the take and says what goes, and its safe answer is the one that has focus. It is part of the page:
 * it holds focus, gives it back when it closes, and whoever opens it suspends the recording shortcuts and voice
 * commands meanwhile. It can be opened over another dialog.
 */

import { useEffect, useId, useRef } from "react";
import { formatElapsed } from "./formatElapsed";
import type { PendingTake } from "./recordingTypes";
import { useEscapeToClose, useModalFocus } from "./settingsParts";
import { takeNumber } from "./takeOutcomeText";

export interface DiscardTakeDialogProps {
  /** The take the question is about. */
  take: PendingTake;
  /** The operator chose to discard: send the command. */
  onDiscard: () => void;
  /** The operator chose to keep the take: close and change nothing. */
  onKeep: () => void;
}

/** Ask once whether a pending take's recorded data should be removed. */
export function DiscardTakeDialog({ take, onDiscard, onKeep }: DiscardTakeDialogProps) {
  const dialogRef = useModalFocus(true);
  const keepButton = useRef<HTMLButtonElement>(null);
  const titleId = useId();
  const bodyId = useId();
  // Escape is the safe answer, as is a click outside the dialog.
  useEscapeToClose(true, onKeep);
  // After the dialog has taken focus, so Enter pressed out of habit keeps the take.
  useEffect(() => keepButton.current?.focus(), []);
  const number = takeNumber(take.episodeId);
  return (
    <>
      <div className="settings-backdrop discard-take-backdrop" onClick={onKeep} aria-hidden="true" />
      <div ref={dialogRef} tabIndex={-1} className="discard-take-dialog" role="alertdialog" aria-modal="true" aria-labelledby={titleId} aria-describedby={bodyId}>
        <h2 id={titleId}>Discard take {number}?</h2>
        <div id={bodyId}>
          <p>This removes the take's recorded video and tracking data from this station. It cannot be undone.</p>
          <dl className="kv-list discard-take-facts">
            <div>
              <dt>Session</dt>
              <dd>{take.sessionId}</dd>
            </div>
            <div>
              <dt>Task</dt>
              <dd>{take.task === "" ? "—" : take.task}</dd>
            </div>
            <div>
              <dt>Operator</dt>
              <dd>{take.operator === "" ? "—" : take.operator}</dd>
            </div>
            <div>
              <dt>Recorded length</dt>
              {/* A take cut off while it was being written has no known length. */}
              <dd>{take.durationMs > 0 ? formatElapsed(take.durationMs) : "not known"}</dd>
            </div>
          </dl>
          <p className="discard-take-note">{take.recoverNote}</p>
        </div>
        <div className="discard-take-buttons">
          <button ref={keepButton} type="button" className="settings-quiet" onClick={onKeep}>
            Keep the take
          </button>
          <button type="button" className="settings-danger" onClick={onDiscard}>
            Discard take {number}
          </button>
        </div>
      </div>
    </>
  );
}
