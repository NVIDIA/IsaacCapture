// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Upload's part of End of day: what of the day has left the station, what waits, and what never does.
 *
 * Opening End of day changes nothing. Saving the day's report is what tells upload that the day is ending: with
 * "Upload automatically" on, the backend then ends the open batch so that it is uploaded. Before the report is
 * saved the card says what saving will do, and afterwards what it did, both in the backend's sentences. The
 * backend refuses while a take is being recorded, and the card then offers to ask again. Throughout, the card
 * reads the status as the header's line does, every second while something is sent.
 *
 * The card types nothing and sets nothing up: it can pause, carry on and start uploading, and its last button
 * opens the Upload tab.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { Card, useAction } from "./settingsParts";
import { uploadFailure, type UploadBackend } from "./uploadApi";
import { UploadMark, markShape } from "./uploadMarks";
import { ENTRY_ACTIONS, UploadBatchList, UploadStateText, actionLabel, knownActions, sendCommand, type UploadCommand } from "./uploadParts";
import { useUploadStatus } from "./useUploadStatus";

/** What End of day gives the card. */
export interface UploadDayCardProps {
  /** The run's control token. */
  controlToken: string;
  /** The calls the card makes. */
  backend: UploadBackend;
  /** How many times the day's report was saved since the dialog opened. Each save tells upload that the day is
   * ending; before the first, nothing is told. */
  saved: number;
  /** Asked for when the operator presses Open Upload; left out, the button is not offered. */
  onOpenUpload?: () => void;
}

/** What telling upload that the day is ending came to; `before` until the report is first saved. */
/** The backend's notices that the day's card repeats: what keeps takes on the station at the end of a day. */
const DAY_NOTICES: readonly string[] = ["takes_held", "held_back", "holds_unreadable"];

type Ending = { kind: "before" } | { kind: "asking" } | { kind: "told"; sentence: string | null; ended: boolean } | { kind: "refused"; sentence: string };

/** Show how upload stands and offer its commands; once the report is saved, tell upload the day is ending. */
export function UploadDayCard({ controlToken, backend, saved, onOpenUpload }: UploadDayCardProps) {
  const { status, failure, adopt } = useUploadStatus(controlToken, { load: backend.load });
  const [ending, setEnding] = useState<Ending>({ kind: "before" });
  const [{ busy, failure: refused }, run] = useAction();
  const { endOfDay } = backend;
  /** Tell upload the day is ending and keep what it answers. */
  const tell = useCallback(
    (alive: () => boolean = () => true) => {
      setEnding({ kind: "asking" });
      endOfDay(controlToken).then(
        (answer) => {
          if (!alive()) return;
          adopt(answer);
          // The sentence is the backend's, also when the batch was left open for its hold.
          setEnding({ kind: "told", sentence: answer.ended_sentence, ended: answer.ended_open_batch });
        },
        (error: unknown) => {
          // The backend's own sentence: a take is being recorded, or upload is not there to be told.
          if (alive()) setEnding({ kind: "refused", sentence: uploadFailure(error) });
        },
      );
    },
    [endOfDay, controlToken, adopt],
  );
  // Whether the card is still on the page, so an answer that comes after the dialog closed is dropped.
  const alive = useRef(true);
  useEffect(
    () => () => {
      alive.current = false;
    },
    [],
  );
  // Once for each save of the report, and never before the first: opening the dialog changes nothing.
  useEffect(() => {
    if (saved > 0) tell(() => alive.current);
  }, [saved, tell]);

  /** Send one command of the state line and show its answer. */
  const send = (command: UploadCommand) => {
    if (busy) return;
    run(() =>
      sendCommand(backend, controlToken, command).then(adopt, (error: unknown) => {
        // Shown as the backend's sentence or one of the page's own; no other error's message reaches the card.
        throw new Error(uploadFailure(error));
      }),
    );
  };
  const commands = status === null ? [] : knownActions(status).filter((action): action is UploadCommand => !ENTRY_ACTIONS.includes(action) && action !== "test" && action !== "stop_test");
  return (
    <Card title="Upload" lead="Whether the day's takes have left this station. Never where to.">
      {status === null ? (
        <p className={failure === null ? "settings-note" : "settings-note tone-warning"}>{failure === null ? "Loading…" : `Upload's state is unavailable: ${failure}`}</p>
      ) : (
        <>
          <div className={`upload-state upload-state--compact upload-state--${markShape(status.line.shape)}`}>
            <UploadStateText status={status} />
          </div>
          {/* Takes that are held, batches an operator holds back and holds that cannot be read, while others
              wait or are sent: the backend's notices, as the Upload tab shows them. */}
          {status.notices
            .filter((notice) => DAY_NOTICES.includes(notice.id))
            .map((notice) => (
              <p key={notice.id} className="settings-note" role="note">
                <UploadMark shape={notice.id === "held_back" ? "paused" : "attention"} />{" "}
                <strong>{notice.headline}</strong> {notice.detail}
              </p>
            ))}
          {/* What saving the report will do, while it would do something and has not been done. */}
          {ending.kind === "before" && status.end_of_day !== null && <p className="settings-note">{status.end_of_day}</p>}
          {ending.kind === "told" && ending.sentence !== null && (
            <p className="settings-note" role="status">
              <UploadMark shape={ending.ended ? "ok" : "paused"} /> {ending.sentence}
            </p>
          )}
          <UploadBatchList status={status}>{status.never_note !== "" && <p className="settings-note">{status.never_note}</p>}</UploadBatchList>
        </>
      )}
      {ending.kind === "refused" && (
        <p className="settings-note tone-warning" role="alert">
          {ending.sentence}{" "}
          <button type="button" className="settings-quiet" onClick={() => tell(() => alive.current)}>
            Try again
          </button>
        </p>
      )}
      <div className="settings-actions">
        {status !== null &&
          commands.map((command) => (
            // Held, not disabled, while it is sent, so it keeps focus.
            <button key={command} type="button" className="settings-quiet" aria-disabled={busy} aria-busy={busy} onClick={() => send(command)}>
              {actionLabel(command, status.state)}
            </button>
          ))}
        {onOpenUpload !== undefined && (
          <button type="button" className="settings-quiet" onClick={onOpenUpload}>
            Open Upload
          </button>
        )}
        {refused !== null && <span className="settings-note tone-warning">{refused}</span>}
      </div>
    </Card>
  );
}
