// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * What the Upload tab and End of day both draw from an upload status: the state line's sentences, the buttons
 * for its commands, and the list of batches. Every sentence is the backend's, shown as sent; this file adds the
 * buttons' labels, the marks and the layout. It also holds the tab's station rule (`typedHere`) and the boundary
 * that stands in for the tab when drawing it fails.
 */
import { Component, type ReactNode } from "react";
import { UPLOAD_ACTIONS, type UploadAction, type UploadBackend, type UploadBatch, type UploadStatus } from "./uploadApi";
import { UploadMark, batchMark, markShape } from "./uploadMarks";

/** The actions that open the entry form, which is offered at the station computer only. */
export const ENTRY_ACTIONS: readonly UploadAction[] = ["set_up", "enter_settings", "change_settings", "enter_key", "replace_key"];

/** The names a browser gives the computer it runs on. A page opened under any other name was reached over a
 * network, whatever stands in between. */
const OWN_ADDRESSES: readonly string[] = ["localhost", "127.0.0.1", "[::1]"];

/** Whether a key or a storage setting may be typed in this browser: the backend takes it for the station computer
 * and the page was opened at the computer's own address. The second half is the page's own check, because behind a
 * forwarder that adds no header the backend cannot tell a far device, and a key typed there would already have
 * crossed the network by the time it was refused. */
export function typedHere(status: UploadStatus, pageHost: string): boolean {
  return status.at_station && OWN_ADDRESSES.includes(pageHost);
}

/** What stands in place of the Upload tab when drawing it failed. Fixed words: the error is not shown. */
export const UPLOAD_TAB_FAILED = "The Upload tab could not be shown and was closed. Nothing typed in it was kept. Uploading on the station is not affected. Close Settings and open it again.";

/** Catches an error thrown while the Upload tab is drawn, so that it takes neither the Settings dialog nor the
 * page down with it. The tab leaves the page, and with it every box of an open entry form, which empties them;
 * what is shown instead is one fixed sentence, never the error's own message. */
export class UploadBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  /** Any error thrown below is answered the same way. */
  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  /** The tab, or the sentence that stands in for it. */
  render(): ReactNode {
    if (!this.state.failed) return this.props.children;
    return (
      <p className="settings-note tone-warning" role="alert">
        {UPLOAD_TAB_FAILED}
      </p>
    );
  }
}

/** The actions that are one command, sent as they are from any device. */
export type UploadCommand = Exclude<UploadAction, "set_up" | "enter_settings" | "change_settings" | "enter_key" | "replace_key">;

/** The actions of a status that this page has a button for, in the order sent. */
export function knownActions(status: UploadStatus): UploadAction[] {
  return status.actions.filter((action): action is UploadAction => (UPLOAD_ACTIONS as readonly string[]).includes(action));
}

/** A button's label. Two actions are worded by the state they are offered in: the test is asked for "again"
 * after one failed, a key is entered "again" after one ran out or was lost, and uploading after a stop is a
 * retry. */
export function actionLabel(action: UploadAction, state: string): string {
  switch (action) {
    case "set_up":
      return "Set up upload";
    case "enter_settings":
      return "Enter them again";
    case "change_settings":
      return "Change settings";
    case "enter_key":
      return state === "key_run_out" || state === "key_lost" ? "Enter the key again" : "Enter access key";
    case "replace_key":
      return "Replace key";
    case "test":
      return state === "needs_test" ? "Test connection" : "Test again";
    case "stop_test":
      return "Stop the test";
    case "upload_now":
      return state === "stopped" ? "Retry now" : "Upload now";
    case "pause":
      return "Pause uploading";
    case "resume":
      return "Carry on";
  }
}

/** Send one command of the state line. */
export function sendCommand(backend: UploadBackend, controlToken: string, command: UploadCommand): Promise<UploadStatus> {
  const calls: Record<UploadCommand, (controlToken: string) => Promise<UploadStatus>> = {
    test: backend.startTest,
    stop_test: backend.stopTest,
    upload_now: backend.uploadNow,
    pause: backend.pause,
    resume: backend.resume,
  };
  return calls[command](controlToken);
}

/** The state line's mark and sentences: the headline, the line under it, and what to check when it is a failure. */
export function UploadStateText({ status, headingRef }: { status: UploadStatus; headingRef?: React.Ref<HTMLDivElement> }) {
  return (
    <>
      <UploadMark shape={markShape(status.line.shape)} className="upload-state-mark" />
      {/* Focusable from script only: focus lands here when the button that was pressed is gone with the old state. */}
      <div ref={headingRef} tabIndex={-1} className="upload-state-text">
        <h4 className="upload-state-headline">{status.headline}</h4>
        {status.detail !== "" && <p className="upload-state-detail">{status.detail}</p>}
        {/* With the state and above its buttons, so it is read before Upload now is pressed. */}
        {status.unmarked_note !== null && <p className="upload-state-detail">{status.unmarked_note}</p>}
        {/* Said here because a batch reads "Uploaded" all the same: the raw takes left, their copies never existed. */}
        {status.unaligned_note !== null && <p className="upload-state-detail">{status.unaligned_note}</p>}
        {status.steps.length > 0 && (
          <ol className="upload-steps" aria-label="What to check">
            {status.steps.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ol>
        )}
      </div>
    </>
  );
}

/** The takes of a batch that are never uploaded, counted by why, in the order they are listed. These are the
 * reasons the page words. Any other reason is the backend's to word, in the batch's own sentence: takes recorded
 * with mock capture, takes held because a file of theirs cannot be sent as it is, and whatever a newer backend
 * counts. The page never shows a reason's name as the backend spells it. */
const NEVER_WORDS: ReadonlyArray<[string, string]> = [
  ["pending", "pending"],
  ["rejected", "rejected"],
  ["discarded", "discarded"],
  ["calibration", "calibration"],
  ["missing", "with no data found"],
];

/** "2 discarded, 1 pending" for a batch's takes that are never uploaded; empty when it has none of these kinds. */
function neverUploaded(batch: UploadBatch): string {
  return NEVER_WORDS.filter(([kind]) => (batch.never[kind] ?? 0) > 0)
    .map(([kind, word]) => `${batch.never[kind]} ${word}`)
    .join(", ");
}

/** What the list of batches needs to offer holding a batch back and releasing it. */
export interface BatchHolding {
  /** Called with the batch whose button was pressed: one that is held is to be released, any other held back. */
  onPress: (batch: UploadBatch) => void;
  /** Whether a command is on its way, which holds every button. */
  busy: boolean;
  /** The id of the batch whose hold or release is on its way; null for none. */
  pending: string | null;
}

/** The label of a batch's one button: what pressing it does. */
export function holdLabel(batch: UploadBatch): string {
  return batch.held ? "Release" : "Hold back";
}

/** One batch: its mark and name, the backend's sentence, its state's word, and how far it is while part of it is
 * sent. With `holding`, one button under it holds the batch back or releases it; a batch that is held always
 * has it, so that no hold is left without its way out. */
function BatchRow({ batch, holding }: { batch: UploadBatch; holding?: BatchHolding }) {
  const never = neverUploaded(batch);
  // A bar only while the batch is part-way: before and after, the word says it all.
  const partWay = batch.takes > 0 && batch.state !== "uploaded" && (batch.bytes_uploaded > 0 || batch.takes_uploaded > 0 || batch.state === "uploading");
  return (
    <li className={`upload-batch upload-batch--${batchMark(batch.state)}`}>
      <UploadMark shape={batchMark(batch.state)} />
      <div className="upload-batch-main">
        <span className="settings-list-name">{batch.name}</span>
        <span className="settings-note">{batch.sentence}</span>
        {partWay && (
          <span className="upload-progress">
            <progress max={Math.max(batch.bytes, 1)} value={Math.min(batch.bytes_uploaded, batch.bytes)} aria-label={`${batch.name}: how much is uploaded`} />
            <span className="settings-note">{batch.progress}</span>
          </span>
        )}
        {batch.copies > 0 && batch.state !== "uploaded" && <span className="settings-note">{`Time-aligned copies: ${batch.copies_uploaded} of ${batch.copies} uploaded.`}</span>}
        {never !== "" && <span className="settings-note">{`Never uploaded: ${never}.`}</span>}
        {holding !== undefined && (batch.held || batch.can_hold) && (
          <div className="upload-setup-buttons">
            {/* Held, not disabled, while a command is on its way, so it keeps focus. */}
            <button type="button" className="settings-quiet" aria-label={`${holdLabel(batch)}: ${batch.name}`} aria-disabled={holding.busy} aria-busy={holding.pending === batch.id} onClick={() => holding.onPress(batch)}>
              {holdLabel(batch)}
            </button>
          </div>
        )}
      </div>
      <span className="upload-batch-word">{batch.word}</span>
    </li>
  );
}

/** The batches of a status, oldest first, with what the list leaves out said under it. `holding` adds each
 * batch's button to hold it back or release it; without it the list only shows. */
export function UploadBatchList({ status, holding, children }: { status: UploadStatus; holding?: BatchHolding; children?: ReactNode }) {
  return (
    <>
      {status.batches.length === 0 ? (
        <p className="settings-note">No batch of this station is listed.</p>
      ) : (
        <ul className="upload-batches" aria-label="Batches">
          {status.batches.map((batch) => (
            <BatchRow key={batch.id} batch={batch} holding={holding} />
          ))}
        </ul>
      )}
      {status.older_uploaded > 0 && (
        <p className="settings-note">{status.older_uploaded === 1 ? "1 earlier batch, uploaded whole, is not listed." : `${status.older_uploaded} earlier batches, uploaded whole, are not listed.`}</p>
      )}
      {children}
    </>
  );
}
