// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The one question asked before the station's access key is forgotten. Forgetting stops every upload until
 * someone enters a key again, so the dialog says what is asked of the station and what stays as it is, and its
 * safe answer is the one that has focus. It promises nothing about where the key is kept or that it will be gone:
 * the station is asked, and the Upload tab then shows the station's own answer. It is part of the page, opened
 * over the Settings dialog: it holds focus, gives it back when it closes, and Escape or a click beside it keeps
 * the key.
 */
import { useEffect, useId, useRef } from "react";
import { useEscapeToClose, useModalFocus } from "./settingsParts";
import type { UploadNotice } from "./uploadApi";

/** What the Upload tab gives the question. */
export interface ForgetKeyDialogProps {
  /** Whether Upload automatically is on, which forgetting leaves as it is. */
  autoOn: boolean;
  /** The backend's notice that an earlier key may still be in a keychain that could not be reached, while it
   * stands; null otherwise. The question then says so in the backend's words, and promises nothing about that key. */
  keyLeft: UploadNotice | null;
  /** The operator chose to forget the key: send the command. */
  onForget: () => void;
  /** The operator chose to keep the key: close and change nothing. */
  onKeep: () => void;
}

/** Ask once whether the station should be asked to forget its access key. */
export function ForgetKeyDialog({ autoOn, keyLeft, onForget, onKeep }: ForgetKeyDialogProps) {
  const dialogRef = useModalFocus(true);
  const keepButton = useRef<HTMLButtonElement>(null);
  const titleId = useId();
  const bodyId = useId();
  useEscapeToClose(true, onKeep);
  // After the dialog has taken focus, so Enter pressed out of habit keeps the key.
  useEffect(() => keepButton.current?.focus(), []);
  return (
    <>
      <div className="settings-backdrop discard-take-backdrop" onClick={onKeep} aria-hidden="true" />
      <div ref={dialogRef} tabIndex={-1} className="discard-take-dialog upload-forget-dialog" role="alertdialog" aria-modal="true" aria-labelledby={titleId} aria-describedby={bodyId}>
        <h2 id={titleId}>Forget this station's access key?</h2>
        <div id={bodyId}>
          <p>
            The station is asked to remove the key from where it keeps it, and this page then shows the station's answer. If the station cannot remove it, it says so and nothing is changed. Once the key is forgotten,
            nothing more is uploaded from this station until someone enters a key again.
          </p>
          {keyLeft !== null && (
            <p>
              {keyLeft.headline} {keyLeft.detail}
            </p>
          )}
          <h3>What stays as it is</h3>
          <ul>
            <li>Where recordings go: the storage settings are kept.</li>
            <li>Every recording on this station, and everything already uploaded.</li>
            <li>The list of what was uploaded and what still waits.</li>
            <li>{autoOn ? "Upload automatically stays on, and carries on once a key is entered." : "Upload automatically stays off."}</li>
          </ul>
          <p className="discard-take-note">
            <strong>Forgetting does not cancel the key at the storage.</strong> If someone may have seen or copied it, ask whoever gave it to you to cancel it.
          </p>
        </div>
        <div className="discard-take-buttons">
          <button ref={keepButton} type="button" className="settings-quiet" onClick={onKeep}>
            Keep the key
          </button>
          <button type="button" className="settings-danger" onClick={onForget}>
            Forget key
          </button>
        </div>
      </div>
    </>
  );
}
