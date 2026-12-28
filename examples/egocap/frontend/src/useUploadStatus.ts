// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The upload status as a reader needs it: read when the control token is known, again whenever `refreshKey`
 * changes, and on a timer in between. The timer never interrupts a read: the next one is due an interval after
 * the last one answered. While a connection test or an upload runs the status is read once a second, so a bar
 * moves and a finished test shows; otherwise as often as the reader asked for.
 *
 * A command's answer is the newest status there is. `adopt` shows it at once, and a read that was already on
 * its way when the command was sent is dropped, since it describes the station before the command.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { fetchUpload, uploadFailure, type UploadStatus } from "./uploadApi";

/** How often the status is read while a connection test or an upload runs, and while the Upload tab is shown. */
export const UPLOAD_BUSY_REFRESH_MS = 1_000;

/** How often the status is read for the header's line while nothing runs. */
export const UPLOAD_IDLE_REFRESH_MS = 5_000;

/** The states in which the station is doing something a reader watches: testing, sending, about to send, or
 * waiting for the storage to answer an earlier request. */
const BUSY_STATES: readonly string[] = ["testing", "queued", "uploading", "paused_recording", "trying_again", "settling"];

/** Whether a connection test or an upload runs, so the status is worth reading every second. */
export function uploadIsBusy(status: UploadStatus | null): boolean {
  return status !== null && BUSY_STATES.includes(status.state);
}

/** How the status is read. */
export interface UploadStatusOptions {
  /** How long after one read answers the next is sent while nothing runs. */
  intervalMs?: number;
  /** Anything whose change means the status may have changed: it is read at once instead of on its timer. */
  refreshKey?: unknown;
  /** Reads the status; the page's own reader unless a test or a dialog supplies one. */
  load?: (controlToken: string, signal?: AbortSignal) => Promise<UploadStatus>;
}

/** What a reader gets. */
export interface UploadReading {
  /** The status as last read or as a command last answered; null until the first answer, and without a token. */
  status: UploadStatus | null;
  /** Why the latest read failed; null when it answered. The last status stays shown beside it. */
  failure: string | null;
  /** Show a command's answer at once and drop any read sent before it. */
  adopt: (status: UploadStatus) => void;
}

/** Keep the upload status current for as long as the caller is mounted and has the control token. */
export function useUploadStatus(controlToken: string | null, { intervalMs = UPLOAD_IDLE_REFRESH_MS, refreshKey, load = fetchUpload }: UploadStatusOptions = {}): UploadReading {
  // Kept with the token it was read with: an answer read for another credential is not shown.
  const [reading, setReading] = useState<{ status: UploadStatus | null; failure: string | null; controlToken: string | null }>({ status: null, failure: null, controlToken });
  // Counts adopted answers, so a read can tell that a command was answered while it was on its way.
  const adopted = useRef(0);
  const adopt = useCallback(
    (status: UploadStatus) => {
      adopted.current += 1;
      setReading({ status, failure: null, controlToken });
    },
    [controlToken],
  );
  useEffect(() => {
    if (controlToken === null) return undefined;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    /** Read once and, when it answers, set the timer for the next read. */
    const read = () => {
      const sentAfter = adopted.current;
      /** Wait for the next read: a second while something runs, else the caller's interval. */
      const again = (status: UploadStatus | null) => {
        timer = setTimeout(read, uploadIsBusy(status) ? Math.min(intervalMs, UPLOAD_BUSY_REFRESH_MS) : intervalMs);
      };
      load(controlToken, controller.signal).then(
        (status) => {
          if (controller.signal.aborted) return;
          // A command answered meanwhile: its answer is newer than this read, which is asked for again at once.
          if (adopted.current !== sentAfter) return void read();
          setReading({ status, failure: null, controlToken });
          again(status);
        },
        (error: unknown) => {
          if (controller.signal.aborted) return;
          setReading((current) => ({ ...current, failure: uploadFailure(error) }));
          again(null);
        },
      );
    };
    read();
    // Only a changed token, key, interval or loader, or leaving the page, abandons a read; the timer never does.
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [controlToken, intervalMs, refreshKey, load]);
  // What was read under another token, or before the token was cleared, is no longer this reader's to show.
  if (reading.controlToken !== controlToken) return { status: null, failure: null, adopt };
  return { status: reading.status, failure: reading.failure, adopt };
}
