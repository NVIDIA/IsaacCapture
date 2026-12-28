// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Tells the backend what this page's preview is receiving of each LiveKit camera
 * (`POST /api/setup/livekit-preview`).
 *
 * The backend joins a LiveKit room only while a take records or a live check of the head calibration runs, so
 * the rest of the time this page is what is in the room.
 * The station checklist passes such a camera only while a page reports its frames arriving. The report is an
 * observation, never a verdict: the backend judges, and never holds a take on it.
 */
import { useCallback, useEffect, useRef } from "react";

/** What the preview shows of one stream: frames arriving, a subscribed track that sends none, a track its sender
 * has not published, or a room this page is not in. */
export type LiveKitSight = "receiving" | "silent" | "no_track" | "not_connected";

/** How often the page reports while it is in view; the backend forgets a report three intervals old. */
export const SIGHT_REPORT_MS = 2_000;

/** This page load's name in its reports, so that a second operator page is counted beside it, not over it. */
const PAGE_ID = `page-${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36)}`;

/** Send one report. Resolves whether or not the backend took it: the next one follows shortly either way. */
export async function reportLiveKitPreview(controlToken: string, streams: Record<string, LiveKitSight>, signal?: AbortSignal): Promise<void> {
  try {
    await fetch("/api/setup/livekit-preview", {
      method: "POST",
      signal,
      headers: { "content-type": "application/json", "X-Control-Token": controlToken },
      body: JSON.stringify({ page: PAGE_ID, streams }),
    });
  } catch {
    // An unreachable backend shows elsewhere on the page; a lost report only leaves the camera unchecked.
  }
}

/**
 * Reports what the tiles see, every couple of seconds while the page is in view and holds the control token.
 * Returns the callback a tile calls with its stream's name and what it sees now, or null when it has nothing to
 * say (still connecting, or gone).
 */
export function useLiveKitSightReports(controlToken: string | null, report: typeof reportLiveKitPreview = reportLiveKitPreview): (name: string, sight: LiveKitSight | null) => void {
  const sights = useRef(new Map<string, LiveKitSight>());
  const note = useCallback((name: string, sight: LiveKitSight | null) => {
    if (sight === null) sights.current.delete(name);
    else sights.current.set(name, sight);
  }, []);
  useEffect(() => {
    if (controlToken === null) return;
    const controller = new AbortController();
    let sending = false;
    // A hidden tab presents no frames, so its tiles look silent. Nothing is reported while it is hidden, nor on
    // the first tick after it returns, by when a camera that is sending has shown a frame again.
    let settled = !document.hidden;
    const timer = setInterval(() => {
      if (document.hidden) {
        settled = false;
        return;
      }
      if (!settled) {
        settled = true;
        return;
      }
      // One report at a time: a slow backend must not collect a queue of stale ones.
      if (sending || sights.current.size === 0) return;
      sending = true;
      void report(controlToken, Object.fromEntries(sights.current), controller.signal).finally(() => {
        sending = false;
      });
    }, SIGHT_REPORT_MS);
    return () => {
      clearInterval(timer);
      controller.abort();
    };
  }, [controlToken, report]);
  return note;
}
