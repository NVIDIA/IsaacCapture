// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Whether each live camera's picture is corrected in this run, and the mark a camera tile shows for it.
 *
 * The fact is the backend's, from what the launcher reported it started the camera bridge with. A correction that
 * is saved and waits for the next start is not in it, so a tile never calls a picture corrected that is not.
 */
import { useEffect, useState } from "react";
import { fetchRunStreams } from "./calibrationApi";
import { SettingsHttpError } from "./settingsApi";

/** What the mark's hover text says of a corrected camera, and of one published as it is received. */
export const CORRECTED_MEANS = "This camera's picture is corrected before it is shown and recorded.";
export const AS_RECEIVED_MEANS = "This camera's picture is shown and recorded as the camera sends it.";

/** How long after a failed read the page asks again: the backend may still be starting. */
export const CORRECTION_RETRY_MS = 5_000;

/** The status of a refused control token, which asking again does not change. */
const TOKEN_REFUSED = 403;

/**
 * By camera name, whether this run corrects the camera's picture; empty until the backend has said, and for a
 * page without the control token. `run` names the backend run the answer is for: the bridge takes its arguments
 * only when it starts, so the answer is read once for a run and again when the run or the token changes. A null
 * `run` asks nothing.
 */
export function useStreamCorrections(controlToken: string | null, run: string | null, fetchStreams: typeof fetchRunStreams = fetchRunStreams): Record<string, boolean> {
  const asked = controlToken === null || run === null ? null : `${run}|${controlToken}`;
  const [answer, setAnswer] = useState<{ asked: string; streams: Record<string, boolean> } | null>(null);
  useEffect(() => {
    if (controlToken === null || asked === null) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    /** Ask once, and again after a pause when the backend did not answer. */
    const ask = (): void => {
      fetchStreams(controlToken, controller.signal).then(
        (streams) => {
          if (!controller.signal.aborted) setAnswer({ asked, streams });
        },
        (error: unknown) => {
          const refused = error instanceof SettingsHttpError && error.status === TOKEN_REFUSED;
          if (!controller.signal.aborted && !refused) timer = setTimeout(ask, CORRECTION_RETRY_MS);
        },
      );
    };
    ask();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [controlToken, asked, fetchStreams]);
  // An answer for another run or token says nothing of this one.
  return answer !== null && answer.asked === asked ? answer.streams : {};
}

/** The mark beside a camera's name: "Corrected", "As received", or nothing when the run does not say. */
export function CorrectionMark({ corrected }: { corrected: boolean | null }) {
  if (corrected === null) return null;
  return (
    <span className={`camera-correction ${corrected ? "camera-correction--corrected" : "camera-correction--received"}`} title={corrected ? CORRECTED_MEANS : AS_RECEIVED_MEANS}>
      {corrected ? "Corrected" : "As received"}
    </span>
  );
}
