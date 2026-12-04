// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * How a failed change of the camera roles is worded.
 *
 * The backend refuses most of them with nothing changed, and the page says "Not saved:" with its reason. An answer
 * marked `half_done` is another matter: the backend had begun to move the calibration files and could not finish,
 * and its next start may still carry the change out. "Not saved" could then be untrue, so the backend's sentence is
 * shown as it is. The status alone does not tell: a registry or a settings file that could not be written is a 503
 * too, and changed nothing.
 */
import { fullStop, sentence } from "./sentence";
import { SettingsHttpError } from "./settingsApi";
import { errorMessage } from "./settingsParts";

/** Whether the backend answered that it could not finish what it had begun (`half_done`), and not that it refused
 * or failed with nothing changed. */
export function leftUnfinished(error: unknown): boolean {
  return error instanceof SettingsHttpError && error.halfDone;
}

/** The line for a failed change: the backend's sentence by itself when the change may still be carried out, else
 * `prefix` ("Not saved", "Not confirmed") and the reason as it was given. */
export function changeFailureLine(prefix: string, error: unknown): string {
  return leftUnfinished(error) ? fullStop(sentence(errorMessage(error))) : `${prefix}: ${errorMessage(error)}`;
}
