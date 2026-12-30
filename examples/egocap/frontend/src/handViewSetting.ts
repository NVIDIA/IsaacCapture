// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Whether the hand view is shown, remembered in this browser. It is a choice about one screen, so it lives with
 * the screen and not with the station's settings on the backend. Pure and independent of React.
 */

/** The hand view is shown until an operator switches it off. */
export const HAND_VIEW_SHOWN_DEFAULT = true;

const STORAGE_KEY = "egocap.handView";

/** The choice remembered in this browser, or the default. Storage can be blocked or hold junk; neither is an error. */
export function loadHandViewShown(): boolean {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored === "on") return true;
    if (stored === "off") return false;
  } catch {
    // storage blocked: use the default
  }
  return HAND_VIEW_SHOWN_DEFAULT;
}

/** Remember the choice in this browser. */
export function saveHandViewShown(shown: boolean): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, shown ? "on" : "off");
  } catch {
    // storage blocked: the choice just is not remembered
  }
}
