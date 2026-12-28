// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Whether the side panel is open, remembered in this browser. Like its width it is a choice about one screen, so it
 * lives with the screen and not with the station's settings on the backend. Pure and independent of React.
 */

/** The side panel is open until an operator closes it. */
export const SIDEBAR_OPEN_DEFAULT = true;

const STORAGE_KEY = "egocap.sidebar";

/** The choice remembered in this browser, or the default. Storage can be blocked or hold junk; neither is an error. */
export function loadSidebarOpen(): boolean {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored === "open") return true;
    if (stored === "closed") return false;
  } catch {
    // storage blocked: use the default
  }
  return SIDEBAR_OPEN_DEFAULT;
}

/** Remember the choice in this browser. */
export function saveSidebarOpen(open: boolean): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, open ? "open" : "closed");
  } catch {
    // storage blocked: the choice just is not remembered
  }
}
