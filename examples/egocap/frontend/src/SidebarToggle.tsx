// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The button that closes the side panel and opens it again. It is one control in one place, on the boundary between
 * the main column and the panel, so it is where the operator last pressed it and it keeps focus through the change.
 * Its words say what it will do; the arrow beside them only repeats that.
 */

import type { Ref } from "react";

export interface SidebarToggleProps {
  /** Whether the side panel is open now. */
  open: boolean;
  /** The id of the side panel's element, which this button shows and hides. */
  controls: string;
  /** The button was pressed: the caller opens or closes the panel. */
  onToggle: () => void;
  /** The button's element, so the caller can put focus on it after the change. */
  ref?: Ref<HTMLButtonElement>;
}

/** The side panel's open/close button: "Close side panel" while it is open, "Open side panel" while it is closed. */
export function SidebarToggle({ open, controls, onToggle, ref }: SidebarToggleProps) {
  return (
    <button ref={ref} type="button" className="op-sidebar-toggle" aria-expanded={open} aria-controls={controls} onClick={onToggle}>
      {/* Points the way the panel will go. Decoration: the words carry the meaning. */}
      <span className="op-sidebar-toggle-arrow" aria-hidden="true">
        {open ? "»" : "«"}
      </span>
      <span className="op-sidebar-toggle-label">{open ? "Close side panel" : "Open side panel"}</span>
    </button>
  );
}
