// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The button that closes the side panel and opens it again. It is one control in one place, on the boundary between
 * the main column and the panel, so it is where the operator last pressed it. Its words say what it will do; the
 * arrow beside them only repeats that.
 *
 * It tells its caller how it was pressed, because Space is the page's voice shortcut and yields to a focused
 * button: a button that kept focus after a mouse press would take the next Space and undo the press.
 */

import type { Ref } from "react";

export interface SidebarToggleProps {
  /** Whether the side panel is open now. */
  open: boolean;
  /** The id of the side panel's element, which this button shows and hides. */
  controls: string;
  /** The button was pressed: the caller opens or closes the panel. `byPointer` is whether a mouse or a finger
   * pressed it, as opposed to a key or assistive technology, which press a button that already has focus. */
  onToggle: (byPointer: boolean) => void;
  /** The button's element, so the caller can decide where focus is after the change. */
  ref?: Ref<HTMLButtonElement>;
}

/** The side panel's open/close button: "Close side panel" while it is open, "Open side panel" while it is closed. */
export function SidebarToggle({ open, controls, onToggle, ref }: SidebarToggleProps) {
  return (
    <button
      ref={ref}
      type="button"
      className="op-sidebar-toggle"
      aria-expanded={open}
      aria-controls={controls}
      // A click counts its pointer presses; one made by Enter, by Space or by assistive technology counts none.
      onClick={(event) => onToggle(event.detail > 0)}
    >
      {/* Points the way the panel will go. Decoration: the words carry the meaning. */}
      <span className="op-sidebar-toggle-arrow" aria-hidden="true">
        {open ? "»" : "«"}
      </span>
      <span className="op-sidebar-toggle-label">{open ? "Close side panel" : "Open side panel"}</span>
    </button>
  );
}
