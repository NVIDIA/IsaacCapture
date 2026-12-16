// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The mark drawn beside each outcome's word: on the recording screen, in the status bar and in the day's summary.
 * Every outcome has its own outline (a ticked disc, a warning triangle, a box, a crossed octagon, a struck ring, a
 * paused diamond), so a take that was not kept reads as such without its colour.
 */

import type { ReactNode } from "react";
import type { OutcomeShape } from "./takeOutcomeText";

/** Each mark's drawing in a 16 by 16 box. `outcome-icon-cut` strokes are drawn in the background's colour, over the
 * filled outline. */
const DRAWINGS: Record<OutcomeShape, ReactNode> = {
  kept: (
    <>
      <circle cx="8" cy="8" r="7" fill="currentColor" />
      <path className="outcome-icon-cut" d="M4.6 8.3l2.3 2.3 4.5-5" />
    </>
  ),
  flagged: (
    <>
      <path d="M8 1.2l7.2 13H.8z" fill="currentColor" />
      <path className="outcome-icon-cut" d="M8 6v3.8M8 11.8v.6" />
    </>
  ),
  quarantined: (
    <>
      <rect x="1.2" y="1.2" width="13.6" height="13.6" rx="2.2" fill="currentColor" />
      <path className="outcome-icon-cut" d="M4.4 5.4h7.2M5.4 5.4v4.2a1 1 0 001 1h3.2a1 1 0 001-1V5.4" />
    </>
  ),
  rejected: (
    <>
      <path d="M5 1.2h6L14.8 5v6L11 14.8H5L1.2 11V5z" fill="currentColor" />
      <path className="outcome-icon-cut" d="M5.4 5.4l5.2 5.2M10.6 5.4l-5.2 5.2" />
    </>
  ),
  discarded: (
    <>
      <circle className="outcome-icon-line" cx="8" cy="8" r="6.2" />
      <path className="outcome-icon-line" d="M3.7 12.3l8.6-8.6" />
    </>
  ),
  pending: (
    <>
      <path d="M8 .8L15.2 8 8 15.2.8 8z" fill="currentColor" />
      <path className="outcome-icon-cut" d="M6.6 5.7v4.6M9.4 5.7v4.6" />
    </>
  ),
  recording: <circle cx="8" cy="8" r="5" fill="currentColor" />,
  unknown: (
    <>
      <circle className="outcome-icon-line" cx="8" cy="8" r="6.2" />
      <path className="outcome-icon-line" d="M6.1 6.3a1.9 1.9 0 113 1.5c-.7.5-1.1.9-1.1 1.7M8 11.6v.5" />
    </>
  ),
};

/** One outcome's mark alone. Decorative: the outcome's word is always written beside it. */
export function OutcomeIcon({ shape, className = "" }: { shape: OutcomeShape; className?: string }) {
  return (
    <svg className={`outcome-icon ${className}`.trimEnd()} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      {DRAWINGS[shape]}
    </svg>
  );
}

/** An outcome's mark with its word, coloured for the outcome. */
export function OutcomeMark({ shape, children }: { shape: OutcomeShape; children: ReactNode }) {
  return (
    <span className={`outcome-mark outcome-mark--${shape}`}>
      <OutcomeIcon shape={shape} />
      <span className="outcome-mark-word">{children}</span>
    </span>
  );
}
