// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The marks drawn beside upload's sentences: in the header's line, the state line, each batch and each check of
 * the connection test. Every state has an outline of its own (an empty ring, a ring with a centre, an open arc, a
 * diamond with pause bars, a turning arrow, an octagon with a stroke, a ticked disc, a triangle, a crossed
 * octagon), and its words always stand beside it, so no state is told by colour alone.
 */
import type { ReactNode } from "react";

/** The marks there are. The first seven are the header line's shapes, as the backend names them. */
export type UploadMarkShape = "off" | "waiting" | "active" | "paused" | "retry" | "attention" | "ok" | "warning" | "failed";

/** Each mark's drawing in a 16 by 16 box. `outcome-icon-cut` strokes are drawn in the background's colour over
 * a filled outline; `outcome-icon-line` strokes are drawn in the mark's own colour. */
const DRAWINGS: Record<UploadMarkShape, ReactNode> = {
  off: <circle className="outcome-icon-line" cx="8" cy="8" r="6.2" />,
  waiting: (
    <>
      <circle className="outcome-icon-line" cx="8" cy="8" r="6.2" />
      <circle cx="8" cy="8" r="2.4" fill="currentColor" />
    </>
  ),
  active: (
    <>
      <path className="outcome-icon-line" d="M8 1.8a6.2 6.2 0 1 1-6.2 6.2" />
      <path d="M8 4.6l4 3.4-4 3.4z" fill="currentColor" />
    </>
  ),
  paused: (
    <>
      <path d="M8 .8L15.2 8 8 15.2.8 8z" fill="currentColor" />
      <path className="outcome-icon-cut" d="M6.6 5.7v4.6M9.4 5.7v4.6" />
    </>
  ),
  retry: (
    <>
      <path className="outcome-icon-line" d="M13.6 9.4A5.8 5.8 0 1 1 12 3.9" />
      <path d="M10.2 1.4l4.2 1.9-3.6 2.9z" fill="currentColor" />
    </>
  ),
  attention: (
    <>
      <path d="M5 1.2h6L14.8 5v6L11 14.8H5L1.2 11V5z" fill="currentColor" />
      <path className="outcome-icon-cut" d="M8 4.6v4.2M8 11v.6" />
    </>
  ),
  ok: (
    <>
      <circle cx="8" cy="8" r="7" fill="currentColor" />
      <path className="outcome-icon-cut" d="M4.6 8.3l2.3 2.3 4.5-5" />
    </>
  ),
  warning: (
    <>
      <path d="M8 1.2l7.2 13H.8z" fill="currentColor" />
      <path className="outcome-icon-cut" d="M8 6v3.8M8 11.8v.6" />
    </>
  ),
  failed: (
    <>
      <path d="M5 1.2h6L14.8 5v6L11 14.8H5L1.2 11V5z" fill="currentColor" />
      <path className="outcome-icon-cut" d="M5.4 5.4l5.2 5.2M10.6 5.4l-5.2 5.2" />
    </>
  ),
};

/** The mark a word stands for in `marks`, or the empty ring for a word that is not one of its own names: the
 * word comes from the backend, and a name every object has, such as `toString`, is not a mark. */
function markOf(marks: Record<string, UploadMarkShape>, word: string): UploadMarkShape {
  return Object.hasOwn(marks, word) ? marks[word] : "off";
}

/** The mark for a shape word the backend sent; one this page does not know is drawn as the empty ring. */
export function markShape(shape: string): UploadMarkShape {
  return Object.hasOwn(DRAWINGS, shape) ? (shape as UploadMarkShape) : "off";
}

/** The mark for a batch's state. */
export function batchMark(state: string): UploadMarkShape {
  return markOf({ uploading: "active", paused: "paused", held_back: "paused", trying_again: "retry", stopped: "attention", waiting_for_key: "waiting", will_wait: "waiting", uploaded: "ok" }, state);
}

/** The mark for a check's state. */
export function checkMark(state: string): UploadMarkShape {
  return markOf({ running: "active", passed: "ok", warning: "warning", failed: "failed" }, state);
}

/** One mark alone. Decorative: the words it stands for are always written beside it. */
export function UploadMark({ shape, className = "" }: { shape: UploadMarkShape; className?: string }) {
  return (
    <svg className={`outcome-icon upload-mark upload-mark--${shape} ${className}`.trimEnd()} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      {DRAWINGS[shape]}
    </svg>
  );
}
