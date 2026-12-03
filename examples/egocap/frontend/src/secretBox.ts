// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * A box for a secret the operator types, built so that no browser takes it for a login. A password box inside a
 * form is what a browser's password manager acts on: it offers to save the value, and with a signed-in profile
 * the value then leaves the station. A secret's box here is therefore a text box drawn as dots, outside any form
 * element, with no name.
 */

import type { ClipboardEvent, CSSProperties, DragEvent } from "react";

/** The dots of a masked text box, set on the box itself so they do not depend on the style sheet. */
const DOTS = { WebkitTextSecurity: "disc", textSecurity: "disc" } as CSSProperties;

/** What keeps a browser's and its extensions' typing help away from a box: nothing is completed, corrected,
 * remembered or filled in by the browser or by a password manager's extension. For a secret's box, and for any
 * other box of a form that holds one. */
export const NO_HELP = { autoCapitalize: "off", autoCorrect: "off", spellCheck: false, "data-1p-ignore": true, "data-lpignore": "true", "data-bwignore": true, "data-form-type": "other" } as const;

/** Whether this browser can draw a text box's characters as dots. */
export function canMaskText(css: { supports: (property: string, value: string) => boolean } | undefined = globalThis.CSS): boolean {
  return typeof css?.supports === "function" && (css.supports("-webkit-text-security", "disc") || css.supports("text-security", "disc"));
}

/** Do nothing where a browser would copy, cut or drag a secret's text out of its box. This takes the page's own
 * offer away and is no guarantee: whoever can open the browser's developer tools can read the box. */
function keep(event: ClipboardEvent | DragEvent): void {
  event.preventDefault();
}

/**
 * The attributes of a box that holds a secret. Masked, it is a text box drawn as dots. Where the dots cannot be
 * drawn it is a password box marked as a one-time code, the one kind of password box a browser does not offer to
 * save. Either way its text is not offered for copying, cutting or dragging out; pasting in works. The dots rest
 * on a property that is not standard everywhere, which is why the caller asks `canMaskText` first.
 */
export function secretBoxProps(masked: boolean) {
  const box = masked ? ({ type: "text", autoComplete: "off", style: DOTS } as const) : ({ type: "password", autoComplete: "one-time-code" } as const);
  return { ...box, ...NO_HELP, onCopy: keep, onCut: keep, onDragStart: keep };
}
