// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Building blocks shared by the dialogs: cards, load and save state, and modal focus. */
import { useEffect, useRef, useState, type ReactNode } from "react";

/** Turn unknown request failures into a concise operator-facing explanation. */
export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** One titled block of a tab. */
export function Card({ title, lead, children }: { title: string; lead?: string; children: ReactNode }) {
  return (
    <section className="settings-card" aria-label={title}>
      <h3>{title}</h3>
      {lead !== undefined && <p className="settings-lead">{lead}</p>}
      {children}
    </section>
  );
}

/** A request's progress, so a reader shows neither stale controls nor a blank. */
export type Loaded<T> = { kind: "loading" } | { kind: "error"; message: string } | { kind: "loaded"; value: T };

/** Explain an incomplete request without presenting stale controls. */
export function LoadState<T>({ state, what }: { state: Loaded<T>; what: string }) {
  if (state.kind === "loading") return <p className="settings-note">Loading…</p>;
  if (state.kind === "error") return <p className="settings-note tone-warning">{what} unavailable: {state.message}</p>;
  return null;
}

/** Explain why station changes require the recording control token. */
export function TokenHint({ controlToken }: { controlToken: string | null }) {
  if (controlToken !== null) return null;
  return <p className="settings-note settings-note--hint">Enter the control token in the recording panel to change these.</p>;
}

/** The pending/failed state of one save-type action, shown next to its button. `failure` is the reason as text;
 * `error` is what was thrown, for a caller that words one kind of failure otherwise, and null when nothing failed. */
export function useAction(): [{ busy: boolean; failure: string | null; error: unknown }, (work: () => Promise<void>) => void] {
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<{ error: unknown } | null>(null);
  /** Keep request failures visible and prevent duplicate submissions. */
  const run = (work: () => Promise<void>) => {
    setBusy(true);
    setFailed(null);
    work().then(
      () => setBusy(false),
      (error: unknown) => {
        setBusy(false);
        setFailed({ error });
      },
    );
  };
  return [{ busy, failure: failed === null ? null : errorMessage(failed.error), error: failed === null ? null : failed.error }, run];
}

/** Whether a collapsed `<details>` hides the control. The browser renders nothing inside one except its own
 * summary, so focus sent to anything else there goes nowhere and Tab would stop moving. */
function hiddenByClosedDetails(element: HTMLElement): boolean {
  for (let details = element.closest("details"); details !== null; details = details.parentElement?.closest("details") ?? null) {
    const ownSummary = Array.from(details.children).find((child) => child.tagName === "SUMMARY") === element;
    if (!details.open && !ownSummary) return true;
  }
  return false;
}

/** The dialogs that own focus now, the one opened last at the end. Only that one contains focus and cycles Tab,
 * so a question asked over a dialog is not fought for focus by the dialog under it. */
const openDialogs: HTMLElement[] = [];

/**
 * Whether another dialog was opened over this one and is still open: a question asked over a tool, drawn outside
 * the tool's own box. The dialog under it then leaves keyboard focus and its keys to the one on top, as
 * `useModalFocus` itself does. False for an element that is no open dialog of `useModalFocus`.
 */
export function coveredByDialog(dialog: Element | null): boolean {
  const at = dialog === null ? -1 : openDialogs.indexOf(dialog as HTMLElement);
  return at !== -1 && at !== openDialogs.length - 1;
}

/** Own keyboard focus for the dialog lifetime and return it to the invoking control. */
export function useModalFocus(open: boolean) {
  const dialogRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open || !dialogRef.current) return;
    const dialog = dialogRef.current;
    const previous = document.activeElement;
    openDialogs.push(dialog);
    /** Whether no dialog was opened over this one. */
    const onTop = () => openDialogs[openDialogs.length - 1] === dialog;
    /** Recompute controls because loading, tab changes, saves and disclosures can change their availability. */
    const controls = () => Array.from(dialog.querySelectorAll<HTMLElement>(
      'button, input, select, textarea, summary, a[href], [tabindex]',
    )).filter((element) => element.tabIndex >= 0 && !element.matches(":disabled") && !element.closest("[hidden], [inert]") && !hiddenByClosedDetails(element));
    /** Programmatic focus and pointer interaction must also respect the modal boundary. */
    const containFocus = (event: FocusEvent) => {
      if (onTop() && !dialog.contains(event.target as Node)) dialog.focus();
    };
    /** Where Tab goes from an element that is none of the controls, such as a heading or a panel given focus by
     * script: the control after it in the document's order, or the one before it, wrapping at either end as from a
     * control. Starting again from the dialog's first control would throw the operator out of the step being read. */
    const besideInDocument = (from: Element, available: HTMLElement[], backwards: boolean): number => {
      /** Whether the control lies on the given side of `from`; a control inside `from` counts as after it. */
      const lies = (control: HTMLElement, side: number) => (from.compareDocumentPosition(control) & side) !== 0;
      if (!backwards) return Math.max(0, available.findIndex((control) => lies(control, Node.DOCUMENT_POSITION_FOLLOWING)));
      // The controls are in document order, so the last one before `from` is the one just before it.
      const before = available.filter((control) => lies(control, Node.DOCUMENT_POSITION_PRECEDING)).length;
      return before === 0 ? available.length - 1 : before - 1;
    };
    /** Cycle only the current dialog controls, including wraparound in either direction. */
    const onTab = (event: KeyboardEvent) => {
      if (event.key !== "Tab" || event.altKey || event.ctrlKey || event.metaKey || !onTop()) return;
      const available = controls();
      const focused = document.activeElement;
      const current = available.indexOf(focused as HTMLElement);
      let next: number;
      if (current === -1 && focused !== null) next = besideInDocument(focused, available, event.shiftKey);
      else next = event.shiftKey ? (current <= 0 ? available.length - 1 : current - 1) : (current + 1) % available.length;
      event.preventDefault();
      (available[next] ?? dialog).focus();
    };
    document.addEventListener("focusin", containFocus);
    document.addEventListener("keydown", onTab);
    dialog.focus();
    return () => {
      // Release containment before restoring focus; rerenders must not recapture the invoking control.
      document.removeEventListener("focusin", containFocus);
      document.removeEventListener("keydown", onTab);
      openDialogs.splice(openDialogs.indexOf(dialog), 1);
      // The invoking control can be gone by now (a row whose take was discarded): focus then goes to the dialog
      // this one was opened over, which would otherwise be left without it.
      if (previous instanceof HTMLElement && previous.isConnected) previous.focus();
      else openDialogs[openDialogs.length - 1]?.focus();
    };
  }, [open]);
  return dialogRef;
}

/** What takes Escape before any dialog does, the claim made last at the end. */
const escapeClaims: Array<{ onEscape: () => void }> = [];

/** Hands Escape to the newest claim and to nothing else. It listens while the key travels down from the window, so
 * it is asked before the handlers of the focused element and of the dialogs, wherever focus is. */
function claimEscape(event: KeyboardEvent): void {
  const claim = escapeClaims[escapeClaims.length - 1];
  if (event.key !== "Escape" || claim === undefined) return;
  event.stopPropagation();
  claim.onEscape();
}

/**
 * Take Escape for a panel or a question that is open inside a dialog (or inside nothing), for as long as `active`:
 * the key then leaves only that panel, wherever keyboard focus is, and the dialog around it stays open. The claim
 * made last is asked first, one Escape at a time. Use it for a step that must be backed out of before the dialog
 * may close; a dialog's own Escape stays with `useEscapeToClose`.
 */
export function useEscapeClaim(active: boolean, onEscape: () => void) {
  // The newest handler is called without the claim losing its place among the others at every render.
  const handler = useRef(onEscape);
  handler.current = onEscape;
  useEffect(() => {
    if (!active) return;
    const claim = { onEscape: () => handler.current() };
    if (escapeClaims.length === 0) window.addEventListener("keydown", claimEscape, true);
    escapeClaims.push(claim);
    return () => {
      escapeClaims.splice(escapeClaims.indexOf(claim), 1);
      if (escapeClaims.length === 0) window.removeEventListener("keydown", claimEscape, true);
    };
  }, [active]);
}

/** Close a dialog on Escape from any focused control, as every dialog does. */
export function useEscapeToClose(open: boolean, onClose: () => void) {
  // The handler as of the last render. Dialogs pass a new function each render, and the listener must not be
  // taken off and put back for each: it reads the handler from here when the key comes.
  const latest = useRef(onClose);
  useEffect(() => {
    latest.current = onClose;
  });
  useEffect(() => {
    if (!open) return;
    /** Escape releases the dialog wherever focus is. */
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") latest.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);
}
