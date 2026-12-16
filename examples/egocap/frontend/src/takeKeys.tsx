// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The recording page's three keys inside a calibration tool: S starts, W stops and keeps, A discards or cancels.
 *
 * An operator wearing gloves and holding controllers drives a take with these keys and cannot use the mouse. The
 * page's own listener is suspended while a dialog is open, so a tool that offers the same three actions listens
 * for them itself, through this one hook. It decides only whether a key may act at all; what a key does is the
 * handler of the button it stands beside, with that handler's own guards.
 *
 * S starts only when it is pressed twice in quick succession, by the rule the recording page starts a take by
 * (`secondPress.ts`). W and A act on one press.
 */
import { useEffect, useRef, type RefObject } from "react";
import { pressAgainWords, pressTwiceWords, useSecondPress } from "./secondPress";
import { coveredByDialog } from "./settingsParts";

/** The three keys, by what each does to a take on the recording page. */
export const TAKE_KEYS = { start: "s", stop: "w", discard: "a" } as const;

/** One of the three keys. */
export type TakeKey = (typeof TAKE_KEYS)[keyof typeof TAKE_KEYS];

/** What each key does right now: the handler of the button it stands beside, or null while that button is not offered. */
export type TakeKeyActions = Record<TakeKey, (() => void) | null>;

/** The kinds of `<input>` that take no typed text, so a letter pressed over one is not being typed into it. */
const UNTYPED_INPUTS: readonly string[] = ["checkbox", "radio", "button", "submit", "reset"];

/** Whether keyboard focus is in a control that takes typed text, or picks an entry by the letter typed. */
export function typingInField(): boolean {
  const focused = document.activeElement;
  if (!(focused instanceof HTMLElement)) return false;
  if (focused instanceof HTMLInputElement) return !UNTYPED_INPUTS.includes(focused.type);
  return focused instanceof HTMLTextAreaElement || focused instanceof HTMLSelectElement || focused.isContentEditable;
}

/** Whether an embedded view, the 3D view above all, owns the keyboard: what is typed there is its own. */
export function keyboardInEmbeddedView(): boolean {
  return document.activeElement instanceof HTMLIFrameElement;
}

/** Whether a key press may act as a take key at all: one plain press, typed into nothing. */
function mayAct(event: KeyboardEvent): boolean {
  // A held key repeats, and a chord is the browser's or the system's.
  if (event.repeat || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return false;
  return !typingInField() && !keyboardInEmbeddedView();
}

/**
 * Give the three keys to the buttons of `owner` for as long as the caller is on the page.
 *
 * A key that may act is taken from every other listener on the page whether or not its button is offered now, so
 * one press never reaches both a tool and the recording page behind it. A key that may not act is left alone.
 * Nothing acts while another dialog is open over the one `owner` is in. A tool that asks a question of its own,
 * inside its dialog, passes no handler meanwhile: the keys are not that question's answers.
 *
 * S acts on the second of two presses in quick succession. `startOf` names what S would press, where a tool has
 * more than one such button in turn: a first press is forgotten when that changes, and when S's button stops being
 * offered. Returns whether a first press of S is waiting for its second, for the tool to say so at the button.
 */
export function useTakeKeys(owner: RefObject<HTMLElement | null>, actions: TakeKeyActions, startOf = "start"): { startWaits: boolean } {
  const second = useSecondPress(actions[TAKE_KEYS.start] !== null, startOf);
  // The newest handlers, so the listener is added once and never calls one of an earlier render.
  const latest = useRef({ actions, press: second.press });
  useEffect(() => {
    latest.current = { actions, press: second.press };
  });
  useEffect(() => {
    /** Act on one of the three keys, or leave the press to whoever else listens. */
    const onKeyDown = (event: KeyboardEvent) => {
      if (!Object.hasOwn(latest.current.actions, event.key) || !mayAct(event)) return;
      // A dialog opened over the tool's own, as the question before a waiting take is discarded is, has the
      // keyboard: the tool's buttons are under it, and its keys press none of them.
      if (owner.current === null || coveredByDialog(owner.current.closest('[role="dialog"]'))) return;
      event.preventDefault();
      // Immediate: a press sent to the window itself reaches its other listeners in this same phase.
      event.stopImmediatePropagation();
      const act = latest.current.actions[event.key as TakeKey];
      // A start needs its second press; the first only begins the wait for it.
      if (act === null || (event.key === TAKE_KEYS.start && !latest.current.press(event))) return;
      act();
    };
    // In the capture phase at the window: before any listener the page added for the same keys.
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [owner]);
  return { startWaits: second.waiting };
}

/** A key shown beside the button it presses: one letter for every key, the start key included, whose two presses
 * are said in words beside it (`StartKeyNote`). The button names the key itself, so this is not read out again. */
export function KeyHint({ k }: { k: TakeKey }) {
  return (
    <kbd className="take-key" aria-hidden="true">
      {k}
    </kbd>
  );
}

/**
 * What is said beside a start key: that it is pressed twice, and, while a first press waits, that the next one
 * starts. The two share one place, so nothing moves when the first press lands. `to` is what the presses do.
 */
export function StartKeyNote({ to, waits }: { to: string; waits: boolean }) {
  if (waits) return <PressAgain to={to} />;
  return <span className="settings-note take-key-twice">{pressTwiceWords(to)}</span>;
}

/** What is said at a start button while a first press of S waits for its second; `to` is what the second does. */
export function PressAgain({ to }: { to: string }) {
  return (
    <span className="settings-note take-key-again" role="status">
      {pressAgainWords(to)}
    </span>
  );
}
