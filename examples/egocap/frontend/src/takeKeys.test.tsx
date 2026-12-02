// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The three take keys inside a calibration tool: which presses may act, and that one press acts in one place. */
import { useRef, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useModalFocus } from "./settingsParts";
import { KeyHint, TAKE_KEYS, typingInField, useTakeKeys, type TakeKeyActions } from "./takeKeys";

afterEach(cleanup);

/** A tool with the three keys, among the kinds of control a key could be typed into. */
function Tool({ actions }: { actions: TakeKeyActions }) {
  const owner = useRef<HTMLDivElement>(null);
  useTakeKeys(owner, actions);
  return (
    <div>
      <div ref={owner}>
        <button type="button">Act</button>
        <input aria-label="text" />
        <input aria-label="number" type="number" />
        <input aria-label="check" type="checkbox" />
        <textarea aria-label="area" />
        <select aria-label="choice">
          <option>one</option>
        </select>
        <iframe title="3D tracking view" />
      </div>
    </div>
  );
}

/** A question that holds focus the way the page's dialogs do, drawn outside whatever it is asked over. */
function Question() {
  const dialogRef = useModalFocus(true);
  return createPortal(
    <div ref={dialogRef} tabIndex={-1} role="alertdialog" aria-label="A question">
      <button type="button">Keep</button>
    </div>,
    document.body,
  );
}

/** The tool inside a dialog of its own, as every calibration tool is, with or without a question over it. */
function InDialog({ actions, question }: { actions: TakeKeyActions; question: boolean }) {
  const dialogRef = useModalFocus(true);
  return (
    <div ref={dialogRef} tabIndex={-1} role="dialog" aria-label="A tool">
      <Tool actions={actions} />
      {question && <Question />}
    </div>
  );
}

/** A dialog under the tool's: one that was open before the tool's was opened over it. */
function Over({ children }: { children: ReactNode }) {
  const dialogRef = useModalFocus(true);
  return (
    <>
      <div ref={dialogRef} tabIndex={-1} role="dialog" aria-label="Under the tool" />
      {children}
    </>
  );
}

/** Handlers for all three keys, each a spy. */
function spies() {
  return { s: vi.fn(), w: vi.fn(), a: vi.fn() };
}

/** How often each key's handler ran. */
const calls = (actions: ReturnType<typeof spies>) => [actions.s.mock.calls.length, actions.w.mock.calls.length, actions.a.mock.calls.length];

/** Press every take key once, on whatever has focus. */
function pressAll(init: KeyboardEventInit = {}) {
  for (const key of ["s", "w", "a"]) fireEvent.keyDown(document.activeElement ?? document.body, { key, ...init });
}

describe("the take keys", () => {
  it("names S for start, W for stop and A for discard, as the recording page does", () => {
    expect(TAKE_KEYS).toEqual({ start: "s", stop: "w", discard: "a" });
  });

  it("calls each key's handler once for one plain press, from the page or from a focused button", () => {
    const actions = spies();
    render(<Tool actions={actions} />);
    pressAll();
    expect(calls(actions)).toEqual([1, 1, 1]);
    screen.getByRole("button", { name: "Act" }).focus();
    pressAll();
    expect(calls(actions)).toEqual([2, 2, 2]);
  });

  it("does nothing for a key whose button is not offered, and for any other key", () => {
    const actions = { s: null, w: vi.fn(), a: null };
    render(<Tool actions={actions} />);
    for (const key of ["s", "a", "t", "r", " ", "Enter", "S", "W", "A"]) fireEvent.keyDown(document.body, { key });
    expect(actions.w).not.toHaveBeenCalled();
    fireEvent.keyDown(document.body, { key: "w" });
    expect(actions.w).toHaveBeenCalledTimes(1);
  });

  it("calls the handler of the newest render", () => {
    const [first, second] = [spies(), spies()];
    const { rerender } = render(<Tool actions={first} />);
    rerender(<Tool actions={second} />);
    pressAll();
    expect([calls(first), calls(second)]).toEqual([
      [0, 0, 0],
      [1, 1, 1],
    ]);
  });

  it("never fires while a field that takes typed text has focus", () => {
    const actions = spies();
    render(<Tool actions={actions} />);
    for (const name of ["text", "number", "area", "choice"]) {
      screen.getByLabelText(name).focus();
      expect(typingInField()).toBe(true);
      pressAll();
    }
    expect(calls(actions)).toEqual([0, 0, 0]);
  });

  it("never fires while text that can be edited in place has focus", () => {
    const actions = spies();
    render(<Tool actions={actions} />);
    const editable = screen.getByRole("button", { name: "Act" });
    // jsdom does not work this out from the attribute; a browser does.
    Object.defineProperty(editable, "isContentEditable", { value: true });
    editable.focus();
    pressAll();
    expect(calls(actions)).toEqual([0, 0, 0]);
  });

  it("still fires with focus on a checkbox, which takes no typed text", () => {
    const actions = spies();
    render(<Tool actions={actions} />);
    screen.getByLabelText("check").focus();
    expect(typingInField()).toBe(false);
    pressAll();
    expect(calls(actions)).toEqual([1, 1, 1]);
  });

  it("never fires with a modifier key held or on key repeat", () => {
    const actions = spies();
    render(<Tool actions={actions} />);
    for (const held of [{ ctrlKey: true }, { metaKey: true }, { altKey: true }, { shiftKey: true }, { repeat: true }]) pressAll(held);
    expect(calls(actions)).toEqual([0, 0, 0]);
  });

  it("never fires while the 3D view owns the keyboard", () => {
    const actions = spies();
    render(<Tool actions={actions} />);
    screen.getByTitle("3D tracking view").focus();
    expect(document.activeElement?.tagName).toBe("IFRAME");
    pressAll();
    expect(calls(actions)).toEqual([0, 0, 0]);
  });

  it("does nothing while another dialog is open over the tool's own, and acts again once that one is closed", () => {
    const actions = spies();
    const { rerender } = render(<InDialog actions={actions} question={false} />);
    pressAll();
    expect(calls(actions)).toEqual([1, 1, 1]);
    // A question asked over the tool, as the page's own dialogs are: drawn outside it, holding focus.
    rerender(<InDialog actions={actions} question />);
    expect(screen.getByRole("alertdialog").contains(document.activeElement)).toBe(true);
    pressAll();
    for (const key of ["s", "w", "a"]) fireEvent.keyDown(window, { key });
    expect(calls(actions)).toEqual([1, 1, 1]);
    rerender(<InDialog actions={actions} question={false} />);
    pressAll();
    expect(calls(actions)).toEqual([2, 2, 2]);
  });

  it("is not kept from acting by a dialog that is under the tool's own, or by none at all", () => {
    const actions = spies();
    // A dialog is open, and the tool's is then opened over it: the tool's is the one on top, and the keys are its own.
    const { rerender } = render(<Over>{null}</Over>);
    rerender(
      <Over>
        <InDialog actions={actions} question={false} />
      </Over>,
    );
    pressAll();
    expect(calls(actions)).toEqual([1, 1, 1]);
    cleanup();
    // A tool in no dialog at all is covered by none.
    render(<Tool actions={actions} />);
    pressAll();
    expect(calls(actions)).toEqual([2, 2, 2]);
  });

  it("stops listening when the tool leaves the page", () => {
    const actions = spies();
    const { unmount } = render(<Tool actions={actions} />);
    unmount();
    pressAll();
    expect(calls(actions)).toEqual([0, 0, 0]);
  });
});

describe("one press acts in one place", () => {
  /** A listener added the way the recording page adds its own: on the window, for the same keys. */
  function pageListener() {
    const heard = vi.fn((event: KeyboardEvent) => event.key);
    window.addEventListener("keydown", heard);
    return { heard, remove: () => window.removeEventListener("keydown", heard) };
  }

  it("keeps a key it acts on from the page's own listener, wherever the press was sent", () => {
    const page = pageListener();
    const actions = spies();
    render(<Tool actions={actions} />);
    pressAll();
    for (const key of ["s", "w", "a"]) fireEvent.keyDown(window, { key });
    expect(calls(actions)).toEqual([2, 2, 2]);
    expect(page.heard).not.toHaveBeenCalled();
    page.remove();
  });

  it("keeps a take key from the page's listener even while that key's button is not offered", () => {
    const page = pageListener();
    render(<Tool actions={{ s: null, w: null, a: null }} />);
    pressAll();
    expect(page.heard).not.toHaveBeenCalled();
    page.remove();
  });

  it("marks a key it acted on as handled, and leaves every other press as it came", () => {
    const page = pageListener();
    const actions = spies();
    render(<Tool actions={actions} />);
    expect(fireEvent.keyDown(document.body, { key: "s" })).toBe(false);
    // A key that is not one of the three, a chord, and a letter typed into a field all reach the page as before.
    expect(fireEvent.keyDown(document.body, { key: "t" })).toBe(true);
    expect(fireEvent.keyDown(document.body, { key: "s", ctrlKey: true })).toBe(true);
    screen.getByLabelText("text").focus();
    expect(fireEvent.keyDown(screen.getByLabelText("text"), { key: "s" })).toBe(true);
    expect(page.heard.mock.results.map((result) => result.value)).toEqual(["t", "s", "s"]);
    expect(calls(actions)).toEqual([1, 0, 0]);
    page.remove();
  });
});

describe("a key beside its button", () => {
  it("is drawn as a key and left out of what is read aloud, since the button names it", () => {
    const { container } = render(<KeyHint k="w" />);
    const key = container.querySelector("kbd.take-key") as HTMLElement;
    expect([key.textContent, key.getAttribute("aria-hidden")]).toEqual(["w", "true"]);
  });
});
