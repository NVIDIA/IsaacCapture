// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The three take keys inside a calibration tool: which presses may act, and that one press acts in one place. */
import { useRef, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useModalFocus } from "./settingsParts";
import { SECOND_PRESS_MS, pressTwiceWords } from "./secondPress";
import { KeyHint, PressAgain, StartKeyNote, TAKE_KEYS, typingInField, useTakeKeys, type TakeKeyActions } from "./takeKeys";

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

/** Use every take key as an operator does, on whatever has focus: S twice in quick succession, W and A once. */
function pressAll(init: KeyboardEventInit = {}) {
  for (const key of ["s", "s", "w", "a"]) fireEvent.keyDown(document.activeElement ?? document.body, { key, ...init });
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
    for (const key of ["s", "s", "w", "a"]) fireEvent.keyDown(window, { key });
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
    // Both presses of a start are the tool's: the first, which starts nothing, as much as the second.
    expect(fireEvent.keyDown(document.body, { key: "s" })).toBe(false);
    expect(fireEvent.keyDown(document.body, { key: "s" })).toBe(false);
    expect(fireEvent.keyDown(document.body, { key: "w" })).toBe(false);
    // A key that is not one of the three, a chord, and a letter typed into a field all reach the page as before.
    expect(fireEvent.keyDown(document.body, { key: "t" })).toBe(true);
    expect(fireEvent.keyDown(document.body, { key: "s", ctrlKey: true })).toBe(true);
    screen.getByLabelText("text").focus();
    expect(fireEvent.keyDown(screen.getByLabelText("text"), { key: "s" })).toBe(true);
    expect(page.heard.mock.results.map((result) => result.value)).toEqual(["t", "s", "s"]);
    expect(calls(actions)).toEqual([1, 1, 0]);
    page.remove();
  });
});

describe("S pressed twice", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  /** The tool, saying at its start button whether a first press of S waits for its second. */
  function Starter({ actions, startOf }: { actions: TakeKeyActions; startOf?: string }) {
    const owner = useRef<HTMLDivElement>(null);
    const { startWaits } = useTakeKeys(owner, actions, startOf);
    return (
      <div ref={owner}>
        <button type="button" onClick={actions.s ?? undefined}>
          Start
        </button>
        <KeyHint k="s" />
        {startWaits && <PressAgain to="to start" />}
      </div>
    );
  }
  /** One press of S, as the keyboard sends it. */
  const s = (init: KeyboardEventInit = {}) => fireEvent.keyDown(document.activeElement ?? document.body, { key: "s", ...init });
  /** What is said at the start button while a first press waits; null while none does. */
  const waiting = () => screen.queryByRole("status")?.textContent ?? null;
  /** Let time pass. */
  const pass = (ms: number) => act(() => vi.advanceTimersByTime(ms));

  it("starts nothing on one press, and says at the button that a second press starts", () => {
    const actions = spies();
    render(<Starter actions={actions} />);
    expect(waiting()).toBeNull();
    s();
    expect(calls(actions)).toEqual([0, 0, 0]);
    expect(waiting()).toBe("Press S again to start");
  });

  it("starts once on a second press inside the time, and the press after that is a first press again", () => {
    const actions = spies();
    render(<Starter actions={actions} />);
    s();
    pass(SECOND_PRESS_MS - 1);
    s();
    expect(calls(actions)).toEqual([1, 0, 0]);
    expect(waiting()).toBeNull();
    s();
    expect(calls(actions)).toEqual([1, 0, 0]);
    expect(waiting()).toBe("Press S again to start");
  });

  it("starts nothing when the second press comes after the time has passed: the line goes, and that press is a first one", () => {
    const actions = spies();
    render(<Starter actions={actions} />);
    expect(SECOND_PRESS_MS).toBe(600);
    s();
    pass(SECOND_PRESS_MS);
    expect(waiting()).toBeNull();
    s();
    expect(calls(actions)).toEqual([0, 0, 0]);
    expect(waiting()).toBe("Press S again to start");
    // Its own time runs from that press.
    pass(SECOND_PRESS_MS - 1);
    s();
    expect(calls(actions)).toEqual([1, 0, 0]);
  });

  it("never takes a held key's repeats for the second press, nor for a first", () => {
    const actions = spies();
    render(<Starter actions={actions} />);
    for (let n = 0; n < 5; n += 1) s({ repeat: true });
    expect(waiting()).toBeNull();
    s();
    for (let n = 0; n < 5; n += 1) s({ repeat: true });
    expect(calls(actions)).toEqual([0, 0, 0]);
    // The key let go and pressed again in time is the second press.
    s();
    expect(calls(actions)).toEqual([1, 0, 0]);
  });

  it("holds both presses to every guard: a second press with a modifier, or typed into a field, starts nothing", () => {
    const actions = spies();
    render(
      <>
        <Starter actions={actions} />
        <input aria-label="text" />
      </>,
    );
    s();
    s({ ctrlKey: true });
    screen.getByLabelText("text").focus();
    s();
    expect(calls(actions)).toEqual([0, 0, 0]);
  });

  it("forgets a first press when the start button stops being offered in between, also when it is offered again in time", () => {
    const actions = spies();
    const { rerender } = render(<Starter actions={actions} />);
    s();
    expect(waiting()).toBe("Press S again to start");
    rerender(<Starter actions={{ ...actions, s: null }} />);
    expect(waiting()).toBeNull();
    s();
    rerender(<Starter actions={actions} />);
    s();
    expect(calls(actions)).toEqual([0, 0, 0]);
    // That last press was a first one.
    expect(waiting()).toBe("Press S again to start");
  });

  it("forgets a first press when what S would press changes in between", () => {
    const [first, next] = [spies(), spies()];
    const { rerender } = render(<Starter actions={first} startOf="ready:step-1" />);
    s();
    rerender(<Starter actions={next} startOf="ready:step-2" />);
    expect(waiting()).toBeNull();
    s();
    expect([calls(first), calls(next)]).toEqual([
      [0, 0, 0],
      [0, 0, 0],
    ]);
  });

  it("leaves W and A at one press, and a click on the button at one click", () => {
    const actions = spies();
    render(<Starter actions={actions} />);
    fireEvent.keyDown(document.body, { key: "w" });
    fireEvent.keyDown(document.body, { key: "a" });
    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    expect(calls(actions)).toEqual([1, 1, 1]);
    expect(waiting()).toBeNull();
  });

  it("keeps both presses of a start from the page's own listener", () => {
    const page = vi.fn();
    window.addEventListener("keydown", page);
    const actions = spies();
    render(<Starter actions={actions} />);
    s();
    s();
    fireEvent.keyDown(window, { key: "s" });
    fireEvent.keyDown(window, { key: "s" });
    window.removeEventListener("keydown", page);
    expect(page).not.toHaveBeenCalled();
    expect(calls(actions)).toEqual([2, 0, 0]);
  });

  it("shows every key as one letter, the key that is pressed twice included", () => {
    const { container } = render(
      <>
        <KeyHint k="s" />
        <KeyHint k="w" />
        <KeyHint k="a" />
      </>,
    );
    expect(Array.from(container.querySelectorAll("kbd.take-key")).map((key) => key.textContent)).toEqual(["s", "w", "a"]);
  });

  it("says beside a start key that it is pressed twice, and in the same place that a first press waits", () => {
    const { container, rerender } = render(<StartKeyNote to="to start" waits={false} />);
    expect(pressTwiceWords("to start")).toBe("Press S twice to start");
    expect(pressTwiceWords("for Ready")).toBe("Press S twice for Ready");
    expect(container.textContent).toBe("Press S twice to start");
    // The standing line is not announced; the one a press brings is.
    expect(container.querySelector(".take-key-twice")?.getAttribute("role")).toBeNull();
    rerender(<StartKeyNote to="to start" waits />);
    expect(container.textContent).toBe("Press S again to start");
    expect(container.querySelector(".take-key-again")?.getAttribute("role")).toBe("status");
    expect(container.querySelector(".take-key-twice")).toBeNull();
  });
});

describe("a key beside its button", () => {
  it("is drawn as a key and left out of what is read aloud, since the button names it", () => {
    const { container } = render(<KeyHint k="w" />);
    const key = container.querySelector("kbd.take-key") as HTMLElement;
    expect([key.textContent, key.getAttribute("aria-hidden")]).toEqual(["w", "true"]);
  });
});
