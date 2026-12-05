// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Modal focus across disclosures: a summary can take focus, and what a collapsed one hides cannot. And a dialog
 * opened over another: only the one on top holds focus. */
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useEscapeToClose, useModalFocus } from "./settingsParts";

afterEach(cleanup);

function Modal() {
  const dialogRef = useModalFocus(true);
  return (
    <div ref={dialogRef} tabIndex={-1} role="dialog" aria-label="Modal">
      <button type="button">First</button>
      <details>
        <summary>Collapsed</summary>
        <button type="button">Inside collapsed</button>
        <details open>
          <summary>Nested</summary>
          <input aria-label="Nested field" />
        </details>
      </details>
      <details open>
        <summary>Open</summary>
        <input aria-label="Shown field" />
      </details>
    </div>
  );
}

/** Press Tab and say where focus went. */
function tab(shiftKey = false): string | null {
  fireEvent.keyDown(document.activeElement as Element, { key: "Tab", shiftKey });
  const focused = document.activeElement as HTMLElement;
  return focused.getAttribute("aria-label") ?? focused.textContent;
}

describe("useModalFocus", () => {
  it("stops at each summary and skips everything a collapsed disclosure hides", () => {
    render(<Modal />);
    expect(document.activeElement).toBe(screen.getByRole("dialog"));
    expect([tab(), tab(), tab(), tab(), tab()]).toEqual(["First", "Collapsed", "Open", "Shown field", "First"]);
    expect([tab(true), tab(true), tab(true)]).toEqual(["Shown field", "Open", "Collapsed"]);
  });

  it("reaches what a disclosure holds once it is opened, nested ones included", () => {
    render(<Modal />);
    (screen.getByText("Collapsed").parentElement as HTMLDetailsElement).open = true;
    expect([tab(), tab(), tab(), tab(), tab(), tab()]).toEqual(["First", "Collapsed", "Inside collapsed", "Nested", "Nested field", "Open"]);
  });

  it("moves on from a field whose disclosure was collapsed around it", () => {
    render(<Modal />);
    screen.getByLabelText("Shown field").focus();
    (screen.getByText("Open").parentElement as HTMLDetailsElement).open = false;
    expect([tab(), tab(), tab(), tab()]).toEqual(["First", "Collapsed", "Open", "First"]);
  });
});

/** A question asked over another dialog. */
function Question({ onAnswer }: { onAnswer: () => void }) {
  const dialogRef = useModalFocus(true);
  return (
    <div ref={dialogRef} tabIndex={-1} role="alertdialog" aria-label="Question">
      <button type="button" onClick={onAnswer}>
        No
      </button>
      <button type="button" onClick={onAnswer}>
        Yes
      </button>
    </div>
  );
}

/** A dialog whose row asks a question over it; answering can remove the row that asked. */
function Under({ rowGoesAway }: { rowGoesAway: boolean }) {
  const dialogRef = useModalFocus(true);
  const [asking, setAsking] = useState(false);
  const [row, setRow] = useState(true);
  return (
    <>
      <div ref={dialogRef} tabIndex={-1} role="dialog" aria-label="Under">
        <button type="button">Other</button>
        {row && (
          <button type="button" onClick={() => setAsking(true)}>
            Ask
          </button>
        )}
      </div>
      {asking && (
        <Question
          onAnswer={() => {
            setAsking(false);
            if (rowGoesAway) setRow(false);
          }}
        />
      )}
    </>
  );
}

describe("a dialog opened over another", () => {
  it("holds focus by itself: Tab cycles its own controls and the dialog under it does not pull focus back", () => {
    render(<Under rowGoesAway={false} />);
    const ask = screen.getByRole("button", { name: "Ask" });
    ask.focus();
    fireEvent.click(ask);
    const question = screen.getByRole("alertdialog");
    expect(document.activeElement).toBe(question);
    expect([tab(), tab(), tab(), tab(true)]).toEqual(["No", "Yes", "No", "Yes"]);
    // Focus sent under the question comes back to it, not to the dialog underneath.
    screen.getByRole("button", { name: "Other" }).focus();
    expect(document.activeElement).toBe(question);
  });

  it("gives focus back to the control that opened it, and the dialog under it holds focus again", () => {
    render(<Under rowGoesAway={false} />);
    const ask = screen.getByRole("button", { name: "Ask" });
    ask.focus();
    fireEvent.click(ask);
    fireEvent.click(screen.getByRole("button", { name: "No" }));
    expect(document.activeElement).toBe(ask);
    expect([tab(), tab()]).toEqual(["Other", "Ask"]);
  });

  it("gives focus to the dialog under it when the control that opened it is gone", () => {
    render(<Under rowGoesAway />);
    const ask = screen.getByRole("button", { name: "Ask" });
    ask.focus();
    fireEvent.click(ask);
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    expect(document.activeElement).toBe(screen.getByRole("dialog", { name: "Under" }));
    expect(tab()).toBe("Other");
  });
});

function Closable({ open, onClose }: { open: boolean; onClose: () => void }) {
  useEscapeToClose(open, onClose);
  return null;
}

describe("useEscapeToClose", () => {
  afterEach(() => vi.restoreAllMocks());

  it("listens once while open, however often its handler changes, and calls the handler of the last render", () => {
    const added = vi.spyOn(window, "addEventListener");
    const removed = vi.spyOn(window, "removeEventListener");
    /** How often a keydown listener was put on or taken off the window. */
    const keydown = (spy: typeof added | typeof removed) => spy.mock.calls.filter(([type]) => type === "keydown").length;
    const first = vi.fn();
    const second = vi.fn();
    const { rerender, unmount } = render(<Closable open onClose={first} />);
    rerender(<Closable open onClose={() => first()} />);
    rerender(<Closable open onClose={second} />);
    expect([keydown(added), keydown(removed)]).toEqual([1, 0]);
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.keyDown(window, { key: "Enter" });
    expect([first.mock.calls.length, second.mock.calls.length]).toEqual([0, 1]);
    // Closed, it does not listen; open again, it does, once.
    rerender(<Closable open={false} onClose={second} />);
    expect([keydown(added), keydown(removed)]).toEqual([1, 1]);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(second).toHaveBeenCalledTimes(1);
    rerender(<Closable open onClose={second} />);
    fireEvent.keyDown(window, { key: "Escape" });
    expect([second.mock.calls.length, keydown(added)]).toEqual([2, 2]);
    unmount();
    expect(keydown(removed)).toBe(2);
  });
});
