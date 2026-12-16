// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Modal focus when it sits on something that is no control of the dialog, and Escape claimed by a panel inside a dialog. */
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useEscapeClaim, useEscapeToClose, useModalFocus } from "./settingsParts";

afterEach(cleanup);

/** A dialog with a heading and a panel that scripts focus, between its controls. */
function Modal() {
  const dialogRef = useModalFocus(true);
  return (
    <div ref={dialogRef} tabIndex={-1} role="dialog" aria-label="Modal">
      <button type="button">Before</button>
      <div tabIndex={-1} role="group" aria-label="Panel">
        <h4 tabIndex={-1}>Step</h4>
        <p>Words between the heading and the buttons.</p>
        <button type="button">First of the step</button>
        <button type="button" disabled>
          Held
        </button>
        <button type="button">Last of the step</button>
      </div>
      <button type="button">After</button>
    </div>
  );
}

/** Press Tab and say where focus went. */
function tab(shiftKey = false): string | null {
  fireEvent.keyDown(document.activeElement as Element, { key: "Tab", shiftKey });
  const focused = document.activeElement as HTMLElement;
  return focused.getAttribute("aria-label") ?? focused.textContent;
}

describe("useModalFocus with focus on something that is not one of its controls", () => {
  it("goes on to the next control in the document's order, not to the dialog's first", () => {
    render(<Modal />);
    screen.getByRole("heading", { name: "Step" }).focus();
    expect([tab(), tab(), tab(), tab()]).toEqual(["First of the step", "Last of the step", "After", "Before"]);
  });

  it("goes back to the control before it with Shift+Tab", () => {
    render(<Modal />);
    screen.getByRole("heading", { name: "Step" }).focus();
    expect([tab(true), tab(true)]).toEqual(["Before", "After"]);
  });

  it("enters a panel that holds focus itself at the panel's first control", () => {
    render(<Modal />);
    screen.getByRole("group", { name: "Panel" }).focus();
    expect(tab()).toBe("First of the step");
    screen.getByRole("group", { name: "Panel" }).focus();
    expect(tab(true)).toBe("Before");
  });

  it("wraps from something after the last control to the first, and from something before the first to the last", () => {
    function Ends() {
      const dialogRef = useModalFocus(true);
      return (
        <div ref={dialogRef} tabIndex={-1} role="dialog" aria-label="Ends">
          <h4 tabIndex={-1}>Top</h4>
          <button type="button">One</button>
          <button type="button">Two</button>
          <h4 tabIndex={-1}>Bottom</h4>
        </div>
      );
    }
    render(<Ends />);
    screen.getByRole("heading", { name: "Bottom" }).focus();
    expect(tab()).toBe("One");
    screen.getByRole("heading", { name: "Top" }).focus();
    expect(tab(true)).toBe("Two");
    // From the dialog itself, as when it has just opened.
    screen.getByRole("dialog").focus();
    expect([tab(), tab(true), tab(true)]).toEqual(["One", "Two", "One"]);
  });
});

/** A dialog that closes on Escape, with a panel inside that claims the key while it is open. */
function Claimed({ onClose, onPanelEscape, onInner }: { onClose: () => void; onPanelEscape: () => void; onInner?: () => void }) {
  const [panel, setPanel] = useState(true);
  const [inner, setInner] = useState(onInner !== undefined);
  useEscapeToClose(true, onClose);
  useEscapeClaim(panel, () => {
    onPanelEscape();
    setPanel(false);
  });
  useEscapeClaim(inner, () => {
    onInner?.();
    setInner(false);
  });
  return (
    <div role="dialog" aria-label="Claimed" onKeyDown={(event) => event.key === "Escape" && onClose()}>
      <button type="button">Elsewhere</button>
      {panel && <button type="button">In the panel</button>}
    </div>
  );
}

describe("useEscapeClaim", () => {
  it("takes Escape before the dialog wherever focus is, and gives the key back once it lets go", () => {
    const onClose = vi.fn();
    const onPanelEscape = vi.fn();
    render(<Claimed onClose={onClose} onPanelEscape={onPanelEscape} />);
    fireEvent.keyDown(screen.getByRole("button", { name: "Elsewhere" }), { key: "Escape" });
    expect(onPanelEscape).toHaveBeenCalledTimes(1);
    expect(onClose).not.toHaveBeenCalled();
    // The panel is gone: the next Escape is the dialog's again.
    fireEvent.keyDown(screen.getByRole("button", { name: "Elsewhere" }), { key: "Escape" });
    expect(onPanelEscape).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalled();
  });

  it("takes Escape with focus on nothing at all", () => {
    const onClose = vi.fn();
    const onPanelEscape = vi.fn();
    render(<Claimed onClose={onClose} onPanelEscape={onPanelEscape} />);
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(onPanelEscape).toHaveBeenCalledTimes(1);
    expect(onClose).not.toHaveBeenCalled();
  });

  it("gives the key to the claim made last, one Escape at a time", () => {
    const onClose = vi.fn();
    const onPanelEscape = vi.fn();
    const onInner = vi.fn();
    render(<Claimed onClose={onClose} onPanelEscape={onPanelEscape} onInner={onInner} />);
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect([onInner.mock.calls.length, onPanelEscape.mock.calls.length, onClose.mock.calls.length]).toEqual([1, 0, 0]);
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect([onInner.mock.calls.length, onPanelEscape.mock.calls.length, onClose.mock.calls.length]).toEqual([1, 1, 0]);
  });

  it("leaves every other key alone", () => {
    const seen = vi.fn();
    window.addEventListener("keydown", seen);
    render(<Claimed onClose={vi.fn()} onPanelEscape={vi.fn()} />);
    fireEvent.keyDown(document.body, { key: "Enter" });
    window.removeEventListener("keydown", seen);
    expect(seen).toHaveBeenCalledTimes(1);
  });
});
