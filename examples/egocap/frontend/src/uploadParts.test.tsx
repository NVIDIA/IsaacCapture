// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** What the Upload tab and End of day share: each button's label, each command's call, and each state's mark;
 * and the boundary that stands in for the tab when drawing it fails. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import { UPLOAD_ACTIONS } from "./uploadApi";
import { UploadMark, batchMark, checkMark, markShape, type UploadMarkShape } from "./uploadMarks";
import { ENTRY_ACTIONS, UPLOAD_TAB_FAILED, UploadBoundary, actionLabel, knownActions, sendCommand, typedHere, type UploadCommand } from "./uploadParts";
import { fakeUploadBackend, uploadAnswer } from "./uploadTestDoubles";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("upload's buttons", () => {
  it("are labelled by the action, and three of them by the state they are offered in", () => {
    expect(UPLOAD_ACTIONS.map((action) => actionLabel(action, "waiting"))).toEqual(["Set up upload", "Enter them again", "Change settings", "Enter access key", "Replace key", "Test again", "Stop the test", "Upload now", "Pause uploading", "Carry on"]);
    expect([actionLabel("test", "needs_test"), actionLabel("upload_now", "stopped"), actionLabel("enter_key", "key_run_out"), actionLabel("enter_key", "key_lost"), actionLabel("enter_key", "key_forgotten")]).toEqual([
      "Test connection",
      "Retry now",
      "Enter the key again",
      "Enter the key again",
      "Enter access key",
    ]);
  });

  it("are offered only for actions this page knows, in the order sent", () => {
    expect(knownActions(uploadAnswer("waiting", { actions: ["pause", "later_action", "test"] }))).toEqual(["pause", "test"]);
    expect(ENTRY_ACTIONS).toEqual(["set_up", "enter_settings", "change_settings", "enter_key", "replace_key"]);
  });

  it("each send their own command with the control token", async () => {
    const backend = fakeUploadBackend("waiting");
    const commands: UploadCommand[] = ["test", "stop_test", "upload_now", "pause", "resume"];
    for (const command of commands) await sendCommand(backend, "tok", command);
    expect(backend.calls).toEqual(["startTest", "stopTest", "uploadNow", "pause", "resume"].map((name) => ({ name, args: ["tok"] })));
  });
});

describe("where a key or a setting may be typed", () => {
  it("is only a browser the backend takes for the station computer, on a page opened at the computer's own address", () => {
    const here = uploadAnswer("waiting");
    expect(["localhost", "127.0.0.1", "[::1]"].map((host) => typedHere(here, host))).toEqual([true, true, true]);
    expect(["station.example.com", "192.0.2.10", "127.0.0.1.example.com", "localhost.example.com", "LOCALHOST.", ""].map((host) => typedHere(here, host))).toEqual([false, false, false, false, false, false]);
    expect(["localhost", "station.example.com"].map((host) => typedHere(uploadAnswer("remote"), host))).toEqual([false, false]);
  });
});

describe("upload's marks", () => {
  const SHAPES: UploadMarkShape[] = ["off", "waiting", "active", "paused", "retry", "attention", "ok", "warning", "failed"];

  it("draw every shape with an outline of its own, hidden from a screen reader since the words stand beside it", () => {
    const drawings = SHAPES.map((shape) => {
      const { container } = render(<UploadMark shape={shape} />);
      const mark = container.querySelector("svg") as SVGElement;
      expect([mark.getAttribute("aria-hidden"), mark.getAttribute("class")]).toEqual(["true", `outcome-icon upload-mark upload-mark--${shape}`]);
      const drawing = mark.innerHTML;
      cleanup();
      return drawing;
    });
    expect(new Set(drawings).size).toBe(SHAPES.length);
  });

  it("draw the header's shapes as sent, and the empty ring for a shape this page does not know", () => {
    expect(SHAPES.map(markShape)).toEqual(SHAPES);
    expect([markShape("later_shape"), markShape(""), markShape("toString")]).toEqual(["off", "off", "off"]);
  });

  it("give a batch that is held back the paused mark", () => {
    expect(batchMark("held_back")).toBe("paused");
  });

  it("give each state of a batch and of a check its mark", () => {
    expect(["waiting", "next", "not_yet", "uploading", "paused", "trying_again", "stopped", "waiting_for_key", "will_wait", "uploaded", "nothing", "mock", "later", "toString"].map(batchMark)).toEqual([
      "off",
      "off",
      "off",
      "active",
      "paused",
      "retry",
      "attention",
      "waiting",
      "waiting",
      "ok",
      "off",
      "off",
      "off",
      "off",
    ]);
    expect(["waiting", "running", "passed", "warning", "failed", "later", "constructor"].map(checkMark)).toEqual(["off", "active", "ok", "warning", "failed", "off", "off"]);
  });
});

describe("the boundary around the Upload tab", () => {
  /** Draws nothing, or throws an error whose message holds what must never be shown. */
  function Part({ fail }: { fail: boolean }) {
    if (fail) throw new Error("typed-secret-part at https://storage.example.com");
    return <p>the tab</p>;
  }

  it("shows what it holds while nothing fails", () => {
    render(
      <UploadBoundary>
        <Part fail={false} />
      </UploadBoundary>,
    );
    expect(screen.getByText("the tab")).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("stands in with one fixed sentence when drawing fails, and shows nothing of the error", () => {
    // The framework logs the error it caught; the page itself adds nothing to it.
    const logged = vi.spyOn(console, "error").mockImplementation(() => undefined);
    const view = render(
      <UploadBoundary>
        <Part fail={false} />
      </UploadBoundary>,
    );
    view.rerender(
      <UploadBoundary>
        <Part fail />
      </UploadBoundary>,
    );
    expect(screen.getByRole("alert").textContent).toBe(UPLOAD_TAB_FAILED);
    expect(screen.queryByText("the tab")).toBeNull();
    expect(document.documentElement.outerHTML).not.toMatch(/typed-secret-part|storage\.example\.com/);
    expect(logged).toHaveBeenCalled();
    // It stays in place: the tab is opened again by closing Settings, not by itself.
    view.rerender(
      <UploadBoundary>
        <Part fail={false} />
      </UploadBoundary>,
    );
    expect(screen.getByRole("alert").textContent).toBe(UPLOAD_TAB_FAILED);
  });
});
