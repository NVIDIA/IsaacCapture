// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The question before a waiting take is discarded, over each tool that shows it: it is drawn outside the tool, and
 * the tool under it must leave keyboard focus with it, since the operator answers it from the keyboard.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { fakeHeadsetBackend } from "./calibrationTestDoubles";
import { GLOVE_REFRESH_MS, GloveCalibrationDialog } from "./GloveCalibrationDialog";
import { GloveOffsetDialog } from "./GloveOffsetDialog";
import { fakeGloveBackend } from "./gloveOffsetTestDoubles";
import { fakeGloves } from "./glovesTestDoubles";
import { HeadsetCalibrationDialog } from "./HeadsetCalibrationDialog";
import type { PendingTakeControls } from "./PendingTakesCard";
import { pendingTake } from "./recordingTestDoubles";
import type { PendingTake, RecordingCommandResult } from "./recordingTypes";
import { PendingTakesContext } from "./WaitingTake";

beforeEach(() => {
  vi.useFakeTimers();
  // The test DOM has no object URLs; the offset tool makes them for its pictures.
  let made = 0;
  URL.createObjectURL = vi.fn(() => `blob:frame-${made++}`);
  URL.revokeObjectURL = vi.fn();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  Reflect.deleteProperty(URL, "createObjectURL");
  Reflect.deleteProperty(URL, "revokeObjectURL");
});

/** Let pending answers settle, then let `ms` pass. */
async function settle(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

/** The page's takes and commands with one take that holds the recorder. */
function page() {
  const ok: RecordingCommandResult = { outcome: "ok", reason: null };
  return { takes: [pendingTake()], lastResult: null, blockedReason: null, recover: vi.fn(async (_take: PendingTake) => ok), discard: vi.fn(async (_take: PendingTake) => ok) };
}

/** One tool with the waiting take in it, and how its next read or render is brought about. */
interface Tool {
  /** The tool's name, as its dialog has it. */
  name: string;
  /** Put the tool on the page, at the place it shows the waiting take. */
  open: (controls: PendingTakeControls) => Promise<void>;
  /** Have the tool read or render again, as it does by itself while it is open. */
  again: (controls: PendingTakeControls) => Promise<void>;
}

/** The three tools that show the waiting take. Each renders again by itself: on a timer, or with every snapshot
 * of the page, which hands it a new object of takes and commands. */
function tools(): Tool[] {
  const gloves = fakeGloves();
  let rerender: (controls: PendingTakeControls) => void = () => undefined;
  /** Render a tool inside the page's takes and commands, and keep the way to hand it new ones. */
  const inPage = (tool: (controls: PendingTakeControls) => React.ReactElement) => (controls: PendingTakeControls) => {
    const tree = (value: PendingTakeControls) => <PendingTakesContext.Provider value={value}>{tool(value)}</PendingTakesContext.Provider>;
    const utils = render(tree(controls));
    rerender = (value) => utils.rerender(tree({ ...value }));
  };
  return [
    {
      name: "Glove calibration",
      open: async (controls) => {
        inPage(() => <GloveCalibrationDialog onClose={vi.fn()} controlToken="tok" operatorName="Alex" backend={gloves} />)(controls);
        await settle();
      },
      again: async () => {
        gloves.state = { ...gloves.state };
        await settle(GLOVE_REFRESH_MS);
      },
    },
    {
      name: "Headset calibration",
      open: async (controls) => {
        const backend = fakeHeadsetBackend();
        inPage(() => <HeadsetCalibrationDialog onClose={vi.fn()} controlToken="tok" operatorName="alex" backend={backend} />)(controls);
        await settle();
        fireEvent.click(screen.getByRole("button", { name: "Continue to recording" }));
        await settle();
      },
      again: async (controls) => {
        rerender(controls);
        await settle(1000);
      },
    },
    {
      name: "Controller–glove offset",
      open: async (controls) => {
        const backend = fakeGloveBackend();
        inPage(() => <GloveOffsetDialog onClose={vi.fn()} controlToken="tok" operatorName="alex" backend={backend} />)(controls);
        await settle();
        fireEvent.click(screen.getByRole("button", { name: /Record a (new )?take/ }));
        await settle();
      },
      again: async (controls) => {
        rerender(controls);
        await settle(1000);
      },
    },
  ];
}

const TOOL_NAMES = ["Glove calibration", "Headset calibration", "Controller–glove offset"] as const;

describe.each(TOOL_NAMES)("the discard question over %s", (name) => {
  /** The tool with its question open, as the operator opens it. */
  async function asked() {
    const tool = tools().find((each) => each.name === name) as Tool;
    const controls = page();
    await tool.open(controls);
    fireEvent.click(within(screen.getByRole("dialog", { name })).getByRole("button", { name: "Discard take 1" }));
    await settle();
    const question = screen.getByRole("alertdialog", { name: "Discard take 1?" });
    return { tool, controls, question, keep: within(question).getByRole("button", { name: "Keep the take" }), discard: within(question).getByRole("button", { name: "Discard take 1" }) };
  }

  it("has focus on its safe answer, and keeps it there across the tool's next reads", async () => {
    const { tool, controls, keep } = await asked();
    expect(document.activeElement).toBe(keep);
    await tool.again(controls);
    await tool.again(controls);
    expect(document.activeElement).toBe(keep);
  });

  it("keeps the take when the focused answer is pressed, as Enter presses it, and hands focus back to the tool", async () => {
    const { tool, controls, keep } = await asked();
    await tool.again(controls);
    // Enter activates the button that has focus; that button is the safe answer.
    fireEvent.click(document.activeElement as HTMLElement);
    expect(document.activeElement).not.toBe(keep);
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(controls.discard).not.toHaveBeenCalled();
    expect(screen.getByRole("dialog", { name }).contains(document.activeElement)).toBe(true);
  });

  it("reaches Discard with one Tab, which stays focused across the tool's next read and sends the page's Discard", async () => {
    const { tool, controls, discard } = await asked();
    await tool.again(controls);
    fireEvent.keyDown(document.activeElement as HTMLElement, { key: "Tab" });
    expect(document.activeElement).toBe(discard);
    await tool.again(controls);
    expect(document.activeElement).toBe(discard);
    fireEvent.click(document.activeElement as HTMLElement);
    expect(controls.discard).toHaveBeenCalledTimes(1);
    await settle();
  });
});
