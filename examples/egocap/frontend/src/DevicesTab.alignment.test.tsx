// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Devices tab's switch for automatic time alignment: its two positions, what each means, and what it saves. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { ALIGNMENT_HELP, DevicesTab, type DevicesTabProps } from "./DevicesTab";
import { SettingsHttpError, type OperatorSettings } from "./settingsApi";
import { OPERATOR_WITH_CAMERAS_FIXTURE, TOOLS_FIXTURE } from "./settingsTestDoubles";
import { SETUP_READY } from "./setupTestDoubles";

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

/** Let the pending read settle. */
async function settle() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0);
  });
}

/** The dialog's station setup with the switch as the backend sent it. */
const setup = (operator: Partial<OperatorSettings>): DevicesTabProps["stationSetup"] => ({ kind: "loaded", value: { tools: TOOLS_FIXTURE, operator: { ...OPERATOR_WITH_CAMERAS_FIXTURE, ...operator } } });

async function renderTab(operator: Partial<OperatorSettings>, overrides: Partial<DevicesTabProps> = {}) {
  const saveAutoAlign = vi.fn(async (_on: boolean) => undefined);
  const props: DevicesTabProps = { setup: null, controlToken: "tok", loadSetup: vi.fn(async () => SETUP_READY), stationSetup: setup(operator), saveRequireCalibration: vi.fn(async () => undefined), saveAutoAlign, onOpenTool: vi.fn(), ...overrides };
  const utils = render(<DevicesTab {...props} />);
  await settle();
  return { saveAutoAlign, rerender: (next: Partial<DevicesTabProps>) => utils.rerender(<DevicesTab {...props} {...next} />) };
}

const card = () => screen.getByRole("region", { name: "Time alignment" });
const box = () => within(card()).getByRole("checkbox") as HTMLInputElement;

describe("the switch for automatic time alignment", () => {
  it("is on as the backend sends it by default, and says what on means", async () => {
    await renderTab({ auto_align: true, auto_align_available: true });
    expect(within(card()).getByLabelText("Time-align kept takes automatically")).toBe(box());
    expect(box().checked).toBe(true);
    expect(within(card()).getByText(ALIGNMENT_HELP.on)).toBeTruthy();
    expect(within(card()).queryByText(ALIGNMENT_HELP.off)).toBeNull();
    expect(within(card()).queryByText(ALIGNMENT_HELP.unavailable)).toBeNull();
  });

  it("says, switched off, that takes get no aligned copy, that those are what users of the recordings want, and how to get them", async () => {
    await renderTab({ auto_align: false, auto_align_available: true });
    expect(box().checked).toBe(false);
    const help = within(card()).getByText(ALIGNMENT_HELP.off);
    expect(help.className).toContain("tone-warning");
    expect(ALIGNMENT_HELP.off).toMatch(/no take is aligned by itself/);
    expect(ALIGNMENT_HELP.off).toMatch(/what those who use the recordings usually want/);
    expect(ALIGNMENT_HELP.off).toMatch(/Switching this on again aligns the takes kept meanwhile/);
    expect(box().getAttribute("aria-describedby")).toBe(help.id);
  });

  it("saves the new position, shows it meanwhile, and shows the saved one once the dialog carries it", async () => {
    const { saveAutoAlign, rerender } = await renderTab({ auto_align: true, auto_align_available: true });
    fireEvent.click(box());
    expect(saveAutoAlign).toHaveBeenCalledTimes(1);
    expect(saveAutoAlign).toHaveBeenCalledWith(false);
    expect(box().checked).toBe(false);
    rerender({ stationSetup: setup({ auto_align: false, auto_align_available: true }) });
    await settle();
    expect(box().checked).toBe(false);
    expect(within(card()).getByText(ALIGNMENT_HELP.off)).toBeTruthy();
  });

  it("goes back to the saved position and says why when the backend refuses", async () => {
    const saveAutoAlign = vi.fn(async () => {
      throw new SettingsHttpError("control token rejected");
    });
    await renderTab({ auto_align: true, auto_align_available: true }, { saveAutoAlign });
    fireEvent.click(box());
    await settle();
    expect(box().checked).toBe(true);
    expect(within(card()).getByText("Not saved: control token rejected")).toBeTruthy();
  });

  it("cannot be changed without the control token", async () => {
    await renderTab({ auto_align: true, auto_align_available: true }, { controlToken: null });
    expect(box().disabled).toBe(true);
  });

  it("says so at a station that aligns nothing, and is not drawn for a backend that has no such switch", async () => {
    await renderTab({ auto_align: true, auto_align_available: false });
    expect(within(card()).getByText(ALIGNMENT_HELP.unavailable)).toBeTruthy();
    cleanup();
    await renderTab({ auto_align: undefined, auto_align_available: undefined });
    expect(screen.queryByRole("region", { name: "Time alignment" })).toBeNull();
  });
});
