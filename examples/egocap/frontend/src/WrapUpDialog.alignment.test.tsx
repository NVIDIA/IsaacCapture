// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Whether each take has its time-aligned copy, in End of day: the Alignment column, the reason beneath a take that
 * failed or was refused, the count that a closed session cannot hide, and "Align again".
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { DayReportReply, ReportEpisode, TakeAlignment } from "./dayReportApi";
import { ALIGNMENT_FIXTURES, CALIBRATION_ALIGNMENT, DAY_REPORT_FIXTURE, PRACTICE_ALIGNMENT, UPTIME_FIXTURE } from "./dayReportTestDoubles";
import { SettingsHttpError } from "./settingsApi";
import { fakeUploadBackend } from "./uploadTestDoubles";
import { WrapUpDialog, type WrapUpBackend } from "./WrapUpDialog";

afterEach(cleanup);

const NOTE = "2 takes not aligned: their time-aligned copies are missing.";

/** The fixture day with the alignment of its six takes: aligned, failed, not needed, none, none, not needed. */
function alignedDay(states: (TakeAlignment | null)[], note: string | null = NOTE, offNote: string | null = null): DayReportReply {
  const [session] = DAY_REPORT_FIXTURE.report.sessions;
  const episodes = session.episodes.map((episode, index): ReportEpisode => ({ ...episode, alignment: states[index] ?? null }));
  const notAligned = states.filter((state) => state !== null && (state.state === "failed" || state.state === "refused")).length;
  return { ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes }], alignment: { not_aligned: notAligned, note, off_note: offNote } } };
}

const { aligned, failed, refused, waiting, not_needed: notNeeded } = ALIGNMENT_FIXTURES;
const DAY = alignedDay([aligned, failed, notNeeded, null, null, notNeeded].map((state, index) => (index === 0 ? refused : state)));

function fakeBackend(reply: DayReportReply, alignAgain: WrapUpBackend["alignAgain"] = vi.fn(async () => waiting)): WrapUpBackend {
  return {
    load: vi.fn(async () => reply),
    save: vi.fn(async () => reply),
    correct: vi.fn(async () => ({ session: "s", updated: [], missing: [], config_updated: false })),
    correctStudio: vi.fn(async () => ({ session: "s", studio: "Lab", updated: [], config_updated: false })),
    saveNotes: vi.fn(async () => UPTIME_FIXTURE),
    alignAgain,
  };
}

async function renderDay(backend: WrapUpBackend): Promise<HTMLElement> {
  render(<WrapUpDialog open onClose={vi.fn()} controlToken="tok" backend={backend} uploadBackend={fakeUploadBackend("not_set_up")} />);
  return screen.findByRole("region", { name: "Sessions" });
}

/** The Alignment cell of each take's row, as text. */
function alignmentCells(sessions: HTMLElement): (string | null)[] {
  const heads = within(sessions).getAllByRole("columnheader").map((head) => head.textContent);
  const column = heads.indexOf("Alignment");
  return within(sessions)
    .getAllByRole("row")
    .slice(1)
    .map((row) => row.querySelectorAll("td")[column]?.textContent ?? null);
}

describe("each take's alignment in End of day", () => {
  it("says each take's state in the backend's word, with the reason and the next try beneath one left without its copy", async () => {
    const sessions = await renderDay(fakeBackend(DAY));
    expect(alignmentCells(sessions)).toEqual([
      `! Refused${refused.reason}Align again`,
      `! Failed${failed.reason}${failed.note}Align again`,
      // Not a fault: the reason is on hover, not written out in every such row.
      "Not needed",
      "—",
      "—",
      "Not needed",
    ]);
    expect(within(sessions).getByText("Not needed", { selector: "tr:nth-child(3) span" }).getAttribute("title")).toBe(notNeeded.reason);
    // Before Upload, after what was wrong.
    expect(within(sessions).getAllByRole("columnheader").map((head) => head.textContent)).toEqual(["Take", "Outcome", "Time", "Task", "Operator", "What was wrong", "Alignment"]);
  });

  it("offers Align again for a take that failed or was refused and for no other", async () => {
    const sessions = await renderDay(fakeBackend(alignedDay([aligned, waiting, ALIGNMENT_FIXTURES.aligning, failed, refused, notNeeded])));
    expect(within(sessions).getAllByRole("button", { name: /^Align take \d+ again$/ }).map((button) => button.getAttribute("aria-label"))).toEqual(["Align take 3 again", "Align take 4 again"]);
  });

  it("reads Not needed for a practice take, with the backend's sentence on hover, no button and no count", async () => {
    const day = alignedDay([PRACTICE_ALIGNMENT, PRACTICE_ALIGNMENT, aligned, null, null, notNeeded], null);
    const [session] = day.report.sessions;
    const episodes = session.episodes.map((episode, index) => (index < 2 ? { ...episode, practice: true } : episode));
    const sessions = await renderDay(fakeBackend({ ...day, report: { ...day.report, sessions: [{ ...session, episodes }] } }));
    expect(alignmentCells(sessions).slice(0, 3)).toEqual(["Not needed", "Not needed", "Aligned"]);
    expect(within(sessions).getByText("Not needed", { selector: "tr:nth-child(1) span" }).getAttribute("title")).toBe(PRACTICE_ALIGNMENT.reason);
    // Not a fault and nothing to ask for: neither Align now nor Align again, and no count of takes not aligned.
    expect(within(sessions).queryByRole("button", { name: /Align take/ })).toBeNull();
    expect(within(sessions).queryByRole("status")).toBeNull();
    expect(sessions.textContent).not.toMatch(/not aligned/);
  });

  it("reads Not needed for a calibration take, with the backend's sentence on hover, no button and no count", async () => {
    // As the backend lists a calibration take, one an earlier version had refused included: not a take "not aligned".
    const sessions = await renderDay(fakeBackend(alignedDay([CALIBRATION_ALIGNMENT, aligned, notNeeded, null, null, notNeeded], null)));
    expect(alignmentCells(sessions).slice(0, 2)).toEqual(["Not needed", "Aligned"]);
    expect(within(sessions).getByText("Not needed", { selector: "tr:nth-child(1) span" }).getAttribute("title")).toBe(CALIBRATION_ALIGNMENT.reason);
    expect(within(sessions).queryByRole("button", { name: /Align take/ })).toBeNull();
    expect(within(sessions).queryByRole("status")).toBeNull();
    expect(sessions.textContent).not.toMatch(/not aligned/);
  });

  it("says how many takes are not aligned above the sessions and in the summary line of a session, in the backend's sentence", async () => {
    const sessions = await renderDay(fakeBackend(DAY));
    expect(within(sessions).getByRole("status").textContent).toBe(NOTE);
    expect(within(sessions).getByText("Bench A · 2 kept · 1 flagged · 1 quarantined · 1 rejected · 1 pending · 2 not aligned")).toBeTruthy();
  });

  it("has no Alignment column, count or button on a station that time-aligns nothing", async () => {
    const sessions = await renderDay(fakeBackend(DAY_REPORT_FIXTURE));
    expect(within(sessions).getAllByRole("columnheader").map((head) => head.textContent)).not.toContain("Alignment");
    expect(within(sessions).queryByRole("status")).toBeNull();
    expect(within(sessions).queryByRole("button", { name: /Align take/ })).toBeNull();
    expect(sessions.textContent).not.toMatch(/not aligned/);
  });

  it("says nothing above the sessions when every take that should be is aligned", async () => {
    const sessions = await renderDay(fakeBackend(alignedDay([aligned, aligned, notNeeded, null, null, notNeeded], null)));
    expect(within(sessions).queryByRole("status")).toBeNull();
    expect(sessions.textContent).not.toMatch(/not aligned/);
  });

  it("shows a state it does not know as the backend sent it", async () => {
    const sessions = await renderDay(fakeBackend(alignedDay([{ state: "parked", word: null, reason: null, note: null, again: false }], null)));
    expect(alignmentCells(sessions)[0]).toBe("parked");
  });
});

describe("a station file with no tracking latency, in End of day", () => {
  const LATENCY_NOTE = '2 takes of today read "Not needed" for want of timing evidence, and the station file sets no alignment.tracking_latency_s for pico_controller. Setting it helps only takes recorded after it is set.';

  it("says so once above the sessions, in the backend's sentence, and counts no take as not aligned", async () => {
    const day = alignedDay([aligned, notNeeded, notNeeded, null, null, null], null);
    const reply = { ...day, report: { ...day.report, alignment: { not_aligned: 0, note: null, off_note: null, latency_note: LATENCY_NOTE } } };
    const sessions = await renderDay(fakeBackend(reply));
    const said = within(sessions).getByRole("note");
    expect(said.textContent).toBe(LATENCY_NOTE);
    expect(said.className).toContain("tone-warning");
    expect(within(sessions).queryByRole("status")).toBeNull();
  });

  it("says nothing of it when the backend sends no such sentence", async () => {
    const sessions = await renderDay(fakeBackend(alignedDay([aligned, notNeeded, notNeeded, null, null, null], null)));
    expect(within(sessions).queryByRole("note")).toBeNull();
  });
});

describe("time alignment switched off, in End of day", () => {
  const OFF_NOTE = "Time alignment is switched off in Settings: 2 takes of today have no aligned copy for that reason. Aligned copies are what those who use the recordings usually want; switching it on again aligns the takes kept meanwhile.";
  const off = ALIGNMENT_FIXTURES.switched_off;

  it("says so in the backend's sentence, apart from the count of faults, and not as a warning", async () => {
    const sessions = await renderDay(fakeBackend(alignedDay([aligned, off, off, null, null, notNeeded], null, OFF_NOTE)));
    const said = within(sessions).getByRole("note");
    expect(said.textContent).toBe(OFF_NOTE);
    expect(said.className).not.toContain("tone-warning");
    // No take failed: nothing is counted as not aligned, above the sessions or in the summary line.
    expect(within(sessions).queryByRole("status")).toBeNull();
    expect(sessions.textContent).not.toMatch(/not aligned/);
  });

  it("shows such a take as switched off with the reason, unmarked, and offers Align now for it", async () => {
    const backend = fakeBackend(alignedDay([aligned, off, failed, null, null, notNeeded], null, OFF_NOTE));
    const sessions = await renderDay(backend);
    expect(alignmentCells(sessions)[1]).toBe(`Switched off${off.reason}Align now`);
    // The failed take beside it keeps its mark and its own button.
    expect(alignmentCells(sessions)[2]).toBe(`! Failed${failed.reason}${failed.note}Align again`);
    fireEvent.click(within(sessions).getByRole("button", { name: "Align take 1 now" }));
    await waitFor(() => expect(backend.alignAgain).toHaveBeenCalledWith("tok", DAY.report.sessions[0].episodes[1].episode_id));
  });

  it("says nothing of a switch while it is on", async () => {
    const sessions = await renderDay(fakeBackend(DAY));
    expect(within(sessions).queryByRole("note")).toBeNull();
  });
});

describe("Align again", () => {
  it("asks with the control token and the take's id, then reads the report again", async () => {
    const backend = fakeBackend(DAY);
    const sessions = await renderDay(backend);
    fireEvent.click(within(sessions).getByRole("button", { name: "Align take 1 again" }));
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2));
    expect(backend.alignAgain).toHaveBeenCalledTimes(1);
    expect(backend.alignAgain).toHaveBeenCalledWith("tok", DAY.report.sessions[0].episodes[1].episode_id);
  });

  it("is sent once however often it is pressed while it is on its way, and keeps focus meanwhile", async () => {
    let answer: (value: unknown) => void = () => undefined;
    const alignAgain = vi.fn(() => new Promise<unknown>((resolve) => (answer = resolve)));
    const sessions = await renderDay(fakeBackend(DAY, alignAgain));
    const button = within(sessions).getByRole("button", { name: "Align take 0 again" });
    button.focus();
    fireEvent.click(button);
    fireEvent.click(button);
    expect(alignAgain).toHaveBeenCalledTimes(1);
    expect([button.getAttribute("aria-busy"), button.hasAttribute("disabled"), document.activeElement === button]).toEqual(["true", false, true]);
    answer(waiting);
    await waitFor(() => expect(button.getAttribute("aria-busy")).toBe("false"));
  });

  it("shows the backend's sentence when it refuses, and does not read the report again", async () => {
    const refusedSentence = "This take already has its time-aligned copy.";
    const backend = fakeBackend(
      DAY,
      vi.fn(async () => {
        throw new SettingsHttpError(refusedSentence);
      }),
    );
    const sessions = await renderDay(backend);
    fireEvent.click(within(sessions).getByRole("button", { name: "Align take 1 again" }));
    expect((await within(sessions).findByRole("alert")).textContent).toBe(`Not queued: ${refusedSentence}`);
    expect(backend.load).toHaveBeenCalledTimes(1);
  });
});
