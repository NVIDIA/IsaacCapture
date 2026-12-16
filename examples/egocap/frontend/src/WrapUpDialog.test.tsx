// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The end-of-day dialog: the day's takes and their outcomes, the station's time and notes, correcting a task or
 * a studio, saving, and upload's part of the day. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { CorrectionRefused, type CorrectionReply, type DayReportReply, type StudioCorrectionReply } from "./dayReportApi";
import { DAY_REPORT_FIXTURE, UPTIME_FIXTURE } from "./dayReportTestDoubles";
import type { PendingTakeControls } from "./PendingTakesCard";
import {
  CAMERA_SLOW,
  CAMERA_STOPPED,
  DROP_WARNINGS,
  GLOVE_FROZEN,
  HEADSET_FROZEN,
  INTEGRITY_KEPT,
  INTEGRITY_NOTE,
  MISPLACED,
  MISPLACED_NOTE,
  NOT_KNOWN_YET,
  ONLY_DISCARD,
  RECOVER_RUNS_CHECKS,
  SESSION,
  earlierTake,
  misplacedTake,
  pendingTake,
  rejectedDataTake,
  takeResult,
} from "./recordingTestDoubles";
import type { RecordingCommandResult } from "./recordingTypes";
import { SettingsHttpError } from "./settingsApi";
import { UploadHttpError } from "./uploadApi";
import { ENDED_SENTENCE, fakeUploadBackend, uploadAnswer } from "./uploadTestDoubles";
import { WrapUpDialog, type WrapUpBackend, type WrapUpDialogProps } from "./WrapUpDialog";

afterEach(cleanup);

/** A backend that answers with `reply` and, like the real one, with the notes it was last given. */
function fakeBackend(reply: DayReportReply | Error = DAY_REPORT_FIXTURE): WrapUpBackend {
  let notes = reply instanceof Error ? "" : reply.uptime.notes;
  return {
    load: vi.fn(async () => {
      if (reply instanceof Error) throw reply;
      return { ...reply, uptime: { ...reply.uptime, notes } };
    }),
    save: vi.fn(async () => ({ ...DAY_REPORT_FIXTURE, saved: { report: "bench_a_2026-03-09_report.json", activity_log: "bench_a_2026-03-09_activity.json" } })),
    correct: vi.fn(async () => ({ session: "s", updated: ["episode_0", "episode_1"], missing: ["episode_2"], config_updated: true })),
    correctStudio: vi.fn(async () => ({ session: "s", studio: "Living_room", updated: ["episode_0", "episode_1", "episode_2"], config_updated: true })),
    saveNotes: vi.fn(async (_token: string, _station: string, next: string) => {
      notes = next;
      return { ...UPTIME_FIXTURE, notes };
    }),
    alignAgain: vi.fn(async () => ({})),
  };
}

function renderDialog(overrides: Partial<WrapUpDialogProps> = {}, backend = fakeBackend()) {
  // A station where upload is not set up, unless a test is about upload.
  const uploadBackend = fakeUploadBackend("not_set_up");
  const props: WrapUpDialogProps = { open: true, onClose: vi.fn(), controlToken: "tok", backend, uploadBackend, ...overrides };
  render(<WrapUpDialog {...props} />);
  return { props, backend, uploadBackend };
}

const region = (name: string) => screen.findByRole("region", { name });
const notesField = (card: HTMLElement) => within(card).getByLabelText("Notes") as HTMLTextAreaElement;

const TWO_STUDIOS = "The takes in session_nothing_kept carry more than one studio (Larder, Pantry). If a studio correction was interrupted, correct the studio again.";

describe("WrapUpDialog", () => {
  it("renders nothing while closed and does not fetch", () => {
    const { backend } = renderDialog({ open: false });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(backend.load).not.toHaveBeenCalled();
  });

  it("asks for the control token instead of the report without it", () => {
    const { backend } = renderDialog({ controlToken: null });
    expect(screen.getByText("Enter the control token in the recording panel to see the day's report.")).toBeTruthy();
    expect(backend.load).not.toHaveBeenCalled();
  });

  it("shows today for the station in use, with nothing to choose a day or a station by", async () => {
    const { backend } = renderDialog();
    await region("Takes");
    expect(backend.load).toHaveBeenCalledWith("tok", expect.any(AbortSignal));
    expect(screen.getByRole("heading", { name: "End of day — Bench A, 2026-03-09" })).toBeTruthy();
    const body = document.querySelector(".settings-content-body") as HTMLElement;
    expect(Array.from(body.children).map((part) => part.getAttribute("aria-label") ?? part.textContent)).toEqual(["Upload", "Takes", "Station time", "Sessions", "Save reportThe report is saved on this station. The report itself is never uploaded."]);
    expect(body.querySelector('input[type="date"], input[type="checkbox"]')).toBeNull();
  });

  it("shows the day's takes by outcome, each kind counted on its own with what it means", async () => {
    renderDialog();
    const takes = await region("Takes");
    expect(within(takes).getByText("6 takes, 1h 02m recorded.")).toBeTruthy();
    const tiles = within(takes).getAllByRole("listitem");
    expect(tiles.map((tile) => tile.textContent)).toEqual([
      "2Kept1h 02m",
      "1Flagged0m 08skept, marked bad",
      "1Quarantined0m 06sset aside",
      "1Rejected0m 03snot saved",
      "0Discarded0m 00sby the operator",
      "1Pending0m 04sneeds a decision",
    ]);
    // Each kind has its own drawn mark, so a tile is not told from its neighbour by colour alone.
    expect(tiles.map((tile) => tile.querySelector(".outcome-mark")?.className.replace("outcome-mark outcome-mark--", ""))).toEqual([
      "kept",
      "flagged",
      "quarantined",
      "rejected",
      "discarded",
      "pending",
    ]);
    expect(tiles.every((tile) => tile.querySelector("svg.outcome-icon") !== null)).toBe(true);
  });

  it("lists each session's takes with their real outcome, time, task and the backend's own sentence of what was wrong", async () => {
    renderDialog();
    const sessions = await region("Sessions");
    expect(within(sessions).getByText("08:15 · session_20260309-081500_abc123")).toBeTruthy();
    expect(within(sessions).getByText("Bench A · 2 kept · 1 flagged · 1 quarantined · 1 rejected · 1 pending")).toBeTruthy();
    const rows = within(sessions).getAllByRole("row").slice(1).map((row) => Array.from(row.querySelectorAll("td")).map((cell) => cell.textContent));
    expect(rows).toEqual([
      ["0", "Kept", "60:00", "Pour water.", "alex", "—"],
      ["1", "Kept", "2:05", "Pour water.", "alex", "—"],
      ["2", "Flagged", "0:08", "Pour water.", "alex", HEADSET_FROZEN],
      ["3", "Rejected, media removed", "0:03", "Pour water.", "alex", `${CAMERA_SLOW}2 warningsWarning: ${DROP_WARNINGS[0]}Warning: ${DROP_WARNINGS[1]}`],
      // An interrupted take's reason is the recorder's note; it is said once, not again as an issue.
      ["4", "Pending", "0:04", "Pour water.", "alex", CAMERA_STOPPED],
      ["5", "Quarantined", "0:06", "Pour water.", "alex", GLOVE_FROZEN],
    ]);
    // A quarantined take keeps its number in the session, so it does not bring the "Recorded under" column.
    expect(within(sessions).getAllByRole("columnheader").map((head) => head.textContent)).toEqual(["Take", "Outcome", "Time", "Task", "Operator", "What was wrong"]);
  });

  it("marks each take's outcome with its own drawn mark as well as its word", async () => {
    renderDialog();
    const sessions = await region("Sessions");
    const marks = within(sessions).getAllByRole("row").slice(1).map((row) => row.querySelector("td .outcome-mark")?.className.replace("outcome-mark outcome-mark--", ""));
    expect(marks).toEqual(["kept", "kept", "flagged", "rejected", "pending", "quarantined"]);
  });

  it("tells a rejected take whose data was kept from one whose media was removed, and says neither when the backend did not", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const rejected = session.episodes[3];
    const kinds = { ...session, episodes: [rejected, { ...rejected, index: 6, episode_id: `${SESSION}/episode_6`, location: `${SESSION}/episode_6`, media_removed: false }, { ...rejected, index: 7, episode_id: `${SESSION}/episode_7`, location: `${SESSION}/episode_7`, media_removed: null }] };
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [kinds] } }));
    const sessions = await region("Sessions");
    expect(within(sessions).getAllByRole("row").slice(1).map((row) => row.querySelectorAll("td")[1].textContent)).toEqual(["Rejected, media removed", "Rejected, data kept", "Rejected"]);
  });

  it("shows a take whose outcome it does not know as unknown with the backend's word, and counts it apart", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const tally = { ...session.by_disposition, kept: { count: 1, seconds: 3_600 }, archived: { count: 1, seconds: 125 } };
    const odd = { ...session, by_disposition: tally, episodes: [session.episodes[0], { ...session.episodes[1], disposition: "archived" }] };
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, totals: { ...DAY_REPORT_FIXTURE.report.totals, episodes: 2, seconds: 3_725, by_disposition: tally }, sessions: [odd] } }));
    const tiles = within(await region("Takes")).getAllByRole("listitem");
    expect(tiles[0].textContent).toBe("1Kept1h 00m");
    expect(tiles[tiles.length - 1].textContent).toBe("1Unknown (archived)2m 05snot recognised by this page");
    const sessions = await region("Sessions");
    const cell = within(sessions).getAllByRole("row")[2].querySelectorAll("td")[1];
    expect(cell.textContent).toBe("Unknown (archived)");
    expect(cell.querySelector(".outcome-mark")?.className).toBe("outcome-mark outcome-mark--unknown");
    expect(within(sessions).getByText(/1 kept · .*1 Unknown \(archived\)/)).toBeTruthy();
  });

  it("shows a report of a backend that counts no quarantined takes, rather than failing on the missing count", async () => {
    const { quarantined: _none, ...older } = DAY_REPORT_FIXTURE.report.totals.by_disposition;
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, totals: { ...DAY_REPORT_FIXTURE.report.totals, by_disposition: older } } }));
    const tiles = within(await region("Takes")).getAllByRole("listitem");
    expect(tiles[2].textContent).toBe("0Quarantined0m 00sset aside");
  });

  it("labels a recorder note on a kept take as a note, so it does not read as what was wrong with it", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const note = "Finishing the take failed part-way; see the backend log.";
    const recovered = { ...session.episodes[0], issues: [note] };
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: [recovered] }] } }));
    const sessions = await region("Sessions");
    expect(within(sessions).getAllByRole("row")[1].querySelectorAll("td")[5].textContent).toBe(`Recorder note: ${note}`);
  });

  it("writes out every reason of a take in its row, and puts only its warnings behind a disclosure", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const glove = "The right glove did not move for 2.0 s (limit 1 s). Check the glove's battery and connection.";
    const flagged = { ...session.episodes[2], reasons: [GLOVE_FROZEN, glove], warnings: [DROP_WARNINGS[0]] };
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: [flagged] }] } }));
    const sessions = await region("Sessions");
    const cell = within(sessions).getAllByRole("row")[1].querySelectorAll("td")[5];
    expect(Array.from(cell.querySelectorAll(".wrap-up-finding")).map((line) => line.textContent)).toEqual([GLOVE_FROZEN, glove]);
    const more = cell.querySelector("details") as HTMLDetailsElement;
    expect(more.querySelector("summary")?.textContent).toBe("1 warning");
    expect(Array.from(more.querySelectorAll("li")).map((line) => line.textContent)).toEqual([`Warning: ${DROP_WARNINGS[0]}`]);
  });

  it("shows both sentences of an interrupted take whose one fault the recorder noted twice", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const encoder = "A video encoder did not confirm that it finished this take's video, so the take was not saved. Discard the take; that also stops the encoder.";
    const pending = { ...session.episodes[4], reasons: [CAMERA_STOPPED, encoder], issues: [CAMERA_STOPPED, encoder] };
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: [pending] }] } }));
    const sessions = await region("Sessions");
    const cell = within(sessions).getAllByRole("row")[1].querySelectorAll("td")[5];
    expect(Array.from(cell.querySelectorAll(".wrap-up-finding")).map((line) => line.textContent)).toEqual([CAMERA_STOPPED, encoder]);
    expect(cell.querySelector("details")).toBeNull();
  });

  it("opens the latest session and leaves the earlier ones collapsed", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const twoSessions = { ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, session_id: "session_morning" }, session] } };
    renderDialog({}, fakeBackend(twoSessions));
    const sessions = await region("Sessions");
    expect(Array.from(sessions.querySelectorAll<HTMLDetailsElement>("details.wrap-up-session")).map((details) => details.open)).toEqual([false, true]);
  });

  it("says when nothing was recorded today", async () => {
    const empty: DayReportReply = {
      ...DAY_REPORT_FIXTURE,
      report: { ...DAY_REPORT_FIXTURE.report, sessions: [], totals: { ...DAY_REPORT_FIXTURE.report.totals, episodes: 0, seconds: 0 } },
      uptime: { ...UPTIME_FIXTURE, state: "ready", reason: null, active_seconds: 0, down_seconds: 0, blockers: [], notes: "" },
    };
    renderDialog({}, fakeBackend(empty));
    const time = await region("Station time");
    expect(screen.getByText("0 takes, 0m 00s recorded.")).toBeTruthy();
    expect(screen.getByText("Nothing was recorded today.")).toBeTruthy();
    expect(within(time).getByText("No take yet today.")).toBeTruthy();
    expect(within(time).queryByRole("list")).toBeNull();
    expect(within(time).queryByText("✓ Saved")).toBeNull();
  });

  it("counts a single take in the singular", async () => {
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, totals: { ...DAY_REPORT_FIXTURE.report.totals, episodes: 1 } } }));
    expect(within(await region("Takes")).getByText("1 take, 1h 02m recorded.")).toBeTruthy();
  });

  it("shows the report a newer read brought, not an older one that answers late", async () => {
    const pending: Array<(reply: DayReportReply) => void> = [];
    const backend = fakeBackend();
    backend.load = vi.fn(() => new Promise<DayReportReply>((resolve) => pending.push(resolve)));
    const props: WrapUpDialogProps = { open: true, onClose: vi.fn(), controlToken: "tok", backend };
    const { rerender } = render(<WrapUpDialog {...props} />);
    rerender(<WrapUpDialog {...props} controlToken="tok2" />);
    expect(pending).toHaveLength(2);
    await act(async () => pending[1]({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, station: "Cart B" } }));
    await act(async () => pending[0](DAY_REPORT_FIXTURE)); // the first read answers late
    expect(screen.getByRole("heading", { name: "End of day — Cart B, 2026-03-09" })).toBeTruthy();
  });

  it("takes no answer once it is closed", async () => {
    const pending: Array<(reason: Error) => void> = [];
    const backend = fakeBackend();
    backend.load = vi.fn(() => new Promise<DayReportReply>((_resolve, reject) => pending.push(reject)));
    const props: WrapUpDialogProps = { open: true, onClose: vi.fn(), controlToken: "tok", backend };
    const { rerender } = render(<WrapUpDialog {...props} />);
    rerender(<WrapUpDialog {...props} open={false} />);
    rerender(<WrapUpDialog {...props} />);
    await act(async () => pending[0](new SettingsHttpError("offline")));
    // The reopened dialog is waiting for its own read: the abandoned one's failure is not shown.
    expect(screen.getByText("Loading…")).toBeTruthy();
    expect(screen.queryByText(/The report is unavailable/)).toBeNull();
  });

  it("shows a take being recorded now", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const live: DayReportReply = {
      ...DAY_REPORT_FIXTURE,
      report: {
        ...DAY_REPORT_FIXTURE.report,
        totals: { ...DAY_REPORT_FIXTURE.report.totals, by_disposition: { ...DAY_REPORT_FIXTURE.report.totals.by_disposition, recording: { count: 1, seconds: 0 } } },
        sessions: [{ ...session, episodes: [{ ...session.episodes[4], disposition: "recording" }] }],
      },
    };
    renderDialog({}, fakeBackend(live));
    const takes = await region("Takes");
    expect(within(takes).getAllByRole("listitem").pop()?.textContent).toBe("1Recording0m 00s");
  });

  it("says why the report is unavailable, and closes on Escape and the Close button", async () => {
    const { props } = renderDialog({}, fakeBackend(new SettingsHttpError("control token rejected")));
    expect(await screen.findByText("The report is unavailable: control token rejected")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(props.onClose).toHaveBeenCalledTimes(2);
  });
});

describe("station time in the end-of-day dialog", () => {
  it("shows the active and down time in one line and each blocker with its clock times", async () => {
    renderDialog();
    const time = await region("Station time");
    expect(within(time).getByText("Active 2h 05m · Down 17m")).toBeTruthy();
    expect(within(within(time).getByRole("list", { name: "Blockers" })).getAllByRole("listitem").map((line) => line.textContent)).toEqual([
      "11:02–11:14 · 12m 00s · Left wrist: cam_left: no recent frame",
      "14:05–now · 5m 00s · Left wrist: cam_left: no recent frame",
    ]);
    // The station's state is the backend's own: nothing here sets it.
    expect(within(time).getAllByRole("button").map((button) => button.textContent)).toEqual(["Save notes"]);
  });

  it("shows zero active and down time, not that there is no take, once the report counts one", async () => {
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, uptime: { ...UPTIME_FIXTURE, state: "ready", reason: null, active_seconds: 0, down_seconds: 0, blockers: [] } }));
    const time = await region("Station time");
    expect(screen.getByText("6 takes, 1h 02m recorded.")).toBeTruthy();
    expect(within(time).getByText("Active 0m · Down 0m")).toBeTruthy();
    expect(within(time).queryByText("No take yet today.")).toBeNull();
  });

  it("shows the totals without a list when nothing blocked the station", async () => {
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, uptime: { ...UPTIME_FIXTURE, down_seconds: 0, blockers: [] } }));
    const time = await region("Station time");
    expect(within(time).getByText("Active 2h 05m · Down 0m")).toBeTruthy();
    expect(within(time).queryByRole("list")).toBeNull();
  });

  it("saves the operator's notes and reads the report again", async () => {
    const { backend } = renderDialog();
    const time = await region("Station time");
    const notes = notesField(time);
    expect(notes.value).toBe("left glove battery");
    expect(notes.maxLength).toBe(4000);
    const save = within(time).getByRole("button", { name: "Save notes" }) as HTMLButtonElement;
    expect(save.disabled).toBe(true);
    expect(within(time).getByText("✓ Saved")).toBeTruthy();
    fireEvent.change(notes, { target: { value: "left glove battery; replaced at 14:10" } });
    expect(within(time).queryByText("✓ Saved")).toBeNull();
    fireEvent.click(save);
    await waitFor(() => expect(backend.saveNotes).toHaveBeenCalledWith("tok", "Bench A", "left glove battery; replaced at 14:10"));
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2)); // the report is read again
    expect(notes.value).toBe("left glove battery; replaced at 14:10");
    expect(await within(time).findByText("✓ Saved")).toBeTruthy();
    expect(save.disabled).toBe(true);
  });

  it("keeps what the operator is typing when the report is read again", async () => {
    const { backend } = renderDialog();
    const time = await region("Station time");
    fireEvent.change(notesField(time), { target: { value: "typing…" } });
    const sessions = screen.getByRole("region", { name: "Sessions" });
    fireEvent.change(within(sessions).getByLabelText("Takes to correct"), { target: { value: "0" } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Wash the cup." } });
    fireEvent.click(within(sessions).getByRole("button", { name: "Correct" }));
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2));
    await within(sessions).findByText(/^Corrected/);
    expect(notesField(time).value).toBe("typing…");
    expect((within(time).getByRole("button", { name: "Save notes" }) as HTMLButtonElement).disabled).toBe(false);
  });

  it("keeps the report, the notes being typed and the correction's outcome when the report cannot be read again", async () => {
    const backend = fakeBackend();
    const load = vi.mocked(backend.load);
    renderDialog({}, backend);
    const time = await region("Station time");
    fireEvent.change(notesField(time), { target: { value: "typing…" } });
    load.mockRejectedValueOnce(new SettingsHttpError("backend restarting"));
    const sessions = screen.getByRole("region", { name: "Sessions" });
    fireEvent.change(within(sessions).getByLabelText("Takes to correct"), { target: { value: "0" } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Wash the cup." } });
    fireEvent.click(within(sessions).getByRole("button", { name: "Correct" }));
    expect(await screen.findByText(/The report could not be read again, so it is shown as last read: backend restarting/)).toBeTruthy();
    expect(screen.queryByText(/The report is unavailable/)).toBeNull();
    expect(within(sessions).getByText(/^Corrected episode_0, episode_1/)).toBeTruthy();
    expect(notesField(time).value).toBe("typing…");
    expect(screen.getByRole("region", { name: "Takes" })).toBeTruthy();
    // Reading again is offered, and a read that answers takes the notice away without touching the draft.
    fireEvent.click(screen.getByRole("button", { name: "Read again" }));
    await waitFor(() => expect(screen.queryByText(/could not be read again/)).toBeNull());
    expect(load).toHaveBeenCalledTimes(3);
    expect(notesField(time).value).toBe("typing…");
  });

  it("keeps the saved notes on screen when the report cannot be read again after saving them", async () => {
    const backend = fakeBackend();
    renderDialog({}, backend);
    const time = await region("Station time");
    vi.mocked(backend.load).mockRejectedValueOnce(new SettingsHttpError("backend restarting"));
    fireEvent.change(notesField(time), { target: { value: "replaced the glove" } });
    fireEvent.click(within(time).getByRole("button", { name: "Save notes" }));
    expect(await screen.findByText(/The report could not be read again/)).toBeTruthy();
    expect(notesField(time).value).toBe("replaced the glove");
    expect(within(time).getByText("✓ Saved")).toBeTruthy();
  });

  it("leaves the notes and their button able to hold focus while a save is on its way, and sends it once", async () => {
    const backend = fakeBackend();
    let finish: (uptime: typeof UPTIME_FIXTURE) => void = () => undefined;
    backend.saveNotes = vi.fn(() => new Promise<typeof UPTIME_FIXTURE>((resolve) => (finish = resolve)));
    renderDialog({}, backend);
    const time = await region("Station time");
    const notes = notesField(time);
    fireEvent.change(notes, { target: { value: "replaced the glove" } });
    const save = within(time).getByRole("button", { name: "Save notes" }) as HTMLButtonElement;
    fireEvent.click(save);
    expect(save.textContent).toBe("Saving…");
    // A disabled control gives up keyboard focus, leaving the operator outside the notes they are saving.
    expect([notes.disabled, notes.readOnly, save.disabled]).toEqual([false, true, false]);
    fireEvent.click(save);
    expect(backend.saveNotes).toHaveBeenCalledTimes(1);
    await act(async () => finish({ ...UPTIME_FIXTURE, notes: "replaced the glove" }));
    expect(notes.readOnly).toBe(false);
  });

  it("shows why the notes were not saved and keeps them", async () => {
    const backend = fakeBackend();
    backend.saveNotes = vi.fn(async () => {
      throw new SettingsHttpError("notes may be at most 4000 characters");
    });
    renderDialog({}, backend);
    const time = await region("Station time");
    fireEvent.change(notesField(time), { target: { value: "too long" } });
    fireEvent.click(within(time).getByRole("button", { name: "Save notes" }));
    expect(await within(time).findByText("Not saved: notes may be at most 4000 characters")).toBeTruthy();
    expect(notesField(time).value).toBe("too long");
  });

  it("saves notes for the station they were typed for, even after the report was read again for another", async () => {
    const backend = fakeBackend();
    renderDialog({}, backend);
    const time = await region("Station time");
    fireEvent.change(notesField(time), { target: { value: "left glove swapped" } });
    // The station in use changes, and a correction has the report read again: it is Cart B's now.
    vi.mocked(backend.load).mockResolvedValue({ ...DAY_REPORT_FIXTURE, station_in_use: "Cart B", uptime: { ...UPTIME_FIXTURE, station: "Cart B", notes: "" } });
    const sessions = screen.getByRole("region", { name: "Sessions" });
    fireEvent.change(within(sessions).getByLabelText("Takes to correct"), { target: { value: "0" } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Wash the cup." } });
    fireEvent.click(within(sessions).getByRole("button", { name: "Correct" }));
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2));
    await within(sessions).findByText(/^Corrected/);
    fireEvent.click(within(time).getByRole("button", { name: "Save notes" }));
    await waitFor(() => expect(backend.saveNotes).toHaveBeenCalledWith("tok", "Bench A", "left glove swapped"));
  });

  it("keeps a draft with the station it was begun for when it is typed back to another station's saved notes", async () => {
    const backend = fakeBackend();
    renderDialog({}, backend);
    const time = await region("Station time");
    fireEvent.change(notesField(time), { target: { value: "left glove swapped" } });
    // The report is read again and is Cart B's, whose notes are empty.
    vi.mocked(backend.load).mockResolvedValue({ ...DAY_REPORT_FIXTURE, station_in_use: "Cart B", uptime: { ...UPTIME_FIXTURE, station: "Cart B", notes: "" } });
    const sessions = screen.getByRole("region", { name: "Sessions" });
    fireEvent.change(within(sessions).getByLabelText("Takes to correct"), { target: { value: "0" } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Wash the cup." } });
    fireEvent.click(within(sessions).getByRole("button", { name: "Correct" }));
    await within(sessions).findByText(/^Corrected/);
    // Emptying the field matches Cart B's notes, but the draft is Bench A's: it stays unsaved and stays Bench A's.
    fireEvent.change(notesField(time), { target: { value: "" } });
    expect((within(time).getByRole("button", { name: "Save notes" }) as HTMLButtonElement).disabled).toBe(false);
    fireEvent.change(notesField(time), { target: { value: "x" } });
    fireEvent.click(within(time).getByRole("button", { name: "Save notes" }));
    await waitFor(() => expect(backend.saveNotes).toHaveBeenCalledWith("tok", "Bench A", "x"));
  });

  it("says the station in use changed when the notes are refused for that, keeps them, and saves them after a reload", async () => {
    const backend = fakeBackend();
    const saveNotes = vi.mocked(backend.saveNotes);
    saveNotes.mockRejectedValueOnce(new SettingsHttpError("the station in use changed; reload the report", 409));
    renderDialog({}, backend);
    const time = await region("Station time");
    fireEvent.change(notesField(time), { target: { value: "left glove swapped" } });
    fireEvent.click(within(time).getByRole("button", { name: "Save notes" }));
    const refusal = await within(time).findByRole("alert");
    expect(refusal.textContent).toBe("The station in use changed; reload the report. Reload");
    expect(within(time).queryByText(/^Not saved/)).toBeNull();
    expect(saveNotes).toHaveBeenLastCalledWith("tok", "Bench A", "left glove swapped");
    expect(notesField(time).value).toBe("left glove swapped");
    // Reloading reads the report of the station now in use; the draft stays and is then saved for that station.
    vi.mocked(backend.load).mockResolvedValue({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, station: "Cart B" }, station_in_use: "Cart B", uptime: { ...UPTIME_FIXTURE, station: "Cart B", notes: "" } });
    fireEvent.click(within(refusal).getByRole("button", { name: "Reload" }));
    expect(await screen.findByRole("heading", { name: "End of day — Cart B, 2026-03-09" })).toBeTruthy();
    expect(within(time).queryByRole("alert")).toBeNull();
    expect(notesField(time).value).toBe("left glove swapped");
    fireEvent.click(within(time).getByRole("button", { name: "Save notes" }));
    await waitFor(() => expect(saveNotes).toHaveBeenLastCalledWith("tok", "Cart B", "left glove swapped"));
  });

  it("closes on Escape in the notes while nothing is unsaved, also after typing back to what is saved", async () => {
    const { props } = renderDialog();
    const notes = notesField(await region("Station time"));
    fireEvent.keyDown(notes, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
    fireEvent.change(notes, { target: { value: "left glove battery; replaced" } });
    fireEvent.change(notes, { target: { value: "left glove battery" } });
    fireEvent.keyDown(notes, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(2);
    expect(screen.queryByText("Discard unsaved changes?")).toBeNull();
  });
});

describe("closing the end-of-day dialog over something unsaved", () => {
  const question = () => screen.queryByRole("group", { name: "Discard unsaved changes?" });
  const backdrop = () => document.querySelector(".settings-backdrop") as HTMLElement;
  /** The dialog with notes typed but not saved. */
  async function withUnsavedNotes() {
    const rendered = renderDialog();
    const notes = notesField(await region("Station time"));
    fireEvent.change(notes, { target: { value: "left glove battery; replaced" } });
    return { ...rendered, notes };
  }

  it("asks instead of closing on Escape from any control, on the backdrop and on Close", async () => {
    const { props, notes } = await withUnsavedNotes();
    const asks: Array<() => void> = [
      () => fireEvent.keyDown(notes, { key: "Escape" }),
      () => fireEvent.keyDown(screen.getByRole("button", { name: "Save report" }), { key: "Escape" }),
      () => fireEvent.click(backdrop()),
      () => fireEvent.click(screen.getByRole("button", { name: "Close" })),
    ];
    for (const ask of asks) {
      ask();
      expect(question()?.textContent).toBe("Discard unsaved changes?DiscardKeep editing");
      // The question stands in for Close until it is answered.
      expect(screen.queryByRole("button", { name: "Close" })).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
      expect(question()).toBeNull();
    }
    expect(props.onClose).not.toHaveBeenCalled();
    expect(notes.value).toBe("left glove battery; replaced");
  });

  it("closes once the operator says to discard", async () => {
    const { props } = await withUnsavedNotes();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    fireEvent.click(screen.getByRole("button", { name: "Discard" }));
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("never discards on Escape: a second one takes the question away, and the backdrop leaves it", async () => {
    const { props, notes } = await withUnsavedNotes();
    fireEvent.keyDown(notes, { key: "Escape" });
    fireEvent.click(backdrop());
    expect(question()).not.toBeNull();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).toBeNull();
    expect(props.onClose).not.toHaveBeenCalled();
  });

  it("puts focus on Keep editing, then back where the operator was, or on Close when that is gone", async () => {
    const { notes } = await withUnsavedNotes();
    notes.focus();
    fireEvent.keyDown(notes, { key: "Escape" });
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Keep editing" }));
    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    expect(document.activeElement).toBe(notes);
    // Close itself gives way to the question, so it cannot take focus back as the same element.
    const close = screen.getByRole("button", { name: "Close" });
    close.focus();
    fireEvent.click(close);
    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close" }));
  });

  it("asks over a half-typed correction too, and no longer once it is cleared or applied", async () => {
    const { props } = renderDialog();
    const sessions = await region("Sessions");
    const takes = within(sessions).getByLabelText("Takes to correct");
    fireEvent.change(takes, { target: { value: "2-" } });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    fireEvent.change(takes, { target: { value: "" } });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
    fireEvent.change(takes, { target: { value: "2" } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Wash the cup." } });
    fireEvent.click(within(sessions).getByRole("button", { name: "Correct" }));
    await within(sessions).findByText(/^Corrected/);
    // The form reports that it holds nothing typed in an effect, which may run after the text is on screen.
    await act(async () => {});
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(props.onClose).toHaveBeenCalledTimes(2);
  });

  it("closes without asking once the notes are saved", async () => {
    const { props } = await withUnsavedNotes();
    const time = screen.getByRole("region", { name: "Station time" });
    fireEvent.click(within(time).getByRole("button", { name: "Save notes" }));
    await within(time).findByText("✓ Saved");
    fireEvent.click(backdrop());
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });
});

describe("correcting a task", () => {
  it("corrects the task of a range of takes, says what changed, and reads the report again", async () => {
    const { backend } = renderDialog();
    const sessions = await region("Sessions");
    const correct = within(sessions).getByRole("button", { name: "Correct" }) as HTMLButtonElement;
    expect(correct.disabled).toBe(true);
    fireEvent.change(within(sessions).getByLabelText("Takes to correct"), { target: { value: " 0-2 " } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Place the cup on the shelf." } });
    fireEvent.click(correct);
    expect(await within(sessions).findByText("Corrected episode_0, episode_1. Not found: episode_2.")).toBeTruthy();
    // Nothing but the session, the takes and the task is sent.
    expect(backend.correct).toHaveBeenCalledWith("tok", { session: "session_20260309-081500_abc123", episodes: "0-2", task: "Place the cup on the shelf." });
    expect((within(sessions).getByLabelText("Takes to correct") as HTMLInputElement).value).toBe("");
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2));
  });

  it("offers nothing but the takes and the task to correct in a session recorded in one place", async () => {
    renderDialog();
    const form = (await region("Sessions")).querySelector(".wrap-up-correction") as HTMLElement;
    expect(Array.from(form.querySelectorAll("input, select, textarea")).map((control) => control.getAttribute("aria-label"))).toEqual(["Takes to correct", "Correct task"]);
    expect(within(await region("Sessions")).getAllByRole("columnheader").map((head) => head.textContent)).toEqual(["Take", "Outcome", "Time", "Task", "Operator", "What was wrong"]);
  });

  it("shows the backend's reason for a refused correction and keeps what was typed", async () => {
    const backend = fakeBackend();
    backend.correct = vi.fn(async () => {
      throw new SettingsHttpError("this session is still open for recording; start a new batch first");
    });
    renderDialog({}, backend);
    const sessions = await region("Sessions");
    fireEvent.change(within(sessions).getByLabelText("Takes to correct"), { target: { value: "0" } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Wash the cup." } });
    fireEvent.click(within(sessions).getByRole("button", { name: "Correct" }));
    expect(await within(sessions).findByText("Not corrected: this session is still open for recording; start a new batch first")).toBeTruthy();
    expect((within(sessions).getByLabelText("Correct task") as HTMLInputElement).value).toBe("Wash the cup.");
  });

  it("reads the report again after a task correction that failed and left a take changed, and not after a plain refusal", async () => {
    const backend = fakeBackend();
    const stuck = "the labels could not all be written, and episode_0 could not be put back: it carries the new task now, and the rest what they said before";
    const whole = "episode_1 cannot be rewritten (its folder is read-only), so nothing was changed";
    // The first correction fails part-way and leaves a take; the second is refused before anything is written.
    backend.correct = vi
      .fn<WrapUpBackend["correct"]>()
      .mockRejectedValueOnce(new CorrectionRefused(stuck, ["episode_0"]))
      .mockRejectedValue(new CorrectionRefused(whole, []));
    renderDialog({}, backend);
    const sessions = await region("Sessions");
    expect(backend.load).toHaveBeenCalledTimes(1);
    fireEvent.change(within(sessions).getByLabelText("Takes to correct"), { target: { value: "0-2" } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Wash the cup." } });
    fireEvent.click(within(sessions).getByRole("button", { name: "Correct" }));
    expect(await within(sessions).findByText(`Not corrected: ${stuck}`)).toBeTruthy();
    // The table shows what the recording holds now, which is no longer what it showed.
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2));
    expect((within(sessions).getByLabelText("Correct task") as HTMLInputElement).value).toBe("Wash the cup.");
    fireEvent.click(within(sessions).getByRole("button", { name: "Correct" }));
    expect(await within(sessions).findByText(`Not corrected: ${whole}`)).toBeTruthy();
    expect(backend.load).toHaveBeenCalledTimes(2);
  });

  it("offers each routed group of a session as the place to correct, and none when no take was finalized", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const routed = {
      ...DAY_REPORT_FIXTURE,
      report: {
        ...DAY_REPORT_FIXTURE.report,
        sessions: [
          {
            ...session,
            session_id: "session_routed",
            episodes: [
              { ...session.episodes[0], location: "Kitchen/2026-03-09-08-15-00/episode_4" },
              { ...session.episodes[1], location: "Bathroom/2026-03-09-08-40-00/episode_0" },
            ],
          },
          { ...session, session_id: "session_nothing_kept", started_at: null, episodes: [session.episodes[3]], problems: ["episode_9.json: unsupported manifest"], notes: [TWO_STUDIOS] },
        ],
      },
    };
    const backend = fakeBackend(routed);
    renderDialog({}, backend);
    const sessions = await region("Sessions");
    const holder = within(sessions).getByLabelText("Recorded under") as HTMLSelectElement;
    expect(Array.from(holder.options).map((option) => option.value)).toEqual(["Kitchen/2026-03-09-08-15-00", "Bathroom/2026-03-09-08-40-00"]);
    // The take number shown is the one inside that group, which is what a correction addresses; both groups
    // number from zero, so each take also says which group it is in.
    const table = within(sessions).getAllByRole("table")[0];
    expect(within(table).getAllByRole("columnheader").map((head) => head.textContent)).toEqual(["Take", "Recorded under", "Outcome", "Time", "Task", "Operator", "What was wrong"]);
    expect(within(table).getAllByRole("row").slice(1).map((row) => Array.from(row.querySelectorAll("td")).slice(0, 2).map((cell) => cell.textContent))).toEqual([
      ["4", "Kitchen/2026-03-09-08-15-00"],
      ["0", "Bathroom/2026-03-09-08-40-00"],
    ]);
    fireEvent.change(holder, { target: { value: "Bathroom/2026-03-09-08-40-00" } });
    fireEvent.change(within(sessions).getByLabelText("Takes to correct"), { target: { value: "0" } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Wash the cup." } });
    fireEvent.click(within(sessions).getByRole("button", { name: "Correct" }));
    await waitFor(() => expect(backend.correct).toHaveBeenCalledWith("tok", { session: "Bathroom/2026-03-09-08-40-00", episodes: "0", task: "Wash the cup." }));
    expect(await within(sessions).findByText("Corrected episode_0, episode_1 in Bathroom/2026-03-09-08-40-00. Not found: episode_2.")).toBeTruthy();
    // The session whose only take was rejected has nothing to relabel, and its unreadable record is reported:
    // the task and studio forms on the page are both the routed session's.
    expect(Array.from(sessions.querySelectorAll(".wrap-up-correction legend")).map((legend) => legend.textContent)).toEqual(["Correct a task", "Correct the studio"]);
    expect(within(sessions).getByText("session_nothing_kept")).toBeTruthy();
    expect(within(sessions).getByText("Take record not counted: episode_9.json: unsupported manifest")).toBeTruthy();
    // A note of the backend's is shown as it came, not as an uncounted record.
    expect(within(sessions).getByText(TWO_STUDIOS)).toBeTruthy();
  });

  it("says where each take is recorded as soon as one is held outside its session, even in a single group", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const routed = {
      ...DAY_REPORT_FIXTURE,
      report: {
        ...DAY_REPORT_FIXTURE.report,
        sessions: [
          {
            ...session,
            episodes: [
              // Kept takes carry their slot in the one group; the interrupted take keeps its place in the session.
              { ...session.episodes[0], location: "Kitchen/2026-03-09-08-15-00/episode_0" },
              { ...session.episodes[1], location: "Kitchen/2026-03-09-08-15-00/episode_1" },
              { ...session.episodes[4], location: `${session.session_id}/episode_1` },
            ],
          },
        ],
      },
    };
    renderDialog({}, fakeBackend(routed));
    const sessions = await region("Sessions");
    const table = within(sessions).getByRole("table");
    expect(within(table).getAllByRole("columnheader").map((head) => head.textContent)).toContain("Recorded under");
    expect(within(table).getAllByRole("row").slice(1).map((row) => Array.from(row.querySelectorAll("td")).slice(0, 2).map((cell) => cell.textContent))).toEqual([
      ["0", "Kitchen/2026-03-09-08-15-00"],
      ["1", "Kitchen/2026-03-09-08-15-00"],
      ["1", session.session_id],
    ]);
    // One group leaves nothing to choose for a correction.
    expect(within(sessions).queryByLabelText("Recorded under")).toBeNull();
  });
});

describe("correcting a session's studio", () => {
  const studioForm = async () => within(await region("Sessions")).getByRole("group", { name: "Correct the studio" });
  /** The fixture's day with a studio on its takes, as a recording that was given one reports them. */
  const labelled = (studios: Array<string | null>): DayReportReply => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    return { ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: session.episodes.map((episode, index) => ({ ...episode, studio: studios[index] ?? null })) }] } };
  };

  it("says no studio is recorded, has no studio column, and says the files stay where they are", async () => {
    renderDialog();
    const form = await studioForm();
    expect(within(form).getByText("No studio is recorded for these takes. Only the label in the recording changes: the files stay where they are.")).toBeTruthy();
    expect(within(await region("Sessions")).getAllByRole("columnheader").map((head) => head.textContent)).not.toContain("Studio");
    expect((within(form).getByRole("button", { name: "Correct studio" }) as HTMLButtonElement).disabled).toBe(true);
    expect((within(form).getByLabelText("Correct studio") as HTMLInputElement).maxLength).toBe(64);
    // The card says the same of every correction made here.
    expect(within(await region("Sessions")).getByText(/A take's task and a session's studio can be corrected here; the video and tracking stay as recorded, and the files stay where they are\./)).toBeTruthy();
  });

  it("shows each take's studio once any take has one, and what the session is recorded as", async () => {
    renderDialog({}, fakeBackend(labelled(["Kitchen", "Kitchen", "Kitchen", null, null])));
    const sessions = await region("Sessions");
    expect(within(sessions).getAllByRole("columnheader").map((head) => head.textContent)).toEqual(["Take", "Outcome", "Time", "Task", "Studio", "Operator", "What was wrong"]);
    expect(within(sessions).getAllByRole("row").slice(1).map((row) => row.querySelectorAll("td")[4].textContent)).toEqual(["Kitchen", "Kitchen", "Kitchen", "—", "—", "—"]);
    expect(within(await studioForm()).getByText(/^Recorded as Kitchen\. Only the label in the recording changes/)).toBeTruthy();
  });

  it("names every studio when the takes of a session are not labelled alike", async () => {
    renderDialog({}, fakeBackend(labelled(["Kitchen", "Pantry", "Kitchen", null, null])));
    expect(within(await studioForm()).getByText(/^Recorded as Kitchen and Pantry\./)).toBeTruthy();
  });

  it("sends the session and the studio alone, says what was stored and that nothing moved, and reads the report again", async () => {
    const { backend } = renderDialog();
    const form = await studioForm();
    fireEvent.change(within(form).getByLabelText("Correct studio"), { target: { value: "  Living room " } });
    fireEvent.click(within(form).getByRole("button", { name: "Correct studio" }));
    expect(await within(form).findByText("Studio set to Living_room for 3 takes. The files were not moved.")).toBeTruthy();
    expect(backend.correctStudio).toHaveBeenCalledWith("tok", { session: "session_20260309-081500_abc123", studio: "Living room" });
    expect(backend.correct).not.toHaveBeenCalled();
    expect((within(form).getByLabelText("Correct studio") as HTMLInputElement).value).toBe("");
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2));
  });

  it("counts one take in the singular, and says so when the session holds no recorded take", async () => {
    const backend = fakeBackend();
    backend.correctStudio = vi
      .fn<WrapUpBackend["correctStudio"]>()
      .mockResolvedValueOnce({ session: "s", studio: "Pantry", updated: ["episode_0"], config_updated: true })
      .mockResolvedValueOnce({ session: "s", studio: "Pantry", updated: [], config_updated: false });
    renderDialog({}, backend);
    const form = await studioForm();
    fireEvent.change(within(form).getByLabelText("Correct studio"), { target: { value: "Pantry" } });
    fireEvent.click(within(form).getByRole("button", { name: "Correct studio" }));
    expect(await within(form).findByText("Studio set to Pantry for 1 take. The files were not moved.")).toBeTruthy();
    fireEvent.change(within(form).getByLabelText("Correct studio"), { target: { value: "Pantry" } });
    fireEvent.click(within(form).getByRole("button", { name: "Correct studio" }));
    expect(await within(form).findByText("Nothing to relabel: no recorded take.")).toBeTruthy();
  });

  it("shows the backend's reason for a refused correction, such as a take still waiting, and keeps what was typed", async () => {
    const backend = fakeBackend();
    const waiting = "an interrupted take of this session must be recovered or discarded first, under Takes waiting for a decision: where it is filed depends on the labels it was recorded under";
    backend.correctStudio = vi.fn(async () => {
      throw new SettingsHttpError(waiting);
    });
    renderDialog({}, backend);
    const form = await studioForm();
    fireEvent.change(within(form).getByLabelText("Correct studio"), { target: { value: "Pantry" } });
    fireEvent.click(within(form).getByRole("button", { name: "Correct studio" }));
    expect(await within(form).findByText(`Not corrected: ${waiting}`)).toBeTruthy();
    expect((within(form).getByLabelText("Correct studio") as HTMLInputElement).value).toBe("Pantry");
  });

  it("reads the report again after a correction that failed and left a label changed, and not after a plain refusal", async () => {
    const backend = fakeBackend();
    const stuck = "the labels could not all be written, and episode_0 could not be put back: it says Pantry now, and the rest what they said before";
    const open = "this session is open in a recorder; end its batch there before correcting it";
    // The first correction fails part-way and leaves a label; the second is refused before anything is written.
    backend.correctStudio = vi
      .fn<WrapUpBackend["correctStudio"]>()
      .mockRejectedValueOnce(new CorrectionRefused(stuck, ["episode_0"]))
      .mockRejectedValue(new CorrectionRefused(open, []));
    renderDialog({}, backend);
    const form = await studioForm();
    expect(backend.load).toHaveBeenCalledTimes(1);
    fireEvent.change(within(form).getByLabelText("Correct studio"), { target: { value: "Pantry" } });
    fireEvent.click(within(form).getByRole("button", { name: "Correct studio" }));
    // The sentence is the backend's, whole: which label stayed, and that the rest are as they were.
    expect(await within(form).findByText(`Not corrected: ${stuck}`)).toBeTruthy();
    // The table shows what the disk holds now, which is no longer what it showed.
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2));
    expect((within(form).getByLabelText("Correct studio") as HTMLInputElement).value).toBe("Pantry");
    fireEvent.click(within(form).getByRole("button", { name: "Correct studio" }));
    expect(await within(form).findByText(`Not corrected: ${open}`)).toBeTruthy();
    expect(backend.load).toHaveBeenCalledTimes(2);
  });

  it("offers each routed group as what to relabel, and says its files stay in the folder they were recorded under", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const routed = {
      ...DAY_REPORT_FIXTURE,
      report: {
        ...DAY_REPORT_FIXTURE.report,
        sessions: [
          {
            ...session,
            episodes: [
              { ...session.episodes[0], location: "Kitchen/2026-03-09-08-15-00/episode_4", studio: "Kitchen" },
              { ...session.episodes[1], location: "Bathroom/2026-03-09-08-40-00/episode_0", studio: "Bathroom" },
            ],
          },
        ],
      },
    };
    const backend = fakeBackend(routed);
    backend.correctStudio = vi.fn(async () => ({ session: "s", studio: "Pantry", updated: ["episode_0"], config_updated: false }));
    renderDialog({}, backend);
    const form = await studioForm();
    const holder = within(form).getByLabelText("Studio recorded under") as HTMLSelectElement;
    expect(Array.from(holder.options).map((option) => option.value)).toEqual(["Kitchen/2026-03-09-08-15-00", "Bathroom/2026-03-09-08-40-00"]);
    expect(within(form).getByText("Recorded as Kitchen. Only the label in the recording changes: the files stay where they are, in the folder they were recorded under.")).toBeTruthy();
    fireEvent.change(holder, { target: { value: "Bathroom/2026-03-09-08-40-00" } });
    expect(within(form).getByText(/^Recorded as Bathroom\./)).toBeTruthy();
    fireEvent.change(within(form).getByLabelText("Correct studio"), { target: { value: "Pantry" } });
    fireEvent.click(within(form).getByRole("button", { name: "Correct studio" }));
    expect(await within(form).findByText("Studio set to Pantry for 1 take in Bathroom/2026-03-09-08-40-00. The files were not moved.")).toBeTruthy();
    expect(backend.correctStudio).toHaveBeenCalledWith("tok", { session: "Bathroom/2026-03-09-08-40-00", studio: "Pantry" });
  });

  it("keeps focus in the form while the correction is being sent, sends it once, and holds the group chosen", async () => {
    const backend = fakeBackend();
    let answer: (reply: StudioCorrectionReply) => void = () => {};
    backend.correctStudio = vi.fn(() => new Promise<StudioCorrectionReply>((resolve) => (answer = resolve)));
    renderDialog({}, backend);
    const form = await studioForm();
    const studio = within(form).getByLabelText("Correct studio") as HTMLInputElement;
    fireEvent.change(studio, { target: { value: "Pantry" } });
    studio.focus();
    fireEvent.click(within(form).getByRole("button", { name: "Correct studio" }));
    const busy = (await within(form).findByRole("button", { name: "Correcting…" })) as HTMLButtonElement;
    expect(document.activeElement).toBe(studio);
    expect([studio.disabled, studio.readOnly]).toEqual([false, true]);
    expect([busy.disabled, busy.getAttribute("aria-busy"), busy.getAttribute("aria-disabled")]).toEqual([false, "true", "true"]);
    fireEvent.click(busy);
    expect(backend.correctStudio).toHaveBeenCalledTimes(1);
    await act(async () => answer({ session: "s", studio: "Pantry", updated: ["episode_0"], config_updated: true }));
    await within(form).findByText(/^Studio set to Pantry/);
    expect(studio.readOnly).toBe(false);
  });

  it("moves focus from the button to the studio field once the correction is written, since the emptied form disables the button", async () => {
    renderDialog();
    const form = await studioForm();
    const studio = within(form).getByLabelText("Correct studio") as HTMLInputElement;
    fireEvent.change(studio, { target: { value: "Pantry" } });
    const send = within(form).getByRole("button", { name: "Correct studio" }) as HTMLButtonElement;
    send.focus();
    fireEvent.click(send);
    await within(form).findByText(/^Studio set to/);
    expect(send.disabled).toBe(true);
    expect(document.activeElement).toBe(studio);
  });

  it("asks before closing over a half-typed studio, also while the task form is empty, and not once it is cleared", async () => {
    const { props } = renderDialog();
    const form = await studioForm();
    const studio = within(form).getByLabelText("Correct studio");
    fireEvent.change(studio, { target: { value: "Pan" } });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("group", { name: "Discard unsaved changes?" })).not.toBeNull();
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    // Typing in the task form and clearing it again does not make the studio's draft look saved.
    const takes = within(await region("Sessions")).getByLabelText("Takes to correct");
    fireEvent.change(takes, { target: { value: "2" } });
    fireEvent.change(takes, { target: { value: "" } });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    fireEvent.change(studio, { target: { value: "" } });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });
});

describe("saving the report", () => {
  it("saves the report and names the files written", async () => {
    const { backend } = renderDialog();
    await region("Takes");
    fireEvent.click(screen.getByRole("button", { name: "Save report" }));
    expect(await screen.findByText("Saved bench_a_2026-03-09_report.json and bench_a_2026-03-09_activity.json in station_status under the recording output.")).toBeTruthy();
    expect(backend.save).toHaveBeenCalledWith("tok");
  });

  it("says why the report could not be saved", async () => {
    const backend = fakeBackend();
    backend.save = vi.fn(async () => {
      throw new SettingsHttpError("could not save the report");
    });
    renderDialog({}, backend);
    await region("Takes");
    fireEvent.click(screen.getByRole("button", { name: "Save report" }));
    expect(await screen.findByText("Not saved: could not save the report")).toBeTruthy();
  });
});

describe("keyboard focus in the end-of-day dialog", () => {
  it("tabs past a collapsed session to the next thing that can take focus, and back", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const twoSessions = { ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, session_id: "session_morning" }, session] } };
    renderDialog({}, fakeBackend(twoSessions));
    const sessions = await region("Sessions");
    const [collapsed, open] = Array.from(sessions.querySelectorAll(".wrap-up-session > summary"));
    const notes = notesField(screen.getByRole("region", { name: "Station time" }));
    notes.focus();
    // Save notes is disabled, so the collapsed session's summary is next.
    fireEvent.keyDown(notes, { key: "Tab" });
    expect(document.activeElement).toBe(collapsed);
    // Its takes and its correction form are not on screen: the next stop is the open session.
    fireEvent.keyDown(collapsed, { key: "Tab" });
    expect(document.activeElement).toBe(open);
    // Inside the open session the first stop is the disclosure of the rejected take's warnings, then the form.
    fireEvent.keyDown(open, { key: "Tab" });
    const warnings = within(open.parentElement as HTMLElement).getByText("2 warnings");
    expect(document.activeElement).toBe(warnings);
    fireEvent.keyDown(warnings, { key: "Tab" });
    expect(document.activeElement).toBe(within(open.parentElement as HTMLElement).getByLabelText("Takes to correct"));
    fireEvent.keyDown(document.activeElement as Element, { key: "Tab", shiftKey: true });
    fireEvent.keyDown(document.activeElement as Element, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(open);
    fireEvent.keyDown(open, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(collapsed);
  });

  it("keeps focus in the correction form while a correction is being sent, and sends it once", async () => {
    const backend = fakeBackend();
    let answer: (reply: CorrectionReply) => void = () => {};
    backend.correct = vi.fn(() => new Promise<CorrectionReply>((resolve) => (answer = resolve)));
    renderDialog({}, backend);
    const sessions = await region("Sessions");
    const takes = within(sessions).getByLabelText("Takes to correct") as HTMLInputElement;
    const task = within(sessions).getByLabelText("Correct task") as HTMLInputElement;
    fireEvent.change(takes, { target: { value: "0" } });
    fireEvent.change(task, { target: { value: "Wash the cup." } });
    task.focus();
    const button = within(sessions).getByRole("button", { name: "Correct" }) as HTMLButtonElement;
    fireEvent.click(button);
    const busy = (await within(sessions).findByRole("button", { name: "Correcting…" })) as HTMLButtonElement;
    // A disabled field cannot hold focus, so the fields are held read-only and the button only marked busy.
    expect(document.activeElement).toBe(task);
    expect([takes.disabled, takes.readOnly, task.disabled, task.readOnly]).toEqual([false, true, false, true]);
    expect([busy.disabled, busy.getAttribute("aria-busy"), busy.getAttribute("aria-disabled")]).toEqual([false, "true", "true"]);
    fireEvent.click(busy);
    expect(backend.correct).toHaveBeenCalledTimes(1);
    await act(async () => answer({ session: "s", updated: ["episode_0"], missing: [], config_updated: true }));
    await within(sessions).findByText(/^Corrected episode_0/);
    expect(task.readOnly).toBe(false);
  });

  it("moves focus from the button to the takes field once a task correction is written, since the emptied form disables the button", async () => {
    renderDialog();
    const sessions = await region("Sessions");
    const takes = within(sessions).getByLabelText("Takes to correct") as HTMLInputElement;
    fireEvent.change(takes, { target: { value: "0" } });
    fireEvent.change(within(sessions).getByLabelText("Correct task"), { target: { value: "Wash the cup." } });
    const send = within(sessions).getByRole("button", { name: "Correct" }) as HTMLButtonElement;
    send.focus();
    fireEvent.click(send);
    await within(sessions).findByText(/^Corrected /);
    expect(send.disabled).toBe(true);
    expect(document.activeElement).toBe(takes);
  });
});

describe("a correction beside takes that wait", () => {
  const OK: RecordingCommandResult = { outcome: "ok", reason: null };
  const WAITING = "an interrupted take of this session must be recovered or discarded first, under Takes waiting for a decision: where it is filed depends on the labels it was recorded under";
  /** The fixture's day with a studio on every take of its session. */
  const labelled = (): DayReportReply => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    return { ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: session.episodes.map((episode) => ({ ...episode, studio: "Kitchen" })) }] } };
  };
  /** One take an earlier session left behind, with the two commands. */
  const controls = (overrides: Partial<PendingTakeControls> = {}): PendingTakeControls => ({ takes: [earlierTake()], lastResult: null, blockedReason: null, recover: vi.fn(async () => OK), discard: vi.fn(async () => OK), ...overrides });
  /** The dialog with waiting takes over a labelled day, and a way to hand it the next snapshot's takes. */
  function renderBoth(pending: PendingTakeControls, backend = fakeBackend(labelled())) {
    const props: WrapUpDialogProps = { open: true, onClose: vi.fn(), controlToken: "tok", backend, pending };
    const view = render(<WrapUpDialog {...props} />);
    return { props, backend, update: (next: PendingTakeControls) => view.rerender(<WrapUpDialog {...props} pending={next} />) };
  }

  it("leads with the waiting takes and still shows each take's studio, its outcome tiles and both correction forms", async () => {
    renderBoth(controls());
    const sessions = await region("Sessions");
    const body = document.querySelector(".settings-content-body") as HTMLElement;
    // Upload's card follows the takes that wait; the report's own cards are in their order after it.
    expect(Array.from(body.children).slice(0, 5).map((card) => card.getAttribute("aria-label"))).toEqual(["Takes waiting for a decision", "Upload", "Takes", "Station time", "Sessions"]);
    expect(within(sessions).getAllByRole("columnheader").map((head) => head.textContent)).toEqual(["Take", "Outcome", "Time", "Task", "Studio", "Operator", "What was wrong"]);
    expect(within(sessions).getByRole("group", { name: "Correct a task" })).toBeTruthy();
    expect(within(sessions).getByRole("group", { name: "Correct the studio" })).toBeTruthy();
    expect(within(await region("Takes waiting for a decision")).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 7", "Recover take 7"]);
  });

  it("reaches the waiting take a refused correction names by keyboard, resolves it there and corrects, with focus kept in the dialog", async () => {
    const backend = fakeBackend(labelled());
    backend.correctStudio = vi
      .fn<WrapUpBackend["correctStudio"]>()
      .mockRejectedValueOnce(new CorrectionRefused(WAITING, []))
      .mockResolvedValue({ session: "s", studio: "Pantry", updated: ["episode_0"], config_updated: true });
    const pending = controls();
    const { update } = renderBoth(pending, backend);
    const dialog = screen.getByRole("dialog", { name: "End of day" });
    const sessions = await region("Sessions");
    const form = within(sessions).getByRole("group", { name: "Correct the studio" });
    const studio = within(form).getByLabelText("Correct studio") as HTMLInputElement;
    const send = within(form).getByRole("button", { name: "Correct studio" }) as HTMLButtonElement;
    fireEvent.change(studio, { target: { value: "Pantry" } });
    send.focus();
    fireEvent.click(send);
    // The refusal names the card that leads this dialog, and what was typed is kept for the next try.
    const card = await region("Takes waiting for a decision");
    expect((await within(form).findByText(`Not corrected: ${WAITING}`)).textContent).toContain(card.getAttribute("aria-label"));
    expect([studio.value, document.activeElement]).toEqual(["Pantry", send]);

    // Tab runs through the dialog's own controls and wraps inside it: the card's commands are among them,
    // straight after Close, and the last control leads back to the first.
    const close = within(dialog).getByRole("button", { name: "Close" });
    const discard = within(card).getByRole("button", { name: "Discard take 7" });
    close.focus();
    fireEvent.keyDown(close, { key: "Tab" });
    expect(document.activeElement).toBe(discard);
    fireEvent.keyDown(discard, { key: "Tab", shiftKey: true });
    fireEvent.keyDown(document.activeElement as Element, { key: "Tab", shiftKey: true });
    const last = document.activeElement as HTMLElement;
    expect(dialog.contains(last)).toBe(true);
    fireEvent.keyDown(last, { key: "Tab" });
    expect(document.activeElement).toBe(close);

    // The question opens over the dialog, holds focus, and gives it back to the dialog once it is answered.
    discard.focus();
    fireEvent.click(discard);
    const question = screen.getByRole("alertdialog", { name: "Discard take 7?" });
    expect(question.contains(document.activeElement)).toBe(true);
    send.focus();
    expect(question.contains(document.activeElement)).toBe(true);
    fireEvent.click(within(question).getByRole("button", { name: "Discard take 7" }));
    expect(pending.discard).toHaveBeenCalledWith(earlierTake());
    expect(screen.queryByRole("alertdialog")).toBeNull();
    // The next snapshot lists no take: the card goes, and focus is still inside the dialog.
    await act(async () => update(controls({ takes: [] })));
    expect(screen.queryByRole("region", { name: "Takes waiting for a decision" })).toBeNull();
    expect(dialog.contains(document.activeElement)).toBe(true);

    // The same correction is now taken; the emptied form hands its focus to the field, not out of the dialog.
    send.focus();
    fireEvent.click(send);
    await within(form).findByText(/^Studio set to Pantry/);
    expect(backend.correctStudio).toHaveBeenCalledTimes(2);
    expect(document.activeElement).toBe(studio);
  });
});

describe("takes waiting to be recovered or discarded", () => {
  const OK: RecordingCommandResult = { outcome: "ok", reason: null };

  /** The open session's take, cut off while writing, and a sealed take an earlier session left behind. */
  function controls(overrides: Partial<PendingTakeControls> = {}): PendingTakeControls {
    return { takes: [pendingTake(), earlierTake()], lastResult: null, blockedReason: null, recover: vi.fn(async () => OK), discard: vi.fn(async () => OK), ...overrides };
  }

  /** The dialog with `pending`, and a way to hand it the next snapshot's takes. */
  function renderWith(pending: PendingTakeControls | null, backend = fakeBackend()) {
    const props: WrapUpDialogProps = { open: true, onClose: vi.fn(), controlToken: "tok", backend, pending };
    const view = render(<WrapUpDialog {...props} />);
    return { props, backend, update: (next: PendingTakeControls | null) => view.rerender(<WrapUpDialog {...props} pending={next} />) };
  }

  const rowsOf = (card: HTMLElement) => within(within(card).getByRole("list", { name: "Takes waiting to be recovered or discarded" })).getAllByRole("listitem");

  it("lists nothing when no take waits", async () => {
    renderWith(controls({ takes: [] }));
    await region("Takes");
    expect(screen.queryByRole("region", { name: "Takes waiting for a decision" })).toBeNull();
  });

  it("leads the dialog with each waiting take: why it waits, what Recover would do, and the two buttons", async () => {
    renderWith(controls());
    await region("Takes");
    const body = document.querySelector(".settings-content-body") as HTMLElement;
    expect(body.children[0].getAttribute("aria-label")).toBe("Takes waiting for a decision");
    const [current, earlier] = rowsOf(await region("Takes waiting for a decision"));
    expect(current.querySelector(".pending-take-facts")?.textContent).toBe(`PendingTake 1 · ${SESSION}Pour water. · alexHolds Record`);
    expect(within(current).getByText(CAMERA_STOPPED)).toBeTruthy();
    expect(within(current).getByText(ONLY_DISCARD)).toBeTruthy();
    // A take of an earlier session, of another day, is listed too: the report itself lists only today's.
    expect(earlier.querySelector(".pending-take-facts")?.textContent).toBe("PendingTake 7 · session_20260308-170200_def4560:12 · Pour water. · alex");
    expect(within(earlier).getByText("Finishing the take failed part-way; see the backend log.")).toBeTruthy();
    expect(within(earlier).getByText(RECOVER_RUNS_CHECKS)).toBeTruthy();
    expect(within(earlier).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 7", "Recover take 7"]);
  });

  it("gives each row the buttons the backend allows for it, described by the backend's note", async () => {
    renderWith(controls());
    const [current, earlier] = rowsOf(await region("Takes waiting for a decision"));
    // Cut off while it was written: Discard only, and no Recover drawn as if it were refused.
    expect(within(current).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 1"]);
    const discard = within(current).getByRole("button", { name: "Discard take 1" }) as HTMLButtonElement;
    expect(discard.disabled).toBe(false);
    expect(document.getElementById(discard.getAttribute("aria-describedby") as string)?.textContent).toBe(ONLY_DISCARD);
    expect((within(earlier).getByRole("button", { name: "Recover take 7" }) as HTMLButtonElement).disabled).toBe(false);
  });

  it("lists a take the integrity check rejected with its data kept, as that, with Discard alone", async () => {
    renderWith(controls({ takes: [rejectedDataTake()] }));
    const [row] = rowsOf(await region("Takes waiting for a decision"));
    expect(row.querySelector(".pending-take-facts")?.textContent).toBe(`Rejected, data keptTake 2 · ${SESSION}0:02 · Pour water. · alex`);
    expect(row.querySelector(".outcome-mark")?.className).toBe("outcome-mark outcome-mark--rejected");
    expect(within(row).getByText(INTEGRITY_KEPT)).toBeTruthy();
    expect(within(row).getByText(INTEGRITY_NOTE)).toBeTruthy();
    expect(within(row).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 2"]);
  });

  it("says only what the backend says of a take whose recovery is not known yet, and does not put Discard forward", async () => {
    renderWith(controls({ takes: [earlierTake({ phase: "CHECKED", recoverable: false, recoverableKnown: false, recoverNote: NOT_KNOWN_YET })] }));
    const [row] = rowsOf(await region("Takes waiting for a decision"));
    expect(row.querySelector(".pending-take-facts")?.textContent).toContain("Pending");
    expect(Array.from(row.querySelectorAll(".pending-take-actions p")).map((line) => line.textContent)).toEqual([NOT_KNOWN_YET]);
    expect(within(row).queryByRole("button", { name: /Recover/ })).toBeNull();
    expect(within(row).getByRole("button", { name: "Discard take 7" }).className).toContain("pending-take-discard--aside");
  });

  it("shows a record found in a folder it was not written for and leaves it alone: neither command is drawn", async () => {
    renderWith(controls({ takes: [misplacedTake()] }));
    const [row] = rowsOf(await region("Takes waiting for a decision"));
    expect(row.querySelector(".pending-take-facts")?.textContent).toBe(`Left aloneTake 1 · ${SESSION}_copyPour water. · alex`);
    expect(within(row).getByText(MISPLACED)).toBeTruthy();
    expect(within(row).getByText(MISPLACED_NOTE)).toBeTruthy();
    expect(within(row).queryByRole("button")).toBeNull();
  });

  it("marks a row it could not read as unknown with what it could not read, offers nothing for it, and keeps the other rows", async () => {
    const unread = pendingTake({ phase: null, recoverable: false, discardable: false, current: false, unreadable: "phase VERIFIED" });
    const nameless = pendingTake({ episodeId: "", sessionId: "", phase: null, recoverable: false, discardable: false, current: false, reason: "", recoverNote: "", task: "", operator: "", unreadable: "not a take record" });
    renderWith(controls({ takes: [unread, nameless, earlierTake()] }));
    const [first, second, fine] = rowsOf(await region("Takes waiting for a decision"));
    expect(first.querySelector(".outcome-mark")?.textContent).toBe("Unknown");
    expect(first.querySelector(".outcome-mark")?.className).toBe("outcome-mark outcome-mark--unknown");
    expect(within(first).getByText("This page could not read this take as the backend sent it (phase VERIFIED), so it offers nothing for it. See the backend log.")).toBeTruthy();
    expect(within(first).queryByRole("button")).toBeNull();
    expect(second.querySelector(".pending-take-name")?.textContent).toBe("A take the backend listed");
    expect(within(second).getByText(/\(not a take record\)/)).toBeTruthy();
    expect(within(second).queryByRole("button")).toBeNull();
    expect(within(fine).getAllByRole("button").map((button) => button.textContent)).toEqual(["Discard take 7", "Recover take 7"]);
  });

  it("recovers a take, reads the day's report again and shows what became of it in the backend's words", async () => {
    const pending = controls();
    const { backend, update } = renderWith(pending);
    const [, earlier] = rowsOf(await region("Takes waiting for a decision"));
    fireEvent.click(within(earlier).getByRole("button", { name: "Recover take 7" }));
    expect(pending.recover).toHaveBeenCalledWith(earlierTake());
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2));
    // The snapshot that follows no longer lists the take and carries what became of it.
    const result = takeResult("quarantined", { episodeId: earlierTake().episodeId, location: "_quarantine/session_20260308-170200_def456/episode_7" });
    update(controls({ takes: [pendingTake()], lastResult: result }));
    const resolved = await region("Take just resolved");
    expect(within(resolved).getByRole("heading").textContent).toBe("Take 7 quarantined0:02");
    expect(within(resolved).getByText(HEADSET_FROZEN)).toBeTruthy();
    expect(rowsOf(screen.getByRole("region", { name: "Takes waiting for a decision" }))).toHaveLength(1);
  });

  it("does not show the last result as this card's doing when the take was resolved elsewhere", async () => {
    renderWith(controls({ takes: [pendingTake()], lastResult: takeResult("kept", { episodeId: `${SESSION}/episode_0` }) }));
    await region("Takes waiting for a decision");
    expect(screen.queryByRole("region", { name: "Take just resolved" })).toBeNull();
  });

  it("shows the backend's reason beside the take when Recover is refused, and reads nothing again", async () => {
    const refused = "This take can be finished once the station is set up as when it was recorded: the same cameras and settings.";
    const pending = controls({ recover: vi.fn(async (): Promise<RecordingCommandResult> => ({ outcome: "rejected", reason: refused })) });
    const { backend } = renderWith(pending);
    const [, earlier] = rowsOf(await region("Takes waiting for a decision"));
    fireEvent.click(within(earlier).getByRole("button", { name: "Recover take 7" }));
    expect((await within(earlier).findByRole("alert")).textContent).toBe(refused);
    expect(backend.load).toHaveBeenCalledTimes(1);
  });

  it("shows why a command's outcome is unknown when the connection was lost before the reply", async () => {
    const pending = controls({ discard: vi.fn(async () => Promise.reject(new Error("connection lost before a reply arrived"))) });
    renderWith(pending);
    const [current] = rowsOf(await region("Takes waiting for a decision"));
    fireEvent.click(within(current).getByRole("button", { name: "Discard take 1" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard take 1" }));
    expect((await within(current).findByRole("alert")).textContent).toBe("connection lost before a reply arrived");
  });

  it("asks before discarding, naming the take and what is removed, and sends nothing when the take is kept", async () => {
    const pending = controls();
    renderWith(pending);
    const [current] = rowsOf(await region("Takes waiting for a decision"));
    const discard = within(current).getByRole("button", { name: "Discard take 1" });
    discard.focus();
    fireEvent.click(discard);
    const question = screen.getByRole("alertdialog", { name: "Discard take 1?" });
    expect(question.getAttribute("aria-modal")).toBe("true");
    expect(within(question).getByText("This removes the take's recorded video and tracking data from this station. It cannot be undone.")).toBeTruthy();
    expect(Array.from(question.querySelectorAll("dd")).map((fact) => fact.textContent)).toEqual([SESSION, "Pour water.", "alex", "not known"]);
    expect(within(question).getByText(ONLY_DISCARD)).toBeTruthy();
    // The safe answer has focus, so Enter pressed out of habit removes nothing.
    const keep = within(question).getByRole("button", { name: "Keep the take" });
    expect(document.activeElement).toBe(keep);
    fireEvent.click(keep);
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(pending.discard).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(discard);
  });

  it("discards after the answer, and only then", async () => {
    const pending = controls();
    const { backend } = renderWith(pending);
    const [current] = rowsOf(await region("Takes waiting for a decision"));
    fireEvent.click(within(current).getByRole("button", { name: "Discard take 1" }));
    expect(pending.discard).not.toHaveBeenCalled();
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard take 1" }));
    expect(pending.discard).toHaveBeenCalledWith(pendingTake());
    expect(screen.queryByRole("alertdialog")).toBeNull();
    await waitFor(() => expect(backend.load).toHaveBeenCalledTimes(2));
  });

  it("lets Escape answer the question, keeping the take and leaving the dialog under it open", async () => {
    const pending = controls();
    const { props } = renderWith(pending);
    const [current] = rowsOf(await region("Takes waiting for a decision"));
    fireEvent.click(within(current).getByRole("button", { name: "Discard take 1" }));
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(pending.discard).not.toHaveBeenCalled();
    expect(props.onClose).not.toHaveBeenCalled();
    // With the question gone, Escape closes the dialog again.
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("holds focus inside the question while it is open, whatever the dialog under it would do", async () => {
    renderWith(controls());
    const [current] = rowsOf(await region("Takes waiting for a decision"));
    fireEvent.click(within(current).getByRole("button", { name: "Discard take 1" }));
    const question = screen.getByRole("alertdialog");
    const [keep, discard] = within(question).getAllByRole("button");
    fireEvent.keyDown(keep, { key: "Tab" });
    expect(document.activeElement).toBe(discard);
    fireEvent.keyDown(discard, { key: "Tab" });
    expect(document.activeElement).toBe(keep);
    fireEvent.keyDown(keep, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(discard);
    // Focus sent to a control of the dialog underneath comes back to the question.
    (screen.getByRole("button", { name: "Close" }) as HTMLButtonElement).focus();
    expect(question.contains(document.activeElement)).toBe(true);
  });

  it("says why the two commands cannot be sent, and sends neither", async () => {
    const pending = controls({ blockedReason: "Enter an operator name before using recording controls" });
    renderWith(pending);
    const [current, earlier] = rowsOf(await region("Takes waiting for a decision"));
    expect(within(current).getByText("Enter an operator name before using recording controls")).toBeTruthy();
    for (const button of [...within(current).getAllByRole("button"), ...within(earlier).getAllByRole("button")]) {
      expect((button as HTMLButtonElement).disabled).toBe(true);
    }
  });

  it("holds the other rows while one take is being resolved, and does not send the same command twice", async () => {
    let settle: (reply: RecordingCommandResult) => void = () => undefined;
    const pending = controls({ recover: vi.fn(() => new Promise<RecordingCommandResult>((resolve) => (settle = resolve))) });
    renderWith(pending);
    const [current, earlier] = rowsOf(await region("Takes waiting for a decision"));
    const recover = within(earlier).getByRole("button", { name: "Recover take 7" });
    fireEvent.click(recover);
    // Held, not disabled: the button keeps focus while its command runs.
    const running = within(earlier).getByRole("button", { name: "Recovering…" }) as HTMLButtonElement;
    expect(running.disabled).toBe(false);
    expect(running.getAttribute("aria-busy")).toBe("true");
    fireEvent.click(running);
    expect(pending.recover).toHaveBeenCalledTimes(1);
    expect((within(current).getByRole("button", { name: "Discard take 1" }) as HTMLButtonElement).disabled).toBe(true);
    expect(within(current).getByText("Another take is being resolved")).toBeTruthy();
    await act(async () => settle(OK));
    expect((within(current).getByRole("button", { name: "Discard take 1" }) as HTMLButtonElement).disabled).toBe(false);
  });

  it("lists the takes that wait even when the day's report cannot be read", async () => {
    renderWith(controls(), fakeBackend(new SettingsHttpError("backend restarting")));
    expect(await screen.findByText("The report is unavailable: backend restarting")).toBeTruthy();
    expect(rowsOf(screen.getByRole("region", { name: "Takes waiting for a decision" }))).toHaveLength(2);
  });

  it("lists no take while the recording backend has not reported", async () => {
    renderWith(null);
    await region("Takes");
    expect(screen.queryByRole("region", { name: "Takes waiting for a decision" })).toBeNull();
  });
});

describe("upload at the end of the day", () => {
  const uploadCard = () => region("Upload");
  const uploadCommands = (backend: ReturnType<typeof fakeUploadBackend>) => backend.calls.filter((call) => call.name !== "load");

  it("changes nothing when the dialog opens, and says before the report is saved what saving will do", async () => {
    const uploadBackend = fakeUploadBackend("uploading");
    renderDialog({ uploadBackend });
    const card = await uploadCard();
    expect(await within(card).findByRole("heading", { name: "Uploading yesterday's batch 4: 22 of 38 takes." })).toBeTruthy();
    // Only the status was read: opening End of day ends no batch.
    expect(uploadCommands(uploadBackend)).toEqual([]);
    expect(within(card).getByText("Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.")).toBeTruthy();
    expect(within(card).getByText("Whether the day's takes have left this station. Never where to.")).toBeTruthy();
    expect(within(card).getByText("1.7 GB to go, then today's batch 1. Recording can carry on: uploading waits while a take is being recorded.")).toBeTruthy();
    const rows = within(within(card).getByRole("list", { name: "Batches" })).getAllByRole("listitem");
    expect(rows.map((row) => row.querySelector(".upload-batch-word")?.textContent)).toEqual(["Uploading", "Next", "Not yet"]);
    expect(within(card).getByText(/^Never uploaded: pending, rejected and discarded takes, calibration takes, takes recorded with mock capture, and the day's report and notes\./)).toBeTruthy();
  });

  it("says in the card that takes are held: as the state when nothing else is left, as the backend's notice beside an upload", async () => {
    renderDialog({ uploadBackend: fakeUploadBackend("takes_held") });
    let card = await uploadCard();
    expect(await within(card).findByRole("heading", { name: "3 takes are held: a file in them cannot be sent as it is." })).toBeTruthy();
    expect(within(within(card).getByRole("list", { name: "What to check" })).getAllByRole("listitem")).toHaveLength(3);
    expect(within(card).queryByRole("note")).toBeNull();
    cleanup();
    const sending = uploadAnswer("held_while_uploading");
    renderDialog({ uploadBackend: fakeUploadBackend(sending) });
    card = await uploadCard();
    const notice = await within(card).findByRole("note");
    expect(notice.textContent?.trim()).toBe(`${sending.notices[0].headline} ${sending.notices[0].detail}`);
    expect(notice.querySelector("svg.upload-mark")?.getAttribute("class")).toContain("upload-mark--attention");
    // The card shows that one notice and no other.
    cleanup();
    renderDialog({ uploadBackend: fakeUploadBackend("memory") });
    card = await uploadCard();
    await within(card).findByRole("list", { name: "Batches" });
    expect(within(card).queryByRole("note")).toBeNull();
  });

  it("names in the card the batches that are held back: as the state when nothing else is left, as the backend's notice beside what waits", async () => {
    renderDialog({ uploadBackend: fakeUploadBackend("held_back") });
    let card = await uploadCard();
    expect(await within(card).findByRole("heading", { name: "1 batch is held back on this station: no more takes of it are uploaded until released." })).toBeTruthy();
    expect(within(card).queryByRole("note")).toBeNull();
    // The batch is named by its row, with the backend's word; holding and releasing is the Upload tab's.
    const rows = within(within(card).getByRole("list", { name: "Batches" })).getAllByRole("listitem");
    expect([rows[0].querySelector(".settings-list-name")?.textContent, rows[0].querySelector(".upload-batch-word")?.textContent]).toEqual(["Yesterday, batch 4", "Held back"]);
    expect(within(rows[0]).queryByRole("button")).toBeNull();
    cleanup();
    const waiting = uploadAnswer("batch_held_back");
    renderDialog({ uploadBackend: fakeUploadBackend(waiting) });
    card = await uploadCard();
    const notice = await within(card).findByRole("note");
    expect(notice.textContent?.trim()).toBe(`${waiting.notices[0].headline} ${waiting.notices[0].detail}`);
    expect(notice.querySelector("svg.upload-mark")?.getAttribute("class")).toContain("upload-mark--paused");
  });

  it("says nothing about saving while saving would end nothing: the switch off, or upload not set up", async () => {
    renderDialog({ uploadBackend: fakeUploadBackend("waiting") });
    const card = await uploadCard();
    await within(card).findByRole("heading", { name: "2 batches are waiting to be uploaded: 75 takes, 7.9 GB." });
    expect(within(card).queryByText(/^Saving the report ends the open batch/)).toBeNull();
    cleanup();
    const { uploadBackend } = renderDialog();
    expect(await within(await uploadCard()).findByRole("heading", { name: "Upload is not set up on this station." })).toBeTruthy();
    expect(screen.queryByText(/^Saving the report ends the open batch/)).toBeNull();
    cleanup();
    const closed = renderDialog({ controlToken: null });
    expect(closed.uploadBackend.calls).toEqual([]);
    expect(uploadCommands(uploadBackend)).toEqual([]);
  });

  it("tells upload the day is ending once the report is saved, and then shows what the backend says it did", async () => {
    const uploadBackend = fakeUploadBackend("uploading");
    uploadBackend.ended = { ended_open_batch: true, ended_sentence: ENDED_SENTENCE };
    const { backend } = renderDialog({ uploadBackend });
    const card = await uploadCard();
    await within(card).findByText(/^Saving the report ends the open batch/);
    fireEvent.click(await screen.findByRole("button", { name: "Save report" }));
    expect(await within(card).findByText(ENDED_SENTENCE, { exact: false })).toBeTruthy();
    // The report was saved first, and the command sent once, with the control token.
    expect(backend.save).toHaveBeenCalledTimes(1);
    expect(uploadCommands(uploadBackend)).toEqual([{ name: "endOfDay", args: ["tok"] }]);
    // What saving will do is no longer said: it has been done.
    expect(within(card).queryByText(/^Saving the report ends the open batch/)).toBeNull();
    // Saving again tells again; with nothing open by then, the backend ends nothing and no sentence is shown.
    uploadBackend.ended = { ended_open_batch: false, ended_sentence: null };
    fireEvent.click(screen.getByRole("button", { name: "Save report" }));
    await waitFor(() => expect(uploadCommands(uploadBackend)).toHaveLength(2));
    await waitFor(() => expect(within(card).queryByText(ENDED_SENTENCE, { exact: false })).toBeNull());
  });

  it("says after saving that an open batch that is held back was left open, with the paused mark", async () => {
    const uploadBackend = fakeUploadBackend("held_back");
    const left = "The open batch is held back, so End of day leaves it open: ending it would upload nothing.";
    uploadBackend.ended = { ended_open_batch: false, ended_sentence: left };
    renderDialog({ uploadBackend });
    const card = await uploadCard();
    fireEvent.click(screen.getByRole("button", { name: "Save report" }));
    const told = (await within(card).findByText(left, { exact: false })).closest("p");
    expect(told?.getAttribute("role")).toBe("status");
    expect(told?.querySelector("svg.upload-mark")?.getAttribute("class")).toContain("upload-mark--paused");
  });

  it("sends no command when the report could not be saved", async () => {
    const uploadBackend = fakeUploadBackend("uploading");
    const backend = fakeBackend();
    backend.save = vi.fn(async () => {
      throw new SettingsHttpError("could not save the report");
    });
    renderDialog({ uploadBackend }, backend);
    const card = await uploadCard();
    fireEvent.click(await screen.findByRole("button", { name: "Save report" }));
    expect(await screen.findByText("Not saved: could not save the report")).toBeTruthy();
    expect(uploadCommands(uploadBackend)).toEqual([]);
    // The card still says what saving will do.
    expect(within(card).getByText(/^Saving the report ends the open batch/)).toBeTruthy();
  });

  it("shows the backend's sentence when a take is being recorded as the report is saved, and asks again on Try again", async () => {
    const uploadBackend = fakeUploadBackend("queued");
    const busy = "The open batch cannot be ended while a take is being recorded or finished. Stop the take first.";
    uploadBackend.next.endOfDay = new UploadHttpError(busy, 409);
    const { backend } = renderDialog({ uploadBackend });
    const card = await uploadCard();
    fireEvent.click(await screen.findByRole("button", { name: "Save report" }));
    const alert = await within(card).findByRole("alert");
    expect(alert.textContent).toBe(`${busy} Try again`);
    // The report itself is saved, and the state is still shown, from the card's own read.
    expect(backend.save).toHaveBeenCalledTimes(1);
    expect(within(card).getByRole("heading", { name: "2 batches are waiting to be uploaded: 75 takes, 7.9 GB." })).toBeTruthy();
    uploadBackend.ended = { ended_open_batch: true, ended_sentence: ENDED_SENTENCE };
    fireEvent.click(within(alert).getByRole("button", { name: "Try again" }));
    expect(await within(card).findByText(ENDED_SENTENCE, { exact: false })).toBeTruthy();
    expect(within(card).queryByRole("alert")).toBeNull();
    // Trying again sends the command alone: the report is not saved a second time.
    expect(backend.save).toHaveBeenCalledTimes(1);
    expect(uploadCommands(uploadBackend).map((call) => call.name)).toEqual(["endOfDay", "endOfDay"]);
  });

  it("says why when upload's state cannot be read at all, and why the command was refused after a save", async () => {
    const uploadBackend = fakeUploadBackend("waiting");
    uploadBackend.endOfDay = () => Promise.reject(new UploadHttpError("Upload is not available yet; the station is still starting.", 503));
    uploadBackend.load = () => Promise.reject(new UploadHttpError("Upload is not available yet; the station is still starting.", 503));
    renderDialog({ uploadBackend });
    const card = await uploadCard();
    expect(await within(card).findByText("Upload's state is unavailable: Upload is not available yet; the station is still starting.")).toBeTruthy();
    expect(within(card).queryByRole("alert")).toBeNull();
    fireEvent.click(await screen.findByRole("button", { name: "Save report" }));
    expect((await within(card).findByRole("alert")).textContent).toMatch(/^Upload is not available yet/);
  });

  it("pauses, carries on and uploads from the card, and offers no control that types or tests", async () => {
    const uploadBackend = fakeUploadBackend("uploading");
    renderDialog({ uploadBackend, onOpenUpload: vi.fn() });
    const card = await uploadCard();
    const buttons = () => within(card).getAllByRole("button").map((button) => button.textContent);
    await waitFor(() => expect(buttons()).toEqual(["Pause uploading", "Open Upload"]));
    fireEvent.click(within(card).getByRole("button", { name: "Pause uploading" }));
    await waitFor(() => expect(buttons()).toEqual(["Carry on", "Open Upload"]));
    fireEvent.click(within(card).getByRole("button", { name: "Carry on" }));
    await waitFor(() => expect(buttons()).toEqual(["Pause uploading", "Open Upload"]));
    expect(uploadCommands(uploadBackend).map((call) => call.name)).toEqual(["pause", "resume"]);
    cleanup();
    // A state whose buttons would open the entry form, or test, has none of them here.
    const failed = fakeUploadBackend("failed_request_refused");
    renderDialog({ uploadBackend: failed, onOpenUpload: vi.fn() });
    await waitFor(async () => expect(within(await uploadCard()).getAllByRole("button").map((button) => button.textContent)).toEqual(["Open Upload"]));
    cleanup();
    const waiting = fakeUploadBackend("waiting");
    renderDialog({ uploadBackend: waiting });
    const plain = await uploadCard();
    await waitFor(() => expect(within(plain).getAllByRole("button").map((button) => button.textContent)).toEqual(["Upload now"]));
    waiting.next.uploadNow = new UploadHttpError("Upload now and Upload automatically are held until the test passes.", 409, null, "not_ready");
    fireEvent.click(within(plain).getByRole("button", { name: "Upload now" }));
    expect(await within(plain).findByText("Upload now and Upload automatically are held until the test passes.")).toBeTruthy();
  });

  it("leaves for the Upload tab from the card, asking first while notes are unsaved", async () => {
    const onOpenUpload = vi.fn();
    const { props } = renderDialog({ onOpenUpload });
    const card = await uploadCard();
    fireEvent.click(within(card).getByRole("button", { name: "Open Upload" }));
    expect(onOpenUpload).toHaveBeenCalledTimes(1);
    expect(props.onClose).not.toHaveBeenCalled();
    // With notes typed and not saved, the same question as for Close is asked, and its answer goes to Upload.
    fireEvent.change(notesField(await region("Station time")), { target: { value: "typed and not saved" } });
    fireEvent.click(within(card).getByRole("button", { name: "Open Upload" }));
    expect(onOpenUpload).toHaveBeenCalledTimes(1);
    const question = screen.getByRole("group", { name: "Discard unsaved changes?" });
    fireEvent.click(within(question).getByRole("button", { name: "Keep editing" }));
    expect(onOpenUpload).toHaveBeenCalledTimes(1);
    fireEvent.click(within(card).getByRole("button", { name: "Open Upload" }));
    fireEvent.click(within(screen.getByRole("group", { name: "Discard unsaved changes?" })).getByRole("button", { name: "Discard" }));
    expect(onOpenUpload).toHaveBeenCalledTimes(2);
    expect(props.onClose).not.toHaveBeenCalled();
    // Close still closes.
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    fireEvent.click(within(screen.getByRole("group", { name: "Discard unsaved changes?" })).getByRole("button", { name: "Discard" }));
    expect(props.onClose).toHaveBeenCalledTimes(1);
    expect(onOpenUpload).toHaveBeenCalledTimes(2);
  });

  it("lists a take's studio and whether it was uploaded side by side, with both correction forms under them", async () => {
    const session = DAY_REPORT_FIXTURE.report.sessions[0];
    const labelled = session.episodes.map((episode, index) => ({ ...episode, studio: "Kitchen", upload: index === 0 ? { state: "uploaded", at: "2026-03-09T14:08:21-08:00", word: "Uploaded 14:08" } : { state: "waiting", at: null, word: "Waiting" } }));
    const report = { ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: labelled }] } };
    renderDialog({}, fakeBackend(report));
    const sessions = await region("Sessions");
    expect(within(sessions).getAllByRole("columnheader").map((head) => head.textContent)).toEqual(["Take", "Outcome", "Time", "Task", "Studio", "Operator", "What was wrong", "Upload"]);
    const first = within(sessions).getAllByRole("row")[1];
    expect(Array.from(first.children).map((cell) => cell.textContent)).toContain("Kitchen");
    expect(first.lastElementChild?.textContent).toBe("Uploaded 14:08");
    // The card says what it lists and what can be corrected in it, once each.
    expect(within(sessions).getByText("Each recording session of the day and its takes, and whether each take was uploaded, never where to. A take's task and a session's studio can be corrected here; the video and tracking stay as recorded, and the files stay where they are.")).toBeTruthy();
    expect(within(sessions).getByRole("group", { name: "Correct a task" })).toBeTruthy();
    expect(within(sessions).getByRole("group", { name: "Correct the studio" })).toBeTruthy();
  });

  it("says in each take's row whether it was uploaded, in the backend's words, and never where to", async () => {
    const uploads = [
      { state: "uploaded", at: "2026-03-09T14:08:21-08:00", word: "Uploaded 14:08" },
      { state: "waiting", at: null, word: "Waiting" },
      { state: "mock", at: null, word: "Mock capture: never uploaded" },
      // A take held over one of its files has the state "never" and its own word.
      { state: "never", at: null, word: "Held: a file in it cannot be sent as it is" },
      // A backend that sends no words has its state shown as it came.
      { state: "later_word", at: null, word: null },
      null,
    ];
    const session = DAY_REPORT_FIXTURE.report.sessions[0];
    const report = { ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: session.episodes.map((episode, index) => ({ ...episode, upload: uploads[index] })) }] } };
    renderDialog({}, fakeBackend(report));
    const sessions = await region("Sessions");
    expect(within(sessions).getByText(/and whether each take was uploaded, never where to\./)).toBeTruthy();
    expect(within(sessions).getAllByRole("columnheader").map((head) => head.textContent)).toEqual(["Take", "Outcome", "Time", "Task", "Operator", "What was wrong", "Upload"]);
    const cells = within(sessions).getAllByRole("row").slice(1).map((row) => row.lastElementChild?.textContent);
    expect(cells).toEqual(["Uploaded 14:08", "Waiting", "Mock capture: never uploaded", "Held: a file in it cannot be sent as it is", "later_word", "—"]);
    expect(screen.getByText("The report is saved on this station. The report itself is never uploaded.")).toBeTruthy();
  });

  it("reads upload's state again while the dialog is open, every second while something is sent", async () => {
    vi.useFakeTimers();
    try {
      const uploadBackend = fakeUploadBackend("uploading");
      renderDialog({ uploadBackend });
      await act(async () => void (await vi.advanceTimersByTimeAsync(0)));
      uploadBackend.status = uploadAnswer("up_to_date");
      await act(async () => void (await vi.advanceTimersByTimeAsync(1_000)));
      expect(screen.getByRole("heading", { name: "Every finished batch is uploaded." })).toBeTruthy();
    } finally {
      vi.useRealTimers();
    }
  });

  it("counts practice takes in a tile of their own and marks each one in its session", async () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const practice = { count: 2, seconds: 131 };
    const upload = { state: "practice", at: null, word: "Practice: never uploaded" };
    const marked = {
      ...session,
      by_disposition: { ...session.by_disposition, kept: { count: 0, seconds: 0 }, flagged: { count: 0, seconds: 0 } },
      practice,
      episodes: [{ ...session.episodes[1], practice: true, upload }, { ...session.episodes[2], practice: true, upload }, { ...session.episodes[3], upload: null }],
    };
    const totals = { ...DAY_REPORT_FIXTURE.report.totals, episodes: 1, seconds: 3, practice };
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, totals, sessions: [marked] } }));
    const takes = await region("Takes");
    expect(within(takes).getByText("1 take, 0m 03s recorded. Also 2 practice takes, 2m 11s: not counted here and never uploaded.")).toBeTruthy();
    const tiles = within(takes).getAllByRole("listitem");
    expect(tiles[tiles.length - 1].textContent).toBe("2Practice2m 11snever uploaded, not counted above");
    const sessions = await region("Sessions");
    expect(within(sessions).getByText(/1 rejected · .*2 practice$/)).toBeTruthy();
    const rows = within(sessions).getAllByRole("row");
    expect(rows[1].querySelectorAll("td")[1].textContent).toBe("Practice: Kept");
    expect(rows[2].querySelectorAll("td")[1].textContent).toBe("Practice: Flagged");
    expect(rows[3].querySelectorAll("td")[1].textContent).toBe("Rejected, media removed");
    expect(within(rows[1]).getByText("Practice: never uploaded")).toBeTruthy();
  });

  it("shows no practice tile and says nothing of practice on a day without practice takes", async () => {
    renderDialog();
    const takes = await region("Takes");
    expect(takes.textContent).not.toMatch(/ractice/);
    expect((await region("Sessions")).textContent).not.toMatch(/ractice/);
    const one = { ...DAY_REPORT_FIXTURE.report.totals, practice: { count: 1, seconds: 5 } };
    cleanup();
    renderDialog({}, fakeBackend({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, totals: one } }));
    expect(within(await region("Takes")).getByText(/Also 1 practice take, 0m 05s: not counted here/)).toBeTruthy();
  });
});
