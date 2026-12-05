// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The end-of-day calls: what each sends, the backend's own reason on a refusal, and a malformed body. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { CorrectionRefused, alignAgain, correctSession, correctStudio, fetchDayReport, parseReply, saveDayReport, tallyRows } from "./dayReportApi";
import { ALIGNMENT_FIXTURES, DAY_REPORT_FIXTURE } from "./dayReportTestDoubles";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

afterEach(() => vi.unstubAllGlobals());

function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async () => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

const JSON_AUTH = { "content-type": "application/json", "X-Control-Token": "tok" };

describe("the day report", () => {
  it("is read with the control token and no choice of day or station", async () => {
    const fn = stubFetch(200, DAY_REPORT_FIXTURE);
    const signal = new AbortController().signal;
    await expect(fetchDayReport("tok", signal)).resolves.toEqual(DAY_REPORT_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/day-report", { signal: expect.any(AbortSignal), headers: { "X-Control-Token": "tok" } });
  });

  it("is saved with an empty body and answers with the files written", async () => {
    const saved = { ...DAY_REPORT_FIXTURE, saved: { report: "bench_a_2026-03-09_report.json", activity_log: "bench_a_2026-03-09_activity.json" } };
    const fn = stubFetch(200, saved);
    await expect(saveDayReport("tok")).resolves.toEqual(saved);
    expect(fn).toHaveBeenCalledWith("/api/day-report/save", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: "{}" });
  });

  it("sends a correction of only the session, the takes and the task, and returns what it changed", async () => {
    const reply = { session: "session_a", updated: ["episode_0"], missing: ["episode_1"], config_updated: true };
    const fn = stubFetch(200, reply);
    const correction = { session: "session_a", episodes: "0-1", task: "Place the cup on the shelf." };
    await expect(correctSession("tok", correction)).resolves.toEqual(reply);
    expect(fn).toHaveBeenCalledWith("/api/day-report/correct", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: JSON.stringify(correction) });
  });

  it("sends a studio correction as the session and the studio alone, and answers with the label as stored", async () => {
    const reply = { session: "session_a", studio: "Living_room", updated: ["episode_0", "episode_1"], config_updated: true };
    const fn = stubFetch(200, reply);
    const correction = { session: "session_a", studio: "Living room" };
    await expect(correctStudio("tok", correction)).resolves.toEqual(reply);
    expect(fn).toHaveBeenCalledWith("/api/day-report/studio", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: JSON.stringify(correction) });
  });

  it("surfaces the backend's reason for a refused studio correction, and rejects a reply of the wrong shape", async () => {
    const waiting = "an interrupted take of this session must be recovered or discarded first, under Takes waiting for a decision: where it is filed depends on the labels it was recorded under";
    stubFetch(400, { detail: waiting });
    await expect(correctStudio("tok", { session: "s", studio: "Pantry" })).rejects.toThrow(new CorrectionRefused(waiting, []));
    for (const body of [{ updated: [] }, { studio: "Pantry", updated: "episode_0" }, {}]) {
      stubFetch(200, body);
      await expect(correctStudio("tok", { session: "s", studio: "Pantry" })).rejects.toThrow(SettingsParseError);
    }
  });

  it("carries the labels a failed studio correction left changed, and none for any other refusal", async () => {
    const stuck = "the labels could not all be written, and episode_0 could not be put back: it says Pantry now, and the rest what they said before";
    stubFetch(400, { detail: stuck, left_changed: ["episode_0"] });
    const failed = await correctStudio("tok", { session: "s", studio: "Pantry" }).catch((error: unknown) => error);
    expect(failed).toBeInstanceOf(CorrectionRefused);
    expect([(failed as CorrectionRefused).message, (failed as CorrectionRefused).leftChanged]).toEqual([stuck, ["episode_0"]]);
    // A refusal that changed nothing says so by carrying none; a field of the wrong shape is none too.
    for (const body of [{ detail: "x" }, { detail: "x", left_changed: "episode_0" }, { detail: "x", left_changed: [7] }]) {
      stubFetch(400, body);
      const refused = await correctStudio("tok", { session: "s", studio: "Pantry" }).catch((error: unknown) => error);
      expect((refused as CorrectionRefused).leftChanged).toEqual([]);
    }
    stubFetch(400, { detail: "x" });
    const task = await correctSession("tok", { session: "s", episodes: "0", task: "x" }).catch((error: unknown) => error);
    expect((task as CorrectionRefused).leftChanged).toEqual([]);
  });

  it("surfaces the backend's reason, or the status when it gave none", async () => {
    stubFetch(400, { detail: "the session is outside the recording output" });
    await expect(correctSession("tok", { session: "../x", episodes: "0", task: "x" })).rejects.toThrow(new CorrectionRefused("the session is outside the recording output", []));
    stubFetch(403, { detail: "control token rejected" });
    await expect(fetchDayReport("wrong")).rejects.toThrow(new SettingsHttpError("control token rejected"));
    vi.stubGlobal("fetch", vi.fn(async () => new Response("gateway down", { status: 502 })));
    await expect(saveDayReport("tok")).rejects.toThrow(new SettingsHttpError("HTTP 502"));
  });

  it("rejects bodies of the wrong shape", async () => {
    const { uptime: _dropped, ...withoutUptime } = DAY_REPORT_FIXTURE;
    for (const body of [null, {}, { report: { sessions: {}, totals: {} } }, { report: { sessions: [], totals: null } }, withoutUptime, { ...DAY_REPORT_FIXTURE, uptime: { state: "down" } }]) {
      stubFetch(200, body);
      await expect(fetchDayReport("tok")).rejects.toThrow(SettingsParseError);
    }
    stubFetch(200, { updated: "episode_0", missing: [] });
    await expect(correctSession("tok", { session: "s", episodes: "0", task: "x" })).rejects.toThrow(SettingsParseError);
  });

  it("rejects a take that does not say what became of it, where it is or which it is", () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    for (const broken of [{ disposition: null }, { location: undefined }, { episode_id: 4 }]) {
      const body = { ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: [{ ...session.episodes[0], ...broken }] }] } };
      expect(() => parseReply(body)).toThrow(SettingsParseError);
    }
    expect(() => parseReply({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, by_disposition: null }] } })).toThrow(SettingsParseError);
  });

  it("fills in what a backend without the checks' sentences leaves out, and does not guess whether media was removed", () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const { reasons: _r, warnings: _w, media_removed: _m, ...older } = session.episodes[3];
    const parsed = parseReply({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: [older] }] } });
    expect(parsed.report.sessions[0].episodes[0]).toMatchObject({ disposition: "rejected", reasons: [], warnings: [], media_removed: null });
  });

  it("reads whether each take was uploaded with the backend's words for it, and nothing where the backend does not say", () => {
    const session = DAY_REPORT_FIXTURE.report.sessions[0];
    const uploads: unknown[] = [
      { state: "uploaded", at: "2026-03-09T14:08:21-08:00", word: "Uploaded 14:08", to: "never shown" },
      { state: "mock", at: null, word: "Mock capture: never uploaded" },
      { state: "never" },
      { at: "2026-03-09T14:08:21-08:00", word: "Uploaded 14:08" },
      "uploaded",
      undefined,
    ];
    const episodes = session.episodes.map(({ upload: _dropped, ...episode }, index) => (uploads[index] === undefined ? episode : { ...episode, upload: uploads[index] }));
    const parsed = parseReply({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes }] } });
    expect(parsed.report.sessions[0].episodes.map((episode) => episode.upload)).toEqual([
      { state: "uploaded", at: "2026-03-09T14:08:21-08:00", word: "Uploaded 14:08" },
      { state: "mock", at: null, word: "Mock capture: never uploaded" },
      { state: "never", at: null, word: null },
      null,
      null,
      null,
    ]);
  });

  it("reads each take's alignment with the backend's sentences, and none where the backend does not say", () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const sent = [ALIGNMENT_FIXTURES.failed, { state: "aligned" }, { word: "Aligned" }, "aligned", undefined];
    const episodes = sent.map((alignment, index) => ({ ...session.episodes[index], alignment }));
    const report = { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes }], alignment: { not_aligned: 1, note: "1 take not aligned: its time-aligned copy is missing." } };
    const read = parseReply({ ...DAY_REPORT_FIXTURE, report }).report;
    expect(read.sessions[0].episodes.map((episode) => episode.alignment)).toEqual([
      ALIGNMENT_FIXTURES.failed,
      // A backend that sends the state alone: no word, no sentence, and no button it did not offer.
      { state: "aligned", word: null, reason: null, note: null, again: false },
      null,
      null,
      null,
    ]);
    expect(read.alignment).toEqual({ not_aligned: 1, note: "1 take not aligned: its time-aligned copy is missing.", off_note: null });
    // While the station has alignment switched off the backend says so in a sentence of its own.
    const off = { not_aligned: 0, note: null, on: false, switched_off: 2, off_note: "Time alignment is switched off in Settings: 2 takes of today have no aligned copy for that reason." };
    expect(parseReply({ ...DAY_REPORT_FIXTURE, report: { ...report, alignment: off } }).report.alignment).toEqual({ not_aligned: 0, note: null, off_note: off.off_note });
    // The sentence for a station file with no tracking latency is passed on when the backend says one.
    const unset = { not_aligned: 0, note: null, off_note: null, latency_note: "The station file sets no alignment.tracking_latency_s." };
    expect(parseReply({ ...DAY_REPORT_FIXTURE, report: { ...report, alignment: unset } }).report.alignment).toEqual({ not_aligned: 0, note: null, off_note: null, latency_note: unset.latency_note });
    expect(parseReply({ ...DAY_REPORT_FIXTURE, report: { ...report, alignment: { ...unset, latency_note: null } } }).report.alignment).toEqual({ not_aligned: 0, note: null, off_note: null });
    // A station that aligns nothing sends no count, and an empty sentence is no sentence.
    expect(parseReply(DAY_REPORT_FIXTURE).report.alignment).toBeNull();
    expect(parseReply({ ...DAY_REPORT_FIXTURE, report: { ...report, alignment: { not_aligned: 0, note: "" } } }).report.alignment).toEqual({ not_aligned: 0, note: null, off_note: null });
    expect(parseReply({ ...DAY_REPORT_FIXTURE, report: { ...report, alignment: { note: "x" } } }).report.alignment).toBeNull();
  });

  it("asks for a take to be aligned again with its id alone, and answers with the take's state", async () => {
    const fn = stubFetch(200, { episode_id: "session_a/episode_3", alignment: ALIGNMENT_FIXTURES.waiting });
    await expect(alignAgain("tok", "session_a/episode_3")).resolves.toEqual(ALIGNMENT_FIXTURES.waiting);
    expect(fn).toHaveBeenCalledWith("/api/day-report/align", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: JSON.stringify({ episode_id: "session_a/episode_3" }) });
    stubFetch(409, { detail: "This take already has its time-aligned copy." });
    await expect(alignAgain("tok", "session_a/episode_3")).rejects.toThrow(new SettingsHttpError("This take already has its time-aligned copy."));
    stubFetch(200, { episode_id: "session_a/episode_3" });
    await expect(alignAgain("tok", "session_a/episode_3")).rejects.toThrow(SettingsParseError);
  });

  it("keeps a disposition it does not know as the backend's own word", () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const parsed = parseReply({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, sessions: [{ ...session, episodes: [{ ...session.episodes[0], disposition: "archived" }] }] } });
    expect(parsed.report.sessions[0].episodes[0].disposition).toBe("archived");
  });
});

describe("a tally read row by row", () => {
  const tally = DAY_REPORT_FIXTURE.report.totals.by_disposition;

  it("lists every known disposition in order, quarantined between flagged and rejected", () => {
    expect(tallyRows(tally).map((row) => [row.name, row.count])).toEqual([
      ["kept", 2],
      ["flagged", 1],
      ["quarantined", 1],
      ["rejected", 1],
      ["discarded", 0],
      ["pending", 1],
      ["recording", 0],
    ]);
  });

  it("counts none for a disposition the backend left out, or sent in another shape", () => {
    const { quarantined: _none, ...older } = tally;
    expect(tallyRows(older).find((row) => row.name === "quarantined")).toEqual({ name: "quarantined", known: "quarantined", count: 0, seconds: 0 });
    expect(tallyRows({ ...tally, flagged: { count: "1" } as never }).find((row) => row.name === "flagged")).toMatchObject({ count: 0, seconds: 0 });
  });

  it("lists a disposition it does not know after the known ones, under the backend's word, and only when it counted a take", () => {
    const rows = tallyRows({ ...tally, archived: { count: 2, seconds: 30 }, expired: { count: 0, seconds: 0 } });
    expect(rows[rows.length - 1]).toEqual({ name: "archived", known: null, count: 2, seconds: 30 });
    expect(rows.some((row) => row.name === "expired")).toBe(false);
  });

  it("reads the practice takes apart from the day's data, and none from a backend that counts none", () => {
    const [session] = DAY_REPORT_FIXTURE.report.sessions;
    const marked = { ...session, practice: { count: 1, seconds: 125 }, episodes: [session.episodes[0], { ...session.episodes[1], practice: true }] };
    const totals = { ...DAY_REPORT_FIXTURE.report.totals, practice: { count: 1, seconds: 125 } };
    const parsed = parseReply({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, totals, sessions: [marked] } });
    expect(parsed.report.totals.practice).toEqual({ count: 1, seconds: 125 });
    expect(parsed.report.sessions[0].practice).toEqual({ count: 1, seconds: 125 });
    expect(parsed.report.sessions[0].episodes.map((episode) => episode.practice)).toEqual([false, true]);
    // An older backend sends none of the three: no take is a practice take, and the counts are zero.
    const { practice: _total, ...olderTotals } = DAY_REPORT_FIXTURE.report.totals;
    const { practice: _session, ...olderSession } = session;
    const { practice: _take, ...olderTake } = session.episodes[0];
    const older = parseReply({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, totals: olderTotals, sessions: [{ ...olderSession, episodes: [{ ...olderTake, practice: "yes" }] }] } });
    expect(older.report.totals.practice).toEqual({ count: 0, seconds: 0 });
    expect(older.report.sessions[0].practice).toEqual({ count: 0, seconds: 0 });
    expect(older.report.sessions[0].episodes[0].practice).toBe(false);
    expect(parseReply({ ...DAY_REPORT_FIXTURE, report: { ...DAY_REPORT_FIXTURE.report, totals: { ...olderTotals, practice: { count: "2" } } } }).report.totals.practice).toEqual({ count: 0, seconds: 0 });
  });
});
