// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The end-of-day report (`/api/day-report`): today's takes for the station in use, by session, with what
 * became of each; the station's uptime; saving the report on the station; and correcting a task or a studio
 * after recording. Every call carries the run's control token: the report names operators and tasks, and a
 * correction rewrites recorded labels.
 */
import { CHANGE_TIMEOUT_MS, withTimeout } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";
import { parseUptime, type StationUptime } from "./stationsApi";

/** What became of a take. A `flagged` take and a `quarantined` one were both marked bad by the capture checks: the
 * first stayed with its session, the second was set apart. `recording` is the one being written right now. */
export type TakeDisposition = "kept" | "flagged" | "quarantined" | "rejected" | "discarded" | "pending" | "recording";

/** The dispositions in the order they are listed. */
export const DISPOSITIONS: readonly TakeDisposition[] = ["kept", "flagged", "quarantined", "rejected", "discarded", "pending", "recording"];

/** A take count and its recorded time. */
export interface TallyEntry {
  /** How many takes. */
  count: number;
  /** Their recorded time together, in seconds. */
  seconds: number;
}

/** A count and a duration by disposition, as the backend sends it. Read it through `tallyRows`: a backend of
 * another version can leave a disposition out or send one this page does not know. */
export type Tally = Record<string, TallyEntry>;

/** One disposition's row of a tally, as the page lists it. */
export interface TallyRow extends TallyEntry {
  /** The disposition as the backend named it. */
  name: string;
  /** The same as one of the dispositions this page knows, or null: its takes are then listed under the backend's
   * own word, never added to another kind. */
  known: TakeDisposition | null;
}

/** The disposition `name` is, when it is one this page knows. */
export function knownDisposition(name: string): TakeDisposition | null {
  return (DISPOSITIONS as readonly string[]).includes(name) ? (name as TakeDisposition) : null;
}

/** A tally row by row: every known disposition in listing order, with zeros where the backend sent none, then
 * any other disposition it counted takes under. */
export function tallyRows(tally: Tally): TallyRow[] {
  const entry = (name: string): TallyEntry => {
    const sent = tally[name] as Partial<TallyEntry> | undefined;
    return { count: typeof sent?.count === "number" ? sent.count : 0, seconds: typeof sent?.seconds === "number" ? sent.seconds : 0 };
  };
  const known = DISPOSITIONS.map((name): TallyRow => ({ name, known: name, ...entry(name) }));
  const others = Object.keys(tally)
    .filter((name) => knownDisposition(name) === null)
    .map((name): TallyRow => ({ name, known: null, ...entry(name) }))
    .filter((row) => row.count > 0);
  return [...known, ...others];
}

/** Whether a take was uploaded. Whether, and never where to: the report can be saved and passed on. */
export interface TakeUpload {
  /** `uploaded`, `waiting` (it will be, or will be again after a correction), `never` (a pending, rejected,
   * discarded or calibration take) or `mock` (recorded with mock capture, so never uploaded), or a word this page
   * does not know. `practice` is a take of a practice batch, which is never uploaded either, and `held_back` one
   * not uploaded while an operator holds its batch back. */
  state: string;
  /** When it was uploaded, as the backend stored it; null for a take that was not. */
  at: string | null;
  /** The column's text, as the backend worded it: "Uploaded 11:53", "Waiting", "Never", "Mock capture: never
   * uploaded". Null from a backend that sends none; the page then shows the state as it came. */
  word: string | null;
}

/** Whether a take has its time-aligned copy. Every sentence in it was composed by the backend. */
export interface TakeAlignment {
  /** `waiting`, `aligning`, `aligned`, `failed` (an attempt did not finish; it is tried again), `refused` (the
   * aligner decided the take cannot be aligned; nothing tries it again by itself), `not_needed` (a take that is
   * never aligned) or `switched_off` (left alone because the station has time alignment switched off), or a word
   * this page does not know. */
  state: string;
  /** The column's word for the state; null from a backend that sends none, and the state is then shown as it came. */
  word: string | null;
  /** Why, in one sentence, for a take that failed, was refused or is not needed; null otherwise. */
  reason: string | null;
  /** For a failed take: how often it was tried and when it is tried next; null otherwise. */
  note: string | null;
  /** Whether the take can be asked for: the backend offers it for one that failed, was refused, or was left
   * alone while time alignment is switched off. */
  again: boolean;
}

/** What the report says of the day's alignment as a whole. */
export interface ReportAlignment {
  /** How many of the day's takes failed to align or were refused. */
  not_aligned: number;
  /** The backend's sentence for that count; null when it is zero. */
  note: string | null;
  /** The backend's sentence while the station has time alignment switched off: that it is, and how many of the
   * day's takes that left without a copy. Null while it is on, and from a backend with no such switch. */
  off_note: string | null;
  /** The backend's sentence when takes of the day were left without timing evidence and the station file sets
   * no tracking latency: which setting is missing, and that setting it helps only later takes. Absent when the
   * backend has no such sentence to say. */
  latency_note?: string;
}

/** One take as the report lists it. Every sentence in it was composed by the backend. */
export interface ReportEpisode {
  /** The take's index in its session. */
  index: number;
  /** `<session id>/episode_<index>`: the id a pending take of the recording snapshot carries too. */
  episode_id: string;
  /** What became of the take: one of `DISPOSITIONS`, or a word this page does not know, which it shows as it is. */
  disposition: string;
  /** Its recorded length, in seconds. */
  duration_seconds: number;
  /** The task it shows: the corrected one when its task was corrected after recording. */
  task: string;
  /** The studio the take is labelled with, as corrected if it was; null or absent when none is recorded. */
  studio?: string | null;
  /** The free-text details recorded with the task; "" when none. */
  task_details: string;
  /** The operator who recorded it. */
  operator: string;
  /** The recorder's own notes on the take, as fixed sentences. */
  issues: string[];
  /** Whether the take was recorded in a practice batch. It keeps its outcome, is never uploaded, and is counted
   * under `practice` and in no outcome's count. False from a backend that does not say. */
  practice: boolean;
  /** What the capture checks decided, as recorded; null when nothing was decided. */
  qc_decision: string | null;
  /** The findings that decided what became of the take, one sentence each; for a pending take, why it waits. */
  reasons: string[];
  /** Findings that never decide, one sentence each. */
  warnings: string[];
  /** Tells the two kinds of rejected take apart: true when its media was removed, false when its data was left on
   * disk. Null when the backend did not say. */
  media_removed: boolean | null;
  /** Where the take's data is, relative to the recording output: `<session or group>/episode_<n>`, or
   * `_quarantine/<session>/episode_<n>` for a quarantined take. */
  location: string;
  /** Whether the take was uploaded; null from a backend that does not upload. */
  upload: TakeUpload | null;
  /** Whether the take has its time-aligned copy; null for a take with no data to align, and from a station that
   * does not time-align its takes. */
  alignment: TakeAlignment | null;
}

/** One recording session's takes of the day. */
export interface ReportSession {
  session_id: string;
  station: string | null;
  /** When the session was opened, as local `YYYY-MM-DDTHH:MM:SS`; null when its name does not say. */
  started_at: string | null;
  /** The session's takes that are data, by outcome. Practice takes are not among them. */
  by_disposition: Tally;
  /** The session's practice takes, whatever became of them. */
  practice: TallyEntry;
  episodes: ReportEpisode[];
  /** Take records the day does not count, one backend line each, naming the record's file: one that cannot be
   * read, or one found in a session folder it was not written for (a folder copied or renamed by hand). A session
   * whose records cannot be listed at all has one line that names no file. */
  problems: string[];
  /** What the backend noticed about the session that is no uncounted record, one sentence each: takes of one
   * folder that carry more than one studio. Empty from a backend that sends none. */
  notes: string[];
}

export interface DayReport {
  date: string;
  /** The station the report is limited to; null when it is not limited to one. */
  station: string | null;
  /** The day's takes that are data: how many, their recorded time, and each outcome's share. `practice` counts
   * the takes of practice batches apart: they are in none of the other three. */
  totals: { episodes: number; seconds: number; by_disposition: Tally; practice: TallyEntry };
  sessions: ReportSession[];
  /** How many of the day's takes are left without a time-aligned copy; null from a station that aligns none. */
  alignment: ReportAlignment | null;
}

/** `GET /api/day-report`, and with `saved` the reply to saving it. */
export interface DayReportReply {
  report: DayReport;
  /** The station's active and down time today, its blockers and the operator's notes. */
  uptime: StationUptime;
  today: string;
  station_in_use: string;
  /** Present after a save: the files written on the station. */
  saved?: { report: string; activity_log: string };
}

/** A task correction for a range of one session's episodes. */
export interface Correction {
  /** The session or routed group holding the episodes, relative to the recording output. */
  session: string;
  /** One episode number or a range, such as `3` or `2-7`. */
  episodes: string;
  task: string;
}

/** `POST /api/day-report/correct`. */
export interface CorrectionReply {
  session: string;
  updated: string[];
  /** Episodes of the range that hold no recorded data to relabel. */
  missing: string[];
  config_updated: boolean;
}

/** A studio correction for every take of one session or routed group. */
export interface StudioCorrection {
  /** The session or routed group to relabel, relative to the recording output. */
  session: string;
  /** The studio it was recorded in. */
  studio: string;
}

/** `POST /api/day-report/studio`. */
export interface StudioCorrectionReply {
  session: string;
  /** The label as stored: the name given, as one plain word in the task library's spelling. */
  studio: string;
  /** The episodes relabelled; empty when the session holds no recorded take. */
  updated: string[];
  config_updated: boolean;
}

/** A correction the backend refused, or could not write. */
export class CorrectionRefused extends SettingsHttpError {
  /** The takes and files that still carry the new label after a correction of the studio or of a task failed
   * part-way and could not put them back, as the backend names them; empty for every refusal that changed
   * nothing. */
  readonly leftChanged: string[];

  /** Keep the backend's sentence and what it says was left changed. */
  constructor(message: string, leftChanged: string[]) {
    super(message);
    this.leftChanged = leftChanged;
  }
}

/** The backend's reason for refusing a correction, with the labels it says a failed one left changed. */
async function correctionRefused(response: Response): Promise<CorrectionRefused> {
  let detail = `HTTP ${response.status}`;
  let leftChanged: string[] = [];
  try {
    const body = (await response.json()) as { detail?: unknown; left_changed?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
    // Anything but a list of names says nothing was left changed.
    if (Array.isArray(body.left_changed) && body.left_changed.every((name) => typeof name === "string")) leftChanged = body.left_changed;
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  return new CorrectionRefused(detail, leftChanged);
}

/** The backend's public reason for a refusal, or the HTTP status when it gave none. */
async function failureOf(response: Response): Promise<SettingsHttpError> {
  let detail = `HTTP ${response.status}`;
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  return new SettingsHttpError(detail);
}

/** A list of sentences as sent, or none when the backend sent no such list. */
function sentences(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

/** Whether `value` is a JSON object. */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Whether a take was uploaded, as sent; null when the backend does not say. */
function parseUpload(value: unknown): TakeUpload | null {
  if (!isRecord(value) || typeof value.state !== "string") return null;
  return { state: value.state, at: typeof value.at === "string" ? value.at : null, word: typeof value.word === "string" ? value.word : null };
}

/** Whether a take has its time-aligned copy, as sent; null when the backend does not say. */
function parseAlignment(value: unknown): TakeAlignment | null {
  if (!isRecord(value) || typeof value.state !== "string") return null;
  const text = (item: unknown): string | null => (typeof item === "string" && item !== "" ? item : null);
  return { state: value.state, word: text(value.word), reason: text(value.reason), note: text(value.note), again: value.again === true };
}

/** The day's count of takes without a time-aligned copy, as sent; null when the backend does not say. */
function parseReportAlignment(value: unknown): ReportAlignment | null {
  if (!isRecord(value) || typeof value.not_aligned !== "number") return null;
  const text = (item: unknown): string | null => (typeof item === "string" && item !== "" ? item : null);
  const latency = text(value.latency_note);
  return { not_aligned: value.not_aligned, note: text(value.note), off_note: text(value.off_note), ...(latency !== null ? { latency_note: latency } : {}) };
}

/** One take with the fields a backend of another version can leave out filled in, so the dialog reads them
 * without guarding. A take whose disposition is not a word is refused: it could not be shown as anything. */
function parseEpisode(value: unknown): ReportEpisode {
  if (!isRecord(value) || typeof value.disposition !== "string" || typeof value.episode_id !== "string" || typeof value.location !== "string") {
    throw new SettingsParseError("day report is malformed");
  }
  return {
    ...(value as unknown as ReportEpisode),
    issues: sentences(value.issues),
    reasons: sentences(value.reasons),
    warnings: sentences(value.warnings),
    media_removed: typeof value.media_removed === "boolean" ? value.media_removed : null,
    practice: value.practice === true,
    upload: parseUpload(value.upload),
    alignment: parseAlignment(value.alignment),
  };
}

/** A count of practice takes with their time; none for a backend that sends none. */
function parsePractice(value: unknown): TallyEntry {
  const sent = isRecord(value) ? value : {};
  return { count: typeof sent.count === "number" ? sent.count : 0, seconds: typeof sent.seconds === "number" ? sent.seconds : 0 };
}

/** One session with its takes read by `parseEpisode`. */
function parseSession(value: unknown): ReportSession {
  if (!isRecord(value) || !Array.isArray(value.episodes) || !isRecord(value.by_disposition)) throw new SettingsParseError("day report is malformed");
  return { ...(value as unknown as ReportSession), practice: parsePractice(value.practice), episodes: value.episodes.map(parseEpisode), problems: sentences(value.problems), notes: sentences(value.notes) };
}

/** Checks the parts the dialog reads without guarding, and fills in what a backend of another version leaves out. */
export function parseReply(value: unknown): DayReportReply {
  const record = isRecord(value) ? value : {};
  const report = record.report;
  if (!isRecord(report) || !Array.isArray(report.sessions) || !isRecord(report.totals) || !isRecord(report.totals.by_disposition)) {
    throw new SettingsParseError("day report is malformed");
  }
  parseUptime(record.uptime);
  const totals = { ...(report.totals as unknown as DayReport["totals"]), practice: parsePractice(report.totals.practice) };
  return {
    ...(value as DayReportReply),
    report: { ...(report as unknown as DayReport), totals, sessions: report.sessions.map(parseSession), alignment: parseReportAlignment(report.alignment) },
  };
}

/** The headers of a change: the credential and the JSON type. */
function jsonHeaders(controlToken: string): Record<string, string> {
  return { "content-type": "application/json", "X-Control-Token": controlToken };
}

/** Read today's report for the station in use. */
export function fetchDayReport(controlToken: string, signal?: AbortSignal): Promise<DayReportReply> {
  // Given a change's bound: the report walks every session of the day on disk.
  return withTimeout(signal, CHANGE_TIMEOUT_MS, async (bounded) => {
    const response = await fetch("/api/day-report", { signal: bounded, headers: { "X-Control-Token": controlToken } });
    if (!response.ok) throw await failureOf(response);
    return parseReply(await response.json());
  });
}

/** Save today's report on the station and bring its activity log up to date. */
export function saveDayReport(controlToken: string): Promise<DayReportReply> {
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (signal) => {
    const response = await fetch("/api/day-report/save", { method: "POST", signal, headers: jsonHeaders(controlToken), body: "{}" });
    if (!response.ok) throw await failureOf(response);
    return parseReply(await response.json());
  });
}

/** Correct the task of a range of a session's episodes. */
export function correctSession(controlToken: string, correction: Correction): Promise<CorrectionReply> {
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (signal) => {
    const response = await fetch("/api/day-report/correct", { method: "POST", signal, headers: jsonHeaders(controlToken), body: JSON.stringify(correction) });
    if (!response.ok) throw await correctionRefused(response);
    const body = (await response.json()) as Partial<CorrectionReply>;
    if (!Array.isArray(body.updated) || !Array.isArray(body.missing)) throw new SettingsParseError("correction reply is malformed");
    return body as CorrectionReply;
  });
}

/** Correct the studio a whole session is labelled with. The label changes where the session lies; nothing is moved. */
export function correctStudio(controlToken: string, correction: StudioCorrection): Promise<StudioCorrectionReply> {
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (signal) => {
    const response = await fetch("/api/day-report/studio", { method: "POST", signal, headers: jsonHeaders(controlToken), body: JSON.stringify(correction) });
    if (!response.ok) throw await correctionRefused(response);
    const body = (await response.json()) as Partial<StudioCorrectionReply>;
    if (typeof body.studio !== "string" || !Array.isArray(body.updated)) throw new SettingsParseError("studio correction reply is malformed");
    return body as StudioCorrectionReply;
  });
}

/** Ask for a take that failed to align, or was refused, to be aligned again: its count of failed attempts starts
 * over and it is queued behind the takes already waiting. Answers with the take's state as it then stands. The
 * backend refuses, with a sentence, for a take in any other state. */
export function alignAgain(controlToken: string, episodeId: string): Promise<TakeAlignment> {
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (signal) => {
    const response = await fetch("/api/day-report/align", { method: "POST", signal, headers: jsonHeaders(controlToken), body: JSON.stringify({ episode_id: episodeId }) });
    if (!response.ok) throw await failureOf(response);
    const alignment = parseAlignment(((await response.json()) as { alignment?: unknown }).alignment);
    if (alignment === null) throw new SettingsParseError("alignment reply is malformed");
    return alignment;
  });
}
