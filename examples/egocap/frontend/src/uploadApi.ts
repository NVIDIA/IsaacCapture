// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Upload of finished recordings to the station's remote storage (`/api/upload`): the one answer the Upload tab,
 * the header's line and End of day read, and the commands they send.
 *
 * Every sentence in an answer is the backend's and is shown as sent. No answer holds an address, a bucket, a
 * folder or any part of a key: what was typed is told only as "set", when and by whom. The two calls that carry
 * something typed (`saveUploadSettings`, `saveUploadKey`) put it in the request's body and nowhere else: not in
 * the address, not in an error, not in a log line. An error's message is the backend's fixed sentence, the HTTP
 * status or one of this page's own fixed sentences, never anything of the request or of an answer's body: an
 * answer that is not what the backend sends is not quoted (`UPLOAD_UNREADABLE_ANSWER`), and `uploadFailure`
 * gives the sentence to show for whatever a call rejected with.
 *
 * Every call carries the run's control token in the `X-Control-Token` header, is kept out of the browser's
 * cache, and refuses to follow a redirect: a request that holds a key is sent to the station and nowhere else.
 */
import { CHANGE_TIMEOUT_MS, READ_TIMEOUT_MS, withTimeout } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

/** The one state the Upload tab is in. A backend of another version can send a word that is not listed; the
 * page then still shows that answer's sentences. */
export type UploadState =
  | "not_set_up"
  | "settings_refused"
  | "needs_key"
  | "key_forgotten"
  | "key_run_out"
  | "key_dropped"
  | "key_lost"
  | "needs_test"
  | "testing"
  | "test_failed"
  | "held"
  | "waiting"
  | "queued"
  | "uploading"
  | "paused_recording"
  | "trying_again"
  | "settling"
  | "stopped"
  | "paused"
  | "takes_held"
  | "held_back"
  | "up_to_date"
  | "unavailable";

/** A button the state line offers, by the id the backend sends. */
export type UploadAction = "set_up" | "enter_settings" | "change_settings" | "enter_key" | "replace_key" | "test" | "stop_test" | "upload_now" | "pause" | "resume";

/** Every action this page has a button for, so one it does not know is left out instead of drawn blank. */
export const UPLOAD_ACTIONS: readonly UploadAction[] = ["set_up", "enter_settings", "change_settings", "enter_key", "replace_key", "test", "stop_test", "upload_now", "pause", "resume"];

/** The shape drawn beside upload's line in the header, so its state is not told by colour alone. */
export type UploadLineShape = "off" | "waiting" | "active" | "paused" | "retry" | "attention" | "ok";

/** An extra line above the state line: `remote` (the page is open on another device), `address` (it is open on
 * the station computer, at an address that does not name it), `memory` (the station has no keychain, so the key
 * is held in memory), `key_left` (an earlier key may still be in a keychain that could not be reached), `mock`
 * (the station records from mock capture, whose takes are never uploaded), `practice` (how many takes of
 * practice batches are held back on the station, which are never uploaded), `takes_held` (takes are held over a
 * file that cannot be sent as it is, while others wait or are being sent), `held_back` (an operator holds batches
 * back, while the state line is about something else) or `state_unreadable` (upload's own record could not be
 * read when the station's services started). */
export interface UploadNotice {
  /** Which notice it is. */
  id: string;
  /** Its sentence. */
  headline: string;
  /** The line under it. */
  detail: string;
}

/** Upload's one line in the header of the page. */
export interface UploadLine {
  /** The words, as sent. */
  text: string;
  /** One of `UploadLineShape`, or a word this page does not know. */
  shape: string;
}

/** One check of the connection test. */
export interface UploadCheck {
  /** The check's name for the backend, such as `folder_kept`. */
  id: string;
  /** The group it is listed under: `reaching` or `writing`. */
  group: string;
  /** What is checked, in the operator's words. */
  title: string;
  /** `waiting` (not reached), `running`, `passed`, `warning` or `failed`. */
  state: string;
  /** The finding in a word or two. */
  word: string;
  /** The finding as a sentence; empty for a check not reached. */
  sentence: string;
  /** What to check, in order, when it failed. */
  steps: string[];
}

/** The checks of one group of the connection test. */
export interface UploadCheckGroup {
  /** `reaching` or `writing`. */
  id: string;
  /** The group's heading. */
  title: string;
  /** A line beside the heading; empty for none. */
  note: string;
  /** Its checks, in the order they are made. */
  checks: UploadCheck[];
}

/** The connection test: the one running now, else the last one made. */
export interface UploadTest {
  /** Whether a test is running now. */
  running: boolean;
  /** How many checks have a finding. */
  checked: number;
  /** How many checks the test has. */
  of: number;
  /** Whether it passed; null while it runs or when none was made. */
  passed: boolean | null;
  /** Whether it was made with the settings and the key now in force. */
  current: boolean;
  /** When it ended, as the backend stored it; null for none. */
  at: string | null;
  /** The checks, in their groups. */
  groups: UploadCheckGroup[];
  /** The text "Copy the test report" copies; empty while there is none. It holds no address, folder or key. */
  report: string;
  /** The sentence under that button. */
  report_note: string;
}

/** One batch as the tab lists it. */
export interface UploadBatch {
  /** The recording session's id. */
  id: string;
  /** Its name, such as "Today, batch 1". */
  name: string;
  /** When it was recorded and what it holds, as a sentence. */
  sentence: string;
  /** Its state in a word or two, such as "Uploading" or "Uploaded at 14:08". */
  word: string;
  /** `waiting`, `next`, `not_yet`, `uploading`, `paused`, `trying_again` (a request waits to be tried again, or
   * uploading stopped and is tried again by itself), `stopped`, `waiting_for_key`,
   * `will_wait`, `uploaded`, `nothing`, `mock` (it holds only takes recorded with mock capture), `practice`
   * (it was started as a practice batch, so nothing of it is uploaded) or `held_back` (an operator holds it
   * back, and something of it is not uploaded). */
  state: string;
  /** How far it is, such as "22 of 38 takes, 2.3 GB of 4.0 GB"; empty when it has nothing to upload. */
  progress: string;
  /** Whether this station's recorder has it open; an open batch is never uploaded. */
  open: boolean;
  /** How many takes of it are uploaded. */
  takes: number;
  /** How many of them were sent. */
  takes_uploaded: number;
  /** How many time-aligned copies of its kept takes there are. */
  copies: number;
  /** How many of them were sent. */
  copies_uploaded: number;
  /** The size of what is uploaded, in bytes. */
  bytes: number;
  /** How much of it was sent, in bytes. */
  bytes_uploaded: number;
  /** Takes that are never uploaded, counted by why: `pending`, `rejected`, `discarded`, `calibration`, `mock`,
   * `practice` (recorded in a practice batch), `odd` (held: one of the take's files cannot be sent as it is),
   * `missing`. */
  never: Record<string, number>;
  /** Whether an operator holds it back: no more takes of it are uploaded until it is released. */
  held: boolean;
  /** Whether it can be held back: false for a batch whose takes never leave the station anyway. */
  can_hold: boolean;
}

/** Where recordings go, as the set-up says it: that it is set, never what to. */
export interface UploadSettingsSetup {
  /** What stands in the row, as sent. */
  sentence: string;
  /** Whether the station has saved settings. */
  set: boolean;
  /** Each setting by name and whether it is set; never its value. */
  which: Record<string, boolean>;
}

/** The access key, as the set-up says it: that there is one, never any part of it. */
export interface UploadKeySetup {
  /** What stands in the row, as sent. */
  sentence: string;
  /** Whether the station holds a key. */
  present: boolean;
  /** `keychain` or `memory`; null when there is none. */
  where: string | null;
}

/** The connection, as the set-up says it. */
export interface UploadConnectionSetup {
  /** What stands in the row, as sent. */
  sentence: string;
  /** Whether Test connection can be pressed: there are settings and a key. */
  testable: boolean;
}

/** The set-up: where recordings go, the access key and the connection. */
export interface UploadSetup {
  /** Where recordings go. */
  settings: UploadSettingsSetup;
  /** The access key. */
  key: UploadKeySetup;
  /** The connection. */
  connection: UploadConnectionSetup;
}

/** The "Upload automatically" switch. */
export interface UploadSwitch {
  /** Whether it is on. */
  on: boolean;
  /** The sentence under it, as sent. */
  sentence: string;
  /** Why it cannot be switched on from this page now, as sent; null when it can, and always while it is on:
   * switching off is never held. */
  held: string | null;
}

/** Where one kind of take is uploaded to. */
export interface UploadRule {
  /** The kind of take, such as "Kept". */
  take: string;
  /** Where it goes, such as "The folder for kept takes" or "Nowhere". */
  to: string;
}

/** The takes that are held because a file in them cannot be sent as it is, counted apart from what waits. */
export interface UploadHeld {
  /** How many batches hold such takes. */
  batches: number;
  /** How many takes are held. */
  takes: number;
}

/** The batches an operator holds back, counted apart from what waits. */
export interface UploadHeldBack {
  /** How many batches are held back. */
  batches: number;
  /** How many takes of them are not uploaded. */
  takes: number;
}

/** `GET /api/upload`, and the answer to every command. */
export interface UploadStatus {
  /** Whether this browser is the station computer, the only place a key or a storage setting may be typed. */
  at_station: boolean;
  /** One of `UploadState`, or a word this page does not know. */
  state: string;
  /** The state line's sentence. */
  headline: string;
  /** The line under it; empty for none. */
  detail: string;
  /** The buttons the state line offers, the main one first. */
  actions: string[];
  /** What to check, in order, when the state is a failure. */
  steps: string[];
  /** Extra lines above the state line. */
  notices: UploadNotice[];
  /** Upload's line in the header. */
  line: UploadLine;
  /** Whether the station could upload if asked to; false holds Upload now and the switch. */
  ready: boolean;
  /** The sentence beside the held controls; null when nothing is held. */
  held: string | null;
  /** The "Upload automatically" switch and the sentence under it. */
  auto: UploadSwitch;
  /** What saving the day's report will do to the batch that is open, as sent: a sentence while saving would end
   * it so that it is uploaded, null while saving would end nothing. */
  end_of_day: string | null;
  /** Whether a take is being recorded now. */
  recording: boolean;
  /** When uploading that stopped is tried again by itself, as the backend stored it; null in every other state
   * and for a stop that waits for Retry now. The state line's sentences say the same, with the reason. */
  again_at: string | null;
  /** The set-up rows. */
  setup: UploadSetup;
  /** The connection test. */
  test: UploadTest;
  /** The batches, oldest first. */
  batches: UploadBatch[];
  /** The sentence above the list of batches. */
  batches_note: string;
  /** The sentence under it: what is never uploaded. */
  never_note: string;
  /** How many earlier batches, uploaded whole, the list leaves out. */
  older_uploaded: number;
  /** The takes held over a file that cannot be sent as it is; the backend's sentences say what to do. */
  takes_held: UploadHeld;
  /** The batches an operator holds back; the header's line, the state line or the notice `held_back` says it in
   * the backend's words while there are any. */
  held_back: UploadHeldBack;
  /** How many takes of practice batches the listed batches hold: recorded and never uploaded. The notice
   * `practice` says it in the backend's words while there are any. */
  practice_takes: number;
  /** The backend's sentence while takes are still to send whose record does not say whether they are practice
   * takes: how many, and that they are sent as real takes. Null when there is none. */
  unmarked_note: string | null;
  /** The backend's sentence while kept takes have no time-aligned copy because their alignment failed or was
   * refused: how many, and that they are uploaded without one. Null when there is none. */
  unaligned_note: string | null;
  /** Where each kind of take is uploaded to. */
  what_goes_where: UploadRule[];
  /** The sentence under that list. */
  what_goes_where_note: string;
}

/** The answer to `POST /api/upload/end-of-day`. */
export interface UploadEndOfDay extends UploadStatus {
  /** Whether End of day ended the open batch so that it is uploaded. */
  ended_open_batch: boolean;
  /** The backend's sentence for what it did with the open batch: that it ended it, or that it left it open
   * because it is held back. Null when there is nothing to say. */
  ended_sentence: string | null;
}

/** Where recordings go, as typed or imported: the names of `PUT /api/upload/settings`. A value is text, a
 * number, or whatever an imported file holds, which the backend judges. */
export type UploadSettingsValues = Record<string, unknown>;

/** One save of where recordings go. */
export interface UploadSettingsChange {
  /** The values, by the backend's names. */
  settings: UploadSettingsValues;
  /** True keeps every saved value `settings` does not name; false replaces them all. */
  merge: boolean;
  /** Who saves, shown later as "saved by"; null when the page has no operator name. */
  operator: string | null;
}

/** An access key as it is handed out. Sent once, in a request body, and kept nowhere on the page. */
export interface UploadKey {
  /** The first part. */
  access_key_id: string;
  /** The second part. */
  secret_key: string;
  /** The third part of a key that runs out; left out for a key that does not. */
  session_token?: string;
}

/** A refusal of an upload route: `message` is the backend's sentence, or the HTTP status when it sent none. */
export class UploadHttpError extends SettingsHttpError {
  /** The setting or key part a 400 names, such as `endpoint` or `secret_key`; null otherwise. */
  readonly field: string | null;
  /** Why a command was refused (409), such as `not_ready`; null otherwise. */
  readonly reason: string | null;

  /** Keep the sentence, the status and what the refusal names. Nothing of the request is kept. */
  constructor(message: string, status: number, field: string | null = null, reason: string | null = null) {
    super(message, status);
    this.field = field;
    this.reason = reason;
  }
}

/** What the page says when a chosen settings file is not one. Fixed words: a parser's own message quotes the
 * file, and the file holds the storage's address. */
export const NOT_A_SETTINGS_FILE = "This file is not a settings file. Import the file your team hands out.";

/** What the page says of a settings file that holds something named like a key. Fixed words; nothing of the file
 * is kept or sent. */
export const SETTINGS_FILE_HOLDS_KEY = "This file holds something named like a key, so nothing of it was read in or sent. Take the key out of the file: a key is entered in its own boxes, never in the settings file.";

/** What the page says of a settings file larger than the backend takes; such a file is not read at all. */
export const SETTINGS_FILE_TOO_LARGE = "This file is too large to be a settings file, so it was not read.";

/** What the page says of a certificate authority file larger than the backend takes; it is not read at all. */
export const AUTHORITY_FILE_TOO_LARGE = "This file is too large to be a certificate authority file, so it was not read.";

/** The largest settings file the page reads: the size of the request the backend takes for the settings. */
export const MAX_SETTINGS_FILE_BYTES = 512 * 1024;

/** The largest certificate authority file the page reads: the backend's bound on its text. */
export const MAX_AUTHORITY_FILE_BYTES = 256 * 1024;

/** The settings by the backend's names: what a settings file may set. */
export const UPLOAD_SETTING_NAMES: readonly string[] = [
  "endpoint",
  "bucket",
  "region",
  "kept_folder",
  "aligned_folder",
  "flagged_folder",
  "addressing_style",
  "ca_pem",
  "proxy",
  "connect_timeout_s",
  "read_timeout_s",
  "part_size_mb",
  "parts_at_once",
  "speed_limit_mb_s",
  "attempts",
];

/** What a file the station saved carries besides the settings; the backend accepts and ignores these. */
const RECORD_NAMES: readonly string[] = ["egocap_upload_settings", "revision", "saved_at", "saved_by"];

/** The words by which the backend takes a name for a key's. A file with such a name is refused by the page
 * before the backend is asked, so the key in it is neither kept by the page nor sent anywhere. */
const KEY_WORDS: readonly string[] = ["key", "secret", "token", "password", "credential"];

/** Whether a name reads like a key's, by the backend's rule. */
function readsLikeAKey(name: string): boolean {
  const lower = name.toLowerCase();
  return KEY_WORDS.some((word) => lower.includes(word));
}

/** Whether anything inside `value` is named like a key. */
function holdsKeyName(value: unknown): boolean {
  if (Array.isArray(value)) return value.some(holdsKeyName);
  if (!isRecord(value)) return false;
  return Object.entries(value).some(([name, inner]) => readsLikeAKey(name) || holdsKeyName(inner));
}

/** The settings an imported file holds, for the backend to judge. Rejects with `NOT_A_SETTINGS_FILE` for text
 * that is not a JSON object, and with `SETTINGS_FILE_HOLDS_KEY` for a file in which anything but a setting is
 * named like a key, at any depth; nothing of the file is put in the error, and nothing of a refused file is
 * returned. */
export function readSettingsFile(text: string): UploadSettingsValues {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new SettingsParseError(NOT_A_SETTINGS_FILE);
  }
  if (!isRecord(parsed)) throw new SettingsParseError(NOT_A_SETTINGS_FILE);
  for (const [name, value] of Object.entries(parsed)) {
    const known = UPLOAD_SETTING_NAMES.includes(name) || RECORD_NAMES.includes(name);
    if ((!known && readsLikeAKey(name)) || holdsKeyName(value)) throw new SettingsParseError(SETTINGS_FILE_HOLDS_KEY);
  }
  return parsed;
}

/** Whether `value` is a JSON object. */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** A list of sentences as sent, or none when the backend sent no such list. */
function sentences(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

/** Text as sent, or `fallback` when the backend sent none. */
function textOf(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

/** A count as sent, or zero. */
function numberOf(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

/** One check with every field present. */
function parseCheck(value: unknown): UploadCheck {
  const record = isRecord(value) ? value : {};
  return {
    id: textOf(record.id),
    group: textOf(record.group),
    title: textOf(record.title),
    state: textOf(record.state, "waiting"),
    word: textOf(record.word),
    sentence: textOf(record.sentence),
    steps: sentences(record.steps),
  };
}

/** The connection test with every field present; a backend that sent none reads as "no test was made". */
function parseTest(value: unknown): UploadTest {
  const record = isRecord(value) ? value : {};
  const groups = Array.isArray(record.groups) ? record.groups.filter(isRecord) : [];
  return {
    running: record.running === true,
    checked: numberOf(record.checked),
    of: numberOf(record.of),
    passed: typeof record.passed === "boolean" ? record.passed : null,
    current: record.current === true,
    at: typeof record.at === "string" ? record.at : null,
    groups: groups.map((group) => ({
      id: textOf(group.id),
      title: textOf(group.title),
      note: textOf(group.note),
      checks: Array.isArray(group.checks) ? group.checks.map(parseCheck) : [],
    })),
    report: textOf(record.report),
    report_note: textOf(record.report_note),
  };
}

/** One batch with every field present. A batch with no id is refused: its row could not be told from another. */
function parseBatch(value: unknown): UploadBatch {
  if (!isRecord(value) || typeof value.id !== "string") throw new SettingsParseError(UPLOAD_UNREADABLE_ANSWER);
  const never = isRecord(value.never) ? value.never : {};
  return {
    id: value.id,
    name: textOf(value.name, value.id),
    sentence: textOf(value.sentence),
    word: textOf(value.word),
    state: textOf(value.state, "waiting"),
    progress: textOf(value.progress),
    open: value.open === true,
    takes: numberOf(value.takes),
    takes_uploaded: numberOf(value.takes_uploaded),
    copies: numberOf(value.copies),
    copies_uploaded: numberOf(value.copies_uploaded),
    bytes: numberOf(value.bytes),
    bytes_uploaded: numberOf(value.bytes_uploaded),
    never: Object.fromEntries(Object.entries(never).filter((entry): entry is [string, number] => typeof entry[1] === "number")),
    // Read strictly: a backend that says neither offers no hold, and a batch is never drawn as held by mistake.
    held: value.held === true,
    can_hold: value.can_hold === true,
  };
}

/** One row of the set-up; a row with no sentence is refused, since the sentence is all the row says. */
function parsePart(value: unknown): Record<string, unknown> & { sentence: string } {
  if (!isRecord(value) || typeof value.sentence !== "string") throw new SettingsParseError(UPLOAD_UNREADABLE_ANSWER);
  return value as Record<string, unknown> & { sentence: string };
}

/** The set-up rows, each flag read strictly: anything but `true` is "not set", "no key", "cannot be tested". */
function parseSetup(value: unknown): UploadSetup {
  const record = isRecord(value) ? value : {};
  const [settings, key, connection] = [parsePart(record.settings), parsePart(record.key), parsePart(record.connection)];
  const which = isRecord(settings.which) ? settings.which : {};
  return {
    settings: { sentence: settings.sentence, set: settings.set === true, which: Object.fromEntries(Object.entries(which).map(([name, set]) => [name, set === true])) },
    key: { sentence: key.sentence, present: key.present === true, where: typeof key.where === "string" ? key.where : null },
    connection: { sentence: connection.sentence, testable: connection.testable === true },
  };
}

/** Checks the parts the page reads without guarding and fills in what a backend of another version leaves out.
 * Only what is listed here is kept, so a field this page does not know never reaches the screen. */
export function parseUploadStatus(value: unknown): UploadStatus {
  if (!isRecord(value) || typeof value.state !== "string" || typeof value.headline !== "string") throw new SettingsParseError(UPLOAD_UNREADABLE_ANSWER);
  const line = isRecord(value.line) ? value.line : {};
  const auto = isRecord(value.auto) ? value.auto : {};
  const notices = Array.isArray(value.notices) ? value.notices.filter(isRecord) : [];
  const rules = Array.isArray(value.what_goes_where) ? value.what_goes_where.filter(isRecord) : [];
  const held = isRecord(value.takes_held) ? value.takes_held : {};
  const heldBack = isRecord(value.held_back) ? value.held_back : {};
  return {
    // Anything but a plain "yes" holds the controls that type a key or a setting.
    at_station: value.at_station === true,
    state: value.state,
    headline: value.headline,
    detail: textOf(value.detail),
    actions: sentences(value.actions),
    steps: sentences(value.steps),
    notices: notices.map((notice) => ({ id: textOf(notice.id), headline: textOf(notice.headline), detail: textOf(notice.detail) })),
    line: { text: textOf(line.text, value.headline), shape: textOf(line.shape, "off") },
    ready: value.ready === true,
    held: typeof value.held === "string" ? value.held : null,
    auto: { on: auto.on === true, sentence: textOf(auto.sentence), held: typeof auto.held === "string" ? auto.held : null },
    end_of_day: typeof value.end_of_day === "string" ? value.end_of_day : null,
    recording: value.recording === true,
    again_at: typeof value.again_at === "string" && value.again_at !== "" ? value.again_at : null,
    setup: parseSetup(value.setup),
    test: parseTest(value.test),
    batches: Array.isArray(value.batches) ? value.batches.map(parseBatch) : [],
    batches_note: textOf(value.batches_note),
    never_note: textOf(value.never_note),
    older_uploaded: numberOf(value.older_uploaded),
    takes_held: { batches: numberOf(held.batches), takes: numberOf(held.takes) },
    held_back: { batches: numberOf(heldBack.batches), takes: numberOf(heldBack.takes) },
    practice_takes: numberOf(value.practice_takes),
    unmarked_note: typeof value.unmarked_note === "string" && value.unmarked_note !== "" ? value.unmarked_note : null,
    unaligned_note: typeof value.unaligned_note === "string" && value.unaligned_note !== "" ? value.unaligned_note : null,
    what_goes_where: rules.map((rule) => ({ take: textOf(rule.take), to: textOf(rule.to) })),
    what_goes_where_note: textOf(value.what_goes_where_note),
  };
}

/** The answer to End of day: the status, with whether the open batch was ended and the sentence for it. */
export function parseUploadEndOfDay(value: unknown): UploadEndOfDay {
  const status = parseUploadStatus(value);
  const record = value as Record<string, unknown>;
  return { ...status, ended_open_batch: record.ended_open_batch === true, ended_sentence: typeof record.ended_sentence === "string" ? record.ended_sentence : null };
}

/** The backend's sentence for a refusal with what it names, or the HTTP status when it sent no sentence. */
async function failureOf(response: Response): Promise<UploadHttpError> {
  let [detail, field, reason]: [string, string | null, string | null] = [`HTTP ${response.status}`, null, null];
  try {
    const body = (await response.json()) as { detail?: unknown; field?: unknown; reason?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
    if (typeof body.field === "string") field = body.field;
    if (typeof body.reason === "string") reason = body.reason;
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  return new UploadHttpError(detail, response.status, field, reason);
}

/** What the page says when the station answered with something that is not its answer. Fixed words: a reader's
 * own message quotes what it was given, and something between the page and the station could answer with what
 * the page sent. */
export const UPLOAD_UNREADABLE_ANSWER = "The station's answer could not be read, so this page does not know whether anything changed. Look at upload's state before trying again.";

/** What the page says when a request failed for a reason neither the backend nor this page worded: the station
 * could not be reached, or the browser refused the request. The browser's own message is not shown. */
export const UPLOAD_NOT_REACHED = "The station could not be reached.";

/** The sentence to show for whatever an upload call rejected with: the backend's sentence or the HTTP status, a
 * fixed sentence of this page's, and for anything else `UPLOAD_NOT_REACHED`. No other error's message reaches
 * the screen, so none can carry anything of a request or of an answer's body there. */
export function uploadFailure(error: unknown): string {
  return error instanceof SettingsHttpError || error instanceof SettingsParseError ? error.message : UPLOAD_NOT_REACHED;
}

/** What every upload request is sent with: never kept by the browser (an answer says whether a key exists), and
 * never sent on to another address than the one asked for. */
const NO_TRACE = { cache: "no-store", redirect: "error" } as const;

/** The answer of a request as `parse` reads it. A refusal rejects with the backend's sentence; an answer that is
 * not JSON, or not what `parse` takes, rejects with fixed words. */
async function answerOf<T>(response: Response, parse: (value: unknown) => T): Promise<T> {
  if (!response.ok) throw await failureOf(response);
  let value: unknown;
  try {
    value = await response.json();
  } catch {
    throw new SettingsParseError(UPLOAD_UNREADABLE_ANSWER);
  }
  return parse(value);
}

/** Send one change and read the status it answers with. The body is the only place `body` goes. */
function change<T>(controlToken: string, method: "PUT" | "POST", path: string, body: unknown, parse: (value: unknown) => T): Promise<T> {
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (signal) => {
    const response = await fetch(path, { method, signal, ...NO_TRACE, headers: { "content-type": "application/json", "X-Control-Token": controlToken }, body: JSON.stringify(body) });
    return answerOf(response, parse);
  });
}

/** One of the commands any device may send. */
function command(controlToken: string, name: string, body: Record<string, unknown> = {}): Promise<UploadStatus> {
  return change(controlToken, "POST", `/api/upload/${name}`, body, parseUploadStatus);
}

/** The operator's name as a request carries it: left out when the page has none. */
function who(operator: string | null): { operator?: string } {
  return operator === null || operator === "" ? {} : { operator };
}

/** Read everything the Upload tab shows. */
export function fetchUpload(controlToken: string, signal?: AbortSignal): Promise<UploadStatus> {
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch("/api/upload", { signal: bounded, ...NO_TRACE, headers: { "X-Control-Token": controlToken } });
    return answerOf(response, parseUploadStatus);
  });
}

/** Save where recordings go. Answered only at the station computer; a refused value is named by `field` and
 * never repeated. */
export function saveUploadSettings(controlToken: string, { settings, merge, operator }: UploadSettingsChange): Promise<UploadStatus> {
  return change(controlToken, "PUT", "/api/upload/settings", { settings, merge, ...who(operator) }, parseUploadStatus);
}

/** Hand the access key to the station's keychain. Answered only at the station computer. */
export function saveUploadKey(controlToken: string, key: UploadKey, operator: string | null): Promise<UploadStatus> {
  return change(controlToken, "PUT", "/api/upload/key", { ...key, ...who(operator) }, parseUploadStatus);
}

/** Remove the access key from the station. */
export function forgetUploadKey(controlToken: string, operator: string | null): Promise<UploadStatus> {
  return command(controlToken, "forget-key", who(operator));
}

/** Start the connection test; it then runs on the station, and the status says how far it is. */
export function startUploadTest(controlToken: string): Promise<UploadStatus> {
  return command(controlToken, "test");
}

/** Stop a connection test that is running. */
export function stopUploadTest(controlToken: string): Promise<UploadStatus> {
  return command(controlToken, "stop-test");
}

/** Switch "Upload automatically" on or off. */
export function setUploadAuto(controlToken: string, on: boolean): Promise<UploadStatus> {
  return command(controlToken, "auto", { on });
}

/** Upload what waits now. This is "Upload now" and "Retry now", and it lifts a pause. */
export function uploadNow(controlToken: string): Promise<UploadStatus> {
  return command(controlToken, "now");
}

/** Pause uploading until someone carries on. */
export function pauseUpload(controlToken: string): Promise<UploadStatus> {
  return command(controlToken, "pause");
}

/** Carry on after a pause. */
export function resumeUpload(controlToken: string): Promise<UploadStatus> {
  return command(controlToken, "resume");
}

/** Hold a batch back: no more takes of it are uploaded until it is released. `batch` is the batch's `id`. */
export function holdUploadBatch(controlToken: string, batch: string): Promise<UploadStatus> {
  return command(controlToken, "hold", { batch });
}

/** Release a batch that was held back: it is uploaded like every other from then on. */
export function releaseUploadBatch(controlToken: string, batch: string): Promise<UploadStatus> {
  return command(controlToken, "release", { batch });
}

/** Tell upload the day is ending, which the page does once the day's report is saved: with "Upload
 * automatically" on, the open batch is ended so it is uploaded. */
export function endOfDayUpload(controlToken: string): Promise<UploadEndOfDay> {
  return change(controlToken, "POST", "/api/upload/end-of-day", {}, parseUploadEndOfDay);
}

/** The calls the Upload tab, the header's line and End of day make; the page uses the real ones and tests pass
 * fakes. */
export interface UploadBackend {
  /** Reads the status. */
  load: (controlToken: string, signal?: AbortSignal) => Promise<UploadStatus>;
  /** Saves where recordings go. */
  saveSettings: (controlToken: string, change: UploadSettingsChange) => Promise<UploadStatus>;
  /** Hands the access key to the station. */
  saveKey: (controlToken: string, key: UploadKey, operator: string | null) => Promise<UploadStatus>;
  /** Removes the access key from the station. */
  forgetKey: (controlToken: string, operator: string | null) => Promise<UploadStatus>;
  /** Starts the connection test. */
  startTest: (controlToken: string) => Promise<UploadStatus>;
  /** Stops the connection test. */
  stopTest: (controlToken: string) => Promise<UploadStatus>;
  /** Switches "Upload automatically". */
  setAuto: (controlToken: string, on: boolean) => Promise<UploadStatus>;
  /** Uploads what waits now, also after a stop. */
  uploadNow: (controlToken: string) => Promise<UploadStatus>;
  /** Pauses uploading. */
  pause: (controlToken: string) => Promise<UploadStatus>;
  /** Carries on after a pause. */
  resume: (controlToken: string) => Promise<UploadStatus>;
  /** Holds a batch back, by its id. */
  holdBatch: (controlToken: string, batch: string) => Promise<UploadStatus>;
  /** Releases a batch that was held back, by its id. */
  releaseBatch: (controlToken: string, batch: string) => Promise<UploadStatus>;
  /** Tells upload the day is ending. */
  endOfDay: (controlToken: string) => Promise<UploadEndOfDay>;
}

/** The backend's own routes. */
export const REAL_UPLOAD_BACKEND: UploadBackend = {
  load: fetchUpload,
  saveSettings: saveUploadSettings,
  saveKey: saveUploadKey,
  forgetKey: forgetUploadKey,
  startTest: startUploadTest,
  stopTest: stopUploadTest,
  setAuto: setUploadAuto,
  uploadNow,
  pause: pauseUpload,
  resume: resumeUpload,
  holdBatch: holdUploadBatch,
  releaseBatch: releaseUploadBatch,
  endOfDay: endOfDayUpload,
};
