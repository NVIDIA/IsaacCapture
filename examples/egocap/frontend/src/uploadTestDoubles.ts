// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Upload answers for tests, and a backend in memory that gives them.
 *
 * Each answer is a whole `GET /api/upload` body as the backend's own code worded it for one moment of a made-up
 * station (two finished batches and an open one, on 9 March 2026), so every sentence here is one the backend
 * sends. They hold no address, bucket, folder or key, as no answer does. `waiting` is written out; every other
 * answer is written as what it changes of it.
 */
import { parseUploadStatus, type UploadBackend, type UploadEndOfDay, type UploadStatus } from "./uploadApi";

/** A body as the backend sends it, before the page has read it. */
export type RawAnswer = Record<string, unknown>;

/** The answers by name: a state of the tab, a kind of failed test (`failed_*`, `held_key_unknown`), a refused
 * place for the settings (`settings_*`), a station with no keychain (`memory`), the tab as another device sees it
 * (`remote` with the switch on, `remote_off` with it off), the tab opened on the station computer at an address
 * that does not name it (`address`), an uploader that could not start (`unavailable`), a station that records
 * from mock capture, whose takes are never uploaded (`mock_capture`), a stop that is tried again by itself
 * (`stopped_again`; `stopped` is one that waits for Retry now), an earlier key that may be left in a keychain
 * that could not be reached (`key_left`), a keychain that did not give the key back (`held_keychain`), a batch the
 * recorder let go a moment ago (`batch_let_go`), a last test that does not speak for the settings now in force
 * (`test_not_current`), an uploader that waits for the storage to answer a request an earlier run left on its way
 * (`settling`), a batch in which takes hold a file that cannot be sent as it is while others wait (`held_files`)
 * or are being sent (`held_while_uploading`), held takes with nothing else left to send (`takes_held`), a record
 * of upload that could not be read at the start (`state_unreadable`), a key forgotten because the station's
 * own random value was lost (`key_dropped_value_lost`), a batch an operator holds back while another waits
 * (`batch_held_back`), and one held back with nothing else left to send (`held_back`). */
export type UploadAnswerName =
  | "not_set_up"
  | "needs_key"
  | "needs_test"
  | "testing"
  | "waiting"
  | "queued"
  | "uploading"
  | "paused_recording"
  | "trying_again"
  | "stopped"
  | "stopped_again"
  | "paused"
  | "up_to_date"
  | "key_forgotten"
  | "key_run_out"
  | "key_dropped"
  | "key_lost"
  | "held_key_unknown"
  | "memory"
  | "remote"
  | "settings_in_source"
  | "settings_not_private"
  | "failed_unreachable"
  | "failed_certificate"
  | "failed_clock"
  | "failed_request_refused"
  | "failed_forbidden"
  | "remote_off"
  | "address"
  | "unavailable"
  | "mock_capture"
  | "key_left"
  | "held_keychain"
  | "batch_let_go"
  | "test_not_current"
  | "settling"
  | "held_files"
  | "takes_held"
  | "held_while_uploading"
  | "state_unreadable"
  | "key_dropped_value_lost"
  | "batch_held_back"
  | "held_back";

/** The batches of the base answer: two that wait and the open one, each of which can be held back. */
const WAITING_BATCHES = [
  { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Waiting", state: "waiting", progress: "0 of 38 takes, 0 KB of 4.0 GB", takes: 38, takes_uploaded: 0, copies: 37, copies_uploaded: 0, bytes: 4000000000, bytes_uploaded: 0, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
  { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Waiting", state: "waiting", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
  { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take can be uploaded once it is saved and checked.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
];

const WAITING: RawAnswer = {
  at_station: true,
  state: "waiting",
  headline: "2 batches are waiting to be uploaded: 75 takes, 7.9 GB.",
  detail: "Upload automatically is off, so nothing leaves this station until you press Upload now.",
  actions: ["upload_now"],
  steps: [],
  notices: [],
  line: { text: "Upload off: 2 batches waiting", shape: "waiting" },
  ready: true,
  held: null,
  auto: { on: false, sentence: "Off, and it stays off until someone switches it on.", held: null },
  end_of_day: null,
  paused: false,
  recording: false,
  again_at: null,
  setup: {
    settings: {
      set: true,
      saved_at: "2026-03-09T08:52:00-08:00",
      saved_by: "alex",
      which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
      sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
    },
    key: { present: true, where: "keychain", since: "2026-03-09T08:52:00-08:00", by: "alex", sentence: "In this computer's keychain since today at 08:52, saved by alex. It is never shown. Anyone using this computer's login can upload with it." },
    connection: { sentence: "Passed the test today at 08:57.", passed_at: "2026-03-09T08:57:00-08:00", testable: true },
  },
  test: {
    running: false,
    checked: 13,
    of: 13,
    passed: true,
    current: true,
    at: "2026-03-09T08:57:00-08:00",
    groups: [
      {
        id: "reaching",
        title: "Reaching the storage",
        note: "",
        checks: [
          { id: "settings", group: "reaching", title: "Storage settings", state: "passed", word: "In place", sentence: "Saved where they belong, readable by this station's login only.", steps: [] },
          { id: "address", group: "reaching", title: "Storage address", state: "passed", word: "Reachable", sentence: "Answered in 0.0 seconds.", steps: [] },
          { id: "secure", group: "reaching", title: "Secure connection", state: "passed", word: "Local", sentence: "The storage address is on this computer, so nothing crosses a network.", steps: [] },
          { id: "clock", group: "reaching", title: "This computer's clock", state: "passed", word: "Right", sentence: "1 second from the storage's clock.", steps: [] },
          { id: "key", group: "reaching", title: "Access key", state: "passed", word: "Accepted", sentence: "Accepted by the storage.", steps: [] },
        ],
      },
      {
        id: "writing",
        title: "Writing to the storage",
        note: "Only test files. No recording is touched.",
        checks: [
          { id: "folder_kept", group: "writing", title: "Folder for kept takes", state: "passed", word: "Can be written to", sentence: "A small test file was written and confirmed.", steps: [] },
          { id: "folder_aligned", group: "writing", title: "Folder for time-aligned copies", state: "passed", word: "Can be written to", sentence: "A small test file was written and confirmed.", steps: [] },
          { id: "folder_flagged", group: "writing", title: "Folder for flagged and quarantined takes", state: "passed", word: "Can be written to", sentence: "A small test file was written and confirmed.", steps: [] },
          { id: "parts", group: "writing", title: "A large file, sent in parts", state: "passed", word: "Works", sentence: "Two parts were written, joined and confirmed.", steps: [] },
          { id: "damage", group: "writing", title: "Damage on the way", state: "passed", word: "Checked on arrival", sentence: "The storage checks every file it receives and refuses a damaged one.", steps: [] },
          { id: "stopping", group: "writing", title: "Stopping part-way", state: "passed", word: "Clean", sentence: "An upload that is stopped leaves nothing behind on the storage.", steps: [] },
          { id: "rights", group: "writing", title: "What this key may do", state: "passed", word: "Upload only", sentence: "Upload only: it cannot list or delete. That is the safest kind. The test files stay in the storage's check folder.", steps: [] },
          { id: "speed", group: "writing", title: "Speed", state: "passed", word: "3 MB a second", sentence: "A batch of 4 GB takes about 21 minutes.", steps: [] },
        ],
      },
    ],
    report: "Upload connection test, today at 08:57\n- Storage settings: In place. Saved where they belong, readable by this station's login only.\n- Storage address: Reachable. Answered in 0.0 seconds.\n- Secure connection: Local. The storage address is on this computer, so nothing crosses a network.\n- This computer's clock: Right. 1 second from the storage's clock.\n- Access key: Accepted. Accepted by the storage.\n- Folder for kept takes: Can be written to. A small test file was written and confirmed.\n- Folder for time-aligned copies: Can be written to. A small test file was written and confirmed.\n- Folder for flagged and quarantined takes: Can be written to. A small test file was written and confirmed.\n- A large file, sent in parts: Works. Two parts were written, joined and confirmed.\n- Damage on the way: Checked on arrival. The storage checks every file it receives and refuses a damaged one.\n- Stopping part-way: Clean. An upload that is stopped leaves nothing behind on the storage.\n- What this key may do: Upload only. Upload only: it cannot list or delete. That is the safest kind. The test files stay in the storage's check folder.\n- Speed: 3 MB a second. A batch of 4 GB takes about 21 minutes.",
    report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
  },
  batches: WAITING_BATCHES,
  batches_note: "A take can be uploaded once it is saved and checked. Its batch is recorded as complete at the storage once it has ended.",
  waiting: { batches: 2, takes: 75, bytes: 7900000000 },
  takes_held: { batches: 0, takes: 0 },
  held_back: { batches: 0, takes: 0 },
  practice_takes: 0,
  unmarked_takes: 0,
  unmarked_note: null,
  unaligned_takes: 0,
  unaligned_note: null,
  older_uploaded: 0,
  never_note: "Never uploaded: pending, rejected and discarded takes, calibration takes, takes recorded with mock capture, and the day's report and notes. Time-aligned copies go to their own folder, and so do flagged and quarantined takes.",
  what_goes_where: [
    { take: "Kept", to: "The folder for kept takes" },
    { take: "Its time-aligned copy", to: "The folder for time-aligned copies" },
    { take: "Flagged", to: "The folder for flagged and quarantined takes" },
    { take: "Quarantined", to: "The folder for flagged and quarantined takes" },
    { take: "Pending", to: "Nowhere until it is recovered or discarded" },
    { take: "Rejected", to: "Nowhere" },
    { take: "Discarded", to: "Nowhere" },
    { take: "A calibration take", to: "Nowhere" },
    { take: "Recorded with mock capture", to: "Nowhere" },
  ],
  what_goes_where_note: "Flagged and quarantined takes are not time-aligned, so they have no aligned copy. Uploading moves nothing on this station. The day's report and notes are never uploaded.",
};

const BATCHES_NOT_SET_UP = [
  { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Waiting for a key", state: "waiting_for_key", progress: "0 of 38 takes, 0 KB of 4.0 GB", takes: 38, takes_uploaded: 0, copies: 37, copies_uploaded: 0, bytes: 4000000000, bytes_uploaded: 0, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
  { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Waiting for a key", state: "waiting_for_key", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
  { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Its takes wait here for a key.", word: "Will wait", state: "will_wait", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
];

const BATCHES_UPLOADING = [
  { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Uploading", state: "uploading", progress: "22 of 38 takes, 2.3 GB of 4.0 GB", takes: 38, takes_uploaded: 22, copies: 37, copies_uploaded: 21, bytes: 4000000000, bytes_uploaded: 2315789473, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
  { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Next", state: "next", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
  { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
];

const TEST_NOT_SET_UP = {
  running: false,
  checked: 0,
  of: 0,
  passed: null,
  current: false,
  at: null,
  groups: [
    { id: "reaching", title: "Reaching the storage", note: "", checks: [] },
    { id: "writing", title: "Writing to the storage", note: "Only test files. No recording is touched.", checks: [] },
  ],
  report: "",
  report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
};

const TEST_KEY_RUN_OUT = {
  running: false,
  checked: 13,
  of: 13,
  passed: true,
  current: false,
  at: "2026-03-09T08:57:00-08:00",
  groups: [
    {
      id: "reaching",
      title: "Reaching the storage",
      note: "",
      checks: [
        { id: "settings", group: "reaching", title: "Storage settings", state: "passed", word: "In place", sentence: "Saved where they belong, readable by this station's login only.", steps: [] },
        { id: "address", group: "reaching", title: "Storage address", state: "passed", word: "Reachable", sentence: "Answered in 0.0 seconds.", steps: [] },
        { id: "secure", group: "reaching", title: "Secure connection", state: "passed", word: "Local", sentence: "The storage address is on this computer, so nothing crosses a network.", steps: [] },
        { id: "clock", group: "reaching", title: "This computer's clock", state: "passed", word: "Right", sentence: "1 second from the storage's clock.", steps: [] },
        { id: "key", group: "reaching", title: "Access key", state: "passed", word: "Accepted", sentence: "Accepted by the storage.", steps: [] },
      ],
    },
    {
      id: "writing",
      title: "Writing to the storage",
      note: "Only test files. No recording is touched.",
      checks: [
        { id: "folder_kept", group: "writing", title: "Folder for kept takes", state: "passed", word: "Can be written to", sentence: "A small test file was written and confirmed.", steps: [] },
        { id: "folder_aligned", group: "writing", title: "Folder for time-aligned copies", state: "passed", word: "Can be written to", sentence: "A small test file was written and confirmed.", steps: [] },
        { id: "folder_flagged", group: "writing", title: "Folder for flagged and quarantined takes", state: "passed", word: "Can be written to", sentence: "A small test file was written and confirmed.", steps: [] },
        { id: "parts", group: "writing", title: "A large file, sent in parts", state: "passed", word: "Works", sentence: "Two parts were written, joined and confirmed.", steps: [] },
        { id: "damage", group: "writing", title: "Damage on the way", state: "passed", word: "Checked on arrival", sentence: "The storage checks every file it receives and refuses a damaged one.", steps: [] },
        { id: "stopping", group: "writing", title: "Stopping part-way", state: "passed", word: "Clean", sentence: "An upload that is stopped leaves nothing behind on the storage.", steps: [] },
        { id: "rights", group: "writing", title: "What this key may do", state: "passed", word: "Upload only", sentence: "Upload only: it cannot list or delete. That is the safest kind. The test files stay in the storage's check folder.", steps: [] },
        { id: "speed", group: "writing", title: "Speed", state: "passed", word: "3 MB a second", sentence: "A batch of 4 GB takes about 21 minutes.", steps: [] },
      ],
    },
  ],
  report: "Upload connection test, today at 08:57\n- Storage settings: In place. Saved where they belong, readable by this station's login only.\n- Storage address: Reachable. Answered in 0.0 seconds.\n- Secure connection: Local. The storage address is on this computer, so nothing crosses a network.\n- This computer's clock: Right. 1 second from the storage's clock.\n- Access key: Accepted. Accepted by the storage.\n- Folder for kept takes: Can be written to. A small test file was written and confirmed.\n- Folder for time-aligned copies: Can be written to. A small test file was written and confirmed.\n- Folder for flagged and quarantined takes: Can be written to. A small test file was written and confirmed.\n- A large file, sent in parts: Works. Two parts were written, joined and confirmed.\n- Damage on the way: Checked on arrival. The storage checks every file it receives and refuses a damaged one.\n- Stopping part-way: Clean. An upload that is stopped leaves nothing behind on the storage.\n- What this key may do: Upload only. Upload only: it cannot list or delete. That is the safest kind. The test files stay in the storage's check folder.\n- Speed: 3 MB a second. A batch of 4 GB takes about 21 minutes.",
  report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
};

const SETUP_NOT_SET_UP = {
  settings: { set: false, saved_at: null, saved_by: null, which: {}, sentence: "Not set on this station." },
  key: { present: false, where: null, since: null, by: null, sentence: "None on this station." },
  connection: { sentence: "Cannot be tested without a key.", passed_at: null, testable: false },
};

const SETUP_NEEDS_TEST = {
  settings: {
    set: true,
    saved_at: "2026-03-09T08:52:00-08:00",
    saved_by: "alex",
    which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
    sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
  },
  key: { present: true, where: "keychain", since: "2026-03-09T08:52:00-08:00", by: "alex", sentence: "In this computer's keychain since today at 08:52, saved by alex. It is never shown. Anyone using this computer's login can upload with it." },
  connection: { sentence: "Not tested with these settings and this key.", passed_at: null, testable: true },
};

const SETUP_HELD_KEY_UNKNOWN = {
  settings: {
    set: true,
    saved_at: "2026-03-09T08:52:00-08:00",
    saved_by: "alex",
    which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
    sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
  },
  key: { present: true, where: "keychain", since: "2026-03-09T08:52:00-08:00", by: "alex", sentence: "In this computer's keychain since today at 08:52, saved by alex. It is never shown. Anyone using this computer's login can upload with it." },
  connection: { sentence: "Failed the test today at 08:57.", passed_at: null, testable: true },
};

const SETUP_MEMORY = {
  settings: {
    set: true,
    saved_at: "2026-03-09T08:52:00-08:00",
    saved_by: "alex",
    which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
    sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
  },
  key: { present: true, where: "memory", since: "2026-03-09T08:52:00-08:00", by: "alex", sentence: "Held in memory since today at 08:52, entered by alex. This computer has no keychain the station can use, so the key is gone when the station's services stop. It is never shown." },
  connection: { sentence: "Passed the test today at 08:57.", passed_at: "2026-03-09T08:57:00-08:00", testable: true },
};

const SETUP_REMOTE = {
  settings: {
    set: true,
    saved_at: "2026-03-09T08:52:00-08:00",
    saved_by: "alex",
    which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
    sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown. They are changed at the station computer.",
  },
  key: { present: true, where: "keychain", since: "2026-03-09T08:52:00-08:00", by: "alex", sentence: "In the station computer's keychain since today at 08:52, saved by alex. It is never shown. A key is entered at the station computer." },
  connection: { sentence: "Passed the test today at 08:57.", passed_at: "2026-03-09T08:57:00-08:00", testable: true },
};

const WAITING_UPLOADING = { batches: 2, takes: 53, bytes: 5584210527 };

const WAITING_UP_TO_DATE = { batches: 0, takes: 0, bytes: 0 };

/** What the backend says under the count of batches held back. */
const HELD_BACK_DETAIL = "No more takes of a batch that is held back are uploaded, by Upload automatically, Upload now or a retry. What was uploaded of it before stays uploaded, and the batch's own files still go with those takes. Press Release on the batch when it may be uploaded.";

/** The first batch of the base answer, held back by an operator. */
const HELD_BACK_BATCH = { ...WAITING_BATCHES[0], sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB. Held back: no more takes of it are uploaded until it is released.", word: "Held back", state: "held_back", held: true };

const CHANGES: Record<Exclude<UploadAnswerName, "waiting">, RawAnswer> = {
  not_set_up: {
    state: "not_set_up",
    headline: "Upload is not set up on this station.",
    detail: "Recordings stay on this computer until it is. You need two things from your team: the storage settings file and an access key.",
    actions: ["set_up"],
    line: { text: "Upload not set up", shape: "off" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_NOT_SET_UP,
    test: TEST_NOT_SET_UP,
    batches: BATCHES_NOT_SET_UP,
  },
  needs_key: {
    state: "needs_key",
    headline: "Where recordings go is set. Enter the access key.",
    detail: "Nothing is uploaded from this station until a key is entered and the connection is tested.",
    actions: ["enter_key"],
    line: { text: "Upload waiting: no access key", shape: "waiting" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: {
      settings: {
        set: true,
        saved_at: "2026-03-09T08:52:00-08:00",
        saved_by: "alex",
        which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
        sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
      },
      key: { present: false, where: null, since: null, by: null, sentence: "None on this station." },
      connection: { sentence: "Cannot be tested without a key.", passed_at: null, testable: false },
    },
    test: TEST_NOT_SET_UP,
    batches: BATCHES_NOT_SET_UP,
  },
  needs_test: {
    state: "needs_test",
    headline: "The connection has not been tested with these settings and this key.",
    detail: "Nothing is sent until the test has passed. Upload now and Upload automatically are held until the test passes.",
    actions: ["test"],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_NEEDS_TEST,
    test: TEST_NOT_SET_UP,
  },
  testing: {
    state: "testing",
    headline: "Testing the connection to the remote storage.",
    detail: "Only small test files are sent. No recording is touched.",
    actions: ["stop_test"],
    line: { text: "Upload: testing the connection", shape: "active" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_NEEDS_TEST,
    test: {
      running: true,
      checked: 5,
      of: 13,
      passed: null,
      current: false,
      at: null,
      groups: [
        {
          id: "reaching",
          title: "Reaching the storage",
          note: "",
          checks: [
            { id: "settings", group: "reaching", title: "Storage settings", state: "passed", word: "In place", sentence: "Saved where they belong, readable by this station's login only.", steps: [] },
            { id: "address", group: "reaching", title: "Storage address", state: "passed", word: "Reachable", sentence: "Answered in 0.0 seconds.", steps: [] },
            { id: "secure", group: "reaching", title: "Secure connection", state: "passed", word: "Local", sentence: "The storage address is on this computer, so nothing crosses a network.", steps: [] },
            { id: "clock", group: "reaching", title: "This computer's clock", state: "passed", word: "Right", sentence: "1 second from the storage's clock.", steps: [] },
            { id: "key", group: "reaching", title: "Access key", state: "passed", word: "Accepted", sentence: "Accepted by the storage.", steps: [] },
          ],
        },
        {
          id: "writing",
          title: "Writing to the storage",
          note: "Only test files. No recording is touched.",
          checks: [
            { id: "folder_kept", group: "writing", title: "Folder for kept takes", state: "running", word: "Testing", sentence: "Writing a small test file.", steps: [] },
            { id: "folder_aligned", group: "writing", title: "Folder for time-aligned copies", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_flagged", group: "writing", title: "Folder for flagged and quarantined takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "parts", group: "writing", title: "A large file, sent in parts", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "damage", group: "writing", title: "Damage on the way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "stopping", group: "writing", title: "Stopping part-way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "rights", group: "writing", title: "What this key may do", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "speed", group: "writing", title: "Speed", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
      ],
      report: "",
      report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
    },
  },
  queued: {
    state: "queued",
    detail: "Uploading starts by itself. Recording can carry on: uploading waits while a take is being recorded.",
    actions: ["pause"],
    line: { text: "Upload: 2 batches waiting", shape: "waiting" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Waiting", state: "waiting", progress: "0 of 38 takes, 0 KB of 4.0 GB", takes: 38, takes_uploaded: 0, copies: 37, copies_uploaded: 0, bytes: 4000000000, bytes_uploaded: 0, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Waiting", state: "waiting", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
  },
  uploading: {
    state: "uploading",
    headline: "Uploading yesterday's batch 4: 22 of 38 takes.",
    detail: "1.7 GB to go, then today's batch 1. Recording can carry on: uploading waits while a take is being recorded.",
    actions: ["pause"],
    line: { text: "Uploading: 22 of 38 takes", shape: "active" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: BATCHES_UPLOADING,
    waiting: WAITING_UPLOADING,
  },
  paused_recording: {
    state: "paused_recording",
    headline: "Uploading is paused while a take is being recorded.",
    detail: "It carries on by itself when the take ends. Yesterday's batch 4 has 1.7 GB to go.",
    actions: [],
    line: { text: "Upload paused while recording", shape: "paused" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    recording: true,
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Paused", state: "paused", progress: "22 of 38 takes, 2.3 GB of 4.0 GB", takes: 38, takes_uploaded: 22, copies: 37, copies_uploaded: 21, bytes: 4000000000, bytes_uploaded: 2315789473, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Next", state: "next", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. A take is being recorded: uploading carries on after it.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UPLOADING,
  },
  trying_again: {
    state: "trying_again",
    headline: "The storage is busy. Trying again in 40 seconds.",
    detail: "This is try 2 of 5. The 22 takes already uploaded stay uploaded. There is nothing you need to do.",
    actions: ["pause"],
    line: { text: "Upload: trying again", shape: "retry" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Trying again", state: "trying_again", progress: "22 of 38 takes, 2.3 GB of 4.0 GB", takes: 38, takes_uploaded: 22, copies: 37, copies_uploaded: 21, bytes: 4000000000, bytes_uploaded: 2315789473, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Next", state: "next", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UPLOADING,
  },
  stopped: {
    state: "stopped",
    headline: "Uploading stopped until this is fixed: a recording could not be read from this computer's disk.",
    detail: "Yesterday's batch 4 stopped at take 23 of 38, after 5 tries. The 22 takes already uploaded are safe and are not sent again. Recording is not affected. It is not tried again by itself: follow the steps, then press Retry now.",
    steps: ["Check this computer's recordings disk: this station's log says what could not be read or written.", "Press Retry now."],
    line: { text: "Upload needs attention", shape: "attention" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Stopped", state: "stopped", progress: "22 of 38 takes, 2.3 GB of 4.0 GB", takes: 38, takes_uploaded: 22, copies: 37, copies_uploaded: 21, bytes: 4000000000, bytes_uploaded: 2315789473, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Waiting", state: "waiting", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UPLOADING,
  },
  stopped_again: {
    state: "stopped",
    headline: "Uploading stopped: the storage could not be reached. Trying again at 14:35.",
    detail: "Yesterday's batch 4 stopped at take 23 of 38, after 5 tries. The 22 takes already uploaded are safe and are not sent again. Recording is not affected. The station tries again by itself every few minutes for as long as takes wait, and carries on when the storage answers. There is nothing you need to do.",
    again_at: "2026-03-09T14:35:00-08:00",
    steps: [
      "Check that this computer is on the network: open a site you use every day.",
      "Press Test connection. It says which part does not answer.",
      "Press Retry now to try at once, or leave it: the station tries again by itself.",
    ],
    line: { text: "Upload stopped: trying again at 14:35", shape: "retry" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Trying again at 14:35", state: "trying_again", progress: "22 of 38 takes, 2.3 GB of 4.0 GB", takes: 38, takes_uploaded: 22, copies: 37, copies_uploaded: 21, bytes: 4000000000, bytes_uploaded: 2315789473, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Waiting", state: "waiting", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UPLOADING,
  },
  paused: {
    state: "paused",
    headline: "Uploading is paused.",
    detail: "Nothing is sent until you press Carry on. 2 batches are waiting to be uploaded: 53 takes, 5.6 GB.",
    actions: ["resume"],
    line: { text: "Upload paused", shape: "paused" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    paused: true,
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Paused", state: "paused", progress: "22 of 38 takes, 2.3 GB of 4.0 GB", takes: 38, takes_uploaded: 22, copies: 37, copies_uploaded: 21, bytes: 4000000000, bytes_uploaded: 2315789473, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Paused", state: "paused", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UPLOADING,
  },
  up_to_date: {
    state: "up_to_date",
    headline: "Every finished batch is uploaded.",
    detail: "Today's batch 2 is still open. Each take is uploaded once it is saved and checked, between takes.",
    actions: [],
    line: { text: "Upload up to date", shape: "ok" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Uploaded at 11:53", state: "uploaded", progress: "38 of 38 takes, 4.0 GB of 4.0 GB", takes: 38, takes_uploaded: 38, copies: 37, copies_uploaded: 37, bytes: 4000000000, bytes_uploaded: 4000000000, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: "2026-03-09T11:53:00-08:00" },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Uploaded at 12:11", state: "uploaded", progress: "37 of 37 takes, 3.9 GB of 3.9 GB", takes: 37, takes_uploaded: 37, copies: 34, copies_uploaded: 34, bytes: 3900000000, bytes_uploaded: 3900000000, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: "2026-03-09T12:11:00-08:00" },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UP_TO_DATE,
  },
  key_forgotten: {
    state: "key_forgotten",
    headline: "The access key is forgotten. Nothing more is uploaded.",
    detail: "It was removed from this computer today at 12:31. Today's batch 2 will wait on this station when it ends. Enter a key to carry on.",
    actions: ["enter_key"],
    line: { text: "Upload waiting: no access key", shape: "waiting" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: true, sentence: "On, and waiting for an access key. It carries on by itself once a key is entered.", held: null },
    setup: {
      settings: {
        set: true,
        saved_at: "2026-03-09T08:52:00-08:00",
        saved_by: "alex",
        which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
        sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
      },
      key: { present: false, where: null, since: null, by: null, sentence: "None on this station. Forgotten today at 12:31 by alex." },
      connection: { sentence: "Cannot be tested without a key.", passed_at: null, testable: false },
    },
    test: TEST_NOT_SET_UP,
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Uploaded at 11:53", state: "uploaded", progress: "38 of 38 takes, 4.0 GB of 4.0 GB", takes: 38, takes_uploaded: 38, copies: 37, copies_uploaded: 37, bytes: 4000000000, bytes_uploaded: 4000000000, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: "2026-03-09T11:53:00-08:00" },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Uploaded at 12:11", state: "uploaded", progress: "37 of 37 takes, 3.9 GB of 3.9 GB", takes: 37, takes_uploaded: 37, copies: 34, copies_uploaded: 34, bytes: 3900000000, bytes_uploaded: 3900000000, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: "2026-03-09T12:11:00-08:00" },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Its takes wait here for a key.", word: "Will wait", state: "will_wait", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UP_TO_DATE,
  },
  key_run_out: {
    state: "key_run_out",
    headline: "The access key has run out.",
    detail: "This key came with an end date, and the storage stopped accepting it. Nothing is lost: what was uploaded stays uploaded, and the rest waits on this station. Ask for a fresh key and enter it to carry on.",
    actions: ["enter_key"],
    line: { text: "Upload waiting: access key run out", shape: "waiting" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: true, sentence: "On, and waiting for an access key. It carries on by itself once a key is entered.", held: null },
    setup: {
      settings: {
        set: true,
        saved_at: "2026-03-09T08:52:00-08:00",
        saved_by: "alex",
        which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
        sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
      },
      key: { present: false, where: null, since: null, by: null, sentence: "Run out today at 12:31. It was removed from this station." },
      connection: { sentence: "Cannot be tested with a key that has run out. It last passed today at 08:57.", passed_at: "2026-03-09T08:57:00-08:00", testable: false },
    },
    test: TEST_KEY_RUN_OUT,
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Waiting for a key", state: "waiting_for_key", progress: "22 of 38 takes, 2.3 GB of 4.0 GB", takes: 38, takes_uploaded: 22, copies: 37, copies_uploaded: 21, bytes: 4000000000, bytes_uploaded: 2315789473, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Waiting for a key", state: "waiting_for_key", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Its takes wait here for a key.", word: "Will wait", state: "will_wait", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UPLOADING,
  },
  key_dropped: {
    state: "key_dropped",
    headline: "The storage address was changed, so the access key was forgotten.",
    detail: "A key is kept only for the storage it was entered for, so it can never be sent to another. Enter the key for the storage that is set now.",
    actions: ["enter_key"],
    line: { text: "Upload waiting: no access key", shape: "waiting" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: {
      settings: {
        set: true,
        saved_at: "2026-03-09T08:52:00-08:00",
        saved_by: "alex",
        which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
        sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
      },
      key: { present: false, where: null, since: null, by: null, sentence: "None on this station. It was forgotten today at 12:31, when the storage address, its certificate authority or the proxy was changed: a key is kept for the storage it was entered for." },
      connection: { sentence: "Cannot be tested without a key.", passed_at: null, testable: false },
    },
    test: TEST_NOT_SET_UP,
    batches: BATCHES_NOT_SET_UP,
  },
  key_lost: {
    state: "key_lost",
    headline: "The access key is gone: it was held in memory only.",
    detail: "This computer has no keychain the station can use, and the station's services were restarted. Nothing is lost. Enter the key again to carry on.",
    actions: ["enter_key"],
    line: { text: "Upload waiting: no access key", shape: "waiting" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: {
      settings: {
        set: true,
        saved_at: "2026-03-09T08:52:00-08:00",
        saved_by: "alex",
        which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
        sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
      },
      key: { present: false, where: null, since: null, by: null, sentence: "None on this station. It was held in memory, and the station's services were restarted since." },
      connection: { sentence: "Cannot be tested without a key.", passed_at: null, testable: false },
    },
    test: TEST_NOT_SET_UP,
    batches: BATCHES_NOT_SET_UP,
  },
  held_key_unknown: {
    state: "held",
    headline: "The storage does not know this access key.",
    detail: "It was tried once and is not tried again until a key is entered, so a wrong key cannot get the account locked.",
    actions: ["replace_key"],
    steps: [
      "Press Replace key and paste both parts again, whole, with no space before or after.",
      "If it is refused again, ask whoever gave you the key whether it has been replaced or has run out.",
    ],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_HELD_KEY_UNKNOWN,
    test: {
      running: false,
      checked: 5,
      of: 13,
      passed: false,
      current: true,
      at: "2026-03-09T08:57:00-08:00",
      groups: [
        {
          id: "reaching",
          title: "Reaching the storage",
          note: "",
          checks: [
            { id: "settings", group: "reaching", title: "Storage settings", state: "passed", word: "In place", sentence: "Saved where they belong, readable by this station's login only.", steps: [] },
            { id: "address", group: "reaching", title: "Storage address", state: "passed", word: "Reachable", sentence: "Answered in 0.0 seconds.", steps: [] },
            { id: "secure", group: "reaching", title: "Secure connection", state: "passed", word: "Local", sentence: "The storage address is on this computer, so nothing crosses a network.", steps: [] },
            { id: "clock", group: "reaching", title: "This computer's clock", state: "passed", word: "Right", sentence: "1 second from the storage's clock.", steps: [] },
            { id: "key", group: "reaching", title: "Access key", state: "failed", word: "Not known", sentence: "The storage does not know this access key ID.", steps: ["Press Replace key and paste both parts again, whole, with no space before or after.", "If it is refused again, ask whoever gave you the key whether it has been replaced or has run out."] },
          ],
        },
        {
          id: "writing",
          title: "Writing to the storage",
          note: "Only test files. No recording is touched.",
          checks: [
            { id: "folder_kept", group: "writing", title: "Folder for kept takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_aligned", group: "writing", title: "Folder for time-aligned copies", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_flagged", group: "writing", title: "Folder for flagged and quarantined takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "parts", group: "writing", title: "A large file, sent in parts", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "damage", group: "writing", title: "Damage on the way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "stopping", group: "writing", title: "Stopping part-way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "rights", group: "writing", title: "What this key may do", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "speed", group: "writing", title: "Speed", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
      ],
      report: "Upload connection test, today at 08:57\n- Storage settings: In place. Saved where they belong, readable by this station's login only.\n- Storage address: Reachable. Answered in 0.0 seconds.\n- Secure connection: Local. The storage address is on this computer, so nothing crosses a network.\n- This computer's clock: Right. 1 second from the storage's clock.\n- Access key: Not known. The storage does not know this access key ID.\n    1. Press Replace key and paste both parts again, whole, with no space before or after.\n    2. If it is refused again, ask whoever gave you the key whether it has been replaced or has run out.\n- Folder for kept takes: Not tested.\n- Folder for time-aligned copies: Not tested.\n- Folder for flagged and quarantined takes: Not tested.\n- A large file, sent in parts: Not tested.\n- Damage on the way: Not tested.\n- Stopping part-way: Not tested.\n- What this key may do: Not tested.\n- Speed: Not tested.",
      report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
    },
  },
  memory: {
    notices: [
      { id: "memory", headline: "This computer has no keychain the station can use: the key is held in memory.", detail: "It is never written to a file. It lasts until the station's services are stopped or this computer is shut down, restarted or logged out; then enter the key again. Uploading works as usual until then." },
    ],
    setup: SETUP_MEMORY,
  },
  remote: {
    at_station: false,
    state: "uploading",
    headline: "Uploading yesterday's batch 4: 22 of 38 takes.",
    detail: "1.7 GB to go, then today's batch 1. Recording can carry on: uploading waits while a take is being recorded.",
    actions: ["pause"],
    notices: [
      { id: "remote", headline: "Upload is set up and changed at the station computer only.", detail: "This page is open on another device. From here you can watch uploads, pause and start them, hold a batch back and release it, test the connection and forget the key. Keys and storage settings are typed at the station, so they never travel over the network." },
    ],
    line: { text: "Uploading: 22 of 38 takes", shape: "active" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    setup: SETUP_REMOTE,
    batches: BATCHES_UPLOADING,
    waiting: WAITING_UPLOADING,
  },
  settings_in_source: {
    state: "settings_refused",
    headline: "The folder for this station's storage settings is inside a source code folder.",
    detail: "Upload keeps nothing there, so the settings can never be published with the code by mistake. Nothing was sent.",
    actions: ["enter_settings"],
    steps: [
      "This station's log names the folder. Whoever installed this station moves this login's configuration folder out of the source code.",
      "Then press Enter them again, and import the settings file or type the settings.",
      "Test again.",
    ],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_NOT_SET_UP,
    test: TEST_NOT_SET_UP,
    batches: BATCHES_NOT_SET_UP,
  },
  settings_not_private: {
    state: "settings_refused",
    headline: "Other users of this computer could read or change the storage settings.",
    detail: "Upload reads them only as this login's own private file. Nothing was sent.",
    actions: ["enter_settings"],
    steps: ["Press Enter them again, then import the settings file or type the settings. This page saves them for this login only.", "Test again."],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_NOT_SET_UP,
    test: TEST_NOT_SET_UP,
    batches: BATCHES_NOT_SET_UP,
  },
  failed_unreachable: {
    state: "test_failed",
    headline: "The remote storage could not be reached.",
    detail: "The storage address did not answer. Nothing was sent.",
    actions: ["change_settings", "test"],
    steps: [
      "Check that this computer is on the network: open a site you use every day.",
      "Check the storage address for a typing mistake: press Change settings and enter it again, or import the settings file.",
      "If this site reaches the storage through a proxy, set it under More settings. Whoever runs the network knows.",
    ],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_HELD_KEY_UNKNOWN,
    test: {
      running: false,
      checked: 2,
      of: 13,
      passed: false,
      current: true,
      at: "2026-03-09T08:57:00-08:00",
      groups: [
        {
          id: "reaching",
          title: "Reaching the storage",
          note: "",
          checks: [
            { id: "settings", group: "reaching", title: "Storage settings", state: "passed", word: "In place", sentence: "Saved where they belong, readable by this station's login only.", steps: [] },
            { id: "address", group: "reaching", title: "Storage address", state: "failed", word: "No answer", sentence: "No answer.", steps: ["Check that this computer is on the network: open a site you use every day.", "Check the storage address for a typing mistake: press Change settings and enter it again, or import the settings file.", "If this site reaches the storage through a proxy, set it under More settings. Whoever runs the network knows."] },
            { id: "secure", group: "reaching", title: "Secure connection", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "clock", group: "reaching", title: "This computer's clock", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "key", group: "reaching", title: "Access key", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
        {
          id: "writing",
          title: "Writing to the storage",
          note: "Only test files. No recording is touched.",
          checks: [
            { id: "folder_kept", group: "writing", title: "Folder for kept takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_aligned", group: "writing", title: "Folder for time-aligned copies", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_flagged", group: "writing", title: "Folder for flagged and quarantined takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "parts", group: "writing", title: "A large file, sent in parts", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "damage", group: "writing", title: "Damage on the way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "stopping", group: "writing", title: "Stopping part-way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "rights", group: "writing", title: "What this key may do", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "speed", group: "writing", title: "Speed", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
      ],
      report: "Upload connection test, today at 08:57\n- Storage settings: In place. Saved where they belong, readable by this station's login only.\n- Storage address: No answer. No answer.\n    1. Check that this computer is on the network: open a site you use every day.\n    2. Check the storage address for a typing mistake: press Change settings and enter it again, or import the settings file.\n    3. If this site reaches the storage through a proxy, set it under More settings. Whoever runs the network knows.\n- Secure connection: Not tested.\n- This computer's clock: Not tested.\n- Access key: Not tested.\n- Folder for kept takes: Not tested.\n- Folder for time-aligned copies: Not tested.\n- Folder for flagged and quarantined takes: Not tested.\n- A large file, sent in parts: Not tested.\n- Damage on the way: Not tested.\n- Stopping part-way: Not tested.\n- What this key may do: Not tested.\n- Speed: Not tested.",
      report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
    },
  },
  failed_certificate: {
    state: "test_failed",
    headline: "The storage's certificate could not be verified.",
    detail: "The station sends no key and no recording to a storage it cannot verify. This check cannot be skipped.",
    actions: ["change_settings", "test"],
    steps: [
      "Check the storage address: a wrong address can lead to the wrong server.",
      "If your organisation signs its own certificates, ask for its certificate authority file and choose it under More settings.",
      "Test again.",
    ],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_HELD_KEY_UNKNOWN,
    test: {
      running: false,
      checked: 3,
      of: 13,
      passed: false,
      current: true,
      at: "2026-03-09T08:57:00-08:00",
      groups: [
        {
          id: "reaching",
          title: "Reaching the storage",
          note: "",
          checks: [
            { id: "settings", group: "reaching", title: "Storage settings", state: "passed", word: "In place", sentence: "Saved where they belong, readable by this station's login only.", steps: [] },
            { id: "address", group: "reaching", title: "Storage address", state: "passed", word: "Reachable", sentence: "The address answered.", steps: [] },
            { id: "secure", group: "reaching", title: "Secure connection", state: "failed", word: "Not trusted", sentence: "Not signed by an authority this computer trusts.", steps: ["Check the storage address: a wrong address can lead to the wrong server.", "If your organisation signs its own certificates, ask for its certificate authority file and choose it under More settings.", "Test again."] },
            { id: "clock", group: "reaching", title: "This computer's clock", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "key", group: "reaching", title: "Access key", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
        {
          id: "writing",
          title: "Writing to the storage",
          note: "Only test files. No recording is touched.",
          checks: [
            { id: "folder_kept", group: "writing", title: "Folder for kept takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_aligned", group: "writing", title: "Folder for time-aligned copies", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_flagged", group: "writing", title: "Folder for flagged and quarantined takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "parts", group: "writing", title: "A large file, sent in parts", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "damage", group: "writing", title: "Damage on the way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "stopping", group: "writing", title: "Stopping part-way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "rights", group: "writing", title: "What this key may do", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "speed", group: "writing", title: "Speed", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
      ],
      report: "Upload connection test, today at 08:57\n- Storage settings: In place. Saved where they belong, readable by this station's login only.\n- Storage address: Reachable. The address answered.\n- Secure connection: Not trusted. Not signed by an authority this computer trusts.\n    1. Check the storage address: a wrong address can lead to the wrong server.\n    2. If your organisation signs its own certificates, ask for its certificate authority file and choose it under More settings.\n    3. Test again.\n- This computer's clock: Not tested.\n- Access key: Not tested.\n- Folder for kept takes: Not tested.\n- Folder for time-aligned copies: Not tested.\n- Folder for flagged and quarantined takes: Not tested.\n- A large file, sent in parts: Not tested.\n- Damage on the way: Not tested.\n- Stopping part-way: Not tested.\n- What this key may do: Not tested.\n- Speed: Not tested.",
      report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
    },
  },
  failed_clock: {
    state: "test_failed",
    headline: "This computer's clock is 23 minutes off.",
    detail: "That is more than the storage allows, so it refuses what this computer sends.",
    actions: ["test"],
    steps: ["In this computer's date and time settings, switch on setting the time automatically.", "Test again."],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_HELD_KEY_UNKNOWN,
    test: {
      running: false,
      checked: 4,
      of: 13,
      passed: false,
      current: true,
      at: "2026-03-09T08:57:00-08:00",
      groups: [
        {
          id: "reaching",
          title: "Reaching the storage",
          note: "",
          checks: [
            { id: "settings", group: "reaching", title: "Storage settings", state: "passed", word: "In place", sentence: "Saved where they belong, readable by this station's login only.", steps: [] },
            { id: "address", group: "reaching", title: "Storage address", state: "passed", word: "Reachable", sentence: "Answered in 0.0 seconds.", steps: [] },
            { id: "secure", group: "reaching", title: "Secure connection", state: "passed", word: "Local", sentence: "The storage address is on this computer, so nothing crosses a network.", steps: [] },
            { id: "clock", group: "reaching", title: "This computer's clock", state: "failed", word: "23 minutes off", sentence: "23 minutes ahead of the storage's clock.", steps: ["In this computer's date and time settings, switch on setting the time automatically.", "Test again."] },
            { id: "key", group: "reaching", title: "Access key", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
        {
          id: "writing",
          title: "Writing to the storage",
          note: "Only test files. No recording is touched.",
          checks: [
            { id: "folder_kept", group: "writing", title: "Folder for kept takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_aligned", group: "writing", title: "Folder for time-aligned copies", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_flagged", group: "writing", title: "Folder for flagged and quarantined takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "parts", group: "writing", title: "A large file, sent in parts", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "damage", group: "writing", title: "Damage on the way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "stopping", group: "writing", title: "Stopping part-way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "rights", group: "writing", title: "What this key may do", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "speed", group: "writing", title: "Speed", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
      ],
      report: "Upload connection test, today at 08:57\n- Storage settings: In place. Saved where they belong, readable by this station's login only.\n- Storage address: Reachable. Answered in 0.0 seconds.\n- Secure connection: Local. The storage address is on this computer, so nothing crosses a network.\n- This computer's clock: 23 minutes off. 23 minutes ahead of the storage's clock.\n    1. In this computer's date and time settings, switch on setting the time automatically.\n    2. Test again.\n- Access key: Not tested.\n- Folder for kept takes: Not tested.\n- Folder for time-aligned copies: Not tested.\n- Folder for flagged and quarantined takes: Not tested.\n- A large file, sent in parts: Not tested.\n- Damage on the way: Not tested.\n- Stopping part-way: Not tested.\n- What this key may do: Not tested.\n- Speed: Not tested.",
      report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
    },
  },
  failed_request_refused: {
    state: "test_failed",
    headline: "The storage knows this key, but refused the request.",
    detail: "The secret key, or one of two settings, does not match what the storage expects.",
    actions: ["change_settings", "replace_key"],
    steps: [
      "Press Replace key and paste the secret key again, whole.",
      "If it is refused again, press Change settings and import the settings file again. It sets Region and Address style, the two settings that must match the storage.",
    ],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_HELD_KEY_UNKNOWN,
    test: {
      running: false,
      checked: 5,
      of: 13,
      passed: false,
      current: true,
      at: "2026-03-09T08:57:00-08:00",
      groups: [
        {
          id: "reaching",
          title: "Reaching the storage",
          note: "",
          checks: [
            { id: "settings", group: "reaching", title: "Storage settings", state: "passed", word: "In place", sentence: "Saved where they belong, readable by this station's login only.", steps: [] },
            { id: "address", group: "reaching", title: "Storage address", state: "passed", word: "Reachable", sentence: "Answered in 0.0 seconds.", steps: [] },
            { id: "secure", group: "reaching", title: "Secure connection", state: "passed", word: "Local", sentence: "The storage address is on this computer, so nothing crosses a network.", steps: [] },
            { id: "clock", group: "reaching", title: "This computer's clock", state: "passed", word: "Right", sentence: "0 seconds from the storage's clock.", steps: [] },
            { id: "key", group: "reaching", title: "Access key", state: "failed", word: "Refused", sentence: "The storage knows the access key ID, but the secret key or a setting does not match.", steps: ["Press Replace key and paste the secret key again, whole.", "If it is refused again, press Change settings and import the settings file again. It sets Region and Address style, the two settings that must match the storage."] },
          ],
        },
        {
          id: "writing",
          title: "Writing to the storage",
          note: "Only test files. No recording is touched.",
          checks: [
            { id: "folder_kept", group: "writing", title: "Folder for kept takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_aligned", group: "writing", title: "Folder for time-aligned copies", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "folder_flagged", group: "writing", title: "Folder for flagged and quarantined takes", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "parts", group: "writing", title: "A large file, sent in parts", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "damage", group: "writing", title: "Damage on the way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "stopping", group: "writing", title: "Stopping part-way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "rights", group: "writing", title: "What this key may do", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "speed", group: "writing", title: "Speed", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
      ],
      report: "Upload connection test, today at 08:57\n- Storage settings: In place. Saved where they belong, readable by this station's login only.\n- Storage address: Reachable. Answered in 0.0 seconds.\n- Secure connection: Local. The storage address is on this computer, so nothing crosses a network.\n- This computer's clock: Right. 0 seconds from the storage's clock.\n- Access key: Refused. The storage knows the access key ID, but the secret key or a setting does not match.\n    1. Press Replace key and paste the secret key again, whole.\n    2. If it is refused again, press Change settings and import the settings file again. It sets Region and Address style, the two settings that must match the storage.\n- Folder for kept takes: Not tested.\n- Folder for time-aligned copies: Not tested.\n- Folder for flagged and quarantined takes: Not tested.\n- A large file, sent in parts: Not tested.\n- Damage on the way: Not tested.\n- Stopping part-way: Not tested.\n- What this key may do: Not tested.\n- Speed: Not tested.",
      report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
    },
  },
  failed_forbidden: {
    state: "test_failed",
    headline: "This key may not write to the folder for flagged and quarantined takes.",
    detail: "It may write to the other 2 folders. Every folder that is set must be writable before anything is uploaded.",
    actions: ["change_settings", "test"],
    steps: [
      "Press Change settings and check that folder's name for a typing mistake.",
      "If it is right, ask whoever gave you the key to let it upload to that folder too.",
    ],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: SETUP_HELD_KEY_UNKNOWN,
    test: {
      running: false,
      checked: 8,
      of: 13,
      passed: false,
      current: true,
      at: "2026-03-09T08:57:00-08:00",
      groups: [
        {
          id: "reaching",
          title: "Reaching the storage",
          note: "",
          checks: [
            { id: "settings", group: "reaching", title: "Storage settings", state: "passed", word: "In place", sentence: "Saved where they belong, readable by this station's login only.", steps: [] },
            { id: "address", group: "reaching", title: "Storage address", state: "passed", word: "Reachable", sentence: "Answered in 0.0 seconds.", steps: [] },
            { id: "secure", group: "reaching", title: "Secure connection", state: "passed", word: "Local", sentence: "The storage address is on this computer, so nothing crosses a network.", steps: [] },
            { id: "clock", group: "reaching", title: "This computer's clock", state: "passed", word: "Right", sentence: "0 seconds from the storage's clock.", steps: [] },
            { id: "key", group: "reaching", title: "Access key", state: "passed", word: "Accepted", sentence: "Accepted by the storage.", steps: [] },
          ],
        },
        {
          id: "writing",
          title: "Writing to the storage",
          note: "Only test files. No recording is touched.",
          checks: [
            { id: "folder_kept", group: "writing", title: "Folder for kept takes", state: "passed", word: "Can be written to", sentence: "A small test file was written and confirmed.", steps: [] },
            { id: "folder_aligned", group: "writing", title: "Folder for time-aligned copies", state: "passed", word: "Can be written to", sentence: "A small test file was written and confirmed.", steps: [] },
            { id: "folder_flagged", group: "writing", title: "Folder for flagged and quarantined takes", state: "failed", word: "Refused", sentence: "The storage refused the test file: this key is not allowed to write here.", steps: ["Press Change settings and check that folder's name for a typing mistake.", "If it is right, ask whoever gave you the key to let it upload to that folder too."] },
            { id: "parts", group: "writing", title: "A large file, sent in parts", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "damage", group: "writing", title: "Damage on the way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "stopping", group: "writing", title: "Stopping part-way", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "rights", group: "writing", title: "What this key may do", state: "waiting", word: "Not tested", sentence: "", steps: [] },
            { id: "speed", group: "writing", title: "Speed", state: "waiting", word: "Not tested", sentence: "", steps: [] },
          ],
        },
      ],
      report: "Upload connection test, today at 08:57\n- Storage settings: In place. Saved where they belong, readable by this station's login only.\n- Storage address: Reachable. Answered in 0.0 seconds.\n- Secure connection: Local. The storage address is on this computer, so nothing crosses a network.\n- This computer's clock: Right. 0 seconds from the storage's clock.\n- Access key: Accepted. Accepted by the storage.\n- Folder for kept takes: Can be written to. A small test file was written and confirmed.\n- Folder for time-aligned copies: Can be written to. A small test file was written and confirmed.\n- Folder for flagged and quarantined takes: Refused. The storage refused the test file: this key is not allowed to write here.\n    1. Press Change settings and check that folder's name for a typing mistake.\n    2. If it is right, ask whoever gave you the key to let it upload to that folder too.\n- A large file, sent in parts: Not tested.\n- Damage on the way: Not tested.\n- Stopping part-way: Not tested.\n- What this key may do: Not tested.\n- Speed: Not tested.",
      report_note: "The report holds no address, folder name or key, so it is safe to send to whoever helps you.",
    },
  },
  remote_off: {
    at_station: false,
    notices: [
      { id: "remote", headline: "Upload is set up and changed at the station computer only.", detail: "This page is open on another device. From here you can watch uploads, pause and start them, hold a batch back and release it, test the connection and forget the key. Keys and storage settings are typed at the station, so they never travel over the network." },
    ],
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on.", held: "Upload automatically is switched on at the station computer. From here it can be switched off, and uploads can be paused, started and tested." },
    setup: SETUP_REMOTE,
  },
  address: {
    at_station: false,
    notices: [
      { id: "address", headline: "This page is open at an address that does not name this computer.", detail: "A key and a storage setting are entered only where the page is open at http://localhost or 127.0.0.1 on the station computer. Open it there, with the same port, to set upload up or change it. Everything else works from here." },
    ],
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on.", held: "This page is open at an address that does not name this computer. To enter a key or a setting, open it on the station computer at http://localhost with the same port, or at 127.0.0.1." },
    setup: SETUP_REMOTE,
  },
  unavailable: {
    state: "unavailable",
    headline: "Upload could not start on this station.",
    detail: "Recording is not affected. This station's log says what failed; upload starts again with the station's services once that is put right.",
    actions: [],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload could not start on this station, so nothing of it can be changed now. Recording is not affected; this station's log says what failed.",
    auto: { on: false, sentence: "Upload could not start on this station, so nothing of it can be changed now. Recording is not affected; this station's log says what failed.", held: "Upload could not start on this station, so nothing of it can be changed now. Recording is not affected; this station's log says what failed." },
    setup: SETUP_NOT_SET_UP,
    test: TEST_NOT_SET_UP,
    batches: [],
    waiting: WAITING_UP_TO_DATE,
  },
  mock_capture: {
    state: "up_to_date",
    headline: "Every finished batch is uploaded.",
    detail: "Today's batch 3 is still open. It is being recorded with mock capture, so it is not uploaded.",
    actions: [],
    notices: [
      { id: "mock", headline: "This station is recording from mock capture.", detail: "Takes recorded now stay on this computer and are never uploaded. Nothing is stuck. Takes recorded from the real devices are uploaded as usual." },
    ],
    line: { text: "Upload up to date", shape: "ok" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: [
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 09:40. 3 takes recorded with mock capture, never uploaded.", word: "Mock capture", state: "mock", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: { mock: 3 }, uploaded_at: null },
      { id: "session_20260309-095000_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: false, sentence: "09:50 to 10:20. 4 kept, 400 MB. 2 takes recorded with mock capture: never uploaded.", word: "Uploaded at 10:31", state: "uploaded", progress: "4 of 4 takes, 400 MB of 400 MB", takes: 4, takes_uploaded: 4, copies: 0, copies_uploaded: 0, bytes: 400000000, bytes_uploaded: 400000000, kinds: { kept: 4 }, never: { mock: 2, discarded: 1 }, uploaded_at: "2026-03-09T10:31:00-08:00" },
      { id: "session_20260309-105500_dddddd", name: "Today, batch 3", day: "2026-03-09", number: 3, open: true, sentence: "Open since 10:55. It is being recorded with mock capture, so it is not uploaded.", word: "Mock capture", state: "mock", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: { mock: 1 }, uploaded_at: null },
    ],
    waiting: WAITING_UP_TO_DATE,
  },
  key_left: {
    notices: [
      { id: "memory", headline: "This computer has no keychain the station can use: the key is held in memory.", detail: "It is never written to a file. It lasts until the station's services are stopped or this computer is shut down, restarted or logged out; then enter the key again. Uploading works as usual until then." },
      { id: "key_left", headline: "An earlier access key may still be in this computer's keychain.", detail: "The keychain could not be reached when that key was replaced or forgotten, so it could not be taken out of it. It is not used for anything. It is taken out by itself as soon as the keychain can be reached: unlocking the keychain, or logging out and in again, lets that happen." },
    ],
    setup: SETUP_MEMORY,
  },
  held_keychain: {
    state: "held",
    headline: "This computer's keychain did not give the access key back.",
    detail: "The key is still there. Nothing was sent, and nothing is lost.",
    actions: ["test", "replace_key"],
    steps: [
      "Unlock this computer's keychain: logging out and in again does it.",
      "Press Test again.",
      "Only if the keychain cannot be unlocked: press Replace key and enter the key again. The new key is then held in memory until the station's services stop, and the key in the keychain is taken out by itself as soon as the keychain can be reached.",
    ],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
  },
  batch_let_go: {
    state: "up_to_date",
    headline: "Every finished batch is uploaded.",
    detail: "",
    actions: [],
    line: { text: "Upload up to date", shape: "ok" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Uploaded at 11:53", state: "uploaded", progress: "38 of 38 takes, 4.0 GB of 4.0 GB", takes: 38, takes_uploaded: 38, copies: 37, copies_uploaded: 37, bytes: 4000000000, bytes_uploaded: 4000000000, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: "2026-03-09T11:53:00-08:00" },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Uploaded at 12:11", state: "uploaded", progress: "37 of 37 takes, 3.9 GB of 3.9 GB", takes: 37, takes_uploaded: 37, copies: 34, copies_uploaded: 34, bytes: 3900000000, bytes_uploaded: 3900000000, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: "2026-03-09T12:11:00-08:00" },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: false, sentence: "Started at 10:55. It is not open on this station. It is looked at once more, to be sure that no recorder is still writing it, before what is left of it is uploaded.", word: "Not yet", state: "not_yet", progress: "0 of 3 takes, 0 KB of 0 KB", takes: 3, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: { kept: 3 }, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UP_TO_DATE,
  },
  test_not_current: {
    state: "needs_test",
    headline: "The connection has not been tested with these settings and this key.",
    detail: "Nothing is sent until the test has passed. Upload now and Upload automatically are held until the test passes.",
    actions: ["test"],
    line: { text: "Upload needs attention", shape: "attention" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: {
      settings: {
        set: true,
        saved_at: "2026-03-09T08:52:00-08:00",
        saved_by: "alex",
        which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
        sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
      },
      key: { present: true, where: "keychain", since: "2026-03-09T08:52:00-08:00", by: "alex", sentence: "In this computer's keychain since today at 08:52, saved by alex. It is never shown. Anyone using this computer's login can upload with it." },
      connection: { sentence: "Not tested with these settings and this key. It last passed today at 08:57.", passed_at: "2026-03-09T08:57:00-08:00", testable: true },
    },
    test: TEST_KEY_RUN_OUT,
  },
  settling: {
    state: "settling",
    headline: "Waiting for the storage to answer an earlier request.",
    detail: "Nothing new is sent until it has answered or the request has been given up, so that an earlier request cannot land after a newer one. Uploading then carries on by itself. There is nothing you need to press.",
    actions: ["pause"],
    line: { text: "Upload: waiting for the storage", shape: "retry" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Waiting", state: "waiting", progress: "22 of 38 takes, 2.3 GB of 4.0 GB", takes: 38, takes_uploaded: 22, copies: 37, copies_uploaded: 21, bytes: 4000000000, bytes_uploaded: 2315789473, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB.", word: "Waiting", state: "waiting", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, pending: 1 }, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UPLOADING,
  },
  held_files: {
    notices: [
      { id: "takes_held", headline: "2 takes are held: a file in them cannot be sent as it is.", detail: "The other takes are uploaded as usual. A held take has a file that also has a name somewhere else (a hard link), or a file or folder with a control character in its name. A backup tool that makes hard links inside the recordings folder does this to every take. This station's log names each held take and why. Put the file right, then restart the station's services: the takes are then uploaded." },
    ],
    line: { text: "Upload off: 2 batches waiting; 2 takes held", shape: "waiting" },
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Waiting", state: "waiting", progress: "0 of 38 takes, 0 KB of 4.0 GB", takes: 38, takes_uploaded: 0, copies: 37, copies_uploaded: 0, bytes: 4000000000, bytes_uploaded: 0, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB. 2 takes hold a file that cannot be sent as it is (a file that also has a name somewhere else, or a name with a control character in it): not uploaded until that is put right and the station's services are started again.", word: "Waiting", state: "waiting", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, odd: 2 }, uploaded_at: null },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take can be uploaded once it is saved and checked.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    takes_held: { batches: 1, takes: 2 },
  },
  takes_held: {
    state: "takes_held",
    headline: "3 takes are held: a file in them cannot be sent as it is.",
    detail: "The other takes are uploaded as usual. A held take has a file that also has a name somewhere else (a hard link), or a file or folder with a control character in its name. A backup tool that makes hard links inside the recordings folder does this to every take. This station's log names each held take and why.",
    actions: [],
    steps: [
      "Look in this station's log for \"a take is held\": each line names a take's folder and which of the two it is.",
      "Put it right: have the backup tool copy instead of link, or keep its copies outside the recordings folder; or rename the file or folder that has the odd name.",
      "Restart the station's services. The takes are then uploaded.",
    ],
    line: { text: "Upload needs attention: 3 takes held", shape: "attention" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Uploaded at 11:53", state: "uploaded", progress: "38 of 38 takes, 4.0 GB of 4.0 GB", takes: 38, takes_uploaded: 38, copies: 37, copies_uploaded: 37, bytes: 4000000000, bytes_uploaded: 4000000000, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: "2026-03-09T11:53:00-08:00" },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB. 3 takes hold a file that cannot be sent as it is (a file that also has a name somewhere else, or a name with a control character in it): not uploaded until that is put right and the station's services are started again.", word: "Uploaded at 12:11", state: "uploaded", progress: "37 of 37 takes, 3.9 GB of 3.9 GB", takes: 37, takes_uploaded: 37, copies: 34, copies_uploaded: 34, bytes: 3900000000, bytes_uploaded: 3900000000, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, odd: 3 }, uploaded_at: "2026-03-09T12:11:00-08:00" },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UP_TO_DATE,
    takes_held: { batches: 1, takes: 3 },
  },
  held_while_uploading: {
    state: "uploading",
    headline: "Uploading yesterday's batch 4: 22 of 38 takes.",
    detail: "1.7 GB to go, then today's batch 1. Recording can carry on: uploading waits while a take is being recorded.",
    actions: ["pause"],
    notices: [
      { id: "takes_held", headline: "2 takes are held: a file in them cannot be sent as it is.", detail: "The other takes are uploaded as usual. A held take has a file that also has a name somewhere else (a hard link), or a file or folder with a control character in its name. A backup tool that makes hard links inside the recordings folder does this to every take. This station's log names each held take and why. Put the file right, then restart the station's services: the takes are then uploaded." },
    ],
    line: { text: "Uploading: 22 of 38 takes; 2 takes held", shape: "active" },
    auto: { on: true, sentence: "On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too. Uploading waits while a take is being recorded. The switch belongs to this station computer, not to one operator.", held: null },
    end_of_day: "Saving the report ends the open batch: what is left of it is uploaded, and it is then recorded as complete at the storage. With Upload automatically off, saving ends nothing.",
    batches: [
      { id: "session_20260308-160200_aaaaaa", name: "Yesterday, batch 4", day: "2026-03-08", number: 4, open: false, sentence: "16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.", word: "Uploading", state: "uploading", progress: "22 of 38 takes, 2.3 GB of 4.0 GB", takes: 38, takes_uploaded: 22, copies: 37, copies_uploaded: 21, bytes: 4000000000, bytes_uploaded: 2315789473, kinds: { kept: 37, flagged: 1 }, never: {}, uploaded_at: null, held: false, can_hold: true },
      { id: "session_20260309-091400_bbbbbb", name: "Today, batch 1", day: "2026-03-09", number: 1, open: false, sentence: "09:14 to 10:41. 34 kept, 2 flagged and 1 quarantined, 3.9 GB. 2 takes hold a file that cannot be sent as it is (a file that also has a name somewhere else, or a name with a control character in it): not uploaded until that is put right and the station's services are started again.", word: "Next", state: "next", progress: "0 of 37 takes, 0 KB of 3.9 GB", takes: 37, takes_uploaded: 0, copies: 34, copies_uploaded: 0, bytes: 3900000000, bytes_uploaded: 0, kinds: { kept: 34, flagged: 2, quarantined: 1 }, never: { discarded: 2, odd: 2 }, uploaded_at: null },
      { id: "session_20260309-105500_cccccc", name: "Today, batch 2", day: "2026-03-09", number: 2, open: true, sentence: "Open since 10:55. Each take is uploaded once it is saved and checked, between takes.", word: "Not yet", state: "not_yet", progress: "", takes: 0, takes_uploaded: 0, copies: 0, copies_uploaded: 0, bytes: 0, bytes_uploaded: 0, kinds: {}, never: {}, uploaded_at: null, held: false, can_hold: true },
    ],
    waiting: WAITING_UPLOADING,
    takes_held: { batches: 1, takes: 2 },
  },
  state_unreadable: {
    state: "needs_key",
    headline: "Where recordings go is set. Enter the access key.",
    detail: "Nothing is uploaded from this station until a key is entered and the connection is tested.",
    actions: ["enter_key"],
    notices: [
      { id: "state_unreadable", headline: "This station's record of upload could not be read.", detail: "Upload's own record (whether a key was entered, the last test, the switch) could not be read when the station's services started, so the station runs as if nothing had been recorded: the switch is off and no key is known. A key in this computer's keychain is left there untouched. Restart the station's services once the record can be read again; or enter the key again, which starts a new record." },
    ],
    line: { text: "Upload waiting: no access key", shape: "waiting" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: {
      settings: {
        set: true,
        saved_at: "2026-03-09T08:52:00-08:00",
        saved_by: "alex",
        which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
        sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
      },
      key: { present: false, where: null, since: null, by: null, sentence: "Not known: this station's record of upload could not be read. A key in this computer's keychain is left untouched." },
      connection: { sentence: "Cannot be tested without a key.", passed_at: null, testable: false },
    },
    test: TEST_NOT_SET_UP,
    batches: BATCHES_NOT_SET_UP,
  },
  key_dropped_value_lost: {
    state: "key_dropped",
    headline: "A file upload keeps beside its settings was lost, so the access key was forgotten.",
    detail: "Without that file this station cannot tell which storage the key was entered for, so the key is not used. No storage setting was changed and nothing was sent. Enter the key again and test the connection.",
    actions: ["enter_key"],
    line: { text: "Upload waiting: no access key", shape: "waiting" },
    ready: false,
    held: "Upload now and Upload automatically are held until the test passes.",
    auto: { on: false, sentence: "Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", held: "Upload now and Upload automatically are held until the test passes." },
    setup: {
      settings: {
        set: true,
        saved_at: "2026-03-09T08:52:00-08:00",
        saved_by: "alex",
        which: { endpoint: true, bucket: true, kept_folder: true, flagged_folder: true, region: true, aligned_folder: true, addressing_style: true, ca_pem: false, proxy: false, connect_timeout_s: true, read_timeout_s: true, part_size_mb: true, parts_at_once: true, speed_limit_mb_s: false, attempts: true },
        sentence: "Set today at 08:52 by alex. The address, bucket and folders are not shown.",
      },
      key: { present: false, where: null, since: null, by: null, sentence: "None on this station. It was forgotten today at 12:31: a file that upload keeps beside its storage settings was lost or could not be trusted, and without it the station cannot tell which storage the key was entered for." },
      connection: { sentence: "Cannot be tested without a key.", passed_at: null, testable: false },
    },
    test: TEST_NOT_SET_UP,
    batches: BATCHES_NOT_SET_UP,
  },
  batch_held_back: {
    headline: "1 batch is waiting to be uploaded: 37 takes, 3.9 GB.",
    notices: [{ id: "held_back", headline: "1 batch is held back on this station: no more takes of it are uploaded until released.", detail: HELD_BACK_DETAIL }],
    line: { text: "Upload off: 1 batch waiting; 1 batch held back", shape: "waiting" },
    batches: [HELD_BACK_BATCH, ...WAITING_BATCHES.slice(1)],
    waiting: { batches: 1, takes: 37, bytes: 3900000000 },
    held_back: { batches: 1, takes: 38 },
  },
  held_back: {
    state: "held_back",
    headline: "1 batch is held back on this station: no more takes of it are uploaded until released.",
    detail: `Nothing else is waiting to be uploaded. ${HELD_BACK_DETAIL}`,
    actions: [],
    line: { text: "Upload: 1 batch held back", shape: "waiting" },
    batches: [
      HELD_BACK_BATCH,
      { ...WAITING_BATCHES[1], word: "Uploaded at 11:53", state: "uploaded", progress: "37 of 37 takes, 3.9 GB of 3.9 GB", takes_uploaded: 37, copies_uploaded: 34, bytes_uploaded: 3900000000, uploaded_at: "2026-03-09T11:53:00-08:00" },
      WAITING_BATCHES[2],
    ],
    waiting: WAITING_UP_TO_DATE,
    held_back: { batches: 1, takes: 38 },
  },
};

/** Every answer as the backend sends it, by name. */
export const UPLOAD_ANSWERS: Record<UploadAnswerName, RawAnswer> = {
  waiting: WAITING,
  ...(Object.fromEntries(Object.entries(CHANGES).map(([name, changes]) => [name, { ...WAITING, ...changes }])) as Record<Exclude<UploadAnswerName, "waiting">, RawAnswer>),
};

/** One answer as the page reads it, a copy of its own each time. */
export function uploadAnswer(name: UploadAnswerName, changes: Partial<UploadStatus> = {}): UploadStatus {
  return { ...parseUploadStatus(structuredClone(UPLOAD_ANSWERS[name])), ...changes };
}

/** One call a test's backend received: which, and with what. */
export interface UploadCall {
  /** The call's name in `UploadBackend`. */
  name: keyof UploadBackend;
  /** What it was given, in order, the control token first. */
  args: unknown[];
}

/** What a call of the fake backend leads to: an answer by name, an answer, or the refusal it is met with. */
export type UploadOutcome = UploadAnswerName | UploadStatus | Error;

/** A backend in memory: it answers every call with its current status and remembers what it was sent. */
export interface FakeUploadBackend extends UploadBackend {
  /** Every call received, in order. */
  calls: UploadCall[];
  /** What a read answers now; a command replaces it. */
  status: UploadStatus;
  /** What a command leads to instead of its usual answer: set by a test, used once. */
  next: Partial<Record<keyof UploadBackend, UploadOutcome>>;
  /** What End of day says it did; a test sets it to have a batch ended. */
  ended: Pick<UploadEndOfDay, "ended_open_batch" | "ended_sentence">;
}

/** The backend's sentence once End of day has ended the open batch. */
export const ENDED_SENTENCE = "End of day ended the open batch, so that what is left of it is uploaded and it is recorded as complete. Uploading finishes by itself, also after this page is closed.";

/** A status with one batch held back or released, as the answer to that command shows it: the row's flag and
 * word, and the count. */
function withHold(status: UploadStatus, id: string, held: boolean): UploadStatus {
  const batches = status.batches.map((batch) => (batch.id === id ? { ...batch, held, word: held ? "Held back" : "Waiting", state: held ? "held_back" : "waiting" } : batch));
  return { ...status, batches, held_back: { batches: batches.filter((batch) => batch.held).length, takes: 0 } };
}

/** A backend that starts from `initial` and moves as the real one does: saved settings ask for a key, a saved
 * key asks for a test, a started test runs, Upload now queues what waits, Pause pauses at once, Carry on takes
 * the run up again, Forget key forgets, and a hold or a release marks the batch. */
export function fakeUploadBackend(initial: UploadAnswerName | UploadStatus = "waiting"): FakeUploadBackend {
  /** An outcome as the status it stands for. */
  const statusOf = (outcome: UploadAnswerName | UploadStatus): UploadStatus => (typeof outcome === "string" ? uploadAnswer(outcome) : outcome);
  /** Note a call, then answer with what the test set for it, else with where the real backend would go. */
  const answer = (name: keyof UploadBackend, args: unknown[], usual: () => UploadAnswerName | UploadStatus): Promise<UploadStatus> => {
    backend.calls.push({ name, args });
    const outcome = backend.next[name];
    delete backend.next[name];
    if (outcome instanceof Error) return Promise.reject(outcome);
    backend.status = statusOf(outcome ?? usual());
    return Promise.resolve(backend.status);
  };
  const backend: FakeUploadBackend = {
    calls: [],
    status: statusOf(initial),
    next: {},
    ended: { ended_open_batch: false, ended_sentence: null },
    load: (...args) => answer("load", args, () => backend.status),
    saveSettings: (...args) => answer("saveSettings", args, () => (backend.status.setup.key.present ? "needs_test" : "needs_key")),
    saveKey: (...args) => answer("saveKey", args, () => "needs_test"),
    forgetKey: (...args) => answer("forgetKey", args, () => "key_forgotten"),
    startTest: (...args) => answer("startTest", args, () => "testing"),
    stopTest: (...args) => answer("stopTest", args, () => "needs_test"),
    setAuto: (...args) => answer("setAuto", args, () => ({ ...backend.status, auto: { ...backend.status.auto, on: args[1] } })),
    uploadNow: (...args) => answer("uploadNow", args, () => "queued"),
    pause: (...args) => answer("pause", args, () => "paused"),
    resume: (...args) => answer("resume", args, () => "uploading"),
    holdBatch: (...args) => answer("holdBatch", args, () => withHold(backend.status, args[1], true)),
    releaseBatch: (...args) => answer("releaseBatch", args, () => withHold(backend.status, args[1], false)),
    endOfDay: (...args) => answer("endOfDay", args, () => backend.status).then((status) => ({ ...status, ...backend.ended })),
  };
  return backend;
}
