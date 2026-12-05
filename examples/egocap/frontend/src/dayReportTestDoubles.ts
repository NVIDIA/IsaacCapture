// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** A day's report for tests: one session whose takes ended every way a take can, and the station's uptime. */
import type { DayReportReply, ReportEpisode, Tally, TakeAlignment, TakeDisposition } from "./dayReportApi";
import { CAMERA_SLOW, CAMERA_STOPPED, DROP_WARNINGS, GLOVE_FROZEN, HEADSET_FROZEN, SESSION } from "./recordingTestDoubles";
import type { StationUptime } from "./stationsApi";

/** One take of the fixture session. */
function take(index: number, disposition: TakeDisposition, seconds: number, extra: Partial<ReportEpisode> = {}): ReportEpisode {
  return {
    index,
    episode_id: `${SESSION}/episode_${index}`,
    disposition,
    duration_seconds: seconds,
    task: "Pour water.",
    // A recording that was never given a studio reports none.
    studio: null,
    task_details: "",
    operator: "alex",
    issues: [],
    practice: false,
    qc_decision: null,
    reasons: [],
    warnings: [],
    media_removed: false,
    location: `${SESSION}/episode_${index}`,
    upload: null,
    alignment: null,
    ...extra,
  };
}

const TALLY: Tally = {
  kept: { count: 2, seconds: 3_725 },
  flagged: { count: 1, seconds: 8 },
  quarantined: { count: 1, seconds: 6 },
  rejected: { count: 1, seconds: 3 },
  discarded: { count: 0, seconds: 0 },
  pending: { count: 1, seconds: 4 },
  recording: { count: 0, seconds: 0 },
};

/** Epoch seconds of a local clock time on the fixture's day, so the times a test reads do not depend on its time zone. */
function localTime(hour: number, minute: number): number {
  return new Date(2026, 2, 9, hour, minute).getTime() / 1000;
}

/** Bench A's uptime: down since 14:05 for the reason that already blocked it once in the morning. */
export const UPTIME_FIXTURE: StationUptime = {
  station: "Bench A",
  date: "2026-03-09",
  state: "down",
  reason: "Left wrist: cam_left: no recent frame",
  since: localTime(14, 5),
  active_seconds: 7_500,
  down_seconds: 1_020,
  blockers: [
    { reason: "Left wrist: cam_left: no recent frame", start: localTime(11, 2), end: localTime(11, 14), seconds: 720 },
    { reason: "Left wrist: cam_left: no recent frame", start: localTime(14, 5), end: null, seconds: 300 },
  ],
  notes: "left glove battery",
  as_of: localTime(14, 10),
};

/** Bench A's day: two kept takes, one flagged, one quarantined, one rejected and one interrupted, and its uptime. */
export const DAY_REPORT_FIXTURE: DayReportReply = {
  report: {
    date: "2026-03-09",
    station: "Bench A",
    totals: { episodes: 6, seconds: 3_746, by_disposition: TALLY, practice: { count: 0, seconds: 0 } },
    sessions: [
      {
        session_id: SESSION,
        station: "Bench A",
        started_at: "2026-03-09T08:15:00",
        by_disposition: TALLY,
        practice: { count: 0, seconds: 0 },
        episodes: [
          take(0, "kept", 3_600),
          take(1, "kept", 125, { task_details: "Left hand, blue cup." }),
          take(2, "flagged", 8, { qc_decision: "FLAGGED_BAD", reasons: [HEADSET_FROZEN] }),
          take(3, "rejected", 3, { qc_decision: "REJECTED_CAMERA", reasons: [CAMERA_SLOW], warnings: DROP_WARNINGS, media_removed: true }),
          take(4, "pending", 4, { issues: [CAMERA_STOPPED], reasons: [CAMERA_STOPPED] }),
          take(5, "quarantined", 6, { qc_decision: "FLAGGED_BAD", reasons: [GLOVE_FROZEN], location: `_quarantine/${SESSION}/episode_5` }),
        ],
        problems: [],
        notes: [],
      },
    ],
    alignment: null,
  },
  uptime: UPTIME_FIXTURE,
  today: "2026-03-09",
  station_in_use: "Bench A",
};

/** A take's alignment as the backend sends it for each state, for tests of the Alignment column. */
/** What the backend says of the alignment of a take recorded in a practice batch: not needed, by intent. */
export const PRACTICE_ALIGNMENT: TakeAlignment = {
  state: "not_needed",
  word: "Not needed",
  reason: "This take was recorded in a practice batch, and practice takes are not time-aligned.",
  note: null,
  again: false,
};

/** What the backend says of the alignment of a take a calibration tool recorded: not needed, by intent. */
export const CALIBRATION_ALIGNMENT: TakeAlignment = {
  state: "not_needed",
  word: "Not needed",
  reason: "This take was recorded by a calibration tool, and calibration takes are not time-aligned.",
  note: null,
  again: false,
};

export const ALIGNMENT_FIXTURES: Record<"waiting" | "aligning" | "aligned" | "failed" | "refused" | "not_needed" | "switched_off", TakeAlignment> = {
  waiting: { state: "waiting", word: "Waiting", reason: null, note: null, again: false },
  aligning: { state: "aligning", word: "Aligning", reason: null, note: null, again: false },
  aligned: { state: "aligned", word: "Aligned", reason: null, note: null, again: false },
  failed: { state: "failed", word: "Failed", reason: "Alignment took too long and was stopped.", note: "Tried 2 times, last at 14:02. Next try at 14:04.", again: true },
  refused: { state: "refused", word: "Refused", reason: "Sources without a qualified event time: ['head_camera'].", note: null, again: true },
  switched_off: { state: "switched_off", word: "Switched off", reason: "Time alignment is switched off in Settings, so no aligned copy is made. Align now makes this take's.", note: null, again: true },
  not_needed: { state: "not_needed", word: "Not needed", reason: "The capture checks marked this take bad, so it is not aligned.", note: null, again: false },
};
