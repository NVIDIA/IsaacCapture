# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The operator's wording of what became of a take: every sentence the backend can send, and what it never sends.

The sentences are compared whole, since the page shows them as they arrive.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from egocap.recording.dataset_check import CheckResult, Outcome, QualityReport, report_to_dict
from egocap.recording.episode_layout import EpisodeManifest
from egocap_web.take_outcome import (
    NEEDS_RESTART,
    OUTCOMES,
    describe_manifest,
    describe_pending,
    describe_result,
    encoder_held,
    needs_restart,
    public_notes,
)
from recording_service import Disposition, EpisodeResult, PendingEpisode, QcDecision
from recording_service.recording_service import ENCODER_STILL_RUNNING

ROOT = Path("/data/recordings")
SESSION = "session_20261125-101500_abc123"


def _report(*results, warnings=()):
    failed = [issue for r in results if r.outcome is not Outcome.PASSED for issue in r.issues]
    outcome = Outcome.FAILED if failed else Outcome.PASSED
    return QualityReport(outcome, tuple(failed), tuple(warnings), tuple(results))


def _failed(name, issue, **measurements):
    return CheckResult(name, Outcome.FAILED, (issue,), (), measurements)


#: The page's sentence for an encoder that did not confirm it finished the video of a take that was to be kept.
_UNFINISHED = (
    "A video encoder did not confirm that it finished this take's video, so the take was not saved. Discard the "
    "take; that also stops the encoder."
)


def _result(disposition, *, decision=None, capture=None, integrity=None, issues=(), index=3, **paths):
    return EpisodeResult(
        session_id=SESSION,
        episode_id=f"{SESSION}/episode_{index}",
        episode_index=index,
        disposition=disposition,
        final_path=paths.get("final_path"),
        pending_path=paths.get("pending_path"),
        counts=(),
        duration_seconds=12.345,
        quality=integrity,
        issues=tuple(issues),
        qc_decision=decision,
        capture_quality=capture,
        output_index=paths.get("output_index"),
        quarantine_path=paths.get("quarantine_path"),
    )


SLOW_CAMERA = _failed(
    "camera_min_fps:head_human_camera",
    "head_human_camera: 15.50 fps average is below 0.86 x 30.0 = 25.80",
    fps=15.5,
    minimum_fps=25.8,
    expected_fps=30.0,
)
FROZEN_GLOVE = _failed(
    "sustained_freeze:manus_glove/left_hand_pose",
    "manus_glove/left_hand_pose: no motion for 1.80s (limit 1.0s, eps 1e-06)",
    longest_still_s=1.8,
    limit_s=1.0,
)
FROZEN_CONTROLLER = _failed(
    "sustained_freeze:pico_controller/right_pose",
    "pico_controller/right_pose: no motion for 2.25s (limit 1.0s, eps 1e-06)",
    longest_still_s=2.25,
    limit_s=1.0,
)


def test_the_outcomes_are_the_ones_the_page_shows():
    assert OUTCOMES == (
        "kept",
        "flagged",
        "quarantined",
        "rejected",
        "rejected_data_kept",
        "discarded",
        "interrupted",
        "checking",
    )


def test_a_kept_take_has_no_reason_and_lists_its_warnings():
    drops = _failed(
        "frame_drops:head_human_camera", "raw", window_max=9, total=14, window_s=2.0, expected_fps=30.0
    )
    capture = _report(CheckResult("camera_min_fps:head_human_camera", Outcome.PASSED), drops)
    described = describe_result(
        _result(
            Disposition.KEPT, decision=QcDecision.PASSED, capture=capture, final_path=ROOT / SESSION / "episode_3"
        )
    )
    assert described == {
        "episode_id": f"{SESSION}/episode_3",
        "disposition": "KEPT",
        "outcome": "kept",
        "qc_decision": "PASSED",
        "reasons": [],
        "warnings": ["Camera head_human_camera dropped 9 frames within 2 s (14 in the whole take)."],
        "media_removed": False,
        "location": f"{SESSION}/episode_3",
        "issues": [],
        "duration_ms": 12345,
    }


def test_a_take_kept_without_any_check_is_kept_with_a_skipped_decision():
    described = describe_result(
        _result(Disposition.KEPT, decision=QcDecision.SKIPPED, final_path=ROOT / SESSION / "episode_3")
    )
    assert (described["outcome"], described["qc_decision"], described["reasons"]) == ("kept", "SKIPPED", [])


def test_a_flagged_take_says_which_stream_froze_for_how_long_against_which_limit_and_what_to_check():
    described = describe_result(
        _result(
            Disposition.KEPT,
            decision=QcDecision.FLAGGED_BAD,
            capture=_report(FROZEN_GLOVE, FROZEN_CONTROLLER),
            final_path=ROOT / SESSION / "episode_3",
        )
    )
    assert (described["outcome"], described["disposition"], described["media_removed"]) == (
        "flagged",
        "KEPT",
        False,
    )
    assert described["reasons"] == [
        "The left glove did not move for 1.8 s (limit 1 s). Check the glove's battery and connection.",
        "The right controller did not move for 2.2 s (limit 1 s). "
        "Check that the headset and both controllers are on, charged and in view.",
    ]


def test_a_quarantined_take_carries_the_same_reasons_and_its_place_in_the_quarantine_folder():
    described = describe_result(
        _result(
            Disposition.QUARANTINED,
            decision=QcDecision.FLAGGED_BAD,
            capture=_report(FROZEN_GLOVE),
            quarantine_path=ROOT / "_quarantine" / SESSION / "episode_3",
        )
    )
    assert (described["outcome"], described["disposition"]) == ("quarantined", "QUARANTINED")
    assert described["location"] == f"_quarantine/{SESSION}/episode_3" and described["media_removed"] is False
    assert described["reasons"] == [
        "The left glove did not move for 1.8 s (limit 1 s). Check the glove's battery and connection."
    ]


def test_a_camera_rejection_names_each_failing_camera_with_its_rate_and_the_limit():
    other = _failed("camera_min_fps:wrist_camera", "raw", fps=41.26, minimum_fps=51.6, expected_fps=60.0)
    described = describe_result(
        _result(
            Disposition.REJECTED,
            decision=QcDecision.REJECTED_CAMERA,
            capture=_report(SLOW_CAMERA, other, FROZEN_GLOVE),
        )
    )
    assert (described["outcome"], described["media_removed"], described["location"]) == ("rejected", True, None)
    assert described["reasons"] == [
        "Camera head_human_camera averaged 15.5 fps, below the minimum of 25.8 fps (0.86 of 30 fps). "
        "Check the camera's cable and the load on this PC, then record the take again.",
        "Camera wrist_camera averaged 41.3 fps, below the minimum of 51.6 fps (0.86 of 60 fps). "
        "Check the camera's cable and the load on this PC, then record the take again.",
    ]


def test_a_frame_count_rejection_and_a_tracking_source_with_no_row_are_worded_too():
    parity = _failed("camera_frame_parity", "camera frame-count spread 60 exceeds 50: a=100, b=160", a=100, b=160)
    rejected = describe_result(
        _result(Disposition.REJECTED, decision=QcDecision.REJECTED_CAMERA, capture=_report(parity))
    )
    assert rejected["reasons"] == ["camera frame-count spread 60 exceeds 50: a=100, b=160"]
    empty = _failed("tracking_gap:manus_glove", "raw", longest_gap_s=0.0, limit_s=1.0, rows=0)
    flagged = describe_result(
        _result(
            Disposition.KEPT, decision=QcDecision.FLAGGED_BAD, capture=_report(empty), final_path=ROOT / "s" / "e"
        )
    )
    assert flagged["reasons"] == [
        "The gloves recorded no row in the whole take. Check the glove's battery and connection."
    ]


def test_a_glove_take_with_no_row_for_both_hands_says_the_wrists_were_never_tracked_together():
    finding = (
        "manus_glove: required source has no row in which left_hand_pose and right_hand_pose both hold a pose"
    )
    integrity = QualityReport(
        Outcome.FAILED,
        (finding, "cam: mp4 missing"),
        (),
        (CheckResult("required_sources_nonempty", Outcome.FAILED, (finding,)),),
    )
    described = describe_result(
        _result(
            Disposition.REJECTED,
            decision=QcDecision.SKIPPED,
            integrity=integrity,
            pending_path=ROOT / SESSION / "episode_3.pending",
        )
    )
    assert described["outcome"] == "rejected_data_kept"
    # Rows were recorded, and a hand has no pose for more than one reason: the sentence names none.
    assert described["reasons"] == [
        "The take holds no moment with a pose for both hands. Check that both gloves are tracked and sending, "
        "then record the take again.",
        "The recorded data failed an integrity check: cam: mp4 missing.",
    ]


def test_an_integrity_rejection_keeps_the_data_and_gives_the_integrity_finding():
    integrity = QualityReport(
        Outcome.FAILED,
        ("manus_glove: required source has no rows",),
        (),
        (CheckResult("required_sources_nonempty", Outcome.FAILED, ("manus_glove: required source has no rows",)),),
    )
    described = describe_result(
        _result(
            Disposition.REJECTED,
            decision=QcDecision.SKIPPED,
            integrity=integrity,
            pending_path=ROOT / SESSION / "episode_3.pending",
        )
    )
    assert (described["outcome"], described["media_removed"]) == ("rejected_data_kept", False)
    assert described["location"] == f"{SESSION}/episode_3.pending"
    assert described["reasons"] == [
        "The recorded data failed an integrity check: manus_glove: required source has no rows."
    ]


def test_a_discarded_take_has_no_reason_and_its_media_is_gone():
    described = describe_result(_result(Disposition.DISCARDED))
    assert (described["outcome"], described["media_removed"], described["location"]) == ("discarded", True, None)
    assert described["reasons"] == [] and described["qc_decision"] is None


def test_an_interrupted_take_gives_the_recorders_reason_as_a_fixed_sentence():
    described = describe_result(
        _result(
            Disposition.RECOVERY_REQUIRED,
            issues=(
                "recording pipeline failed during recording: capture lost: tracking source is stale "
                "or has no sample yet",
            ),
            pending_path=ROOT / SESSION / "episode_3.pending",
        )
    )
    assert (described["outcome"], described["disposition"]) == ("interrupted", "RECOVERY_REQUIRED")
    assert described["reasons"] == [
        "A capture source stopped while the take was recording: tracking source is stale or has no sample yet."
    ]
    assert described["issues"] == described["reasons"] and described["media_removed"] is False


def test_an_interrupted_take_with_no_note_still_has_a_reason():
    described = describe_result(_result(Disposition.RECOVERY_REQUIRED))
    assert described["reasons"] == ["The recorder reported a problem; see the backend log."]


def test_a_routed_take_is_located_at_its_slot_under_its_studio():
    described = describe_result(
        _result(
            Disposition.KEPT,
            decision=QcDecision.PASSED,
            final_path=ROOT / "Kitchen" / "2026-11-25-10-15-00" / "episode_7",
            output_index=7,
        )
    )
    assert described["location"] == "Kitchen/2026-11-25-10-15-00/episode_7"


@pytest.mark.parametrize(
    ("result", "sentence"),
    [
        (
            _failed("tracking_gap:pico_controller", "raw", longest_gap_s=1.52, limit_s=1.0, rows=240),
            "The headset and controllers sent no data for 1.5 s (limit 1 s). "
            "Check that the headset and both controllers are on, charged and in view.",
        ),
        (
            _failed("tracking_gap:manus_glove", "raw", longest_gap_s=0.0, limit_s=1.0, rows=1),
            "The gloves recorded 1 row in the whole take. Check the glove's battery and connection.",
        ),
        # Rows were recorded throughout and some hold no pose: nothing is said of data not sent or of a battery.
        (
            _failed("tracking_gap:manus_glove", "raw", longest_gap_s=0.0, limit_s=1.0, rows=1, rows_recorded=181),
            "The gloves held a pose for both hands in 1 of 181 rows of the take.",
        ),
        (
            _failed("tracking_gap:manus_glove", "raw", longest_gap_s=0.0, limit_s=1.0, rows=0, rows_recorded=181),
            "The gloves held a pose for both hands in 0 of 181 rows of the take.",
        ),
        (
            _failed(
                "tracking_gap:manus_glove",
                "raw",
                longest_gap_s=1.22,
                limit_s=1.0,
                rows=109,
                rows_recorded=181,
                longest_row_gap_s=0.02,
            ),
            "The gloves went 1.2 s without a pose for both hands (limit 1 s).",
        ),
        # The gloves also sent nothing for longer than the limit: that is what is said, with what to check.
        (
            _failed(
                "tracking_gap:manus_glove",
                "raw",
                longest_gap_s=1.52,
                limit_s=1.0,
                rows=109,
                rows_recorded=110,
                longest_row_gap_s=1.5,
            ),
            "The gloves sent no data for 1.5 s (limit 1 s). Check the glove's battery and connection.",
        ),
        # A source with no wording of its own for what a whole row holds.
        (
            _failed(
                "tracking_gap:other",
                "raw",
                longest_gap_s=1.22,
                limit_s=1.0,
                rows=9,
                rows_recorded=18,
                longest_row_gap_s=0.1,
            ),
            "The other went 1.2 s without a pose (limit 1 s).",
        ),
        (
            _failed("duration", "raw", duration_s=0.42, min_s=1.0, max_s=600.0),
            "The take lasted 0.4 s; the limits are 1 s to 600 s.",
        ),
        (
            _failed("sustained_freeze:pico_controller/head_pose", "raw", longest_still_s=3.0, limit_s=1.5),
            "The headset did not move for 3.0 s (limit 1.5 s). "
            "Check that the headset and both controllers are on, charged and in view.",
        ),
        (
            _failed("sustained_freeze:other_source/pose", "raw", longest_still_s=3.0, limit_s=1.0),
            "The other_source/pose did not move for 3.0 s (limit 1 s).",
        ),
        (
            _failed(
                "avatar_hand_liveness:glove/left", "glove left hand: 0 live states (dead or disconnected glove)"
            ),
            "glove left hand: 0 live states (dead or disconnected glove)",
        ),
        (CheckResult("pico_body_joints:pico", Outcome.FAILED), "The pico_body_joints check failed."),
    ],
)
def test_each_gate_that_marks_a_take_bad_has_its_own_sentence(result, sentence):
    described = describe_result(
        _result(
            Disposition.KEPT, decision=QcDecision.FLAGGED_BAD, capture=_report(result), final_path=ROOT / "s" / "e"
        )
    )
    assert described["reasons"] == [sentence]


@pytest.mark.parametrize(
    ("result", "sentence"),
    [
        (
            _failed("flat_motion:pico_controller/head_pose", "raw", longest_still_s=3.98, limit_s=2.0),
            "The headset barely moved for 4.0 s (limit 2 s).",
        ),
        (
            _failed("dead_stream:manus_glove/right_hand_pose", "raw", std_mean=0.0, frac_identical=1.0),
            "The right glove did not change for the whole take.",
        ),
        (
            _failed("zero_pose:manus_glove/left_hand_pose", "raw", zero_rows=12, rows=480),
            "The left glove has a zeroed pose in 12 of 480 rows.",
        ),
        (
            _failed(
                "camera_fps_deviation:head_human_camera",
                "raw",
                fps=23.95,
                expected_fps=30.0,
                deviation_pct=20.2,
                limit_pct=10.0,
            ),
            "Camera head_human_camera averaged 23.9 fps, 20% below its declared 30 fps.",
        ),
        (
            _failed(
                "camera_fps_deviation:head_human_camera",
                "raw",
                fps=60.0,
                expected_fps=30.0,
                deviation_pct=100.0,
                limit_pct=10.0,
            ),
            "Camera head_human_camera averaged 60.0 fps, 100% above its declared 30 fps.",
        ),
        (
            _failed(
                "resolution:head_human_camera",
                "raw",
                width=640,
                height=480,
                expected_width=1280,
                expected_height=720,
            ),
            "Camera head_human_camera was encoded at 640x480, not the declared 1280x720.",
        ),
        (
            _failed("tracking_gap_warning:pico_controller", "raw", longest_gap_s=1.2, limit_s=1.0, rows=200),
            "The headset and controllers sent no data for 1.2 s (limit 1 s). "
            "Check that the headset and both controllers are on, charged and in view.",
        ),
        (
            _failed("duration_warning", "raw", duration_s=700.0, min_s=1.0, max_s=600.0),
            "The take lasted 700.0 s; the limits are 1 s to 600 s.",
        ),
    ],
)
def test_each_warning_has_its_own_sentence(result, sentence):
    described = describe_result(
        _result(Disposition.KEPT, decision=QcDecision.PASSED, capture=_report(result), final_path=ROOT / "s" / "e")
    )
    assert described["warnings"] == [sentence] and described["reasons"] == []


def test_a_check_that_could_not_run_is_named_without_what_it_raised():
    raised = "resolution:head_human_camera could not run: OSError: [Errno 5] /data/recordings/s/e.pending/x.mp4"
    errored = CheckResult("resolution:head_human_camera", Outcome.ERROR, (raised,))
    whole = CheckResult("duration_warning", Outcome.ERROR, ("duration_warning could not run: KeyError: 'x'",))
    described = describe_result(
        _result(
            Disposition.KEPT,
            decision=QcDecision.PASSED,
            capture=_report(errored, whole),
            final_path=ROOT / "s" / "e",
        )
    )
    assert described["warnings"] == [
        "The resolution check could not run for head_human_camera.",
        "The duration_warning check could not run.",
    ]
    assert "/data" not in " ".join(described["warnings"])


def test_a_report_stored_without_the_measurements_a_sentence_reads_falls_back_to_the_checkers_finding():
    old = _failed("sustained_freeze:pico_controller/head_pose", "pico_controller/head_pose: no motion for 2.00s")
    described = describe_result(
        _result(
            Disposition.KEPT, decision=QcDecision.FLAGGED_BAD, capture=_report(old), final_path=ROOT / "s" / "e"
        )
    )
    assert described["reasons"] == ["pico_controller/head_pose: no motion for 2.00s"]


@pytest.mark.parametrize(
    ("note", "sentence"),
    [
        (
            "recording pipeline failed before stop: capture lost: capture is not running",
            "A capture source stopped while the take was recording: capture is not running.",
        ),
        (
            "recording pipeline failed during recording: capture lost: connection to ws://192.0.2.5:8082/ closed",
            "A capture source stopped while the take was recording.",
        ),
        (
            "recording pipeline failed during recording: capture lost: " + "x" * 200,
            "A capture source stopped while the take was recording.",
        ),
        (
            "recording pipeline failed during recording: queue overflow at /tmp/x",
            "The recording pipeline failed while the take was recording; see the backend log.",
        ),
        (
            "write failed: [Errno 28] No space left on device: '/data/recordings/s/e.pending/cam.mp4'",
            "Writing the take to disk failed; see the backend log.",
        ),
        (
            "count mismatch: cam: accepted 10, sealed 9",
            "Not every accepted sample was written, so the take is incomplete.",
        ),
        (
            "quality check errored: cannot open staged dataset: /data/x",
            "The integrity check could not read the take; see the backend log.",
        ),
        (
            "capture quality check errored: camera_min_fps:cam could not run: KeyError",
            "A capture check could not run; recover the take to run the checks again.",
        ),
        (
            "the take was written and sealed, but its SEALED manifest could not be saved (disk full); it cannot "
            "be resumed, so discard it with discard_pending and record again",
            "The take was written but its record could not be saved.",
        ),
        (
            "checked step failed: [Errno 13] Permission denied: '/data/recordings/_quarantine'",
            "Finishing the take failed part-way; see the backend log.",
        ),
        ("sealed step failed: unreadable", "Finishing the take failed part-way; see the backend log."),
        (
            "discard failed: /data/recordings/s/episode_0 is finalized output",
            "Discarding the take failed part-way; discard it again.",
        ),
        ("start failed: [Errno 2] /data", "The take failed to start; see the backend log."),
        (
            "encoder release unconfirmed; data kept, restart the recorder",
            _UNFINISHED,
        ),
        (
            "interrupted while writing; completeness cannot be established",
            "The recorder stopped while this take was being written.",
        ),
        ("recorded with a different configuration", "This take was recorded under different settings."),
        (
            "judged by later settings: they were changed after the take was recorded and before it was checked",
            "The settings were changed after this take was recorded and before it was checked. It was checked by "
            "the later settings.",
        ),
        (
            "group totals were not refreshed: /data/recordings/Kitchen/x/zarr.json is unreadable",
            "The folder's totals were not refreshed; the next take recomputes them.",
        ),
        (
            "something nobody wrote a sentence for: /etc/passwd",
            "The recorder reported a problem; see the backend log.",
        ),
    ],
)
def test_every_recorder_note_becomes_a_fixed_sentence_and_its_own_text_is_never_sent(note, sentence):
    assert public_notes([note]) == [sentence]
    assert "/data" not in sentence and "/tmp" not in sentence and "/etc" not in sentence


def test_recorder_notes_keep_their_order_and_are_not_repeated():
    notes = ["checked step failed: a", "write failed: b", "finalized step failed: c"]
    assert public_notes(notes) == [
        "Finishing the take failed part-way; see the backend log.",
        "Writing the take to disk failed; see the backend log.",
    ]


def _pending(phase, *, recoverable, finalization=None, issues=(), recorded=(), **flags):
    return PendingEpisode(
        SESSION,
        f"{SESSION}/episode_4",
        4,
        ROOT / SESSION / "episode_4.pending",
        phase,
        recoverable,
        tuple(issues),
        "pour water",
        "alex",
        7.5,
        tuple(recorded),
        finalization,
        **flags,
    )


def test_a_pending_take_cut_off_while_writing_can_only_be_discarded_and_says_why():
    pending = _pending(
        "WRITING",
        recoverable=False,
        recorded=("recording pipeline failed during recording: capture lost: capture is not running",),
        issues=("interrupted while writing; completeness cannot be established",),
    )
    assert describe_pending(pending, current=True) == {
        "episode_id": f"{SESSION}/episode_4",
        "session_id": SESSION,
        "index": 4,
        "phase": "WRITING",
        "recoverable": False,
        "recoverable_known": True,
        "discardable": True,
        "needs_restart": False,
        "blocks_new_batch": False,
        "current": True,
        "reason": "A capture source stopped while the take was recording: capture is not running.",
        "recover_note": "This take was cut off while it was being written, so it is incomplete. "
        "It can only be discarded.",
        "task": "pour water",
        "operator": "alex",
        "duration_ms": 7500,
    }


def test_a_take_left_by_a_killed_recorder_has_no_note_and_still_a_reason():
    pending = _pending(
        "WRITING", recoverable=False, issues=("interrupted while writing; completeness cannot be established",)
    )
    assert describe_pending(pending, current=False)["reason"] == (
        "The recorder stopped while this take was being written."
    )
    assert describe_pending(_pending("SEALED", recoverable=True), current=False)["reason"] == (
        "The take was interrupted before it was finished."
    )


@pytest.mark.parametrize(
    ("phase", "recoverable", "finalization", "note"),
    [
        ("SEALED", True, None, "Recover runs the checks on this take and finishes it."),
        ("CHECKED", True, "KEEP", "Recover finishes saving this take."),
        ("CHECKED", True, "QUARANTINE", "Recover finishes setting this take aside in quarantine."),
        ("CHECKED", True, "REMOVE", "The camera check rejected this take. Recover finishes removing its media."),
        (
            "CHECKED",
            True,
            "RETAIN",
            "The integrity check failed. Recover closes this take and leaves its data on disk.",
        ),
        ("CHECKED", True, "SOMETHING_NEWER", "Recover finishes this take."),
        (
            "SEALED",
            False,
            None,
            "This take can be finished once the station is set up as when it was recorded: the same cameras and "
            "settings.",
        ),
    ],
)
def test_a_pending_take_says_what_recover_would_do_or_why_it_is_not_offered(
    phase, recoverable, finalization, note
):
    pending = _pending(phase, recoverable=recoverable, finalization=finalization)
    assert describe_pending(pending, current=False)["recover_note"] == note


def test_a_take_to_be_checked_under_changed_settings_says_which_settings_will_check_it():
    pending = _pending("SEALED", recoverable=True, settings_changed=True)
    described = describe_pending(pending, current=True)
    assert described["recoverable"] is True and described["recover_note"] == (
        "The settings were changed after this take was recorded. Recover checks it by the settings in force now "
        "and finishes it."
    )
    # A take that already holds its verdict is finished by that verdict, whatever the flag says.
    checked = _pending("CHECKED", recoverable=True, finalization="KEEP", settings_changed=True)
    assert describe_pending(checked, current=True)["recover_note"] == "Recover finishes saving this take."


def _manifest(phase, **fields):
    return EpisodeManifest(
        session_id=SESSION,
        episode_id=f"{SESSION}/episode_2",
        episode_index=2,
        config_digest="d",
        task="t",
        operator="o",
        sources=[],
        pending_path="episode_2.pending",
        final_path="episode_2",
        storage_phase=phase,
        **fields,
    )


def test_the_days_summary_words_a_take_as_the_page_did_after_it():
    passed = {"outcome": "PASSED", "issues": [], "warnings": [], "check_results": []}
    quarantined = _manifest(
        "QUARANTINED",
        quality=passed,
        capture_quality=report_to_dict(_report(FROZEN_GLOVE)),
        qc_decision="FLAGGED_BAD",
        finalization="QUARANTINE",
    )
    assert describe_manifest(quarantined) == {
        "reasons": [
            "The left glove did not move for 1.8 s (limit 1 s). Check the glove's battery and connection."
        ],
        "warnings": [],
        "issues": [],
        "media_removed": False,
    }
    rejected = _manifest(
        "REJECTED",
        quality=passed,
        capture_quality=report_to_dict(_report(SLOW_CAMERA)),
        qc_decision="REJECTED_CAMERA",
        finalization="REMOVE",
    )
    described = describe_manifest(rejected)
    assert described["media_removed"] is True and described["reasons"][0].startswith(
        "Camera head_human_camera averaged 15.5 fps, below the minimum of 25.8 fps"
    )


def test_the_days_summary_gives_a_pending_takes_notes_as_its_reason_and_a_resolved_takes_only_as_notes():
    note = "checked step failed: [Errno 28] /data/recordings/x"
    pending = describe_manifest(_manifest("CHECKED", issues=[note], finalization="KEEP"))
    assert pending["reasons"] == ["Finishing the take failed part-way; see the backend log."]
    kept = describe_manifest(_manifest("FINALIZED", issues=[note], finalization="KEEP"))
    assert kept["reasons"] == [] and kept["issues"] == ["Finishing the take failed part-way; see the backend log."]
    assert describe_manifest(_manifest("DISCARDED"))["media_removed"] is True
    integrity = {"outcome": "FAILED", "issues": ["cam: mp4 missing"], "warnings": [], "check_results": []}
    kept_data = describe_manifest(_manifest("REJECTED", quality=integrity, finalization="RETAIN"))
    assert kept_data["media_removed"] is False
    assert kept_data["reasons"] == ["The recorded data failed an integrity check: cam: mp4 missing."]


# --- text from outside the backend never reaches the page -----------------------------------


@pytest.mark.parametrize(
    "detail",
    [
        "head_human_camera: X_LINK_ERROR device ABC123 at 192.0.2.7 disconnected",
        "ValueError: invalid literal for int() with base 10: 'abc'",
        "ERROR",
        "unconfirmed",
        "camera 'head_human_camera' is stale",  # close to a readiness sentence, and not one
        "Capture is not running",
        "camera '../../etc' is stale or has no sample yet",
        "camera 'a b' is stale or has no sample yet",
        "camera 'head_human_camera' is stale or has no sample yet",
    ],
)
def test_a_capture_reason_the_backend_did_not_write_is_replaced_by_the_fixed_sentence(detail):
    for note in (
        f"recording pipeline failed before stop: capture lost: {detail}",
        f"recording pipeline failed during recording: capture lost: {detail}",
    ):
        assert public_notes([note]) == ["A capture source stopped while the take was recording."]
    pending = _pending(
        "WRITING", recoverable=False, recorded=(f"recording pipeline failed: capture lost: {detail}",)
    )
    described = describe_pending(pending, current=True)
    assert described["reason"] == "A capture source stopped while the take was recording."
    assert detail not in str(described)


@pytest.mark.parametrize(
    ("detail", "said"),
    [
        ("tracking source not yet accepted", "tracking source not yet accepted"),
        ("capture is not running", "capture is not running"),
        ("tracking source is stale or has no sample yet", "tracking source is stale or has no sample yet"),
        ("no camera selected", "no camera selected"),
        # What follows the sentence was not written for the page and is dropped.
        (
            "tracking descriptor unsupported for recording: field 'head.position' has shape (4,)",
            "tracking descriptor unsupported for recording",
        ),
        ("capture is not running; and then some", "capture is not running"),
    ],
)
def test_a_capture_reason_is_passed_on_only_as_the_readiness_sentence_it_begins_with(detail, said):
    note = f"recording pipeline failed during recording: capture lost: {detail}"
    assert public_notes([note]) == [f"A capture source stopped while the take was recording: {said}."]


def test_a_note_about_an_encoder_is_said_as_well_as_the_note_it_was_appended_to():
    """The recorder appends it to whatever note it was writing; it must not be lost behind that note."""
    restart = _UNFINISHED
    stale = "tracking source is stale or has no sample yet"
    assert public_notes(
        [f"recording pipeline failed before stop: capture lost: {stale}; encoder release unconfirmed"]
    ) == [f"A capture source stopped while the take was recording: {stale}.", restart]
    assert public_notes(["write failed: boom; encoder release failed: [Errno 5] /data/x"]) == [
        "Writing the take to disk failed; see the backend log.",
        restart,
    ]
    assert public_notes(["checked step failed: io; encoder release unconfirmed"]) == [
        "Finishing the take failed part-way; see the backend log.",
        restart,
    ]
    assert public_notes(["something else; encoder release unconfirmed"]) == [
        "The recorder reported a problem; see the backend log.",
        restart,
    ]
    assert public_notes(["encoder release unconfirmed; data kept, restart the recorder"]) == [restart]
    described = describe_result(
        _result(
            Disposition.RECOVERY_REQUIRED,
            issues=(f"recording pipeline failed before stop: capture lost: {stale}; encoder release unconfirmed",),
            pending_path=ROOT / "s" / "e.pending",
        )
    )
    assert described["reasons"][-1] == restart and described["issues"][-1] == restart


# --- a take whose video encoder did not stop ----------------------------------------------------

#: The recorder's note on a take whose discard found an encoder still running after it was killed.
_STILL_RUNNING = ENCODER_STILL_RUNNING
_RUNNING = (
    "A video encoder of this take was still running when the take was stopped. Discard the take again; if that "
    "fails, restart the backend."
)
_CUT_OFF = "interrupted while writing; completeness cannot be established"


@pytest.mark.parametrize(
    "why_pending_now",
    [
        # A discard, of a take being recorded or of one that waited.
        (_STILL_RUNNING, _CUT_OFF),
        # A take that failed to start with one camera's encoder already running.
        (f"start failed: camera encoder could not open; {_STILL_RUNNING}", _CUT_OFF),
    ],
)
def test_a_take_whose_encoder_outlived_a_kill_is_offered_discard_again_and_told_of_the_restart(why_pending_now):
    """A discard stops an encoder by force. When that failed the recorder tries again at the next discard, so
    Discard stays; the sentences say what is left when it fails again. Recover is never offered."""
    pending = _pending("WRITING", recoverable=False, recorded=why_pending_now[:1], issues=why_pending_now)
    assert needs_restart(pending) and encoder_held(pending)
    row = describe_pending(pending, current=True)
    assert (row["needs_restart"], row["recoverable"], row["discardable"]) == (True, False, True)
    assert row["blocks_new_batch"] is True
    # The one thing to do is said first, whatever else the recorder noted, and then what it does for the take.
    assert (row["reason"], row["recover_note"]) == (_RUNNING, NEEDS_RESTART)
    assert "Discard tries again" in NEEDS_RESTART and "If that fails, restart the backend" in NEEDS_RESTART


@pytest.mark.parametrize(
    ("why_pending_now", "reason"),
    [
        # A stop whose encoder exited abnormally, or did not exit in time and was killed by the release.
        (
            ("writing step failed: video encoding failed: cam: boom; encoder release unconfirmed", _CUT_OFF),
            "Finishing the take failed part-way; see the backend log.",
        ),
        (
            ("write failed: boom; encoder release failed: [Errno 5] /data/x",),
            "Writing the take to disk failed; see the backend log.",
        ),
    ],
)
def test_a_take_whose_encoder_did_not_confirm_it_finished_is_offered_discard_and_holds_the_session(
    why_pending_now, reason
):
    """The take was to be kept and its video is in doubt. Discard removes it, encoder and all; until then its
    session cannot be closed, and the take is never offered Recover."""
    pending = _pending("WRITING", recoverable=False, recorded=why_pending_now[:1], issues=why_pending_now)
    assert encoder_held(pending) and not needs_restart(pending)
    row = describe_pending(pending, current=True)
    assert (row["needs_restart"], row["recoverable"], row["discardable"]) == (False, False, True)
    assert row["blocks_new_batch"] is True
    assert row["reason"] == reason
    assert row["recover_note"] == (
        "A video encoder of this take did not confirm that it stopped, so the take cannot be finished. Discard "
        "removes the take and stops the encoder."
    )
    # The result of the stop says the same of the encoder, after why the take was not finished.
    stopped = describe_result(_result(Disposition.RECOVERY_REQUIRED, issues=why_pending_now[:1]))
    assert stopped["reasons"] == [reason, _UNFINISHED]


def test_a_take_is_never_offered_recover_while_its_encoder_is_held_whatever_the_recorder_says_of_it():
    held = _pending("CHECKED", recoverable=True, issues=("checked step failed: io; encoder release unconfirmed",))
    row = describe_pending(held, current=True)
    assert (row["needs_restart"], row["recoverable"], row["discardable"]) == (False, False, True)
    assert row["recover_note"].endswith("Discard removes the take and stops the encoder.")


@pytest.mark.parametrize("noted", [_STILL_RUNNING, "sealed step failed: io; encoder release unconfirmed"])
def test_once_no_encoder_is_held_the_take_is_an_ordinary_one_and_its_old_note_is_not_repeated(noted):
    """The take's record keeps the note; the encoder went with the discard or with the backend that held it."""
    pending = _pending("WRITING", recoverable=False, recorded=(noted,), issues=(_CUT_OFF,))
    assert not encoder_held(pending) and not needs_restart(pending)
    row = describe_pending(pending, current=False)
    assert (row["needs_restart"], row["blocks_new_batch"], row["discardable"]) == (False, False, True)
    assert row["reason"] != _RUNNING and row["reason"] != _UNFINISHED
    assert row["recover_note"].endswith("It can only be discarded.")
    # Nor is it said of the take once it was discarded, on the page or in the day's summary.
    discarded = describe_result(_result(Disposition.DISCARDED, issues=(noted, _CUT_OFF)))
    assert _RUNNING not in discarded["issues"] and _UNFINISHED not in discarded["issues"]
    summary = describe_manifest(_manifest("DISCARDED", issues=[noted, _CUT_OFF]))
    assert _RUNNING not in summary["issues"] and _UNFINISHED not in summary["issues"]
    # While the take waits unresolved its record cannot tell which backend reads it, so the note stays.
    waiting = describe_manifest(_manifest("WRITING", issues=[noted]))["reasons"]
    assert _RUNNING in waiting or _UNFINISHED in waiting


# --- the rows that are not an ordinary pending take ---------------------------------------------


def test_a_complete_take_held_back_by_the_settings_says_what_it_needs_and_never_to_discard_it():
    for phase, finalization in (("SEALED", None), ("CHECKED", "KEEP"), ("CHECKED", "QUARANTINE")):
        pending = _pending(
            phase,
            recoverable=False,
            finalization=finalization,
            issues=("recorded with a different configuration",),
        )
        described = describe_pending(pending, current=False)
        assert (described["recoverable"], described["recoverable_known"]) == (False, True)
        assert described["discardable"] is True
        assert described["recover_note"] == (
            "This take can be finished once the station is set up as when it was recorded: the same cameras and "
            "settings."
        )
        assert "discard" not in (described["recover_note"] + described["reason"]).lower()
        # While no camera is accepted the settings cannot be compared: nothing is said either way.
        unknown = describe_pending(pending, current=False, cameras_known=False)
        assert (unknown["recoverable"], unknown["recoverable_known"]) == (False, False)
        assert unknown["discardable"] is True
        assert (
            unknown["recover_note"] == "Whether this take can be finished is known once the cameras are connected."
        )


def test_what_does_not_depend_on_the_cameras_is_said_whether_or_not_one_is_accepted():
    writing = _pending(
        "WRITING", recoverable=False, issues=("interrupted while writing; completeness cannot be established",)
    )
    ready = _pending("CHECKED", recoverable=True, finalization="KEEP")
    for pending in (writing, ready):
        assert describe_pending(pending, current=False, cameras_known=False) == describe_pending(
            pending, current=False
        )


def test_a_take_rejected_for_integrity_says_its_state_and_offers_discard_only():
    pending = _pending(
        "REJECTED",
        recoverable=False,
        finalization="RETAIN",
        issues=("rejected by the integrity check; its data was kept",),
        recorded=("group totals were not refreshed: x",),
    )
    described = describe_pending(pending, current=False)
    assert (described["phase"], described["recoverable"], described["discardable"]) == ("REJECTED", False, True)
    assert described["reason"] == "This take failed its integrity check; its data was kept on disk."
    assert described["recover_note"] == (
        "This take failed its integrity check and cannot be recovered. Discard removes its data."
    )


def test_a_take_whose_discard_began_says_so_and_offers_discard_only():
    pending = _pending(
        "SEALED",
        recoverable=False,
        issues=("discard failed: [Errno 5] /data/x", "a discard of this take was started and did not finish"),
        discard_requested=True,
    )
    described = describe_pending(pending, current=True)
    assert (described["recoverable"], described["discardable"]) == (False, True)
    assert described["reason"] == "A discard of this take was started and did not finish."
    assert described["recover_note"] == (
        "A discard of this take was started, so its data may be incomplete. Discard it again to finish."
    )
    # Not a matter of the cameras: it is said the same while none is accepted.
    assert describe_pending(pending, current=True, cameras_known=False) == described
    assert public_notes(pending.issues) == [
        "Discarding the take failed part-way; discard it again.",
        "A discard of this take was started and did not finish.",
    ]


def test_a_record_found_in_another_sessions_directory_offers_nothing():
    pending = _pending(
        "WRITING",
        recoverable=False,
        issues=("written for another session; this session directory was copied or renamed",),
        recorded=("recording pipeline failed during recording: capture lost: capture is not running",),
        misplaced=True,
    )
    described = describe_pending(pending, current=False)
    assert (described["recoverable"], described["discardable"]) == (False, False)
    assert described["reason"] == (
        "This take's record was written for another session: its folder was copied or renamed by hand."
    )
    # What to do about it, in a sentence; without the session's name when the record does not give it.
    assert described["recover_note"] == (
        "Nothing is done with this take from this page. On the recordings disk, delete its folder if it is a "
        "copy, or give the folder back the name it had before if it was renamed."
    )
    assert public_notes(pending.issues) == [described["reason"]]
    named = describe_pending(
        dataclasses.replace(pending, written_for="session_20261126-081500_abc123"), current=False
    )
    assert named["recover_note"] == (
        "Nothing is done with this take from this page. On the recordings disk, delete its folder if it is a "
        "copy, or give the folder back the name session_20261126-081500_abc123 if it was renamed."
    )


def test_the_days_summary_says_a_rejected_takes_data_is_gone_once_its_discard_was_asked_for():
    failed = {"outcome": "FAILED", "issues": ["cam: no rows"], "warnings": [], "check_results": []}
    kept = _manifest("REJECTED", quality=failed, finalization="RETAIN")
    assert describe_manifest(kept)["media_removed"] is False
    asked = _manifest("REJECTED", quality=failed, finalization="RETAIN", discard_requested=True)
    assert describe_manifest(asked)["media_removed"] is True


def test_a_take_too_short_for_a_rate_says_how_many_frames_in_how_long_and_that_the_rule_did_not_judge_it():
    def warning(frames, span):
        result = _failed(
            "camera_rate_measurable:head_human_camera", "too short", frames=frames, span_s=span, needed_s=1 / 3
        )
        report = _report(result, warnings=("too short",))
        kept = _result(Disposition.KEPT, decision=QcDecision.PASSED, capture=report, final_path=ROOT / "s" / "e")
        return describe_result(kept)["warnings"]

    assert warning(1, 0.0) == [
        "Camera head_human_camera recorded 1 frame in 0.00 s, too short to measure its rate (that takes 0.33 s), "
        "so the camera rate rule did not judge this take."
    ]
    assert warning(7, 0.2333)[0].startswith("Camera head_human_camera recorded 7 frames in 0.23 s, too short")


# --- the one fact about the disk, and a discard that was refused ---------------------------------

FULL = "The recordings disk is full. Free space, then record again."
QUOTA = "The disk quota for the recordings is used up. Free space or raise the quota, then record again."
READ_ONLY = "The recordings folder is read-only. Make it writable, then record again."
DENIED = "The backend may not write to the recordings folder. Fix its permissions, then record again."


@pytest.mark.parametrize(
    ("note", "sentences"),
    [
        (
            "write failed [storage: full]: [Errno 28] No space left on device: '/data/recordings/s/cam.mp4'",
            ["Writing the take to disk failed; see the backend log.", FULL],
        ),
        (
            "checked step failed [storage: quota]: [Errno 122] Disk quota exceeded: '/data/recordings/s'",
            ["Finishing the take failed part-way; see the backend log.", QUOTA],
        ),
        (
            "start failed [storage: read-only]: [Errno 30] Read-only file system: '/data/recordings/s'",
            ["The take failed to start; see the backend log.", READ_ONLY],
        ),
        (
            "discard failed [storage: denied]: [Errno 13] Permission denied: '/data/recordings/s/e.pending'",
            ["Discarding the take failed part-way; discard it again.", DENIED],
        ),
        (
            "the take was written and sealed [storage: full], but its SEALED manifest could not be saved "
            "([Errno 28] No space left on device); it cannot be resumed, so discard it with discard_pending and "
            "record again",
            ["The take was written but its record could not be saved.", FULL],
        ),
        (
            "sealed step failed [storage: full]: [Errno 28] No space left; encoder release unconfirmed",
            [
                "Finishing the take failed part-way; see the backend log.",
                FULL,
                _UNFINISHED,
            ],
        ),
    ],
)
def test_a_note_that_carries_the_recorders_word_for_the_disk_says_it_in_a_sentence(note, sentences):
    assert public_notes([note]) == sentences
    assert "/data" not in " ".join(sentences) and "Errno" not in " ".join(sentences)


@pytest.mark.parametrize(
    "note",
    [
        # The system's text says the disk is full; the recorder did not, so nothing is concluded from it.
        "write failed: [Errno 28] No space left on device: '/data/recordings/s/cam.mp4'",
        "checked step failed: could not write '/data/x [storage: full]/y'",
        "write failed: boom [storage: full]",
        "write failed [storage: something-new]: x",
        "recording pipeline failed during recording: write failed [storage: full]: x",
    ],
)
def test_the_disk_is_named_only_from_the_recorders_own_mark_at_the_head_of_a_note(note):
    assert not {FULL, QUOTA, READ_ONLY, DENIED} & set(public_notes([note]))


def test_a_discard_that_was_refused_is_not_called_a_discard_to_repeat():
    saved = "discard refused: the take is already in its final place; recover it to finish"
    assert public_notes([saved]) == [
        "This take is already saved; only its last record is missing. Use Recover to finish it."
    ]
    foreign = "discard refused: the directory under the take's name is not the take's own"
    assert public_notes([foreign]) == [
        "The folder under this take's name is not the take's own, so nothing was removed. It has to be looked at "
        "by hand; see the backend log."
    ]
    assert "discard it again" not in " ".join(public_notes([saved, foreign]))
    assert public_notes(["discard failed: [Errno 5] /data/x"]) == [
        "Discarding the take failed part-way; discard it again."
    ]


def _camera_reasons(**measurements):
    """The reasons of a take rejected by the camera rule, from what the rule stored about the camera."""
    result = _failed(
        "camera_min_fps:head_human_camera",
        "the finding as the checker wrote it",
        minimum_fps=25.8,
        expected_fps=30.0,
        **measurements,
    )
    rejected = _result(Disposition.REJECTED, decision=QcDecision.REJECTED_CAMERA, capture=_report(result))
    return describe_result(rejected)["reasons"]


def test_a_camera_that_recorded_a_part_of_the_take_says_how_many_frames_and_how_many_the_take_holds():
    check = "Check the camera's cable and the load on this PC, then record the take again."
    counted = dict(span_s=0.0, take_s=1.5, take_frames=45.0, needed_frames=36.12)
    assert _camera_reasons(frames=1, **counted) == [
        f"Camera head_human_camera recorded 1 frame; a take of 1.5 s holds about 45. {check}"
    ]
    # Its rate while it ran was fine, so the rate is not what the operator is told.
    ran_a_ninth = dict(fps=30.0, frames=11, span_s=0.333, take_s=3.0, take_frames=90.0, needed_frames=74.82)
    assert _camera_reasons(**ran_a_ninth) == [
        f"Camera head_human_camera recorded 11 frames; a take of 3.0 s holds about 90. {check}"
    ]


def test_a_camera_that_was_slow_while_it_ran_is_told_its_rate_also_when_it_is_short_of_frames_too():
    both = dict(fps=16.63, frames=57, span_s=3.37, take_s=3.98, take_frames=119.5, needed_frames=100.2)
    assert _camera_reasons(**both) == [
        "Camera head_human_camera averaged 16.6 fps, below the minimum of 25.8 fps (0.86 of 30 fps). Check the "
        "camera's cable and the load on this PC, then record the take again."
    ]


def test_a_stored_camera_result_without_the_frame_counts_is_told_in_the_checkers_own_words():
    # A record written before the take's frame count was stored: nothing to build the sentence from.
    assert _camera_reasons(frames=1, span_s=0.0, take_s=1.5) == ["the finding as the checker wrote it"]
