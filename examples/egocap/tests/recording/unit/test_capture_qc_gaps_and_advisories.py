# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The tracking-gap, duration, zero-pose, camera-rate-deviation and resolution checks, and their switches.

Explicit arrays with known answers, written to real Zarr groups (and one real encoded video) and read back by
the production checker. Each check is exercised on both sides of its threshold.
"""

import cv2
import numpy as np
import pytest
import zarr

from egocap.recording.capture_measure import longest_gap_seconds, video_frame_size, zeroed_pose_rows
from egocap.recording.capture_qc import (
    ALGORITHM_VERSION,
    CaptureQcConfig,
    PolicySource,
    QcDecision,
    advisory_results,
    check_capture_quality,
    decide,
    deciding_results,
    policy_to_dict,
    quality_attributes,
)
from egocap.recording.dataset_check import CheckResult, Outcome, QualityReport
from egocap.recording.episode_store import FieldSpec, NumericSourceSpec, VideoSourceSpec

TRACKER = NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (4, 4)),))
CAMERA = VideoSourceSpec("cam", 64, 48, 60.0)


def _moving_poses(rows):
    """Homogeneous transforms whose translation changes every row."""
    poses = np.broadcast_to(np.eye(4), (rows, 4, 4)).copy()
    poses[:, 0, 3] = np.arange(rows, dtype=np.float64)
    return poses


def _episode(tmp_path, *, cam_times=None, tracker_times=None, poses=None, name="ep"):
    """A staged episode with one camera and one tracker; defaults are 2 s of healthy data at 60 Hz and 10 Hz.

    A camera left to the default records for as long as the tracker did, at 60 Hz (2 s when the tracker has
    no span of its own).
    """
    root = zarr.open_group(str(tmp_path / name), mode="w")
    tracker_times = np.arange(21) / 10.0 if tracker_times is None else np.asarray(tracker_times, dtype=np.float64)
    seconds = float(tracker_times[-1] - tracker_times[0]) if len(tracker_times) > 1 else 2.0
    whole_take = np.arange(int(round(seconds * 60.0)) + 1) / 60.0
    cam_times = whole_take if cam_times is None else np.asarray(cam_times, dtype=np.float64)
    root.create_group("cam").create_array("capture_time", data=cam_times)
    tracker = root.create_group("tracker")
    tracker.create_array("capture_time", data=tracker_times)
    tracker.create_array("pose", data=_moving_poses(len(tracker_times)) if poses is None else poses)
    return tmp_path / name


def _write_video(path, width, height, frames=3):
    """A real encoded file of the given frame size."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
    for _ in range(frames):
        writer.write(np.zeros((height, width, 3), dtype=np.uint8))
    writer.release()


def _config(**overrides):
    base = dict(
        camera_expected_fps=(("cam", 60.0),),
        pose_streams=(("tracker", "pose"),),
        tracking_gap_sources=("tracker",),
        duration_limits_s=(1.0, 600.0),
    )
    return CaptureQcConfig(**{**base, **overrides})


def _by_name(report):
    return {r.name: r for r in report.check_results}


def test_the_algorithm_version_names_the_rules_with_the_added_checks():
    assert ALGORITHM_VERSION == 4


def test_a_healthy_take_passes_every_added_check_and_stores_its_measurements(tmp_path):
    report = check_capture_quality(_episode(tmp_path), _config())
    results = _by_name(report)
    assert report.outcome is Outcome.PASSED and not report.warnings and decide(report) is QcDecision.PASSED
    assert results["tracking_gap_warning:tracker"].measurements == {
        "longest_gap_s": pytest.approx(0.1),
        "limit_s": 1.0,
        "rows": 21,
    }
    assert results["duration_warning"].measurements == {
        "duration_s": pytest.approx(2.0),
        "min_s": 1.0,
        "max_s": 600.0,
    }
    assert results["zero_pose:tracker/pose"].measurements == {"zero_rows": 0, "rows": 21}
    deviation = results["camera_fps_deviation:cam"].measurements
    assert deviation["fps"] == pytest.approx(60.0) and deviation["deviation_pct"] == pytest.approx(0.0)
    assert deviation["expected_fps"] == 60.0 and deviation["limit_pct"] == 10.0
    assert results["camera_min_fps:cam"].measurements == {
        "fps": pytest.approx(60.0),
        "minimum_fps": pytest.approx(51.6),
        "expected_fps": 60.0,
        "frames": 121,
        "span_s": pytest.approx(2.0),
        "take_s": pytest.approx(2.0),
        "take_frames": pytest.approx(120.0),
        "needed_frames": pytest.approx(0.86 * 117),
    }
    assert results["sustained_freeze:tracker/pose"].measurements == {"longest_still_s": 0.0, "limit_s": 1.0}


@pytest.mark.parametrize(("hole", "fails"), [(0.9, False), (1.0, True), (1.5, True)])
def test_a_hole_in_the_rows_is_a_tracking_gap_at_the_limit_and_above(tmp_path, hole, fails):
    times = np.concatenate([np.arange(6) / 10.0, 0.5 + hole + np.arange(6) / 10.0])
    report = check_capture_quality(_episode(tmp_path, tracker_times=times), _config())
    gap = _by_name(report)["tracking_gap_warning:tracker"]
    assert (gap.outcome is Outcome.FAILED) is fails
    assert gap.measurements["longest_gap_s"] == pytest.approx(hole)
    assert not fails or gap.issues == (f"tracker: no row for {hole:.2f}s (limit 1.0s)",)


def test_a_hole_in_the_rows_is_seen_by_the_gap_check_and_not_by_the_freeze_check(tmp_path):
    times = np.concatenate([np.arange(6) / 10.0, 2.0 + np.arange(6) / 10.0])
    report = check_capture_quality(_episode(tmp_path, tracker_times=times), _config())
    results = _by_name(report)
    assert results["sustained_freeze:tracker/pose"].outcome is Outcome.PASSED
    assert results["sustained_freeze:tracker/pose"].measurements["longest_still_s"] == 0.0
    assert results["tracking_gap_warning:tracker"].outcome is Outcome.FAILED


def test_a_tracking_gap_only_warns_by_default_and_marks_the_take_bad_when_switched_on(tmp_path):
    times = np.concatenate([np.arange(6) / 10.0, 2.0 + np.arange(6) / 10.0])
    path = _episode(tmp_path, tracker_times=times)
    warned = check_capture_quality(path, _config())
    assert decide(warned) is QcDecision.PASSED and warned.outcome is Outcome.PASSED
    assert warned.warnings == ("tracker: no row for 1.50s (limit 1.0s)",) and not warned.issues
    gated = check_capture_quality(path, _config(tracking_gap_marks_bad=True))
    assert "tracking_gap_warning:tracker" not in _by_name(gated)
    assert _by_name(gated)["tracking_gap:tracker"].outcome is Outcome.FAILED
    assert decide(gated) is QcDecision.FLAGGED_BAD and gated.issues == ("tracker: no row for 1.50s (limit 1.0s)",)


@pytest.mark.parametrize("rows", [0, 1])
def test_a_tracking_source_with_fewer_than_two_rows_is_a_gap_finding(tmp_path, rows):
    path = _episode(tmp_path, tracker_times=np.arange(rows) / 10.0)
    gap = _by_name(check_capture_quality(path, _config()))["tracking_gap_warning:tracker"]
    assert gap.outcome is Outcome.FAILED and gap.issues == (f"tracker: only {rows} row(s) recorded",)
    assert gap.measurements["rows"] == rows and gap.measurements["longest_gap_s"] == 0.0


def test_a_gating_tracking_gap_counts_in_the_stored_tracking_verdict(tmp_path):
    times = np.concatenate([np.arange(6) / 10.0, 2.0 + np.arange(6) / 10.0])
    report = check_capture_quality(_episode(tmp_path, tracker_times=times), _config(tracking_gap_marks_bad=True))
    attributes = quality_attributes(decide(report), report, None)
    assert attributes["bad_episode"] is True and attributes["freeze_check_passed"] is False
    assert attributes["freeze_check_issues"] == ["tracker: no row for 1.50s (limit 1.0s)"]


@pytest.mark.parametrize(
    ("seconds", "limits", "fails"),
    [(2.0, (1.0, 600.0), False), (2.0, (2.0, 600.0), False), (2.0, (2.5, 600.0), True), (2.0, (0.5, 1.5), True)],
)
def test_duration_is_judged_against_both_limits_inclusive(tmp_path, seconds, limits, fails):
    report = check_capture_quality(_episode(tmp_path), _config(duration_limits_s=limits))
    duration = _by_name(report)["duration_warning"]
    assert (duration.outcome is Outcome.FAILED) is fails
    assert duration.measurements["duration_s"] == pytest.approx(seconds)
    assert not fails or duration.issues == (f"the take lasted 2.00s, outside {limits[0]}s to {limits[1]}s",)


def test_duration_is_the_longest_span_of_one_source_never_a_difference_across_sources(tmp_path):
    # The camera's clock starts 100 s after the tracker's: a span taken across the two would be over 100 s.
    path = _episode(tmp_path, cam_times=100.0 + np.arange(61) / 60.0, tracker_times=np.arange(31) / 10.0)
    duration = _by_name(check_capture_quality(path, _config()))["duration_warning"]
    assert duration.measurements["duration_s"] == pytest.approx(3.0) and duration.outcome is Outcome.PASSED


def test_duration_only_warns_by_default_and_marks_the_take_bad_when_switched_on(tmp_path):
    path = _episode(tmp_path)
    warned = check_capture_quality(path, _config(duration_limits_s=(5.0, 600.0)))
    assert decide(warned) is QcDecision.PASSED and warned.warnings == (
        "the take lasted 2.00s, outside 5.0s to 600.0s",
    )
    gated = check_capture_quality(path, _config(duration_limits_s=(5.0, 600.0), duration_marks_bad=True))
    assert "duration_warning" not in _by_name(gated) and _by_name(gated)["duration"].outcome is Outcome.FAILED
    assert decide(gated) is QcDecision.FLAGGED_BAD
    # The take's length is not a tracking fault, so the tracking verdict stays as the tracking gates left it.
    assert quality_attributes(QcDecision.FLAGGED_BAD, gated, None)["freeze_check_passed"] is True


def test_a_take_with_no_rows_at_all_has_no_duration(tmp_path):
    path = _episode(tmp_path, cam_times=[], tracker_times=[])
    duration = _by_name(check_capture_quality(path, _config()))["duration_warning"]
    assert duration.outcome is Outcome.FAILED and duration.measurements["duration_s"] == 0.0


def test_without_duration_limits_no_duration_check_runs(tmp_path):
    names = set(_by_name(check_capture_quality(_episode(tmp_path), _config(duration_limits_s=None))))
    assert not {"duration", "duration_warning"} & names


@pytest.mark.parametrize(
    ("fps", "fails", "side"), [(65.0, False, ""), (67.0, True, "above"), (53.0, True, "below")]
)
def test_camera_rate_deviation_warns_in_either_direction_past_the_limit(tmp_path, fps, fails, side):
    path = _episode(tmp_path, cam_times=np.arange(121) / fps)
    report = check_capture_quality(path, _config())
    deviation = _by_name(report)["camera_fps_deviation:cam"]
    assert (deviation.outcome is Outcome.FAILED) is fails
    assert not fails or f"{side} the expected 60.0 (limit 10.0%)" in deviation.issues[0]
    # 53 fps is above the 51.6 minimum, so only the two-sided warning sees it; neither case changes the decision.
    assert decide(report) is QcDecision.PASSED and (report.warnings == deviation.issues if fails else True)


def test_a_rate_declared_too_low_is_caught_by_the_deviation_warning_only(tmp_path):
    # The camera really runs at 60 while 30 was declared: the one-sided minimum passes and cannot see it.
    report = check_capture_quality(_episode(tmp_path), _config(camera_expected_fps=(("cam", 30.0),)))
    results = _by_name(report)
    assert results["camera_min_fps:cam"].outcome is Outcome.PASSED
    assert results["camera_fps_deviation:cam"].outcome is Outcome.FAILED
    assert results["camera_fps_deviation:cam"].measurements["deviation_pct"] == pytest.approx(100.0)


def test_zeroed_pose_rows_are_counted_and_warned_without_changing_the_decision(tmp_path):
    poses = _moving_poses(21)
    poses[[3, 7, 8]] = 0.0
    report = check_capture_quality(_episode(tmp_path, poses=poses), _config(freeze_seconds=5.0))
    zero = _by_name(report)["zero_pose:tracker/pose"]
    assert zero.outcome is Outcome.FAILED and zero.measurements == {"zero_rows": 3, "rows": 21}
    assert zero.issues == ("tracker/pose: 3 of 21 rows hold a zeroed pose (below 0.0001)",)
    assert decide(report) is QcDecision.PASSED and zero.issues[0] in report.warnings


def test_a_row_is_zeroed_when_any_one_of_its_transforms_is(tmp_path):
    hand = np.broadcast_to(np.eye(4), (5, 25, 4, 4)).copy()
    hand[2, 11] = 0.0  # one finger joint of one row
    hand[4, :] = 5e-5  # every joint below the tolerance
    assert zeroed_pose_rows(hand, 1e-4) == 2
    assert zeroed_pose_rows(hand, 1e-5) == 1


def test_zeroed_rows_of_a_field_that_is_not_made_of_transforms_are_judged_whole():
    values = np.ones((4, 3))
    values[1] = 0.0
    values[2, 0] = 0.0  # one zero element is not a zeroed row
    assert zeroed_pose_rows(values, 1e-4) == 1
    assert zeroed_pose_rows(np.zeros((0, 4, 4)), 1e-4) == 0
    assert zeroed_pose_rows(np.float64(0.0), 1e-4) == 0


def test_longest_gap_needs_two_rows_and_reports_the_widest_interval():
    assert longest_gap_seconds(np.array([])) == 0.0 and longest_gap_seconds(np.array([4.0])) == 0.0
    assert longest_gap_seconds(np.array([0.0, 0.1, 0.9, 1.0])) == pytest.approx(0.8)


def test_resolution_passes_when_the_encoded_size_is_the_declared_one(tmp_path):
    path = _episode(tmp_path)
    _write_video(path / "cam.mp4", 64, 48)
    report = check_capture_quality(path, _config(camera_expected_size=(("cam", (64, 48)),)))
    resolution = _by_name(report)["resolution:cam"]
    assert resolution.outcome is Outcome.PASSED
    assert resolution.measurements == {"width": 64, "height": 48, "expected_width": 64, "expected_height": 48}


def test_resolution_warns_when_the_encoded_size_differs_and_never_decides(tmp_path):
    path = _episode(tmp_path)
    _write_video(path / "cam.mp4", 32, 24)
    report = check_capture_quality(path, _config(camera_expected_size=(("cam", (64, 48)),)))
    resolution = _by_name(report)["resolution:cam"]
    assert resolution.outcome is Outcome.FAILED
    assert resolution.issues == ("cam: encoded frames are 32x24, declared 64x48",)
    assert report.warnings == resolution.issues and decide(report) is QcDecision.PASSED


@pytest.mark.parametrize("content", [None, b"not a video"])
def test_a_missing_or_unreadable_video_is_an_error_of_the_resolution_check_not_a_pass(tmp_path, content):
    path = _episode(tmp_path)
    if content is not None:
        (path / "cam.mp4").write_bytes(content)
    report = check_capture_quality(path, _config(camera_expected_size=(("cam", (64, 48)),)))
    resolution = _by_name(report)["resolution:cam"]
    assert resolution.outcome is Outcome.ERROR
    # The finding is stored with the take and can reach the operator, so it must not hold the file's location.
    assert resolution.issues == (
        "resolution:cam could not run: ValueError: the video file is missing or cannot be opened",
    )
    assert str(tmp_path) not in resolution.issues[0]
    assert report.warnings == resolution.issues and decide(report) is QcDecision.PASSED


def test_video_frame_size_reads_the_header_and_refuses_a_missing_file(tmp_path):
    _write_video(tmp_path / "v.mp4", 48, 32)
    assert video_frame_size(tmp_path / "v.mp4") == (48, 32)
    with pytest.raises(ValueError, match="missing or cannot be opened") as raised:
        video_frame_size(tmp_path / "absent.mp4")
    assert str(tmp_path) not in str(raised.value)


def test_a_default_size_resolves_to_the_sources_own_and_an_explicit_size_wins():
    video = (CAMERA, VideoSourceSpec("other", 32, 24, 30.0))
    config = _config(camera_expected_size=(("cam", None), ("other", (640, 480)), ("ghost", None)))
    assert config.resolved(video).camera_expected_size == (
        ("cam", (64, 48)),
        ("other", (640, 480)),
        ("ghost", None),
    )


def test_checking_with_an_unresolved_size_or_rate_is_an_error_for_that_check_not_a_crash(tmp_path):
    config = _config(camera_expected_fps=(("cam", None),), camera_expected_size=(("cam", None),))
    results = _by_name(check_capture_quality(_episode(tmp_path), config))
    for name in ("resolution:cam", "camera_fps_deviation:cam"):
        assert results[name].outcome is Outcome.ERROR and "unresolved" in results[name].issues[0]


def test_a_check_that_cannot_read_its_data_is_an_error_and_a_gating_one_retains_the_take(tmp_path):
    path = _episode(tmp_path)
    config = _config(tracking_gap_sources=("ghost",), pose_streams=(("ghost", "pose"),), freeze_enabled=False)
    warned = _by_name(check_capture_quality(path, config))
    assert warned["tracking_gap_warning:ghost"].outcome is Outcome.ERROR
    assert warned["zero_pose:ghost/pose"].outcome is Outcome.ERROR
    assert decide(check_capture_quality(path, config)) is QcDecision.PASSED
    gated = check_capture_quality(path, _config(tracking_gap_sources=("ghost",), tracking_gap_marks_bad=True))
    assert _by_name(gated)["tracking_gap:ghost"].outcome is Outcome.ERROR and decide(gated) is QcDecision.ERROR


def test_a_source_without_timestamps_makes_the_duration_check_an_error(tmp_path):
    path = _episode(tmp_path)
    zarr.open_group(str(path), mode="r+").create_group("stray")
    report = check_capture_quality(path, _config(duration_marks_bad=True))
    assert _by_name(report)["duration"].outcome is Outcome.ERROR and decide(report) is QcDecision.ERROR


def test_warnings_of_every_added_check_together_never_change_the_decision(tmp_path):
    poses = _moving_poses(12)
    poses[0] = 0.0
    times = np.concatenate([np.arange(6) / 10.0, 2.0 + np.arange(6) / 10.0])
    path = _episode(tmp_path, cam_times=np.arange(176) / 70.0, tracker_times=times, poses=poses)
    _write_video(path / "cam.mp4", 32, 24)
    config = _config(duration_limits_s=(10.0, 600.0), camera_expected_size=(("cam", (64, 48)),))
    report = check_capture_quality(path, config)
    failed = {name for name, r in _by_name(report).items() if r.outcome is Outcome.FAILED}
    assert failed == {
        "tracking_gap_warning:tracker",
        "duration_warning",
        "zero_pose:tracker/pose",
        "camera_fps_deviation:cam",
        "resolution:cam",
    }
    assert report.outcome is Outcome.PASSED and not report.issues and len(report.warnings) == 5
    assert decide(report) is QcDecision.PASSED
    assert quality_attributes(QcDecision.PASSED, report, None)["bad_episode"] is False


def test_switching_a_gate_off_leaves_its_streams_to_the_advisories(tmp_path):
    frozen = np.broadcast_to(np.eye(4), (21, 4, 4)).copy()
    path = _episode(tmp_path, cam_times=np.arange(121) / 30.0, poses=frozen)
    judged = check_capture_quality(path, _config())
    assert decide(judged) is QcDecision.REJECTED_CAMERA
    report = check_capture_quality(
        path, _config(camera_min_fps_enabled=False, freeze_enabled=False, dead_stream_enabled=False)
    )
    names = set(_by_name(report))
    assert not {"camera_min_fps:cam", "sustained_freeze:tracker/pose", "dead_stream:tracker/pose"} & names
    assert {"frame_drops:cam", "camera_fps_deviation:cam", "flat_motion:tracker/pose"} <= names
    assert decide(report) is QcDecision.PASSED and report.warnings


def test_an_unreadable_episode_reports_only_the_gates_that_are_switched_on(tmp_path):
    every = _config(tracking_gap_marks_bad=True, duration_marks_bad=True)
    report = check_capture_quality(tmp_path / "missing", every)
    assert {r.name for r in report.check_results} == {
        "camera_min_fps:cam",
        "sustained_freeze:tracker/pose",
        "tracking_gap:tracker",
        "duration",
    }
    assert decide(report) is QcDecision.ERROR
    none = _config(camera_min_fps_enabled=False, freeze_enabled=False)
    assert check_capture_quality(tmp_path / "missing", none).check_results == ()


@pytest.mark.parametrize(
    ("overrides", "problem"),
    [
        ({"tracking_gap_sources": ("nope",)}, "tracking_gap_sources names unknown numeric source 'nope'"),
        ({"tracking_gap_seconds": 0.0}, "tracking_gap_seconds must be a finite number > 0"),
        ({"zero_pose_eps": -1.0}, "zero_pose_eps must be a finite number > 0"),
        ({"fps_deviation_pct": float("inf")}, "fps_deviation_pct must be a finite number > 0"),
        ({"duration_limits_s": (5.0, 5.0)}, "duration_limits_s must be a finite (shortest, longest)"),
        ({"duration_limits_s": (-1.0, 5.0)}, "duration_limits_s must be a finite (shortest, longest)"),
        ({"duration_limits_s": (1.0, float("inf"))}, "duration_limits_s must be a finite (shortest, longest)"),
        ({"camera_expected_size": (("nope", None),)}, "camera_expected_size names unknown video source 'nope'"),
        ({"camera_expected_size": (("cam", (0, 48)),)}, "camera_expected_size for 'cam' must be a positive width"),
        (
            {"camera_expected_size": (("cam", (64.0, 48)),)},
            "camera_expected_size for 'cam' must be a positive width",
        ),
    ],
)
def test_configuration_problems_of_the_added_checks_are_named(overrides, problem):
    problems = _config(**overrides).problems((TRACKER,), (CAMERA,))
    assert any(problem in p for p in problems), problems


def test_a_configuration_with_every_added_check_declared_has_no_problems():
    config = _config(camera_expected_size=(("cam", None),))
    assert config.problems((TRACKER,), (CAMERA,)) == []


@pytest.mark.parametrize(
    "only",
    [
        {"tracking_gap_sources": ("tracker",)},
        {"duration_limits_s": (1.0, 2.0)},
        {"camera_expected_size": (("cam", None),)},
    ],
)
def test_declaring_any_one_added_check_is_enough_to_have_something_to_run(only):
    assert CaptureQcConfig(**only).problems((TRACKER,), (CAMERA,)) == []
    assert CaptureQcConfig().problems((TRACKER,), (CAMERA,)) == ["capture QC names no check to run"]


def test_the_stored_policy_holds_the_added_thresholds_and_where_the_values_came_from():
    source = PolicySource(
        "data_check_config.yaml",
        "digest",
        (("guardrails.camera_expected_fps", (("cam", 30.0),)), ("guardrails.freeze_seconds", 2.0)),
    )
    policy = policy_to_dict(_config(source=source, camera_expected_size=(("cam", (64, 48)),)))
    assert policy["tracking_gap_seconds"] == 1.0 and policy["tracking_gap_marks_bad"] is False
    assert policy["zero_pose_eps"] == 1e-4 and policy["fps_deviation_pct"] == 10.0
    assert policy["duration_limits_s"] == (1.0, 600.0) and policy["duration_marks_bad"] is False
    assert policy["camera_expected_size"] == (("cam", (64, 48)),)
    assert policy["source"] == {
        "defaults_file": "data_check_config.yaml",
        "defaults_sha256": "digest",
        "station_overrides": {"guardrails.camera_expected_fps": {"cam": 30.0}, "guardrails.freeze_seconds": 2.0},
    }
    assert policy_to_dict(_config())["source"] == {
        "defaults_file": "",
        "defaults_sha256": "",
        "station_overrides": {},
    }


def _results(*named):
    return QualityReport(Outcome.PASSED, (), (), tuple(CheckResult(name, outcome) for name, outcome in named))


def test_the_results_behind_a_decision_are_the_failed_gates_of_the_class_that_decided():
    report = _results(
        ("camera_min_fps:cam", Outcome.FAILED),
        ("camera_frame_parity", Outcome.PASSED),
        ("sustained_freeze:t/pose", Outcome.FAILED),
        ("tracking_gap:t", Outcome.FAILED),
        ("duration", Outcome.FAILED),
        ("avatar_hand_liveness:t/left", Outcome.ERROR),
        ("tracking_gap_warning:t", Outcome.FAILED),
        ("frame_drops:cam", Outcome.FAILED),
    )
    names = lambda decision: [r.name for r in deciding_results(report, decision)]  # noqa: E731
    assert names(QcDecision.REJECTED_CAMERA) == ["camera_min_fps:cam"]
    assert names(QcDecision.FLAGGED_BAD) == ["sustained_freeze:t/pose", "tracking_gap:t", "duration"]
    assert names(QcDecision.ERROR) == ["avatar_hand_liveness:t/left"]
    assert names(QcDecision.PASSED) == [] and names(QcDecision.SKIPPED) == []
    assert deciding_results(None, QcDecision.FLAGGED_BAD) == ()


def test_the_advisory_results_are_the_warnings_that_did_not_pass_never_a_gate():
    report = _results(
        ("camera_min_fps:cam", Outcome.FAILED),
        ("duration", Outcome.FAILED),
        ("duration_warning", Outcome.FAILED),
        ("tracking_gap_warning:t", Outcome.PASSED),
        ("zero_pose:t/pose", Outcome.FAILED),
        ("resolution:cam", Outcome.ERROR),
    )
    assert [r.name for r in advisory_results(report)] == ["duration_warning", "zero_pose:t/pose", "resolution:cam"]
    assert advisory_results(None) == ()
