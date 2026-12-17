# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A camera rate that cannot be measured is not a rate under the limit, and a camera that recorded a fraction
of a take that lasted has failed, however good its rate while it ran.

Explicit camera timestamps with known answers, written to real Zarr groups and read back by the production
checker. The rate rule asks two things of a camera: its rate over its own frames, when they span ten frame
intervals of its expected rate; and, in a take of thirteen intervals or more, that it recorded the minimum share
of the frames a take of that length holds, less three intervals. A take too short for both is not judged. The
edges are exercised on both sides at every camera rate in use.
"""

import numpy as np
import pytest
import zarr

from egocap.recording import capture_measure, capture_qc
from egocap.recording.capture_measure import average_fps
from egocap.recording.capture_qc import CaptureQcConfig, QcDecision, check_capture_quality, decide
from egocap.recording.dataset_check import Outcome

FPS = 30.0


def _episode(tmp_path, cam_times, *, tracker_seconds=None, name="ep"):
    """A staged episode: the camera's frames at ``cam_times``, and a moving tracker.

    The tracker spans the same time as the camera's frames unless ``tracker_seconds`` says how long the take
    really lasted.
    """
    root = zarr.open_group(str(tmp_path / name), mode="w")
    cam_times = np.asarray(cam_times, dtype=np.float64)
    root.create_group("cam").create_array("capture_time", data=cam_times)
    seconds = float(cam_times[-1] - cam_times[0]) if tracker_seconds is None and len(cam_times) else 0.0
    seconds = seconds if tracker_seconds is None else tracker_seconds
    rows = max(2, int(seconds * 60) + 1)
    tracker = root.create_group("tracker")
    tracker.create_array("capture_time", data=np.arange(rows) * (seconds / (rows - 1) if seconds else 0.0))
    poses = np.broadcast_to(np.eye(4), (rows, 4, 4)).copy()
    poses[:, 0, 3] = np.arange(rows, dtype=np.float64)
    tracker.create_array("pose", data=poses)
    return tmp_path / name


def _config(**overrides):
    base = dict(
        camera_expected_fps=(("cam", FPS),),
        pose_streams=(("tracker", "pose"),),
        duration_limits_s=(1.0, 600.0),
    )
    return CaptureQcConfig(**{**base, **overrides})


def _by_name(report):
    return {r.name: r for r in report.check_results}


def _frames(due, dropped=()):
    """The capture times of ``due`` frames at the camera's rate, without the ones at the ``dropped`` positions."""
    return [i / FPS for i in range(due) if i not in dropped]


def test_the_threshold_is_ten_frame_intervals_of_the_expected_rate():
    intervals, measurable = capture_qc.MIN_RATE_INTERVALS, capture_measure.rate_measurable
    assert intervals == 10
    assert not measurable(np.asarray(_frames(10)), FPS, intervals)  # nine intervals
    assert measurable(np.asarray(_frames(11)), FPS, intervals)  # ten intervals
    assert not measurable(np.asarray([]), FPS, intervals)
    assert not measurable(np.asarray([5.0]), FPS, intervals)
    # The span is what counts, not the number of frames: two frames far apart are a rate, a low one.
    assert measurable(np.asarray([0.0, 2.0]), FPS, intervals)


def test_the_bare_average_of_fewer_than_two_frames_is_zero_which_is_why_it_is_never_asked_for():
    assert average_fps(np.asarray([5.0])) == 0.0 and average_fps(np.asarray([])) == 0.0
    assert average_fps(np.asarray([1.0, 1.0])) == 0.0  # two frames with one stamp have no duration either


@pytest.mark.parametrize("frames", [0, 1])
def test_a_take_with_no_camera_frame_or_one_is_not_rejected_as_zero_fps(tmp_path, frames):
    report = check_capture_quality(_episode(tmp_path, _frames(frames)), _config())
    results = _by_name(report)
    camera = results["camera_min_fps:cam"]
    assert camera.outcome is Outcome.PASSED and camera.issues == ()
    assert camera.evidence == ("too short to measure a rate",) and "fps" not in camera.measurements
    assert decide(report) is QcDecision.PASSED
    measurable = results["camera_rate_measurable:cam"]
    assert measurable.outcome is Outcome.FAILED
    assert measurable.issues == (
        f"cam: {frames} frame(s) over 0.00s is too short to measure a rate (it takes 10 frame intervals, 0.33s)",
    )
    assert measurable.measurements == {"frames": frames, "span_s": 0.0, "needed_s": pytest.approx(1 / 3)}
    # The warning about the rate is on the take, and the duration check says that the take is too short.
    assert measurable.issues[0] in report.warnings
    assert "the take lasted 0.00s, outside 1.0s to 600.0s" in report.warnings
    assert results["duration_warning"].outcome is Outcome.FAILED
    deviation = results["camera_fps_deviation:cam"]
    assert deviation.outcome is Outcome.PASSED and "fps" not in deviation.measurements


def test_seven_frames_with_one_dropped_are_too_short_to_judge_and_the_take_is_kept(tmp_path):
    """Eight frames were due in 0.23 s and one was dropped: over that span one frame alone would reject."""
    times = _frames(8, dropped=(4,))
    assert (len(times) - 1) / (times[-1] - times[0]) == pytest.approx(25.71, abs=0.01)  # under the 25.8 minimum
    report = check_capture_quality(_episode(tmp_path, times), _config())
    assert _by_name(report)["camera_min_fps:cam"].outcome is Outcome.PASSED
    assert decide(report) is QcDecision.PASSED
    assert any("too short to measure a rate" in warning for warning in report.warnings)


def test_just_under_the_threshold_a_starved_camera_is_not_judged(tmp_path):
    """Nine frame intervals: half the frames are missing, and the rule still says nothing."""
    times = _frames(10, dropped=(1, 3, 5, 7))
    report = check_capture_quality(_episode(tmp_path, times), _config())
    results = _by_name(report)
    assert results["camera_min_fps:cam"].outcome is Outcome.PASSED
    assert results["camera_rate_measurable:cam"].outcome is Outcome.FAILED
    assert decide(report) is QcDecision.PASSED


def test_at_the_threshold_the_same_starved_camera_is_judged_and_rejected(tmp_path):
    """Ten frame intervals: the rate is measured, and five frames missing of eleven are far under the minimum."""
    times = _frames(11, dropped=(1, 3, 5, 7, 9))
    report = check_capture_quality(_episode(tmp_path, times), _config())
    results = _by_name(report)
    camera = results["camera_min_fps:cam"]
    assert camera.outcome is Outcome.FAILED and camera.measurements["fps"] == pytest.approx(15.0)
    assert results["camera_rate_measurable:cam"].outcome is Outcome.PASSED
    assert decide(report) is QcDecision.REJECTED_CAMERA


def test_at_the_threshold_one_dropped_frame_is_within_the_minimum_and_two_are_not(tmp_path):
    one = check_capture_quality(_episode(tmp_path, _frames(11, dropped=(5,)), name="one"), _config())
    assert _by_name(one)["camera_min_fps:cam"].measurements["fps"] == pytest.approx(27.0)
    assert decide(one) is QcDecision.PASSED
    two = check_capture_quality(_episode(tmp_path, _frames(11, dropped=(4, 6)), name="two"), _config())
    assert _by_name(two)["camera_min_fps:cam"].measurements["fps"] == pytest.approx(24.0)
    assert decide(two) is QcDecision.REJECTED_CAMERA


def test_a_camera_that_delivered_two_frames_over_a_long_take_is_still_rejected(tmp_path):
    """Few frames are not a short span: this camera ran for two seconds and delivered next to nothing."""
    report = check_capture_quality(_episode(tmp_path, [0.0, 2.0]), _config())
    camera = _by_name(report)["camera_min_fps:cam"]
    assert camera.outcome is Outcome.FAILED and camera.measurements["fps"] == pytest.approx(0.5)
    assert decide(report) is QcDecision.REJECTED_CAMERA


def test_the_measurability_check_needs_the_cameras_resolved_rate(tmp_path):
    report = check_capture_quality(_episode(tmp_path, _frames(31)), _config(camera_expected_fps=(("cam", None),)))
    measurable = _by_name(report)["camera_rate_measurable:cam"]
    assert measurable.outcome is Outcome.ERROR and "unresolved" in measurable.issues[0]


# --- the take lasted and the camera did not --------------------------------------------------


@pytest.mark.parametrize(
    ("label", "cam_times", "take_seconds", "frames", "span"),
    [
        ("one frame in a 2 s take", [0.0], 2.0, 1, 0.0),
        ("two frames 0.30 s apart in a 2 s take, then nothing", [0.0, 0.30], 2.0, 2, 0.30),
        ("three frames in the first 0.2 s of a 2 s take", [0.0, 0.1, 0.2], 2.0, 3, 0.2),
        ("nine frames at full rate in the first 0.27 s of a 60 s take", _frames(9), 60.0, 9, 8 / FPS),
        ("five frames bunched at the end of a 2 s take", [1.87 + i / FPS for i in range(5)], 2.0, 5, 4 / FPS),
        ("one frame in a 1.5 s take", [0.7], 1.5, 1, 0.0),
    ],
)
def test_a_camera_that_delivered_next_to_nothing_in_a_take_that_lasted_is_rejected(
    tmp_path, label, cam_times, take_seconds, frames, span
):
    report = check_capture_quality(_episode(tmp_path, cam_times, tracker_seconds=take_seconds), _config())
    results = _by_name(report)
    camera = results["camera_min_fps:cam"]
    assert camera.outcome is Outcome.FAILED, label
    full, needed = FPS * take_seconds, 0.86 * (FPS * take_seconds - 3)
    assert camera.issues == (
        f"cam: {frames} frame(s) recorded of the {full:.1f} a {take_seconds:.2f}s take holds at {FPS} fps "
        f"(needs {needed:.1f})",
    )
    assert camera.measurements["frames"] == frames and camera.measurements["span_s"] == pytest.approx(span)
    assert camera.measurements["take_s"] == pytest.approx(take_seconds) and "fps" not in camera.measurements
    assert camera.measurements["take_frames"] == pytest.approx(full)
    assert camera.measurements["needed_frames"] == pytest.approx(needed)
    assert decide(report) is QcDecision.REJECTED_CAMERA
    # The rule judged the take, so nothing says it was too short to measure.
    assert results["camera_rate_measurable:cam"].outcome is Outcome.PASSED
    assert not any("too short to measure" in warning for warning in report.warnings)


def test_a_take_only_a_little_longer_than_the_floor_does_not_fail_a_healthy_camera(tmp_path):
    """A healthy camera's first frame comes up to an interval after the take starts and its last up to one
    before it ends: in a take of twelve intervals its nine intervals of frames are all there could be."""
    cam_times = [1 / FPS + i / FPS for i in range(10)]  # nine intervals, one interval in from each end
    report = check_capture_quality(_episode(tmp_path, cam_times, tracker_seconds=11.5 / FPS), _config())
    results = _by_name(report)
    assert results["camera_min_fps:cam"].outcome is Outcome.PASSED
    assert results["camera_min_fps:cam"].evidence == ("too short to measure a rate",)
    assert results["camera_rate_measurable:cam"].outcome is Outcome.FAILED
    assert decide(report) is QcDecision.PASSED


RATES = (10.0, 15.0, 24.0, 29.97, 30.0, 59.94, 60.0, 120.0)


def _two_frames(tmp_path, fps, camera_intervals, take_intervals, name):
    """A camera with a first and a last frame ``camera_intervals`` apart, in a take of ``take_intervals``."""
    path = _episode(
        tmp_path, [100.0, 100.0 + camera_intervals / fps], tracker_seconds=take_intervals / fps, name=name
    )
    config = _config(camera_expected_fps=(("cam", fps),), duration_limits_s=None)
    report = check_capture_quality(path, config)
    return _by_name(report)["camera_min_fps:cam"], decide(report)


@pytest.mark.parametrize("fps", RATES)
def test_the_cameras_own_edge_is_at_ten_intervals_at_every_rate(tmp_path, fps):
    """In a take as long as the camera's own frames: ten intervals are judged, anything under 9.99 is not."""
    for intervals in (10.0, 9.995, 10.5, 12.0):
        camera, decision = _two_frames(tmp_path, fps, intervals, intervals, f"judged{intervals}")
        # Two frames that far apart are a rate, and a very low one.
        assert camera.outcome is Outcome.FAILED and "fps" in camera.measurements, (fps, intervals)
        assert decision is QcDecision.REJECTED_CAMERA
    for intervals in (9.98, 9.9, 9.5, 9.4, 5.0):
        camera, decision = _two_frames(tmp_path, fps, intervals, intervals, f"short{intervals}")
        assert camera.outcome is Outcome.PASSED and camera.evidence == ("too short to measure a rate",), (
            fps,
            intervals,
        )
        assert decision is QcDecision.PASSED


@pytest.mark.parametrize("fps", RATES)
def test_the_takes_edge_is_at_thirteen_intervals_at_every_rate(tmp_path, fps):
    """A camera whose frames span five intervals: the take must have lasted thirteen for that to be a failure."""
    for take in (13.0, 12.995, 13.5, 40.0):
        camera, decision = _two_frames(tmp_path, fps, 5.0, take, f"lasted{take}")
        assert camera.outcome is Outcome.FAILED and camera.measurements["frames"] == 2, (fps, take)
        assert camera.measurements["take_s"] == pytest.approx(take / fps)
        assert decision is QcDecision.REJECTED_CAMERA
    for take in (12.98, 12.9, 12.0, 10.0, 5.0):
        camera, decision = _two_frames(tmp_path, fps, 5.0, take, f"brief{take}")
        assert camera.outcome is Outcome.PASSED and camera.evidence == ("too short to measure a rate",), (
            fps,
            take,
        )
        assert decision is QcDecision.PASSED


@pytest.mark.parametrize("fps", RATES)
def test_a_full_take_of_exactly_ten_intervals_is_judged_and_kept_at_every_rate(tmp_path, fps):
    times = [100.0 + i / fps for i in range(11)]
    config = _config(camera_expected_fps=(("cam", fps),), duration_limits_s=None)
    report = check_capture_quality(_episode(tmp_path, times), config)
    camera = _by_name(report)["camera_min_fps:cam"]
    assert camera.outcome is Outcome.PASSED and camera.measurements["fps"] == pytest.approx(fps)
    every_other = check_capture_quality(_episode(tmp_path, times[::2], name="half"), config)
    assert decide(every_other) is QcDecision.REJECTED_CAMERA


def test_the_edge_tolerance_is_a_hundredth_of_an_interval():
    covers = capture_measure.covers_intervals
    assert capture_measure.INTERVAL_TOLERANCE == 0.01 and capture_qc.CAMERA_PHASE_INTERVALS == 3
    assert covers(10 / 30.0, 30.0, 10) and covers(9.99 / 30.0, 30.0, 10) and not covers(9.98 / 30.0, 30.0, 10)
    # The products that differ between rates: ten intervals compute a hair under ten at some and over at others.
    assert all(covers(10 * (1 / fps), fps, 10) for fps in RATES)


# --- one question with no cliff: the frames recorded against the frames the take holds --------


def _take(tmp_path, cameras, intervals, fps, name="take"):
    """A take of ``intervals`` frame intervals at ``fps``, by its tracker, with each camera's frames where given.

    ``cameras`` maps a camera name to the positions of its frames, in frame intervals of ``fps`` from the take's
    first sample (a camera of another rate gives fractional positions). The tracker holds a first and a last
    row only: it is what says how long the take lasted.
    """
    root = zarr.open_group(str(tmp_path / name), mode="w")
    root.create_group("tracker").create_array("capture_time", data=np.asarray([0.0, intervals / fps]))
    for camera, positions in cameras.items():
        stamps = np.asarray(list(positions), dtype=np.float64) / fps
        root.create_group(camera).create_array("capture_time", data=stamps)
    return tmp_path / name


def _judged(tmp_path, cameras, intervals, fps, rates=None, name="take"):
    """Every camera's result and the decision for one such take; ``rates`` gives a camera another rate."""
    expected = tuple((camera, (rates or {}).get(camera, fps)) for camera in cameras)
    config = CaptureQcConfig(camera_expected_fps=expected, duration_limits_s=None)
    report = check_capture_quality(_take(tmp_path, cameras, intervals, fps, name), config)
    results = _by_name(report)
    return {camera: results[f"camera_min_fps:{camera}"] for camera in cameras}, decide(report)


@pytest.mark.parametrize("fps", RATES)
def test_a_camera_that_ran_for_ten_intervals_of_a_take_of_ninety_is_rejected_at_either_end(tmp_path, fps):
    """Its rate while it ran is perfect, which is exactly what the rate over its own frames cannot see past."""
    for label, positions in (("first", range(11)), ("last", range(80, 91))):
        cameras, decision = _judged(tmp_path, {"cam": positions}, 90, fps, name=label)
        camera = cameras["cam"]
        assert camera.outcome is Outcome.FAILED and decision is QcDecision.REJECTED_CAMERA, (fps, label)
        assert camera.measurements["fps"] == pytest.approx(fps)  # nothing wrong with the rate
        assert camera.measurements["frames"] == 11
        assert camera.measurements["take_frames"] == pytest.approx(90)
        assert camera.measurements["needed_frames"] == pytest.approx(0.86 * 87)
        assert len(camera.issues) == 1 and "11 frame(s) recorded of the 90.0" in camera.issues[0]


@pytest.mark.parametrize("fps", RATES)
def test_nine_intervals_of_a_take_of_ninety_get_the_same_verdict_as_ten(tmp_path, fps):
    """The camera's own span crossing ten intervals changes which questions are asked, not the answer."""
    cameras, decision = _judged(tmp_path, {"cam": range(10)}, 90, fps)
    assert cameras["cam"].outcome is Outcome.FAILED and decision is QcDecision.REJECTED_CAMERA
    assert "fps" not in cameras["cam"].measurements and cameras["cam"].measurements["frames"] == 10


@pytest.mark.parametrize("fps", RATES)
def test_a_camera_that_lost_nothing_and_started_three_intervals_late_in_a_take_just_over_the_floor_is_kept(
    tmp_path, fps
):
    positions = [3.2 + i for i in range(10)]  # ten frames at full rate, the last at 12.2 of 13.1 intervals
    cameras, decision = _judged(tmp_path, {"cam": positions}, 13.1, fps)
    camera = cameras["cam"]
    assert camera.outcome is Outcome.PASSED and decision is QcDecision.PASSED, fps
    assert camera.measurements["frames"] == 10
    assert camera.measurements["needed_frames"] == pytest.approx(0.86 * 10.1)


def test_tracking_alone_says_how_long_the_take_was_when_every_camera_stopped_early(tmp_path):
    """Three seconds of tracking, and both cameras delivered the first second at full rate, then nothing."""
    cameras, decision = _judged(tmp_path, {"left": range(31), "right": range(31)}, 90, 30.0)
    assert decision is QcDecision.REJECTED_CAMERA
    for camera in cameras.values():
        assert camera.outcome is Outcome.FAILED and camera.measurements["take_s"] == pytest.approx(3.0)
        assert camera.measurements["fps"] == pytest.approx(30.0) and camera.measurements["frames"] == 31


def test_each_camera_is_asked_at_its_own_rate_in_a_take_with_two_rates(tmp_path):
    """A three second take: the 30 fps camera recorded all of it, the 10 fps one its first 1.05 s."""
    slow = [3.0 * i for i in range(11)]  # eleven frames 0.1 s apart, given in intervals of the 30 fps camera
    cameras, decision = _judged(tmp_path, {"fast": range(91), "slow": slow}, 90, 30.0, rates={"slow": 10.0})
    assert decision is QcDecision.REJECTED_CAMERA
    assert cameras["fast"].outcome is Outcome.PASSED
    assert cameras["fast"].measurements["take_frames"] == pytest.approx(90)
    slow_result = cameras["slow"]
    assert slow_result.outcome is Outcome.FAILED and slow_result.measurements["fps"] == pytest.approx(10.0)
    assert slow_result.measurements["frames"] == 11
    assert slow_result.measurements["take_frames"] == pytest.approx(30)  # three seconds at its own 10 fps
    assert slow_result.measurements["needed_frames"] == pytest.approx(0.86 * 27)
    # With both cameras whole the take is kept: 31 frames of the slow one against the 23.2 it needs.
    cameras, decision = _judged(
        tmp_path, {"fast": range(91), "slow": [3.0 * i for i in range(31)]}, 90, 30.0, {"slow": 10.0}, "whole"
    )
    assert decision is QcDecision.PASSED and all(c.outcome is Outcome.PASSED for c in cameras.values())


def test_a_take_long_enough_for_one_cameras_rate_and_too_short_for_the_others_asks_only_the_first(tmp_path):
    """One second: thirty intervals of the 30 fps camera, ten of the 10 fps one, which is under thirteen."""
    cameras, decision = _judged(
        tmp_path, {"fast": range(5), "slow": [0.0]}, 30, 30.0, rates={"slow": 10.0}, name="short for slow"
    )
    assert cameras["fast"].outcome is Outcome.FAILED and decision is QcDecision.REJECTED_CAMERA
    slow = cameras["slow"]
    assert slow.outcome is Outcome.PASSED and slow.evidence == ("too short to measure a rate",)
    assert "frames" not in slow.measurements


#: Takes of this many intervals in which a camera that loses nothing starts late, or stops early, by so many.
#: The ones a full rate does not save: the camera then recorded under 0.86 of the take less three intervals.
REJECTED_WHEN_OFF_BY = {(15, 15), (30, 15)}


@pytest.mark.parametrize("fps", RATES)
@pytest.mark.parametrize("intervals", [15, 30, 300, 3000])
def test_a_late_start_or_an_early_stop_costs_the_frames_it_is_worth_and_no_more(tmp_path, fps, intervals):
    for off in (1, 3, 5, 15):
        late, early = range(off, intervals + 1), range(0, intervals - off + 1)
        for label, positions in (("late", late), ("early", early)):
            cameras, decision = _judged(tmp_path, {"cam": positions}, intervals, fps, name=f"{label}{off}")
            rejected = (intervals, off) in REJECTED_WHEN_OFF_BY
            assert (cameras["cam"].outcome is Outcome.FAILED) == rejected, (fps, intervals, off, label)
            assert (decision is QcDecision.REJECTED_CAMERA) == rejected
            assert cameras["cam"].measurements["frames"] == intervals - off + 1


@pytest.mark.parametrize("fps", RATES)
def test_the_frames_needed_are_exact_on_both_sides_at_every_rate(tmp_path, fps):
    # A take of 53 intervals needs 0.86 x 50 = 43 frames: a whole number, where rounding would show.
    enough, decision = _judged(tmp_path, {"cam": range(43)}, 53, fps, name="43")
    assert enough["cam"].outcome is Outcome.PASSED and decision is QcDecision.PASSED, fps
    assert enough["cam"].measurements["needed_frames"] == pytest.approx(43.0)
    short, decision = _judged(tmp_path, {"cam": range(42)}, 53, fps, name="42")
    assert short["cam"].outcome is Outcome.FAILED and decision is QcDecision.REJECTED_CAMERA, fps
    # A take of 90 intervals needs 74.82: 75 frames are enough and 74 are not.
    assert _judged(tmp_path, {"cam": range(75)}, 90, fps, name="75")[1] is QcDecision.PASSED
    assert _judged(tmp_path, {"cam": range(74)}, 90, fps, name="74")[1] is QcDecision.REJECTED_CAMERA


@pytest.mark.parametrize("fps", RATES)
def test_the_count_is_asked_from_thirteen_intervals_of_take_on_at_every_rate(tmp_path, fps):
    # At thirteen intervals 8.6 frames are needed: nine are enough, eight are not, and neither is a rate.
    for take in (13.0, 12.995):
        assert _judged(tmp_path, {"cam": range(9)}, take, fps, name=f"nine{take}")[1] is QcDecision.PASSED
        cameras, decision = _judged(tmp_path, {"cam": range(8)}, take, fps, name=f"eight{take}")
        assert cameras["cam"].outcome is Outcome.FAILED and decision is QcDecision.REJECTED_CAMERA, (fps, take)
    # Under thirteen the count is not asked, of eight frames or of one.
    for take in (12.98, 12.0):
        for frames in (8, 1):
            cameras, decision = _judged(tmp_path, {"cam": range(frames)}, take, fps, name=f"{frames}in{take}")
            assert cameras["cam"].evidence == ("too short to measure a rate",) and decision is QcDecision.PASSED


def test_the_formula_is_one_function_and_says_nothing_of_a_take_too_short():
    needed = capture_qc.frames_needed
    assert needed(53 / 30.0, 30.0, 0.86) == pytest.approx((53.0, 43.0))
    assert needed(3.0, 10.0, 0.5) == pytest.approx((30.0, 13.5))
    assert needed(12.98 / 30.0, 30.0, 0.86) is None and needed(0.0, 30.0, 0.86) is None
    assert needed(12.995 / 30.0, 30.0, 0.86) == pytest.approx((12.995, 0.86 * 9.995))


def test_a_camera_slow_over_a_whole_take_fails_both_questions_and_says_both(tmp_path):
    # Every other frame of a three second take: 15 fps over its own frames, and 46 frames of the 74.8 needed.
    cameras, decision = _judged(tmp_path, {"cam": range(0, 91, 2)}, 90, 30.0)
    camera = cameras["cam"]
    assert camera.outcome is Outcome.FAILED and decision is QcDecision.REJECTED_CAMERA
    assert camera.issues == (
        "cam: 15.00 fps average is below 0.86 x 30.0 = 25.80",
        "cam: 46 frame(s) recorded of the 90.0 a 3.00s take holds at 30.0 fps (needs 74.8)",
    )
    assert camera.evidence == (
        "15.00 fps average (minimum 25.80); 46 of 90.0 frames in a 3.00s take (needs 74.8)",
    )


def test_a_whole_camera_in_a_long_take_passes_both_questions(tmp_path):
    cameras, decision = _judged(tmp_path, {"cam": range(1, 120)}, 120, 30.0)  # one interval in at each end
    camera = cameras["cam"]
    assert camera.outcome is Outcome.PASSED and camera.issues == () and decision is QcDecision.PASSED
    assert camera.evidence == (
        "30.00 fps average (minimum 25.80); 119 of 120.0 frames in a 4.00s take (needs 100.6)",
    )
