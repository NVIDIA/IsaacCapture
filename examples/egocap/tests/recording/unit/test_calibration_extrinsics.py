# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from calibration_synthetic import (
    FISHEYE_CAMERA,
    IDEAL_CAMERA,
    NO_DISTORTION,
    PINHOLE_CAMERA,
    SPEC,
    T_HEADSET_CAMERA,
    T_OPENXR_FROM_FLU,
    T_WORLD_BOARD,
    board_pose,
    carried_track,
    exact_view,
    fisheye_solver_poses,
    fisheye_sweep_pose,
    fisheye_view,
    head_pose_for,
    rotation_error_deg,
    solver_poses,
    sweep_pose,
    worn_head_track,
)
from scipy.spatial.transform import Rotation

import egocap.calibration.extrinsics as extrinsics_module
from egocap.calibration.board import CalibrationError
from egocap.calibration.extrinsics import (
    HEAD_JUMP_M,
    LATENCY_STEP_S,
    MAX_BOARD_SHIFT_M,
    MAX_BOARD_TURN_DEG,
    MIN_BOARD_SHIFT_M,
    MIN_HEAD_SECOND_TURN_DEG,
    MIN_HEAD_TURN_DEG,
    MIN_VIEWS,
    TRACK_FROZEN_M_PER_DEG,
    TRACK_MIN_TURN_DEG,
    TRACK_WINDOW_S,
    HeadTrackReader,
    ViewsDisagreeError,
    board_poses_in_camera,
    board_position_spread_m,
    head_motion_per_degree,
    head_motion_problem,
    head_track_stretches,
    head_turn_problem,
    head_turn_spread_deg,
    position_uncertainty_m,
    solve_head_camera_extrinsics,
    solve_with_head_direction_check,
    solve_with_latency_search,
)
from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    OPENXR_POSES,
    PINHOLE,
    POSE_SOURCE_KEY,
    Intrinsics,
    load_headset_extrinsics,
    pose_source_problem,
)
from egocap.calibration.frames import homogeneous, invert_pose
from egocap.calibration.grading import EXTRINSICS_SPREAD_M, grade_calibration

POSES = solver_poses()
VIEWS = [exact_view(frame, pose) for frame, pose in enumerate(POSES)]
HEADS = np.stack([head_pose_for(pose) for pose in POSES])
SOLVERS = ["TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"]
_REAL_HAND_EYE = cv2.calibrateHandEye


def _solve(views=VIEWS, heads=HEADS, **options):
    return solve_head_camera_extrinsics(views, heads, PINHOLE_CAMERA, SPEC, **options)


def _check(views=VIEWS, heads=HEADS):
    return solve_with_head_direction_check(views, heads, PINHOLE_CAMERA, SPEC)


def _error_mm_deg(record):
    solved = np.asarray(record["T_headset_camera"])
    millimeters = 1000 * float(np.linalg.norm(solved[:3, 3] - T_HEADSET_CAMERA[:3, 3]))
    return millimeters, rotation_error_deg(solved, T_HEADSET_CAMERA)


def _within(record, millimeters, degrees):
    """Whether the solved pose is within both bounds of the truth: its place and its orientation."""
    off_mm, off_deg = _error_mm_deg(record)
    return off_mm < millimeters and off_deg < degrees


def _gentle_sweep(count=14):
    """A sweep with so little motion that even the wrong head-pose direction keeps the board within reach."""
    poses = []
    for i in range(count):
        a = 2 * np.pi * i / count
        angles = (5 * np.sin(a), 5 * np.sin(2 * a + 0.7), 4 * np.sin(3 * a + 0.3))
        poses.append(
            board_pose(*angles, (0.015 * np.sin(2 * a), 0.01 * np.cos(3 * a), 0.6 + 0.015 * np.sin(a + 1)))
        )
    return [exact_view(i, pose) for i, pose in enumerate(poses)], np.stack([head_pose_for(pose) for pose in poses])


def _failing_solvers(monkeypatch, *, raising=(), not_a_pose=()):
    """Make the named OpenCV hand-eye solvers fail, each in one of the ways they do."""
    flags = {getattr(cv2, f"CALIB_HAND_EYE_{name}"): name for name in SOLVERS}

    def hand_eye(*args, method):
        if flags[method] in raising:
            raise cv2.error("calibration_handeye.cpp: not enough informative motions")
        if flags[method] in not_a_pose:
            return np.full((3, 3), np.nan), np.zeros((3, 1))
        return _REAL_HAND_EYE(*args, method=method)

    monkeypatch.setattr(cv2, "calibrateHandEye", hand_eye)


def test_exact_views_and_head_poses_recover_the_camera_pose_on_the_headset():
    record = _solve()
    millimeters, degrees = _error_mm_deg(record)
    assert millimeters < 0.01 and degrees < 0.001
    assert record["n_views"] == len(VIEWS) and record["used_frames"] == list(range(len(VIEWS)))
    assert record["num_views_outlier_removed"] == 0 and record["invert_head"] is False
    assert record["mean_pnp_reproj_rms_px"] < 1e-3 and record["max_pnp_reproj_rms_px"] < 1e-3
    assert board_position_spread_m(record) < 1e-6


def test_the_record_holds_the_keys_a_calibration_file_stores_and_reads_back_as_extrinsics(tmp_path):
    record = _solve()
    assert list(record) == [
        "frame_convention",
        "pose_source",
        "charuco_squares",
        "square_length_m",
        "marker_length_m",
        "aruco_dict",
        "best_method",
        "T_headset_camera",
        "T_headset_camera_openxr",
        "n_views",
        "num_views_outlier_removed",
        "used_frames",
        "mean_pnp_reproj_rms_px",
        "max_pnp_reproj_rms_px",
        "headset_inter_frame_rotation_deg",
        "rotation_consistency",
        "head_turn_spread_deg",
        "position_uncertainty_m",
        "board_position_spread_all_views_m",
        "methods",
        "invert_head",
    ]
    assert "X forward, Y left and Z up, in meters" in record["frame_convention"]
    # The record says which tracking its head poses came from: the transform is right for those alone.
    assert record[POSE_SOURCE_KEY] == OPENXR_POSES == "openxr" and pose_source_problem(record, "x.json") is None
    assert (
        _check()[POSE_SOURCE_KEY] == "openxr"
        and _search(lambda lag: (HEADS, np.ones(len(VIEWS), dtype=bool)))[POSE_SOURCE_KEY] == "openxr"
    )
    assert {key: record[key] for key in SPEC.to_record()} == SPEC.to_record()
    solved = np.asarray(record["T_headset_camera"])
    # The same pose with the headset in OpenXR axes: the axis change applied on the headset's side.
    assert np.allclose(record["T_headset_camera_openxr"], T_OPENXR_FROM_FLU @ solved)
    assert list(record["methods"]) == SOLVERS and record["best_method"] in SOLVERS
    best = record["methods"][record["best_method"]]
    assert list(best) == [
        "T_headset_camera",
        "translation_m",
        "translation_norm_m",
        "rotation_rpy_deg_xyz",
        "board_position_std_m",
        "board_position_std_norm_m",
        "board_rotation_std_deg",
        "board_rotation_max_deg",
    ]
    assert best["T_headset_camera"] == record["T_headset_camera"]
    assert np.allclose(best["translation_m"], solved[:3, 3]) and len(best["board_position_std_m"]) == 3
    assert best["translation_norm_m"] == pytest.approx(np.linalg.norm(T_HEADSET_CAMERA[:3, 3]), abs=1e-5)
    turned = Rotation.from_euler("xyz", best["rotation_rpy_deg_xyz"], degrees=True).as_matrix()
    assert np.allclose(turned, solved[:3, :3]) and best["board_rotation_max_deg"] < 1e-3
    path = tmp_path / HEAD_EXTRINSICS
    path.write_text(json.dumps(record))
    assert np.array_equal(load_headset_extrinsics(path), solved)


def test_the_diagnostics_describe_the_head_motion_between_the_views_used():
    record = _solve()
    turns = [rotation_error_deg(HEADS[i], HEADS[i - 1]) for i in range(1, len(HEADS))]
    between = record["headset_inter_frame_rotation_deg"]
    assert between["mean"] == pytest.approx(np.mean(turns)) and between["min"] == pytest.approx(min(turns))
    assert between["max"] == pytest.approx(max(turns))
    consistency = record["rotation_consistency"]
    # A rigid mount turns the camera exactly as much as the headset between any two views.
    assert consistency["headset_mean_deg"] == pytest.approx(np.mean(turns))
    assert consistency["camera_mean_deg"] == pytest.approx(np.mean(turns), abs=1e-3)
    assert consistency["max_relative_error"] < 1e-4 and consistency["mean_relative_error"] < 1e-4


def test_head_poses_that_do_not_belong_to_their_frames_show_as_inconsistent_rotation(monkeypatch):
    swapped = HEADS.copy()
    swapped[[4, 5]] = swapped[[5, 4]]
    # With the first fit out of action the mismatched views stay in, and the diagnostic has to show them.
    _failing_solvers(monkeypatch, raising=("HORAUD",))
    consistency = _solve(heads=swapped)["rotation_consistency"]
    assert consistency["max_relative_error"] > 0.3 and consistency["mean_relative_error"] > 0.03


def test_the_direction_check_keeps_head_poses_as_recorded_when_that_is_how_they_were_stored():
    record = _check()
    assert record["invert_head"] is False and _error_mm_deg(record)[0] < 0.01
    spreads = record["invert_head_spread_m"]
    # Read the wrong way round, this sweep throws the board so far about that it cannot be solved at all.
    assert set(spreads) == {"false", "true"} and spreads["false"] < 1e-6 and spreads["true"] is None
    assert json.dumps(record)


def test_the_direction_check_inverts_head_poses_stored_the_other_way_round():
    inverted = np.stack([invert_pose(head) for head in HEADS])
    record = _check(heads=inverted)
    assert record["invert_head"] is True and _within(record, 0.01, 0.001)
    assert record["invert_head_spread_m"]["true"] < 1e-6 and record["invert_head_spread_m"]["false"] is None
    # Solved one way only, the wrong way fails outright.
    with pytest.raises(CalibrationError):
        _solve(heads=inverted)
    assert _error_mm_deg(_solve(heads=inverted, invert_head=True))[0] < 0.01


def test_when_both_directions_solve_the_one_that_leaves_the_board_stiller_is_kept():
    views, heads = _gentle_sweep()
    for stored, expected in ((heads, False), (np.stack([invert_pose(head) for head in heads]), True)):
        record = solve_with_head_direction_check(views, stored, PINHOLE_CAMERA, SPEC)
        spreads = record["invert_head_spread_m"]
        right, wrong = spreads[str(expected).lower()], spreads[str(not expected).lower()]
        assert record["invert_head"] is expected and right < 1e-6 and wrong > 0.005
        assert record["board_position_spread_all_views_m"] == right and _error_mm_deg(record)[0] < 0.01


def test_the_directions_are_compared_over_every_view_and_not_only_the_few_the_wrong_one_keeps():
    # A short take with realistic corner noise: read the wrong way round it keeps three views of five, and
    # on those three alone the board stands stiller than it does the right way round.
    chosen = [0, 1, 2, 4, 10]
    views = [exact_view(frame, POSES[frame], noise_px=0.3) for frame in chosen]
    heads = HEADS[chosen]
    right, wrong = _solve(views, heads), _solve(views, heads, invert_head=True)
    assert wrong["n_views"] == 3 and right["n_views"] == 5
    assert board_position_spread_m(wrong) < board_position_spread_m(right)
    # Over all five views the wrong reading throws the board about; the right one does not.
    assert wrong["board_position_spread_all_views_m"] > 20 * right["board_position_spread_all_views_m"]
    record = _check(views, heads)
    assert record["invert_head"] is False and _within(record, 5.0, 0.5)
    assert record["invert_head_spread_m"] == {
        "false": right["board_position_spread_all_views_m"],
        "true": wrong["board_position_spread_all_views_m"],
    }


def test_with_too_few_views_to_tell_the_directions_apart_the_poses_are_kept_as_recorded():
    # Three views are fitted about equally well either way round; here the wrong way is even a hair better.
    chosen = [0, 1, 2]
    views = [exact_view(frame, POSES[frame], noise_px=0.3) for frame in chosen]
    record = _check(views, HEADS[chosen])
    spreads = record["invert_head_spread_m"]
    assert spreads["true"] < spreads["false"] < 2 * spreads["true"]
    assert record["invert_head"] is False


def test_when_neither_direction_solves_the_failure_as_recorded_is_the_one_raised():
    with pytest.raises(CalibrationError) as refused:
        _check(views=VIEWS[:2], heads=HEADS[:2])
    assert str(refused.value) == (
        "Only 2 views gave a pose of the board and at least 3 are needed. "
        "Record again, keeping the board in view for longer."
    )


def test_views_whose_head_pose_is_wrong_are_dropped_before_the_solvers_run():
    heads = HEADS.copy()
    heads[3, :3, 3] += [0.2, 0.0, 0.0]
    record = _solve(heads=heads)
    assert 3 not in record["used_frames"] and record["num_views_outlier_removed"] >= 1
    assert record["n_views"] == len(record["used_frames"]) == len(VIEWS) - record["num_views_outlier_removed"]
    assert _within(record, 0.01, 0.001)
    # A view turned out of line is dropped just as one moved out of place is.
    heads = HEADS.copy()
    heads[9] = heads[9] @ homogeneous(Rotation.from_euler("x", 30, degrees=True).as_matrix(), np.zeros(3))
    record = _solve(heads=heads)
    assert 9 not in record["used_frames"] and _within(record, 0.01, 0.001)


def test_views_that_give_no_board_pose_are_skipped_without_counting_as_outliers(monkeypatch):
    one_row = exact_view(50, POSES[0], ids=range(7))
    record = _solve(views=[*VIEWS, one_row], heads=np.concatenate([HEADS, HEADS[:1]]))
    assert 50 not in record["used_frames"] and record["n_views"] == len(VIEWS)
    assert record["num_views_outlier_removed"] == 0

    real = cv2.solvePnP
    calls = []

    def fail_first(*args, **kwargs):
        calls.append(kwargs["flags"])
        return (False, None, None) if len(calls) == 1 else real(*args, **kwargs)

    monkeypatch.setattr(cv2, "solvePnP", fail_first)
    record = _solve()
    assert record["used_frames"] == list(range(1, len(VIEWS))) and record["num_views_outlier_removed"] == 0
    assert set(calls) == {cv2.SOLVEPNP_ITERATIVE}


def test_fewer_than_three_posed_views_is_an_error_the_operator_can_act_on():
    assert MIN_VIEWS == 3
    with pytest.raises(CalibrationError, match="Only 2 views gave a pose of the board"):
        _solve(views=VIEWS[:2], heads=HEADS[:2])
    with pytest.raises(ValueError, match="zip"):
        _solve(views=VIEWS[:5], heads=HEADS[:4])


def test_views_that_disagree_on_where_the_board_stands_mean_the_board_moved():
    rng = np.random.default_rng(0)
    scrambled = np.stack(
        [homogeneous(Rotation.random(random_state=i).as_matrix(), rng.normal(0, 1, 3)) for i in range(5)]
    )
    # An error of its own kind, so that a caller that knows the head tracking failed can say so instead.
    with pytest.raises(ViewsDisagreeError) as refused:
        _solve(views=VIEWS[:5], heads=scrambled)
    assert isinstance(refused.value, CalibrationError)
    assert str(refused.value) == (
        "The board seemed to move: only 0 of 5 views agree on where it stands. Fix the board to something rigid "
        "and record again."
    )


def _board_moved(offsets_m):
    """Head poses for a take in which the board was carried along world X to a new place before each view."""
    heads = HEADS.copy()
    heads[:, 0, 3] -= np.asarray(offsets_m)
    return heads


def test_a_solve_needs_most_views_to_agree_on_where_the_board_stands(monkeypatch):
    # The first fit is given the true pose, so which views agree is decided by where the board was put.
    monkeypatch.setattr(
        cv2, "calibrateHandEye", lambda *args, method: (T_HEADSET_CAMERA[:3, :3], T_HEADSET_CAMERA[:3, 3:4])
    )
    # Moved once, after a third of the take: the larger part still agrees, and is solved from.
    record = _solve(heads=_board_moved([0.0] * 5 + [0.4] * 9))
    assert record["used_frames"] == list(range(5, 14)) and record["num_views_outlier_removed"] == 5
    # Moved twice: no place holds half the views, though the middle one holds more than three.
    with pytest.raises(CalibrationError) as refused:
        _solve(heads=_board_moved([0.0] * 4 + [0.4] * 5 + [0.8] * 5))
    assert str(refused.value).startswith("The board seemed to move: only 5 of 14 views agree on where it stands.")


@pytest.mark.parametrize(
    "scatter_m, off_m, kept",
    [
        # Views that agree to the millimeter: one that is 4 mm off is one of them, one 6 mm off is not.
        (0.0, 0.004, True),
        (0.0, 0.006, False),
        # Views that scatter by a centimeter: three times that is where another view stops agreeing.
        (0.01, 0.025, True),
        (0.01, 0.035, False),
        # However the views scatter, one 5 cm from the rest is not among them.
        (0.03, 0.045, True),
        (0.03, 0.06, False),
    ],
)
def test_how_far_a_view_may_put_the_board_from_the_rest_follows_how_well_the_rest_agree(
    monkeypatch, scatter_m, off_m, kept
):
    assert (MIN_BOARD_SHIFT_M, MAX_BOARD_SHIFT_M) == (0.005, 0.05)
    # Views that agree as well as the grade calls excellent are never told apart.
    assert MIN_BOARD_SHIFT_M == EXTRINSICS_SPREAD_M[0]
    # The first fit is given the true pose, so each view puts the board where its head pose was moved to.
    monkeypatch.setattr(
        cv2, "calibrateHandEye", lambda *args, method: (T_HEADSET_CAMERA[:3, :3], T_HEADSET_CAMERA[:3, 3:4])
    )
    heads = HEADS[:13].copy()
    heads[:, 0, 3] -= np.array([0.0, off_m] + [scatter_m, -scatter_m] * 5 + [-scatter_m])
    record = _solve(views=VIEWS[:13], heads=heads)
    assert (1 in record["used_frames"]) is kept
    assert record["num_views_outlier_removed"] == (0 if kept else 1)


def test_a_view_whose_head_position_leapt_by_centimeters_is_dropped_and_the_solve_is_right_without_it():
    for leap_m in (0.02, 0.04):
        heads = HEADS.copy()
        heads[3, :3, 3] += [leap_m, 0.0, 0.0]
        record = _solve(heads=heads)
        assert record["used_frames"] == [frame for frame in range(len(VIEWS)) if frame != 3]
        assert _within(record, 0.01, 0.001)


def test_a_solver_that_fails_or_returns_no_pose_is_left_out_and_the_rest_decide(monkeypatch):
    _failing_solvers(monkeypatch, raising=("TSAI",), not_a_pose=("PARK",))
    record = _solve()
    assert list(record["methods"]) == ["HORAUD", "ANDREFF", "DANIILIDIS"]
    assert record["best_method"] in record["methods"] and _within(record, 0.01, 0.001)


def test_a_solver_returning_a_reflection_is_treated_as_having_failed(monkeypatch):
    mirror = np.diag([1.0, 1.0, -1.0])
    monkeypatch.setattr(cv2, "calibrateHandEye", lambda *args, method: (mirror, np.zeros((3, 1))))
    with pytest.raises(CalibrationError):
        _solve()
    skewed = np.eye(3) + 0.01
    monkeypatch.setattr(cv2, "calibrateHandEye", lambda *args, method: (skewed, np.zeros((3, 1))))
    # Refused as no solver's answer, which is what it is, and not kept and then blamed on the board.
    with pytest.raises(CalibrationError, match="could not be solved from this take"):
        _solve()


def test_without_a_first_fit_no_view_is_dropped_and_the_other_solvers_still_run(monkeypatch):
    heads = HEADS.copy()
    heads[3, :3, 3] += [0.2, 0.0, 0.0]
    _failing_solvers(monkeypatch, raising=("HORAUD",))
    record = _solve(heads=heads)
    # The first fit is what finds the bad view; without it every view goes to the solvers.
    assert record["num_views_outlier_removed"] == 0 and 3 in record["used_frames"]
    assert "HORAUD" not in record["methods"] and len(record["methods"]) == 4


def test_no_solver_succeeding_is_an_error_the_operator_can_act_on(monkeypatch):
    _failing_solvers(monkeypatch, raising=SOLVERS)
    with pytest.raises(CalibrationError) as refused:
        _solve()
    assert str(refused.value) == (
        "The camera's place on the headset could not be solved from this take. Record again, turning your "
        "head about more than one axis while looking at the board."
    )


def _head_poses(positions, turns_deg):
    return np.stack(
        [
            homogeneous(Rotation.from_euler("y", turn, degrees=True).as_matrix(), position)
            for position, turn in zip(positions, turns_deg)
        ]
    )


@pytest.mark.parametrize(
    "half_span_m, turn_deg, moved",
    [
        # The standard deviation of positions at -d and +d is d; the limit is 0.03 m.
        (0.029, 0.0, False),
        (0.031, 0.0, True),
        # A turn of about 20.4 degrees is a Frobenius distance of 0.5.
        (0.0, 20.0, False),
        (0.0, 21.0, True),
        (0.029, 20.0, False),
        (0.2, 60.0, True),
    ],
)
def test_the_head_counts_as_moved_when_either_its_position_or_its_rotation_changed_enough(
    half_span_m, turn_deg, moved
):
    poses = _head_poses([[-half_span_m, 1.0, 2.0], [half_span_m, 1.0, 2.0]], [0.0, turn_deg])
    problem = head_motion_problem(poses)
    assert (problem is None) is moved
    if not moved:
        assert problem.startswith("The headset hardly moved during the take")


def test_fewer_than_two_head_poses_show_no_motion():
    assert head_motion_problem(np.zeros((0, 4, 4))) is not None
    assert head_motion_problem(_head_poses([[5.0, 5.0, 5.0]], [170.0])) is not None
    assert head_motion_problem(HEADS) is None


def test_board_poses_are_found_once_and_reused_by_every_solve_they_are_passed_to(monkeypatch):
    one_row = exact_view(50, POSES[0], ids=range(7))
    views, heads = [*VIEWS, one_row], np.concatenate([HEADS, HEADS[:1]])
    poses = board_poses_in_camera(views, PINHOLE_CAMERA)
    assert len(poses) == len(views) and poses[-1] is None
    for (pose, rms), truth in zip(poses[:-1], POSES):
        assert np.allclose(pose, truth, atol=1e-6) and rms < 1e-3
    fresh = _solve(views, heads)

    def no_more_pnp(*args, **kwargs):
        raise AssertionError("the board was already posed in these views")

    monkeypatch.setattr(cv2, "solvePnP", no_more_pnp)
    reused = _solve(views, heads, board_poses=poses)
    assert (
        reused["T_headset_camera"] == fresh["T_headset_camera"] and reused["used_frames"] == fresh["used_frames"]
    )
    checked = solve_with_head_direction_check(views, heads, PINHOLE_CAMERA, SPEC, board_poses=poses)
    assert checked["T_headset_camera"] == fresh["T_headset_camera"] and checked["invert_head"] is False


#: How long the sweep takes in the lag tests, and when each view of it was taken.
SWEEP_S = 2.8
VIEW_TIMES = SWEEP_S * np.arange(len(VIEWS)) / len(VIEWS)


def _head_poses_with_camera_lag(true_lag_s, valid=None):
    """Head poses for a camera whose frames are stamped ``true_lag_s`` after they were taken.

    The view of frame ``i`` was taken at ``VIEW_TIMES[i]`` and recorded as that plus the lag, so reading its
    head pose ``lag_s`` before the recorded time finds the head as it was ``true_lag_s - lag_s`` later.
    """

    def at_lag(lag_s):
        times = VIEW_TIMES + true_lag_s - lag_s
        poses = np.stack([head_pose_for(sweep_pose(time / SWEEP_S)) for time in times])
        return poses, np.ones(len(times), dtype=bool) if valid is None else valid(lag_s)

    return at_lag


def _search(at_lag, **options):
    options.setdefault("given_s", 0.0)
    options.setdefault("half_range_s", 0.05)
    return solve_with_latency_search(VIEWS, at_lag, PINHOLE_CAMERA, SPEC, **options)


@pytest.mark.parametrize("true_lag_s", [0.03, -0.02])
def test_the_lag_search_finds_the_lag_under_which_the_board_stands_still(true_lag_s):
    progress = []
    record = _search(
        _head_poses_with_camera_lag(true_lag_s),
        progress=lambda fraction, message: progress.append((fraction, message)),
    )
    assert record["camera_latency_s"] == true_lag_s and _within(record, 0.01, 0.001)
    search = record["camera_latency_search"]
    assert list(search) == [
        "half_range_s",
        "step_s",
        "given_s",
        "best_s",
        "spread_at_given_m",
        "spread_at_best_m",
        "adopted",
        "at_range_end",
    ]
    assert (
        search["half_range_s"] == 0.05 and search["step_s"] == LATENCY_STEP_S == 0.01 and search["given_s"] == 0.0
    )
    assert search["best_s"] == true_lag_s and search["adopted"] is True
    # As recorded the board wanders by millimeters; at the right lag it does not wander at all.
    assert search["spread_at_given_m"] > 0.002 and search["spread_at_best_m"] < 1e-6
    assert search["spread_at_best_m"] == record["board_position_spread_all_views_m"]
    assert json.loads(json.dumps(record)) == record
    assert [fraction for fraction, _ in progress] == pytest.approx([(i + 1) / 11 for i in range(11)])
    assert progress[0][1] == "Trying camera lags: 1 of 11" and progress[-1][1] == "Trying camera lags: 11 of 11"


def test_the_lag_search_keeps_a_given_lag_that_is_already_right():
    record = _search(_head_poses_with_camera_lag(0.04), given_s=0.04)
    search = record["camera_latency_search"]
    assert record["camera_latency_s"] == 0.04 and search["adopted"] is False
    assert search["given_s"] == search["best_s"] == 0.04
    assert search["spread_at_given_m"] == search["spread_at_best_m"] < 1e-6
    assert _within(record, 0.01, 0.001)


def test_the_lag_search_looks_either_side_of_the_given_lag_and_no_further():
    found = _search(_head_poses_with_camera_lag(0.04), given_s=0.02, half_range_s=0.03)
    assert found["camera_latency_s"] == 0.04 and found["camera_latency_search"]["adopted"] is True
    # The right lag lies outside the range: the nearest end of it is better than the given lag, not right.
    short = _search(_head_poses_with_camera_lag(0.04), given_s=0.0, half_range_s=0.02)
    assert short["camera_latency_s"] == 0.02 and short["camera_latency_search"]["spread_at_best_m"] > 0.001


def _scripted_lags(monkeypatch, spreads_mm, views_seen=None):
    """Replace the solve behind the lag search by a script: the board spread at each lag in milliseconds, in
    millimeters, or None for a lag that cannot be solved. Returns the head-pose source to search with."""

    def solve(views, head_poses, intrinsics, spec, *, board_poses):
        lag_ms = round(1000 * float(head_poses[0, 0, 0]))
        if views_seen is not None:
            views_seen[lag_ms] = (len(views), len(board_poses))
        if spreads_mm.get(lag_ms) is None:
            raise CalibrationError(f"no solve at {lag_ms} ms")
        return {"board_position_spread_all_views_m": spreads_mm[lag_ms] / 1000, "lag_ms": lag_ms}

    monkeypatch.setattr(extrinsics_module, "solve_with_head_direction_check", solve)
    # The lag is written into the poses, so the scripted solve can tell which lag it was asked about.
    return lambda lag_s: (np.full((len(VIEWS), 4, 4), lag_s), np.ones(len(VIEWS), dtype=bool))


@pytest.mark.parametrize(
    "spreads_mm, best_ms, adopted",
    [
        # A fifth less and a millimeter less are both needed to leave the given lag.
        ({0: 10.0, 10: 7.9}, 10, True),
        ({0: 10.0, 10: 8.1}, 10, False),
        ({0: 1.2, 20: 0.4}, 20, False),
        ({0: 1.5, 20: 0.4}, 20, True),
        # Lags within a tenth of the smallest spread are one to the data: the nearest to the given lag wins.
        ({0: 9.0, 10: 1.2, 20: 1.05, 30: 1.0}, 20, True),
        ({0: 9.0, -30: 1.0, 20: 1.09, 30: 1.05}, 20, True),
        # Equally near, the stiller of the two.
        ({0: 5.0, -20: 1.0, 20: 1.02}, -20, True),
        ({0: 5.0, -20: 1.02, 20: 1.0}, 20, True),
        # The given lag itself within a tenth of the smallest is the best there is.
        ({0: 1.05, 30: 1.0}, 0, False),
        ({0: 1.0, 30: 5.0, -10: 2.0}, 0, False),
    ],
)
def test_a_lag_is_adopted_only_when_clearly_better_and_near_ties_go_to_the_nearest(
    monkeypatch, spreads_mm, best_ms, adopted
):
    record = _search(_scripted_lags(monkeypatch, spreads_mm))
    search = record["camera_latency_search"]
    assert search["best_s"] == best_ms / 1000 and search["adopted"] is adopted
    assert search["spread_at_given_m"] == spreads_mm[0] / 1000
    assert search["spread_at_best_m"] == spreads_mm[best_ms] / 1000
    # The record returned is the adopted lag's own, and says which lag that is.
    used_ms = best_ms if adopted else 0
    assert record["lag_ms"] == used_ms and record["camera_latency_s"] == used_ms / 1000


def test_a_given_lag_that_cannot_be_solved_gives_way_to_the_best_lag_that_can(monkeypatch):
    record = _search(_scripted_lags(monkeypatch, {0: None, -40: 6.0, 30: 5.0, 50: 5.2}))
    search = record["camera_latency_search"]
    assert search["spread_at_given_m"] is None and search["adopted"] is True
    # Not clearly better than anything, since there is nothing to be better than: simply the best there is.
    assert search["best_s"] == 0.03 and record["camera_latency_s"] == 0.03 and search["spread_at_best_m"] == 0.005


def test_when_no_lag_can_be_solved_the_failure_at_the_given_lag_is_the_one_raised(monkeypatch):
    with pytest.raises(CalibrationError) as refused:
        _search(_scripted_lags(monkeypatch, {}))
    assert str(refused.value) == "no solve at 0 ms"
    monkeypatch.undo()
    # The real solve, with too few views at every lag.
    with pytest.raises(CalibrationError, match="Only 2 views gave a pose of the board"):
        solve_with_latency_search(
            VIEWS[:2],
            lambda lag_s: (HEADS[:2], np.ones(2, dtype=bool)),
            PINHOLE_CAMERA,
            SPEC,
            given_s=0.0,
            half_range_s=0.02,
        )


def test_views_without_a_head_pose_under_a_lag_sit_that_lag_out(monkeypatch):
    seen = {}
    at_lag = _scripted_lags(monkeypatch, {0: 3.0, 10: 2.9, -10: 3.1}, views_seen=seen)

    def with_gaps(lag_s):
        poses, valid = at_lag(lag_s)
        # Under a later lag the last frames run off the end of the tracking.
        valid[len(VIEWS) - round(lag_s / LATENCY_STEP_S) * 2 :] = lag_s <= 0
        return poses, valid

    _search(with_gaps, half_range_s=0.01)
    assert seen == {-10: (14, 14), 0: (14, 14), 10: (12, 12)}


def test_a_lag_under_which_most_views_have_no_head_pose_is_passed_over_however_still_its_board(monkeypatch):
    seen = {}
    at_lag = _scripted_lags(monkeypatch, {0: 3.0, 10: 0.1}, views_seen=seen)

    def mostly_untracked_when_later(lag_s):
        poses, valid = at_lag(lag_s)
        valid[6:] = lag_s <= 0
        return poses, valid

    record = _search(mostly_untracked_when_later, half_range_s=0.01)
    # Six views of fourteen are left at the later lag: it is never solved, so it cannot win.
    assert 10 not in seen and record["camera_latency_s"] == 0.0
    assert record["camera_latency_search"]["adopted"] is False and record["camera_latency_search"]["best_s"] == 0.0

    def mostly_untracked_always(lag_s):
        poses, valid = at_lag(lag_s)
        valid[6:] = False
        return poses, valid

    with pytest.raises(CalibrationError) as refused:
        _search(mostly_untracked_always, half_range_s=0.01)
    assert str(refused.value) == (
        "Only 6 of 14 views of the board have a head pose. Check the headset was tracked throughout the take, "
        "and record again."
    )


def test_a_search_range_shorter_than_a_step_tries_the_given_lag_alone(monkeypatch):
    seen = {}
    record = _search(_scripted_lags(monkeypatch, {0: 3.0, 10: 0.1}, views_seen=seen), half_range_s=0.004)
    assert list(seen) == [0] and record["camera_latency_s"] == 0.0
    assert record["camera_latency_search"]["adopted"] is False and record["camera_latency_search"]["best_s"] == 0.0


HARDLY_TURNED = (
    "The headset hardly turned while the board was in view, so the camera's place on it cannot be solved. "
    "Record again, turning your head in every direction while you look at the board."
)
ONE_AXIS_ONLY = (
    "The headset turned about one axis only while the board was in view, which leaves the camera's place along "
    "that axis unsolved. Record again, nodding and tilting your head as well as turning it."
)
#: The head, forward-left-up in the world, when the camera faces the board squarely from 0.6 m.
_FACING = T_WORLD_BOARD @ invert_pose(board_pose(0, 0, 0, (0.0, 0.0, 0.6))) @ invert_pose(T_HEADSET_CAMERA)


def _looking(turns_deg, moves_m=None, noise_px=0.0):
    """Exact views and recorded head poses for a head turned (about up, left, forward, in degrees) and moved
    (meters, along its own axes) away from facing the board."""
    views, heads = [], []
    for i, turn in enumerate(turns_deg):
        move = np.zeros(3) if moves_m is None else moves_m[i]
        head = _FACING @ homogeneous(Rotation.from_euler("ZYX", turn, degrees=True).as_matrix(), move)
        views.append(exact_view(i, invert_pose(head @ T_HEADSET_CAMERA) @ T_WORLD_BOARD, noise_px=noise_px))
        heads.append(head @ invert_pose(T_OPENXR_FROM_FLU))
    return views, np.stack(heads)


def _turned(about_up_deg, about_left_deg):
    return np.stack(
        [
            homogeneous(Rotation.from_euler("ZY", [up, left], degrees=True).as_matrix(), [0.1 * i, 0.0, 0.0])
            for i, (up, left) in enumerate(zip(about_up_deg, about_left_deg))
        ]
    )


def test_the_turn_spread_is_the_rms_angle_about_the_axis_turned_most_about_the_next_and_the_last():
    # About one axis only, by -10 to 10 degrees: the root mean square of those angles, and nothing else.
    spread = head_turn_spread_deg(_turned([-10, -5, 0, 5, 10], [0, 0, 0, 0, 0]))
    assert spread == pytest.approx([np.sqrt(50.0), 0.0, 0.0], abs=1e-9)
    # About two axes, 8 degrees one way and 3 the other, independently of each other.
    poses = _turned([-8, 8, -8, 8], [-3, -3, 3, 3])
    most, second, last = head_turn_spread_deg(poses)
    # Turns about two axes do not quite add up as vectors, which leaves a little about the third.
    assert (most, second) == pytest.approx((8.0, 3.0), abs=0.05) and last < 0.3
    # Where the poses are, which way the world or the headset's own axes point, and which way round the pose
    # is stored make no difference to how far the head turned.
    spun = homogeneous(Rotation.from_euler("xyz", [40, -70, 15], degrees=True).as_matrix(), [1.0, 2.0, 3.0])
    for same in (spun @ poses, poses @ spun, np.stack([invert_pose(pose) for pose in poses])):
        assert head_turn_spread_deg(same) == pytest.approx(head_turn_spread_deg(poses), abs=1e-6)
    assert head_turn_spread_deg(HEADS)[1] > 10


@pytest.mark.parametrize(
    "most_deg, second_deg, problem",
    [
        (1.9, 1.9, HARDLY_TURNED),
        (2.1, 0.9, ONE_AXIS_ONLY),
        (25.0, 0.0, ONE_AXIS_ONLY),
        (2.1, 1.1, None),
        (25.0, 12.0, None),
    ],
)
def test_the_head_must_have_turned_two_degrees_about_one_axis_and_one_about_another(most_deg, second_deg, problem):
    assert (MIN_HEAD_TURN_DEG, MIN_HEAD_SECOND_TURN_DEG) == (2.0, 1.0)
    poses = _turned([-most_deg, most_deg, -most_deg, most_deg], [-second_deg, -second_deg, second_deg, second_deg])
    assert head_turn_problem(poses) == problem


def test_moving_the_head_without_turning_it_does_not_count_as_turning():
    # The whole-take check passes on a walk of this length; the views of the board need turns.
    walked = np.stack([homogeneous(np.eye(3), [0.2 * i, 0.1 * (i % 3), 0.0]) for i in range(10)])
    assert head_motion_problem(walked) is None and head_turn_problem(walked) == HARDLY_TURNED


def test_the_position_uncertainty_is_the_wander_over_the_root_of_the_turning_off_the_main_axis():
    # Twelve views: 12 degrees either way about the main axis, 0.1 radian either way about another.
    off_axis = np.degrees(0.1)
    main, other = [-12, 12] * 6, [-off_axis, -off_axis, off_axis, off_axis] * 3
    poses = _turned(main, other)
    # A tenth of the views, rounded up to two here, is left out: ten views of 0.1 radian each are counted.
    assert position_uncertainty_m(0.003, poses) == pytest.approx(0.003 / np.sqrt(10 * 0.1**2), rel=0.02)
    assert position_uncertainty_m(0.006, poses) == pytest.approx(2 * position_uncertainty_m(0.003, poses))
    # Twice the turning off the main axis halves it; more turning about the main axis changes nothing.
    wider = _turned(main, [2 * angle for angle in other])
    assert position_uncertainty_m(0.003, wider) == pytest.approx(
        position_uncertainty_m(0.003, poses) / 2, rel=0.03
    )
    further = _turned([2 * angle for angle in main], other)
    assert position_uncertainty_m(0.003, further) == pytest.approx(position_uncertainty_m(0.003, poses), rel=0.03)
    assert position_uncertainty_m(0.0, poses) == 0.0


def test_turns_about_one_axis_only_leave_the_position_unpinned_and_a_stray_view_does_not_pin_it():
    one_way = _turned(np.linspace(-20, 20, 10), np.zeros(10))
    assert position_uncertainty_m(0.002, one_way) is None
    # One view of ten caught 20 degrees off the axis. Counted, it would stand for a head that nodded and pin
    # the position to three times the wander; left out, what remains pins it to nine times the wander.
    stray = _turned(np.linspace(-20, 20, 10), [0, 0, 0, 0, 20, 0, 0, 0, 0, 0])
    assert head_turn_spread_deg(stray)[1] > 5 and position_uncertainty_m(0.002, stray) > 0.015
    # Two such views of ten are more than the tenth left out: one of them still counts.
    pair = _turned(np.linspace(-20, 20, 10), [0, 0, 0, 0, 20, -20, 0, 0, 0, 0])
    assert position_uncertainty_m(0.002, pair) == pytest.approx(0.002 / np.radians(20), rel=0.05)


def test_a_head_that_held_still_while_the_board_was_in_view_is_refused_whichever_way_it_is_solved():
    # A sway of a third of a degree: the board stands still under any camera pose at all.
    sway = [(0.3 * np.sin(i), 0.3 * np.cos(2 * i), 0.2 * np.sin(3 * i)) for i in range(20)]
    views, heads = _looking(sway, [[0.003 * np.sin(i), 0.002 * np.cos(i), 0.0] for i in range(20)])
    assert head_turn_spread_deg(heads)[0] < 0.5
    for solve in (
        lambda: solve_head_camera_extrinsics(views, heads, PINHOLE_CAMERA, SPEC),
        lambda: solve_head_camera_extrinsics(views, heads, PINHOLE_CAMERA, SPEC, invert_head=True),
        lambda: solve_with_head_direction_check(views, heads, PINHOLE_CAMERA, SPEC),
        # Under every lag of a search the head is as still, so no lag is solved and this is what is reported.
        lambda: solve_with_latency_search(
            views,
            lambda lag_s: (heads, np.ones(len(views), dtype=bool)),
            PINHOLE_CAMERA,
            SPEC,
            given_s=0.0,
            half_range_s=0.03,
        ),
    ):
        with pytest.raises(CalibrationError) as refused:
            solve()
        assert str(refused.value) == HARDLY_TURNED


def test_views_of_a_still_head_are_refused_when_the_only_views_of_a_moving_one_are_dropped(monkeypatch):
    # Four views caught while the head was still turning towards the board, then twelve of a head held still.
    turning = [(-20.0, 8.0, 5.0), (-10.0, -6.0, -4.0), (8.0, 7.0, -6.0), (18.0, -8.0, 6.0)]
    still = [(0.3 * np.sin(i), 0.3 * np.cos(2 * i), 0.2 * np.sin(3 * i)) for i in range(12)]
    views, heads = _looking([*turning, *still])
    # Over all sixteen the head turned about two axes, enough to pass for a take that can be solved.
    assert head_turn_problem(heads) is None
    # The board was put down a little later: the four early views place it elsewhere and are dropped. The
    # first fit is given the true pose, so which views agree is decided by where the board was.
    heads[:4, 0, 3] -= 0.4
    monkeypatch.setattr(
        cv2, "calibrateHandEye", lambda *args, method: (T_HEADSET_CAMERA[:3, :3], T_HEADSET_CAMERA[:3, 3:4])
    )
    with pytest.raises(CalibrationError) as refused:
        _solve(views=views, heads=heads)
    # What is left to solve from is the still head, and that is what the operator is told.
    assert str(refused.value) == HARDLY_TURNED


def test_a_head_turned_about_one_axis_is_refused_for_that_and_not_for_a_board_that_moved():
    # Walking from side to side while turning to keep the board in view: a turn about the up axis alone.
    turns = [(angle, 0.0, 0.0) for angle in np.linspace(-20, 20, 15)]
    moves = [[0.05 * np.cos(i), 0.01 * angle, 0.0] for i, (angle, _, _) in enumerate(turns)]
    views, heads = _looking(turns, moves)
    assert head_turn_spread_deg(heads) == pytest.approx([12.34, 0.0, 0.0], abs=0.01)
    with pytest.raises(CalibrationError) as refused:
        solve_with_head_direction_check(views, heads, PINHOLE_CAMERA, SPEC)
    assert str(refused.value) == ONE_AXIS_ONLY
    # With a nod and a tilt added the same walk solves.
    turns = [(angle, 8 * np.sin(i), 6 * np.cos(2 * i)) for i, (angle, _, _) in enumerate(turns)]
    views, heads = _looking(turns, moves)
    record = solve_with_head_direction_check(views, heads, PINHOLE_CAMERA, SPEC)
    assert _within(record, 0.01, 0.001) and record["head_turn_spread_deg"][1] > 4


def test_the_record_carries_the_turning_of_the_views_it_used_and_the_uncertainty_that_follows():
    record = _solve()
    assert record["head_turn_spread_deg"] == pytest.approx(head_turn_spread_deg(HEADS).tolist(), abs=1e-6)
    assert record["head_turn_spread_deg"] == sorted(record["head_turn_spread_deg"], reverse=True)
    # Exact views leave the board perfectly still, and so nothing to be uncertain about.
    assert record["position_uncertainty_m"] < 1e-6 and json.dumps(record)
    noisy = [exact_view(frame, pose, noise_px=0.3) for frame, pose in enumerate(POSES)]
    record = _solve(views=noisy)
    expected = position_uncertainty_m(board_position_spread_m(record), HEADS)
    assert record["position_uncertainty_m"] == pytest.approx(expected) and 0.0002 < expected < 0.003
    # Both are of the views the solve kept: a view dropped for disagreeing is not counted.
    heads = HEADS.copy()
    heads[3, :3, 3] += [0.2, 0.0, 0.0]
    record = _solve(views=noisy, heads=heads)
    kept = np.delete(HEADS, 3, axis=0)
    assert 3 not in record["used_frames"] and record["num_views_outlier_removed"] == 1
    assert record["head_turn_spread_deg"] == pytest.approx(head_turn_spread_deg(kept).tolist(), abs=1e-6)
    assert record["position_uncertainty_m"] == pytest.approx(
        position_uncertainty_m(board_position_spread_m(record), kept)
    )
    # Read the other way round the head turned exactly as far.
    inverted = _solve(heads=np.stack([invert_pose(head) for head in HEADS]), invert_head=True)
    assert inverted["head_turn_spread_deg"] == pytest.approx(head_turn_spread_deg(HEADS).tolist(), abs=1e-6)


def _one_solver(monkeypatch, name, answer):
    """Make one named OpenCV hand-eye solver return ``answer``; the others solve as they do."""
    flag = getattr(cv2, f"CALIB_HAND_EYE_{name}")
    monkeypatch.setattr(
        cv2,
        "calibrateHandEye",
        lambda *args, method: answer if method == flag else _REAL_HAND_EYE(*args, method=method),
    )


def test_a_solver_whose_answer_is_not_finite_or_not_a_rotation_is_left_out_and_never_wins(monkeypatch):
    truth = T_HEADSET_CAMERA[:3, :3]
    # A rotation with a translation that is not a number.
    _one_solver(monkeypatch, "PARK", (truth, np.full((3, 1), np.nan)))
    record = _solve()
    assert "PARK" not in record["methods"] and len(record["methods"]) == 4 and _within(record, 0.01, 0.001)
    # A matrix a thousandth too large in every entry: a proper determinant, and still no rotation.
    _one_solver(monkeypatch, "PARK", (1.001 * truth, T_HEADSET_CAMERA[:3, 3:4]))
    record = _solve()
    assert "PARK" not in record["methods"] and len(record["methods"]) == 4 and _within(record, 0.01, 0.001)
    # The same rotation left as it is, is kept.
    _one_solver(monkeypatch, "PARK", (truth, T_HEADSET_CAMERA[:3, 3:4]))
    assert "PARK" in _solve()["methods"]


def _board_turned(view, degrees):
    """Head poses under which one view puts the board where the others do, turned about its own place."""
    place = T_WORLD_BOARD[:3, 3]
    turn = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
    heads = HEADS.copy()
    # A turn of the whole world about the board's own place, applied to that view's head pose alone.
    heads[view] = homogeneous(turn, place - turn @ place) @ heads[view]
    return heads


def test_a_view_that_turns_the_board_more_than_ten_degrees_from_the_rest_is_dropped(monkeypatch):
    assert MAX_BOARD_TURN_DEG == 10.0
    # The first fit is given the true pose, so which views agree is decided by how far the board was turned.
    monkeypatch.setattr(
        cv2, "calibrateHandEye", lambda *args, method: (T_HEADSET_CAMERA[:3, :3], T_HEADSET_CAMERA[:3, 3:4])
    )
    # One view of fourteen turned by an angle moves the mean a fourteenth of it: 10.2 degrees is 9.5 from the
    # mean, 11.4 is 10.6. The board's place is the same in both, so only the turn can drop the view.
    kept = _solve(heads=_board_turned(9, 10.2))
    assert kept["used_frames"] == list(range(14)) and kept["num_views_outlier_removed"] == 0
    assert 9.0 < kept["methods"]["HORAUD"]["board_rotation_max_deg"] < 10.0
    assert np.asarray(kept["methods"]["HORAUD"]["board_position_std_m"]).max() < 1e-6
    dropped = _solve(heads=_board_turned(9, 11.4))
    assert dropped["used_frames"] == [frame for frame in range(14) if frame != 9]
    assert dropped["num_views_outlier_removed"] == 1


@pytest.mark.parametrize(
    "spreads_mm, at_range_end",
    [
        # The stillest board at the last lag tried, or the first: it may be stiller still beyond.
        ({0: 9.0, 40: 3.0, 50: 1.0}, True),
        ({0: 9.0, -50: 1.0, -40: 3.0}, True),
        # The end is one the data does not tell apart from the best, though the nearer lag is the one taken.
        ({0: 9.0, 30: 1.2, 40: 1.0, 50: 1.05}, True),
        ({0: None, 50: 5.0}, True),
        # The stillest board inside the range, with the ends clearly worse.
        ({0: 9.0, 30: 1.0, 50: 5.0, -50: 6.0}, False),
        # At the end but not adopted: the given lag stands, and nothing is claimed about any other.
        ({0: 1.0, 50: 0.95}, False),
        ({0: 1.0}, False),
    ],
)
def test_an_adopted_lag_at_the_end_of_the_range_searched_is_marked_as_such(monkeypatch, spreads_mm, at_range_end):
    record = _search(_scripted_lags(monkeypatch, spreads_mm))
    assert record["camera_latency_search"]["at_range_end"] is at_range_end


def test_a_lag_beyond_the_range_searched_is_marked_and_one_inside_it_is_not():
    # The right lag, 40 ms, lies outside 20 ms either way: the end of the range is the best there is.
    short = _search(_head_poses_with_camera_lag(0.04), given_s=0.0, half_range_s=0.02)
    assert short["camera_latency_s"] == 0.02 and short["camera_latency_search"]["at_range_end"] is True
    found = _search(_head_poses_with_camera_lag(0.04), given_s=0.02, half_range_s=0.03)
    assert found["camera_latency_s"] == 0.04 and found["camera_latency_search"]["at_range_end"] is False


# --- a camera with a fisheye lens, and a picture already corrected ----------------------------------------------

FISHEYE_POSES = fisheye_solver_poses()
FISHEYE_VIEWS = [fisheye_view(frame, pose) for frame, pose in enumerate(FISHEYE_POSES)]
FISHEYE_HEADS = np.stack([head_pose_for(pose) for pose in FISHEYE_POSES])


def test_exact_fisheye_views_and_head_poses_recover_the_camera_pose_on_the_headset():
    record = solve_head_camera_extrinsics(FISHEYE_VIEWS, FISHEYE_HEADS, FISHEYE_CAMERA, SPEC)
    assert _within(record, 0.01, 0.001)
    assert record["n_views"] == len(FISHEYE_VIEWS) and record["num_views_outlier_removed"] == 0
    assert record["mean_pnp_reproj_rms_px"] < 1e-3 and board_position_spread_m(record) < 1e-6
    # The sweep that carries the board round the wide field turns the head about every axis.
    assert min(record["head_turn_spread_deg"]) > 10.0 and json.loads(json.dumps(record)) == record


def test_the_boards_poses_under_a_fisheye_camera_are_found_through_its_own_lens():
    one_row = fisheye_view(50, FISHEYE_POSES[0], ids=range(7))
    poses = board_poses_in_camera([*FISHEYE_VIEWS[:5], one_row], FISHEYE_CAMERA)
    assert poses[-1] is None
    for (pose, rms), truth in zip(poses[:-1], FISHEYE_POSES):
        assert np.allclose(pose, truth, atol=1e-5) and rms < 1e-3
    # Posed through a plain lens with the same matrix, the same corners fit no pose of the board: the best
    # pose there is leaves every view pixels off, where the right lens leaves it under a thousandth of one.
    misread = Intrinsics(FISHEYE_CAMERA.K, np.zeros(5), FISHEYE_CAMERA.image_size_wh, {}, PINHOLE)
    assert all(rms > 2.0 for _, rms in board_poses_in_camera(FISHEYE_VIEWS, misread))


def test_fisheye_views_read_through_the_wrong_lens_model_do_not_pass_for_a_solve():
    misread = Intrinsics(FISHEYE_CAMERA.K, np.zeros(5), FISHEYE_CAMERA.image_size_wh, {}, PINHOLE)
    with pytest.raises(CalibrationError, match="The board seemed to move: only 0 of 30 views agree"):
        solve_with_head_direction_check(FISHEYE_VIEWS, FISHEYE_HEADS, misread, SPEC)


def test_the_direction_check_inverts_head_poses_stored_the_other_way_round_under_a_fisheye_camera():
    inverted = np.stack([invert_pose(head) for head in FISHEYE_HEADS])
    record = solve_with_head_direction_check(FISHEYE_VIEWS, inverted, FISHEYE_CAMERA, SPEC)
    assert record["invert_head"] is True and _within(record, 0.01, 0.001)
    assert record["invert_head_spread_m"]["true"] < 1e-6 and record["invert_head_spread_m"]["false"] is None


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fisheye_corners_found_to_a_third_of_a_pixel_place_the_camera_within_two_millimeters(seed):
    noisy = [fisheye_view(frame, pose, noise_px=0.3, seed=seed) for frame, pose in enumerate(FISHEYE_POSES)]
    record = solve_with_head_direction_check(noisy, FISHEYE_HEADS, FISHEYE_CAMERA, SPEC)
    assert _within(record, 2.0, 0.3) and record["n_views"] == 30 and record["invert_head"] is False
    # The pose of each view fits its corners to their own noise, measured in pixels through the lens.
    assert 0.3 < record["mean_pnp_reproj_rms_px"] < 0.5 and record["max_pnp_reproj_rms_px"] < 0.7
    graded = grade_calibration(None, record)
    assert graded["extrinsics"]["grade"] == "excellent" and graded["feedback"] == []


@pytest.mark.parametrize("true_lag_s", [0.03, -0.02])
def test_the_lag_search_finds_the_lag_through_a_fisheye_camera(true_lag_s):
    times = SWEEP_S * np.arange(len(FISHEYE_VIEWS)) / len(FISHEYE_VIEWS)

    def at_lag(lag_s):
        seen_at = times + true_lag_s - lag_s
        poses = np.stack([head_pose_for(fisheye_sweep_pose(time / SWEEP_S)) for time in seen_at])
        return poses, np.ones(len(times), dtype=bool)

    record = solve_with_latency_search(FISHEYE_VIEWS, at_lag, FISHEYE_CAMERA, SPEC, given_s=0.0, half_range_s=0.05)
    search = record["camera_latency_search"]
    assert (
        record["camera_latency_s"] == true_lag_s and search["adopted"] is True and search["at_range_end"] is False
    )
    assert (
        search["spread_at_given_m"] > 0.01 and search["spread_at_best_m"] < 1e-6 and _within(record, 0.01, 0.001)
    )


def test_a_picture_already_corrected_is_a_pinhole_camera_with_no_coefficient_and_solves_like_any_other():
    assert IDEAL_CAMERA.model == PINHOLE and not IDEAL_CAMERA.dist.any()
    flat = [exact_view(frame, pose, dist=NO_DISTORTION) for frame, pose in enumerate(POSES)]
    record = solve_with_head_direction_check(flat, HEADS, IDEAL_CAMERA, SPEC)
    assert _within(record, 0.01, 0.001) and record["mean_pnp_reproj_rms_px"] < 1e-3
    # The same views through the camera's distorting lens do not fit: the coefficients are honoured as given.
    misfits = [rms for _, rms in board_poses_in_camera(flat, PINHOLE_CAMERA)]
    assert min(misfits) > 0.1 and max(misfits) > 1.0


# --- a head track that says its position was lost ---------------------------------------------------------------

#: A lost position rides on an arm of 6 cm, so that it moves about a millimeter for each degree turned.
_carried = carried_track


def _frozen(times, poses, start_s, seconds):
    """The track of a headset whose reported place stands still from ``start_s`` for ``seconds``."""
    out = poses.copy()
    held = (times >= start_s) & (times < start_s + seconds)
    out[held, :3, 3] = out[np.argmax(held), :3, 3]
    return out


def _shifted(times, poses, start_s, off_by, seconds=None):
    """The track of a headset whose position jumps by ``off_by`` at ``start_s``, and back after ``seconds``
    if given."""
    out = poses.copy()
    off = times >= start_s
    if seconds is not None:
        off &= times < start_s + seconds
    out[off, :3, 3] += off_by
    return out


def _turning_in_place(degrees):
    """Head poses that turn about the vertical by the given angles and stay at one place."""
    return np.stack(
        [
            homogeneous(Rotation.from_euler("y", angle, degrees=True).as_matrix(), [5.0, 1.6, -3.0])
            for angle in degrees
        ]
    )


def _read(times, poses, **limits):
    reader = HeadTrackReader(**limits)
    reader.add(times, poses)
    return reader


def test_the_figure_is_the_path_of_the_position_over_the_path_of_the_turning_from_pose_to_pose():
    assert (TRACK_FROZEN_M_PER_DEG, TRACK_MIN_TURN_DEG, TRACK_WINDOW_S) == (0.002, 4.0, 2.0)
    # A headset 9 cm before the neck it turns about, turning 30 degrees in 3 seconds.
    times = np.arange(0.0, 3.0001, 1.0 / 30.0)
    turn = Rotation.from_rotvec(np.outer(np.radians(10.0 * times), [0.0, 1.0, 0.0]))
    carried = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
    carried[:, :3, :3] = turn.as_matrix()
    carried[:, :3, 3] = turn.apply([0.0, 0.0, -0.09])
    arc = 0.09 * np.pi / 180.0
    assert head_motion_per_degree(times, carried) == pytest.approx(arc, rel=1e-4)
    assert head_motion_per_degree(times.tolist(), carried.tolist()) == head_motion_per_degree(times, carried)
    # The same turning from a headset that reports one place.
    assert head_motion_per_degree(times, _turning_in_place(10.0 * times)) == 0.0
    # Under four degrees in all there is too little turning to tell anything by, as with one pose or none.
    assert head_motion_per_degree(times[:12], carried[:12]) is None
    assert head_motion_per_degree(times[:14], carried[:14]) == pytest.approx(arc, rel=1e-4)
    assert head_motion_per_degree(times[:1], carried[:1]) is None and head_motion_per_degree([], []) is None
    # The jitter of tracking is part of a tracked position's path: the figure is one of the poses as recorded.
    jittery = carried.copy()
    jittery[:, :3, 3] += np.random.default_rng(1).normal(0.0, 0.0005, (len(times), 3))
    assert head_motion_per_degree(times, jittery) > 2.0 * arc
    assert head_motion_per_degree(times[::10], jittery[::10], longest_step_s=1.0) < 1.5 * arc
    # A step longer than a quarter of a second is a hole in the track, and counts for neither path.
    holed = np.delete(np.arange(len(times)), np.arange(30, 60))
    whole = head_motion_per_degree(times[holed], carried[holed], longest_step_s=2.0)
    assert head_motion_per_degree(times[holed], carried[holed]) == pytest.approx(arc, rel=1e-4)
    # Counted, the hole is a chord, shorter than the arc it cut across.
    assert 0.999 * arc < whole < 0.9999 * arc
    assert head_motion_per_degree(times[::10], carried[::10]) is None


@pytest.mark.parametrize("rate", [30.0, 60.0, 90.0])
def test_a_sound_head_track_is_one_stretch(rate):
    times, poses = worn_head_track(20.0, rate)
    assert head_track_stretches(times, poses).tolist() == [0] * len(times)
    reader = _read(times, poses)
    assert reader.lost_spans == [] and reader.unusable_spans == [] and reader.stretch_count == 1
    # The head model moves its headset some 5 mm for each degree, and never under 2.
    assert 0.002 < reader.readings.min() < np.median(reader.readings) < 0.006 < reader.readings.max() < 0.01
    # Given as lists, and however few its poses.
    assert head_track_stretches(times.tolist(), poses.tolist()).tolist() == [0] * len(times)
    assert head_track_stretches([], np.zeros((0, 4, 4))).tolist() == []
    assert head_track_stretches(times[:1], poses[:1]).tolist() == [0]
    # A head that holds still has lost nothing: with no turning there is nothing to set its position against.
    still = _read(times, np.broadcast_to(poses[0], poses.shape))
    assert still.readings.size == 0 and still.reading() is None and not still.stretches(times).any()


def test_a_reader_without_a_pose_has_nothing_to_say():
    reader = HeadTrackReader()
    reader.add([], np.zeros((0, 4, 4)))
    assert reader.reading() is None and reader.readings.size == 0 and reader.stretch_count == 1
    assert reader.stretches([1.0, 2.0]).tolist() == [0, 0]


@pytest.mark.parametrize("rate", [30.0, 90.0])
def test_a_position_that_only_the_turning_carries_is_lost_and_what_follows_a_leap_is_another_stretch(rate):
    times, poses = worn_head_track(20.0, rate)
    reader = _read(times, _carried(times, poses, 8.0, 6.0))
    stretches = reader.stretches(times)
    # On a 6 cm arm the position moves a millimeter for each degree, where the tracked one moved 2.5 and more.
    assert 0.0005 < reader.readings.min() < 0.0011
    # A window that holds enough of the loss reads as lost, so the loss is told from within a window and a
    # step of its start to within as much of its end, and no moment of the loss itself is kept.
    assert (stretches[times < 5.75] == 0).all() and (stretches[(times >= 8.0) & (times < 14.0)] == -1).all()
    # Found again, the position leaps to where it should be: nothing ties what follows to what came before.
    assert (stretches[times > 16.5] == 1).all() and reader.stretch_count == 2
    ((lost_from, lost_to),) = reader.lost_spans
    assert 5.75 < lost_from < 8.0 and 14.0 < lost_to < 16.25
    # The loss and the leap that ends it are one span of time that cannot be used.
    ((unusable_from, unusable_to),) = reader.unusable_spans
    assert unusable_from == lost_from and lost_to < unusable_to < 16.5
    assert head_track_stretches(times, _carried(times, poses, 8.0, 6.0)).tolist() == stretches.tolist()


def test_a_lost_position_found_again_without_a_leap_costs_its_own_time_and_splits_nothing():
    times, poses = worn_head_track(20.0, 90.0)
    reader = _read(times, _carried(times, poses, 8.0, 6.0, then="on"))
    stretches = reader.stretches(times)
    assert len(reader.lost_spans) == 1 and reader.stretch_count == 1
    assert (stretches[(times < 5.75) | (times > 16.5)] == 0).all()
    assert (stretches[(times >= 8.0) & (times < 14.0)] == -1).all()
    # A position that stands still though the head turns is a case of the same rule.
    still = _read(times, _frozen(times, poses, 8.0, 6.0))
    assert still.readings.min() < 1e-5 and len(still.lost_spans) == 1
    assert (still.stretches(times)[(times >= 8.0) & (times < 14.0)] == -1).all()


def test_a_leap_made_while_the_position_was_lost_begins_a_stretch_no_later_leap_joins_to_an_earlier_one():
    times, poses = worn_head_track(24.0, 90.0)
    off = np.array([0.05, 0.0, 0.0])
    # Lost from 8 to 14 s, found again without a leap, and leaping 5 cm in the middle of the loss.
    lost = _shifted(times, _carried(times, poses, 8.0, 6.0, then="on"), 11.0, off)
    reader = _read(times, lost)
    assert (reader.stretches(times)[times > 16.5] == 1).all() and reader.stretch_count == 2
    # A leap back by as much in tracked motion undoes nothing: the frames either side of the loss are not tied.
    back = _read(times, _shifted(times, lost, 19.0, -off))
    stretches = back.stretches(times)
    assert (stretches[times < 5.75] == 0).all() and (stretches[(times > 16.5) & (times < 18.9)] == 1).all()
    assert (stretches[times > 19.3] == 2).all() and back.stretch_count == 3


def test_a_position_is_called_lost_by_the_limit_the_reader_is_given():
    times, poses = worn_head_track(20.0, 90.0)
    carried = _carried(times, poses, 8.0, 6.0, then="on")
    # Held to a quarter of a millimeter for each degree, the reader lets a position that creeps along pass.
    lenient = _read(times, carried, lost_below_m_per_deg=0.00025)
    assert lenient.lost_spans == [] and lenient.readings.min() == pytest.approx(
        _read(times, carried).readings.min()
    )
    assert len(_read(times, _frozen(times, poses, 8.0, 6.0), lost_below_m_per_deg=0.00025).lost_spans) == 1
    # A head that turns under four degrees in two seconds, in one place, shows nothing either way.
    slow = np.arange(0.0, 8.0, 1.0 / 30.0)
    assert _read(slow, _turning_in_place(1.5 * slow)).lost_spans == []
    assert len(_read(slow, _turning_in_place(3.0 * slow)).lost_spans) == 1


def test_a_hole_in_the_track_counts_for_nothing_unless_the_reader_is_told_to_read_across_steps_that_long():
    times, poses = worn_head_track(12.0, 90.0)
    # Three poses a second: every step is a hole to a reader of a track as it was recorded.
    assert _read(times[::30], poses[::30]).readings.size == 0
    coarse = _read(times[::30], poses[::30], longest_step_s=1.0)
    assert coarse.readings.size > 0 and coarse.reading() == pytest.approx(
        head_motion_per_degree(times[::30][-7:], poses[::30][-7:], longest_step_s=1.0)
    )
    # A second without poses in a track of 90 a second is read around.
    holed = (times < 5.0) | (times > 6.0)
    assert _read(times[holed], poses[holed]).lost_spans == []


@pytest.mark.parametrize("chunk", [1, 7, 30, 400])
def test_a_track_read_as_it_arrives_is_read_as_one_read_whole(chunk):
    times, poses = worn_head_track(24.0, 90.0)
    off = np.array([0.05, 0.02, -0.01])
    # A loss ended by a leap, and a leap away and back in tracked motion.
    faulty = _shifted(times, _carried(times, poses, 4.0, 6.0), 16.0, off, seconds=1.5)
    whole = _read(times, faulty)
    arriving = HeadTrackReader()
    held = []
    for first in range(0, len(times), chunk):
        arriving.add(times[first : first + chunk], faulty[first : first + chunk])
        held.append(len(arriving._times))
    assert arriving.lost_spans == whole.lost_spans and arriving.unusable_spans == whole.unusable_spans
    # The same windows over the same poses: the sums differ in their last digits alone.
    assert arriving.readings.tolist() == pytest.approx(whole.readings.tolist(), rel=1e-9)
    assert arriving.stretches(times).tolist() == whole.stretches(times).tolist()
    assert arriving.stretch_count == whole.stretch_count == 3
    assert arriving.reading() == pytest.approx(whole.reading(), rel=1e-9)
    # Only the poses the windows still to be read reach back to are held: a few seconds of them.
    assert max(held) <= 2.6 * 90 + chunk and len(whole._times) <= 2.6 * 90


def test_poses_that_do_not_come_later_than_the_last_one_are_left_out():
    times, poses = worn_head_track(8.0, 90.0)
    reader = _read(times, poses)
    before = (reader.readings.tolist(), reader.reading(), len(reader._times))
    reader.add(times[-50:], _turning_in_place(np.arange(50.0)))
    reader.add([], [])
    assert (reader.readings.tolist(), reader.reading(), len(reader._times)) == before
    # Out of order within what is handed over: the ones that go back in time are dropped.
    shuffled = HeadTrackReader()
    shuffled.add(
        np.concatenate([times[:200], times[100:150], times[200:]]),
        np.concatenate([poses[:200], poses[100:150], poses[200:]]),
    )
    assert shuffled.readings.tolist() == before[0]


def test_the_figure_of_the_last_two_seconds_is_read_up_to_the_newest_pose():
    times, poses = worn_head_track(10.0, 90.0)
    reader = _read(times, poses)
    lately = times >= times[-1] - TRACK_WINDOW_S
    assert reader.reading() == pytest.approx(head_motion_per_degree(times[lately], poses[lately]))
    # A leap in those two seconds is not the head's own motion, and is left out of the figure.
    leapt = _read(times, _shifted(times, poses, 9.0, np.array([0.05, 0.0, 0.0])))
    assert leapt.reading() == pytest.approx(reader.reading(), rel=0.03)
    # The figure up to now tells of a loss a moment before the reader has read a window of it to its end.
    carried = _carried(times, poses, 5.0, 5.0)
    lost = _read(times[times < 5.0], carried[times < 5.0])
    told = []
    for sample in np.flatnonzero(times >= 5.0).tolist():
        lost.add(times[sample : sample + 1], carried[sample : sample + 1])
        told.append((lost.reading() < TRACK_FROZEN_M_PER_DEG, bool(lost.lost_spans)))
    by_figure, by_span = (int(np.argmax([each[which] for each in told])) for which in (0, 1))
    assert 0 < by_figure < by_span <= by_figure + 0.35 * 90 and told[-1] == (True, True)


@pytest.mark.parametrize("rate", [30.0, 90.0])
def test_a_jump_in_position_begins_another_stretch_and_a_jump_back_returns_to_the_first(rate):
    times, poses = worn_head_track(20.0, rate)
    off = np.array([0.04, 0.03, -0.01])
    assert HEAD_JUMP_M == 0.01 < np.linalg.norm(off)
    jumped = _read(times, _shifted(times, poses, 10.0, off))
    stretches = jumped.stretches(times)
    assert (stretches[times < 9.95] == 0).all() and (stretches[times > 10.3] == 1).all()
    # Around the jump itself the position is not used: neither side's.
    assert (stretches[(times > 10.0) & (times < 10.2)] == -1).all()
    assert jumped.lost_spans == [] and len(jumped.unusable_spans) == 1 and jumped.stretch_count == 2
    back = _read(times, _shifted(times, poses, 10.0, off, seconds=1.5))
    stretches = back.stretches(times)
    assert (stretches[(times < 9.95) | (times > 11.8)] == 0).all()
    assert (stretches[(times > 10.3) & (times < 11.45)] == 1).all()
    assert len(back.unusable_spans) == 2 and back.stretch_count == 2
    # What is found is when the position jumped, and by how much beyond the head's own motion.
    ((at, vector),) = jumped._jumps
    assert at == pytest.approx(10.0, abs=0.03) and np.allclose(vector, off, atol=0.004)


def test_a_small_leap_of_a_head_that_moves_fast_is_seen_in_half_the_time(monkeypatch):
    # Half a meter a second, and a leap of 3 cm: in 40 ms the head itself goes 2 cm, in 20 ms one.
    times = np.arange(0.0, 6.0, 1.0 / 90.0)
    fast = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
    fast[:, 0, 3] = 0.5 * times
    leapt = _shifted(times, fast, 3.0, np.array([0.0, 0.03, 0.0]))
    assert len(_read(times, leapt)._jumps) == 1 and _read(times, fast)._jumps == []
    monkeypatch.setattr(extrinsics_module, "_JUMP_SHARES", (1.0,))
    assert _read(times, leapt)._jumps == []


def test_a_head_that_sets_off_a_stray_pose_and_a_step_at_the_end_of_the_track_are_no_jumps():
    times, poses = worn_head_track(6.0, 90.0)
    # From rest to half a meter a second: as far in the moment after as in the moment itself.
    setting_off = np.broadcast_to(np.eye(4), poses.shape).copy()
    setting_off[:, 0, 3] = 0.5 * np.clip(times - 3.0, 0.0, None)
    assert not head_track_stretches(times, setting_off).any()
    # One pose off by 4 cm and back: the views are judged on where they put the board, not the track on it.
    stray = poses.copy()
    stray[270, :3, 3] += [0.04, 0.0, 0.0]
    assert not head_track_stretches(times, stray).any()
    # What the head did after the last poses is not known, so a step in them is not called a jump.
    late = _shifted(times, poses, times[-3], np.array([0.1, 0.0, 0.0]))
    early = _shifted(times, poses, times[3], np.array([0.1, 0.0, 0.0]))
    assert not head_track_stretches(times, late).any() and not head_track_stretches(times, early).any()
