# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import json

import cv2
import numpy as np
import pytest
from calibration_synthetic import K_TRUE, NO_DISTORTION, SIZE, SPEC, blank_frame, board_pose, exact_view, render

from egocap.calibration.board import (
    BoardDetector,
    BoardError,
    BoardSpec,
    CalibrationError,
    as_gray,
    draw_corners,
    sharpness,
)

FACING = board_pose(0, 0, 0, (0.0, 0.0, 0.6))
TILTED = board_pose(20, -25, 10, (0.02, -0.01, 0.65))
#: Mostly out of frame at the top-left: only a handful of corners remain readable.
CORNERED = board_pose(0, 0, 0, (-0.33, -0.25, 0.6))


def _gray(pose, legacy=False, spec=SPEC):
    return as_gray(render(pose, spec, legacy))


def test_the_default_board_is_the_station_board():
    spec = BoardSpec()
    assert spec.squares == (14, 9) and spec.square_length_m == 0.04 and spec.marker_length_m == 0.03
    assert spec.dictionary == "DICT_5X5_1000" and spec.max_corners == 104


def test_a_board_round_trips_through_its_json_record():
    record = SPEC.to_record()
    assert record == {
        "charuco_squares": [8, 6],
        "square_length_m": 0.05,
        "marker_length_m": 0.0375,
        "aruco_dict": "DICT_4X4_50",
    }
    restored = BoardSpec.from_record(json.loads(json.dumps(record)))
    assert restored == SPEC and restored.squares == (8, 6) and hash(restored) == hash(SPEC)


def test_lengths_of_any_real_type_are_kept_as_plain_floats():
    spec = BoardSpec((8, 6), np.float32(0.5), 0.25)
    assert type(spec.square_length_m) is float and type(spec.marker_length_m) is float
    assert json.dumps(spec.to_record())


@pytest.mark.parametrize("record", [{}, {"charuco_squares": [8, 6], "aruco_dict": "DICT_4X4_50"}, None, [8, 6]])
def test_a_record_without_every_board_key_is_refused_naming_what_is_missing(record):
    with pytest.raises(BoardError) as refused:
        BoardSpec.from_record(record)
    assert "the board description is missing" in str(refused.value) and "square_length_m" in str(refused.value)


@pytest.mark.parametrize(
    "arguments, reason",
    [
        ({"squares": (2, 9)}, "between 3 and 64 squares"),
        ({"squares": (14, 65)}, "between 3 and 64 squares"),
        ({"squares": (14.0, 9)}, "between 3 and 64 squares"),
        ({"squares": (True, 9)}, "between 3 and 64 squares"),
        ({"squares": (14,)}, "between 3 and 64 squares"),
        ({"squares": "14x9"}, "between 3 and 64 squares"),
        ({"square_length_m": 0.0}, "square length must be more than 0 and less than 1 meter"),
        ({"square_length_m": 1.0}, "square length must be more than 0 and less than 1 meter"),
        ({"square_length_m": float("nan")}, "square length must be more than 0 and less than 1 meter"),
        ({"square_length_m": "0.04"}, "square length must be more than 0 and less than 1 meter"),
        ({"square_length_m": True}, "square length must be more than 0 and less than 1 meter"),
        ({"marker_length_m": 0.0}, "marker length must be more than 0 and less than the square length"),
        ({"marker_length_m": 0.04}, "marker length must be more than 0 and less than the square length"),
        ({"marker_length_m": float("inf")}, "marker length must be more than 0 and less than the square length"),
        ({"marker_length_m": None}, "marker length must be more than 0 and less than the square length"),
        # Different as Python floats, the same in single precision: OpenCV would see a marker filling its square.
        (
            {"square_length_m": 0.04, "marker_length_m": 0.0399999999},
            "square and marker lengths are too small or too close together to tell apart",
        ),
        # Both more than 0 as Python floats, both 0 in single precision.
        (
            {"square_length_m": 1e-46, "marker_length_m": 1e-47},
            "square and marker lengths are too small or too close together to tell apart",
        ),
        # The marker alone is 0 in single precision, inside a square that is not.
        (
            {"square_length_m": 0.04, "marker_length_m": 1e-47},
            "square and marker lengths are too small or too close together to tell apart",
        ),
        ({"dictionary": "DICT_NO_SUCH"}, "'DICT_NO_SUCH' is not an ArUco dictionary OpenCV knows"),
        ({"dictionary": "CharucoBoard"}, "'CharucoBoard' is not an ArUco dictionary OpenCV knows"),
        ({"dictionary": 5}, "5 is not an ArUco dictionary OpenCV knows"),
        ({"dictionary": "DICT_4X4_50"}, "DICT_4X4_50 has 50 markers but a 14x9 board needs 63"),
    ],
)
def test_a_board_no_printer_could_have_made_is_refused_with_the_reason(arguments, reason):
    with pytest.raises(BoardError) as refused:
        BoardSpec(**arguments)
    assert reason in str(refused.value)
    assert isinstance(refused.value, CalibrationError) and isinstance(refused.value, ValueError)


def test_lengths_single_precision_still_tells_apart_are_accepted_and_opencv_builds_the_board():
    spec = BoardSpec(squares=(8, 6), square_length_m=0.04, marker_length_m=0.03999, dictionary="DICT_4X4_50")
    assert np.float32(spec.marker_length_m) < np.float32(spec.square_length_m)
    assert spec.charuco_board().getChessboardCorners().shape == (35, 3)


def test_the_default_board_is_found_whole_with_its_corners_where_the_camera_projects_them():
    spec = BoardSpec()
    pose = board_pose(0, 0, 0, (0.0, 0.0, 0.5), spec)
    detector = BoardDetector(spec)
    # An odd number of rows prints the same either way, so there is nothing to decide.
    assert detector.legacy_layout is False
    detection = detector.detect(_gray(pose, spec=spec))
    assert len(detection.ids) == spec.max_corners and detection.legacy is False
    assert (
        detection.corners.shape == (104, 2) and detection.corners.dtype == np.float32 and detection.ids.ndim == 1
    )
    truth = exact_view(0, pose, spec, K_TRUE, NO_DISTORTION, ids=detection.ids)
    assert np.abs(detection.corners - truth.image_points).max() < 0.5
    assert np.allclose(detector.object_points(detection), truth.object_points)


def test_a_view_carries_the_frame_and_matching_image_and_board_points():
    detector = BoardDetector(SPEC)
    detection = detector.detect(_gray(TILTED))
    view = detector.view(7, detection)
    assert view.frame == 7 and view.corners == len(detection.ids) == SPEC.max_corners
    assert np.array_equal(view.ids, detection.ids) and np.array_equal(view.image_points, detection.corners)
    assert view.object_points.shape == (35, 3) and np.all(view.object_points[:, 2] == 0) and view.spans_plane


def test_a_view_fixes_a_pose_only_with_four_corners_that_are_not_on_one_line():
    assert exact_view(0, FACING, ids=[0, 1, 7, 8]).spans_plane
    assert not exact_view(0, FACING, ids=[0, 1, 7]).spans_plane
    # One whole row of the board's inner corners.
    assert not exact_view(0, FACING, ids=range(7)).spans_plane
    # One whole column.
    assert not exact_view(0, FACING, ids=range(0, 35, 7)).spans_plane
    assert exact_view(0, FACING, ids=[*range(7), 20]).spans_plane


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_board_points_that_are_not_numbers_span_no_plane_and_raise_nothing(value, axis):
    whole = exact_view(0, FACING)
    board = whole.object_points.copy()
    board[3, axis] = value
    assert not dataclasses.replace(whole, object_points=board).spans_plane


def test_no_board_in_the_image_is_no_detection():
    assert BoardDetector(SPEC).detect(as_gray(blank_frame())) is None


def test_a_board_printed_in_either_layout_is_found_by_the_layout_that_matches_it():
    detector = BoardDetector(SPEC)
    assert detector.legacy_layout is None
    standard = detector.detect(_gray(FACING))
    legacy = detector.detect(_gray(FACING, legacy=True))
    assert standard.legacy is False and legacy.legacy is True
    assert len(standard.ids) == len(legacy.ids) == SPEC.max_corners
    # The inner corners and their ids are the same in both layouts.
    assert np.array_equal(np.sort(standard.ids), np.sort(legacy.ids))
    assert np.abs(standard.corners[np.argsort(standard.ids)] - legacy.corners[np.argsort(legacy.ids)]).max() < 0.5
    assert np.allclose(detector.object_points(legacy)[np.argsort(legacy.ids)], exact_view(0, FACING).object_points)


def test_the_detector_settles_on_a_layout_after_three_clear_wins_and_stops_trying_the_other():
    detector = BoardDetector(SPEC)
    legacy_frame, standard_frame = _gray(TILTED, legacy=True), _gray(TILTED)
    for _ in range(2):
        assert detector.detect(legacy_frame).legacy is True
    assert detector.legacy_layout is None
    detector.detect(legacy_frame)
    assert detector.legacy_layout is True
    # Only the legacy layout is tried now, so a standard board goes unseen.
    assert detector.detect(standard_frame) is None
    assert detector.detect(legacy_frame).legacy is True


def test_a_win_for_the_other_layout_starts_the_count_again():
    detector = BoardDetector(SPEC)
    legacy_frame, standard_frame = _gray(FACING, legacy=True), _gray(FACING)
    for frame in (legacy_frame, legacy_frame, standard_frame, legacy_frame, legacy_frame):
        detector.detect(frame)
    assert detector.legacy_layout is None
    detector.detect(legacy_frame)
    assert detector.legacy_layout is True


def test_frames_with_no_board_or_too_little_of_it_decide_nothing():
    detector = BoardDetector(SPEC)
    blank = as_gray(blank_frame())
    for _ in range(4):
        few = detector.detect(_gray(CORNERED, legacy=True))
        assert few.legacy is True and 4 <= len(few.ids) < 8
        assert detector.detect(blank) is None
    assert detector.legacy_layout is None


def test_gray_conversion_takes_colour_frames_and_passes_gray_ones_through():
    frame = render(FACING)
    gray = as_gray(frame)
    assert gray.shape == (SIZE[1], SIZE[0]) and gray.dtype == np.uint8
    assert as_gray(gray) is gray


def test_sharpness_is_near_one_for_a_step_edge_and_the_inverse_of_the_width_of_a_smeared_one():
    step = np.zeros((40, 40), dtype=np.uint8)
    step[10:30, 10:30] = 200
    assert sharpness(step) == pytest.approx(1.0)
    # A box blur over k pixels turns each step into a ramp k pixels wide.
    for width in (2, 4, 5):
        ramp = cv2.blur(step.astype(np.float64), (width, width), borderType=cv2.BORDER_REPLICATE)
        assert sharpness(ramp) == pytest.approx(1.0 / width, rel=0.05)
    assert sharpness(as_gray(blank_frame())) == 0.0 and isinstance(sharpness(step), float)


@pytest.mark.parametrize("kernel", [np.full((1, 5), 0.2), np.full((5, 1), 0.2)])
def test_motion_blur_along_either_axis_lowers_sharpness_whatever_the_board_distance_or_turn(kernel):
    sharp, smeared = [], []
    for pose in (FACING, TILTED, board_pose(0, 0, 45, (0, 0, 0.6)), board_pose(0, 0, 0, (0, 0, 1.0))):
        gray = _gray(pose)
        sharp.append(sharpness(gray))
        smeared.append(sharpness(cv2.filter2D(gray, -1, kernel)))
    # Sharp views agree with each other far better than any of them agrees with a smeared one.
    assert min(sharp) > 0.6 * max(sharp)
    assert max(smeared) < 0.5 * min(sharp)


def test_drawing_corners_marks_the_image_in_place_and_an_empty_detection_draws_nothing():
    frame = render(FACING)
    detection = BoardDetector(SPEC).detect(as_gray(frame))
    untouched = frame.copy()
    assert draw_corners(frame, detection.corners, detection.ids) is frame
    changed = np.argwhere(np.any(frame != untouched, axis=-1))[:, ::-1]
    # Every corner has ink on it, and the ink is green.
    distances = np.linalg.norm(changed[None, :, :] - detection.corners[:, None, :], axis=-1)
    assert distances.min(axis=1).max() < 5
    drawn = frame[np.any(frame != untouched, axis=-1)].astype(int)
    assert np.mean(drawn[:, 1] - drawn[:, 0]) > 50 and np.mean(drawn[:, 1] - drawn[:, 2]) > 50
    clean = untouched.copy()
    draw_corners(clean, np.zeros((0, 2)), np.zeros(0))
    assert np.array_equal(clean, untouched)
