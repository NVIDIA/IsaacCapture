# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest
from calibration_synthetic import (
    K_TRUE,
    NO_DISTORTION,
    SIZE,
    SPEC,
    blank_frame,
    board_pose,
    carried_track,
    exact_view,
    fisheye_sweep_pose,
    render,
    render_fisheye,
    sweep_pose,
    worn_head_track,
)
from scipy.spatial.transform import Rotation

from egocap.calibration import guidance
from egocap.calibration.board import BoardDetector, BoardSpec, as_gray, sharpness
from egocap.calibration.camera_pipeline import DEFAULT_PICKS
from egocap.calibration.extrinsics import (
    MIN_HEAD_POSITION_STD_M,
    MIN_HEAD_ROTATION_FROBENIUS,
    MIN_HEAD_SECOND_TURN_DEG,
    MIN_HEAD_TURN_DEG,
    head_motion_per_degree,
    head_turn_spread_deg,
    position_uncertainty_m,
)
from egocap.calibration.files import FISHEYE, PINHOLE
from egocap.calibration.frames import homogeneous
from egocap.calibration.grading import (
    EXTRINSICS_SPREAD_M,
    EXTRINSICS_UNCERTAINTY_M,
    EXTRINSICS_VIEWS,
    INTRINSICS_COVERAGE,
    INTRINSICS_TILT_SPREAD,
)
from egocap.calibration.guidance import HEAD_TRACKING_HINT, CaptureGuide, annotate
from egocap.calibration.intrinsics import COVERAGE_GRID, MIN_CORNERS, corner_coverage, tilt_spread, usable_for

FACING = board_pose(0, 0, 0, (0.0, 0.0, 0.6))
TILTED = board_pose(20, -25, 10, (0.02, -0.01, 0.65))
#: Mostly out of frame at the top-left: too few corners to count as a view.
CORNERED = board_pose(0, 0, 0, (-0.33, -0.25, 0.6))
#: Hanging out of the top of the frame: one line of corners, as many as a view needs.
ONE_ROW = board_pose(0, 0, 0, (0.0, -0.30, 0.6))
#: All but out of frame: a single corner, and two.
ONE_CORNER = board_pose(0, 0, 0, (-0.44, -0.32, 0.6))
TWO_CORNERS = board_pose(0, 0, 0, (-0.40, -0.30, 0.6))
#: Board positions over the image, row by row from the top-left; the middle one is whole, the rest hang out.
LATTICE = [board_pose(0, 0, 0, (x, y, 0.6)) for y in (-0.25, 0.0, 0.25) for x in (-0.33, 0.0, 0.33)]
#: The four of them that hang out of a corner of the picture, showing too few corners for a view.
CORNERS = [LATTICE[i] for i in (0, 2, 6, 8)]
#: How far the guide asks for more than the solve and its grade stop at.
MARGIN = 1.5

STOP = "Enough has been captured: you can stop the take."
NOT_FOUND = "The board is not found in the picture: point the camera at it, and move slowly."
SMEARED = "The picture is smeared: move more slowly."
TOO_LITTLE = "Too little of the board is readable for this view to count: show more of it, and move slowly."
SAME_VIEW = "This view is the same as the last one counted: move or tilt the camera."
KEEP_GOING = "keep going, tilting the camera and changing its distance to the board between views."
#: The same in a take the camera's position is solved from, where coming close costs the headset its position.
KEEP_GOING_STANDING = (
    "keep going, tilting the camera between views, from about a meter away, with part of the room in the "
    "headset's view."
)
LOST = (
    "The headset has lost its position: look around the room until it finds it again, then go on from about a "
    "meter back from the board, with part of the room in view."
)
MOVE_MORE = "Move your head more: lean and step from side to side and up and down."
TURN_MORE = "Turn and tilt your head more, in every direction."
SECOND_AXIS = "Turn your head about a second axis as well: look up and down, left and right, and tilt it sideways."


def _guide(**options):
    options.setdefault("needs_head_motion", False)
    return CaptureGuide(SPEC, SIZE, **options)


def _smeared(frame, width=3):
    return cv2.filter2D(frame, -1, np.full((1, width), 1 / width))


def _through_a_lens(frame, seed=0):
    # What a camera delivers: a lens that is not pixel-sharp, sensor noise, and JPEG.
    soft = cv2.GaussianBlur(frame, (0, 0), 0.8).astype(np.float64)
    noisy = np.clip(soft + np.random.default_rng(seed).normal(0.0, 2.0, soft.shape), 0, 255).astype(np.uint8)
    _, encoded = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def _soft_backdrop():
    # A picture of no board: coarse light and dark patches, out of focus.
    patches = np.random.default_rng(5).uniform(0.0, 255.0, (30, 40)).astype(np.float32)
    soft = cv2.GaussianBlur(cv2.resize(patches, SIZE, interpolation=cv2.INTER_NEAREST), (0, 0), 3.0)
    return cv2.cvtColor(soft.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _wandering(i):
    # The board as a camera sees it that keeps moving and tilting a little, at one distance.
    tilt = (6 * np.sin(0.9 * i), 6 * np.cos(0.7 * i), 4 * np.sin(0.5 * i))
    return board_pose(*tilt, (0.06 * np.sin(0.8 * i), 0.04 * np.cos(0.6 * i), 0.6))


def _sweep(tilt_deg=20.0):
    # Nine views over the picture, three across and three down, each tilted another way.
    places = [(x, y) for y in (-0.15, 0.0, 0.15) for x in (-0.2, 0.0, 0.2)]
    return [
        board_pose(tilt_deg * np.cos(2.4 * i), tilt_deg * np.sin(2.4 * i), 0, (x, y, 0.45))
        for i, (x, y) in enumerate(places)
    ]


def _ring(tilt_deg=32.0):
    # Small far boards round the rim of the picture, leaving its middle empty; each tilted another way.
    across, down = (-0.465, -0.235, -0.004, 0.227, 0.458), (-0.322, 0.004, 0.322)
    places = [(x, down[0]) for x in across] + [(across[0], down[1]), (across[-1], down[1])]
    places += [(x, down[2]) for x in across]
    return [
        board_pose(tilt_deg * np.cos(2.4 * i), tilt_deg * np.sin(2.4 * i), 0, (x, y, 1.0))
        for i, (x, y) in enumerate(places)
    ]


def _watch(guide, poses, start=0.0, **options):
    # One frame a second: every frame that can count as a view does.
    return [guide.observe(render(pose), None, start + i, **options) for i, pose in enumerate(poses)]


def _views_of(poses):
    # The views a solve would read from the same frames.
    detector = BoardDetector(SPEC)
    return [detector.view(i, detector.detect(as_gray(render(pose)))) for i, pose in enumerate(poses)]


def _head(x=0.0, y=0.0, z=0.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    turn = Rotation.from_euler("yxz", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix()
    return homogeneous(turn, [5.0 + x, 1.6 + y, -3.0 + z])


def _worn(x=0.0, y=0.0, z=0.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    # A headset as a head carries it: before and above the neck it turns about, so that it moves as it turns.
    turn = Rotation.from_euler("yxz", [yaw_deg, pitch_deg, roll_deg], degrees=True)
    return homogeneous(turn.as_matrix(), np.array([5.0 + x, 1.6 + y, -3.0 + z]) + turn.apply([0.0, 0.09, -0.09]))


def _glancing(count, start=0):
    # A worn headset looking left and right and nodding, a few degrees between one pose and the next.
    steps = np.arange(start, start + count)
    return [_worn(yaw_deg=20.0 * np.sin(0.4 * i), pitch_deg=15.0 * np.sin(0.3 * i + 1.0)) for i in steps]


def _stuck(poses, where):
    # The same looks from a headset that has lost its position: it turns, and reports the place it was last at.
    held = [pose.copy() for pose in poses]
    for pose in held:
        pose[:3, 3] = where[:3, 3]
    return held


def _sound_hint(seconds, wanted, lost_ago=None, split=False):
    hint = (
        f"Keep going with the board in view: {seconds} of the {wanted} seconds of sound head tracking needed "
        "are in."
    )
    if lost_ago == "now":
        hint += " The headset's position is lost now: what is recorded meanwhile does not count."
    elif lost_ago is not None and split:
        hint += (
            f" The headset's position was last lost {lost_ago} s ago and was found again somewhere else, so only "
            "the longest stretch of tracking counts."
        )
    elif lost_ago is not None:
        hint += (
            f" The headset's position was last lost {lost_ago} s ago: what was recorded meanwhile does not count."
        )
    return hint


def _given_every_pose(guide, times, poses, frame, every=30):
    # A picture for every so many head poses, and with it every pose that arrived since the last one.
    statuses = []
    for last in range(every - 1, len(times), every):
        arrived = list(zip(times[last - every + 1 : last + 1].tolist(), poses[last - every + 1 : last + 1]))
        statuses.append(guide.observe(frame, poses[last], float(times[last]), head_track=arrived))
    return statuses


def _looking_around(count, reach_m=0.12, yaw_deg=40.0, pitch_deg=35.0, roll_deg=15.0):
    # Head poses of someone moving round the board: stepping aside, and turning about every axis.
    angles = 2 * np.pi * np.arange(count) / count
    return [
        _head(
            x=reach_m * np.sin(a),
            y=reach_m / 2 * np.cos(2 * a),
            yaw_deg=yaw_deg * np.sin(a),
            pitch_deg=pitch_deg * np.sin(2 * a + 1),
            roll_deg=roll_deg * np.sin(3 * a),
        )
        for a in angles
    ]


def _follow(guide, poses, frame, start=0.0, step=1.0):
    return [guide.observe(frame, pose, start + step * i) for i, pose in enumerate(poses)]


# --- what one frame says ----------------------------------------------------------------------------------------


def test_a_frame_without_the_board_says_so_first_and_serialises_to_json():
    status = _guide().observe(blank_frame(), None, 0.0)
    assert status.board_visible is False and status.corners == 0 and status.corner_points == []
    assert status.blurred is False and status.sharpness == 0.0 and status.views == 0 and status.ready is False
    assert status.hints[0] == NOT_FOUND
    assert status.head is None and status.views_needed == 30
    record = status.to_record()
    assert json.loads(json.dumps(record)) == record
    assert list(record) == [
        "image_size_wh",
        "board_visible",
        "corners",
        "board_corners",
        "corner_points",
        "sharpness",
        "blurred",
        "views",
        "views_needed",
        "coverage",
        "evidence",
        "head",
        "ready",
        "hints",
    ]
    assert record["image_size_wh"] == [640, 480]
    assert list(record["coverage"]) == [
        "columns",
        "rows",
        "cells",
        "fraction",
        "corners",
        "corner_reach",
        "edge_fraction",
        "density",
        "asked",
    ]
    assert record["board_corners"] == SPEC.max_corners == 35
    assert record["coverage"]["density"] == {
        "columns": 4,
        "rows": 3,
        "counts": [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        "fraction_twice": 0.0,
    }
    assert (record["coverage"]["columns"], record["coverage"]["rows"]) == COVERAGE_GRID == (8, 6)
    assert record["coverage"]["fraction"] == 0.0 and not any(record["coverage"]["corners"].values())
    assert record["coverage"]["corner_reach"] == dict.fromkeys(
        ("top_left", "top_right", "bottom_left", "bottom_right"), 0.0
    )
    assert record["evidence"] == {
        "corner_coverage": 0.0,
        "tilt_spread": 0.0,
        "enough": False,
        "asked": {
            "corner_coverage": MARGIN * INTRINSICS_COVERAGE[0],
            "tilt_spread": MARGIN * INTRINSICS_TILT_SPREAD[0],
        },
    }


def test_a_visible_board_reports_its_corners_in_image_pixels_and_covers_the_cells_they_fall_in():
    status = _guide().observe(render(TILTED), None, 0.0)
    assert status.board_visible is True and status.corners == SPEC.max_corners == len(status.corner_points)
    truth = exact_view(0, TILTED, SPEC, K_TRUE, NO_DISTORTION).image_points
    found = np.asarray(status.corner_points)
    nearest = np.linalg.norm(found[:, None, :] - truth[None, :, :], axis=-1).min(axis=1)
    assert nearest.max() < 0.5
    cells = np.zeros((6, 8), dtype=bool)
    cells[(truth[:, 1] // 80).astype(int), (truth[:, 0] // 80).astype(int)] = True
    assert status.coverage["cells"] == cells.tolist()
    assert status.coverage["fraction"] == pytest.approx(cells.mean())
    assert status.views == 1 and status.blurred is False and 0.5 < status.sharpness <= 1.0


def test_coverage_only_ever_grows_and_remembers_cells_the_board_has_left():
    guide = _guide()
    left = guide.observe(render(LATTICE[3]), None, 0.0)
    right = guide.observe(render(LATTICE[5]), None, 1.0)
    gone = guide.observe(blank_frame(), None, 2.0)
    assert right.coverage["fraction"] > left.coverage["fraction"] > 0
    assert gone.coverage == right.coverage and gone.board_visible is False


def test_frames_fed_smaller_or_in_gray_are_scaled_to_the_full_image():
    frame = render(TILTED)
    full = _guide().observe(frame, None, 0.0)
    half = _guide().observe(cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA), None, 0.0)
    gray = _guide().observe(as_gray(frame), None, 0.0)
    assert gray.corner_points == full.corner_points and gray.coverage == full.coverage
    assert half.image_size_wh == SIZE and half.corners >= 30
    nearest = np.linalg.norm(
        np.asarray(half.corner_points)[:, None, :] - np.asarray(full.corner_points)[None, :, :], axis=-1
    ).min(axis=1)
    # Found at half the size, a corner is placed to within a pixel or so of the smaller frame.
    assert np.median(nearest) < 1.0 and nearest.max() < 4.0
    assert np.sum(np.asarray(half.coverage["cells"]) != np.asarray(full.coverage["cells"])) <= 1


def test_a_coverage_grid_without_an_inside_is_refused():
    for grid in ((2, 6), (8, 2)):
        with pytest.raises(ValueError, match="at least 3 columns and 3 rows"):
            _guide(grid=grid)


def test_the_coverage_says_what_the_ready_verdict_holds_each_of_its_figures_to():
    corners = ("top_left", "top_right", "bottom_left", "bottom_right")
    frame = blank_frame()
    # A lens solved under the pinhole model: shares of the cells and of the edge cells, and every corner's
    # cell covered. How far into a corner the board was seen is not asked.
    pinhole = _guide().observe(frame, None, 0.0).coverage["asked"]
    assert pinhole == {
        "fraction": 0.8,
        "edge_fraction": 0.8,
        "corners": dict.fromkeys(corners, True),
        "corner_reach": None,
    }
    assert list(pinhole) == ["fraction", "edge_fraction", "corners", "corner_reach"]
    assert _guide(min_coverage=0.6).observe(frame, None, 0.0).coverage["asked"]["edge_fraction"] == 0.6
    # Under the fisheye model a corner is reached by how far into it the board was seen.
    fisheye = _fisheye_guide().observe(frame, None, 0.0).coverage["asked"]
    assert fisheye == {**pinhole, "corner_reach": dict.fromkeys(corners, 0.82)}
    # A take that solves no lens asks nothing of where in the picture the board was seen.
    position = _guide(needs_head_motion=True, needs_coverage=False).observe(frame, None, 0.0)
    assert position.coverage["asked"] == dict.fromkeys(pinhole) and position.evidence is None
    # How often each part of the picture was sampled is shown and not asked for.
    assert "density" not in pinhole and "fraction_twice" not in pinhole
    # The verdict is what the figures say: ready exactly when each is at what is asked of it.
    done = _watch(_guide(grid=(4, 3), views_needed=9), _sweep())[-1]
    asked = done.coverage["asked"]
    assert done.ready is True and done.coverage["corners"] == asked["corners"]
    assert (
        done.coverage["fraction"] >= asked["fraction"] and done.coverage["edge_fraction"] >= asked["edge_fraction"]
    )
    assert done.evidence["corner_coverage"] >= done.evidence["asked"]["corner_coverage"]
    assert done.evidence["tilt_spread"] >= done.evidence["asked"]["tilt_spread"]
    assert json.loads(json.dumps(done.to_record())) == done.to_record()


def test_the_corners_in_view_are_reported_against_how_many_the_board_has():
    guide = _guide()
    whole, part = guide.observe(render(FACING), None, 0.0), guide.observe(render(CORNERED), None, 1.0)
    assert (whole.corners, whole.board_corners) == (35, 35) and (part.corners, part.board_corners) == (6, 35)
    small = BoardSpec(squares=(5, 4), square_length_m=0.05, marker_length_m=0.0375, dictionary="DICT_4X4_50")
    assert CaptureGuide(small, SIZE, needs_head_motion=False).observe(blank_frame(), None, 0.0).board_corners == 12


def _density_cells(status):
    # The cells of a 4 by 3 grid over the picture that a frame's corners fall in.
    cells = np.zeros((3, 4), dtype=int)
    points = np.asarray(status.corner_points)
    cells[(points[:, 1] // 160).astype(int), (points[:, 0] // 160).astype(int)] = 1
    return cells


def test_the_density_counts_for_each_part_of_the_picture_the_views_that_had_a_corner_in_it():
    guide = _guide()
    first = guide.observe(render(LATTICE[3]), None, 0.0)
    assert first.views == 1 and first.coverage["density"]["counts"] == _density_cells(first).tolist()
    # One view samples a part of the picture once, however many of its corners lie there.
    assert set(np.unique(first.coverage["density"]["counts"])) == {0, 1}
    assert first.coverage["density"]["fraction_twice"] == 0.0
    # A frame that is no view samples nothing: one too soon after the last, one showing too little, one not
    # to be counted, and one without the board.
    for frame, time, options in (
        (render(LATTICE[4]), 0.5, {}),
        (render(CORNERED), 1.0, {}),
        (render(LATTICE[4]), 2.0, {"counts": False}),
        (blank_frame(), 3.0, {}),
    ):
        assert guide.observe(frame, None, time, **options).coverage["density"] == first.coverage["density"]
    second = guide.observe(render(LATTICE[4]), None, 4.0)
    third = guide.observe(render(LATTICE[5]), None, 5.0)
    counts = _density_cells(first) + _density_cells(second) + _density_cells(third)
    assert third.views == 3 and third.coverage["density"]["counts"] == counts.tolist()
    assert counts.max() >= 2 and third.coverage["density"]["fraction_twice"] == pytest.approx((counts >= 2).mean())
    assert 0.0 < third.coverage["density"]["fraction_twice"] < 1.0
    assert json.loads(json.dumps(third.to_record())) == third.to_record()


def test_the_density_grid_is_half_as_fine_as_the_coverage_grid_rounded_up():
    status = _guide(grid=(5, 3)).observe(render(FACING), None, 0.0)
    density = status.coverage["density"]
    assert (density["columns"], density["rows"]) == (3, 2)
    assert np.asarray(density["counts"]).shape == (2, 3) and np.asarray(density["counts"]).sum() > 0


# --- what counts as a view, and what covers the picture ---------------------------------------------------------


def test_views_are_counted_at_most_once_per_gap_however_many_frames_show_the_board():
    guide = _guide(min_view_gap_s=1.0)
    facing, tilted = render(FACING), render(TILTED)
    frames = (facing, tilted, tilted, tilted, facing, facing)
    times = (10.0, 10.5, 10.99, 11.0, 11.2, 12.0)
    assert [guide.observe(frame, None, time).views for frame, time in zip(frames, times)] == [1, 1, 1, 2, 2, 3]


def test_a_camera_held_still_shows_one_view_however_long_it_looks_and_the_operator_is_told():
    guide = _guide()
    frame = render(FACING)
    statuses = [guide.observe(frame, None, time) for time in (0.0, 0.5, 1.0, 2.0, 30.0)]
    assert [status.views for status in statuses] == [1, 1, 1, 1, 1]
    # Just after a counted view the gap is why a frame does not count, and nothing is said of it.
    assert [SAME_VIEW in status.hints for status in statuses] == [False, False, True, True, True]
    # A pixel's worth of motion is still the same view; a tilt in place, which moves little else, is not.
    nudged = guide.observe(render(board_pose(0, 0, 0, (0.001, 0.0, 0.6))), None, 31.0)
    assert nudged.views == 1 and SAME_VIEW in nudged.hints
    tipped = guide.observe(render(board_pose(12, 0, 0, (0.0, 0.0, 0.6))), None, 32.0)
    assert tipped.views == 2 and SAME_VIEW not in tipped.hints


def test_a_view_that_shares_no_corner_with_the_last_counted_one_is_a_new_view():
    left, right = _views_of([LATTICE[3], LATTICE[5]])
    assert left.corners >= 7 and right.corners >= 7 and not set(left.ids) & set(right.ids)
    assert [status.views for status in _watch(_guide(), [LATTICE[3], LATTICE[5]])] == [1, 2]


def test_a_view_showing_too_little_of_the_board_is_not_counted_and_the_operator_is_told():
    guide = _guide()
    status = guide.observe(render(CORNERED), None, 0.0)
    # A fifth of this board's corners is seven; the cornered view shows six.
    assert status.board_visible and status.corners == 6 and status.views == 0
    assert TOO_LITTLE in status.hints
    assert _guide(good_corners=6).observe(render(CORNERED), None, 0.0).views == 1


def test_corners_along_one_line_make_no_view_and_cover_nothing_however_many_they_are():
    status = _guide().observe(render(ONE_ROW), None, 0.0)
    # As many corners as a view needs, but no solve can pose a board from one line of them.
    assert status.corners == 7 and not _views_of([ONE_ROW])[0].spans_plane
    assert status.views == 0 and TOO_LITTLE in status.hints
    assert status.coverage["fraction"] == 0.0


def test_a_glimpse_of_fewer_corners_than_a_solve_view_needs_covers_nothing():
    guide = _guide()
    glimpse = guide.observe(render(TWO_CORNERS), None, 0.0)
    assert glimpse.board_visible and glimpse.corners == 2 and glimpse.coverage["fraction"] == 0.0
    # Six corners in two lines are too few for a view, and enough for the solve to pick the frame.
    cornered = guide.observe(render(CORNERED), None, 1.0)
    assert cornered.views == 0 and cornered.coverage["corners"]["top_left"] is True


def test_a_blurred_frame_covers_nothing():
    guide = _guide()
    sharp = guide.observe(render(LATTICE[3]), None, 0.0)
    blurred = guide.observe(_smeared(render(LATTICE[5]), 5), None, 1.0)
    assert blurred.blurred is True and blurred.corners >= 7 and blurred.coverage == sharp.coverage
    assert guide.observe(render(LATTICE[5]), None, 2.0).coverage["fraction"] > sharp.coverage["fraction"]


def test_a_board_smaller_than_the_usual_corner_count_needs_all_of_its_corners_for_a_view():
    tiny = BoardSpec((3, 3), 0.1, 0.07, "DICT_4X4_50")
    guide = CaptureGuide(tiny, SIZE, needs_head_motion=False)
    status = guide.observe(render(board_pose(0, 0, 0, (0.0, 0.0, 0.5), tiny), tiny), None, 0.0)
    assert status.corners == tiny.max_corners == 4 and status.views == 1


def test_a_frame_that_does_not_count_is_looked_at_and_credited_nothing():
    guide = _guide(needs_head_motion=True)
    frame = render(FACING)
    passed = guide.observe(frame, _head(), 0.0, counts=False)
    # Still reported: the overlay and the hints about the picture need it.
    assert passed.board_visible and passed.corners == SPEC.max_corners and passed.head["tracking"] is True
    assert passed.views == 0 and passed.coverage["fraction"] == 0.0 and TOO_LITTLE not in passed.hints
    moved = guide.observe(frame, _head(x=0.3, yaw_deg=40.0), 1.0, counts=False)
    assert moved.head["position_spread_m"] == 0.0 and moved.head["rotation_deg"] == 0.0
    counted = guide.observe(frame, _head(x=0.3, yaw_deg=40.0), 2.0)
    assert counted.views == 1 and counted.coverage["fraction"] > 0.0


# --- blur -------------------------------------------------------------------------------------------------------


def test_a_smeared_frame_is_called_blurred_against_the_sharpest_seen_and_does_not_count_as_a_view():
    guide = _guide()
    frame = render(TILTED)
    sharp = guide.observe(frame, None, 0.0)
    smeared = guide.observe(_smeared(frame), None, 5.0)
    assert sharp.blurred is False and smeared.board_visible and smeared.blurred is True
    assert smeared.sharpness < 0.5 * sharp.sharpness and smeared.views == sharp.views == 1
    assert SMEARED in smeared.hints and NOT_FOUND not in smeared.hints
    # The smear goes on being called one for as long as it lasts.
    assert all(guide.observe(_smeared(frame), None, 6.0 + i).blurred for i in range(5))
    # A sharp frame afterwards counts again.
    assert guide.observe(render(board_pose(20, -25, 10, (0.06, -0.01, 0.65))), None, 20.0).views == 2


def test_blur_is_judged_only_against_what_was_seen_before():
    # With nothing sharper seen yet, a smeared first frame cannot be called blurred.
    guide = _guide()
    first = guide.observe(_smeared(render(TILTED)), None, 0.0)
    assert first.blurred is False and first.views == 1
    # A sharper frame is the bar from then on, and the same smear falls short of it.
    sharp = guide.observe(render(board_pose(20, -25, 10, (0.06, -0.01, 0.65))), None, 1.0)
    assert sharp.blurred is False and sharp.sharpness > 2.5 * first.sharpness
    assert guide.observe(_smeared(render(TILTED)), None, 2.0).blurred is True


def test_a_far_view_does_not_make_steady_close_and_rolled_views_blurred_through_a_real_lens():
    guide = _guide()
    far = guide.observe(_through_a_lens(render(board_pose(0, 0, 0, (0.0, 0.0, 1.6)))), None, 0.0)
    close = [
        guide.observe(
            _through_a_lens(render(board_pose(0, 0, roll, (0.01 * i, 0.0, depth))), seed=i + 1), None, i + 1.0
        )
        for i, (depth, roll) in enumerate([(0.35, 0), (0.45, 10), (0.6, 20), (0.5, 30), (0.45, 45), (0.6, 45)])
    ]
    # The board's small squares far off read about twice as sharp as its large ones close up, through the
    # same lens with nothing moving; that is no reason to call the close views smeared.
    assert far.corners >= 7 and far.blurred is False
    assert far.sharpness > 2.0 * max(status.sharpness for status in close)
    assert [status.blurred for status in close] == [False] * 6
    assert not any(SMEARED in status.hints for status in close)
    assert close[-1].views == 7
    # A frame really smeared, at a size seen sharp, is still caught.
    blurred = guide.observe(_through_a_lens(_smeared(render(board_pose(0, 0, 0, (0.0, 0.0, 0.45))), 5)), None, 9.0)
    assert blurred.board_visible and blurred.blurred is True and blurred.views == 7
    # Even at under twice the far view's size the squares read far softer, the more so rolled.
    nearer = guide.observe(_through_a_lens(render(board_pose(0, 0, 45, (0.0, 0.0, 0.85))), seed=9), None, 10.0)
    assert nearer.sharpness < 0.4 * far.sharpness and nearer.blurred is False and nearer.views == 8


def test_a_glimpse_of_a_few_corners_does_not_set_how_sharp_the_board_can_look():
    # A crisp patch of six corners, then the whole board at the same size through a soft lens.
    guide = _guide()
    glimpse = guide.observe(render(CORNERED), None, 0.0)
    whole = guide.observe(_through_a_lens(render(FACING)), None, 1.0)
    assert glimpse.corners == 6 and glimpse.sharpness > 2.0 * whole.sharpness
    assert whole.blurred is False and whole.views == 1
    # The same patch with a corner more is a view, and does set the bar.
    guide = _guide(good_corners=6)
    guide.observe(render(CORNERED), None, 0.0)
    assert guide.observe(_through_a_lens(render(FACING)), None, 1.0).blurred is True


def test_a_smear_is_called_one_for_as_long_as_it_lasts_and_counts_for_nothing_however_many_frames_it_is():
    guide = _guide()
    sharp = guide.observe(_through_a_lens(render(FACING)), None, 0.0)
    # The camera keeps moving at one distance, too fast, through twenty seconds of a live guide's frames.
    smear = [
        guide.observe(_through_a_lens(_smeared(render(_wandering(i)), 7), seed=i + 1), None, 0.35 * (i + 1))
        for i in range(60)
    ]
    assert min(status.corners for status in smear) >= 7
    assert max(status.sharpness for status in smear) < 0.4 * sharp.sharpness
    assert all(status.blurred and SMEARED in status.hints for status in smear)
    assert smear[-1].views == sharp.views == 1 and smear[-1].coverage == sharp.coverage
    # Made slowly, the same motion is a view each second.
    steady = [guide.observe(_through_a_lens(render(_wandering(i)), seed=i), None, 22.0 + i) for i in range(3)]
    assert [status.blurred for status in steady] == [False] * 3 and steady[-1].views == 4


def test_one_freakishly_sharp_frame_stops_setting_the_bar_once_it_is_half_a_minute_old():
    guide = _guide()
    assert guide.observe(render(FACING), None, 0.0).blurred is False
    blurred = [guide.observe(_through_a_lens(render(FACING), seed=i), None, 1.0 + i).blurred for i in range(40)]
    # Every later frame is half as sharp, which is how the board looks through this lens; they are not
    # called blurred for the rest of the take.
    assert blurred[0] is True and blurred[-1] is False
    assert blurred == sorted(blurred, reverse=True)
    # It is by its age that the freak frame is forgotten: thirty seconds, of a frame each.
    assert blurred.count(True) == 30


def test_when_the_sharpest_frame_is_forgotten_the_bar_falls_back_to_the_frames_seen_since_and_not_to_nothing():
    guide = _guide()
    guide.observe(render(FACING), None, 0.0)
    since = [guide.observe(_through_a_lens(render(FACING), seed=i), None, 1.0 + i) for i in range(30)]
    assert all(status.blurred for status in since)
    # The first frame after the freak one is forgotten is held to those thirty, so a smear is still caught.
    smeared = guide.observe(_through_a_lens(_smeared(render(FACING), 7), seed=31), None, 31.0)
    assert smeared.corners >= 7 and smeared.sharpness < 0.4 * since[-1].sharpness and smeared.blurred is True
    assert guide.observe(_through_a_lens(render(FACING), seed=32), None, 32.0).blurred is False


@pytest.mark.parametrize("width", [12, 16, 24])
def test_a_board_lost_to_a_smear_is_not_said_to_be_out_of_view_and_the_operator_is_told_to_slow_down(width):
    guide = _guide()
    frame = render(board_pose(5, -5, 3, (0.0, 0.0, 0.8)))
    sharp = guide.observe(_through_a_lens(frame), None, 0.0)
    lost_frame = _through_a_lens(_smeared(frame, width), seed=1)
    lost = guide.observe(lost_frame, None, 0.35)
    assert sharp.board_visible and lost.board_visible is False and lost.corners == 0
    # A frame cannot say whether the board in it is smeared or missing, so the hint claims neither and
    # names what helps in both cases.
    assert lost.blurred is False and lost.hints[0] == NOT_FOUND and SMEARED not in lost.hints
    # It is the whole frame's sharpness that is reported.
    assert lost.sharpness == pytest.approx(sharpness(as_gray(lost_frame)))


def test_a_frame_that_lost_the_board_reads_sharper_for_a_harder_smear_and_softest_when_the_board_just_left():
    guide = _guide()
    frame = render(board_pose(5, -5, 3, (0.0, 0.0, 0.8)))
    guide.observe(_through_a_lens(frame), None, 0.0)
    mild, hard, left = (
        guide.observe(_through_a_lens(picture, seed=1), None, 0.35 * (i + 1))
        for i, picture in enumerate((_smeared(frame, 12), _smeared(frame, 24), _soft_backdrop()))
    )
    assert not (mild.board_visible or hard.board_visible or left.board_visible)
    # Why such a frame is not judged. Sensor noise takes its sharpness over as the board's edges fade, so
    # the harder smear reads the sharper; and a picture the board has left, with nothing in it moving, reads
    # softer than either.
    assert hard.sharpness > 1.2 * mild.sharpness and left.sharpness < 0.75 * mild.sharpness
    assert mild.hints[0] == hard.hints[0] == left.hints[0] == NOT_FOUND


def test_in_a_wide_picture_of_the_usual_board_no_smear_that_spoils_a_view_goes_without_a_word_on_slowing_down():
    # A 1280 x 720 picture of the default board at three distances, smeared a little and a lot.
    spec, size = BoardSpec(), (1280, 720)
    wide = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    a_view = int(np.ceil(spec.max_corners / 5))
    lost = set()
    for depth in (0.6, 0.8, 1.0):
        frame = render(board_pose(5, -5, 3, (0.0, 0.0, depth), spec), spec, K=wide, size=size)
        for width in (5, 8, 12, 16):
            guide = CaptureGuide(spec, size, needs_head_motion=False)
            assert guide.observe(_through_a_lens(frame), None, 0.0).corners >= a_view
            status = guide.observe(_through_a_lens(_smeared(frame, width), seed=1), None, 0.35)
            if not status.board_visible:
                lost.add((depth, width))
                assert status.blurred is False and status.hints[0] == NOT_FOUND
            # Whatever the detector still reads of the board, too little of it for a view says to slow down.
            elif status.corners < a_view:
                assert SMEARED in status.hints or TOO_LITTLE in status.hints
    # The hardest smear hides the board at every distance.
    assert lost >= {(0.6, 16), (0.8, 16), (1.0, 16)}


def test_a_board_that_leaves_the_picture_is_never_called_smeared_however_soft_what_is_left_in_it():
    guide = _guide()
    with_board = _through_a_lens(render(FACING))
    assert guide.observe(with_board, None, 0.0).views == 1
    # Nothing moves: the board is gone, and what was behind it is out of focus.
    backdrop = _soft_backdrop()
    assert sharpness(as_gray(_through_a_lens(backdrop))) < 0.4 * sharpness(as_gray(with_board))
    for i, time in enumerate((0.35, 0.7, 1.4, 2.1)):
        gone = guide.observe(_through_a_lens(backdrop, seed=i + 1), None, time)
        assert gone.board_visible is False and gone.blurred is False
        assert gone.hints[0] == NOT_FOUND and SMEARED not in gone.hints
    # Nor is a frame with no edge in it at all, nor the board itself too far out of focus to be found.
    empty = guide.observe(blank_frame(), None, 3.0)
    assert empty.sharpness == 0.0 and empty.blurred is False and empty.hints[0] == NOT_FOUND
    unfocused = guide.observe(cv2.GaussianBlur(render(FACING), (0, 0), 6.0), None, 3.35)
    assert unfocused.board_visible is False and unfocused.blurred is False and unfocused.hints[0] == NOT_FOUND


def test_a_board_seen_at_a_slant_is_judged_against_views_of_the_size_of_its_unsqueezed_side():
    guide = _guide()
    upright = guide.observe(_through_a_lens(render(FACING)), None, 0.0)
    # Tipped back by 45 degrees the board is squeezed to seven tenths of its height and is as wide as before;
    # its sharpness is still that of the upright view, which a smear along its width halves.
    slanted = render(board_pose(45, 0, 0, (0.0, 0.0, 0.6)))
    sharp = _guide().observe(_through_a_lens(slanted), None, 0.0)
    assert sharp.sharpness == pytest.approx(upright.sharpness, rel=0.1)
    smeared = guide.observe(_through_a_lens(_smeared(slanted, 6), seed=1), None, 1.0)
    assert smeared.corners >= 7 and smeared.blurred is True


def test_corners_that_are_not_neighbours_are_not_judged_for_blur_and_the_operator_is_told_what_helps():
    guide = _guide()
    guide.observe(render(FACING), None, 0.0)
    # One corner of a board mostly out of frame and out of focus: the whole frame far softer than it was a
    # moment ago, and no telling how large the board's squares appear.
    soft = cv2.GaussianBlur(render(ONE_CORNER), (0, 0), 1.0)
    assert sharpness(as_gray(soft)) < 0.4 * sharpness(as_gray(render(FACING)))
    glimpse = guide.observe(soft, None, 0.35)
    assert glimpse.board_visible and glimpse.corners == 1
    assert glimpse.blurred is False and SMEARED not in glimpse.hints and TOO_LITTLE in glimpse.hints
    # Seen sharp it is told the same.
    edge = _guide().observe(render(ONE_CORNER), None, 0.0)
    assert edge.corners == 1 and edge.blurred is False and TOO_LITTLE in edge.hints


def test_sharpness_is_measured_on_the_board_and_not_on_what_surrounds_it():
    frame = render(FACING)
    cluttered = frame.copy()
    # Strong, soft stripes well away from the board: they smear the whole frame's measure, not the board's.
    cluttered[:60] = (127 + 120 * np.sin(np.arange(SIZE[0]) / 3.0)).astype(np.uint8)[None, :, None]
    plain, busy = _guide().observe(frame, None, 0.0), _guide().observe(cluttered, None, 0.0)
    assert busy.sharpness == pytest.approx(plain.sharpness, rel=1e-6)
    assert sharpness(as_gray(cluttered)) < 0.95 * sharpness(as_gray(frame))


# --- ready, and the hints that lead there -----------------------------------------------------------------------


def test_hints_lead_the_operator_to_the_corners_then_the_edges_then_the_rest_of_the_picture():
    guide = _guide(grid=(4, 3), views_needed=3, min_coverage=0.9)
    centre = guide.observe(render(LATTICE[4]), None, 0.0)
    assert centre.coverage["cells"] == [[False, True, True, False]] * 3
    assert centre.coverage["corners"] == dict.fromkeys(
        ("top_left", "top_right", "bottom_left", "bottom_right"), False
    )
    assert centre.coverage["fraction"] == 0.5 and centre.coverage["edge_fraction"] == pytest.approx(4 / 6)
    assert centre.hints[:4] == [
        "Take the board into the top-left, top-right, bottom-left and bottom-right corners of the picture by "
        "moving the camera; it may hang partly out of frame.",
        "Run the board along the left and right edges of the picture by moving the camera.",
        "Sweep the board over the rest of the picture by moving the camera: 50% is covered.",
        "1 of 3 views collected: keep going, tilting the camera and changing its distance to the board between "
        "views.",
    ]
    guide.observe(render(LATTICE[1]), None, 1.0)
    left = guide.observe(render(LATTICE[3]), None, 2.0)
    assert left.views == 3 and left.ready is False
    assert left.hints[:3] == [
        "Take the board into the top-right and bottom-right corners of the picture by moving the camera; it "
        "may hang partly out of frame.",
        "Run the board along the right edge of the picture by moving the camera.",
        "Sweep the board over the rest of the picture by moving the camera: 75% is covered.",
    ]
    assert not any("views collected" in hint for hint in left.hints)
    top_right = guide.observe(render(LATTICE[2]), None, 3.0)
    assert top_right.coverage["corners"]["top_right"] is True
    assert top_right.hints[0] == (
        "Take the board into the bottom-right corner of the picture by moving the camera; it may hang partly "
        "out of frame."
    )


def test_every_hint_about_the_picture_is_worded_for_moving_the_camera_and_none_for_moving_the_board():
    # When the position is solved the board must stand still, so no hint may send the operator to move it.
    guide = _guide(needs_head_motion=True)
    hints = [hint for status in _watch(guide, [LATTICE[4], LATTICE[1], LATTICE[3]]) for hint in status.hints]
    about_the_picture = [hint for hint in hints if "the picture" in hint or "views" in hint]
    assert len(set(about_the_picture)) >= 5
    assert all("camera" in hint for hint in about_the_picture)
    assert not any("tilting the board" in hint or "tilting it" in hint for hint in hints)


def test_the_take_is_ready_once_the_last_corner_of_the_picture_is_in_and_then_only_says_stop():
    guide = _guide(views_needed=9)
    swept = _watch(guide, _sweep())
    corners = _watch(guide, CORNERS, start=20.0)
    assert [status.ready for status in swept + corners] == [False] * 12 + [True]
    # Views, the rest of the picture and the views' own evidence were in before the last frame.
    before = corners[-2]
    assert before.views == 9 and before.evidence["enough"] is True
    assert before.coverage["fraction"] >= 0.8 and before.coverage["edge_fraction"] >= 0.8
    assert before.hints == [
        "Take the board into the bottom-right corner of the picture by moving the camera; it may hang partly "
        "out of frame."
    ]
    assert corners[-1].hints == [STOP] and all(corners[-1].coverage["corners"].values())
    # Whatever the next frame lacks, a ready take stays ready.
    after = guide.observe(blank_frame(), None, 99.0)
    assert after.ready is True and after.hints == [STOP] and after.board_visible is False


def test_a_take_is_not_ready_while_too_few_of_all_cells_are_covered_though_the_rim_is():
    guide = _guide(views_needed=9, min_coverage=0.95)
    status = _watch(guide, _ring())[-1]
    coverage = status.coverage
    # Everything else a ready take needs is in: only the share of all cells is short.
    assert status.views == 12 and status.evidence["enough"] is True and all(coverage["corners"].values())
    assert coverage["edge_fraction"] == 1.0 and coverage["fraction"] == pytest.approx(43 / 48)
    assert status.ready is False
    assert status.hints == ["Sweep the board over the rest of the picture by moving the camera: 90% is covered."]
    # The middle of the picture is all that was missing.
    middle = _watch(guide, [FACING], start=30.0)[-1]
    assert middle.coverage["fraction"] == 1.0 and middle.ready is True and middle.hints == [STOP]


def test_a_take_is_not_ready_while_too_little_of_the_rim_is_covered_though_enough_of_all_cells_is():
    guide = _guide(views_needed=9, min_coverage=0.96)
    status = (_watch(guide, _sweep()) + _watch(guide, CORNERS, start=20.0))[-1]
    coverage = status.coverage
    # Everything else a ready take needs is in: only the share of the rim's cells is short.
    assert status.views == 9 and status.evidence["enough"] is True and all(coverage["corners"].values())
    assert coverage["fraction"] >= 0.96 > coverage["edge_fraction"] == pytest.approx(19 / 20)
    assert status.ready is False
    assert len(status.hints) == 1 and status.hints[0].startswith("Run the board along the ")
    assert status.hints[0].endswith(" edge of the picture by moving the camera.")


def test_enough_views_alone_do_not_make_a_take_ready_while_the_picture_is_uncovered():
    guide = _guide(grid=(4, 3), views_needed=2)
    tipped = [
        board_pose(25 * np.cos(turn), 25 * np.sin(turn), 0, (0.0, 0.0, 0.6)) for turn in (0.0, 1.6, 3.2, 4.8)
    ]
    statuses = _watch(guide, [FACING] + tipped)
    assert statuses[-1].views == 5 and statuses[-1].ready is False
    assert not any("views collected" in hint for hint in statuses[-1].hints)
    assert statuses[-1].hints[0].startswith("Take the board into the top-left, top-right")


def test_a_covered_picture_alone_does_not_make_a_take_ready_while_views_are_short():
    guide = _guide(grid=(4, 3), views_needed=10)
    status = _watch(guide, _sweep())[-1]
    covered = status.coverage
    assert all(covered["corners"].values()) and covered["fraction"] == 1.0 and covered["edge_fraction"] == 1.0
    assert status.evidence["enough"] is True and status.views == 9 and status.ready is False
    assert status.hints == [
        "9 of 10 views collected: keep going, tilting the camera and changing its distance to the board between "
        "views."
    ]


def test_a_picture_swept_with_the_board_always_square_on_is_not_ready_until_the_camera_is_tilted():
    guide = _guide(views_needed=9)
    flat = _watch(guide, _sweep(tilt_deg=0.0)) + _watch(guide, CORNERS, start=20.0)
    status = flat[-1]
    # Views and the grid are all in, which a solve of views that are all alike in tilt is no better for.
    assert status.views == 9 and all(status.coverage["corners"].values())
    assert status.coverage["fraction"] >= 0.8 and status.coverage["edge_fraction"] >= 0.8
    assert status.ready is False
    assert status.evidence["corner_coverage"] >= MARGIN * INTRINSICS_COVERAGE[0]
    assert status.evidence["tilt_spread"] < 0.1 * INTRINSICS_TILT_SPREAD[0] and status.evidence["enough"] is False
    assert status.hints == [
        "Tilt the camera more between views, up, down and to each side: the views counted so far differ in tilt "
        "by 1% of what is needed."
    ]
    tilted = _watch(guide, _sweep(), start=40.0)
    assert tilted[-1].ready is True and tilted[-1].hints == [STOP]


def test_the_views_are_judged_by_the_solves_own_measures_against_its_grades_limits_with_a_margin():
    poses = _sweep()
    statuses = _watch(_guide(), poses)
    views = _views_of(poses)
    reached, tilted = [], []
    for count, status in enumerate(statuses, start=1):
        coverage = corner_coverage(views[:count], SIZE)
        spread = tilt_spread(views[:count])
        assert status.evidence["corner_coverage"] == pytest.approx(coverage)
        assert status.evidence["tilt_spread"] == pytest.approx(spread, rel=1e-3, abs=1e-6)
        reached.append(coverage >= MARGIN * INTRINSICS_COVERAGE[0])
        tilted.append(spread >= MARGIN * INTRINSICS_TILT_SPREAD[0])
        assert status.evidence["enough"] is (reached[-1] and tilted[-1])
    # Each limit is passed along the way, the tilt first, and neither on the first view.
    assert not reached[0] and not tilted[0] and reached[-1] and tilted[-1]
    assert tilted.index(True) < reached.index(True)
    hold = "Move the camera more slowly over the picture: the views counted so far reach "
    tilt = "Tilt the camera more between views, up, down and to each side: the views counted so far differ in "
    for status, far_enough, tilted_enough in zip(statuses, reached, tilted):
        assert any(hint.startswith(hold) for hint in status.hints) is not far_enough
        assert any(hint.startswith(tilt) for hint in status.hints) is not tilted_enough


def test_a_long_take_is_judged_over_as_many_views_as_the_solve_picks_spread_evenly_over_it():
    count = DEFAULT_PICKS + 6
    poses = [sweep_pose(i / count) for i in range(count)]
    status = _watch(_guide(), poses)[-1]
    views = _views_of(poses)
    picked = [views[i] for i in np.linspace(0, count - 1, DEFAULT_PICKS).round().astype(int)]
    assert status.views == count
    assert status.evidence["tilt_spread"] == pytest.approx(tilt_spread(picked), rel=1e-3)
    assert status.evidence["corner_coverage"] == pytest.approx(corner_coverage(picked, SIZE))
    assert tilt_spread(picked) != pytest.approx(tilt_spread(views), rel=1e-3)


def test_cells_covered_by_frames_that_are_not_views_do_not_stand_in_for_views_that_reach_them():
    # Only the whole board counts as a view here, so the board hanging out of frame covers cells without one.
    guide = _guide(grid=(4, 3), views_needed=4, good_corners=30)
    tipped = [
        board_pose(25 * np.cos(turn), 25 * np.sin(turn), 0, (0.0, 0.0, 0.6)) for turn in (0.0, 1.6, 3.2, 4.8)
    ]
    status = (_watch(guide, [FACING] + tipped) + _watch(guide, LATTICE, start=10.0))[-1]
    covered = status.coverage
    assert all(covered["corners"].values()) and covered["fraction"] == 1.0 and covered["edge_fraction"] == 1.0
    assert status.views >= 4 and status.evidence["tilt_spread"] >= MARGIN * INTRINSICS_TILT_SPREAD[0]
    assert status.evidence["corner_coverage"] < MARGIN * INTRINSICS_COVERAGE[0]
    assert status.evidence["enough"] is False and status.ready is False
    reach = round(100 * status.evidence["corner_coverage"] / (MARGIN * INTRINSICS_COVERAGE[0]))
    assert status.hints == [
        "Move the camera more slowly over the picture: the views counted so far reach "
        f"{reach}% of what is needed of it."
    ]


@pytest.mark.parametrize("limit", ["INTRINSICS_VIEWS", "EXTRINSICS_VIEWS"])
def test_the_views_asked_for_are_as_many_as_the_solve_picks_and_never_fewer_than_its_grade_wants(
    monkeypatch, limit
):
    assert _guide().observe(blank_frame(), None, 0.0).views_needed == DEFAULT_PICKS
    assert DEFAULT_PICKS >= max(guidance.INTRINSICS_VIEWS[PINHOLE][0], guidance.EXTRINSICS_VIEWS[0])
    more = (DEFAULT_PICKS + 5, 8)
    monkeypatch.setattr(guidance, limit, {PINHOLE: more, FISHEYE: more} if limit == "INTRINSICS_VIEWS" else more)
    assert _guide().observe(blank_frame(), None, 0.0).views_needed == DEFAULT_PICKS + 5
    # The number is the caller's to give: what it gives is what is asked.
    assert _guide(views_needed=3).observe(blank_frame(), None, 0.0).views_needed == 3


def test_a_take_that_does_not_solve_intrinsics_needs_no_coverage_and_no_variety_of_views():
    guide = _guide(needs_coverage=False, views_needed=2)
    first = guide.observe(render(FACING), None, 0.0)
    assert first.ready is False and first.evidence is None
    assert first.hints == [
        "1 of 2 views collected: keep going, tilting the camera and changing its distance to the board between "
        "views."
    ]
    second = guide.observe(render(board_pose(0, 0, 0, (0.05, 0.0, 0.6))), None, 1.0)
    assert second.ready is True and second.hints == [STOP] and second.coverage["fraction"] < 0.8
    assert second.evidence is None


# --- head motion ------------------------------------------------------------------------------------------------


#: What the guide asks of each figure of the head's motion: the solve's floors and its grade's limit, with the
#: margin.
ASKED = {
    "position_spread_m": MARGIN * MIN_HEAD_POSITION_STD_M,
    "rotation_deg": MARGIN * math.degrees(2.0 * math.asin(MIN_HEAD_ROTATION_FROBENIUS / (2.0 * math.sqrt(2.0)))),
    "turn_spread_deg": [MARGIN * MIN_HEAD_TURN_DEG, MARGIN * MIN_HEAD_SECOND_TURN_DEG],
    "uncertainty_per_wander": EXTRINSICS_UNCERTAINTY_M[0] / EXTRINSICS_SPREAD_M[0] / MARGIN,
}


#: Every key of the guide's record that the page reads to draw its figures (``CalibrationRecorder.tsx``), by
#: path. The page takes the record as it comes and guards each read, so a key renamed or dropped here would not
#: fail there: the figure would only stop being drawn. Change this list with the page.
PAGE_READS = [
    "ready",
    "hints",
    "views",
    "views_needed",
    "corners",
    "board_corners",
    "evidence.corner_coverage",
    "evidence.tilt_spread",
    "evidence.enough",
    "evidence.asked.corner_coverage",
    "evidence.asked.tilt_spread",
    "coverage.fraction",
    "coverage.edge_fraction",
    "coverage.corners",
    "coverage.corner_reach",
    "coverage.density.counts",
    "coverage.density.fraction_twice",
    "coverage.asked.fraction",
    "coverage.asked.edge_fraction",
    "coverage.asked.corners",
    "coverage.asked.corner_reach",
    "head.tracking",
    "head.position_spread_m",
    "head.rotation_deg",
    "head.turn_spread_deg",
    "head.uncertainty_per_wander",
    "head.enough",
    "head.asked.position_spread_m",
    "head.asked.rotation_deg",
    "head.asked.turn_spread_deg",
    "head.asked.uncertainty_per_wander",
    "head.health.state",
    "head.health.mm_per_degree",
    "head.health.lost_below_mm_per_degree",
    "head.health.window_s",
    "head.health.dense",
    "head.health.lost_seconds_ago",
    "head.health.losses",
    "head.health.stretches",
    "head.health.sound_seconds",
    "head.health.sound_seconds_wanted",
]


def test_the_guide_record_holds_every_key_the_page_reads():
    """A take that solves the lens and the position sends every figure the page draws, under these names."""
    record = _guide(needs_head_motion=True).observe(render(FACING), _worn(), 0.0).to_record()
    missing = []
    for path in PAGE_READS:
        held = record
        for key in path.split("."):
            if not isinstance(held, dict) or key not in held:
                missing.append(path)
                break
            held = held[key]
    assert missing == []
    # The corners are named alike wherever the page looks one up.
    coverage = record["coverage"]
    assert list(coverage["corners"]) == list(coverage["corner_reach"]) == list(coverage["asked"]["corners"])


def test_head_motion_is_reported_and_needed_when_the_take_solves_extrinsics():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    frame = render(FACING)
    waiting = guide.observe(frame, None, 0.0)
    assert waiting.head == {
        "tracking": False,
        "position_spread_m": 0.0,
        "rotation_deg": 0.0,
        "turn_spread_deg": [0.0, 0.0],
        "uncertainty_per_wander": None,
        "enough": False,
        "asked": ASKED,
        "health": {
            "state": "no_pose",
            "mm_per_degree": None,
            "window_s": 2.0,
            "lost_seconds_ago": None,
            "losses": 0,
            # One head pose comes with each picture: only a position that stands still is told from those.
            "dense": False,
            "lost_below_mm_per_degree": 0.25,
            "stretches": 1,
            "sound_seconds": 0.0,
            "sound_seconds_wanted": 1.5,
        },
    }
    # The keys the page already reads come first, in the order they had.
    assert list(waiting.head)[:6] == [
        "tracking",
        "position_spread_m",
        "rotation_deg",
        "turn_spread_deg",
        "uncertainty_per_wander",
        "enough",
    ]
    assert ASKED["rotation_deg"] == pytest.approx(30.5, abs=0.1) and ASKED["position_spread_m"] == pytest.approx(
        0.045
    )
    assert waiting.ready is False and waiting.views == 1
    assert waiting.hints == [HEAD_TRACKING_HINT, _sound_hint(0, 2), MOVE_MORE, TURN_MORE]
    still = guide.observe(frame, _worn(), 1.0)
    assert still.head == {**waiting.head, "tracking": True, "health": {**waiting.head["health"], "state": "still"}}
    assert still.hints == waiting.hints[1:]
    # Moved far enough but not yet turned.
    moved = guide.observe(frame, _worn(x=0.3), 2.0)
    assert (
        moved.head["position_spread_m"] == pytest.approx(np.std([0.0, 0.3])) and moved.head["rotation_deg"] == 0.0
    )
    assert moved.head["health"]["sound_seconds"] == 1.0 and moved.head["health"]["state"] == "still"
    assert moved.hints == [_sound_hint(1, 2), TURN_MORE] and moved.ready is False
    # Turned far, but about one axis: the camera's place along that axis stays unsolved.
    for time, yaw in enumerate((40.0, -40.0, 30.0, -30.0, 20.0, -20.0), start=3):
        turned = guide.observe(frame, _worn(x=0.3, yaw_deg=yaw), float(time))
    assert turned.head["rotation_deg"] == pytest.approx(40.0)
    most, second = turned.head["turn_spread_deg"]
    assert most > 20.0 and second == pytest.approx(0.0, abs=1e-6) and turned.head["uncertainty_per_wander"] is None
    assert turned.head["enough"] is False and turned.hints == [SECOND_AXIS] and turned.ready is False
    assert turned.head["health"]["state"] == "tracked" and turned.head["health"]["sound_seconds"] == 7.0
    # Looking round the board about every axis is what pins it.
    around = _follow(guide, _looking_around(24), frame, start=10.0)[-1]
    assert around.head["uncertainty_per_wander"] < 1.0 / MARGIN == ASKED["uncertainty_per_wander"]
    assert around.head["enough"] is True and around.ready is True and around.hints == [STOP]
    assert around.head["health"]["losses"] == 0 and around.head["health"]["lost_seconds_ago"] is None
    assert json.loads(json.dumps(around.to_record())) == around.to_record()


def test_what_is_asked_of_the_head_follows_the_solves_floors(monkeypatch):
    monkeypatch.setattr(guidance, "MIN_HEAD_POSITION_STD_M", 0.1)
    monkeypatch.setattr(guidance, "MIN_HEAD_TURN_DEG", 4.0)
    monkeypatch.setattr(guidance, "MIN_HEAD_SECOND_TURN_DEG", 3.0)
    monkeypatch.setattr(guidance, "EXTRINSICS_UNCERTAINTY_M", (0.002, 0.01))
    asked = _guide(needs_head_motion=True).observe(blank_frame(), None, 0.0).head["asked"]
    assert asked == {
        **ASKED,
        "position_spread_m": pytest.approx(0.15),
        "turn_spread_deg": [6.0, 4.5],
        "uncertainty_per_wander": pytest.approx(0.002 / EXTRINSICS_SPREAD_M[0] / MARGIN),
    }


# --- how the head tracking itself is doing ----------------------------------------------------------------------


def test_the_seconds_of_sound_tracking_wanted_hold_the_views_the_grade_wants_or_the_takes_own_if_fewer():
    def wanted(**options):
        guide = _guide(needs_head_motion=True, **options)
        return guide.observe(blank_frame(), None, 0.0).head["health"]["sound_seconds_wanted"]

    assert wanted() == MARGIN * EXTRINSICS_VIEWS[0] * 1.0 == 22.5
    assert wanted(min_view_gap_s=0.5) == 11.25 and wanted(views_needed=4) == 6.0
    assert wanted(views_needed=40) == 22.5


def test_how_the_heads_position_follows_its_turning_is_reported_over_the_last_two_seconds():
    guide = _guide(needs_head_motion=True)
    frame = render(FACING)
    poses = _glancing(30)
    times = [i / 3.0 for i in range(30)]
    statuses = [guide.observe(frame, pose, time) for pose, time in zip(poses, times)]
    health = statuses[-1].head["health"]
    lately = [i for i, time in enumerate(times) if time >= times[-1] - 2.0]
    per_degree = head_motion_per_degree(
        [times[i] for i in lately], np.stack([poses[i] for i in lately]), longest_step_s=1.0
    )
    assert health["state"] == "tracked" and health["window_s"] == 2.0 and len(lately) == 7
    assert health["mm_per_degree"] == pytest.approx(1000.0 * per_degree)
    # From one picture's pose to the next, a headset 13 cm from the neck it turns about moves 1.5 mm and more
    # for each degree: the figure of the pictures' poses, which is not the one a lost position is told by.
    assert 1.5 < health["mm_per_degree"] < 3.0 and health["dense"] is False
    assert health["losses"] == 0 and health["lost_seconds_ago"] is None
    assert health["sound_seconds"] == pytest.approx(times[-1])
    # A head that then holds still turned too little lately for anything to be told by.
    resting = [guide.observe(frame, poses[-1], times[-1] + (i + 1) / 3.0) for i in range(8)]
    assert resting[-1].head["health"]["state"] == "still" and resting[-1].head["health"]["mm_per_degree"] is None
    assert resting[-1].head["health"]["sound_seconds"] == pytest.approx(times[-1] + 8 / 3.0)
    # And a frame that comes without a head pose says so, with the figures of the poses that did come.
    without = guide.observe(frame, None, times[-1] + 3.0)
    assert without.head["health"] == {**resting[-1].head["health"], "state": "no_pose"}


def test_given_one_pose_a_picture_the_guide_tells_a_position_that_stands_still_and_what_it_cost():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1, min_view_gap_s=20.0)
    frame = render(FACING)
    step = 0.25
    looks = _glancing(100)
    # Twenty poses of sound tracking; then the position stops where it was while the head goes on turning.
    sound = [guide.observe(frame, pose, step * i) for i, pose in enumerate(looks[:20])]
    assert sound[-1].head["health"]["state"] == "tracked" and sound[-1].head["health"]["losses"] == 0
    assert sound[-1].head["health"]["sound_seconds"] == pytest.approx(19 * step)
    stuck = [guide.observe(frame, pose, step * (20 + i)) for i, pose in enumerate(_stuck(looks[20:40], looks[19]))]
    states = [status.head["health"]["state"] for status in stuck]
    # Told once the two seconds up to now are all but standing still, and from then on.
    told_from = states.index("lost")
    assert 4 <= told_from <= 8 and set(states[:told_from]) == {"tracked"} and set(states[told_from:]) == {"lost"}
    told = stuck[-1]
    assert told.head["tracking"] is True and told.hints[0] == LOST
    assert told.head["health"]["losses"] == 1 and told.head["health"]["lost_seconds_ago"] == 0.0
    assert told.head["health"]["mm_per_degree"] == pytest.approx(0.0, abs=1e-9)
    # What was sound ends a moment before the position stopped: the loss is told to within a window's step.
    assert 4.0 <= told.head["health"]["sound_seconds"] <= 19 * step
    assert told.hints[:3] == [LOST, _sound_hint(4, 30, lost_ago="now"), MOVE_MORE]
    assert told.ready is False and told.head["enough"] is False
    # Found again 10 cm from where it should be. One pose a picture shows no leap, so the take is not split.
    found = [pose.copy() for pose in looks[40:]]
    for pose in found:
        pose[0, 3] += 0.10
    again = [guide.observe(frame, pose, step * (40 + i)) for i, pose in enumerate(found)]
    assert again[0].head["health"]["state"] == "tracked" and LOST not in again[0].hints
    assert again[0].head["health"]["losses"] == 1 and again[0].head["health"]["stretches"] == 1
    assert again[0].head["health"]["lost_seconds_ago"] == pytest.approx(0.05)
    last = again[-1]
    # The sound seconds before the loss and after it count together; the loss itself does not.
    assert last.head["health"]["sound_seconds"] == pytest.approx(18.75) and last.head["health"]["losses"] == 1
    assert last.hints[0] == _sound_hint(18, 30, lost_ago=15)
    assert json.loads(json.dumps(last.to_record())) == last.to_record()


def test_given_every_head_pose_that_arrived_the_guide_reads_the_figure_a_lost_position_is_told_by():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    times, poses = worn_head_track(20.0, 90.0)
    statuses = _given_every_pose(guide, times, poses, render(FACING))
    health = statuses[-1].head["health"]
    assert health["dense"] is True and health["lost_below_mm_per_degree"] == 2.0 and health["window_s"] == 2.0
    lately = times >= times[-1] - 2.0
    assert health["mm_per_degree"] == pytest.approx(1000.0 * head_motion_per_degree(times[lately], poses[lately]))
    assert health["state"] == "tracked" and health["losses"] == 0 and health["stretches"] == 1
    assert {status.head["health"]["state"] for status in statuses} == {"tracked"}
    # The seconds of sound tracking run from the first picture to the last.
    assert health["sound_seconds"] == pytest.approx(times[-1] - times[29])
    # The pose that came with each picture is still what the head's motion is measured over.
    pictured = poses[29::30]
    assert statuses[-1].head["position_spread_m"] == pytest.approx(pictured[:, :3, 3].std(axis=0).max())
    # Only the last seconds of the poses are held, however long the take.
    assert len(guide._reader._times) <= 2.6 * 90
    assert json.loads(json.dumps(statuses[-1].to_record())) == statuses[-1].to_record()


def test_a_position_that_creeps_along_with_the_turning_is_told_from_every_pose_and_not_from_one_a_picture():
    frame = render(FACING)
    times, poses = worn_head_track(30.0, 90.0)
    # From 10 s to 16 s the turning alone carries the position; then it leaps back to where it should be.
    lost = carried_track(times, poses, 10.0, 6.0)
    options = {"needs_head_motion": True, "needs_coverage": False, "views_needed": 1, "min_view_gap_s": 20.0}
    dense = _given_every_pose(_guide(**options), times, lost, frame)
    coarse = [_guide(**options)]
    coarse = [coarse[0].observe(frame, lost[last], float(times[last])) for last in range(29, len(times), 30)]
    at = times[29::30]
    states = [status.head["health"]["state"] for status in dense]
    # Told once the two seconds up to now are mostly lost, and for as long as it lasts.
    told_from = states.index("lost")
    assert 11.0 < at[told_from] < 12.5 and set(states[:told_from]) == {"tracked"}
    during = (at > 12.5) & (at < 15.5)
    assert {state for state, lost_then in zip(states, during) if lost_then} == {"lost"}
    figures = np.array([status.head["health"]["mm_per_degree"] for status in dense])
    assert (figures[during] > 0.8).all() and (figures[during] < 1.0).all()
    assert dense[told_from].hints[0] == LOST and dense[told_from].head["health"]["losses"] == 1
    assert dense[told_from].head["health"]["lost_seconds_ago"] == 0.0
    # The same pictures with the pose of each alone: the figure is as low, and is not one to call a loss by.
    coarse_figures = np.array([status.head["health"]["mm_per_degree"] for status in coarse])
    assert (coarse_figures[during] > 0.8).all() and (coarse_figures[during] < 1.0).all()
    assert {status.head["health"]["state"] for status in coarse} <= {"still", "tracked"}
    assert all(LOST not in status.hints and status.head["health"]["losses"] == 0 for status in coarse)
    assert coarse[-1].head["health"]["sound_seconds"] > 29.0
    # Found again with a leap, the tracking is in two stretches, and the longer one is what counts.
    last = dense[-1].head["health"]
    assert last["state"] == "tracked" and last["losses"] == 1 and last["stretches"] == 2
    assert 12.0 < last["lost_seconds_ago"] < 14.0 and 12.0 < last["sound_seconds"] < 13.5
    assert dense[-1].hints[0] == _sound_hint(
        math.floor(last["sound_seconds"]), 30, lost_ago=round(last["lost_seconds_ago"]), split=True
    )
    # The head's motion is counted over that stretch: the pictures after the leap.
    kept = at > at[-1] - last["sound_seconds"] - 1e-6
    assert dense[-1].head["position_spread_m"] == pytest.approx(lost[29::30][kept][:, :3, 3].std(axis=0).max())


def test_a_position_found_again_without_a_leap_costs_the_seconds_it_was_lost_and_no_more():
    times, poses = worn_head_track(30.0, 90.0)
    lost = carried_track(times, poses, 10.0, 6.0, then="on")
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1, min_view_gap_s=20.0)
    statuses = _given_every_pose(guide, times, lost, render(FACING))
    last = statuses[-1].head["health"]
    assert last["losses"] == 1 and last["stretches"] == 1 and last["state"] == "tracked"
    # What lies before the loss and what lies after it count together.
    assert 20.0 < last["sound_seconds"] < 23.0
    assert statuses[-1].hints[0] == _sound_hint(
        math.floor(last["sound_seconds"]), 30, lost_ago=round(last["lost_seconds_ago"])
    )


def test_the_guide_reads_its_head_track_from_the_poses_handed_over_once_they_are():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    frame = render(FACING)
    times, poses = worn_head_track(12.0, 90.0)
    # Pictures with their own pose alone, at first.
    alone = [guide.observe(frame, poses[last], float(times[last])) for last in range(29, 330, 30)]
    assert alone[-1].head["health"]["dense"] is False and alone[-1].head["position_spread_m"] > 0.0
    assert alone[-1].head["health"]["sound_seconds"] == pytest.approx(times[329] - times[29])
    # Handed every pose, the guide starts its reading again: what it had was held to other limits.
    first = guide.observe(
        frame, poses[359], float(times[359]), head_track=list(zip(times[330:360], poses[330:360]))
    )
    assert first.head["health"]["dense"] is True and first.head["health"]["lost_below_mm_per_degree"] == 2.0
    assert first.head["position_spread_m"] == 0.0 and first.head["health"]["sound_seconds"] == 0.0
    held = len(guide._reader._times)
    assert held == 30
    # None arrived since the last picture; a picture that comes without the poses adds none of its own;
    # and what is no pose, or goes back in time, is left out.
    guide.observe(frame, poses[389], float(times[389]), head_track=[])
    guide.observe(frame, poses[419], float(times[419]))
    broken, flat = poses[420].copy(), poses[421].copy()
    broken[0, 3] = np.nan
    flat[:3, :3] = 0.0
    odd = [(times[420], broken), (times[421], flat), (times[100], poses[100]), (times[422], None)]
    guide.observe(frame, poses[449], float(times[449]), head_track=odd)
    assert len(guide._reader._times) == held
    more = guide.observe(
        frame, poses[479], float(times[479]), head_track=list(zip(times[450:480], poses[450:480]))
    )
    assert len(guide._reader._times) == held + 30 and more.head["health"]["dense"] is True


def test_three_minutes_of_every_head_pose_cost_no_more_to_read_than_the_last_seconds_of_them():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    times, poses = worn_head_track(180.0, 90.0)
    statuses = _given_every_pose(guide, times, poses, blank_frame())
    assert len(statuses) == 540 and statuses[-1].head["health"]["state"] == "tracked"
    assert len(guide._reader._times) <= 2.6 * 90 and len(guide._reader.readings) > 700
    assert statuses[-1].head["health"]["losses"] == 0


def test_seconds_of_sound_tracking_count_only_with_the_board_in_view_and_a_long_wait_for_little():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    looks = _glancing(12)

    def seconds(status):
        return status.head["health"]["sound_seconds"]

    # No board in view: the head is tracked, and nothing the position could be solved from goes by.
    assert seconds(_follow(guide, looks[:4], blank_frame(), step=0.5)[-1]) == 0.0
    # Nor in frames that are not to be counted.
    assert seconds(guide.observe(render(FACING), looks[4], 2.0, counts=False)) == 0.0
    # With the board in view each wait counts, up to the pose that came with it.
    shown = _follow(guide, looks[5:8], render(FACING), start=2.5, step=0.5)
    assert [seconds(status) for status in shown] == [0.5, 1.0, 1.5]
    # A pose that comes a minute later was not watched for a minute.
    assert seconds(guide.observe(render(FACING), looks[8], 63.5)) == 3.5
    # A pose given for a moment no later than the last one is left out of the track.
    assert (
        guide.observe(render(FACING), looks[9], 63.5).head == guide.observe(render(FACING), looks[10], 60.0).head
    )


def test_a_take_with_its_views_in_is_not_ready_before_the_sound_tracking_is_long_enough_and_says_so():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=2, min_view_gap_s=1.0)
    frame = render(FACING)
    poses = _looking_around(24)
    # Everything asked of the head's motion, in 2.3 seconds: the stretch is too short to hold three views.
    quick = _follow(guide, poses, frame, step=0.1)[-1]
    assert quick.views == 1 and quick.head["health"]["sound_seconds"] == pytest.approx(2.3)
    assert quick.head["health"]["sound_seconds_wanted"] == 3.0 and quick.head["enough"] is False
    # While views are short their count says to keep going, and the seconds are not said as well.
    assert quick.hints == [SAME_VIEW, f"1 of 2 views collected: {KEEP_GOING_STANDING}"]
    second = guide.observe(render(TILTED), poses[0], 2.5)
    assert second.views == 2 and second.ready is False
    assert second.hints == [_sound_hint(2, 3)]
    done = guide.observe(render(TILTED), poses[1], 3.1)
    assert done.head["health"]["sound_seconds"] == pytest.approx(3.1)
    assert done.head["enough"] is True and done.ready is True and done.hints == [STOP]


def test_head_motion_is_measured_as_the_solve_measures_it_over_the_poses_that_came_with_the_board():
    guide = _guide(needs_head_motion=True)
    poses = _looking_around(12)
    status = _follow(guide, poses, render(FACING))[-1]
    stacked = np.stack(poses)
    assert status.head["tracking"] is True
    assert status.head["position_spread_m"] == pytest.approx(stacked[:, :3, 3].std(axis=0).max())
    turns = [np.degrees(Rotation.from_matrix(poses[0][:3, :3].T @ pose[:3, :3]).magnitude()) for pose in poses]
    assert status.head["rotation_deg"] == pytest.approx(max(turns))
    # Turning back towards the first pose does not shrink what was reached.
    assert turns[-1] < max(turns)
    assert status.head["turn_spread_deg"] == pytest.approx(list(head_turn_spread_deg(stacked)[:2]))
    assert status.head["uncertainty_per_wander"] == pytest.approx(position_uncertainty_m(1.0, stacked))


def test_a_long_takes_head_turning_is_judged_over_as_many_poses_as_the_solve_picks_views():
    guide = _guide(needs_head_motion=True)
    count = DEFAULT_PICKS + 9
    poses = _looking_around(count)
    status = _follow(guide, poses, render(FACING), step=0.35)[-1]
    picked = np.stack([poses[i] for i in np.linspace(0, count - 1, DEFAULT_PICKS).round().astype(int)])
    assert status.head["uncertainty_per_wander"] == pytest.approx(position_uncertainty_m(1.0, picked))
    assert status.head["turn_spread_deg"] == pytest.approx(list(head_turn_spread_deg(picked)[:2]))
    # More poses pin the position tighter, which is why the count is the solve's and not the guide's own.
    assert position_uncertainty_m(1.0, np.stack(poses)) < 0.95 * status.head["uncertainty_per_wander"]
    # Moving and the largest turn are judged over every pose, as the solve judges them over the whole take.
    assert status.head["position_spread_m"] == pytest.approx(np.stack(poses)[:, :3, 3].std(axis=0).max())


def test_head_motion_made_before_the_board_is_seen_does_not_count():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    # The walk up to the board: a head that moves and turns every way, and no board in the picture.
    approach = _follow(guide, _looking_around(16), blank_frame())[-1]
    assert approach.head["tracking"] is True and approach.head["enough"] is False
    assert approach.head["position_spread_m"] == 0.0 and approach.head["rotation_deg"] == 0.0
    assert approach.hints == [NOT_FOUND, f"0 of 1 views collected: {KEEP_GOING_STANDING}", MOVE_MORE, TURN_MORE]
    assert approach.head["health"]["state"] == "tracked" and approach.head["health"]["sound_seconds"] == 0.0
    # Nor while too little of the board shows for the solve to pair a view with the pose.
    glimpsed = _follow(guide, _looking_around(16), render(CORNERED), start=20.0)[-1]
    assert glimpsed.head["position_spread_m"] == 0.0 and glimpsed.head["rotation_deg"] == 0.0
    # Then the head held still in front of the board: a view, and a take that is not ready.
    looking = _follow(guide, [_head()] * 6, render(FACING), start=40.0)[-1]
    assert looking.views == 1 and looking.head["position_spread_m"] == pytest.approx(0.0, abs=1e-9)
    assert looking.ready is False and looking.hints == [MOVE_MORE, TURN_MORE]
    # The same motion with the board in view is what counts.
    around = _follow(guide, _looking_around(16), render(FACING), start=50.0)[-1]
    assert around.head["enough"] is True and around.ready is True


@pytest.mark.parametrize(
    "reach_m, yaw_deg, pitch_deg, enough, hints",
    [
        # Twenty-four poses round the board: stepping aside, turning left and right, nodding.
        (0.12, 40.0, 35.0, True, []),
        # Stepping aside far enough for the solve's own floor, and not by the margin the guide asks over it.
        (0.05, 40.0, 35.0, False, [MOVE_MORE]),
        # Hardly turning at all.
        (0.12, 8.0, 6.0, False, [TURN_MORE]),
        # Turning far one way and barely the other: mostly about one axis.
        (0.12, 40.0, 6.0, False, [SECOND_AXIS]),
        # Turning evenly, and too little to pin the position.
        (0.12, 24.0, 22.0, False, [TURN_MORE]),
    ],
)
def test_the_head_must_move_and_turn_about_two_axes_comfortably_more_than_the_solve_insists_on(
    reach_m, yaw_deg, pitch_deg, enough, hints
):
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    poses = _looking_around(24, reach_m=reach_m, yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=0.0)
    status = _follow(guide, poses, render(FACING))[-1]
    assert status.head["enough"] is enough and status.ready is enough
    assert status.hints == (hints or [STOP])
    # What the guide asks is the solve's own limit and a margin more, measure by measure.
    stacked = np.stack(poses)
    moved = bool(stacked[:, :3, 3].std(axis=0).max() >= MARGIN * MIN_HEAD_POSITION_STD_M)
    allowed = EXTRINSICS_UNCERTAINTY_M[0] / EXTRINSICS_SPREAD_M[0]
    pinned = bool(
        position_uncertainty_m(1.0, stacked) <= allowed / MARGIN
        and head_turn_spread_deg(stacked)[1] >= MARGIN * MIN_HEAD_SECOND_TURN_DEG
    )
    assert moved is (MOVE_MORE not in status.hints)
    assert pinned is (SECOND_AXIS not in status.hints and TURN_MORE not in status.hints)


def test_a_head_that_turned_a_little_about_one_axis_is_told_to_turn_more_before_anything_about_axes():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    poses = [_head(x=0.1 * (i % 2), yaw_deg=yaw) for i, yaw in enumerate((0, 10, -10, 8, -8, 10, -10, 6, -6))]
    status = _follow(guide, poses, render(FACING))[-1]
    most, second = status.head["turn_spread_deg"]
    # All of it about one axis, and far too little of it: turning more comes first.
    assert most > MARGIN * MIN_HEAD_TURN_DEG and second == pytest.approx(0.0, abs=1e-6)
    assert status.head["rotation_deg"] == pytest.approx(10.0) and status.hints == [TURN_MORE]


def test_one_stray_pose_turned_far_does_not_pass_for_a_head_that_turned():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    poses = [_head(x=0.1 * (i % 2), yaw_deg=float((i + 1) % 3 - 1)) for i in range(60)]
    poses[1] = _head(yaw_deg=35.0)
    status = _follow(guide, poses, render(FACING), step=0.35)[-1]
    # The largest turn from the first pose is past what the guide asks, on the strength of one pose; over
    # the poses a solve would pick, the head turned by a degree.
    assert status.head["rotation_deg"] == pytest.approx(35.0)
    assert status.head["turn_spread_deg"][0] < MIN_HEAD_TURN_DEG
    assert status.head["enough"] is False and status.hints == [TURN_MORE]


@pytest.mark.parametrize(
    "limit, stricter, hints",
    [
        ("MIN_HEAD_POSITION_STD_M", 0.2, [MOVE_MORE]),
        ("MIN_HEAD_ROTATION_FROBENIUS", 1.9, [TURN_MORE]),
        ("MIN_HEAD_TURN_DEG", 40.0, [TURN_MORE]),
        ("MIN_HEAD_SECOND_TURN_DEG", 30.0, [TURN_MORE]),
        ("EXTRINSICS_UNCERTAINTY_M", (0.001, 0.002), [TURN_MORE]),
    ],
)
def test_what_the_guide_asks_of_the_head_is_read_from_the_solves_own_limits(monkeypatch, limit, stricter, hints):
    frame, poses = render(FACING), _looking_around(24)
    options = {"needs_head_motion": True, "needs_coverage": False, "views_needed": 1}
    assert _follow(_guide(**options), poses, frame)[-1].hints == [STOP]
    # Were the solve to ask more, the guide would ask more with it.
    monkeypatch.setattr(guidance, limit, stricter)
    status = _follow(_guide(**options), poses, frame)[-1]
    assert status.head["enough"] is False and status.ready is False and status.hints == hints


@pytest.mark.parametrize(
    "limit, stricter, hint",
    [
        ("INTRINSICS_COVERAGE", (0.9, 0.5), "Move the camera more slowly over the picture: "),
        ("INTRINSICS_TILT_SPREAD", (0.2, 0.1), "Tilt the camera more between views, up, down and to each side: "),
    ],
)
def test_what_the_guide_asks_of_the_views_is_read_from_the_grades_own_limits(monkeypatch, limit, stricter, hint):
    options = {"grid": (4, 3), "views_needed": 9}
    assert _watch(_guide(**options), _sweep())[-1].hints == [STOP]
    monkeypatch.setattr(guidance, limit, stricter)
    status = _watch(_guide(**options), _sweep())[-1]
    assert status.evidence["enough"] is False and status.ready is False
    assert len(status.hints) == 1 and status.hints[0].startswith(hint)


def test_a_frame_covers_the_picture_only_when_it_is_a_view_the_models_solver_can_use(monkeypatch):
    assert guidance.usable_for is usable_for
    seen = _guide().observe(render(CORNERED), None, 0.0)
    assert seen.coverage["corners"]["top_left"] is True and seen.coverage["corner_reach"]["top_left"] > 0.7
    asked = []

    def unusable(view, model):
        asked.append((view.corners, model))
        return False

    monkeypatch.setattr(guidance, "usable_for", unusable)
    status = _guide().observe(render(CORNERED), None, 0.0)
    assert status.corners == 6 and status.coverage["fraction"] == 0.0 and asked == [(6, PINHOLE)]
    assert not any(status.coverage["corner_reach"].values()) and status.views == 0
    _fisheye_guide().observe(render(CORNERED), None, 0.0)
    assert asked[-1] == (6, FISHEYE)


def test_a_head_pose_with_holes_in_it_or_no_rotation_counts_as_no_pose_and_leaves_the_motion_unchanged():
    guide = _guide(needs_head_motion=True)
    frame = render(FACING)
    guide.observe(frame, _head(), 0.0)
    before = guide.observe(frame, _head(x=0.2, yaw_deg=30.0), 1.0)
    broken = _head(x=9.0)
    broken[0, 3] = np.nan
    lost = guide.observe(frame, broken, 2.0)
    assert before.head["health"]["state"] == "tracked"
    assert lost.head == {**before.head, "tracking": False, "health": {**before.head["health"], "state": "no_pose"}}
    assert lost.hints[0] == HEAD_TRACKING_HINT
    # A pose whose turn is all zeros is no rotation the solve could read either.
    flat = _head(x=9.0)
    flat[:3, :3] = 0.0
    assert guide.observe(frame, flat, 2.0).head == lost.head


def test_a_ready_take_that_needs_head_motion_stays_ready_while_the_operator_stands_still():
    guide = _guide(needs_head_motion=True, needs_coverage=False, views_needed=1)
    frame = render(FACING)
    # Just enough stepping aside: the spread of the head's position is barely what the guide asks for.
    poses = _looking_around(24, reach_m=0.07)
    ready = _follow(guide, poses, frame, step=0.35)[-1]
    asked = MARGIN * MIN_HEAD_POSITION_STD_M
    assert ready.ready is True and ready.hints == [STOP]
    assert asked <= ready.head["position_spread_m"] < 1.1 * asked
    # Reaching for Stop, and well beyond: the head rests where it is, and every measure of its motion
    # shrinks, to well under what the guide asked for and still over what the solve stops at.
    resting = _follow(guide, [poses[-1]] * 36, frame, start=10.0, step=0.35)
    assert all(status.ready and status.head["enough"] and status.hints == [STOP] for status in resting)
    assert MIN_HEAD_POSITION_STD_M <= resting[-1].head["position_spread_m"] < 0.75 * asked
    assert resting[-1].head["uncertainty_per_wander"] > ready.head["uncertainty_per_wander"]
    # Resting for far longer than the head moved leaves a take the solve itself would grade down, and the
    # guide says so again.
    long_after = _follow(guide, [poses[-1]] * 90, frame, start=30.0, step=0.35)[-1]
    assert long_after.head["position_spread_m"] < MIN_HEAD_POSITION_STD_M
    assert long_after.head["enough"] is False and long_after.ready is False
    assert MOVE_MORE in long_after.hints


# --- the preview ------------------------------------------------------------------------------------------------


def test_the_preview_tints_covered_cells_and_draws_the_corners_on_a_copy():
    guide = _guide()
    frame = render(LATTICE[3])
    status = guide.observe(frame, None, 0.0)
    untouched = frame.copy()
    preview = annotate(frame, status)
    assert np.array_equal(frame, untouched) and preview.shape == frame.shape and preview.dtype == np.uint8
    cells = np.asarray(status.coverage["cells"])
    changed = np.any(preview != frame, axis=-1)
    for row, column in np.ndindex(cells.shape):
        cell = changed[row * 80 : (row + 1) * 80, column * 80 : (column + 1) * 80]
        # A covered cell is tinted all over; an uncovered one is left exactly as it was.
        assert cell.mean() > 0.9 if cells[row, column] else not cell.any()
    x, y = np.round(status.corner_points[0]).astype(int)
    assert tuple(preview[y, x]) == (0, 255, 0)
    # The background was mid-gray; the tint pulls it towards green without hiding it.
    tinted = preview[np.asarray(cells.nonzero()).T[0][0] * 80 + 2, np.asarray(cells.nonzero()).T[0][1] * 80 + 2]
    assert tinted[1] > tinted[0] and tinted[1] > tinted[2] and tinted[1] < 200


def test_the_preview_can_be_drawn_on_a_smaller_frame_than_the_image():
    status = _guide().observe(render(FACING), None, 0.0)
    small = cv2.resize(render(FACING), (320, 240))
    preview = annotate(small, status)
    assert preview.shape == (240, 320, 3)
    x, y = np.round(np.asarray(status.corner_points[0]) / 2).astype(int)
    assert tuple(preview[y, x]) == (0, 255, 0)
    # Nothing to tint and nothing to draw leaves the frame as it was.
    empty = _guide().observe(blank_frame(), None, 0.0)
    assert np.array_equal(annotate(small, empty), small)


# --- sizes, and what is remembered of them -----------------------------------------------------------------------


def _size_band(frame, spec=SPEC):
    """The size band the guide files a frame's board under."""
    detection = BoardDetector(spec).detect(as_gray(frame))
    size = guidance._square_size_px(detection, (spec.squares[0] - 1, spec.squares[1] - 1))
    return math.floor(guidance._SIZE_BANDS_PER_OCTAVE * math.log2(size))


def test_a_smear_whose_squares_measure_a_hair_into_the_next_size_band_is_still_held_to_the_sharp_frame():
    # A 1280 x 720 picture of the usual board at 0.65 m, and the same view smeared: the smear spreads the
    # corners found a little, enough for its squares to measure into the next band up.
    spec, size = BoardSpec(), (1280, 720)
    wide = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    frame = render(board_pose(5, -5, 3, (0.0, 0.0, 0.65), spec), spec, K=wide, size=size)
    sharp, smeared = _through_a_lens(frame), _through_a_lens(_smeared(frame, 6), seed=1)
    assert _size_band(smeared, spec) == _size_band(sharp, spec) + 1
    guide = CaptureGuide(spec, size, needs_head_motion=False)
    seen = guide.observe(sharp, None, 0.0)
    lost = guide.observe(smeared, None, 0.35)
    # Its own band holds nothing yet; the band beside it holds the sharp frame of the very same view.
    assert lost.corners >= 21 and lost.sharpness < 0.5 * seen.sharpness
    assert lost.blurred is True and SMEARED in lost.hints and lost.views == seen.views == 1
    assert lost.coverage == seen.coverage
    # And the smear, remembered now in its own band, sets no bar there for the next one.
    again = guide.observe(_through_a_lens(_smeared(frame, 6), seed=2), None, 0.7)
    assert again.blurred is True and again.views == 1


@pytest.mark.parametrize("away_s", [20, 31, 60])
def test_a_camera_back_at_a_size_after_a_spell_at_another_is_still_held_to_what_it_showed_there(away_s):
    def nearer(i):
        tilt = (6 * np.sin(0.9 * i), 6 * np.cos(0.7 * i), 4 * np.sin(0.5 * i))
        return board_pose(*tilt, (0.04 * np.sin(0.8 * i), 0.03 * np.cos(0.6 * i), 0.4))

    guide = _guide()
    first = guide.observe(_through_a_lens(render(FACING)), None, 0.0)
    # Steady views from nearer by, for under and over the half minute a size is remembered for.
    steady = [guide.observe(_through_a_lens(render(nearer(i)), seed=i + 1), None, 1.0 + i) for i in range(away_s)]
    assert not any(status.blurred for status in steady) and steady[-1].views == away_s + 1
    # Back where it began, moving too fast: no time was spent learning otherwise of that size meanwhile.
    back = [
        guide.observe(
            _through_a_lens(_smeared(render(_wandering(i)), 7), seed=100 + i), None, 1.0 + away_s + 0.35 * i
        )
        for i in range(12)
    ]
    assert min(status.corners for status in back) >= 7
    assert max(status.sharpness for status in back) < 0.4 * first.sharpness
    assert all(status.blurred and SMEARED in status.hints for status in back)
    assert back[-1].views == away_s + 1 and back[-1].coverage == steady[-1].coverage
    # Made slowly, the same view counts.
    slow = guide.observe(_through_a_lens(render(_wandering(3)), seed=7), None, 1.0 + away_s + 6.0)
    assert slow.blurred is False and slow.views == away_s + 2


def test_a_size_is_forgotten_by_the_time_spent_watching_it_and_a_long_pause_counts_for_little():
    guide = _guide()
    assert guide.observe(render(FACING), None, 0.0).blurred is False
    # A frame every twenty seconds: each wait counts as two seconds of watching, so the freak frame sets
    # the bar for sixteen frames where thirty seconds on the clock would have dropped it after two.
    blurred = [
        guide.observe(_through_a_lens(render(FACING), seed=i), None, 20.0 * (i + 1)).blurred for i in range(20)
    ]
    assert blurred.count(True) == 15 and blurred == sorted(blurred, reverse=True)


# --- a fisheye lens ----------------------------------------------------------------------------------------------


def _fisheye_guide(**options):
    options.setdefault("needs_head_motion", False)
    return CaptureGuide(SPEC, SIZE, model=FISHEYE, **options)


def test_a_lens_model_the_guide_does_not_know_is_refused_as_the_callers_mistake():
    for model in ("", "equidistant", None):
        with pytest.raises(ValueError, match="model must be pinhole or fisheye"):
            _guide(model=model)


def test_a_fisheye_take_is_followed_through_frames_bent_by_the_lens():
    guide = _fisheye_guide()
    statuses = [guide.observe(render_fisheye(fisheye_sweep_pose(i / 12)), None, float(i)) for i in range(12)]
    last = statuses[-1]
    # The board is found in the bent frames, out to the picture's rim, and each view is counted.
    assert all(status.board_visible and status.corners >= 7 for status in statuses) and last.views == 12
    assert last.coverage["fraction"] > 0.8 and last.evidence["corner_coverage"] > 0.8
    assert last.views_needed == DEFAULT_PICKS and json.loads(json.dumps(last.to_record())) == last.to_record()
    # What is left to do is said as for any take: the corners still to reach, and the views still to collect.
    assert last.hints[-1] == (
        "12 of 30 views collected: keep going, tilting the camera and changing its distance to the board between "
        "views."
    )
    assert all(hint.startswith(("Take the board into", "Run the board along")) for hint in last.hints[:-1])


def test_under_the_fisheye_model_tilt_is_asked_for_and_not_measured_or_held_against_the_take(monkeypatch):
    # How far into the corners the board must be seen is another test's matter: these frames are a plain
    # camera's, in which the detector loses the board before it gets that far.
    monkeypatch.setattr(guidance, "_CORNER_REACH", 0.7)
    # The picture swept with the board always square on: what a pinhole take is not ready for.
    flat = _sweep(tilt_deg=0.0)
    pinhole = (_watch(_guide(views_needed=9), flat) + _watch(_guide(views_needed=9), CORNERS, start=20.0))[-1]
    assert pinhole.evidence["tilt_spread"] is not None
    guide = _fisheye_guide(views_needed=9)
    status = (_watch(guide, flat) + _watch(guide, CORNERS, start=20.0))[-1]
    # Through a fisheye lens the corners alone do not show tilt: none is reported, and the take is ready
    # on its views and its reach. The solve's grade judges the tilt from its poses.
    assert status.evidence == {
        "corner_coverage": status.evidence["corner_coverage"],
        "tilt_spread": None,
        "enough": True,
        "asked": {"corner_coverage": MARGIN * INTRINSICS_COVERAGE[0], "tilt_spread": None},
    }
    assert status.ready is True and status.hints == [STOP]
    assert not any(
        "Tilt the camera more" in hint for step in _watch(_fisheye_guide(), flat) for hint in step.hints
    )
    # The hint that asks for tilting while views are collected is the same under either model.
    first = _fisheye_guide().observe(render(FACING), None, 0.0)
    assert any(hint.endswith(KEEP_GOING) for hint in first.hints)
    # Reach is still measured, and still asked for.
    held = _watch(_fisheye_guide(grid=(4, 3), views_needed=4, good_corners=30), [FACING] * 2)[-1]
    assert held.evidence["enough"] is False and held.evidence["tilt_spread"] is None


def test_a_fisheye_take_asks_five_corners_of_a_frame_and_as_many_views_as_its_grade_wants(monkeypatch):
    assert MIN_CORNERS == {PINHOLE: 4, FISHEYE: 5}
    # Four corners in two lines: enough for a pinhole solve to pick the frame, one short for a fisheye one.
    four, five = board_pose(0, 0, 0, (-0.38, -0.25, 0.6)), board_pose(0, 0, 0, (-0.37, -0.26, 0.6))
    assert _guide().observe(render(four), None, 0.0).corners == 4
    assert _guide().observe(render(four), None, 0.0).coverage["fraction"] > 0.0
    assert _fisheye_guide().observe(render(four), None, 0.0).coverage["fraction"] == 0.0
    seen = _fisheye_guide().observe(render(five), None, 0.0)
    assert seen.corners == 5 and seen.coverage["fraction"] > 0.0
    # The views asked for by default follow the model's own limit.
    assert _fisheye_guide().observe(blank_frame(), None, 0.0).views_needed == DEFAULT_PICKS
    monkeypatch.setattr(guidance, "INTRINSICS_VIEWS", {PINHOLE: (10, 6), FISHEYE: (DEFAULT_PICKS + 10, 20)})
    assert _fisheye_guide().observe(blank_frame(), None, 0.0).views_needed == DEFAULT_PICKS + 10
    assert _guide().observe(blank_frame(), None, 0.0).views_needed == DEFAULT_PICKS
    assert _fisheye_guide(views_needed=45).observe(blank_frame(), None, 0.0).views_needed == 45


def test_under_the_fisheye_model_a_corner_of_the_picture_is_reached_by_how_far_in_the_board_was_seen():
    assert guidance._CORNER_REACH == 0.82
    # The board hangs out of the picture's top-left corner: six corners, all in that corner's cell.
    fisheye = _fisheye_guide().observe(render(CORNERED), None, 0.0)
    pinhole = _guide().observe(render(CORNERED), None, 0.0)
    assert fisheye.corners == pinhole.corners == 6
    assert fisheye.coverage["cells"] == pinhole.coverage["cells"] and fisheye.coverage["cells"][0][0] is True
    # Both measure how far in that is: the furthest corner's distance from the picture's middle, against the
    # distance of the picture's own corner.
    furthest = np.linalg.norm(np.asarray(fisheye.corner_points) - [319.5, 239.5], axis=1).max()
    reach = furthest / np.hypot(319.5, 239.5)
    assert fisheye.coverage["corner_reach"] == pinhole.coverage["corner_reach"]
    assert fisheye.coverage["corner_reach"]["top_left"] == pytest.approx(reach) and 0.73 < reach < 0.75
    assert [fisheye.coverage["corner_reach"][name] for name in ("top_right", "bottom_left", "bottom_right")] == [
        0
    ] * 3
    # A pinhole solve is not graded on it, and its corner is reached with its cell; a fisheye solve is.
    assert pinhole.coverage["corners"]["top_left"] is True and fisheye.coverage["corners"]["top_left"] is False
    assert fisheye.hints[0] == (
        "Take the board into the top-left, top-right, bottom-left and bottom-right corners of the picture by "
        "moving the camera; it may hang partly out of frame. So far it was seen 74%, 0%, 0% and 0% of the way "
        "there, and 82% is needed."
    )
    assert pinhole.hints[0] == (
        "Take the board into the top-right, bottom-left and bottom-right corners of the picture by moving the "
        "camera; it may hang partly out of frame."
    )


def test_a_fisheye_sweep_that_carries_the_board_to_the_rim_is_ready_once_its_last_corner_is_deep_enough():
    guide = _fisheye_guide()
    statuses = [guide.observe(render_fisheye(fisheye_sweep_pose(i / 60)), None, float(i)) for i in range(60)]
    # After 48 frames three corners are in and the fourth is 80% of the way there, with its cell long covered.
    short = statuses[47]
    assert short.views == 47 and short.coverage["cells"][0][0] is True and short.ready is False
    assert short.coverage["corners"] == {
        "top_left": False,
        "top_right": True,
        "bottom_left": True,
        "bottom_right": True,
    }
    assert short.hints == [
        "Take the board into the top-left corner of the picture by moving the camera; it may hang partly out of "
        "frame. So far it was seen 80% of the way there, and 82% is needed."
    ]
    # The next frame shows the board further into it, and the take is ready.
    ready = statuses[48]
    assert ready.ready is True and ready.hints == [STOP] and all(ready.coverage["corners"].values())
    assert min(ready.coverage["corner_reach"].values()) > 0.85 and statuses[-1].ready is True
    # How far in the board was seen never goes back.
    reaches = np.array([list(status.coverage["corner_reach"].values()) for status in statuses])
    assert np.all(np.diff(reaches, axis=0) >= 0.0)


def test_a_frame_that_does_not_count_or_is_blurred_reaches_into_no_corner():
    guide = _fisheye_guide()
    deep = render_fisheye(fisheye_sweep_pose(48 / 60))
    assert not any(guide.observe(deep, None, 0.0, counts=False).coverage["corner_reach"].values())
    # A sharp frame sets the bar, and the same view smeared falls under it.
    guide.observe(render_fisheye(fisheye_sweep_pose(47 / 60)), None, 1.0)
    before = guide.observe(render_fisheye(fisheye_sweep_pose(47 / 60)), None, 2.0).coverage["corner_reach"]
    smeared = guide.observe(_smeared(deep, 5), None, 3.0)
    assert smeared.blurred is True and smeared.coverage["corner_reach"] == before
    assert guide.observe(deep, None, 4.0).coverage["corner_reach"]["top_left"] > before["top_left"]
