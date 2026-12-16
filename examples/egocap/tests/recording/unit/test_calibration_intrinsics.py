# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import json

import cv2
import numpy as np
import pytest
from calibration_synthetic import (
    DIST_TRUE,
    FISHEYE_CAMERA,
    FISHEYE_DIST,
    FISHEYE_K,
    IDEAL_CAMERA,
    K_TRUE,
    NO_DISTORTION,
    PINHOLE_CAMERA,
    SIZE,
    SPEC,
    board_pose,
    exact_view,
    fisheye_rays,
    fisheye_solver_poses,
    fisheye_view,
    solver_poses,
)

import egocap.calibration.intrinsics as intrinsics_module
from egocap.calibration.board import BoardView, CalibrationError
from egocap.calibration.camera_model import field_angle_deg, picture_corner_angle_deg
from egocap.calibration.files import FISHEYE, PINHOLE, Intrinsics, intrinsics_from_record
from egocap.calibration.grading import INTRINSICS_TILT_SPREAD, grade_calibration
from egocap.calibration.intrinsics import (
    COVERAGE_GRID,
    MIN_CORNERS,
    MIN_VIEWS,
    corner_coverage,
    posed_tilt_spread,
    solve_intrinsics,
    tilt_spread,
)

POSES = solver_poses()
VIEWS = [exact_view(frame, pose) for frame, pose in enumerate(POSES)]
#: The inner corners of one row of the board: a view no pose follows from.
ONE_ROW = range(7)


def _scattered(view, sigma_px, seed=1):
    """A view whose corners were found in the wrong places."""
    noise = np.random.default_rng(seed).normal(0.0, sigma_px, view.image_points.shape)
    return dataclasses.replace(view, image_points=(view.image_points + noise).astype(np.float32))


def test_exact_views_recover_the_camera_and_its_distortion():
    record = solve_intrinsics(VIEWS, SIZE, SPEC)
    assert np.abs(np.asarray(record["K"]) - K_TRUE).max() < 1e-2
    assert np.abs(np.asarray(record["dist_coeffs"]) - DIST_TRUE).max() < 1e-3
    assert record["rms_calibrate_camera"] < 1e-3
    assert record["num_views_used"] == len(VIEWS)
    assert record["num_views_skipped"] == record["num_views_outlier_removed"] == 0


def test_the_record_holds_the_keys_a_calibration_file_stores_and_reads_back_as_intrinsics():
    record = solve_intrinsics(VIEWS, np.asarray(SIZE), SPEC)
    assert list(record) == [
        "model",
        "distortion_model",
        "image_size_wh",
        "charuco_squares",
        "square_length_m",
        "marker_length_m",
        "aruco_dict",
        "max_corners_per_view",
        "num_views_used",
        "num_views_skipped",
        "num_views_outlier_removed",
        "rms_calibrate_camera",
        "per_image_rms_px",
        "corner_coverage",
        "tilt_spread",
        "focal_uncertainty",
        "max_field_angle_deg",
        "picture_corner_angle_deg",
        "field_limit_deg",
        "K",
        "dist_coeffs",
    ]
    assert record["model"] == "pinhole" and record["distortion_model"] == "k1_k2_p1_p2_k3"
    assert record["image_size_wh"] == [640, 480] and record["max_corners_per_view"] == 35
    assert {key: record[key] for key in SPEC.to_record()} == SPEC.to_record()
    assert [entry["frame"] for entry in record["per_image_rms_px"]] == list(range(len(VIEWS)))
    assert all(entry["n_corners"] == 35 and entry["rms_px"] < 1e-3 for entry in record["per_image_rms_px"])
    loaded = intrinsics_from_record(json.loads(json.dumps(record)), "intrinsics.json")
    assert np.array_equal(loaded.K, np.asarray(record["K"])) and loaded.dist.shape == (5,)
    assert loaded.image_size_wh == SIZE and loaded.model == PINHOLE


def test_a_view_that_disagrees_with_the_rest_is_dropped_and_the_camera_solved_again():
    views = [*VIEWS[:5], _scattered(VIEWS[5], 8.0), *VIEWS[6:]]
    record = solve_intrinsics(views, SIZE, SPEC)
    assert record["num_views_outlier_removed"] == 1 and record["num_views_used"] == len(VIEWS) - 1
    assert 5 not in [entry["frame"] for entry in record["per_image_rms_px"]]
    # The second solve is as good as if the bad view had never been there.
    assert np.abs(np.asarray(record["K"]) - K_TRUE).max() < 1e-2 and record["rms_calibrate_camera"] < 1e-3


def test_the_outlier_limit_never_falls_below_its_floor_however_tight_the_other_views_are():
    views = [*VIEWS[:5], _scattered(VIEWS[5], 0.8), *VIEWS[6:]]
    kept = solve_intrinsics(views, SIZE, SPEC)
    worst = max(entry["rms_px"] for entry in kept["per_image_rms_px"])
    # Twice the median is far below this view's error; only the floor of 1.5 px keeps it.
    assert kept["num_views_outlier_removed"] == 0 and 0.5 < worst < 1.5
    assert 2 * np.median([entry["rms_px"] for entry in kept["per_image_rms_px"]]) < worst
    dropped = solve_intrinsics(views, SIZE, SPEC, outlier_threshold_px=0.3)
    assert dropped["num_views_outlier_removed"] == 1


def test_views_with_no_pose_are_skipped_and_counted():
    degenerate = [exact_view(100 + i, POSES[i], ids=ONE_ROW) for i in range(2)]
    record = solve_intrinsics([*VIEWS[:6], *degenerate], SIZE, SPEC)
    assert record["num_views_skipped"] == 2 and record["num_views_used"] == 6
    assert all(entry["frame"] < 100 for entry in record["per_image_rms_px"])


def test_fewer_than_four_usable_views_is_an_error_the_operator_can_act_on():
    degenerate = [exact_view(100 + i, POSES[i], ids=ONE_ROW) for i in range(3)]
    with pytest.raises(CalibrationError) as refused:
        solve_intrinsics([*VIEWS[: MIN_VIEWS[PINHOLE] - 1], *degenerate], SIZE, SPEC)
    assert str(refused.value) == (
        "Only 3 usable views of the board were found and at least 4 are needed. "
        "Record again, showing the board for longer and from more angles."
    )
    with pytest.raises(CalibrationError, match="Only 0 usable views"):
        solve_intrinsics([], SIZE, SPEC)


def test_too_few_views_left_after_dropping_outliers_is_its_own_error():
    views = [VIEWS[0], VIEWS[4], VIEWS[8], _scattered(VIEWS[11], 8.0)]
    with pytest.raises(CalibrationError) as refused:
        solve_intrinsics(views, SIZE, SPEC)
    assert str(refused.value) == (
        "Only 3 views agreed with each other and at least 4 are needed. "
        "Record again, moving slowly so the board stays sharp."
    )


def test_a_solve_opencv_gives_up_on_is_reported_in_words_without_its_internals(monkeypatch):
    def give_up(*args, **kwargs):
        raise cv2.error("modules/calib3d/src/calibration.cpp:1234: error: (-215) assertion failed")

    monkeypatch.setattr(cv2, "calibrateCamera", give_up)
    with pytest.raises(CalibrationError) as refused:
        solve_intrinsics(VIEWS, SIZE, SPEC)
    assert str(refused.value).startswith("The intrinsics could not be solved from these views.")
    assert "calibration.cpp" not in str(refused.value) and refused.value.__cause__ is None


def _pose_vectors(pose):
    rvec, _ = cv2.Rodrigues(pose[:3, :3])
    return rvec.reshape(3), pose[:3, 3]


def _pixels(points):
    """A view whose corners are at the given pixels; only where they are in the picture matters."""
    points = np.asarray(points, dtype=np.float32)
    return BoardView(0, np.arange(len(points), dtype=np.int32), points, np.zeros((len(points), 3), np.float32))


def test_coverage_is_the_share_of_the_pictures_cells_that_hold_a_corner_of_some_view():
    assert COVERAGE_GRID == (8, 6)
    # The picture is 640x480, so a cell is 80x80: two corners in one cell, one in the next, one four rows down.
    assert corner_coverage([_pixels([[10, 10], [70, 70], [90, 10]]), _pixels([[10, 330]])], SIZE) == 3 / 48
    # A corner found a hair outside the picture counts for the cell at its edge, not for nothing.
    assert corner_coverage([_pixels([[-2, -3], [641, 481]])], SIZE) == 2 / 48
    assert (
        corner_coverage([_pixels([[x, y] for x in range(40, 640, 80) for y in range(40, 480, 80)])], SIZE) == 1.0
    )
    assert corner_coverage([], SIZE) == 0.0


def test_the_record_measures_coverage_over_the_views_the_solve_kept():
    record = solve_intrinsics(VIEWS, SIZE, SPEC)
    assert record["corner_coverage"] == corner_coverage(VIEWS, SIZE) and 0.6 < record["corner_coverage"] < 0.8
    # A board kept in one place reaches far less of the picture, however many views there are of it.
    held = [exact_view(i, board_pose(4 * i - 20, 20 - 5 * i, 3 * i, (0.0, 0.0, 0.9))) for i in range(10)]
    assert solve_intrinsics(held, SIZE, SPEC)["corner_coverage"] < 0.3
    # The view dropped as an outlier is left out of the measure, as it is of the solve.
    far_corner = _scattered(exact_view(40, board_pose(0, 0, 0, (-0.2, -0.15, 0.6))), 8.0)
    with_outlier = solve_intrinsics([*VIEWS, far_corner], SIZE, SPEC)
    assert with_outlier["num_views_outlier_removed"] == 1
    assert (
        with_outlier["corner_coverage"] == record["corner_coverage"] < corner_coverage([*VIEWS, far_corner], SIZE)
    )


def test_tilt_spread_is_read_from_the_corners_alone_and_is_nothing_for_views_that_do_not_differ_in_tilt():
    def views(poses, K=K_TRUE):
        return [exact_view(i, pose, K=K, dist=NO_DISTORTION) for i, pose in enumerate(poses)]

    # Seen flat-on, the board foreshortens nowhere: wherever it is in the picture, however far, however rolled.
    flat = [board_pose(0, 0, 10 * i, (0.05 * (i % 3 - 1), 0.04 * (i % 2), 0.5 + 0.05 * i)) for i in range(8)]
    assert tilt_spread(views(flat)) < 1e-6
    # Copies of one tilted view do not differ at all.
    assert tilt_spread(views([board_pose(25, -20, 5, (0.02, 0.01, 0.6))] * 8)) < 1e-6
    # Tilted one way only, the views differ about one axis and not about the other.
    one_way = [board_pose(8 * i - 30, 0, 0, (0, 0, 0.6)) for i in range(8)]
    assert tilt_spread(views(one_way)) < 1e-6
    both_ways = [board_pose(8 * i - 30, 25 * (-1) ** i, 0, (0, 0, 0.6)) for i in range(8)]
    spread = tilt_spread(views(both_ways))
    assert 0.04 < spread < 0.07
    # No camera matrix enters into it: another camera looking at the same poses gives the same figure.
    other = np.array([[800.0, 0.0, 300.0], [0.0, 790.0, 250.0], [0.0, 0.0, 1.0]])
    assert tilt_spread(views(both_ways, other)) == pytest.approx(spread, abs=1e-6)
    # Corners that all fell on one pixel say nothing of tilt, and do not break the measure.
    dot = dataclasses.replace(VIEWS[0], image_points=np.full_like(VIEWS[0].image_points, 7.0))
    assert tilt_spread([dot, dot, dot]) == 0.0
    # A single view has nothing to differ from.
    assert tilt_spread(views(both_ways[:1])) == 0.0


def test_a_views_foreshortening_is_the_change_in_depth_across_its_corners_relative_to_their_depth():
    view = exact_view(0, board_pose(0, 20, 0, (0.0, 0.0, 0.6)), dist=NO_DISTORTION)
    centred = view.object_points[:, :2] - view.object_points[:, :2].mean(axis=0)
    reach = np.sqrt(np.square(centred).sum(axis=1).mean())
    # Turned 20 degrees about the board's second axis: depth changes along its first, by sin(20) per meter.
    along, across = intrinsics_module._foreshortening(view)
    assert abs(along) == pytest.approx(reach * np.sin(np.radians(20)) / 0.6, rel=1e-4) and abs(across) < 1e-6


def test_the_focal_uncertainty_is_the_scatter_the_focal_length_really_shows_from_take_to_take():
    solved = [
        solve_intrinsics(
            [exact_view(f, pose, noise_px=0.3, seed=1000 * take) for f, pose in enumerate(POSES)], SIZE, SPEC
        )
        for take in range(30)
    ]
    reported = np.mean([record["focal_uncertainty"] for record in solved])
    scatter = np.std([record["K"][0][0] for record in solved]) / K_TRUE[0, 0]
    assert 0.6 < scatter / reported < 1.6 and 0.001 < reported < 0.005
    # Without noise there is nothing left over to be uncertain from.
    assert solve_intrinsics(VIEWS, SIZE, SPEC)["focal_uncertainty"] < 1e-5
    # Half the noise, half the uncertainty.
    quiet = solve_intrinsics([exact_view(f, pose, noise_px=0.15) for f, pose in enumerate(POSES)], SIZE, SPEC)
    assert quiet["focal_uncertainty"] == pytest.approx(reported / 2, rel=0.2)


def test_views_that_hardly_differ_fit_well_and_pin_the_focal_length_badly():
    # The board slid about in front of the camera, tilted by a degree or two: every corner fits to a fraction
    # of a pixel, and the focal length could be almost anything.
    rng = np.random.default_rng(3)
    slid = [
        exact_view(
            i,
            board_pose(
                *rng.uniform(-2, 2, 2), rng.uniform(-10, 10), (rng.uniform(-0.2, 0.2), rng.uniform(-0.15, 0.15), z)
            ),
            noise_px=0.2,
        )
        for i, z in enumerate(rng.uniform(0.5, 0.9, 20))
    ]
    record = solve_intrinsics(slid, SIZE, SPEC)
    assert record["rms_calibrate_camera"] < 0.5 and record["num_views_used"] == 20
    assert record["focal_uncertainty"] > 0.05 and record["tilt_spread"] < 0.012
    tilted = solve_intrinsics([exact_view(f, pose, noise_px=0.2) for f, pose in enumerate(POSES)], SIZE, SPEC)
    assert tilted["focal_uncertainty"] < 0.003 and tilted["tilt_spread"] > 0.05
    # Copies of one view, apart from pixel noise: the corners themselves show that nothing changed.
    copies = solve_intrinsics([exact_view(i, POSES[2], noise_px=0.2) for i in range(20)], SIZE, SPEC)
    assert copies["rms_calibrate_camera"] < 0.5 and copies["tilt_spread"] < 0.002


def _opencv_focal_uncertainty(views):
    """The same figure as OpenCV reports it for its own solve over the views."""
    object_points = [view.object_points.reshape(-1, 1, 3) for view in views]
    image_points = [view.image_points.reshape(-1, 1, 2) for view in views]
    _, K, _, _, _, deviations, _, _ = cv2.calibrateCameraExtended(object_points, image_points, SIZE, None, None)
    return float(np.max(deviations.reshape(-1)[:2] / [K[0, 0], K[1, 1]]))


def test_the_focal_uncertainty_is_the_figure_opencv_reports_wherever_the_views_pin_the_camera():
    takes = [
        [exact_view(f, pose, noise_px=0.3) for f, pose in enumerate(POSES)],
        [exact_view(f, pose, noise_px=0.2) for f, pose in enumerate(solver_poses(30))],
        [exact_view(f, POSES[f], noise_px=0.2) for f in (0, 3, 6, 9)],
    ]
    for views in takes:
        record = solve_intrinsics(views, SIZE, SPEC)
        assert record["num_views_outlier_removed"] == 0 and 0.001 < record["focal_uncertainty"] < 0.01
        assert record["focal_uncertainty"] == pytest.approx(_opencv_focal_uncertainty(views), rel=1e-3)


def test_the_focal_uncertainty_stays_large_where_the_figure_opencv_reports_collapses():
    # The board slid about flat-on under a strongly distorted lens: every corner fits, nothing fixes the focal
    # length, and the lens bends the views into enough apparent tilt to pass for views that differ.
    strong = np.array([-0.3, 0.05, 0.001, -0.0015, -0.01])
    for seed in (8, 6):
        rng = np.random.default_rng(seed)
        slid = [
            exact_view(
                i,
                board_pose(0, 0, rng.uniform(-30, 30), (rng.uniform(-0.2, 0.2), rng.uniform(-0.15, 0.15), z)),
                dist=strong,
                noise_px=0.2,
            )
            for i, z in enumerate(rng.uniform(0.45, 0.9, 30))
        ]
        record = solve_intrinsics(slid, SIZE, SPEC)
        assert record["num_views_outlier_removed"] == 0 and record["rms_calibrate_camera"] < 0.5
        assert abs(record["K"][0][0] - K_TRUE[0, 0]) > 0.2 * K_TRUE[0, 0]
        # OpenCV's inverse drops the direction the views leave loose; what is left of it looks well pinned.
        collapsed = _opencv_focal_uncertainty(slid)
        assert collapsed < 0.001
        assert record["focal_uncertainty"] is None or record["focal_uncertainty"] > 1.0
        assert grade_calibration(record, None)["intrinsics"]["grade"] == "bad"
    # Graded on OpenCV's figure, the second take would be installed with its focal length 30% short.
    assert grade_calibration({**record, "focal_uncertainty": collapsed}, None)["intrinsics"]["installable"] is True


def test_the_focal_uncertainty_is_that_of_the_solve_the_record_holds_and_not_of_the_one_thrown_away():
    sound = [exact_view(f, pose, noise_px=0.2) for f, pose in enumerate(POSES)]
    misread = _scattered(exact_view(40, board_pose(0, 0, 0, (-0.2, -0.15, 0.6))), 8.0)
    record = solve_intrinsics([*sound, misread], SIZE, SPEC)
    assert record["num_views_outlier_removed"] == 1 and record["num_views_used"] == len(sound)
    # The first solve carried the misread view's error, and was sure of the focal length to 1.7% only.
    first = intrinsics_module._calibrate([*sound, misread], SIZE, PINHOLE).focal_uncertainty
    assert first > 0.01 > 0.005 > record["focal_uncertainty"]
    assert record["focal_uncertainty"] == solve_intrinsics(sound, SIZE, SPEC)["focal_uncertainty"]


def test_a_view_dropped_as_an_outlier_does_not_count_toward_how_much_the_views_differ_in_tilt():
    # Twelve views tilted about one axis only, which no tilt about the other tells apart.
    one_way = [
        exact_view(i, board_pose(60 * i / 11 - 30, 0, 0, (0.03 * (i % 3 - 1), 0.02 * (i % 2), 0.6 + 0.02 * i)))
        for i in range(12)
    ]
    # The one view tilted the other way was found in the wrong places.
    misread = _scattered(exact_view(40, board_pose(0, 40, 0, (0.0, 0.0, 0.6))), 8.0)
    record = solve_intrinsics([*one_way, misread], SIZE, SPEC)
    assert record["num_views_outlier_removed"] == 1
    assert 40 not in [entry["frame"] for entry in record["per_image_rms_px"]]
    # Counted, it would lift the spread over the limit the grade calls excellent.
    assert record["tilt_spread"] == tilt_spread(one_way) < 0.005
    assert tilt_spread([*one_way, misread]) > INTRINSICS_TILT_SPREAD[0]


def test_the_focal_uncertainty_is_none_when_the_views_leave_the_camera_undetermined():
    uncertainty = intrinsics_module._focal_uncertainty
    whole = [exact_view(f, pose, noise_px=0.3) for f, pose in enumerate(POSES)]
    assert 0.001 < uncertainty(whole, PINHOLE_CAMERA, [_pose_vectors(pose) for pose in POSES]) < 0.005
    # Four views of four corners: fewer corners than there are unknowns, so no error is left to estimate from.
    chosen = [0, 3, 6, 9]
    few = [exact_view(f, POSES[f], ids=[0, 1, 7, 8], noise_px=0.2) for f in chosen]
    assert uncertainty(few, PINHOLE_CAMERA, [_pose_vectors(POSES[f]) for f in chosen]) is None
    # Five copies of one such view: corners to spare, but they all say the same two things about nine unknowns.
    same = [exact_view(f, POSES[2], ids=[0, 1, 7, 8]) for f in range(5)]
    assert uncertainty(same, PINHOLE_CAMERA, [_pose_vectors(POSES[2])] * 5) is None


def test_a_solve_that_ran_away_to_numbers_that_are_not_finite_is_refused_in_words(monkeypatch):
    real = cv2.calibrateCamera

    def run_away(*args, **kwargs):
        rms, K, dist, rvecs, tvecs = real(*args, **kwargs)
        return rms, np.full_like(K, np.nan), dist, rvecs, tvecs

    monkeypatch.setattr(cv2, "calibrateCamera", run_away)
    # A camera that is not a number is no fit at all, and nothing downstream is asked to work with one.
    with pytest.raises(CalibrationError) as refused:
        solve_intrinsics(VIEWS, SIZE, SPEC)
    assert str(refused.value) == (
        "The intrinsics could not be solved from these views. Record again, viewing the board from "
        "different angles."
    )


# --- the starts of the radial-tangential solve ------------------------------------------------------------------

#: A wide lens that bends strongly: from its own start OpenCV's solver takes weakly tilted views of it for
#: views through a longer lens.
WIDE_SIZE = (1280, 720)
WIDE_K = np.array([[636.0, 0.0, 676.0], [0.0, 628.0, 376.0], [0.0, 0.0, 1.0]])
WIDE_DIST = np.array([-0.18, 0.08, 0.0, 0.0, -0.013])


def _weakly_tilted_take(seed, count=30, tilt_deg=12.0):
    """Views of the board held all over the wide lens's picture, tilted by a few degrees at most, with the
    corners that fall inside the picture found to 0.2 px."""
    rng = np.random.default_rng(seed)
    views = []
    while len(views) < count:
        u, v = rng.uniform(64, 1216), rng.uniform(36, 684)
        ray = np.array([(u - WIDE_K[0, 2]) / WIDE_K[0, 0], (v - WIDE_K[1, 2]) / WIDE_K[1, 1], 1.0])
        pose = board_pose(
            *rng.uniform(-tilt_deg, tilt_deg, 2),
            rng.uniform(-180, 180),
            ray / np.linalg.norm(ray) * rng.uniform(0.5, 1.2),
        )
        whole = exact_view(len(views), pose, K=WIDE_K, dist=WIDE_DIST).image_points
        inside = np.flatnonzero((whole[:, 0] > 2) & (whole[:, 0] < 1278) & (whole[:, 1] > 2) & (whole[:, 1] < 718))
        if len(inside) >= 12:
            views.append(
                exact_view(len(views), pose, K=WIDE_K, dist=WIDE_DIST, noise_px=0.2, seed=1000 * seed, ids=inside)
            )
    return views


@pytest.mark.parametrize("seed", [80, 114])
def test_a_take_opencvs_own_start_solves_as_another_camera_is_solved_right_from_the_ladder(monkeypatch, seed):
    views = _weakly_tilted_take(seed)
    record = solve_intrinsics(views, WIDE_SIZE, SPEC)
    assert abs(record["K"][0][0] / WIDE_K[0, 0] - 1.0) < 0.005 and record["num_views_outlier_removed"] == 0
    # The corners were found to 0.2 px, and that is how well they fit.
    assert 0.25 < record["rms_calibrate_camera"] < 0.28
    # From its own start alone the solver ends a third off, at a fit that passes for a sound one.
    monkeypatch.setattr(intrinsics_module, "_PINHOLE_FOCAL_LADDER", ())
    alone = solve_intrinsics(views, WIDE_SIZE, SPEC)
    assert 0.3 < alone["K"][0][0] / WIDE_K[0, 0] - 1.0 < 0.4 and alone["num_views_outlier_removed"] == 0
    assert 0.35 < alone["rms_calibrate_camera"] < 0.45
    assert grade_calibration(alone, None)["intrinsics"]["grade"] == "acceptable"


def test_a_take_opencvs_own_start_solves_right_is_left_exactly_as_it_solves_it(monkeypatch):
    noisy = [exact_view(f, pose, noise_px=0.3) for f, pose in enumerate(POSES)]
    record = solve_intrinsics(noisy, SIZE, SPEC)
    assert abs(record["K"][0][0] - K_TRUE[0, 0]) < 2.0
    # The ladder's starts end at the same fit, which is no reason to take theirs for it.
    monkeypatch.setattr(intrinsics_module, "_PINHOLE_FOCAL_LADDER", ())
    assert solve_intrinsics(noisy, SIZE, SPEC) == record


def test_the_radial_tangential_solver_is_run_from_its_own_start_and_then_from_each_rung_of_the_ladder(monkeypatch):
    seen = []
    real = cv2.calibrateCamera

    def watched(object_points, image_points, size, K, dist, **options):
        seen.append((None if K is None else K.copy(), None if dist is None else dist.copy(), options))
        return real(object_points, image_points, size, K, dist, **options)

    monkeypatch.setattr(cv2, "calibrateCamera", watched)
    solve_intrinsics(VIEWS, SIZE, SPEC)
    own, *rungs = seen
    assert own == (None, None, {})
    # Focal lengths from well under half the picture's longer side to well over it, at the picture's middle,
    # with no distortion yet.
    assert [round(K[0, 0] / 640.0, 2) for K, _, _ in rungs] == [0.4, 0.6, 0.9, 1.35]
    for K, dist, options in rungs:
        assert np.array_equal(K, [[K[0, 0], 0.0, 319.5], [0.0, K[0, 0], 239.5], [0.0, 0.0, 1.0]])
        assert np.array_equal(dist, np.zeros(5)) and options == {"flags": cv2.CALIB_USE_INTRINSIC_GUESS}


def _scripted_runs(monkeypatch, outcomes):
    """Replace a run of the radial-tangential solver by a script: what OpenCV's own start and then each start
    of the ladder come to (an RMS, or None for a run that failed). Returns what the runs were started from."""
    script = iter(outcomes)
    started = []

    def run(views, size, start=None):
        started.append(start)
        rms = next(script)
        return None if rms is None else (rms, start, "dist", "rvecs", "tvecs")

    monkeypatch.setattr(intrinsics_module, "_pinhole_run", run)
    return started


def test_a_ladder_start_is_taken_over_opencvs_own_only_when_it_fits_clearly_better(monkeypatch):
    solve = intrinsics_module._solve_pinhole
    # Fits within a hundredth of OpenCV's own are its own fit, stopped a little elsewhere: its own is kept.
    started = _scripted_runs(monkeypatch, [1.0, 0.995, 0.9901, 1.2, None])
    best = solve(VIEWS, SIZE)
    assert best[0] == 1.0 and best[1] is None and len(started) == 5
    # One that fits better by more than a hundredth is taken, and after it whichever fits better still.
    started = _scripted_runs(monkeypatch, [1.0, 0.9899, 0.9898, 0.97, 0.975])
    best = solve(VIEWS, SIZE)
    assert best[0] == 0.97 and best[1] is started[3]
    started = _scripted_runs(monkeypatch, [1.0, None, 0.98, 0.985, 0.9801])
    best = solve(VIEWS, SIZE)
    assert best[0] == 0.98 and best[1] is started[2]


def test_with_no_fit_from_opencvs_own_start_the_best_of_the_ladders_is_taken_whatever_its_error(monkeypatch):
    solve = intrinsics_module._solve_pinhole
    started = _scripted_runs(monkeypatch, [None, None, 40.0, 39.9, None])
    best = solve(VIEWS, SIZE)
    assert best[0] == 39.9 and best[1] is started[3]
    # Nothing got anywhere.
    _scripted_runs(monkeypatch, [None] * 5)
    assert solve(VIEWS, SIZE) is None


def _spoiled(real, spoil):
    """OpenCV's radial-tangential solver with its answer passed through ``spoil`` on the way back."""

    def calibrate(*args, **kwargs):
        return spoil(*real(*args, **kwargs))

    return calibrate


def test_a_radial_tangential_run_that_raises_or_returns_numbers_no_camera_has_is_no_fit(monkeypatch):
    run = intrinsics_module._pinhole_run
    start = np.array([[384.0, 0.0, 319.5], [0.0, 384.0, 239.5], [0.0, 0.0, 1.0]])
    given = start.copy()
    rms, K, dist, rvecs, tvecs = run(VIEWS, SIZE, given)
    # From a focal length a quarter short the run ends at the camera, and leaves what it was given alone.
    assert rms < 1e-3 and np.abs(K - K_TRUE).max() < 1e-2 and np.abs(dist.ravel() - DIST_TRUE).max() < 1e-3
    assert len(rvecs) == len(tvecs) == len(VIEWS) and np.array_equal(given, start)
    real = cv2.calibrateCamera
    spoils = [
        lambda rms, K, dist, rvecs, tvecs: (float("nan"), K, dist, rvecs, tvecs),
        lambda rms, K, dist, rvecs, tvecs: (rms, np.full_like(K, np.nan), dist, rvecs, tvecs),
        lambda rms, K, dist, rvecs, tvecs: (rms, K, np.full_like(dist, np.inf), rvecs, tvecs),
        lambda rms, K, dist, rvecs, tvecs: (rms, K * [[-1.0], [1.0], [1.0]], dist, rvecs, tvecs),
        lambda rms, K, dist, rvecs, tvecs: (rms, K * [[1.0], [0.0], [1.0]], dist, rvecs, tvecs),
    ]
    for spoil in spoils:
        monkeypatch.setattr(cv2, "calibrateCamera", _spoiled(real, spoil))
        assert run(VIEWS, SIZE) is None and run(VIEWS, SIZE, start) is None

    def give_up(*args, **kwargs):
        raise cv2.error("modules/calib3d/src/calibration.cpp:1234: error: (-215) assertion failed")

    monkeypatch.setattr(cv2, "calibrateCamera", give_up)
    assert run(VIEWS, SIZE) is None and run(VIEWS, SIZE, start) is None


@pytest.mark.parametrize("sound", ["own", "ladder"])
def test_a_take_that_only_opencvs_own_start_or_only_the_ladder_gets_anywhere_with_is_solved(monkeypatch, sound):
    real = cv2.calibrateCamera

    def calibrate(object_points, image_points, size, K, dist, **options):
        rms, K, dist, rvecs, tvecs = real(object_points, image_points, size, K, dist, **options)
        from_ladder = bool(options)
        return rms, K if from_ladder == (sound == "ladder") else np.full_like(K, np.nan), dist, rvecs, tvecs

    monkeypatch.setattr(cv2, "calibrateCamera", calibrate)
    record = solve_intrinsics(VIEWS, SIZE, SPEC)
    assert np.abs(np.asarray(record["K"]) - K_TRUE).max() < 1e-2 and record["rms_calibrate_camera"] < 1e-3


def test_views_that_are_all_equally_rough_are_all_kept_and_one_several_times_rougher_than_them_is_dropped():
    rough = [exact_view(frame, pose, noise_px=2.0) for frame, pose in enumerate(POSES)]
    record = solve_intrinsics(rough, SIZE, SPEC)
    errors = [entry["rms_px"] for entry in record["per_image_rms_px"]]
    # Every view is past the outlier limit's floor of 1.5 px: only twice their own median keeps them.
    assert min(errors) > 1.5 and max(errors) < 2.0 * np.median(errors)
    assert record["num_views_outlier_removed"] == 0 and record["num_views_used"] == len(rough)
    # Against that same median a view several times rougher than the others still goes.
    rougher = [*rough[:5], exact_view(5, POSES[5], noise_px=12.0), *rough[6:]]
    record = solve_intrinsics(rougher, SIZE, SPEC)
    assert record["num_views_outlier_removed"] == 1 and record["num_views_used"] == len(rough) - 1
    assert 5 not in [entry["frame"] for entry in record["per_image_rms_px"]]


@pytest.mark.parametrize("model", ["", "equidistant", None, "PINHOLE"])
def test_a_lens_model_the_solver_does_not_know_is_refused_as_the_callers_mistake(model):
    with pytest.raises(ValueError, match="model must be pinhole or fisheye") as refused:
        solve_intrinsics(VIEWS, SIZE, SPEC, model=model)
    assert not isinstance(refused.value, CalibrationError)


def test_the_pinhole_record_says_how_far_out_its_corners_were_seen_and_where_the_pictures_corners_lie():
    record = solve_intrinsics(VIEWS, SIZE, SPEC)
    solved = intrinsics_from_record(record, "intrinsics.json")
    seen = max(field_angle_deg(view.image_points, PINHOLE_CAMERA).max() for view in VIEWS)
    assert record["max_field_angle_deg"] == pytest.approx(seen, abs=1e-3)
    assert record["picture_corner_angle_deg"] == pytest.approx(picture_corner_angle_deg(PINHOLE_CAMERA), abs=1e-2)
    assert record["picture_corner_angle_deg"] == picture_corner_angle_deg(solved)
    # The sweep keeps the board nearly whole in the picture, so its corners stop short of the picture's own.
    assert 20.0 < record["max_field_angle_deg"] < record["picture_corner_angle_deg"] < 45.0


# --- the fisheye model ------------------------------------------------------------------------------------------

FISHEYE_POSES = fisheye_solver_poses()
FISHEYE_VIEWS = [fisheye_view(frame, pose) for frame, pose in enumerate(FISHEYE_POSES)]


def _fisheye(views=FISHEYE_VIEWS, **options):
    return solve_intrinsics(views, SIZE, SPEC, model=FISHEYE, **options)


def _noisy_fisheye(noise_px, seed=0, poses=FISHEYE_POSES):
    return [fisheye_view(frame, pose, noise_px=noise_px, seed=seed) for frame, pose in enumerate(poses)]


def test_exact_views_through_a_fisheye_lens_recover_the_camera_and_its_four_coefficients():
    assert min(view.corners for view in FISHEYE_VIEWS) >= 15 and len(FISHEYE_VIEWS) == 30
    record = _fisheye()
    assert np.abs(np.asarray(record["K"]) - FISHEYE_K).max() < 1e-3
    assert np.abs(np.asarray(record["dist_coeffs"]) - FISHEYE_DIST).max() < 1e-5
    assert record["rms_calibrate_camera"] < 1e-3 and record["num_views_used"] == 30
    assert record["num_views_skipped"] == record["num_views_outlier_removed"] == 0
    assert all(entry["rms_px"] < 1e-3 for entry in record["per_image_rms_px"])


def test_the_fisheye_record_names_its_model_and_reads_back_as_a_fisheye_camera():
    record = _fisheye()
    assert list(record) == list(solve_intrinsics(VIEWS, SIZE, SPEC))
    assert record["model"] == "fisheye" and record["distortion_model"] == "k1_k2_k3_k4"
    assert len(record["dist_coeffs"]) == 4 and record["K"][0][1] == 0.0
    assert (
        record["image_size_wh"] == [640, 480]
        and {key: record[key] for key in SPEC.to_record()} == SPEC.to_record()
    )
    loaded = intrinsics_from_record(json.loads(json.dumps(record)), "intrinsics.json")
    assert loaded.model == FISHEYE and loaded.dist.shape == (4,) and loaded.image_size_wh == SIZE
    assert np.array_equal(loaded.K, np.asarray(record["K"]))


def test_the_same_fisheye_views_solved_as_a_pinhole_fit_worse_and_come_out_as_another_camera():
    as_pinhole = solve_intrinsics(_noisy_fisheye(0.2), SIZE, SPEC)
    as_fisheye = _fisheye(_noisy_fisheye(0.2))
    assert as_fisheye["rms_calibrate_camera"] < 0.35 and abs(as_fisheye["K"][0][0] - FISHEYE_K[0, 0]) < 1.0
    # Five radial-tangential coefficients do not bend like this lens, and the fit says so.
    assert (
        as_pinhole["model"] == "pinhole"
        and as_pinhole["rms_calibrate_camera"] > 3 * as_fisheye["rms_calibrate_camera"]
    )


def test_a_fisheye_view_that_disagrees_with_the_rest_is_dropped_and_the_camera_solved_again():
    views = [*FISHEYE_VIEWS[:7], _scattered(FISHEYE_VIEWS[7], 8.0), *FISHEYE_VIEWS[8:]]
    record = _fisheye(views)
    assert record["num_views_outlier_removed"] == 1 and record["num_views_used"] == 29
    assert 7 not in [entry["frame"] for entry in record["per_image_rms_px"]]
    assert np.abs(np.asarray(record["K"]) - FISHEYE_K).max() < 1e-3 and record["rms_calibrate_camera"] < 1e-3


def test_a_fisheye_solve_needs_eight_usable_views_twice_what_a_pinhole_solve_takes():
    assert MIN_VIEWS == {PINHOLE: 4, FISHEYE: 8}
    with pytest.raises(CalibrationError) as refused:
        _fisheye(FISHEYE_VIEWS[:7])
    assert str(refused.value) == (
        "Only 7 usable views of the board were found and at least 8 are needed. "
        "Record again, showing the board for longer and from more angles."
    )
    assert _fisheye(FISHEYE_VIEWS[::4])["num_views_used"] == 8
    # Seven left after one is dropped as an outlier is too few as well.
    views = [*FISHEYE_VIEWS[:28:4], _scattered(FISHEYE_VIEWS[28], 12.0)]
    with pytest.raises(CalibrationError) as refused:
        _fisheye(views)
    assert str(refused.value) == (
        "Only 7 views agreed with each other and at least 8 are needed. "
        "Record again, moving slowly so the board stays sharp."
    )


def test_a_view_of_exactly_four_corners_is_left_out_of_a_fisheye_solve_and_used_by_a_pinhole_one():
    assert MIN_CORNERS == {PINHOLE: 4, FISHEYE: 5}
    four, five = [0, 1, 7, 8], [0, 1, 2, 7, 8]
    glimpses = [fisheye_view(100 + i, FISHEYE_POSES[i], ids=four) for i in range(3)]
    assert all(view.corners == 4 and view.spans_plane for view in glimpses)
    record = _fisheye([*FISHEYE_VIEWS, *glimpses])
    assert record["num_views_skipped"] == 3 and record["num_views_used"] == 30
    assert all(entry["frame"] < 100 for entry in record["per_image_rms_px"])
    # With one corner more the same glimpses are views like any other.
    more = [fisheye_view(100 + i, FISHEYE_POSES[i], ids=five) for i in range(3)]
    record = _fisheye([*FISHEYE_VIEWS, *more])
    assert record["num_views_skipped"] == 0 and record["num_views_used"] == 33
    assert np.abs(np.asarray(record["K"]) - FISHEYE_K).max() < 1e-3
    # The radial-tangential solver takes four corners in its stride.
    pinhole = solve_intrinsics([*VIEWS, *(exact_view(100 + i, POSES[i], ids=four) for i in range(3))], SIZE, SPEC)
    assert pinhole["num_views_skipped"] == 0 and pinhole["num_views_used"] == len(VIEWS) + 3


def _count_calls(monkeypatch, module, name):
    """Count the calls of a function of a module without changing what it does."""
    real, calls = getattr(module, name), []

    def counted(*args, **kwargs):
        calls.append(name)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


def test_a_fisheye_solve_that_fits_from_its_first_start_tries_no_other(monkeypatch):
    fisheye_runs = _count_calls(monkeypatch, cv2.fisheye, "calibrate")
    pinhole_runs = _count_calls(monkeypatch, cv2, "calibrateCamera")
    record = _fisheye(_noisy_fisheye(0.3))
    # One start, in its two stages, and no radial-tangential solve to seed a second.
    assert len(fisheye_runs) == 2 and pinhole_runs == []
    assert record["num_views_outlier_removed"] == 0 and abs(record["K"][0][0] - FISHEYE_K[0, 0]) < 1.0


def test_the_fisheye_solver_is_never_run_from_its_own_default_start(monkeypatch):
    seen = []
    real = cv2.fisheye.calibrate

    def watched(object_points, image_points, size, K, D, **options):
        seen.append(
            (None if K is None else K.copy(), None if D is None else np.array(D).ravel(), options["flags"])
        )
        return real(object_points, image_points, size, K, D, **options)

    monkeypatch.setattr(cv2.fisheye, "calibrate", watched)
    _fisheye()
    guess = (
        cv2.fisheye.CALIB_USE_INTRINSIC_GUESS | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
    )
    first, second = seen
    # Started from half the picture's longer side at the picture's middle, with no distortion yet...
    assert np.allclose(first[0], [[320.0, 0.0, 319.5], [0.0, 320.0, 239.5], [0.0, 0.0, 1.0]])
    assert np.array_equal(first[1], np.zeros(4))
    # ...the last two coefficients held at zero first, then all four from where that got to.
    assert first[2] == guess | cv2.fisheye.CALIB_FIX_K3 | cv2.fisheye.CALIB_FIX_K4 and second[2] == guess
    assert not first[2] & cv2.fisheye.CALIB_CHECK_COND and np.all(second[1][2:] == 0.0) and second[1][0] != 0.0


def _scripted_stages(monkeypatch, outcomes):
    """Replace a fisheye solver run by a script: per start, what its first and second stage come to (an RMS,
    or None for a run that failed). Returns the camera matrices the starts were made from."""
    script = iter(outcomes)
    started, state = [], {}

    def stage(object_points, image_points, size, K, dist, flags):
        if flags == intrinsics_module._FISHEYE_FIRST_STAGE:
            state["start"] = next(script)
            started.append(K.copy())
        rms = state["start"][0 if flags == intrinsics_module._FISHEYE_FIRST_STAGE else 1]
        return None if rms is None else (rms, K, dist, "rvecs", "tvecs")

    monkeypatch.setattr(intrinsics_module, "_fisheye_stage", stage)
    return started


def test_fisheye_starts_are_tried_until_one_fits_and_the_best_of_them_is_kept(monkeypatch):
    # No start fits well enough to stop at: all are tried and the lowest error kept, wherever it came.
    started = _scripted_stages(monkeypatch, [(50.0, 40.0), (9.0, 8.0), (30.0, 5.0), (None, None), (7.0, 6.0)])
    best, rough = intrinsics_module._solve_fisheye(FISHEYE_VIEWS, SIZE)
    assert best[0] == 5.0 and len(started) == 5
    # The ladder of focal lengths, and after its first rung the radial-tangential solve's own matrix.
    assert [round(K[0, 0] / 320.0, 2) for K in (started[0], *started[2:])] == [1.0, 1.35, 0.75, 1.8]
    assert started[1][0, 0] not in (320.0, 432.0, 240.0, 576.0) and started[1][0, 1] == 0.0
    assert np.array_equal(best[1], started[2])
    # Beside it, the lowest error any first stage came to, which was another start's.
    assert rough[0] == 7.0 and np.array_equal(rough[1], started[4])
    # A start whose second stage fails gives no fit though its first stage ran; one that fits ends the search.
    started = _scripted_stages(monkeypatch, [(4.0, None), (9.0, 2.9), (1.0, 1.0)])
    best, rough = intrinsics_module._solve_fisheye(FISHEYE_VIEWS, SIZE)
    assert best[0] == 2.9 and rough[0] == 4.0 and len(started) == 2
    # No start got through its second stage: the best of the first stages is all there is.
    _scripted_stages(monkeypatch, [(40.0, None), (None, None), (12.0, None), (None, None), (30.0, None)])
    best, rough = intrinsics_module._solve_fisheye(FISHEYE_VIEWS, SIZE)
    assert best is None and rough[0] == 12.0
    # Nothing got anywhere.
    _scripted_stages(monkeypatch, [(None, None)] * 5)
    assert intrinsics_module._solve_fisheye(FISHEYE_VIEWS, SIZE) == (None, None)


def test_a_radial_tangential_run_that_came_to_nothing_is_left_out_of_the_fisheye_starts(monkeypatch):
    # One run from OpenCV's own start is asked for, and none from the ladder: a start would not be taken here.
    monkeypatch.setattr(intrinsics_module, "_pinhole_run", lambda views, size: None)
    starts = list(intrinsics_module._fisheye_starts(FISHEYE_VIEWS, SIZE))
    assert [round(K[0, 0] / 320.0, 2) for K in starts] == [1.0, 1.35, 0.75, 1.8]
    # A usable one comes second, with its skew dropped: the fisheye projection has none.
    skewed = np.array([[410.0, 3.0, 330.0], [0.0, 405.0, 236.0], [0.0, 0.0, 1.0]])
    monkeypatch.setattr(intrinsics_module, "_pinhole_run", lambda views, size: (0.3, skewed, None, None, None))
    starts = list(intrinsics_module._fisheye_starts(FISHEYE_VIEWS, SIZE))
    assert len(starts) == 5 and np.array_equal(
        starts[1], [[410.0, 0.0, 330.0], [0.0, 405.0, 236.0], [0.0, 0.0, 1.0]]
    )


def test_a_fisheye_run_that_raises_or_returns_numbers_no_camera_has_counts_as_a_failed_start(monkeypatch):
    real = cv2.fisheye.calibrate
    replies = iter(["raise", "nan", "negative"])

    def failing_first(object_points, image_points, size, K, D, **options):
        reply = next(replies, "real")
        if reply == "raise":
            raise cv2.error("fisheye.cpp:1234: error: (-215) CALIB_CHECK_COND - Ill-conditioned matrix")
        rms, K, D, rvecs, tvecs = real(object_points, image_points, size, K, D, **options)
        if reply == "nan":
            D = np.full_like(D, np.nan)
        if reply == "negative":
            K = K * [[-1.0], [1.0], [1.0]]
        return rms, K, D, rvecs, tvecs

    monkeypatch.setattr(cv2.fisheye, "calibrate", failing_first)
    pinhole_runs = _count_calls(monkeypatch, cv2, "calibrateCamera")
    record = _fisheye()
    # Three starts were lost at their first stage; the fourth found the camera.
    assert next(replies, "real") == "real" and len(pinhole_runs) == 1
    assert np.abs(np.asarray(record["K"]) - FISHEYE_K).max() < 1e-3


def test_a_fisheye_solve_no_start_gets_anywhere_with_is_reported_in_words_without_opencvs_internals(monkeypatch):
    def give_up(*args, **kwargs):
        raise cv2.error("modules/calib3d/src/fisheye.cpp:1451: error: (-3) CALIB_CHECK_COND")

    monkeypatch.setattr(cv2.fisheye, "calibrate", give_up)
    with pytest.raises(CalibrationError) as refused:
        _fisheye()
    assert str(refused.value) == (
        "The intrinsics could not be solved from these views. Record again, viewing the board from "
        "different angles."
    )
    assert "fisheye.cpp" not in str(refused.value) and refused.value.__cause__ is None


def _thin(view, column=3):
    """A view cut down to one row of the board's corners and one corner of the next row."""
    keep = np.flatnonzero(np.isin(view.ids, [*ONE_ROW, 7 + column]))
    return BoardView(view.frame, view.ids[keep], view.image_points[keep], view.object_points[keep])


def _corner_moved(view, shift_px):
    """A view one corner of which was found far from where it is."""
    points = view.image_points.copy()
    points[0] += [shift_px, 0.6 * shift_px]
    return dataclasses.replace(view, image_points=points)


def test_a_line_of_corners_with_one_beside_it_is_a_view_for_the_pinhole_solver_and_none_for_the_fisheye_one():
    usable = intrinsics_module.usable_for
    whole = FISHEYE_VIEWS[6]
    assert whole.corners == 35 and usable(whole, FISHEYE) and usable(whole, PINHOLE)
    for column in range(7):
        thin = _thin(whole, column)
        assert thin.corners == 8 and thin.spans_plane
        assert usable(thin, PINHOLE) and not usable(thin, FISHEYE)
    # One column of the board and one corner beside it is the same view turned.
    turned = exact_view(0, POSES[0], ids=[0, 7, 14, 21, 28, 15])
    assert turned.spans_plane and usable(turned, PINHOLE) and not usable(turned, FISHEYE)
    # A second corner off the line makes a view of it.
    assert usable(exact_view(0, POSES[0], ids=[*ONE_ROW, 8, 12]), FISHEYE)
    assert usable(exact_view(0, POSES[0], ids=[0, 1, 2, 7, 8]), FISHEYE)
    # Too few corners for the model, or all of them on one line, is no view under either.
    four = exact_view(0, POSES[0], ids=[0, 1, 7, 8])
    assert usable(four, PINHOLE) and not usable(four, FISHEYE)
    assert not usable(exact_view(0, POSES[0], ids=[0, 1, 7]), PINHOLE)
    assert not usable(exact_view(0, POSES[0], ids=ONE_ROW), PINHOLE)
    assert not usable(exact_view(0, POSES[0], ids=ONE_ROW), FISHEYE)


def test_views_of_a_line_of_corners_and_one_beside_it_are_left_out_of_a_fisheye_solve(monkeypatch):
    views = _noisy_fisheye(0.3, seed=2)
    whole = [index for index, view in enumerate(views) if view.corners == 35][:5]
    thinned = [_thin(view) if index in whole else view for index, view in enumerate(views)]
    record = _fisheye(thinned)
    assert record["num_views_skipped"] == 5 and record["num_views_outlier_removed"] == 0
    assert record["num_views_used"] == 25 and np.abs(np.asarray(record["K"]) - FISHEYE_K).max() < 1.0
    assert 0.3 < record["rms_calibrate_camera"] < 0.5
    # Taken for views, they pose so wildly that OpenCV's solver gets through neither stage from any start.
    monkeypatch.setattr(intrinsics_module, "_FISHEYE_OFF_LINE", 0)
    fit, rough = intrinsics_module._solve_fisheye(thinned, SIZE)
    assert fit is None and rough is None
    with pytest.raises(CalibrationError, match="The intrinsics could not be solved from these views"):
        _fisheye(thinned)


def test_a_fisheye_take_the_solver_cannot_finish_for_three_wild_views_is_solved_without_them(monkeypatch):
    views = _noisy_fisheye(0.3)
    wild = [_corner_moved(view, 300.0) if index in (3, 11, 19) else view for index, view in enumerate(views)]
    fits, solve = [], intrinsics_module._calibrate

    def watched(*args):
        fits.append(solve(*args))
        return fits[-1]

    monkeypatch.setattr(intrinsics_module, "_calibrate", watched)
    record = _fisheye(wild)
    # No start gets through its second stage; the first stage, which does, puts the three far above the rest.
    first, second = fits
    assert not first.complete and first.rms > 10.0 and second.complete
    worst = sorted(np.argsort(first.per_view)[-3:].tolist())
    assert worst == [3, 11, 19] and min(first.per_view[index] for index in worst) > 10 * np.median(first.per_view)
    assert record["num_views_outlier_removed"] == 3 and record["num_views_used"] == 27
    assert not {3, 11, 19} & {entry["frame"] for entry in record["per_image_rms_px"]}
    assert np.abs(np.asarray(record["K"]) - FISHEYE_K).max() < 1.0 and 0.3 < record["rms_calibrate_camera"] < 0.5
    # The same take without the three solves to the same camera.
    clean = _fisheye([view for index, view in enumerate(views) if index not in (3, 11, 19)])
    assert record["K"] == clean["K"] and record["dist_coeffs"] == clean["dist_coeffs"]


#: The solve itself, kept from before any test puts a script in its place.
_CALIBRATE = intrinsics_module._calibrate


def _scripted_fits(monkeypatch, views, model, script):
    """Replace a solve over some views by a script: per solve, each view's error by its frame (the others'
    being 0.4 px) and whether the solve got through. Returns how many views each solve was given."""
    real = _CALIBRATE(views, SIZE, model)
    poses = {view.frame: pose for view, pose in zip(views, real.poses)}
    rounds, given = iter(script), []

    def calibrate(some, size, model):
        errors, complete = next(rounds)
        given.append(len(some))
        return dataclasses.replace(
            real,
            poses=[poses[view.frame] for view in some],
            per_view=[errors.get(view.frame, 0.4) for view in some],
            complete=complete,
        )

    monkeypatch.setattr(intrinsics_module, "_calibrate", calibrate)
    return given


def test_fisheye_views_that_stand_out_only_once_wilder_ones_are_gone_are_dropped_in_a_later_round(monkeypatch):
    views = _noisy_fisheye(0.3)
    # Two views pose wildly and a third passes; with the two gone the third stands out; then all agree.
    given = _scripted_fits(
        monkeypatch, views, FISHEYE, [({4: 277.0, 13: 171.0}, True), ({3: 115.0}, True), ({}, True)]
    )
    record = _fisheye(views)
    assert given == [30, 28, 27] and record["num_views_outlier_removed"] == 3 and record["num_views_used"] == 27
    assert not {3, 4, 13} & {entry["frame"] for entry in record["per_image_rms_px"]}


def test_the_fisheye_rounds_stop_at_three_and_the_pinhole_solve_keeps_to_its_one(monkeypatch):
    assert intrinsics_module._OUTLIER_ROUNDS == {PINHOLE: 1, FISHEYE: 3}
    views = _noisy_fisheye(0.3)
    peeling = [({frame: 50.0}, True) for frame in (1, 2, 3, 4, 5)]
    given = _scripted_fits(monkeypatch, views, FISHEYE, peeling)
    record = _fisheye(views)
    # Three views went, one a round; the fourth solve is the record's, with the view it would drop next.
    assert given == [30, 29, 28, 27] and record["num_views_outlier_removed"] == 3
    assert max(entry["rms_px"] for entry in record["per_image_rms_px"]) == 50.0
    noisy = [exact_view(f, pose, noise_px=0.3) for f, pose in enumerate(POSES)]
    given = _scripted_fits(monkeypatch, noisy, PINHOLE, peeling)
    record = solve_intrinsics(noisy, SIZE, SPEC)
    assert given == [14, 13] and record["num_views_outlier_removed"] == 1


def test_a_fisheye_fit_that_stopped_at_its_first_stage_only_says_which_views_to_drop(monkeypatch):
    views = _noisy_fisheye(0.3)
    unsolved = (
        "The intrinsics could not be solved from these views. Record again, viewing the board from different "
        "angles."
    )
    # It shows three wild views, and the solve without them gets through: that one is the record's.
    given = _scripted_fits(monkeypatch, views, FISHEYE, [({3: 60.0, 11: 58.0, 19: 64.0}, False), ({}, True)])
    assert _fisheye(views)["num_views_used"] == 27 and given == [30, 27]
    # With no view standing out there is nothing to drop, and no camera to hand on.
    _scripted_fits(monkeypatch, views, FISHEYE, [({}, False)])
    with pytest.raises(CalibrationError) as refused:
        _fisheye(views)
    assert str(refused.value) == unsolved
    # Nor is there when the last round's solve stops at its first stage as well.
    stuck = [({frame: 50.0}, False) for frame in (1, 2, 3, 4)]
    given = _scripted_fits(monkeypatch, views, FISHEYE, stuck)
    with pytest.raises(CalibrationError) as refused:
        _fisheye(views)
    assert str(refused.value) == unsolved and given == [30, 29, 28, 27]
    # Views dropped until too few are left is its own refusal, whatever the fit was.
    few = views[::4]
    _scripted_fits(monkeypatch, few, FISHEYE, [({0: 90.0}, False)])
    with pytest.raises(CalibrationError, match="Only 7 views agreed with each other and at least 8 are needed"):
        _fisheye(few)


def test_a_later_round_that_would_leave_too_few_fisheye_views_leaves_the_solve_as_it_stands(monkeypatch):
    views = _noisy_fisheye(0.3)[::3]
    assert len(views) == 10
    # One view goes in the first round; in the second two more stand out, and without them seven would be
    # left where eight are needed. The solve of the nine is the record's, those two in it.
    script = [({0: 90.0}, True), ({3: 80.0, 6: 70.0}, True)]
    given = _scripted_fits(monkeypatch, views, FISHEYE, script)
    record = _fisheye(views)
    assert given == [10, 9] and record["num_views_used"] == 9 and record["num_views_outlier_removed"] == 1
    assert sorted(entry["rms_px"] for entry in record["per_image_rms_px"])[-2:] == [70.0, 80.0]
    # The first round is the one that refuses a take too few of whose views agree.
    _scripted_fits(monkeypatch, views, FISHEYE, [({0: 90.0, 3: 80.0, 6: 70.0}, True)])
    with pytest.raises(CalibrationError, match="Only 7 views agreed with each other and at least 8 are needed"):
        _fisheye(views)
    # A solve left standing that never got past its first stage is still no camera.
    _scripted_fits(monkeypatch, views, FISHEYE, [({0: 90.0}, False), ({3: 80.0, 6: 70.0}, False)])
    with pytest.raises(CalibrationError, match="The intrinsics could not be solved from these views"):
        _fisheye(views)


def test_how_far_into_each_corner_of_the_picture_the_corners_were_seen_is_a_share_of_the_way_from_its_middle():
    reach = intrinsics_module.corner_reach
    assert intrinsics_module.PICTURE_CORNERS == ("top_left", "top_right", "bottom_left", "bottom_right")
    middle = np.array([319.5, 239.5])

    def view_at(*offsets):
        points = (middle + np.asarray(offsets, dtype=np.float64)).astype(np.float32)
        return BoardView(0, np.arange(len(points)), points, np.zeros((len(points), 3), dtype=np.float32))

    half_diagonal = np.hypot(319.5, 239.5)
    # A corner of the board on each corner of the picture is all the way there.
    assert np.allclose(
        reach([view_at([-319.5, -239.5], [319.5, -239.5], [-319.5, 239.5], [319.5, 239.5])], SIZE), 1.0
    )
    # The distance from the middle counts, whichever way within the quarter: the middle of an edge is as far
    # as the edge is, and the furthest corner of all the views is what is kept.
    views = [view_at([-100.0, -50.0], [10.0, -30.0]), view_at([-319.5, -1.0], [3.0, -4.0])]
    assert np.allclose(
        reach(views, SIZE), [np.hypot(319.5, 1.0) / half_diagonal, np.hypot(10.0, 30.0) / half_diagonal, 0, 0]
    )
    assert np.allclose(
        reach([view_at([-30.0, 40.0], [60.0, 80.0])], SIZE), [0, 0, 50.0 / half_diagonal, 100.0 / half_diagonal]
    )
    # No view, no reach.
    assert np.array_equal(reach([], SIZE), np.zeros(4))
    # The sound fisheye sweep takes the board to within a tenth of the way of every corner.
    assert reach(FISHEYE_VIEWS, SIZE).min() > 0.9


def test_the_fisheye_focal_uncertainty_is_the_scatter_the_focal_length_really_shows_from_take_to_take():
    solved = [_fisheye(_noisy_fisheye(0.3, seed=1000 * take)) for take in range(24)]
    reported = np.mean([record["focal_uncertainty"] for record in solved])
    scatter = np.std([record["K"][0][0] for record in solved]) / FISHEYE_K[0, 0]
    assert 0.6 < scatter / reported < 1.6 and 0.0003 < reported < 0.003
    # Without noise there is nothing left over to be uncertain from; half the noise, half the uncertainty.
    assert _fisheye()["focal_uncertainty"] < 1e-5
    assert _fisheye(_noisy_fisheye(0.15))["focal_uncertainty"] == pytest.approx(reported / 2, rel=0.2)


def test_the_fisheye_record_says_how_far_out_its_corners_were_seen_and_where_the_pictures_corners_lie():
    record = _fisheye()
    seen = max(np.degrees(np.arccos(fisheye_rays(view.image_points)[:, 2])).max() for view in FISHEYE_VIEWS)
    assert record["max_field_angle_deg"] == pytest.approx(seen, abs=1e-3) and 70.0 < seen < 80.0
    assert record["picture_corner_angle_deg"] == pytest.approx(picture_corner_angle_deg(FISHEYE_CAMERA), abs=1e-3)
    assert 0.9 < record["max_field_angle_deg"] / record["picture_corner_angle_deg"] < 1.0
    # The furthest corner is that of the views the solve kept: one dropped as an outlier does not count.
    kept = [view for view in FISHEYE_VIEWS if field_angle_deg(view.image_points, FISHEYE_CAMERA).max() < 60.0]
    far = max(FISHEYE_VIEWS, key=lambda view: field_angle_deg(view.image_points, FISHEYE_CAMERA).max())
    assert len(kept) >= 8
    record = _fisheye([*kept, _scattered(far, 12.0)])
    assert record["num_views_outlier_removed"] == 1 and record["max_field_angle_deg"] < 60.0


def test_a_fisheye_solve_reads_its_tilt_from_its_poses_and_reads_what_the_corners_would_say_of_a_flat_picture():
    # Under a plain camera the corners alone show the tilt; the poses say the same of the same views.
    flat_picture = [exact_view(i, pose, dist=NO_DISTORTION) for i, pose in enumerate(POSES)]
    assert posed_tilt_spread(flat_picture, [_pose_vectors(pose) for pose in POSES]) == pytest.approx(
        tilt_spread(flat_picture), rel=1e-4
    )
    assert IDEAL_CAMERA.model == PINHOLE
    # Through the fisheye lens the corners bend, and read from them the same tilts come out as other ones.
    truth = posed_tilt_spread(FISHEYE_VIEWS, [_pose_vectors(pose) for pose in FISHEYE_POSES])
    record = _fisheye()
    assert record["tilt_spread"] == pytest.approx(truth, rel=1e-4) and 0.1 < truth < 0.25
    assert abs(tilt_spread(FISHEYE_VIEWS) - truth) > 0.2 * truth
    # A single view has nothing to differ from, and copies of one view differ in nothing.
    assert posed_tilt_spread(FISHEYE_VIEWS[:1], [_pose_vectors(FISHEYE_POSES[0])]) == 0.0
    copies = [fisheye_view(i, FISHEYE_POSES[3], noise_px=0.2) for i in range(12)]
    assert _fisheye(copies)["tilt_spread"] < 0.002
    with pytest.raises(ValueError, match="zip"):
        posed_tilt_spread(FISHEYE_VIEWS[:3], [_pose_vectors(FISHEYE_POSES[0])])


def _flat_on_take(seed, count=10):
    """Boards square to the fisheye camera's axis, slid about and rolled: nothing in them fixes the lens."""
    rng = np.random.default_rng(seed)
    poses = [
        board_pose(0, 0, rng.uniform(-180, 180), (rng.uniform(-0.25, 0.25), rng.uniform(-0.18, 0.18), depth))
        for depth in rng.uniform(0.22, 0.4, count)
    ]
    views = [fisheye_view(i, pose, noise_px=0.3, seed=seed) for i, pose in enumerate(poses)]
    return [view for view in views if view.corners >= 5 and view.spans_plane]


@pytest.mark.parametrize("seed", range(12))
def test_flat_on_boards_under_a_fisheye_lens_are_refused_in_words_or_graded_bad_and_never_raise(seed):
    try:
        record = _fisheye(_flat_on_take(seed))
    except CalibrationError as refused:
        assert str(refused).startswith(("The intrinsics could not be solved", "Only "))
        return
    graded = grade_calibration(record, None)["intrinsics"]
    assert graded["grade"] == "bad" and graded["installable"] is False
    assert record["focal_uncertainty"] is None or record["focal_uncertainty"] > 0.01


def test_copies_of_one_fisheye_view_fit_to_a_fraction_of_a_pixel_and_are_not_installed():
    copies = [fisheye_view(i, FISHEYE_POSES[3], noise_px=0.3) for i in range(20)]
    record = _fisheye(copies)
    # Every corner fits, and nothing in twenty looks at one view says what lens took them.
    assert record["rms_calibrate_camera"] < 0.5 and record["num_views_used"] == 20
    assert record["tilt_spread"] < 0.002 and record["corner_coverage"] < 0.5
    part = grade_calibration(record, None)["intrinsics"]
    assert part["grade"] == "bad" and part["installable"] is False
    assert "its views hardly differ in tilt" in part["not_installable_reason"]


def _slopes(monkeypatch, parameters):
    """Make every view's projection report the given slopes with the camera's parameters."""
    real = intrinsics_module.posed_projection

    def faked(object_points, rvec, tvec, camera):
        projected, pose, slopes = real(object_points, rvec, tvec, camera)
        return projected, pose, parameters(slopes)

    monkeypatch.setattr(intrinsics_module, "posed_projection", faked)


def test_a_parameter_the_views_do_not_move_with_or_slopes_past_all_measure_leave_no_uncertainty(monkeypatch):
    uncertainty = intrinsics_module._focal_uncertainty
    views, poses = _noisy_fisheye(0.3), [_pose_vectors(pose) for pose in FISHEYE_POSES]
    assert 0.0003 < uncertainty(views, FISHEYE_CAMERA, poses) < 0.003

    def blind_to_the_last(slopes):
        slopes = slopes.copy()
        slopes[:, -1] = 0.0
        return slopes

    # No corner moves with the last coefficient: its share of the information is nothing at all.
    _slopes(monkeypatch, blind_to_the_last)
    assert uncertainty(views, FISHEYE_CAMERA, poses) is None
    # Slopes that are finite and absurd overflow when squared; that is no uncertainty either, and no warning.
    _slopes(monkeypatch, lambda slopes: slopes * 1e200)
    with np.errstate(all="raise"):
        assert uncertainty(views, FISHEYE_CAMERA, poses) is None
    # Nor are slopes that are not numbers.
    _slopes(monkeypatch, lambda slopes: np.full_like(slopes, np.nan))
    assert uncertainty(views, FISHEYE_CAMERA, poses) is None


def test_views_no_corner_of_which_the_camera_gives_a_direction_have_no_furthest_field_angle():
    folding = Intrinsics(FISHEYE_K, np.array([-0.3, 0.0, 0.0, 0.0]), SIZE, {}, FISHEYE)
    rim = [_pixels([[2.0, 2.0], [637.0, 3.0], [4.0, 476.0], [636.0, 477.0]])]
    assert intrinsics_module._largest_field_angle_deg(rim, folding) is None
    inside = [_pixels([[326.0, 236.0], [400.0, 236.0]]), *rim]
    assert 14.0 < intrinsics_module._largest_field_angle_deg(inside, folding) < 16.0
