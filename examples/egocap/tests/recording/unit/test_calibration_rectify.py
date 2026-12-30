# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import stat
import struct

import cv2
import numpy as np
import pytest
from calibration_rectify_helpers import (
    DIST,
    FISHEYE_DIST,
    FISHEYE_K,
    FISHEYE_SIZE,
    SIZE,
    K,
    blob_picture,
    border_centres,
    camera_matrix,
    fisheye_intrinsics,
    fisheye_record,
    good_intrinsics,
    good_record,
    line_picture,
    peak,
    pixel_centres,
    project,
    rays,
    ridge,
    smooth_image,
)
from scipy.spatial import cKDTree

from egocap.calibration import rectify
from egocap.calibration.files import intrinsics_from_record, intrinsics_identity
from egocap.calibration.rectify import (
    ALIASING_RATIO,
    MAX_OUTPUT_SIDE_PX,
    MAX_OVERSAMPLE,
    MAX_PRINCIPAL_POINT_OFFSET,
    MAX_RECTIFICATION_RMS_PX,
    MAX_SOURCE_SIDE_PX,
    MIN_LENS_DISPLACEMENT_PX,
    OutputGeometry,
    RectificationError,
    RemapTableError,
    checked_geometry,
    fnv1a64,
    plan_rectification,
    preview_tiles,
    read_remap_table,
    rectification_problems,
    write_remap_table,
)

LENSES = ["pinhole", "fisheye"]
GREEN = (0, 255, 0)


def lens(model, **changes):
    return fisheye_intrinsics(**changes) if model == "fisheye" else good_intrinsics(**changes)


def plan_for(model, size_wh=None, **geometry):
    camera = lens(model)
    return plan_rectification(
        camera, camera.image_size_wh, OutputGeometry(size_wh or camera.image_size_wh, **geometry)
    )


def refusal(camera, geometry, source_size_wh=None, **options):
    with pytest.raises(RectificationError) as refused:
        plan_rectification(camera, source_size_wh or camera.image_size_wh, geometry, **options)
    return str(refused.value)


def seen_through(matrix, points_camera):
    """The pixels an ideal pinhole camera with this matrix images camera-frame points at."""
    points = np.asarray(points_camera, dtype=np.float64)
    return (points @ np.asarray(matrix).T)[:, :2] / points[:, 2:3]


def looked_along(matrix, pixels, depth=2.0):
    """Points ``depth`` in front of an ideal pinhole camera with this matrix that it images at ``pixels``."""
    pixels = np.asarray(pixels, dtype=np.float64)
    return np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(matrix).T * depth


def spread_pixels(size_wh, margin=0.15):
    """Pixels spread over a picture, off the pixel grid and away from its border."""
    columns, rows = np.meshgrid(
        np.linspace(margin * size_wh[0] + 0.3, (1 - margin) * size_wh[0] - 0.6, 5),
        np.linspace(margin * size_wh[1] + 0.7, (1 - margin) * size_wh[1] - 0.2, 4),
    )
    return np.stack([columns.ravel(), rows.ravel()], axis=1)


def plain_fnv1a64(data):
    """FNV-1a 64-bit written the obvious way, one byte at a time."""
    state = 0xCBF29CE484222325
    for byte in data:
        state = ((state ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return state


# --- the geometry asked for ------------------------------------------------------------------------------------


def test_a_checked_geometry_holds_plain_values_and_a_read_only_matrix():
    matrix = [[400, 0, 319.5], [0, 400, 239.5], [0, 0, 1]]
    checked = checked_geometry(OutputGeometry([np.int64(640), 480], np.float32(0.5), 2, np.True_, matrix))
    assert checked.size_wh == (640, 480) and all(type(side) is int for side in checked.size_wh)
    assert (checked.balance, checked.fov_scale, checked.allow_border) == (0.5, 2.0, True)
    assert (
        type(checked.balance) is float and type(checked.fov_scale) is float and type(checked.allow_border) is bool
    )
    assert np.array_equal(checked.K, matrix) and not checked.K.flags.writeable


def test_a_geometry_defaults_to_only_what_the_source_supplies_with_no_borders_and_no_stated_matrix():
    geometry = OutputGeometry((640, 480))
    assert (geometry.balance, geometry.fov_scale, geometry.allow_border, geometry.K) == (0.0, 1.0, False, None)
    # And to the correction making the picture asked for itself.
    assert geometry.oversample == 1 and checked_geometry(geometry).oversample == 1


@pytest.mark.parametrize(
    "size, reason",
    [
        (None, "two positive whole numbers of pixels"),
        (640, "two positive whole numbers of pixels"),
        ((640,), "two positive whole numbers of pixels"),
        ((640, 480, 3), "two positive whole numbers of pixels"),
        ((640.0, 480), "two positive whole numbers of pixels"),
        ((True, 480), "two positive whole numbers of pixels"),
        (("640", "480"), "two positive whole numbers of pixels"),
        ((0, 480), "two positive whole numbers of pixels"),
        ((640, -2), "two positive whole numbers of pixels"),
        ((MAX_OUTPUT_SIDE_PX + 2, 480), f"at most {MAX_OUTPUT_SIDE_PX} pixels a side"),
        ((641, 480), "must be even in both directions, and 641x480 is not"),
        ((640, 481), "must be even in both directions, and 640x481 is not"),
    ],
)
def test_an_output_size_that_is_not_two_even_whole_numbers_within_bounds_is_refused(size, reason):
    with pytest.raises(RectificationError, match=reason) as refused:
        checked_geometry(OutputGeometry(size))
    assert str(refused.value).startswith("the output size ")


def test_the_largest_output_side_is_accepted():
    assert checked_geometry(OutputGeometry((MAX_OUTPUT_SIDE_PX, 2))).size_wh == (MAX_OUTPUT_SIDE_PX, 2)


@pytest.mark.parametrize("oversample", [0, -1, MAX_OVERSAMPLE + 1, 1.5, 2.0, True, None, "2", [2]])
def test_an_oversample_that_is_not_a_whole_number_the_bridge_can_divide_by_is_refused(oversample):
    with pytest.raises(RectificationError) as refused:
        checked_geometry(OutputGeometry((640, 480), oversample=oversample))
    assert str(refused.value) == "the oversample must be a whole number from 1 to 8"


def test_every_oversample_the_bridge_can_divide_by_is_accepted_as_a_plain_whole_number():
    assert MAX_OVERSAMPLE == 8
    for oversample in range(1, MAX_OVERSAMPLE + 1):
        assert checked_geometry(OutputGeometry((320, 240), oversample=oversample)).oversample == oversample
    checked = checked_geometry(OutputGeometry((320, 240), oversample=np.int64(3)))
    assert checked.oversample == 3 and type(checked.oversample) is int


def test_the_maps_of_an_oversampled_picture_are_bounded_as_any_output_is():
    # 1024 pixels a side four times over is the largest side the maps may have.
    assert checked_geometry(OutputGeometry((1024, 768), oversample=4)).oversample == 4
    with pytest.raises(RectificationError) as refused:
        checked_geometry(OutputGeometry((1024, 768), oversample=5))
    assert str(refused.value) == (
        "the output size times the oversample may be at most 4096 pixels a side, and 1024x768 times 5 is more"
    )
    with pytest.raises(RectificationError, match="768x1026 times 4 is more"):
        checked_geometry(OutputGeometry((768, 1026), oversample=4))


@pytest.mark.parametrize("balance", [-0.01, 1.01, float("nan"), float("inf"), "0.5", True, None])
def test_a_balance_that_is_not_a_number_from_0_to_1_is_refused(balance):
    with pytest.raises(RectificationError, match="the balance must be a number from 0 .* to 1"):
        checked_geometry(OutputGeometry((640, 480), balance=balance))


@pytest.mark.parametrize("fov_scale", [0, -1.0, float("nan"), float("inf"), "1", False, None])
def test_a_field_of_view_scale_that_is_not_a_number_above_0_is_refused(fov_scale):
    with pytest.raises(RectificationError, match="the field-of-view scale must be a number above 0"):
        checked_geometry(OutputGeometry((640, 480), fov_scale=fov_scale))


@pytest.mark.parametrize("allow_border", ["false", 1, 0, None])
def test_allowing_borders_is_refused_unless_it_is_plainly_true_or_false(allow_border):
    with pytest.raises(RectificationError, match="allowing borders must be true or false"):
        checked_geometry(OutputGeometry((640, 480), allow_border=allow_border))


@pytest.mark.parametrize(
    "matrix",
    [
        "a matrix",
        {"fx": 400},
        [[400, 0, 320], [0, 400]],
        [[400, 0, 320], [0, 400, 240]],
        [[400, 0, float("nan")], [0, 400, 240], [0, 0, 1]],
        [[0, 0, 320], [0, 400, 240], [0, 0, 1]],
        [[400, 0, 320], [0, -400, 240], [0, 0, 1]],
        [[400, 0.5, 320], [0, 400, 240], [0, 0, 1]],
        [[400, 0, 320], [0.5, 400, 240], [0, 0, 1]],
        [[400, 0, 320], [0, 400, 240], [0, 0.001, 1]],
        [[400, 0, 320], [0, 400, 240], [0, 0, 2]],
    ],
)
def test_a_stated_output_matrix_that_is_not_an_ideal_pinhole_cameras_is_refused(matrix):
    with pytest.raises(RectificationError) as refused:
        checked_geometry(OutputGeometry((640, 480), K=matrix))
    assert str(refused.value) == (
        "the output camera matrix must be 3x3 with positive focal lengths, no skew and a last row of 0 0 1"
    )


def test_a_geometry_is_read_from_and_written_as_a_plan_file_entry():
    entry = {
        "enabled": True,
        "output_size_wh": [1920, 1440],
        "balance": 0.25,
        "fov_scale": 1.5,
        "allow_border": True,
        "K": [[900.0, 0.0, 959.5], [0.0, 900.0, 719.5], [0.0, 0.0, 1.0]],
        "oversample": 2,
    }
    geometry = OutputGeometry.from_record(entry)
    assert geometry.oversample == 2
    assert geometry.record() == {key: value for key, value in entry.items() if key != "enabled"}
    assert json.loads(json.dumps(geometry.record())) == geometry.record()


def test_an_entry_that_gives_only_a_size_takes_the_defaults():
    assert OutputGeometry.from_record({"output_size_wh": [640, 480]}).record() == {
        "output_size_wh": [640, 480],
        "balance": 0.0,
        "fov_scale": 1.0,
        "allow_border": False,
        "K": None,
        "oversample": 1,
    }


def test_an_entry_whose_oversample_is_no_whole_number_is_refused_when_it_is_checked_and_never_read_as_one():
    for stated in (None, "2", 2.0, 0):
        with pytest.raises(RectificationError, match="the oversample must be a whole number from 1 to 8"):
            OutputGeometry.from_record({"output_size_wh": [640, 480], "oversample": stated}).record()


@pytest.mark.parametrize("entry", [None, [640, 480], "640x480"])
def test_an_entry_that_is_not_an_object_is_refused(entry):
    with pytest.raises(RectificationError, match="a camera's rectification choice must be an object"):
        OutputGeometry.from_record(entry)


def test_an_entry_without_a_size_is_refused_when_it_is_checked():
    with pytest.raises(RectificationError, match="the output size must be two positive whole numbers"):
        OutputGeometry.from_record({"balance": 0.5}).record()


# --- the gates on a calibration record -------------------------------------------------------------------------


@pytest.mark.parametrize("record", [good_record(), fisheye_record()])
def test_a_record_of_an_excellent_charuco_solve_of_a_lens_that_bends_light_has_no_problems(record):
    assert rectification_problems(record) == []


def test_a_solve_just_under_the_error_threshold_has_no_problems():
    assert rectification_problems(good_record(rms_calibrate_camera=MAX_RECTIFICATION_RMS_PX - 0.001)) == []


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"rms_calibrate_camera": None}, "does not record its solve error"),
        ({"rms_calibrate_camera": "0.2"}, "does not record its solve error"),
        ({"rms_calibrate_camera": True}, "does not record its solve error"),
        ({"rms_calibrate_camera": float("nan")}, "does not record its solve error"),
        ({"rms_calibrate_camera": -0.1}, "does not record its solve error"),
        ({"rms_calibrate_camera": MAX_RECTIFICATION_RMS_PX}, "the solve error is 0.50 px"),
        ({"rms_calibrate_camera": 1.37}, "the solve error is 1.37 px, and rectification needs one under 0.5 px"),
        ({"charuco_squares": None}, "does not record a ChArUco board"),
        ({"charuco_squares": []}, "does not record a ChArUco board"),
        ({"model": None}, "does not say which lens model it was solved with"),
        ({"K": camera_matrix(-500.0).tolist()}, "the calibration's focal lengths are not positive"),
        ({"K": None}, "the calibration: K must be a finite 3x3 matrix"),
        ({"dist_coeffs": ["a", "b"]}, "the calibration: dist_coeffs is not numeric"),
        ({"image_size_wh": [640]}, "the calibration: image_size_wh must be two positive whole numbers"),
        ({"model": "equidistant"}, 'the calibration: model must be "pinhole" or "fisheye"'),
    ],
)
def test_each_reason_a_record_must_not_drive_rectification_is_reported(changes, reason):
    problems = rectification_problems(good_record(**changes))
    assert any(reason in problem for problem in problems)
    # A model nobody knows is both unnamed and unreadable; every other fault is one problem.
    assert len(problems) == (2 if changes.get("model") == "equidistant" else 1)


def test_a_record_with_nothing_to_vouch_for_it_is_refused_for_every_reason_at_once():
    problems = rectification_problems({})
    assert len(problems) == 4 and problems[-1] == "the calibration: K must be a finite 3x3 matrix"


@pytest.mark.parametrize(
    "record",
    [
        good_record(dist_coeffs=[0.004, -0.002, 0.0001, 0.0001, 0.0]),
        # The fisheye coefficients of a lens with no distortion at all are the series of the tangent: not small.
        fisheye_record(K=K.tolist(), image_size_wh=list(SIZE), dist_coeffs=[1 / 3, 2 / 15, 17 / 315, 62 / 2835]),
    ],
)
def test_a_model_that_barely_moves_any_point_is_taken_for_a_solve_of_corrected_video(record):
    (problem,) = rectification_problems(record)
    assert "the calibration was probably made on video that was already corrected" in problem
    assert f"a lens to correct moves it {MIN_LENS_DISPLACEMENT_PX:g} px or more" in problem


def test_an_ideal_fisheye_whose_coefficients_are_all_zero_bends_light_and_is_accepted():
    assert rectification_problems(fisheye_record(dist_coeffs=[0.0, 0.0, 0.0, 0.0])) == []


def test_the_displacement_judged_is_the_one_three_quarters_of_the_picture_stay_under():
    # Radial distortion of k1 alone moves a point by focal * k1 * r**3, r being where it would be without the
    # lens, so the measure can be worked out by hand on a grid that reaches the picture's border.
    k1, focal = -0.05, 600.0
    camera = good_intrinsics(K=camera_matrix(focal, 319.5, 239.5).tolist(), dist_coeffs=[k1, 0.0, 0.0, 0.0, 0.0])
    columns, rows = np.meshgrid(np.linspace(0, SIZE[0] - 1, 33), np.linspace(0, SIZE[1] - 1, 33))
    undistorted = rays(np.stack([columns.ravel(), rows.ravel()], axis=1), camera)
    moved = focal * abs(k1) * (np.hypot(undistorted[:, 0], undistorted[:, 1]) / undistorted[:, 2]) ** 3
    assert rectify._lens_displacement_px(camera) == pytest.approx(np.percentile(moved, 75), rel=1e-6)
    # The corners, where a solve extrapolates, do not decide it.
    assert np.percentile(moved, 75) < moved.max() / 2


def test_a_lens_just_over_the_displacement_threshold_is_accepted_and_one_just_under_refused():
    def record(k1):
        return good_record(K=camera_matrix(600.0, 319.5, 239.5).tolist(), dist_coeffs=[k1, 0.0, 0.0, 0.0, 0.0])

    def moved(k1):
        return rectify._lens_displacement_px(intrinsics_from_record(record(k1), "x.json"))

    k1 = -0.05 * MIN_LENS_DISPLACEMENT_PX / moved(-0.05)
    assert moved(1.05 * k1) > MIN_LENS_DISPLACEMENT_PX > moved(0.95 * k1)
    assert rectification_problems(record(1.05 * k1)) == [] and len(rectification_problems(record(0.95 * k1))) == 1


def scaled_record(k1, scale, portrait=False):
    """One lens with radial distortion ``k1`` behind a picture ``scale`` times 640x480, or that picture turned
    upright."""
    width, height = (480 * scale, 640 * scale) if portrait else (640 * scale, 480 * scale)
    matrix = camera_matrix(600.0 * scale, (width - 1) / 2.0, (height - 1) / 2.0)
    return good_record(K=matrix.tolist(), dist_coeffs=[k1, 0.0, 0.0, 0.0, 0.0], image_size_wh=[width, height])


@pytest.mark.parametrize("portrait", [False, True])
@pytest.mark.parametrize("scale", [1, 2, 3, 4])
def test_the_displacement_a_lens_must_reach_grows_with_the_picture_so_one_lens_is_judged_alike_at_every_size(
    scale, portrait
):
    def moved(k1, at):
        return rectify._lens_displacement_px(intrinsics_from_record(scaled_record(k1, at, portrait), "x.json"))

    # The same glass moves a point as many times more pixels as the picture has more of them.
    assert moved(-0.01, scale) == pytest.approx(scale * moved(-0.01, 1), rel=0.01)
    k1 = -0.01 * MIN_LENS_DISPLACEMENT_PX / moved(-0.01, 1)
    limit = MIN_LENS_DISPLACEMENT_PX * scale
    assert moved(1.05 * k1, scale) > limit > moved(0.95 * k1, scale)
    assert rectification_problems(scaled_record(1.05 * k1, scale, portrait)) == []
    (problem,) = rectification_problems(scaled_record(0.95 * k1, scale, portrait))
    under = moved(0.95 * k1, scale)
    assert problem == (
        f"the lens model moves three quarters of the picture less than {under:.1f} px from where a lens without "
        f"distortion would put it, and a lens to correct moves it {limit:g} px or more at this picture size: the "
        "calibration was probably made on video that was already corrected, and a lens that bends this little "
        "needs no correcting"
    )
    # Held to the limit of a 640-pixel picture, as a fixed limit would, this solve of a large picture passes.
    assert scale == 1 or under > MIN_LENS_DISPLACEMENT_PX


def test_a_solve_of_corrected_video_at_three_times_the_size_reads_three_times_as_far_and_is_still_refused():
    # A small residual distortion, as a solve of already corrected video comes out with: 2 px at 640 wide.
    def moved(scale):
        return rectify._lens_displacement_px(intrinsics_from_record(scaled_record(k1, scale), "x.json"))

    k1 = -0.01 * 2.0 / rectify._lens_displacement_px(intrinsics_from_record(scaled_record(-0.01, 1), "x.json"))
    assert moved(1) == pytest.approx(2.0, rel=0.03) and moved(3) == pytest.approx(6.0, rel=0.03)
    # Three times the picture reads past a limit fixed at the 4 px of a 640-pixel one.
    assert moved(3) > MIN_LENS_DISPLACEMENT_PX > moved(1)
    for scale, limit in ((1, 4), (3, 12), (4, 16)):
        (problem,) = rectification_problems(scaled_record(k1, scale))
        assert f"moves it {limit} px or more at this picture size" in problem and "already corrected" in problem


def test_a_lens_model_that_holds_nowhere_in_its_picture_is_refused_as_such():
    far_off = fisheye_record(K=camera_matrix(280.0, 5.0e6, 5.0e6).tolist())
    assert rectification_problems(far_off) == [
        "the calibration's lens model does not hold anywhere in its picture"
    ]


def board_views(camera_K, size_wh, rng, noise_px, count=18):
    """Corner sets of a flat board seen by a camera with no distortion, with detection noise."""
    columns, rows = np.meshgrid(np.arange(1, 8), np.arange(1, 6))
    board = np.stack([columns.ravel() * 0.05, rows.ravel() * 0.05, np.zeros(columns.size)], axis=1)
    views = []
    while len(views) < count:
        turn = cv2.Rodrigues(np.radians(rng.uniform(-30, 30, 3)))[0]
        aim = np.array([rng.uniform(0.1, 0.9) * size_wh[0], rng.uniform(0.1, 0.9) * size_wh[1]])
        middle = looked_along(camera_K, [aim], depth=rng.uniform(0.4, 0.8))[0]
        placed = (board - board.mean(axis=0)) @ turn.T + middle
        pixels = seen_through(camera_K, placed)
        inside = (pixels > 2).all(axis=1) & (pixels[:, 0] < size_wh[0] - 3) & (pixels[:, 1] < size_wh[1] - 3)
        if inside.sum() >= 12:
            noisy = pixels[inside] + rng.normal(0.0, noise_px, (int(inside.sum()), 2))
            views.append((board[inside].astype(np.float32), noisy.astype(np.float32)))
    return views


def test_corrected_video_calibrated_again_in_either_model_is_refused_though_its_fisheye_coefficients_are_large():
    size, truth = (960, 720), camera_matrix(600.0, 479.5, 359.5)
    views = board_views(truth, size, np.random.default_rng(5), noise_px=0.15)
    objects, images = [view[0] for view in views], [view[1] for view in views]
    rms, solved_K, solved_dist, _rotations, _translations = cv2.calibrateCamera(objects, images, size, None, None)
    pinhole = good_record(
        K=solved_K.tolist(),
        dist_coeffs=solved_dist.ravel().tolist(),
        image_size_wh=list(size),
        rms_calibrate_camera=rms,
    )
    flags = (
        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    )
    fisheye_rms, fisheye_K, fisheye_dist, _rotations, _translations = cv2.fisheye.calibrate(
        [points.reshape(1, -1, 3).astype(np.float64) for points in objects],
        [points.reshape(1, -1, 2).astype(np.float64) for points in images],
        size,
        truth.copy(),
        np.zeros((4, 1)),
        flags=flags,
    )
    fisheye = fisheye_record(
        K=fisheye_K.tolist(),
        dist_coeffs=fisheye_dist.ravel().tolist(),
        image_size_wh=list(size),
        rms_calibrate_camera=fisheye_rms,
    )
    assert rms < MAX_RECTIFICATION_RMS_PX and fisheye_rms < MAX_RECTIFICATION_RMS_PX
    # A test of the coefficients' size would pass the fisheye solve: its first one is near a third.
    assert abs(fisheye_dist.ravel()[0]) > 0.2
    for record in (pinhole, fisheye):
        (problem,) = rectification_problems(record)
        assert "already corrected" in problem


# --- the plan against the truth --------------------------------------------------------------------------------

VIEWS = [
    {},
    {"size_wh": (480, 360), "balance": 1.0, "allow_border": True},
    {"size_wh": (640, 360), "balance": 0.5, "fov_scale": 1.2, "allow_border": True},
]


@pytest.mark.parametrize("model", LENSES)
@pytest.mark.parametrize("view", VIEWS)
def test_every_output_pixel_samples_the_source_where_the_lens_images_the_ray_the_output_matrix_gives_it(
    model, view
):
    camera, plan = lens(model), plan_for(model, **view)
    truth = project(looked_along(plan.K, pixel_centres(plan.size_wh)), camera)
    sampled = np.stack([plan.map_x.ravel(), plan.map_y.ravel()], axis=1)
    assert np.abs(sampled - truth).max() < 1e-3
    assert plan.map_x.dtype == np.float32 and plan.map_x.shape == plan.size_wh[::-1] == plan.map_y.shape


@pytest.mark.parametrize("model", LENSES)
@pytest.mark.parametrize("view", VIEWS)
def test_a_known_world_point_lands_in_the_corrected_picture_at_the_pixel_the_output_matrix_predicts(model, view):
    camera, plan = lens(model), plan_for(model, **view)
    points = looked_along(plan.K, spread_pixels(plan.size_wh))
    in_source = project(points, camera)
    points = points[((in_source > 12) & (in_source < np.array(camera.image_size_wh) - 13)).all(axis=1)]
    assert len(points) >= 12
    corrected = plan.remap(blob_picture(camera, points))
    predicted = seen_through(plan.K, points)
    error = [np.linalg.norm(peak(corrected, pixel) - pixel) for pixel in predicted]
    # Half a pixel would be a pixel-centre convention gone wrong; what is left is the estimate of a blob's top.
    assert max(error) < 0.2 and np.mean(error) < 0.06


@pytest.mark.parametrize("model", LENSES)
@pytest.mark.parametrize("normal", [(0.05, 1.0, -0.3), (-0.1, 1.0, 0.25), (0.15, 1.0, 0.33)])
def test_a_straight_line_of_the_world_is_bent_in_the_source_and_straight_in_the_corrected_picture(model, normal):
    camera, plan = lens(model), plan_for(model)
    source = line_picture(camera, normal, width_rad=0.012)
    columns, rows = ridge(source)
    bend = np.abs(rows - np.polyval(np.polyfit(columns, rows, 1), columns)).max()
    assert len(columns) > 200 and bend > 3.0

    columns, rows = ridge(plan.remap(source))
    assert len(columns) > 400
    assert np.abs(rows - np.polyval(np.polyfit(columns, rows, 1), columns)).max() < 0.1
    # And it is the line the output matrix predicts: the plane's normal seen through the matrix.
    a, b, c = np.asarray(normal) @ np.linalg.inv(plan.K)
    assert np.abs(rows + (a * columns + c) / b).max() < 0.15


DECENTRED = {
    "pinhole": {
        "K": camera_matrix(500.0, 342.0, 226.0).tolist(),
        "dist_coeffs": [-0.3, 0.1, 0.002, -0.003, -0.02],
    },
    "fisheye": {"K": camera_matrix(320.0 / np.radians(65.0), 300.0, 262.0).tolist()},
    "pincushion": {"dist_coeffs": [0.2, 0.05, 0.0, 0.0, 0.0]},
}


@pytest.mark.parametrize("model", LENSES)
@pytest.mark.parametrize("decentred", [False, True])
@pytest.mark.parametrize("size_wh", [None, (480, 360), (640, 360), (320, 480)])
def test_balance_0_without_borders_leaves_no_output_pixel_without_a_source_pixel_and_reaches_the_sources_edge(
    model, decentred, size_wh
):
    camera = lens(model, **(DECENTRED[model] if decentred else {}))
    width, height = camera.image_size_wh
    plan = plan_rectification(camera, camera.image_size_wh, OutputGeometry(size_wh or camera.image_size_wh))
    assert plan.outside_share == 0.0 and not plan.outside.any()
    assert plan.map_x.min() >= 0 and plan.map_x.max() <= width - 1
    assert plan.map_y.min() >= 0 and plan.map_y.max() <= height - 1
    # The view is the largest such: a source-size one comes within about a pixel of the source's edge.
    if size_wh is None:
        slack = np.minimum.reduce([plan.map_x, width - 1 - plan.map_x, plan.map_y, height - 1 - plan.map_y])
        assert slack.min() < 1.5
    # No pixel was blended with the border either: a white picture stays white all over.
    assert plan.remap(np.full((height, width), 255, np.uint8)).min() == 255


def test_balance_0_holds_for_a_pincushion_lens_whose_corners_are_what_limits_the_view():
    camera = good_intrinsics(**DECENTRED["pincushion"])
    plan = plan_rectification(camera, SIZE, OutputGeometry(SIZE))
    assert plan.outside_share == 0.0 and plan.source_pixels_per_output_pixel.centre < 1.0


def in_output(plan, source_pixels):
    """Where pixels of the source land in the corrected picture, by the truth of the lens."""
    return seen_through(plan.K, rays(source_pixels, plan.calibration))


def test_balance_1_keeps_every_pixel_of_a_radial_tangential_source_inside_the_corrected_picture():
    for changes in ({}, DECENTRED["pinhole"], DECENTRED["pincushion"]):
        camera = good_intrinsics(**changes)
        plan = plan_rectification(camera, SIZE, OutputGeometry(SIZE, balance=1.0, allow_border=True))
        landed = in_output(plan, border_centres(SIZE))
        # The picture's extent runs half a pixel past its outermost pixel centres.
        low, high = landed.min(axis=0), landed.max(axis=0)
        assert (low >= -0.5 - 1e-6).all() and (high <= np.array(SIZE) - 0.5 + 1e-6).all()
        # And no wider than that needs: the source touches the extent somewhere.
        assert min(np.min(low + 0.5), np.min(np.array(SIZE) - 0.5 - high)) < 1e-3
        assert plan.outside_share > 0.0


def test_balance_1_keeps_a_fisheyes_whole_width_and_height_and_leaves_out_the_corners_no_pinhole_picture_holds():
    for changes in ({}, DECENTRED["fisheye"]):
        camera = fisheye_intrinsics(**changes)
        plan = plan_rectification(
            camera, FISHEYE_SIZE, OutputGeometry(FISHEYE_SIZE, balance=1.0, allow_border=True)
        )
        right, bottom = FISHEYE_SIZE[0] - 1.0, FISHEYE_SIZE[1] - 1.0
        landed = in_output(plan, [[right / 2, 0], [right, bottom / 2], [right / 2, bottom], [0, bottom / 2]])
        low, high = landed.min(axis=0), landed.max(axis=0)
        assert (low >= -0.5 - 1e-6).all() and (high <= np.array(FISHEYE_SIZE) - 0.5 + 1e-6).all()
        assert min(np.min(low + 0.5), np.min(np.array(FISHEYE_SIZE) - 0.5 - high)) < 1e-3
        corners = in_output(plan, [[0, 0], [right, 0], [0, bottom], [right, bottom]])
        assert ((corners < -0.5) | (corners > np.array(FISHEYE_SIZE) - 0.5)).any(axis=1).all()


@pytest.mark.parametrize("model", LENSES)
def test_a_balance_between_gives_a_view_between_and_pixels_stay_square_at_every_balance(model):
    camera = lens(model)
    plans = [plan_for(model, balance=balance, allow_border=True) for balance in (0.0, 0.3, 1.0)]
    focals = [plan.K[0, 0] for plan in plans]
    assert focals[0] > focals[1] > focals[2]
    assert focals[1] == pytest.approx(0.7 * focals[0] + 0.3 * focals[2], rel=0.02)
    fields = [plan.field_of_view_deg for plan in plans]
    assert fields[0][0] < fields[1][0] < fields[2][0] and fields[0][1] < fields[1][1] < fields[2][1]
    for plan in plans:
        assert plan.K[0, 0] / plan.K[1, 1] == pytest.approx(camera.K[0, 0] / camera.K[1, 1], rel=1e-12)
        assert plan.K[0, 1] == 0 and plan.K[2].tolist() == [0, 0, 1]


def test_a_lens_with_unequal_focal_lengths_keeps_their_ratio():
    uneven = camera_matrix()
    uneven[1, 1] = 520.0
    plan = plan_rectification(good_intrinsics(K=uneven.tolist()), SIZE, OutputGeometry(SIZE))
    assert plan.K[0, 0] / plan.K[1, 1] == pytest.approx(500.0 / 520.0, rel=1e-12) and plan.outside_share == 0.0


@pytest.mark.parametrize("model", LENSES)
def test_an_output_of_another_size_is_the_source_size_view_scaled_to_cover_it_and_cut_equally_from_both_sides(
    model,
):
    camera = lens(model, **DECENTRED[model])
    width, height = camera.image_size_wh
    whole = plan_rectification(camera, (width, height), OutputGeometry((width, height))).K
    for out_width, out_height in [(width // 2, height // 2), (width, 360), (320, height), (1280, 2 * height)]:
        scale = max(out_width / width, out_height / height)
        covered = plan_rectification(camera, (width, height), OutputGeometry((out_width, out_height))).K
        assert covered[0, 0] == pytest.approx(scale * whole[0, 0]) and covered[1, 1] == pytest.approx(
            scale * whole[1, 1]
        )
        # The centre of the source-size view lands on the centre of the output.
        assert covered[0, 2] == pytest.approx(scale * (whole[0, 2] - (width - 1) / 2) + (out_width - 1) / 2)
        assert covered[1, 2] == pytest.approx(scale * (whole[1, 2] - (height - 1) / 2) + (out_height - 1) / 2)


@pytest.mark.parametrize("model", LENSES)
def test_the_field_of_view_scale_widens_the_view_about_its_centre(model):
    camera = lens(model, **DECENTRED[model])
    size = camera.image_size_wh
    plain = plan_rectification(camera, size, OutputGeometry(size, allow_border=True))
    wide = plan_rectification(camera, size, OutputGeometry(size, fov_scale=1.25, allow_border=True))
    narrow = plan_rectification(camera, size, OutputGeometry(size, fov_scale=0.8))
    assert wide.K[0, 0] == pytest.approx(plain.K[0, 0] / 1.25) and narrow.K[1, 1] == pytest.approx(
        plain.K[1, 1] / 0.8
    )
    assert wide.outside_share > 0.0 and narrow.outside_share == 0.0
    middle = np.array([[(size[0] - 1) / 2, (size[1] - 1) / 2]])
    for plan in (wide, narrow):
        assert np.allclose(looked_along(plan.K, middle), looked_along(plain.K, middle))


@pytest.mark.parametrize("model", LENSES)
def test_a_stated_matrix_is_used_exactly_and_the_balance_and_scale_take_no_part(model):
    camera = lens(model)
    stated = camera_matrix(260.0, 301.25, 250.5)
    plans = [
        plan_rectification(camera, camera.image_size_wh, OutputGeometry((600, 500), balance, scale, True, stated))
        for balance, scale in ((0.0, 1.0), (1.0, 3.0))
    ]
    assert all(np.array_equal(plan.K, stated) for plan in plans) and plans[0].plan_id == plans[1].plan_id
    assert np.array_equal(plans[0].map_x, plans[1].map_x)
    truth = project(looked_along(stated, pixel_centres((600, 500))), camera)
    assert np.abs(np.stack([plans[0].map_x.ravel(), plans[0].map_y.ravel()], axis=1) - truth).max() < 1e-3


@pytest.mark.parametrize("model", LENSES)
@pytest.mark.parametrize("divisor", [2, 4])
def test_a_calibration_solved_on_a_box_downscaled_picture_corrects_the_full_picture_through_its_divisor(
    model, divisor
):
    # The camera as it is, at full size, and a picture of known points taken with it.
    if model == "fisheye":
        size, dist = (1280, 992), FISHEYE_DIST
        full_K = camera_matrix(640.0 / np.radians(65.0), 655.0, 483.0)
        full = fisheye_intrinsics(K=full_K.tolist(), image_size_wh=list(size))
    else:
        size, dist = (1280, 960), DIST
        full_K = camera_matrix(1000.0, 652.0, 471.0)
        full = good_intrinsics(K=full_K.tolist(), image_size_wh=list(size))
    geometry = OutputGeometry((640, 480))
    from_full = plan_rectification(full, size, geometry)
    points = looked_along(from_full.K, spread_pixels(geometry.size_wh))
    picture = blob_picture(full, points, sigma=6.0)

    # The stream as published: box downscaled. A calibration of it is solved from where it shows the points.
    small_size = (size[0] // divisor, size[1] // divisor)
    small = cv2.resize(picture, small_size, interpolation=cv2.INTER_AREA)
    in_full = project(points, full)
    seen = np.array([peak(small, (pixel - (divisor - 1) / 2) / divisor, reach=2) for pixel in in_full])
    bent_x, bent_y = (in_full[:, 0] - full_K[0, 2]) / full_K[0, 0], (in_full[:, 1] - full_K[1, 2]) / full_K[1, 1]
    focal_x, centre_x = np.polyfit(bent_x, seen[:, 0], 1)
    focal_y, centre_y = np.polyfit(bent_y, seen[:, 1], 1)
    solved_small = lens(
        model,
        K=[[focal_x, 0.0, centre_x], [0.0, focal_y, centre_y], [0.0, 0.0, 1.0]],
        dist_coeffs=list(dist),
        image_size_wh=list(small_size),
    )

    from_small = plan_rectification(solved_small, size, geometry, calibration_divisor=divisor)
    assert from_small.calibration_divisor == divisor and from_small.source_size_wh == size
    assert np.allclose(from_small.source_K, full_K, atol=0.05)
    # The same world points go to the same output pixels, and the corrected full picture shows them there.
    predicted = seen_through(from_small.K, points)
    assert np.abs(predicted - seen_through(from_full.K, points)).max() < 0.05
    corrected = from_small.remap(picture)
    assert max(np.linalg.norm(peak(corrected, pixel) - pixel) for pixel in predicted) < 0.1
    # A calibration whose centre was off by the half-pixel term of the relation would not have passed: it
    # sends the same points a good part of a pixel elsewhere.
    shifted = [[focal_x, 0.0, centre_x - (divisor - 1) / (2 * divisor)], [0.0, focal_y, centre_y], [0.0, 0.0, 1.0]]
    without_term = lens(model, K=shifted, dist_coeffs=list(dist), image_size_wh=list(small_size))
    missed = plan_rectification(without_term, size, geometry, calibration_divisor=divisor)
    assert np.abs(seen_through(missed.K, points) - predicted).max() > 0.15


def test_the_divisor_scales_the_calibrated_matrix_by_the_box_downscale_relation():
    camera = good_intrinsics(K=camera_matrix(250.0, 160.5, 118.25).tolist(), image_size_wh=[320, 240])
    plan = plan_rectification(camera, (1280, 960), OutputGeometry((640, 480)), calibration_divisor=4)
    assert plan.source_K.tolist() == [
        [1000.0, 0.0, 4 * 160.5 + 1.5],
        [0.0, 1000.0, 4 * 118.25 + 1.5],
        [0.0, 0.0, 1.0],
    ]
    assert np.array_equal(plan.calibration.K, camera.K) and plan.calibration.image_size_wh == (320, 240)


# --- what a plan refuses ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("divisor", [0, -1, 1.5, "2", True, None])
def test_a_divisor_that_is_not_a_whole_number_of_at_least_1_is_refused(divisor):
    message = refusal(good_intrinsics(), OutputGeometry(SIZE), calibration_divisor=divisor)
    assert message == "the calibration divisor must be a whole number of at least 1"


@pytest.mark.parametrize(
    "source, divisor, reason",
    [
        ((1280, 960), 1, "the calibration was solved at 640x480, which is not the 1280x960 picture"),
        ((480, 640), 1, "the calibration was solved at 640x480, which is not the 480x640 picture"),
        ((640, 480), 2, "the calibration was solved at 640x480, which is not the 640x480 picture divided by 2"),
        ((1280, 962), 2, "the calibration was solved at 640x480, which is not the 1280x962 picture divided by 2"),
        (
            (1920, 1440),
            2,
            "the calibration was solved at 640x480, which is not the 1920x1440 picture divided by 2",
        ),
    ],
)
def test_a_picture_that_is_not_the_calibrations_own_by_the_declared_divisor_is_refused_never_scaled(
    source, divisor, reason
):
    assert refusal(good_intrinsics(), OutputGeometry(SIZE), source, calibration_divisor=divisor) == reason


@pytest.mark.parametrize(
    "source, reason",
    [
        ((640,), "the source size must be two positive whole numbers of pixels"),
        ("640x480", "the source size must be two positive whole numbers of pixels"),
        ((MAX_SOURCE_SIDE_PX + 1, 480), f"the source size may be at most {MAX_SOURCE_SIDE_PX} pixels a side"),
    ],
)
def test_a_source_size_that_is_not_two_whole_numbers_within_bounds_is_refused(source, reason):
    assert refusal(good_intrinsics(), OutputGeometry(SIZE), source) == reason


def test_every_reason_a_calibration_cannot_be_used_is_told_in_one_refusal():
    camera = good_intrinsics(rms_calibrate_camera=0.9, charuco_squares=None, model=None)
    message = refusal(camera, OutputGeometry(SIZE), (1280, 720))
    assert message.split("; ") == [
        "the solve error is 0.90 px, and rectification needs one under 0.5 px",
        "the calibration does not record a ChArUco board, so how it was made is unknown",
        "the calibration does not say which lens model it was solved with",
        "the calibration was solved at 640x480, which is not the 1280x720 picture",
    ]


def test_a_calibration_of_corrected_video_is_refused_by_the_plan_too():
    camera = good_intrinsics(dist_coeffs=[0.004, -0.002, 0.0001, 0.0001, 0.0])
    assert "already corrected" in refusal(camera, OutputGeometry(SIZE))


def test_a_geometry_fault_is_told_before_anything_about_the_calibration():
    camera = good_intrinsics(rms_calibrate_camera=0.9)
    assert refusal(camera, OutputGeometry((641, 480))).startswith("the output size must be even")


CANNOT_FIT = "the lens model cannot be followed to the picture's edge"
#: What calibrating again can do about a model that ends short of the view: more of the board at the edge for
#: either model, and for the radial-tangential one the model that does follow a wide lens there.
TO_THE_EDGE = "calibrate again taking the board to the picture's edge"
OR_FISHEYE = f"{TO_THE_EDGE}, or solve the lens under the fisheye model"


def calibrate_again(camera):
    return OR_FISHEYE if camera.model == "pinhole" else TO_THE_EDGE


@pytest.mark.parametrize(
    "camera",
    [
        # The picture's edge is more than 90 degrees off the axis of an equidistant lens.
        fisheye_intrinsics(K=camera_matrix(320.0 / np.radians(92.0), 319.5, 247.5).tolist(), dist_coeffs=[0] * 4),
        # The fisheye model turns over before the picture's edge.
        fisheye_intrinsics(dist_coeffs=[-0.2, 0.0, 0.0, 0.0]),
        # The radial-tangential model turns over just inside the picture's corners.
        good_intrinsics(K=camera_matrix(400.0).tolist()),
    ],
)
def test_a_lens_model_that_does_not_reach_the_pictures_edge_cannot_have_a_view_fitted_from_a_balance(camera):
    for balance in (0.0, 1.0):
        geometry = OutputGeometry(camera.image_size_wh, balance=balance, allow_border=True)
        message = refusal(camera, geometry)
        assert message.startswith(CANNOT_FIT) and "state the output camera matrix" in message
        # More of the board cannot make a radial-tangential model follow a wide lens; the other model can.
        assert message.endswith(f"state the output camera matrix, or {calibrate_again(camera)}")
        assert ("fisheye model" in message) == (camera.model == "pinhole")


def test_a_model_that_turns_over_near_the_corners_still_corrects_a_stated_view_that_stays_inside_the_turn():
    camera = good_intrinsics(K=camera_matrix(400.0).tolist())
    plan = plan_rectification(camera, SIZE, OutputGeometry(SIZE, K=camera_matrix(400.0, 319.5, 239.5)))
    truth = project(looked_along(plan.K, pixel_centres(SIZE)), camera)
    assert plan.outside_share == 0.0 and np.abs(plan.map_x.ravel() - truth[:, 0]).max() < 1e-3


@pytest.mark.parametrize(
    "camera, stated",
    [
        (good_intrinsics(K=camera_matrix(400.0).tolist()), camera_matrix(200.0, 319.5, 239.5)),
        (fisheye_intrinsics(dist_coeffs=[-0.2, 0.0, 0.0, 0.0]), camera_matrix(100.0, 319.5, 247.5)),
    ],
)
def test_a_view_that_reaches_past_where_the_model_turns_over_would_show_the_scene_mirrored_and_is_refused(
    camera, stated
):
    for allow_border in (False, True):
        message = refusal(camera, OutputGeometry(camera.image_size_wh, allow_border=allow_border, K=stated))
        assert message == (
            "part of the corrected picture would show the scene mirrored: the lens model turns over inside the "
            f"view; narrow the view, or {calibrate_again(camera)}"
        )


@pytest.mark.parametrize("model", LENSES)
def test_output_pixels_with_no_source_pixel_are_refused_with_their_share_unless_borders_are_allowed(model):
    camera = lens(model)
    size = camera.image_size_wh
    allowed = plan_rectification(camera, size, OutputGeometry(size, balance=1.0, allow_border=True))
    assert 0.05 < allowed.outside_share < 0.5 and allowed.outside_share == pytest.approx(allowed.outside.mean())
    message = refusal(camera, OutputGeometry(size, balance=1.0))
    assert message == (
        f"{100 * allowed.outside_share:.1f}% of the corrected picture has no source pixel; lower the balance or "
        "the field-of-view scale, or allow borders"
    )


@pytest.mark.parametrize("model", LENSES)
def test_a_refusal_for_pixels_without_a_source_names_only_what_the_view_was_made_from(model):
    camera = lens(model)
    size = camera.image_size_wh
    # At balance 0 there is no balance left to lower.
    tight = refusal(camera, OutputGeometry(size, fov_scale=1.2))
    assert tight.endswith("has no source pixel; lower the field-of-view scale, or allow borders")
    # A stated matrix used neither the balance nor the scale, whatever they are set to.
    wide = plan_rectification(camera, size, OutputGeometry(size, balance=1.0, fov_scale=1.2, allow_border=True))
    stated = refusal(camera, OutputGeometry(size, balance=0.3, fov_scale=0.5, K=wide.K))
    assert stated.endswith("has no source pixel; change the output camera matrix, or allow borders")


@pytest.mark.parametrize(
    ("part", "said"),
    [
        (0.5, "50.0%"),
        (0.152, "15.2%"),
        (0.01, "1.0%"),
        (0.0015, "0.15%"),
        (0.0001, "0.01%"),
        (3.6e-7, "under 0.01%"),
        (0.0, "0%"),
        (0.9999, "100.0%"),
    ],
)
def test_a_share_is_said_in_plain_digits_and_a_sliver_as_a_sliver(part, said):
    assert rectify.share_text(part) == said


def test_a_single_pixel_without_a_source_is_refused_in_words_an_operator_can_read():
    camera = good_intrinsics()
    sliver = next(
        scale
        for scale in np.linspace(1.0, 1.01, 400)[1:]
        if plan_rectification(camera, SIZE, OutputGeometry(SIZE, fov_scale=scale, allow_border=True)).outside_share
    )
    message = refusal(camera, OutputGeometry(SIZE, fov_scale=sliver))
    assert message.startswith("under 0.01% of the corrected picture has no source pixel") and "e-" not in message


def test_a_sliver_of_pixels_without_a_source_pixel_is_refused_and_does_not_read_as_none():
    camera = good_intrinsics()
    barely = plan_rectification(camera, SIZE, OutputGeometry(SIZE, fov_scale=1.004, allow_border=True))
    assert 0.0 < barely.outside_share < 0.001
    message = refusal(camera, OutputGeometry(SIZE, fov_scale=1.004))
    assert not message.startswith("0% ") and not message.startswith("0.0% ")


@pytest.mark.parametrize("model", LENSES)
def test_a_stated_view_that_looks_past_the_lens_has_no_picture_in_it_and_is_refused(model):
    camera = lens(model)
    away = camera_matrix(300.0, 1.0e5, 1.0e5)
    message = refusal(camera, OutputGeometry(camera.image_size_wh, allow_border=True, K=away))
    assert message == "no part of the corrected picture comes from the camera's picture"


def off_axis_fisheye():
    """A fisheye of 150 degrees whose axis is 5% of the picture off its centre: OpenCV centres its view far off."""
    return fisheye_intrinsics(
        K=camera_matrix(320.0 / np.radians(75.0), 351.5, 272.5).tolist(), dist_coeffs=[0.0] * 4
    )


def test_a_view_centred_far_off_at_the_widest_balance_is_not_told_to_raise_the_balance():
    f = 1280 / np.radians(75)
    camera = fisheye_intrinsics(
        K=camera_matrix(f, 1279.5 + 0.08 * 2560, 991.5).tolist(), dist_coeffs=[0.0] * 4, image_size_wh=[2560, 1984]
    )
    message = refusal(camera, OutputGeometry((1920, 1440), balance=1.0, allow_border=True), (2560, 1984))
    assert message.startswith("the corrected picture would be centred far off the lens's axis")
    assert "raise the balance" not in message and message.endswith("is accepted); state the output camera matrix")
    # The refused share keeps the digit that tells it from the limit beside it.
    assert "15% of the picture from the centre" not in message


def test_a_view_centred_far_off_is_told_so_before_any_symptom_of_it_in_the_maps():
    # A fisheye whose edge midpoint lies just short of 90 degrees: the view OpenCV centres leaves pixels
    # without a source, which is what was said before the cause.
    near = fisheye_intrinsics(
        K=[[221.4898986, 0, 302.2257899], [0, 223.1936776, 246.7081973], [0, 0, 1]],
        dist_coeffs=[-0.02451044567, 0.00553016973, 0.000714735421, -0.000228039874],
        image_size_wh=[640, 480],
    )
    for allow_border in (False, True):
        message = refusal(near, OutputGeometry((1280, 960), allow_border=allow_border), (640, 480))
        assert message.startswith("the corrected picture would be centred far off the lens's axis")


@pytest.mark.parametrize("turn_deg", [66.0, 80.0])
def test_a_fisheye_whose_edge_lies_just_inside_the_angle_where_its_model_turns_is_centred_like_its_neighbours(
    turn_deg,
):
    k1 = -1 / (3 * np.radians(turn_deg) ** 2)
    centres = []
    # Edge midpoints from well inside the turn to a hair short of it, where OpenCV's inverse answers nonsense.
    for short_by in (1.0, 0.3, 0.26, 0.1, 0.02):
        middle = np.radians(turn_deg - short_by)
        focal = 319.5 / (middle * (1 + k1 * middle**2))
        camera = fisheye_intrinsics(
            K=camera_matrix(focal, 319.5, 247.5).tolist(), dist_coeffs=[k1, 0, 0, 0], image_size_wh=[640, 496]
        )
        plan = plan_rectification(camera, (640, 496), OutputGeometry((640, 496)))
        centres.append(plan.principal_point)
        assert plan.outside_share == 0.0
    assert np.abs(np.array(centres) - [319.5, 247.5]).max() < 0.01


@pytest.mark.parametrize("camera", [fisheye_intrinsics(), off_axis_fisheye()])
@pytest.mark.parametrize("balance", [0.0, 0.6, 1.0])
def test_a_fisheye_view_is_centred_by_the_rule_opencvs_own_function_centres_by(camera, balance):
    width, height = camera.image_size_wh
    span = (width - 1, height - 1)
    theirs = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        camera.K, camera.dist, span, np.eye(3), balance=balance, new_size=span
    )
    # The direction its view's middle looks along; it carries the pixels' aspect ratio on y.
    aspect = camera.K[0, 0] / camera.K[1, 1]
    centre = [(span[0] / 2 - theirs[0, 2]) / theirs[0, 0], (span[1] / 2 - theirs[1, 2]) / theirs[1, 1] / aspect]
    # That function takes the edge midpoints at whole pixels; given the same four, the rule gives its centre.
    half = (span[0] // 2, span[1] // 2)
    whole = np.array([[half[0], 0], [span[0], half[1]], [half[0], span[1]], [0, half[1]]], dtype=np.float64)
    rays, reached = rectify._rays(whole, camera)
    assert reached.all()
    assert rectify._view_centre(camera, balance, rays) == pytest.approx(centre, abs=1e-6)
    # The planner gives the rule the midpoints where they are, half a pixel from those: the centre moves by
    # less than two pixels' worth of direction.
    true = np.array([[span[0] / 2, 0], [span[0], span[1] / 2], [span[0] / 2, span[1]], [0, span[1] / 2]])
    ours = rectify._view_centre(camera, balance, rectify._rays(true, camera)[0])
    assert ours == pytest.approx(centre, abs=2.0 / camera.K[0, 0])


def test_a_symmetric_pinhole_lens_is_corrected_about_the_middle_of_its_picture():
    camera = good_intrinsics(K=camera_matrix(500.0, 319.5, 239.5).tolist())
    plan = plan_rectification(camera, SIZE, OutputGeometry(SIZE))
    assert plan.principal_point == pytest.approx((319.5, 239.5), abs=1e-6)
    # The margins the view leaves in the source are the same on opposite sides.
    left, right = plan.map_x.min(), SIZE[0] - 1 - plan.map_x.max()
    top, bottom = plan.map_y.min(), SIZE[1] - 1 - plan.map_y.max()
    assert left == pytest.approx(right, abs=1e-3) and top == pytest.approx(bottom, abs=1e-3)


def test_a_stated_view_lying_wholly_past_where_the_radial_factor_changes_sign_is_refused():
    camera = good_intrinsics(dist_coeffs=[-0.3, 0, 0, 0, 0], K=camera_matrix(500.0, 319.5, 239.5).tolist())
    beyond = camera_matrix(2000.0, -3700.0, 119.5)
    for allow_border in (False, True):
        message = refusal(camera, OutputGeometry((320, 240), allow_border=allow_border, K=beyond))
        assert message.startswith("the corrected picture looks up to 64 degrees off the lens's axis, and the lens")
        assert "holds only out to 47 degrees" in message and message.endswith(
            "narrow the view, or calibrate again taking the board to the picture's edge, or solve the lens under "
            "the fisheye model"
        )


@pytest.mark.parametrize(
    "geometry",
    [
        OutputGeometry(SIZE, balance=10**400),
        OutputGeometry(SIZE, fov_scale=10**400),
        OutputGeometry(SIZE, K=[[10**400, 0, 1], [0, 1, 1], [0, 0, 1]]),
    ],
)
def test_a_whole_number_no_float_can_hold_is_refused_in_words(geometry):
    with pytest.raises(RectificationError):
        checked_geometry(geometry)


def test_a_solve_error_no_float_can_hold_is_a_problem_and_not_a_crash():
    problems = rectification_problems(good_record(rms_calibrate_camera=10**400))
    assert problems == ["the calibration does not record its solve error, so its quality is unknown"]


def test_a_view_opencv_centres_far_off_the_lens_axis_is_refused_and_a_stated_one_as_far_off_is_taken_as_given():
    camera = off_axis_fisheye()
    message = refusal(camera, OutputGeometry(FISHEYE_SIZE))
    assert message.startswith("the corrected picture would be centred far off the lens's axis")
    assert f"at most {100 * MAX_PRINCIPAL_POINT_OFFSET:.2g}% is accepted" in message and message.endswith(
        "raise the balance, or state the output camera matrix"
    )
    # The same lens fits at the widest balance, where the view is centred nearer the axis.
    wide = plan_rectification(camera, FISHEYE_SIZE, OutputGeometry(FISHEYE_SIZE, balance=1.0, allow_border=True))
    off = abs(wide.principal_point[0] - (FISHEYE_SIZE[0] - 1) / 2) / FISHEYE_SIZE[0]
    assert 0.05 < off < MAX_PRINCIPAL_POINT_OFFSET
    stated = camera_matrix(200.0, 500.0, 247.5)
    plan = plan_rectification(camera, FISHEYE_SIZE, OutputGeometry(FISHEYE_SIZE, allow_border=True, K=stated))
    assert plan.principal_point == (500.0, 247.5)


def test_the_station_fisheye_with_its_axis_off_centre_is_within_the_principal_point_bound():
    camera = fisheye_intrinsics(K=camera_matrix(320.0 / np.radians(65.0), 351.5, 272.5).tolist())
    plan = plan_rectification(camera, FISHEYE_SIZE, OutputGeometry(FISHEYE_SIZE))
    off = abs(plan.principal_point[0] - (FISHEYE_SIZE[0] - 1) / 2) / FISHEYE_SIZE[0]
    assert 0.10 < off < MAX_PRINCIPAL_POINT_OFFSET and plan.outside_share == 0.0


# --- what a plan reports ---------------------------------------------------------------------------------------


def test_the_field_of_view_is_the_angle_between_the_pictures_outer_edges():
    half_width, half_height = np.radians(50.0), np.radians(35.0)
    stated = np.array(
        [[320 / np.tan(half_width), 0, 319.5], [0, 240 / np.tan(half_height), 239.5], [0, 0, 1]], dtype=np.float64
    )
    plan = plan_rectification(
        fisheye_intrinsics(), FISHEYE_SIZE, OutputGeometry(SIZE, allow_border=True, K=stated)
    )
    assert plan.field_of_view_deg == pytest.approx((100.0, 70.0))
    # A principal point off the centre makes the two halves unequal, and their sum is what is reported.
    stated[0, 2] = 219.5
    shifted = plan_rectification(
        fisheye_intrinsics(), FISHEYE_SIZE, OutputGeometry(SIZE, allow_border=True, K=stated)
    )
    focal = stated[0, 0]
    assert shifted.field_of_view_deg[0] == pytest.approx(
        np.degrees(np.arctan(220 / focal) + np.arctan(420 / focal))
    )


@pytest.mark.parametrize("model", LENSES)
def test_the_source_pixels_an_output_pixel_covers_at_the_axis_is_the_ratio_of_the_focal_lengths(model):
    camera = lens(model)
    # Seen along the axis the lens does not bend, so one output pixel covers source focal over output focal.
    axis_at_centre = camera_matrix(320.0, 319.5, 239.5)
    plan = plan_rectification(
        camera, camera.image_size_wh, OutputGeometry(SIZE, allow_border=True, K=axis_at_centre)
    )
    ratio = plan.source_pixels_per_output_pixel
    assert ratio.centre == pytest.approx(camera.K[0, 0] / 320.0, rel=2e-3)
    # Both lenses squeeze the edge of their picture, so nowhere covers more than the axis does.
    assert ratio.worst == pytest.approx(ratio.centre, rel=2e-3)


def largest_stretch(plan, row, column):
    """The larger singular value of the map's Jacobian between an output pixel and its two neighbours."""
    jacobian = [
        [values[row, column + 1] - values[row, column], values[row + 1, column] - values[row, column]]
        for values in (plan.map_x.astype(np.float64), plan.map_y.astype(np.float64))
    ]
    return np.linalg.svd(jacobian, compute_uv=False)[0]


def test_the_worst_place_is_where_one_output_step_crosses_the_most_source_pixels_in_any_direction():
    pincushion = good_intrinsics(**DECENTRED["pincushion"])
    plan = plan_rectification(pincushion, SIZE, OutputGeometry(SIZE))
    ratio = plan.source_pixels_per_output_pixel
    # A pincushion lens spreads its corners, so that is where one output pixel covers the most.
    corners = [largest_stretch(plan, row, column) for row in (0, SIZE[1] - 2) for column in (0, SIZE[0] - 2)]
    assert ratio.worst == pytest.approx(max(corners), rel=1e-5) and ratio.worst > 1.15 * ratio.centre
    assert ratio.centre == pytest.approx(largest_stretch(plan, SIZE[1] // 2 - 1, SIZE[0] // 2 - 1), rel=1e-5)


def test_the_worst_place_is_looked_for_only_where_the_output_has_a_source_pixel_and_a_centre_without_one_is_0():
    camera = good_intrinsics(**DECENTRED["pincushion"])
    # The view's left part looks far past the lens: the map runs to huge numbers there, and none of it counts.
    aside = camera_matrix(120.0, 600.0, 239.5)
    plan = plan_rectification(camera, SIZE, OutputGeometry(SIZE, allow_border=True, K=aside))
    ratio = plan.source_pixels_per_output_pixel
    assert plan.outside[SIZE[1] // 2, SIZE[0] // 2] and ratio.centre == 0.0
    sampled = ~plan.outside[:-1, :-1] & ~plan.outside[:-1, 1:] & ~plan.outside[1:, :-1]
    rows, columns = np.nonzero(sampled)
    by_hand = max(largest_stretch(plan, row, column) for row, column in zip(rows[::7], columns[::7], strict=True))
    assert np.abs(plan.map_x).max() > 1e5 and ratio.worst == pytest.approx(by_hand, rel=0.02)


@pytest.mark.parametrize("model", LENSES)
def test_a_reduction_one_bilinear_pass_would_alias_is_warned_of_and_not_refused(model):
    assert plan_for(model).warnings == ()
    plan = plan_for(model, size_wh=(160, 120))
    worst = plan.source_pixels_per_output_pixel.worst
    assert worst > ALIASING_RATIO
    needed = int(np.ceil(worst / ALIASING_RATIO))
    assert needed >= 2 and plan.suggested_oversample == needed
    assert plan.warnings == (
        f"one pass of the correction covers up to {worst:.1f} source pixels a pixel: it skips detail there, so "
        f"fine texture will shimmer; an oversample of {needed} avoids it",
    )
    # Planned at what the warning says, the pass skips nothing and nothing is warned of.
    cured = plan_for(model, size_wh=(160, 120), oversample=needed)
    assert cured.warnings == () and cured.source_pixels_per_output_pixel.worst <= ALIASING_RATIO
    assert cured.suggested_oversample == needed
    # One short of it still skips, and still names the same cure.
    short = plan_for(model, size_wh=(160, 120), oversample=needed - 1)
    assert short.suggested_oversample == needed
    assert (needed == 2 and short.warnings == plan.warnings) or (
        len(short.warnings) == 1 and short.warnings[0].endswith(f"an oversample of {needed} avoids it")
    )


@pytest.mark.parametrize("model", LENSES)
def test_a_reduction_no_oversample_the_size_takes_can_cure_says_what_is_left_and_what_else_to_change(model):
    # Twenty times smaller a side: more than the bridge's largest divisor makes up for.
    plan = plan_for(model, size_wh=(32, 24))
    worst = plan.source_pixels_per_output_pixel.worst
    assert int(np.ceil(worst / ALIASING_RATIO)) > MAX_OVERSAMPLE == plan.suggested_oversample
    assert plan.warnings == (
        f"one pass of the correction covers up to {worst:.1f} source pixels a pixel: it skips detail there, so "
        f"fine texture will shimmer; the largest oversample this size takes, 8, leaves {worst / 8:.1f}, so a "
        "larger output or a narrower view is needed as well",
    )
    largest = plan_for(model, size_wh=(32, 24), oversample=MAX_OVERSAMPLE)
    left = largest.source_pixels_per_output_pixel.worst
    assert left == pytest.approx(worst / 8, rel=0.05) and left > ALIASING_RATIO
    assert largest.suggested_oversample == MAX_OVERSAMPLE and "the largest oversample" in largest.warnings[0]


@pytest.mark.parametrize("model, size", [("pinhole", (48, 36)), ("fisheye", (56, 42))])
def test_a_reduction_the_largest_oversample_just_cures_is_told_that_oversample(model, size):
    plan = plan_for(model, size_wh=size)
    worst = plan.source_pixels_per_output_pixel.worst
    assert int(np.ceil(worst / ALIASING_RATIO)) == MAX_OVERSAMPLE == plan.suggested_oversample
    assert plan.warnings[0].endswith("so fine texture will shimmer; an oversample of 8 avoids it")
    assert plan_for(model, size_wh=size, oversample=MAX_OVERSAMPLE).warnings == ()


def test_the_largest_oversample_a_size_takes_is_also_bounded_by_the_side_its_maps_may_have():
    camera = good_intrinsics()
    # 1600 pixels a side fits the bound twice over and not three times.
    plan = plan_rectification(camera, (6400, 4800), OutputGeometry((1600, 1200)), calibration_divisor=10)
    worst = plan.source_pixels_per_output_pixel.worst
    assert int(np.ceil(worst / ALIASING_RATIO)) > 2 == plan.suggested_oversample
    assert f"the largest oversample this size takes, 2, leaves {worst / 2:.1f}" in plan.warnings[0]


def off_axis_deg(matrix, pixels):
    """The angle from the optical axis an ideal pinhole camera with this matrix looks along at each pixel."""
    rays = looked_along(matrix, pixels, depth=1.0)
    return np.degrees(np.arctan(np.hypot(rays[:, 0], rays[:, 1])))


@pytest.mark.parametrize("model", LENSES)
def test_a_view_wholly_inside_the_source_reaches_as_far_off_the_axis_as_its_furthest_corner(model):
    plan = plan_for(model, size_wh=(480, 360))
    corners = [(0, 0), (479, 0), (0, 359), (479, 359)]
    assert plan.outside_share == 0.0
    assert plan.view_reach_deg == pytest.approx(off_axis_deg(plan.K, corners).max(), abs=1e-9)


@pytest.mark.parametrize("model", LENSES)
def test_a_view_with_borders_reaches_only_as_far_as_its_pixels_that_have_a_source_pixel(model):
    plan = plan_for(model, size_wh=(480, 360), balance=1.0, fov_scale=1.3, allow_border=True)
    rows, columns = np.nonzero(~plan.outside)
    by_hand = off_axis_deg(plan.K, np.c_[columns, rows]).max()
    assert plan.outside_share > 0.0 and plan.view_reach_deg == pytest.approx(by_hand, abs=1e-9)


def test_a_views_corners_that_are_fill_are_not_something_the_view_reaches():
    plan = plan_for("pinhole", size_wh=(480, 360), balance=1.0, fov_scale=1.3, allow_border=True)
    corner = off_axis_deg(plan.K, [(0, 0), (479, 0), (0, 359), (479, 359)]).max()
    assert plan.outside[0, 0] and plan.outside[-1, -1] and plan.view_reach_deg < corner - 1.0


@pytest.mark.parametrize("model", LENSES)
def test_a_view_that_looks_further_out_than_the_calibration_saw_the_board_is_warned_of_and_not_refused(model):
    reach = plan_for(model).view_reach_deg
    camera = lens(model, max_field_angle_deg=reach - 5.0)
    plan = plan_rectification(camera, camera.image_size_wh, OutputGeometry(camera.image_size_wh))
    assert plan.calibrated_to_deg == reach - 5.0 and plan.view_reach_deg == reach
    assert plan.warnings == (
        f"the corrected picture looks up to {reach:.0f} degrees off the lens's axis, and the calibration saw "
        f"the board only out to {reach - 5.0:.0f} degrees: beyond that the lens model is a guess, so the "
        "picture's rim may be bent; calibrate again taking the board further out, or narrow the view",
    )
    assert plan.figures()["field_angle_deg"] == {"view": reach, "calibrated": reach - 5.0}
    assert plan.metadata()["field_angle_deg"] == {"view": reach, "calibrated": reach - 5.0}


@pytest.mark.parametrize("model", LENSES)
@pytest.mark.parametrize("short_by", [0.9, 0.0, -10.0])
def test_a_view_within_what_the_calibration_saw_or_a_degree_past_it_draws_no_warning(model, short_by):
    reach = plan_for(model).view_reach_deg
    camera = lens(model, max_field_angle_deg=reach - short_by)
    plan = plan_rectification(camera, camera.image_size_wh, OutputGeometry(camera.image_size_wh))
    assert plan.warnings == () and plan.calibrated_to_deg == reach - short_by


@pytest.mark.parametrize("model", LENSES)
@pytest.mark.parametrize("stated", [None, "70", True, float("nan")])
def test_a_calibration_that_does_not_say_how_far_it_saw_the_board_is_not_held_to_it(model, stated):
    camera = lens(model, max_field_angle_deg=stated)
    plan = plan_rectification(camera, camera.image_size_wh, OutputGeometry(camera.image_size_wh))
    assert plan.warnings == () and plan.calibrated_to_deg is None


@pytest.mark.parametrize("model", LENSES)
def test_the_plan_id_is_the_same_exactly_when_the_maps_are(model):
    camera = lens(model)
    size = camera.image_size_wh

    def plan_id(geometry, camera=camera):
        return plan_rectification(camera, size, geometry).plan_id

    base = plan_id(OutputGeometry(size, balance=0.5, allow_border=True))
    assert base == plan_id(OutputGeometry(size, balance=0.5, allow_border=True)) and len(base) == 64
    assert base != plan_id(OutputGeometry(size, balance=0.6, allow_border=True))
    assert base != plan_id(OutputGeometry(size, balance=0.5, fov_scale=1.1, allow_border=True))
    assert base != plan_id(OutputGeometry((size[0], size[1] - 2), balance=0.5, allow_border=True))
    nudged = camera.K.copy()
    nudged[0, 2] += 0.25
    assert base != plan_id(OutputGeometry(size, balance=0.5, allow_border=True), lens(model, K=nudged.tolist()))
    # Allowing borders changes whether a plan is made, never its maps.
    assert plan_id(OutputGeometry(size)) == plan_id(OutputGeometry(size, allow_border=True))
    # A later solve of the same lens, with the same numbers, is the same table.
    assert base == plan_id(
        OutputGeometry(size, balance=0.5, allow_border=True), lens(model, calibrated_at="later")
    )


def test_a_plans_arrays_cannot_be_written_to():
    plan = plan_for("fisheye")
    for array in (plan.K, plan.map_x, plan.map_y, plan.source_K):
        with pytest.raises(ValueError, match="read-only"):
            array[0, 0] = 0.0
    assert plan.size_wh == FISHEYE_SIZE and plan.principal_point == (plan.K[0, 2], plan.K[1, 2])


METADATA_KEYS = [
    "rectified",
    "model",
    "dist_coeffs",
    "image_size_wh",
    "K",
    "R",
    "source_model",
    "source_image_size_wh",
    "source_K",
    "source_dist_coeffs",
    "calibration_divisor",
    "balance",
    "fov_scale",
    "allow_border",
    "explicit_K",
    "oversample",
    "table_size_wh",
    "outside_share",
    "field_of_view_deg",
    "source_pixels_per_output_pixel",
    "field_angle_deg",
    "calibration",
    "plan_id",
    "opencv_version",
]


@pytest.mark.parametrize("model", LENSES)
def test_the_metadata_describes_the_corrected_camera_and_everything_that_produced_it(model):
    camera = lens(model)
    geometry = OutputGeometry((480, 360), balance=0.5, fov_scale=1.1, allow_border=True)
    plan = plan_rectification(camera, camera.image_size_wh, geometry)
    described = plan.metadata(calibration_file="head_camera_intrinsics.json", calibration_sha256="ab" * 32)

    assert list(described) == METADATA_KEYS and json.loads(json.dumps(described)) == described
    assert described["rectified"] is True and described["model"] == "pinhole"
    assert described["dist_coeffs"] == [0.0] * 5 and described["R"] == np.eye(3).tolist()
    assert described["image_size_wh"] == [480, 360] and described["K"] == plan.K.tolist()
    assert described["source_model"] == model and described["source_image_size_wh"] == list(camera.image_size_wh)
    assert described["source_K"] == camera.K.tolist() and described["source_dist_coeffs"] == camera.dist.tolist()
    assert (described["calibration_divisor"], described["balance"], described["fov_scale"]) == (1, 0.5, 1.1)
    assert (described["allow_border"], described["explicit_K"]) == (True, False)
    assert (described["oversample"], described["table_size_wh"]) == (1, [480, 360])
    assert described["outside_share"] == plan.outside_share and described["plan_id"] == plan.plan_id
    assert described["field_of_view_deg"] == list(plan.field_of_view_deg)
    ratio = plan.source_pixels_per_output_pixel
    assert described["source_pixels_per_output_pixel"] == {"centre": ratio.centre, "worst": ratio.worst}
    assert described["field_angle_deg"] == {"view": plan.view_reach_deg, "calibrated": None}
    assert described["calibration"] == {
        "file": "head_camera_intrinsics.json",
        "sha256": "ab" * 32,
        "identity": intrinsics_identity(camera),
        "calibrated_at": "2026-03-04T10:20:30+00:00",
        "rms_px": 0.21,
    }
    assert described["opencv_version"] == cv2.__version__


def test_the_metadata_reads_as_the_intrinsics_of_the_corrected_camera():
    plan = plan_for("fisheye", size_wh=(480, 360))
    corrected = intrinsics_from_record(plan.metadata(), "rectification.json")
    assert corrected.model == "pinhole" and corrected.image_size_wh == (480, 360)
    assert np.array_equal(corrected.K, plan.K) and not corrected.dist.any()


def test_the_metadata_of_a_stated_matrix_records_no_balance_or_scale_and_an_unnamed_file_stays_unnamed():
    stated = camera_matrix(400.0, 319.5, 239.5)
    plan = plan_rectification(good_intrinsics(), SIZE, OutputGeometry(SIZE, 0.7, 2.0, True, stated))
    described = plan.metadata()
    assert (described["explicit_K"], described["balance"], described["fov_scale"]) == (True, None, None)
    assert described["K"] == stated.tolist()
    assert (described["calibration"]["file"], described["calibration"]["sha256"]) == (None, None)


def test_the_metadata_of_a_divided_calibration_gives_the_matrix_in_source_pixels_and_the_divisor():
    camera = good_intrinsics(K=camera_matrix(250.0, 160.5, 118.25).tolist(), image_size_wh=[320, 240])
    described = plan_rectification(camera, (640, 480), OutputGeometry(SIZE), calibration_divisor=2).metadata()
    assert described["calibration_divisor"] == 2 and described["source_image_size_wh"] == [640, 480]
    assert described["source_K"] == [[500.0, 0.0, 321.5], [0.0, 500.0, 237.0], [0.0, 0.0, 1.0]]
    assert described["calibration"]["identity"] == intrinsics_identity(camera)


def test_the_figures_are_the_numbers_a_page_shows_of_a_plan():
    plan = plan_for("pinhole", size_wh=(480, 360), balance=1.0, allow_border=True)
    figures = plan.figures()
    assert list(figures) == [
        "outside_share",
        "field_of_view_deg",
        "source_pixels_per_output_pixel",
        "principal_point",
        "K",
        "field_angle_deg",
        "oversample",
        "table_size_wh",
        "suggested_oversample",
    ]
    assert (figures["oversample"], figures["table_size_wh"], figures["suggested_oversample"]) == (1, [480, 360], 1)
    assert figures["principal_point"] == [plan.K[0, 2], plan.K[1, 2]] and figures["K"] == plan.K.tolist()
    assert figures["field_angle_deg"] == {"view": plan.view_reach_deg, "calibrated": None}
    assert json.loads(json.dumps(figures)) == figures


# --- applying a plan -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", LENSES)
def test_a_pixel_is_black_exactly_where_its_map_entry_is_outside_the_source_and_never_blended_with_the_border(
    model,
):
    plan = plan_for(model, balance=1.0, allow_border=True)
    width, height = plan.source_size_wh
    white = plan.remap(np.full((height, width, 3), 255, np.uint8))
    by_the_steps_test = (
        (plan.map_x >= 0) & (plan.map_x <= width - 1) & (plan.map_y >= 0) & (plan.map_y <= height - 1)
    )
    assert np.array_equal(plan.outside, ~by_the_steps_test) and plan.outside.any()
    assert (white[plan.outside] == 0).all() and (white[~plan.outside] == 255).all()
    # OpenCV left to itself blends the pixels within one of the edge with black.
    blended = cv2.remap(np.full((height, width), 255, np.uint8), plan.map_x, plan.map_y, cv2.INTER_LINEAR)
    assert ((blended > 0) & (blended < 255)).any()


def test_a_remap_interpolates_between_the_source_pixels_its_map_names():
    plan = plan_for("fisheye")
    width, height = plan.source_size_wh
    ramp = np.tile(np.arange(width, dtype=np.float32), (height, 1))
    # A picture whose value is its own column reads back the map's column, to OpenCV's 1/32 pixel steps.
    assert np.abs(plan.remap(ramp) - plan.map_x).max() <= 1 / 64 + 1e-4


@pytest.mark.parametrize("shape", [(480, 320), (240, 320, 3), (640, 480)])
def test_a_frame_of_another_size_than_the_plans_source_is_refused(shape):
    plan = plan_for("pinhole")
    with pytest.raises(RectificationError) as refused:
        plan.remap(np.zeros(shape, np.uint8))
    assert str(refused.value) == f"a {shape[1]}x{shape[0]} frame cannot be corrected by a plan made for 640x480"


def test_a_frame_is_corrected_whatever_its_channels_and_depth():
    plan = plan_for("pinhole", size_wh=(320, 240))
    for frame in (
        np.zeros((480, 640), np.uint8),
        np.zeros((480, 640, 3), np.uint8),
        np.zeros((480, 640), np.float32),
    ):
        corrected = plan.remap(frame)
        assert corrected.shape == (240, 320, *frame.shape[2:]) and corrected.dtype == frame.dtype


def stripes(size_wh, period=4):
    """A picture of vertical stripes ``period`` pixels wide a pair: detail any camera resolves."""
    columns = np.arange(size_wh[0])
    return np.tile(
        (127.5 + 127.5 * np.sign(np.sin(2 * np.pi * (columns + 0.5) / period))).astype(np.uint8), (size_wh[1], 1)
    )


def bridge_box(picture, divisor):
    """The camera bridge's downscale, written out: each pixel the mean of a block, rounded half up."""
    height, width = picture.shape[0] // divisor, picture.shape[1] // divisor
    shrunk = np.zeros((height, width, *picture.shape[2:]), dtype=np.int64)
    for row in range(divisor):
        for column in range(divisor):
            shrunk += picture[row::divisor, column::divisor]
    return ((shrunk + divisor * divisor // 2) // (divisor * divisor)).astype(picture.dtype)


def bridge_rectify(plane, table):
    """The GPU step's rule for one plane of bytes, written out: a bilinear sample where the table names a
    position in the source, rounded half up, and the fill (black) elsewhere."""
    height, width = plane.shape
    sx, sy = table.map_x.astype(np.float64), table.map_y.astype(np.float64)
    inside = (sx >= 0) & (sx <= width - 1) & (sy >= 0) & (sy <= height - 1)
    sx, sy = np.where(inside, sx, 0.0), np.where(inside, sy, 0.0)
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = sx - x0, sy - y0
    values = plane.astype(np.float64)
    top = values[y0, x0] + fx * (values[y0, x1] - values[y0, x0])
    bottom = values[y1, x0] + fx * (values[y1, x1] - values[y1, x0])
    sampled = np.floor(top + fy * (bottom - top) + 0.5)
    return np.where(inside, sampled, 0.0).astype(np.uint8)


def within(table_mask, divisor, how):
    """Which published pixels have ``how`` (all or any) of their block of the maps' pixels set."""
    height, width = table_mask.shape[0] // divisor, table_mask.shape[1] // divisor
    return how(table_mask.reshape(height, divisor, width, divisor), axis=(1, 3))


@pytest.mark.parametrize("model", LENSES)
def test_a_large_reduction_aliases_in_one_pass_and_not_at_the_oversample_the_plan_suggests(model):
    plan = plan_for(model, size_wh=(160, 120))
    oversample = plan.suggested_oversample
    assert plan.warnings and oversample == int(np.ceil(plan.source_pixels_per_output_pixel.worst / ALIASING_RATIO))
    sharper = plan_for(model, size_wh=(160, 120), oversample=oversample)
    assert sharper.warnings == () and sharper.table_size_wh == (160 * oversample, 120 * oversample)
    fine = stripes(plan.source_size_wh)
    one_pass, averaged = plan.remap(fine), sharper.remap(fine)
    # Stripes finer than the output can show should come out grey; one pass turns them into strong false ones.
    middle = (slice(30, 90), slice(40, 120))
    assert one_pass[middle].std() > 60 and averaged[middle].std() < 25
    assert abs(float(averaged[middle].mean()) - 127.5) < 6
    assert averaged.shape == one_pass.shape == (120, 160) and averaged.dtype == np.uint8


@pytest.mark.parametrize("oversample", [2, 3])
@pytest.mark.parametrize("model", LENSES)
def test_an_oversampled_plan_publishes_the_same_camera_and_the_same_picture_in_the_same_place(model, oversample):
    camera = lens(model)
    asked = OutputGeometry((320, 240), balance=1.0, allow_border=True)
    plan = plan_rectification(camera, camera.image_size_wh, asked)
    sharper = plan_rectification(
        camera,
        camera.image_size_wh,
        OutputGeometry((320, 240), balance=1.0, allow_border=True, oversample=oversample),
    )
    # The picture asked for is what is published either way: its size, its camera and what it shows.
    assert sharper.size_wh == plan.size_wh == (320, 240)
    assert np.array_equal(sharper.K, plan.K) and sharper.field_of_view_deg == plan.field_of_view_deg
    assert sharper.principal_point == plan.principal_point
    assert sharper.view_reach_deg == pytest.approx(plan.view_reach_deg, abs=0.5)
    assert sharper.outside_share == pytest.approx(plan.outside_share, abs=0.01)
    # The one pass crosses that many fewer source pixels.
    assert sharper.source_pixels_per_output_pixel.worst == pytest.approx(
        plan.source_pixels_per_output_pixel.worst / oversample, rel=0.03
    )
    # Other maps are another plan.
    assert sharper.plan_id != plan.plan_id and sharper.map_x.shape == (240 * oversample, 320 * oversample)
    picture = smooth_image(camera.image_size_wh)
    one_pass, averaged = plan.remap(picture).astype(np.float64), sharper.remap(picture).astype(np.float64)
    assert averaged.shape == one_pass.shape == (240, 320, 3)
    # A shift of half a published pixel between the two would differ by several grey levels on this picture.
    whole = within(~sharper.outside, oversample, np.all) & ~plan.outside
    assert whole.mean() > 0.5 and np.abs(averaged - one_pass)[whole].mean() < 1.0
    # A published pixel is picture where every pixel under it is, fill where none is, and between at the rim.
    white = sharper.remap(np.full(picture.shape, 255, np.uint8))
    assert (white[whole] == 255).all() and (white[~within(~sharper.outside, oversample, np.any)] == 0).all()
    rim = within(~sharper.outside, oversample, np.any) & ~within(~sharper.outside, oversample, np.all)
    assert rim.any() and ((white[rim] > 0) & (white[rim] < 255)).all()


@pytest.mark.parametrize("oversample", [1, 2, 3])
def test_the_camera_of_the_maps_is_the_published_one_before_the_box_filter(oversample):
    camera = fisheye_intrinsics()
    plan = plan_rectification(camera, FISHEYE_SIZE, OutputGeometry((320, 248), oversample=oversample))
    fx, fy, cx, cy = plan.K[0, 0], plan.K[1, 1], plan.K[0, 2], plan.K[1, 2]
    # A box-filtered pixel is the mean of a block whose middle lies (n - 1) / 2 past n times its index.
    assert plan.table_K.tolist() == [
        [oversample * fx, 0.0, oversample * cx + (oversample - 1) / 2],
        [0.0, oversample * fy, oversample * cy + (oversample - 1) / 2],
        [0.0, 0.0, 1.0],
    ]
    assert not plan.table_K.flags.writeable and plan.table_size_wh == (320 * oversample, 248 * oversample)
    assert (oversample > 1) or np.array_equal(plan.table_K, plan.K)
    # Each of the maps' pixels samples where the lens puts the ray that camera looks along.
    truth = project(looked_along(plan.table_K, pixel_centres(plan.table_size_wh)), camera)
    assert np.abs(plan.map_x.ravel() - truth[:, 0]).max() < 2e-3
    assert np.abs(plan.map_y.ravel() - truth[:, 1]).max() < 2e-3
    # And the block of them under a published pixel is centred on the ray the published camera looks along.
    centres = project(looked_along(plan.K, pixel_centres(plan.size_wh)), camera).reshape(248, 320, 2)
    blocks = np.stack([plan.map_x, plan.map_y], axis=-1).reshape(248, oversample, 320, oversample, 2)
    assert np.abs(blocks.mean(axis=(1, 3)) - centres).max() < 0.02


@pytest.mark.parametrize("oversample", [2, 3])
def test_a_world_point_in_an_oversampled_picture_lands_where_the_published_matrix_predicts(oversample):
    camera = fisheye_intrinsics()
    plan = plan_rectification(camera, FISHEYE_SIZE, OutputGeometry((320, 248), oversample=oversample))
    points = looked_along(plan.K, spread_pixels(plan.size_wh))
    predicted = seen_through(plan.K, points)
    corrected = plan.remap(blob_picture(camera, points, sigma=5.0))
    assert corrected.shape[:2] == (248, 320)
    assert max(np.linalg.norm(peak(corrected, pixel) - pixel) for pixel in predicted) < 0.15
    # Read with the matrix of the maps' own picture, the same points would be put several pixels away.
    assert np.abs(seen_through(plan.table_K, points) - predicted).max() > 50


def test_a_box_filter_of_whole_numbers_rounds_half_up_as_the_bridge_does_and_real_numbers_are_only_averaged():
    block = np.array([[0, 1], [1, 0], [3, 3], [3, 4]], dtype=np.uint8).reshape(2, 2, 2).transpose(1, 0, 2)
    picture = np.concatenate([block[:, 0], block[:, 1]], axis=1)
    # Blocks of (0, 1, 1, 0) and (3, 3, 3, 4): means of 0.5 and 3.25.
    assert picture.tolist() == [[0, 1, 3, 3], [1, 0, 3, 4]]
    assert rectify._box_filtered(picture, 2).tolist() == [[1, 3]] == bridge_box(picture, 2).tolist()
    assert rectify._box_filtered(picture.astype(np.float32), 2).tolist() == [[0.5, 3.25]]
    assert rectify._box_filtered(picture, 2).dtype == np.uint8
    # Bytes at the top of their range do not wrap while they are summed.
    assert rectify._box_filtered(np.full((6, 6, 3), 255, np.uint8), 3).tolist() == np.full((2, 2, 3), 255).tolist()
    rng = np.random.default_rng(3)
    noise = rng.integers(0, 256, (12, 24, 3), dtype=np.uint8)
    for divisor in (1, 2, 3, 4, 6):
        assert np.array_equal(rectify._box_filtered(noise, divisor), bridge_box(noise, divisor))


#: The size a station's camera delivers and the size its video is recorded at.
REAL_SOURCE, REAL_OUTPUT = (2560, 1984), (640, 480)


def real_sized_lens():
    """The synthetic fisheye behind a picture four times as large a side: the same glass, more pixels."""
    matrix = camera_matrix(4 * FISHEYE_K[0, 0], 4 * FISHEYE_K[0, 2] + 1.5, 4 * FISHEYE_K[1, 2] + 1.5)
    return fisheye_intrinsics(K=matrix.tolist(), image_size_wh=list(REAL_SOURCE))


@pytest.fixture(scope="module")
def real_sized_plans():
    """The real-sized correction planned as asked, and again at the oversample that plan suggests."""
    camera = real_sized_lens()
    plain = plan_rectification(camera, REAL_SOURCE, OutputGeometry(REAL_OUTPUT))
    sharper = plan_rectification(
        camera, REAL_SOURCE, OutputGeometry(REAL_OUTPUT, oversample=plain.suggested_oversample)
    )
    return plain, sharper


def test_a_real_sized_reduction_skips_source_pixels_in_one_pass_and_none_at_the_suggested_oversample(
    real_sized_plans,
):
    plain, sharper = real_sized_plans
    worst = plain.source_pixels_per_output_pixel.worst
    # Four times smaller a side and more at the middle of a wide lens: far past what one bilinear pass takes.
    assert worst > 2 * ALIASING_RATIO and plain.suggested_oversample == int(np.ceil(worst / ALIASING_RATIO)) == 3
    assert plain.warnings == (
        f"one pass of the correction covers up to {worst:.1f} source pixels a pixel: it skips detail there, so "
        "fine texture will shimmer; an oversample of 3 avoids it",
    )
    assert sharper.geometry.oversample == 3 and sharper.table_size_wh == (1920, 1440)
    assert sharper.source_pixels_per_output_pixel.worst == pytest.approx(worst / 3, rel=0.01)
    assert sharper.source_pixels_per_output_pixel.worst < ALIASING_RATIO and sharper.warnings == ()
    # What is published and recorded is the picture asked for, with the camera asked for.
    assert sharper.size_wh == plain.size_wh == REAL_OUTPUT and np.array_equal(sharper.K, plain.K)
    described = sharper.metadata()
    assert (described["image_size_wh"], described["oversample"], described["table_size_wh"]) == (
        [640, 480],
        3,
        [1920, 1440],
    )
    assert described["K"] == plain.K.tolist() and described["source_image_size_wh"] == [2560, 1984]
    assert sharper.figures()["suggested_oversample"] == 3 == plain.figures()["suggested_oversample"]


def test_what_an_oversampled_plan_remaps_is_the_bridges_table_step_followed_by_its_box_downscale(
    real_sized_plans, tmp_path
):
    _plain, plan = real_sized_plans
    facts = write_remap_table(tmp_path / "rectify_ego.icrmap", plan)
    table = read_remap_table(tmp_path / "rectify_ego.icrmap")
    # The step is handed the camera's picture and makes one three times the published size a side.
    assert table.source_size_wh == REAL_SOURCE and table.output_size_wh == (1920, 1440) == plan.table_size_wh
    assert facts["bytes"] == 48 + 1920 * 1440 * 8
    grey = cv2.cvtColor(smooth_image(REAL_SOURCE), cv2.COLOR_BGR2GRAY)
    published = plan.remap(grey)
    assert published.shape == (480, 640) and published.dtype == np.uint8
    # The bridge's two steps, each written out from its definition: the table, then the stream's divisor.
    by_the_bridge = bridge_box(bridge_rectify(grey, table), 3)
    apart = np.abs(published.astype(int) - by_the_bridge.astype(int))
    # OpenCV places a sample to a thirty-second of a pixel, so a level may round the other way; never more.
    assert apart.max() <= 1 and (apart == 0).mean() > 0.95
    # Through OpenCV's own pass over the file's maps the two are the same bytes, in colour too.
    picture = smooth_image(REAL_SOURCE)
    maps = cv2.convertMaps(table.map_x, table.map_y, cv2.CV_16SC2)
    stepped = cv2.remap(picture, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    assert plan.outside_share == 0.0 and np.array_equal(plan.remap(picture), bridge_box(stepped, 3))
    # The published picture is not the one-pass picture: that one skipped two source pixels in three.
    one_pass, averaged = real_sized_plans[0].remap(stripes(REAL_SOURCE)), plan.remap(stripes(REAL_SOURCE))
    middle = (slice(120, 360), slice(160, 480))
    assert one_pass[middle].std() > 60 and averaged[middle].std() < 25


def test_an_oversampled_table_with_borders_is_filled_and_shrunk_as_the_bridge_does_it(tmp_path):
    camera = fisheye_intrinsics()
    geometry = OutputGeometry((320, 248), balance=1.0, allow_border=True, oversample=2)
    plan = plan_rectification(camera, FISHEYE_SIZE, geometry)
    write_remap_table(tmp_path / "table.icrmap", plan)
    table = read_remap_table(tmp_path / "table.icrmap")
    assert plan.outside_share > 0.05 and table.output_size_wh == (640, 496)
    grey = cv2.cvtColor(smooth_image(FISHEYE_SIZE), cv2.COLOR_BGR2GRAY)
    apart = np.abs(plan.remap(grey).astype(int) - bridge_box(bridge_rectify(grey, table), 2).astype(int))
    assert apart.max() <= 1 and (apart == 0).mean() > 0.95


# --- previews --------------------------------------------------------------------------------------------------


def border_in_source(plan):
    """Where the corrected picture's border pixels sample the source, by the truth of the lens."""
    return project(looked_along(plan.K, border_centres(plan.size_wh)), plan.calibration)


@pytest.mark.parametrize("model", LENSES)
def test_the_received_tile_outlines_the_area_the_corrected_picture_is_taken_from(model):
    plan = plan_for(model, fov_scale=0.8)
    width, height = plan.source_size_wh
    frame = np.full((height, width, 3), 60, np.uint8)
    untouched = frame.copy()
    received, corrected = preview_tiles(frame, plan)

    assert np.array_equal(frame, untouched) and received is not frame
    assert np.array_equal(corrected, plan.remap(frame)) and received.shape == frame.shape
    drawn = (received == GREEN).all(axis=2)
    # Every place the border samples is outlined, and nothing away from those places is touched.
    curve = border_in_source(plan)
    on_curve = np.round(curve).astype(int)
    assert drawn[on_curve[:, 1], on_curve[:, 0]].all()
    rows, columns = np.nonzero((received != 60).any(axis=2))
    distance, _nearest = cKDTree(curve).query(np.stack([columns, rows], axis=1))
    assert distance.max() < 4.0
    # The outline is one closed curve: the picture's middle cannot be reached from its corner without crossing it.
    _count, labels = cv2.connectedComponents((~drawn).astype(np.uint8), connectivity=4)
    assert labels[height // 2, width // 2] != labels[0, 0]


def test_an_outline_that_leaves_the_picture_is_drawn_where_it_is_near_and_broken_where_it_is_far():
    camera = good_intrinsics(**DECENTRED["pincushion"])
    # The view's right edge looks near the axis; the rest of its border looks where the lens model sends rays
    # tens of thousands of pixels away.
    aside = camera_matrix(120.0, 600.0, 239.5)
    plan = plan_rectification(camera, SIZE, OutputGeometry(SIZE, allow_border=True, K=aside))
    curve = border_in_source(plan)
    inside = ((curve >= 2) & (curve <= [SIZE[0] - 3, SIZE[1] - 3])).all(axis=1)
    assert inside.sum() > 50 and np.abs(curve).max() > 1e5
    frame = np.full((SIZE[1], SIZE[0], 3), 60, np.uint8)
    received, _corrected = preview_tiles(frame, plan)
    drawn = (received == GREEN).all(axis=2)
    on_curve = np.round(curve[inside]).astype(int)
    assert drawn[on_curve[:, 1], on_curve[:, 0]].all()
    # Only that edge is in the picture: nothing is drawn across it from the far points.
    rows, columns = np.nonzero((received != 60).any(axis=2))
    distance, _nearest = cKDTree(curve).query(np.stack([columns, rows], axis=1))
    assert distance.max() < 4.0


def test_an_outline_is_thicker_on_a_larger_picture_so_it_survives_being_shown_small():
    def widest_run(model, size, **changes):
        camera = lens(model, **changes)
        plan = plan_rectification(camera, size, OutputGeometry(size, fov_scale=0.8))
        received, _corrected = preview_tiles(np.zeros((size[1], size[0], 3), np.uint8), plan)
        row = (received[size[1] // 2] == GREEN).all(axis=1)
        return int(row[: size[0] // 2].sum())

    large = widest_run(
        "pinhole", (1920, 1440), K=camera_matrix(1500.0, 959.5, 719.5).tolist(), image_size_wh=[1920, 1440]
    )
    assert large >= 4 and widest_run("pinhole", SIZE) <= 2


def test_a_preview_of_a_frame_of_another_size_is_refused():
    with pytest.raises(RectificationError, match="a 320x240 frame cannot be corrected"):
        preview_tiles(np.zeros((240, 320, 3), np.uint8), plan_for("pinhole"))


# --- the remap table file --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data, digest",
    [
        (b"", 0xCBF29CE484222325),
        (b"a", 0xAF63DC4C8601EC8C),
        (b"foobar", 0x85944171F73967E8),
    ],
)
def test_the_hash_is_fnv_1a_64_bit_by_its_published_test_vectors(data, digest):
    assert fnv1a64(data) == digest


def test_the_hash_agrees_with_one_computed_a_byte_at_a_time_across_its_blocks():
    rng = np.random.default_rng(1)
    block = rectify._FNV_BLOCK
    for length in (1, 2, 63, 64, 65, 1000, block - 1, block, block + 1, 2 * block + 77):
        data = rng.integers(0, 256, length, dtype=np.uint8).tobytes()
        assert fnv1a64(data) == plain_fnv1a64(data), length
    assert fnv1a64(bytearray(b"foobar")) == fnv1a64(memoryview(b"foobar")) == 0x85944171F73967E8
    assert fnv1a64(b"\xff" * 300) == plain_fnv1a64(b"\xff" * 300)


@pytest.mark.parametrize("model", LENSES)
def test_a_written_table_is_the_documented_header_and_the_maps_row_by_row(tmp_path, model):
    plan = plan_for(model, size_wh=(96, 64), balance=1.0, allow_border=True)
    facts = write_remap_table(tmp_path / "ego.remap", plan)
    content = (tmp_path / "ego.remap").read_bytes()

    width, height = plan.source_size_wh
    magic, header_bytes, source_w, source_h, out_w, out_h, flags = struct.unpack_from("<8sIIIIII", content, 0)
    digest, reserved = struct.unpack_from("<QQ", content, 32)
    assert (magic, header_bytes, flags, reserved) == (b"ICRMAP01", 48, 0, 0)
    assert (source_w, source_h, out_w, out_h) == (width, height, 96, 64)
    assert len(content) == 48 + 8 * 96 * 64 and digest == plain_fnv1a64(content[48:])
    assert facts == {"file": "ego.remap", "fnv1a64": f"{digest:016x}", "bytes": len(content)}
    # Entry (u, v) is the pair at row v, column u: x first, then y, as little-endian float32.
    for u, v in ((0, 0), (95, 0), (17, 40), (95, 63)):
        entry = struct.unpack_from("<ff", content, 48 + 8 * (v * 96 + u))
        assert entry == (plan.map_x[v, u], plan.map_y[v, u])
    # Entries outside the source are written as they are, for the step to fill.
    assert plan.outside.any() and (plan.map_x.min() < 0 or plan.map_x.max() > width - 1)


def test_a_table_reads_back_as_it_was_written(tmp_path):
    plan = plan_for("fisheye", size_wh=(96, 64), balance=1.0, allow_border=True)
    facts = write_remap_table(str(tmp_path / "ego.remap"), plan)
    table = read_remap_table(str(tmp_path / "ego.remap"))
    assert (table.source_size_wh, table.output_size_wh) == (FISHEYE_SIZE, (96, 64))
    assert np.array_equal(table.map_x, plan.map_x) and np.array_equal(table.map_y, plan.map_y)
    assert table.map_x.dtype == np.float32 and table.fnv1a64 == facts["fnv1a64"]


def test_a_table_is_an_ordinary_file_that_replaces_the_one_before_it_and_leaves_nothing_beside_it(tmp_path):
    path = tmp_path / "ego.remap"
    write_remap_table(path, plan_for("pinhole", size_wh=(64, 48)))
    first = path.read_bytes()
    write_remap_table(path, plan_for("pinhole", size_wh=(96, 64)))
    assert path.read_bytes() != first and read_remap_table(path).output_size_wh == (96, 64)
    assert [entry.name for entry in tmp_path.iterdir()] == ["ego.remap"]
    # Another process reads it: it has the permissions any new file would, not a private temporary file's.
    umask = os.umask(0)
    os.umask(umask)
    assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~umask


def test_a_table_that_cannot_be_written_is_refused_by_name_and_leaves_what_was_there(tmp_path, monkeypatch):
    plan = plan_for("pinhole", size_wh=(64, 48))
    with pytest.raises(RemapTableError) as refused:
        write_remap_table(tmp_path / "missing" / "ego.remap", plan)
    assert str(refused.value) == "ego.remap could not be written" and not (tmp_path / "missing").exists()

    path = tmp_path / "ego.remap"
    path.write_bytes(b"the table before")

    def fails(source, destination):
        raise PermissionError(13, "Permission denied", str(destination))

    monkeypatch.setattr(os, "replace", fails)
    with pytest.raises(RemapTableError) as refused:
        write_remap_table(path, plan)
    assert str(refused.value) == "ego.remap could not be written" and str(tmp_path) not in str(refused.value)
    assert path.read_bytes() == b"the table before" and [entry.name for entry in tmp_path.iterdir()] == [
        "ego.remap"
    ]
    assert isinstance(refused.value, RectificationError)


def test_a_table_named_under_something_that_is_no_directory_is_refused_by_name_like_any_other(tmp_path):
    (tmp_path / "file").write_text("in the way")
    with pytest.raises(RemapTableError) as refused:
        write_remap_table(tmp_path / "file" / "ego.remap", plan_for("pinhole", size_wh=(64, 48)))
    # Not the system's own error for the file that could not be made, which names the directory.
    assert str(refused.value) == "ego.remap could not be written"


def test_a_write_that_is_interrupted_leaves_no_half_written_table_and_passes_the_interrupt_on(
    tmp_path, monkeypatch
):
    path = tmp_path / "ego.remap"
    path.write_bytes(b"the table before")
    seen = []

    def interrupted(descriptor):
        # The table is on its way to the disk under the name it is written to first.
        seen.extend(entry.name for entry in tmp_path.iterdir() if entry.name != "ego.remap")
        raise KeyboardInterrupt

    # Ctrl-C, or a signal the launcher turns into one, arriving while the file is being flushed.
    monkeypatch.setattr(os, "fsync", interrupted)
    with pytest.raises(KeyboardInterrupt):
        write_remap_table(path, plan_for("pinhole", size_wh=(64, 48)))
    assert len(seen) == 1 and seen[0].startswith(".ego.remap.") and seen[0].endswith(".tmp")
    assert path.read_bytes() == b"the table before" and [entry.name for entry in tmp_path.iterdir()] == [
        "ego.remap"
    ]


def test_a_table_for_a_source_of_odd_size_is_not_written_because_the_step_would_refuse_it(tmp_path):
    camera = good_intrinsics(image_size_wh=[641, 481])
    plan = plan_rectification(camera, (641, 481), OutputGeometry(SIZE))
    with pytest.raises(RemapTableError) as refused:
        write_remap_table(tmp_path / "ego.remap", plan)
    assert str(refused.value) == (
        "ego.remap: the GPU step corrects pictures with an even width and height, and the source is 641x481"
    )
    assert list(tmp_path.iterdir()) == []


def header(magic=b"ICRMAP01", header_bytes=48, source=(64, 48), output=(4, 2), flags=0, digest=None, payload=None):
    payload = np.zeros(8 * output[0] * output[1], np.uint8).tobytes() if payload is None else payload
    digest = plain_fnv1a64(payload) if digest is None else digest
    return struct.pack("<8sIIIIIIQQ", magic, header_bytes, *source, *output, flags, digest, 0) + payload


@pytest.mark.parametrize(
    "content, reason",
    [
        (header(magic=b"ICRMAP02"), "bad.remap is not a remap table"),
        (b"", "bad.remap is not a remap table"),
        (b"ICRMAP01" + b"\x00" * 20, "bad.remap ends inside its header"),
        (header(header_bytes=64), "bad.remap has a header of 64 bytes, and this reader knows the 48-byte one"),
        (header(flags=1), "bad.remap has flags this reader does not know"),
        (header(source=(63, 48)), "bad.remap has a zero or odd size (source 63x48, output 4x2)"),
        (header(source=(64, 0)), "bad.remap has a zero or odd size (source 64x0, output 4x2)"),
        (header(output=(4, 3), payload=b""), "bad.remap has a zero or odd size (source 64x48, output 4x3)"),
        (header(output=(0, 2), payload=b""), "bad.remap has a zero or odd size (source 64x48, output 0x2)"),
        (
            header(source=((1 << 24) + 2, 48)),
            "bad.remap has a size above 16777216 (source 16777218x48, output 4x2)",
        ),
        (
            header(output=((1 << 24) + 2, 1 << 24), payload=b""),
            "bad.remap has a size above 16777216 (source 64x48, output 16777218x16777216)",
        ),
        (header()[:-1], "bad.remap is 111 bytes, which is not the length of a 4x2 table"),
        (header() + b"\x00", "bad.remap is 113 bytes, which is not the length of a 4x2 table"),
        (header(output=(1 << 24, 1 << 24), payload=b""), "bad.remap is 48 bytes, which is not the length of a"),
        (header(digest=1), "bad.remap is damaged: its payload does not match its hash"),
    ],
)
def test_a_table_the_gpu_steps_reader_would_refuse_is_refused_in_a_sentence_that_names_the_file(
    tmp_path, content, reason
):
    path = tmp_path / "bad.remap"
    path.write_bytes(content)
    with pytest.raises(RemapTableError) as refused:
        read_remap_table(path)
    assert str(refused.value).startswith(reason) and str(tmp_path) not in str(refused.value)


def test_a_table_with_one_payload_bit_flipped_is_refused_as_damaged(tmp_path):
    path = tmp_path / "ego.remap"
    write_remap_table(path, plan_for("pinhole", size_wh=(64, 48)))
    content = bytearray(path.read_bytes())
    content[48 + 1000] ^= 0x10
    path.write_bytes(content)
    with pytest.raises(RemapTableError, match="ego.remap is damaged: its payload does not match its hash"):
        read_remap_table(path)


@pytest.mark.parametrize("missing", ["absent.remap", "a_directory"])
def test_a_table_that_cannot_be_opened_is_refused_by_name(tmp_path, missing):
    (tmp_path / "a_directory").mkdir()
    with pytest.raises(RemapTableError) as refused:
        read_remap_table(tmp_path / missing)
    assert str(refused.value) == f"{missing} could not be read"
