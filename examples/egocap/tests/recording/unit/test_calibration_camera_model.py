# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings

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
    PINHOLE_CAMERA,
    SIZE,
    board_pose,
    exact_view,
    fisheye_project,
    fisheye_rays,
    fisheye_view,
    rotation_error_deg,
)

from egocap.calibration import camera_model
from egocap.calibration.camera_model import (
    field_angle_deg,
    field_limit_deg,
    in_picture,
    normalised_rays,
    picture_corner_angle_deg,
    posed_projection,
    project,
    project_world,
    reprojection_rms,
)
from egocap.calibration.files import FISHEYE, PINHOLE, Intrinsics
from egocap.calibration.frames import homogeneous, invert_pose

#: A fisheye whose radial curve turns back at 60.4 degrees: past that it folds the scene over the picture.
FOLDING_FISHEYE = Intrinsics(FISHEYE_K, np.array([-0.3, 0.0, 0.0, 0.0]), SIZE, {}, FISHEYE)
#: A fisheye that spreads its rim, as a stereographic lens does, and short enough of focal length that its
#: curve passes 90 degrees' worth of radius inside the picture: 75.6 degrees off the axis, where the
#: picture goes on to 82.6.
SPREADING_K = np.array([[225.0, 0.0, 322.0], [0.0, 225.0, 238.0], [0.0, 0.0, 1.0]])
SPREADING_DIST = np.array([0.09, 0.008, 0.002, 0.0])
SPREADING_FISHEYE = Intrinsics(SPREADING_K, SPREADING_DIST, SIZE, {}, FISHEYE)
#: Strong barrel distortion under the radial-tangential model: its curve turns at 55.6 degrees.
BARREL = Intrinsics(K_TRUE, np.array([-0.3, 0.1, 0.0, 0.0, -0.02]), SIZE, {}, PINHOLE)
#: A wide radial-tangential lens whose curve, after bending inward, turns upward and rises all the way: its
#: model reaches every pixel of the picture, the corners 61.8 degrees off the axis.
RISING_K = np.array([[184.75, 0.0, 320.0], [0.0, 184.75, 240.0], [0.0, 0.0, 1.0]])
RISING = Intrinsics(RISING_K, np.array([-0.3, 0.1, 0.0, 0.0, 0.0]), SIZE, {}, PINHOLE)

#: Board poses in front of the fisheye camera: square on and near, tilted, and out at the picture's rim.
NEAR = board_pose(0, 0, 0, (0.0, 0.0, 0.3))
TILTED = board_pose(20, -25, 10, (0.02, -0.01, 0.33))
AT_THE_RIM = board_pose(10, -40, -20, (-0.35, 0.05, 0.25))


def _at_angle(degrees, towards=(1.0, 0.0)):
    """A point one meter from the camera, the given angle off its axis."""
    sideways = np.sin(np.radians(degrees)) * np.asarray(towards) / np.linalg.norm(towards)
    return [sideways[0], sideways[1], np.cos(np.radians(degrees))]


def _numeric_jacobian(function, at, step=1e-6):
    columns = []
    for index in range(len(at)):
        nudge = np.zeros(len(at))
        nudge[index] = step
        columns.append((function(at + nudge) - function(at - nudge)).ravel() / (2 * step))
    return np.array(columns).T


def _pose_error(found, truth):
    return float(np.linalg.norm(found[:3, 3] - truth[:3, 3])), rotation_error_deg(found, truth)


# --- where a point lands ----------------------------------------------------------------------------------------


def test_a_fisheye_camera_projects_as_the_model_written_out_and_not_as_a_pinhole_would():
    rng = np.random.default_rng(0)
    points = rng.normal(0.0, 1.0, (300, 3))
    points[:, 2] = np.abs(points[:, 2]) * 0.4 + 0.02
    pixels = project(points, FISHEYE_CAMERA)
    assert pixels.shape == (300, 2) and np.isfinite(pixels).all()
    assert np.abs(pixels - fisheye_project(points)).max() < 1e-9
    # The same numbers read as the other model's put a point 40 degrees off the axis tens of pixels away.
    misread = Intrinsics(FISHEYE_K, np.append(FISHEYE_DIST, 0.0), SIZE, {}, PINHOLE)
    off_axis = [_at_angle(40.0)]
    assert np.linalg.norm(project(off_axis, misread) - project(off_axis, FISHEYE_CAMERA)) > 30.0


def test_a_pinhole_camera_projects_as_opencv_does_and_a_corrected_picture_needs_no_coefficient():
    points = np.array([[0.1, -0.05, 0.6], [-0.2, 0.1, 0.9], [0.0, 0.0, 2.0]])
    expected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K_TRUE, DIST_TRUE)
    assert np.allclose(project(points, PINHOLE_CAMERA), expected.reshape(-1, 2), atol=1e-9)
    # With every coefficient zero the picture is the plain perspective one.
    ideal = project(points, IDEAL_CAMERA)
    assert np.allclose(ideal[:, 0], K_TRUE[0, 0] * points[:, 0] / points[:, 2] + K_TRUE[0, 2])
    assert np.allclose(ideal[:, 1], K_TRUE[1, 1] * points[:, 1] / points[:, 2] + K_TRUE[1, 2])


@pytest.mark.parametrize("camera", [PINHOLE_CAMERA, IDEAL_CAMERA, FISHEYE_CAMERA])
def test_a_point_at_or_behind_the_camera_plane_has_no_pixel_under_either_model(camera):
    pixels = project([[0.0, 0.0, 1.0], [0.1, 0.0, -1.0], [0.1, 0.2, 0.0], [0.05, 0.0, 0.5]], camera)
    assert np.allclose(pixels[0], camera.K[:2, 2]) and np.isfinite(pixels[3]).all()
    assert np.isnan(pixels[1]).all() and np.isnan(pixels[2]).all()
    # Nothing in front of the camera is a result too, not an error; so is nothing at all.
    assert np.isnan(project([[0.0, 0.0, -2.0]], camera)).all()
    assert project(np.zeros((0, 3)), camera).shape == (0, 2)
    # A point that is not a number, as a joint its glove left out is, stays one.
    assert np.isnan(project([[np.nan, np.nan, np.nan]], camera)).all()


def test_opencv_would_mirror_a_point_behind_the_fisheye_camera_into_the_picture():
    # Why the guard is there: left to itself the projection answers as if the point were in front.
    behind = np.array([[[0.1, 0.05, -1.0]]])
    mirrored, _ = cv2.fisheye.projectPoints(behind, np.zeros(3), np.zeros(3), FISHEYE_K, FISHEYE_DIST)
    assert np.isfinite(mirrored).all() and 0 < mirrored[0, 0, 0] < SIZE[0] and 0 < mirrored[0, 0, 1] < SIZE[1]
    assert np.isnan(project(behind, FISHEYE_CAMERA)).all()


def test_a_point_past_where_the_lens_curve_turns_has_no_pixel_instead_of_one_folded_back_into_the_picture():
    assert field_limit_deg(FOLDING_FISHEYE) == pytest.approx(np.degrees(np.sqrt(1 / 0.9)), abs=1e-9)
    inside, outside = _at_angle(55.0), _at_angle(75.0)
    raw, _ = cv2.fisheye.projectPoints(
        np.array([[inside, outside]]), np.zeros(3), np.zeros(3), FOLDING_FISHEYE.K, FOLDING_FISHEYE.dist
    )
    # Left to itself the model puts the point further out nearer the centre than the one further in.
    assert raw[0, 1, 0] < raw[0, 0, 0]
    pixels = project([inside, outside], FOLDING_FISHEYE)
    assert np.allclose(pixels[0], raw[0, 0]) and np.isnan(pixels[1]).all()
    # The radial-tangential model folds the same way, and is held to its own turning point.
    assert 55.0 < field_limit_deg(BARREL) < 56.0
    pixels = project([_at_angle(50.0), _at_angle(60.0)], BARREL)
    assert np.isfinite(pixels[0]).all() and np.isnan(pixels[1]).all()


def test_world_points_are_carried_into_the_camera_before_projection():
    T_camera_world = invert_pose(homogeneous(np.eye(3), [1.0, 2.0, 3.0]))
    for camera in (PINHOLE_CAMERA, FISHEYE_CAMERA):
        # The camera sits at (1, 2, 3) looking along the world's Z: a point one meter on is on its axis.
        on_axis = project_world([1.0, 2.0, 4.0], T_camera_world, camera)
        assert on_axis.shape == (1, 2) and np.allclose(on_axis[0], camera.K[:2, 2])
        aside = project_world([[1.3, 2.0, 4.0], [1.0, 2.0, 2.0]], T_camera_world, camera)
        assert np.allclose(aside[0], project([[0.3, 0.0, 1.0]], camera)[0]) and np.isnan(aside[1]).all()


# --- how far a model reaches ------------------------------------------------------------------------------------


def _numeric_limit_deg(camera):
    """Where a camera's radial curve first stops rising, found by walking out along it."""
    tangent = np.linspace(0.0, 8.0, 80001)[1:]
    points = np.column_stack([tangent, np.zeros_like(tangent), np.ones_like(tangent)])
    radial = np.zeros(len(camera.dist))
    # Only the radial terms: the tangential ones are what the limit leaves out.
    radial[[0, 1, 4]] = camera.dist[[0, 1, 4]]
    radial[5:8] = camera.dist[5:8]
    curve, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), np.eye(3), radial)
    steps = np.diff(curve.reshape(-1, 2)[:, 0])
    turned = np.flatnonzero(~(steps > 0))
    return float(np.degrees(np.arctan(tangent[turned[0]]))) if turned.size else 90.0


@pytest.mark.parametrize(
    "coefficients",
    [
        [-0.3, 0.1, 0.0, 0.0, -0.02],
        [-0.12, 0.05, 0.001, -0.0015, -0.01],
        # A rational model: its denominator bends the curve, and where it reaches zero the curve ends.
        [-0.3, 0.1, 0.0, 0.0, -0.02, 0.1, 0.0, 0.0],
        [-0.3, 0.1, 0.0, 0.0, -0.02, -2.0, 0.0, 0.0],
        [0.1] * 14,
    ],
)
def test_the_limit_of_a_radial_tangential_model_is_where_its_curve_stops_rising(coefficients):
    camera = Intrinsics(K_TRUE, np.array(coefficients), SIZE, {}, PINHOLE)
    assert field_limit_deg(camera) == pytest.approx(_numeric_limit_deg(camera), abs=0.01)


@pytest.mark.parametrize("coefficients", [[], [0.0] * 4, [-0.3, 0.1, 0.0, 0.0]])
def test_a_radial_tangential_vector_shorter_than_five_is_read_as_opencv_reads_it(coefficients):
    short = Intrinsics(K_TRUE, np.array(coefficients), SIZE, {}, PINHOLE)
    padded = Intrinsics(K_TRUE, np.array([*coefficients, 0.0, 0.0, 0.0, 0.0, 0.0][:5]), SIZE, {}, PINHOLE)
    assert field_limit_deg(short) == field_limit_deg(padded)
    points = np.array([[0.1, -0.05, 0.6], [-0.2, 0.1, 0.9]])
    assert np.allclose(project(points, short), project(points, padded))
    pixels = [[100.0, 80.0], [500.0, 400.0]]
    assert np.allclose(normalised_rays(pixels, short), normalised_rays(pixels, padded))


def test_a_model_whose_curve_never_turns_reaches_ninety_degrees_and_no_further():
    assert field_limit_deg(IDEAL_CAMERA) == 90.0
    assert field_limit_deg(Intrinsics(FISHEYE_K, np.zeros(4), SIZE, {}, FISHEYE)) == 90.0
    assert field_limit_deg(FISHEYE_CAMERA) == 90.0 and field_limit_deg(SPREADING_FISHEYE) == 90.0
    # Just short of the plane a point still has a pixel; on it, none.
    assert np.isfinite(project([_at_angle(89.0)], FISHEYE_CAMERA)).all()


@pytest.mark.parametrize("model, count", [(PINHOLE, 5), (FISHEYE, 4)])
def test_coefficients_that_are_not_numbers_describe_no_lens_and_place_nothing(model, count):
    for bad in (np.nan, np.inf):
        broken = Intrinsics(K_TRUE, np.array([bad] + [0.0] * (count - 1)), SIZE, {}, model)
        assert field_limit_deg(broken) == 0.0
        assert np.isnan(project([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]], broken)).all()
        assert np.isnan(normalised_rays([[320.0, 240.0]], broken)).all()
        assert picture_corner_angle_deg(broken) is None


# --- which way a pixel looks ------------------------------------------------------------------------------------


def _pixel_grid(step=40):
    across, down = np.meshgrid(np.arange(0, SIZE[0], step, dtype=float), np.arange(0, SIZE[1], step, dtype=float))
    return np.column_stack([across.ravel(), down.ravel()])


def test_a_fisheye_pixels_direction_is_the_models_inverse_over_the_whole_picture():
    pixels = np.vstack([_pixel_grid(), FISHEYE_K[:2, 2], [[0.0, 0.0], [SIZE[0] - 1.0, SIZE[1] - 1.0]]])
    rays = normalised_rays(pixels, FISHEYE_CAMERA)
    truth = fisheye_rays(pixels)
    assert rays.shape == (len(pixels), 2) and np.isfinite(rays).all()
    assert np.abs(rays - truth[:, :2] / truth[:, 2:]).max() < 1e-9
    # At the principal point the direction is the axis.
    assert np.allclose(normalised_rays([FISHEYE_K[:2, 2]], FISHEYE_CAMERA), 0.0)
    # Back through the projection each direction lands on the pixel it came from.
    assert np.abs(project(np.column_stack([rays, np.ones(len(rays))]), FISHEYE_CAMERA) - pixels).max() < 1e-8


def test_a_lens_that_spreads_its_rim_keeps_its_directions_right_out_to_the_pictures_corners():
    # Past the radius that 90 degrees would have on an equal-angle lens, OpenCV's own fisheye undistortion
    # stops following the curve, and that radius lies inside this picture: such pixels are the ones meant.
    pixels = np.vstack([_pixel_grid(), [[0.0, 0.0], [SIZE[0] - 1.0, 0.0], [0.0, SIZE[1] - 1.0]]])
    past = np.linalg.norm((pixels - SPREADING_K[:2, 2]) / SPREADING_K[0, 0], axis=1) > np.pi / 2
    assert past.sum() >= 8
    rays = normalised_rays(pixels, SPREADING_FISHEYE)
    truth = fisheye_rays(pixels, SPREADING_K, SPREADING_DIST)
    assert np.isfinite(rays).all() and np.allclose(rays, truth[:, :2] / truth[:, 2:], rtol=1e-9, atol=1e-12)
    angles = field_angle_deg(pixels, SPREADING_FISHEYE)
    assert np.allclose(angles, np.degrees(np.arccos(truth[:, 2])), atol=1e-9)
    assert angles[past].min() > 75.5 and angles.max() == pytest.approx(82.62, abs=0.01)
    assert picture_corner_angle_deg(SPREADING_FISHEYE) == pytest.approx(angles.max(), abs=1e-9)


def test_a_fisheye_pixel_past_where_the_curve_turns_has_no_direction():
    # The folding lens's curve, theta - 0.3 theta^3, tops out 60.4 degrees off the axis, 198 pixels from the
    # principal point; its picture's corners lie outside that.
    def radius_px(degrees):
        angle = np.radians(degrees)
        return FISHEYE_K[0, 0] * (angle - 0.3 * angle**3)

    assert radius_px(60.395) == pytest.approx(198.17, abs=0.01)
    inside = FISHEYE_K[:2, 2] + [radius_px(55.0), 0.0]
    outside = FISHEYE_K[:2, 2] + [radius_px(60.395) + 6.0, 0.0]
    rays = normalised_rays([inside, outside, [0.0, 0.0]], FOLDING_FISHEYE)
    assert np.isfinite(rays[0]).all() and np.isnan(rays[1]).all() and np.isnan(rays[2]).all()
    assert field_angle_deg([inside], FOLDING_FISHEYE)[0] == pytest.approx(55.0, abs=1e-6)
    assert picture_corner_angle_deg(FOLDING_FISHEYE) is None


def test_a_pinhole_pixels_direction_undoes_the_distortion_and_one_the_model_cannot_place_has_none():
    pixels = _pixel_grid()
    # Without distortion a direction is the pixel taken back through the matrix.
    plain = normalised_rays(pixels, IDEAL_CAMERA)
    assert np.allclose(plain, (pixels - K_TRUE[:2, 2]) / [K_TRUE[0, 0], K_TRUE[1, 1]], atol=1e-12)
    # With it, projecting the direction again lands on the pixel: far closer than the half pixel asked.
    rays = normalised_rays(pixels, PINHOLE_CAMERA)
    back = project(np.column_stack([rays, np.ones(len(rays))]), PINHOLE_CAMERA)
    assert np.isfinite(rays).all() and np.abs(back - pixels).max() < 1e-6
    # The barrel lens's curve tops out where it turns, 472 pixels from the principal point; a pixel short of
    # that has a direction, and no direction lands further out.
    reach = np.tan(np.radians(field_limit_deg(BARREL)))
    k1, k2, _, _, k3 = BARREL.dist
    top_px = K_TRUE[0, 0] * reach * (1 + k1 * reach**2 + k2 * reach**4 + k3 * reach**6)
    assert top_px == pytest.approx(471.6, abs=0.1)
    centre = K_TRUE[:2, 2]
    rays = normalised_rays([centre + [top_px - 5.0, 0.0], centre + [top_px + 5.0, 0.0]], BARREL)
    assert np.isfinite(rays[0]).all() and np.isnan(rays[1]).all()
    # Asked of that pixel alone, there is nothing left to refine and the answer is the same.
    assert np.isnan(normalised_rays([centre + [top_px + 5.0, 0.0]], BARREL)).all()
    assert normalised_rays(np.zeros((0, 2)), PINHOLE_CAMERA).shape == (0, 2)
    assert normalised_rays(np.zeros((0, 2)), FISHEYE_CAMERA).shape == (0, 2)
    assert field_angle_deg(np.zeros((0, 2)), FISHEYE_CAMERA).shape == (0,)


def _whole_picture(step=20):
    corners = [[0.0, 0.0], [SIZE[0] - 1.0, 0.0], [0.0, SIZE[1] - 1.0], [SIZE[0] - 1.0, SIZE[1] - 1.0]]
    return np.vstack([_pixel_grid(step), corners])


def test_a_pinhole_lens_whose_curve_turns_upward_has_a_direction_for_every_pixel_of_its_picture():
    assert field_limit_deg(RISING) == 90.0
    pixels = _whole_picture()
    rays = normalised_rays(pixels, RISING)
    back = project(np.column_stack([rays, np.ones(len(rays))]), RISING)
    assert np.isfinite(rays).all() and np.abs(back - pixels).max() < 1e-9
    # The picture's corner, by the curve written out: r (1 - 0.3 r^2 + 0.1 r^4) rises all the way, and reaches
    # the corner's distance from the principal point 61.77 degrees off the axis.
    tangent = np.tan(np.radians(np.linspace(0.0, 89.0, 890001)))
    curve = tangent * (1 - 0.3 * tangent**2 + 0.1 * tangent**4)
    assert np.all(np.diff(curve) > 0)
    corner = np.degrees(np.arctan(np.interp(np.hypot(320.0, 240.0) / RISING_K[0, 0], curve, tangent)))
    assert corner == pytest.approx(61.77, abs=0.01)
    assert field_angle_deg([[0.0, 0.0]], RISING)[0] == pytest.approx(corner, abs=1e-4)
    assert picture_corner_angle_deg(RISING) == pytest.approx(corner, abs=1e-4)
    # OpenCV's own undistortion does not settle on that pixel however many rounds it is given.
    rounds = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 1000, 1e-12)
    opencv = cv2.undistortPointsIter(np.zeros((1, 1, 2)), RISING_K, RISING.dist, None, None, rounds).reshape(2)
    assert np.linalg.norm(project([[opencv[0], opencv[1], 1.0]], RISING)) > 20.0


@pytest.mark.parametrize(
    "coefficients",
    [
        # Tangential terms beside a curve that turns upward.
        [-0.25, 0.08, 0.004, -0.003, 0.0],
        # A rational model, then thin-prism terms, then a tilted sensor: OpenCV's longer vectors.
        [1.0, 0.5, 0.001, -0.001, 0.1, 1.2, 0.6, 0.12],
        [-0.2, 0.06, 0.001, -0.001, 0.0, 0.0, 0.0, 0.0, 0.002, -0.001, 0.001, 0.002],
        [-0.2, 0.06, 0.001, -0.001, 0.0, 0.0, 0.0, 0.0, 0.002, -0.001, 0.001, 0.002, 0.02, -0.015],
    ],
)
def test_a_pinhole_pixels_direction_takes_in_every_term_of_the_model_and_not_only_the_radial_curve(coefficients):
    camera = Intrinsics(RISING_K, np.array(coefficients), SIZE, {}, PINHOLE)
    pixels = _whole_picture()
    rays = normalised_rays(pixels, camera)
    back = project(np.column_stack([rays, np.ones(len(rays))]), camera)
    assert np.isfinite(rays).all() and np.abs(back - pixels).max() < 1e-9
    # The radial curve alone, which is where the search starts, is pixels off: the other terms are not small.
    radial = np.zeros(len(coefficients))
    radial[[0, 1, 4]] = np.asarray(coefficients)[[0, 1, 4]]
    radial[5:8] = np.asarray(coefficients)[5:8]
    alone = normalised_rays(pixels, Intrinsics(RISING_K, radial, SIZE, {}, PINHOLE))
    assert np.abs(project(np.column_stack([alone, np.ones(len(alone))]), camera) - pixels).max() > 1.0
    # At the principal point the direction is the axis.
    assert np.allclose(normalised_rays([RISING_K[:2, 2]], camera), 0.0, atol=1e-12)


def test_a_pixel_on_the_very_top_of_a_curve_that_turns_or_not_a_number_raises_and_warns_of_nothing():
    reach = np.tan(np.radians(field_limit_deg(BARREL)))
    k1, k2, _, _, k3 = BARREL.dist
    top_px = K_TRUE[0, 0] * reach * (1 + k1 * reach**2 + k2 * reach**4 + k3 * reach**6)
    centre = K_TRUE[:2, 2]
    pixels = [centre + [top_px, 0.0], centre + [top_px - 1e-7, 0.0], [np.nan, 0.0], [np.inf, 1.0], [1e9, -1e9]]
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        rays = normalised_rays(pixels, BARREL)
        folding = normalised_rays(pixels, FOLDING_FISHEYE)
    # Where the curve is level there is no slope to follow: whatever comes of that pixel either projects back
    # onto it or is no direction.
    assert np.isnan(rays[2:]).all() and np.isnan(folding[2:]).all()
    for ray, pixel in zip(rays[:2], pixels[:2]):
        assert np.isnan(ray).all() or np.linalg.norm(project([[ray[0], ray[1], 1.0]], BARREL) - pixel) < 0.5


def test_the_field_angle_is_the_angle_between_a_pixels_direction_and_the_optical_axis():
    assert field_angle_deg([K_TRUE[:2, 2]], IDEAL_CAMERA)[0] == pytest.approx(0.0, abs=1e-9)
    # One focal length to the side of the principal point is 45 degrees off the axis of a plain camera.
    assert field_angle_deg([K_TRUE[:2, 2] + [K_TRUE[0, 0], 0.0]], IDEAL_CAMERA)[0] == pytest.approx(45.0)
    pixels = _pixel_grid()
    truth = np.degrees(np.arccos(fisheye_rays(pixels)[:, 2]))
    assert np.allclose(field_angle_deg(pixels, FISHEYE_CAMERA), truth, atol=1e-9) and truth.max() > 70.0


def test_the_pictures_corner_angle_is_that_of_its_furthest_corner_under_the_model():
    corners = np.array([[0.0, 0.0], [SIZE[0] - 1.0, 0.0], [0.0, SIZE[1] - 1.0], [SIZE[0] - 1.0, SIZE[1] - 1.0]])
    # Under a plain camera a corner's angle is the arctangent of its distance from the principal point in
    # focal lengths. The principal point is off the middle, so the corners differ: the furthest is asked for.
    plain = np.degrees(np.arctan(np.linalg.norm((corners - K_TRUE[:2, 2]) / [K_TRUE[0, 0], K_TRUE[1, 1]], axis=1)))
    assert plain.max() - plain.min() > 0.2
    assert picture_corner_angle_deg(IDEAL_CAMERA) == pytest.approx(plain.max(), abs=1e-9)
    truth = np.degrees(np.arccos(fisheye_rays(corners)[:, 2]))
    assert picture_corner_angle_deg(FISHEYE_CAMERA) == pytest.approx(truth.max(), abs=1e-9)
    assert 79.0 < truth.max() < 81.0
    # Under the barrel lens a corner's angle is where the lens's curve, written out, reaches the corner's
    # distance from the principal point: found here by halving, up to where the curve turns.
    k1, k2, _, _, k3 = BARREL.dist
    distances = np.linalg.norm((corners - K_TRUE[:2, 2]) / [K_TRUE[0, 0], K_TRUE[1, 1]], axis=1)
    low, high = np.zeros(4), np.full(4, np.tan(np.radians(field_limit_deg(BARREL))))
    for _ in range(60):
        middle = (low + high) / 2
        beyond = middle * (1 + k1 * middle**2 + k2 * middle**4 + k3 * middle**6) > distances
        low, high = np.where(beyond, low, middle), np.where(beyond, middle, high)
    bent = np.degrees(np.arctan(low))
    assert picture_corner_angle_deg(BARREL) == pytest.approx(bent.max(), abs=1e-6) and 44.0 < bent.max() < 46.0
    # The lens squeezes the rim, so the same corner looks further out than under the plain camera.
    assert bent.max() > plain.max() + 5.0
    # A model that stops short of a corner of its own picture has no such angle to give.
    narrow = Intrinsics(K_TRUE * [[0.7], [0.7], [1.0]], BARREL.dist, SIZE, {}, PINHOLE)
    assert picture_corner_angle_deg(narrow) is None


# --- an object at a pose ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("camera", [PINHOLE_CAMERA, FISHEYE_CAMERA])
def test_the_projection_at_a_pose_comes_with_how_it_moves_with_the_pose_and_with_the_camera(camera):
    view = exact_view(0, TILTED)
    rvec, _ = cv2.Rodrigues(TILTED[:3, :3])
    pose = np.concatenate([rvec.ravel(), TILTED[:3, 3]])
    pixels, by_pose, by_camera = posed_projection(view.object_points, pose[:3], pose[3:], camera)
    in_camera = view.object_points.astype(np.float64) @ TILTED[:3, :3].T + TILTED[:3, 3]
    assert np.allclose(pixels, project(in_camera, camera), atol=1e-9)
    count = 2 * view.corners
    assert by_pose.shape == (count, 6) and by_camera.shape == (count, 4 + len(camera.dist))

    def at_pose(moved):
        return posed_projection(view.object_points, moved[:3], moved[3:], camera)[0]

    def with_camera(numbers):
        matrix = np.array([[numbers[0], 0.0, numbers[2]], [0.0, numbers[1], numbers[3]], [0.0, 0.0, 1.0]])
        changed = Intrinsics(matrix, numbers[4:], SIZE, {}, camera.model)
        return posed_projection(view.object_points, pose[:3], pose[3:], changed)[0]

    numbers = np.concatenate([[camera.K[0, 0], camera.K[1, 1], camera.K[0, 2], camera.K[1, 2]], camera.dist])
    # Each column is the slope found by nudging that one number: the pose's six, then focal lengths,
    # principal point and coefficients in that order.
    assert np.allclose(by_pose, _numeric_jacobian(at_pose, pose), rtol=1e-5, atol=1e-4)
    assert np.allclose(by_camera, _numeric_jacobian(with_camera, numbers), rtol=1e-5, atol=1e-4)


def test_no_point_is_left_out_of_the_projection_at_a_pose_even_behind_the_camera():
    behind = homogeneous(np.eye(3), [0.0, 0.0, -1.0])
    view = exact_view(0, TILTED)
    for camera in (PINHOLE_CAMERA, FISHEYE_CAMERA):
        pixels, by_pose, _ = posed_projection(view.object_points, np.zeros(3), behind[:3, 3], camera)
        assert np.isfinite(pixels).all() and np.isfinite(by_pose).all()


def test_the_reprojection_rms_is_the_root_mean_square_corner_distance_in_pixels():
    for camera, view in ((PINHOLE_CAMERA, exact_view(3, TILTED)), (FISHEYE_CAMERA, fisheye_view(3, TILTED))):
        assert reprojection_rms(view, TILTED, camera) < 1e-3
        shifted = type(view)(view.frame, view.ids, view.image_points + np.float32([3.0, 4.0]), view.object_points)
        assert reprojection_rms(shifted, TILTED, camera) == pytest.approx(5.0, abs=1e-3)
        # At a pose that puts the board behind the camera there is nothing to measure.
        assert np.isnan(reprojection_rms(view, homogeneous(np.eye(3), [0.0, 0.0, -1.0]), camera))


# --- the board's pose -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("truth", [NEAR, TILTED, AT_THE_RIM])
def test_the_boards_pose_is_recovered_from_exact_corners_under_the_fisheye_model(truth):
    view = fisheye_view(0, truth)
    assert view.corners >= 20
    pose, rms = camera_model.board_pose(view, FISHEYE_CAMERA)
    meters, degrees = _pose_error(pose, truth)
    assert meters < 1e-5 and degrees < 1e-3 and rms < 1e-3


def test_the_boards_pose_is_recovered_from_exact_corners_under_the_pinhole_model_as_opencv_poses_it(monkeypatch):
    truth = board_pose(20, -25, 10, (0.02, -0.01, 0.65))
    for camera, view in (
        (PINHOLE_CAMERA, exact_view(0, truth)),
        (IDEAL_CAMERA, exact_view(0, truth, dist=np.zeros(5))),
    ):
        pose, rms = camera_model.board_pose(view, camera)
        meters, degrees = _pose_error(pose, truth)
        assert meters < 1e-5 and degrees < 1e-3 and rms < 1e-3
    # The radial-tangential model is the one OpenCV poses a board through itself: no refinement is run.
    monkeypatch.setattr(camera_model, "_refined_pose", lambda *args: pytest.fail("the pinhole pose is OpenCV's"))
    assert camera_model.board_pose(exact_view(0, truth), PINHOLE_CAMERA) is not None


def test_a_fisheye_pose_from_noisy_corners_at_the_rim_fits_them_in_pixels_as_well_as_any_pose_can():
    errors, fits = [], []
    for seed in range(12):
        view = fisheye_view(seed, AT_THE_RIM, noise_px=0.3, seed=100)
        pose, rms = camera_model.board_pose(view, FISHEYE_CAMERA)
        errors.append(_pose_error(pose, AT_THE_RIM))
        fits.append((rms, reprojection_rms(view, AT_THE_RIM, FISHEYE_CAMERA)))
    assert field_angle_deg(view.image_points, FISHEYE_CAMERA).max() > 60.0
    # The pose found fits the noisy corners better than the true pose does: it is the best fit in pixels.
    assert all(found <= at_truth + 1e-9 for found, at_truth in fits)
    assert 0.3 < np.mean([found for found, _ in fits]) < 0.45
    # Twenty-seven corners, 34 to 66 degrees off the axis, found to 0.3 px by a camera of 282 px focal
    # length: over 40 such views the pose was at most 5.7 mm and 1.3 degrees off (median 0.7 mm, 0.24).
    assert max(meters for meters, _ in errors) < 0.01 and max(degrees for _, degrees in errors) < 2.0


def test_the_refinement_starts_from_the_pose_found_from_directions_and_only_ever_improves_on_it(monkeypatch):
    view = fisheye_view(1, AT_THE_RIM, noise_px=0.3, seed=7)
    started = {}
    real = camera_model._refined_pose

    def watched(board, corners, rvec, tvec, camera):
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        started["rms"] = reprojection_rms(view, homogeneous(rotation, np.asarray(tvec).reshape(3)), camera)
        return real(board, corners, rvec, tvec, camera)

    monkeypatch.setattr(camera_model, "_refined_pose", watched)
    _, rms = camera_model.board_pose(view, FISHEYE_CAMERA)
    assert rms <= started["rms"] and started["rms"] < 0.6


def test_corners_the_fisheye_model_has_no_direction_for_are_left_out_of_the_pose_and_of_its_error():
    # The folding lens reaches 60 degrees; this board straddles that, some corners inside and some past it.
    truth = board_pose(0, -35, 0, (-0.30, 0.0, 0.25))
    view = fisheye_view(0, truth, K=FOLDING_FISHEYE.K, dist=np.zeros(4))
    inside = np.isfinite(normalised_rays(view.image_points, FOLDING_FISHEYE)).all(axis=1)
    assert 8 <= inside.sum() < view.corners
    # Seen through the folding lens itself, the corners it can place lie where it puts them.
    placed = project(
        view.object_points[inside].astype(np.float64) @ truth[:3, :3].T + truth[:3, 3], FOLDING_FISHEYE
    )
    seen = view.image_points.copy()
    seen[inside] = placed
    mixed = type(view)(view.frame, view.ids, seen, view.object_points)
    pose, rms = camera_model.board_pose(mixed, FOLDING_FISHEYE)
    meters, degrees = _pose_error(pose, truth)
    # The corners past its reach are far from where any pose would put them, and count for nothing.
    assert meters < 1e-4 and degrees < 0.01 and rms < 1e-2


def test_a_view_gives_no_pose_when_its_corners_or_those_left_to_it_do_not_span_the_board():
    one_row = exact_view(0, TILTED, ids=range(7))
    assert not one_row.spans_plane
    assert camera_model.board_pose(one_row, PINHOLE_CAMERA) is None
    assert camera_model.board_pose(fisheye_view(0, TILTED, ids=range(7)), FISHEYE_CAMERA) is None
    # Two rows of the board, of which the folding lens has a direction for one only.
    truth = board_pose(0, 0, 0, (0.0, 0.0, 0.3))
    view = fisheye_view(0, truth, ids=range(14))
    seen = view.image_points.copy()
    seen[7:] = [SIZE[0] - 1.0, SIZE[1] - 1.0]
    lost_a_row = type(view)(view.frame, view.ids, seen, view.object_points)
    assert lost_a_row.spans_plane and camera_model.board_pose(lost_a_row, FOLDING_FISHEYE) is None


@pytest.mark.parametrize(
    "camera, view", [(PINHOLE_CAMERA, exact_view(0, TILTED)), (FISHEYE_CAMERA, fisheye_view(0, TILTED))]
)
def test_a_pose_opencv_cannot_find_or_that_cannot_hold_its_own_corners_is_no_pose(monkeypatch, camera, view):
    assert camera_model.board_pose(view, camera) is not None
    # A pose behind the camera, under which the model places none of the corners it was found from.
    behind = (True, np.zeros((3, 1)), np.array([[0.0], [0.0], [-1.0]]))
    monkeypatch.setattr(cv2, "solvePnP", lambda *args, **kwargs: behind)
    monkeypatch.setattr(camera_model, "_refined_pose", lambda board, corners, rvec, tvec, lens: (rvec, tvec))
    assert camera_model.board_pose(view, camera) is None
    # OpenCV says by its return value that it found none.
    monkeypatch.setattr(cv2, "solvePnP", lambda *args, **kwargs: (False, None, None))
    assert camera_model.board_pose(view, camera) is None


def test_a_picture_reaches_half_a_pixel_past_the_centres_of_its_first_and_last_pixels():
    # A whole number is a pixel's centre, so four pixels across lie from -0.5 up to, and not at, 3.5.
    across = [[-0.51, 1.0], [-0.5, 1.0], [0.0, 1.0], [3.49, 1.0], [3.5, 1.0], [4.0, 1.0]]
    assert in_picture(across, (4, 3)).tolist() == [False, True, True, True, False, False]
    down = [[1.0, -0.51], [1.0, -0.5], [1.0, 2.49], [1.0, 2.5]]
    assert in_picture(down, (4, 3)).tolist() == [False, True, True, False]
    # A margin grows the picture by as much on every side, and a pixel that is not a number is never in it.
    assert in_picture(
        [[-2.5, -2.5], [5.49, 4.49], [5.5, 1.0], [np.nan, 1.0], [1.0, np.nan]], (4, 3), 2.0
    ).tolist() == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert in_picture([1.0, 1.0], (4, 3)).tolist() == [True]
