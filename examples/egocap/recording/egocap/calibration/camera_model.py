# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What depends on a camera's lens model: where a point lands in the picture, which way a pixel looks, and how
the board stands in front of the camera.

``files`` names the two models, OpenCV's radial-tangential one (pinhole) and its fisheye one; a corrected
picture is a pinhole camera whose coefficients are all zero. Each model has its own OpenCV functions, and one
model's coefficients fed to the other's give a plausible wrong answer, so every other module comes here with
an ``Intrinsics`` and none calls OpenCV's projection, undistortion or pose functions for a calibrated camera.

Points are in the camera's optical frame (X right, Y down, Z along the view), in meters; pixels are (u, v).

Pixel coordinates are OpenCV's: a whole number is the centre of a pixel, so a picture ``width`` across covers
``-0.5 <= u < width - 0.5`` and its corner is at ``(-0.5, -0.5)``. Whatever turns a position in a picture into
a pixel or back keeps to that, here (``in_picture``, ``resampled_K``) and on the page that takes an operator's
clicks (``PICTURE_CORNER_PX`` in the frontend's ``gloveOffsetApi.ts``).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

from .board import BoardView
from .files import FISHEYE, Intrinsics
from .frames import homogeneous

#: A point nearer the camera plane than this, or behind it, has no pixel.
_MIN_DEPTH_M = 1e-6
#: How far, in pixels, a pixel's ray may land from the pixel when projected again and still be believed.
_ROUND_TRIP_PX = 0.5
#: Halvings of a radial curve's interval: each gains a bit, and a double has 52.
_BISECTIONS = 52
#: How near the radial curve must come to a pixel's radius, as a share of it, for the pixel to lie on the
#: curve's rising part: far above what the halving leaves, far below a pixel.
_ON_CURVE = 1e-9
#: Newton steps from the radial curve's answer to the whole radial-tangential model's. The tangential terms
#: move a ray by a few percent of its length, and each step squares what is left of that.
_NEWTON_STEPS = 6
#: Columns of OpenCV's radial-tangential projection Jacobian that say how a pixel moves with its point
#: across the view: those of the translation's first two parts.
_PINHOLE_ACROSS_COLUMNS = slice(3, 5)
#: Columns of OpenCV's fisheye projection Jacobian: the camera's numbers first, then the pose.
_FISHEYE_CAMERA_COLUMNS = slice(0, 8)
_FISHEYE_POSE_COLUMNS = slice(8, 14)
#: Columns of its radial-tangential one: the pose first, then the camera's numbers.
_PINHOLE_POSE_COLUMNS = slice(0, 6)


def resampled_K(K: Any, scale_x: float, scale_y: float) -> np.ndarray:
    """The camera matrix of a picture resampled to ``scale`` times as many pixels across and down.

    A resample keeps the picture's corner in place, not the centre of its first pixel, so a centre ``c``
    moves to ``scale * (c + 0.5) - 0.5``. Scaling the principal point alone leaves it off by
    ``(scale - 1) / 2`` pixels.
    """
    resampled = np.diag([scale_x, scale_y, 1.0]) @ np.asarray(K, dtype=np.float64)
    resampled[0, 2] += (scale_x - 1.0) / 2.0
    resampled[1, 2] += (scale_y - 1.0) / 2.0
    return resampled


def in_picture(pixels: Any, size_wh: tuple[int, int], margin_px: float = 0.0) -> np.ndarray:
    """Which pixels (N, 2) lie in a picture grown by a margin on every side; a NaN pixel never does."""
    points = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    # The picture starts half a pixel before the centre of its first pixel and ends half a pixel after the
    # centre of its last.
    low, high = -0.5 - margin_px, np.asarray(size_wh, dtype=np.float64) - 0.5 + margin_px
    return ((points >= low) & (points < high)).all(axis=1)


def _smallest_positive_root(coefficients: np.ndarray) -> float:
    """The smallest positive real root of a polynomial given lowest power first; infinity when it has none."""
    roots = np.roots(coefficients[::-1])
    real = roots.real[(np.abs(roots.imag) < 1e-9) & (roots.real > 0.0)]
    return float(real.min()) if real.size else math.inf


def field_limit_deg(intrinsics: Intrinsics) -> float:
    """The angle from the optical axis at which a model's radial curve stops rising, and 90 degrees at most.

    Past it the model folds the scene back over the picture: a point further out lands nearer the centre
    than one before it. The tangential and thin-prism terms of the radial-tangential model are left out;
    they bend the curve by a hair and move no turning point by more.
    """
    dist = np.asarray(intrinsics.dist, dtype=np.float64)
    # Coefficients that are not numbers describe no lens, and nothing is within its reach.
    if not np.all(np.isfinite(dist)):
        return 0.0
    if intrinsics.model == FISHEYE:
        # The picture radius is theta (1 + k1 theta^2 + ...); its slope, in powers of theta squared.
        slope = np.array([1.0, 3.0 * dist[0], 5.0 * dist[1], 7.0 * dist[2], 9.0 * dist[3]])
        return math.degrees(min(math.sqrt(_smallest_positive_root(slope)), math.pi / 2.0))
    # The picture radius is r N(r^2) / D(r^2) with r the tangent of the angle. OpenCV takes this model's
    # vector at several lengths, and the terms a shorter one leaves out are zero.
    k1, k2, _, _, k3, k4, k5, k6 = np.concatenate([dist, np.zeros(8)])[:8]
    numerator = np.polynomial.Polynomial([1.0, k1, k2, k3])
    denominator = np.polynomial.Polynomial([1.0, k4, k5, k6])
    square = np.polynomial.Polynomial([0.0, 2.0])
    # The slope's sign is that of (N + 2 s N') D - 2 s N D', in s = r^2; the curve also ends where D is zero.
    slope = (numerator + square * numerator.deriv()) * denominator - square * numerator * denominator.deriv()
    turn = min(_smallest_positive_root(slope.coef), _smallest_positive_root(denominator.coef))
    return math.degrees(math.atan(math.sqrt(turn)))


def project(points_camera: Any, intrinsics: Intrinsics) -> np.ndarray:
    """Pixels (N, 2) of points in the camera's frame; NaN for a point the model cannot place.

    That is a point at or behind the camera plane, which both of OpenCV's projections mirror through the
    principal point as though it were in front, and one further off the axis than ``field_limit_deg``.
    """
    points = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    pixels = np.full((len(points), 2), np.nan)
    limit = field_limit_deg(intrinsics)
    reach = math.tan(math.radians(limit)) if limit < 90.0 else math.inf
    depth = points[:, 2]
    with np.errstate(invalid="ignore"):
        # A NaN point compares false and stays NaN, as a joint the glove left out must.
        placed = (depth > _MIN_DEPTH_M) & (np.hypot(points[:, 0], points[:, 1]) < reach * depth)
    if placed.any():
        still = np.zeros(3)
        if intrinsics.model == FISHEYE:
            projected, _ = cv2.fisheye.projectPoints(
                points[placed].reshape(1, -1, 3), still, still, intrinsics.K, intrinsics.dist
            )
        else:
            projected, _ = cv2.projectPoints(points[placed], still, still, intrinsics.K, intrinsics.dist)
        pixels[placed] = projected.reshape(-1, 2)
    return pixels


def project_world(points_world: Any, T_camera_world: np.ndarray, intrinsics: Intrinsics) -> np.ndarray:
    """Pixels (N, 2) of world points seen by a camera at a pose; NaN as for ``project``."""
    points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    return project(points @ T_camera_world[:3, :3].T + T_camera_world[:3, 3], intrinsics)


def posed_projection(
    object_points: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, intrinsics: Intrinsics
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixels (N, 2) of an object's points at a pose, and how they move with the pose and with the camera.

    The pose is a rotation vector and a translation. The two Jacobians have a row per pixel coordinate (u
    then v of each point): six columns for the pose, and for the camera its focal lengths, its principal
    point and its distortion coefficients, in that order. No point is left out: this is for a solver walking
    towards a pose, which needs a number everywhere.
    """
    points = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    rvec, tvec = np.asarray(rvec, dtype=np.float64).reshape(3), np.asarray(tvec, dtype=np.float64).reshape(3)
    unknowns = 4 + len(intrinsics.dist)
    if intrinsics.model == FISHEYE:
        projected, jacobian = cv2.fisheye.projectPoints(
            points.reshape(1, -1, 3), rvec, tvec, intrinsics.K, intrinsics.dist
        )
        pose, camera = jacobian[:, _FISHEYE_POSE_COLUMNS], jacobian[:, _FISHEYE_CAMERA_COLUMNS]
    else:
        projected, jacobian = cv2.projectPoints(points, rvec, tvec, intrinsics.K, intrinsics.dist)
        pose, camera = jacobian[:, _PINHOLE_POSE_COLUMNS], jacobian[:, 6 : 6 + unknowns]
    return projected.reshape(-1, 2), pose, camera


def _fisheye_radius(angle: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """The fisheye model's radial curve: how far from the principal point, in focal lengths, a ray at an
    angle from the axis (radians) lands."""
    square = angle * angle
    return angle * (1.0 + square * (dist[0] + square * (dist[1] + square * (dist[2] + square * dist[3]))))


def _fisheye_rays(points: np.ndarray, intrinsics: Intrinsics) -> np.ndarray:
    """The directions of pixels (N, 2) under the fisheye model; NaN past where its radial curve stops rising.

    Do not use ``cv2.fisheye.undistortPoints`` for this. It clamps the curve's value at 90 degrees, which a
    lens that spreads its rim reaches well inside its field, and from there on returns a finite direction
    that is wrong: on 3 of 40 synthetic lenses sound to 90 degrees it was off from 76 to 79 degrees outward
    (OpenCV 4.12). The curve rises up to ``field_limit_deg``, so halving that interval cannot go astray.
    """
    K, dist = intrinsics.K, np.asarray(intrinsics.dist, dtype=np.float64)
    # Skew is left out, as OpenCV's fisheye projection leaves it out.
    plane = (points - [K[0, 2], K[1, 2]]) / [K[0, 0], K[1, 1]]
    radius = np.hypot(plane[:, 0], plane[:, 1])
    low, high = np.zeros(len(radius)), np.full(len(radius), math.radians(field_limit_deg(intrinsics)))
    reached = radius < _fisheye_radius(high, dist)
    for _ in range(_BISECTIONS):
        middle = 0.5 * (low + high)
        beyond = _fisheye_radius(middle, dist) > radius
        low, high = np.where(beyond, low, middle), np.where(beyond, middle, high)
    angle = 0.5 * (low + high)
    # At the principal point the direction is the axis itself, whatever zero over zero would say.
    scale = np.divide(np.tan(angle), radius, out=np.ones(len(radius)), where=radius > 0.0)
    rays = np.full(plane.shape, np.nan)
    rays[reached] = plane[reached] * scale[reached, None]
    return rays


def _pinhole_radius(tangent: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """The radial-tangential model's radial curve: how far from the principal point, in focal lengths, a ray
    lands whose angle from the axis has this tangent. The tangential and thin-prism terms are left out."""
    # OpenCV takes this model's vector at several lengths, and the terms a shorter one leaves out are zero.
    k1, k2, _, _, k3, k4, k5, k6 = np.concatenate([dist, np.zeros(8)])[:8]
    square = tangent * tangent
    numerator = 1.0 + square * (k1 + square * (k2 + square * k3))
    return tangent * numerator / (1.0 + square * (k4 + square * (k5 + square * k6)))


def _pinhole_rays(points: np.ndarray, intrinsics: Intrinsics) -> np.ndarray:
    """The directions of pixels (N, 2) under the radial-tangential model; NaN past where its radial curve
    stops rising.

    Do not use ``cv2.undistortPoints`` for this. It iterates a fixed point, which does not settle where the
    curve rises more than twice as steeply as its chord, however many rounds it is given: under a lens whose
    curve turns upward (radial coefficients of -0.3 and 0.1 at 120 degrees across) it left 40% of a 640x480
    picture's pixels without a direction that projects back onto them (OpenCV 4.12). The radial curve is
    therefore inverted by halving, as the fisheye one is, and the terms it leaves out by Newton's method
    from there, on the projection itself.
    """
    K, dist = intrinsics.K, np.asarray(intrinsics.dist, dtype=np.float64)
    # Skew is left out, as OpenCV's projection leaves it out.
    plane = (points - [K[0, 2], K[1, 2]]) / [K[0, 0], K[1, 1]]
    radius = np.hypot(plane[:, 0], plane[:, 1])
    low, high = np.zeros(len(radius)), np.full(len(radius), math.radians(field_limit_deg(intrinsics)))
    for _ in range(_BISECTIONS):
        middle = 0.5 * (low + high)
        beyond = _pinhole_radius(np.tan(middle), dist) > radius
        low, high = np.where(beyond, low, middle), np.where(beyond, middle, high)
    tangent = np.tan(0.5 * (low + high))
    # A pixel further out than the curve ever rises to is left at the curve's end, short of its radius; one
    # that is no number, or infinitely far, is on no curve.
    short = np.abs(_pinhole_radius(tangent, dist) - radius)
    reached = np.isfinite(radius) & (short <= _ON_CURVE * np.maximum(radius, 1.0))
    rays = np.full(plane.shape, np.nan)
    # OpenCV refuses an empty list.
    if not reached.any():
        return rays
    # At the principal point the direction is the axis itself, whatever zero over zero would say.
    scale = np.divide(tangent, radius, out=np.ones(len(radius)), where=radius > 0.0)
    still, wanted, found = np.zeros(3), points[reached], plane[reached] * scale[reached, None]
    for _ in range(_NEWTON_STEPS):
        projected, jacobian = cv2.projectPoints(
            np.column_stack([found, np.ones(len(found))]), still, still, K, dist
        )
        error = wanted - projected.reshape(-1, 2)
        slope = jacobian[:, _PINHOLE_ACROSS_COLUMNS].reshape(-1, 2, 2)
        # Where the curve is level the slope cannot be inverted, and a ray thrown anywhere from there is
        # caught by the caller: it does not project back onto its pixel.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            determinant = slope[:, 0, 0] * slope[:, 1, 1] - slope[:, 0, 1] * slope[:, 1, 0]
            step = np.column_stack(
                [
                    slope[:, 1, 1] * error[:, 0] - slope[:, 0, 1] * error[:, 1],
                    slope[:, 0, 0] * error[:, 1] - slope[:, 1, 0] * error[:, 0],
                ]
            )
            found = found + step / determinant[:, None]
    rays[reached] = found
    return rays


def normalised_rays(pixels: Any, intrinsics: Intrinsics) -> np.ndarray:
    """The direction each pixel looks along, as (x / z, y / z) in the camera's frame, shape (N, 2); NaN for a
    pixel the model has no sound direction for.

    That is a pixel past the model's reach: at or beyond 90 degrees, or further out than its radial curve
    rises (``field_limit_deg``). Each model's curve is inverted on its rising part, and a direction is kept
    only when projecting it again lands within ``_ROUND_TRIP_PX`` of the pixel it came from.
    """
    points = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    # Nothing to invert, and OpenCV refuses an empty list.
    if not len(points):
        return np.zeros((0, 2))
    # A lens that reaches nowhere, as one whose coefficients are not numbers does, looks nowhere either.
    if field_limit_deg(intrinsics) <= 0.0:
        return np.full((len(points), 2), np.nan)
    rays = _fisheye_rays(points, intrinsics) if intrinsics.model == FISHEYE else _pinhole_rays(points, intrinsics)
    back = project(np.column_stack([rays, np.ones(len(rays))]), intrinsics)
    # Written so that a NaN, from the inversion or from a ray the projection would not place, is lost too.
    rays[~(np.linalg.norm(back - points, axis=1) <= _ROUND_TRIP_PX)] = np.nan
    return rays


def field_angle_deg(pixels: Any, intrinsics: Intrinsics) -> np.ndarray:
    """The angle from the optical axis each pixel looks along, in degrees, shape (N,); NaN where
    ``normalised_rays`` has no direction."""
    rays = normalised_rays(pixels, intrinsics)
    return np.degrees(np.arctan(np.hypot(rays[:, 0], rays[:, 1])))


def picture_corner_angle_deg(intrinsics: Intrinsics) -> float | None:
    """How far off the optical axis the picture's furthest corner looks under the model, in degrees; None
    when the model does not reach every corner of its own picture."""
    width, height = intrinsics.image_size_wh
    corners = [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]]
    angles = field_angle_deg(corners, intrinsics)
    return float(angles.max()) if np.all(np.isfinite(angles)) else None


def reprojection_rms(view: BoardView, T_camera_board: np.ndarray, intrinsics: Intrinsics) -> float:
    """Root-mean-square distance in pixels between a view's corners and the board projected at a pose; NaN
    when the model cannot place one of them there."""
    board = view.object_points.astype(np.float64)
    projected = project(board @ T_camera_board[:3, :3].T + T_camera_board[:3, 3], intrinsics)
    residual = view.image_points.astype(np.float64) - projected
    return float(np.linalg.norm(residual) / np.sqrt(len(residual)))


def _refined_pose(
    object_points: np.ndarray, image_points: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, intrinsics: Intrinsics
) -> tuple[np.ndarray, np.ndarray]:
    """A pose moved to where the corners fit best in pixels, from a pose that is near it.

    A pose found from directions weighs a corner by how far off the axis it is: at 75 degrees a pixel of
    error counts 15 times what it does at the centre. Measured on synthetic fisheye views with 0.3 px of
    corner noise, for views reaching 70 to 80 degrees: the pose's turn error at the 90th percentile fell
    from 0.13 to 0.16 degrees to 0.09.
    """

    def residuals(pose: np.ndarray) -> np.ndarray:
        """Each corner's pixel error at a pose, u then v."""
        return (posed_projection(object_points, pose[:3], pose[3:], intrinsics)[0] - image_points).ravel()

    def jacobian(pose: np.ndarray) -> np.ndarray:
        """How those errors move with the pose."""
        return posed_projection(object_points, pose[:3], pose[3:], intrinsics)[1]

    start = np.concatenate([np.asarray(rvec).reshape(3), np.asarray(tvec).reshape(3)])
    # Levenberg-Marquardt only ever takes a step that lowers the error, so the start is the worst it returns.
    solution = least_squares(residuals, start, jac=jacobian, method="lm")
    return solution.x[:3], solution.x[3:]


def board_pose(view: BoardView, intrinsics: Intrinsics) -> tuple[np.ndarray, float] | None:
    """The board's pose in the camera from one view (``T_camera_board``) and its reprojection RMS in pixels;
    None when the view gives no pose.

    Under the fisheye model the pose is found from the corners' directions, since OpenCV poses a board
    through the radial-tangential model only, and then refined in pixels. A corner without a sound direction
    (``normalised_rays``) is left out, of the pose and of the RMS.
    """
    # Corners along one line fit the board at any tilt about that line.
    if not view.spans_plane:
        return None
    board = view.object_points.astype(np.float64)
    corners = view.image_points.astype(np.float64)
    if intrinsics.model == FISHEYE:
        rays = normalised_rays(corners, intrinsics)
        sound = np.all(np.isfinite(rays), axis=1)
        view = BoardView(view.frame, view.ids[sound], view.image_points[sound], view.object_points[sound])
        # What is left once the rim's corners are gone has to fix a pose too.
        if not view.spans_plane:
            return None
        board, corners = board[sound], corners[sound]
        solved, rvec, tvec = cv2.solvePnP(
            board.reshape(-1, 1, 3), rays[sound].reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE
        )
    else:
        solved, rvec, tvec = cv2.solvePnP(
            board.reshape(-1, 1, 3),
            corners.reshape(-1, 1, 2),
            intrinsics.K,
            intrinsics.dist,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    # OpenCV reports a pose it could not find by its return value, not by raising.
    if not solved:
        return None
    if intrinsics.model == FISHEYE:
        rvec, tvec = _refined_pose(board, corners, rvec, tvec, intrinsics)
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    pose = homogeneous(rotation, np.asarray(tvec, dtype=np.float64).reshape(3))
    rms = reprojection_rms(view, pose, intrinsics)
    # A pose under which the model cannot place the view's own corners was fitted to something else.
    return (pose, rms) if math.isfinite(rms) else None
