# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic lenses, their calibration records and pictures of known scenes, shared by the rectify tests.

The two lens models are written out here from their definitions, without OpenCV, so that a test can hold a
plan to the truth and not to the functions the plan was made with. Nothing here is a test.
"""

from __future__ import annotations

import numpy as np

from egocap.calibration.files import FISHEYE, intrinsics_from_record

SIZE = (640, 480)
#: Barrel distortion of a wide lens whose polynomial stays monotonic past the frame corner.
DIST = [-0.3, 0.1, 0.0, 0.0, -0.02]

#: A fisheye covering about 130 by 100 degrees, with its axis off the picture's centre.
FISHEYE_SIZE = (640, 496)
FISHEYE_DIST = [0.02, -0.005, 0.001, 0.0002]


def camera_matrix(focal=500.0, cx=320.0, cy=240.0):
    return np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]])


K = camera_matrix()
FISHEYE_K = camera_matrix(320.0 / np.radians(65.0), 328.5, 241.5)


def good_record(**changes):
    """An intrinsics file's content that every gate accepts; a change of None removes that key."""
    record = {
        "model": "pinhole",
        "distortion_model": "k1_k2_p1_p2_k3",
        "K": K.tolist(),
        "dist_coeffs": list(DIST),
        "image_size_wh": list(SIZE),
        "rms_calibrate_camera": 0.21,
        "charuco_squares": [9, 6],
        "square_length_m": 0.03,
        "marker_length_m": 0.022,
        "aruco_dict": "DICT_5X5_100",
        "calibrated_at": "2026-03-04T10:20:30+00:00",
    }
    record.update(changes)
    return {key: value for key, value in record.items() if value is not None}


def good_intrinsics(**changes):
    return intrinsics_from_record(good_record(**changes), "head_camera_intrinsics.json")


def fisheye_record(**changes):
    """A fisheye intrinsics file's content that every gate accepts; a change of None removes that key."""
    fisheye = {
        "model": "fisheye",
        "distortion_model": "k1_k2_k3_k4",
        "K": FISHEYE_K.tolist(),
        "dist_coeffs": list(FISHEYE_DIST),
        "image_size_wh": list(FISHEYE_SIZE),
    }
    return good_record(**{**fisheye, **changes})


def fisheye_intrinsics(**changes):
    return intrinsics_from_record(fisheye_record(**changes), "head_camera_intrinsics.json")


def smooth_image(size_wh=SIZE, shift=0.0):
    """A BGR image with no sharp edge anywhere, so sub-pixel resampling differences stay small."""
    width, height = size_wh
    x, y = np.meshgrid(np.arange(width, dtype=np.float64) + shift, np.arange(height, dtype=np.float64))
    blue = 127 + 100 * np.cos((x - 2 * y) / 37.0)
    green = 127 + 100 * np.sin((x + y) / 41.0)
    red = 127 + 100 * np.sin(x / 23.0) * np.cos(y / 31.0)
    return np.stack([blue, green, red], axis=-1).astype(np.uint8)


# --- the lens models, from their definitions -------------------------------------------------------------------


def _fisheye_bend(theta, dist):
    """The angle a fisheye images a ray at, and its slope, for a ray ``theta`` from the axis."""
    k1, k2, k3, k4 = dist
    t2 = theta * theta
    bent = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    slope = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
    return bent, slope


def _radial_tangential(x, y, dist):
    """Where the radial-tangential model puts the normalised point ``(x, y)``."""
    k1, k2, p1, p2, k3 = dist[:5]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (
        x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
        y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
    )


def project(points_camera, intrinsics):
    """The pixel each camera-frame point is imaged at, as ``(N, 2)``."""
    X, Y, Z = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3).T
    if intrinsics.model == FISHEYE:
        across = np.hypot(X, Y)
        bent, _slope = _fisheye_bend(np.arctan2(across, Z), intrinsics.dist)
        scale = np.divide(bent, across, out=np.zeros_like(across), where=across > 0)
        xd, yd = X * scale, Y * scale
    else:
        xd, yd = _radial_tangential(X / Z, Y / Z, intrinsics.dist)
    matrix = intrinsics.K
    return np.stack([matrix[0, 0] * xd + matrix[0, 2], matrix[1, 1] * yd + matrix[1, 2]], axis=1)


def rays(pixels, intrinsics):
    """The unit vector each pixel looks along, as ``(N, 3)``: the lens model inverted by iteration."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    matrix = intrinsics.K
    xd = (pixels[:, 0] - matrix[0, 2]) / matrix[0, 0]
    yd = (pixels[:, 1] - matrix[1, 2]) / matrix[1, 1]
    if intrinsics.model == FISHEYE:
        bent = np.hypot(xd, yd)
        theta = bent.copy()
        for _ in range(40):
            value, slope = _fisheye_bend(theta, intrinsics.dist)
            theta -= (value - bent) / slope
        across = np.divide(np.sin(theta), bent, out=np.zeros_like(bent), where=bent > 0)
        return np.stack([xd * across, yd * across, np.cos(theta)], axis=1)
    x, y = xd.copy(), yd.copy()
    for _ in range(200):
        moved_x, moved_y = _radial_tangential(x, y, intrinsics.dist)
        x, y = x + (xd - moved_x), y + (yd - moved_y)
    direction = np.stack([x, y, np.ones_like(x)], axis=1)
    return direction / np.linalg.norm(direction, axis=1, keepdims=True)


def pixel_centres(size_wh):
    """Every pixel centre of a picture, row by row, as ``(N, 2)``."""
    columns, rows = np.meshgrid(np.arange(size_wh[0], dtype=np.float64), np.arange(size_wh[1], dtype=np.float64))
    return np.stack([columns.ravel(), rows.ravel()], axis=1)


def border_centres(size_wh):
    """The centre of every pixel on a picture's border, as ``(N, 2)``."""
    centres = pixel_centres(size_wh)
    edge = (
        (centres[:, 0] == 0)
        | (centres[:, 0] == size_wh[0] - 1)
        | (centres[:, 1] == 0)
        | (centres[:, 1] == size_wh[1] - 1)
    )
    return centres[edge]


# --- pictures of known scenes ----------------------------------------------------------------------------------


def blob_picture(intrinsics, points_camera, sigma=2.0, size_wh=None):
    """A float picture, as the camera would take it, of bright round blobs at known points in its frame."""
    width, height = size_wh or intrinsics.image_size_wh
    columns, rows = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    picture = np.zeros((height, width))
    for u, v in project(points_camera, intrinsics):
        picture += np.exp(-((columns - u) ** 2 + (rows - v) ** 2) / (2 * sigma**2))
    return (200.0 * picture).astype(np.float32)


def line_picture(intrinsics, normal, width_rad=0.006):
    """A float picture of one straight line of the world: the plane through the camera with this normal."""
    normal = np.asarray(normal, dtype=np.float64) / np.linalg.norm(normal)
    off_plane = rays(pixel_centres(intrinsics.image_size_wh), intrinsics) @ normal
    width, height = intrinsics.image_size_wh
    return (200.0 * np.exp(-(off_plane**2) / (2 * width_rad**2))).reshape(height, width).astype(np.float32)


def peak(picture, near, reach=4, half=2):
    """Where a float picture's blob near ``near`` is brightest, to a fraction of a pixel.

    The logarithm of a Gaussian blob is a quadratic, whatever a remap has sheared it into, so its top is found
    by fitting one to the pixels around the brightest.
    """
    u, v = (int(round(value)) for value in near)
    window = picture[v - reach : v + reach + 1, u - reach : u + reach + 1]
    row, column = np.unravel_index(np.argmax(window), window.shape)
    u, v = u - reach + column, v - reach + row
    rows, columns = np.mgrid[-half : half + 1, -half : half + 1]
    rows, columns = rows.ravel(), columns.ravel()
    logs = np.log(picture[v - half : v + half + 1, u - half : u + half + 1].astype(np.float64)).ravel()
    design = np.stack([np.ones(logs.size), columns, rows, columns**2, columns * rows, rows**2], axis=1)
    _level, b, c, d, e, f = np.linalg.lstsq(design, logs, rcond=None)[0]
    return np.array([u, v]) + np.linalg.solve([[2 * d, e], [e, 2 * f]], [-b, -c])


def ridge(picture, floor=20.0, half=3):
    """Where a float picture's bright line crosses each column that holds all of it: ``(columns, rows)``.

    The line is brightest where the world's line is, whatever a lens or a remap has done to its width on either
    side, so each column's top is found by fitting a quadratic to the logarithm of the pixels around it.
    """
    picture = picture.astype(np.float64)
    # A column the line leaves through the top or the bottom holds only part of it.
    edge = half + 3
    whole = (
        (picture.max(axis=0) > 150.0)
        & (picture[:edge].max(axis=0) < floor)
        & (picture[-edge:].max(axis=0) < floor)
    )
    columns = np.flatnonzero(whole)
    top = picture[:, columns].argmax(axis=0)
    steps = np.arange(-half, half + 1)
    logs = np.log(picture[top[None, :] + steps[:, None], columns[None, :]])
    _level, slope, curve = np.linalg.pinv(np.stack([np.ones(steps.size), steps, steps**2], axis=1)) @ logs
    return columns.astype(np.float64), top - slope / (2 * curve)
