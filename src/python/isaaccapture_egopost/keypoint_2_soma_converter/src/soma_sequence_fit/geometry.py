# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Camera geometry, robust rigid initialization, and rotation utilities."""

import numpy as np
from soma_hand_fitting import landmarks as _landmarks

# Preserve the converter's public imports for existing offline callers.
DEFAULT_JOINT_MAP = _landmarks.DEFAULT_JOINT_MAP
align_points = _landmarks.align_points
matrix_rotvec = _landmarks.matrix_rotvec
rotvec_matrix = _landmarks.rotvec_matrix

FINGERS = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
]


def project_np(points, K):
    """Project OpenCV camera-space points; invalid/behind-camera points become NaN."""
    p = np.asarray(points)
    h = p @ np.asarray(K).T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = h[..., :2] / h[..., 2:3]
    return np.where(
        (np.isfinite(p).all(-1) & (p[..., 2] > 1e-5))[..., None], uv, np.nan
    )


def project(points, K):
    h = points @ K.transpose(-1, -2)
    return h[..., :2] / h[..., 2:3].clamp_min(1e-5)


def crop_camera(K, box, size):
    x0, y0, x1, y1 = box
    sx, sy = size / (x1 - x0), size / (y1 - y0)
    # Pixel-center convention matches OpenCV resize/warp sampling.
    A = np.array(
        [[sx, 0, sx * (0.5 - x0) - 0.5], [0, sy, sy * (0.5 - y0) - 0.5], [0, 0, 1]],
        np.float32,
    )
    return A @ K, A
