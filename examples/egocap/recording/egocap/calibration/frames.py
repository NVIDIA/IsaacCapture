# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Coordinate frames the calibrations share, and the small rigid-transform helpers they are written with.

Tracking is recorded in OpenXR axes (X right, Y up, -Z forward). The calibration files describe the headset
and the world in forward-left-up axes (X forward, Y left, Z up), the convention their readers expect. Poses
are 4x4 homogeneous matrices in meters, and ``T_a_b`` maps a point in frame ``b`` to frame ``a``.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

#: Rotates forward-left-up coordinates into OpenXR coordinates of the same body.
R_OPENXR_FROM_FLU = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
#: Rotates OpenXR coordinates into forward-left-up coordinates of the same body.
R_FLU_FROM_OPENXR = R_OPENXR_FROM_FLU.T


def homogeneous(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """The 4x4 pose with the given rotation matrix and translation."""
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def invert_pose(pose: np.ndarray) -> np.ndarray:
    """The inverse of a rigid pose, from its transpose: exact for a rotation, unlike a general inverse."""
    rotation = pose[:3, :3].T
    return homogeneous(rotation, -rotation @ pose[:3, 3])


def euler_pose(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """A pure rotation pose from angles about the fixed X, then Y, then Z axes, in degrees."""
    return homogeneous(Rotation.from_euler("xyz", [rx_deg, ry_deg, rz_deg], degrees=True).as_matrix(), np.zeros(3))


def openxr_poses_to_flu(poses: np.ndarray) -> np.ndarray:
    """Re-express poses given in OpenXR world axes in forward-left-up world axes.

    Both the world and the body change axes, so the rotation is conjugated, not just premultiplied: a body
    at rest along the OpenXR axes is at rest along the forward-left-up ones. Accepts any leading shape.
    """
    poses = np.asarray(poses, dtype=np.float64)
    out = np.array(poses, dtype=np.float64, copy=True)
    out[..., :3, 3] = poses[..., :3, 3] @ R_FLU_FROM_OPENXR.T
    out[..., :3, :3] = R_FLU_FROM_OPENXR @ poses[..., :3, :3] @ R_FLU_FROM_OPENXR.T
    return out
