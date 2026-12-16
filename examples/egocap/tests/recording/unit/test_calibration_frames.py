# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from egocap.calibration.frames import (
    R_FLU_FROM_OPENXR,
    R_OPENXR_FROM_FLU,
    euler_pose,
    homogeneous,
    invert_pose,
    openxr_poses_to_flu,
)


def test_forward_left_up_axes_map_to_the_openxr_axes_of_the_same_directions():
    # OpenXR looks down -Z, with X to the right and Y up.
    assert np.array_equal(R_OPENXR_FROM_FLU @ [1, 0, 0], [0, 0, -1])
    assert np.array_equal(R_OPENXR_FROM_FLU @ [0, 1, 0], [-1, 0, 0])
    assert np.array_equal(R_OPENXR_FROM_FLU @ [0, 0, 1], [0, 1, 0])
    assert np.allclose(R_FLU_FROM_OPENXR @ R_OPENXR_FROM_FLU, np.eye(3))


def test_a_rigid_pose_times_its_inverse_is_the_identity():
    pose = homogeneous(Rotation.from_euler("xyz", [20, -35, 110], degrees=True).as_matrix(), [0.3, -1.2, 0.8])
    assert np.allclose(pose @ invert_pose(pose), np.eye(4)) and np.allclose(invert_pose(pose) @ pose, np.eye(4))


def test_euler_angles_turn_about_the_fixed_axes_in_x_y_z_order():
    assert np.allclose(euler_pose(0, 0, 90)[:3, :3] @ [1, 0, 0], [0, 1, 0])
    # About fixed axes the X turn comes first: Z turned about X lies along -Y, which the Z turn takes to X.
    assert np.allclose(euler_pose(90, 0, 90)[:3, :3] @ [0, 0, 1], [1, 0, 0])
    assert np.array_equal(euler_pose(10, 20, 30)[:3, 3], np.zeros(3))


def test_openxr_poses_keep_their_meaning_in_forward_left_up_axes():
    # One meter ahead in OpenXR is one meter along X; an unrotated body stays unrotated.
    ahead = homogeneous(np.eye(3), [0.0, 0.0, -1.0])
    converted = openxr_poses_to_flu(ahead)
    assert np.allclose(converted[:3, 3], [1, 0, 0]) and np.allclose(converted[:3, :3], np.eye(3))
    # A yaw to the left is a turn about OpenXR +Y and about forward-left-up +Z.
    yaw = homogeneous(Rotation.from_euler("y", 30, degrees=True).as_matrix(), np.zeros(3))
    assert np.allclose(openxr_poses_to_flu(yaw)[:3, :3], Rotation.from_euler("z", 30, degrees=True).as_matrix())
    # Any leading shape is converted, and the input is left as it was.
    stack = np.stack([ahead, yaw])[None]
    assert openxr_poses_to_flu(stack).shape == (1, 2, 4, 4) and np.allclose(ahead[:3, 3], [0, 0, -1])
