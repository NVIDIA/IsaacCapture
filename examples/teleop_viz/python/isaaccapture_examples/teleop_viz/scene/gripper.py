# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A parallel gripper and a box, as line segments."""

import numpy as np
from scipy.spatial.transform import Rotation

from .model import Color, SegmentSet

# The gripper in its own frame: a palm bar along X through the origin, and two
# fingers pointing along -Z, the way a held controller points. It marks a
# target pose, so it is sized to read inside the workspace box, not to match
# any robot's gripper.
OPEN_WIDTH = 0.14  # metres between the fingers when fully open
FINGER_LENGTH = 0.14  # metres

# Corner i of a box takes low or high on each axis from the bits of i; an edge
# joins two corners that differ in one bit.
_BOX_EDGES = [(a, a | bit) for a in range(8) for bit in (1, 2, 4) if not a & bit]


def gripper_wireframe(
    name: str,
    position: np.ndarray,
    orientation_xyzw: np.ndarray,
    opening: float,
    *,
    color: Color,
    width: float,
) -> SegmentSet:
    """The palm bar, then the -X and +X fingers, ``opening`` (0..1) apart."""
    half = OPEN_WIDTH / 2
    finger = opening * half
    local = np.array(
        [
            [[-half, 0.0, 0.0], [half, 0.0, 0.0]],
            [[-finger, 0.0, 0.0], [-finger, 0.0, -FINGER_LENGTH]],
            [[finger, 0.0, 0.0], [finger, 0.0, -FINGER_LENGTH]],
        ]
    )
    rotation = Rotation.from_quat(np.asarray(orientation_xyzw, dtype=np.float64))
    world = rotation.apply(local.reshape(-1, 3)) + np.asarray(position, np.float64)
    return SegmentSet(name, world.reshape(3, 2, 3).astype(np.float32), color, width)


def box_wireframe(
    name: str, low: np.ndarray, high: np.ndarray, *, color: Color, width: float
) -> SegmentSet:
    """The edges of the axis-aligned box from ``low`` to ``high``."""
    bounds = np.stack((np.asarray(low), np.asarray(high)))
    corners = np.array(
        [[bounds[(i >> axis) & 1, axis] for axis in range(3)] for i in range(8)]
    )
    return SegmentSet(name, corners[_BOX_EDGES].astype(np.float32), color, width)
