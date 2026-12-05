# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Heading: which way a pose faces about the vertical axis.

One definition for XR heads and cameras: the direction of the pose's
right axis, projected onto the horizontal plane. XR head poses (x-right,
y-up, z-back) and optical camera poses (x-right, y-down, z-forward) share
that axis, so one function serves both.

The right axis and not the forward axis, because looking up or down turns
the pose about its right axis and leaves it where it was. A heading taken
from the forward axis shrinks to noise as the gaze nears straight down,
where a camera on a robot's head spends much of its time. The right axis
fails only when the pose is rolled onto its side.

Two limits. The pose is taken to be upright within a quarter turn of roll;
rolled further, the heading comes out half a turn away. And near the
cut-off below the heading is ill-conditioned.
"""

from __future__ import annotations

import math

import numpy as np

#: Below this horizontal length the right axis is too close to vertical
#: (rolled within about 6 degrees of lying on its side) to give a heading.
_MIN_HORIZONTAL = 0.1


def heading_rad(T: np.ndarray) -> float:
    """Heading of pose ``T`` (4x4 or 3x3) about +Y, in radians: the angle
    ``a`` for which ``rot_y(a)`` has the same horizontal right axis.

    NaN when the right axis is nearly vertical or not finite. Callers put
    off what they were about to do (a recenter, a first anchor) instead of
    inventing a turn.
    """
    r = np.asarray(T, dtype=np.float64)[:3, 0]
    if not np.isfinite(r).all() or math.hypot(r[0], r[2]) < _MIN_HORIZONTAL:
        return math.nan
    return math.atan2(-r[2], r[0])


def rot_y(angle: float) -> np.ndarray:
    """3x3 rotation by ``angle`` radians about +Y."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
