# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the geometry of ordered tactile triangles in meters."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _array(value, shape, name, *, indices=False, finite=True):
    array = np.asarray(value)
    if array.ndim != len(shape) or any(
        size is not None and size != actual for size, actual in zip(shape, array.shape)
    ):
        raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")
    if indices:
        if array.dtype.kind not in "iu":
            raise ValueError(f"{name}: expected integer indices")
        return array
    if array.dtype.kind not in "iuf" or (finite and not np.isfinite(array).all()):
        raise ValueError(f"{name}: expected real numeric values")
    return array.astype(np.float64, copy=False)


def _triangle_geometry(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    with np.errstate(invalid="ignore", over="ignore"):
        x, y = b - a, c - a
        normal = np.cross(x, y)
        lengths = np.linalg.norm([x, y, c - b], axis=2)
        area2 = np.linalg.norm(normal, axis=1)
        limit = np.maximum(1e-16, 1e-6 * lengths[0] * lengths[1])
    valid = np.isfinite(area2) & (lengths.min(axis=0) > 1e-8) & (area2 > limit)
    return np.stack((x, y), axis=1), normal, valid


def valid_triangles(triangles_m: NDArray) -> NDArray[np.bool_]:
    """Return one validity flag per ordered (A,B,C) triangle."""
    triangles = _array(triangles_m, (None, 3, 3), "triangles_m", finite=False)
    return _triangle_geometry(triangles)[2]
