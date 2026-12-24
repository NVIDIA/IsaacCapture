# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate ordered tactile bindings in the frame of a posed mesh, in meters."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from isaaccapture.schema import MeshTactileLayout


class BindingArrays(NamedTuple):
    rows: NDArray[np.uint32]
    uv: NDArray[np.float32]
    tangents: NDArray[np.float32]
    sizes_m: NDArray[np.float32]


class TaxelFrames(NamedTuple):
    """Basis columns are local X, Y and outward Z. Invalid rows contain NaNs."""

    centers_m: NDArray[np.floating]
    basis: NDArray[np.floating]
    valid: NDArray[np.bool_]


def prepare_bindings(layout: MeshTactileLayout) -> BindingArrays:
    """Copy one verified layout for reuse across poses, preserving force order."""
    taxels = layout.taxels
    n = len(taxels)
    arrays = BindingArrays(
        np.empty(n, np.uint32), *(np.empty((n, 2), np.float32) for _ in range(3))
    )
    for i, taxel in enumerate(taxels):
        binding, rectangle = taxel.binding, taxel.footprint
        arrays.rows[i] = binding.triangle_index
        arrays.uv[i] = binding.barycentric_uv
        arrays.tangents[i] = binding.tangent_coefficients
        arrays.sizes_m[i] = rectangle.width_m, rectangle.height_m
    for array in arrays:
        array.setflags(write=False)
    return arrays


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


def encode_tangent(tri: NDArray, axis: NDArray) -> tuple[float, float]:
    """Project a width direction into an ordered face's nonorthogonal edge basis."""
    tri = _array(tri, (3, 3), "tri")
    axis = _array(axis, (3,), "axis")
    if not valid_triangles(tri[None])[0]:
        raise ValueError("degenerate triangle")
    edges = (tri[1:] - tri[0]).T
    ab = np.linalg.lstsq(edges, axis, rcond=None)[0]
    if np.linalg.norm(edges @ ab) <= 1e-8 * np.linalg.norm(axis):
        raise ValueError("width axis has no in-plane projection")
    a, b = ab / np.linalg.norm(ab)
    return float(a), float(b)


def reconstruct(
    V: NDArray, F: NDArray, rows: NDArray, uv: NDArray, tangents: NDArray
) -> TaxelFrames:
    """Evaluate taxels on V (vertices,3) and F (faces,3) without changing row order."""
    vertices = _array(V, (None, 3), "V", finite=False)
    faces = _array(F, (None, 3), "F", indices=True)
    rows = _array(rows, (None,), "rows", indices=True)
    if (rows < 0).any() or (rows >= len(faces)).any():
        raise ValueError("triangle index out of bounds")
    if (faces < 0).any() or (faces >= len(vertices)).any():
        raise ValueError("vertex index out of bounds")
    n = len(rows)
    uv = _array(uv, (n, 2), "uv")
    tangents = _array(tangents, (n, 2), "tangents")
    if (uv < 0).any() or (uv.sum(axis=1) > 1 + 1e-6).any():
        raise ValueError("invalid barycentric weights")
    if (np.abs((tangents**2).sum(axis=1) - 1) > 1e-4).any():
        raise ValueError("expected unit tangent coefficients")

    triangles = vertices[faces[rows]]
    edges, normals, valid = _triangle_geometry(triangles)
    centers = np.full((n, 3), np.nan)
    basis = np.full((n, 3, 3), np.nan)
    edges = edges[valid]
    centers[valid] = triangles[valid, 0] + np.einsum("ni,nij->nj", uv[valid], edges)
    x = np.einsum("ni,nij->nj", tangents[valid], edges)
    z = normals[valid]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    basis[valid] = np.stack((x, np.cross(z, x), z), axis=2)
    return TaxelFrames(centers, basis, valid)


def rotate_forces(frames: TaxelFrames, forces_n: NDArray) -> NDArray:
    """Map (N,3) local forces in newtons into the vertex frame."""
    forces = _array(forces_n, (len(frames.valid), 3), "forces_n")
    return np.einsum("nij,nj->ni", frames.basis, forces)


def place_footprints(frames: TaxelFrames, sizes_m: NDArray) -> NDArray:
    """Return (N,4,3) rectangle corners, starting at (-X,-Y) and winding around +Z."""
    sizes = _array(sizes_m, (len(frames.valid), 2), "sizes_m")
    if (sizes <= 0).any():
        raise ValueError("width and height must be positive")
    xy = sizes[:, None, :] * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2
    return frames.centers_m[:, None] + xy @ frames.basis[:, :, :2].transpose(0, 2, 1)
