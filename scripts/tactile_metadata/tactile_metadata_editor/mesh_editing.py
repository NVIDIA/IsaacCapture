# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Author ordered SDK bindings on the currently displayed skin."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from isaaccapture import schema as s
from isaaccapture.soma import SomaHandModel
from isaaccapture.tactile import mesh_binding as mb

from . import geometry as geo, sdk
from .document import MeshDocument

SKIN_OFFSET_M = 0.0001


def _dimensions_m(size_mm) -> np.ndarray:
    with np.errstate(over="ignore"):
        size = (np.asarray(size_mm, dtype=float) / 1000).astype(np.float32)
    if not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("Footprint dimensions must be finite and positive")
    return size


def rectangle(size_mm) -> s.RectangleFootprint:
    return s.RectangleFootprint(*_dimensions_m(size_mm))


@dataclass(frozen=True)
class Marker:
    pose: list[float]
    size_m: np.ndarray


class Layout:
    """Snapshot of the force order. Poses are derived, never written to metadata."""

    def __init__(self, surface: Surface, document: MeshDocument):
        self.rows = document.taxels.copy()
        self.key = None
        if self.rows:
            layout = s.MeshTactileLayout(document.asset, self.rows)
            self.key = sdk.layout_key(layout)
            self.arrays = mb.prepare_bindings(layout)
        self.set_surface(surface)

    def set_surface(self, surface: Surface):
        self.surface = surface
        if self.rows:
            self.reference = self.frames(surface.vertices)
            # Rendering and picking share the lifted plane. Bindings stay on the skin.
            self.marker_centers_m = (
                self.reference.centers_m + SKIN_OFFSET_M * self.reference.basis[:, :, 2]
            )
            self.__dict__.pop("markers", None)

    def frames(self, vertices: np.ndarray) -> mb.TaxelFrames:
        b = self.arrays
        return mb.reconstruct(
            vertices, self.surface.model.faces, b.rows, b.uv, b.tangents
        )

    @cached_property
    def markers(self) -> list[Marker | None]:
        """Keep force order. A triangle that collapses in this pose has no marker."""
        if not self.rows:
            return []
        frames = self.reference
        basis = np.where(frames.valid[:, None, None], frames.basis, np.eye(3))
        poses = np.column_stack(
            (self.marker_centers_m, Rotation.from_matrix(basis).as_quat())
        )
        return [
            Marker(pose, size) if valid else None
            for pose, size, valid in zip(
                poses.tolist(), self.arrays.sizes_m, frames.valid
            )
        ]

    def angle(self, row: int) -> float:
        x, y, _ = self.surface.bases[self.arrays.rows[row]].T
        axis = self.reference.basis[row, :, 0]
        return float(np.rad2deg(np.arctan2(axis @ y, axis @ x)))

    def resized(self, rows, size_mm) -> list[s.MeshTaxel]:
        # The vector input reports both dimensions, even when only one changed.
        size = _dimensions_m(size_mm)
        current = self.arrays.sizes_m[rows]
        sizes = np.where(size != current[0], size, current)
        return [
            s.MeshTaxel(self.rows[row].binding, s.RectangleFootprint(*dims))
            for row, dims in zip(rows, sizes)
        ]

    def rotated(self, rows, degrees, *, base=None) -> list[s.MeshTaxel]:
        if not np.isfinite(degrees):
            raise ValueError("Expected a finite tangent angle")
        # Recompute from the initial directions, retaining intervening size edits.
        base = base or self
        if degrees % 360 == 0:
            return [
                s.MeshTaxel(base.rows[row].binding, self.rows[row].footprint)
                for row in rows
            ]
        angle = np.deg2rad(degrees)
        result = []
        for row in rows:
            x, y, _ = base.reference.basis[row].T
            axis = np.cos(angle) * x + np.sin(angle) * y
            old = self.rows[row]
            hit = geo.MeshAnchor(old.binding.triangle_index, old.binding.barycentric_uv)
            result.append(self.surface.taxel(hit, axis, old.footprint))
        return result

    def moved(self, row, hit):
        # Rotate the width axis with the normal. Direct projection can erase
        # the axis entirely on a perpendicular face.
        axis, _, normal = self.reference.basis[row].T
        target = self.surface.normals[hit.triangle_index]
        if normal @ target > -1 + 1e-12:
            turn, _ = Rotation.align_vectors(target, normal)
            axis = turn.apply(axis)
        return self.surface.taxel(hit, axis, self.rows[row].footprint)

    def drag(self, rows, delta):
        """Slide one taxel, or stop a group at its first projection limit."""
        if len(rows) == 1:
            return self.transform(rows, translation=delta, slide=True)
        try:
            return self.transform(rows, translation=delta)
        except ValueError:
            pass

        # Only bisect blocked paths. Use the same travel fraction for every row
        # so a large pointer step cannot pile multiple centers onto an edge.
        length = np.linalg.norm(delta)
        if not np.isfinite(length):
            raise ValueError("Expected a finite position")
        limit = 1.0
        for row in rows:
            face = self.arrays.rows[row]
            start = self.reference.centers_m[row]
            lo, hi = 0.0, limit
            while True:
                try:
                    self.surface.project(face, start, start + limit * delta)
                    lo = limit
                except ValueError:
                    hi = limit
                if (hi - lo) * length <= 1e-6:
                    break
                limit = (lo + hi) / 2
            limit = lo
        return self.transform(rows, translation=limit * delta)

    def transform(
        self, rows, *, translation=None, rotation=None, scale=1.0, slide=False
    ):
        """Project every candidate before allowing the caller to commit any row."""
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Scale must be finite and positive")
        frames = self.reference
        positions = frames.centers_m[rows]
        center = positions.mean(0)
        rotation = np.eye(3) if rotation is None else rotation
        # A canceled drag must preserve even the original float32 encoding.
        if (
            scale == 1
            and np.array_equal(rotation, np.eye(3))
            and (translation is None or not np.any(translation))
        ):
            return [self.rows[row] for row in rows]
        targets = center + scale * (positions - center) @ rotation.T
        if translation is not None:
            targets += translation
        result = []
        for row, start, target in zip(rows, positions, targets):
            try:
                face = self.arrays.rows[row]
                axis = rotation @ frames.basis[row, :, 0]
                if slide:
                    hit, axis = self.surface.walk(face, start, target, axis)
                else:
                    hit = self.surface.project(face, start, target)
                result.append(self.surface.taxel(hit, axis, self.rows[row].footprint))
            except ValueError as exc:
                raise ValueError(f"Taxel {row}: {exc}") from exc
        return result


class Surface:
    # Constrain normal projection to a local patch, including near the wrist rim.
    MAX_DEPTH_M = 0.01

    def __init__(self, model: SomaHandModel, vertices, joints, *, landmarks=None):
        self.model = model
        self.vertices = vertices
        self.joints = joints
        # Refit from the original observations, never from held joint markers.
        self.landmarks = landmarks

    @cached_property
    def triangles(self):
        return self.vertices[self.model.faces]

    @cached_property
    def bases(self):
        # Use the same zero-angle frame as a taxel at vertex A pointing along AB.
        faces = self.model.faces
        rows = np.arange(len(faces))
        uv = np.zeros((len(faces), 2))
        return mb.reconstruct(
            self.vertices, faces, rows, uv, np.broadcast_to((1, 0), uv.shape)
        ).basis

    @property
    def normals(self):
        return self.bases[:, :, 2]

    @cached_property
    def neighbors(self):
        # Each column names the edge opposite that barycentric component.
        # Only pairs can be crossed. Boundary and non-manifold edges stay at -1.
        edges = self.model.faces[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2)
        pairs = trimesh.grouping.group_rows(np.sort(edges, axis=1), require_count=2)
        neighbors = np.full(len(edges), -1)
        neighbors[pairs] = pairs[:, ::-1] // 3
        return neighbors.reshape(-1, 3)

    def pick(self, origin, direction) -> geo.MeshAnchor | None:
        return geo.pick_mesh((origin, direction), self.triangles)

    def point(self, hit: geo.MeshAnchor) -> np.ndarray:
        tri = self.triangles[hit.triangle_index]
        return tri[0] + hit.barycentric_uv @ (tri[1:] - tri[0])

    def frame(self, hit: geo.MeshAnchor) -> np.ndarray:
        frame = np.eye(4)
        frame[:3, :3] = self.bases[hit.triangle_index]
        frame[:3, 3] = self.point(hit)
        return frame

    def taxel(self, hit: geo.MeshAnchor, axis, footprint) -> s.MeshTaxel:
        coeffs = mb.encode_tangent(self.triangles[hit.triangle_index], axis)
        return s.MeshTaxel(s.BarycentricBinding(*hit, coeffs), footprint)

    def project(self, face: int, start, target) -> geo.MeshAnchor:
        """Project a grid or group along the original face normal."""
        return self.walk(face, start, target)[0]

    def walk(
        self, face: int, start, target, tangent: np.ndarray | None = None
    ) -> tuple[geo.MeshAnchor, np.ndarray | None]:
        """With a tangent, carry the drag and taxel orientation across each edge."""
        if not np.isfinite(target).all():
            raise ValueError("Expected a finite position")
        normal = self.normals[face]
        if tangent is not None:
            target = target - normal * (normal @ (target - start))
        visited = set()
        while face >= 0 and face not in visited and self.normals[face] @ normal > 1e-6:
            visited.add(face)
            a, b, c = self.triangles[face]
            uvh = np.linalg.solve(
                np.column_stack((b - a, c - a, normal)),
                np.stack((start - a, target - a), axis=1),
            )
            bary = np.vstack((1 - uvh[:2].sum(0), uvh[:2]))
            outside = np.flatnonzero(bary[:, 1] < -1e-8)
            if not len(outside):
                if not np.isfinite(uvh).all() or abs(uvh[2, 1]) > self.MAX_DEPTH_M:
                    raise ValueError("Projection exceeds 10 mm from the surface")
                weights = bary[:, 1]
                break
            # Cross the first exit, not the face nearest the requested point.
            u, v = bary[outside].T
            exits = np.divide(u, u - v, out=np.full_like(u, np.inf), where=u > v)
            if not np.isfinite(exits).any():
                raise ValueError("Target leaves the connected surface patch")
            first = np.argmin(exits)
            neighbor = self.neighbors[face, outside[first]]
            if tangent is not None:
                # Rotate about the shared edge so distance and in-plane angle
                # survive a bend, even when the new face is edge-on to the old one.
                fraction = np.clip(exits[first], 0, 1)
                if (
                    neighbor < 0
                    or neighbor in visited
                    or not np.isfinite(self.normals[neighbor]).all()
                ):
                    weights = bary @ [1 - fraction, fraction]
                    break
                start = start + fraction * (target - start)
                turn, _ = Rotation.align_vectors(self.normals[neighbor], normal)
                target = start + turn.apply(target - start)
                tangent = turn.apply(tangent)
                normal = self.normals[neighbor]
            face = neighbor
        else:
            raise ValueError("Target leaves the connected surface patch")
        weights = np.maximum(weights, 0)
        return geo.MeshAnchor(int(face), tuple(weights[1:] / weights.sum())), tangent

    def grid(self, frame, poses, footprint) -> list[s.MeshTaxel]:
        normal = frame[:3, 2]
        center = frame[:3, 3]
        # Start at the nearest sheet to the center, even between adjacent fingers.
        # A small offset lets a ray hit a center already exactly on the surface.
        candidates = [
            self.pick(center - direction * 1e-7, direction)
            for direction in (normal, -normal)
        ]
        hit = min(
            (candidate for candidate in candidates if candidate is not None),
            key=lambda candidate: np.linalg.norm(self.point(candidate) - center),
            default=None,
        )
        if hit is None or self.normals[hit.triangle_index] @ normal <= 0:
            raise ValueError("Capture a front-facing SOMA surface pose first")
        start = self.point(hit)
        if np.linalg.norm(start - center) > self.MAX_DEPTH_M:
            raise ValueError("Grid center must be within 10 mm of the surface")
        result = []
        for i, pose in enumerate(poses):
            try:
                anchor = self.project(hit.triangle_index, start, np.asarray(pose[:3]))
                result.append(self.taxel(anchor, frame[:3, 0], footprint))
            except ValueError as exc:
                raise ValueError(f"Grid taxel {i}: {exc}") from exc
        return result


def _transfer_anchor(skin, tree, center, normal, influences):
    """Find the nearest compatible point, including candidates across a mesh seam."""
    radius = Surface.MAX_DEPTH_M
    rows = np.array(
        sorted(tree.intersection(np.r_[center - radius, center + radius])), dtype=int
    )
    rows = rows[skin.normals[rows] @ normal > 0]
    if not len(rows):
        return None

    triangles = skin.triangles[rows]
    points = trimesh.triangles.closest_point(
        triangles, np.broadcast_to(center, (len(rows), 3))
    )
    weights = trimesh.triangles.points_to_barycentric(triangles, points)
    weights = np.clip(weights, 0, 1)
    weights /= weights.sum(axis=1, keepdims=True)
    # Require at least a quarter of the skinning influence to be shared.
    # Coarse faces can span joints, but adjacent fingers move independently.
    joint_weights = skin.model.skinning_weights[skin.model.faces[rows]]
    projected = np.einsum("ni,nij->nj", weights, joint_weights)
    overlap = np.minimum(projected, influences).sum(axis=1)
    distance = np.linalg.norm(points - center, axis=1)
    candidates = np.flatnonzero((distance <= radius) & (overlap >= 0.25))
    if not len(candidates):
        return None
    # At a shared edge or vertex several faces can yield the same point.
    nearest = candidates[np.isclose(distance[candidates], distance[candidates].min())]
    best = nearest[np.argmax(skin.normals[rows[nearest]] @ normal)]
    return geo.MeshAnchor(int(rows[best]), tuple(weights[best, 1:]))


def transfer_layout(
    document: MeshDocument, source: SomaHandModel, target: SomaHandModel, asset
) -> MeshDocument:
    """Transfer in the common rest pose, independent of the displayed gesture."""
    draft = MeshDocument(asset)
    if not document.taxels:
        return draft
    old = Layout(Surface(source, source.reference_vertices_m, []), document)
    skin = Surface(target, target.reference_vertices_m, [])
    tree = trimesh.triangles.bounds_tree(skin.triangles)
    for i, taxel in enumerate(document.taxels):
        u, v = taxel.binding.barycentric_uv
        face = source.faces[taxel.binding.triangle_index]
        influences = (1 - u - v, u, v) @ source.skinning_weights[face]
        x, _, normal = old.reference.basis[i].T
        anchor = _transfer_anchor(
            skin, tree, old.reference.centers_m[i], normal, influences
        )
        if anchor is None:
            raise ValueError(f"Taxel {i}: no compatible surface within 10 mm")
        draft.taxels.append(skin.taxel(anchor, x, taxel.footprint))
    return draft
