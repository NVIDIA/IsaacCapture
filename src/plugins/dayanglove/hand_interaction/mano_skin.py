# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External licensed MANO geometry skinned from measured physical body transforms."""

from pathlib import Path

import numpy as np


MANO_BONE_INDICES = np.array(
    ((13, 14, 15), (1, 2, 3), (4, 5, 6), (10, 11, 12), (7, 8, 9))
)


def _unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("MANO contains a degenerate bone or palm basis")
    return vector / norm


def _rotation_matrices(quaternions):
    quaternions = np.asarray(quaternions, dtype=float)
    if quaternions.shape[-1:] != (4,) or not np.isfinite(quaternions).all():
        raise ValueError("Expected finite wxyz quaternions")
    norm = np.linalg.norm(quaternions, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Rigid-body quaternion has zero length")
    w, x, y, z = np.moveaxis(quaternions / norm, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(quaternions.shape[:-1] + (3, 3))


def vertex_normals(vertices, faces):
    triangles = vertices[faces]
    area_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normals = np.zeros_like(vertices)
    np.add.at(normals, faces.ravel(), np.repeat(area_normals, 3, axis=0))
    lengths = np.linalg.norm(normals, axis=1)
    normals[lengths > 1e-12] /= lengths[lengths > 1e-12, None]
    normals[lengths <= 1e-12] = (0, 0, 1)
    return normals


class ManoModel:
    """Load beta-zero MANO from operator-supplied assets without redistributing it."""

    def __init__(self, assets_dir, offset_m=(-0.080, 0.0, -0.011)):
        directory = Path(assets_dir).expanduser().resolve(strict=True)
        source_path = (
            directory / "source_assets.npz" if directory.is_dir() else directory
        )
        self.assets_dir = source_path.parent
        prefix = "original.prior.mano."
        with np.load(source_path, allow_pickle=False) as source:
            vertices = np.asarray(source[prefix + "v_template"], dtype=float)
            regressor = np.asarray(source[prefix + "J_regressor"], dtype=float)
            self.weights = np.asarray(source["weights"], dtype=float)
            tips = np.asarray(source["original.prior.tips"], dtype=int)
            order = np.asarray(source["original.prior.order"], dtype=int)
            self.parents = np.asarray(source["parents"], dtype=int)
        with np.load(self.assets_dir / "mano_faces.npz", allow_pickle=False) as source:
            self.faces = np.asarray(source["faces"], dtype=np.int32)
        if (
            vertices.shape != (778, 3)
            or regressor.shape != (16, 778)
            or self.weights.shape != (778, 16)
            or tips.shape != (5,)
            or self.parents.shape != (16,)
            or order.shape != (21,)
            or set(order) != set(range(21))
            or self.faces.ndim != 2
            or self.faces.shape[1] != 3
            or not all(
                np.isfinite(values).all()
                for values in (vertices, regressor, self.weights)
            )
            or np.any(self.weights < 0)
            or not np.allclose(self.weights.sum(axis=1), 1, atol=1e-5)
            or np.any(self.faces < 0)
            or np.any(self.faces >= len(vertices))
            or np.any(tips < 0)
            or np.any(tips >= len(vertices))
        ):
            raise ValueError(
                "MANO assets have invalid geometry, topology or skin weights"
            )
        self.weights /= self.weights.sum(axis=1, keepdims=True)
        rest = regressor @ vertices
        self.neutral_joints21 = np.concatenate((rest, vertices[tips]))[order] - rest[0]
        width = _unit(rest[1] - rest[7])
        normal = _unit(np.cross(width, rest[4] - rest[0]))
        longitudinal = _unit(np.cross(normal, width))
        palm_basis = np.column_stack((width, longitudinal, normal))
        # Palm-local (width, length, inward) becomes scene (length, inward, width).
        permutation = np.array(((0, 0, 1), (1, 0, 0), (0, 1, 0)))
        self.native_to_scene = palm_basis @ permutation
        self.offset_m = np.asarray(offset_m, dtype=float)
        if self.offset_m.shape != (3,) or not np.isfinite(self.offset_m).all():
            raise ValueError("Expected a finite xyz MANO bind offset")
        self.vertices_scene_m = (
            vertices - rest[0]
        ) @ self.native_to_scene + self.offset_m
        self.joints_scene_m16 = (rest - rest[0]) @ self.native_to_scene + self.offset_m
        self.tips_scene_m5 = self.vertices_scene_m[tips].copy()
        self.bone_origins_m = self.joints_scene_m16[MANO_BONE_INDICES].copy()
        self.bone_endpoints_m = np.concatenate(
            (self.bone_origins_m[:, 1:], self.tips_scene_m5[:, None]), axis=1
        )
        self.bone_centers_m = (self.bone_origins_m + self.bone_endpoints_m) / 2
        self.bone_lengths_m = np.linalg.norm(
            self.bone_endpoints_m - self.bone_origins_m, axis=-1
        )
        self.bone_frames = np.zeros((5, 3, 3, 3))
        self.bone_radii_m = np.zeros((5, 3))
        scene_normal = normal @ self.native_to_scene
        for finger in range(5):
            for segment in range(3):
                x = _unit(
                    self.bone_endpoints_m[finger, segment]
                    - self.bone_origins_m[finger, segment]
                )
                y = _unit(scene_normal - x * np.dot(x, scene_normal))
                frame = np.column_stack((x, y, np.cross(x, y)))
                self.bone_frames[finger, segment] = frame
                bone = MANO_BONE_INDICES[finger, segment]
                local = (
                    self.vertices_scene_m - self.bone_origins_m[finger, segment]
                ) @ frame
                selected = (
                    (self.weights[:, bone] > 0.35)
                    & (local[:, 0] >= 0)
                    & (local[:, 0] <= self.bone_lengths_m[finger, segment])
                )
                radius = np.linalg.norm(local[selected, 1:], axis=1)
                self.bone_radii_m[finger, segment] = (
                    float(np.quantile(radius, 0.8)) if len(radius) else 0.008
                )
        self.radii_m = self.bone_radii_m
        self.bind_matrices_scene16 = np.tile(np.eye(4), (16, 1, 1))
        self.bind_matrices_scene16[:, :3, 3] = self.joints_scene_m16
        self.bind_body_matrices16 = np.tile(np.eye(4), (16, 1, 1))
        for finger in range(5):
            for segment in range(3):
                bone = MANO_BONE_INDICES[finger, segment]
                self.bind_matrices_scene16[bone, :3, :3] = self.bone_frames[
                    finger, segment
                ]
                self.bind_body_matrices16[bone, :3, :3] = self.bone_frames[
                    finger, segment
                ]
                self.bind_body_matrices16[bone, :3, 3] = self.bone_centers_m[
                    finger, segment
                ]

    def diagnostics(self):
        return {
            "vertices": len(self.vertices_scene_m),
            "triangles": len(self.faces),
            "bone_lengths_m": self.bone_lengths_m.tolist(),
            "estimated_skin_radii_m": self.bone_radii_m.tolist(),
            "bind_offset_m": self.offset_m.tolist(),
            "geometry": "Original MANO beta-zero rest surface; no anatomical fitting or stretching",
        }


class ManoSkinDeformer:
    """Apply measured body delta transforms to original MANO skin weights."""

    def __init__(self, model):
        self.model = model

    def deform(self, state):
        centers = np.asarray(state["phalanx_centers_m"], dtype=float)
        orientations = np.asarray(state["phalanx_orientations_wxyz"], dtype=float)
        palm_center = np.asarray(state["palm_center_m"], dtype=float)
        palm_orientation = np.asarray(state["palm_orientation_wxyz"], dtype=float)
        if (
            centers.shape != (5, 3, 3)
            or orientations.shape != (5, 3, 4)
            or palm_center.shape != (3,)
            or palm_orientation.shape != (4,)
        ):
            raise ValueError("Expected measured palm and phalanx world body poses")
        if not np.isfinite(centers).all() or not np.isfinite(palm_center).all():
            raise ValueError("Non-finite measured hand position")
        current_rotations = _rotation_matrices(orientations)
        rotations = np.tile(np.eye(3), (16, 1, 1))
        translations = np.zeros((16, 3))
        rotations[0] = _rotation_matrices(palm_orientation)
        translations[0] = palm_center
        for finger in range(5):
            for segment in range(3):
                bone = MANO_BONE_INDICES[finger, segment]
                rotations[bone] = (
                    current_rotations[finger, segment]
                    @ self.model.bone_frames[finger, segment].T
                )
                translations[bone] = (
                    centers[finger, segment]
                    - rotations[bone] @ self.model.bone_centers_m[finger, segment]
                )
        return (
            np.einsum(
                "vj,jab,vb->va",
                self.model.weights,
                rotations,
                self.model.vertices_scene_m,
            )
            + self.model.weights @ translations
        )


class ManoHandSkin:
    """Draw a white MANO surface attached only to measured collision-body poses."""

    def __init__(self, stage, backend, model):
        from pxr import Gf, UsdGeom, UsdShade, Sdf, Vt

        self.stage, self.backend, self.model = stage, backend, model
        self.deformer = ManoSkinDeformer(model)
        self.path = f"{backend.root_path}/ManoSkin"
        if stage.GetPrimAtPath(self.path):
            raise ValueError(f"MANO visual path already exists: {self.path}")
        self.mesh = UsdGeom.Mesh.Define(stage, self.path)
        self.mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(model.faces)))
        self.mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(model.faces.ravel().tolist()))
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.SetNormalsInterpolation("vertex")
        material = UsdShade.Material.Define(stage, f"{self.path}/White")
        shader = UsdShade.Shader.Define(stage, f"{self.path}/White/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0.93, 0.94, 0.96)
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(material)
        self.hidden_shapes = []
        for body_path in backend._finger_paths + [backend.palm_path]:
            for suffix in ("Shape", "ThumbMetacarpal"):
                prim = stage.GetPrimAtPath(f"{body_path}/{suffix}")
                if prim:
                    imageable = UsdGeom.Imageable(prim)
                    self.hidden_shapes.append(
                        (imageable, imageable.GetVisibilityAttr().Get())
                    )
                    imageable.CreateVisibilityAttr("invisible")

    def update(self, state):
        from pxr import Gf, UsdGeom, Vt

        vertices = self.deformer.deform(state)
        # Body measurements are world-space; authored mesh points use its parent space.
        inverse = np.asarray(
            UsdGeom.XformCache()
            .GetLocalToWorldTransform(self.mesh.GetPrim())
            .GetInverse()
        )
        local = vertices @ inverse[:3, :3] + inverse[3, :3]
        normals = vertex_normals(local, self.model.faces)
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
        self.mesh.GetNormalsAttr().Set(
            Vt.Vec3fArray.FromNumpy(normals.astype(np.float32))
        )
        self.mesh.GetExtentAttr().Set(
            Vt.Vec3fArray(
                [
                    Gf.Vec3f(*map(float, local.min(axis=0))),
                    Gf.Vec3f(*map(float, local.max(axis=0))),
                ]
            )
        )
        return vertices

    def close(self):
        for imageable, visibility in self.hidden_shapes:
            imageable.GetVisibilityAttr().Set(visibility or "inherited")
        self.stage.RemovePrim(self.path)
