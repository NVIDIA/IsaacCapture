# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit a neutral SOMA hand to one wrist-local landmark frame in meters."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from .hand_model import SOMA_HAND_SHA256, SomaHandModel

# Wrist, four thumb joints and four per finger from proximal through tip.
_LANDMARKS = [0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24]


@dataclass(frozen=True)
class FrameFit:
    side: str
    frame_id: int
    vertices_m: NDArray | None = None
    joints_m: NDArray | None = None
    faces: NDArray | None = None
    error: str | None = None


class FrameFitter:
    """One worker owns the warm start. The model may be shared with other callers."""

    _DELTA = 1e-3

    @classmethod
    def from_model(cls, model: SomaHandModel, *, steps: int = 8) -> FrameFitter:
        return cls(model, steps)

    def __init__(self, model: SomaHandModel, steps: int):
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        self._model = model
        self._steps = steps
        layer = model._layer
        archive = (Path(layer.data_root) / "SOMAHand.npz").read_bytes()
        if sha256(archive).digest() != SOMA_HAND_SHA256:
            raise ValueError("SOMAHand.npz changed before fitting")
        prefix = model.hand_side + "_pose_"
        with np.load(BytesIO(archive), allow_pickle=False) as data:
            if data[prefix + "reference_joint_names"].tolist() != list(
                layer.rig_data["joint_names"]
            ) or not np.array_equal(
                data[prefix + "reference_parent_ids"],
                layer.joint_parent_ids.cpu().numpy(),
            ):
                raise ValueError("SOMA pose prior and model joint order differ")
            self._orient = data[prefix + "reference_orient"]
            self._parent_t = data[prefix + "reference_orient_parent"].transpose(0, 2, 1)
            self._mean = data[prefix + "mean"].reshape(-1)
            self._basis = data[prefix + "components"] * np.sqrt(
                data[prefix + "eigenvalues"][:, None]
            )
        self._identity = np.eye(len(self._basis))
        self._probes = np.vstack(
            [np.zeros(len(self._basis)), self._identity * self._DELTA]
        )
        self.reset()

    def reset(self) -> None:
        self._latent = np.zeros(len(self._basis))

    def _rotations(self, latent):
        vectors = self._mean + latent @ self._basis
        relative = Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix()
        relative = relative.reshape(-1, 24, 3, 3)
        rotations = np.empty((len(relative), 25, 3, 3), dtype=np.float32)
        rotations[:, 0] = np.eye(3)
        # The archive prior lives in bind-relative axes. The layer expects absolute local rotations.
        rotations[:, 1:] = self._parent_t[1:] @ relative @ self._orient[1:]
        return rotations

    def _pose(self, rotations, *, fk_only):
        import torch

        layer = self._model._layer
        with self._model._lock, torch.no_grad():
            return layer.pose(
                torch.as_tensor(rotations, device=layer.bind_pose_world.device),
                absolute_pose=True,
                pose2rot=False,
                apply_correctives=False,
                fk_only=fk_only,
            )

    def _align(self, rotations, target, weights):
        joints = (
            self._pose(rotations, fk_only=True)["joints"].cpu().numpy()[:, _LANDMARKS]
        )
        # The wrist fixes translation. Solve only a proper rotation, never a reflection.
        u, _, vt = np.linalg.svd(
            joints.transpose(0, 2, 1) @ (weights[:, None] * target)
        )
        u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
        alignment = u @ vt
        residual = (joints @ alignment - target) * np.sqrt(weights[:, None])
        return alignment, residual.reshape(len(joints), -1)

    def _solve(self, target, weights):
        latent = self._latent.copy()
        # Evaluate the finite-difference Jacobian in one batched FK call per iteration.
        prior = 0.003**2  # One standard deviation costs 3 mm of landmark error.
        for _ in range(self._steps):
            _, residual = self._align(
                self._rotations(latent + self._probes), target, weights
            )
            jac = (residual[1:] - residual[0]) / self._DELTA
            step = np.linalg.solve(
                jac @ jac.T + prior * self._identity,
                jac @ residual[0] + prior * latent,
            )
            latent = np.clip(latent - step, -3, 3)
            if np.linalg.norm(step) < 1e-3:
                break
        rotations = self._rotations(latent)
        alignment, _ = self._align(rotations, target, weights)
        rotations[0, 0] = alignment[0].T
        output = self._pose(rotations, fk_only=False)
        return (
            latent,
            output["vertices"][0].cpu().numpy(),
            output["joints"][0].cpu().numpy(),
        )

    def fit(
        self, points: NDArray, confidence: NDArray, side: str, frame_id: int
    ) -> FrameFit:
        """Fit 21 landmarks. Failed frames clear the prior pose and carry no geometry."""
        try:
            if side != self._model.hand_side:
                raise ValueError("landmarks and model have different hand sides")
            points = np.asarray(points, dtype=float)
            weights = np.asarray(confidence, dtype=float)
            if points.shape != (21, 3) or weights.shape != (21,):
                raise ValueError("expected 21 points and 21 confidence values")
            if not ((weights >= 0) & (weights <= 1)).all():
                raise ValueError("confidence must be in [0,1]")
            valid = (weights > 0) & np.isfinite(points).all(axis=1)
            if (
                not valid[0]
                or valid.sum() < 6
                or np.linalg.matrix_rank(points[valid] - points[0], tol=1e-6) < 2
            ):
                raise ValueError("insufficient hand tracking")
            target = np.where(valid[:, None], points - points[0], 0)
            latent, vertices, joints = self._solve(target, weights * valid)
            if (
                vertices.shape != self._model.reference_vertices_m.shape
                or joints.shape != (25, 3)
                or not np.isfinite(vertices).all()
                or not np.isfinite(joints).all()
            ):
                raise ValueError("invalid fitted geometry")
            self._latent = latent
            return FrameFit(side, frame_id, vertices, joints, self._model.faces)
        except (
            ValueError,
            RuntimeError,
            TypeError,
            ArithmeticError,
            np.linalg.LinAlgError,
        ) as exc:
            self.reset()
            return FrameFit(side, frame_id, error=str(exc))
