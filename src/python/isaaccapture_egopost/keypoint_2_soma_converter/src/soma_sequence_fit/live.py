# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Stateful 3D fitting of individual wrist-local hand frames, in meters."""

from dataclasses import dataclass

import numpy as np
import torch

from .geometry import align_points, matrix_rotvec
from .losses import landmark_loss
from .model import NativeHand, rigid_init_weights


def usable_keypoints(points, confidence):
    valid = (confidence > 0) & np.isfinite(confidence) & np.isfinite(points).all(-1)
    if not valid[0] or np.count_nonzero(valid) < 6:
        return False
    return np.linalg.matrix_rank(points[valid] - points[0], tol=1e-6) >= 2


@dataclass(frozen=True)
class SomaParameters:
    identity_coeffs: np.ndarray
    global_scale: float
    latent: np.ndarray
    rotation_matrices: np.ndarray
    global_translation: np.ndarray


@dataclass(frozen=True)
class FrameFit:
    frame_id: int | float | None
    side: str
    parameters: SomaParameters | None = None
    joints25: np.ndarray | None = None
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None

    @property
    def valid(self):
        return self.parameters is not None


class FrameFitter:
    """Fit poses for one anatomical side with one neutral SOMA identity."""

    @torch.no_grad()
    def __init__(self, assets, side, device="cpu", *, steps=8):
        if side not in ("left", "right") or steps < 1:
            raise ValueError("Expected a hand side and positive fit step count.")
        self.model = NativeHand(assets, side, device=device)
        self.side = side
        self.device = self.model.basis.device
        self.steps = steps
        self.faces = self.model.faces.cpu().numpy()
        self._identity = self._zeros(self.model.nshape)
        self.model.prepare_identity(self._identity, self._zeros(1))
        self._neutral = self._zeros(self.model.npose)
        origin = self._zeros(3)
        self._template = self.model.pose_prepared(
            self._neutral, origin, origin, fk_only=True
        )[2][0]
        self._template = self._template.cpu().numpy()
        self._latent = torch.nn.Parameter(self._neutral.clone())
        self._root = torch.nn.Parameter(origin.clone())
        self._optimizer = torch.optim.Adam(
            [
                {"params": [self._latent], "lr": 0.12},
                {"params": [self._root], "lr": 0.015},
            ]
        )
        self.reset()

    def _zeros(self, size):
        return torch.zeros(1, size, device=self.device, dtype=self.model.basis.dtype)

    def reset(self):
        """Forget the previous pose while keeping the prepared identity."""
        self._previous_pose = None

    def _initial_pose(self, points, weights):
        rotation, _, _ = align_points(
            self._template,
            points,
            rigid_init_weights(self.model.wrist_source) * weights,
            estimate_scale=False,
        )
        root = torch.as_tensor(matrix_rotvec(rotation), device=self.device)[None, :]
        return self._neutral, root

    @torch.no_grad()
    def reference(self, points, confidence):
        """Pose the neutral mesh in the caller's wrist-local axes."""
        latent, root = self._initial_pose(points, confidence)
        translation = torch.as_tensor(points[:1], device=self.device, dtype=root.dtype)
        return self._result(None, latent, root, translation)

    @torch.enable_grad()
    def fit(self, points, confidence, side, frame_id):
        """Fit 21 ordered landmarks with boolean validity or confidence in [0, 1]."""
        if side != self.side:
            raise ValueError(f"Expected {self.side} hand landmarks, got {side}.")
        points = np.asarray(points, dtype=np.float32)
        confidence = np.asarray(confidence, dtype=np.float32)
        if points.shape != (21, 3) or confidence.shape != (21,):
            raise ValueError("Expected landmarks (21, 3) and confidence (21,).")
        invalid = FrameFit(frame_id, side)
        if not usable_keypoints(points, confidence):
            return invalid
        weights = np.where(
            np.isfinite(points).all(-1) & np.isfinite(confidence),
            np.clip(confidence, 0, 1),
            0,
        ).astype(np.float32)
        if self._previous_pose is None:
            try:
                initial = self._initial_pose(points, weights)
            except ValueError:
                return invalid
        else:
            initial = self._previous_pose
        latent, root = self._latent, self._root
        with torch.no_grad():
            latent.copy_(initial[0])
            root.copy_(initial[1])
        target = torch.as_tensor(
            np.where(weights[:, None] > 0, points, 0), device=self.device
        )[None, :, :]
        # The input wrist defines the origin, and the native joint 0 is the root.
        translation = target[:, 0]
        weight = torch.as_tensor(weights, device=self.device)
        weight = weight * self.model.observation_weights
        optimizer = self._optimizer
        optimizer.state.clear()
        for _ in range(self.steps):
            optimizer.zero_grad()
            _, _, observed, _ = self.model.pose_prepared(
                latent, root, translation, fk_only=True
            )
            loss = landmark_loss(observed, target, weight, tolerance=0.001).mean()
            loss = loss + 0.0001 * latent.square().mean()
            loss.backward()
            optimizer.step()
        result = self._result(frame_id, latent, root, translation)
        if result.valid:
            self._previous_pose = latent.detach().clone(), root.detach().clone()
        return result

    @torch.no_grad()
    def _result(self, frame_id, latent, root, translation):
        vertices, joints, _, rotations = (
            output[0].cpu().numpy()
            for output in self.model.pose_prepared(latent, root, translation)
        )
        if not all(np.isfinite(array).all() for array in (vertices, joints, rotations)):
            return FrameFit(frame_id, self.side)
        parameters = SomaParameters(
            self._identity[0].cpu().numpy().copy(),
            1.0,
            latent.detach()[0].cpu().numpy().copy(),
            rotations,
            translation[0].cpu().numpy(),
        )
        return FrameFit(frame_id, self.side, parameters, joints, vertices, self.faces)
