# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Stateful 3D fitting of individual wrist-local hand frames, in meters."""

import numpy as np
import torch

from .landmarks import align_points, matrix_rotvec, rigid_init_weights

# All residuals are in meters. Keep the pose prior off the wrist rotation.
_POSE_PRIOR_M = 0.001
_MIN_DAMPING_M = 0.002
_DIFFERENCE_STEP = 0.01
_WARM_START_LIMIT_M = 0.05
_BONE_RESIDUAL_SCALE = 3.0


class PoseOptimizer:
    """Own one stream's warm start. The caller supplies the prepared identity."""

    @torch.no_grad()
    def __init__(self, model, steps):
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        self.model = model
        self.steps = steps
        self._neutral = model.basis.new_zeros(1, model.npose)
        origin = model.basis.new_zeros(1, 3)
        self._template = (
            model.pose_prepared(self._neutral, origin, origin, fk_only=True)[2][0]
            .cpu()
            .numpy()
        )
        self._rigid_weights = rigid_init_weights(model.wrist_source)
        # One batched FK call evaluates the current pose and every Jacobian column.
        size = model.npose + 3
        self._probes = model.basis.new_zeros(size + 1, size)
        self._probes[1:].diagonal().fill_(_DIFFERENCE_STEP)
        self._prior = model.basis.new_full((size,), _POSE_PRIOR_M**2)
        self._prior[-3:] = 0
        self._tips = model.joint_map[4::4]
        self._tip_bind = (
            model.parent_orient[self._tips].transpose(-1, -2) @ model.orient[self._tips]
        )
        self.reset()

    def reset(self):
        """Forget the previous pose while keeping the prepared identity."""
        self._previous_pose = None
        self._previous_points = None

    def _initial_pose(self, points, weights):
        rotation, _, _ = align_points(
            self._template, points, self._rigid_weights * weights, estimate_scale=False
        )
        root = self._neutral.new_tensor(matrix_rotvec(rotation))[None, :]
        return torch.cat((self._neutral, root), dim=1)

    def _step(self, pose, errors):
        residual = errors[0]
        jacobian_t = (errors[1:] - residual) / _DIFFERENCE_STEP
        # Increase damping for large initial errors and keep the system
        # invertible when observations are missing.
        damping = _MIN_DAMPING_M**2 + 0.2 * residual.square().mean()
        normal = jacobian_t @ jacobian_t.T
        normal.diagonal().add_(self._prior).add_(damping)
        gradient = jacobian_t @ residual + self._prior * pose[0]
        return pose - torch.linalg.solve(normal, gradient)

    @torch.no_grad()
    def solve(self, points, weights):
        """Fit the live pose with damped Gauss-Newton steps, then skin once."""
        tracked = np.where(weights[:, None] > 0, points, np.nan)
        pose = self._previous_pose
        # A skipped open-to-fist transition can put the old pose on the wrong
        # side of the curl. Only compare landmarks tracked in both frames.
        if pose is None or np.any(
            np.linalg.norm(tracked - self._previous_points, axis=1)
            > _WARM_START_LIMIT_M
        ):
            pose = self._initial_pose(points, weights)
        target = pose.new_tensor(points)
        translation = target[:1]
        weight = pose.new_tensor(weights) * self.model.observation_weights
        point_weight = weight.sqrt()[:, None]
        # After the wrist and thumb, each long finger runs from MCP to tip.
        # A positional fit alone can bend short phalanges sideways to make up
        # for length differences. Match bone vectors within each chain as well.
        chains = weight[5:].reshape(4, 4)
        confidence = torch.minimum(chains[:, :-1], chains[:, 1:])
        bone_weight = _BONE_RESIDUAL_SCALE * confidence.sqrt()[..., None]
        for _ in range(self.steps):
            batch = pose + self._probes
            _, _, observed, _ = self.model.pose_prepared(
                batch[:, :-3],
                batch[:, -3:],
                translation.expand(len(batch), -1),
                fk_only=True,
            )
            delta = observed - target
            bones = delta[:, 5:].reshape(-1, 4, 4, 3).diff(dim=2)
            errors = torch.cat(
                ((delta * point_weight).flatten(1), (bones * bone_weight).flatten(1)),
                dim=1,
            )
            pose = self._step(pose, errors)

        rotations = self.model.decode(pose[:, :-3], pose[:, -3:])
        # A leaf rotation moves pad vertices but no tracked point. Keep each
        # fingertip in its bind orientation relative to the distal phalanx.
        rotations[:, self._tips] = self._tip_bind
        output = self.model._pose_rotations(rotations, translation, fk_only=False)
        self._previous_pose = pose
        self._previous_points = tracked
        return output["vertices"][0].cpu().numpy(), output["joints"][0].cpu().numpy()
