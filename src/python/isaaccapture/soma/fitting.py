# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit a neutral SOMA hand to one wrist-local landmark frame in meters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from isaaccapture.hand_landmarks import OPENXR_LANDMARK_INDICES
from isaaccapture.schema import HandJoint

from .hand_model import SomaHandModel


def _check_tracking(valid: NDArray) -> None:
    if not valid[0]:
        raise ValueError("Wrist tracking lost")
    if valid.sum() < 6:
        raise ValueError("Insufficient hand tracking")


def to_landmarks(
    positions_m: NDArray, orientations_xyzw: NDArray, valid: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Return 21 wrist-local points in meters, binary confidence and session_from_wrist."""
    from scipy.spatial.transform import Rotation

    positions = np.asarray(positions_m, dtype=float)
    orientations = np.asarray(orientations_xyzw, dtype=float)
    flags = np.asarray(valid, dtype=bool)
    count = int(HandJoint.NUM_JOINTS)
    if (
        positions.shape != (count, 3)
        or orientations.shape != (count, 4)
        or flags.shape != (count,)
    ):
        raise ValueError(f"Expected {count} OpenXR joint poses and validity flags")

    selected = positions[OPENXR_LANDMARK_INDICES, :]
    tracked = flags.take(OPENXR_LANDMARK_INDICES) & np.isfinite(selected).all(axis=1)
    _check_tracking(tracked)
    quaternion = orientations[int(HandJoint.WRIST)]
    if not np.isfinite(quaternion).all() or abs(quaternion @ quaternion - 1.0) > 1e-4:
        raise ValueError("Invalid OpenXR wrist orientation")
    wrist = np.eye(4)
    wrist[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    wrist[:3, 3] = selected[0]
    points = np.zeros_like(selected)
    points[tracked] = (selected[tracked] - wrist[:3, 3]) @ wrist[:3, :3]
    return points, tracked.astype(float), wrist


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

    @classmethod
    def from_model(cls, model: SomaHandModel, *, steps: int = 8) -> FrameFitter:
        return cls(model, steps)

    def __init__(self, model: SomaHandModel, steps: int):
        self._model = model
        self._solver = model.create_pose_optimizer(steps=steps)

    def reset(self) -> None:
        self._solver.reset()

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
            _check_tracking(valid)
            target = np.zeros_like(points)
            target[valid] = points[valid] - points[0]
            if np.linalg.matrix_rank(target, tol=1e-6) < 2:
                raise ValueError("Degenerate hand landmarks")
            vertices, joints = self._solver.solve(target, weights * valid)
            if (
                vertices.shape != self._model.reference_vertices_m.shape
                or joints.shape != (25, 3)
                or not np.isfinite(vertices).all()
                or not np.isfinite(joints).all()
            ):
                raise ValueError("invalid fitted geometry")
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
