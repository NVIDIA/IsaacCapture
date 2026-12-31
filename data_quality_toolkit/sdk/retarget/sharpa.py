# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hand angles from the public Sharpa hand kinematics, fed with palm-local landmarks.

``robotic_grounding`` is imported on first use; a missing install is reported as ``EvidenceUnavailable``, never as
a bad score. The landmarks are the targets' 20 palm-local nodes with the wrist at the origin (x = finger-forward,
y = palm normal, z = x × y), which this module reorders into the kinematics' MANO frame (X normal, Y lateral,
Z forward). Orientation costs are zeroed: only positions are tracked.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib.resources import files

import numpy as np

from ..errors import EvidenceUnavailable, ValidationError
from .robot import SIDES, RobotModel

#: Palm-local (forward, normal, lateral) to MANO (normal, lateral, forward).
_MANO_FROM_PALM = (1, 2, 0)
#: Per finger on the 21-joint layout: (name, anchor joint, first scaled joint, one past the last). Targets are
#: scaled about the anchor by the benchmark's explicit ``finger_scales``, for the IK and the evaluation alike.
FINGER_RANGES = (
    ("thumb", 1, 2, 5),
    ("index", 5, 6, 9),
    ("middle", 9, 10, 13),
    ("ring", 13, 14, 17),
    ("pinky", 17, 18, 21),
)
_FINGERS = ("index", "middle", "ring", "pinky")
#: MANO joint index of each source-joint name the kinematics' targets use.
_SOURCE_JOINT = {f"{f}{j}": 1 + 4 * i + (j - 1) for i, f in enumerate(("thumb", *_FINGERS)) for j in range(1, 5)}


def _load_kinematics():
    """The public kinematics classes, or ``EvidenceUnavailable`` naming what failed to import."""
    try:
        from pink.limits import VelocityLimit
        from robotic_grounding.retarget.hand_kinematics import SharpaHandKinematics
    except ImportError as exc:
        raise EvidenceUnavailable(
            "the Sharpa hand model needs the optional grounding dependencies (isaaccapture[grounding]): "
            + str(exc)
        ) from exc
    return SharpaHandKinematics, VelocityLimit


class SharpaHandSolver:
    """Callable ``(landmarks (20, 3), side) -> angles`` in the kinematics' finger-joint order."""

    def __init__(
        self, scales: Mapping[str, float], solver: str = "daqp", max_iter: int = 200, frequency: float = 200.0
    ) -> None:
        """Resolve the dependency now so a missing install is reported before any episode runs."""
        self._cls, self._velocity_limit = _load_kinematics()
        self._scales = {name: float(scales[name]) for name, *_ in FINGER_RANGES}
        self._options = {"solver": solver, "max_iter": max_iter, "frequency": frequency}
        self._kin: dict[str, object] = {}
        self._qpos: dict[str, np.ndarray | None] = {side: None for side in SIDES}

    def _kinematics(self, side: str):
        """One kinematics object per side, built on first use."""
        if side not in self._kin:
            asset = files("robotic_grounding") / "assets" / "xmls" / "sharpawave" / f"{side}_sharpawave_nomesh.xml"
            kin = self._cls(
                side=side,
                robot_asset_path=str(asset),
                source_model="mano",
                use_relative_frames=False,
                frame_tasks_converged_threshold=1e-6,
                **self._options,
            )
            for task in kin.frame_tasks.values():
                task.set_orientation_cost(0.0)
            model = kin.robot.model
            limit = model.velocityLimit.copy()
            limit[:6] = 1e-9  # the discarded free-flyer must not absorb finger motion
            try:
                kin.configuration_limits[-1] = self._velocity_limit(model, limit)
            except TypeError:  # pink releases that read the limit from the model alone
                model.velocityLimit[:6] = 1e-9
                kin.configuration_limits[-1] = self._velocity_limit(model)
            for finger in _FINGERS:  # robot MP sites and tracked intermediates are both PIP frames
                frame = f"{side}_{finger}_MP_site"
                _, position_cost, orientation_cost = kin.target_to_source[frame]
                kin.target_to_source[frame] = (f"{finger}2", position_cost, orientation_cost)
            self._kin[side] = kin
        return self._kin[side]

    def joint_names(self, side: str) -> list[str]:
        """The finger joints, in the order ``__call__`` returns them."""
        return list(self._kinematics(side).robot_finger_joint_names.values())

    def target_points(self, landmarks: np.ndarray, side: str) -> np.ndarray:
        """Palm-local landmarks (..., 20, 3) as the IK sees them: MANO frame, wrist at origin, finger-scaled."""
        points = np.zeros((*np.shape(landmarks)[:-2], 21, 3))
        points[..., 1:, :] = np.asarray(landmarks, dtype=np.float64)[..., _MANO_FROM_PALM]
        if side == "left":  # the left model is the right frame turned half a revolution about the finger axis
            points[..., :2] *= -1.0
        for name, anchor, start, stop in FINGER_RANGES:
            scale = self._scales[name]
            points[..., start:stop, :] = (
                points[..., anchor : anchor + 1, :]
                + (points[..., start:stop, :] - points[..., anchor : anchor + 1, :]) * scale
            )
        return points

    def __call__(self, landmarks: np.ndarray, side: str) -> np.ndarray:
        """Finger angles for one row of palm-local landmarks."""
        kin = self._kinematics(side)
        points = self.target_points(landmarks, side)
        quats = np.tile([1.0, 0.0, 0.0, 0.0], (21, 1))
        qpos = kin.robot.q0.copy() if self._qpos[side] is None else self._qpos[side].copy()
        qpos[:3], qpos[3:7] = 0.0, [0.0, 0.0, 0.0, 1.0]
        result = kin.compute(points, quats, source_to_robot_scale=1.0, qpos=qpos)
        q = np.asarray(result["q"], dtype=np.float64)
        if q.shape != qpos.shape or not np.all(np.isfinite(q)):
            raise ValueError(f"the {side} hand solve returned an unusable configuration of shape {q.shape}")
        self._qpos[side] = q.copy()
        return q[7:].copy()

    def compared(self, side: str) -> list[tuple[str, int]]:
        """``(model site, 1-based MANO joint)`` pairs with a position objective, excluding the wrist itself."""
        out = []
        for site, (source, position_cost, _) in self._kinematics(side).target_to_source.items():
            if source != "wrist" and position_cost > 0:
                out.append((site, _SOURCE_JOINT[source]))
        return out

    def site_points(self, angles: np.ndarray, side: str) -> np.ndarray:
        """Forward kinematics of finger angles (N, 22), model joint order: compared sites in the root frame.

        The root is fixed at the identity, as in the solve, so these are directly comparable with the targets.
        """
        kin = self._kinematics(side)
        frames = [kin.robot.model.getFrameId(site) for site, _ in self.compared(side)]
        out = np.empty((angles.shape[0], len(frames), 3))
        q = kin.robot.q0.copy()
        q[:7] = [0, 0, 0, 0, 0, 0, 1]
        for row, finger in enumerate(angles):
            q[7:] = finger
            kin.robot.framesForwardKinematics(q)
            for k, frame in enumerate(frames):
                out[row, k] = kin.robot.data.oMf[frame].translation
        return out


def bind_names(hand: SharpaHandSolver, robot: RobotModel) -> dict[str, list[int]]:
    """Per side, the positions in ``robot.hand_joints`` of the hand model's joints, in the model's order.

    The names must match exactly and per side (a left list on the right hand, or a joint the model lacks, is a
    configuration error); counts are never compared on their own.
    """
    order = {}
    for side in SIDES:
        source, target = hand.joint_names(side), list(robot.hand_joints[side])
        if sorted(source) != sorted(target):
            raise ValidationError(
                f"robot {side} hand joints do not match the Sharpa model's "
                f"(differences: {sorted(set(target) ^ set(source))})"
            )
        order[side] = [target.index(name) for name in source]
    return order
