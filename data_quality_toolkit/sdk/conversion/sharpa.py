# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hand angles from the public Sharpa hand kinematics, fed with palm-local landmarks.

``robotic_grounding`` is imported on first use; a missing install is reported as ``EvidenceUnavailable``, never as
a bad score. The landmarks are the targets' 20 palm-local nodes with the wrist at the origin (x = finger-forward,
y = palm normal, z = x × y), which this module reorders into the kinematics' MANO frame (X normal, Y lateral,
Z forward). Orientation costs are zeroed: only positions are tracked.
"""

from __future__ import annotations

from importlib.resources import files

import numpy as np

from ..errors import EvidenceUnavailable
from .robot import SIDES, RobotProfile

#: Palm-local (forward, normal, lateral) to MANO (normal, lateral, forward).
_MANO_FROM_PALM = (1, 2, 0)
#: Per-finger (anchor, start, stop, scale) on the 21-joint MANO layout; the finger-length scales match the
#: public teleoperation retargeter so both produce the same hand for the same skeleton.
_FINGER_SCALES = ((1, 2, 5, 1.4), (5, 6, 9, 1.3), (9, 10, 13, 1.1), (13, 14, 17, 1.2), (17, 18, 21, 1.6))
_FINGERS = ("index", "middle", "ring", "pinky")


def _load_kinematics():
    """The public kinematics classes, or ``EvidenceUnavailable`` naming what failed to import."""
    try:
        from pink.limits import VelocityLimit
        from robotic_grounding.retarget.hand_kinematics import SharpaHandKinematics
    except ImportError as exc:
        raise EvidenceUnavailable(
            "solver 'ic' needs the optional conversion dependencies (isaaccapture[grounding]): " + str(exc)
        ) from exc
    return SharpaHandKinematics, VelocityLimit


class SharpaHandSolver:
    """Callable ``(landmarks (20, 3), side) -> angles`` in the kinematics' finger-joint order."""

    def __init__(self, solver: str = "daqp", max_iter: int = 200, frequency: float = 200.0) -> None:
        """Resolve the dependency now so a missing install is reported before any episode runs."""
        self._cls, self._velocity_limit = _load_kinematics()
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

    def __call__(self, landmarks: np.ndarray, side: str) -> np.ndarray:
        """Finger angles for one row of palm-local landmarks."""
        kin = self._kinematics(side)
        points = np.zeros((21, 3))
        points[1:] = np.asarray(landmarks, dtype=np.float64)[:, _MANO_FROM_PALM]
        if side == "left":  # the palm frame signs the normal by index x ring, so a left palm faces -y
            points[:, 0] *= -1.0
        for anchor, start, stop, scale in _FINGER_SCALES:
            points[start:stop] = points[anchor] + (points[start:stop] - points[anchor]) * scale
        quats = np.tile([1.0, 0.0, 0.0, 0.0], (21, 1))
        qpos = kin.robot.q0.copy() if self._qpos[side] is None else self._qpos[side].copy()
        qpos[:3], qpos[3:7] = 0.0, [0.0, 0.0, 0.0, 1.0]
        result = kin.compute(points, quats, source_to_robot_scale=1.0, qpos=qpos)
        self._qpos[side] = np.asarray(result["q"]).copy()
        return self._qpos[side][7:].copy()


def ordered_for(hand: SharpaHandSolver, robot: RobotProfile):
    """A hand callable returning angles in ``robot.hand_joints`` order; names must match the kinematics'."""
    maps = {}
    for side in SIDES:
        source, target = hand.joint_names(side), list(robot.hand_joints[side])
        if sorted(source) != sorted(target):
            missing = sorted(set(target) ^ set(source))
            raise EvidenceUnavailable(
                f"solver 'ic': robot {side} hand joints do not match the Sharpa model's (differences: {missing})"
            )
        maps[side] = [source.index(name) for name in target]
    return lambda landmarks, side: hand(landmarks, side)[maps[side]]
