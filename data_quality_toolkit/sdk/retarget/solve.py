# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint commands for every row: arms by damped least squares, fingers by the public Sharpa hand IK.

Each row of each group gets a state. ``SOLVED`` rows carry a fresh solution; ``FAILED`` rows had a usable target
but no solution (an arm emits its best attempt, a hand keeps its last command); ``NO_TARGET`` rows had no usable
observation and keep the last command. Scoring treats a failure as a failure and a missing observation as missing
evidence, never as the same thing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .kinematics import forward
from .robot import SIDES, RobotModel
from .tracking import Targets

SOLVED, FAILED, NO_TARGET = 0, 1, 2
VERSION = "1"


@dataclass(frozen=True)
class ArmSolverSettings:
    """Damped least squares limits; every field is required."""

    damping: float
    iterations: int
    tolerance_m: float
    tolerance_rad: float


@dataclass
class Solution:
    """Commands in ``RobotModel.joint_names`` order and how each group's rows were obtained."""

    angles: np.ndarray
    arm_state: dict[str, np.ndarray]
    hand_state: dict[str, np.ndarray]
    #: Rows whose solved arm command sits on a joint bound.
    at_limit: dict[str, np.ndarray]
    hands_solved: bool
    hand_reason: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)


def pose_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """A 6-vector: position difference, then the rotation vector taking ``current`` to ``target``."""
    rotation = target[:3, :3] @ current[:3, :3].T
    skew = np.array(
        [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]
    )
    sin_term = np.linalg.norm(skew) / 2
    cos_term = (np.trace(rotation) - 1) / 2
    angle = float(np.arctan2(sin_term, cos_term))
    if angle < 1e-9:
        vec = np.zeros(3)
    elif np.pi - angle < 1e-6:
        # Near 180 degrees the skew part vanishes; the axis is the dominant column of R + I.
        sym = (rotation + rotation.T) / 2 - cos_term * np.eye(3)
        col = int(np.argmax(np.diag(sym)))
        axis = sym[:, col] / np.sqrt(max(sym[col, col], 1e-12))
        if skew @ axis < 0:
            axis = -axis
        vec = angle * axis / np.linalg.norm(axis)
    else:
        vec = angle * skew / (2 * sin_term)
    return np.concatenate([target[:3, 3] - current[:3, 3], vec])


def _arm_row(chain, names, lower, upper, q0, target, s: ArmSolverSettings):
    """One arm row from ``q0``; returns the angles and whether the tolerances were met."""
    q = q0.copy()

    def within(error: np.ndarray) -> bool:
        return bool(np.linalg.norm(error[:3]) < s.tolerance_m and np.linalg.norm(error[3:]) < s.tolerance_rad)

    for _ in range(s.iterations):
        current = forward(chain, dict(zip(names, q, strict=True)))
        error = pose_error(current, target)
        if within(error):
            return q, True
        jac = np.empty((6, len(names)))
        for i in range(len(names)):
            dq = q.copy()
            dq[i] += 1e-6
            jac[:, i] = pose_error(current, forward(chain, dict(zip(names, dq, strict=True)))) / 1e-6
        step = jac.T @ np.linalg.solve(jac @ jac.T + s.damping**2 * np.eye(6), error)
        q = np.clip(q + step, lower, upper)
    error = pose_error(forward(chain, dict(zip(names, q, strict=True))), target)
    return q, within(error)


def _bounds(robot: RobotModel, names) -> tuple[np.ndarray, np.ndarray]:
    joints = robot.urdf.joints
    lower = np.array([joints[n].lower if joints[n].lower is not None else -np.inf for n in names])
    upper = np.array([joints[n].upper if joints[n].upper is not None else np.inf for n in names])
    return lower, upper


def solve(targets: Targets, robot: RobotModel, settings: ArmSolverSettings, hand: Any | None) -> Solution:
    """Solve every row. ``hand`` is a bound Sharpa solver or ``None`` (fingers then are not solved).

    A group with no solved row raises nothing: its rows are ``FAILED`` or ``NO_TARGET`` and scored so.
    """
    n = targets.times.shape[0]
    names = robot.joint_names()
    index = {name: i for i, name in enumerate(names)}
    angles = np.zeros((n, len(names)))
    arm_state = {s: np.full(n, NO_TARGET, dtype=np.int8) for s in SIDES}
    hand_state = {s: np.full(n, NO_TARGET, dtype=np.int8) for s in SIDES}
    at_limit = {s: np.zeros(n, bool) for s in SIDES}
    for side in SIDES:
        arm = list(robot.arm_joints[side])
        chain = robot.urdf.chain(robot.base_link, robot.tool_frames[side])
        lower, upper = _bounds(robot, arm)
        arm_idx = [index[j] for j in arm]
        hand_idx = [index[j] for j in robot.hand_joints[side]]
        hand_lower, hand_upper = _bounds(robot, robot.hand_joints[side])
        last_arm = np.array([robot.neutral.get(j, 0.0) for j in arm])
        solved = None
        last_hand = np.clip(np.zeros(len(hand_idx)), hand_lower, hand_upper)
        for row in range(n):
            if targets.wrist_valid[side][row]:
                target = targets.wrist[side][row]
                q, ok = _arm_row(chain, arm, lower, upper, last_arm, target, settings)
                if not ok and solved is not None:
                    # A far miss can strand the running attempt; retry once from the last solved pose.
                    retry, retry_ok = _arm_row(chain, arm, lower, upper, solved, target, settings)
                    q, ok = (retry, True) if retry_ok else (q, False)
                # A failed row emits the solver's best attempt and later rows keep converging from it; the row
                # stays FAILED and earns no fidelity.
                last_arm = q
                if ok:
                    solved = q
                arm_state[side][row] = SOLVED if ok else FAILED
                at_limit[side][row] = ok and bool(np.any((q <= lower + 1e-9) | (q >= upper - 1e-9)))
            if hand is not None and targets.hand_valid[side][row]:
                try:
                    last_hand = np.asarray(hand(targets.landmarks[side][row], side), dtype=np.float64)
                    hand_state[side][row] = SOLVED
                except Exception:  # noqa: BLE001 -- one failed solve is a failed row, not a failed episode
                    hand_state[side][row] = FAILED
            elif hand is None and targets.hand_valid[side][row]:
                hand_state[side][row] = FAILED
            angles[row, arm_idx], angles[row, hand_idx] = last_arm, last_hand
    return Solution(angles, arm_state, hand_state, at_limit, hand is not None)


def load_hand(robot: RobotModel, scales: Mapping[str, float]):
    """The bound Sharpa solver and the per-side name order; ``EvidenceUnavailable`` if it is not installed."""
    from .sharpa import SharpaHandSolver, bind_names

    solver = SharpaHandSolver(scales)
    order = bind_names(solver, robot)

    def ordered(landmarks: np.ndarray, side: str) -> np.ndarray:
        found = solver(landmarks, side)
        out = np.empty(len(order[side]))
        out[order[side]] = found
        return out

    return solver, ordered
