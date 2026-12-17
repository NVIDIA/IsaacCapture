# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replaceable solver backends: targets in, named joint angles out.

A backend gets the same robot profile and episode targets and returns one angle row per kept instant. Target
generation and the file layout do not depend on the backend; the backend name and version are recorded with the
export.

``dls`` solves each arm with damped-least-squares IK on the NumPy kinematic model and takes the hand angles from
an optional ``hand_solver`` callable; without one the hands stay at the profile's neutral pose and the result says
the hands were not solved. ``ic`` resolves the public Sharpa hand kinematics lazily.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..errors import EvidenceUnavailable, ValidationError
from .kinematics import forward
from .robot import SIDES, RobotProfile
from .targets import Targets

HandSolver = Callable[[np.ndarray, str], np.ndarray]


@dataclass
class SolveResult:
    """Joint angles (N, 58) in ``RobotProfile.joint_names`` order and how each side's rows were obtained."""

    angles: np.ndarray
    #: Per side, one of ``solved``, ``held`` (the previous solution kept) or ``invalid`` per row.
    status: dict[str, np.ndarray]
    hold_reasons: dict[str, list[tuple[int, str]]]
    backend: str
    backend_version: str
    hands_solved: bool
    objective: dict[str, str] = field(default_factory=dict)


class Solver(Protocol):
    """One backend."""

    name: str
    version: str

    def solve(self, targets: Targets, robot: RobotProfile) -> SolveResult:
        """Solve every kept row, in order."""


def _pose_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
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


class DlsSolver:
    """Arms by damped least squares on the model's own forward kinematics; hands from an optional callable."""

    name = "dls"
    version = "2"

    def __init__(
        self,
        hand_solver: HandSolver | None = None,
        damping: float = 0.05,
        iterations: int = 60,
        tolerance_m: float = 1e-4,
        tolerance_rad: float = 1e-3,
    ) -> None:
        """Set the hand callable and the IK limits."""
        self.hand_solver, self.damping, self.iterations = hand_solver, damping, iterations
        self.tolerance_m, self.tolerance_rad = tolerance_m, tolerance_rad

    def _arm(self, chain, names, lower, upper, q0, target):
        """One arm row: iterate from ``q0``; returns the angles and whether the tolerances were met."""
        q = q0.copy()
        for _ in range(self.iterations):
            current = forward(chain, dict(zip(names, q, strict=True)))
            error = _pose_error(current, target)
            if np.linalg.norm(error[:3]) < self.tolerance_m and np.linalg.norm(error[3:]) < self.tolerance_rad:
                return q, True
            jac = np.empty((6, len(names)))
            for i in range(len(names)):
                dq = q.copy()
                dq[i] += 1e-6
                jac[:, i] = _pose_error(current, forward(chain, dict(zip(names, dq, strict=True)))) / 1e-6
            step = jac.T @ np.linalg.solve(jac @ jac.T + self.damping**2 * np.eye(6), error)
            q = np.clip(q + step, lower, upper)
        current = forward(chain, dict(zip(names, q, strict=True)))
        error = _pose_error(current, target)
        return q, bool(
            np.linalg.norm(error[:3]) < 10 * self.tolerance_m
            and np.linalg.norm(error[3:]) < 10 * self.tolerance_rad
        )

    def solve(self, targets: Targets, robot: RobotProfile) -> SolveResult:
        """Solve every row; a row that does not converge, or has invalid inputs, keeps the last solution."""
        urdf = robot.urdf
        n = targets.times.shape[0]
        names = robot.joint_names()
        index = {name: i for i, name in enumerate(names)}
        angles = np.zeros((n, len(names)))
        status = {s: np.full(n, "invalid", dtype=object) for s in SIDES}
        holds: dict[str, list[tuple[int, str]]] = {s: [] for s in SIDES}
        neutral = np.array([robot.neutral.get(name, 0.0) for name in names])
        for side in SIDES:
            arm = list(robot.arm_joints[side])
            chain = urdf.chain(robot.base_link, robot.tool_frames[side])
            lower = np.array([urdf.joints[j].lower if urdf.joints[j].lower is not None else -np.inf for j in arm])
            upper = np.array([urdf.joints[j].upper if urdf.joints[j].upper is not None else np.inf for j in arm])
            arm_idx = [index[j] for j in arm]
            hand_idx = [index[j] for j in robot.hand_joints[side]]
            last_arm, last_hand, have = neutral[arm_idx].copy(), neutral[hand_idx].copy(), False
            for row in range(n):
                if targets.valid[side][row]:
                    q, ok = self._arm(chain, arm, lower, upper, last_arm, targets.wrist[side][row])
                    if ok:
                        last_arm, have = q, True
                        status[side][row] = "solved"
                    else:
                        status[side][row] = "held" if have else "invalid"
                        holds[side].append((row, "arm IK did not converge"))
                else:
                    status[side][row] = "held" if have else "invalid"
                    holds[side].append((row, "source invalid"))
                # The glove tracks independently of the controller, so a wrist dropout does not freeze the fingers.
                if self.hand_solver is not None and targets.hand_valid[side][row]:
                    last_hand = np.asarray(self.hand_solver(targets.landmarks[side][row], side), dtype=np.float64)
                angles[row, arm_idx], angles[row, hand_idx] = last_arm, last_hand
            if not have:
                raise EvidenceUnavailable(f"{side}: no row had a valid initial solution")
        objective = {s: "wrist pose" for s in SIDES}
        return SolveResult(angles, status, holds, self.name, self.version, self.hand_solver is not None, objective)


class IcSolver(DlsSolver):
    """The public Sharpa hand kinematics for the fingers, the NumPy arm solver for the wrists."""

    name = "ic"
    version = "4"

    def __init__(self, **options) -> None:
        """Resolve the optional hand dependency now so a missing install is reported before any episode runs."""
        from .sharpa import SharpaHandSolver

        self._hand = SharpaHandSolver()
        super().__init__(**options)

    def solve(self, targets: Targets, robot: RobotProfile) -> SolveResult:
        """Solve with fresh hand state, so one episode never warm-starts from another."""
        from .sharpa import SharpaHandSolver, ordered_for

        self._hand = SharpaHandSolver()
        self.hand_solver = ordered_for(self._hand, robot)
        result = super().solve(targets, robot)
        result.objective.update({s: "wrist pose; fingertip and joint positions" for s in SIDES})
        return result


SOLVERS: dict[str, Callable[..., Solver]] = {"dls": DlsSolver, "ic": IcSolver}


def make_solver(name: str, **options) -> Solver:
    """The backend registered under ``name``; raises ``ValidationError`` for an unknown name."""
    try:
        factory = SOLVERS[name]
    except KeyError:
        raise ValidationError(f"unknown solver {name!r}; choose one of {sorted(SOLVERS)}") from None
    return factory(**options)
