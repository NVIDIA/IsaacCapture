# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The inverse kinematics of the human program: APAI's, without random restarts.

Inverse kinematics (IK) goes from a pose of the gripper tip to joint values;
forward kinematics (FK) goes the other way. A jump is a solution far from the
joint values the solve started from, its seed. APAI is imported only when a
solver is built from one of its arm profiles.

A pose that has no solution lies out of reach. APAI's solve then gives the
joint values of its last iteration, which near the edge of reach can lie
anywhere, and one error for position and turn together: neither is used.
Solver.nearest goes one step from the seed toward such a pose on the arm
model's FK alone, as the `ik.reach` block of human.yaml rules. With its
wrist "second" the tip's position comes first: the joints are solved for the
tip's way, and then for the wrist's turn toward the hand's orientation where
that leaves the tip in place. The wrist joints are the last
ik.reach.wrist_joints of the arm. For the turn none of the other joints goes
further than the farthest of them goes for the tip's way: while the tip
stands, only the wrist joints turn the gripper. With "keep" one step is
solved for both, the wrist's turn weighed against the tip's way.
"""

from __future__ import annotations

import dataclasses
import math
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .types import WRIST_KEEP, IkStep, ReachSettings

# The margin APAI's Kinematics.ik keeps from the model's joint limits, rad.
IK_MARGIN_RAD = 0.025

# The src folder of an APAI checkout, as the other programs name it.
APAI_SRC_ENV = "AGENTIC_REMOTE_APAI_SRC"

# The joint step the Jacobian of Solver.nearest, the tip's motion per motion
# of each joint, is measured with on the FK, rad.
NEAR_PROBE_RAD = 1e-6
# How the problem text of Solver.nearest begins.
NO_NEARER = "no nearer pose"
# The first values of the `ik.reach` block.
FIRST_REACH = ReachSettings()


class Solver:
    """FK and IK on APAI's arm model, one solve per pose, seeded by the caller.

    kinematics is an APAI Kinematics: n, fk(), clamp() and ik().
    """

    def __init__(
        self,
        kinematics: Any,
        *,
        max_iter: int = 50,
        tol: float = 1e-4,
        max_jump_rad: float = 0.05,
        reach: ReachSettings = FIRST_REACH,
    ) -> None:
        self._kinematics = kinematics
        self.n_joints = int(kinematics.n)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.max_jump_rad = float(max_jump_rad)
        if reach.wrist_joints > self.n_joints:
            raise ValueError(
                f"ik.reach.wrist_joints must be at most the arm model's "
                f"{self.n_joints} joints, got {reach.wrist_joints}"
            )
        self.reach = reach

    @classmethod
    def from_apai(cls, arm: str, **settings: Any) -> Solver:
        """A solver on the kinematics of an APAI arm profile, such as "mock".

        settings are the keywords of Solver. An APAI that cannot be imported
        raises ImportError.
        """
        source = os.environ.get(APAI_SRC_ENV)
        if source and source not in sys.path:
            sys.path.insert(0, source)
        # The loader the Thor side uses, so both sides solve on one model.
        from ..robot_app.apai_backend import load_apai_profile

        return cls(load_apai_profile(arm).kinematics, **settings)

    def _joints(self, q: Sequence[float]) -> np.ndarray:
        values = np.asarray(q, dtype=np.float64).reshape(-1)
        if values.shape != (self.n_joints,):
            raise ValueError(
                f"the arm model has {self.n_joints} joints, got {values.size} values"
            )
        return values

    def fk(self, q: Sequence[float]) -> np.ndarray:
        """The 4x4 pose of the gripper tip at q, in the robot's base axes."""
        return np.array(self._kinematics.fk(self._joints(q)), dtype=np.float64)

    def inside(self, q: Sequence[float]) -> tuple[float, ...]:
        """q moved inside the margin the IK keeps from the joint limits.

        It is the nearest pose the IK can give: a solve from a pose on a joint
        stop, as the rest pose is, never comes back to that pose.
        """
        clamped = self._kinematics.clamp(self._joints(q), IK_MARGIN_RAD)
        return tuple(float(value) for value in clamped)

    def solve(
        self,
        base_T_ee: np.ndarray,  # noqa: N803
        q_seed: Sequence[float],
    ) -> IkStep:
        """Joint values for a pose of the gripper tip, starting from q_seed only.

        No joints come back from a solve that did not converge or that
        jumped; the problem says which.
        """
        seed = self._joints(q_seed)
        result = self._kinematics.ik(
            np.asarray(base_T_ee, dtype=np.float64),
            q_init=seed,
            retries=0,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        if not result.success:
            return IkStep(
                None,
                f"no IK solution (error {float(result.error):.3g} after "
                f"{int(result.iterations)} iterations)",
            )
        q = np.asarray(result.q, dtype=np.float64).reshape(-1)
        jumps = np.abs(q - seed)
        index = int(np.argmax(jumps))
        # Written so that a value that is not a number counts as a jump.
        if not jumps[index] <= self.max_jump_rad:
            return IkStep(
                None,
                f"IK jump of {float(jumps[index]):.3f} rad on joint index {index}, "
                f"the limit is {self.max_jump_rad:g}",
            )
        return IkStep(tuple(float(value) for value in q), "")

    def nearest(
        self,
        base_T_ee: np.ndarray,  # noqa: N803
        q_seed: Sequence[float],
        low: Sequence[float] | None = None,
        high: Sequence[float] | None = None,
        hand: np.ndarray | None = None,
        solved: bool = False,
    ) -> IkStep:
        """Joint values one step from q_seed toward a pose with no solution.

        One least-squares step on the FK, as nearest_step makes it under
        the solver's reach settings. No joint leaves the margin the IK
        keeps from the joint limits, nor low..high, rad, when given; one
        outside at q_seed goes no further out. No joint moves further than
        max_jump_rad. hand is the 3x3 orientation the wrist's give is
        measured from; None: that of base_T_ee. solved: the pose has a
        solution, one that is a jump, and every joint may turn the gripper
        toward it. No joints come back when no step brings the pose nearer.
        """
        seed = self._joints(q_seed)
        pose = np.asarray(base_T_ee, dtype=np.float64)
        bounds = self._kinematics.joint_limits
        floor = np.asarray(bounds[0], dtype=np.float64) + IK_MARGIN_RAD
        ceiling = np.asarray(bounds[1], dtype=np.float64) - IK_MARGIN_RAD
        if low is not None:
            floor = np.maximum(floor, self._joints(low))
        if high is not None:
            ceiling = np.minimum(ceiling, self._joints(high))
        reach = self.reach
        if solved:
            reach = dataclasses.replace(reach, wrist_joints=self.n_joints)
        step = nearest_step(
            self.fk, pose, seed, floor, ceiling, self.max_jump_rad, reach, hand
        )
        if step is None:
            return IkStep(None, f"{NO_NEARER} than the one of the last joint target")
        return IkStep(tuple(float(value) for value in step), "")


def nearest_step(
    fk: Callable[[Sequence[float]], np.ndarray],
    pose: np.ndarray,
    seed: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    most_rad: float,
    reach: ReachSettings = FIRST_REACH,
    hand: np.ndarray | None = None,
) -> np.ndarray | None:
    """The joint values of Solver.nearest on any FK; None: none is nearer.

    low and high bound each joint, rad; most_rad bounds the step of each.
    """
    at = fk(seed)
    gap = _gap(at, pose)
    jacobian = _jacobian(fk, at, seed)
    # A joint outside its bounds at the seed may come back; none goes out.
    bounds = (np.minimum(low - seed, 0.0), np.maximum(high - seed, 0.0))
    if reach.wrist == WRIST_KEEP:
        return _weighed(fk, pose, seed, gap, jacobian, bounds, most_rad, reach)
    toward = pose[:3, :3] if hand is None else np.asarray(hand, dtype=np.float64)
    given = _turned(at[:3, :3], toward)
    return _position_first(
        fk, pose, seed, gap, jacobian, bounds, most_rad, reach, toward, given
    )


def _weighed(
    fk: Callable[[Sequence[float]], np.ndarray],
    pose: np.ndarray,
    seed: np.ndarray,
    gap: np.ndarray,
    jacobian: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    most_rad: float,
    reach: ReachSettings,
) -> np.ndarray | None:
    """The step of WRIST_KEEP: one damped least-squares step for the whole pose.

    The tip's way weighs 1, the wrist's turn reach.turn_weight_m_per_rad.
    The joints come back only when the pose at them is nearer by
    reach.min_gain_m, with a turn weighed so, and their tip no further
    from the pose's position: the wrist's turn costs the tip nothing.
    """
    weights = np.array([1.0, 1.0, 1.0] + [reach.turn_weight_m_per_rad] * 3)
    gap = weights * gap
    step = _bounded_step(
        weights[:, None] * jacobian, gap, *bounds, reach.damping_m_per_rad
    )
    far = float(np.max(np.abs(step)))
    if not math.isfinite(far) or far == 0.0:
        return None
    if far > most_rad:
        step *= most_rad / far
    off, away = float(np.linalg.norm(gap)), float(np.linalg.norm(gap[:3]))
    for share in reach.step_shares:
        q = seed + share * step
        left = weights * _gap(fk(q), pose)
        nearer = float(np.linalg.norm(left)) <= off - reach.min_gain_m
        if nearer and float(np.linalg.norm(left[:3])) <= away + 1e-9:
            return q
    return None


def _position_first(
    fk: Callable[[Sequence[float]], np.ndarray],
    pose: np.ndarray,
    seed: np.ndarray,
    gap: np.ndarray,
    jacobian: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    most_rad: float,
    reach: ReachSettings,
    hand: np.ndarray,
    given: float,
) -> np.ndarray | None:
    """The step of WRIST_SECOND: the tip's way first, the wrist's turn second.

    The joints are solved for the tip's way, and then for the wrist's turn
    where that leaves the tip in place. For the turn a joint that is not
    one of the last reach.wrist_joints goes no further than the farthest of
    them goes for the tip's way: none of them moves for the gripper's angle
    alone. The joints come back only when the pose at them is nearer by
    reach.min_gain_m, 1 rad of turn counted as reach.wrist_cost_m_per_rad
    of the tip's way, so the wrist gives way for the tip. A step that is
    not nearer is tried again with the tip's way solved once more where it
    ends: a turn of the wrist moves the tip a little, by the curve of its
    way. given is how far the wrist at seed is turned from the 3x3
    orientation hand, rad. Where a step would take it further than
    reach.max_wrist_give_rad from hand, and further than given, the order
    is turned round: the wrist joints' turn first, the tip's way where that
    leaves the gripper's angle as it is.
    """
    weight, cost = reach.turn_weight_m_per_rad, reach.wrist_cost_m_per_rad
    low, high = bounds
    damping, heavier = reach.damping_m_per_rad, weight / cost
    way, turn = (jacobian[:3], gap[:3]), (weight * jacobian[3:], weight * gap[3:])
    most_given = max(reach.max_wrist_give_rad, given) + 1e-9
    off = float(np.linalg.norm(gap[:3])) + cost * float(np.linalg.norm(gap[3:]))
    # The joints that are not of the wrist.
    large = np.arange(len(seed)) < len(seed) - reach.wrist_joints

    def wrist_turn(done: np.ndarray) -> np.ndarray:
        """The joint step for the turn that the step `done` leaves, the tip held.

        A joint that is not of the wrist goes no further for it than the
        farthest of them goes in `done`.
        """
        most = float(np.max(np.abs(done[large]), initial=0.0))
        room_low = np.where(large, np.maximum(low - done, -most), low - done)
        room_high = np.where(large, np.minimum(high - done, most), high - done)
        return _held_step(*turn, way[0], done, room_low, room_high, damping, heavier)

    def taken(step: np.ndarray) -> tuple[np.ndarray | None, bool]:
        """The joints of the largest share of step that is nearer; None: none.

        With them, whether a share was nearer and took the wrist too far.
        """
        far = float(np.max(np.abs(step)))
        if not math.isfinite(far) or far == 0.0:
            return None, False
        if far > most_rad:
            step = step * (most_rad / far)
        gave = False
        for share in reach.step_shares:
            q = seed + share * step
            to = fk(q)
            left = _gap(to, pose)
            left_m = float(np.linalg.norm(left[:3]))
            if left_m + cost * float(np.linalg.norm(left[3:])) > off - reach.min_gain_m:
                continue
            if _turned(to[:3, :3], hand) <= most_given:
                return q, gave
            gave = True
        return None, gave

    step = _boxed_step(*way, low, high, damping)
    step = step + wrist_turn(step)
    q, gave = taken(step)
    if q is None and not gave:
        ends = seed + step
        at = fk(ends)
        again = _jacobian(fk, at, ends)[:3]
        left = _gap(at, pose)[:3]
        more = _boxed_step(again, left, low - step, high - step, damping)
        q, gave = taken(step + more)
    if q is None and gave:
        step = wrist_turn(np.zeros(len(seed)))
        step = step + _held_step(
            *way, turn[0], step, low - step, high - step, damping, heavier
        )
        q, _ = taken(step)
    return q


def _held_step(
    jacobian: np.ndarray,
    gap: np.ndarray,
    held: np.ndarray,
    done: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    damping: float,
    heavier: float,
) -> np.ndarray:
    """The joint step for what the step `done` leaves of gap, with `held` held.

    jacobian is that of gap, held that of what is not to move: moving it
    weighs heavier times as much as what is left of the gap. Each joint
    stays in low..high.
    """
    both = np.vstack([heavier * held, jacobian])
    left = np.concatenate([np.zeros(len(held)), gap - jacobian @ done])
    return _boxed_step(both, left, low, high, damping)


def _boxed_step(
    jacobian: np.ndarray,
    gap: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    damping: float,
) -> np.ndarray:
    """The damped least-squares joint step for gap, each joint in low..high.

    The step with the least |jacobian @ step - gap|^2 + damping^2 |step|^2
    of all inside the bounds, which hold 0. From 0 the step goes toward the
    least one of the joints not held; a joint that comes to a bound first is
    held there, and one that the gap pulls back inside is let go again.
    """
    count = jacobian.shape[1]
    curve = jacobian.T @ jacobian + damping**2 * np.eye(count)
    pull = jacobian.T @ gap
    step = np.zeros(count)
    held = np.zeros(count, dtype=bool)
    for _ in range(6 * count):
        free = ~held
        to = step.copy()
        if free.any():
            rest = pull[free] - curve[np.ix_(free, held)] @ step[held]
            to[free] = np.linalg.solve(curve[np.ix_(free, free)], rest)
        way = to - step
        share, stopped = 1.0, None
        for joint in np.nonzero(free)[0]:
            if to[joint] > high[joint]:
                part = (high[joint] - step[joint]) / way[joint]
            elif to[joint] < low[joint]:
                part = (low[joint] - step[joint]) / way[joint]
            else:
                continue
            if part < share:
                share, stopped = part, joint
        step = step + share * way
        if stopped is not None:
            step[stopped] = high[stopped] if way[stopped] > 0.0 else low[stopped]
            held[stopped] = True
            continue
        slope = curve @ step - pull
        inward = np.where(step <= low, -slope, slope)
        inward[free | (high <= low)] = 0.0
        back = int(np.argmax(inward))
        if inward[back] <= 1e-12:
            break
        held[back] = False
    return step


def _bounded_step(
    jacobian: np.ndarray,
    gap: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    damping: float,
) -> np.ndarray:
    """The damped least-squares joint step of WRIST_KEEP, each joint in low..high.

    A joint whose step would pass a bound is held at the bound, and the
    others are solved again for what is left of the gap.
    """
    step = np.zeros(jacobian.shape[1])
    free = np.ones(jacobian.shape[1], dtype=bool)
    damped = damping**2 * np.eye(jacobian.shape[0])
    while free.any():
        left = gap - jacobian[:, ~free] @ step[~free]
        part = jacobian[:, free]
        step[free] = part.T @ np.linalg.solve(part @ part.T + damped, left)
        over = free & ((step < low) | (step > high))
        if not over.any():
            break
        step[over] = np.clip(step[over], low[over], high[over])
        free &= ~over
    return step


def _jacobian(
    fk: Callable[[Sequence[float]], np.ndarray], at: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """The motion of the pose `at`, the FK's at q, per motion of each joint.

    Six rows as _gap gives them, m per rad and rad per rad.
    """
    jacobian = np.empty((6, len(q)))
    for joint in range(len(q)):
        probe = q.copy()
        probe[joint] += NEAR_PROBE_RAD
        jacobian[:, joint] = _gap(at, fk(probe)) / NEAR_PROBE_RAD
    return jacobian


def _turned(at: np.ndarray, to: np.ndarray) -> float:
    """The angle between two 3x3 orientations, rad."""
    cosine = 0.5 * (float(np.trace(to @ at.T)) - 1.0)
    return math.acos(min(1.0, max(-1.0, cosine)))


def _gap(at: np.ndarray, to: np.ndarray) -> np.ndarray:
    """The way from one 4x4 pose to another, in the base axes.

    The tip's way, m, then the turn as its axis times its angle, rad. A half
    turn has no shorter way round and counts as no turn.
    """
    turn = to[:3, :3] @ at[:3, :3].T
    twice = np.array(
        [turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]]
    )
    sine = 0.5 * float(np.linalg.norm(twice))
    cosine = 0.5 * (float(np.trace(turn)) - 1.0)
    if sine > 1e-9:
        twice = twice * (math.atan2(sine, cosine) / sine)
    return np.concatenate([to[:3, 3] - at[:3, 3], 0.5 * twice])
