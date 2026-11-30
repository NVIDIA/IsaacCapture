# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""human/ik.py: the solver of the human program on APAI's arm model.

Inverse kinematics (IK) goes from a pose of the gripper tip to joint values,
forward kinematics (FK) the other way. The seed is where a solve starts. The
rest pose is all zeros; there the second and third joint lie on their lower
stop. The inside pose of a pose is that pose moved inside the margin the IK
keeps from the joint limits. A pass is one period of the human program, 20 ms.
The tests need an APAI checkout (AGENTIC_REMOTE_APAI_SRC).
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import itertools
import math
import os
import re
import statistics
import sys
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import yaml
from isaaccapture_examples.agentic_remote.human import ik as ik_module
from isaaccapture_examples.agentic_remote.human.__main__ import load_human_settings
from isaaccapture_examples.agentic_remote.human.ik import (
    APAI_SRC_ENV,
    IK_MARGIN_RAD,
    NO_NEARER,
    Solver,
)
from isaaccapture_examples.agentic_remote.human.logic import (
    JOINT_BOX_MARGIN_RAD,
    JOINT_SPEED_SHARE,
    THOR_SPEED_MARGIN,
)
from isaaccapture_examples.agentic_remote.human.types import (
    MAX_AHEAD_TURN_RAD,
    WRIST_KEEP,
    WRIST_SECOND,
    IkSettings,
    IkStep,
    ReachSettings,
    RetargetSettings,
)
from repo_paths import repo_root

pytestmark = pytest.mark.apai

PASS_S = 0.02
REST = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
RAISED = (0.0, 1.2, 1.2, 0.0, 0.0, 0.0)
MID = (0.3, 0.8, 1.0, 0.2, -0.4, 0.1)
JUST_ABOVE_REST = (0.0, 0.15, 0.15, 0.0, 0.0, 0.0)
# A pose the solver reaches from RAISED only with a random restart.
ACROSS = (2.12, 1.82, 1.49, 0.95, -1.38, 1.26)
ARMS = ("mock", "rebot_rs")  # both use the model of the reBot RS arm

# The robot's base axes: x forward, y left, z up.
FORWARD = (1.0, 0.0, 0.0)
BACK = (-1.0, 0.0, 0.0)
LEFT = (0.0, 1.0, 0.0)
RIGHT = (0.0, -1.0, 0.0)
UP = (0.0, 0.0, 1.0)
DOWN = (0.0, 0.0, -1.0)
DIRECTIONS = (FORWARD, BACK, LEFT, RIGHT, UP, DOWN)

NO_SOLUTION = re.compile(r"no IK solution \(error \S+ after 50 iterations\)")


@functools.cache
def kinematics_of(arm: str) -> Any:
    """APAI's Kinematics of an arm profile, loaded once."""
    from isaaccapture_examples.agentic_remote.robot_app.apai_backend import (
        load_apai_profile,
    )

    return load_apai_profile(arm).kinematics


@pytest.fixture
def kinematics() -> Any:
    return kinematics_of("mock")


@pytest.fixture
def solver(kinematics: Any) -> Solver:
    return Solver(kinematics)


class Recording:
    """A kinematics that notes the keywords of every ik() call."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def ik(self, target: np.ndarray, **keywords: Any) -> Any:
        self.calls.append(keywords)
        return self._inner.ik(target, **keywords)


def turn(axis: Sequence[float], angle: float) -> np.ndarray:
    """The 3x3 rotation by angle, in rad, about a unit axis."""
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def moved(
    pose: np.ndarray,
    direction: Sequence[float],
    distance: float,
    axis: Sequence[float] | None = None,
    angle: float = 0.0,
) -> np.ndarray:
    """The pose shifted along a base axis and turned about a base axis."""
    target = pose.copy()
    target[:3, 3] += distance * np.asarray(direction)
    if axis is not None:
        target[:3, :3] = turn(axis, angle) @ pose[:3, :3]
    return target


def pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How far two poses are apart: metres, and rad of rotation."""
    cos = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return (
        float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
        math.acos(max(-1.0, min(1.0, cos))),
    )


def step_of(q: Sequence[float], seed: Sequence[float]) -> float:
    """The largest joint difference, rad."""
    return max(abs(a - b) for a, b in zip(q, seed))


def lift(solver: Solver, passes: int, per_pass_m: float) -> list[IkStep]:
    """Raise the target from the inside pose of rest; the seed is the last solution."""
    q = solver.inside(REST)
    start = solver.fk(q)
    steps = []
    for i in range(1, passes + 1):
        step = solver.solve(moved(start, UP, per_pass_m * i), q)
        steps.append(step)
        if step.q is not None:
            q = step.q
    return steps


# The solver on APAI's mock profile


def test_from_apai_builds_the_solver_on_the_profiles_kinematics(monkeypatch):
    source = os.environ[APAI_SRC_ENV]
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != source])
    solver = Solver.from_apai("mock", max_iter=7, tol=1e-3, max_jump_rad=0.2)
    assert sys.path[0] == source  # as the robot app puts it there
    assert (solver.max_iter, solver.tol, solver.max_jump_rad) == (7, 1e-3, 0.2)
    assert solver.n_joints == 6
    np.testing.assert_array_equal(solver.fk(MID), kinematics_of("mock").fk(MID))

    shipped = IkSettings()
    default = Solver.from_apai(shipped.apai_arm)
    assert (default.max_iter, default.tol, default.max_jump_rad) == (
        shipped.max_iter,
        shipped.tol,
        shipped.max_jump_rad,
    )


def test_fk_gives_the_pose_of_the_gripper_tip_in_the_base_axes(solver):
    pose = solver.fk(REST)
    assert pose.shape == (4, 4) and pose.dtype == np.float64
    np.testing.assert_array_equal(pose[3], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-12)
    # At rest the gripper tip is in front of the base and above it.
    assert 0.25 < pose[0, 3] < 0.35 and abs(pose[1, 3]) < 1e-6 and pose[2, 3] > 0.15
    # A positive turn of the first joint swings the tip to the right, -y.
    swung = solver.fk((0.3, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert -0.10 < swung[1, 3] < -0.08
    assert swung[2, 3] == pytest.approx(pose[2, 3], abs=1e-9)


@pytest.mark.parametrize("q", [RAISED, MID, JUST_ABOVE_REST])
def test_fk_then_ik_gives_the_pose_back(solver, q):
    target = solver.fk(q)
    # Seeded 0.02 rad away on every joint, alternately above and below.
    seed = [value + 0.02 * (-1) ** i for i, value in enumerate(q)]
    step = solver.solve(target, seed)
    assert step.problem == ""
    assert isinstance(step.q, tuple) and len(step.q) == solver.n_joints
    assert all(type(value) is float for value in step.q)
    metres, rad = pose_error(solver.fk(step.q), target)
    assert metres < 1e-4 and rad < 1e-4  # the solver's tolerance
    assert step_of(step.q, q) < 2e-3


@pytest.mark.parametrize("start", [RAISED, MID])
def test_a_small_step_of_the_target_is_a_small_step_of_the_joints(solver, start):
    pose = solver.fk(start)
    for direction in DIRECTIONS:
        target = moved(pose, direction, 0.002)
        step = solver.solve(target, start)
        assert step.problem == "", direction
        assert 1e-3 < step_of(step.q, start) < 0.02, direction
        metres, rad = pose_error(solver.fk(step.q), target)
        assert metres < 1e-4 and rad < 1e-4, direction


def test_inside_moves_a_pose_off_the_joint_stops_by_the_iks_margin(kinematics, solver):
    # The margin is the one APAI's IK keeps by default.
    margin = inspect.signature(type(kinematics).ik).parameters["limit_margin"]
    assert margin.default == IK_MARGIN_RAD == 0.025

    assert solver.inside(REST) == (0.0, 0.025, 0.025, 0.0, 0.0, 0.0)
    assert solver.inside(RAISED) == RAISED
    low, high = kinematics.joint_limits
    assert solver.inside(high) == pytest.approx(tuple(np.asarray(high) - 0.025))
    assert solver.inside(low) == pytest.approx(tuple(np.asarray(low) + 0.025))
    inside = solver.inside(np.asarray(REST))
    assert isinstance(inside, tuple) and all(type(value) is float for value in inside)


def test_a_pose_with_another_number_of_joints_is_refused(solver):
    with pytest.raises(ValueError, match="6 joints, got 5 values"):
        solver.fk(REST[:5])
    with pytest.raises(ValueError, match="6 joints, got 7 values"):
        solver.inside((*REST, 0.0))
    with pytest.raises(ValueError, match="6 joints, got 5 values"):
        solver.solve(solver.fk(RAISED), RAISED[:5])


# The two refusals


def test_a_target_out_of_reach_has_no_solution_and_gives_no_joints(solver):
    target = moved(solver.fk(RAISED), FORWARD, 2.0)
    step = solver.solve(target, RAISED)
    assert step.q is None
    assert NO_SOLUTION.fullmatch(step.problem), step.problem


def test_a_jump_is_refused_and_gives_no_joints(kinematics, solver):
    # A pose the arm reaches by turning its first joint by 0.1 rad.
    target = solver.fk((0.1, *RAISED[1:]))
    step = solver.solve(target, RAISED)
    assert step.q is None
    assert step.problem == "IK jump of 0.100 rad on joint index 0, the limit is 0.05"

    # The same solve is taken where the limit allows it.
    wide = Solver(kinematics, max_jump_rad=0.2).solve(target, RAISED)
    assert wide.problem == ""
    assert wide.q == pytest.approx((0.1, *RAISED[1:]), abs=1e-3)
    # A step right at the limit is no jump.
    near = solver.solve(solver.fk((0.049, *RAISED[1:])), RAISED)
    assert near.problem == "" and step_of(near.q, RAISED) <= 0.05


def test_no_random_restart_is_used(kinematics):
    recording = Recording(kinematics)
    solver = Solver(recording)
    target = kinematics.fk(np.asarray(ACROSS))

    # APAI's own default finds the pose with one of its four random restarts.
    restarted = kinematics.ik(target, q_init=np.asarray(RAISED), max_iter=50, tol=1e-4)
    assert restarted.success
    # The solver starts from the seed and from nothing else.
    step = solver.solve(target, RAISED)
    assert step.q is None
    assert NO_SOLUTION.fullmatch(step.problem), step.problem

    (call,) = recording.calls
    assert call["retries"] == 0
    assert (call["max_iter"], call["tol"]) == (50, 1e-4)
    np.testing.assert_array_equal(call["q_init"], RAISED)

    other = Solver(recording, max_iter=7, tol=1e-3)
    other.solve(target, MID)
    assert recording.calls[-1]["retries"] == 0
    assert (recording.calls[-1]["max_iter"], recording.calls[-1]["tol"]) == (7, 1e-3)
    np.testing.assert_array_equal(recording.calls[-1]["q_init"], MID)


# The rest pose


def test_the_rest_pose_has_no_solution_and_its_inside_pose_has(solver):
    # The second and third joint lie on their stop, inside the IK's margin.
    step = solver.solve(solver.fk(REST), REST)
    assert step.q is None
    assert NO_SOLUTION.fullmatch(step.problem), step.problem

    inside = solver.inside(REST)
    again = solver.solve(solver.fk(inside), inside)
    assert again.problem == "" and again.q == inside
    # The inside pose is some millimetres from rest at the gripper tip, and a
    # step the jump limit allows.
    metres, _ = pose_error(solver.fk(inside), solver.fk(REST))
    assert 0.004 < metres < 0.008
    assert step_of(inside, REST) == IK_MARGIN_RAD < IkSettings().max_jump_rad


@pytest.mark.parametrize("arm", ARMS)
def test_a_lift_from_the_rest_pose_solves_on_every_pass(arm):
    kinematics = kinematics_of(arm)
    solver = Solver(kinematics)
    steps = lift(solver, 200, 0.0005)
    assert [step.problem for step in steps if step.problem] == []

    low, high = (np.asarray(limit) for limit in kinematics.joint_limits)
    start = solver.fk(solver.inside(REST))
    q = solver.inside(REST)
    for i, step in enumerate(steps, start=1):
        assert step_of(step.q, q) < 0.01, i  # far below the jump limit
        metres, rad = pose_error(solver.fk(step.q), moved(start, UP, 0.0005 * i))
        assert metres < 1e-4 and rad < 1e-4, i
        # Every solution keeps the IK's margin from the joint limits.
        values = np.asarray(step.q)
        assert np.all(values >= low + IK_MARGIN_RAD - 1e-12), i
        assert np.all(values <= high - IK_MARGIN_RAD + 1e-12), i
        q = step.q
    assert solver.fk(q)[2, 3] - start[2, 3] == pytest.approx(0.10, abs=1e-4)


@pytest.mark.parametrize("arm", ARMS)
def test_at_the_rest_pose_forward_back_and_down_have_no_solution(arm):
    solver = Solver(kinematics_of(arm))
    inside = solver.inside(REST)
    start = solver.fk(inside)
    for direction in (FORWARD, BACK, DOWN):
        step = solver.solve(moved(start, direction, 0.002), inside)
        assert step.q is None, direction
        assert NO_SOLUTION.fullmatch(step.problem), (direction, step.problem)
    # Up has one: from rest, lift the gripper first.
    assert solver.solve(moved(start, UP, 0.002), inside).problem == ""


# The rate limiter's speeds against the jump limit


def test_a_pass_at_both_limiter_speeds_is_not_a_jump(solver):
    speeds = RetargetSettings()
    metres = speeds.max_linear_velocity * PASS_S  # 2 mm
    rad = speeds.max_angular_velocity * PASS_S  # 0.008 rad
    assert (metres, rad) == pytest.approx((0.002, 0.008))
    limit = IkSettings().max_jump_rad
    assert solver.max_jump_rad == limit

    above_rest = lift(solver, 200, 0.0005)[-1].q  # 10 cm above rest
    for start in (RAISED, above_rest):
        pose = solver.fk(start)
        for direction, axis in itertools.product(DIRECTIONS, DIRECTIONS):
            step = solver.solve(moved(pose, direction, metres, axis, rad), start)
            assert step.problem == "", (start, direction, axis)
            assert step_of(step.q, start) < limit, (start, direction, axis)

    # At the inside pose of rest two joints are near their stops: such a pass
    # has a solution under the limit or none, and is never a jump.
    inside = solver.inside(REST)
    pose = solver.fk(inside)
    for direction, axis in itertools.product(DIRECTIONS, DIRECTIONS):
        step = solver.solve(moved(pose, direction, metres, axis, rad), inside)
        if step.q is None:
            assert NO_SOLUTION.fullmatch(step.problem), (direction, axis, step.problem)
        else:
            assert step_of(step.q, inside) < limit, (direction, axis)
    # A lift at the limiter's full linear speed has a solution.
    lifted = solver.solve(moved(pose, UP, metres), inside)
    assert lifted.problem == "" and step_of(lifted.q, inside) < limit


def joint_speed_per_hand_speed(
    solver: Solver, q: Sequence[float]
) -> tuple[float, float]:
    """The largest joint speed, rad/s, for 1 m/s and for 1 rad/s at the gripper tip.

    From the pseudo-inverse of the arm's Jacobian at q, over 4000 directions.
    The Jacobian is taken from differences of fk(), not from the IK.
    """
    q = np.asarray(q, dtype=np.float64)
    pose = solver.fk(q)
    columns = []
    for i in range(solver.n_joints):
        nudged = q.copy()
        nudged[i] += 1e-6
        other = solver.fk(nudged)
        spin = other[:3, :3] @ pose[:3, :3].T
        angular = (
            spin[2, 1] - spin[1, 2],
            spin[0, 2] - spin[2, 0],
            spin[1, 0] - spin[0, 1],
        )
        columns.append(
            np.concatenate([other[:3, 3] - pose[:3, 3], np.asarray(angular) / 2]) / 1e-6
        )
    inverse = np.linalg.pinv(np.array(columns).T)
    directions = np.random.default_rng(1).normal(size=(4000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return (
        float(np.max(np.abs(inverse[:, :3] @ directions.T))),
        float(np.max(np.abs(inverse[:, 3:] @ directions.T))),
    )


def test_the_solve_time_and_the_joint_speed_per_hand_speed_are_printed(solver):
    def timed(target: np.ndarray, seed: Sequence[float], count: int) -> list[float]:
        times = []
        for _ in range(count):
            began = time.perf_counter()
            solver.solve(target, seed)
            times.append((time.perf_counter() - began) * 1e3)
        return times

    near = moved(solver.fk(RAISED), UP, 0.002)
    far = moved(solver.fk(RAISED), FORWARD, 2.0)
    assert solver.solve(near, RAISED).problem == ""
    assert solver.solve(far, RAISED).q is None
    print()
    for name, target, count in (
        ("a solve that converges", near, 200),
        ("a solve that fails", far, 50),
    ):
        times = timed(target, RAISED, count)
        slow = [value for value in times if value > 5.0]
        print(
            f"{name}: middle {statistics.median(times):.3f} ms, longest "
            f"{max(times):.3f} ms; above 5 ms: {len(slow)} of {count}"
        )

    speeds, limit = RetargetSettings(), IkSettings().max_jump_rad
    poses = {
        "raised": RAISED,
        "mid": MID,
        "just above rest": JUST_ABOVE_REST,
        "10 cm above rest": lift(solver, 200, 0.0005)[-1].q,
        "the inside pose of rest": solver.inside(REST),
    }
    per_pass = {}
    for name, q in poses.items():
        linear, angular = joint_speed_per_hand_speed(solver, q)
        per_pass[name] = (
            speeds.max_linear_velocity * linear + speeds.max_angular_velocity * angular
        ) * PASS_S
        side = "under" if per_pass[name] < limit else "ABOVE"
        print(
            f"{name}: {linear:.2f} rad/s per m/s, {angular:.2f} rad/s per rad/s; "
            f"at both limiter speeds {per_pass[name]:.4f} rad per pass "
            f"({side} the jump limit {limit:g})"
        )
    # At these poses the shipped limiter speeds stay under the jump limit, in
    # every direction. Raising a speed needs the jump limit raised with it.
    for name in ("raised", "mid", "just above rest", "10 cm above rest"):
        assert per_pass[name] < limit, name


# The nearest pose. A pose with no solution lies out of reach: Solver.nearest
# goes one step from the seed toward it on the arm model's FK, as the
# ik.reach block rules. The rig's values are read from its two files: one
# pass of the hand speed limit of the tip, one pass of the joint target at
# its speed limit, the jump limit, and the joint box of a person.

STRETCHED = (0.0, 1.5, 0.6, 0.0, 0.3, 0.0)  # the arm reaching forward, low
FOLDED = (0.0, 0.3, 0.3, 0.0, 0.0, 0.0)  # the tip near the arm's base
CONFIGS = repo_root() / "examples" / "agentic_remote" / "configs"
RIG = load_human_settings(CONFIGS / "human_rebot.yaml")
RIG_PERSON = yaml.safe_load(
    (CONFIGS / "robot_app_rebot.yaml").read_text(encoding="utf-8")
)["limits"]["human"]
RIG_HAND_STEP_M = RIG.retarget.max_linear_velocity * PASS_S
RIG_JOINT_STEP_RAD = (
    JOINT_SPEED_SHARE * THOR_SPEED_MARGIN * RIG_PERSON["max_joint_speed"] * PASS_S
)
RIG_JUMP_RAD = RIG.ik.max_jump_rad
REACH = RIG.ik.reach
# Where the joint target of a person stops on the rig, rad.
PERSON_LOW = np.array(RIG_PERSON["joint_min"]) + JOINT_BOX_MARGIN_RAD
PERSON_HIGH = np.array(RIG_PERSON["joint_max"]) - JOINT_BOX_MARGIN_RAD
# The gap to the nearest point the arm reaches by position alone that counts
# as having come as far as the arm can, m.
AS_FAR_M = 0.02


def rig_solver_with(**reach: Any) -> Solver:
    """The rig's solver; reach replaces keys of the rig's ik.reach block."""
    rules = dataclasses.replace(REACH, **reach)
    kinematics = kinematics_of(RIG.ik.apai_arm)
    return Solver(kinematics, max_jump_rad=RIG_JUMP_RAD, reach=rules)


@pytest.fixture
def rig_solver() -> Solver:
    return rig_solver_with()


def test_the_rigs_file_puts_the_tips_position_first_and_names_what_it_tunes():
    assert RIG.ik.apai_arm == "rebot_rs" and REACH.wrist == WRIST_SECOND
    assert rig_solver_with().reach is not REACH and rig_solver_with().reach == REACH
    # A wrist that gave way as far as a hand may be turned ahead of the arm
    # would end the engagement; its turn counts for less than the tip's way.
    assert 0.0 < REACH.max_wrist_give_rad < MAX_AHEAD_TURN_RAD
    assert 0.0 < REACH.wrist_cost_m_per_rad < REACH.turn_weight_m_per_rad
    # One pass of the joint target is no jump.
    assert RIG_JOINT_STEP_RAD < RIG_JUMP_RAD
    # The wrist is a part of the arm, and the rest rule has its two bounds.
    assert 1 <= REACH.wrist_joints < rig_solver_with().n_joints
    assert REACH.rest_within_s > 0.0 and REACH.rest_joint_way_rad > 0.0


def follow(
    solver: Solver,
    q: Sequence[float],
    goal: np.ndarray,
    passes: int,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Go toward goal from q pass by pass; how each pass went, and the joints after it.

    Each pass asks for the pose at most one pass of the hand speed limit
    from the tip toward goal: "solved" when it has a solution, else
    "nearest" when the solver's nearest pose is taken, else "stands". The
    joints move by one pass of the joint speed limit at most: with the
    wrist "keep" the step is cut to it, else the nearest pose is asked for
    inside it, as the human program asks, and as one that has a solution
    when the solve was a jump. low and high bound the joints.
    """
    q = np.array(q, dtype=float)
    floor = np.full(len(q), -math.inf) if low is None else np.asarray(low)
    ceiling = np.full(len(q), math.inf) if high is None else np.asarray(high)
    keep = solver.reach.wrist == WRIST_KEEP
    out = []
    for _ in range(passes):
        at = solver.fk(q)
        pose = goal.copy()
        way = goal[:3, 3] - at[:3, 3]
        far = float(np.linalg.norm(way))
        if far > RIG_HAND_STEP_M:
            pose[:3, 3] = at[:3, 3] + way * (RIG_HAND_STEP_M / far)
        solved, how = solver.solve(pose, q), "solved"
        inside = solved.q is not None and bool(
            np.all(solved.q >= floor) and np.all(solved.q <= ceiling)
        )
        if not inside and keep:
            solved, how = solver.nearest(pose, q, floor, ceiling), "nearest"
        elif not inside:
            bounds = (
                np.maximum(floor, q - RIG_JOINT_STEP_RAD),
                np.minimum(ceiling, q + RIG_JOINT_STEP_RAD),
            )
            jump = solved.problem.startswith("IK jump")
            solved, how = solver.nearest(pose, q, *bounds, solved=jump), "nearest"
        if solved.q is None:
            how = "stands"
        else:
            step = np.array(solved.q) - q
            most = float(np.abs(step).max())
            q = q + step * min(1.0, RIG_JOINT_STEP_RAD / max(most, 1e-12))
        out.append((how, q))
    return out


def by_position_alone(
    solver: Solver,
    point: Sequence[float],
    seed: Sequence[float],
    low: np.ndarray,
    high: np.ndarray,
) -> float:
    """How near the tip comes to point by its position alone, from seed, m.

    The yardstick of "as far as the arm can": damped least squares on the
    three position rows only, the joints inside low..high, the best of 400
    steps. It knows nothing of the wrist's orientation.
    """
    q = np.clip(np.array(seed, dtype=float), low, high)
    target = np.array(point, dtype=float)
    best = float(np.linalg.norm(solver.fk(q)[:3, 3] - target))
    for _ in range(400):
        at = solver.fk(q)[:3, 3]
        gap = target - at
        jacobian = np.zeros((3, len(q)))
        for joint in range(len(q)):
            probe = q.copy()
            probe[joint] += 1e-5
            jacobian[:, joint] = (solver.fk(probe)[:3, 3] - at) / 1e-5
        # A joint on a bound that the step pushes outward takes no part.
        pull = jacobian.T @ gap
        free = ~(((q <= low + 1e-9) & (pull < 0)) | ((q >= high - 1e-9) & (pull > 0)))
        part = jacobian[:, free]
        step = np.zeros(len(q))
        step[free] = part.T @ np.linalg.solve(part @ part.T + 1e-4 * np.eye(3), gap)
        scale = min(1.0, 0.05 / max(1e-12, float(np.abs(step).max())))
        q = np.clip(q + scale * step, low, high)
        best = min(best, float(np.linalg.norm(solver.fk(q)[:3, 3] - target)))
    return best


def tip_off(solver: Solver, q: Sequence[float], goal: np.ndarray) -> float:
    """How far the tip at q is from the position of goal, m."""
    return float(np.linalg.norm(goal[:3, 3] - solver.fk(q)[:3, 3]))


POSES = {"stretched": STRETCHED, "ready": RAISED, "folded": FOLDED}
# Where the hand goes beyond the reach, and where it then goes sideways, in
# the robot's base axes.
BEYOND = {
    "forward": (FORWARD, LEFT),
    "up": (UP, LEFT),
    "left": (LEFT, UP),
    "forward and left": ((0.7071, 0.7071, 0.0), UP),
    "forward and up": ((0.7071, 0.0, 0.7071), LEFT),
    "right and up": ((0.0, -0.7071, 0.7071), FORWARD),
}


@pytest.mark.parametrize("metres", [0.30, 0.45])
@pytest.mark.parametrize("way", list(BEYOND))
@pytest.mark.parametrize("pose", list(POSES))
def test_beyond_the_reach_the_tip_comes_as_far_as_the_arm_reaches_by_position_alone(
    rig_solver, kinematics, pose, way, metres
):
    out, side = BEYOND[way]
    start = rig_solver.inside(POSES[pose])
    home = rig_solver.fk(start)
    cost, cap = REACH.wrist_cost_m_per_rad, REACH.max_wrist_give_rad
    box = (PERSON_LOW, PERSON_HIGH)

    # The hand goes out, with the orientation it has.
    goal = moved(home, out, metres)
    passes = follow(rig_solver, start, goal, 250, *box)
    assert passes[-1][0] in ("stands", "solved")
    np.testing.assert_array_equal(passes[-1][1], passes[-20][1])  # it stands
    at = passes[-1][1]
    reached = by_position_alone(rig_solver, goal[:3, 3], at, *box)
    assert tip_off(rig_solver, at, goal) <= reached + AS_FAR_M
    # The hand goes 15 cm sideways, still out there: the tip goes along.
    aside = moved(goal, side, 0.15)
    more = follow(rig_solver, at, aside, 250, *box)
    np.testing.assert_array_equal(more[-1][1], more[-20][1])
    along = more[-1][1]
    reached_aside = by_position_alone(rig_solver, aside[:3, 3], along, *box)
    assert tip_off(rig_solver, along, aside) <= reached_aside + AS_FAR_M

    # On every pass: no joint faster than its limit, none outside the joint
    # box of a person or the margin the IK keeps, and the tip no further
    # from the hand's point than before but for what the wrist's turn toward
    # the hand is worth.
    limits = kinematics.joint_limits
    for run, to in ((passes, goal), (more, aside)):
        qs = np.array([start if run is passes else at] + [q for _, q in run])
        assert np.abs(np.diff(qs, axis=0)).max() <= RIG_JOINT_STEP_RAD + 1e-12
        assert np.all(qs >= np.maximum(PERSON_LOW, limits[0] + IK_MARGIN_RAD) - 1e-12)
        assert np.all(qs <= np.minimum(PERSON_HIGH, limits[1] - IK_MARGIN_RAD) + 1e-12)
        off = np.array([tip_off(rig_solver, q, to) for q in qs])
        turned = np.array([pose_error(rig_solver.fk(q), to)[1] for q in qs])
        gained = np.maximum(0.0, -np.diff(turned))
        near = np.array([how == "nearest" for how, _ in run])
        assert np.all(np.diff(off)[near] <= cost * gained[near] + 1e-9)
        # The wrist gave way by no more than the rule allows.
        assert turned.max() <= cap + 1e-6

    # The hand comes back into reach, 5 cm to the side of where it began:
    # the arm is at its pose again, with its orientation.
    back = follow(rig_solver, along, moved(home, side, 0.05), 300, *box)
    assert back[-1][0] == "solved"
    metres_off, rad_off = pose_error(
        rig_solver.fk(back[-1][1]), moved(home, side, 0.05)
    )
    assert metres_off < 2e-3 and rad_off < 2e-3
    print(
        f"\n{pose}, {way}, {100 * metres:.0f} cm: {1000 * tip_off(rig_solver, at, goal):.1f}"
        f" mm from the hand's point ({1000 * reached:.1f} by position alone), aside "
        f"{1000 * tip_off(rig_solver, along, aside):.1f} ({1000 * reached_aside:.1f}); "
        f"the wrist gave way by {pose_error(rig_solver.fk(at), goal)[1]:.2f} rad"
    )


FAR_BEYOND = [(0.5, 0.3, 0.0), (0.5, 0.0, 0.3), (0.5, 0.0, 0.0), (0.0, 0.0, 0.9)]
FAR_IDS = ["forward and left", "forward and up", "forward", "up"]


@pytest.mark.parametrize("beyond", FAR_BEYOND, ids=FAR_IDS)
def test_with_the_wrist_kept_the_nearest_pose_takes_the_tip_on_and_the_arm_stands_short(
    kinematics, beyond
):
    keep = rig_solver_with(wrist=WRIST_KEEP)
    start = keep.inside(STRETCHED)
    goal = moved(keep.fk(start), beyond, 1.0)
    passes = follow(keep, start, goal, 400)
    hows = [how for how, _ in passes]
    # First the poses on the way have solutions; from the edge of reach on
    # the nearest pose is taken; then nothing is nearer and the arm stands.
    first_near, first_stand = hows.index("nearest"), hows.index("stands")
    assert set(hows[:first_near]) == {"solved"} and first_near > 10
    assert set(hows[first_near:first_stand]) == {"nearest"}
    assert set(hows[first_stand:]) == {"stands"} and first_stand - first_near > 10
    np.testing.assert_array_equal(passes[-1][1], passes[first_stand][1])
    # The tip never went back from the hand: every pass that moved brought
    # it nearer, and the nearest poses took it at least 3 cm further than
    # the solves had.
    off = [tip_off(keep, q, goal) for _, q in passes]
    assert np.all(np.diff(off[:first_stand]) < 0.0)
    assert off[first_near - 1] - off[-1] > 0.03
    # The wrist stayed within 0.3 rad of the hand's orientation.
    assert pose_error(keep.fk(passes[-1][1]), goal)[1] < 0.3
    # No joint left the margin the IK keeps from the joint limits.
    low, high = kinematics.joint_limits
    for _, q in passes:
        assert np.all(q >= low + IK_MARGIN_RAD - 1e-12)
        assert np.all(q <= high - IK_MARGIN_RAD + 1e-12)
    # With the tip's position first the arm comes nearer the hand's point,
    # and the wrist gives way further for it.
    second = follow(rig_solver_with(), start, goal, 400)
    assert tip_off(keep, second[-1][1], goal) < off[-1] - 0.02
    gave = pose_error(keep.fk(second[-1][1]), goal)[1]
    assert 0.3 < gave <= REACH.max_wrist_give_rad + 1e-6
    print(
        f"\n{beyond}: kept, {100 * (off[first_near - 1] - off[-1]):.1f} cm by the "
        f"nearest pose, the wrist {pose_error(keep.fk(passes[-1][1]), goal)[1]:.2f} rad "
        f"off; position first, {100 * (off[-1] - tip_off(keep, second[-1][1], goal)):.1f}"
        f" cm nearer, the wrist {gave:.2f} rad off"
    )


def test_the_wrist_gives_way_no_further_than_the_rule_allows():
    start = rig_solver_with().inside(RAISED)
    goal = moved(rig_solver_with().fk(start), UP, 0.45)
    offs = {}
    for cap in (0.5 * REACH.max_wrist_give_rad, 0.2 * REACH.max_wrist_give_rad):
        solver = rig_solver_with(max_wrist_give_rad=cap)
        passes = follow(solver, start, goal, 300, PERSON_LOW, PERSON_HIGH)
        np.testing.assert_array_equal(passes[-1][1], passes[-20][1])
        gave = [pose_error(solver.fk(q), goal)[1] for _, q in passes]
        # It came to the bound and stayed there: the tip goes no further.
        assert max(gave) == pytest.approx(cap, abs=2e-3) and max(gave) <= cap + 1e-6
        offs[cap] = tip_off(solver, passes[-1][1], goal)
    # The less the wrist may give way, the shorter the tip stops.
    free = follow(rig_solver_with(), start, goal, 300, PERSON_LOW, PERSON_HIGH)
    reached = tip_off(rig_solver_with(), free[-1][1], goal)
    small, smaller = sorted(offs, reverse=True)
    assert reached + 0.01 < offs[small] + 0.01 < offs[smaller]


def test_a_hand_that_comes_back_into_reach_is_solved_for_again(rig_solver):
    start = rig_solver.inside(STRETCHED)
    home = rig_solver.fk(start)
    out = follow(rig_solver, start, moved(home, (0.5, 0.3, 0.0), 1.0), 150)
    assert out[-1][0] == "stands"
    back = follow(rig_solver, out[-1][1], moved(home, LEFT, 0.05), 200)
    assert back[-1][0] == "solved"
    # The arm is at the hand's pose again, with the hand's orientation.
    metres, rad = pose_error(rig_solver.fk(back[-1][1]), moved(home, LEFT, 0.05))
    assert metres < 1e-3 and rad < 1e-3


@pytest.mark.parametrize("wrist", [WRIST_SECOND, WRIST_KEEP])
def test_the_nearest_pose_of_a_pose_in_reach_is_nearly_that_pose(wrist):
    solver = rig_solver_with(wrist=wrist)
    for q in (RAISED, MID):
        for direction in DIRECTIONS:
            pose = moved(solver.fk(q), direction, 0.005)
            # Asked for as a pose that has a solution: every joint may turn
            # the gripper.
            near = solver.nearest(pose, q, solved=True)
            assert near.problem == ""
            metres, rad = pose_error(solver.fk(near.q), pose)
            assert metres < 0.0005 and rad < 0.005
            assert step_of(near.q, q) <= RIG_JUMP_RAD
            # As one that has none: the tip is there all the same, and the
            # gripper's angle nearly.
            edge = solver.nearest(pose, q)
            metres, rad = pose_error(solver.fk(edge.q), pose)
            assert metres < 0.0005 and rad < 0.01
            assert step_of(edge.q, q) <= RIG_JUMP_RAD


@pytest.mark.parametrize("wrist", [WRIST_SECOND, WRIST_KEEP])
def test_no_nearest_pose_where_nothing_is_nearer(wrist):
    solver = rig_solver_with(wrist=wrist)
    none = solver.nearest(solver.fk(RAISED), RAISED)
    assert none.q is None and none.problem.startswith(NO_NEARER)
    assert none.problem == "no nearer pose than the one of the last joint target"


def test_with_the_wrist_kept_its_turn_costs_the_tip_nothing():
    # A pose at the tip's own position, turned by 0.2 rad: a turn of the
    # wrist alone would move the tip off it, so no joints come back.
    keep = rig_solver_with(wrist=WRIST_KEEP)
    for q in (RAISED, MID):
        turned = moved(keep.fk(q), UP, 0.0, axis=UP, angle=0.2)
        none = keep.nearest(turned, q)
        assert none.q is None and none.problem.startswith(NO_NEARER)


def turned_toward(
    solver: Solver, turned: np.ndarray, solved: bool = False
) -> tuple[np.ndarray, int]:
    """The joints after up to 40 nearest poses toward `turned` from MID, and how many.

    Each inside one pass of the joint speed limit. Every one brought the
    gripper's angle nearer and cost the tip no more than that is worth.
    """
    cost = solver.reach.wrist_cost_m_per_rad
    q, steps = np.array(MID), 0
    for _ in range(40):
        bounds = (q - RIG_JOINT_STEP_RAD, q + RIG_JOINT_STEP_RAD)
        near = solver.nearest(turned, q, *bounds, solved=solved)
        if near.q is None:
            break
        before, after = solver.fk(q), solver.fk(near.q)
        gained = pose_error(before, turned)[1] - pose_error(after, turned)[1]
        lost = pose_error(after, turned)[0] - pose_error(before, turned)[0]
        assert gained > 0.0 and lost <= cost * gained
        q, steps = np.array(near.q), steps + 1
    return q, steps


def test_the_wrists_turn_toward_the_hand_costs_the_tip_no_more_than_it_is_worth(
    rig_solver,
):
    # The same pose with the tip's position first, asked for as one that
    # has a solution: every joint turns the gripper toward it where the tip
    # keeps its place, within what the turn is worth.
    cost = REACH.wrist_cost_m_per_rad
    turned = moved(rig_solver.fk(MID), UP, 0.0, axis=UP, angle=0.2)
    start = pose_error(rig_solver.fk(MID), turned)[1]
    q, _ = turned_toward(rig_solver, turned, solved=True)
    metres, rad = pose_error(rig_solver.fk(q), turned)
    assert rad < 0.5 * start and metres <= cost * start


def test_while_the_tip_stands_only_the_wrist_joints_turn_the_gripper(rig_solver):
    # The tip is at the pose's position and the pose is turned by 0.2 rad:
    # nothing is left of the tip's way.
    large = rig_solver.n_joints - REACH.wrist_joints
    cost = REACH.wrist_cost_m_per_rad
    for axis in (UP, FORWARD, LEFT):
        turned = moved(rig_solver.fk(MID), UP, 0.0, axis=axis, angle=0.2)
        start = pose_error(rig_solver.fk(MID), turned)[1]
        # Out of reach: the base, the shoulder and the elbow stand, but for
        # the 0.1 mrad that keeps the tip in its place, and the wrist joints
        # turn the gripper only as far as the tip keeps that place.
        q, steps = turned_toward(rig_solver, turned)
        assert np.abs(q[:large] - MID[:large]).max() < 1e-4
        metres, rad = pose_error(rig_solver.fk(q), turned)
        assert rad <= start and metres <= cost * start
        # With every joint of the arm named as its wrist they all turn it,
        # and further.
        whole = rig_solver_with(wrist_joints=rig_solver.n_joints)
        swung, more = turned_toward(whole, turned)
        assert np.abs(swung[:large] - MID[:large]).max() > 0.05 and more > steps
        assert pose_error(whole.fk(swung), turned)[1] < rad - 0.05


def test_for_the_grippers_angle_no_joint_goes_further_than_for_the_tips_way(
    rig_solver,
):
    # Poses 2 mm from the tip and turned by 0.3 rad, from four arm poses:
    # the step of the joints that are not of the wrist, against their step
    # for the tip's way alone.
    large = rig_solver.n_joints - REACH.wrist_joints
    damping = REACH.damping_m_per_rad
    bound = np.full(rig_solver.n_joints, RIG_JOINT_STEP_RAD)
    for start in (RAISED, MID, STRETCHED, FOLDED):
        q = np.array(rig_solver.inside(start))
        at = rig_solver.fk(q)
        jacobian = ik_module._jacobian(rig_solver.fk, at, q)[:3]
        for direction in DIRECTIONS:
            for axis in (UP, FORWARD, LEFT):
                pose = moved(at, direction, 0.002, axis=axis, angle=0.3)
                way = ik_module._boxed_step(
                    jacobian, pose[:3, 3] - at[:3, 3], -bound, bound, damping
                )
                near = rig_solver.nearest(pose, q, q - bound, q + bound)
                if near.q is None:
                    continue
                step = np.abs(np.array(near.q) - q)[:large]
                # Once for the tip's way and at most once more for the turn.
                assert step.max() <= 2.0 * np.abs(way[:large]).max() + 1e-9


def test_more_wrist_joints_than_the_arm_has_are_refused(kinematics):
    with pytest.raises(ValueError) as refused:
        Solver(kinematics, reach=ReachSettings(wrist_joints=kinematics.n + 1))
    assert str(refused.value) == (
        f"ik.reach.wrist_joints must be at most the arm model's {kinematics.n} "
        f"joints, got {kinematics.n + 1}"
    )
    assert Solver(kinematics, reach=ReachSettings(wrist_joints=kinematics.n))


@pytest.mark.parametrize("wrist", [WRIST_SECOND, WRIST_KEEP])
def test_a_step_to_the_nearest_pose_is_no_longer_than_the_jump_limit(kinematics, wrist):
    reach = dataclasses.replace(REACH, wrist=wrist)
    solver = Solver(kinematics, max_jump_rad=0.01, reach=reach)
    pose = moved(solver.fk(RAISED), UP, 0.01)  # asks the third joint for 0.05 rad
    near = solver.nearest(pose, RAISED)
    assert near.problem == "" and step_of(near.q, RAISED) == pytest.approx(0.01)
    # It is on the way all the same: the tip rose.
    assert solver.fk(near.q)[2, 3] > solver.fk(RAISED)[2, 3] + 0.001


@pytest.mark.parametrize("wrist", [WRIST_SECOND, WRIST_KEEP])
def test_the_nearest_pose_keeps_each_joint_inside_the_bounds_it_is_given(wrist):
    solver = rig_solver_with(wrist=wrist)
    low, high = [-10.0] * 6, [10.0] * 6
    pose = moved(solver.fk(RAISED), UP, 0.01)
    free = solver.nearest(pose, RAISED, low, high)
    assert free.q[2] > RAISED[2] + 0.03  # the third joint makes most of the way
    # The third joint may not go on: the others take the tip up without it.
    high[2] = RAISED[2]
    held = solver.nearest(pose, RAISED, low, high)
    assert held.problem == "" and held.q[2] == RAISED[2]
    assert solver.fk(held.q)[2, 3] > solver.fk(RAISED)[2, 3] + 0.002
    # A joint outside its bounds at the seed may come back and goes no
    # further out.
    high[2] = RAISED[2] - 0.2
    outside = solver.nearest(pose, RAISED, low, high)
    assert outside.problem == "" and outside.q[2] <= RAISED[2]


def least_in_the_box(
    jacobian: np.ndarray,
    gap: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    damping: float,
) -> float:
    """The least |jacobian @ s - gap|^2 + damping^2 |s|^2 of all s in low..high.

    By trying every way of holding each joint at its lower bound, at its
    upper bound or at neither.
    """
    count = jacobian.shape[1]
    curve = jacobian.T @ jacobian + damping**2 * np.eye(count)
    pull = jacobian.T @ gap
    least = math.inf
    for held in itertools.product((-1, 0, 1), repeat=count):
        at = np.array(held)
        step = np.where(at < 0, low, np.where(at > 0, high, 0.0))
        free = at == 0
        if free.any():
            rest = pull[free] - curve[np.ix_(free, ~free)] @ step[~free]
            step[free] = np.linalg.solve(curve[np.ix_(free, free)], rest)
        if np.all(step >= low - 1e-12) and np.all(step <= high + 1e-12):
            cost = float(np.sum((jacobian @ step - gap) ** 2))
            least = min(least, cost + damping**2 * float(step @ step))
    return least


def test_the_boxed_step_is_the_least_squares_step_inside_the_bounds(rig_solver):
    random = np.random.default_rng(7)
    damping = REACH.damping_m_per_rad
    cases = []
    for rows in (3, 6, 9):
        for _ in range(6):
            width = random.uniform(0.01, 0.5, size=6)
            share = random.uniform(0.0, 1.0, size=6)
            low, high = -share * width, (1.0 - share) * width
            low[random.integers(6)] = 0.0  # a joint on its bound
            cases.append(
                (random.normal(size=(rows, 6)), random.normal(size=rows), low, high)
            )
    # The reBot arm with its third joint at the bound of a person and a hand
    # 3 cm up and forward of the tip: holding every joint that passes its
    # bound at the bound takes the tip away from the hand there.
    q = np.array([0.001, 1.847, PERSON_HIGH[2], 0.399, 0.002, -0.001])
    at = rig_solver.fk(q)
    jacobian = np.zeros((3, 6))
    for joint in range(6):
        probe = q.copy()
        probe[joint] += 1e-6
        jacobian[:, joint] = (rig_solver.fk(probe)[:3, 3] - at[:3, 3]) / 1e-6
    step = RIG_JOINT_STEP_RAD
    high = np.minimum(PERSON_HIGH - q, step)
    cases.append((jacobian, np.array([0.004, 0.0, 0.009]), np.full(6, -step), high))
    for matrix, gap, low, high in cases:
        boxed = ik_module._boxed_step(matrix, gap, low, high, damping)
        assert np.all(boxed >= low) and np.all(boxed <= high)
        cost = float(np.sum((matrix @ boxed - gap) ** 2))
        cost += damping**2 * float(boxed @ boxed)
        assert cost <= least_in_the_box(matrix, gap, low, high, damping) + 1e-12
        # No step is worse than none.
        assert cost <= float(gap @ gap) + 1e-15
    matrix, gap, low, high = cases[-1]
    boxed = ik_module._boxed_step(matrix, gap, low, high, damping)
    assert np.linalg.norm(matrix @ boxed - gap) < np.linalg.norm(gap) - 0.002


@pytest.mark.parametrize(
    "q, slowest, fastest",
    [(RAISED, 0.265, 0.36), (FOLDED, 0.155, 0.325), (STRETCHED, 0.265, 0.365)],
    ids=["ready", "folded", "stretched"],
)
def test_a_pass_at_the_rigs_hand_speed_limit_is_no_jump_on_the_rigs_file(
    rig_solver, q, slowest, fastest
):
    start = rig_solver.inside(q)
    steps = []
    for direction in DIRECTIONS:
        solved = rig_solver.solve(
            moved(rig_solver.fk(start), direction, RIG_HAND_STEP_M), start
        )
        assert solved.problem == ""
        steps.append(step_of(solved.q, start))
    # 1 cm of the tip asks a joint for 0.04 to 0.09 rad: no jump at 0.10,
    # and more than a pass of the joint target, so the joints set the pace.
    assert RIG_JOINT_STEP_RAD < min(steps) and max(steps) < 0.095 < RIG_JUMP_RAD
    assert 2 * RIG_JOINT_STEP_RAD <= RIG_JUMP_RAD
    # The tip's speed with the fastest joint at its limit, by direction, m/s.
    speeds = [RIG_HAND_STEP_M / step * RIG_JOINT_STEP_RAD / PASS_S for step in steps]
    assert slowest <= min(speeds) and max(speeds) <= fastest
    print(f"\n{q}: the tip at {min(speeds):.2f} to {max(speeds):.2f} m/s")
