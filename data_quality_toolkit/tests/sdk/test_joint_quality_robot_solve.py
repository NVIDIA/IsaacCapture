# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Robot parsing and the arm solve on a tiny synthetic robot: seven arm joints and 22 hand joints per side."""

from __future__ import annotations

import copy

import joint_quality_support as S
import numpy as np
import pytest
from data_quality_toolkit.sdk.errors import ValidationError
from data_quality_toolkit.sdk.retarget.kinematics import forward
from data_quality_toolkit.sdk.retarget.robot import parse_robot
from data_quality_toolkit.sdk.retarget.solve import FAILED, NO_TARGET, SOLVED, ArmSolverSettings, solve
from data_quality_toolkit.sdk.retarget.tracking import Targets

AXES = ("0 0 1", "0 1 0", "1 0 0", "0 1 0", "0 0 1", "0 1 0", "1 0 0")
SETTINGS = ArmSolverSettings(damping=0.05, iterations=100, tolerance_m=1e-4, tolerance_rad=1e-3)


def arm(side):
    return [f"{side}_arm_{i}" for i in range(7)]


def fingers(side):
    return [f"{side}_hand_{i}" for i in range(22)]


def urdf_text(bad_bounds=False, no_limit=False, zero_axis=False, stray=False):
    """The robot as URDF text; flags damage one arm joint or add a movable joint outside both arm chains."""
    out = ['<robot name="tiny"><link name="base"/>']
    for side, y in (("left", 0.2), ("right", -0.2)):
        parent = "base"
        for i, name in enumerate(arm(side)):
            child = f"{side}_link_{i}"
            axis = "0 0 0" if (zero_axis and side == "left" and i == 2) else AXES[i]
            limit = '<limit lower="-2.5" upper="2.5" effort="1" velocity="1"/>'
            if side == "left" and i == 1 and bad_bounds:
                limit = '<limit lower="1" upper="-1" effort="1" velocity="1"/>'
            if side == "left" and i == 1 and no_limit:
                limit = ""
            out.append(
                f'<link name="{child}"/><joint name="{name}" type="revolute"><parent link="{parent}"/>'
                f'<child link="{child}"/><origin xyz="{f"0 {y} 0" if i == 0 else "0.1 0 0"}" rpy="0 0 0"/>'
                f'<axis xyz="{axis}"/>{limit}</joint>'
            )
            parent = child
        out.append(
            f'<link name="{side}_tool"/><joint name="{side}_tool_fixed" type="fixed"><parent link="{parent}"/>'
            f'<child link="{side}_tool"/><origin xyz="0.1 0 0"/></joint>'
        )
        for name in fingers(side):
            out.append(
                f'<link name="{name}_l"/><joint name="{name}" type="revolute"><parent link="{side}_tool"/>'
                f'<child link="{name}_l"/><origin xyz="0.01 0 0"/><axis xyz="0 0 1"/>'
                '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
            )
    if stray:
        out.append(
            '<link name="spare_l"/><joint name="spare" type="revolute">'
            '<parent link="base"/><child link="spare_l"/>'
            '<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
        )
    out.append("</robot>")
    return "".join(out)


def raw_robot(neutral=None):
    raw = {
        "base_link": "base",
        "tool_frames": {s: f"{s}_tool" for s in S.SIDES},
        "arm_joints": {s: arm(s) for s in S.SIDES},
        "hand_joints": {s: fingers(s) for s in S.SIDES},
    }
    if neutral is not None:
        raw["neutral"] = neutral
    return raw


def parse(tmp_path, raw=None, camera=None, wrists=None, **urdf):
    path = tmp_path / "tiny.urdf"
    path.write_text(urdf_text(**urdf))
    wrists = wrists or {s: np.eye(4).tolist() for s in S.SIDES}
    camera = np.eye(4) if camera is None else camera
    return parse_robot(raw or raw_robot(), path, np.asarray(camera).tolist(), wrists)


def test_a_consistent_robot_is_accepted(tmp_path):
    robot = parse(tmp_path, raw_robot({"left_arm_1": 0.3}))
    assert robot.joint_names()[:7] == arm("left") and len(robot.joint_names()) == 58
    assert robot.limits()["left_arm_0"] == (-2.5, 2.5)


def swapped_hands(raw):
    raw["hand_joints"] = {"left": fingers("right"), "right": fingers("left")}


def unrelated_in_arm(raw):
    raw["arm_joints"]["left"][3] = "spare"


def hand_joint_in_arm(raw):
    raw["arm_joints"]["left"][6] = fingers("left")[0]


def reordered_arm(raw):
    raw["arm_joints"]["right"][0], raw["arm_joints"]["right"][1] = raw["arm_joints"]["right"][1::-1]


def short_arm(raw):
    raw["arm_joints"]["left"].pop()


def unknown_key(raw):
    raw["extra"] = 1


def neutral_of_a_stranger(raw):
    raw["neutral"] = {"spare": 0.1}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (swapped_hands, "not below the"),
        (unrelated_in_arm, "exactly the movable joints"),
        (hand_joint_in_arm, "unique across both sides"),
        (reordered_arm, "exactly the movable joints"),
        (short_arm, "must list 7 joint names"),
        (unknown_key, "unknown keys"),
        (neutral_of_a_stranger, "not commanded"),
    ],
)
def test_a_wrong_joint_assignment_is_rejected(tmp_path, mutate, message):
    raw = raw_robot()
    mutate(raw)
    with pytest.raises(ValidationError, match=message):
        parse(tmp_path, raw, stray=True)


@pytest.mark.parametrize(
    "neutral", [False, 0, [], None, "x", [("left_arm_0", 0.1)], {"left_arm_0": True}, {"left_arm_0": float("nan")}]
)
def test_a_neutral_that_is_not_a_mapping_of_finite_angles_is_rejected(tmp_path, neutral):
    raw = raw_robot()
    raw["neutral"] = neutral
    with pytest.raises(ValidationError, match="neutral"):
        parse(tmp_path, raw)


@pytest.mark.parametrize("damage", ["bad_bounds", "no_limit"])
def test_a_revolute_joint_without_proper_bounds_is_rejected(tmp_path, damage):
    with pytest.raises(ValidationError, match="finite bounds with lower < upper"):
        parse(tmp_path, **{damage: True})


def test_a_zero_axis_is_rejected(tmp_path):
    with pytest.raises(ValidationError, match="zero or non-finite axis"):
        parse(tmp_path, zero_axis=True)


def non_rigid():
    scaled, sheared, mirrored, tilted_bottom = (np.eye(4) for _ in range(4))
    scaled[:3, :3] *= 2.0
    sheared[0, 1] = 0.3
    mirrored[0, 0] = -1.0
    tilted_bottom[3] = [0, 0, 0.5, 1]
    return [scaled, sheared, mirrored, tilted_bottom, np.full((4, 4), np.nan), np.eye(3)]


@pytest.mark.parametrize("matrix", non_rigid())
def test_a_matrix_that_is_not_a_rigid_transform_is_rejected(tmp_path, matrix):
    with pytest.raises(ValidationError, match="placement.base_from_camera0"):
        parse(tmp_path, camera=matrix)
    wrists = {"left": np.eye(4).tolist(), "right": np.asarray(matrix).tolist()}
    with pytest.raises(ValidationError, match=r"wrist_from_tool\.right"):
        parse(tmp_path, wrists=wrists)


# --- the arm solve -----------------------------------------------------------------------------------------------


def targets_of(robot, poses, valid):
    """Targets whose left wrist follows ``poses`` (n, 4, 4) on the rows ``valid``; the right side has none."""
    n = len(poses)
    wrist = {"left": np.asarray(poses), "right": np.tile(np.eye(4), (n, 1, 1))}
    flags = {"left": np.asarray(valid, bool), "right": np.zeros(n, bool)}
    return Targets(
        np.arange(n) * S.DT,
        wrist,
        flags,
        {s: np.zeros((n, 20, 3)) for s in S.SIDES},
        {s: np.zeros(n, bool) for s in S.SIDES},
        True,
    )


def reach(robot, q):
    return forward(robot.urdf.chain("base", "left_tool"), dict(zip(arm("left"), q, strict=True)))


GOOD = np.array([0.3, 0.3, 0.2, 0.4, 0.2, 0.2, 0.1])


@pytest.fixture
def robot(tmp_path):
    return parse(tmp_path)


def test_a_reachable_target_is_solved_within_tolerance(robot):
    out = solve(targets_of(robot, [reach(robot, GOOD)], [True]), robot, SETTINGS, None)
    assert out.arm_state["left"].tolist() == [SOLVED]
    reached = reach(robot, out.angles[0, :7])
    assert np.linalg.norm(reached[:3, 3] - reach(robot, GOOD)[:3, 3]) < SETTINGS.tolerance_m
    assert np.all(np.abs(out.angles[0, :7]) <= 2.5 + 1e-9)


def test_an_unreachable_target_is_failed_not_solved_and_stays_inside_the_bounds(robot):
    far = reach(robot, GOOD).copy()
    far[:3, 3] += [5.0, 0, 0]
    out = solve(targets_of(robot, [reach(robot, GOOD), far], [True, True]), robot, SETTINGS, None)
    assert out.arm_state["left"].tolist() == [SOLVED, FAILED]
    assert np.all(np.abs(out.angles[1, :7]) <= 2.5 + 1e-12)
    assert not out.at_limit["left"][1], "a failed row is not reported as a solved row on a limit"


@pytest.mark.parametrize(
    ("millimetres", "radians", "state"),
    [(0.5, 0.0, SOLVED), (1.5, 0.0, FAILED), (0.0, 0.0005, SOLVED), (0.0, 0.002, FAILED)],
)
def test_one_predicate_decides_at_the_tolerance_even_when_the_solve_is_exhausted(
    robot, millimetres, radians, state
):
    # Damping so heavy the arm cannot move: the verdict is the same tolerance test on the untouched error.
    settings = ArmSolverSettings(damping=1e6, iterations=2, tolerance_m=1e-3, tolerance_rad=1e-3)
    target = reach(robot, np.zeros(7)) @ S.trans(millimetres / 1000, 0, 0) @ S.rot("z", radians)
    out = solve(targets_of(robot, [target], [True]), robot, settings, None)
    assert out.arm_state["left"].tolist() == [state]


def test_an_exhausted_solve_that_is_closer_but_not_close_enough_is_failed(robot):
    target = reach(robot, GOOD)
    settings = ArmSolverSettings(damping=0.05, iterations=1, tolerance_m=1e-4, tolerance_rad=1e-3)
    out = solve(targets_of(robot, [target], [True]), robot, settings, None)
    start = reach(robot, np.zeros(7))
    after = reach(robot, out.angles[0, :7])
    assert np.linalg.norm(after[:3, 3] - target[:3, 3]) < np.linalg.norm(start[:3, 3] - target[:3, 3])
    assert out.arm_state["left"].tolist() == [FAILED]


def test_rows_without_a_usable_observation_hold_the_previous_command(tmp_path):
    robot = parse(tmp_path, raw_robot({"left_arm_1": 0.2}))
    poses = [reach(robot, GOOD)] * 4
    out = solve(targets_of(robot, poses, [False, True, False, False]), robot, SETTINGS, None)
    assert out.arm_state["left"].tolist() == [NO_TARGET, SOLVED, NO_TARGET, NO_TARGET]
    assert out.angles[0, 1] == pytest.approx(0.2) and np.count_nonzero(out.angles[0, :7]) == 1, "starts at neutral"
    assert out.angles[2] == pytest.approx(out.angles[1]) and out.angles[3] == pytest.approx(out.angles[1])
    assert not out.at_limit["left"].any()


def recovery_states(robot, miss_m):
    """Arm states for: reachable, unreachable by ``miss_m``, then reachable rows nearby."""
    good = reach(robot, GOOD)
    missed = good.copy()
    missed[:3, 3] += [miss_m, 0, 0]
    later = reach(robot, GOOD + 0.05)
    out = solve(targets_of(robot, [good, missed, missed, later, later], [True] * 5), robot, SETTINGS, None)
    return out, later


def test_the_next_valid_row_recovers_after_a_failure(robot):
    out, later = recovery_states(robot, 0.3)
    assert out.arm_state["left"].tolist() == [SOLVED, FAILED, FAILED, SOLVED, SOLVED]
    reached = reach(robot, out.angles[3, :7])
    assert np.linalg.norm(reached[:3, 3] - later[:3, 3]) < SETTINGS.tolerance_m


def test_the_next_valid_row_recovers_after_a_far_miss(robot):
    out, _ = recovery_states(robot, 5.0)
    assert out.arm_state["left"].tolist()[3:] == [SOLVED, SOLVED]


def test_a_target_beyond_the_joint_bounds_is_failed_and_the_command_stays_inside_them(robot):
    q = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    q[1] = 3.0  # the model stops at 2.5
    out = solve(targets_of(robot, [reach(robot, q)], [True]), robot, SETTINGS, None)
    assert out.arm_state["left"].tolist() == [FAILED]
    assert np.all(np.abs(out.angles[0, :7]) <= 2.5 + 1e-12)


def test_finger_rows_follow_the_hand_solver_and_are_held_when_it_fails(robot):
    n = 4
    targets = targets_of(robot, [np.eye(4)] * n, [False] * n)
    targets.hand_valid["left"] = np.array([True, True, False, True])
    calls = []

    def hand(landmarks, side):
        calls.append(side)
        if len(calls) == 2:
            raise ValueError("diverged")
        return np.full(22, 0.1 * len(calls))

    out = solve(targets, robot, SETTINGS, hand)
    assert out.hand_state["left"].tolist() == [SOLVED, FAILED, NO_TARGET, SOLVED]
    cols = slice(7, 29)
    assert out.angles[1, cols] == pytest.approx(out.angles[0, cols]), "a failed row keeps the last fingers"
    assert out.angles[2, cols] == pytest.approx(out.angles[0, cols])
    assert out.angles[3, cols] == pytest.approx(0.3)
    without = solve(targets, robot, SETTINGS, None)
    assert without.hand_state["left"].tolist() == [FAILED, FAILED, NO_TARGET, FAILED] and not without.hands_solved


def test_parse_leaves_the_raw_input_untouched(tmp_path):
    raw = raw_robot({"left_arm_0": 0.1})
    before = copy.deepcopy(raw)
    parse(tmp_path, raw)
    assert raw == before
