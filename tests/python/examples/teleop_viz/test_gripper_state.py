# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gripper target under absolute inputs, incremental inputs and switches."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gripper_support import IDENTITY_XYZW, quat
from isaaccapture_examples.teleop_viz.gripper_state import (
    DEFAULT_WORKSPACE,
    Box,
    GripperState,
)

UNIT_BOX = Box(low=(-1.0, -1.0, -1.0), high=(1.0, 1.0, 1.0))


def state(*modes: str, workspace: Box = UNIT_BOX) -> GripperState:
    return GripperState(modes or ("device", "keys"), workspace)


def same_rotation(actual_xyzw, expected_xyzw) -> None:
    """q and -q are one rotation, so compare what they do to the axes."""
    np.testing.assert_allclose(
        Rotation.from_quat(actual_xyzw).as_matrix(),
        Rotation.from_quat(expected_xyzw).as_matrix(),
        atol=1e-9,
    )


def test_target_starts_at_the_workspace_centre_level_and_open():
    target = GripperState(["device"], Box(low=(0, 1, -2), high=(2, 2, 0)))

    np.testing.assert_array_equal(target.position, [1.0, 1.5, -1.0])
    np.testing.assert_array_equal(target.orientation_xyzw, IDENTITY_XYZW)
    assert target.opening == 1.0
    assert target.mode == "device"


def test_default_workspace_is_in_front_of_the_user_at_chest_height():
    x, y, z = DEFAULT_WORKSPACE.center

    assert x == 0.0
    assert 1.0 <= y <= 1.3
    assert z < 0.0, "-Z is forward in OpenXR"


def test_constant_delta_moves_the_target_by_rate_times_time():
    target = state("keys")
    start = target.position

    for _ in range(10):
        target.integrate([0.2, -0.1, 0.05, 0, 0, 0], dt=0.1)

    # One second at (0.2, -0.1, 0.05) m/s.
    np.testing.assert_allclose(target.position - start, [0.2, -0.1, 0.05], atol=1e-12)
    np.testing.assert_array_equal(target.orientation_xyzw, IDENTITY_XYZW)


def test_position_stops_at_the_box_while_the_other_axes_keep_moving():
    target = state("keys", workspace=Box(low=(-0.1, -1, -1), high=(0.1, 1, 1)))

    visited = []
    for _ in range(10):
        target.integrate([1.0, 0.5, 0, 0, 0, 0], dt=0.05)
        visited.append(target.position)
    visited = np.array(visited)

    # X reaches the 0.1 face after two steps and stays; Y covers 0.5 m/s * 0.5 s.
    assert visited[:, 0].max() == 0.1
    np.testing.assert_array_equal(visited[1:, 0], 0.1)
    np.testing.assert_allclose(visited[:, 1], 0.025 * np.arange(1, 11), atol=1e-12)
    assert (np.abs(visited) <= [0.1, 1, 1]).all()


def test_target_comes_back_from_the_box_face():
    target = state("keys", workspace=Box(low=(-0.1, -1, -1), high=(0.1, 1, 1)))
    target.integrate([1.0, 0, 0, 0, 0, 0], dt=1.0)

    target.integrate([-1.0, 0, 0, 0, 0, 0], dt=0.05)

    np.testing.assert_allclose(target.position, [0.05, 0, 0], atol=1e-12)


def test_rotation_integrates_the_angular_rate():
    target = state("keys")

    for _ in range(10):
        target.integrate([0, 0, 0, 0, math.pi / 2, 0], dt=0.1)

    # One second at 90 degrees per second about +Y.
    same_rotation(target.orientation_xyzw, quat("y", 90))
    np.testing.assert_array_equal(target.position, UNIT_BOX.center)


def test_rotation_turns_about_the_fixed_axes():
    target = state("keys")
    target.integrate([0, 0, 0, 0, math.pi / 2, 0], dt=1.0)

    target.integrate([0, 0, 0, math.pi / 2, 0, 0], dt=1.0)

    # Yaw first, then a turn about the frame's X, not the target's own X.
    expected = Rotation.from_euler("x", 90, degrees=True) * Rotation.from_euler(
        "y", 90, degrees=True
    )
    same_rotation(target.orientation_xyzw, expected.as_quat())


def test_absolute_input_sets_the_pose():
    target = state("device")
    orientation = quat("z", 30)

    target.follow([0.3, 1.2, -0.5], orientation)

    np.testing.assert_array_equal(target.position, [0.3, 1.2, -0.5])
    same_rotation(target.orientation_xyzw, orientation)

    target.follow([5.0, 6.0, 7.0], IDENTITY_XYZW)
    np.testing.assert_array_equal(
        target.position, [5.0, 6.0, 7.0], "an absolute pose is not held in the box"
    )


def test_incremental_input_continues_from_the_absolute_pose():
    target = state("device", "keys")
    orientation = quat("y", 40)
    target.follow([0.3, 0.2, -0.5], orientation)

    target.switch("keys")
    np.testing.assert_array_equal(target.position, [0.3, 0.2, -0.5])
    same_rotation(target.orientation_xyzw, orientation)

    target.integrate([0.1, 0, 0, 0, 0, 0], dt=1.0)
    np.testing.assert_allclose(target.position, [0.4, 0.2, -0.5], atol=1e-12)
    same_rotation(target.orientation_xyzw, orientation)


def test_absolute_input_takes_over_without_moving_the_target():
    target = state("keys", "device")
    target.integrate([0.2, 0.1, 0, 0, 0, math.pi / 2], dt=1.0)
    position, orientation = target.position, target.orientation_xyzw

    target.switch("device")
    device_orientation = quat("x", 20)
    target.follow([3.0, 3.0, 3.0], device_orientation)

    np.testing.assert_allclose(target.position, position, atol=1e-12)
    same_rotation(target.orientation_xyzw, orientation)

    # The device then moves 10 cm along X and turns 90 degrees about +Y.
    turn = Rotation.from_euler("y", 90, degrees=True)
    moved = (turn * Rotation.from_quat(device_orientation)).as_quat()
    target.follow([3.1, 3.0, 3.0], moved)

    np.testing.assert_allclose(target.position, position + [0.1, 0, 0], atol=1e-12)
    same_rotation(
        target.orientation_xyzw, (turn * Rotation.from_quat(orientation)).as_quat()
    )


def test_switching_between_absolute_inputs_does_not_move_the_target():
    target = state("controller", "hand")
    target.follow([0.3, 1.0, -0.4], IDENTITY_XYZW)

    target.switch("hand")
    target.follow([-0.2, 1.3, -0.1], quat("y", 90))

    np.testing.assert_allclose(target.position, [0.3, 1.0, -0.4], atol=1e-12)
    same_rotation(target.orientation_xyzw, IDENTITY_XYZW)


@pytest.mark.parametrize("side", [1.0, -1.0], ids=["beyond-high", "beyond-low"])
def test_target_outside_the_box_stays_put_when_an_incremental_input_takes_over(side):
    target = state("device", "keys", workspace=Box(low=(-0.1,) * 3, high=(0.1,) * 3))
    outside = np.float64([0.5 * side, 0.0, 0.0])
    target.follow(outside, IDENTITY_XYZW)
    target.switch("keys")

    target.integrate([0, 0, 0, 0, 0, 0], dt=0.1)
    np.testing.assert_array_equal(target.position, outside)

    target.integrate([side, 0, 0, 0, 0, 0], dt=0.1)
    np.testing.assert_array_equal(target.position, outside, "no further out")

    target.integrate([-side, 0, 0, 0, 0, 0], dt=0.1)
    np.testing.assert_allclose(target.position, [0.4 * side, 0, 0], atol=1e-12)


def test_switching_to_the_current_mode_changes_nothing():
    target = state("device", "keys")
    target.follow([0.3, 0.2, -0.5], IDENTITY_XYZW)

    target.switch("device")
    target.follow([0.6, 0.2, -0.5], IDENTITY_XYZW)

    np.testing.assert_array_equal(
        target.position, [0.6, 0.2, -0.5], "still following the device exactly"
    )


def test_cycle_walks_the_modes_and_wraps():
    target = state("a", "b", "c")

    seen = []
    for _ in range(4):
        target.cycle()
        seen.append(target.mode)

    assert seen == ["b", "c", "a", "b"]


def test_unknown_mode_is_rejected():
    target = state("device", "keys")

    with pytest.raises(ValueError, match=r"no mode 'pedal'.*device, keys"):
        target.switch("pedal")
    assert target.mode == "device"


@pytest.mark.parametrize(
    ("command", "opening"),
    [(-1.0, 0.0), (1.0, 1.0), (0.0, 0.5), (-3.0, 0.0), (3.0, 1.0)],
)
def test_gripper_command_maps_to_the_opening(command, opening):
    target = state("device")

    target.command(command)

    assert target.opening == opening


@pytest.mark.parametrize(
    ("low", "high"), [((0, 0, 0), (1, 1, 0)), ((0, 0), (1, 1)), ((1, 0, 0), (0, 1, 1))]
)
def test_box_needs_three_ranges_with_low_below_high(low, high):
    with pytest.raises(ValueError):
        Box(low=low, high=high)
