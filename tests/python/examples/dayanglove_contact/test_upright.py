# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from dayanglove.hand_interaction.upright import ContactUprightMotion


def quaternion(axis, angle):
    axis = np.asarray(axis, dtype=float)
    return np.r_[math.cos(angle / 2), axis / np.linalg.norm(axis) * math.sin(angle / 2)]


def rotation(quat):
    w, x, y, z = np.asarray(quat) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quaternion_product(left, right):
    a, b, c, d = left
    e, f, g, h = right
    return np.array(
        [
            a * e - b * f - c * g - d * h,
            a * f + b * e + c * h - d * g,
            a * g - b * h + c * e + d * f,
            a * h + b * g - c * f + d * e,
        ]
    )


def angular_distance(matrix):
    sine = 0.5 * np.linalg.norm(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ]
    )
    cosine = float(np.clip((np.trace(matrix) - 1) / 2, -1, 1))
    return math.atan2(sine, cosine)


@pytest.fixture
def grasp():
    return dict(
        hand_position_m=np.array([0.17, -0.06, 1.04]),
        hand_orientation_wxyz=quaternion([0.3, 0.8, 0.2], 0.7),
        bottle_position_m=np.array([0.08, 0.02, 0.98]),
        bottle_orientation_wxyz=quaternion([0.5, -0.8, 0.2], 1.1),
    )


def test_end_axis_vertical_and_relative_grasp_preserved_throughout(grasp):
    motion = ContactUprightMotion()
    assert motion.start(**grasp)
    initial_bottle_rotation = rotation(grasp["bottle_orientation_wxyz"])
    relative_position = initial_bottle_rotation.T @ (
        grasp["hand_position_m"] - grasp["bottle_position_m"]
    )
    relative_rotation = initial_bottle_rotation.T @ rotation(
        grasp["hand_orientation_wxyz"]
    )
    for _ in range(20):
        target = motion.advance(motion.duration_s / 20)
        bottle_rotation = rotation(target.expected_bottle_orientation_wxyz)
        np.testing.assert_allclose(
            bottle_rotation.T @ (target.wrist_position_m - grasp["bottle_position_m"]),
            relative_position,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            bottle_rotation.T @ rotation(target.wrist_orientation_wxyz),
            relative_rotation,
            atol=1e-12,
        )
    target = motion.advance(1e-9)
    assert target.complete and not motion.active and motion.status == "complete"
    np.testing.assert_allclose(
        rotation(target.expected_bottle_orientation_wxyz) @ [0, 0, 1],
        [0, 0, 1],
        atol=1e-12,
    )


@pytest.mark.parametrize("yaw", [-2.1, 0.0, 1.3])
def test_minimal_tilt_correction_keeps_yaw_without_extra_spin(yaw):
    pitch = 0.8
    # Hamilton product q_yaw * q_pitch, expressed independently for these axes.
    bottle = np.array(
        [
            math.cos(yaw / 2) * math.cos(pitch / 2),
            -math.sin(yaw / 2) * math.sin(pitch / 2),
            math.cos(yaw / 2) * math.sin(pitch / 2),
            math.sin(yaw / 2) * math.cos(pitch / 2),
        ]
    )
    motion = ContactUprightMotion()
    assert motion.start([0.2, 0, 1], [1, 0, 0, 0], [0, 0, 1], bottle)
    target = motion.advance(motion.duration_s)
    final = rotation(target.expected_bottle_orientation_wxyz)
    np.testing.assert_allclose(final, rotation(quaternion([0, 0, 1], yaw)), atol=1e-12)
    correction = final @ rotation(bottle).T
    assert angular_distance(correction) == pytest.approx(pitch, abs=1e-12)
    assert correction[1, 0] - correction[0, 1] == pytest.approx(0, abs=1e-12)


def test_quintic_path_respects_peak_speed_and_starts_and_ends_at_rest():
    speed = math.radians(35)
    motion = ContactUprightMotion(minimum_duration=1.5, max_angular_speed_rad_s=speed)
    assert motion.start(
        [0.2, 0, 1], [1, 0, 0, 0], [0, 0, 1], quaternion([0, 1, 0], math.pi / 2)
    )
    assert motion.duration_s == pytest.approx(1.875 * (math.pi / 2) / speed)
    previous_rotation = np.eye(3)
    previous_position = np.array([0.2, 0, 1.0])
    speeds = []
    dt = 0.01
    while motion.active:
        target = motion.advance(dt)
        actual_rotation = rotation(target.wrist_orientation_wxyz)
        angular_step = angular_distance(actual_rotation @ previous_rotation.T)
        speeds.append(angular_step / dt)
        assert angular_step <= speed * dt + 1e-12
        assert (
            np.linalg.norm(target.wrist_position_m - previous_position)
            <= 0.2 * speed * dt + 1e-12
        )
        previous_rotation, previous_position = actual_rotation, target.wrist_position_m
    assert speeds[0] < 1e-3 and speeds[-1] < 1e-3
    assert max(speeds) > speed * 0.99


def test_minimum_visible_duration_and_time_partition_invariance(grasp):
    first, second = ContactUprightMotion(), ContactUprightMotion()
    assert first.start(**grasp) and second.start(**grasp)
    direct = first.advance(1.2)
    for _ in range(12):
        partitioned = second.advance(0.1)
    assert first.duration_s >= 1.5
    assert partitioned.progress == pytest.approx(direct.progress)
    np.testing.assert_allclose(
        partitioned.wrist_position_m, direct.wrist_position_m, atol=1e-12
    )
    np.testing.assert_allclose(
        rotation(partitioned.wrist_orientation_wxyz),
        rotation(direct.wrist_orientation_wxyz),
        atol=1e-12,
    )
    short = ContactUprightMotion()
    assert short.start(
        [0.2, 0, 1], [1, 0, 0, 0], [0, 0, 1], quaternion([1, 0, 0], 0.02)
    )
    assert short.duration_s == pytest.approx(1.5)


def test_antiparallel_up_uses_deterministic_axis_and_equivalent_quaternions():
    hand = quaternion([0.2, 0.4, 0.8], 1.0)
    result = []
    for sign in (1, -1):
        motion = ContactUprightMotion()
        assert motion.start(
            [0.2, 0, 1], sign * hand, [0, 0, 1], sign * quaternion([0, 1, 0], math.pi)
        )
        target = motion.advance(motion.duration_s)
        result.append(rotation(target.wrist_orientation_wxyz))
        np.testing.assert_allclose(
            rotation(target.expected_bottle_orientation_wxyz) @ [0, 0, 1],
            [0, 0, 1],
            atol=1e-12,
        )
    np.testing.assert_allclose(result[0], result[1], atol=1e-12)
    expected_correction = np.diag([1.0, -1.0, -1.0])
    np.testing.assert_allclose(
        result[0], expected_correction @ rotation(hand), atol=1e-12
    )


def test_quaternions_are_normalized_and_inputs_are_snapshotted(grasp):
    original_hand = grasp["hand_position_m"].copy()
    grasp["hand_orientation_wxyz"] *= 1e200
    grasp["bottle_orientation_wxyz"] *= -5
    motion = ContactUprightMotion()
    assert motion.start(**grasp)
    grasp["hand_position_m"][:] = 100
    target = motion.advance(1e-6)
    np.testing.assert_allclose(target.wrist_position_m, original_hand, atol=1e-12)
    assert np.linalg.norm(target.wrist_orientation_wxyz) == pytest.approx(1)
    assert np.linalg.norm(target.expected_bottle_orientation_wxyz) == pytest.approx(1)


def test_base_pivot_keeps_base_fixed_and_raises_center_without_changing_grasp(grasp):
    half_height = 0.1
    initial_bottle = rotation(grasp["bottle_orientation_wxyz"])
    initial_relative_position = initial_bottle.T @ (
        grasp["hand_position_m"] - grasp["bottle_position_m"]
    )
    pivot = grasp["bottle_position_m"] - half_height * initial_bottle[:, 2]
    motion = ContactUprightMotion()
    assert motion.start(**grasp, pivot_m=pivot)
    initial_height = grasp["bottle_position_m"][2]
    for _ in range(20):
        target = motion.advance(motion.duration_s / 20)
        actual_rotation = rotation(target.expected_bottle_orientation_wxyz)
        expected_base = (
            target.expected_bottle_position_m - half_height * actual_rotation[:, 2]
        )
        np.testing.assert_allclose(expected_base, pivot, atol=1e-12)
        np.testing.assert_allclose(
            actual_rotation.T
            @ (target.wrist_position_m - target.expected_bottle_position_m),
            initial_relative_position,
            atol=1e-12,
        )
        assert target.expected_bottle_position_m[2] >= initial_height - 1e-12
    final = motion.advance(1e-9)
    np.testing.assert_allclose(
        final.expected_bottle_position_m, pivot + [0, 0, half_height], atol=1e-12
    )
    assert final.expected_bottle_position_m[2] > initial_height


def test_optional_pivot_is_equivariant_under_gravity_preserving_world_transform(grasp):
    world_rotation = rotation(quaternion([0, 0, 1], 0.8))
    world_quaternion = quaternion([0, 0, 1], 0.8)
    world_translation = np.array([0.3, -0.1, 0.7])
    pivot = (
        grasp["bottle_position_m"]
        - 0.1 * rotation(grasp["bottle_orientation_wxyz"])[:, 2]
    )
    transformed = dict(
        hand_position_m=world_rotation @ grasp["hand_position_m"] + world_translation,
        hand_orientation_wxyz=quaternion_product(
            world_quaternion, grasp["hand_orientation_wxyz"]
        ),
        bottle_position_m=world_rotation @ grasp["bottle_position_m"]
        + world_translation,
        bottle_orientation_wxyz=quaternion_product(
            world_quaternion, grasp["bottle_orientation_wxyz"]
        ),
    )
    first, second = ContactUprightMotion(), ContactUprightMotion()
    assert first.start(**grasp, pivot_m=pivot)
    assert second.start(
        **transformed, pivot_m=world_rotation @ pivot + world_translation
    )
    assert first.duration_s == pytest.approx(second.duration_s)
    for _ in range(10):
        a, b = (
            first.advance(first.duration_s / 10),
            second.advance(second.duration_s / 10),
        )
        np.testing.assert_allclose(
            b.wrist_position_m,
            world_rotation @ a.wrist_position_m + world_translation,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            b.expected_bottle_position_m,
            world_rotation @ a.expected_bottle_position_m + world_translation,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rotation(b.wrist_orientation_wxyz),
            world_rotation @ rotation(a.wrist_orientation_wxyz),
            atol=1e-12,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("hand_position_m", [0, np.nan, 0]),
        ("bottle_position_m", [0, 1]),
        ("hand_orientation_wxyz", [0, 0, 0, 0]),
        ("bottle_orientation_wxyz", [1, 0, np.inf, 0]),
        ("pivot_m", [0, np.nan, 0]),
    ],
)
def test_invalid_start_is_rejected_without_creating_motion(grasp, field, value):
    grasp[field] = value
    motion = ContactUprightMotion()
    assert not motion.start(**grasp)
    assert motion.status == "invalid_input" and motion.reason
    assert not motion.active and motion.advance(0.1) is None


def test_contact_and_already_upright_rejections_are_distinct(grasp):
    motion = ContactUprightMotion()
    assert not motion.start(**grasp, contact=False)
    assert motion.status == "no_contact"
    grasp["bottle_orientation_wxyz"] = quaternion([0, 0, 1], 1.7)
    assert not motion.start(**grasp)
    assert motion.status == "already_upright" and not motion.active


def test_cancel_stops_targets_and_allows_new_motion(grasp):
    motion = ContactUprightMotion()
    assert motion.start(**grasp)
    assert motion.advance(0.1) is not None
    motion.cancel()
    assert not motion.active and motion.status == "cancelled"
    assert motion.advance(0.1) is None
    assert motion.start(**grasp) and motion.active


@pytest.mark.parametrize("dt", [0, -0.1, math.nan, math.inf])
def test_invalid_time_step_is_rejected(grasp, dt):
    motion = ContactUprightMotion()
    assert motion.start(**grasp)
    with pytest.raises(ValueError, match="dt"):
        motion.advance(dt)


@pytest.mark.parametrize(
    "name,value",
    [
        ("minimum_duration", 0),
        ("max_angular_speed_rad_s", -1),
        ("upright_tolerance_rad", math.pi),
    ],
)
def test_invalid_motion_configuration_is_rejected(name, value):
    with pytest.raises(ValueError):
        ContactUprightMotion(**{name: value})
