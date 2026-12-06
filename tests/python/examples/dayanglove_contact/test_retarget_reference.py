# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from dayanglove.hand_interaction.retarget import JointAngleRetargeter


def rotate_finger(joints, finger, rotation):
    start = (1, 5, 9, 13, 17)[finger]
    points = joints.copy()
    points[start + 1 : start + 4] = (
        points[start + 1 : start + 4] - points[start]
    ) @ rotation.T + points[start]
    return points


def rotation_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_reference_rest_curvature_is_neutral_and_only_additional_bend_is_commanded(
    hand_joints,
):
    baseline = np.full((5, 3), 0.12)
    delta = np.array(
        [
            [0.1, 0.2, 0.1],
            [0.3, 0.4, 0.2],
            [0.2, 0.5, 0.3],
            [0.1, 0.4, 0.2],
            [0.2, 0.3, 0.4],
        ]
    )
    reference = hand_joints(baseline)
    retargeter = JointAngleRetargeter(reference_joints=reference)
    neutral = retargeter.retarget(reference)
    np.testing.assert_allclose(neutral.flexion, 0, atol=1e-10)
    np.testing.assert_allclose(neutral.spread, 0, atol=1e-10)
    target = hand_joints(baseline + delta)
    actual = retargeter.retarget(target)
    np.testing.assert_allclose(actual.flexion, delta, atol=1e-7)
    rotated_scaled = target @ rotation_y(0.6).T * 1.8 + np.array([0.5, -0.3, 0.8])
    np.testing.assert_allclose(
        retargeter.retarget(rotated_scaled).flexion, delta, atol=1e-7
    )


def test_reference_spread_is_subtracted_instead_of_added_to_native_rest_pose(
    hand_joints,
):
    reference = rotate_finger(hand_joints(), 1, rotation_z(0.08))
    target = rotate_finger(hand_joints(), 1, rotation_z(0.21))
    retargeter = JointAngleRetargeter(reference_joints=reference)
    actual = retargeter.retarget(target)
    assert actual.spread[1] == pytest.approx(-0.13, abs=1e-7)
    np.testing.assert_allclose(actual.flexion, 0, atol=1e-7)
    np.testing.assert_allclose(retargeter.retarget(reference).spread, 0, atol=1e-7)


def test_thumb_opposition_has_its_own_range_and_reference_while_other_spread_is_bounded(
    hand_joints,
):
    base = hand_joints()
    reference = rotate_finger(base, 0, rotation_y(-0.25))
    target = rotate_finger(base, 0, rotation_y(-0.85))
    target = rotate_finger(target, 1, rotation_z(0.4))
    retargeter = JointAngleRetargeter(
        max_spread=0.1,
        thumb_opposition=True,
        max_thumb_opposition=1.2,
        reference_joints=reference,
    )
    actual = retargeter.retarget(target)
    assert actual.spread[0] == pytest.approx(0.6, abs=1e-7)
    assert actual.flexion[0, 0] == pytest.approx(0, abs=1e-7)
    assert actual.spread[1] == pytest.approx(-0.1, abs=1e-7)
    np.testing.assert_allclose(retargeter.retarget(reference).spread, 0, atol=1e-7)
    assert retargeter.retarget(rotate_finger(base, 0, rotation_y(-0.1))).spread[0] == 0
    assert retargeter.retarget(rotate_finger(base, 0, rotation_y(-1.6))).spread[
        0
    ] == pytest.approx(1.2)


@pytest.mark.parametrize("abduction", [0.3, 1.3])
def test_native_thumb_axes_follow_articulation_rotation_order(hand_joints, abduction):
    rest = hand_joints()
    # In this fixture, palm length is +Y and palm normal is +Z.
    target = rotate_finger(rest, 0, rotation_y(-0.6) @ rotation_z(abduction))
    actual = JointAngleRetargeter(
        thumb_opposition=True, reference_joints=rest
    ).retarget(target)
    assert actual.flexion[0, 0] == pytest.approx(abduction)
    assert actual.spread[0] == pytest.approx(0.6)
    np.testing.assert_allclose(actual.flexion[0, 1:], 0, atol=1e-7)


def test_degenerate_reference_geometry_is_rejected_before_runtime():
    with pytest.raises(ValueError, match="Degenerate"):
        JointAngleRetargeter(reference_joints=np.zeros((21, 3)))
