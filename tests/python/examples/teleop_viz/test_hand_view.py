# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the hand view puts in the scene for a given session result."""

import numpy as np
import pytest

import session_support as support
from isaaccapture_examples.teleop_viz.pipelines.hand import HandView

# OpenXR hand joints: 0 palm, 1 wrist, then thumb 2-5, index 6-10, middle 11-15,
# ring 16-20, little 21-25. Each finger is a chain that starts at the wrist.
FINGERS = (range(2, 6), range(6, 11), range(11, 16), range(16, 21), range(21, 26))
BONES = {bone for finger in FINGERS for bone in zip((1, *finger), finger)}


def view(upright: bool = False) -> HandView:
    return HandView(input_name="optical", plugins=[], upright=upright)


def step(result: dict, upright: bool = False):
    return view(upright).step(result, 0.0)


def named(items) -> dict:
    return {item.name: item for item in items}


def as_tuples(array) -> set:
    return {tuple(np.round(row, 5)) for row in np.asarray(array).reshape(-1, 3)}


def test_full_hand_draws_every_joint_and_bone():
    positions = support.hand_positions()
    frame = step(support.hand_result(left=support.hand(positions)))

    joints = named(frame.scene.points)["hand_left/joints"]
    bones = named(frame.scene.segments)["hand_left/bones"]
    np.testing.assert_array_equal(joints.positions, positions)
    assert bones.segments.shape == (24, 2, 3)
    drawn = {
        (as_tuples(start).pop(), as_tuples(end).pop()) for start, end in bones.segments
    }
    expected = {
        (tuple(np.round(positions[a], 5)), tuple(np.round(positions[b], 5)))
        for a, b in BONES
    }
    assert drawn == expected
    assert frame.status["hand_left"] == {"active": True, "joints_valid": 26}


def test_invalid_joints_and_their_bones_are_absent():
    positions = support.hand_positions()
    invalid = (10, 12)  # index tip, middle proximal
    frame = step(support.hand_result(right=support.hand(positions, invalid=invalid)))

    joints = named(frame.scene.points)["hand_right/joints"]
    bones = named(frame.scene.segments)["hand_right/bones"]
    gone = as_tuples(positions[list(invalid)])
    assert joints.positions.shape == (24, 3)
    assert not gone & as_tuples(joints.positions)
    # (9, 10), (11, 12) and (12, 13) each touch an invalid joint.
    assert bones.segments.shape == (21, 2, 3)
    assert not gone & as_tuples(bones.segments)
    assert frame.status["hand_right"] == {"active": True, "joints_valid": 24}


def test_absent_hand_contributes_nothing():
    frame = step(support.hand_result(right=support.hand()))

    names = [*named(frame.scene.points), *named(frame.scene.segments)]
    assert names == ["hand_right/joints", "hand_right/bones"]
    assert frame.status["hand_left"] == {"active": False, "joints_valid": 0}
    assert not any("left" in label for label in frame.scene.labels)


def test_hand_with_no_valid_joint_contributes_nothing():
    frame = step(support.hand_result(left=support.hand(invalid=range(26))))

    assert frame.scene.points == () and frame.scene.segments == ()
    assert frame.status["hand_left"] == {"active": True, "joints_valid": 0}


def test_left_is_green_and_right_is_blue():
    frame = step(support.hand_result(left=support.hand(), right=support.hand()))

    points = named(frame.scene.points)
    red, green, blue = points["hand_left/joints"].color
    assert green > red and green > blue
    red, green, blue = points["hand_right/joints"].color
    assert blue > red and blue > green


def test_head_is_a_frame_only_while_valid_and_tracked():
    pose = dict(position=(0.1, 1.7, -0.2), orientation=(0.0, 0.7071, 0.0, 0.7071))
    frame = step(support.hand_result(head=support.head(**pose)))

    (drawn,) = frame.scene.frames
    assert drawn.name == "head"
    np.testing.assert_allclose(drawn.position, pose["position"])
    np.testing.assert_allclose(drawn.orientation_xyzw, pose["orientation"])
    assert frame.status["head"] is True

    for absent in (support.head(valid=False), support.head(tracked=False)):
        frame = step(support.hand_result(head=absent))
        assert frame.scene.frames == ()
        assert frame.status["head"] is False


def test_controller_draws_a_point_per_valid_pose():
    result = support.hand_result(
        controller_left=support.controller(grip=(1, 2, 3), aim=(4, 5, 6), trigger=0.42),
        controller_right=support.controller(grip=(7, 8, 9), aim_valid=False),
    )
    frame = step(result)

    points = named(frame.scene.points)
    assert set(points) == {
        "controller_left/grip",
        "controller_left/aim",
        "controller_right/grip",
    }
    np.testing.assert_array_equal(points["controller_left/grip"].positions, [[1, 2, 3]])
    np.testing.assert_array_equal(points["controller_left/aim"].positions, [[4, 5, 6]])
    np.testing.assert_array_equal(
        points["controller_right/grip"].positions, [[7, 8, 9]]
    )
    assert frame.status["controller_left"] is True
    assert frame.status["controller_right"] is True
    assert any("trigger 0.42" in label for label in frame.scene.labels)


def test_untracked_controller_contributes_nothing():
    untracked = support.controller(grip_valid=False, aim_valid=False)
    frame = step(support.hand_result(controller_left=untracked))

    assert frame.scene.points == ()
    assert frame.status["controller_left"] is False
    assert frame.status["controller_right"] is False


def glove_hand(wrist, forward, across) -> np.ndarray:
    """A flat hand at ``wrist``: fingers along ``forward``, index side toward ``across``."""
    forward, across = np.float64(forward), np.float64(across)
    positions = np.tile(np.float64(wrist), (26, 1))
    for finger, side in zip(FINGERS, (2.0, 1.0, 0.0, -1.0, -2.0)):
        for step_along, joint in enumerate(finger, start=1):
            positions[joint] += 0.03 * step_along * forward + 0.02 * side * across
    positions[0] += 0.04 * forward
    return positions.astype(np.float32)


@pytest.mark.parametrize(("side", "x"), [("left", -1), ("right", 1)])
def test_upright_stands_each_hand_up_beside_the_other(side, x):
    # Both gloves report the same wrist-relative skeleton, lying along -Z.
    positions = glove_hand(wrist=(0, 0, 0), forward=(0, 0, -1), across=(1, 0, 0))
    frame = step(support.hand_result(**{side: support.hand(positions)}), upright=True)

    joints = named(frame.scene.points)[f"hand_{side}/joints"].positions
    wrist, middle_tip = joints[1], joints[15]
    assert np.sign(wrist[0]) == x, "left hand left of centre, right hand right"
    np.testing.assert_allclose(
        middle_tip - wrist, [0, 0.15, 0], atol=1e-6, err_msg="middle finger points up"
    )
    np.testing.assert_allclose(
        np.linalg.norm(joints - wrist, axis=1),
        np.linalg.norm(positions - positions[1], axis=1),
        atol=1e-6,
        err_msg="the hand keeps its shape",
    )


def test_upright_turns_both_palms_to_the_camera():
    # Two real hands lying palm down, fingers forward: the thumb side of the
    # right hand is toward -X, of the left hand toward +X.
    hands = {
        "right": glove_hand(wrist=(0, 0, 0), forward=(0, 0, -1), across=(-1, 0, 0)),
        "left": glove_hand(wrist=(0, 0, 0), forward=(0, 0, -1), across=(1, 0, 0)),
    }
    result = support.hand_result(
        **{side: support.hand(positions) for side, positions in hands.items()}
    )
    points = named(step(result, upright=True).scene.points)

    # Seen from the camera at +Z, a palm that faces it has its thumb outward:
    # to the right for the right hand, to the left for the left hand.
    index, little = 6, 21  # the index and little metacarpals
    for side, outward in (("right", 1.0), ("left", -1.0)):
        joints = points[f"hand_{side}/joints"].positions
        assert np.sign(joints[index][0] - joints[little][0]) == outward, side


def test_upright_palm_stays_put_while_a_finger_curls():
    open_hand = glove_hand(wrist=(0, 0, 0), forward=(0, 0, -1), across=(-1, 0, 0))
    curled = open_hand.copy()
    middle_tip, middle_distal, middle_intermediate = 15, 14, 13
    curled[middle_intermediate] += (0, -0.02, 0.01)
    curled[middle_distal] += (0, -0.04, 0.04)
    curled[middle_tip] += (0, -0.04, 0.08)

    def upright(positions):
        frame = step(support.hand_result(right=support.hand(positions)), upright=True)
        return named(frame.scene.points)["hand_right/joints"].positions

    still = [joint for joint in range(26) if joint not in (13, 14, 15)]
    np.testing.assert_allclose(
        upright(curled)[still], upright(open_hand)[still], atol=1e-6
    )


def test_upright_hands_do_not_overlap():
    positions = glove_hand(wrist=(0, 0, 0), forward=(0, 0, -1), across=(1, 0, 0))
    result = support.hand_result(
        left=support.hand(positions), right=support.hand(positions)
    )
    points = named(step(result, upright=True).scene.points)

    left = points["hand_left/joints"].positions
    right = points["hand_right/joints"].positions
    assert left[:, 0].max() < right[:, 0].min()


def test_world_frame_leaves_positions_alone():
    positions = glove_hand(wrist=(0.3, 1.2, -0.4), forward=(0, 0, -1), across=(1, 0, 0))
    frame = step(support.hand_result(left=support.hand(positions)))

    np.testing.assert_array_equal(
        named(frame.scene.points)["hand_left/joints"].positions, positions
    )
