# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the body view puts in the scene for a given session result."""

import json

import numpy as np
import pytest

import fixtures
import session_support as support
from isaaccapture_examples.teleop_viz import cli
from isaaccapture_examples.teleop_viz.app import main

PARENT = fixtures.BODY_PARENT
LEFT_HAND, RIGHT_HAND = 22, 23


def view(*extra: str):
    return cli.build_view(cli.parse(["teleop_viz", "--view", "body", *extra]))


def step(result: dict, *extra: str):
    return view(*extra).step(result, 0.0)


def named(items) -> dict:
    return {item.name: item for item in items}


def rows(array) -> set:
    return {tuple(np.round(row, 5)) for row in np.asarray(array).reshape(-1, 3)}


def drawn_bones(segments, positions) -> set:
    """The (parent, child) joint pairs ``segments`` join, found by position."""
    joint_of = {tuple(np.round(row, 5)): joint for joint, row in enumerate(positions)}
    return {
        (joint_of[tuple(np.round(start, 5))], joint_of[tuple(np.round(end, 5))])
        for start, end in segments
    }


def test_full_body_draws_every_joint_and_bone():
    positions = support.body_positions()
    frame = step(support.body_result(body=support.body(positions)))

    joints = named(frame.scene.points)["body/joints"]
    bones = named(frame.scene.segments)["body/bones"]
    np.testing.assert_array_equal(joints.positions, positions)
    assert bones.segments.shape == (len(PARENT), 2, 3)
    assert drawn_bones(bones.segments, positions) == {
        (parent, child) for child, parent in PARENT.items()
    }
    assert frame.status["body"] == {"active": True, "joints_valid": 24}


def test_invalid_joints_and_their_bones_are_absent():
    positions = support.body_positions()
    invalid = (4, 12)  # left knee, neck
    frame = step(support.body_result(body=support.body(positions, invalid=invalid)))

    joints = named(frame.scene.points)["body/joints"]
    bones = named(frame.scene.segments)["body/bones"]
    assert not rows(positions[list(invalid)]) & rows(joints.positions)
    assert joints.positions.shape == (22, 3)
    # (1, 4), (4, 7), (9, 12) and (12, 15) each touch an invalid joint.
    assert bones.segments.shape == (len(PARENT) - 4, 2, 3)
    assert not rows(positions[list(invalid)]) & rows(bones.segments)
    assert frame.status["body"] == {"active": True, "joints_valid": 22}


def test_both_hand_joints_invalid_leaves_the_rest_of_the_arms():
    # Xsens reports its two hand joints as invalid on every frame.
    positions = support.body_positions()
    invalid = (LEFT_HAND, RIGHT_HAND)
    frame = step(support.body_result(body=support.body(positions, invalid=invalid)))

    joints = named(frame.scene.points)["body/joints"]
    bones = named(frame.scene.segments)["body/bones"]
    assert joints.positions.shape == (22, 3)
    assert drawn_bones(bones.segments, positions) == {
        (parent, child) for child, parent in PARENT.items() if child not in invalid
    }
    assert frame.status["body"] == {"active": True, "joints_valid": 22}


def test_inactive_body_contributes_nothing():
    frame = step(support.body_result(body=None))

    assert frame.scene.points == () and frame.scene.segments == ()
    assert frame.scene.floor_y is None
    assert not any("body" in label for label in frame.scene.labels)
    assert frame.status["body"] == {"active": False, "joints_valid": 0}


def test_body_with_no_valid_joint_contributes_nothing():
    frame = step(support.body_result(body=support.body(invalid=range(24))))

    assert frame.scene.points == () and frame.scene.segments == ()
    assert frame.scene.floor_y is None
    assert frame.status["body"] == {"active": True, "joints_valid": 0}


def test_body_is_looked_at_from_outside_and_not_from_its_own_head():
    frame = step(support.body_result(body=support.body(support.body_positions())))

    assert frame.scene.from_head is False


def test_floor_is_the_lowest_valid_joint():
    positions = support.body_positions(offset=(0.0, 1.0, 0.0))  # joint 0 is lowest
    positions[0, 1] = -3.0
    result = support.body_result(body=support.body(positions))
    assert step(result).scene.floor_y == pytest.approx(-3.0)

    # With that joint invalid, the next lowest one (joint 1, at 1.02 m) is the floor.
    result = support.body_result(body=support.body(positions, invalid=(0,)))
    assert step(result).scene.floor_y == pytest.approx(1.02)


def test_hands_and_head_are_drawn_beside_the_body():
    result = support.body_result(
        body=support.body(),
        left=support.hand(),
        head=support.head(position=(0.1, 1.7, -0.2)),
    )
    frame = step(result)

    assert {"body/joints", "hand_left/joints"} <= set(named(frame.scene.points))
    (head,) = frame.scene.frames
    np.testing.assert_allclose(head.position, (0.1, 1.7, -0.2))
    assert frame.status == {
        "body": {"active": True, "joints_valid": 24},
        "hand_left": {"active": True, "joints_valid": 26},
        "hand_right": {"active": False, "joints_valid": 0},
        "head": True,
    }


def test_no_hand_input_leaves_hands_out_of_the_view():
    no_hands = view("--hand-input", "none")
    result = support.body_result(body=support.body(), head=support.head(), hands=False)

    frame = no_hands.step(result, 0.0)

    assert set(support.leaf_sources(no_hands)) == {"full_body", "head"}
    assert set(named(frame.scene.points)) == {"body/joints"}
    assert frame.status == {
        "body": {"active": True, "joints_valid": 24},
        "head": True,
    }
    assert set(support.leaf_sources(view())) == {"full_body", "hands", "head"}


def test_hand_frame_option_reaches_the_hands():
    left_in_the_world = support.hand(support.hand_positions(offset=(0.3, 1.2, -0.4)))
    result = support.body_result(body=support.body(), left=left_in_the_world)

    world = step(result)
    upright = step(result, "--hand-frame", "upright")

    wrist = 1  # OpenXR hand joint
    world_wrist = named(world.scene.points)["hand_left/joints"].positions[wrist]
    upright_wrist = named(upright.scene.points)["hand_left/joints"].positions[wrist]
    assert world_wrist[0] > 0, "the hand is where the device reports it"
    assert upright_wrist[0] < 0, "upright puts the left hand left of centre"


def test_live_run_reports_the_body_and_draws_it(capsys):
    session = support.FakeSession(
        [support.body_result(body=support.body(invalid=(LEFT_HAND, RIGHT_HAND)))]
    )
    server = support.RecordingServer()

    code = main(
        ["teleop_viz", "--view", "body", "--frames", "3", "--status", "json"],
        support.fake_runtime(session, server),
    )

    assert code == 0
    start, frame, end = [
        json.loads(line) for line in capsys.readouterr().out.splitlines()
    ]
    assert (start["view"], start["input"], start["mode"]) == ("body", "pico", "live")
    assert frame["view"] == {
        "body": {"active": True, "joints_valid": 22},
        "hand_left": {"active": False, "joints_valid": 0},
        "hand_right": {"active": False, "joints_valid": 0},
        "head": False,
    }
    assert end == {"event": "exit", "frames": 3, "reason": "frames"}
    assert server.nodes["/body/joints"].points.shape == (22, 3)
