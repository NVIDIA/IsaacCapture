# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A generated body recording replayed through the real TeleopSession."""

import json

import numpy as np
import pytest

import fixtures
import session_support as support
from isaaccapture.teleop_session_manager import SessionMode, TeleopSession
from isaaccapture_examples.teleop_viz import cli
from isaaccapture_examples.teleop_viz.app import Runtime, main
from isaaccapture_examples.teleop_viz.session import build_config, read_recording

FRAMES = 70  # more than one fixture cycle, so every kind of frame is replayed


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("recordings") / "body.mcap"
    return fixtures.write_body_recording(path, FRAMES)


def replay_runtime(server) -> Runtime:
    """The real session, a stand-in viser server, and a CloudXR that must stay off."""

    def cloudxr(args):
        raise AssertionError("a replay started the CloudXR launcher")

    return Runtime(cloudxr=cloudxr, viser_server=lambda host, port: server)


def replay_argv(recording, *extra: str) -> list[str]:
    return [
        "teleop_viz",
        "--view",
        "body",
        "--replay",
        str(recording),
        "--fps",
        "0",
        *extra,
    ]


def drawn(scene, name: str):
    found = [item for item in (*scene.points, *scene.segments) if item.name == name]
    return found[0] if found else None


def bone_count(valid) -> int:
    """Bones with both ends valid, by the documented parent of each joint."""
    return sum(
        bool(valid[parent] and valid[child])
        for child, parent in fixtures.BODY_PARENT.items()
    )


def test_every_replayed_frame_shows_the_recorded_body(recording):
    view = cli.build_view(cli.parse(replay_argv(recording)))
    config = build_config(view, replay=recording)
    assert config.mode is SessionMode.REPLAY
    assert config.plugins == []

    inactive = no_hands = legs = 0
    with TeleopSession(config) as session:
        for frame in range(read_recording(recording).frames):
            shown = view.step(session.step(), 0.0)
            expected = fixtures.body(frame)
            joints = drawn(shown.scene, "body/joints")
            bones = drawn(shown.scene, "body/bones")
            if expected is None:
                assert joints is None, f"frame {frame}: inactive body drawn"
                assert shown.scene.floor_y is None
                assert shown.status["body"] == {"active": False, "joints_valid": 0}
                inactive += 1
            else:
                positions, valid = expected
                np.testing.assert_allclose(
                    joints.positions, positions[valid], atol=1e-6, err_msg=f"{frame}"
                )
                assert len(bones.segments) == bone_count(valid), f"frame {frame}"
                assert shown.scene.floor_y == pytest.approx(
                    positions[valid, 1].min(), abs=1e-6
                )
                assert shown.status["body"] == {
                    "active": True,
                    "joints_valid": int(valid.sum()),
                }
                no_hands += not valid[list(fixtures.BODY_NO_HANDS_JOINTS)].any()
                legs += not valid[list(fixtures.BODY_LEG_INVALID_JOINTS)].any()
            for side in fixtures.SIDES:
                hand = fixtures.hand(side, frame)
                shown_hand = drawn(shown.scene, f"hand_{side}/joints")
                if hand is None:
                    assert shown_hand is None, f"frame {frame}: inactive {side} hand"
                else:
                    positions, valid = hand
                    np.testing.assert_allclose(
                        shown_hand.positions, positions[valid], atol=1e-6
                    )
            head_position, head_orientation = fixtures.head(frame)
            (head,) = shown.scene.frames
            np.testing.assert_allclose(head.position, head_position, atol=1e-6)
            np.testing.assert_allclose(
                head.orientation_xyzw, head_orientation, atol=1e-6
            )

    assert inactive == len(fixtures.BODY_INACTIVE)
    assert no_hands == len(fixtures.BODY_NO_HANDS)
    assert legs == len(fixtures.BODY_LEG_INVALID)


def test_replay_stops_at_the_end_of_the_recording(recording, capsys):
    server = support.RecordingServer()

    code = main(replay_argv(recording, "--status", "json"), replay_runtime(server))

    assert code == 0
    start, *frames, end = [
        json.loads(line) for line in capsys.readouterr().out.splitlines()
    ]
    assert (start["view"], start["mode"], start["input"]) == ("body", "replay", None)
    assert frames[0]["view"]["body"] == {"active": True, "joints_valid": 24}
    assert end == {"event": "exit", "frames": FRAMES, "reason": "eof"}
    last, valid = fixtures.body(FRAMES - 1)
    np.testing.assert_allclose(
        server.nodes["/body/joints"].points, last[valid], atol=1e-6
    )


def test_replay_ignores_the_vendor_and_the_plugins(recording, plugin_dir):
    server = support.RecordingServer()
    argv = replay_argv(
        recording,
        "--input",
        "noitom",
        "--hand-input",
        "manus",
        "--plugin-dir",
        str(plugin_dir),
        "--frames",
        "1",
    )

    assert main(argv, replay_runtime(server)) == 0


def test_recording_made_without_hands_replays_with_or_without_a_hand_input(tmp_path):
    handless = fixtures.write_body_recording(tmp_path / "handless.mcap", 3, hands=False)
    for extra in ((), ("--hand-input", "none")):
        server = support.RecordingServer()

        code = main(replay_argv(handless, *extra), replay_runtime(server))

        assert code == 0
        assert "/body/joints" in server.visible()
        assert not any(name.startswith("/hand_") for name in server.visible())
