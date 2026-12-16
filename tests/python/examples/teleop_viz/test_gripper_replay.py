# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated recordings replayed into the gripper view through the real TeleopSession."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import fixtures
import session_support as support
from isaaccapture.teleop_session_manager import SessionMode, TeleopSession
from isaaccapture_examples.teleop_viz import cli
from isaaccapture_examples.teleop_viz.app import Runtime, main
from isaaccapture_examples.teleop_viz.gripper_state import DEFAULT_WORKSPACE
from isaaccapture_examples.teleop_viz.session import build_config, read_recording

FRAMES = 70  # more than one fixture cycle


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("recordings") / "gripper.mcap"
    return fixtures.write_gripper_recording(path, FRAMES)


def replay_argv(recording, *extra: str) -> list[str]:
    return [
        "teleop_viz",
        "--view",
        "gripper",
        "--replay",
        str(recording),
        "--fps",
        "0",
        *extra,
    ]


def replayed(recording, *flags: str):
    """Each frame the view shows for the recording, replayed with ``flags``."""
    view = cli.build_view(cli.parse(replay_argv(recording, *flags)))
    config = build_config(view, replay=recording)
    assert config.mode is SessionMode.REPLAY
    assert config.plugins == []
    with view, TeleopSession(config) as session:
        for frame in range(read_recording(recording).frames):
            yield frame, view.step(session.step(), 1 / 60)


def same_rotation(actual_xyzw, expected_xyzw) -> None:
    np.testing.assert_allclose(
        Rotation.from_quat(actual_xyzw).as_matrix(),
        Rotation.from_quat(expected_xyzw).as_matrix(),
        atol=1e-6,
    )


@pytest.mark.parametrize("side", fixtures.SIDES)
def test_controller_recording_puts_the_gripper_at_the_recorded_grip(recording, side):
    closed = 0
    for frame, shown in replayed(recording, "--input", "controller", "--side", side):
        position, _aim, trigger = fixtures.controller(side, frame)
        (axes,) = shown.scene.frames
        np.testing.assert_allclose(
            axes.position, position, atol=1e-6, err_msg=f"frame {frame}"
        )
        same_rotation(axes.orientation_xyzw, fixtures.grip_orientation(frame))
        # The trigger closes the gripper above half way.
        assert shown.status["target"]["opening"] == (0.0 if trigger > 0.5 else 1.0)
        assert shown.status["input_active"] is True
        closed += trigger > 0.5

    assert 0 < closed < FRAMES, "the recording shows the gripper open and closed"


def test_se3_recording_puts_the_gripper_at_the_recorded_pose(recording):
    flags = ["--input", "controller-se3", "--collection-id", fixtures.SE3_COLLECTION]
    expected = (DEFAULT_WORKSPACE.center, fixtures.IDENTITY_XYZW)
    lost = silent = 0

    for frame, shown in replayed(recording, *flags):
        tracked = fixtures.se3_tracker(frame)
        active = tracked is not None and tracked[2]
        if active:
            expected = tracked[:2]
        # While the tracker is lost or silent the gripper stays where it was.
        (axes,) = shown.scene.frames
        np.testing.assert_allclose(
            axes.position, expected[0], atol=1e-6, err_msg=f"frame {frame}"
        )
        same_rotation(axes.orientation_xyzw, expected[1])
        assert shown.status["input_active"] is active, f"frame {frame}"
        lost += tracked is not None and not tracked[2]
        silent += tracked is None

    assert lost == len(fixtures.SE3_LOST)
    assert silent == len(fixtures.SE3_SILENT)


def test_se3_recording_is_found_by_its_collection(recording):
    flags = ["--input", "controller-se3", "--collection-id", "another_tracker"]

    shown = [frame for _index, frame in replayed(recording, *flags)]

    assert not any(frame.status["input_active"] for frame in shown)


def test_hand_view_recording_drives_the_gripper_from_the_wrist(tmp_path):
    recording = fixtures.write_hand_recording(tmp_path / "hand.mcap", FRAMES)
    expected = DEFAULT_WORKSPACE.center

    for frame, shown in replayed(recording, "--input", "hand"):
        tracked = fixtures.hand("right", frame)
        if tracked is not None:
            expected = tracked[0][1]  # the wrist joint
        np.testing.assert_allclose(
            shown.scene.frames[0].position,
            expected,
            atol=1e-6,
            err_msg=f"frame {frame}",
        )
        assert shown.status["input_active"] is (tracked is not None)


def test_gripper_replay_runs_to_the_end_and_reports_json(recording, capsys):
    server = support.RecordingServer()

    def cloudxr(args):
        raise AssertionError("a replay started the CloudXR launcher")

    runtime = Runtime(cloudxr=cloudxr, viser_server=lambda host, port: server)
    argv = replay_argv(recording, "--input", "controller", "--status", "json")

    assert main(argv, runtime) == 0

    start, first, *_frames, end = [
        json.loads(line) for line in capsys.readouterr().out.splitlines()
    ]
    assert (start["view"], start["mode"]) == ("gripper", "replay")
    # The gripper needs its input in a replay too: it picks the channels to read.
    assert start["input"] == "controller"
    position, _aim, _trigger = fixtures.controller("right", 0)
    assert first["view"]["mode"] == "controller"
    assert first["view"]["modes"] == ["controller"]
    assert first["view"]["input_active"] is True
    np.testing.assert_allclose(first["view"]["target"]["position"], position, atol=1e-4)
    assert end == {"event": "exit", "frames": FRAMES, "reason": "eof"}
    for name in (
        "/gripper/axes",
        "/gripper/wire",
        "/workspace",
        "/controller_right/grip",
    ):
        assert name in server.visible()
