# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A generated recording replayed through the real TeleopSession."""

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
    path = tmp_path_factory.mktemp("recordings") / "hand.mcap"
    return fixtures.write_hand_recording(path, FRAMES)


def replay_runtime(server) -> Runtime:
    """The real session, a stand-in viser server, and a CloudXR that must stay off."""

    def cloudxr(args):
        raise AssertionError("a replay started the CloudXR launcher")

    return Runtime(cloudxr=cloudxr, viser_server=lambda host, port: server)


def replay_argv(recording, *extra: str) -> list[str]:
    return [
        "teleop_viz",
        "--view",
        "hand",
        "--replay",
        str(recording),
        "--fps",
        "0",
        *extra,
    ]


def joints(scene, side: str):
    found = [item for item in scene.points if item.name == f"hand_{side}/joints"]
    return found[0].positions if found else None


def test_every_replayed_frame_shows_the_recorded_hands(recording):
    view = cli.build_view(cli.parse(replay_argv(recording)))
    config = build_config(view, replay=recording)
    assert config.mode is SessionMode.REPLAY
    assert config.plugins == []

    inactive = partial_hands = 0
    with TeleopSession(config) as session:
        for frame in range(read_recording(recording).frames):
            shown = view.step(session.step(), 0.0)
            for side in fixtures.SIDES:
                expected = fixtures.hand(side, frame)
                drawn = joints(shown.scene, side)
                if expected is None:
                    assert drawn is None, f"frame {frame}: inactive {side} hand drawn"
                    assert shown.status[f"hand_{side}"]["active"] is False
                    inactive += 1
                    continue
                positions, valid = expected
                np.testing.assert_allclose(
                    drawn, positions[valid], atol=1e-6, err_msg=f"frame {frame} {side}"
                )
                partial_hands += not valid.all()
            head_position, head_orientation = fixtures.head(frame)
            (head,) = shown.scene.frames
            np.testing.assert_allclose(head.position, head_position, atol=1e-6)
            np.testing.assert_allclose(
                head.orientation_xyzw, head_orientation, atol=1e-6
            )
            grips = {
                item.name: item.positions[0]
                for item in shown.scene.points
                if item.name.endswith("/grip")
            }
            for side in fixtures.SIDES:
                grip, _aim, _trigger = fixtures.controller(side, frame)
                np.testing.assert_allclose(
                    grips[f"controller_{side}/grip"], grip, atol=1e-6
                )

    assert inactive == len(fixtures.RIGHT_INACTIVE)
    assert partial_hands == len(fixtures.LEFT_INVALID)


def test_recording_length_and_period_are_read_from_the_file(recording):
    found = read_recording(recording)

    assert found.frames == FRAMES
    assert found.period == pytest.approx(fixtures.PERIOD_NS / 1e9)


def test_replay_stops_at_the_end_of_the_recording(recording, capsys):
    server = support.RecordingServer()

    code = main(replay_argv(recording, "--status", "json"), replay_runtime(server))

    assert code == 0
    start, *_frames, end = [
        json.loads(line) for line in capsys.readouterr().out.splitlines()
    ]
    assert start["mode"] == "replay"
    assert start["input"] is None
    assert end == {"event": "exit", "frames": FRAMES, "reason": "eof"}
    last_left, _valid = fixtures.hand("left", FRAMES - 1)
    np.testing.assert_allclose(
        server.nodes["/hand_left/joints"].points, last_left, atol=1e-6
    )


def test_loop_starts_the_recording_over(recording, capsys):
    server = support.RecordingServer()
    frames = FRAMES + 12

    main(
        replay_argv(recording, "--loop", "--frames", str(frames), "--status", "json"),
        replay_runtime(server),
    )

    end = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert end == {"event": "exit", "frames": frames, "reason": "frames"}
    wrapped_left, _valid = fixtures.hand("left", 12 - 1)
    np.testing.assert_allclose(
        server.nodes["/hand_left/joints"].points, wrapped_left, atol=1e-6
    )


def test_replay_ignores_the_input_plugin(recording, plugin_dir, capsys):
    server = support.RecordingServer()
    argv = replay_argv(recording, "--input", "wuji", "--plugin-dir", str(plugin_dir))

    assert main([*argv, "--frames", "1"], replay_runtime(server)) == 0


def test_missing_recording_is_a_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        main(replay_argv(tmp_path / "absent.mcap"), replay_runtime(None))

    assert stop.value.code == 2
    assert "absent.mcap" in capsys.readouterr().err


def test_empty_recording_is_a_usage_error(tmp_path, capsys):
    empty = fixtures.write_hand_recording(tmp_path / "empty.mcap", frames=0)

    with pytest.raises(SystemExit) as stop:
        main(replay_argv(empty), replay_runtime(None))

    assert stop.value.code == 2
    assert "no messages" in capsys.readouterr().err


def test_file_that_is_not_a_recording_is_a_usage_error(tmp_path, capsys):
    notes = tmp_path / "notes.mcap"
    notes.write_text("not a recording")

    with pytest.raises(SystemExit) as stop:
        main(replay_argv(notes), replay_runtime(None))

    assert stop.value.code == 2
    assert "notes.mcap" in capsys.readouterr().err


def test_loop_without_replay_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["teleop_viz", "--view", "hand", "--loop"], replay_runtime(None))

    assert stop.value.code == 2


def test_record_and_replay_exclude_each_other(recording, tmp_path, capsys):
    argv = replay_argv(recording, "--record", str(tmp_path / "out.mcap"))

    with pytest.raises(SystemExit) as stop:
        main(argv, replay_runtime(None))

    assert stop.value.code == 2
