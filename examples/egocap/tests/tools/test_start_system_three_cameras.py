# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import test_start_system as one_camera
import yaml

from egocap.calibration.files import (
    HEAD_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    RIGHT_WRIST_INTRINSICS,
    ROLE_INTRINSICS,
    load_intrinsics,
)
from egocap.calibration.rectification_files import read_streams_state
from egocap.calibration.rectify import OutputGeometry, RemapTableError, plan_rectification
from egocap_web.operator_settings import OperatorSettingsStore

# The one-camera tests' fakes, fixtures and helpers are these runs' too: the same launcher, more streams.
ss = one_camera.ss
rectify_helpers = one_camera.rectify_helpers
recorded_main = one_camera.recorded_main
station_calibration = one_camera.station_calibration
_entry, _save_plan, _child, _state = one_camera._entry, one_camera._save_plan, one_camera._child, one_camera._state

CAMERA_STREAMER = ss.REPO_ROOT / "examples" / "integrations" / "camera_streamer"
EXAMPLE_PROFILE = ss.EGOCAP_ROOT / "configs" / "three-camera-settings.example.yaml"

#: Each stream of the three-camera profile: its id, the picture size it sends, and the role the run gives it.
STREAMS = (
    ("head", (640, 496), "ego"),
    ("left_wrist", (640, 480), "wrist_left"),
    ("right_wrist", (640, 496), "wrist_right"),
)
STREAM_IDS = tuple(name for name, _size, _role in STREAMS)
ROLE_ARGS = [arg for name, _size, role in STREAMS for arg in ("--stream-role", f"{name}={role}")]
TRACKS = {"head": "sensing-head", "left_wrist": "sensing-left_wrist", "right_wrist": "sensing-right_wrist"}
#: A different view saved for each role, so a table made from another role's entry would not pass for its own.
PLAN = {
    "ego": _entry(),
    "wrist_left": _entry(output_size_wh=[320, 240]),
    "wrist_right": _entry(output_size_wh=[400, 300], balance=0.1, allow_border=True),
}
IDENTIFY_HINT = (
    "identify the cameras on the page's Settings, Station tab, then start the stack again to apply the roles"
)


def _stream(name: str, device: int, size, **output) -> dict:
    described = {"codec": "hevc", "fps": 30, "bitrate_mbps": 4, "width": size[0], "height": size[1], **output}
    return {"id": name, "type": "mono", "cameras": [{"device": device, "mode": 0}], "output": described}


def _profile(tmp_path: Path, mutate=None) -> Path:
    config = yaml.safe_load(ss.DEFAULT_SENDER_CONFIG.read_text())
    config["streams"] = [_stream(name, device, size) for device, (name, size, _role) in enumerate(STREAMS)]
    if mutate is not None:
        mutate(config)
    path = tmp_path / "three-cameras.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def _lenses() -> dict[str, dict]:
    """A lens of its own for each role, each stamped for the stream that fills the role: two fisheyes of
    different focal lengths and a radial-tangential lens of another picture size."""
    longer = rectify_helpers.camera_matrix(300.0, 330.0, 250.0)
    return {
        "ego": rectify_helpers.fisheye_record(camera="head"),
        "wrist_left": rectify_helpers.good_record(camera="left_wrist"),
        "wrist_right": rectify_helpers.fisheye_record(camera="right_wrist", K=longer.tolist()),
    }


def _calibrate_all(directory: Path, **changes) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for role, record in {**_lenses(), **changes}.items():
        if record is not None:
            (directory / ROLE_INTRINSICS[role]).write_text(json.dumps(record))


def _argv(profile: Path, *more: str, roles=ROLE_ARGS) -> list[str]:
    return [*one_camera.ORIN_ARGV, "--sender-config", str(profile), *roles, *more]


def _save_roles(settings: Path, pairs=ROLE_ARGS) -> None:
    """The camera setup as an earlier start left it, holding the roles the flags say: such a start saves none,
    so what refuses it is the check of the calibration and not the one a save of roles goes through."""
    roles = dict(reversed(pair.split("=")) for pair in pairs if "=" in pair)
    OperatorSettingsStore(settings).update({"camera_roles": roles}, None, None)


def _refused(recorded, capsys, argv) -> str:
    """Run a start that must be stopped; returns what it said, having deployed and started nothing."""
    assert ss.main(argv) == 1
    assert recorded.children == [] and recorded.deploys == []
    assert list(recorded.workdir.glob("*.icrmap")) == []
    return capsys.readouterr().err


def _geometry(role: str) -> OutputGeometry:
    return OutputGeometry.from_record(PLAN[role])


def _planned(directory: Path, role: str, size):
    return plan_rectification(load_intrinsics(directory / ROLE_INTRINSICS[role]), size, _geometry(role))


# --- the whole chain for three cameras -------------------------------------------------------------------------


def test_three_streams_start_one_sender_one_receiver_and_one_bridge_in_the_order_of_one_stream(
    recorded_main, station_calibration, tmp_path: Path
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    workdir = recorded_main.workdir
    names = [child.name for child in recorded_main.children]
    assert names == ["sender", "livekit", "capture-server", "backend", "receiver", "bridge", "timesync-follower"]
    # One deployment and one sender process for all three cameras: the sender takes them from one file.
    to_the_orin = [command[3:] for command in recorded_main.deploys if str(command[1]) == str(ss.DEPLOY_SCRIPT)]
    assert to_the_orin == [
        ["stop"],
        ["stop-daemon"],
        ["deploy", "--with-sipl", "--replace", "--name", "egocap-start"],
        ["stop"],
    ]
    assert _child(recorded_main, "sender").command == [
        sys.executable,
        str(ss.DEPLOY_SCRIPT),
        "user@192.0.2.10",
        "run",
        "--name",
        "egocap-start",
        "--config",
        str(workdir / "sender.yaml"),
        "--seconds",
        "3600",
    ]
    assert _child(recorded_main, "receiver").command[-2:] == ["--config", str(workdir / "receiver.yaml")]


def test_the_bridge_is_given_a_stream_and_a_rectify_step_for_each_camera_with_its_own_table(
    recorded_main, station_calibration, tmp_path: Path
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    workdir = recorded_main.workdir
    assert _child(recorded_main, "bridge").command == [
        "b",
        "--livekit-url",
        "ws://127.0.0.1:7880",
        "--livekit-token-file",
        str(workdir / "publisher-token.txt"),
        "--socket",
        str(workdir / "camera_receiver.sock"),
        "--stream",
        "head=sensing-head:1",
        "--gpu-step",
        f"head:rectify={workdir / 'rectify_ego.icrmap'}",
        "--stream",
        "left_wrist=sensing-left_wrist:1",
        "--gpu-step",
        f"left_wrist:rectify={workdir / 'rectify_wrist_left.icrmap'}",
        "--stream",
        "right_wrist=sensing-right_wrist:1",
        "--gpu-step",
        f"right_wrist:rectify={workdir / 'rectify_wrist_right.icrmap'}",
        "--fps",
        "30",
        "--nvenc-preset",
        "4",
        "--timestamp-basis",
        "capture_monotonic_us",
        "--chrony-sender",
        "192.0.2.10",
        "--chrony-sender-refid",
        "C000020A",
        "--chrony-pc-port",
        "12301",
    ]
    # No range flag: the bridge reads each stream's range and matrix from the receiver's catalog.
    assert "--source-full-range" not in _child(recorded_main, "bridge").command


def test_each_cameras_table_is_the_plan_of_its_own_calibration_its_own_size_and_its_own_saved_view(
    recorded_main, station_calibration, tmp_path: Path
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    plans = {role: _planned(station_calibration, role, size) for _name, size, role in STREAMS}
    for _name, size, role in STREAMS:
        table = recorded_main.tables[f"rectify_{role}.icrmap"]
        assert (table.source_size_wh, table.output_size_wh) == (size, tuple(PLAN[role]["output_size_wh"]))
        assert np.array_equal(table.map_x, plans[role].map_x) and np.array_equal(table.map_y, plans[role].map_y)
    # No two cameras' tables are the same remap: one camera's lens never corrects another's picture.
    assert len({plan.plan_id for plan in plans.values()}) == 3
    assert not np.array_equal(plans["ego"].map_x[:300, :400], plans["wrist_right"].map_x[:300, :400])
    assert list(recorded_main.workdir.glob("*.icrmap")) == []


def test_the_receiver_config_lists_every_stream_in_the_senders_order_with_its_own_size_and_ipc_name(
    recorded_main, station_calibration, tmp_path: Path
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    workdir = recorded_main.workdir
    assert yaml.safe_load((workdir / "receiver.yaml").read_text()) == {
        "version": 1,
        "receiver": {
            "host": "192.0.2.10",
            "port": 5000,
            "gpu_id": 0,
            "max_record_bytes": 268435456,
            "stats_log_interval_s": 2,
        },
        "ipc": {
            "socket_path": str(workdir / "camera_receiver.sock"),
            "owner_name": "egocap_start_system",
            "queue_size": 1024,
        },
        "streams": [
            {
                "index": index,
                "name": name,
                "type": "mono",
                "width": size[0],
                "height": size[1],
                "output_format": "nv12",
                "ring_depth": 6,
                # Every stream states its colour, which the bridge refuses to start without: SIPL pictures
                # are full range, BT.709.
                "full_range": True,
                "color_matrix": "bt709",
                "ipc": {"mono": name},
            }
            for index, (name, size, _role) in enumerate(STREAMS)
        ],
    }


@pytest.mark.parametrize("scale_div", [1, 2])
def test_the_scale_divisor_sizes_every_camera_published_as_received_and_no_rectified_one(
    recorded_main, station_calibration, tmp_path: Path, scale_div
):
    # Only the head camera is rectified: its plan sets its size. The wrists are published as received, at the
    # divisor asked for, in the bridge's arguments, the descriptor and the streams state alike.
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, {"ego": PLAN["ego"]})
    assert ss.main(_argv(_profile(tmp_path), "--bridge-scale-div", str(scale_div))) == 0
    workdir = recorded_main.workdir
    bridge = _child(recorded_main, "bridge").command
    streams = [bridge[place + 1] for place, flag in enumerate(bridge) if flag == "--stream"]
    assert streams == [
        "head=sensing-head:1",
        f"left_wrist=sensing-left_wrist:{scale_div}",
        f"right_wrist=sensing-right_wrist:{scale_div}",
    ]
    declared = yaml.safe_load((workdir / "streams.yaml").read_text())["livekit"]["streams"]
    assert [(one["width"], one["height"]) for one in declared] == [
        (480, 360),
        (640 // scale_div, 480 // scale_div),
        (640 // scale_div, 496 // scale_div),
    ]
    cameras = json.loads((workdir / ss.STREAMS_STATE_FILE).read_text())["cameras"]
    assert [cameras[name]["divisor"] for name, _size, _role in STREAMS] == [1, scale_div, scale_div]
    assert cameras["left_wrist"]["published_size_wh"] == [640 // scale_div, 480 // scale_div]


def test_the_descriptor_declares_each_camera_under_its_ids_track_at_the_size_it_is_published_at(
    recorded_main, station_calibration, tmp_path: Path
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    assert yaml.safe_load((recorded_main.workdir / "streams.yaml").read_text()) == {
        "livekit": {
            "url": "ws://127.0.0.1:7880",
            "room": "egocap-room",
            "publisher": "egocap-bridge",
            "timestamp_basis": "capture_monotonic_us",
            "streams": [
                {"name": "head", "track": "sensing-head", "width": 480, "height": 360, "fps": 30},
                {"name": "left_wrist", "track": "sensing-left_wrist", "width": 320, "height": 240, "fps": 30},
                {"name": "right_wrist", "track": "sensing-right_wrist", "width": 400, "height": 300, "fps": 30},
            ],
        }
    }
    capture = _child(recorded_main, "capture-server").command
    assert capture[capture.index("--livekit-streams") + 1] == str(recorded_main.workdir / "streams.yaml")


def test_the_sender_is_uploaded_the_profile_with_all_three_streams_and_overrides_reach_every_stream(
    recorded_main, tmp_path: Path
):
    profile = _profile(tmp_path)
    assert ss.main(_argv(profile, "--fps", "15", "--bitrate-mbps", "3", "--sender-port", "5100")) == 0
    uploaded = yaml.safe_load((recorded_main.workdir / "sender.yaml").read_text())
    expected = yaml.safe_load(profile.read_text())
    expected["network"]["port"] = 5100
    for stream in expected["streams"]:
        stream["output"].update(fps=15, bitrate_mbps=3)
    assert uploaded == expected
    assert [stream["id"] for stream in uploaded["streams"]] == ["head", "left_wrist", "right_wrist"]
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--fps") + 1] == "15"
    declared = yaml.safe_load((recorded_main.workdir / "streams.yaml").read_text())["livekit"]["streams"]
    assert [stream["fps"] for stream in declared] == [15, 15, 15]
    assert yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["receiver"]["port"] == 5100


def test_the_streams_state_says_of_each_camera_its_role_its_sizes_and_the_calibration_it_was_corrected_with(
    recorded_main, station_calibration, tmp_path: Path
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    state = _state(recorded_main)
    assert state["version"] == 1 and state["no_rectify"] is False
    assert sorted(state["cameras"]) == ["head", "left_wrist", "right_wrist"]
    for name, size, role in STREAMS:
        camera = dict(state["cameras"][name])
        applied = camera.pop("rectification")
        assert camera == {
            "stream": name,
            "role": role,
            "source_size_wh": list(size),
            "divisor": 1,
            "published_size_wh": PLAN[role]["output_size_wh"],
        }
        plan = _planned(station_calibration, role, size)
        lens = station_calibration / ROLE_INTRINSICS[role]
        table = applied.pop("table")
        assert applied == plan.metadata(
            calibration_file=ROLE_INTRINSICS[role],
            calibration_sha256=hashlib.sha256(lens.read_bytes()).hexdigest(),
        )
        assert applied["K"] == plan.K.tolist() and applied["image_size_wh"] == PLAN[role]["output_size_wh"]
        assert table["file"] == f"rectify_{role}.icrmap"
    files = {state["cameras"][name]["rectification"]["calibration"]["file"] for name, _size, _role in STREAMS}
    assert files == {HEAD_INTRINSICS, LEFT_WRIST_INTRINSICS, RIGHT_WRIST_INTRINSICS}
    # The library's reader, which the backend uses, finds each camera corrected and its own corrected camera.
    read = read_streams_state(recorded_main.workdir / ss.STREAMS_STATE_FILE)
    assert all(read.rectified(name) for name, _size, _role in STREAMS)
    matrices = [read.corrected_camera(name).K.tolist() for name, _size, _role in STREAMS]
    assert matrices[0] != matrices[1] != matrices[2] != matrices[0]
    assert sorted(read.session_record()["cameras"]) == ["head", "left_wrist", "right_wrist"]


def test_what_becomes_of_each_stream_is_printed_with_its_role_its_size_and_its_track(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, {"ego": PLAN["ego"], "wrist_right": PLAN["wrist_right"]})
    profile = _profile(tmp_path)
    assert ss.main(_argv(profile)) == 0
    out = capsys.readouterr().out
    workdir = recorded_main.workdir
    assert "stream 'head': ego, 640x496, track sensing-head\n" in out
    assert "stream 'left_wrist': wrist_left, 640x480, track sensing-left_wrist\n" in out
    assert "stream 'right_wrist': wrist_right, 640x496, track sensing-right_wrist\n" in out
    assert "stream 'head': rectified as ego, 640x496 to 480x360, field of view " in out
    assert f"degrees; table {workdir / 'rectify_ego.icrmap'}\n" in out
    # Beside two corrected cameras, the one that is not corrected is said as a warning.
    assert "\nWARNING: stream 'left_wrist': published as received; no rectification is switched on for it\n" in out
    assert "stream 'right_wrist': rectified as wrist_right, 640x496 to 400x300, field of view " in out
    assert f"sender config {profile}: 3 streams at 30 fps, 12 Mbit/s in all " in out
    assert "('head' 4, 'left_wrist' 4, 'right_wrist' 4), release egocap-start\n" in out
    # The roles are said before the plans, so a refused plan is read against them.
    assert out.index("stream 'right_wrist': wrist_right, ") < out.index("stream 'head': rectified as ego")


def test_a_camera_whose_role_is_not_switched_on_is_published_as_received_beside_two_that_are_corrected(
    recorded_main, station_calibration, tmp_path: Path
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, {**PLAN, "wrist_left": _entry(enabled=False)})
    assert ss.main(_argv(_profile(tmp_path))) == 0
    workdir = recorded_main.workdir
    bridge = _child(recorded_main, "bridge").command
    at = bridge.index("--stream")
    assert bridge[at : bridge.index("--fps")] == [
        "--stream",
        "head=sensing-head:1",
        "--gpu-step",
        f"head:rectify={workdir / 'rectify_ego.icrmap'}",
        "--stream",
        "left_wrist=sensing-left_wrist:2",
        "--stream",
        "right_wrist=sensing-right_wrist:1",
        "--gpu-step",
        f"right_wrist:rectify={workdir / 'rectify_wrist_right.icrmap'}",
    ]
    cameras = _state(recorded_main)["cameras"]
    assert cameras["left_wrist"] == {
        "stream": "left_wrist",
        "role": "wrist_left",
        "source_size_wh": [640, 480],
        "divisor": 2,
        "published_size_wh": [320, 240],
        "rectification": None,
    }
    assert cameras["head"]["rectification"] is not None and cameras["right_wrist"]["rectification"] is not None
    assert sorted(recorded_main.tables) == ["rectify_ego.icrmap", "rectify_wrist_right.icrmap"]
    declared = yaml.safe_load((workdir / "streams.yaml").read_text())["livekit"]["streams"]
    assert [(stream["width"], stream["height"]) for stream in declared] == [(480, 360), (320, 240), (400, 300)]


def test_no_rectify_publishes_all_three_cameras_as_received_and_the_state_says_it_was_switched_off(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    # A plan that could not be built for any of them: no calibration is installed. It is not looked at.
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path), "--no-rectify")) == 0
    bridge = _child(recorded_main, "bridge").command
    assert "--gpu-step" not in bridge
    assert [bridge[at + 1] for at, word in enumerate(bridge) if word == "--stream"] == [
        "head=sensing-head:2",
        "left_wrist=sensing-left_wrist:2",
        "right_wrist=sensing-right_wrist:2",
    ]
    state = _state(recorded_main)
    assert state["no_rectify"] is True
    assert [state["cameras"][name]["rectification"] for name, _size, _role in STREAMS] == [None, None, None]
    assert [state["cameras"][name]["role"] for name, _size, _role in STREAMS] == [
        "ego",
        "wrist_left",
        "wrist_right",
    ]
    assert state["cameras"]["left_wrist"]["published_size_wh"] == [320, 240]
    out = capsys.readouterr().out
    assert "rectification is off (--no-rectify): the video is published as received" in out
    assert "stream 'left_wrist': wrist_left, 640x480, track sensing-left_wrist\n" in out


def test_skip_deploy_reuses_the_release_for_all_three_cameras_and_still_uploads_their_profile(
    recorded_main, tmp_path: Path
):
    assert ss.main(_argv(_profile(tmp_path), "--skip-deploy", "--release", "kept")) == 0
    to_the_orin = [command[3:] for command in recorded_main.deploys if str(command[1]) == str(ss.DEPLOY_SCRIPT)]
    assert to_the_orin == [["stop"], ["stop-daemon"], ["stop"]]
    sender = _child(recorded_main, "sender").command
    assert sender[3:7] == ["run", "--name", "kept", "--config"]
    assert len(yaml.safe_load(Path(sender[7]).read_text())["streams"]) == 3


def test_the_mock_chain_sends_and_bridges_all_three_streams_in_the_profiles_order(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    argv = [*one_camera._mock_chain(tmp_path, *STREAM_IDS), "--sender-config", str(_profile(tmp_path)), *ROLE_ARGS]
    assert ss.main(argv) == 0
    assert [child.name for child in recorded_main.children] == [
        "mock-sender",
        "livekit",
        "capture-server",
        "backend",
        "receiver",
        "bridge",
    ]
    assert _child(recorded_main, "mock-sender").command == [
        sys.executable,
        str(tmp_path / "mock_sender.py"),
        "--port",
        "5000",
        "--stream",
        "head:640x496@30",
        "--stream",
        "left_wrist:640x480@30",
        "--stream",
        "right_wrist:640x496@30",
    ]
    bridge = _child(recorded_main, "bridge").command
    assert bridge.count("--stream") == 3 and bridge.count("--gpu-step") == 3
    assert bridge[bridge.index("--fps") :] == [
        "--fps",
        "30",
        "--nvenc-preset",
        "4",
        "--timestamp-basis",
        "monotonic_us",
    ]
    # The mock sender's pictures are limited range, BT.601, and the receiver's config says so of each stream.
    received = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"]
    assert [(one["full_range"], one["color_matrix"]) for one in received] == [(False, "bt601")] * 3
    out = capsys.readouterr().out
    assert (
        "mock sender: 30 fps streams 'head', 'left_wrist', 'right_wrist', timestamps are frame-ready time\n" in out
    )


def test_mocking_only_the_head_of_three_cameras_is_refused_before_anything_starts(
    recorded_main, tmp_path: Path, capsys
):
    assert ss.main([*one_camera._mock_chain(tmp_path, "head"), "--sender-config", str(_profile(tmp_path))]) == 1
    assert "mixing mock and real cameras is not supported" in capsys.readouterr().err
    assert recorded_main.children == []


def test_without_the_camera_chain_a_three_stream_profile_bridges_nothing_and_the_state_has_no_cameras(
    recorded_main, tmp_path: Path
):
    assert ss.main([*one_camera.MOCK_TRACKING, "--sender-config", str(_profile(tmp_path)), *ROLE_ARGS]) == 0
    assert [child.name for child in recorded_main.children] == ["capture-server", "backend"]
    assert _state(recorded_main)["cameras"] == {}


# --- held against the real programs' own parsers ---------------------------------------------------------------


def _load(name: str, path: Path, monkeypatch, beside: bool = False):
    if beside:
        # The receiver imports its own modules by their bare names.
        monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


RECEIVER = CAMERA_STREAMER / "camera_receiver" / "camera_receiver.py"
MOCK_SENDER = CAMERA_STREAMER / "mock_sender" / "mock_sender.py"


@pytest.mark.skipif(not RECEIVER.is_file(), reason="the camera receiver is absent from this tree")
def test_the_real_receivers_parser_reads_the_three_stream_config_as_three_mono_streams_with_unique_ipc_names(
    recorded_main, tmp_path: Path, monkeypatch
):
    assert ss.main(_argv(_profile(tmp_path), "--no-rectify")) == 0
    receiver = _load("camera_receiver_real", RECEIVER, monkeypatch, beside=True)
    written = receiver._load_config(recorded_main.workdir / "receiver.yaml")
    parsed = [receiver._parse_stream_config(raw) for raw in written["streams"]]
    assert [(stream.index, stream.name, stream.stereo) for stream in parsed] == [
        (0, "head", False),
        (1, "left_wrist", False),
        (2, "right_wrist", False),
    ]
    assert [(stream.width, stream.height) for stream in parsed] == [size for _name, size, _role in STREAMS]
    assert [stream.ipc_names for stream in parsed] == [("head",), ("left_wrist",), ("right_wrist",)]
    assert [stream.output_format for stream in parsed] == ["nv12"] * 3


@pytest.mark.skipif(not MOCK_SENDER.is_file(), reason="the mock sender is absent from this tree")
def test_the_real_mock_senders_parser_takes_the_three_stream_command(recorded_main, tmp_path: Path, monkeypatch):
    argv = [*one_camera._mock_chain(tmp_path, *STREAM_IDS), "--sender-config", str(_profile(tmp_path)), *ROLE_ARGS]
    assert ss.main(argv) == 0
    mock = _load("mock_sender_real", MOCK_SENDER, monkeypatch)
    command = _child(recorded_main, "mock-sender").command
    specs = [mock.parse_stream_spec(command[at + 1]) for at, word in enumerate(command) if word == "--stream"]
    assert [(spec.name, spec.width, spec.height, spec.fps) for spec in specs] == [
        ("head", 640, 496, 30),
        ("left_wrist", 640, 480, 30),
        ("right_wrist", 640, 496, 30),
    ]


def test_capture_servers_own_loader_reads_the_three_stream_descriptor(
    recorded_main, station_calibration, tmp_path: Path
):
    from capture_server.livekit_streams import load_livekit_streams

    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    offered = load_livekit_streams(recorded_main.workdir / "streams.yaml")
    assert [(stream.name, stream.track, stream.width, stream.height, stream.fps) for stream in offered] == [
        ("head", "sensing-head", 480, 360, 30.0),
        ("left_wrist", "sensing-left_wrist", 320, 240, 30.0),
        ("right_wrist", "sensing-right_wrist", 400, 300, 30.0),
    ]
    assert {(stream.room, stream.publisher) for stream in offered} == {("egocap-room", "egocap-bridge")}


@pytest.mark.skipif(not one_camera.DEPLOY_TOOL.is_file(), reason="the deploy tool is absent from this tree")
def test_every_deploy_command_of_a_three_camera_start_is_accepted_by_the_real_deploy_tool(
    recorded_main, tmp_path: Path, monkeypatch
):
    tool = _load("deploy_sender_real_three", one_camera.DEPLOY_TOOL, monkeypatch)
    dispatched: list[str] = []
    for name in dir(tool):
        if name.startswith("cmd_"):
            monkeypatch.setattr(tool, name, lambda *a, _name=name, **k: dispatched.append(_name))
    assert ss.main(_argv(_profile(tmp_path), "--no-rectify")) == 0
    issued = [command[2:] for command in recorded_main.deploys if str(command[1]) == str(ss.DEPLOY_SCRIPT)]
    issued += [
        child.command[2:] for child in recorded_main.children if str(child.command[1]) == str(ss.DEPLOY_SCRIPT)
    ]
    for command in issued:
        assert tool.main(command) == 0, command
    assert dispatched.count("cmd_run") == 1 and dispatched.count("cmd_deploy") == 1


def _bridge_reading(command: list[str]) -> tuple[dict[str, tuple[str, int]], dict[str, str]]:
    """The bridge's own rules for its two repeatable flags, written out from its guide: a stream's DIV is cut at
    the last ":" and its NAME at the first "="; a step's value is cut at the first "=", and its stream ends at
    the last ":" before that."""
    streams, steps = {}, {}
    for at, word in enumerate(command):
        if word == "--stream":
            spec, _, divisor = command[at + 1].rpartition(":")
            name, _, track = spec.partition("=")
            streams[name] = (track, int(divisor))
        if word == "--gpu-step":
            head, _, argument = command[at + 1].partition("=")
            stream, _, step = head.rpartition(":")
            assert step == "rectify"
            steps[stream] = argument
    return streams, steps


def test_read_by_the_bridges_documented_rules_each_step_belongs_to_a_stream_the_command_names(
    recorded_main, station_calibration, tmp_path: Path
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    streams, steps = _bridge_reading(_child(recorded_main, "bridge").command)
    assert streams == {name: (TRACKS[name], 1) for name, _size, _role in STREAMS}
    workdir = recorded_main.workdir
    assert steps == {name: str(workdir / f"rectify_{role}.icrmap") for name, _size, role in STREAMS}


# --- which stream is which camera ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("roles", "without"),
    [
        ([], "'head', 'left_wrist' and 'right_wrist' have no camera role and are"),
        (["--stream-role", "head=ego"], "'left_wrist' and 'right_wrist' have no camera role and are"),
        (
            ["--stream-role", "head=ego", "--stream-role", "right_wrist=wrist_right"],
            "'left_wrist' has no camera role and is",
        ),
    ],
)
def test_a_stream_without_a_role_among_several_is_published_as_received_and_no_role_is_guessed(
    recorded_main, station_calibration, tmp_path: Path, capsys, roles, without
):
    # Every calibration and every entry is there: a guess by name or by order would correct, and could be wrong.
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path), roles=roles)) == 0
    assert f"{without} published as received: {IDENTIFY_HINT}\n" in capsys.readouterr().out
    given = {role.split("=")[0] for role in roles if "=" in role}
    state = read_streams_state(recorded_main.workdir / "streams_state.json")
    assert {name for name, camera in state.cameras.items() if camera.role is None} == {
        name for name, _size, _role in STREAMS if name not in given
    }
    assert {name for name, camera in state.cameras.items() if camera.rectified} == given


def test_a_stream_named_for_a_role_is_not_taken_for_it_either(recorded_main, tmp_path: Path, capsys):
    def named_for_roles(config):
        for stream, role in zip(config["streams"], ROLE_INTRINSICS, strict=True):
            stream["id"] = role

    assert ss.main(_argv(_profile(tmp_path, named_for_roles), roles=[])) == 0
    assert "'ego', 'wrist_left' and 'wrist_right' have no camera role" in capsys.readouterr().out
    state = read_streams_state(recorded_main.workdir / "streams_state.json")
    assert [camera.role for camera in state.cameras.values()] == [None, None, None]


@pytest.mark.parametrize(
    ("roles", "said"),
    [
        (
            ["head=ego", "left_wrist=ego", "right_wrist=wrist_right"],
            "--stream-role 'left_wrist=ego': each stream and each role may be given once",
        ),
        (
            ["head=ego", "left_wrist=wrist_left", "left_wrist=wrist_right"],
            "--stream-role 'left_wrist=wrist_right': each stream and each role may be given once",
        ),
        (
            ["head=ego", "left_wrist=wrist_left", "right_wrist=chest"],
            "--stream-role needs STREAM=ROLE with ROLE one of ego, wrist_left, wrist_right, got "
            "'right_wrist=chest'",
        ),
        (
            ["head=ego", "left_wrist=wrist_left", "wrist_right=wrist_right"],
            "--stream-role 'wrist_right=wrist_right' names a stream that is not bridged "
            "(head, left_wrist, right_wrist)",
        ),
    ],
)
def test_two_streams_on_one_role_a_role_given_twice_an_unknown_role_and_an_unknown_stream_are_refused(
    recorded_main, tmp_path: Path, capsys, roles, said
):
    given = [arg for pair in roles for arg in ("--stream-role", pair)]
    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path), roles=given)) == f"error: {said}\n"


def test_the_roles_decide_the_tables_and_the_ids_the_tracks_whatever_order_the_profile_lists_the_streams_in(
    recorded_main, station_calibration, tmp_path: Path
):
    def wrists_first(config):
        config["streams"] = [config["streams"][2], config["streams"][1], config["streams"][0]]

    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path, wrists_first))) == 0
    streams, steps = _bridge_reading(_child(recorded_main, "bridge").command)
    assert list(streams) == ["right_wrist", "left_wrist", "head"]
    assert streams == {name: (TRACKS[name], 1) for name, _size, _role in STREAMS}
    # Each stream's table is its role's, and the streams state says the role.
    assert {name: Path(step).name for name, step in steps.items()} == {
        "head": "rectify_ego.icrmap",
        "left_wrist": "rectify_wrist_left.icrmap",
        "right_wrist": "rectify_wrist_right.icrmap",
    }
    assert {name: camera["role"] for name, camera in _state(recorded_main)["cameras"].items()} == {
        "head": "ego",
        "left_wrist": "wrist_left",
        "right_wrist": "wrist_right",
    }
    received = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"]
    # The receiver's index is the sender's stream order, which is the profile's.
    assert [(stream["index"], stream["name"]) for stream in received] == [
        (0, "right_wrist"),
        (1, "left_wrist"),
        (2, "head"),
    ]


def test_two_streams_are_bridged_too_and_a_role_no_stream_fills_is_only_warned_of(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    def head_and_left(config):
        del config["streams"][2]

    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    roles = ["--stream-role", "head=ego", "--stream-role", "left_wrist=wrist_left"]
    assert ss.main(_argv(_profile(tmp_path, head_and_left), roles=roles)) == 0
    bridge = _child(recorded_main, "bridge").command
    assert bridge.count("--stream") == 2 and bridge.count("--gpu-step") == 2
    assert sorted(_state(recorded_main)["cameras"]) == ["head", "left_wrist"]
    assert (
        "WARNING: the rectification plan switches on wrist_right, which no bridged stream fills; that camera is "
        "not rectified"
    ) in capsys.readouterr().out


def test_a_track_is_named_for_its_stream_and_for_nothing_else():
    assert ss.stream_track("head") == "sensing-head"
    # A stream called as a role is, is still only its own id: which role it fills is said elsewhere.
    assert [ss.stream_track(name) for name in ("cam", "wrist_left", "left wrist")] == [
        "sensing-cam",
        "sensing-wrist_left",
        "sensing-left wrist",
    ]
    assert not hasattr(ss, "ROLE_TRACKS") and not hasattr(ss, "stream_tracks")


# --- profiles the launcher cannot start --------------------------------------------------------------------------


def _fourth(config):
    config["streams"].append(_stream("chest", 3, (640, 496)))


def _stereo_wrist(config):
    config["streams"][1]["type"] = "stereo"


def _same_id(config):
    config["streams"][2]["id"] = "head"


def _faster_wrist(config):
    config["streams"][2]["output"]["fps"] = 60


def _unsized_wrist(config):
    del config["streams"][1]["output"]["width"], config["streams"][1]["output"]["height"]


def _wrist_the_bridge_cannot_name(config):
    config["streams"][2]["id"] = "wrist=right"


def test_a_fourth_stream_beside_the_three_roles_starts_and_is_published_as_received(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path, _fourth))) == 0
    bridge = _child(recorded_main, "bridge").command
    assert bridge.count("--stream") == 4 and bridge.count("--gpu-step") == 3
    assert "chest=sensing-chest:2" in bridge
    chest = _state(recorded_main)["cameras"]["chest"]
    assert (chest["role"], chest["rectification"]) == (None, None)
    assert "stream 'chest': no camera role, 640x496, track sensing-chest\n" in capsys.readouterr().out


@pytest.mark.parametrize("streams", [[], None, {"head": {}}, "head"])
def test_a_profile_that_lists_no_stream_is_refused(recorded_main, tmp_path: Path, capsys, streams):
    profile = _profile(tmp_path, lambda config: config.update(streams=streams))
    assert _refused(recorded_main, capsys, _argv(profile)) == (
        "error: three-cameras.yaml must hold a list of streams, from 1 to 8 mono streams\n"
    )


def test_a_stream_that_is_not_mono_among_several_is_refused_and_named(recorded_main, tmp_path: Path, capsys):
    profile = _profile(tmp_path, _stereo_wrist)
    assert _refused(recorded_main, capsys, _argv(profile)) == (
        f"error: {profile}: the launcher supports only a mono stream, got type 'stereo' for streams[1]\n"
    )


def test_two_streams_under_one_id_are_refused(recorded_main, tmp_path: Path, capsys):
    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path, _same_id))) == (
        "error: the sender config names two streams 'head'; give each stream its own id\n"
    )


def test_streams_at_different_rates_are_refused_since_the_bridge_takes_one_rate(
    recorded_main, tmp_path: Path, capsys
):
    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path, _faster_wrist))) == (
        "error: the sender config's streams run at different rates ('head' 30, 'left_wrist' 30, 'right_wrist' 60 "
        "fps) and must share one output.fps, which the camera bridge runs them all at; set the same output.fps "
        "on every stream, or pass --fps\n"
    )


def test_one_rate_given_on_the_command_line_is_every_streams_rate(recorded_main, tmp_path: Path):
    assert ss.main(_argv(_profile(tmp_path, _faster_wrist), "--fps", "30")) == 0
    uploaded = yaml.safe_load((recorded_main.workdir / "sender.yaml").read_text())
    assert [stream["output"]["fps"] for stream in uploaded["streams"]] == [30, 30, 30]


def test_a_stream_that_states_no_size_among_several_is_refused_and_no_cameras_size_is_assumed_for_it(
    recorded_main, tmp_path: Path, capsys
):
    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path, _unsized_wrist))) == (
        "error: the sender config must set streams[1].output.width and height: with more than one stream, every "
        "stream's output.width and height state the size of its own picture; or pass --width and --height, the "
        "size of every stream that states none\n"
    )
    # One of the two flags leaves the other dimension to be assumed.
    assert "must set streams[1].output.width and height" in _refused(
        recorded_main, capsys, _argv(_profile(tmp_path, _unsized_wrist), "--width", "640")
    )


def test_a_size_given_on_the_command_line_is_the_size_of_every_stream_that_states_none(
    recorded_main, tmp_path: Path
):
    def unsized(config):
        for stream in config["streams"]:
            del stream["output"]["width"], stream["output"]["height"]

    assert ss.main(_argv(_profile(tmp_path, unsized), "--width", "1280", "--height", "992")) == 0
    received = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"]
    assert [(stream["width"], stream["height"]) for stream in received] == [(1280, 992)] * 3


def test_a_size_given_on_the_command_line_sizes_the_stream_that_states_none_and_leaves_the_others_theirs(
    recorded_main, tmp_path: Path, capsys
):
    # A flag that is not a size is still refused, and where every stream states its size a flag that
    # contradicts one still is: there it has nothing to size.
    assert _refused(
        recorded_main, capsys, _argv(_profile(tmp_path, _unsized_wrist), "--width", "0", "--height", "992")
    ) == ("error: --width must be positive, got 0\n")
    assert "contradicts the sender config's output size" in _refused(
        recorded_main, capsys, _argv(_profile(tmp_path), "--width", "1280", "--height", "992")
    )

    sizes = [size for _name, size, _role in STREAMS]
    assert ss.main(_argv(_profile(tmp_path, _unsized_wrist), "--width", "1280", "--height", "992")) == 0
    received = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"]
    # The flags differ from the size the head and the right wrist state, and neither is refused for it.
    assert (1280, 992) not in (sizes[0], sizes[2])
    assert [(stream["width"], stream["height"]) for stream in received] == [sizes[0], (1280, 992), sizes[2]]


def test_a_stream_name_the_bridge_cannot_take_is_refused_for_any_of_the_streams(
    recorded_main, tmp_path: Path, capsys
):
    profile = _profile(tmp_path, _wrist_the_bridge_cannot_name)
    roles = ["--stream-role", "head=ego", "--stream-role", "left_wrist=wrist_left"]
    assert _refused(recorded_main, capsys, _argv(profile, roles=roles)) == (
        "error: the sender config's stream id 'wrist=right' holds \"=\", which the camera bridge cannot take in a "
        "stream's name; rename the stream in the sender config\n"
    )


@pytest.mark.parametrize(
    ("mutate", "said"),
    [
        (lambda c: c["streams"][2].pop("id"), "the sender config must set streams[2].id"),
        (lambda c: c["streams"][1]["output"].pop("fps"), "the sender config must set streams[1].output.fps"),
        (
            lambda c: c["streams"][2]["output"].update(width=-2),
            "streams[2].output.width must be a positive integer",
        ),
        (
            lambda c: c["streams"][1]["output"].pop("height"),
            "the sender config must set both streams[1].output.width and height, or neither",
        ),
        (lambda c: c["streams"].__setitem__(2, 7), "streams[2] must be a mapping"),
        (lambda c: c["streams"][1].update(output=[1]), "output must be a mapping"),
    ],
)
def test_what_is_wrong_with_a_later_stream_is_said_of_that_stream(
    recorded_main, tmp_path: Path, capsys, mutate, said
):
    assert said in _refused(recorded_main, capsys, _argv(_profile(tmp_path, mutate)))


# --- a correction that cannot be made for one camera -------------------------------------------------------------

WAY_OUT = one_camera.WAY_OUT


def test_a_wrist_role_switched_on_without_its_calibration_stops_the_start_and_names_that_stream(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    _calibrate_all(station_calibration, wrist_right=None)
    _save_plan(station_calibration, PLAN)
    # The head's and the left wrist's tables were planned by then, and no camera is left to run uncorrected.
    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path))) == (
        f"error: cannot rectify stream 'right_wrist' (role wrist_right, calibration {RIGHT_WRIST_INTRINSICS}): "
        f"{RIGHT_WRIST_INTRINSICS} could not be read{WAY_OUT}"
    )


def test_a_wrist_calibration_of_another_size_than_its_stream_stops_the_start(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    # The left wrist sends 640x480 and its role holds a lens solved at 640x496.
    _calibrate_all(station_calibration, wrist_left=rectify_helpers.fisheye_record(camera="left_wrist"))
    _save_plan(station_calibration, PLAN)
    err = _refused(recorded_main, capsys, _argv(_profile(tmp_path)))
    assert err.startswith(
        f"error: cannot rectify stream 'left_wrist' (role wrist_left, calibration {LEFT_WRIST_INTRINSICS}): "
    )
    assert "the calibration was solved at 640x496, which is not the 640x480 picture" in err


def test_wrist_calibrations_installed_under_each_others_roles_stop_the_start(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # Same picture size and both sound: only the camera each file was solved for tells them apart.
    swapped = {
        "wrist_left": rectify_helpers.fisheye_record(camera="right_wrist"),
        "wrist_right": rectify_helpers.fisheye_record(camera="left_wrist"),
    }

    def same_size(config):
        config["streams"][1]["output"].update(width=640, height=496)

    _calibrate_all(station_calibration, **swapped)
    _save_plan(station_calibration, PLAN)
    _save_roles(saved_roles_file)
    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path, same_size))) == (
        f"error: cannot rectify stream 'left_wrist' (role wrist_left, calibration {LEFT_WRIST_INTRINSICS}): "
        f"{LEFT_WRIST_INTRINSICS} was solved for camera 'right_wrist', and 'left_wrist' fills the role now; "
        "calibrate this camera to replace it, or pass --no-rectify to publish the video as received\n"
    )


def test_streams_given_each_others_roles_are_caught_by_the_camera_each_calibration_was_solved_for(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    def same_size(config):
        config["streams"][1]["output"].update(width=640, height=496)

    _calibrate_all(station_calibration, wrist_left=rectify_helpers.fisheye_record(camera="left_wrist"))
    _save_plan(station_calibration, PLAN)
    crossed = ["head=ego", "left_wrist=wrist_right", "right_wrist=wrist_left"]
    given = [arg for pair in crossed for arg in ("--stream-role", pair)]
    _save_roles(saved_roles_file, given)
    err = _refused(recorded_main, capsys, _argv(_profile(tmp_path, same_size), roles=given))
    assert "was solved for camera" in err and "fills the role now" in err


def test_a_wrist_calibration_written_in_a_newer_layout_stops_the_start(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    newer = rectify_helpers.good_record(camera="left_wrist", schema_version=99)
    _calibrate_all(station_calibration, wrist_left=newer)
    _save_plan(station_calibration, PLAN)
    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path))) == (
        f"error: cannot rectify stream 'left_wrist' (role wrist_left, calibration {LEFT_WRIST_INTRINSICS}): "
        f"{LEFT_WRIST_INTRINSICS} is written in layout 99, and this software reads up to layout 1: update the "
        f"software, or calibrate again with this one{WAY_OUT}"
    )


def test_a_view_the_planner_refuses_for_one_wrist_stops_the_start_with_that_streams_name(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, {**PLAN, "wrist_right": _entry(balance=1.0)})
    err = _refused(recorded_main, capsys, _argv(_profile(tmp_path)))
    assert err.startswith(
        f"error: cannot rectify stream 'right_wrist' (role wrist_right, calibration {RIGHT_WRIST_INTRINSICS}): "
    )
    assert err.endswith(WAY_OUT)


def test_a_table_that_cannot_be_written_for_the_last_camera_stops_the_start_and_leaves_no_table_behind(
    recorded_main, station_calibration, tmp_path: Path, capsys, monkeypatch
):
    write = ss.write_remap_table

    def full_at_the_last(path, plan):
        if Path(path).name == "rectify_wrist_right.icrmap":
            raise RemapTableError(f"{Path(path).name} could not be written")
        return write(path, plan)

    monkeypatch.setattr(ss, "write_remap_table", full_at_the_last)
    _calibrate_all(station_calibration)
    _save_plan(station_calibration, PLAN)
    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path))) == (
        "error: cannot rectify stream 'right_wrist' (role wrist_right): rectify_wrist_right.icrmap could not be "
        f"written{one_camera._table_way_out(recorded_main)}"
    )


def test_a_refused_start_writes_no_streams_state_so_no_backend_reads_one_camera_as_corrected(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    _calibrate_all(station_calibration, wrist_left=None)
    _save_plan(station_calibration, PLAN)
    _refused(recorded_main, capsys, _argv(_profile(tmp_path)))
    assert not (recorded_main.workdir / ss.STREAMS_STATE_FILE).exists()


def test_each_cameras_planner_warning_is_printed_under_its_own_stream(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    seen_less = rectify_helpers.fisheye_record(camera="right_wrist", max_field_angle_deg=20.0)
    _calibrate_all(station_calibration, wrist_right=seen_less)
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    warned = [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARNING: stream ")]
    assert any(
        line.startswith("WARNING: stream 'right_wrist': the corrected picture looks up to ") for line in warned
    )
    assert not any(line.startswith("WARNING: stream 'head'") for line in warned)
    assert not any("is not stamped for a camera" in line for line in warned)


# --- lens files that name no camera, and one file under two roles ----------------------------------------------


def _same_size(config):
    for stream in config["streams"]:
        stream["output"].update(width=640, height=496)


def _unstamped() -> dict[str, dict]:
    """A sound fisheye lens for each role, each of another focal length, none naming the camera it was solved
    for: as another tool's file, or one placed by hand."""
    focal = {"ego": 282.0, "wrist_left": 260.0, "wrist_right": 300.0}
    return {
        role: rectify_helpers.fisheye_record(K=rectify_helpers.camera_matrix(length, 328.5, 241.5).tolist())
        for role, length in focal.items()
    }


SAME_VIEW = {role: _entry() for role in ROLE_INTRINSICS}
unstamped_lens = one_camera.unstamped_lens


def _warned(capsys) -> list[str]:
    """The run's warnings of lens files that name no camera; a plan's own warnings are other tests'."""
    return [line + "\n" for line in capsys.readouterr().out.splitlines() if " is not stamped for a camera" in line]


def _corrected_with(recorded) -> dict[str, str | None]:
    """The lens file each bridged camera of the run is corrected with, by stream; None for one that is not."""
    return {
        name: camera["rectification"] and camera["rectification"]["calibration"]["file"]
        for name, camera in _state(recorded)["cameras"].items()
    }


def _refused_and_nothing_written(recorded, capsys, argv) -> str:
    err = _refused(recorded, capsys, argv)
    assert not (recorded.workdir / ss.STREAMS_STATE_FILE).exists()
    return err


def test_lens_files_that_name_no_camera_hold_no_start_among_several_streams_and_each_is_warned_of(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    # Same picture size, sound lenses, a plan for each, and no file says whose it is: nothing can be held against
    # the roles given, so each stream is corrected with the file under its role and the operator is told of each.
    _calibrate_all(station_calibration, **_unstamped())
    _save_plan(station_calibration, SAME_VIEW)
    crossed = ["head=ego", "left_wrist=wrist_right", "right_wrist=wrist_left"]
    given = [arg for pair in crossed for arg in ("--stream-role", pair)]
    assert ss.main(_argv(_profile(tmp_path, _same_size), roles=given)) == 0
    assert _warned(capsys) == [
        unstamped_lens("head", HEAD_INTRINSICS),
        unstamped_lens("left_wrist", RIGHT_WRIST_INTRINSICS),
        unstamped_lens("right_wrist", LEFT_WRIST_INTRINSICS),
    ]
    assert _corrected_with(recorded_main) == {
        "head": HEAD_INTRINSICS,
        "left_wrist": RIGHT_WRIST_INTRINSICS,
        "right_wrist": LEFT_WRIST_INTRINSICS,
    }


def test_among_streams_named_for_the_roles_only_the_lens_files_that_name_no_camera_are_warned_of(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    def named_for_roles(config):
        _same_size(config)
        for stream, role in zip(config["streams"], ROLE_INTRINSICS, strict=True):
            stream["id"] = role

    _calibrate_all(station_calibration, **{**_unstamped(), "ego": rectify_helpers.fisheye_record(camera="ego")})
    _save_plan(station_calibration, SAME_VIEW)
    crossed = ["ego=ego", "wrist_left=wrist_right", "wrist_right=wrist_left"]
    given = [arg for pair in crossed for arg in ("--stream-role", pair)]
    assert ss.main(_argv(_profile(tmp_path, named_for_roles), roles=given)) == 0
    # The head's file names its camera and is planned without a word; each wrist's names none.
    assert _warned(capsys) == [
        unstamped_lens("wrist_left", RIGHT_WRIST_INTRINSICS),
        unstamped_lens("wrist_right", LEFT_WRIST_INTRINSICS),
    ]


@pytest.mark.parametrize("stamp", [None, "left_wrist"])
def test_one_lens_file_copied_under_two_roles_is_refused_and_both_roles_are_named(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys, stamp
):
    copied = rectify_helpers.fisheye_record(camera=stamp)
    lenses = {**_unstamped(), "ego": rectify_helpers.fisheye_record(camera="head")}
    _calibrate_all(station_calibration, **{**lenses, "wrist_left": copied, "wrist_right": copied})
    _save_plan(station_calibration, SAME_VIEW)
    _save_roles(saved_roles_file)
    err = _refused_and_nothing_written(recorded_main, capsys, _argv(_profile(tmp_path, _same_size)))
    assert err == (
        "error: cannot rectify streams 'left_wrist' and 'right_wrist' (roles wrist_left and wrist_right): "
        f"{LEFT_WRIST_INTRINSICS} and {RIGHT_WRIST_INTRINSICS} are the same file, and one lens is not two "
        "cameras'; calibrate each camera's own lens from the page, or pass --no-rectify to publish the video as "
        "received\n"
    )


def test_one_lens_file_that_names_no_camera_among_stamped_ones_is_applied_and_warned_of_by_itself(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    _calibrate_all(station_calibration, wrist_left=rectify_helpers.good_record())
    _save_plan(station_calibration, PLAN)
    assert ss.main(_argv(_profile(tmp_path))) == 0
    assert _warned(capsys) == [unstamped_lens("left_wrist", LEFT_WRIST_INTRINSICS)]
    assert _corrected_with(recorded_main) == {
        "head": HEAD_INTRINSICS,
        "left_wrist": LEFT_WRIST_INTRINSICS,
        "right_wrist": RIGHT_WRIST_INTRINSICS,
    }
    assert set(recorded_main.tables) == {f"rectify_{role}.icrmap" for role in ROLE_INTRINSICS}


def test_a_lens_file_that_names_another_camera_is_still_refused_beside_ones_that_name_none(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    # Naming no camera only warns; naming another one is a lens that is known to be wrong here.
    lenses = {**_unstamped(), "wrist_right": rectify_helpers.fisheye_record(camera="left_wrist")}
    _calibrate_all(station_calibration, **lenses)
    _save_plan(station_calibration, SAME_VIEW)
    _save_roles(saved_roles_file)
    err = _refused_and_nothing_written(recorded_main, capsys, _argv(_profile(tmp_path, _same_size), roles=[]))
    assert err == (
        f"error: cannot rectify stream 'right_wrist' (role wrist_right, calibration {RIGHT_WRIST_INTRINSICS}): "
        f"{RIGHT_WRIST_INTRINSICS} was solved for camera 'left_wrist', and 'right_wrist' fills the role now; "
        "calibrate this camera to replace it, or pass --no-rectify to publish the video as received\n"
    )


def test_an_unstamped_lens_file_of_a_role_that_is_not_corrected_stops_nothing(
    recorded_main, station_calibration, tmp_path: Path
):
    _calibrate_all(station_calibration, wrist_left=rectify_helpers.good_record())
    _save_plan(station_calibration, {**PLAN, "wrist_left": _entry(enabled=False)})
    assert ss.main(_argv(_profile(tmp_path))) == 0
    cameras = _state(recorded_main)["cameras"]
    assert cameras["left_wrist"]["rectification"] is None and cameras["right_wrist"]["rectification"] is not None


def test_two_bridged_streams_are_warned_of_an_unstamped_lens_and_started_as_three_are(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    def head_and_left(config):
        del config["streams"][2]

    _calibrate_all(station_calibration, ego=rectify_helpers.fisheye_record())
    _save_plan(station_calibration, PLAN)
    roles = ["--stream-role", "head=ego", "--stream-role", "left_wrist=wrist_left"]
    assert ss.main(_argv(_profile(tmp_path, head_and_left), roles=roles)) == 0
    assert _warned(capsys) == [unstamped_lens("head", HEAD_INTRINSICS)]
    assert _corrected_with(recorded_main) == {"head": HEAD_INTRINSICS, "left_wrist": LEFT_WRIST_INTRINSICS}


def test_a_one_stream_start_is_still_only_warned_of_a_lens_file_that_names_no_camera(
    recorded_main, station_calibration, capsys
):
    one_camera._calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*one_camera.ORIN_ARGV, *one_camera.FISHEYE_SENSOR]) == 0
    assert one_camera.UNSTAMPED_LENS in capsys.readouterr().out
    assert _state(recorded_main)["cameras"]["head"]["rectification"] is not None


# --- profiles the sender would refuse once it is deployed --------------------------------------------------------


@pytest.mark.parametrize("second", [0, "0", " 0"])
def test_two_streams_on_one_camera_device_are_refused_before_the_deploy(
    recorded_main, tmp_path: Path, capsys, second
):
    def copied_stream(config):
        config["streams"][1]["cameras"][0]["device"] = second

    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path, copied_stream))) == (
        "error: the sender config gives streams 'head' and 'left_wrist' the same camera (cameras[0].device 0); "
        "give each stream the device of its own camera\n"
    )


@pytest.mark.parametrize(
    "cameras",
    [None, [], [{"device": 1, "mode": 0}, {"device": 5, "mode": 0}], {"device": 1}, [1], [{"mode": 0}]],
)
def test_a_stream_without_exactly_one_camera_is_refused_before_the_deploy(
    recorded_main, tmp_path: Path, capsys, cameras
):
    def miscabled(config):
        config["streams"][1]["cameras"] = cameras

    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path, miscabled))) == (
        "error: the sender config must give streams[1] exactly one camera: cameras is a list of one entry that "
        "names its device, since a mono stream has one camera\n"
    )


def test_a_one_stream_profile_without_its_camera_is_refused_too(recorded_main, tmp_path: Path, capsys):
    profile = one_camera._profile_with(tmp_path, lambda config: config["streams"][0].pop("cameras"))
    argv = [*one_camera.ORIN_ARGV, "--sender-config", str(profile)]
    assert "the sender config must give streams[0] exactly one camera" in _refused(recorded_main, capsys, argv)


def test_a_stream_id_that_is_a_list_is_refused(recorded_main, tmp_path: Path, capsys):
    profile = _profile(tmp_path, lambda config: config["streams"][1].update(id=["left", "wrist"]))
    assert _refused(recorded_main, capsys, _argv(profile)) == (
        "error: the sender config's streams[1].id must be a name, not a list or a mapping\n"
    )


#: How every refusal of a value that is no whole number ends: with the sender's own rule for it.
SENDER_READS = " (the sender reads a whole number here and refuses a fraction or a word)"


@pytest.mark.parametrize(
    ("mutate", "said"),
    [
        (
            lambda c: c["streams"][1]["output"].update(fps="fast"),
            "the sender config's streams[1].output.fps must be a whole number of frames a second, got 'fast'",
        ),
        (
            lambda c: [stream["output"].update(fps=29.97) for stream in c["streams"]],
            "the sender config's streams[0].output.fps must be a whole number of frames a second, got 29.97",
        ),
        (
            lambda c: c["streams"][2]["output"].update(fps=30.5),
            "the sender config's streams[2].output.fps must be a whole number of frames a second, got 30.5",
        ),
        (
            lambda c: c["streams"][0]["output"].update(fps=-30),
            "the sender config's streams[0].output.fps must be a whole number of frames a second, got -30",
        ),
        (
            lambda c: c["streams"][2]["output"].update(bitrate_mbps="4M"),
            "the sender config's streams[2].output.bitrate_mbps must be a whole number of megabits a second, got "
            "'4M'",
        ),
        (
            lambda c: c["streams"][0]["output"].update(bitrate_mbps=2.5),
            "the sender config's streams[0].output.bitrate_mbps must be a whole number of megabits a second, got "
            "2.5",
        ),
        (
            lambda c: c["network"].update(port="video"),
            "the sender config's network.port must be a whole number from 1 to 65535, got 'video'",
        ),
        (
            lambda c: c["network"].update(port=70000),
            "the sender config's network.port must be a whole number from 1 to 65535, got 70000",
        ),
        (
            lambda c: c["network"].update(port=True),
            "the sender config's network.port must be a whole number from 1 to 65535, got True",
        ),
    ],
)
def test_a_rate_a_bitrate_or_a_port_that_is_no_whole_number_gets_a_sentence_and_no_traceback(
    recorded_main, tmp_path: Path, capsys, mutate, said
):
    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path, mutate))) == f"error: {said}{SENDER_READS}\n"


def test_whole_numbers_written_as_text_are_taken_as_the_sender_takes_them(recorded_main, tmp_path: Path):
    def as_text(config):
        config["network"]["port"] = "5001"
        for stream in config["streams"]:
            stream["output"].update(fps="30", bitrate_mbps="6")

    config = ss.load_sender_config(_profile(tmp_path, as_text))
    settings = ss.sender_settings(config)
    assert (settings.port, settings.fps, ss.stream_bitrates(config)) == (5001, 30, (6, 6, 6))


def test_a_one_stream_profile_with_a_rate_that_is_a_word_gets_the_sentence_too(recorded_main, tmp_path, capsys):
    profile = one_camera._profile_with(tmp_path, lambda config: config["streams"][0]["output"].update(fps="x"))
    argv = [*one_camera.ORIN_ARGV, "--sender-config", str(profile)]
    assert _refused(recorded_main, capsys, argv) == (
        "error: the sender config's streams[0].output.fps must be a whole number of frames a second, got 'x'"
        f"{SENDER_READS}\n"
    )


# --- a sender that is gone before the page is announced ----------------------------------------------------------


@pytest.mark.parametrize("several", [True, False])
def test_a_sender_that_has_already_exited_is_reported_in_place_of_the_announcement_that_the_page_is_up(
    recorded_main, tmp_path: Path, monkeypatch, capsys, several
):
    started = ss.Stack.start

    def start(self, name, *args, **kwargs):
        managed = started(self, name, *args, **kwargs)
        if name == "sender":
            # As a sender whose profile the Orin refused: gone while the PC side was coming up.
            managed.process.poll = lambda: 3
            managed.process.returncode = 3
        return managed

    monkeypatch.setattr(ss.Stack, "start", start)
    argv = _argv(_profile(tmp_path), "--no-rectify") if several else [*one_camera.ORIN_ARGV]
    assert ss.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.err == f"error: sender exited with 3; see {recorded_main.workdir / 'sender.log'}\n"
    assert "Ego Capture is up" not in captured.out and "setting up time sync" not in captured.out
    # Everything was started by then, and the launcher's stop takes it all down again.
    assert [child.name for child in recorded_main.children][-1] == "bridge"


# --- a station whose cameras all arrive through the bridge -------------------------------------------------------

BRIDGED_STATION = ss.EGOCAP_ROOT / "recording" / "egocap" / "stations" / "ego_stations.bridged.example.yaml"


def test_the_three_camera_command_of_the_guides_starts_with_the_example_station_for_bridged_cameras(
    recorded_main, tmp_path: Path
):
    # As the guides write it: the station file named.
    argv = [*one_camera.ORIN_ARGV, "--sender-config", str(_profile(tmp_path)), *ROLE_ARGS]
    assert ss.main([*argv, "--station-config", str(BRIDGED_STATION), "--no-rectify"]) == 0
    capture = _child(recorded_main, "capture-server").command
    assert "--camera" not in capture and "--livekit-streams" in capture
    assert _child(recorded_main, "backend").env["EGOCAP_STATION_CONFIG"] == str(BRIDGED_STATION)


def test_the_example_station_for_bridged_cameras_asks_capture_server_for_none_and_aligns_on_the_head_stream():
    station = next(iter(yaml.safe_load(BRIDGED_STATION.read_text())["stations"].values()))
    assert station["video_sources"] == []
    example = yaml.safe_load(EXAMPLE_PROFILE.read_text())
    assert station["alignment"]["index_source"] == example["streams"][0]["id"] == "head"
    # No operator, no machine's own path: the template's conventions.
    assert station["meta"]["operator_name"] == "" and station["recording"]["data_dir"].startswith("~/")


def test_without_a_station_file_the_three_camera_command_starts_with_the_default_station(
    recorded_main, tmp_path: Path
):
    argv = [*one_camera.ORIN_ARGV, "--sender-config", str(_profile(tmp_path)), *ROLE_ARGS, "--no-rectify"]
    assert ss.main(argv) == 0
    assert "--camera" not in _child(recorded_main, "capture-server").command


# --- placeholders, and the example profile ---------------------------------------------------------------------


def test_placeholders_are_found_wherever_a_profile_holds_one(tmp_path: Path):
    config = {
        "sipl": {"platform_config_json": "PLACEHOLDER_PLATFORM_FILE", "link_masks": ["PLACEHOLDER_MASK", 0]},
        "network": {"port": 5000},
        "streams": [{"id": "head", "cameras": [{"device": "PLACEHOLDER_HEAD_PIPELINE"}], "output": {"fps": 30}}],
    }
    assert ss.placeholders(config) == [
        "sipl.platform_config_json",
        "sipl.link_masks[0]",
        "streams[0].cameras[0].device",
    ]
    assert ss.placeholders({"streams": [{"id": "head"}]}) == []


def test_a_profile_that_still_holds_a_placeholder_is_refused_before_anything_starts_and_says_which(
    recorded_main, tmp_path: Path, capsys
):
    def unfilled(config):
        config["sipl"]["platform_config_name"] = "PLACEHOLDER_PLATFORM_NAME"
        config["streams"][2]["cameras"][0]["device"] = "PLACEHOLDER_RIGHT_WRIST_PIPELINE"

    assert _refused(recorded_main, capsys, _argv(_profile(tmp_path, unfilled))) == (
        "error: three-cameras.yaml still holds placeholders (sipl.platform_config_name, "
        "streams[2].cameras[0].device); replace each with this station's value, which the comment beside it says "
        "where to find\n"
    )


def test_a_placeholder_is_not_made_good_by_an_override_of_its_value(recorded_main, tmp_path: Path, capsys):
    def unfilled(config):
        for stream in config["streams"]:
            stream["output"]["fps"] = "PLACEHOLDER_FPS"

    err = _refused(recorded_main, capsys, _argv(_profile(tmp_path, unfilled), "--fps", "30"))
    assert "still holds placeholders (streams[0].output.fps, streams[1].output.fps, streams[2].output.fps)" in err


def test_the_shipped_one_camera_profile_holds_no_placeholder():
    assert ss.placeholders(yaml.safe_load(ss.DEFAULT_SENDER_CONFIG.read_text())) == []


def test_the_example_profile_is_three_mono_streams_and_is_refused_as_shipped_for_its_placeholders(
    recorded_main, capsys
):
    example = yaml.safe_load(EXAMPLE_PROFILE.read_text())
    assert [stream["type"] for stream in example["streams"]] == ["mono"] * 3
    assert example["capture_backend"] == "sipl"
    err = _refused(recorded_main, capsys, _argv(EXAMPLE_PROFILE))
    assert err.startswith(f"error: {EXAMPLE_PROFILE.name} still holds placeholders (")
    held = set(ss.placeholders(example))
    # Everything that belongs to a station: where its cameras are, its platform and links, sizes, rate, bitrate.
    assert {"sipl.platform_config_json", "sipl.platform_config_name", "sipl.link_masks"} <= held
    for index in range(3):
        assert f"streams[{index}].cameras[0].device" in held
        for key in ("width", "height", "fps", "bitrate_mbps"):
            assert f"streams[{index}].output.{key}" in held


def _filled(value, where: str):
    """A value of the example profile with its placeholders replaced by what a station's file would hold there."""
    if isinstance(value, dict):
        return {key: _filled(inner, f"{where}.{key}") for key, inner in value.items()}
    if isinstance(value, list):
        return [_filled(inner, f"{where}[{index}]") for index, inner in enumerate(value)]
    if not (isinstance(value, str) and ss.PLACEHOLDER_MARK in value):
        return value
    stream = re.search(r"streams\[(\d)\]", where)
    if where.endswith(".device"):
        return int(stream.group(1))
    if where.endswith((".width", ".height", ".fps", ".bitrate_mbps")):
        return {"width": 640, "height": 496, "fps": 30, "bitrate_mbps": 4}[where.rsplit(".", 1)[1]]
    return [1] if where.endswith("link_masks") else "filled-in"


def test_the_example_profile_with_a_stations_values_in_place_starts_three_cameras_with_the_roles_its_guide_gives(
    recorded_main, station_calibration, tmp_path: Path
):
    example = yaml.safe_load(EXAMPLE_PROFILE.read_text())
    profile = tmp_path / "station.yaml"
    profile.write_text(yaml.safe_dump(_filled(example, ""), sort_keys=False))
    names = [stream["id"] for stream in example["streams"]]
    assert names == ["head", "left_wrist", "right_wrist"]
    assert ss.main(_argv(profile, "--no-rectify")) == 0
    assert _child(recorded_main, "bridge").command.count("--stream") == 3
    assert [camera["role"] for camera in _state(recorded_main)["cameras"].values()] == [
        "ego",
        "wrist_left",
        "wrist_right",
    ]


SENDER_SOURCE = CAMERA_STREAMER / "argus_sender" / "src"
#: For a test that holds the launcher to the sender's own source, in a tree that carries only this example.
needs_sender_source = pytest.mark.skipif(
    not (SENDER_SOURCE / "Config.cpp").is_file() or not (SENDER_SOURCE / "Config.h").is_file(),
    reason="the sender's source is absent from this tree",
)


def test_a_stream_that_states_no_bitrate_is_counted_at_the_senders_default(
    recorded_main, station_calibration, tmp_path: Path, capsys
):
    """The sum is what a station budgets its link with: a stream left out of it would run at 50 Mbit/s unseen."""
    profile = _profile(tmp_path, lambda config: config["streams"][1]["output"].pop("bitrate_mbps"))
    assert ss.stream_bitrates(yaml.safe_load(profile.read_text())) == (4, 50, 4)
    assert ss.sender_settings(yaml.safe_load(profile.read_text())).total_bitrate_mbps == 58
    assert ss.main(_argv(profile, "--no-rectify")) == 0
    out = capsys.readouterr().out
    assert f"sender config {profile}: 3 streams at 30 fps, 58 Mbit/s in all " in out
    assert "('head' 4, 'left_wrist' 50, 'right_wrist' 4), release egocap-start\n" in out


@needs_sender_source
def test_the_bitrate_counted_for_a_stream_that_states_none_is_the_senders_own_default():
    header = (SENDER_SOURCE / "Config.h").read_text()
    assert f"uint32_t bitrateMbps = {ss.SENDER_DEFAULT_BITRATE_MBPS};" in header


@needs_sender_source
def test_the_example_profile_uses_only_keys_the_senders_parser_knows():
    # The sender refuses a key it does not know, after the deploy; its parser lists them in Config.cpp.
    parser = (SENDER_SOURCE / "Config.cpp").read_text()
    example = yaml.safe_load(EXAMPLE_PROFILE.read_text())
    keys = set(example)
    for section in ("sipl", "network", "runtime"):
        keys |= set(example.get(section) or {})
    for stream in example["streams"]:
        keys |= set(stream) | set(stream["output"]) | {key for camera in stream["cameras"] for key in camera}
    assert all(f'"{key}"' in parser for key in keys), sorted(key for key in keys if f'"{key}"' not in parser)


# --- the example profile for an Orin that captures through Argus ----------------------------------------------

ARGUS_EXAMPLE = ss.EGOCAP_ROOT / "configs" / "three-camera-settings.argus.example.yaml"


def test_the_argus_example_is_three_mono_hevc_streams_and_is_refused_as_shipped_for_its_placeholders(
    recorded_main, capsys
):
    example = yaml.safe_load(ARGUS_EXAMPLE.read_text())
    assert example["capture_backend"] == "argus" and "sipl" not in example
    assert [stream["id"] for stream in example["streams"]] == ["head", "left_wrist", "right_wrist"]
    assert [(stream["type"], stream["output"]["codec"]) for stream in example["streams"]] == [("mono", "hevc")] * 3
    err = _refused(recorded_main, capsys, _argv(ARGUS_EXAMPLE))
    assert err.startswith(f"error: {ARGUS_EXAMPLE.name} still holds placeholders (")
    held = set(ss.placeholders(example))
    # Everything that belongs to a station: each camera's Argus device and sensor mode, sizes, rate, bitrate.
    for index in range(3):
        assert {f"streams[{index}].cameras[0].device", f"streams[{index}].cameras[0].mode"} <= held
        for key in ("width", "height", "fps", "bitrate_mbps"):
            assert f"streams[{index}].output.{key}" in held
    # Nothing of the SIPL backend is asked of a station that has none.
    assert not any(where.startswith("sipl") for where in held)


def test_the_argus_example_names_a_camera_by_its_argus_device_and_never_by_a_port():
    text = ARGUS_EXAMPLE.read_text()
    example = yaml.safe_load(text)
    devices = [stream["cameras"][0]["device"] for stream in example["streams"]]
    assert devices == [
        "PLACEHOLDER_HEAD_ARGUS_DEVICE",
        "PLACEHOLDER_LEFT_WRIST_ARGUS_DEVICE",
        "PLACEHOLDER_RIGHT_WRIST_ARGUS_DEVICE",
    ]
    # It says where the index is read from and that it is not the port's number.
    assert "--list-modes" in text and "not the number of the port" in text
    # No station's own value is in it: every number a station would fill in is still a placeholder.
    for stream in example["streams"]:
        assert all(isinstance(value, str) for value in stream["cameras"][0].values())
        output = stream["output"]
        assert all(isinstance(output[key], str) for key in ("width", "height", "fps", "bitrate_mbps"))


@pytest.mark.skipif(
    not (CAMERA_STREAMER / "argus_sender" / "README.md").is_file(),
    reason="the sender's guide is absent from this tree",
)
def test_the_argus_example_captures_the_head_as_the_senders_priority_stream_and_the_wrists_in_fifo():
    example = yaml.safe_load(ARGUS_EXAMPLE.read_text())
    # The sender takes the first stream at the highest rate for its priority stream, and refuses one in fifo.
    assert [stream["capture"]["mode"] for stream in example["streams"]] == ["mailbox", "fifo", "fifo"]
    # A fifo length is only read for a raw stream's own queue; an HEVC stream takes none.
    assert all("fifo_length" not in stream["capture"] for stream in example["streams"])
    guide = (CAMERA_STREAMER / "argus_sender" / "README.md").read_text()
    assert "A priority\nstream must use the default mailbox policy regardless of codec" in guide
    assert "otherwise it uses the first maximum-rate stream" in guide


def _filled_for_argus(value, where: str):
    """The Argus example with a station's values in place: a sensor mode beside what ``_filled`` fills in."""
    if isinstance(value, dict):
        return {key: _filled_for_argus(inner, f"{where}.{key}") for key, inner in value.items()}
    if isinstance(value, list):
        return [_filled_for_argus(inner, f"{where}[{index}]") for index, inner in enumerate(value)]
    if isinstance(value, str) and ss.PLACEHOLDER_MARK in value and where.endswith("cameras[0].mode"):
        return 0
    return _filled(value, where)


def test_the_argus_example_with_a_stations_values_in_place_starts_three_cameras_without_anything_of_sipl(
    recorded_main, station_calibration, tmp_path: Path
):
    example = yaml.safe_load(ARGUS_EXAMPLE.read_text())
    profile = tmp_path / "station.yaml"
    filled = _filled_for_argus(example, "")
    assert ss.placeholders(filled) == []
    profile.write_text(yaml.safe_dump(filled, sort_keys=False))
    assert ss.main(_argv(profile, "--no-rectify")) == 0
    bridge = _child(recorded_main, "bridge").command
    assert bridge.count("--stream") == 3
    assert [camera["role"] for camera in _state(recorded_main)["cameras"].values()] == [
        "ego",
        "wrist_left",
        "wrist_right",
    ]
    # An Argus sender: nvargus-daemon is left running, the deploy builds no SIPL backend, and the pictures are
    # not signalled as full range. The bridge takes no flag for that from any backend; what says it is the
    # receiver's config, for each of the three streams: limited range, BT.601.
    assert not any("stop-daemon" in deploy or "--with-sipl" in deploy for deploy in recorded_main.deploys)
    assert "--source-full-range" not in bridge
    received = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"]
    assert [(one["name"], one["full_range"], one["color_matrix"]) for one in received] == [
        ("head", False, "bt601"),
        ("left_wrist", False, "bt601"),
        ("right_wrist", False, "bt601"),
    ]
    # The profile reaches the sender as the station filled it in, capture modes included.
    sent = yaml.safe_load((recorded_main.workdir / "sender.yaml").read_text())
    assert [stream["capture"] for stream in sent["streams"]] == [
        {"mode": "mailbox"},
        {"mode": "fifo"},
        {"mode": "fifo"},
    ]
    assert sent["capture_backend"] == "argus"


@pytest.mark.skipif(
    not (CAMERA_STREAMER / "argus_sender" / "src" / "Config.cpp").is_file(),
    reason="the sender's source is absent from this tree",
)
def test_the_argus_example_uses_only_keys_the_senders_parser_knows():
    parser = (CAMERA_STREAMER / "argus_sender" / "src" / "Config.cpp").read_text()
    example = yaml.safe_load(ARGUS_EXAMPLE.read_text())
    keys = set(example)
    for section in ("network", "runtime"):
        keys |= set(example.get(section) or {})
    for stream in example["streams"]:
        keys |= set(stream) | set(stream["output"]) | set(stream["capture"])
        keys |= {key for camera in stream["cameras"] for key in camera}
    assert all(f'"{key}"' in parser for key in keys), sorted(key for key in keys if f'"{key}"' not in parser)
    # The values the example does write are ones the parser takes.
    assert '"mailbox"' in parser and '"fifo"' in parser and "argus" in parser


# --- the one-camera start, held to what it was -------------------------------------------------------------------

ONE_CAMERA_RECEIVER = """version: 1
receiver:
  host: 192.0.2.10
  port: 5000
  gpu_id: 0
  max_record_bytes: 268435456
  stats_log_interval_s: 2
ipc:
  socket_path: {socket}
  owner_name: egocap_start_system
  queue_size: 1024
streams:
- index: 0
  name: head
  type: mono
  width: 2560
  height: 1984
  output_format: nv12
  ring_depth: 6
  full_range: true
  color_matrix: bt709
  ipc:
    mono: head
"""

ONE_CAMERA_DESCRIPTOR = """livekit:
  url: ws://127.0.0.1:7880
  room: egocap-room
  publisher: egocap-bridge
  timestamp_basis: capture_monotonic_us
  streams:
  - name: head
    track: sensing-head
    width: 1280
    height: 992
    fps: 60
"""


def test_a_one_stream_start_writes_the_files_and_says_the_lines_it_did_before_there_were_three(
    recorded_main, capsys
):
    assert ss.main([*one_camera.ORIN_ARGV]) == 0
    workdir = recorded_main.workdir
    assert (workdir / "receiver.yaml").read_text() == ONE_CAMERA_RECEIVER.format(
        socket=workdir / "camera_receiver.sock"
    )
    assert (workdir / "streams.yaml").read_text() == ONE_CAMERA_DESCRIPTOR
    profile = yaml.safe_load(ss.DEFAULT_SENDER_CONFIG.read_text())
    assert (workdir / "sender.yaml").read_text() == yaml.safe_dump(profile, sort_keys=False)
    out = capsys.readouterr().out.splitlines()
    # Where the launcher's own log is comes first; what it says of the start follows as it always did.
    assert out[0] == f"launcher log: {workdir / ss.LAUNCHER_LOG} (everything printed here is written there too)"
    # Then the stream's own line, as every stream of a profile has one: its role, its size and its track.
    assert out[1] == "stream 'head': ego, 2560x1984, track sensing-head"
    assert out[2] == "stream 'head': published as received; no rectification is switched on for it"
    assert out[3] == f"sender config {ss.DEFAULT_SENDER_CONFIG}: 60 fps, 4 Mbit/s, release egocap-start"
    assert out[4].startswith("the Orin sender stops after 3600 s (about ")


def test_a_one_stream_start_is_on_its_own_streams_track_and_keeps_the_head_role_whatever_it_is_called(
    recorded_main, tmp_path: Path
):
    profile = one_camera._profile_with_stream_id(tmp_path, "left_wrist")
    assert ss.main([*one_camera.ORIN_ARGV, "--sender-config", str(profile)]) == 0
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--stream") + 1] == "left_wrist=sensing-left_wrist:2"
    assert _state(recorded_main)["cameras"]["left_wrist"]["role"] == "ego"


def test_two_mono_streams_load_in_the_profiles_order(tmp_path: Path):
    def head_and_left(config):
        del config["streams"][2]

    config = ss.load_sender_config(_profile(tmp_path, head_and_left))
    settings = ss.sender_settings(config)
    assert settings.stream_ids == ("head", "left_wrist")
    received = yaml.safe_load(ss.receiver_yaml("h", 1, "s", ss.stream_sizes(settings, None, None)))["streams"]
    assert [(one["index"], one["name"]) for one in received] == [(0, "head"), (1, "left_wrist")]


# --- stopping ----------------------------------------------------------------------------------------------------


def test_the_three_camera_stack_is_stopped_last_started_first_each_child_gone_before_the_next_is_signalled(
    tmp_path: Path, monkeypatch
):
    events, ready, started = tmp_path / "events", [], []
    real_sleep, real_start = time.sleep, ss.Stack.start

    def start_a_real_child(self, name, command, env=None, cwd=None, grace_s=ss.DEFAULT_GRACE_S, **flags):
        # A real process stands in for each program, so the launcher's own stop is what ends it.
        ready.append(tmp_path / f"{name}.ready")
        stand_in = [sys.executable, "-c", one_camera.POLITE_CHILD, name, str(events), str(ready[-1])]
        started.append(name)
        return real_start(self, name, stand_in, grace_s=grace_s, **flags)

    def interrupt_once_every_child_is_up(_seconds):
        deadline = time.monotonic() + 20
        while not all(path.exists() for path in ready):
            assert time.monotonic() < deadline, "a stand-in never became ready"
            real_sleep(0.02)
        # Once: the stop that follows waits on its children with the same clock.
        monkeypatch.setattr(ss.time, "sleep", real_sleep)
        raise KeyboardInterrupt

    class Done:
        returncode = 0

    class Timesync:
        lan_address_toward = staticmethod(lambda host: "192.0.2.1")
        reference_id_for = staticmethod(lambda host: "C000020A")

    workdir = tmp_path / "run"
    workdir.mkdir()
    frontend = tmp_path / "built.html"
    frontend.write_text("")
    # As the recorded runs are set up, without their stand-ins for starting and stopping a child.
    monkeypatch.setattr(ss.signal, "signal", lambda *_: None)
    monkeypatch.setattr(ss.tempfile, "mkdtemp", lambda **_: str(workdir))
    monkeypatch.setattr(ss, "FRONTEND_INDEX", frontend)
    monkeypatch.setattr(ss.Stack, "start", start_a_real_child)
    monkeypatch.setattr(ss.Stack, "wait_until", lambda *_, **__: None)
    monkeypatch.setattr(ss, "ensure_receiver_environment", lambda _output=None: None)
    monkeypatch.setattr(ss.subprocess, "run", lambda command, **_: Done())
    monkeypatch.setattr(ss, "run_supervised", lambda _stack, command: 0)
    monkeypatch.setattr(ss, "load_timesync_tool", lambda _path: Timesync)
    monkeypatch.setattr(ss.time, "sleep", interrupt_once_every_child_is_up)
    assert ss.main(_argv(_profile(tmp_path), "--no-rectify")) == 0
    assert started == ["sender", "livekit", "capture-server", "backend", "receiver", "bridge", "timesync-follower"]
    lines = [line.split() for line in events.read_text().splitlines()]
    assert [(name, what) for name, what, _stamp in lines] == [
        (name, what) for name in reversed(started) for what in ("int", "exit")
    ]
    stamps = [float(stamp) for _name, _what, stamp in lines]
    assert stamps == sorted(stamps)


def test_the_help_says_how_several_streams_are_given_their_roles(capsys):
    with pytest.raises(SystemExit):
        ss.parse_args(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "with more than one stream none is guessed" in text
    assert "every stream" in text
