# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The stream-id track contract: a stream's LiveKit track is ``sensing-<stream id>``, for any number of
streams, and a camera role is a separate statement that names no track."""

from __future__ import annotations

from pathlib import Path

import pytest
import test_start_system as one_camera
import test_start_system_three_cameras as three_cameras
import yaml

from capture_server import protocol
from capture_server.livekit_streams import load_livekit_streams
from egocap.calibration.files import ROLE_INTRINSICS
from egocap.calibration.rectification_files import read_streams_state
from egocap_web.operator_settings import OperatorSettingsStore

ss = one_camera.ss
recorded_main = one_camera.recorded_main
station_calibration = one_camera.station_calibration
_child, _command, _mock_chain = one_camera._child, one_camera._command, one_camera._mock_chain

#: A rig of a stereo head camera sent as two mono streams and two wrist cameras: id, device, picture size.
FOUR = (
    ("head_left", 7, (2560, 1984)),
    ("head_right", 6, (2560, 1984)),
    ("wrist_left", 5, (1920, 1536)),
    ("wrist_right", 4, (1920, 1536)),
)
#: The same rig at the sizes the test lenses are made for, with the role each camera is saved under.
SMALL = (
    ("head_left", (640, 496), "ego"),
    ("head_right", (640, 496), None),
    ("wrist_left", (640, 480), "wrist_left"),
    ("wrist_right", (640, 496), "wrist_right"),
)


FOUR_IDS = ("head_left", "head_right", "wrist_left", "wrist_right")


def _write(tmp_path: Path, streams: list[dict]) -> Path:
    config = yaml.safe_load(ss.DEFAULT_SENDER_CONFIG.read_text())
    config["streams"] = streams
    path = tmp_path / "rig.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def _four(tmp_path: Path) -> Path:
    return _write(tmp_path, [three_cameras._stream(name, device, size) for name, device, size in FOUR])


def _state(recorded):
    return read_streams_state(recorded.workdir / ss.STREAMS_STATE_FILE)


def _declared(recorded) -> list[dict]:
    return yaml.safe_load((recorded.workdir / "streams.yaml").read_text())["livekit"]["streams"]


@pytest.mark.parametrize(
    "names",
    [("head",), ("head", "left_wrist", "right_wrist"), ("head_left", "head_right", "wrist_left", "wrist_right")],
)
def test_every_stream_of_one_three_or_four_is_on_the_track_named_for_its_id(recorded_main, tmp_path: Path, names):
    streams = [three_cameras._stream(name, device, (640, 496)) for device, name in enumerate(names)]
    assert ss.main([*_mock_chain(tmp_path, *names), "--sender-config", str(_write(tmp_path, streams))]) == 0
    assert [(one["name"], one["track"]) for one in _declared(recorded_main)] == [
        (name, f"sensing-{name}") for name in names
    ]
    bridge = _child(recorded_main, "bridge").command
    given = [bridge[place + 1] for place, flag in enumerate(bridge) if flag == "--stream"]
    assert given == [f"{name}=sensing-{name}:2" for name in names]


def test_a_lone_stream_that_is_not_called_head_is_on_its_own_track_and_still_the_head_camera(
    recorded_main, tmp_path: Path, capsys
):
    profile = _write(tmp_path, [three_cameras._stream("wrist", 0, (640, 496))])
    assert ss.main([*_mock_chain(tmp_path, "wrist"), "--sender-config", str(profile)]) == 0
    assert [(one["name"], one["track"]) for one in _declared(recorded_main)] == [("wrist", "sensing-wrist")]
    assert _state(recorded_main).cameras["wrist"].role == "ego"
    assert "stream 'wrist': ego, 640x496, track sensing-wrist\n" in capsys.readouterr().out


def test_a_four_stream_profile_starts_end_to_end_with_the_mock_each_stream_at_its_own_size(
    recorded_main, tmp_path: Path, capsys
):
    assert ss.main([*_mock_chain(tmp_path, *FOUR_IDS), "--sender-config", str(_four(tmp_path))]) == 0
    names = [child.name for child in recorded_main.children]
    assert names == ["mock-sender", "livekit", "capture-server", "backend", "receiver", "bridge"]
    assert (
        "--stream head_left:2560x1984@30 --stream head_right:2560x1984@30 "
        "--stream wrist_left:1920x1536@30 --stream wrist_right:1920x1536@30"
    ) in _command(recorded_main, "mock-sender")
    assert (
        "--stream head_left=sensing-head_left:2 --stream head_right=sensing-head_right:2 "
        "--stream wrist_left=sensing-wrist_left:2 --stream wrist_right=sensing-wrist_right:2"
    ) in _command(recorded_main, "bridge")
    received = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"]
    assert [(one["index"], one["name"], one["width"], one["height"]) for one in received] == [
        (0, "head_left", 2560, 1984),
        (1, "head_right", 2560, 1984),
        (2, "wrist_left", 1920, 1536),
        (3, "wrist_right", 1920, 1536),
    ]
    assert [(one["name"], one["track"], one["width"], one["height"]) for one in _declared(recorded_main)] == [
        ("head_left", "sensing-head_left", 1280, 992),
        ("head_right", "sensing-head_right", 1280, 992),
        ("wrist_left", "sensing-wrist_left", 960, 768),
        ("wrist_right", "sensing-wrist_right", 960, 768),
    ]
    out = capsys.readouterr().out
    # No role is taken from an id, not even from one spelt as a role is.
    for name, _device, (width, height) in FOUR:
        assert f"stream {name!r}: no camera role, {width}x{height}, track sensing-{name}\n" in out
    state = _state(recorded_main)
    assert {name: camera.role for name, camera in state.cameras.items()} == dict.fromkeys(
        [name for name, _device, _size in FOUR]
    )
    assert all(camera.rectification is None for camera in state.cameras.values())


def test_capture_server_offers_every_stream_of_the_launchers_file_by_what_the_file_says(
    recorded_main, tmp_path: Path
):
    assert ss.main([*_mock_chain(tmp_path, *FOUR_IDS), "--sender-config", str(_four(tmp_path))]) == 0
    offered = load_livekit_streams(recorded_main.workdir / "streams.yaml")
    assert [(one.name, one.track) for one in offered] == [(name, f"sensing-{name}") for name, *_ in FOUR]
    protocol.check_livekit_streams(offered)


def test_the_launcher_bridges_as_many_streams_as_capture_server_offers_and_refuses_one_more(
    recorded_main, tmp_path: Path, capsys
):
    assert ss.MAX_STREAMS == protocol._MAX_LIVEKIT_STREAMS

    def ids(count: int) -> list[str]:
        return [f"cam{n}" for n in range(count)]

    def rig(count: int) -> Path:
        return _write(tmp_path, [three_cameras._stream(f"cam{n}", n, (640, 496)) for n in range(count)])

    assert (
        ss.main([*_mock_chain(tmp_path, *ids(ss.MAX_STREAMS)), "--sender-config", str(rig(ss.MAX_STREAMS))]) == 0
    )
    protocol.check_livekit_streams(load_livekit_streams(recorded_main.workdir / "streams.yaml"))
    capsys.readouterr()
    recorded_main.children.clear()
    assert (
        ss.main(
            [*_mock_chain(tmp_path, *ids(ss.MAX_STREAMS + 1)), "--sender-config", str(rig(ss.MAX_STREAMS + 1))]
        )
        == 1
    )
    assert recorded_main.children == []
    assert capsys.readouterr().err == (
        "error: rig.yaml has 9 streams, and the launcher bridges at most 8, which is as many camera streams as "
        "CaptureServer offers in one session; leave fewer streams in it\n"
    )


def test_roles_saved_by_stream_id_still_choose_each_lens_and_table_and_a_fourth_stream_is_left_as_received(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path, capsys
):
    """The saved roles, not the track and not the id, say whose lens corrects a stream: the stream called
    head_right has none, and one called wrist_left fills the role it was saved under."""
    lenses = three_cameras._lenses()
    for role, camera in (("ego", "head_left"), ("wrist_left", "wrist_left"), ("wrist_right", "wrist_right")):
        lenses[role]["camera"] = camera
    three_cameras._calibrate_all(station_calibration, **lenses)
    three_cameras._save_plan(station_calibration, three_cameras.PLAN)
    saved = {role: name for name, _size, role in SMALL if role is not None}
    OperatorSettingsStore(saved_roles_file).update({"camera_roles": saved}, None, None)
    profile = _write(
        tmp_path, [three_cameras._stream(name, n, size) for n, (name, size, _role) in enumerate(SMALL)]
    )
    argv = [*one_camera.ORIN_ARGV, "--sender-config", str(profile)]
    assert ss.main(argv) == 0
    workdir = recorded_main.workdir
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--stream") : bridge.index("--fps")] == [
        "--stream",
        "head_left=sensing-head_left:1",
        "--gpu-step",
        f"head_left:rectify={workdir / 'rectify_ego.icrmap'}",
        "--stream",
        "head_right=sensing-head_right:2",
        "--stream",
        "wrist_left=sensing-wrist_left:1",
        "--gpu-step",
        f"wrist_left:rectify={workdir / 'rectify_wrist_left.icrmap'}",
        "--stream",
        "wrist_right=sensing-wrist_right:1",
        "--gpu-step",
        f"wrist_right:rectify={workdir / 'rectify_wrist_right.icrmap'}",
    ]
    state = _state(recorded_main)
    assert {name: camera.role for name, camera in state.cameras.items()} == {
        name: role for name, _size, role in SMALL
    }
    for name, _size, role in SMALL:
        record = state.cameras[name].rectification
        assert (record is None) == (role is None)
        assert role is None or record["calibration"]["file"] == ROLE_INTRINSICS[role]
    # The uncorrected one is declared at the size the bridge shrinks it to, the others at their plans'.
    assert [(one["name"], one["width"], one["height"]) for one in _declared(recorded_main)] == [
        ("head_left", 480, 360),
        ("head_right", 320, 248),
        ("wrist_left", 320, 240),
        ("wrist_right", 400, 300),
    ]
    out = capsys.readouterr().out
    assert "stream 'head_right': no camera role, 640x496, track sensing-head_right\n" in out
    assert (
        "'head_right' has no camera role and is published as received, and recorded so, with no correction: "
        "every camera role has its camera\n"
    ) in out
    assert "identify the cameras" not in out
    assert "WARNING: stream 'head_right': published as received; no rectification is switched on for it\n" in out


def test_a_station_whose_ids_are_head_and_the_two_wrists_keeps_its_saved_roles_under_the_new_tracks(
    recorded_main, station_calibration, saved_roles_file, tmp_path: Path
):
    """Saved state from before the tracks were named for ids: the roles file and lens files stamped for their
    stream load as they are, and only the three track names differ."""
    three_cameras._calibrate_all(station_calibration)
    three_cameras._save_plan(station_calibration, three_cameras.PLAN)
    three_cameras._save_roles(saved_roles_file)
    before = saved_roles_file.read_bytes()
    assert ss.main(three_cameras._argv(three_cameras._profile(tmp_path), roles=[])) == 0
    assert saved_roles_file.read_bytes() == before
    assert [(one["name"], one["track"]) for one in _declared(recorded_main)] == [
        ("head", "sensing-head"),
        ("left_wrist", "sensing-left_wrist"),
        ("right_wrist", "sensing-right_wrist"),
    ]
    state = _state(recorded_main)
    assert {name: camera.role for name, camera in state.cameras.items()} == {
        "head": "ego",
        "left_wrist": "wrist_left",
        "right_wrist": "wrist_right",
    }
    assert all(camera.rectification is not None for camera in state.cameras.values())
