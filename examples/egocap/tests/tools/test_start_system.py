# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib.util
import json
import os
import re
import shlex
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    WRIST_OFFSETS,
    load_intrinsics,
)
from egocap.calibration.rectification_files import STREAMS_STATE_ENV, plan_path, read_streams_state, write_plan
from egocap.calibration.rectify import OutputGeometry, RemapTableError, plan_rectification, read_remap_table

EGOCAP = Path(__file__).resolve().parents[2]
# tools/ is a plain scripts directory, not a package.
sys.path.insert(0, str(EGOCAP / "tools"))
import start_system as ss  # noqa: E402

# The library's test helpers are not a package either, so the synthetic lenses are loaded by their path.
_helpers = importlib.util.spec_from_file_location(
    "start_system_rectify_helpers", EGOCAP / "tests" / "recording" / "unit" / "calibration_rectify_helpers.py"
)
rectify_helpers = importlib.util.module_from_spec(_helpers)
_helpers.loader.exec_module(rectify_helpers)

EXAMPLE_STATION = ss.DEFAULT_STATION_CONFIG
# Synthetic tracking only: the camera chain stays as it would be without --mock.
MOCK_TRACKING = ["--mock", "pico", "manus"]
TIMESYNC_STUB = (
    "def lan_address_toward(host):\n    return '192.0.2.2'\n\n\ndef reference_id_for(host):\n    return 'REFID'\n"
)


@pytest.fixture(autouse=True)
def station_calibration(monkeypatch, tmp_path: Path) -> Path:
    # The launcher reads the station's rectification plan, and no test may meet the one this machine holds.
    directory = tmp_path / "station-calibration"
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(directory))
    return directory


def _decode(segment: str) -> bytes:
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


def test_publisher_token_is_a_verifiable_hs256_jwt():
    token = ss.publisher_token("k", "s3cret", "room-a", "bridge")
    header, body, signature = token.split(".")
    expected = hmac.new(b"s3cret", f"{header}.{body}".encode(), hashlib.sha256).digest()
    assert _decode(signature) == expected
    claims = json.loads(_decode(body))
    assert claims["iss"] == "k"
    assert claims["sub"] == "bridge"
    assert claims["video"]["room"] == "room-a"
    assert claims["video"]["canPublish"] is True


def test_generated_configs_parse_and_carry_parameters(tmp_path):
    streams = yaml.safe_load(ss.streams_yaml("ws://h:1", "r", "p", [("head", 640, 480)], 30, "b"))
    stream = streams["livekit"]["streams"][0]
    assert (stream["track"], stream["width"], stream["height"]) == ("sensing-head", 640, 480)

    socket_path = str(tmp_path / "s.sock")
    receiver = yaml.safe_load(ss.receiver_yaml("h", 5555, socket_path, [("head", 640, 480)]))
    assert receiver["ipc"]["socket_path"] == socket_path
    assert receiver["receiver"]["port"] == 5555
    assert (receiver["streams"][0]["width"], receiver["streams"][0]["height"]) == (640, 480)

    assert streams["livekit"]["timestamp_basis"] == "b"
    assert stream["name"] == "head"
    assert receiver["streams"][0]["name"] == "head"
    assert receiver["streams"][0]["ipc"]["mono"] == "head"
    assert (receiver["streams"][0]["full_range"], receiver["streams"][0]["color_matrix"]) == (False, "bt601")
    sipl = yaml.safe_load(
        ss.receiver_yaml("h", 5555, socket_path, [("head", 640, 480)], full_range=True, color_matrix="bt709")
    )
    assert (sipl["streams"][0]["full_range"], sipl["streams"][0]["color_matrix"]) == (True, "bt709")


def test_streams_yaml_adds_network_check_only_when_asked():
    args = ("ws://h:1", "r", "p", [("head", 640, 480)], 30, "monotonic_us")
    assert "network_check" not in yaml.safe_load(ss.streams_yaml(*args))["livekit"]
    assert "network_check" not in yaml.safe_load(ss.streams_yaml(*args, network_check=False))["livekit"]
    assert yaml.safe_load(ss.streams_yaml(*args, network_check=True))["livekit"]["network_check"] == {}


def test_streams_yaml_with_network_check_loads_through_the_capture_server_loader(tmp_path: Path):
    from capture_server.livekit_streams import load_livekit_offer, load_livekit_streams
    from capture_server.network_check import NetworkCheckPolicy

    args = ("ws://h:1", "r", "p", [("head", 640, 480)], 30, "monotonic_us")
    for enabled, expected in ((False, None), (True, NetworkCheckPolicy())):
        path = tmp_path / f"streams-{enabled}.yaml"
        path.write_text(ss.streams_yaml(*args, network_check=enabled))
        offer = load_livekit_offer(path)
        assert offer.network_check == expected
        assert [s.name for s in load_livekit_streams(path)] == ["head"]


def test_streams_yaml_marks_only_the_named_mock_cameras(tmp_path: Path):
    from capture_server.livekit_streams import load_livekit_offer

    streams = [("head", 640, 480), ("left", 640, 480), ("right", 640, 480)]
    args = ("ws://h:1", "r", "p", streams, 30, "monotonic_us")
    marked = yaml.safe_load(ss.streams_yaml(*args, mock_names=["head", "right"]))["livekit"]["streams"]
    assert {s["name"]: s.get("mock") for s in marked} == {"head": True, "left": None, "right": True}
    assert all("mock" not in s for s in yaml.safe_load(ss.streams_yaml(*args))["livekit"]["streams"])
    path = tmp_path / "streams.yaml"
    path.write_text(ss.streams_yaml(*args, mock_names=["head"]))
    assert {s.name: s.mock for s in load_livekit_offer(path).streams} == {
        "head": True,
        "left": False,
        "right": False,
    }


def test_control_token_found_or_absent(tmp_path: Path):
    log = tmp_path / "backend.log"
    log.write_text(f"noise\n{ss.CONTROL_TOKEN_MARKER} abc\n")
    assert ss.control_token(log) == "abc"
    log.write_text("noise only\n")
    assert ss.control_token(log) is None


def test_main_rejects_a_hostname_orin(monkeypatch, capsys, tmp_path: Path):
    installed: list[tuple] = []
    monkeypatch.setattr(signal, "signal", lambda *args: installed.append(args))
    monkeypatch.setattr(ss.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    argv = [
        "--orin",
        "user@some-host-name",
        "--deploy-script",
        str(ss.DEPLOY_SCRIPT),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
    ]
    assert ss.main(argv) == 1
    assert "IPv4 address" in capsys.readouterr().err


def test_main_refuses_to_start_without_a_built_frontend(monkeypatch, capsys, tmp_path: Path):
    def fail_start(*_, **__):
        raise AssertionError("a child process was started")

    workdir = tmp_path / "work"
    workdir.mkdir()
    installed: list[tuple] = []
    monkeypatch.setattr(signal, "signal", lambda *args: installed.append(args))
    monkeypatch.setattr(ss.tempfile, "mkdtemp", lambda **_: str(workdir))
    monkeypatch.setattr(ss, "FRONTEND_INDEX", tmp_path / "dist" / "index.html")
    monkeypatch.setattr(ss.Stack, "start", fail_start)
    argv = [
        "--orin",
        "user@192.0.2.10",
        "--deploy-script",
        str(ss.DEPLOY_SCRIPT),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
    ]
    assert ss.main(argv) == 1
    assert "frontend is not built" in capsys.readouterr().err


def test_descriptor_declares_the_bridge_downscaled_size_and_the_receiver_the_sensor_size(
    monkeypatch, capsys, tmp_path: Path
):
    commands: dict[str, list[str]] = {}

    def record_start(self, name, command, *_, **__):
        commands[name] = list(command)
        if name == "bridge":
            # The bridge is the last thing the files under test feed; stop the run once it is launched.
            raise ss.StartupError("stop after the bridge")

    workdir = tmp_path / "work"
    workdir.mkdir()
    index = tmp_path / "dist" / "index.html"
    index.parent.mkdir()
    index.write_text("")
    timesync = tmp_path / "timesync_tool.py"
    timesync.write_text(TIMESYNC_STUB, encoding="utf-8")
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(ss.tempfile, "mkdtemp", lambda **_: str(workdir))
    monkeypatch.setattr(ss, "FRONTEND_INDEX", index)
    monkeypatch.setattr(ss.Stack, "start", record_start)
    monkeypatch.setattr(ss.Stack, "wait_until", lambda *_, **__: None)
    monkeypatch.setattr(ss.Stack, "stop_all", lambda *_: [])
    monkeypatch.setattr(ss, "port_taken", lambda kind, number, host="": False)
    monkeypatch.setattr(ss.subprocess, "run", lambda *_, **__: SimpleNamespace(returncode=0))
    argv = [
        "--orin",
        "user@192.0.2.5",
        "--deploy-script",
        str(ss.DEPLOY_SCRIPT),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
    ]
    argv += ["--timesync-tool", str(timesync), "--host-lan-ip", "192.0.2.2"]
    assert ss.main(argv) == 1
    assert "stop after the bridge" in capsys.readouterr().err

    declared = yaml.safe_load((workdir / "streams.yaml").read_text())["livekit"]["streams"][0]
    received = yaml.safe_load((workdir / "receiver.yaml").read_text())["streams"][0]
    assert (declared["width"], declared["height"]) == (2560 // ss.BRIDGE_DOWNSCALE, 1984 // ss.BRIDGE_DOWNSCALE)
    assert (declared["width"], declared["height"]) == (1280, 992)
    assert (received["width"], received["height"]) == (2560, 1984)
    bridge = commands["bridge"]
    assert bridge[bridge.index("--stream") + 1].endswith(f":{ss.BRIDGE_DOWNSCALE}")


def test_default_profile_gives_the_head_camera_settings():
    config = ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG)
    assert ss.sender_settings(config) == ss.SenderSettings(
        port=5000,
        fps=60,
        total_bitrate_mbps=4,
        stream_ids=("head",),
        full_range=True,
        sipl=True,
        sizes=((None, None),),
    )


def test_s56c_shf3l_profile_gives_four_sized_streams():
    config = ss.load_sender_config(ss.EGOCAP_ROOT / "configs/s56c-shf3l-camera-settings.yaml")
    assert ss.sender_settings(config) == ss.SenderSettings(
        port=5000,
        fps=30,
        total_bitrate_mbps=24,
        stream_ids=("head_left", "head_right", "wrist_left", "wrist_right"),
        full_range=True,
        sipl=True,
        sizes=((2560, 1984), (2560, 1984), (1920, 1536), (1920, 1536)),
    )


@pytest.mark.parametrize("assign_roles", [False, True])
def test_s56c_shf3l_profile_launches_every_stream_with_only_explicit_roles(recorded_main, assign_roles):
    profile = ss.EGOCAP_ROOT / "configs/s56c-shf3l-camera-settings.yaml"
    roles = {"head_left": "ego", "wrist_left": "wrist_left", "wrist_right": "wrist_right"} if assign_roles else {}
    role_args = [arg for name, role in roles.items() for arg in ("--stream-role", f"{name}={role}")]
    assert ss.main([*ORIN_ARGV, "--sender-config", str(profile), "--no-rectify", *role_args]) == 0
    received = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"]
    assert [(stream["name"], stream["width"], stream["height"]) for stream in received] == [
        ("head_left", 2560, 1984),
        ("head_right", 2560, 1984),
        ("wrist_left", 1920, 1536),
        ("wrist_right", 1920, 1536),
    ]
    declared = yaml.safe_load((recorded_main.workdir / "streams.yaml").read_text())["livekit"]["streams"]
    state = _state(recorded_main)["cameras"]
    for source, stream in zip(received, declared, strict=True):
        name = source["name"]
        assert (stream["name"], stream["track"], stream["width"], stream["height"]) == (
            name,
            f"sensing-{name}",
            source["width"] // 2,
            source["height"] // 2,
        )
        assert f"--stream {name}=sensing-{name}:2" in _command(recorded_main, "bridge")
        assert state[name]["role"] == roles.get(name)


def test_argus_backend_is_not_full_range():
    config = {**ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG), "capture_backend": "argus"}
    settings = ss.sender_settings(config)
    assert (settings.full_range, settings.sipl) == (False, False)


def test_overrides_replace_only_their_values():
    config = ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG, 60, 9, 5100)
    assert ss.sender_settings(config) == ss.SenderSettings(
        port=5100,
        fps=60,
        total_bitrate_mbps=9,
        stream_ids=("head",),
        full_range=True,
        sipl=True,
        sizes=((None, None),),
    )
    partial = ss.sender_settings(ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG, fps=15))
    assert (partial.fps, partial.total_bitrate_mbps, partial.port) == (15, 4, 5000)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["streams"][0]["output"].update(fps=0),
        lambda c: c["streams"][0]["output"].pop("fps"),
        lambda c: c.update(capture_backend="auto"),
        lambda c: c.pop("capture_backend"),
        lambda c: c["streams"][0].pop("id"),
        lambda c: c["streams"][0].update(id=""),
    ],
)
def test_sender_settings_rejects_an_incomplete_profile(mutate):
    config = ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG)
    mutate(config)
    with pytest.raises(ss.StartupError):
        ss.sender_settings(config)


def test_load_sender_config_rejects_missing_file_and_no_streams(tmp_path: Path):
    with pytest.raises(ss.StartupError):
        ss.load_sender_config(tmp_path / "absent.yaml")
    empty = tmp_path / "empty.yaml"
    empty.write_text("streams: []\n")
    with pytest.raises(ss.StartupError):
        ss.load_sender_config(empty)


def _profile_with(tmp_path: Path, mutate) -> Path:
    config = yaml.safe_load(ss.DEFAULT_SENDER_CONFIG.read_text())
    mutate(config)
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize("section", ["network", "output"])
def test_load_sender_config_treats_a_null_section_as_empty_and_applies_overrides(tmp_path: Path, section: str):
    def null_it(config):
        if section == "network":
            config["network"] = None
        else:
            config["streams"][0]["output"] = None

    config = ss.load_sender_config(_profile_with(tmp_path, null_it), 30, 12, 5701)
    output = config["streams"][0]["output"]
    assert output["fps"] == 30 and output["bitrate_mbps"] == 12
    assert config["network"]["port"] == 5701
    if section == "network":
        assert config["network"] == {"port": 5701}
    else:
        assert output == {"fps": 30, "bitrate_mbps": 12}


@pytest.mark.parametrize(
    ("mutate", "key"),
    [
        (lambda c: c.update(network=5), "network"),
        (lambda c: c["streams"][0].update(output=[1]), "output"),
        (lambda c: c.update(streams=[3]), "streams[0]"),
    ],
)
def test_load_sender_config_rejects_a_wrongly_typed_section(tmp_path: Path, mutate, key: str):
    with pytest.raises(ss.StartupError, match=key.replace("[", r"\[").replace("]", r"\]")):
        ss.load_sender_config(_profile_with(tmp_path, mutate))


def test_load_sender_config_rejects_malformed_yaml(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [")
    with pytest.raises(ss.StartupError):
        ss.load_sender_config(bad)


def test_start_of_a_missing_executable_is_a_startup_error_with_no_child(tmp_path: Path):
    stack = ss.Stack(tmp_path)
    with pytest.raises(ss.StartupError, match="cannot start ghost"):
        stack.start("ghost", [str(tmp_path / "no-such-tool")])
    assert stack.children == []


def test_check_station_cameras_accepts_the_example_station():
    ss.check_station_cameras(EXAMPLE_STATION)


def test_check_station_cameras_accepts_a_station_without_video_sources(tmp_path: Path):
    station = tmp_path / "station.yaml"
    station.write_text("stations:\n  one:\n    meta: {}\n")
    ss.check_station_cameras(station)


def test_check_station_cameras_accepts_an_empty_video_sources_list(tmp_path: Path):
    station = tmp_path / "station.yaml"
    station.write_text("stations:\n  one:\n    video_sources: []\n")
    ss.check_station_cameras(station)


def test_check_station_cameras_refuses_a_station_that_lists_video_sources(tmp_path: Path):
    station = tmp_path / "station.yaml"
    station.write_text("stations:\n  one:\n    video_sources:\n      - {name: front, device_id: ABC}\n")
    with pytest.raises(ss.StartupError, match=r"video_sources \['front'\].*leave video_sources out"):
        ss.check_station_cameras(station)


@pytest.mark.parametrize("video_sources", ["", "video_sources: []\n"])
def test_check_station_cameras_accepts_a_flat_station(tmp_path: Path, video_sources: str):
    station = tmp_path / "station.yaml"
    station.write_text("meta: {egocap_station_name: bench}\n" + video_sources)
    ss.check_station_cameras(station)


def test_check_station_cameras_refuses_flat_video_sources(tmp_path: Path):
    station = tmp_path / "station.yaml"
    station.write_text("video_sources:\n  - {name: front, device_id: ABC}\n")
    with pytest.raises(ss.StartupError, match=r"video_sources \['front'\].*leave video_sources out"):
        ss.check_station_cameras(station)


def test_stack_stop_all_terminates_child(tmp_path: Path):
    stack = ss.Stack(tmp_path)
    child = stack.start("sleeper", ["sleep", "30"])
    assert child.process.poll() is None
    stack.stop_all()
    assert child.process.poll() is not None


def test_wait_until_raises_when_child_exits_early(tmp_path: Path):
    stack = ss.Stack(tmp_path)
    child = stack.start("quick", ["true"])
    try:
        with pytest.raises(ss.StartupError):
            stack.wait_until(child, lambda: False, "ready", 5)
    finally:
        stack.stop_all()


POLITE_CHILD = """
import signal, sys, time
name, shared, ready = sys.argv[1:4]
def log(what):
    with open(shared, "a") as f:
        f.write(f"{name} {what} {time.monotonic()}\\n")
def on_int(*_):
    log("int")
    time.sleep(0.3)
    log("exit")
    sys.exit(0)
signal.signal(signal.SIGINT, on_int)
open(ready, "w").close()
time.sleep(60)
"""

STUBBORN_CHILD = """
import signal, sys, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
open(sys.argv[1], "w").close()
time.sleep(60)
"""


def _await_files(paths: list[Path]) -> None:
    deadline = time.monotonic() + 10
    while not all(p.exists() for p in paths):
        assert time.monotonic() < deadline, "child never became ready"
        time.sleep(0.02)


def _polite(stack: ss.Stack, tmp_path: Path, name: str, **kwargs) -> Path:
    ready = tmp_path / f"{name}.ready"
    stack.start(name, [sys.executable, "-c", POLITE_CHILD, name, str(tmp_path / "events"), str(ready)], **kwargs)
    return ready


def _stubborn(stack: ss.Stack, tmp_path: Path, name: str, **kwargs) -> Path:
    ready = tmp_path / f"{name}.ready"
    stack.start(name, [sys.executable, "-c", STUBBORN_CHILD, str(ready)], **kwargs)
    return ready


@pytest.fixture
def stack(tmp_path: Path):
    stack = ss.Stack(tmp_path)
    yield stack
    # Whatever a test left running must not outlive it.
    for child in stack.children:
        try:
            os.killpg(child.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            # The test already stopped this child's group; reaping it below is all that is left to do.
            pass
        child.process.wait(timeout=5)


def test_stop_all_signals_in_reverse_order_and_waits_for_each_exit(stack, tmp_path: Path):
    ready = [_polite(stack, tmp_path, n) for n in "abc"]
    _await_files(ready)
    stack.stop_all()
    events = [line.split() for line in (tmp_path / "events").read_text().splitlines()]
    assert [(n, what) for n, what, _ in events] == [
        ("c", "int"),
        ("c", "exit"),
        ("b", "int"),
        ("b", "exit"),
        ("a", "int"),
        ("a", "exit"),
    ]
    stamps = [float(t) for _, _, t in events]
    assert stamps == sorted(stamps)
    assert all(c.process.poll() == 0 for c in stack.children)


def test_child_that_ignores_sigint_is_killed_after_its_grace(stack, tmp_path: Path):
    stubborn = _stubborn(stack, tmp_path, "stubborn", grace_s=0.5)
    polite = _polite(stack, tmp_path, "polite")
    _await_files([stubborn, polite])
    started = time.monotonic()
    stack.stop_all()
    assert time.monotonic() - started < 5
    assert all(c.process.poll() is not None for c in stack.children)
    assert stack.children[0].process.returncode == -signal.SIGKILL
    assert stack.children[1].process.returncode == 0


def test_child_whose_group_is_already_gone_is_treated_as_stopped(stack, tmp_path: Path, monkeypatch):
    ready = [_polite(stack, tmp_path, n) for n in "ab"]
    _await_files(ready)
    real_killpg = os.killpg
    calls: list[int] = []

    def flaky_killpg(pgid: int, sig: int) -> None:
        calls.append(pgid)
        real_killpg(pgid, sig)
        if len(calls) == 1:
            raise ProcessLookupError

    monkeypatch.setattr(ss.os, "killpg", flaky_killpg)
    stack.stop_all()
    assert calls[0] == stack.children[1].process.pid
    # b's first signal reports its group as gone; it is not an error, and both children still end up stopped.
    assert [c.process.poll() for c in stack.children] == [0, 0]


def test_grace_is_recorded_per_child(stack, tmp_path: Path):
    ready = [_polite(stack, tmp_path, "a", grace_s=7), _polite(stack, tmp_path, "b")]
    _await_files(ready)
    assert stack.children[0].grace_s == 7
    assert stack.children[1].grace_s == ss.DEFAULT_GRACE_S
    stack.stop_all()


def test_second_ctrl_c_kills_the_child_and_the_rest_at_once(stack, tmp_path: Path, monkeypatch):
    ready = [
        _stubborn(stack, tmp_path, "a", grace_s=30),
        _stubborn(stack, tmp_path, "b", grace_s=30),
        _stubborn(stack, tmp_path, "c", grace_s=30),
    ]
    _await_files(ready)
    last = stack.children[2].process
    real_wait = last.wait
    calls = []

    def interrupted_wait(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real_wait(*args, **kwargs)

    monkeypatch.setattr(last, "wait", interrupted_wait)
    started = time.monotonic()
    stack.stop_all()
    assert time.monotonic() - started < 5
    assert [c.process.returncode for c in stack.children] == [-signal.SIGKILL] * 3


def test_mock_sender_command_follows_the_profile():
    settings = ss.sender_settings(ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG))
    command = ss.mock_sender_command("python", Path("mock.py"), settings, [("head", 2560, 1984)])
    assert command == ["python", "mock.py", "--port", "5000", "--stream", "head:2560x1984@60"]


def test_bridge_timing_arguments_for_mock_and_real_sender():
    assert ss.bridge_timing_arguments(True, None, None, 12301) == ["--timestamp-basis", "monotonic_us"]
    real = " ".join(ss.bridge_timing_arguments(False, "192.0.2.10", "C000020A", 12301))
    assert "--timestamp-basis capture_monotonic_us" in real
    assert "--chrony-sender 192.0.2.10 --chrony-sender-refid C000020A --chrony-pc-port 12301" in real
    assert "--sender-clock" not in real
    assert "--source-full-range" not in real


def test_main_refuses_orin_together_with_mock(monkeypatch, capsys, tmp_path: Path):
    installed: list[tuple] = []
    monkeypatch.setattr(signal, "signal", lambda *args: installed.append(args))
    monkeypatch.setattr(ss.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    assert ss.main(["--orin", "user@192.0.2.10", "--bridge", "b", "--livekit-server", "l", "--mock", "head"]) == 1
    assert "do not pass --orin" in capsys.readouterr().err


def test_main_refuses_a_missing_mock_sender(monkeypatch, capsys, tmp_path: Path):
    def fail_start(*_, **__):
        raise AssertionError("a child process was started")

    installed: list[tuple] = []
    monkeypatch.setattr(signal, "signal", lambda *args: installed.append(args))
    monkeypatch.setattr(ss.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    monkeypatch.setattr(ss.Stack, "start", fail_start)
    argv = _mock_chain(tmp_path)
    argv[argv.index("--mock-sender") + 1] = str(tmp_path / "missing.py")
    assert ss.main(argv) == 1
    assert "the mock sender" in capsys.readouterr().err


def test_default_tool_paths_are_tracked_repo_files():
    args = ss.parse_args([])
    assert args.deploy_script == ss.DEPLOY_SCRIPT and args.deploy_script.is_file()
    assert args.mock_sender == ss.MOCK_SENDER and args.mock_sender.is_file()
    assert args.timesync_tool == ss.TIMESYNC_TOOL and args.timesync_tool.is_file()


def test_capture_camera_is_an_unknown_option(capsys):
    with pytest.raises(SystemExit) as excinfo:
        ss.parse_args(["--capture-camera", "front=ABC"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments: --capture-camera" in capsys.readouterr().err


def test_main_refuses_a_station_file_that_lists_video_sources(monkeypatch, capsys, tmp_path: Path):
    installed: list[tuple] = []
    monkeypatch.setattr(signal, "signal", lambda *args: installed.append(args))
    monkeypatch.setattr(ss.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    station = tmp_path / "station.yaml"
    station.write_text("stations:\n  one:\n    video_sources:\n      - {name: front, device_id: ABC}\n")
    assert ss.main(["--station-config", str(station)]) == 1
    assert "video_sources ['front']" in capsys.readouterr().err


@pytest.fixture
def recorded_main(monkeypatch, tmp_path: Path):
    # Every child, wait, deploy and sleep is stubbed; the wait loop ends by raising KeyboardInterrupt.
    workdir = tmp_path / "work"
    workdir.mkdir()
    frontend = tmp_path / "index.html"
    frontend.write_text("")
    children: list[SimpleNamespace] = []
    deploys: list[list[str]] = []
    tables: dict[str, object] = {}

    def fake_start(
        self, name, command, env=None, cwd=None, grace_s=ss.DEFAULT_GRACE_S, leader_only=False, optional=False
    ):
        log = self.workdir / f"{name}.log"
        log.write_text("")
        if name == "bridge":
            # The launcher removes its remap tables when it exits, so what the bridge would load is read here.
            tables.update({path.name: read_remap_table(path) for path in self.workdir.glob("*.icrmap")})
        children.append(
            SimpleNamespace(name=name, command=list(command), env=env, leader_only=leader_only, optional=optional)
        )
        managed = ss.Managed(name, SimpleNamespace(poll=lambda: None, pid=0), log, grace_s, leader_only, optional)
        self.children.append(managed)
        return managed

    def interrupt(_seconds):
        raise KeyboardInterrupt

    installed: list[tuple] = []
    monkeypatch.setattr(signal, "signal", lambda *args: installed.append(args))
    monkeypatch.setattr(ss.tempfile, "mkdtemp", lambda **_: str(workdir))
    monkeypatch.setattr(ss, "FRONTEND_INDEX", frontend)
    monkeypatch.setattr(ss.Stack, "start", fake_start)
    monkeypatch.setattr(ss.Stack, "wait_until", lambda *_, **__: None)
    # The fake children are not real processes, so there is nothing to signal and nothing is left running.
    monkeypatch.setattr(ss.Stack, "stop_all", lambda self: [])
    # Whatever this machine happens to run on the stack's ports does not decide these tests.
    monkeypatch.setattr(ss, "port_taken", lambda kind, number, host="": False)
    monkeypatch.setattr(ss, "ensure_receiver_environment", lambda _output=None: None)
    # Every deploy, stop and timesync step is recorded and reports success.
    monkeypatch.setattr(
        ss.subprocess, "run", lambda command, **_: deploys.append(list(command)) or SimpleNamespace(returncode=0)
    )
    # The supervised helper (time-sync status) is recorded like the other commands.
    monkeypatch.setattr(ss, "run_supervised", lambda _stack, command: deploys.append(list(command)) or 0)
    monkeypatch.setattr(
        ss,
        "load_timesync_tool",
        lambda _path: SimpleNamespace(
            lan_address_toward=lambda host: "192.0.2.1", reference_id_for=lambda host: "C000020A"
        ),
    )
    monkeypatch.setattr(ss.time, "sleep", interrupt)
    return SimpleNamespace(children=children, deploys=deploys, workdir=workdir, installed=installed, tables=tables)


def _command(recorded, name: str) -> str:
    return " ".join(next(c.command for c in recorded.children if c.name == name))


def test_a_start_with_real_capture_looks_for_a_cloudxr_service_first_and_a_mock_start_does_not(
    recorded_main, monkeypatch
):
    looked = []
    monkeypatch.setattr(ss, "report_cloudxr", lambda: looked.append([c.name for c in recorded_main.children]))
    argv = [
        "--orin",
        "user@192.0.2.10",
        "--deploy-script",
        str(ss.DEPLOY_SCRIPT),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
    ]
    assert ss.main([*argv]) == 0
    # Once, before any program is started.
    assert looked == [[]]
    assert "capture-server" in [c.name for c in recorded_main.children]
    looked.clear()
    assert ss.main(MOCK_TRACKING) == 0
    assert looked == []


def test_a_station_that_says_it_does_not_use_cloudxr_gets_no_look_and_no_line_about_a_service(
    recorded_main, monkeypatch, capsys, report_cloudxr
):
    # The look itself, with what it would find and say standing by: a station with no service running.
    looked = []
    session = SimpleNamespace(
        default_install_dir=lambda: looked.append("looked") or "install",
        find_session=lambda install: "session",
        launch_lines=lambda found: ["CloudXR service: not running. Tracking will not start without it."],
    )
    monkeypatch.setitem(sys.modules, "cloudxr_session", session)
    monkeypatch.setattr(ss, "report_cloudxr", report_cloudxr)
    argv = [
        "--orin",
        "user@192.0.2.10",
        "--deploy-script",
        str(ss.DEPLOY_SCRIPT),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
    ]
    assert ss.main([*argv, "--no-cloudxr"]) == 0
    assert looked == [] and "CloudXR" not in capsys.readouterr().out
    assert "capture-server" in [c.name for c in recorded_main.children]
    # Without the option the same start looks, and says the line.
    assert ss.main([*argv]) == 0
    assert looked == ["looked"]
    assert "CloudXR service: not running. Tracking will not start without it." in capsys.readouterr().out


def test_sender_verbose_is_passed_to_the_deploy_run_only_when_asked(recorded_main):
    argv = [
        "--orin",
        "user@192.0.2.10",
        "--deploy-script",
        str(ss.DEPLOY_SCRIPT),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
    ]
    assert ss.main([*argv]) == 0
    assert "--verbose" not in _command(recorded_main, "sender")
    recorded_main.children.clear()
    assert ss.main([*argv, "--sender-verbose"]) == 0
    assert "--verbose" in _command(recorded_main, "sender").split()


def test_main_starts_the_orin_chain_in_order(recorded_main):
    argv = [
        "--orin",
        "user@192.0.2.10",
        "--deploy-script",
        str(ss.DEPLOY_SCRIPT),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
    ]
    assert ss.main([*argv, "--bridge-bitrate-mbps", "50", "--bridge-scale-div", "1"]) == 0
    names = [c.name for c in recorded_main.children]
    assert names == ["sender", "livekit", "capture-server", "backend", "receiver", "bridge", "timesync-follower"]
    capture = _command(recorded_main, "capture-server")
    assert "--camera" not in capture
    assert "--livekit-streams" in capture
    assert "--mock" not in capture
    bridge = _command(recorded_main, "bridge")
    assert "--bitrate-mbps 50" in bridge
    declared = yaml.safe_load((recorded_main.workdir / "streams.yaml").read_text())["livekit"]["streams"][0]
    assert (declared["width"], declared["height"]) == (2560, 1984)
    assert "--timestamp-basis capture_monotonic_us" in bridge
    assert "--sender-clock" not in bridge
    assert "--source-full-range" not in bridge
    colour = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"][0]
    assert (colour["full_range"], colour["color_matrix"]) == (True, "bt709")
    assert "--config" in _command(recorded_main, "receiver")
    release_deploys = [d for d in recorded_main.deploys if "--with-sipl" in d]
    assert len(release_deploys) == 1
    assert [str(release_deploys[0][1]), release_deploys[0][2]] == [str(ss.DEPLOY_SCRIPT), "user@192.0.2.10"]


def test_mock_tracking_mocks_only_the_capture_server(recorded_main):
    argv = [
        "--orin",
        "user@192.0.2.10",
        "--deploy-script",
        str(ss.DEPLOY_SCRIPT),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
    ]
    assert ss.main([*argv, *MOCK_TRACKING]) == 0
    assert [c.name for c in recorded_main.children] == [
        "sender",
        "livekit",
        "capture-server",
        "backend",
        "receiver",
        "bridge",
        "timesync-follower",
    ]
    assert "--mock" in _command(recorded_main, "capture-server").split()
    assert "--timestamp-basis capture_monotonic_us" in _command(recorded_main, "bridge")
    declared = yaml.safe_load((recorded_main.workdir / "streams.yaml").read_text())["livekit"]
    assert declared["timestamp_basis"] == "capture_monotonic_us"


def test_bridge_nvenc_preset_defaults_to_4_and_follows_the_flag(recorded_main):
    assert ss.main([*ORIN_ARGV]) == 0
    assert "--nvenc-preset 4" in _command(recorded_main, "bridge")
    recorded_main.children.clear()
    assert ss.main([*ORIN_ARGV, "--bridge-nvenc-preset", "1"]) == 0
    assert "--nvenc-preset 1" in _command(recorded_main, "bridge")


def test_bridge_nvenc_preset_rejects_other_values(capsys):
    with pytest.raises(SystemExit):
        ss.parse_args(["--bridge-nvenc-preset", "3"])
    assert "invalid choice" in capsys.readouterr().err


def test_main_wires_chrony_into_the_bridge_and_starts_the_follower_after_it(recorded_main):
    assert ss.main([*ORIN_ARGV]) == 0
    names = [c.name for c in recorded_main.children]
    assert names.index("timesync-follower") > names.index("bridge")
    bridge = _command(recorded_main, "bridge")
    assert "--chrony-sender 192.0.2.10 --chrony-sender-refid C000020A --chrony-pc-port 12301" in bridge


def test_the_timing_follower_is_optional_unless_chrony_is_required(recorded_main):
    assert ss.main([*ORIN_ARGV]) == 0
    follower = next(c for c in recorded_main.children if c.name == "timesync-follower")
    assert follower.optional
    others = [c for c in recorded_main.children if c.name != "timesync-follower"]
    assert not any(c.optional for c in others)


def test_the_timing_follower_is_required_with_require_chrony(recorded_main):
    assert ss.main([*ORIN_ARGV, "--require-chrony"]) == 0
    follower = next(c for c in recorded_main.children if c.name == "timesync-follower")
    assert not follower.optional


def _exited(name: str, optional: bool, tmp_path: Path, code: int = 1) -> ss.Managed:
    return ss.Managed(
        name,
        SimpleNamespace(poll=lambda: code, returncode=code, pid=0),
        tmp_path / f"{name}.log",
        optional=optional,
    )


def _running(name: str, tmp_path: Path) -> ss.Managed:
    return ss.Managed(name, SimpleNamespace(poll=lambda: None, returncode=None, pid=0), tmp_path / f"{name}.log")


def test_watch_keeps_the_stack_up_when_an_optional_child_exits(monkeypatch, capsys, tmp_path: Path):
    stack = SimpleNamespace(children=[_running("backend", tmp_path), _exited("timesync-follower", True, tmp_path)])
    ticks: list[int] = []

    def sleep(_seconds):
        ticks.append(1)
        if len(ticks) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(ss.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        ss.watch(stack)
    out = capsys.readouterr().out
    assert out.count("timesync-follower exited with 1") == 1
    assert "preview stays up" in out


def test_watch_returns_a_required_child_that_exits(tmp_path: Path):
    backend = _exited("backend", False, tmp_path, code=3)
    stack = SimpleNamespace(children=[_exited("timesync-follower", True, tmp_path), backend])
    assert ss.watch(stack) is backend


def test_the_deploy_always_replaces_the_release_and_reboots_only_on_request(recorded_main):
    assert ss.main([*ORIN_ARGV]) == 0
    assert all("--replace" in d for d in recorded_main.deploys if "deploy" in d)
    assert not any(d[-1] == "reboot" for d in recorded_main.deploys)
    recorded_main.deploys.clear()
    assert ss.main([*ORIN_ARGV, "--reboot-orin"]) == 0
    commands = [d[3] for d in recorded_main.deploys if len(d) > 3]
    assert commands.index("reboot") < commands.index("deploy")


def test_the_required_follower_exit_stops_the_stack(tmp_path: Path):
    follower = _exited("timesync-follower", False, tmp_path)
    assert ss.watch(SimpleNamespace(children=[_running("backend", tmp_path), follower])) is follower


def test_stop_daemon_runs_only_for_the_sipl_backend(recorded_main, tmp_path: Path):
    assert ss.main([*ORIN_ARGV]) == 0
    assert any(d[-1] == "stop-daemon" for d in recorded_main.deploys)
    recorded_main.deploys.clear()
    argus = {**ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG), "capture_backend": "argus"}
    config = tmp_path / "argus.yaml"
    config.write_text(yaml.safe_dump(argus))
    assert ss.main([*ORIN_ARGV, "--sender-config", str(config)]) == 0
    assert not any(d[-1] == "stop-daemon" for d in recorded_main.deploys)
    colour = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"][0]
    assert (colour["full_range"], colour["color_matrix"]) == (False, "bt601")


TIMESYNC_TOOL = ss.REPO_ROOT / "src/core/timesync/tools/timesync_tool.py"


@pytest.mark.skipif(
    not TIMESYNC_TOOL.is_file(), reason="the timesync tool comes from the timesync PR, absent from this tree"
)
def test_every_timesync_command_the_launcher_issues_is_accepted_by_the_real_timesync_tool(
    recorded_main, monkeypatch
):
    spec = importlib.util.spec_from_file_location("timesync_tool_real", TIMESYNC_TOOL)
    tool = importlib.util.module_from_spec(spec)
    # The tool's dataclasses look their module up by name while the class bodies run.
    monkeypatch.setitem(sys.modules, spec.name, tool)
    spec.loader.exec_module(tool)
    dispatched: list[str] = []
    # The tool looks its commands up by module-level name when it runs, so replacing them records the dispatch
    # without installing or configuring anything.
    for name in ("cmd_ensure_local", "cmd_follow", "cmd_configure_remote", "cmd_status"):
        monkeypatch.setattr(tool, name, lambda args, _name=name: dispatched.append(_name) or 0)
    assert ss.main([*ORIN_ARGV, "--timesync-tool", str(TIMESYNC_TOOL)]) == 0
    issued = [d[2:] for d in recorded_main.deploys if d[1] == str(TIMESYNC_TOOL)]
    issued += [c.command[2:] for c in recorded_main.children if c.command[1] == str(TIMESYNC_TOOL)]
    assert {command[0] for command in issued} == {"ensure-local", "follow", "configure-remote", "status"}
    for command in issued:
        assert tool.main(command) == 0, command
    assert len(dispatched) == len(issued)


def test_the_page_address_is_printed_before_time_sync_starts(recorded_main, capsys):
    assert ss.main([*ORIN_ARGV]) == 0
    out = capsys.readouterr().out
    assert out.index("Ego Capture is up") < out.index("setting up time sync")
    assert "time sync: settled" in out


def test_a_child_that_dies_during_time_sync_stops_startup(recorded_main, monkeypatch, capsys):
    real_start = ss.Stack.start

    def start(self, name, command, *args, **kwargs):
        managed = real_start(self, name, command, *args, **kwargs)
        if name == "timesync-follower":
            # The bridge dies once time sync is under way. One that had exited before the page is announced is
            # said in place of the announcement.
            bridge = next(child for child in self.children if child.name == "bridge")
            bridge.process.poll = lambda: 3
            bridge.process.returncode = 3
        return managed

    monkeypatch.setattr(ss.Stack, "start", start)
    assert ss.main([*ORIN_ARGV]) == 1
    captured = capsys.readouterr()
    assert "bridge exited with 3" in captured.err
    # The banner was printed first: the preview is up while time sync runs.
    assert "Ego Capture is up" in captured.out


def test_the_receiver_python_follows_the_receivers_own_environment_variables(monkeypatch, tmp_path: Path):
    spaced = tmp_path / "a dir" / "python"
    spaced.parent.mkdir()
    spaced.write_text("")
    monkeypatch.setenv("CAMERA_RECEIVER_PYTHON", str(spaced))
    words = shlex.split(ss.default_receiver_command())
    assert words[0] == str(spaced)
    assert words[1].endswith("camera_receiver.py")
    monkeypatch.delenv("CAMERA_RECEIVER_PYTHON")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").write_text("")
    monkeypatch.setenv("CAMERA_RECEIVER_VENV", str(venv))
    assert shlex.split(ss.default_receiver_command())[0] == str(venv / "bin/python")


def test_the_remote_stop_on_exit_is_skipped_when_the_orin_was_never_contacted(recorded_main, monkeypatch):
    monkeypatch.setattr(ss, "FRONTEND_INDEX", Path("/nonexistent/index.html"))
    assert ss.main([*ORIN_ARGV]) == 1
    assert not any(d[-1] == "stop" for d in recorded_main.deploys)


def test_a_remote_stop_that_times_out_on_exit_does_not_raise(recorded_main, monkeypatch, capsys):
    stops: list[int] = []
    real_run = ss.subprocess.run

    def run(command, **kwargs):
        if command[-1] == "stop":
            stops.append(1)
            if len(stops) == 2:  # the one on exit; the first clears a sender an earlier run left
                raise ss.subprocess.TimeoutExpired(command, kwargs.get("timeout", 0))
        return real_run(command, **kwargs)

    monkeypatch.setattr(ss.subprocess, "run", run)
    # Nothing is raised, and the run is not called a clean one: its sender may still hold the cameras.
    assert ss.main([*ORIN_ARGV]) == 1
    assert "could not confirm that the Orin sender stopped" in capsys.readouterr().err


DEPLOY_TOOL = ss.DEPLOY_SCRIPT


def test_a_missing_deploy_script_fails_before_anything_starts(recorded_main, tmp_path: Path, capsys):
    missing = tmp_path / "no_deploy.py"
    argv = ["--orin", "user@192.0.2.10", "--deploy-script", str(missing), "--bridge", "b", "--livekit-server", "l"]
    assert ss.main([*argv]) == 1
    assert f"--orin needs the sender deploy script; {missing} is not a file" in capsys.readouterr().err
    assert recorded_main.children == [] and recorded_main.deploys == []


def test_every_deploy_command_the_launcher_issues_is_accepted_by_the_real_deploy_tool(recorded_main, monkeypatch):
    spec = importlib.util.spec_from_file_location("deploy_sender_real", DEPLOY_TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    dispatched: list[str] = []
    for name in dir(tool):
        if name.startswith("cmd_"):
            monkeypatch.setattr(tool, name, lambda *a, _name=name, **k: dispatched.append(_name))
    assert ss.main([*ORIN_ARGV]) == 0
    issued = [d[2:] for d in recorded_main.deploys if str(d[1]) == str(ss.DEPLOY_SCRIPT)]
    issued += [c.command[2:] for c in recorded_main.children if str(c.command[1]) == str(ss.DEPLOY_SCRIPT)]
    assert any(command[1] == "stop-daemon" for command in issued)
    for command in issued:
        # `target command ...` is exactly how the launcher calls the tool; the real parser must accept it.
        assert tool.main(command) == 0, command
    assert "cmd_stop_daemon" in dispatched
    assert len(dispatched) == len(issued)


def test_main_starts_the_mock_chain_in_order(recorded_main, tmp_path: Path):
    argv = _mock_chain(tmp_path)
    assert ss.main(argv) == 0
    names = [c.name for c in recorded_main.children]
    assert names == ["mock-sender", "livekit", "capture-server", "backend", "receiver", "bridge"]
    assert _mock_names(recorded_main) == ["manus", "pico"]
    bridge = _command(recorded_main, "bridge")
    assert "--timestamp-basis monotonic_us" in bridge
    assert "--sender-clock" not in bridge
    assert "--source-full-range" not in bridge
    colour = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"][0]
    assert (colour["full_range"], colour["color_matrix"]) == (False, "bt601")
    assert recorded_main.deploys == []
    for child in recorded_main.children:
        assert "ISAAC_ROOT" not in (child.env or {})
    pythonpath = recorded_main.children[2].env["PYTHONPATH"]
    assert "manus_calibration" not in pythonpath


ORIN_ARGV = [
    "--orin",
    "user@192.0.2.10",
    "--deploy-script",
    str(ss.DEPLOY_SCRIPT),
    "--bridge",
    "b",
    "--livekit-server",
    "l",
]


def test_main_returns_zero_when_the_sender_finishes_its_run(recorded_main, monkeypatch, capsys):
    started = ss.Stack.start

    def start(self, name, *args, **kwargs):
        managed = started(self, name, *args, **kwargs)
        if name == "sender":
            managed.process = SimpleNamespace(poll=lambda: 0, pid=0, returncode=0)
        return managed

    monkeypatch.setattr(ss.Stack, "start", start)
    assert ss.main([*ORIN_ARGV]) == 0
    captured = capsys.readouterr()
    assert "finished" in captured.out
    assert "error" not in captured.err


@pytest.mark.parametrize(("name", "code"), [("sender", 3), ("receiver", 0)])
def test_main_fails_when_the_sender_errors_or_another_child_exits(recorded_main, monkeypatch, capsys, name, code):
    started = ss.Stack.start

    def start(self, n, *args, **kwargs):
        managed = started(self, n, *args, **kwargs)
        if n == name:
            managed.process = SimpleNamespace(poll=lambda: code, pid=0, returncode=code)
        return managed

    monkeypatch.setattr(ss.Stack, "start", start)
    assert ss.main([*ORIN_ARGV]) == 1
    assert f"{name} exited with {code}" in capsys.readouterr().err


def test_main_installs_the_stop_handlers_and_starts_the_backend_leader_only(recorded_main, tmp_path: Path):
    argv = _mock_chain(tmp_path)
    assert ss.main(argv) == 0
    # While the stack is up Ctrl-C and the signals that mean stop take one path, once; the stop then sets its own
    # handlers, under which the same signals only hurry it.
    first = {}
    for sig, handler in recorded_main.installed:
        first.setdefault(sig, handler)
    request = first[signal.SIGINT]
    assert isinstance(request, ss.StopRequest)
    assert first[signal.SIGTERM] is request and first[signal.SIGHUP] is request
    during_the_stop = [sig for sig, handler in recorded_main.installed if handler is not request]
    assert set(during_the_stop) == {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
    leader_only = {c.name: c.leader_only for c in recorded_main.children}
    assert leader_only["backend"] is True


GRANDCHILD = """
import signal, sys, time
pid_file, int_file = sys.argv[1:3]
def on_int(*_):
    open(int_file, "w").write("grandchild-int")
    sys.exit(0)
signal.signal(signal.SIGINT, on_int)
open(pid_file, "w").write(str(__import__("os").getpid()))
time.sleep(60)
"""

PARENT_OF_GRANDCHILD = """
import signal, subprocess, sys, time
from pathlib import Path
grandchild, pid_file, int_file, ready = sys.argv[1:5]
subprocess.Popen([sys.executable, "-c", grandchild, pid_file, int_file])
while not Path(pid_file).exists():
    time.sleep(0.02)
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
open(ready, "w").close()
time.sleep(60)
"""


def _with_grandchild(stack: ss.Stack, tmp_path: Path, **kwargs) -> tuple[Path, Path, Path]:
    pid_file, int_file, ready = tmp_path / "gc.pid", tmp_path / "gc.int", tmp_path / "parent.ready"
    command = [sys.executable, "-c", PARENT_OF_GRANDCHILD, GRANDCHILD, str(pid_file), str(int_file), str(ready)]
    stack.start("parent", command, **kwargs)
    _await_files([ready])
    return pid_file, int_file, ready


def _assert_pid_gone(pid: int) -> None:
    # A killed orphan stays visible until init reaps it, so allow a moment.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise AssertionError(f"pid {pid} still exists")


def test_leader_only_child_keeps_its_helper_from_the_polite_signal_and_the_helper_is_killed(stack, tmp_path: Path):
    pid_file, int_file, _ = _with_grandchild(stack, tmp_path, leader_only=True)
    stack.stop_all()
    assert stack.children[0].process.poll() is not None
    assert not int_file.exists()
    _assert_pid_gone(int(pid_file.read_text()))


def test_helper_left_in_the_group_of_an_exited_child_is_killed(stack, tmp_path: Path):
    pid_file, int_file, _ = _with_grandchild(stack, tmp_path)
    stack.stop_all()
    assert stack.children[0].process.poll() is not None
    _assert_pid_gone(int(pid_file.read_text()))


def test_sighup_during_stop_kills_everything_at_once_and_restores_the_handler(stack, tmp_path: Path):
    ready = [_stubborn(stack, tmp_path, "a", grace_s=30), _stubborn(stack, tmp_path, "b", grace_s=30)]
    _await_files(ready)
    before = signal.getsignal(signal.SIGHUP)
    timer = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGHUP))
    timer.start()
    started = time.monotonic()
    try:
        stack.stop_all()
    finally:
        timer.cancel()
    assert time.monotonic() - started < 5
    assert [c.process.returncode for c in stack.children] == [-signal.SIGKILL] * 2
    assert signal.getsignal(signal.SIGHUP) is before


def test_default_profile_declares_no_sender_clock_responder():
    network = ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG)["network"]
    assert "timing_extension" not in network and "clock_port" not in network


def test_parse_args_timesync_defaults(monkeypatch):
    args = ss.parse_args([])
    assert args.chrony_cmd_port == 12301
    assert args.chrony_wait == 120.0
    assert args.require_chrony is False
    assert args.timesync_tool.as_posix().endswith("src/core/timesync/tools/timesync_tool.py")


def test_load_timesync_tool_exposes_module_functions(tmp_path: Path):
    tool = tmp_path / "fake_tool.py"
    tool.write_text("def lan_address_toward(h):\n    return h\n\ndef reference_id_for(a):\n    return 'ID' + a\n")
    module = ss.load_timesync_tool(tool)
    assert module.reference_id_for("y") == "IDy"


def test_load_timesync_tool_missing_file_raises(tmp_path: Path):
    with pytest.raises(ss.StartupError, match="does not exist"):
        ss.load_timesync_tool(tmp_path / "absent.py")


def test_default_receiver_uses_its_venv_python_when_present(monkeypatch, tmp_path: Path):
    receiver_dir = tmp_path / "examples/integrations/camera_streamer/camera_receiver"
    (receiver_dir / ".venv/bin").mkdir(parents=True)
    (receiver_dir / ".venv/bin/python").write_text("")
    monkeypatch.setattr(ss, "REPO_ROOT", tmp_path)
    assert ss.default_receiver_command().startswith(f"{receiver_dir}/.venv/bin/python ")
    (receiver_dir / ".venv/bin/python").unlink()
    assert ss.default_receiver_command().startswith("python3 ")


def test_ensure_receiver_environment_runs_setup_only_when_something_is_missing(monkeypatch, tmp_path: Path):
    receiver_dir = tmp_path / "examples/integrations/camera_streamer/camera_receiver"
    (receiver_dir / ".venv/bin").mkdir(parents=True)
    (receiver_dir / "codec").mkdir()
    monkeypatch.setattr(ss, "REPO_ROOT", tmp_path)
    calls = []
    monkeypatch.setattr(ss.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    ss.ensure_receiver_environment()
    assert calls == [(["bash", str(receiver_dir / "setup.sh")], {"check": True})]
    calls.clear()
    # Given the launcher's output for a helper, the setup prints there and not straight to the terminal.
    ss.ensure_receiver_environment({"stdout": 7, "stderr": 7})
    assert calls == [(["bash", str(receiver_dir / "setup.sh")], {"check": True, "stdout": 7, "stderr": 7})]
    calls.clear()
    (receiver_dir / ".venv/bin/python").write_text("")
    (receiver_dir / "codec/_camera_receiver_codec.cpython-313-x86_64-linux-gnu.so").write_text("")
    ss.ensure_receiver_environment()
    assert calls == []


class _FakeProcess:
    def __init__(self, returncode: int | None) -> None:
        self.returncode = returncode
        self.pid = 0

    def poll(self):
        return self.returncode


def _run_main_with_stub_children(monkeypatch, tmp_path: Path, extra_argv: list[str], exit_codes=None):
    """Run main() against a REPO_ROOT without a receiver venv.

    Returns (exit code, argv per child, run calls, receiver dir).

    ``exit_codes`` maps a child name to the code its poll() reports; other children keep running.
    """
    exit_codes = exit_codes or {}
    started: dict[str, list[str]] = {}
    runs: list = []
    workdir = tmp_path / "work"
    workdir.mkdir()
    index = tmp_path / "dist" / "index.html"
    index.parent.mkdir()
    index.write_text("")
    timesync = tmp_path / "timesync_tool.py"
    timesync.write_text(TIMESYNC_STUB, encoding="utf-8")
    receiver_dir = tmp_path / "repo/examples/integrations/camera_streamer/camera_receiver"
    receiver_dir.mkdir(parents=True)

    def fake_start(self, name, command, *_, **__):
        started[name] = list(command)
        log = self.workdir / f"{name}.log"
        log.write_text("")
        child = ss.Managed(name, _FakeProcess(exit_codes.get(name)), log)
        self.children.append(child)
        return child

    class _Done:
        returncode = 0

    monkeypatch.delenv("EGOCAP_RECEIVER", raising=False)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(ss, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(ss.tempfile, "mkdtemp", lambda **_: str(workdir))
    monkeypatch.setattr(ss, "FRONTEND_INDEX", index)
    monkeypatch.setattr(ss.Stack, "start", fake_start)
    monkeypatch.setattr(ss.Stack, "wait_until", lambda *_, **__: None)
    monkeypatch.setattr(ss.Stack, "stop_all", lambda *_: [])
    monkeypatch.setattr(ss, "port_taken", lambda kind, number, host="": False)
    monkeypatch.setattr(ss.subprocess, "run", lambda cmd, **__: runs.append(list(cmd)) or _Done())
    monkeypatch.setattr(ss.time, "sleep", lambda *_: None)
    argv = [
        "--orin",
        "user@192.0.2.5",
        "--deploy-script",
        str(ss.DEPLOY_SCRIPT),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
    ]
    argv += ["--timesync-tool", str(timesync), "--host-lan-ip", "192.0.2.2", *extra_argv]
    return ss.main(argv), started, runs, receiver_dir


def test_first_run_starts_the_receiver_with_the_venv_python_that_setup_created(monkeypatch, tmp_path: Path):
    venv_python = tmp_path / "repo/examples/integrations/camera_streamer/camera_receiver/.venv/bin/python"
    setups = []

    def fake_setup(output=None):
        # The launcher hands the setup its own output for a helper, so the setup's lines are in the launcher log.
        setups.append(sorted(output or {}) == ["stderr", "stdout"])
        venv_python.parent.mkdir(parents=True)
        venv_python.write_text("")

    monkeypatch.setattr(ss, "ensure_receiver_environment", fake_setup)
    # The sender exits cleanly as soon as the stack is up, which ends the run.
    code, started, _, _ = _run_main_with_stub_children(monkeypatch, tmp_path, [], {"sender": 0})
    assert code == 0
    assert setups == [True]
    assert started["receiver"][0] == str(venv_python)
    assert "python3" not in started["receiver"][0]


def test_explicit_receiver_is_passed_through_without_setup(monkeypatch, tmp_path: Path):
    def fail_setup(_output=None):
        raise AssertionError("setup ran for an explicit receiver")

    monkeypatch.setattr(ss, "ensure_receiver_environment", fail_setup)
    code, started, _, _ = _run_main_with_stub_children(
        monkeypatch, tmp_path, ["--receiver", "custom-python recv.py"], {"sender": 0}
    )
    assert code == 0
    assert started["receiver"][:2] == ["custom-python", "recv.py"]


def _stereo_profile(config: dict) -> None:
    config["streams"][0]["type"] = "stereo"


def _sized(width, height):
    def mutate(config: dict) -> None:
        output = config["streams"][0].setdefault("output", {})
        output["width"], output["height"] = width, height

    return mutate


def test_load_sender_config_refuses_a_stream_that_is_not_mono(tmp_path: Path):
    with pytest.raises(ss.StartupError, match="mono"):
        ss.load_sender_config(_profile_with(tmp_path, _stereo_profile))


def test_frame_size_defaults_to_the_sensor_size_and_follows_the_flags():
    settings = ss.sender_settings(ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG))
    assert ss.frame_size(settings.sizes[0], None, None) == (2560, 1984)
    assert ss.frame_size(settings.sizes[0], 640, 480) == (640, 480)
    with pytest.raises(ss.StartupError, match="divide"):
        ss.frame_size(settings.sizes[0], 641, 480)


def test_frame_size_follows_the_profile_and_refuses_contradicting_flags(tmp_path: Path):
    config = yaml.safe_load(_profile_with(tmp_path, _sized(1280, 960)).read_text())
    settings = ss.sender_settings(config)
    assert ss.frame_size(settings.sizes[0], None, None) == (1280, 960)
    assert ss.frame_size(settings.sizes[0], 1280, 960) == (1280, 960)
    with pytest.raises(ss.StartupError, match="--width 2560 contradicts"):
        ss.frame_size(settings.sizes[0], 2560, None)
    with pytest.raises(ss.StartupError, match="--height"):
        ss.frame_size(settings.sizes[0], None, 1984)


def test_frame_size_refuses_a_profile_that_sets_only_one_dimension(tmp_path: Path):
    config = ss.load_sender_config(_profile_with(tmp_path, _sized(1280, None)))
    with pytest.raises(ss.StartupError, match="both"):
        ss.frame_size(ss.sender_settings(config).sizes[0], None, None)


def test_main_writes_the_profile_output_size_into_the_receiver_and_the_descriptor(recorded_main, tmp_path: Path):
    profile = _profile_with(tmp_path, _sized(1280, 960))
    assert ss.main([*ORIN_ARGV, "--sender-config", str(profile)]) == 0
    declared = yaml.safe_load((recorded_main.workdir / "streams.yaml").read_text())["livekit"]["streams"][0]
    received = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"][0]
    assert (received["width"], received["height"]) == (1280, 960)
    assert (declared["width"], declared["height"]) == (1280 // ss.BRIDGE_DOWNSCALE, 960 // ss.BRIDGE_DOWNSCALE)


def test_main_refuses_a_width_that_contradicts_the_profile(recorded_main, capsys, tmp_path: Path):
    profile = _profile_with(tmp_path, _sized(1280, 960))
    argv = [*ORIN_ARGV, "--sender-config", str(profile), "--width", "2560"]
    assert ss.main(argv) == 1
    assert "contradicts" in capsys.readouterr().err


def _stack_with_child_polling(tmp_path: Path, code):
    stack = ss.Stack(tmp_path)
    stack.children.append(
        ss.Managed("bridge", SimpleNamespace(poll=lambda: code, returncode=code, pid=0), tmp_path / "bridge.log")
    )
    return stack


def test_run_supervised_returns_the_helpers_exit_code(tmp_path: Path):
    stack = _stack_with_child_polling(tmp_path, None)
    assert ss.run_supervised(stack, [sys.executable, "-c", "raise SystemExit(3)"]) == 3


def test_run_supervised_kills_the_helper_when_a_required_child_exits(monkeypatch, tmp_path: Path):
    stack = _stack_with_child_polling(tmp_path, 1)
    helpers = []
    real_popen = ss.subprocess.Popen

    def popen(command, **kwargs):
        helpers.append(real_popen(command, **kwargs))
        return helpers[-1]

    monkeypatch.setattr(ss.subprocess, "Popen", popen)
    with pytest.raises(ss.StartupError, match="bridge exited with 1"):
        ss.run_supervised(stack, ["sleep", "30"])
    assert helpers[0].poll() is not None


#: The synthetic fisheye's own picture size, so its calibration is for the picture the bridge receives.
FISHEYE_SENSOR = ["--width", "640", "--height", "496"]
TABLE = f"rectify_ego{ss.REMAP_TABLE_SUFFIX}"


def _entry(**changes) -> dict:
    """One camera's entry of the rectification plan, as the Rectification tool saves it."""
    entry = {"enabled": True, "output_size_wh": [480, 360], "balance": 0.0, "fov_scale": 1.0}
    return {**entry, "allow_border": False, "K": None, **changes}


def _save_plan(directory: Path, cameras, version=1) -> Path:
    path = plan_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": version, "cameras": cameras}))
    return path


def _calibrate(directory: Path, name: str = HEAD_INTRINSICS, **changes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(rectify_helpers.fisheye_record(**changes)))
    return directory / name


def _mock_chain(tmp_path: Path, *cameras: str) -> list[str]:
    """Every tracking device and the named cameras (the default profile's ``head``) synthetic, on the chain."""
    mock_sender = tmp_path / "mock_sender.py"
    mock_sender.write_text("")
    return [
        "--mock",
        "pico",
        "manus",
        *(cameras or ("head",)),
        "--bridge",
        "b",
        "--livekit-server",
        "l",
        "--mock-sender",
        str(mock_sender),
    ]


def _child(recorded, name: str) -> SimpleNamespace:
    return next(child for child in recorded.children if child.name == name)


def _state(recorded) -> dict:
    return json.loads((recorded.workdir / ss.STREAMS_STATE_FILE).read_text())


def test_a_rectified_head_stream_reaches_the_bridge_as_its_own_rectify_step_and_is_not_shrunk_again(
    recorded_main, station_calibration
):
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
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
        f"head:rectify={workdir / TABLE}",
        "--fps",
        # The profile's rate, 60 since the default profile records at that.
        "60",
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
    # The range and the matrix are no bridge flag: the receiver's config states them, and the fill of the
    # rectify step follows what the receiver's catalog says of the stream.
    received = yaml.safe_load((workdir / "receiver.yaml").read_text())["streams"][0]
    assert (received["full_range"], received["color_matrix"]) == (True, "bt709")


def test_the_scale_divisor_sizes_a_stream_published_as_received_and_a_rectified_one_keeps_its_plans_size(
    recorded_main, station_calibration
):
    # Published as received: the divisor asked for is the bridge's, the descriptor's and the streams state's.
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR, "--bridge-scale-div", "1"]) == 0
    workdir = recorded_main.workdir
    assert "--stream head=sensing-head:1 --fps" in " ".join(_child(recorded_main, "bridge").command)
    declared = yaml.safe_load((workdir / "streams.yaml").read_text())["livekit"]["streams"][0]
    assert (declared["width"], declared["height"]) == (640, 496)
    camera = _state(recorded_main)["cameras"]["head"]
    assert (camera["divisor"], camera["published_size_wh"], camera["rectification"]) == (1, [640, 496], None)
    # Rectified: the plan sets the size and the divisor, whatever the option says.
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    for asked in ("1", "2"):
        assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR, "--bridge-scale-div", asked]) == 0
        workdir = recorded_main.workdir
        # The bridge of this run: the recorder keeps the children of the runs before it.
        command = " ".join([child for child in recorded_main.children if child.name == "bridge"][-1].command)
        assert f"--stream head=sensing-head:1 --gpu-step head:rectify={workdir / TABLE} --fps" in command
        declared = yaml.safe_load((workdir / "streams.yaml").read_text())["livekit"]["streams"][0]
        assert (declared["width"], declared["height"]) == (480, 360)
        camera = _state(recorded_main)["cameras"]["head"]
        assert (camera["divisor"], camera["published_size_wh"]) == (1, [480, 360])


def test_the_descriptor_declares_the_rectified_size_and_the_receiver_still_expects_the_sensor_size(
    recorded_main, station_calibration
):
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    declared = yaml.safe_load((recorded_main.workdir / "streams.yaml").read_text())["livekit"]["streams"][0]
    received = yaml.safe_load((recorded_main.workdir / "receiver.yaml").read_text())["streams"][0]
    assert (declared["name"], declared["width"], declared["height"]) == ("head", 480, 360)
    assert (received["width"], received["height"]) == (640, 496)


def test_the_table_handed_to_the_bridge_is_the_plan_of_the_installed_calibration_for_the_source_size(
    recorded_main, station_calibration
):
    calibration = _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    table = recorded_main.tables[TABLE]
    plan = plan_rectification(load_intrinsics(calibration), (640, 496), OutputGeometry((480, 360)))
    assert (table.source_size_wh, table.output_size_wh) == ((640, 496), (480, 360))
    assert np.array_equal(table.map_x, plan.map_x) and np.array_equal(table.map_y, plan.map_y)
    applied = _state(recorded_main)["cameras"]["head"]["rectification"]
    assert applied["table"] == {"file": TABLE, "fnv1a64": table.fnv1a64, "bytes": 48 + 8 * 480 * 360}
    assert applied["plan_id"] == plan.plan_id
    # A table is of no use once the bridge is gone, and is not left to pile up among the logs.
    assert list(recorded_main.workdir.glob("*.icrmap")) == []


def test_the_streams_state_says_what_each_bridged_camera_is_published_as_and_the_backend_is_given_its_path(
    recorded_main, station_calibration
):
    calibration = _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry(balance=0.2, allow_border=True)})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    assert _child(recorded_main, "backend").env[ss.STREAMS_STATE_ENV] == str(
        recorded_main.workdir / "streams_state.json"
    )
    state = _state(recorded_main)
    assert state["version"] == 1 and state["no_rectify"] is False and list(state["cameras"]) == ["head"]
    assert time.time() - 60 < datetime.fromisoformat(state["written_at"]).timestamp() <= time.time() + 1
    camera = state["cameras"]["head"]
    applied = camera.pop("rectification")
    assert camera == {
        "stream": "head",
        "role": "ego",
        "source_size_wh": [640, 496],
        "divisor": 1,
        "published_size_wh": [480, 360],
    }
    plan = plan_rectification(
        load_intrinsics(calibration), (640, 496), OutputGeometry((480, 360), balance=0.2, allow_border=True)
    )
    digest = hashlib.sha256(calibration.read_bytes()).hexdigest()
    table = applied.pop("table")
    assert applied == plan.metadata(calibration_file=HEAD_INTRINSICS, calibration_sha256=digest)
    assert applied["rectified"] is True and applied["balance"] == 0.2 and applied["outside_share"] > 0
    assert sorted(table) == ["bytes", "file", "fnv1a64"]


def test_without_a_plan_the_stream_is_shrunk_by_the_bridge_and_the_state_says_it_is_published_as_received(
    recorded_main, station_calibration, capsys
):
    # A calibration alone corrects nothing: the plan is the operator's choice.
    _calibrate(station_calibration)
    assert ss.main([*ORIN_ARGV]) == 0
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--stream") + 1] == "head=sensing-head:2" and "--gpu-step" not in bridge
    assert _state(recorded_main)["cameras"] == {
        "head": {
            "stream": "head",
            "role": "ego",
            "source_size_wh": [2560, 1984],
            "divisor": 2,
            "published_size_wh": [1280, 992],
            "rectification": None,
        }
    }
    assert (
        "stream 'head': published as received; no rectification is switched on for it" in capsys.readouterr().out
    )


@pytest.mark.parametrize("entry", [None, _entry(enabled=False)])
def test_a_role_whose_plan_entry_is_null_or_switched_off_is_not_rectified(
    recorded_main, station_calibration, entry
):
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": entry})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    assert "--gpu-step" not in _child(recorded_main, "bridge").command
    assert _state(recorded_main)["cameras"]["head"]["rectification"] is None


def test_no_rectify_starts_without_reading_the_plan_and_the_state_says_it_was_switched_off(
    recorded_main, station_calibration, capsys
):
    # A plan that could not be built: its calibration is missing. With the switch it is not looked at.
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR, "--no-rectify"]) == 0
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--stream") + 1] == "head=sensing-head:2" and "--gpu-step" not in bridge
    state = _state(recorded_main)
    assert state["no_rectify"] is True
    assert state["cameras"]["head"]["rectification"] is None and state["cameras"]["head"]["divisor"] == 2
    declared = yaml.safe_load((recorded_main.workdir / "streams.yaml").read_text())["livekit"]["streams"][0]
    assert (declared["width"], declared["height"]) == (320, 248)
    assert "rectification is off (--no-rectify): the video is published as received" in capsys.readouterr().out


def test_the_mock_chain_is_rectified_by_the_same_rule(recorded_main, station_calibration, tmp_path: Path):
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*_mock_chain(tmp_path), *FISHEYE_SENSOR]) == 0
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--stream") + 1] == "head=sensing-head:1"
    assert bridge[bridge.index("--gpu-step") + 1] == f"head:rectify={recorded_main.workdir / TABLE}"


def test_without_the_camera_chain_nothing_is_bridged_and_the_backend_still_gets_a_state_with_no_cameras(
    recorded_main, station_calibration
):
    # Nothing is planned for a bridge that is not started, though the plan could not be built.
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main(MOCK_TRACKING) == 0
    assert [child.name for child in recorded_main.children] == ["capture-server", "backend"]
    assert _child(recorded_main, "backend").env[ss.STREAMS_STATE_ENV] == str(
        recorded_main.workdir / "streams_state.json"
    )
    state = _state(recorded_main)
    assert state["cameras"] == {} and state["version"] == 1 and state["no_rectify"] is False


def test_a_run_without_gloves_gives_neither_program_a_folder_of_glove_calibration_files(
    recorded_main, station_calibration, monkeypatch
):
    for plugins in (None, "", "other"):
        recorded_main.children.clear()
        if plugins is None:
            monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS", raising=False)
        else:
            monkeypatch.setenv("EGOCAP_CAPTURE_PLUGINS", plugins)
        # Only the headset is synthetic: nothing asks for the glove plugin.
        assert ss.main(["--mock", "pico"]) == 0
        assert "--manus-calibration-dir" not in _child(recorded_main, "capture-server").command
        assert ss.GLOVE_CALIBRATION_DIR_ENV not in _child(recorded_main, "backend").env


def test_the_capture_server_and_the_backend_are_given_one_folder_of_glove_calibration_files(
    recorded_main, station_calibration, tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("EGOCAP_CAPTURE_PLUGINS", " Manus ")
    assert ss.main(MOCK_TRACKING) == 0
    capture = _child(recorded_main, "capture-server").command
    default = str(station_calibration.resolve() / "gloves")
    assert capture[capture.index("--manus-calibration-dir") + 1] == default
    assert _child(recorded_main, "backend").env[ss.GLOVE_CALIBRATION_DIR_ENV] == default
    recorded_main.children.clear()
    # A folder named on the command line goes to both by its whole path: the two are started elsewhere. It is
    # given as named, with or without the plugin.
    monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS")
    named = tmp_path / "pairs"
    assert ss.main([*MOCK_TRACKING, "--glove-calibration-dir", str(named)]) == 0
    capture = _child(recorded_main, "capture-server").command
    assert capture[capture.index("--manus-calibration-dir") + 1] == str(named.resolve())
    assert _child(recorded_main, "backend").env[ss.GLOVE_CALIBRATION_DIR_ENV] == str(named.resolve())


def _refused(recorded, capsys, *argv) -> str:
    """Run a start that rectification must stop; returns what it said, having started nothing."""
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR, *argv]) == 1
    assert recorded.children == [] and recorded.deploys == []
    assert list(recorded.workdir.glob("*.icrmap")) == []
    return capsys.readouterr().err


WAY_OUT = (
    "; change the plan in the Rectification tool or calibrate the camera again, or pass --no-rectify to publish "
    "the video as received\n"
)


def test_a_plan_without_its_calibration_stops_the_start_before_anything_runs(
    recorded_main, station_calibration, capsys
):
    _save_plan(station_calibration, {"ego": _entry()})
    assert _refused(recorded_main, capsys) == (
        f"error: cannot rectify stream 'head' (role ego, calibration {HEAD_INTRINSICS}): {HEAD_INTRINSICS} could "
        f"not be read{WAY_OUT}"
    )


def test_a_view_the_planner_refuses_stops_the_start_with_the_planners_sentence(
    recorded_main, station_calibration, capsys
):
    _calibrate(station_calibration)
    # The whole field of view of a fisheye leaves corners no source pixel fills, and borders are not allowed.
    _save_plan(station_calibration, {"ego": _entry(balance=1.0)})
    err = _refused(recorded_main, capsys)
    assert err.startswith(f"error: cannot rectify stream 'head' (role ego, calibration {HEAD_INTRINSICS}): ")
    assert "of the corrected picture has no source pixel; lower the balance" in err and err.endswith(WAY_OUT)


def test_a_calibration_the_gates_do_not_trust_stops_the_start(recorded_main, station_calibration, capsys):
    _calibrate(station_calibration, rms_calibrate_camera=0.8)
    _save_plan(station_calibration, {"ego": _entry()})
    assert "the solve error is 0.80 px, and rectification needs one under 0.5 px" in _refused(
        recorded_main, capsys
    )


def test_a_calibration_for_another_picture_size_is_refused_and_its_scale_is_never_guessed(
    recorded_main, station_calibration, capsys
):
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, "--width", "1280", "--height", "992"]) == 1
    assert "the calibration was solved at 640x496, which is not the 1280x992 picture" in capsys.readouterr().err
    assert recorded_main.children == []


def _solved_on_the_halved_stream(**changes) -> dict:
    """The synthetic fisheye as a solve on the stream after the bridge's box downscale by two would state it."""
    K = rectify_helpers.FISHEYE_K.copy()
    K[:2, :] /= 2.0
    K[:2, 2] -= 0.25
    return {"K": K.tolist(), "image_size_wh": [320, 248], **changes}


def test_a_calibration_solved_on_the_shrunk_stream_is_scaled_by_the_divisor_its_stream_stamp_declares(
    recorded_main, station_calibration
):
    stamp = {"divisor": 2, "source_size_wh": [640, 496]}
    _calibrate(station_calibration, **_solved_on_the_halved_stream(stream=stamp))
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    applied = _state(recorded_main)["cameras"]["head"]["rectification"]
    assert applied["calibration_divisor"] == 2 and applied["source_image_size_wh"] == [640, 496]
    assert np.allclose(applied["source_K"], rectify_helpers.FISHEYE_K)


@pytest.mark.parametrize(
    ("stamp", "reason"),
    [
        (None, "the calibration was solved at 320x248, which is not the 640x496 picture"),
        (
            {"source_size_wh": [640, 496]},
            "the calibration was solved at 320x248, which is not the 640x496 picture",
        ),
        ({"divisor": 4}, "the calibration was solved at 320x248, which is not the 640x496 picture divided by 4"),
        ({"divisor": "2"}, "the calibration divisor must be a whole number of at least 1"),
        # A stamp that names a divisor and gives none is not read as no stamp: the table command refuses it too.
        ({"divisor": None}, "the calibration divisor must be a whole number of at least 1"),
    ],
)
def test_without_a_stamp_that_gives_the_exact_relation_a_calibration_of_another_size_is_refused(
    recorded_main, station_calibration, capsys, stamp, reason
):
    _calibrate(station_calibration, **_solved_on_the_halved_stream(stream=stamp))
    _save_plan(station_calibration, {"ego": _entry()})
    assert reason + WAY_OUT in _refused(recorded_main, capsys)


def test_a_large_reduction_is_planned_and_the_planners_warning_is_printed(
    recorded_main, station_calibration, capsys
):
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry(output_size_wh=[160, 120])})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    out = capsys.readouterr().out
    assert "stream 'head': rectified as ego, 640x496 to 160x120, field of view " in out
    assert f"degrees; table {recorded_main.workdir / TABLE}\n" in out
    plan = plan_rectification(
        load_intrinsics(station_calibration / HEAD_INTRINSICS), (640, 496), OutputGeometry((160, 120))
    )
    (aliasing,) = plan.warnings
    # The planner's own sentence, which names the oversample to save in the plan.
    assert (
        aliasing.endswith(f"an oversample of {plan.suggested_oversample} avoids it")
        and plan.suggested_oversample > 1
    )
    assert f"WARNING: stream 'head': {aliasing}\n" in out
    # Planned as saved all the same: one pass, published as the table makes it.
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--stream") + 1] == "head=sensing-head:1"
    assert recorded_main.tables[TABLE].output_size_wh == (160, 120)


def test_an_oversampled_plan_has_the_table_make_a_larger_picture_and_the_bridge_shrink_it_to_the_one_published(
    recorded_main, station_calibration, capsys
):
    calibration = _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry(output_size_wh=[160, 120], oversample=3)})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    workdir = recorded_main.workdir
    plan = plan_rectification(load_intrinsics(calibration), (640, 496), OutputGeometry((160, 120), oversample=3))

    # The stream's divisor runs after its steps: the table's 480x360 picture comes out 160x120.
    bridge = _child(recorded_main, "bridge").command
    at = bridge.index("--stream")
    assert bridge[at : at + 4] == [
        "--stream",
        "head=sensing-head:3",
        "--gpu-step",
        f"head:rectify={workdir / TABLE}",
    ]
    table = recorded_main.tables[TABLE]
    assert (table.source_size_wh, table.output_size_wh) == ((640, 496), (480, 360))
    assert np.array_equal(table.map_x, plan.map_x) and np.array_equal(table.map_y, plan.map_y)

    # What is declared, published and recorded is the size the operator chose.
    declared = yaml.safe_load((workdir / "streams.yaml").read_text())["livekit"]["streams"][0]
    received = yaml.safe_load((workdir / "receiver.yaml").read_text())["streams"][0]
    assert (declared["width"], declared["height"]) == (160, 120)
    assert (received["width"], received["height"]) == (640, 496)

    camera = _state(recorded_main)["cameras"]["head"]
    applied = camera.pop("rectification")
    assert camera == {
        "stream": "head",
        "role": "ego",
        "source_size_wh": [640, 496],
        "divisor": 3,
        "published_size_wh": [160, 120],
    }
    digest = hashlib.sha256(calibration.read_bytes()).hexdigest()
    assert applied.pop("table") == {"file": TABLE, "fnv1a64": table.fnv1a64, "bytes": 48 + 8 * 480 * 360}
    assert applied == plan.metadata(calibration_file=HEAD_INTRINSICS, calibration_sha256=digest)
    assert (applied["oversample"], applied["table_size_wh"], applied["image_size_wh"]) == (
        3,
        [480, 360],
        [160, 120],
    )
    assert applied["K"] == plan.K.tolist()

    out = capsys.readouterr().out
    assert (
        "stream 'head': rectified as ego, 640x496 to 160x120 (corrected at 480x360, then shrunk by 3), field of "
        in out
    )
    # The oversample is what the warning asked for, so nothing is left to warn of.
    assert plan.warnings == () and "covers up to" not in out

    # The library reads the same facts back for the backend.
    state = read_streams_state(workdir / ss.STREAMS_STATE_FILE)
    head = state.camera("head")
    assert (head.divisor, head.source_size_wh, head.published_size_wh) == (3, (640, 496), (160, 120))
    corrected = state.corrected_camera("head")
    assert corrected.image_size_wh == (160, 120) and corrected.K.tolist() == plan.K.tolist()
    # A lens solved from this picture is not a solve of the received picture divided by 3.
    assert state.stamp("head") is None


def test_a_plan_without_an_oversample_is_one_pass_and_says_nothing_of_a_larger_picture(
    recorded_main, station_calibration, capsys
):
    _calibrate(station_calibration)
    # As a plan saved before the key existed.
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    applied = _state(recorded_main)["cameras"]["head"]["rectification"]
    assert (applied["oversample"], applied["table_size_wh"]) == (1, [480, 360])
    assert _state(recorded_main)["cameras"]["head"]["divisor"] == 1
    out = capsys.readouterr().out
    assert "stream 'head': rectified as ego, 640x496 to 480x360, field of view " in out and "shrunk by" not in out


def test_the_smallest_oversample_is_already_said_with_the_size_the_table_makes(
    recorded_main, station_calibration, capsys
):
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry(oversample=2)})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    assert "640x496 to 480x360 (corrected at 960x720, then shrunk by 2), field of view " in capsys.readouterr().out
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--stream") + 1] == "head=sensing-head:2" and "--gpu-step" in bridge
    assert recorded_main.tables[TABLE].output_size_wh == (960, 720)


@pytest.mark.parametrize(
    "entry, reason",
    [
        (_entry(oversample=9), "the oversample must be a whole number from 1 to 8"),
        (_entry(oversample="2"), "the oversample must be a whole number from 1 to 8"),
        (_entry(oversample=None), "the oversample must be a whole number from 1 to 8"),
        (
            _entry(output_size_wh=[1024, 768], oversample=5),
            "the output size times the oversample may be at most 4096 pixels a side, and 1024x768 times 5 is more",
        ),
    ],
)
def test_an_oversample_the_planner_refuses_stops_the_start_with_the_planners_sentence(
    recorded_main, station_calibration, capsys, entry, reason
):
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": entry})
    assert _refused(recorded_main, capsys) == (
        f"error: cannot rectify stream 'head' (role ego, calibration {HEAD_INTRINSICS}): {reason}{WAY_OUT}"
    )


def test_an_oversampled_table_that_reads_back_at_the_published_size_is_not_the_one_planned(
    recorded_main, station_calibration, capsys, monkeypatch
):
    def published_size(path):
        table = read_remap_table(path)
        return SimpleNamespace(
            source_size_wh=table.source_size_wh, output_size_wh=(160, 120), fnv1a64=table.fnv1a64
        )

    monkeypatch.setattr(ss, "read_remap_table", published_size)
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry(output_size_wh=[160, 120], oversample=3)})
    # The bridge would shrink a 160x120 table to a third of the declared size.
    assert "does not read back as planned for stream 'head'" in _refused(recorded_main, capsys)


def test_the_bridge_divides_a_stream_by_its_plans_oversample_and_an_unrectified_one_by_the_fixed_factor(tmp_path):
    stream = ss.BridgedStream("head", "sensing-head", (640, 496), "ego")
    table = tmp_path / "t.icrmap"
    for oversample in (1, 2, 8):
        planned = ss.StreamRectification(table, (160, 120), oversample, {}, ())
        assert ss.bridge_divisor(planned) == oversample
        assert ss.published_size(stream, planned) == (160, 120)
        assert ss.bridge_stream_arguments(stream, planned) == [
            "--stream",
            f"head=sensing-head:{oversample}",
            "--gpu-step",
            f"head:rectify={table}",
        ]
        (camera,) = ss.published_cameras([stream], {"head": planned})
        assert (camera.divisor, camera.published_size_wh, camera.source_size_wh) == (
            oversample,
            (160, 120),
            (640, 496),
        )
    assert ss.bridge_divisor(None) == ss.BRIDGE_DOWNSCALE == 2
    assert ss.published_size(stream, None) == (320, 248)
    assert ss.bridge_stream_arguments(stream, None) == ["--stream", "head=sensing-head:2"]


def test_a_view_past_where_the_calibration_saw_the_board_is_a_warning_and_the_stream_is_still_rectified(
    recorded_main, station_calibration, capsys
):
    _calibrate(station_calibration, max_field_angle_deg=20.0)
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    out = capsys.readouterr().out
    assert "WARNING: stream 'head': the corrected picture looks up to " in out
    assert "the calibration saw the board only out to 20 degrees" in out
    # Said and not refused: the bridge still gets the table.
    assert "--gpu-step" in _child(recorded_main, "bridge").command
    assert _state(recorded_main)["cameras"]["head"]["rectification"]["field_angle_deg"]["calibrated"] == 20.0


def test_a_stream_given_a_wrist_role_is_rectified_with_that_roles_calibration_and_plan_entry(
    recorded_main, station_calibration, capsys
):
    # The head camera's own calibration and entry are there too, and are not the ones this stream is given.
    _calibrate(station_calibration, rms_calibrate_camera=0.9)
    _calibrate(station_calibration, LEFT_WRIST_INTRINSICS)
    _save_plan(station_calibration, {"ego": _entry(), "wrist_left": _entry(output_size_wh=[320, 240])})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR, "--stream-role", "head=wrist_left"]) == 0
    table = recorded_main.workdir / f"rectify_wrist_left{ss.REMAP_TABLE_SUFFIX}"
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--gpu-step") + 1] == f"head:rectify={table}"
    camera = _state(recorded_main)["cameras"]["head"]
    assert camera["role"] == "wrist_left" and camera["published_size_wh"] == [320, 240]
    assert camera["rectification"]["calibration"]["file"] == LEFT_WRIST_INTRINSICS
    # The head camera's entry has no bridged stream to apply to, which is said and does not stop the start.
    assert (
        "WARNING: the rectification plan switches on ego, which no bridged stream fills; that camera is not "
        "rectified"
    ) in capsys.readouterr().out


def test_stream_roles_default_to_the_head_camera_for_a_single_stream_and_follow_what_is_given():
    assert ss.stream_roles([], ["head"]) == {"head": "ego"}
    # With more than one stream nothing says which is which, so none has a role until it is given one.
    assert ss.stream_roles([], ["head", "wrist1"]) == {}
    assert ss.stream_roles(["wrist1=wrist_left", "head=ego"], ["head", "wrist1", "wrist2"]) == {
        "wrist1": "wrist_left",
        "head": "ego",
    }


@pytest.mark.parametrize(
    ("pairs", "said"),
    [
        (["head"], "needs STREAM=ROLE"),
        (["=ego"], "needs STREAM=ROLE"),
        (["head=nose"], "ROLE one of ego, wrist_left, wrist_right"),
        (["haed=ego"], "names a stream that is not bridged (head, wrist1)"),
        (["head=ego", "head=wrist_left"], "each stream and each role may be given once"),
        (["head=ego", "wrist1=ego"], "each stream and each role may be given once"),
        # The first "=" ends the stream's name, which holds none, so what follows it is no role.
        (["head==ego"], "needs STREAM=ROLE"),
        (["head=ego=ego"], "needs STREAM=ROLE"),
    ],
)
def test_a_stream_role_that_is_malformed_unknown_or_given_twice_is_a_startup_error(pairs, said):
    with pytest.raises(ss.StartupError, match=re.escape(said)):
        ss.stream_roles(pairs, ["head", "wrist1"])


def test_main_refuses_a_stream_role_for_a_stream_the_profile_does_not_have(recorded_main, capsys):
    assert ss.main([*ORIN_ARGV, "--stream-role", "wrist1=wrist_left"]) == 1
    assert "--stream-role 'wrist1=wrist_left' names a stream that is not bridged (head)" in capsys.readouterr().err
    assert recorded_main.children == []


def test_a_station_without_a_plan_file_or_without_a_calibration_directory_rectifies_nothing(tmp_path: Path):
    assert ss.enabled_rectifications(tmp_path / "absent") == {}
    (tmp_path / "file").write_text("")
    # A calibration directory that is a file holds no plan either.
    assert ss.enabled_rectifications(tmp_path / "file") == {}


def test_the_enabled_entries_of_a_plan_are_returned_by_role_as_they_are_saved(tmp_path: Path):
    on, off = _entry(), _entry(enabled=False)
    _save_plan(tmp_path, {"ego": on, "wrist_left": off, "wrist_right": None})
    assert ss.enabled_rectifications(tmp_path) == {"ego": on}


@pytest.mark.parametrize(
    ("content", "said"),
    [
        ("{", "plan.json is not valid JSON"),
        ("[]", "plan.json does not hold a JSON object"),
        (json.dumps({"version": 2, "cameras": {}}), "plan.json is not a version 1 plan with a cameras object"),
        # True and 1.0 only equal 1: a plan that states either is not one this launcher knows how to read.
        (
            json.dumps({"version": True, "cameras": {"ego": _entry()}}),
            "plan.json is not a version 1 plan with a cameras object",
        ),
        (
            json.dumps({"version": 1.0, "cameras": {"ego": _entry()}}),
            "plan.json is not a version 1 plan with a cameras object",
        ),
        (json.dumps({"cameras": {}}), "plan.json is not a version 1 plan with a cameras object"),
        (json.dumps({"version": 1, "cameras": []}), "plan.json is not a version 1 plan with a cameras object"),
        (
            json.dumps({"version": 1, "cameras": {"ego": True}}),
            "plan.json does not say whether its entry for ego is enabled",
        ),
        (
            json.dumps({"version": 1, "cameras": {"ego": {"output_size_wh": [480, 360]}}}),
            "plan.json does not say whether its entry for ego is enabled",
        ),
        (
            json.dumps({"version": 1, "cameras": {"ego": _entry(enabled="false")}}),
            "plan.json does not say whether its entry for ego is enabled",
        ),
        # A role no stream fills is read by the same rule: the file is one the page cannot show either.
        (
            json.dumps({"version": 1, "cameras": {"ego": _entry(), "wrist_right": "on"}}),
            "plan.json does not say whether its entry for wrist_right is enabled",
        ),
    ],
)
def test_a_plan_file_that_cannot_be_understood_stops_the_start_and_never_passes_for_no_plan(
    recorded_main, station_calibration, capsys, content, said
):
    _calibrate(station_calibration)
    path = _save_plan(station_calibration, {})
    path.write_text(content)
    # The library's sentence, with the file's whole path before it and the ways out after it.
    assert _refused(recorded_main, capsys) == (
        f"error: the rectification plan {path} cannot be used: {said}; save it again from the Rectification "
        "tool, or pass --no-rectify to publish the video as received\n"
    )


def test_a_plan_file_that_is_a_directory_is_not_taken_for_no_plan(tmp_path: Path):
    plan_path(tmp_path).mkdir(parents=True)
    with pytest.raises(ss.StartupError, match="plan.json could not be read"):
        ss.enabled_rectifications(tmp_path)


@pytest.mark.skipif(
    os.geteuid() == 0, reason="the superuser reaches a file whatever its directory's permissions say"
)
def test_a_plan_file_that_is_out_of_reach_is_not_taken_for_no_plan(tmp_path: Path):
    path = _save_plan(tmp_path, {"ego": _entry()})
    path.parent.chmod(0)
    try:
        with pytest.raises(ss.StartupError, match="plan.json could not be read"):
            ss.enabled_rectifications(tmp_path)
    finally:
        path.parent.chmod(0o700)


def test_a_table_that_is_damaged_on_its_way_to_the_disk_stops_the_start(
    recorded_main, station_calibration, capsys, monkeypatch
):
    def write_then_damage(path, plan):
        facts = ss_write_remap_table(path, plan)
        with open(path, "r+b") as file:
            file.seek(-1, os.SEEK_END)
            last = file.read(1)
            file.seek(-1, os.SEEK_END)
            file.write(bytes([last[0] ^ 0xFF]))
        return facts

    ss_write_remap_table = ss.write_remap_table
    monkeypatch.setattr(ss, "write_remap_table", write_then_damage)
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    # Neither the plan nor the calibration is at fault, so neither is named as the way out.
    assert _refused(recorded_main, capsys) == (
        f"error: cannot rectify stream 'head' (role ego): {TABLE} is damaged: its payload does not match its "
        f"hash{_table_way_out(recorded_main)}"
    )


def _table_way_out(recorded) -> str:
    """How the refusal of a table that could not be put down or picked up again ends."""
    return (
        f"; make sure {recorded.workdir} can be written and has room for the table, or pass --no-rectify to "
        "publish the video as received\n"
    )


def test_a_table_that_cannot_be_written_stops_the_start_and_points_at_the_run_directory(
    recorded_main, station_calibration, capsys, monkeypatch
):
    def disk_full(path, plan):
        raise RemapTableError(f"{Path(path).name} could not be written")

    monkeypatch.setattr(ss, "write_remap_table", disk_full)
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    assert _refused(recorded_main, capsys) == (
        f"error: cannot rectify stream 'head' (role ego): {TABLE} could not be written"
        f"{_table_way_out(recorded_main)}"
    )


def test_a_table_that_reads_back_as_another_than_the_one_planned_stops_the_start(
    recorded_main, station_calibration, capsys, monkeypatch
):
    def another_size(path):
        table = read_remap_table(path)
        return SimpleNamespace(
            source_size_wh=(1280, 992), output_size_wh=table.output_size_wh, fnv1a64=table.fnv1a64
        )

    monkeypatch.setattr(ss, "read_remap_table", another_size)
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    assert _refused(recorded_main, capsys) == (
        f"error: the remap table {recorded_main.workdir / TABLE} does not read back as planned for stream "
        "'head': it changed on its way to the disk; start again, or pass --no-rectify to publish the video as "
        "received\n"
    )


def test_a_calibration_solved_for_another_camera_is_not_applied_to_the_stream_that_fills_the_role_now(
    recorded_main, station_calibration, capsys
):
    # The same picture size, so nothing else would stop another camera's lens model being applied.
    _calibrate(station_calibration, camera="wrist1")
    _save_plan(station_calibration, {"ego": _entry()})
    assert _refused(recorded_main, capsys) == (
        f"error: cannot rectify stream 'head' (role ego, calibration {HEAD_INTRINSICS}): {HEAD_INTRINSICS} was "
        "solved for camera 'wrist1', and 'head' fills the role now; calibrate this camera to replace it, or pass "
        "--no-rectify to publish the video as received\n"
    )


def test_the_other_camera_is_said_before_a_size_that_does_not_fit_either(
    recorded_main, station_calibration, capsys
):
    _calibrate(station_calibration, camera="wrist1", **_solved_on_the_halved_stream())
    _save_plan(station_calibration, {"ego": _entry()})
    err = _refused(recorded_main, capsys)
    assert "was solved for camera 'wrist1'" in err and "which is not the" not in err


def unstamped_lens(stream: str, file: str) -> str:
    return (
        f"WARNING: stream {stream!r}: {file} is not stamped for a camera, so it cannot be checked against the "
        "camera in this role, and is applied as it is; if it was made with this camera, confirm that on the "
        "page's Settings, Station tab (the tab asks where the camera's role is saved); if the cameras' roles are "
        "the wrong way round, change them there, which leaves the file under its role unless you answer that it "
        "follows its camera; or calibrate this camera's lens from the page\n"
    )


UNSTAMPED_LENS = unstamped_lens("head", HEAD_INTRINSICS)
#: The same of a file whose "camera" entry is no camera's name, which the page neither confirms nor records in.
ODD_STAMP_LENS = (
    f"WARNING: stream 'head': {HEAD_INTRINSICS} is not stamped for a camera, so it cannot be checked against the "
    'camera in this role, and is applied as it is; its "camera" entry is not a camera\'s name, which the page '
    "does not confirm or change: calibrate this camera's lens from the page to replace the file\n"
)


@pytest.mark.parametrize(
    ("stamp", "said"), [("head", []), (None, [UNSTAMPED_LENS]), (7, [ODD_STAMP_LENS]), ([], [ODD_STAMP_LENS])]
)
def test_a_calibration_stamped_for_the_streams_own_camera_or_for_none_is_applied(
    recorded_main, station_calibration, stamp, said, capsys
):
    # The stream is reported to the backend under its name, which is the name a solve stamps.
    _calibrate(station_calibration, camera=stamp)
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    assert _state(recorded_main)["cameras"]["head"]["rectification"] is not None
    assert _state(recorded_main)["cameras"]["head"]["role"] == "ego"
    # A file that names no camera, as another tool's does, is applied and said to be unchecked, with what the
    # page offers for it: a confirmation, or for an entry that is no name only a new calibration. One that names
    # this stream's camera is applied without a word.
    warned = [line + "\n" for line in capsys.readouterr().out.splitlines() if line.startswith("WARNING: ")]
    assert warned == said


def test_a_lens_file_that_names_no_camera_is_said_after_the_planners_own_warnings(
    recorded_main, station_calibration, capsys
):
    _calibrate(station_calibration, max_field_angle_deg=20.0)
    _save_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    warnings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("WARNING: stream 'head'")]
    assert len(warnings) == 2 and "the calibration saw the board only out to 20 degrees" in warnings[0]
    assert warnings[1] + "\n" == UNSTAMPED_LENS
    # Not part of what the run records of the correction: the record is the plan's.
    assert "warnings" not in _state(recorded_main)["cameras"]["head"]["rectification"]


def test_a_stream_that_is_not_rectified_has_no_lens_file_to_speak_of(recorded_main, station_calibration, capsys):
    _calibrate(station_calibration)
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    assert "is not stamped for a camera" not in capsys.readouterr().out


# --- files made with another tracking source ------------------------------------------------------------------


def _pose_warnings(capsys) -> list[str]:
    """The lines the launcher said about the position file: its warnings and its notes."""
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith(("WARNING: ", "note: "))]


@pytest.mark.parametrize("name", [HEAD_EXTRINSICS, WRIST_OFFSETS])
def test_a_position_or_offsets_file_stamped_for_another_pose_source_is_warned_of_and_the_stack_still_starts(
    recorded_main, station_calibration, capsys, name
):
    station_calibration.mkdir(parents=True)
    (station_calibration / name).write_text(
        json.dumps({"T_headset_camera": np.eye(4).tolist(), "pose_source": "another tracker"})
    )
    assert ss.main([*ORIN_ARGV]) == 0
    assert _pose_warnings(capsys) == [
        f"WARNING: {name} was made with another tracking source or another tool: calibrate again"
    ]
    assert [child.name for child in recorded_main.children][:3] == ["sender", "livekit", "capture-server"]


@pytest.mark.parametrize("name", [HEAD_EXTRINSICS, WRIST_OFFSETS])
@pytest.mark.parametrize("stamp", [pytest.param({}, id="absent"), pytest.param({"pose_source": None}, id="null")])
def test_a_position_or_offsets_file_that_states_no_pose_source_is_a_note_and_not_a_warning(
    recorded_main, station_calibration, capsys, name, stamp
):
    """A station calibrated before the stamp existed has such a file: it is told, without a WARNING on
    every start."""
    station_calibration.mkdir(parents=True)
    (station_calibration / name).write_text(json.dumps({"T_headset_camera": np.eye(4).tolist(), **stamp}))
    assert ss.main([*ORIN_ARGV]) == 0
    assert _pose_warnings(capsys) == [f"note: {name} does not state its pose source: calibrate again to stamp it"]
    assert [child.name for child in recorded_main.children][:3] == ["sender", "livekit", "capture-server"]


def test_files_that_say_their_poses_are_the_openxr_ones_and_a_station_without_them_are_not_warned_of(
    recorded_main, station_calibration, capsys
):
    assert ss.main([*ORIN_ARGV]) == 0
    assert _pose_warnings(capsys) == []
    station_calibration.mkdir(parents=True)
    for name in (HEAD_EXTRINSICS, WRIST_OFFSETS):
        (station_calibration / name).write_text(json.dumps({"pose_source": "openxr"}))
    assert ss.main([*ORIN_ARGV]) == 0
    assert _pose_warnings(capsys) == []


def test_both_files_are_each_warned_of_and_one_that_cannot_be_read_is_said_as_that(
    recorded_main, station_calibration, capsys
):
    station_calibration.mkdir(parents=True)
    (station_calibration / HEAD_EXTRINSICS).write_text("{}")
    (station_calibration / WRIST_OFFSETS).write_text("{not json")
    # A lens file is not asked which tracking it was made with: a lens is a lens.
    (station_calibration / HEAD_INTRINSICS).write_text(json.dumps(rectify_helpers.fisheye_record()))
    assert ss.main(MOCK_TRACKING) == 0
    assert _pose_warnings(capsys) == [
        f"note: {HEAD_EXTRINSICS} does not state its pose source: calibrate again to stamp it",
        f"WARNING: {WRIST_OFFSETS} is not valid JSON",
    ]


def test_a_position_file_out_of_reach_is_said_to_be_unreadable_and_is_not_taken_for_none(
    recorded_main, station_calibration, capsys
):
    station_calibration.mkdir(parents=True)
    # A link that leads back to itself stands there and cannot be read.
    (station_calibration / HEAD_EXTRINSICS).symlink_to(station_calibration / HEAD_EXTRINSICS)
    assert ss.main(MOCK_TRACKING) == 0
    assert _pose_warnings(capsys) == [f"WARNING: {HEAD_EXTRINSICS} could not be read"]


def _profile_with_stream_id(tmp_path: Path, stream_id: str) -> Path:
    return _profile_with(tmp_path, lambda config: config["streams"][0].update(id=stream_id))


@pytest.mark.parametrize("stream_id", ["cam=a", "a:b=c", "="])
def test_a_stream_name_the_bridge_cannot_parse_is_refused_before_anything_is_started(
    recorded_main, station_calibration, capsys, tmp_path: Path, stream_id
):
    _calibrate(station_calibration)
    _save_plan(station_calibration, {"ego": _entry()})
    profile = _profile_with_stream_id(tmp_path, stream_id)
    # Also with a role given for it, which could only be told from the name by where the "=" is cut.
    for extra in ([], ["--stream-role", f"{stream_id}=ego"]):
        assert _refused(recorded_main, capsys, "--sender-config", str(profile), *extra) == (
            f'error: the sender config\'s stream id {stream_id!r} holds "=", which the camera bridge cannot take '
            "in a stream's name; rename the stream in the sender config\n"
        )


@pytest.mark.parametrize("stream_id", ["cam 0", "left/wrist", "a:b", "-x"])
def test_stream_names_the_bridge_parses_as_meant_are_passed_to_it_as_they_are(
    recorded_main, station_calibration, tmp_path: Path, stream_id
):
    _calibrate(station_calibration, camera=stream_id)
    _save_plan(station_calibration, {"ego": _entry()})
    profile = _profile_with_stream_id(tmp_path, stream_id)
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR, "--sender-config", str(profile)]) == 0
    bridge = _child(recorded_main, "bridge").command
    assert bridge[bridge.index("--stream") + 1] == f"{stream_id}=sensing-{stream_id}:1"
    assert bridge[bridge.index("--gpu-step") + 1] == f"{stream_id}:rectify={recorded_main.workdir / TABLE}"


def test_a_stream_name_is_only_held_to_what_the_bridge_takes_when_the_bridge_is_started(recorded_main, tmp_path):
    profile = _profile_with_stream_id(tmp_path, "cam=a")
    assert ss.main([*MOCK_TRACKING, "--sender-config", str(profile)]) == 0
    assert [child.name for child in recorded_main.children] == ["capture-server", "backend"]


def test_a_calibration_directory_named_by_a_relative_path_is_one_directory_for_the_launcher_and_the_backend(
    recorded_main, monkeypatch, tmp_path: Path
):
    started_in = tmp_path / "started here"
    _calibrate(started_in / "calib")
    _save_plan(started_in / "calib", {"ego": _entry()})
    monkeypatch.chdir(started_in)
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", "calib")
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    # The launcher planned from the directory under its own working directory.
    assert _state(recorded_main)["cameras"]["head"]["rectification"] is not None
    # The backend is started elsewhere, so it is told the same directory by its whole path.
    backend = _child(recorded_main, "backend")
    assert backend.env["EGOCAP_CALIBRATION_DIR"] == str((started_in / "calib").resolve())
    assert Path(backend.env["EGOCAP_CALIBRATION_DIR"]).is_absolute()


def test_the_backend_is_told_the_calibration_directory_also_when_nothing_is_bridged_or_rectified(
    recorded_main, station_calibration
):
    for argv in (MOCK_TRACKING, [*ORIN_ARGV, "--no-rectify"]):
        recorded_main.children.clear()
        assert ss.main(argv) == 0
        assert _child(recorded_main, "backend").env["EGOCAP_CALIBRATION_DIR"] == str(station_calibration.resolve())


def test_the_streams_state_has_the_permissions_of_any_new_file_so_a_backend_under_another_account_reads_it(
    recorded_main, station_calibration
):
    previous = os.umask(0o022)
    try:
        assert ss.main([*ORIN_ARGV]) == 0
    finally:
        os.umask(previous)
    state = recorded_main.workdir / ss.STREAMS_STATE_FILE
    assert stat.S_IMODE(state.stat().st_mode) == 0o644


def test_the_launcher_gives_the_backend_no_word_on_whether_recordings_may_be_browsed(recorded_main):
    # CALIBRATION_TOOLS.md says so where it describes the Recorded takes card, whose list waits on that switch.
    assert ss.main([*ORIN_ARGV]) == 0
    assert "EGOCAP_RECORDINGS_ENABLED" not in _child(recorded_main, "backend").env


@pytest.mark.parametrize("launchers_own", [None, "1"])
def test_a_child_has_the_recordings_switch_only_when_the_launchers_own_environment_does(
    tmp_path: Path, monkeypatch, launchers_own
):
    if launchers_own is None:
        monkeypatch.delenv("EGOCAP_RECORDINGS_ENABLED", raising=False)
    else:
        monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", launchers_own)
    stack = ss.Stack(tmp_path)
    says = "import os; print(os.environ.get('EGOCAP_RECORDINGS_ENABLED'), os.environ['ADDED'])"
    # What a child is started with is the environment the launcher was started in and what the launcher adds.
    child = stack.start("child", [sys.executable, "-c", says], env={"ADDED": "by the launcher"})
    try:
        assert child.process.wait(timeout=60) == 0
    finally:
        stack.stop_all()
    assert (tmp_path / "child.log").read_text().split(maxsplit=1) == [str(launchers_own), "by the launcher\n"]


def test_the_launcher_reads_the_plan_the_page_saves_and_names_the_state_it_writes_to_the_backend(
    recorded_main, station_calibration
):
    # Both ends of a start are the library's: the page saves with its writer, and the backend is handed the
    # launcher's file under the library's name for the environment, to read with the library's reader.
    assert ss.STREAMS_STATE_ENV is STREAMS_STATE_ENV
    _calibrate(station_calibration)
    write_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR]) == 0
    environment = _child(recorded_main, "backend").env
    assert environment[STREAMS_STATE_ENV] == str(recorded_main.workdir / ss.STREAMS_STATE_FILE)
    state = read_streams_state(Path(environment[STREAMS_STATE_ENV]))
    assert state.no_rectify is False
    head = state.camera("head")
    assert (head.stream, head.role, head.divisor) == ("head", "ego", 1)
    assert (head.source_size_wh, head.published_size_wh) == ((640, 496), (480, 360))
    assert state.rectified("head") and state.corrected_camera("head").image_size_wh == (480, 360)


def test_a_run_started_without_rectification_says_so_to_the_reader_of_its_streams_state(
    recorded_main, station_calibration
):
    _calibrate(station_calibration)
    write_plan(station_calibration, {"ego": _entry()})
    assert ss.main([*ORIN_ARGV, *FISHEYE_SENSOR, "--no-rectify"]) == 0
    state = read_streams_state(recorded_main.workdir / ss.STREAMS_STATE_FILE)
    # Told apart from a plan that asked for nothing: started the same way again, the saved choice stays unused.
    assert state.no_rectify is True and not state.rectified("head") and state.camera("head").divisor == 2


# --- the stop completes whatever happens to the terminal, and the start refuses a port that is taken -----------

# A launcher of its own in a child process: three children, then the launcher's own way down on Ctrl-C. It writes
# its children's pids for the test, and says so on its output like any launcher line.
STOP_DRIVER = """
import signal, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import start_system as ss
# Ctrl-C as a terminal gives it, also where the tests themselves were started with it ignored (in the background
# of a script), which a child would inherit.
signal.signal(signal.SIGINT, signal.default_int_handler)
work, pids, stubborn, grace = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], float(sys.argv[5])
stack = ss.Stack(work)
log = ss.RunLog(work / ss.LAUNCHER_LOG)
log.open()
for name in "abc":
    stack.start(name, [sys.executable, "-c", stubborn, str(work / f"{name}.ready")], grace_s=grace)
while not all((work / f"{name}.ready").exists() for name in "abc"):
    time.sleep(0.02)
pids.write_text(" ".join(str(child.process.pid) for child in stack.children))
try:
    time.sleep(60)
except KeyboardInterrupt:
    pass
# The launcher's own way down. A Ctrl-C between its return and the next line here is this script's to survive,
# not the launcher's: the stop is asked again, and finds everything gone.
left = []
while not left:
    try:
        left.append(ss.shut_down(stack, None))
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except KeyboardInterrupt:
        left.clear()
log.close()
(work / "left").write_text(repr(left[0]))
ss.leave(1 if left[0] else 0)
"""


def _stop_driver(tmp_path: Path, grace: float, **popen):
    """A launcher in a child process with three children that ignore the polite signal; (process, their pids)."""
    pids = tmp_path / "pids"
    driver = subprocess.Popen(
        [sys.executable, "-c", STOP_DRIVER, str(EGOCAP / "tools"), str(tmp_path), str(pids), STUBBORN_CHILD]
        + [str(grace)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        **popen,
    )
    _await_files([pids])
    return driver, [int(pid) for pid in pids.read_text().split()]


def _kill_leftovers(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_a_stop_whose_terminal_went_away_mid_stop_leaves_no_child_alive(tmp_path: Path):
    # Output and errors into one pipe, as under `2>&1 | tee`; the reader goes away as Ctrl-C arrives.
    driver, pids = _stop_driver(tmp_path, 0.3, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        driver.stdout.close()
        driver.send_signal(signal.SIGINT)
        assert driver.wait(timeout=30) == 0
        for pid in pids:
            _assert_pid_gone(pid)
        assert (tmp_path / "left").read_text() == "[]"
        # What the terminal no longer took is in the launcher's own log, the stop's lines included.
        said = (tmp_path / ss.LAUNCHER_LOG).read_text()
        assert "c did not exit within 0 s; killing it" in said
        assert "every program this run started has stopped" in said
    finally:
        _kill_leftovers(pids)
        driver.kill()
        driver.wait()


def test_ctrl_c_pressed_again_and_again_during_the_stop_only_hurries_it(tmp_path: Path):
    driver, pids = _stop_driver(tmp_path, 30.0, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        started = time.monotonic()
        # The first asks for the stop; the rest land wherever the stop happens to be.
        for _ in range(40):
            if driver.poll() is not None:
                break
            driver.send_signal(signal.SIGINT)
            time.sleep(0.02)
        assert driver.wait(timeout=30) == 0
        # Hurried: nobody was given the thirty seconds a child may take to leave by itself.
        assert time.monotonic() - started < 15
        for pid in pids:
            _assert_pid_gone(pid)
        assert (tmp_path / "left").read_text() == "[]"
    finally:
        _kill_leftovers(pids)
        driver.kill()
        driver.wait()


def test_a_ctrl_c_that_lands_while_a_child_is_being_killed_does_not_end_the_stop(
    stack, tmp_path: Path, monkeypatch
):
    ready = [_stubborn(stack, tmp_path, name, grace_s=30) for name in "abc"]
    _await_files(ready)
    last = stack.children[2].process
    real_wait = last.wait
    calls = []

    def interrupted_wait(*args, **kwargs):
        calls.append(1)
        # Once while its grace is waited out, and once more inside the kill that follows.
        if len(calls) <= 2:
            raise KeyboardInterrupt
        return real_wait(*args, **kwargs)

    monkeypatch.setattr(last, "wait", interrupted_wait)
    assert stack.stop_all() == []
    assert [c.process.returncode for c in stack.children] == [-signal.SIGKILL] * 3


def test_a_child_that_outlives_the_stop_is_reported_with_how_to_end_it(stack, tmp_path: Path, monkeypatch, capsys):
    ready = [_stubborn(stack, tmp_path, "survivor", grace_s=0.2), _polite(stack, tmp_path, "polite")]
    _await_files(ready)
    survivor = stack.children[0]
    group = survivor.process.pid
    real_killpg = os.killpg
    # Undone before the test ends, so that what it leaves running can be ended after it.
    with monkeypatch.context() as held:
        # Nothing this launcher sends ends it: a process it may not signal, or one stuck in the kernel.
        held.setattr(ss.os, "killpg", lambda pgid, sig: None if pgid == group and sig else real_killpg(pgid, sig))
        held.setattr(ss, "KILL_WAIT_S", 0.3)
        left = stack.stop_all()
        assert [child.name for child in left] == ["survivor"]
        assert ss.shut_down(stack, None) == [f"survivor (process group {group})"]
    said = capsys.readouterr()
    assert f"still running after the stop: survivor (process group {group})" in said.err
    assert f"kill -KILL -- -{group}" in said.err
    # Not said of a stop that left something behind.
    assert "every program this run started has stopped" not in said.out


def test_the_first_signal_that_means_stop_takes_the_ctrl_c_path_and_one_that_follows_at_once_raises_nothing():
    request = ss.StopRequest()
    with pytest.raises(KeyboardInterrupt):
        request(signal.SIGINT, None)
    # The same Ctrl-C passed on by a wrapper, or a second key press before the stop has set its own handlers.
    request(signal.SIGINT, None)
    request(signal.SIGTERM, None)
    assert request.asked


def test_the_launcher_says_first_where_its_log_is_and_the_log_holds_what_it_and_its_helpers_print(
    recorded_main, capsys
):
    assert ss.main([*ORIN_ARGV]) == 0
    log = recorded_main.workdir / ss.LAUNCHER_LOG
    printed = capsys.readouterr()
    assert printed.out.splitlines()[0] == f"launcher log: {log} (everything printed here is written there too)"
    written = log.read_text()
    # Every line of its own, on either stream.
    for line in (printed.out + printed.err).splitlines():
        assert line in written
    assert "Ctrl-C stops everything." in written


def test_a_helpers_output_reaches_the_log_and_the_terminal_through_the_launcher(tmp_path: Path, capsys):
    log = ss.RunLog(tmp_path / ss.LAUNCHER_LOG)
    with log:
        print("the launcher's own line")
        subprocess.run(
            [sys.executable, "-c", "import sys; print('said by a helper'); print('its error', file=sys.stderr)"],
            check=True,
            **log.for_helper(),
        )
    written = (tmp_path / ss.LAUNCHER_LOG).read_text()
    assert written.index("the launcher's own line") < written.index("said by a helper")
    assert "its error" in written
    printed = capsys.readouterr().out
    assert "said by a helper" in printed and "its error" in printed
    # Put back as it was found.
    assert not isinstance(sys.stdout, ss._Passed)


def test_the_orin_senders_stop_is_confirmed_and_said_and_a_stop_that_is_not_confirmed_fails_the_run(
    recorded_main, monkeypatch, capsys
):
    assert ss.main([*ORIN_ARGV]) == 0
    assert "the Orin sender is stopped" in capsys.readouterr().out
    stops: list[int] = []

    def run(command, **kwargs):
        recorded_main.deploys.append(list(command))
        if command[-1] == "stop":
            stops.append(1)
        # The deploy tool's stop on exit says the sender was still running when it gave up.
        return SimpleNamespace(returncode=1 if command[-1] == "stop" and len(stops) == 2 else 0)

    monkeypatch.setattr(ss.subprocess, "run", run)
    assert ss.main([*ORIN_ARGV]) == 1
    said = capsys.readouterr()
    assert "the Orin sender is stopped" not in said.out
    assert "could not confirm that the Orin sender stopped" in said.err
    assert (
        f"{ss.DEPLOY_SCRIPT} user@192.0.2.10 check" in said.err
        and f"{ss.DEPLOY_SCRIPT} user@192.0.2.10 stop" in said.err
    )


# The launcher's own look at a port, kept from before any fixture stands in for it.
REAL_PORT_TAKEN = ss.port_taken


def _holder(tmp_path: Path, kind: str) -> tuple[subprocess.Popen, int]:
    """A real process that holds a port of this machine until it is killed; (process, port)."""
    told = tmp_path / f"{kind}.port"
    program = (
        "import socket, sys, time\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM if sys.argv[1] == 'tcp' else socket.SOCK_DGRAM)\n"
        "s.bind(('127.0.0.1', 0))\n"
        "if sys.argv[1] == 'tcp': s.listen()\n"
        "open(sys.argv[2] + '.part', 'w').write(str(s.getsockname()[1]))\n"
        "__import__('os').replace(sys.argv[2] + '.part', sys.argv[2])\n"
        "time.sleep(60)\n"
    )
    process = subprocess.Popen([sys.executable, "-c", program, kind, str(told)])
    _await_files([told])
    return process, int(told.read_text())


@pytest.mark.parametrize("kind", ["tcp", "udp"])
def test_a_port_another_process_holds_is_taken_and_free_again_once_that_process_is_gone(tmp_path: Path, kind):
    process, port = _holder(tmp_path, kind)
    try:
        assert REAL_PORT_TAKEN(kind, port)
        holder = ss.port_holder(kind, port)
        # Named where this system has a tool that tells: then it is that process and no other.
        assert holder is None or f"pid {process.pid}" in holder
    finally:
        process.kill()
        process.wait()
    assert not REAL_PORT_TAKEN(kind, port)
    assert ss.port_holder(kind, port) is None


@pytest.fixture
def held_port(tmp_path: Path):
    """A TCP port of this machine held by a real process for the length of a test; (process, port)."""
    process, port = _holder(tmp_path, "tcp")
    yield process, port
    process.kill()
    process.wait()


# Asked for before ``recorded_main``, which stops every sleep of the test that uses it.
def test_a_port_the_stack_needs_that_is_taken_refuses_the_start_before_anything_is_deployed_or_started(
    held_port, recorded_main, monkeypatch, capsys
):
    process, port = held_port
    # The launcher's own look at the port and at who holds it. Only the backend's port is this test's: whatever
    # else this machine runs on the stack's other ports does not decide it.
    monkeypatch.setattr(
        ss, "port_taken", lambda kind, number, host="": number == port and REAL_PORT_TAKEN(kind, number, host)
    )
    assert ss.main([*ORIN_ARGV, "--backend-port", str(port)]) == 1
    said = capsys.readouterr().err
    assert said.startswith(f"error: port {port} (the backend's, TCP) is already in use")
    assert said.endswith(
        ". An earlier run may still be up: stop that program, or choose another port with --backend-port, then "
        "start again.\n"
    )
    # Named where this system has a tool that tells; otherwise the commands that name it are given.
    assert f"(pid {process.pid})" in said or f"lsof -nP -iTCP:{port}" in said
    # Nothing was deployed, asked of the Orin or started.
    assert recorded_main.children == [] and recorded_main.deploys == []


def test_every_taken_port_is_named_with_whose_it_is_and_one_nobody_can_name_says_how_to_find_out(monkeypatch):
    taken = {("tcp", 7880), ("udp", 7882)}
    monkeypatch.setattr(ss, "port_taken", lambda kind, number, host="": (kind, number) in taken)
    monkeypatch.setattr(ss, "port_holder", lambda kind, _number: {"tcp": "livekit-server (pid 41)"}.get(kind))
    needed = ss.needed_ports(backend_port=8010, livekit=True, mock_sender_port=None)
    assert [(port.number, port.kind) for port in needed] == [
        (8010, "tcp"),
        (8082, "tcp"),
        (7880, "tcp"),
        (7881, "tcp"),
        (7882, "udp"),
    ]
    with pytest.raises(ss.StartupError) as refused:
        ss.refuse_taken_ports(needed)
    assert str(refused.value) == (
        "port 7880 (LiveKit's, TCP) is already in use by livekit-server (pid 41); port 7882 (LiveKit's, UDP) is "
        "already in use (`ss -lunp` or `lsof -nP -iUDP:7882` names the program). An earlier run may still be up: "
        "stop those programs, then start again."
    )
    # A start without the camera chain needs no LiveKit port; a mock sender listens on the profile's port here.
    without = ss.needed_ports(backend_port=9000, livekit=False, mock_sender_port=5000)
    assert [(port.number, port.kind) for port in without] == [(9000, "tcp"), (8082, "tcp"), (5000, "tcp")]
    # The mock sender binds loopback: its own default, which the launcher's command leaves alone.
    assert without[-1].host == "127.0.0.1"
    taken.clear()
    ss.refuse_taken_ports(needed)


# --- the bridge's own bitrate ceiling and keyframe period, passed through ---------------------------------------


def _bridge_words(recorded) -> list[str]:
    return next(child.command for child in recorded.children if child.name == "bridge")


def test_without_its_flags_the_bridge_is_started_with_no_bitrate_ceiling_or_keyframe_period_of_the_launchers(
    recorded_main,
):
    assert ss.main([*ORIN_ARGV]) == 0
    bridge = _bridge_words(recorded_main)
    # The bridge's own defaults stand for both: neither flag is on its command line. The encoder preset is
    # another matter: the launcher always names one, 4 unless told otherwise.
    assert "--bitrate-mbps" not in bridge and "--idr-period" not in bridge
    at = bridge.index("--fps")
    assert bridge[at + 2 : at + 5] == ["--nvenc-preset", "4", "--timestamp-basis"]
    assert ss.bridge_encoder_arguments(None, None) == []


def test_the_bridges_bitrate_ceiling_and_keyframe_period_are_passed_under_the_bridges_own_flag_names(
    recorded_main,
):
    argv = [*ORIN_ARGV, "--bridge-bitrate-mbps", "6", "--bridge-idr-period", "90"]
    assert ss.main(argv) == 0
    bridge = _bridge_words(recorded_main)
    at = bridge.index("--fps")
    # After the rate they belong with, each under the name the bridge reads it by.
    assert bridge[at : at + 6] == ["--fps", "60", "--bitrate-mbps", "6", "--idr-period", "90"]
    assert bridge[at + 6 : at + 9] == ["--nvenc-preset", "4", "--timestamp-basis"]
    # The sender's own bitrate is another setting, on the other leg, and is left as the profile has it.
    sender = yaml.safe_load((recorded_main.workdir / "sender.yaml").read_text())
    assert sender["streams"][0]["output"]["bitrate_mbps"] == 4


def test_either_bridge_setting_can_be_given_alone_and_a_fraction_of_a_megabit_is_passed_as_written(recorded_main):
    assert ss.main([*ORIN_ARGV, "--bridge-idr-period", "60"]) == 0
    bridge = _bridge_words(recorded_main)
    assert "--bitrate-mbps" not in bridge
    assert bridge[bridge.index("--idr-period") + 1] == "60"
    assert ss.bridge_encoder_arguments("2.5", None) == ["--bitrate-mbps", "2.5"]


BITRATE_SAID = "needs a bitrate in Mbit/s written in plain digits, from 0.001 to 4294"
PERIOD_SAID = "needs a whole number of frames written in plain digits, from 1 to 2147483647"


@pytest.mark.parametrize(
    ("flag", "value", "said"),
    [
        ("--bridge-bitrate-mbps", "0", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "-4", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "fast", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "nan", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "inf", BITRATE_SAID),
        # Each of these is a number to Python and something else to the bridge, which reads as far as it can.
        ("--bridge-bitrate-mbps", "1_0", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "\uff11\uff12", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "1e3", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "+5", BITRATE_SAID),
        ("--bridge-bitrate-mbps", " 5", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "5.", BITRATE_SAID),
        ("--bridge-bitrate-mbps", ".5", BITRATE_SAID),
        # Past what the bridge keeps: bits a second in 32 bits, and at least one of them.
        ("--bridge-bitrate-mbps", "4295", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "4294.5", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "0.0000001", BITRATE_SAID),
        ("--bridge-bitrate-mbps", "0.0009", BITRATE_SAID),
        ("--bridge-idr-period", "0", PERIOD_SAID),
        ("--bridge-idr-period", "2.5", PERIOD_SAID),
        ("--bridge-idr-period", "often", PERIOD_SAID),
        ("--bridge-idr-period", "1_0", PERIOD_SAID),
        ("--bridge-idr-period", "\uff11\uff12\uff10", PERIOD_SAID),
        ("--bridge-idr-period", "+5", PERIOD_SAID),
        # Past what the bridge reads a whole number into.
        ("--bridge-idr-period", "2147483648", PERIOD_SAID),
        ("--bridge-idr-period", "4294967296", PERIOD_SAID),
    ],
)
def test_a_bridge_setting_the_bridge_would_misread_is_refused_on_the_command_line(capsys, flag, value, said):
    # The bridge reads its numbers without checking them: a word would become zero there.
    with pytest.raises(SystemExit) as refused:
        ss.parse_args([f"{flag}={value}"])
    assert refused.value.code == 2
    assert f"argument {flag}: {said}, got {value!r}" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0.001", "0.5", "2.5", "8", "008", "4294", "4294.0"])
def test_a_bitrate_the_bridge_reads_as_it_is_written_is_passed_as_written(value):
    assert ss.parse_args(["--bridge-bitrate-mbps", value]).bridge_bitrate_mbps == value
    # What the bridge makes of it: bits a second, in 32 bits, as its own expression computes them.
    assert 1 <= int(float(value) * 1e6) <= 2**32 - 1


@pytest.mark.parametrize("value", ["1", "30", "007", "2147483647"])
def test_a_keyframe_period_the_bridge_reads_as_it_is_written_is_passed_as_written(value):
    assert ss.parse_args(["--bridge-idr-period", value]).bridge_idr_period == value


BRIDGE_SOURCE = ss.REPO_ROOT / "examples" / "integrations" / "camera_livekit_bridge" / "bridge" / "main.cpp"


@pytest.mark.skipif(not BRIDGE_SOURCE.is_file(), reason="the bridge's source is not in this tree")
def test_the_bounds_of_the_bridge_settings_are_the_ones_the_bridges_own_reading_has():
    # The two expressions the bridge reads the flags with: bits a second, and a whole number, each kept in 32
    # bits. Should the bridge read them otherwise one day, the bounds here are to be looked at again.
    source = BRIDGE_SOURCE.read_text()
    assert "defaults.bitrate_bps = static_cast<uint32_t>(std::atof(next().c_str()) * 1e6);" in source
    assert "defaults.idr_period = static_cast<uint32_t>(std::atoi(next().c_str()));" in source
    assert (ss.BRIDGE_BITRATE_MBPS_MIN, ss.BRIDGE_BITRATE_MBPS_MAX) == ("0.001", "4294")
    assert ss.BRIDGE_IDR_PERIOD_MAX == 2**31 - 1


# --- every port a start will bind is checked, on the address it is bound on ------------------------------------


def test_the_3d_views_port_and_the_followers_command_port_are_checked_only_where_they_will_be_bound():
    viser, chrony = ("127.0.0.1", 8085), 12301
    needed = ss.needed_ports(8010, livekit=True, mock_sender_port=None, viser=viser, chrony_cmd_port=chrony)
    assert [(port.number, port.kind, port.host, port.whose) for port in needed] == [
        (8010, "tcp", "127.0.0.1", "the backend's"),
        (8082, "tcp", "127.0.0.1", "CaptureServer's"),
        (8085, "tcp", "127.0.0.1", "the backend's 3D view's"),
        (7880, "tcp", "127.0.0.1", "LiveKit's"),
        # LiveKit listens for media on the addresses of the network interfaces, whatever it is told to bind.
        (7881, "tcp", "", "LiveKit's"),
        (7882, "udp", "", "LiveKit's"),
        (12301, "udp", "127.0.0.1", "the time-sync follower's"),
    ]
    # A start with the 3D view switched off, or without the Orin, binds neither.
    plain = ss.needed_ports(8010, livekit=False, mock_sender_port=None)
    assert [(port.number, port.kind) for port in plain] == [(8010, "tcp"), (8082, "tcp")]


@pytest.mark.parametrize(
    ("environment", "endpoint"),
    [
        ({}, ("127.0.0.1", 8085)),
        ({"EGOCAP_VISER_PORT": "9001", "EGOCAP_VISER_HOST": "0.0.0.0"}, ("0.0.0.0", 9001)),
        ({"EGOCAP_VISER_ENABLED": "off"}, None),
        ({"EGOCAP_VISER_ENABLED": " No "}, None),
        ({"EGOCAP_VISER_ENABLED": "TRUE"}, ("127.0.0.1", 8085)),
    ],
)
def test_the_3d_views_address_is_read_from_the_environment_as_the_backend_reads_it(
    monkeypatch, environment, endpoint
):
    assert ss.viser_endpoint(environment) == endpoint
    # The backend's own reading of the same environment, which is the authority for it.
    from egocap_web.config import visualization_from_env

    for name in ("EGOCAP_VISER_ENABLED", "EGOCAP_VISER_HOST", "EGOCAP_VISER_PORT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    backend = visualization_from_env()
    assert ((backend.host, backend.port) if backend.enabled else None) == endpoint


@pytest.mark.parametrize(
    "environment",
    [
        {"EGOCAP_VISER_ENABLED": "maybe"},
        {"EGOCAP_VISER_PORT": "eighty"},
        # Numbers that are no port: binding one to see whether it is taken raises instead of answering.
        {"EGOCAP_VISER_PORT": "70000"},
        {"EGOCAP_VISER_PORT": "0"},
        {"EGOCAP_VISER_PORT": "-1"},
    ],
)
def test_a_3d_view_setting_the_backend_will_refuse_is_left_for_the_backend_to_refuse(environment):
    assert ss.viser_endpoint(environment) is None


def test_main_asks_for_the_3d_views_port_and_with_the_orin_the_followers_command_port(
    recorded_main, monkeypatch, capsys
):
    asked: list[tuple[str, int, str]] = []
    monkeypatch.setattr(
        ss, "port_taken", lambda kind, number, host="": asked.append((kind, number, host)) or False
    )
    monkeypatch.setenv("EGOCAP_VISER_PORT", "9001")
    assert ss.main([*ORIN_ARGV, "--chrony-cmd-port", "12999"]) == 0
    assert ("tcp", 9001, "127.0.0.1") in asked and ("udp", 12999, "127.0.0.1") in asked
    asked.clear()
    # The PC side alone starts no follower, and a 3D view that is switched off has no port.
    monkeypatch.setenv("EGOCAP_VISER_ENABLED", "0")
    assert ss.main(["--chrony-cmd-port", "12999"]) == 0
    assert asked == [("tcp", 8010, "127.0.0.1"), ("tcp", 8082, "127.0.0.1")]


def test_a_taken_3d_view_port_refuses_the_start_and_names_the_setting_that_moves_it(
    recorded_main, monkeypatch, capsys
):
    monkeypatch.setattr(ss, "port_taken", lambda kind, number, host="": number == 8085)
    monkeypatch.setattr(ss, "port_holder", lambda kind, number: None)
    monkeypatch.delenv("EGOCAP_VISER_PORT", raising=False)
    monkeypatch.delenv("EGOCAP_VISER_ENABLED", raising=False)
    assert ss.main([*ORIN_ARGV]) == 1
    assert capsys.readouterr().err == (
        "error: port 8085 (the backend's 3D view's, TCP) is already in use (`ss -ltnp` or `lsof -nP -iTCP:8085` "
        "names the program). An earlier run may still be up: stop that program, or choose another port with "
        "EGOCAP_VISER_PORT in the environment, then start again.\n"
    )
    assert recorded_main.children == [] and recorded_main.deploys == []


@pytest.mark.parametrize("flag", ["--backend-port", "--chrony-cmd-port"])
@pytest.mark.parametrize("value", ["70000", "0", "-1", "http"])
def test_a_port_out_of_range_is_refused_in_a_sentence_on_the_command_line(capsys, flag, value):
    with pytest.raises(SystemExit) as refused:
        ss.parse_args([flag, value])
    assert refused.value.code == 2
    assert f"argument {flag}: needs a port from 1 to 65535, got '{value}'" in capsys.readouterr().err


def test_a_listener_on_another_address_of_this_pc_does_not_take_the_loopback_port(tmp_path: Path):
    # What the probe is asked: whether the address a program will bind is free, not whether the number is used
    # anywhere. Asked of loopback while this test holds the number on loopback, then of an address nobody holds.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = holder.getsockname()[1]
        assert REAL_PORT_TAKEN("tcp", port, "127.0.0.1") and REAL_PORT_TAKEN("tcp", port, "")
    assert not REAL_PORT_TAKEN("tcp", port, "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as holder:
        holder.bind(("127.0.0.1", 0))
        port = holder.getsockname()[1]
        assert REAL_PORT_TAKEN("udp", port, "127.0.0.1")
        # A TCP listener's number is not a UDP port's.
        assert not REAL_PORT_TAKEN("tcp", port, "127.0.0.1")
    # An address this PC does not have is no port a program could bind, and is not called taken.
    assert not REAL_PORT_TAKEN("tcp", port, "192.0.2.77")


LSOF_LISTING = """p311
cpython3.12
f5
n127.0.0.1:53124->127.0.0.1:7882
p902
clivekit-server
f9
n*:7882
f10
n192.0.2.9:7882
"""


def test_the_holder_lsof_names_is_the_process_bound_to_the_port_not_one_connected_to_it():
    # A lower process number with a socket connected to the port comes first in the listing.
    assert ss.lsof_holder(LSOF_LISTING, 7882) == "livekit-server (pid 902)"
    assert ss.lsof_holder(LSOF_LISTING, 53124) == "python3.12 (pid 311)"
    assert ss.lsof_holder(LSOF_LISTING, 7880) is None and ss.lsof_holder("", 7882) is None
    # An IPv6 listener's name ends in the port as well.
    assert ss.lsof_holder("p7\ncnode\nf3\nn[::1]:7882\n", 7882) == "node (pid 7)"


def test_a_port_held_by_one_process_and_talked_to_by_another_is_named_for_the_holder(tmp_path: Path):
    holder, port = _holder(tmp_path, "udp")
    talks = "import socket, sys, time\ns = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
    talks += "s.connect(('127.0.0.1', int(sys.argv[1])))\nopen(sys.argv[2], 'w').close()\ntime.sleep(60)\n"
    ready = tmp_path / "talker.ready"
    talkers = [subprocess.Popen([sys.executable, "-c", talks, str(port), str(ready)]) for _ in range(3)]
    try:
        _await_files([ready])
        named = ss.port_holder("udp", port)
        # Named where this system has a tool that tells: then it is the holder, whichever number is lower.
        assert named is None or f"(pid {holder.pid})" in named
    finally:
        for process in (holder, *talkers):
            process.kill()
            process.wait()


def test_default_profile_platform_file_ships_with_the_sender_and_defines_the_platform():
    sipl = ss.load_sender_config(ss.DEFAULT_SENDER_CONFIG)["sipl"]
    sender_dir = (
        Path(__file__).resolve().parents[4] / "examples" / "integrations" / "camera_streamer" / "argus_sender"
    )
    # The release's src/ is the sender directory, and the sender runs from the release root.
    relative = Path(sipl["platform_config_json"])
    assert relative.parts[0] == "src"
    platform_file = sender_dir.joinpath(*relative.parts[1:])
    assert platform_file.is_file()
    entries = {entry["name"]: entry for entry in json.loads(platform_file.read_text())["cameraConfigs"]}
    modules = entries[sipl["platform_config_name"]]["cameraModules"]
    assert modules
    for module in modules:
        assert module["name"] in entries


def test_network_check_flag_defaults_off_and_is_parsed():
    assert ss.parse_args([]).network_check is False
    assert ss.parse_args(["--network-check"]).network_check is True


@pytest.mark.parametrize("flag", [False, True])
def test_main_passes_network_check_into_the_streams_file(recorded_main, flag):
    argv = [*ORIN_ARGV, *(["--network-check"] if flag else [])]
    assert ss.main(argv) == 0
    streams = next(recorded_main.workdir.glob("*streams*.yaml"))
    assert ("network_check" in yaml.safe_load(streams.read_text())["livekit"]) is flag


def test_capture_server_child_gets_the_livekit_credentials(recorded_main):
    assert ss.main([*ORIN_ARGV, "--network-check"]) == 0
    env = next(c.env for c in recorded_main.children if c.name == "capture-server")
    assert env["LIVEKIT_API_KEY"] == ss.LIVEKIT_DEV_KEY
    assert env["LIVEKIT_API_SECRET"] == ss.LIVEKIT_DEV_SECRET


def test_network_check_without_the_camera_chain_is_refused(recorded_main, capsys):
    assert ss.main([*MOCK_TRACKING, "--network-check"]) == 1
    assert "--network-check needs the camera chain" in capsys.readouterr().err
    assert recorded_main.children == []


def test_plain_mock_without_the_camera_chain_still_starts(recorded_main):
    assert ss.main(MOCK_TRACKING) == 0


def test_network_check_with_orin_is_accepted(recorded_main):
    assert ss.main([*ORIN_ARGV, "--network-check"]) == 0


def test_network_check_with_the_mock_chain_is_accepted(recorded_main, tmp_path: Path):
    assert ss.main([*_mock_chain(tmp_path), "--network-check"]) == 0


def _detected_profile(tmp_path: Path) -> str:
    # The default profile with a bitrate no other test uses, so the sender's file shows where it came from.
    path = _profile_with(tmp_path, lambda c: [s["output"].update(bitrate_mbps=7) for s in c["streams"]])
    return path.read_text()


def _stub_orin_commands(monkeypatch, recorded_main, detected_text: str) -> None:
    # deploy writes the detected profile to --detected-out; show-detected prints it.
    def run(command, **kwargs):
        command = list(command)
        recorded_main.deploys.append(command)
        if "--detected-out" in command:
            Path(command[command.index("--detected-out") + 1]).write_text(detected_text)
        return SimpleNamespace(returncode=0, stdout=detected_text if "show-detected" in command else "")

    monkeypatch.setattr(ss.subprocess, "run", run)


def test_detect_without_orin_is_refused(recorded_main, capsys):
    assert ss.main([*MOCK_TRACKING, "--detect"]) == 1
    assert "--detect needs --orin" in capsys.readouterr().err
    assert recorded_main.deploys == [] and recorded_main.children == []


def test_detect_with_a_non_sipl_profile_is_refused(recorded_main, capsys, tmp_path: Path):
    argus = _profile_with(tmp_path, lambda c: c.update(capture_backend="argus"))
    assert ss.main([*ORIN_ARGV, "--detect", "--sender-config", str(argus)]) == 1
    assert "--detect needs a sender profile for the SIPL backend" in capsys.readouterr().err
    assert recorded_main.deploys == [] and recorded_main.children == []


def test_detect_deploys_once_with_detection_and_runs_the_detected_profile(
    recorded_main, monkeypatch, tmp_path: Path
):
    _stub_orin_commands(monkeypatch, recorded_main, _detected_profile(tmp_path))
    assert ss.main([*ORIN_ARGV, "--detect"]) == 0
    verbs = [d[3] for d in recorded_main.deploys if len(d) > 3 and str(d[1]) == str(ss.DEPLOY_SCRIPT)]
    assert verbs[:3] == ["stop", "stop-daemon", "deploy"] and verbs.count("deploy") == 1
    deploy = next(d for d in recorded_main.deploys if "deploy" in d[3:4])
    assert "--with-sipl" in deploy and "--replace" in deploy
    template = deploy[deploy.index("--detect-camera-template") + 1]
    assert template == str(ss.DEFAULT_SENDER_CONFIG)
    detected_out = Path(deploy[deploy.index("--detected-out") + 1])
    assert detected_out == recorded_main.workdir / "detected-sender.yaml"
    sender = yaml.safe_load((recorded_main.workdir / "sender.yaml").read_text())
    assert sender["streams"][0]["output"]["bitrate_mbps"] == 7


def test_detect_deploys_before_the_start_checks_refuse(monkeypatch, tmp_path: Path, recorded_main, capsys):
    _stub_orin_commands(monkeypatch, recorded_main, _detected_profile(tmp_path))
    monkeypatch.setattr(ss, "FRONTEND_INDEX", tmp_path / "dist" / "index.html")
    assert ss.main([*ORIN_ARGV, "--detect"]) == 1
    assert "frontend is not built" in capsys.readouterr().err
    assert sum("deploy" in d[3:4] and "--detect-camera-template" in d for d in recorded_main.deploys) == 1
    assert recorded_main.children == []


def test_detect_with_skip_deploy_reads_the_releases_detected_profile(recorded_main, monkeypatch, tmp_path: Path):
    _stub_orin_commands(monkeypatch, recorded_main, _detected_profile(tmp_path))
    assert ss.main([*ORIN_ARGV, "--detect", "--skip-deploy", "--release", "rel1"]) == 0
    verbs = [d[3] for d in recorded_main.deploys if len(d) > 3 and str(d[1]) == str(ss.DEPLOY_SCRIPT)]
    assert "deploy" not in verbs and "show-detected" in verbs
    shown = next(d for d in recorded_main.deploys if "show-detected" in d)
    assert shown[shown.index("--name") + 1] == "rel1"
    assert (recorded_main.workdir / "detected-sender.yaml").read_text() == _detected_profile(tmp_path)
    sender = yaml.safe_load((recorded_main.workdir / "sender.yaml").read_text())
    assert sender["streams"][0]["output"]["bitrate_mbps"] == 7


def test_without_detect_the_deploy_carries_no_detection_flags(recorded_main):
    assert ss.main([*ORIN_ARGV]) == 0
    deploy = next(d for d in recorded_main.deploys if "deploy" in d[3:4])
    assert "--detect-camera-template" not in deploy and "--detected-out" not in deploy
    assert not any("show-detected" in d for d in recorded_main.deploys)


def test_a_start_without_mock_never_passes_mock_to_capture_server(recorded_main):
    assert ss.main(ORIN_ARGV) == 0
    assert "--mock" not in _command(recorded_main, "capture-server").split()


def _mock_names(recorded) -> list[str]:
    """The device names CaptureServer was given after --mock."""
    command = _child(recorded, "capture-server").command
    if "--mock" not in command:
        return []
    names = []
    for word in command[command.index("--mock") + 1 :]:
        if word.startswith("--"):
            break
        names.append(word)
    return names


def _cloudxr_looks(monkeypatch) -> list[bool]:
    looked: list[bool] = []
    monkeypatch.setattr(ss, "report_cloudxr", lambda: looked.append(True))
    return looked


@pytest.mark.parametrize(
    ("devices", "expected"),
    [
        ([], (frozenset(), ())),
        (["pico"], (frozenset({"pico"}), ())),
        (["manus"], (frozenset({"manus"}), ())),
        (["pico", "manus"], (frozenset({"pico", "manus"}), ())),
        (
            ["manus", "head", "left_wrist", "right_wrist"],
            (frozenset({"manus"}), ("head", "left_wrist", "right_wrist")),
        ),
    ],
)
def test_parse_mock_devices_takes_tracking_devices_and_cameras_in_profile_order(devices, expected):
    assert ss.parse_mock_devices(devices, ["head", "left_wrist", "right_wrist"]) == expected


@pytest.mark.parametrize(
    ("devices", "cameras", "message"),
    [
        (["pico", "manus", "nose"], ["head", "left_wrist"], "'nose', which is not one of"),
        (["pico", "manus", "head", "head"], ["head", "left_wrist"], "'head' twice"),
        (["pico", "pico", "manus"], ["head", "left_wrist"], "'pico' twice"),
        (["manus"], ["head", "pico"], "tracking devices"),
        (["head"], ["head", "left_wrist"], "mixing mock and real cameras is not supported"),
    ],
)
def test_parse_mock_devices_refuses_unknown_repeated_colliding_and_partial_names(devices, cameras, message):
    with pytest.raises(ss.StartupError, match=message):
        ss.parse_mock_devices(devices, cameras)


def test_mocking_pico_alone_keeps_the_real_camera_chain_and_looks_for_cloudxr(recorded_main, monkeypatch):
    looked = _cloudxr_looks(monkeypatch)
    assert ss.main([*ORIN_ARGV, "--mock", "pico"]) == 0
    assert _mock_names(recorded_main) == ["pico"]
    names = [c.name for c in recorded_main.children]
    assert "sender" in names and "mock-sender" not in names
    assert looked == [True]


def test_mocking_manus_alone_keeps_the_real_pico_and_asks_the_backend_for_the_glove_plugin(
    recorded_main, monkeypatch
):
    looked = _cloudxr_looks(monkeypatch)
    monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS", raising=False)
    assert ss.main(["--mock", "manus"]) == 0
    assert _mock_names(recorded_main) == ["manus"]
    assert _child(recorded_main, "backend").env["EGOCAP_CAPTURE_PLUGINS"] == "manus"
    assert looked == [True]


def test_mocking_both_tracking_devices_needs_no_cloudxr_and_names_them_sorted(recorded_main, monkeypatch):
    looked = _cloudxr_looks(monkeypatch)
    assert ss.main(["--mock", "pico", "manus"]) == 0
    assert _mock_names(recorded_main) == ["manus", "pico"]
    assert looked == []


def test_mocking_pico_alone_asks_the_backend_for_no_glove_plugin(recorded_main, monkeypatch):
    monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS", raising=False)
    assert ss.main(["--mock", "pico"]) == 0
    assert "EGOCAP_CAPTURE_PLUGINS" not in _child(recorded_main, "backend").env


def test_mocking_every_camera_replaces_the_orin_with_the_mock_sender(recorded_main, tmp_path: Path):
    assert ss.main(_mock_chain(tmp_path)) == 0
    assert [c.name for c in recorded_main.children][0] == "mock-sender"
    assert recorded_main.deploys == []


@pytest.fixture
def nothing_started(recorded_main, monkeypatch):
    # A refused start has reached no hardware: no Orin deploy and no child.
    def reached(*_, **__):
        raise AssertionError("a refused start went on")

    monkeypatch.setattr(ss, "deploy_orin", reached)
    monkeypatch.setattr(ss, "save_seed", reached)
    return recorded_main


CHAIN = ["--bridge", "b", "--livekit-server", "l"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([*ORIN_ARGV, "--mock", "head"], "do not pass --orin or --detect"),
        ([*ORIN_ARGV, "--detect", "--mock", "head"], "do not pass --orin or --detect"),
        (["--detect", "--mock", "head", *CHAIN], "do not pass --orin or --detect"),
        (["--mock", "head"], "need --bridge and --livekit-server"),
        (["--mock", "head", "--bridge", "b"], "need --bridge and --livekit-server"),
        (["--mock", "nose", *CHAIN], "'nose', which is not one of"),
        (["--mock", "pico", "pico"], "'pico' twice"),
        (["--mock", "head", "head", *CHAIN], "'head' twice"),
    ],
)
def test_a_mock_that_cannot_run_is_refused_before_any_hardware_is_touched(nothing_started, capsys, argv, message):
    assert ss.main(argv) == 1
    assert message in capsys.readouterr().err
    assert nothing_started.children == [] and nothing_started.deploys == []


def test_a_profile_camera_named_like_a_tracking_device_is_refused_before_anything_starts(
    nothing_started, capsys, tmp_path: Path
):
    profile = _profile_with(tmp_path, lambda c: c["streams"][0].update(id="pico"))
    assert ss.main(["--mock", "manus", "--sender-config", str(profile)]) == 1
    assert "tracking devices" in capsys.readouterr().err
    assert nothing_started.children == [] and nothing_started.deploys == []


@pytest.mark.parametrize("argv", [["--mock"], ["--mock", "--bridge", "b"], ["--mock", "pico", "--mock", "manus"]])
def test_a_bare_or_repeated_mock_is_a_usage_error(nothing_started, capsys, argv):
    with pytest.raises(SystemExit) as stopped:
        ss.main(argv)
    assert stopped.value.code == 2
    assert nothing_started.children == [] and nothing_started.deploys == []
    assert "--mock" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--mock-tracking"])
def test_the_removed_mock_options_are_usage_errors(flag):
    with pytest.raises(SystemExit) as stopped:
        ss.main([flag])
    assert stopped.value.code == 2


@pytest.mark.parametrize("current", [None, "", "  "])
def test_mock_manus_asks_the_backend_for_the_glove_plugin_when_none_is_set(current):
    environ = {} if current is None else {"EGOCAP_CAPTURE_PLUGINS": current}
    assert ss.backend_plugins_for_mock(frozenset({"manus"}), environ) == {"EGOCAP_CAPTURE_PLUGINS": "manus"}


@pytest.mark.parametrize(
    ("mock", "environ"),
    [
        (frozenset({"manus"}), {"EGOCAP_CAPTURE_PLUGINS": "Manus"}),
        (frozenset({"manus"}), {"EGOCAP_CAPTURE_PLUGINS": "bogus"}),
        (frozenset({"pico"}), {}),
        (frozenset(), {}),
    ],
)
def test_the_backend_plugin_request_is_left_alone_otherwise(mock, environ):
    assert ss.backend_plugins_for_mock(mock, environ) == {}


def test_mock_manus_gives_the_glove_calibration_folder_to_both_programs_without_any_environment(
    recorded_main, station_calibration, monkeypatch
):
    monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS", raising=False)
    assert ss.main(["--mock", "manus"]) == 0
    assert "--manus-calibration-dir" in _child(recorded_main, "capture-server").command
    assert ss.GLOVE_CALIBRATION_DIR_ENV in _child(recorded_main, "backend").env
