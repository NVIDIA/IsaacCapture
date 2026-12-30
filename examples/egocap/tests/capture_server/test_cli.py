# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import signal

import pytest

import capture_server.server as server_module
from capture_server.__main__ import main


@pytest.mark.parametrize(
    "flags",
    [
        ["--camera", "front=ABC"],
        ["--camera-width", "640"],
        ["--camera-height", "480"],
        ["--camera-fps", "30"],
        ["--camera-quality", "80"],
        ["--camera-usb-speed", "super"],
    ],
)
@pytest.mark.parametrize("mode", [["--mock", "pico"], []])
def test_camera_options_are_unknown_options(capsys, mode, flags):
    with pytest.raises(SystemExit) as excinfo:
        main([*mode, *flags])
    assert excinfo.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def _config_of(argv, monkeypatch):
    """The ServerConfig and source factory main() hands the server, without starting one."""
    seen = {}

    class StubServer:
        def __init__(self, config, source_factory=None):
            seen["config"], seen["factory"] = config, source_factory

        def request_stop(self):
            pass

        async def run(self):
            pass

        async def close(self):
            pass

    monkeypatch.setattr(server_module, "CaptureServer", StubServer)
    assert main(argv) == 0
    return seen["config"], seen["factory"]


def test_no_flags_means_real_acquisition(monkeypatch):
    config, factory = _config_of([], monkeypatch)
    assert (config.mock, config.mock_tracking, config.replay) == (False, frozenset(), False)
    assert factory.mock is False


def test_mock_names_the_synthetic_devices(monkeypatch):
    config, factory = _config_of(["--mock", "pico"], monkeypatch)
    assert config.mock_tracking == frozenset({"pico"}) and config.mock is True and factory.mock is True
    config, _ = _config_of(["--mock", "manus"], monkeypatch)
    assert config.mock_tracking == frozenset({"manus"})
    config, _ = _config_of(["--mock", "pico", "manus"], monkeypatch)
    assert config.mock_tracking == frozenset({"pico", "manus"})


def test_a_second_mock_option_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--mock", "pico", "--mock", "manus"])
    assert excinfo.value.code == 2
    assert "given twice" in capsys.readouterr().err


def test_an_unknown_mock_device_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--mock", "quest"])
    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_mock_needs_a_device(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--mock"])
    assert excinfo.value.code == 2


def test_replay_cannot_be_combined_with_mock(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--replay", "episode", "--mock", "pico"])
    assert excinfo.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags", [["--seed", "3"], ["--scenario", "reach"], ["--fault", "x"], ["--connect-delay", "1"]]
)
def test_removed_mock_options_are_usage_errors(flags):
    with pytest.raises(SystemExit) as excinfo:
        main(["--mock", "pico", *flags])
    assert excinfo.value.code == 2


def test_arg_parser_defaults():
    args = server_module._build_arg_parser().parse_args([])
    assert (args.host, args.port) == ("127.0.0.1", 8082)
    assert (args.mock, args.replay) == (None, None)


def test_arg_parser_round_trips_all_flags():
    args = server_module._build_arg_parser().parse_args(
        ["--mock", "pico", "manus", "--host", "0.0.0.0", "--port", "18999"]
    )
    assert (args.host, args.port, args.mock) == ("0.0.0.0", 18999, ["pico", "manus"])


def test_main_with_mock_flag_starts_and_stops_on_sigterm(unused_tcp_port):
    """Exercises the REAL `capture_server.__main__.main` entry point and
    REAL process signal handling -- a subprocess, not a test-only
    substitute for `_run_cli`: `main` calls `asyncio.run(_run_cli(...))`
    internally, so it can't be awaited from inside this already-running
    event loop; a real child process is the only way to exercise its
    actual SIGINT/SIGTERM handling end to end."""
    import os
    import select
    import subprocess
    import sys
    import time

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "capture_server",
            "--mock",
            "pico",
            "manus",
            "--host",
            "127.0.0.1",
            "--port",
            str(unused_tcp_port),
        ],
        stderr=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        banner_seen = False
        buf = ""
        while time.monotonic() < deadline:
            # select() only proves the fd has SOME bytes available right
            # now, not a full line -- readline() can still make further
            # underlying read() calls looking for the trailing newline and
            # block on a partial (non-newline-terminated) write from the
            # subprocess. A raw bounded os.read() per select()-confirmed
            # wakeup, accumulated and substring-matched ourselves, has no
            # such hidden second blocking call.
            remaining = deadline - time.monotonic()
            ready, _, _ = select.select([proc.stderr], [], [], max(remaining, 0))
            if not ready:
                break
            chunk = os.read(proc.stderr.fileno(), 4096)
            if not chunk:
                break  # EOF: the process closed stderr without ever printing the banner
            buf += chunk.decode(errors="replace")
            if "listening on" in buf:
                banner_seen = True
                break
        assert banner_seen, "server never printed its startup banner within the bounded window"

        proc.send_signal(signal.SIGTERM)
        try:
            exit_code = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise AssertionError("process did not exit within the bounded shutdown window")
        assert exit_code == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
