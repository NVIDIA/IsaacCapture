# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native sender profiles and supervisor restart/cancellation behavior."""

import json
import os
from pathlib import Path
import signal
import subprocess
import time
import tempfile

import pytest


@pytest.fixture
def sender():
    path = os.environ.get("MEDIA_BRIDGE_SENDER_TEST")
    if not path:
        pytest.skip("Set MEDIA_BRIDGE_SENDER_TEST")
    return path


@pytest.fixture
def supervisor():
    path = os.environ.get("MEDIA_BRIDGE_RUN_TEST")
    if not path:
        pytest.skip("Set MEDIA_BRIDGE_RUN_TEST")
    return path


def profile(tmp_path, extra=""):
    path = tmp_path / "sender.yaml"
    path.write_text("group: [head]\nstream: [head/left]\noutput: output.h264\n" + extra)
    return path


def check(sender, path, *extra, env=None):
    return subprocess.run(
        [sender, "--config", str(path), "--check-config", *extra],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )


def test_profile_env_and_cli_override(sender, tmp_path):
    path = profile(tmp_path, "bitrate: ${TEST_BITRATE}\nseconds: 100\n")
    missing = check(sender, path, env={**os.environ, "TEST_BITRATE": ""})
    assert missing.returncode
    assert "Set TEST_BITRATE" in missing.stderr
    assert check(sender, path, "--bitrate", "2000000").returncode == 0
    assert (
        check(sender, path, env={**os.environ, "TEST_BITRATE": "2000000"}).returncode
        == 0
    )
    assert check(sender, path, "--bitrate", "0").returncode != 0


@pytest.mark.parametrize(
    "extra,reason",
    [
        ("bitrat: 1000000\n", "Unknown sender config key"),
        ("bitrate: 1000000\nbitrate: 2000000\n", "Duplicate sender config key"),
        ("group: [other]\n", "Duplicate sender config key"),
        ("clock-peer: someone\n", "must be a YAML sequence"),
        ("track-map: {a: same, b: same}\n", "must be unique"),
        ("track-map: {a: one, a: two}\n", "distinct --track-map"),
        ("encoder: bogus\n", "encoder must be"),
    ],
)
def test_bad_profile(sender, tmp_path, extra, reason):
    result = check(sender, profile(tmp_path, extra))
    assert result.returncode != 0
    assert reason in result.stderr


def fake_sender(tmp_path, body):
    path = tmp_path / "fake-sender"
    path.write_text(
        "#!/usr/bin/env python3\nimport os, sys, time, pathlib, signal\n"
        "if '--check-config' in sys.argv: sys.exit(0)\n" + body
    )
    path.chmod(0o700)
    return path


def invocation(supervisor, executable, tmp_path, *options):
    return [
        supervisor,
        "--sender",
        str(executable),
        "--config",
        str(profile(tmp_path)),
        "--seconds",
        "10",
        "--restart-delay",
        "1",
        *options,
    ]


def test_restart_then_normal_exit(supervisor, tmp_path):
    count = tmp_path / "count"
    executable = fake_sender(
        tmp_path,
        f"p=pathlib.Path({str(count)!r})\nn=int(p.read_text()) if p.exists() else 0\np.write_text(str(n+1))\nsys.exit(1 if n == 0 else 0)\n",
    )
    result = subprocess.run(
        invocation(supervisor, executable, tmp_path),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0
    assert count.read_text() == "2"


def test_restart_budget(supervisor, tmp_path):
    executable = fake_sender(tmp_path, "sys.exit(3)\n")
    result = subprocess.run(
        invocation(supervisor, executable, tmp_path, "--restart-attempts", "1"),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 3
    assert "restart budget exhausted" in result.stderr + result.stdout


def wait_pid(path):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text()
            if text:
                return int(text)
        time.sleep(0.02)
    raise AssertionError("Child did not start")


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_stop_cleans_child(supervisor, tmp_path, sig):
    pidfile = tmp_path / "child.pid"
    executable = fake_sender(
        tmp_path,
        f"pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()))\ntime.sleep(60)\n",
    )
    proc = subprocess.Popen(
        invocation(supervisor, executable, tmp_path),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        child = wait_pid(pidfile)
        proc.send_signal(sig)
        assert proc.wait(timeout=6) == 128 + sig
        assert not Path(f"/proc/{child}").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_deadline_kills_unresponsive_child(supervisor, tmp_path):
    executable = fake_sender(
        tmp_path, "signal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n"
    )
    start = time.monotonic()
    result = subprocess.run(
        invocation(supervisor, executable, tmp_path, "--seconds", "1"),
        capture_output=True,
        timeout=7,
        check=False,
    )
    assert result.returncode == 124
    assert time.monotonic() - start < 6


@pytest.mark.parametrize("alias", [False, True])
def test_profile_lock(supervisor, tmp_path, alias):
    pidfile = tmp_path / "child.pid"
    executable = fake_sender(
        tmp_path,
        f"pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()))\ntime.sleep(60)\n",
    )
    command = invocation(supervisor, executable, tmp_path)
    first = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        wait_pid(pidfile)
        if alias:
            link = tmp_path / "alias.yaml"
            link.symlink_to(tmp_path / "sender.yaml")
            command[command.index("--config") + 1] = str(link)
        second = subprocess.run(
            command, capture_output=True, text=True, timeout=3, check=False
        )
        assert second.returncode != 0
        assert "Another supervisor" in second.stderr
    finally:
        first.terminate()
        first.wait(timeout=6)


@pytest.mark.parametrize("option", [":box-downscale=2", "head/left:"])
def test_gpu_preflight_syntax(sender, tmp_path, option):
    path = profile(tmp_path, "encoder: v4l2\n")
    available = check(sender, path)
    if "built without V4L2" in available.stderr:
        pytest.skip("Requires a V4L2 sender build")
    result = check(sender, path, "--gpu-step", option)
    assert result.returncode != 0
    assert "Invalid --gpu-step" in result.stderr


def test_gpu_preflight_encoder(sender, tmp_path):
    result = check(
        sender, profile(tmp_path, "encoder: software\ngpu-step: [box-downscale=2]\n")
    )
    assert result.returncode != 0
    assert "built without" in result.stderr or "GPU steps require" in result.stderr


def test_recording_survives_restart(sender, supervisor, tmp_path):
    camera = os.environ.get("MEDIA_BRIDGE_SYNTHETIC_TEST")
    if not camera:
        pytest.skip("Set MEDIA_BRIDGE_SYNTHETIC_TEST")
    with tempfile.TemporaryDirectory(prefix="mb-rec-", dir="/tmp") as directory:
        env = {**os.environ, "XDG_RUNTIME_DIR": directory, "XDG_CONFIG_HOME": directory}
        plugin = subprocess.Popen(
            [
                camera,
                "--camera=recording:width=320,height=240,fps=30,streams=1,format=nv12",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                listing = subprocess.run(
                    [sender, "--list"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=True,
                )
                if "recording/0" in listing.stdout:
                    break
                assert plugin.poll() is None
                time.sleep(0.1)
            else:
                pytest.fail("Synthetic camera did not appear")
            config = tmp_path / "sender.yaml"
            config.write_text(
                "group: [recording]\nstream: [recording/0]\n"
                "encoder: software\nseconds: 0.5\noutput: take.h264\n"
            )
            original = tmp_path / "take.h264"
            original.write_bytes(b"existing recording")
            count = tmp_path / "count"
            wrapper = tmp_path / "sender-wrapper"
            # Fail once after the real encoder writes data, then let the supervisor retry.
            wrapper.write_text(
                "#!/usr/bin/env python3\nimport pathlib,subprocess,sys\n"
                f"result=subprocess.run([{sender!r}, *sys.argv[1:]], check=False)\n"
                "if '--check-config' in sys.argv or result.returncode: sys.exit(result.returncode)\n"
                f"count=pathlib.Path({str(count)!r})\n"
                "failed=count.exists()\ncount.touch()\nsys.exit(0 if failed else 1)\n"
            )
            wrapper.chmod(0o700)
            result = subprocess.run(
                [
                    supervisor,
                    "--sender",
                    str(wrapper),
                    "--config",
                    str(config),
                    "--seconds",
                    "15",
                    "--restart-attempts",
                    "1",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            assert result.returncode == 0, result.stderr + result.stdout
            assert original.read_bytes() == b"existing recording"
            segments = list(tmp_path.glob("take.h264.*"))
            assert len(segments) == 2
            for segment in segments:
                probe = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_frames",
                        "-of",
                        "json",
                        str(segment),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=True,
                )
                assert len(json.loads(probe.stdout)["frames"]) > 0
        finally:
            plugin.terminate()
            try:
                plugin.wait(timeout=5)
            except subprocess.TimeoutExpired:
                plugin.kill()
                plugin.wait(timeout=5)


def test_continuous_restarts_normal_exit(supervisor, tmp_path):
    count = tmp_path / "count"
    executable = fake_sender(
        tmp_path,
        f"p=pathlib.Path({str(count)!r})\nn=int(p.read_text()) if p.exists() else 0\np.write_text(str(n+1))\n"
        "assert sys.argv[-2:] == ['--seconds', '0']\nsys.exit(0)\n",
    )
    result = subprocess.run(
        invocation(
            supervisor,
            executable,
            tmp_path,
            "--seconds",
            "0",
            "--restart-attempts",
            "1",
        ),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 1
    assert count.read_text() == "2"
    assert "restart budget exhausted" in result.stderr + result.stdout
