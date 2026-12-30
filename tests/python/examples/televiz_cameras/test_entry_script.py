# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What televiz.sh starts, with a stand-in for the environment's Python."""

import os
import shutil
import subprocess
import sys

import pytest
from repo_paths import repo_root

# Answers the script's import probes from the environment and records the rest.
PYTHON = """#!/usr/bin/env bash
if [[ "$1" == -c ]]; then
    case "$2" in
        *isaaccapture_examples.televiz_cameras*) exit 0;;
        *isaaccapture_examples.televiz*) exit "${NO_VIEWER:-0}";;
        *"import gi"*) exit "${NO_RTP:-0}";;
    esac
    exit 0
fi
[[ "$1" == - ]] && exit 0
if [[ "$2" == *.camera_streamer && -n "${SENDER:-}" ]]; then
    # Off the output pipe: the test then reads the record when the launcher
    # exits, not when the last holder of the pipe does.
    exec "$SENDER_PYTHON" "$SENDER" "$@" > /dev/null 2>&1
fi
echo "$*" >> "$STARTED"
# The launcher stops the sender when the viewer exits, so this viewer stays up
# until the sender is recorded. The limit is below the timeout of the run.
if [[ "$2" == isaaccapture_examples.televiz && -n "${WAIT_FOR_SENDER:-}" ]]; then
    until grep -qF "televiz_cameras.camera_streamer " "$STARTED" || ((SECONDS >= 20)); do
        sleep 0.01
    done
    exit "${VIEWER_EXIT:-0}"
fi
"""

# A sender that stays up. It records its start once its signals are set up:
# "importing" has no handlers yet, "running" has them and takes a moment to stop.
SENDER = """
import os, signal, sys, time

def record(line):
    with open(os.environ["STARTED"], "a") as f:
        f.write(line + "\\n")

def stop(signum, frame):
    time.sleep(0.5)
    record("sender cleaned up")
    sys.exit(0)

if os.environ["SENDER_PHASE"] == "running":
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
record(" ".join(sys.argv[1:]))
time.sleep(10)
record("sender not stopped")
"""


@pytest.fixture
def cameras_sh(tmp_path, monkeypatch):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is required")
    folder = tmp_path / "televiz"
    python = folder / "cameras/.venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(PYTHON)
    python.chmod(0o755)
    shutil.copyfile(repo_root() / "examples/televiz/televiz.sh", folder / "televiz.sh")
    started = tmp_path / "started.txt"
    started.touch()
    monkeypatch.setenv("STARTED", str(started))
    monkeypatch.delenv("NO_VIEWER", raising=False)
    monkeypatch.delenv("NO_RTP", raising=False)
    monkeypatch.delenv("WAIT_FOR_SENDER", raising=False)
    monkeypatch.delenv("SENDER", raising=False)
    monkeypatch.delenv("VIEWER_EXIT", raising=False)
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    monkeypatch.setenv("TMPDIR", str(temporary))
    config = tmp_path / "list.yaml"
    config.write_text("cameras: []\n")

    def run(*args):
        result = subprocess.run(
            [bash, str(folder / "televiz.sh"), *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
            check=False,
            timeout=30,
        )
        return result.returncode, result.stdout, started.read_text().splitlines()

    run.config = str(config)
    run.temporary = temporary
    return run


def test_run_starts_televiz_with_the_flags_after_the_config(cameras_sh):
    code, output, started = cameras_sh("run", cameras_sh.config, "--mode", "window")
    assert code == 0, output
    assert started == [
        f"-m isaaccapture_examples.televiz {cameras_sh.config} --mode window"
    ]


@pytest.mark.parametrize("command", ["run", "loopback"])
def test_without_the_viewer_installed_nothing_is_started(
    cameras_sh, monkeypatch, command
):
    """A sender-only setup has the camera package and no televiz."""
    monkeypatch.setenv("NO_VIEWER", "1")
    code, output, started = cameras_sh(command, cameras_sh.config)
    assert code == 1, output
    assert "rerun ./televiz.sh setup without --sender-only" in output
    assert started == []


def test_loopback_starts_the_sender_and_then_televiz(cameras_sh, monkeypatch):
    monkeypatch.setenv("WAIT_FOR_SENDER", "1")
    code, output, started = cameras_sh("loopback", cameras_sh.config)
    assert code == 0, output
    sender = (
        "-m isaaccapture_examples.televiz_cameras.camera_streamer "
        f"{cameras_sh.config} --host 127.0.0.1"
    )
    # The sender starts in the background, so the two lines come in any order.
    assert sender in started
    (viewer,) = [line for line in started if line != sender]
    assert viewer.startswith("-m isaaccapture_examples.televiz /")


@pytest.mark.parametrize(
    ("phase", "stopped"),
    [("importing", []), ("running", ["sender cleaned up"])],
    ids=["importing", "running"],
)
def test_loopback_stops_the_sender_before_it_exits(
    cameras_sh, tmp_path, monkeypatch, phase, stopped
):
    """The viewer can fail at any time, also before the sender has handlers."""
    sender = tmp_path / "sender.py"
    sender.write_text(SENDER)
    monkeypatch.setenv("SENDER", str(sender))
    monkeypatch.setenv("SENDER_PYTHON", sys.executable)
    monkeypatch.setenv("SENDER_PHASE", phase)
    monkeypatch.setenv("WAIT_FOR_SENDER", "1")
    monkeypatch.setenv("VIEWER_EXIT", "3")
    code, output, started = cameras_sh("loopback", cameras_sh.config)
    assert code == 3, output
    assert "stopping camera_streamer" in output
    # The first two are the starts of the sender and the viewer.
    assert started[2:] == stopped
    assert list(cameras_sh.temporary.iterdir()) == []


def test_a_path_that_names_no_config_gets_the_folders_of_that_file_name(
    cameras_sh, tmp_path
):
    """Each view's configs have a folder. A path without it, or with the
    other view's, is answered with where a config of that name is."""
    for folder, name in (
        ("fixed", "zed.yaml"),
        ("stabilized", "zed.yaml"),
        ("fixed", "v4l2.yaml"),
    ):
        config = tmp_path / "televiz/configs" / folder / name
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text("cameras: []\n")

    code, output, started = cameras_sh("run", "configs/zed.yaml")
    assert code == 1 and not started
    assert "config not found: configs/zed.yaml" in output
    assert "configs/fixed/zed.yaml" in output
    assert "configs/stabilized/zed.yaml" in output

    code, output, started = cameras_sh(
        "deploy", "--host", "robot", "--user", "u", "configs/v4l2.yaml"
    )
    assert code == 1 and not started
    assert "configs/fixed/v4l2.yaml" in output
    assert "stabilized" not in output


def test_a_config_received_by_rtp_needs_the_rtp_setup_first(cameras_sh, monkeypatch):
    monkeypatch.setenv("NO_RTP", "1")
    config = cameras_sh.config
    with open(config, "w") as f:
        f.write("source: rtp\ncameras: []\n")
    code, output, started = cameras_sh("run", config)
    assert code == 1, output
    assert "./televiz.sh setup --with-rtp" in output
    assert started == []
