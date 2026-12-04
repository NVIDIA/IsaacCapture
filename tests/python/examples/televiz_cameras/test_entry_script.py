# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What cameras.sh starts, with a stand-in for the environment's Python."""

import os
import shutil
import subprocess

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
echo "$*" >> "$STARTED"
"""


@pytest.fixture
def cameras_sh(tmp_path, monkeypatch):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is required")
    folder = tmp_path / "cameras"
    python = folder / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(PYTHON)
    python.chmod(0o755)
    shutil.copyfile(
        repo_root() / "examples/televiz/cameras/cameras.sh", folder / "cameras.sh"
    )
    started = tmp_path / "started.txt"
    started.touch()
    monkeypatch.setenv("STARTED", str(started))
    monkeypatch.delenv("NO_VIEWER", raising=False)
    monkeypatch.delenv("NO_RTP", raising=False)
    config = tmp_path / "list.yaml"
    config.write_text("cameras: []\n")

    def run(*args):
        result = subprocess.run(
            [bash, str(folder / "cameras.sh"), *args],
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
    assert "rerun ./cameras.sh setup without --sender-only" in output
    assert started == []


def test_loopback_starts_the_sender_and_then_televiz(cameras_sh):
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


def test_a_config_received_by_rtp_needs_the_rtp_setup_first(cameras_sh, monkeypatch):
    monkeypatch.setenv("NO_RTP", "1")
    config = cameras_sh.config
    with open(config, "w") as f:
        f.write("source: rtp\ncameras: []\n")
    code, output, started = cameras_sh("run", config)
    assert code == 1, output
    assert "./cameras.sh setup --with-rtp" in output
    assert started == []
