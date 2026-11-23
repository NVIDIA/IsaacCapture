# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The example run as a process on a recording: no headset, no CloudXR."""

import json
import os
import socket
import subprocess
import sys

import pytest

import fixtures
from repo_paths import repo_root

FRAMES = 30


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("recordings") / "hand.mcap"
    return fixtures.write_hand_recording(path, FRAMES)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def replay_args(recording) -> list[str]:
    return [
        "--view",
        "hand",
        "--replay",
        str(recording),
        "--status",
        "json",
        "--fps",
        "0",
        "--host",
        "127.0.0.1",
        "--port",
        str(free_port()),
    ]


def run_python(*args: str) -> subprocess.CompletedProcess:
    example = str(repo_root() / "examples" / "teleop_viz" / "python")
    inherited = os.environ.get("PYTHONPATH")
    # Importing isaaccapture made this process a logging leader. Without these
    # two the child is its own leader, as it is when a user starts it.
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("ISAACCAPTURE_LOG_SOCKET", "ISAACCAPTURE_NATIVE_CAPTURE_FILE")
    }
    env["PYTHONPATH"] = (
        example if not inherited else os.pathsep.join((example, inherited))
    )
    return subprocess.run(
        [sys.executable, *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def test_replay_runs_to_the_end_and_reports_json(recording):
    done = run_python("-m", "isaaccapture_examples.teleop_viz", *replay_args(recording))

    assert done.returncode == 0, done.stderr
    start, *frames, end = [json.loads(line) for line in done.stdout.splitlines()]
    assert start["event"] == "start"
    assert (start["view"], start["mode"], start["headset"]) == ("hand", "replay", False)
    assert [line["event"] for line in frames] == ["frame"]
    assert frames[0]["view"]["hand_left"] == {"active": True, "joints_valid": 26}
    assert end == {"event": "exit", "frames": FRAMES, "reason": "eof"}


def test_replay_loads_no_gpu_or_headset_rendering_module(recording):
    program = (
        "import sys\n"
        "from isaaccapture_examples.teleop_viz.app import main\n"
        "code = main(sys.argv)\n"
        "loaded = [name for name in ('isaaccapture.viz', 'cupy') if name in sys.modules]\n"
        "sys.exit(f'replay imported {loaded}' if loaded else code)\n"
    )

    done = run_python("-c", program, *replay_args(recording))

    assert done.returncode == 0, done.stderr
