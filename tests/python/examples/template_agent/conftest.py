# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The example under test is not installed: its namespace root goes on sys.path.

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

_tests_python = Path(__file__).resolve().parents[2]
if str(_tests_python) not in sys.path:
    sys.path.insert(0, str(_tests_python))

from repo_paths import repo_root  # noqa: E402

_example = str(repo_root() / "examples" / "template_agent" / "python")
sys.path.insert(0, _example)


def pytest_addoption(parser):
    parser.addoption(
        "--camera-streamer",
        metavar="DIR",
        default=None,
        help="A camera streamer checkout; switches on the test against its publishing class.",
    )


@pytest.fixture
def one_command(tmp_path):
    """Run the example's one command with the given options: (exit code, output).

    The output is standard output and standard error together, as a person sees them.
    The command gets a process group of its own, so the programs it started end with it.
    """

    def run(*options, timeout_s=180.0):
        env = dict(os.environ)
        env.pop("ISAACCAPTURE_LOG_SOCKET", None)  # the command leads its own logging
        env["ISAACCAPTURE_LOG_DIR"] = str(tmp_path / "logs")
        paths = filter(None, [_example, env.get("PYTHONPATH")])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        command = [sys.executable, "-m", "isaaccapture_examples.template_agent"]
        pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
        process = subprocess.Popen(
            [*command, *options], env=env, start_new_session=True, **pipes
        )
        try:
            output, _ = process.communicate(timeout=timeout_s)
            return process.returncode, output
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()

    return run
