# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Resolve `isaaccapture_examples.camera_viz` against the in-tree source, and with
# it the codec .so built in place by codec/build.sh.
#
# python/, not python/isaaccapture_examples/: that is a PEP 420 namespace. Do not
# add an __init__.py to make an import work -- it breaks the installed wheel's
# ability to share the namespace.

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

_tests_python = Path(__file__).resolve().parents[2]
if str(_tests_python) not in sys.path:
    sys.path.insert(0, str(_tests_python))

from repo_paths import repo_root  # noqa: E402

sys.path.insert(0, str(repo_root() / "examples" / "camera_viz" / "python"))

CHILD = Path(__file__).with_name("camera_viz_child.py")
CHILD_CONFIG = """\
display:
  controls:
    enabled: false
cameras:
  - name: cam
    type: argus
    sensor_id: 0
    width: 64
    height: 64
"""
# Startup is a few imports; every wait below is far shorter in practice.
CHILD_DEADLINE_S = 20.0
EVENT = "EVENT "


class CameraVizChild:
    """camera_viz_child.py in a subprocess, its output read on a thread so a
    child that goes quiet cannot hold a wait past its deadline."""

    def __init__(self, command, env, cwd):
        self._proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            cwd=cwd,
        )
        self._lines = queue.Queue()
        self.output = ""
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self._proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def send_signal(self, signum):
        self._proc.send_signal(signum)

    def wait_for(self, marker, deadline_s=CHILD_DEADLINE_S):
        """Read output until a line contains *marker*."""
        end = time.monotonic() + deadline_s
        while True:
            try:
                line = self._lines.get(timeout=max(0.0, end - time.monotonic()))
            except queue.Empty:
                self._fail(f"no {marker!r} within {deadline_s}s")
            if line is None:
                self._fail(f"exited before {marker!r}")
            self.output += line
            if marker in line:
                return

    def finish(self, deadline_s=CHILD_DEADLINE_S):
        """Read output until the child exits; return its exit status."""
        try:
            code = self._proc.wait(timeout=deadline_s)
        except subprocess.TimeoutExpired:
            self._fail(f"did not exit within {deadline_s}s")
        while (line := self._lines.get(timeout=deadline_s)) is not None:
            self.output += line
        return code

    def running(self):
        return self._proc.poll() is None

    def kill(self):
        """Kill a child that cannot exit on its own and collect its output."""
        self._proc.kill()
        self._proc.wait()
        while (line := self._lines.get(timeout=CHILD_DEADLINE_S)) is not None:
            self.output += line

    @property
    def lines(self):
        return self.output.splitlines()

    @property
    def events(self):
        return [line[len(EVENT) :] for line in self.lines if line.startswith(EVENT)]

    def _fail(self, problem):
        self._proc.kill()
        self._proc.wait()
        pytest.fail(f"camera_viz {problem}:\n{self.output}")


@pytest.fixture
def camera_viz_child(tmp_path):
    """Start camera_viz_child.py: ``camera_viz_child(scenario, mode=, env=)``."""
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CHILD_CONFIG)

    def start(scenario, *, mode="xr", env=None):
        environ = dict(os.environ)
        environ["PYTHONPATH"] = os.pathsep.join(
            [
                str(repo_root() / "examples/camera_viz/python"),
                environ.get("PYTHONPATH", ""),
            ]
        )
        environ["ISAACCAPTURE_LOGGING"] = "off"
        environ.update(env or {})
        command = [sys.executable, str(CHILD), scenario, str(cfg), "--mode", mode]
        return CameraVizChild(command, environ, tmp_path)

    return start
