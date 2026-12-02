# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The launcher's own ``main()`` and ``leave()`` run as a real process, its children real processes in sessions
of their own: a whole start with the Orin's chain, ended at moments a test places exactly.

Every program the launcher starts is a stand-in that does nothing but be there: listen where the launcher waits
for it, and leave on the polite signal. What is changed for the run is where things are (a run directory the
test knows, free ports, a frontend that is "built") and the two commands the launcher builds for itself. The stop
is the launcher's own. Each child's process number is written down as the launcher creates it, so a test knows
of a child also where the launcher lost track of it.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

EGOCAP = Path(__file__).resolve().parents[2]

#: A child of the launcher: there until the polite signal. It listens on its port, where it is given one, and
#: the receiver makes the socket's name the launcher waits for.
CHILD = """
import os, signal, socket, sys, time
name = sys.argv[1]
signal.signal(signal.SIGINT, lambda *_: os._exit(0))
port = os.environ.get("PORT_" + name.replace("-", "_"))
listener = socket.create_server(("127.0.0.1", int(port))) if port else None
if name == "receiver":
    config = sys.argv[sys.argv.index("--config") + 1]
    open(os.path.join(os.path.dirname(config), "camera_receiver.sock"), "w").close()
while True:
    time.sleep(0.05)
"""

#: The sender's deploy tool: ``run`` becomes the sender child; every other command succeeds at once.
DEPLOY = """
import os, sys
if sys.argv[2] == "run":
    os.execv(sys.executable, [sys.executable, os.environ["CHILD"], "sender"])
print("deploy tool stand-in:", sys.argv[2], flush=True)
"""

#: The timesync tool: the two helpers the launcher imports, and its commands; ``follow`` becomes the follower.
TIMESYNC = """
import os, sys


def lan_address_toward(host):
    return "192.0.2.1"


def reference_id_for(host):
    return "C000020A"


if __name__ == "__main__":
    if sys.argv[1] == "follow":
        os.execv(sys.executable, [sys.executable, os.environ["CHILD"], "timesync-follower"])
    print("timesync stand-in:", sys.argv[1], flush=True)
"""

#: Runs the launcher as its ``__main__`` block does. A test may have a signal sent at the instant one child's
#: creation returns (SIGNAL_AT), or inside a finalizer (SIGNAL_IN_FINALIZER), or an error raised where a child
#: would start (RAISE_AT).
DRIVER = """
import os, signal, subprocess, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import start_system as ss

work = Path(os.environ["WORK"])
ss.tempfile.mkdtemp = lambda **_: str(work / "run")
ss.FRONTEND_INDEX = work / "index.html"
for constant in ("CAPTURE_SERVER_PORT", "LIVEKIT_PORT", "LIVEKIT_RTC_TCP_PORT", "LIVEKIT_RTC_UDP_PORT"):
    setattr(ss, constant, int(os.environ[constant]))
starting = [None]
real_start = ss.Stack.start


def start(self, name, command, *, grace_s=ss.DEFAULT_GRACE_S, **options):
    if os.environ.get("RAISE_AT") == name:
        raise RuntimeError(f"injected failure where {name} would start")
    if name in ("capture-server", "backend"):
        command = [sys.executable, os.environ["CHILD"], name]
    starting[0] = name
    return real_start(self, name, command, grace_s=min(grace_s, 2.0), **options)


ss.Stack.start = start
RealPopen = subprocess.Popen


class Popen(RealPopen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        name = starting[0]
        if name is not None and kwargs.get("start_new_session") and kwargs.get("stdout") not in (None, -1):
            starting[0] = None
            (work / "created" / name).write_text(str(self.pid))
            if os.environ.get("SIGNAL_AT") == name:
                os.kill(os.getpid(), signal.SIGINT)
                # The handler runs before the next line of Python: the child exists and is not yet registered.


subprocess.Popen = Popen
if os.environ.get("SIGNAL_IN_FINALIZER"):
    real_del = RealPopen.__del__

    def __del__(self, *args, **kwargs):
        if isinstance(self.args, list) and "deploy" in self.args and os.environ.pop("SIGNAL_IN_FINALIZER", None):
            os.kill(os.getpid(), signal.SIGINT)
            # Inside a finalizer: what the handler raises here is printed by the interpreter and dropped.
        return real_del(self, *args, **kwargs)

    RealPopen.__del__ = __del__
ss.leave(ss.main(sys.argv[2:]))
"""

CHILDREN = ["sender", "livekit", "capture-server", "backend", "receiver", "bridge", "timesync-follower"]


def _free_ports(kinds: str) -> list[int]:
    """A port nobody holds for each letter of ``kinds`` (t for TCP, u for UDP), all held until all are found."""
    held = []
    for kind in kinds:
        held.append(socket.socket(socket.AF_INET, socket.SOCK_STREAM if kind == "t" else socket.SOCK_DGRAM))
        held[-1].bind(("127.0.0.1", 0))
    ports = [one.getsockname()[1] for one in held]
    for one in held:
        one.close()
    return ports


def _alive(pid: int) -> bool:
    """Whether a process is there and is not merely waiting to be collected."""
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


class Launched:
    """One run of the launcher in a directory of its own."""

    def __init__(self, work: Path) -> None:
        self.work = work
        self.log = work / "run" / "launcher.log"
        self.process: subprocess.Popen | None = None
        for name, text in (("child.py", CHILD), ("deploy.py", DEPLOY), ("ts.py", TIMESYNC), ("driver.py", DRIVER)):
            (work / name).write_text(text)
        for name in ("livekit", "bridge"):
            (work / f"{name}.sh").write_text(f"#!/bin/sh\nexec {sys.executable} {work / 'child.py'} {name}\n")
            (work / f"{name}.sh").chmod(0o755)
        for made in ("run", "created", "calibration"):
            (work / made).mkdir()
        (work / "index.html").write_text("")
        (work / "station.yaml").write_text("stations:\n  one:\n    video_sources: []\n")

    def start(self, *, closed_output: bool = False, **settings: str) -> None:
        """Start the launcher with the Orin's chain. ``settings`` go to the driver in its environment."""
        backend, capture, livekit, rtc_tcp, rtc_udp, chrony = _free_ports("ttttuu")
        env = {key: value for key, value in os.environ.items() if not key.startswith("EGOCAP_")}
        env |= {
            "PYTHONPATH": os.pathsep.join(
                str(EGOCAP / sub) for sub in ("recording", "backend", "capture_server", ".")
            ),
            "WORK": str(self.work),
            "CHILD": str(self.work / "child.py"),
            "EGOCAP_CALIBRATION_DIR": str(self.work / "calibration"),
            # The launcher reads the saved camera roles at every start: this run's own, never this checkout's.
            "EGOCAP_OPERATOR_SETTINGS_FILE": str(self.work / "settings" / "operator_settings.json"),
            # The 3D view is the real backend's; the stand-in has none, so its port is not this run's to need.
            "EGOCAP_VISER_ENABLED": "0",
            "CAPTURE_SERVER_PORT": str(capture),
            "LIVEKIT_PORT": str(livekit),
            "LIVEKIT_RTC_TCP_PORT": str(rtc_tcp),
            "LIVEKIT_RTC_UDP_PORT": str(rtc_udp),
            "PORT_capture_server": str(capture),
            "PORT_livekit": str(livekit),
            "PORT_backend": str(backend),
            **settings,
        }
        argv = [sys.executable, str(self.work / "driver.py"), str(EGOCAP / "tools")]
        argv += ["--orin", "user@192.0.2.10", "--deploy-script", str(self.work / "deploy.py")]
        argv += ["--bridge", str(self.work / "bridge.sh"), "--livekit-server", str(self.work / "livekit.sh")]
        argv += ["--receiver", f"{sys.executable} {self.work / 'child.py'} receiver"]
        argv += ["--timesync-tool", str(self.work / "ts.py"), "--station-config", str(self.work / "station.yaml")]
        argv += ["--backend-port", str(backend), "--chrony-cmd-port", str(chrony), "--no-rectify"]
        if closed_output:
            # Closed before the interpreter starts, which then has no output streams at all.
            argv = ["/bin/sh", "-c", 'exec "$@" >&- 2>&-', "sh", *argv]
            self.process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL)
        else:
            out = (self.work / "output.txt").open("w")
            self.process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out)

    def said(self) -> str:
        """What the launcher's own log holds so far."""
        return self.log.read_text() if self.log.exists() else ""

    def wait_until_up(self) -> None:
        """Until the launcher has said the stack is up and has started the last child of the start."""
        deadline = time.monotonic() + 60
        while "Ctrl-C stops everything." not in self.said() or "timesync-follower" not in self.created():
            assert self.process.poll() is None, f"the launcher ended during the start:\n{self.said()}"
            assert time.monotonic() < deadline, f"the stack never came up:\n{self.said()}"
            time.sleep(0.05)

    def created(self) -> dict[str, int]:
        """Every child the launcher created, by name, with its process number."""
        return {made.name: int(made.read_text()) for made in (self.work / "created").iterdir() if made.read_text()}

    def left_alive(self) -> list[str]:
        """The children still alive, given a moment for what was killed to be collected."""
        deadline = time.monotonic() + 5
        while True:
            alive = sorted(name for name, pid in self.created().items() if _alive(pid))
            if not alive or time.monotonic() >= deadline:
                return alive
            time.sleep(0.05)

    def end(self) -> None:
        """Whatever a test left running is ended, the launcher first."""
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
        if self.process is not None:
            self.process.wait()
        for pid in self.created().values():
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


@pytest.fixture
def launched(tmp_path: Path):
    run = Launched(tmp_path)
    yield run
    run.end()


@pytest.mark.parametrize("child", CHILDREN)
def test_a_stop_request_at_the_instant_a_child_is_created_stops_that_child_with_the_rest(launched, child):
    launched.start(SIGNAL_AT=child)
    assert launched.process.wait(timeout=90) == 0, launched.said()
    # The child whose creation the request landed in was created, and is gone with every one before it.
    assert child in launched.created()
    assert launched.left_alive() == []
    said = launched.said()
    assert "every program this run started has stopped" in said and "the Orin sender is stopped" in said


def test_a_stop_request_lost_in_a_finalizer_is_asked_again_by_the_next_ctrl_c(launched):
    launched.start(SIGNAL_IN_FINALIZER="1")
    launched.wait_until_up()
    # The first request was raised where the interpreter drops what is raised, and stopped nothing.
    assert sorted(launched.created()) == sorted(CHILDREN) and launched.process.poll() is None
    time.sleep(1.2)
    launched.process.send_signal(signal.SIGINT)
    assert launched.process.wait(timeout=60) == 0, launched.said()
    assert launched.left_alive() == []
    assert "every program this run started has stopped" in launched.said()


def test_two_stop_requests_at_one_instant_are_one_request(launched):
    launched.start()
    launched.wait_until_up()
    # A terminal's Ctrl-C and the copy a wrapper passes on.
    launched.process.send_signal(signal.SIGINT)
    launched.process.send_signal(signal.SIGINT)
    assert launched.process.wait(timeout=60) == 0, launched.said()
    assert launched.left_alive() == []


def test_started_with_its_output_closed_the_launcher_runs_and_stops_as_with_a_terminal(launched):
    launched.start(closed_output=True)
    launched.wait_until_up()
    launched.process.send_signal(signal.SIGINT)
    assert launched.process.wait(timeout=60) == 0, launched.said()
    assert launched.left_alive() == []
    # With nowhere to print, its own log still holds the run from its first line to its last.
    said = launched.said()
    assert said.startswith("launcher log: ") and "every program this run started has stopped" in said


def test_an_unexpected_error_is_in_the_launchers_log_with_its_traceback_and_everything_is_stopped(launched):
    launched.start(RAISE_AT="receiver")
    assert launched.process.wait(timeout=90) == 1, launched.said()
    assert launched.left_alive() == []
    said = launched.said()
    assert "Traceback (most recent call last)" in said
    assert "RuntimeError: injected failure where receiver would start" in said
    # Shown once on the terminal too, as any error that ends a program is.
    assert (launched.work / "output.txt").read_text().count("RuntimeError: injected failure") == 1
