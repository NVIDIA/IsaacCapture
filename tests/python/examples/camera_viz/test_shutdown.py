# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""camera_viz.main() shutdown and startup-error paths, run in a subprocess.

The child stubs isaaccapture (no GPU, no XR runtime is ever started) and the
display, so only camera_viz's own signal handling and teardown run for real.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from repo_paths import repo_root

CHILD = textwrap.dedent(
    r"""
    import contextlib
    import functools
    import os
    import sys
    import threading
    import time
    import types

    scenario = sys.argv[1]
    timeout_s = float(os.environ.get("CHILD_STOP_TIMEOUT_S", "0"))
    stop_delay_s = float(os.environ.get("CHILD_STOP_DELAY_S", "0"))
    # Sources whose stop() never returns; the one whose start() raises.
    stuck = os.environ.get("CHILD_STUCK", "cam_b" if scenario == "stuck" else "")
    stuck = stuck.split(",")
    start_fail = os.environ.get("CHILD_START_FAIL")
    argus_frames = bool(os.environ.get("CHILD_ARGUS_FRAMES"))
    # Frames the fake Argus camera delivers before it says so.
    FRAMES_BEFORE_STOP = 3
    rendered = threading.Event()


    def health_check():
        # The launcher's check once the CloudXR runtime has died under the run.
        if os.environ.get("CHILD_HEALTH_FAIL") and rendered.is_set():
            raise RuntimeError("CloudXR runtime exited with code -11")


    def event(name):
        print(f"EVENT {name}", flush=True)


    class _Anything(type):
        def __getattr__(cls, name):
            return type(name, (), {})


    class _Viz(types.ModuleType):
        def __getattr__(self, name):
            return _Anything(name, (), {})


    class _Launcher:
        @staticmethod
        def add_launcher_arguments(parser):
            parser.add_argument(
                "--no-launch-cloudxr-runtime",
                dest="launch_cloudxr_runtime",
                action="store_false",
            )
            parser.add_argument("--cloudxr-env-config", default=None)

        @staticmethod
        @contextlib.contextmanager
        def launch_context(args):
            event("launcher.enter")
            try:
                yield types.SimpleNamespace(health_check=health_check)
            finally:
                event("launcher.exit")


    isaaccapture = types.ModuleType("isaaccapture")
    isaaccapture.__path__ = []
    isaaccapture.viz = _Viz("isaaccapture.viz")
    isaaccapture.logging_config = types.SimpleNamespace(
        set_console_level=lambda level: None
    )
    isaaccapture.cloudxr = types.SimpleNamespace(CloudXRLauncher=_Launcher)
    for name in ("viz", "logging_config", "cloudxr"):
        sys.modules[f"isaaccapture.{name}"] = getattr(isaaccapture, name)
    sys.modules["isaaccapture"] = isaaccapture

    if scenario == "argus":

        class ArgusCamera:
            # The native module: every latest() is a new frame, if any.

            def __init__(self, cfg):
                self._sequence = 0

            def start(self):
                pass

            def latest(self):
                if not argus_frames:
                    return None
                self._sequence += 1
                if self._sequence == FRAMES_BEFORE_STOP:
                    event("argus.frames")
                return types.SimpleNamespace(
                    sequence=self._sequence,
                    left_ptr=0,
                    left_pitch=256,
                    stereo=False,
                    timestamp_ns=0,
                )

            def stop(self):
                event("argus.stop")

        argus = types.ModuleType("isaaccapture_examples.camera_viz.argus")
        argus.ArgusCamera = ArgusCamera
        argus.ArgusConfig = types.SimpleNamespace
        sys.modules[argus.__name__] = argus

    from isaaccapture_examples.camera_viz import camera_viz, config, display
    from isaaccapture_examples.camera_viz.pipeline import runner

    if timeout_s:
        camera_viz.VizRunner = functools.partial(
            runner.VizRunner, source_stop_timeout_s=timeout_s
        )


    class Session:
        def __init__(self, xr):
            self._xr = xr
            self._rendered = False

        def is_xr_mode(self):
            return self._xr

        def render(self):
            if not self._rendered:
                self._rendered = True
                event("render")
                rendered.set()
            time.sleep(0.005)

        def should_close(self):
            return False

        def head_pose_now(self):
            return None

        def destroy(self):
            event("session.destroy")


    class Source:
        def __init__(self, name):
            self.spec = types.SimpleNamespace(name=name, width=64, height=64)

        def start(self):
            event(f"{self.spec.name}.start")
            if self.spec.name == start_fail:
                raise RuntimeError(f"{self.spec.name} start failed (synthetic)")

        def latest(self):
            return None

        def stop(self):
            event(f"{self.spec.name}.stop")
            if self.spec.name in stuck:
                threading.Event().wait()  # a native stop that never returns
            time.sleep(stop_delay_s)
            event(f"{self.spec.name}.stopped")


    display.make_session = lambda cfg, **kw: Session(
        (kw.get("mode_override") or "xr") == "xr"
    )
    if scenario in ("healthy", "stuck", "start_fail"):
        sources = [Source("cam_a"), Source("cam_b"), Source("cam_c")]
        config.build_local_entries = lambda cfg, is_xr: [
            types.SimpleNamespace(source=s) for s in sources
        ]
    camera_viz._build_display = lambda session, entries, switch: (
        [e.source for e in entries],
        [types.SimpleNamespace(submit=lambda *a, **kw: None) for _ in entries],
        [None for _ in entries],
        [{} for _ in entries],
    )

    code = camera_viz.main(sys.argv[2:])
    event(f"main.return {code}")
    sys.exit(code)
    """
)

CONFIG = """\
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

# Startup is a few imports; the stuck stop is bounded at CHILD_STOP_TIMEOUT_S.
STOP_TIMEOUT_S = 1.0
# A healthy source stop that is slow but within STOP_TIMEOUT_S.
SLOW_STOP_S = 0.6
# Interpreter startup and exit on top of the stop bound.
EXIT_SLACK_S = 5.0
DEADLINE_S = 20.0
EVENT = "EVENT "
EXIT_LINE = "camera_viz: error: exiting without finishing teardown"


def _start(tmp_path, scenario, *, mode="xr", env=None):
    child = tmp_path / "child.py"
    child.write_text(CHILD)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CONFIG)
    environ = dict(os.environ)
    environ["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root() / "examples/camera_viz/python"), environ.get("PYTHONPATH", "")]
    )
    environ["ISAACCAPTURE_LOGGING"] = "off"
    environ.update(env or {})
    return subprocess.Popen(
        [sys.executable, str(child), scenario, str(cfg), "--mode", mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=environ,
        cwd=tmp_path,
    )


def _wait_for(proc, marker, deadline_s=DEADLINE_S):
    """Read the child's output until *marker*; return everything read."""
    lines = []
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        if marker in line:
            return "".join(lines)
    proc.kill()
    pytest.fail(f"no {marker!r} from the child:\n{''.join(lines)}")


def _finish(proc, deadline_s=DEADLINE_S):
    try:
        out, _ = proc.communicate(timeout=deadline_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        pytest.fail(f"camera_viz did not exit within {deadline_s}s:\n{out}")
    return proc.returncode, out


def _events(output):
    return [
        line[len(EVENT) :] for line in output.splitlines() if line.startswith(EVENT)
    ]


def _stuck_warning(name):
    return f"source {name!r} did not stop within {STOP_TIMEOUT_S:g}s"


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_stuck_source_stop_exits_bounded_after_one_signal(tmp_path, signum):
    proc = _start(tmp_path, "stuck", env={"CHILD_STOP_TIMEOUT_S": str(STOP_TIMEOUT_S)})
    head = _wait_for(proc, "EVENT render")
    sent = time.monotonic()
    proc.send_signal(signum)
    code, tail = _finish(proc)
    elapsed = time.monotonic() - sent
    output = head + tail

    assert code == 1, output
    assert elapsed < STOP_TIMEOUT_S + EXIT_SLACK_S, output
    assert f"camera_viz: stopping (signal {int(signum)})..." in output
    lines = output.splitlines()
    assert lines.count(_stuck_warning("cam_b")) == 1, output
    assert "did not stop" not in output.replace(_stuck_warning("cam_b"), ""), output
    # No exception was in flight, so nothing but the exit line follows.
    assert "Traceback" not in output, output
    assert lines[-2:] == ["EVENT launcher.exit", EXIT_LINE], output
    events = _events(output)
    # The sources after the stuck one still get stopped; the session is not
    # touched while a stop is still running.
    assert "cam_c.stopped" in events
    assert "session.destroy" not in events


# The teardown a healthy run does after one signal: each source is stopped
# once, in start order, before the session and the launcher.
HEALTHY_TEARDOWN = [
    "launcher.enter",
    "cam_a.start",
    "cam_b.start",
    "cam_c.start",
    "render",
    "cam_a.stop",
    "cam_a.stopped",
    "cam_b.stop",
    "cam_b.stopped",
    "cam_c.stop",
    "cam_c.stopped",
    "session.destroy",
    "launcher.exit",
    "main.return 0",
]


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("stop_delay_s", [0.0, SLOW_STOP_S])
def test_healthy_teardown_stops_each_source_once_and_exits_0(
    tmp_path, signum, stop_delay_s
):
    proc = _start(
        tmp_path,
        "healthy",
        env={
            "CHILD_STOP_TIMEOUT_S": str(STOP_TIMEOUT_S),
            "CHILD_STOP_DELAY_S": str(stop_delay_s),
        },
    )
    head = _wait_for(proc, "EVENT render")
    proc.send_signal(signum)
    code, tail = _finish(proc)
    output = head + tail

    assert code == 0, output
    assert _events(output) == HEALTHY_TEARDOWN, output
    assert "did not stop" not in output
    assert EXIT_LINE not in output
    assert output.count("camera_viz: stopping") == 1, output


@pytest.mark.parametrize("mode", ["xr", "window"])
def test_stuck_start_rollback_exits_bounded_with_the_start_error(tmp_path, mode):
    # cam_b's start() fails; rolling back cam_a, whose stop() never returns.
    proc = _start(
        tmp_path,
        "start_fail",
        mode=mode,
        env={
            "CHILD_STOP_TIMEOUT_S": str(STOP_TIMEOUT_S),
            "CHILD_STUCK": "cam_a",
            "CHILD_START_FAIL": "cam_b",
        },
    )
    head = _wait_for(proc, "EVENT cam_a.stop")
    began = time.monotonic()
    code, tail = _finish(proc)
    elapsed = time.monotonic() - began
    output = head + tail

    assert code == 1, output
    assert elapsed < STOP_TIMEOUT_S + EXIT_SLACK_S, output
    lines = output.splitlines()
    assert lines.count(_stuck_warning("cam_a")) == 1, output
    assert "RuntimeError: cam_b start failed (synthetic)" in lines, output
    assert any("SourcesStuckError" in line for line in lines), output
    assert lines[-1] == EXIT_LINE, output
    events = _events(output)
    assert "cam_c.start" not in events
    assert "session.destroy" not in events
    assert "main.return 1" not in events


def test_every_stuck_source_is_reported_in_rollback_order(tmp_path):
    proc = _start(
        tmp_path,
        "start_fail",
        env={
            "CHILD_STOP_TIMEOUT_S": str(STOP_TIMEOUT_S),
            "CHILD_STUCK": "cam_a,cam_b",
            "CHILD_START_FAIL": "cam_c",
        },
    )
    code, output = _finish(proc)

    assert code == 1, output
    lines = output.splitlines()
    warnings = [line for line in lines if "did not stop" in line]
    assert warnings == [_stuck_warning("cam_b"), _stuck_warning("cam_a")], output
    assert lines.count(EXIT_LINE) == 1, output


def test_error_in_flight_at_stuck_exit_is_printed(tmp_path):
    # The CloudXR runtime dies (health check raises) while a source is stuck:
    # the error must not vanish behind the stuck-source exit.
    proc = _start(
        tmp_path,
        "stuck",
        env={"CHILD_STOP_TIMEOUT_S": str(STOP_TIMEOUT_S), "CHILD_HEALTH_FAIL": "1"},
    )
    code, output = _finish(proc)

    assert code == 1, output
    lines = output.splitlines()
    assert "Traceback (most recent call last):" in lines, output
    assert "RuntimeError: CloudXR runtime exited with code -11" in lines, output
    assert lines.count(_stuck_warning("cam_b")) == 1, output
    assert lines[-1] == EXIT_LINE, output
    assert _events(output)[-1] == "launcher.exit"


def test_repeat_signals_do_not_cut_a_healthy_teardown_short(tmp_path):
    # A second and third Ctrl-C while slow sources stop must neither skip the
    # session / launcher cleanup nor change the exit status.
    proc = _start(
        tmp_path,
        "healthy",
        env={
            "CHILD_STOP_TIMEOUT_S": str(STOP_TIMEOUT_S),
            "CHILD_STOP_DELAY_S": str(SLOW_STOP_S),
        },
    )
    output = _wait_for(proc, "EVENT render")
    proc.send_signal(signal.SIGINT)
    output += _wait_for(proc, "EVENT cam_a.stop")
    proc.send_signal(signal.SIGINT)
    output += _wait_for(proc, "EVENT cam_b.stop")
    proc.send_signal(signal.SIGINT)
    code, tail = _finish(proc)
    output += tail

    assert code == 0, output
    assert _events(output) == HEALTHY_TEARDOWN, output
    assert output.count(f"camera_viz: stopping (signal {int(signal.SIGINT)})...") == 3
    assert "did not stop" not in output


def test_argus_reports_streaming_on_its_first_frame(tmp_path):
    proc = _start(tmp_path, "argus", mode="window", env={"CHILD_ARGUS_FRAMES": "1"})
    head = _wait_for(proc, "EVENT argus.frames")
    proc.send_signal(signal.SIGINT)
    code, tail = _finish(proc)
    lines = (head + tail).splitlines()

    assert code == 0, lines
    notes = [line for line in lines if line.startswith("[argus] ")]
    assert notes == [
        "[argus] opening cam...",
        "[argus] cam started",
        "[argus] cam streaming",
    ], lines


def test_argus_without_frames_reports_started_only(tmp_path):
    proc = _start(tmp_path, "argus", mode="window")
    head = _wait_for(proc, "EVENT render")
    proc.send_signal(signal.SIGINT)
    code, tail = _finish(proc)
    output = head + tail

    assert code == 0, output
    assert "[argus] cam started" in output, output
    assert "streaming" not in output, output
