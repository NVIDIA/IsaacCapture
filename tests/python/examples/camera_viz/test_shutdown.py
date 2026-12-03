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
    import os
    import sys
    import threading
    import time
    import types

    scenario = sys.argv[1]
    timeout_s = float(os.environ.get("CHILD_STOP_TIMEOUT_S", "0"))
    stop_delay_s = float(os.environ.get("CHILD_STOP_DELAY_S", "0"))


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
                yield types.SimpleNamespace(health_check=lambda: None)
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

    if scenario == "missing_module":
        # As on a host where argus/build.sh never ran.
        sys.modules["isaaccapture_examples.camera_viz.argus"] = None
    elif scenario == "bad_sensor":

        class ArgusCamera:
            def __init__(self, cfg):
                self._ids = cfg.sensor_ids

            def start(self):
                # What the native module raises (std::out_of_range).
                raise IndexError(
                    f"Argus sensor_id {self._ids[0]} is out of range; "
                    "Argus reports 8 camera device(s)"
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
        runner.SOURCE_STOP_TIMEOUT_S = timeout_s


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

        def latest(self):
            return None

        def stop(self):
            event(f"{self.spec.name}.stop")
            if scenario == "stuck" and self.spec.name == "cam_b":
                threading.Event().wait()  # a native stop that never returns
            time.sleep(stop_delay_s)
            event(f"{self.spec.name}.stopped")


    display.make_session = lambda cfg, **kw: Session(
        (kw.get("mode_override") or "xr") == "xr"
    )
    if scenario in ("healthy", "stuck"):
        sources = [Source("cam_a"), Source("cam_b"), Source("cam_c")]
        config.build_local_entries = lambda cfg, is_xr: [
            types.SimpleNamespace(source=s) for s in sources
        ]
    camera_viz._build_display = lambda session, entries, switch: (
        [e.source for e in entries],
        [object() for _ in entries],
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
    sensor_id: {sensor}
    width: 64
    height: 64
"""

# Startup is a few imports; the stuck stop is bounded at CHILD_STOP_TIMEOUT_S.
STOP_TIMEOUT_S = 1.0
DEADLINE_S = 20.0


def _start(tmp_path, scenario, *, mode="xr", sensor=0, env=None):
    child = tmp_path / "child.py"
    child.write_text(CHILD)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(CONFIG.format(sensor=sensor))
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
    return [line[6:] for line in output.splitlines() if line.startswith("EVENT ")]


def _collapse(events):
    """Drop repeats of a stop the source already completed."""
    seen, out = set(), []
    for e in events:
        if e in seen and e.endswith((".stop", ".stopped")):
            continue
        seen.add(e)
        out.append(e)
    return out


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
    assert elapsed < STOP_TIMEOUT_S + 5.0, output
    assert f"camera_viz: stopping (signal {int(signum)})..." in output
    assert (
        f"camera_viz: error: source 'cam_b' did not stop within {STOP_TIMEOUT_S:g}s"
        in output
    )
    events = _events(output)
    # The sources after the stuck one still get stopped; the session is not
    # touched while a stop is still running, the launcher is torn down.
    assert "cam_c.stopped" in events
    assert "session.destroy" not in events
    assert events[-1] == "launcher.exit"


# Recorded from camera_viz before the bounded-stop change: the teardown a
# healthy run does after one Ctrl-C (repeat stops of a stopped source dropped).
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
@pytest.mark.parametrize("stop_delay_s", [0.0, 0.6])
def test_healthy_teardown_is_unchanged(tmp_path, signum, stop_delay_s):
    # A slow but healthy stop (0.6 s each, under a 1 s bound) must not be
    # reported as stuck.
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
    assert _collapse(_events(output)) == HEALTHY_TEARDOWN, output
    assert "did not stop" not in output
    assert output.count("camera_viz: stopping") == 1, output


def test_missing_argus_module_is_one_line_error(tmp_path):
    proc = _start(tmp_path, "missing_module", mode="window")
    code, output = _finish(proc)
    assert code == 1, output
    assert "Traceback" not in output
    assert (
        "camera_viz: error: Argus source requires the native module. Build it with "
        "`examples/camera_viz/python/isaaccapture_examples/camera_viz/argus/build.sh` "
        "on the Jetson."
    ) in output


def test_out_of_range_sensor_is_one_line_error(tmp_path):
    proc = _start(tmp_path, "bad_sensor", mode="xr", sensor=9)
    code, output = _finish(proc)
    assert code == 1, output
    assert "Traceback" not in output
    assert (
        "camera_viz: error: Argus sensor_id 9 is out of range; "
        "Argus reports 8 camera device(s)"
    ) in output
    # The launcher started for XR mode is still torn down.
    assert _events(output)[-2:] == ["launcher.exit", "main.return 1"]
