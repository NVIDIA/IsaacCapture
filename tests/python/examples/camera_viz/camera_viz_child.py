# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runs ``python -m isaaccapture_examples.camera_viz`` with isaaccapture and the
display stubbed: no GPU is touched and no XR runtime is started.

Usage: camera_viz_child.py SCENARIO CONFIG [camera_viz arguments]

SCENARIO is ``sources`` (three stub sources, cam_a / cam_b / cam_c),
``argus`` (the real ArgusSource over a fake native module) or
``argus_restart`` (that ArgusSource alone, without camera_viz: started, read
until it has frames, and stopped, twice). Each step the tests wait on is
printed as an ``EVENT <name>`` line. Environment:

  CHILD_STOP_TIMEOUT_S  replaces runner.SOURCE_STOP_TIMEOUT_S
  CHILD_STOP_DELAY_S    how long each stub source's stop() takes
  CHILD_STUCK           comma-separated sources whose stop() never returns
  CHILD_START_FAIL      the source whose start() raises
  CHILD_HEALTH_FAIL     the launcher health check raises after the first render
  CHILD_RENDER_STUCK    session.render() never returns after the first render
                        (EVENT render.stuck)
  CHILD_ARGUS_FRAMES    the fake Argus camera delivers frames
"""

import os
import runpy
import sys
import threading
import time
import types

# Frames the fake Argus camera delivers before it prints EVENT argus.frames.
FRAMES_BEFORE_EVENT = 3
# How long one stub session.render() takes.
RENDER_PERIOD_S = 0.005

scenario = sys.argv[1]
stop_delay_s = float(os.environ.get("CHILD_STOP_DELAY_S", "0"))
stuck = os.environ.get("CHILD_STUCK", "").split(",")
start_fail = os.environ.get("CHILD_START_FAIL")
render_stuck = bool(os.environ.get("CHILD_RENDER_STUCK"))
argus_frames = bool(os.environ.get("CHILD_ARGUS_FRAMES"))
rendered = threading.Event()


def event(name):
    print(f"EVENT {name}", flush=True)


def health_check():
    # The launcher's check once the CloudXR runtime has died under the run.
    if os.environ.get("CHILD_HEALTH_FAIL") and rendered.is_set():
        raise RuntimeError("CloudXR runtime exited with code -11")


class Launcher:
    @staticmethod
    def add_launcher_arguments(parser):
        parser.add_argument(
            "--no-launch-cloudxr-runtime",
            dest="launch_cloudxr_runtime",
            action="store_false",
        )
        parser.add_argument("--cloudxr-env-config", default=None)

    @staticmethod
    def launch_context(args):
        return LaunchContext()


class LaunchContext:
    """A class, as the real launcher's context is: it exits only when
    __exit__ is called, never when garbage collection drops it."""

    def __enter__(self):
        event("launcher.enter")
        return types.SimpleNamespace(health_check=health_check)

    def __exit__(self, *exc):
        event("launcher.exit")


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


# Only what camera_viz uses on these paths: any other attribute fails.
_module("isaaccapture", __path__=[])
_module("isaaccapture.viz")
_module("isaaccapture.logging_config", set_console_level=lambda level: None)
_module("isaaccapture.cloudxr", CloudXRLauncher=Launcher)


class ArgusCamera:
    """The native Argus camera: every latest() is a new frame, if any."""

    def __init__(self, cfg):
        self._sequence = 0

    def start(self):
        pass

    def latest(self):
        if not argus_frames:
            return None
        self._sequence += 1
        if self._sequence == FRAMES_BEFORE_EVENT:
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


_module(
    "isaaccapture_examples.camera_viz.argus",
    ArgusCamera=ArgusCamera,
    ArgusConfig=types.SimpleNamespace,
)

from isaaccapture_examples.camera_viz import camera_viz, config, display  # noqa: E402
from isaaccapture_examples.camera_viz.pipeline import runner  # noqa: E402

if "CHILD_STOP_TIMEOUT_S" in os.environ:
    runner.SOURCE_STOP_TIMEOUT_S = float(os.environ["CHILD_STOP_TIMEOUT_S"])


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
        elif render_stuck:
            event("render.stuck")
            threading.Event().wait()  # a render that never returns
        time.sleep(RENDER_PERIOD_S)

    def should_close(self):
        return False

    def head_pose_now(self):
        return None

    def destroy(self):
        event("session.destroy")


class Source:
    """A source with a non-daemon producer thread that runs until stop()
    returns, as the synthetic sources' producers do."""

    def __init__(self, name):
        self.spec = types.SimpleNamespace(name=name, width=64, height=64)
        self._stopped = threading.Event()

    def start(self):
        event(f"{self.spec.name}.start")
        if self.spec.name == start_fail:
            raise RuntimeError(f"{self.spec.name} start failed (synthetic)")
        threading.Thread(target=self._stopped.wait, daemon=False).start()

    def latest(self):
        return None

    def stop(self):
        event(f"{self.spec.name}.stop")
        if self.spec.name in stuck:
            threading.Event().wait()  # a native stop that never returns
        time.sleep(stop_delay_s)
        self._stopped.set()
        event(f"{self.spec.name}.stopped")


if scenario == "argus_restart":
    from isaaccapture_examples.camera_viz.sources.argus import ArgusSource

    source = ArgusSource("cam", [0], 64, 64)
    for _ in range(2):
        source.start()
        for _ in range(FRAMES_BEFORE_EVENT):
            source.latest()
        source.stop()
    sys.exit(0)

display.make_session = lambda cfg, **kw: Session(
    (kw.get("mode_override") or "xr") == "xr"
)
if scenario == "sources":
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

sys.argv = ["camera_viz", *sys.argv[2:]]
runpy.run_module("isaaccapture_examples.camera_viz", run_name="__main__")
