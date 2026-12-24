# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entry point and run loop of the viewer."""

import argparse
import contextlib
import logging
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

from isaaccapture.cloudxr import CloudXRLauncher
from isaaccapture.teleop_session_manager import TeleopSession, TeleopSessionConfig

from . import cli
from .inputs.plugins import MissingPluginError
from .render.headset_panel import (
    HeadsetPanel,
    HeadsetUnavailable,
    PanelConfig,
    PanelError,
    cupy_upload,
    load_viz,
)
from .render.panel_image import PANEL_SIZE
from .render.viser_view import ViserView
from .session import Recording, build_config, read_recording
from .status import StatusLine
from .view import View

logger = logging.getLogger("isaaccapture.examples.teleop_viz.app")

_LIVE_FPS = 60.0


def _viser_server(host: str, port: int) -> Any:
    import rich
    import viser

    # stdout carries the status line and nothing else. viser reports on rich's
    # console, some of it from its own thread after stop() returns, so the
    # console moves to stderr for the life of the process.
    rich.reconfigure(stderr=True)
    return viser.ViserServer(host=host, port=port)


@dataclass(frozen=True)
class Runtime:
    """What ``main`` reaches outside this process. Tests swap in stand-ins."""

    session: Callable[[TeleopSessionConfig], AbstractContextManager[Any]] = (
        TeleopSession
    )
    cloudxr: Callable[[argparse.Namespace], AbstractContextManager[Any]] = (
        CloudXRLauncher.launch_context
    )
    viser_server: Callable[[str, int], Any] = _viser_server
    # --headset only: isaaccapture.viz, and the copy of a host array to the GPU.
    viz: Callable[[], Any] = load_viz
    gpu_upload: Callable[[], Callable[[Any], Any]] = cupy_upload
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep


@dataclass(frozen=True)
class Limits:
    """When the loop stops by itself. None: that limit is off."""

    frames: int | None = None
    duration: float | None = None  # seconds, counted from the first session's start
    session_frames: int | None = None  # steps one session holds: a replay's length
    # Seconds a frame stands for, whatever the loop's pace: a replay's recorded
    # period. None: the time since the last frame.
    frame_period: float | None = None
    loop: bool = False  # open a new session when one runs out of steps

    def reached(self, frames: int, elapsed: float) -> str | None:
        """The exit reason once a run-wide limit is hit."""
        if frames == self.frames:
            return "frames"
        if self.duration is not None and elapsed >= self.duration:
            return "duration"
        return None


class Pacer:
    """Holds the loop to a frame rate and measures the time between frames."""

    def __init__(
        self, fps: float, clock: Callable[[], float], sleep: Callable[[float], None]
    ) -> None:
        self._period = 1.0 / fps if fps > 0 else 0.0
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> float:
        """Sleep out the rest of the frame period; return seconds since the last call."""
        now = self._clock()
        if self._last is None:
            self._last = now
            return 0.0
        remaining = self._period - (now - self._last)
        if remaining > 0:
            self._sleep(remaining)
            now = self._clock()
        dt = now - self._last
        self._last = now
        return dt


def run(
    open_session: Callable[[], AbstractContextManager[Any]],
    view: View,
    renderer: ViserView,
    status: StatusLine,
    limits: Limits,
    pacer: Pacer,
    clock: Callable[[], float],
    panel: HeadsetPanel | None = None,
) -> tuple[int, str]:
    """Step sessions into the view and the renderers. Returns (frames, exit reason)."""
    frames = 0
    started: float | None = None
    try:
        while True:
            # The view is entered once per session, so a replay that starts
            # over starts from the view's first state too.
            with open_session() as session, view:
                if started is None:
                    started = clock()
                played = 0
                while played != limits.session_frames:
                    reason = limits.reached(frames, clock() - started)
                    if reason is not None:
                        return frames, reason
                    waited = pacer.wait()
                    dt = waited if limits.frame_period is None else limits.frame_period
                    frame = view.step(session.step(), dt)
                    renderer.update(frame.scene)
                    if panel is not None:
                        panel.show(frame.scene)
                    frames += 1
                    played += 1
                    status.frame(frames, clock() - started, frame.status)
                    if panel is not None and panel.should_close():
                        return frames, "headset_closed"
            reason = limits.reached(frames, clock() - started)
            if reason is not None or not limits.loop:
                return frames, reason or "eof"
    except KeyboardInterrupt:
        return frames, "interrupt"


def _headset_panel(args: argparse.Namespace, runtime: Runtime) -> HeadsetPanel:
    """The panel ``--headset`` asks for, or a usage error naming what is missing."""
    try:
        viz, upload = runtime.viz(), runtime.gpu_upload()
    except HeadsetUnavailable as error:
        cli.usage_error(str(error))
    config = PanelConfig(
        head_locked=args.panel_anchor == "head",
        distance=args.panel_distance,
        width=args.panel_width,
        xr_wait=args.xr_wait,
        size=PANEL_SIZE,
    )
    return HeadsetPanel(config, viz=viz, upload=upload, sleep=runtime.sleep)


def _frame_rate(
    args: argparse.Namespace, recording: Recording | None, panel: HeadsetPanel | None
) -> float:
    """Frames per second the loop is held to. 0: not held."""
    if panel is not None:
        # The panel waits for the headset's next frame, which paces the loop.
        return 0.0
    if args.fps is not None:
        return args.fps
    return _LIVE_FPS if recording is None else 1.0 / recording.period


def main(argv: list[str], runtime: Runtime | None = None) -> int:
    runtime = runtime or Runtime()
    args = cli.parse(argv)
    try:
        view = cli.build_view(args)
    except MissingPluginError as error:
        cli.usage_error(str(error))
    live = args.replay is None
    try:
        recording = None if live else read_recording(args.replay)
    except ValueError as error:
        cli.usage_error(f"--replay: {error}")
    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
    panel = _headset_panel(args, runtime) if args.headset else None
    config = build_config(
        view,
        record=args.record,
        replay=args.replay,
        oxr_session_factory=panel.session_factory if panel else None,
    )
    status = StatusLine(args.status, sys.stdout, args.status_every)

    @contextlib.contextmanager
    def open_session() -> Iterator[Any]:
        with contextlib.ExitStack() as stack:
            if live:
                stack.enter_context(runtime.cloudxr(args))
                logger.info("waiting for the headset to connect (Ctrl+C to stop)")
            if panel is not None:
                # TeleopSession borrows the panel's XR session, so the panel
                # closes after it, and before CloudXR stops.
                stack.callback(panel.destroy)
            yield stack.enter_context(runtime.session(config))

    server = runtime.viser_server(args.host, args.port)
    try:
        renderer = ViserView(server)
        view.setup_gui(server)
        status.start(
            view=view.name,
            input=view.input_name,
            mode="live" if live else "replay",
            headset=args.headset,
            # viser 1.x binds the next free port when the requested one is taken.
            viser_port=server.get_port(),
        )
        frames, reason = run(
            open_session,
            view,
            renderer,
            status,
            Limits(
                frames=args.frames,
                duration=args.duration,
                session_frames=recording and recording.frames,
                frame_period=recording and recording.period,
                loop=args.loop,
            ),
            Pacer(_frame_rate(args, recording, panel), runtime.clock, runtime.sleep),
            runtime.clock,
            panel,
        )
    except PanelError as error:
        print(f"teleop_viz: {error}", file=sys.stderr)
        return 1
    finally:
        server.stop()
    status.exit(frames, reason)
    return 0
