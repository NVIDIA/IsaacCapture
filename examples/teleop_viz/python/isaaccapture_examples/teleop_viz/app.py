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
from .render.viser_view import ViserView
from .session import build_config
from .status import StatusLine
from .view import View

logger = logging.getLogger("isaaccapture.examples.teleop_viz.app")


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
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep


@dataclass(frozen=True)
class Limits:
    """When the loop stops by itself. None: that limit is off."""

    frames: int | None = None
    duration: float | None = None  # seconds, counted from the first session's start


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
) -> tuple[int, str]:
    """Step the session into the view and the renderer. Returns (frames, exit reason)."""
    frames = 0
    try:
        with view, open_session() as session:
            started = clock()
            while True:
                if limits.frames is not None and frames >= limits.frames:
                    return frames, "frames"
                if limits.duration is not None and clock() - started >= limits.duration:
                    return frames, "duration"
                dt = pacer.wait()
                frame = view.step(session.step(), dt)
                renderer.update(frame.scene)
                frames += 1
                status.frame(frames, clock() - started, frame.status)
    except KeyboardInterrupt:
        return frames, "interrupt"


def main(argv: list[str], runtime: Runtime | None = None) -> int:
    runtime = runtime or Runtime()
    args = cli.parse(argv)
    try:
        view = cli.build_view(args)
    except MissingPluginError as error:
        cli.usage_error(str(error))
    config = build_config(view)
    status = StatusLine(args.status, sys.stdout, args.status_every)

    @contextlib.contextmanager
    def open_session() -> Iterator[Any]:
        with runtime.cloudxr(args):
            logger.info("waiting for the headset to connect (Ctrl+C to stop)")
            with runtime.session(config) as session:
                yield session

    server = runtime.viser_server(args.host, args.port)
    try:
        renderer = ViserView(server)
        view.setup_gui(server)
        status.start(
            view=view.name,
            input=view.input_name,
            mode="live",
            headset=False,
            viser_port=args.port,
        )
        frames, reason = run(
            open_session,
            view,
            renderer,
            status,
            Limits(frames=args.frames, duration=args.duration),
            Pacer(args.fps, runtime.clock, runtime.sleep),
            runtime.clock,
        )
    finally:
        server.stop()
    status.exit(frames, reason)
    return 0
