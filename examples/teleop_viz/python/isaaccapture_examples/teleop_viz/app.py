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
from .session import build_config, replay_frame_count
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
    session_frames: int | None = None  # steps one session holds: a replay's length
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
) -> tuple[int, str]:
    """Step sessions into the view and the renderer. Returns (frames, exit reason)."""
    frames = 0
    started: float | None = None
    try:
        with view:
            while True:
                with open_session() as session:
                    if started is None:
                        started = clock()
                    played = 0
                    while played != limits.session_frames:
                        reason = limits.reached(frames, clock() - started)
                        if reason is not None:
                            return frames, reason
                        dt = pacer.wait()
                        frame = view.step(session.step(), dt)
                        renderer.update(frame.scene)
                        frames += 1
                        played += 1
                        status.frame(frames, clock() - started, frame.status)
                reason = limits.reached(frames, clock() - started)
                if reason is not None or not limits.loop:
                    return frames, reason or "eof"
    except KeyboardInterrupt:
        return frames, "interrupt"


def main(argv: list[str], runtime: Runtime | None = None) -> int:
    runtime = runtime or Runtime()
    args = cli.parse(argv)
    try:
        view = cli.build_view(args)
    except MissingPluginError as error:
        cli.usage_error(str(error))
    live = args.replay is None
    try:
        session_frames = None if live else replay_frame_count(args.replay)
    except ValueError as error:
        cli.usage_error(f"--replay: {error}")
    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
    config = build_config(view, record=args.record, replay=args.replay)
    status = StatusLine(args.status, sys.stdout, args.status_every)

    @contextlib.contextmanager
    def open_session() -> Iterator[Any]:
        with contextlib.ExitStack() as stack:
            if live:
                stack.enter_context(runtime.cloudxr(args))
                logger.info("waiting for the headset to connect (Ctrl+C to stop)")
            yield stack.enter_context(runtime.session(config))

    server = runtime.viser_server(args.host, args.port)
    try:
        renderer = ViserView(server)
        view.setup_gui(server)
        status.start(
            view=view.name,
            input=view.input_name if live else None,
            mode="live" if live else "replay",
            headset=False,
            viser_port=args.port,
        )
        frames, reason = run(
            open_session,
            view,
            renderer,
            status,
            Limits(
                frames=args.frames,
                duration=args.duration,
                session_frames=session_frames,
                loop=args.loop,
            ),
            Pacer(args.fps, runtime.clock, runtime.sleep),
            runtime.clock,
        )
    finally:
        server.stop()
    status.exit(frames, reason)
    return 0
