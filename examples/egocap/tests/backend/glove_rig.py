# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A station for the glove tests: the production CaptureServer with mock acquisition and the scripted stand-in
for the glove maker's calibration worker (tests/capture_server/calibration_fake_worker.py), a real
``CaptureStatusMonitor`` on it, and a ``GloveService`` whose view of the recorder a test sets by hand.

Nothing here is a real glove: the stand-in writes synthetic bytes and names its own steps.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from capture_server import protocol as p
from capture_server.calibration import CalibrationConfig
from capture_server.server import ServerConfig
from egocap_web.capture_status import CaptureStatusMonitor
from egocap_web.config import CaptureStatusConfig
from egocap_web.glove_pairs import pair_for
from egocap_web.glove_service import GloveService
from tests.capture_server.calibration_helpers import Station, install_fake_worker
from tests.support.capture_server import poll_until, start_capture_server, stop_capture_server

GLOVES = (p.PluginType.MANUS,)


def write_pair(folder: Path, operator: str, left: bytes = b"left hand", right: bytes = b"right hand") -> None:
    """Put an operator's two calibration files in the folder, as a calibration or a person would."""
    folder.mkdir(parents=True, exist_ok=True)
    pair = pair_for(operator)
    (folder / pair.left).write_bytes(left)
    (folder / pair.right).write_bytes(right)


class Rig:
    """A monitor and a glove service on a running station, with the recorder's side stood in for."""

    def __init__(
        self,
        station: Station | None,
        *,
        url: str | None = None,
        plugins: tuple[p.PluginType, ...] = GLOVES,
        folder: Path | None | str = "station",
        recordings: Path | None = None,
    ) -> None:
        self.url = url if url is not None else station.url
        #: Why a take forbids a change of capture, as the recorder would say; None when nothing does.
        self.blocked: str | None = None
        self.session_open = False
        self.required = False
        self.rotations = 0
        self.rotation_fails = False
        #: While set to an event that is not set, the recorder does not finish ending its batch.
        self.rotation_held: asyncio.Event | None = None
        #: Seconds added to the clock the service reads, so a test can let time pass.
        self.ahead = 0.0
        self.monitor = CaptureStatusMonitor(
            CaptureStatusConfig(capture_server_url=self.url, plugins=plugins),
            backend_instance_id="b1",
        )
        self.gloves = GloveService(
            monitor=self.monitor,
            plugins=plugins,
            capture_server_url=self.url,
            folder=station.directory if folder == "station" else folder,
            required=lambda: self.required,
            change_blocked=lambda: self.blocked,
            session_open=lambda: self.session_open,
            rotate_batch=self._rotate,
            monotonic=lambda: time.monotonic() + self.ahead,
            recordings=recordings,
        )

    async def _rotate(self) -> None:
        """Stand in for the recorder ending its batch."""
        if self.rotation_fails:
            raise RuntimeError("the batch could not be ended")
        if self.rotation_held is not None:
            await self.rotation_held.wait()
        self.rotations += 1

    async def running(self) -> None:
        """Wait until capture runs."""
        await poll_until(lambda: self.monitor.snapshot().running, timeout_s=10.0)

    async def take(self, operator: str) -> str | None:
        """Ask for a take of an operator as the recorder does: the service is told first, then its gate is
        asked. Returns what holds the take, or None."""
        await self.gloves.before_take(operator)
        return self.gloves.take_gate(operator)

    async def recording(self, operator: str) -> None:
        """Make an operator the one in use by asking for their takes until nothing about the gloves holds
        one, with capture running again: an operator who presses Record until the take starts."""
        held: list[str | None] = ["not asked yet"]

        async def admitted() -> bool:
            held[0] = await self.take(operator)
            return held[0] is None and self.monitor.snapshot().running

        end = time.monotonic() + 15.0
        while not await admitted():
            assert time.monotonic() < end, f"the take is still held: {held[0]}"
            await asyncio.sleep(0.02)

    def files(self) -> tuple[str | None, str | None]:
        """The calibration files the accepted capture session was started with, as CaptureServer echoes them."""
        started = self.monitor.native.started
        plugin = started.effective_config.plugins[0]
        return plugin.left_calibration, plugin.right_calibration

    def session(self) -> str | None:
        """The accepted capture session's id."""
        started = self.monitor.native.started
        return None if started is None else started.session_id

    def calibration(self) -> dict[str, Any]:
        """The guided calibration as the page reads it."""
        return self.gloves.state()["calibration"]

    async def phase(self, *phases: str) -> dict[str, Any]:
        """Wait until the guided calibration is in one of ``phases`` and return it."""
        await poll_until(lambda: self.calibration()["phase"] in phases, timeout_s=15.0)
        return self.calibration()

    async def step(self, token: str) -> dict[str, Any]:
        """Wait until the step with ``token`` is the one waiting for the operator."""

        def waiting() -> bool:
            run = self.calibration()
            return run["phase"] == "awaiting_step" and run["step"] is not None and run["step"]["token"] == token

        await poll_until(waiting, timeout_s=15.0)
        return self.calibration()

    async def through(self, *tokens: str) -> None:
        """Confirm each step in turn, as an operator pressing Ready at every prompt."""
        for token in tokens:
            run = await self.step(token)
            await self.gloves.confirm(run["id"], token)

    async def back(self) -> None:
        """Wait until capture was asked to come back after a calibration, and runs."""
        await poll_until(lambda: self.calibration()["capture_back"], timeout_s=20.0)
        await self.running()

    async def close(self) -> None:
        """End the service's work and the capture attempt."""
        await self.gloves.aclose()
        await self.monitor.stop()


class StationThread:
    """The same station on an event loop of its own in a background thread, for a test that runs the whole
    application under ``TestClient``: the application has its own loop, and the two meet only over the socket.
    """

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: Any,
        port: int,
        *,
        scenario: dict | None = None,
        livekit_streams: tuple = (),
    ) -> None:
        """Start CaptureServer with mock acquisition and the stand-in worker, listening on ``port``."""
        # The stand-in reads its script from the environment, which is set here, on the test's own thread.
        worker, self.log = install_fake_worker(tmp_path, monkeypatch, scenario)
        self.directory = tmp_path / "managed-mcal"
        self.url = f"ws://127.0.0.1:{port}"
        config = ServerConfig(
            calibration=CalibrationConfig(worker_path=worker, directory=self.directory),
            livekit_streams=livekit_streams,
        )
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        try:
            self._running = self._call(start_capture_server(port, config=config))
        except BaseException:
            self._retire()
            raise

    def _call(self, work: Any) -> Any:
        """Run a coroutine on the station's loop and wait for it, bounded."""
        return asyncio.run_coroutine_threadsafe(asyncio.wait_for(work, timeout=20.0), self._loop).result(
            timeout=40.0
        )

    def commands(self) -> list[str]:
        """The command types that reached the stand-in worker, in order."""
        return self.log.read_text().split() if self.log.exists() else []

    def stop(self) -> None:
        """Stop the server through its own close, then the loop and the thread."""
        try:
            self._call(stop_capture_server(self._running))
        finally:
            self._retire()

    def _retire(self) -> None:
        """Stop the loop and join the thread, whatever became of the server."""
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        self._loop.close()
