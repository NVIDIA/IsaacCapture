# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage base class: one thread, one step loop, explicit lifecycle.

Subclasses implement :meth:`setup`, :meth:`step` and :meth:`teardown`. A
stage waits on its input mailboxes inside ``step()``, with a short timeout
so stop stays responsive, does its work and publishes to its outputs.

``stop()`` returns False when the thread did not join: a wedged stage. The
application must then not destroy native resources the stage may still be
using, such as the display session.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from typing import Optional

from .stats import StageStats

log = logging.getLogger("isaaccapture.televiz.pipeline.stage")

try:  # GPU pinning is optional: tests run without CUDA.
    import cupy as _cupy
except ImportError:  # pragma: no cover - environment dependent
    _cupy = None


class StartBarrier(threading.Barrier):
    """Where each stage waits after its setup() until every stage is ready.
    A stop request breaks it, and so does a stage that fails."""

    #: Name of the stage whose failure broke the barrier, if one did.
    failed_stage: Optional[str] = None


class Stage:
    """Base class for a pipeline stage running on its own thread."""

    #: Timeout of one step's own wait, which keeps stop() responsive.
    STEP_WAIT_S = 0.1

    #: Set by mark_work_start() and read once per step, to split the
    #: step into wait and work. None counts the whole step as work.
    _t_work = None

    #: When this machine received the frame behind last_timestamp_ns
    #: (StereoFrame.host_recv_ns): the anchor of the age statistic.
    last_host_recv_ns = None

    def stats_extra(self):
        """An extra line under this stage's statistics, or None."""
        return None

    def mark_work_start(self) -> None:
        """Call once per step when the input is in hand and processing
        begins. The time before it is reported as wait."""
        import time as _time

        self._t_work = _time.monotonic()

    def __init__(
        self,
        name: str,
        cuda_device: Optional[int] = None,
        own_cuda_stream: bool = False,
    ) -> None:
        self.name = name
        self.cuda_device = cuda_device
        # A CUDA stream of the stage's own: on the default stream, CuPy
        # work from every stage serializes across threads. A producer must
        # call sync_stream() before publishing GPU buffers, because its
        # consumers run on other streams.
        self.own_cuda_stream = own_cuda_stream
        self.cuda_stream = None
        self.stats = StageStats(name)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_barrier = None
        self._error: Optional[BaseException] = None
        #: A subclass sets this in step() to the timestamp_ns of what it
        #: processed, for the statistics.
        self.last_timestamp_ns: Optional[int] = None

    # -- subclass API ---------------------------------------------------

    def setup(self) -> None:
        """Called once on the stage thread before the first step."""

    def step(self) -> bool:
        """One unit of work. Return True when work was done, which records
        a statistics sample, and False for an idle poll. Must return within
        about STEP_WAIT_S so stop() stays responsive."""
        raise NotImplementedError

    def teardown(self) -> None:
        """Called once on the stage thread after the loop exits, also on
        an error. Release the stage's resources here."""

    # -- lifecycle -------------------------------------------------------

    def start(self, start_barrier: Optional[StartBarrier] = None) -> None:
        """Launch the stage thread. With ``start_barrier``, shared by all
        stages, the loop begins only once every stage's setup() has
        finished, so a slow setup downstream does not miss the first
        frames of a replay."""
        if self._thread is not None:
            raise RuntimeError(f"stage {self.name} already started")
        self._start_barrier = start_barrier
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"stage:{self.name}", daemon=False
        )
        try:
            self._thread.start()
        except BaseException:
            self._thread = None  # never launched: stop() has nothing to join
            raise

    def request_stop(self) -> None:
        """Tell the loop to exit, without waiting for it. The stage finishes
        its current step and runs its teardown on its own thread."""
        self._stop_event.set()
        if self._start_barrier is not None:
            # A stage parked on the start barrier cannot see the stop
            # event, so break the barrier.
            self._start_barrier.abort()

    def stop(self, timeout: float = 5.0) -> bool:
        """Signal the loop to exit and join it. Returns False when the
        thread is still alive after ``timeout``."""
        self.request_stop()
        if self._thread is None:
            return True
        self._thread.join(timeout)
        wedged = self._thread.is_alive()
        if wedged:
            log.error(
                "stage %s failed to stop within %.1fs (wedged)", self.name, timeout
            )
        return not wedged

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def error(self) -> Optional[BaseException]:
        """Exception that killed the stage loop, if any."""
        return self._error

    def sync_stream(self) -> None:
        """Complete this stage's GPU work; call before publishing buffers."""
        if self.cuda_stream is not None:
            self.cuda_stream.synchronize()

    # -- internals --------------------------------------------------------

    def _run(self) -> None:
        try:
            if self.cuda_device is not None:
                if _cupy is None:
                    raise RuntimeError(
                        f"stage {self.name}: cuda_device={self.cuda_device} "
                        "requested but cupy is not installed"
                    )
                # Pin this thread to its GPU for all its CUDA work.
                _cupy.cuda.Device(self.cuda_device).use()
            if self.own_cuda_stream and _cupy is not None:
                self.cuda_stream = _cupy.cuda.Stream(non_blocking=True)
            self.setup()
            if self._start_barrier is not None:
                log.info("stage %s ready — waiting for the others", self.name)
                try:
                    self._start_barrier.wait()
                except threading.BrokenBarrierError:
                    # The start was called off, by a stop request unless a
                    # stage failed. Neither is this stage's error.
                    failed = self._start_barrier.failed_stage
                    log.info(
                        "stage %s: start aborted (%s)",
                        self.name,
                        f"stage {failed} failed" if failed else "stop requested",
                    )
                    return
            import contextlib

            while not self._stop_event.is_set():
                t_in = time.monotonic()
                self._t_work = None
                stream_ctx = self.cuda_stream
                with stream_ctx if stream_ctx is not None else contextlib.nullcontext():
                    productive = self.step()
                if productive:
                    self.stats.record(
                        t_in,
                        time.monotonic(),
                        self.last_timestamp_ns,
                        t_work=self._t_work,
                        host_recv_ns=self.last_host_recv_ns,
                    )
        except BaseException as exc:  # noqa: BLE001 - report, don't swallow silently
            self._error = exc
            if self._start_barrier is not None:
                # Never leave the other stages parked on the barrier, and
                # tell them whose failure broke it.
                self._start_barrier.failed_stage = self.name
                self._start_barrier.abort()
            log.error("stage %s died: %s\n%s", self.name, exc, traceback.format_exc())
        finally:
            try:
                self.teardown()
            except BaseException as exc:  # noqa: BLE001
                log.exception("stage %s teardown failed", self.name)
                if self._error is None:
                    self._error = exc
