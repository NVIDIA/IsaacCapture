# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline: ordered stage lifecycle, health and statistics.

Stages start in construction order, sources first. To stop, every stage is
told at once and then joined in reverse order, all within one time budget.
The stages are wired by passing Mailbox objects to their constructors.
"""

from __future__ import annotations

import logging
import signal
import time
from typing import List, Optional, Sequence

from .stage import Stage, StartBarrier
from .stats import format_report

log = logging.getLogger("isaaccapture.televiz.pipeline.pipeline")


class Pipeline:
    def __init__(self, stages: Sequence[Stage], *, stop_timeout_s: float = 5.0) -> None:
        names = [s.name for s in stages]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate stage names: {names}")
        self.stages: List[Stage] = list(stages)
        #: How long stop() waits for all stages together.
        self.stop_timeout_s = float(stop_timeout_s)
        #: What the last stop() returned; None before any.
        self.last_stop_clean: Optional[bool] = None

    def start(self) -> None:
        try:
            self._start_stages()
        except BaseException:
            # Stop what is already running, so a failed start leaks no
            # thread.
            self.stop()
            raise

    def _start_stages(self) -> None:
        """Launch every stage. The caller stops them if this raises."""
        log.info("starting pipeline: %s", " -> ".join(s.name for s in self.stages))
        # No stage steps until every stage has finished setup(), so a
        # slow setup does not miss the first frames of a replay.
        barrier = StartBarrier(len(self.stages))
        for stage in self.stages:
            stage.start(start_barrier=barrier)

    def stop(self, timeout_s: Optional[float] = None) -> bool:
        """Stop all stages within one time budget (``stop_timeout_s`` unless
        given). Returns False when any stage is wedged; the caller must then
        not destroy native resources that stage may be using.

        Every stage is told first, then they are joined in reverse order
        against one deadline, so a stuck stage costs the budget once and
        the others finish their teardown meanwhile.
        """
        budget = self.stop_timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + budget
        for stage in reversed(self.stages):
            stage.request_stop()
        all_clean = True
        for stage in reversed(self.stages):
            all_clean &= stage.stop(max(0.0, deadline - time.monotonic()))
        self.last_stop_clean = all_clean
        return all_clean

    @property
    def failed_stage(self) -> Optional[Stage]:
        """The first stage that died with an exception, if any."""
        for stage in self.stages:
            if stage.error is not None:
                return stage
        return None

    @property
    def healthy(self) -> bool:
        return all(s.running and s.error is None for s in self.stages)

    def stats_report(self) -> str:
        report = format_report([s.stats for s in self.stages])
        extras = [e for s in self.stages if (e := s.stats_extra())]
        return report + ("\n" + "\n".join(extras) if extras else "")

    def run_until_interrupt(
        self,
        stats_interval_s: Optional[float] = None,
        max_runtime_s: Optional[float] = None,
        stop_event=None,  # a StopFlag, or a threading.Event
        on_shutdown=None,
        main_thread_work=None,
    ) -> bool:
        """Start, watch the stages, and stop on ``stop_event``, Ctrl-C, a
        stage's death or the optional deadline. Returns what stop() returns.

        Whoever owns the process's signals passes a ``StopFlag``
        (pipeline/lifecycle.py) as ``stop_event`` and sets it from its
        handlers. A handler that only sets a flag raises nothing into the
        shutdown, so no signal can cut it short. A ``threading.Event`` does
        for a stop that another thread sets. Without either, Ctrl-C
        arrives as KeyboardInterrupt. ``on_shutdown()`` is called
        once, before any stage is stopped. ``main_thread_work()`` replaces
        the idle pause for work that must run on this thread, such as a
        desktop window; it paces itself and returns False to stop.

        The stages are stopped however the watching ends. If it,
        ``main_thread_work()`` or ``on_shutdown()`` raises, they are stopped
        first and the exception propagates; ``last_stop_clean`` then tells
        whether all of them stopped. So it is when the start fails, except
        that ``on_shutdown()`` is not called.
        """
        asked_to_stop = stop_event.is_set if stop_event is not None else lambda: False
        pause = stop_event.wait if stop_event is not None else time.sleep
        previous_sigint = None
        started = False
        try:
            try:
                self._start_stages()
                started = True
                deadline = (
                    time.monotonic() + max_runtime_s
                    if max_runtime_s is not None
                    else None
                )
                next_stats = (
                    time.monotonic() + stats_interval_s
                    if stats_interval_s is not None
                    else None
                )
                while self.healthy and not asked_to_stop():
                    if deadline is not None and time.monotonic() >= deadline:
                        log.info("max runtime reached, stopping")
                        break
                    if next_stats is not None and time.monotonic() >= next_stats:
                        print(self.stats_report(), flush=True)
                        next_stats += stats_interval_s
                    if main_thread_work is None:
                        pause(0.05)
                    elif not main_thread_work():
                        log.info("window closed, stopping")
                        break
                failed = self.failed_stage
                if failed is not None:
                    log.error("stage %s failed: %s", failed.name, failed.error)
                elif asked_to_stop():
                    log.info("stop requested, stopping pipeline")
            except KeyboardInterrupt:
                if not started:
                    raise
                log.info("interrupted, stopping pipeline")
        finally:
            # However the start or the watching ended: left running, the
            # stages' threads would keep the interpreter from exiting.
            if stop_event is None:
                # Shutdown must survive a second Ctrl-C: raised inside
                # stop(), it would unwind past the caller's cleanup. A
                # caller with a stop_event has nothing to ignore here.
                try:
                    previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
                except ValueError:  # not on the main thread
                    pass
            try:
                # A start that failed is stopped without the callback:
                # no running pipeline is being shut down.
                if started and on_shutdown is not None:
                    on_shutdown()
            finally:
                stopped = self.stop()
                if previous_sigint is not None:
                    signal.signal(signal.SIGINT, previous_sigint)
        return stopped
