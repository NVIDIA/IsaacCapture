# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Delivery of findings to the caller's handler on a thread of its own.

Producer and writer threads only enqueue, so a slow or paused handler never delays frame admission or flushing.
Findings reach the handler in the order they were raised. Memory is bounded: past ``MEMORY_FINDINGS`` waiting
findings the rest spill to an anonymous temporary file and are read back in order. Spilling writes a file on the
posting thread, which happens only when the handler is thousands of findings behind. A finding that cannot be
queued (the spill write failed) is logged and counted in ``lost``; the waiting calls then return ``False``.
"""

from __future__ import annotations

import logging
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .validator.backlog import Backlog, BacklogLost

logger = logging.getLogger("isaaccapture.human1m.writer")

#: Findings kept in memory while the handler is behind.
MEMORY_FINDINGS = 4096
_STOP = "\0stop"


class Dispatcher:
    """One delivery thread per shard; absent when the caller gave no handler.

    ``idle_stop`` ends the thread once everything posted so far was delivered; a later ``post`` starts a new
    one, so a finding raised after a terminal failure (a failed ``discard``) is still delivered. ``stop`` is
    final."""

    def __init__(self, handler: Callable[[Any], None] | None, memory: int | None = None) -> None:
        self._handler = handler
        self._backlog = Backlog(Path(tempfile.gettempdir()), MEMORY_FINDINGS if memory is None else memory)
        self._cv = threading.Condition()
        self._posted = 0
        self._done = 0
        #: Findings that could not be queued; delivery is incomplete when this is above zero.
        self.lost = 0
        self._thread: threading.Thread | None = None
        self._stopped = False
        self._reopen = False  # the backlog was closed instead of marked; reopen it for the next thread
        if handler is not None:
            self._start()

    def _start(self) -> None:
        if self._reopen:
            self._backlog.reopen()
            self._reopen = False
        self._thread = threading.Thread(target=self._run, name="human1m-findings", daemon=True)
        self._thread.start()

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    def spill_to(self, directory: Path) -> None:
        """Where findings spill when the handler falls behind; the default is the system temporary directory."""
        self._backlog.directory = directory

    def post(self, finding: Any) -> None:
        """Queue ``finding`` and return at once."""
        if self._handler is None:
            return
        with self._cv:
            if self._stopped:
                return
            try:
                self._backlog.put(finding)
            except Exception:  # noqa: BLE001 - a finding that cannot be queued must not break recording
                logger.exception("could not queue a validation finding")
                self.lost += 1
                return
            self._posted += 1
            if self._thread is None:
                self._start()

    def drain(self) -> None:
        """Wait until every finding posted so far has been delivered and its handler has returned."""
        if self._handler is None or threading.current_thread() is self._thread:
            return
        with self._cv:
            target = self._posted
            while self._done < target and not self._stopped:
                self._cv.wait()

    def idle_stop(self) -> None:
        """Deliver what is queued, then end the thread; a later ``post`` starts a new one.

        Call it only when no producer is still raising findings."""
        thread = self._retire()
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def stop(self, wait: bool = True) -> None:
        """Deliver what is queued, then end the thread for good.

        With ``wait=False`` the call returns at once and the thread finishes the queue on its own, so a caller
        that must not block (a refused shard) never waits for a slow handler."""
        if self._handler is None or threading.current_thread() is self._thread:
            return
        with self._cv:
            if self._stopped:
                return
            self._stopped = True
        thread = self._retire()
        if thread is not None and wait:
            thread.join()
        if thread is None or wait:
            self._backlog.release()
        with self._cv:
            self._cv.notify_all()

    def _retire(self) -> threading.Thread | None:
        with self._cv:
            thread, self._thread = self._thread, None
            if thread is not None:
                try:
                    self._backlog.put(_STOP)
                except Exception:  # noqa: BLE001 - the marker could not be queued (a failed spill write)
                    logger.exception("could not queue the delivery stop marker")
                    self._backlog.close()  # the thread still drains what is queued, then ends
                    self._reopen = True
            return thread

    def _run(self) -> None:
        try:
            self._deliver()
        finally:
            if self._stopped:
                self._backlog.release()  # a stop that did not wait leaves the spill file to this thread

    def _deliver(self) -> None:
        while True:
            try:
                finding = self._backlog.get()
            except BacklogLost as gone:
                logger.exception("validation findings could not be read back")
                with self._cv:
                    # Only posted findings are owed a delivery; the stop marker can be among the lost items.
                    lost = min(gone.items, self._posted - self._done)
                    self.lost += lost
                    self._done += lost  # they will never be delivered; drain must not wait for them
                    self._cv.notify_all()
                    if self._thread is not threading.current_thread():
                        return  # retired: the stop marker may be among the lost items
                continue
            if finding is None or (isinstance(finding, str) and finding == _STOP):
                return
            try:
                self._handler(finding)
            except BaseException:  # noqa: BLE001 - a handler must not end delivery
                logger.exception("validation handler raised for %s", getattr(finding, "code", "?"))
            finally:
                with self._cv:
                    self._done += 1
                    self._cv.notify_all()
