# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Delivery of findings to the caller's handler on a thread of its own.

Producer and writer threads only enqueue, so a slow or paused handler never delays frame admission or flushing.
Findings reach the handler in the order they were raised.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("isaaccapture.human1m.writer")


class Dispatcher:
    """One delivery thread per shard; absent when the caller gave no handler."""

    def __init__(self, handler: Callable[[Any], None] | None) -> None:
        self._handler = handler
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stopped = False
        if handler is not None:
            self._thread = threading.Thread(target=self._run, name="human1m-findings", daemon=True)
            self._thread.start()

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    def post(self, finding: Any) -> None:
        """Queue ``finding`` and return at once."""
        if self._thread is not None and not self._stopped:
            self._queue.put(finding)

    def drain(self) -> None:
        """Wait until every finding posted so far has been delivered and its handler has returned."""
        if self._thread is not None and not self._stopped and threading.current_thread() is not self._thread:
            self._queue.join()

    def stop(self) -> None:
        """Deliver what is queued, then end the thread."""
        if self._thread is None:
            return
        if threading.current_thread() is not self._thread and not self._stopped:
            self._stopped = True
            self._queue.put(None)
            self._thread.join()

    def _run(self) -> None:
        while True:
            finding = self._queue.get()
            try:
                if finding is None:
                    return
                try:
                    self._handler(finding)
                except BaseException:  # noqa: BLE001 - a handler must not end delivery
                    logger.exception("validation handler raised for %s", getattr(finding, "code", "?"))
            finally:
                self._queue.task_done()
