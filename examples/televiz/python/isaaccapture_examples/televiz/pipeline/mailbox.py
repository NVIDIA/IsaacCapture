# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Versioned, latest-wins mailbox, with an optional short history.

Keeps the latest publish, drops the older one and never blocks the
producer. Payloads are immutable dataclasses, so one published reference
is enough; reusing GPU buffers is the producing stage's concern.

The pose feed opts into a short history (``history_size``), read with
``newer_than``: poses are matched to images by exact timestamp, and with
one slot two poses published in quick succession lose the first.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Generic, List, Optional, Tuple, TypeVar

T = TypeVar("T")


class Mailbox(Generic[T]):
    """Thread-safe latest-wins mailbox with an increasing version.

    Producers call :meth:`publish`, which never blocks. Consumers poll
    :meth:`latest` or block on :meth:`wait_newer` with the last version
    they consumed; both return the newest publish only. ``history_size >
    1`` also keeps the last few publishes for :meth:`newer_than`.
    """

    def __init__(self, name: str = "", *, history_size: int = 1) -> None:
        if history_size < 1:
            raise ValueError("history_size must be at least 1")
        self.name = name
        self._cond = threading.Condition()
        self._item: Optional[T] = None
        self._version = 0
        self._history = deque(maxlen=history_size) if history_size > 1 else None

    @property
    def version(self) -> int:
        with self._cond:
            return self._version

    def publish(self, item: T) -> int:
        """Replace the slot content; returns the new version."""
        with self._cond:
            self._item = item
            self._version += 1
            if self._history is not None:
                self._history.append((item, self._version))
            self._cond.notify_all()
            return self._version

    def newer_than(self, version: int) -> List[Tuple[T, int]]:
        """Every kept publish newer than ``version``, oldest first, as
        ``(item, version)``. Never blocks and consumes nothing: each reader
        passes the last version it saw. A burst longer than the history
        loses its oldest."""
        with self._cond:
            if self._history is not None:
                return [(item, v) for item, v in self._history if v > version]
            if self._version > version:
                return [(self._item, self._version)]  # type: ignore[list-item]
            return []

    def latest(self) -> Optional[Tuple[T, int]]:
        """Return ``(item, version)`` of the newest publish, or None if
        nothing was ever published. Never blocks."""
        with self._cond:
            if self._version == 0:
                return None
            return self._item, self._version  # type: ignore[return-value]

    def wait_newer(
        self, version: int, timeout: Optional[float] = None
    ) -> Optional[Tuple[T, int]]:
        """Block until a version newer than ``version`` is available.

        Returns ``(item, version)`` or None on timeout. Pass the version
        last consumed, or 0 for anything. Publishes in between are skipped.
        """
        with self._cond:
            if not self._cond.wait_for(
                lambda: self._version > version, timeout=timeout
            ):
                return None
            return self._item, self._version  # type: ignore[return-value]
