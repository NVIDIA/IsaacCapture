# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An ordered hand-off between threads with bounded memory.

The producer never waits for the consumer. A bounded weight of items stays in memory (a row batch weighs its
rows); when the consumer falls behind, the rest go to an anonymous temporary file and are read back in order.
Spilling does file I/O on the producer's thread, so it happens only when the consumer is far behind; a failed
write raises and queues nothing.
"""

from __future__ import annotations

import collections
import pickle
import tempfile
import threading
from pathlib import Path
from typing import Any

#: Weight (rows or findings) kept in memory before the backlog spills to disk.
MEMORY_ROWS = 2048


class BacklogLost(Exception):
    """The spill file could not be read; ``items`` queued items (the one being read and all after it) are gone."""

    def __init__(self, items: int) -> None:
        super().__init__(f"{items} queued item(s) could not be read back from the spill file")
        self.items = items


class Backlog:
    """A first-in, first-out queue with one producer and one consumer."""

    def __init__(self, directory: Path, memory_rows: int | None = None) -> None:
        self.directory = directory
        self._limit = MEMORY_ROWS if memory_rows is None else memory_rows
        self._memory: collections.deque = collections.deque()
        self._weight = 0
        self._spill: Any = None
        self._spilled = 0
        self._spilled_weight = 0
        self._cv = threading.Condition()
        self._closed = False
        self.peak = 0

    def __len__(self) -> int:
        """Total weight waiting, in memory and on disk."""
        return self._weight + self._spilled_weight

    def put(self, item: Any, weight: int = 1) -> None:
        with self._cv:
            if self._spilled or self._weight >= self._limit:
                self._spill_item(item, weight)  # raises when the disk write fails; nothing was queued
            else:
                self._memory.append((item, weight))
                self._weight += weight
            self.peak = max(self.peak, len(self))
            self._cv.notify()

    def _spill_item(self, item: Any, weight: int) -> None:
        if self._spill is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._spill = tempfile.TemporaryFile(dir=self.directory)  # noqa: SIM115 - closed in release()
            self._write_at = self._read_at = 0
        try:
            self._spill.seek(self._write_at)
            pickle.dump((item, weight), self._spill, protocol=pickle.HIGHEST_PROTOCOL)
            self._write_at = self._spill.tell()
        except BaseException:
            if self._spilled == 0:
                self._detach_spill()  # an empty spill that cannot be written is not worth keeping
            raise
        self._spilled += 1
        self._spilled_weight += weight

    def get(self) -> Any | None:
        """The next item in order, waiting for one; ``None`` once closed and empty.

        Raises ``BacklogLost`` when the spill cannot be read; the backlog then continues with new items."""
        with self._cv:
            while not self._memory and not self._spilled:
                if self._closed:
                    return None
                self._cv.wait()
            if self._memory:
                item, weight = self._memory.popleft()
                self._weight -= weight
                return item
            try:
                self._spill.seek(self._read_at)
                item, weight = pickle.load(self._spill)  # noqa: S301 - our own file, written by this process
                self._read_at = self._spill.tell()
            except Exception as error:  # noqa: BLE001 - the file cannot be trusted any more
                lost = self._spilled
                self._detach_spill()
                raise BacklogLost(lost) from error
            self._spilled -= 1
            self._spilled_weight -= weight
            if not self._spilled:
                try:
                    self._spill.seek(0)
                    self._spill.truncate()
                    self._write_at = self._read_at = 0
                except Exception:  # noqa: BLE001 - nothing is queued on disk; the next spill starts a new file
                    self._detach_spill()
            return item

    def _detach_spill(self) -> None:
        """Drop the spill file after an I/O failure: everything on it is lost, and a later spill starts afresh."""
        spill, self._spill = self._spill, None
        self._spilled = self._spilled_weight = self._write_at = self._read_at = 0
        try:
            if spill is not None:
                spill.close()
        except Exception:  # noqa: BLE001, S110 - best effort
            pass

    def close(self) -> None:
        """No more items; the consumer finishes what is queued."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def reopen(self) -> None:
        """Accept a consumer again after ``close``."""
        with self._cv:
            self._closed = False

    def release(self) -> None:
        with self._cv:
            if self._spill is not None:
                self._spill.close()
                self._spill = None
