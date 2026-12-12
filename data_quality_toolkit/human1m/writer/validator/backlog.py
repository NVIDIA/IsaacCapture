# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An ordered hand-off from the row writer to the tracking rules with bounded memory.

The row writer never waits for the rules. A bounded number of rows stays in memory; when the rules fall
behind, the rest go to a temporary file in the shard's staging directory and are read back in order, so no
check is dropped and no capture slot is held.
"""

from __future__ import annotations

import collections
import pickle
import tempfile
import threading
from pathlib import Path
from typing import Any

#: Rows kept in memory before the backlog spills to disk.
MEMORY_ROWS = 2048


class Backlog:
    """A first-in, first-out queue with one producer and one consumer."""

    def __init__(self, directory: Path, memory_rows: int | None = None) -> None:
        self._directory = directory
        self._limit = MEMORY_ROWS if memory_rows is None else memory_rows
        self._memory: collections.deque = collections.deque()
        self._spill: Any = None
        self._spilled = 0
        self._cv = threading.Condition()
        self._closed = False
        self.peak = 0

    def __len__(self) -> int:
        return len(self._memory) + self._spilled

    def put(self, item: Any) -> None:
        with self._cv:
            if self._spilled or len(self._memory) >= self._limit:
                self._spill_item(item)
            else:
                self._memory.append(item)
            self.peak = max(self.peak, len(self))
            self._cv.notify()

    def _spill_item(self, item: Any) -> None:
        if self._spill is None:
            self._directory.mkdir(parents=True, exist_ok=True)
            self._spill = tempfile.TemporaryFile(dir=self._directory)  # noqa: SIM115 - closed in close()
            self._write_at = self._read_at = 0
        self._spill.seek(self._write_at)
        pickle.dump(item, self._spill, protocol=pickle.HIGHEST_PROTOCOL)
        self._write_at = self._spill.tell()
        self._spilled += 1

    def get(self) -> Any | None:
        """The next item in order, waiting for one; ``None`` once closed and empty."""
        with self._cv:
            while not self._memory and not self._spilled:
                if self._closed:
                    return None
                self._cv.wait()
            if self._memory:
                return self._memory.popleft()
            self._spill.seek(self._read_at)
            item = pickle.load(self._spill)  # noqa: S301 - our own file, written by this process
            self._read_at = self._spill.tell()
            self._spilled -= 1
            if not self._spilled:
                self._spill.seek(0)
                self._spill.truncate()
                self._write_at = self._read_at = 0
            return item

    def close(self) -> None:
        """No more items; the consumer finishes what is queued."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def release(self) -> None:
        with self._cv:
            if self._spill is not None:
                self._spill.close()
                self._spill = None
