# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The durable record of one run: frozen manifest, append-only event log, summary and the run lock.

``WORK/runs/RUN_ID/`` holds ``run.json`` (the frozen plan inputs), ``events.jsonl`` (one JSON record per line,
only ever appended) and ``summary.json`` (derived, replaced atomically). A single coordinator owns the directory
through an exclusive lock for as long as it runs.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

RUN_MANIFEST = "run.json"
EVENT_LOG = "events.jsonl"
SUMMARY = "summary.json"
LOCK = "run.lock"

#: Outcomes a job can end with; anything else in the log is an attempt that never finished.
TERMINAL_OUTCOMES = ("produced", "reused", "unavailable", "failed")


class RunLockedError(RuntimeError):
    """Another coordinator already owns this run."""


def run_dir(work_dir: Path, run_id: str) -> Path:
    """The directory of one run."""
    return work_dir / "runs" / run_id


def write_json_atomic(path: Path, data: Any) -> None:
    """Replace ``path`` with ``data`` as JSON in one rename: a reader sees the old file or the new, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@contextlib.contextmanager
def run_lock(directory: Path) -> Iterator[None]:
    """Hold the run's exclusive lock; raises ``RunLockedError`` at once if another process has it."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / LOCK).open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RunLockedError(f"run {directory.name} is already in progress") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class EventLog:
    """The append-only record of a run's job attempts."""

    def __init__(self, path: Path) -> None:
        """Open ``path`` for appending, first dropping a truncated final record left by an interruption."""
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._truncate_partial_tail()
        self._handle = path.open("a")

    def _truncate_partial_tail(self) -> None:
        """Cut the file back to its last complete line, so an appended record never joins a torn one."""
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        keep = data.rfind(b"\n") + 1
        if keep != len(data):
            with self.path.open("r+b") as handle:
                handle.truncate(keep)

    def append(self, record: dict[str, Any]) -> None:
        """Write one record durably before returning."""
        self._handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        """Release the file."""
        self._handle.close()


def read_events(path: Path) -> list[dict[str, Any]]:
    """Every complete, parseable record of a log, in order; a torn or unreadable line is skipped."""
    if not path.exists():
        return []
    records = []
    for line in path.read_bytes().split(b"\n"):
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records
