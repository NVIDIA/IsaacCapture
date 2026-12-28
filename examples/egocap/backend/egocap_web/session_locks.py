# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""One holder at a time for a recorded session's labels.

Two things rewrite or copy the labels of a session (or of a routed group): the end-of-day task correction, which
rewrites the episodes, ``config.yaml`` and the time-aligned copy, and the background aligner, which copies an
episode's labels into that aligned copy. Each takes the session's lock for the whole of its work, so a correction
never lands between the aligner's copy and its publication, and two corrections never interleave.

Taking a lock never waits. A caller that finds it held learns who holds it and decides for itself: the correction
refuses and the operator tries again, the aligner looks again shortly.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

#: The two kinds of holder.
ALIGNER, CORRECTION = "aligner", "correction"


def identity(directory: Path) -> tuple[int, int] | Path:
    """What a directory is locked under: the directory itself, by device and inode, so that two spellings of
    one directory (another letter case on a disk that folds case, a link) are one lock. A directory that is
    not there is locked under its path. It asks the filesystem, so the event loop calls it in a thread."""
    try:
        found = os.stat(directory)
    except OSError:
        return directory
    return (found.st_dev, found.st_ino)


class SessionLocks:
    """Which sessions' labels are held, and by whom. Safe to use from the event loop and from worker threads."""

    def __init__(self) -> None:
        """Nothing is held at first."""
        self._guard = threading.Lock()
        # A session is listed only while it is held, so this never grows with the sessions on disk.
        self._held: dict[tuple[int, int] | Path, str] = {}
        # What each held path was locked under, so that giving it back finds the lock even when the directory
        # was renamed or removed meanwhile.
        self._keys: dict[Path, tuple[int, int] | Path] = {}

    def acquire(self, directory: Path, holder: str, *, key: tuple[int, int] | Path | None = None) -> str | None:
        """Take the lock of ``directory`` for ``holder``. Returns None when taken, else who holds it now.

        ``directory`` is the session or routed group directory. It is locked as the directory it is on the
        disk, however the caller spelled its path. ``key`` is its :func:`identity` when the caller already
        has it: then nothing here asks the filesystem, and the event loop may call this as often as it likes.
        """
        if key is None:
            key = identity(directory)
        with self._guard:
            current = self._held.get(key)
            if current is None:
                self._held[key] = holder
                self._keys[directory] = key
            return current

    def release(self, directory: Path) -> None:
        """Give the lock of ``directory`` back, under the path it was taken with."""
        with self._guard:
            self._held.pop(self._keys.pop(directory, directory), None)
