# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage primitives shared by every published product: digests, per-key locks and file verification.

A product is a directory published with one atomic rename. Its manifest lists each file as
``{"path", "bytes", "sha256"}``; a directory whose files do not match its manifest is never a result. Callers own
the policy (what a key means, what to do on a miss); this module owns how files are hashed, verified and locked.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
from collections.abc import Iterator, MutableSet
from pathlib import Path
from typing import Any


def file_digest(path: Path) -> str:
    """SHA-256 of a file's content, read in blocks so a large file is not held in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_entry(root: Path, path: Path) -> dict[str, Any]:
    """The manifest record of one file under ``root``."""
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": file_digest(path)}


def entry_intact(directory: Path, entry: Any, verified: MutableSet[tuple[str, int, int, str]]) -> bool:
    """Whether a listed file exists with its recorded size and digest.

    A digest already verified for the same path, size and modification time is remembered in ``verified`` and
    not recomputed, so a large product is hashed once per process rather than on every lookup.
    """
    try:
        path = directory / entry["path"]
        stat = path.stat()
        if stat.st_size != entry["bytes"]:
            return False
        marker = (str(path), stat.st_size, stat.st_mtime_ns, entry["sha256"])
        if marker in verified:
            return True
        if file_digest(path) != entry["sha256"]:
            return False
    except (OSError, KeyError, TypeError):
        return False
    verified.add(marker)
    return True


def write_json_durably(path: Path, data: Any) -> None:
    """Write JSON and flush it to stable storage, so a published manifest is never a torn write."""
    import json

    with path.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())


@contextlib.contextmanager
def key_lock(locks: Path, key: str) -> Iterator[None]:
    """Hold an exclusive lock for one key, so two publishers of the same product cannot interleave."""
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{key}.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
