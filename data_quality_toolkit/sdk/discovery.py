# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Find the Human-1M episodes under a path, once, before any process runs.

The source is a delivery (a directory of versions or shards) or one shard. Discovery uses ``human1m.reader``: it
reads each shard's metadata, never a data file or an MP4, and freezes every episode as an ``EpisodeRef`` that
carries the reader's own locator. Episodes that share a shard path stay distinct. The result is frozen and
sorted in shard and stored order.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..human1m import reader
from .refs import EpisodeRef

#: The scan's episode record is the SDK's reference to one logical episode.
Episode = EpisodeRef

__all__ = ["Episode", "ScanResult", "safe_name", "scan"]


@dataclass
class ScanResult:
    """Everything a scan found, including what it could not read, so an incomplete scan is never silent."""

    episodes: list[Episode] = field(default_factory=list)
    folders_visited: int = 0
    unreadable: list[dict[str, str]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    #: Shard id -> episode ids in stored order.
    shards: dict[str, list[str]] = field(default_factory=dict)
    #: Every shard directory discovered, including any under the work directory that the scan skipped.
    shard_paths: list[Path] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """Whether every part of the requested tree was readable."""
        return not self.unreadable


def safe_name(episode_id: str) -> str:
    """The id as one directory name, made unique by a hash of the original so two ids never collide."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", episode_id).strip("._") or "episode"
    return f"{cleaned[:60]}-{hashlib.sha256(episode_id.encode('utf-8', 'surrogateescape')).hexdigest()[:8]}"


def _in_work_dir(path: Path, skip: Path | None) -> bool:
    """Whether ``path`` is the resolved work directory or inside it."""
    return skip is not None and (path.resolve() == skip or path.resolve().is_relative_to(skip))


def scan(
    source: Path,
    work_dir: Path | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    version: str | None = None,
) -> ScanResult:
    """Discover the episodes at ``source``: a delivery or one shard.

    ``version`` selects a delivery's version directory (``"latest_complete"`` or a name). ``work_dir`` is skipped
    wherever it appears so a run never ingests its own output. ``on_progress`` is called with
    ``(shards_visited, episodes_found)``. A shard that cannot be read is recorded and the scan carries on."""
    result = ScanResult()
    source = Path(os.path.abspath(source))
    skip = work_dir.resolve() if work_dir is not None else None

    def on_error(path: Path, exc: OSError) -> None:
        # Nothing under the work directory is read, so a problem there says nothing about the delivery.
        if not _in_work_dir(path, skip):
            result.unreadable.append({"path": str(path), "reason": str(exc)})

    try:
        paths = list(reader.discover_shards(source, version, on_error=on_error))
    except (reader.ReaderError, OSError) as exc:
        result.unreadable.append({"path": str(source), "reason": str(exc)})
        return result
    if not paths:
        result.unreadable.append({"path": str(source), "reason": "no Human-1M shard found"})
        return result
    result.shard_paths = list(paths)
    owners: dict[str, list[str]] = {}
    visited: set[Path] = set()
    for path in paths:
        # A symlink to a shard already visited must not register its episodes a second time.
        if _in_work_dir(path, skip) or path.resolve() in visited:
            continue
        visited.add(path.resolve())
        result.folders_visited += 1
        shard_id = path.relative_to(source).as_posix() if path != source else path.name
        try:
            with reader.open_shard(path) as shard:
                frozen = [Episode(locator, shard_id) for locator in shard.episodes()]
        except (reader.ReaderError, OSError) as exc:
            result.unreadable.append({"path": str(path), "reason": str(exc)})
            continue
        result.shards[shard_id] = [e.episode_id for e in frozen]
        for episode in frozen:
            owners.setdefault(episode.episode_id, []).append(str(path))
        result.episodes.extend(frozen)
        if on_progress is not None:
            on_progress(result.folders_visited, len(result.episodes))
    result.conflicts = [
        {"episode_id": episode_id, "paths": paths}
        for episode_id, paths in sorted(owners.items())
        if len(paths) > 1
    ]
    return result
