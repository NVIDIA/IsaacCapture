# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finding the shards of a delivery."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from .errors import ReaderError

#: Directories below a delivery that are searched for shards.
MAX_DEPTH = 4


def _is_shard(path: Path) -> bool:
    return (path / "meta" / "info.json").is_file()


def _search(root: Path, depth: int) -> Iterator[Path]:
    if _is_shard(root):
        yield root
        return
    if depth == 0:
        return
    for child in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith(".partial")):
        yield from _search(child, depth - 1)


def discover_shards(delivery_path: str | Path, version: str | None = None) -> Iterator[Path]:
    """The shard directories of a delivery, in sorted order.

    ``delivery_path`` may itself be a shard. ``version`` selects the delivery's version directory
    (``"latest_complete"`` picks the last version directory that is not a ``.partial`` staging directory and
    holds at least one shard; it is resolved once, here). ``.partial`` staging directories are skipped."""
    root = Path(delivery_path)
    if not root.is_dir():
        raise ReaderError("the delivery path is not a directory", path=root)
    if version is not None:
        if version == "latest_complete":
            candidates = [
                p
                for p in sorted(root.iterdir())
                if p.is_dir() and not p.name.endswith(".partial") and any(_search(p, MAX_DEPTH))
            ]
            if not candidates:
                raise ReaderError("the delivery has no complete version", path=root)
            root = candidates[-1]
        else:
            root = root / version
            if not root.is_dir():
                raise ReaderError(f"the delivery has no version {version!r}", path=delivery_path)
    yield from _search(root, MAX_DEPTH)
