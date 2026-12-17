# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finding the shards of a delivery."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from pathlib import Path

from .errors import ReaderError

#: Directories below a delivery that are searched for shards.
MAX_DEPTH = 4


def _is_shard(path: Path) -> bool:
    return (path / "meta" / "info.json").is_file()


def _search(root: Path, depth: int, on_error: Callable[[Path, OSError], None] | None = None) -> Iterator[Path]:
    try:
        if _is_shard(root):
            yield root
            return
        if depth == 0:
            return
        children = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith(".partial"))
    except OSError as exc:
        if on_error is None:
            raise
        on_error(root, exc)
        return
    for child in children:
        yield from _search(child, depth - 1, on_error)


def _version_key(name: str) -> tuple:
    """Natural order, so ``v10`` follows ``v2``."""
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in re.split(r"(\d+)", name) if part)


def discover_shards(
    delivery_path: str | Path,
    version: str | None = None,
    on_error: Callable[[Path, OSError], None] | None = None,
) -> Iterator[Path]:
    """The shard directories of a delivery, in sorted order.

    ``delivery_path`` may itself be a shard. ``version`` selects the delivery's version directory
    (``"latest_complete"`` picks the last version directory, in natural order, that is not a ``.partial`` staging
    directory and holds at least one shard; it is resolved once, here). ``.partial`` staging directories are
    skipped. A problem with the path or version raises ``ReaderError`` at the call, not on first iteration.
    A directory that cannot be listed raises ``OSError`` during iteration, unless ``on_error`` is given: it is then
    called with the directory and the error, that subtree is skipped and the other shards are still found. With
    ``"latest_complete"`` candidate versions are probed silently: ``on_error`` hears only of the selected one."""
    root = Path(delivery_path)
    if not root.is_dir() or root.name.endswith(".partial"):
        raise ReaderError("the delivery path is not a directory, or is a .partial staging directory", path=root)
    if version is not None:
        if version == "latest_complete":
            # Probing candidate versions is silent; only the selected version reports to ``on_error``.
            probe = None if on_error is None else lambda *_: None
            candidates = sorted(
                (
                    p
                    for p in root.iterdir()
                    if p.is_dir() and not p.name.endswith(".partial") and any(_search(p, MAX_DEPTH, probe))
                ),
                key=lambda p: _version_key(p.name),
            )
            if not candidates:
                raise ReaderError("the delivery has no complete version", path=root)
            root = candidates[-1]
        else:
            root = root / version
            if not root.is_dir() or root.name.endswith(".partial"):
                raise ReaderError(f"the delivery has no version {version!r}", path=delivery_path)
    return _search(root, MAX_DEPTH, on_error)


def discover_episodes(delivery_path: str | Path, version: str | None = None) -> list:
    """Every episode reference of a delivery, from metadata only.

    Raises ``AmbiguousIdentityError`` when two shards of the delivery hold the same ``episode_id``."""
    from .errors import AmbiguousIdentityError
    from .shard import open_shard

    refs, seen = [], {}
    for path in discover_shards(delivery_path, version):
        with open_shard(path) as shard:
            for ref in shard.episodes():
                if ref.episode_id is not None:
                    if ref.episode_id in seen:
                        raise AmbiguousIdentityError(
                            f"episode_id {ref.episode_id!r} appears in {seen[ref.episode_id]} and {path}",
                            shard=path,
                        )
                    seen[ref.episode_id] = path
                refs.append(ref)
    return refs
