# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The adapter from the Human-1M reader to the SDK's evidence: delivered observation times, no video."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ...human1m import reader
from ...human1m.acquisition import CameraTiming
from ..errors import AcquisitionEvidenceError, EvidenceUnavailable, StaleReference
from ..refs import EpisodeRef
from .base import (
    DELIVERED_TIME_BASIS,
    OBSERVATION_STREAM,
    EpisodeData,
)

if TYPE_CHECKING:
    from ...human1m.reader import Episode

#: Changes whenever this adapter's mapping of storage to ``EpisodeData`` changes; part of every cache key.
REVISION = "human1m-3"


class ShardScope:
    """Shards opened once for the evaluations that share them, instead of once per read.

    Simultaneous first users of a shard share one open. ``release`` closes a shard and returns the episodes whose
    references no longer match what is on disk, so a caller never accepts results computed from changed input."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[Path, _Entry] = {}

    def episode(self, ref: EpisodeRef) -> Episode:
        """The reader's ``Episode`` that ``ref`` froze, from this scope's open shard."""
        with self._lock:
            entry = self._entries.setdefault(ref.path, _Entry())
        with entry.lock:
            if entry.shard is None and entry.error is None:
                try:
                    entry.shard = reader.open_shard(ref.path)
                except (reader.ReaderError, OSError) as exc:
                    entry.error = exc
            if entry.error is not None:
                entry.refs[ref.episode_id] = ref  # a shard that vanished since discovery is then found stale
                raise EvidenceUnavailable(f"episode cannot be read: {entry.error}") from entry.error
            episode = _locate(entry.shard, ref)
            entry.refs[ref.episode_id] = ref  # a reference that mismatches at open is reported by its own error
            return episode

    def note(self, ref: EpisodeRef) -> None:
        """Count ``ref`` among the references ``release`` checks, without opening its shard."""
        with self._lock:
            entry = self._entries.setdefault(ref.path, _Entry())
        with entry.lock:
            entry.refs[ref.episode_id] = ref

    def release(self, path: Path) -> dict[str, str]:
        """Close the shard at ``path``; episode id -> why its reference is stale, for the stale ones only."""
        with self._lock:
            entry = self._entries.pop(path, None)
        if entry is None:
            return {}
        with entry.lock:
            if entry.shard is not None:
                entry.shard.close()
            used = list(entry.refs.values())
        return stale_reasons(used) if used else {}

    def release_all(self) -> dict[str, str]:
        """Release every open shard; the stale episodes of all of them."""
        with self._lock:
            paths = list(self._entries)
        stale: dict[str, str] = {}
        for path in paths:
            stale.update(self.release(path))
        return stale


class _Entry:
    """One shard of a scope: its single open, or the error that stopped it, and the references used."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.shard: Any = None
        self.error: Exception | None = None
        self.refs: dict[str, EpisodeRef] = {}


def _locate(shard: Any, ref: EpisodeRef) -> Episode:
    try:
        return shard.open_episode(ref.locator)
    except reader.StaleReferenceError as exc:
        raise StaleReference(f"episode {ref.episode_id!r}: {exc}") from exc
    except (reader.ReaderError, OSError) as exc:
        raise EvidenceUnavailable(f"episode cannot be read: {exc}") from exc


@contextmanager
def open_episode(ref: EpisodeRef, scope: ShardScope | None = None) -> Iterator[Episode]:
    """The reader's ``Episode`` that ``ref`` froze.

    Without a ``scope`` the shard is opened for this call and closed on exit; with one, the scope owns it.
    ``StaleReference`` when the shard or episode no longer matches the locator; ``EvidenceUnavailable`` when it
    cannot be read."""
    try:
        if scope is not None:
            yield scope.episode(ref)
        else:
            with reader.open_shard(ref.path) as shard:
                yield _locate(shard, ref)
    except (reader.ReaderError, OSError) as exc:
        raise EvidenceUnavailable(f"episode cannot be read: {exc}") from exc


def read(
    ref: EpisodeRef, scope: ShardScope | None = None, *, times: bool = True, camera_timing: bool = False
) -> EpisodeData:
    """The episode's evidence: its mock flag, its delivered observation times as ``float64`` in row order unless
    ``times`` is false, and its camera acquisition timing summary only when ``camera_timing`` is true. Opens no
    video. Damaged camera timing raises ``AcquisitionEvidenceError``, which ends the criterion that asked for it
    in ``error``."""
    timestamps: dict[str, np.ndarray] = {}
    bases: dict[str, dict[str, Any]] = {}
    timing: dict[str, CameraTiming] = {}
    with open_episode(ref, scope) as episode:
        if times:
            observed = np.asarray(episode.read(observations=["timestamp"])["timestamp"], dtype=np.float64)
            timestamps, bases = {OBSERVATION_STREAM: observed}, {OBSERVATION_STREAM: dict(DELIVERED_TIME_BASIS)}
        if camera_timing:
            try:
                timing = dict(episode.camera_timing or {})
            except reader.AcquisitionError as exc:
                raise AcquisitionEvidenceError(f"the acquisition evidence is damaged: {exc}") from exc
        mock = episode.shard.recorded_with_mock_data
    return EpisodeData(ref, timestamps, bases, camera_timing=timing, mock_data=mock)


def stale_reasons(refs: list[EpisodeRef]) -> dict[str, str]:
    """Episode id -> why its reference no longer matches the shard on disk, for the stale ones only.

    Each shard is opened once and only its metadata is read."""
    by_path: dict[Path, list[EpisodeRef]] = {}
    for ref in refs:
        by_path.setdefault(ref.path, []).append(ref)
    out: dict[str, str] = {}
    for path, group in by_path.items():
        try:
            with reader.open_shard(path) as shard:
                for ref in group:
                    try:
                        shard.open_episode(ref.locator)
                    except reader.ReaderError as exc:
                        out[ref.episode_id] = str(exc)
        except (reader.ReaderError, OSError) as exc:
            out.update({ref.episode_id: f"episode cannot be read: {exc}" for ref in group})
    return out
