# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The adapter from the Human-1M reader to the SDK's evidence: delivered observation times, no video."""

from __future__ import annotations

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
    ALL_EVIDENCE,
    DELIVERED_TIME_BASIS,
    EVIDENCE_CAMERA_TIMING,
    EVIDENCE_TIMESTAMPS,
    OBSERVATION_STREAM,
    EpisodeData,
)

if TYPE_CHECKING:
    from ...human1m.reader import Episode

#: Changes whenever this adapter's mapping of storage to ``EpisodeData`` changes; part of every cache key.
REVISION = "human1m-2"


@contextmanager
def open_episode(ref: EpisodeRef) -> Iterator[Episode]:
    """The reader's ``Episode`` that ``ref`` froze; the shard is closed on exit.

    ``StaleReference`` when the shard or episode no longer matches the locator; ``EvidenceUnavailable`` when it
    cannot be read."""
    try:
        with reader.open_shard(ref.path) as shard:
            try:
                episode = shard.open_episode(ref.locator)
            except reader.StaleReferenceError as exc:
                raise StaleReference(f"episode {ref.episode_id!r}: {exc}") from exc
            yield episode
    except (reader.ReaderError, OSError) as exc:
        raise EvidenceUnavailable(f"episode cannot be read: {exc}") from exc


def read(ref: EpisodeRef, evidence: frozenset[str] = ALL_EVIDENCE) -> EpisodeData:
    """The episode's evidence of the requested kinds; the others are left empty and are not read.

    Delivered observation times are ``float64`` in row order. Opens no video. Damaged camera timing raises
    ``AcquisitionEvidenceError``, which ends the criterion that asked for it in ``error``."""
    timestamps: dict[str, np.ndarray] = {}
    bases: dict[str, dict[str, Any]] = {}
    timing: dict[str, CameraTiming] = {}
    with open_episode(ref) as episode:
        if EVIDENCE_TIMESTAMPS in evidence:
            times = np.asarray(episode.read(observations=["timestamp"])["timestamp"], dtype=np.float64)
            timestamps, bases = {OBSERVATION_STREAM: times}, {OBSERVATION_STREAM: dict(DELIVERED_TIME_BASIS)}
        if EVIDENCE_CAMERA_TIMING in evidence:
            try:
                timing = dict(episode.camera_timing or {})
            except reader.AcquisitionError as exc:
                raise AcquisitionEvidenceError(f"the acquisition evidence is damaged: {exc}") from exc
    return EpisodeData(ref, timestamps, bases, camera_timing=timing)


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
