# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The camera timing summary of a live Human-1M take.

A take that asked for it counts each camera's samples and keeps the capture time of the first and the last as they
arrived, before alignment and before any lag correction. The request lives in an optional ``camera_timing`` block
of the container's identity record, written when the take is admitted. At seal the summary is written into the
shard, read back and held to the rows the take recorded, and only then does the block gain the SHA-256 of the
file. :func:`verify` holds the shard to that record before it is renamed and when a finished rename is retried.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from egocap.recording.episode_layout import write_json_atomic

from .human1m_fields import Human1MError

if TYPE_CHECKING:
    from data_quality_toolkit.human1m.acquisition import CameraTiming

#: The identity record's key for the request and, once the summary is written, the digest of its file.
BLOCK = "camera_timing"
#: A camera the provider says nothing about has no verified capture clock.
UNVERIFIED = ("unavailable", "unknown_clock")


@dataclass
class _Seen:
    count: int = 0
    first: float | None = None
    last: float | None = None


class CameraTimingAccumulator:
    """Count, first and last capture time of each camera's samples, with no sample retained."""

    def __init__(self, sources: Iterable[str]) -> None:
        self._seen = {name: _Seen() for name in sources}

    def add(self, source: str, capture_time: float) -> None:
        """Note one accepted sample of ``source``."""
        seen = self._seen[source]
        if seen.count == 0:
            seen.first = capture_time
        seen.count += 1
        seen.last = capture_time

    def counts(self) -> dict[str, int]:
        """Samples noted per camera."""
        return {name: seen.count for name, seen in self._seen.items()}

    def rows(self, episode_id: str, basis: Mapping[str, tuple[str, str | None]]) -> list[CameraTiming]:
        """The summary rows of the take. A camera whose capture time is not qualified, or whose first or last
        time is not a finite number, carries no endpoints and says why."""
        from data_quality_toolkit.human1m.acquisition import UNAVAILABLE, CameraTiming

        out = []
        for name, seen in self._seen.items():
            kind, reason = basis.get(name, UNVERIFIED)
            first, last = seen.first, seen.last
            if kind != UNAVAILABLE and seen.count and not (_finite(first) and _finite(last)):
                kind, reason = UNAVAILABLE, "invalid_endpoint"
            if kind == UNAVAILABLE or not seen.count:
                first = last = None
            out.append(CameraTiming(episode_id, name, seen.count, first, last, kind, reason))
        return out


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _identity(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        raise Human1MError("the take's identity record is missing or unreadable")
    return data


def _summary_path() -> str:
    from data_quality_toolkit.human1m.acquisition import CAMERA_TIMING_PATH

    return CAMERA_TIMING_PATH


def published(identity: Path, shard: Path) -> None:
    """Raise unless a published shard still holds the summary its take recorded; the file is not decoded again."""
    if not identity.exists():
        return
    block = _identity(identity).get(BLOCK)
    if isinstance(block, dict) and block.get("sha256") and not (shard / _summary_path()).is_file():
        raise Human1MError("the published shard lost its camera timing")


def seal(identity: Path, shard: Path, rows: list[CameraTiming]) -> None:
    """Write the summary into ``shard``, hold the file to ``rows``, then record the digest of the file."""
    from data_quality_toolkit.human1m.acquisition import (
        CAMERA_TIMING_PATH,
        AcquisitionFormatError,
        read_camera_timing,
        write_camera_timing,
    )

    path = shard / CAMERA_TIMING_PATH
    try:
        write_camera_timing(shard, rows)
        written = read_camera_timing(path) if rows else []
    except (AcquisitionFormatError, OSError) as exc:
        raise Human1MError(f"the camera timing could not be written: {exc}") from exc
    if written != sorted(rows, key=lambda r: r.key):
        raise Human1MError("the camera timing read back differs from what the take recorded")
    block = {"requested": True, "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if rows else None}
    write_json_atomic(identity, {**_identity(identity), BLOCK: block})


def verify(identity: Path, shard: Path, episode_id: str) -> None:
    """Raise :class:`Human1MError` unless the shard's camera timing is exactly what the take recorded.

    A take that never asked for it has no block and no summary. A request that was not completed, a summary
    the record does not describe, and a summary of another episode all fail. Nothing is checked once cleanup
    has removed the identity record: the check ran before that.
    """
    if not identity.exists():
        return
    identity_record = _identity(identity)
    block = identity_record.get(BLOCK)
    if block is None and BLOCK in identity_record:
        raise Human1MError("the camera timing record of the take is malformed")
    if block is None:
        # The optional toolkit is only imported when the shard holds extensions at all.
        if (shard / "extensions").exists() and (shard / _summary_path()).exists():
            raise Human1MError("the shard has camera timing but the take holds no record of asking for it")
        return
    if not isinstance(block, dict) or block.get("requested") is not True:
        raise Human1MError("the camera timing record of the take is malformed")
    if "sha256" not in block:
        raise Human1MError("the camera timing was requested for the take and not completed")
    path = shard / _summary_path()
    if block["sha256"] is None:
        if path.exists():
            raise Human1MError("the shard has camera timing the take did not record")
        return
    from data_quality_toolkit.human1m.acquisition import AcquisitionFormatError, read_camera_timing

    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = read_camera_timing(path)
    except (AcquisitionFormatError, OSError) as exc:
        raise Human1MError(f"the camera timing of the take is unusable: {exc}") from exc
    if any(r.episode_id != episode_id for r in rows):
        raise Human1MError("the camera timing names an episode other than the take")
    if digest != block["sha256"]:
        raise Human1MError("the camera timing differs from what the take recorded")
