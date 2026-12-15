# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The optional camera timing summary of a Human-1M shard.

One row per episode and original camera: how many samples the camera produced for the take and the capture time
of its first and last sample, in acquisition order. The file stores facts only; a benchmark profile supplies the
target rate and decides what a rate means. Importing this module needs no Parquet library; reading and writing do.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

#: Location of the summary relative to the shard root.
CAMERA_TIMING_PATH = "extensions/acquisition/v1/camera_timing.parquet"
#: ``capture``: the camera's documented capture clock in seconds. ``mapped_capture``: capture seconds produced by a
#: documented clock mapping. ``unavailable``: no qualified capture times; ``reason`` says why.
CAPTURE, MAPPED_CAPTURE, UNAVAILABLE = "capture", "mapped_capture", "unavailable"
BASES = (CAPTURE, MAPPED_CAPTURE, UNAVAILABLE)
#: Reasons the producers use; any non-empty text is accepted so a producer can be more specific.
REASONS = ("receive_only", "unknown_clock", "clock_discontinuity", "invalid_endpoint", "missing_capture_time")


class AcquisitionFormatError(ValueError):
    """The summary is malformed: a row or the table breaks the contract. ``where`` names the row when known."""

    def __init__(self, message: str, *, episode_id: str | None = None, source_name: str | None = None) -> None:
        self.episode_id, self.source_name = episode_id, source_name
        where = ", ".join(f"{k}={v!r}" for k, v in (("episode_id", episode_id), ("source_name", source_name)) if v)
        super().__init__(f"{message} ({where})" if where else message)


@dataclass(frozen=True)
class CameraTiming:
    """The timing summary of one camera in one episode.

    ``first_capture_s`` and ``last_capture_s`` are the first and last samples as recorded, never the smallest and
    largest, so a repeated or reversed endpoint is kept as measured. They are ``None`` for an empty or an
    unavailable stream."""

    episode_id: str
    source_name: str
    sample_count: int
    first_capture_s: float | None
    last_capture_s: float | None
    basis: str
    reason: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.episode_id, self.source_name

    def validate(self) -> None:
        """Raise :class:`AcquisitionFormatError` unless the row satisfies the contract."""

        def fail(message: str) -> AcquisitionFormatError:
            return AcquisitionFormatError(
                message, episode_id=self.episode_id or None, source_name=self.source_name or None
            )

        for name in ("episode_id", "source_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise fail(f"{name} must be a non-empty string")
        count = self.sample_count
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise fail(f"sample_count must be a non-negative integer, got {count!r}")
        if self.basis not in BASES:
            raise fail(f"basis {self.basis!r} is not one of {', '.join(BASES)}")
        for name in ("first_capture_s", "last_capture_s"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise fail(f"{name} must be a finite number or null, got {value!r}")
        ends = (self.first_capture_s, self.last_capture_s)
        if self.basis == UNAVAILABLE:
            if not isinstance(self.reason, str) or not self.reason.strip():
                raise fail("an unavailable basis needs a reason")
            if any(e is not None for e in ends):
                raise fail("an unavailable basis has null endpoints")
            return
        if self.reason is not None:
            raise fail("a qualified basis has no reason")
        if count == 0:
            if any(e is not None for e in ends):
                raise fail("an empty stream has null endpoints")
        elif any(e is None for e in ends):
            raise fail("a qualified stream with samples needs both endpoints")
        elif count == 1 and ends[0] != ends[1]:
            raise fail("a one-sample stream has identical endpoints")


def _check(rows: list[CameraTiming]) -> None:
    """Validate each row once and refuse a camera that appears twice in an episode."""
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, CameraTiming):
            raise AcquisitionFormatError(f"expected a CameraTiming row, got {type(row).__name__}")
        row.validate()
        if row.key in seen:
            raise AcquisitionFormatError(
                "the camera appears twice in the episode", episode_id=row.episode_id, source_name=row.source_name
            )
        seen.add(row.key)


def check_rows(rows: Iterable[CameraTiming]) -> list[CameraTiming]:
    """The rows sorted by episode ID and source name, each validated and no ``(episode, source)`` repeated."""
    out = list(rows)
    _check(out)
    return sorted(out, key=lambda r: r.key)


def _schema():
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("episode_id", pa.string(), nullable=False),
            pa.field("source_name", pa.string(), nullable=False),
            pa.field("sample_count", pa.int64(), nullable=False),
            pa.field("first_capture_s", pa.float64(), nullable=True),
            pa.field("last_capture_s", pa.float64(), nullable=True),
            pa.field("basis", pa.string(), nullable=False),
            pa.field("reason", pa.string(), nullable=True),
        ]
    )


def write_camera_timing(shard_root: str | Path, rows: Iterable[CameraTiming]) -> Path | None:
    """Write the summary under ``shard_root`` and return its path.

    The rows are validated first, so a refusal leaves an existing summary untouched, and the file appears whole or
    not at all. An existing summary is replaced. With no rows nothing is written and any existing summary is
    removed, so stale evidence cannot be published; the result is None."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    checked = check_rows(rows)
    path = Path(shard_root) / CAMERA_TIMING_PATH
    if not checked:
        path.unlink(missing_ok=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {
        "episode_id": [r.episode_id for r in checked],
        "source_name": [r.source_name for r in checked],
        "sample_count": [r.sample_count for r in checked],
        "first_capture_s": [None if r.first_capture_s is None else float(r.first_capture_s) for r in checked],
        "last_capture_s": [None if r.last_capture_s is None else float(r.last_capture_s) for r in checked],
        "basis": [r.basis for r in checked],
        "reason": [r.reason for r in checked],
    }
    staging = path.with_name(path.name + ".part")
    try:
        pq.write_table(pa.table(columns, schema=_schema()), staging)
        os.replace(staging, path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise
    return path


def read_camera_timing(path: str | Path) -> list[CameraTiming]:
    """The validated rows of a summary file, in stored order.

    Raises :class:`AcquisitionFormatError` when the file is unreadable, lacks a required column or holds a row that
    breaks the contract. Columns beyond the contract are ignored."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        table = pq.read_table(path)
    except (OSError, pa.ArrowException) as error:
        raise AcquisitionFormatError(f"the camera timing table cannot be read: {error}") from error
    expected = _schema()
    for field in expected:
        if field.name not in table.schema.names:
            raise AcquisitionFormatError(f"the camera timing table lacks {field.name}")
        found = table.schema.field(field.name).type
        if found != field.type:
            raise AcquisitionFormatError(f"the camera timing column {field.name} is {found}, not {field.type}")
        if not field.nullable and table.column(field.name).null_count:
            raise AcquisitionFormatError(f"the camera timing column {field.name} holds a null")
    data = {name: table.column(name).to_pylist() for name in expected.names}
    rows = [CameraTiming(*(data[name][i] for name in expected.names)) for i in range(table.num_rows)]
    _check(rows)
    return rows
