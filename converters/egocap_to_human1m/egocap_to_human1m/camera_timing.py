# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The optional camera timing summary of a converted shard, derived from each native take's own camera streams.

Counts and endpoints come from the camera's whole recorded ``capture_time`` array, before any row selection or
alignment. A clock is qualified only when the take's ``timing.event_time`` entry for that camera says so; every
other camera, including one with no entry, is recorded as unavailable with a reason.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from data_quality_toolkit.human1m.acquisition import (
    MAPPED_CAPTURE,
    UNAVAILABLE,
    CameraTiming,
    write_camera_timing,
)

from .prepare import Prepared

#: What the native entry says a frame time means, when it is not the sensor's capture event.
_FRAME_READY = "frame_ready"
_SENSOR_CAPTURE = "sensor_capture"


def _reason(take: Any, camera: str) -> str:
    entry = take.timing().get(camera)
    meaning = entry.get("meaning") if isinstance(entry, dict) else None
    return "frame_ready_time" if meaning == _FRAME_READY else "unknown_clock"


def _sensor_capture(take: Any, camera: str) -> bool:
    """Only a take that says the camera's time is the sensor's capture event, and says it is qualified."""
    entry = take.timing().get(camera)
    return take.qualified(camera) and isinstance(entry, dict) and entry.get("meaning") == _SENSOR_CAPTURE


def rows_of(item: Prepared) -> list[CameraTiming]:
    """One summary row per recorded camera of ``item`` whose sample count is known, delivered or not.

    The count is the stored 1-D array's length and only a qualified camera's two endpoints are read."""
    out = []
    for camera in item.take.cameras:
        if not item.take.has(camera, "capture_time") or len(item.take.shape(camera, "capture_time")) != 1:
            continue  # no array, or a malformed one whose length is not a sample count; an empty 1-D array is kept
        count = item.take.rows(camera)
        first = last = None
        if _sensor_capture(item.take, camera):
            basis, reason = MAPPED_CAPTURE, None
            if count:
                first, last = item.take.endpoints(camera, "capture_time")
                if not (math.isfinite(first) and math.isfinite(last)):
                    basis, reason, first, last = UNAVAILABLE, "invalid_endpoint", None, None
        else:
            basis, reason = UNAVAILABLE, _reason(item.take, camera)
        out.append(CameraTiming(item.episode_id, camera, count, first, last, basis, reason))
    return out


def _expected(group: Sequence[Prepared]) -> list[CameraTiming]:
    return sorted((row for item in group for row in rows_of(item)), key=lambda r: r.key)


def write(shard: Path, group: Sequence[Prepared]) -> None:
    """Write the summary into a published shard. A failure raises, so the take's shard is not delivered; the
    contents are checked by tests, not read back here."""
    write_camera_timing(shard, _expected(group))
