# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent per-exposure, per-side hand visibility and measured confidence.

Glove joint validity says whether the device tracked a hand, not whether the hand is visible in the picture, and
no constant stands in for a measured confidence. Labels come from a file the delivery names, one record per
reference exposure, bound to the exposure by its native row and capture time. A take with no label for an
exposure it delivers is blocked before any video is encoded.

File format (``.parquet`` or ``.jsonl``), one record per exposure and take:
``episode_id, frame, capture_time, left_mask, left_confidence, right_mask, right_confidence``."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .metadata import SIDES

COLUMNS = ("episode_id", "frame", "capture_time", "left_mask", "left_confidence", "right_mask", "right_confidence")
TIME_TOLERANCE_S = 1e-6


@dataclass
class Labels:
    """Labels of one take keyed by native reference row."""

    by_frame: dict[int, dict[str, Any]]


def load(path: Path) -> tuple[dict[str, Labels], str | None]:
    """All labels of a file grouped by episode ID, or a reason the file is unusable."""
    try:
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            missing = [c for c in COLUMNS if c not in table.column_names]
            records = table.to_pylist() if not missing else []
        else:
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            missing = [c for c in COLUMNS if records and c not in records[0]]
    except (OSError, ValueError) as error:
        return {}, f"{path.name} cannot be read: {error}"
    if missing:
        return {}, f"{path.name} lacks columns {missing}"
    out: dict[str, Labels] = {}
    for record in records:
        labels = out.setdefault(str(record["episode_id"]), Labels({}))
        frame = record["frame"]
        if frame in labels.by_frame:
            return {}, f"{path.name} has two records for episode {record['episode_id']} frame {frame}"
        labels.by_frame[int(frame)] = record
    return out, None


def per_row(
    labels: Labels | None, native_rows: np.ndarray, native_times: np.ndarray
) -> tuple[dict[str, np.ndarray] | None, list[str]]:
    """Mask and confidence arrays for the delivered rows, and what is missing or misbound.

    ``native_rows`` are the delivered reference exposures' native row numbers and ``native_times`` their recorded
    capture times."""
    if labels is None:
        return None, ["no labels for this take"]
    problems: list[str] = []
    out = {f"{side}_{kind}": np.zeros(native_rows.size) for side in SIDES for kind in ("mask", "confidence")}
    missing = bad_time = bad_value = 0
    for n, (row, time) in enumerate(zip(native_rows.tolist(), native_times.tolist(), strict=True)):
        record = labels.by_frame.get(row)
        if record is None:
            missing += 1
            continue
        if abs(float(record["capture_time"]) - time) > TIME_TOLERANCE_S:
            bad_time += 1
            continue
        for side in SIDES:
            mask, confidence = record[f"{side}_mask"], record[f"{side}_confidence"]
            if mask not in (0, 1) or confidence is None or not (math.isfinite(confidence) and 0.0 <= confidence <= 1.0):
                bad_value += 1
                continue
            out[f"{side}_mask"][n], out[f"{side}_confidence"][n] = mask, confidence
    if missing:
        problems.append(f"{missing} delivered exposures have no label")
    if bad_time:
        problems.append(f"{bad_time} labels name a capture time that is not their exposure's")
    if bad_value:
        problems.append(f"{bad_value} label values are not a mask of 0 or 1 and a confidence in [0, 1]")
    return (None if problems else out), problems
