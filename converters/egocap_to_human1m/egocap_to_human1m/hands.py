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
    #: What makes this take's labels unusable, kept per take so one take's bad record does not stop its siblings.
    flaws: list[str] | None = None


def _keyed(record: Any) -> bool:
    """Whether a record has every column, an episode ID, an integral row key and a finite capture time."""
    if not isinstance(record, dict) or any(c not in record for c in COLUMNS):
        return False
    frame, stamp = record["frame"], record["capture_time"]
    if isinstance(frame, bool) or not isinstance(frame, int) and not (isinstance(frame, float) and frame.is_integer()):
        return False
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
        return False
    return isinstance(record["episode_id"], str) and bool(record["episode_id"])


def _integral(value: Any) -> bool:
    """A mask value that converts to an integer without loss; its range is the writer's to judge."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and float(value).is_integer()
    )


def _finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def load(path: Path) -> tuple[dict[str, Labels], str | None]:
    """All labels of a file grouped by episode ID, or a reason the file is unusable."""
    try:
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            records = pq.read_table(path).to_pylist()
            columns = pq.read_schema(path).names
        else:
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            columns = list(records[0]) if records and isinstance(records[0], dict) else []
    except (OSError, ValueError) as error:
        return {}, f"{path.name} cannot be read: {error}"
    missing = [c for c in COLUMNS if c not in columns]
    if missing:
        return {}, f"{path.name} lacks columns {missing}"
    out: dict[str, Labels] = {}
    malformed = 0
    for record in records:
        if not _keyed(record):
            malformed += 1
            continue
        labels = out.setdefault(record["episode_id"], Labels({}))
        frame = int(record["frame"])
        if frame in labels.by_frame:
            labels.flaws = [*(labels.flaws or []), f"two records name frame {frame}"]
            continue
        labels.by_frame[frame] = record
    if malformed:
        return {}, f"{path.name} has {malformed} records without a usable episode, row key or capture time"
    return out, None


def label_path(delivery: Any) -> Path | None:
    """The label file the delivery names, resolved against the delivery file; None when there is none (absent, or
    declared ``unavailable``)."""
    if not delivery.hand_evidence or delivery.hand_evidence == "unavailable":
        return None
    path = Path(delivery.hand_evidence)
    return path if path.is_absolute() or delivery.base is None else delivery.base / path


def load_for(delivery: Any, report: Any) -> dict[str, Labels] | None:
    """The labels the delivery names, relative paths resolved against the delivery file; findings on failure."""
    path = label_path(delivery)
    if path is None:
        return None
    labels, problem = load(path)
    if problem:
        report.add("evidence.hand_labels", problem)
        return None
    return labels


def per_row(
    labels: Labels | None, native_rows: np.ndarray, native_times: np.ndarray
) -> tuple[dict[str, np.ndarray] | None, list[str]]:
    """Mask and confidence arrays for the delivered rows, and what is missing or misbound.

    ``native_rows`` are the delivered reference exposures' native row numbers and ``native_times`` their recorded
    capture times."""
    if labels is None:
        return None, ["no labels for this take"]
    problems: list[str] = list(labels.flaws or [])
    out = {f"{side}_{kind}": np.zeros(native_rows.size) for side in SIDES for kind in ("mask", "confidence")}
    missing = bad_time = bad_value = 0
    for n, (row, time) in enumerate(zip(native_rows.tolist(), native_times.tolist(), strict=True)):
        record = labels.by_frame.get(row)
        if record is None:
            missing += 1
            continue
        if not math.isfinite(time) or abs(float(record["capture_time"]) - time) > TIME_TOLERANCE_S:
            bad_time += 1
            continue
        for side in SIDES:
            mask, confidence = record[f"{side}_mask"], record[f"{side}_confidence"]
            if not (_integral(mask) and _finite(confidence)):
                bad_value += 1
                continue
            out[f"{side}_mask"][n], out[f"{side}_confidence"][n] = mask, confidence
    if missing:
        problems.append(f"{missing} delivered exposures have no label")
    if bad_time:
        problems.append(f"{bad_time} labels name a capture time that is not their exposure's")
    if bad_value:
        problems.append(f"{bad_value} label values are not an integral mask and a finite confidence")
    return (None if problems else out), problems
