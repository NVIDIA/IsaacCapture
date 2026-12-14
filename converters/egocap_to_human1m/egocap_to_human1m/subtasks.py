# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T2 subtask occurrences supplied by the delivery file, adjusted to the delivered rows.

Intervals are given in seconds on the corrected reference clock (the clock the aligner times exposures on).
After trimming they are expressed on the episode clock, clipped to the delivered rows and checked to cover every
row without gaps or overlaps, which the writer requires of a tier-T2 episode. With none supplied the episode is
tier T1."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

COVER_S = 1e-6


@dataclass(frozen=True)
class Occurrence:
    label: str
    source_id: str
    start: float
    end: float
    attributes: dict[str, Any]


def _kind(value: Any) -> str | None:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int64"
    if isinstance(value, float):
        return "float64"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return "list<string>"
    return None


def build(
    supplied: Any, times: np.ndarray, origin: float, fps: int
) -> tuple[list[Occurrence], dict[str, str], list[str]]:
    """The adjusted occurrences, their attribute column types and the reasons they cannot be delivered."""
    if supplied in (None, []):
        return [], {}, []
    if not isinstance(supplied, list):
        return [], {}, ["subtasks must be a list of occurrences"]
    problems: list[str] = []
    kept: list[Occurrence] = []
    columns: dict[str, str] = {}
    last_end = float(times[-1]) + 1.0 / fps
    for n, item in enumerate(supplied):
        if not isinstance(item, dict) or not isinstance(item.get("label"), str) or not item["label"]:
            problems.append(f"subtask {n} needs a nonempty label")
            continue
        try:
            start, end = float(item["start"]) - origin, float(item["end"]) - origin
        except (KeyError, TypeError, ValueError):
            problems.append(f"subtask {n} needs numeric start and end")
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            problems.append(f"subtask {n} needs a finite interval with end after start")
            continue
        if end <= 0 or start >= last_end:
            continue  # wholly outside the delivered rows
        attributes = dict(item.get("attributes") or {})
        for name, value in attributes.items():
            kind = _kind(value)
            if kind is None or columns.setdefault(name, kind) != kind:
                problems.append(f"subtask {n} attribute {name!r} has an unsupported or inconsistent type")
        kept.append(
            Occurrence(
                item["label"],
                str(item.get("source_id") or "converter"),
                max(start, 0.0),
                min(end, last_end),
                attributes,
            )
        )
    kept.sort(key=lambda o: o.start)
    if not kept:
        problems.append("no subtask lies within the delivered rows")
    else:
        if abs(kept[0].start) > COVER_S:
            problems.append(f"the first subtask starts at {kept[0].start:.6f} s, after the first delivered row")
        for a, b in itertools.pairwise(kept):
            if abs(a.end - b.start) > COVER_S:
                problems.append(f"subtasks do not meet at {a.end:.6f} s: gap or overlap")
        if kept[-1].end <= float(times[-1]):
            problems.append("the last subtask ends before the last delivered row")
    return kept, columns, problems
