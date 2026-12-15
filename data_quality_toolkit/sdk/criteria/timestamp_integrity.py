# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``timestamp_integrity``: are the delivered observation timestamps present and advancing?

It judges the times the delivery assigns to its rows. That describes the delivered data, not when a sensor
sampled; acquisition integrity needs original source evidence and is a separate check."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..descriptors import CriterionDescriptor, MetricSpec
from ..profile import Profile
from ..readers.base import DELIVERED_STREAMS, EVIDENCE_TIMESTAMPS, EpisodeData

DESCRIPTOR = CriterionDescriptor(
    id="timestamp_integrity",
    version="4.0",
    purpose=(
        "Counts non-finite, repeated and reversed delivered observation timestamps per stream, in delivered "
        "order. Scope: delivered observation time, not acquisition time."
    ),
    requires=("a delivered observation timestamp per row",),
    optional=("profile requirement for the delivered observation stream",),
    metrics={
        "rows": MetricSpec("integer", "Timestamp rows assessed across streams", "rows", "always present", 1),
        "defect_rows": MetricSpec(
            "integer", "Rows that are non-finite, repeated or reversed", "rows", "always present", 0
        ),
        "nonfinite_rows": MetricSpec("integer", "Rows whose timestamp is not finite", "rows", "always present", 0),
        "repeated_rows": MetricSpec(
            "integer", "Rows equal to the previous finite timestamp", "rows", "always present", 0
        ),
        "reversed_rows": MetricSpec(
            "integer", "Rows earlier than the previous finite timestamp", "rows", "always present", 0
        ),
    },
    score_formula=(
        "score = 1 - defect_rows / rows, pooled over every stream that has rows. A row is a defect when it is "
        "non-finite, equals the previous finite timestamp or is earlier than it. Level 2 whenever the criterion "
        "completes: defects lower the score and are listed as an advisory, never as a lower level."
    ),
    score_interpretation=(
        "0.98 means 98% of the assessed timestamp rows are present and advancing; 1 means every row is clean. "
        "The score counts rows, not time, and describes the delivered timestamps only."
    ),
    levels={0: "not met", 2: "assessed; defect rows, if any, are advisory"},
    parameters={"order": "delivered", "scope": "delivered observation time", "field": "timestamp"},
)


def _stream_counts(times: np.ndarray) -> dict[str, int]:
    """Defect counts of one stream. Each finite row is compared with the finite row before it."""
    finite = times[np.isfinite(times)]
    steps = np.diff(finite)
    return {
        "rows": int(times.size),
        "nonfinite_rows": int(times.size - finite.size),
        "repeated_rows": int(np.count_nonzero(steps == 0)),
        "reversed_rows": int(np.count_nonzero(steps < 0)),
    }


def compute(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """The fields of a completed or unavailable result for one episode."""
    streams: list[dict[str, Any]] = []
    totals = {"rows": 0, "nonfinite_rows": 0, "repeated_rows": 0, "reversed_rows": 0}
    for name in sorted(data.timestamps):
        times = data.timestamps[name]
        if times.size == 0:
            streams.append(
                {
                    "stream": name,
                    "required": profile.stream(name).required,
                    "assessed": False,
                    "reason": "the stream has no rows",
                    "basis": data.bases.get(name),
                }
            )
            continue
        counts = _stream_counts(times)
        for key, value in counts.items():
            totals[key] += value
        streams.append(
            {"stream": name, "assessed": True, "basis": data.bases.get(name), **counts}
            | {"required": profile.stream(name).required}
        )
    for name in sorted((set(profile.streams) & DELIVERED_STREAMS) - set(data.timestamps)):
        if profile.stream(name).required:
            streams.append(
                {"stream": name, "required": True, "assessed": False, "reason": "required stream not present"}
            )
    assessed = [s for s in streams if s["assessed"]]
    evidence = {"scope": "delivered observation time", "streams": streams}
    if not assessed:
        return {
            "status": "unavailable",
            "evidence": evidence,
            "diagnostic": {"reason": "no delivered stream has timestamps"},
        }
    defects = totals["nonfinite_rows"] + totals["repeated_rows"] + totals["reversed_rows"]
    return {
        "status": "completed",
        "score": 1.0 - defects / totals["rows"],
        "level": 2,
        "advisories": (
            [f"{defects} of {totals['rows']} timestamp rows are non-finite, repeated or reversed"]
            if defects
            else []
        ),
        "metrics": {"defect_rows": defects, **totals},
        "evidence": evidence,
    }


compute.evidence = frozenset({EVIDENCE_TIMESTAMPS})
