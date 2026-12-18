# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``minimum_camera_rate``: did each camera sample at or above the minimum rate threshold?

An acquisition check: it needs times measured at the source and a configured rate per camera. Delivered row times,
video playback times and nominal frame rates are not acquisition evidence, so a delivery without it is
``unavailable``, never scored from them."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..descriptors import CriterionDescriptor, MetricSpec
from ..profile import Profile
from ..readers.base import EpisodeData

DESCRIPTOR = CriterionDescriptor(
    id="minimum_camera_rate",
    version="3.0",
    purpose=(
        "Level 0 when a camera's average acquisition rate, from source timestamps, is below the minimum rate "
        "threshold. Unavailable without acquisition evidence."
    ),
    requires=("acquisition source timestamps per camera", "a configured rate per camera (profile)"),
    optional=("profile minimum rate threshold",),
    metrics={
        "cameras_assessed": MetricSpec(
            "integer", "Cameras with a measured and a configured rate", "cameras", "always present", 0
        ),
        "lowest_ratio": MetricSpec(
            "number", "Lowest measured/configured rate, capped at 1", "ratio", "always present", 0, 1
        ),
        "rate_threshold": MetricSpec(
            "number",
            "Minimum rate threshold: the fraction of the configured rate below which a camera is level 0",
            "ratio",
            "always present",
            0,
            1,
        ),
    },
    score_formula=(
        "A camera's measured rate is (n - 1) / (last - first) over its acquisition source timestamps in acquired "
        "order, every row counting toward n; with fewer than two rows or a non-positive span it is 0, and with a "
        "non-finite "
        "first or last timestamp the camera is unassessed. Its ratio is measured / configured. score = the "
        "lowest ratio, capped at 1. Level 0 if any camera's measured rate is strictly below rate_threshold x "
        "its configured rate, else level 2. A camera without a configured rate is unassessed."
    ),
    score_interpretation=(
        "0.95 means the slowest assessed camera delivered 95% of its configured rate. A score of 1 means every "
        "assessed camera met or exceeded its target."
    ),
    levels={0: "a camera is below the minimum rate threshold", 2: "every assessed camera meets the threshold"},
    parameters={
        "measure": "(n - 1) / (last - first)",
        "below_threshold": "strictly less than",
        "scope": "acquisition",
    },
    min_coverage="at least one camera with acquisition source times and a configured rate",
    reads_delivered_times=False,
)


def _measured_rate(times: np.ndarray) -> tuple[float, int, float] | None:
    """Rate, interval count and span of a camera's source timestamps taken exactly as acquired.

    Every row counts, finite or not, and the span runs from the first row to the last. The rate is 0 with fewer
    than two rows or a non-positive span, and undefined (``None``) when the first or last timestamp is not finite.
    """
    if times.size < 2:
        return 0.0, max(int(times.size) - 1, 0), 0.0
    first, last = float(times[0]), float(times[-1])
    if not (math.isfinite(first) and math.isfinite(last)):
        return None
    span = last - first
    if span <= 0:
        return 0.0, int(times.size) - 1, span
    return (times.size - 1) / span, int(times.size) - 1, span


_NO_ACQUISITION = (
    "the delivery carries no acquisition evidence (original source timestamps) for the declared cameras; a rate "
    "is not derived from delivered rows, playback times or nominal frame rates"
)


def compute(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """The fields of a completed or unavailable result for one episode."""
    threshold = profile.minimum_rate_threshold
    names = list(profile.camera_streams or ())
    camera_source = f"profile:{profile.profile_id}"
    cameras: list[dict[str, Any]] = []
    for name in names:
        stream = profile.stream(name)
        entry: dict[str, Any] = {"stream": name, "required": stream.required, "camera_source": camera_source}
        if name not in data.acquisition:
            cameras.append({**entry, "assessed": False, "reason": "no acquisition source times for this camera"})
            continue
        target = stream.expected_hz
        if target is None:
            cameras.append({**entry, "assessed": False, "reason": "no configured rate"})
            continue
        measured = _measured_rate(data.acquisition[name])
        if measured is None:
            cameras.append({**entry, "assessed": False, "reason": "first or last timestamp is not finite"})
            continue
        rate, intervals, span = measured
        cameras.append(
            {
                **entry,
                "assessed": True,
                "basis": data.acquisition_bases.get(name),
                "measured_hz": rate,
                "configured_hz": float(target),
                "target_source": f"profile:{profile.profile_id}",
                "ratio": min(rate / target, 1.0),
                "intervals": intervals,
                "span_s": span,
                "below_threshold": bool(rate < threshold * target),
            }
        )
    assessed = [c for c in cameras if c["assessed"]]
    evidence = {
        "scope": "acquisition",
        "rate_threshold": threshold,
        "rate_threshold_source": f"profile:{profile.profile_id}",
        "coverage": {
            "cameras_declared": len(names),
            "with_acquisition_times": sum(n in data.acquisition for n in names),
            "assessed": len(assessed),
        },
        "cameras": cameras,
    }
    if not assessed:
        if not names:
            reason = "no camera streams are declared by the profile"
        elif not any(n in data.acquisition for n in names):
            reason = _NO_ACQUISITION
        else:
            reason = "no declared camera has acquisition times and a configured rate"
        return {"status": "unavailable", "evidence": evidence, "diagnostic": {"reason": reason}}
    lowest = min(c["ratio"] for c in assessed)
    return {
        "status": "completed",
        "score": lowest,
        "level": 0 if any(c["below_threshold"] for c in assessed) else 2,
        "metrics": {"cameras_assessed": len(assessed), "lowest_ratio": lowest, "rate_threshold": threshold},
        "evidence": evidence,
    }
