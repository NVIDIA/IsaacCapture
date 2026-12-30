# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thresholds of the recording-health rules (levels ``capture`` and above)."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class CapturePolicy:
    """Every threshold the ``capture`` level uses; units are in each name. Override through
    ``ShardConfig.capture_policy``."""

    min_free_gib: float = 10.0
    first_output_deadline_s: float = 3.0
    stall_s: float = 3.0
    monitor_interval_s: float = 0.25
    freeze_s: float = 1.0
    freeze_tolerance: float = 1e-6
    stale_age_s: float = 0.050
    interpolation_gap_s: float = 0.050
    hand_liveness_s: float = 2.0
    hand_motion_tolerance: float = 1e-6
    flat_s: float = 2.0
    flat_tolerance: float = 1e-3
    mapping_age_s: float = 5.0
    mapping_uncertainty_s: float = 0.005
    alignment_tolerance_s: float = 0.010
    tracking_alignment_tolerance_s: float = 0.050
    rate_span_s: float = 1.0
    rate_ratio: float = 0.86
    coverage_ratio: float = 0.86
    gap_window_s: float = 2.0
    gap_drops: float = 6.0
    rate_deviation: float = 0.10
    min_duration_s: float = 1.0
    max_duration_s: float = 600.0
    freeze_angle_rad: float = 1e-6
    freeze_version: float = 2.0  # exactly 1 (legacy) or 2
    reference_offset_s: float = 0.100
    reference_offset_fraction: float = 0.10
    observation_gap_s: float = 0.25

    @classmethod
    def units(cls) -> dict[str, str]:
        """The unit of every threshold, by name."""
        out = {}
        for f in dataclasses.fields(cls):
            if f.name.endswith("_gib"):
                out[f.name] = "GiB"
            elif f.name.endswith("_s"):
                out[f.name] = "seconds"
            elif f.name == "freeze_version":
                out[f.name] = "rule version (1 = legacy largest-component comparison, 2 = metres and radians)"
            elif f.name == "freeze_tolerance":
                out[f.name] = "metres (freeze_version 2); component units (freeze_version 1)"
            elif f.name.endswith("_rad"):
                out[f.name] = "radians"
            elif f.name.endswith("_drops"):
                out[f.name] = "estimated dropped images"
            elif f.name.endswith(("ratio", "_fraction")) or f.name == "rate_deviation":
                out[f.name] = "fraction"
            else:
                out[f.name] = "value of the checked field (pose units)"
        return out

    @classmethod
    def from_mapping(cls, overrides: Mapping[str, float] | None) -> CapturePolicy:
        """The defaults with ``overrides`` applied; ``ValueError`` names an unknown, boolean or invalid entry."""
        if overrides is None:
            return cls()
        if not isinstance(overrides, Mapping):
            raise ValueError("capture_policy must be a mapping")
        known = {f.name for f in dataclasses.fields(cls)}
        for key, value in overrides.items():
            if key not in known:
                raise ValueError(f"capture_policy has no threshold {key!r}")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"capture_policy {key} must be a positive finite number")
            if key.endswith("_fraction") and value > 1:
                raise ValueError(f"capture_policy {key} must be at most 1")
        if "freeze_version" in overrides and overrides["freeze_version"] not in (1, 2):
            raise ValueError("capture_policy freeze_version must be 1 or 2")
        return cls(**{k: float(v) for k, v in overrides.items()})
