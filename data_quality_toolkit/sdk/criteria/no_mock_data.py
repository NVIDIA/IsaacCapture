# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``no_mock_data``: was the shard recorded without mock (synthetic) data?

The shard says so itself, in one ``info.json`` entry written only when some input was mock; a shard without the
entry holds no mock data. The entry covers every episode of the shard."""

from __future__ import annotations

from typing import Any

from ..descriptors import CriterionDescriptor, MetricSpec
from ..profile import Profile
from ..readers.base import EpisodeData

DESCRIPTOR = CriterionDescriptor(
    id="no_mock_data",
    version="1.0",
    purpose="Level 0 when the episode's shard records that it was recorded with mock data.",
    requires=("the shard's mock-data entry (absent means no mock data)",),
    optional=(),
    metrics={
        "recorded_with_mock_data": MetricSpec(
            "integer", "1 when the shard records mock data, else 0", "flag", "always present", 0, 1
        ),
    },
    score_formula="score = 0 when the shard records mock data, else 1.",
    score_interpretation="1 means no mock data is recorded; 0 means the shard holds mock data.",
    levels={0: "the shard holds mock data", 1: "the shard records no mock data"},
    min_coverage="the shard's metadata",
    reads_delivered_times=False,
)


def compute(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """The fields of a completed result for one episode."""
    mock = data.mock_data
    return {
        "status": "completed",
        "score": 0.0 if mock else 1.0,
        "level": 0 if mock else 1,
        "metrics": {"recorded_with_mock_data": int(mock)},
        "evidence": {"recorded_with_mock_data": mock},
    }
