# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``real_data`` gate: rejects an episode whose shard was recorded with mock data."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..criteria import CRITERIA
from ..descriptors import GateDescriptor
from ..profile import Profile
from ..results import gate_result
from .readiness import readiness

DESCRIPTOR = GateDescriptor(
    id="real_data",
    version="1.0",
    purpose="Is the episode free of mock data? A shard without the mock-data entry is taken to hold none.",
    members={"no_mock_data": "1.0"},
    gate_rule_id="real_data_gate_rule",
    gate_rule_version="1.0",
    scoring_rule="Not Ready when the member is at level 0 (the shard records mock data), else Ready.",
    score_interpretation="1 when no mock data is recorded, 0 when the shard holds mock data.",
    min_coverage="the shard's metadata",
)


def score(members: Mapping[str, dict[str, Any]], profile: Profile) -> dict[str, Any]:
    """The gate result from its one member result."""
    member = members["no_mock_data"]
    result = gate_result(DESCRIPTOR, members, profile)
    result["advisories"] = list(member["advisories"])
    if member["status"] != "completed":
        reason = (member["diagnostic"] or {}).get("reason", member["status"])
        status = "error" if member["status"] == "error" else "unavailable"
        return {
            **result,
            "status": status,
            "verdict": "Incomplete",
            "coverage": {"missing_evidence": [f"no_mock_data: {reason}"], "unassessed_optional": []},
            "diagnostic": {"reason": f"no_mock_data: {reason}"},
            "explanation": f"unavailable: {reason}",
        }
    maxima = {"no_mock_data": CRITERIA["no_mock_data"][0].max_level}
    verdict, failed, unmet = readiness({"no_mock_data": member["level"]}, maxima, profile.minimum_levels)
    explanation = "the shard records mock data" if verdict == "Not Ready" else "no mock data is recorded"
    return {
        **result,
        "status": "completed",
        "verdict": verdict,
        "composite_score": member["score"],
        "failed_criteria": failed,
        "must_have_unmet": unmet,
        "limiting": {"criterion": "no_mock_data", "score": member["score"]},
        "explanation": explanation,
    }
