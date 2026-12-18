# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``joint_quality`` gate: can the benchmark robot follow the episode's recorded hand motion?

The episode is retargeted once (see ``sdk/retarget``) and four members read that product. The gate describes how
well the configured robot fits the supplied motion; it says nothing about the accuracy of the human tracking.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ..config import GateSettings
from ..criteria import CRITERIA
from ..descriptors import GateDescriptor
from ..errors import ValidationError
from ..profile import Profile
from ..results import gate_result
from ..retarget.processor import RetargetProcessor
from ..retarget.scoring import GATE_KEYS
from .readiness import readiness

DESCRIPTOR = GateDescriptor(
    id="joint_quality",
    version="2.0",
    purpose=(
        "Can the configured robot follow this episode's recorded wrists and fingers, within its joint bounds "
        "and motion budgets? Describes the robot's fit to the motion, not the accuracy of the human tracking."
    ),
    members={
        "wrist_pose_fidelity": "2.0",
        "hand_articulation_fidelity": "2.0",
        "command_smoothness": "2.0",
        "joint_feasibility": "2.0",
    },
    gate_rule_id="joint_quality_gate_rule",
    gate_rule_version="2.0",
    scoring_rule=(
        "composite = the lowest member score. Verdict: Incomplete if any member is unavailable or errored; else "
        "Not Ready if a member is at level 0; else Ready when every member is at its top level, otherwise "
        "Partial. "
        "Members below a profile must-have minimum are listed in must_have_unmet whatever the verdict."
    ),
    score_interpretation=(
        "The lowest member score: the weaker side's share of eligible time in which the robot met that member's "
        "limits. 1 means every eligible moment was within limits."
    ),
    min_coverage="all four members completed with eligible time on both sides",
)


def _positive(raw: Mapping[str, Any], key: str) -> float:
    value = raw[key]
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValidationError(f"{key} must be a finite positive number")
    return float(value)


def _parse_settings(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The evaluation settings; every one is required and none has a default."""
    unknown = sorted(set(raw) - set(GATE_KEYS))
    missing = [k for k in GATE_KEYS if k not in raw]
    if unknown or missing:
        raise ValidationError(f"joint_quality needs {list(GATE_KEYS)}; missing {missing}, unknown {unknown}")
    out = {k: _positive(raw, k) for k in GATE_KEYS}
    for key in ("minimum_fraction", "full_fraction", "minimum_coverage"):
        if out[key] > 1:
            raise ValidationError(f"{key} must be at most 1")
    if out["minimum_fraction"] > out["full_fraction"]:
        raise ValidationError("minimum_fraction must not exceed full_fraction")
    return out


#: The gate file is validated here; its ``preprocessing`` must select the ``retarget`` processor.
SETTINGS = GateSettings(parse=_parse_settings, processors=(RetargetProcessor(),), profile_fields=None)


def score(members: Mapping[str, dict[str, Any]], profile: Profile) -> dict[str, Any]:
    """The gate result from its four member results."""
    result = gate_result(DESCRIPTOR, members, profile)
    result["advisories"] = [a for m in members.values() for a in m["advisories"]]
    levels = {c: m["level"] for c, m in members.items()}
    gaps = [
        f"{c}: {(m['diagnostic'] or {}).get('reason', m['status'])}"
        for c, m in members.items()
        if m["status"] != "completed"
    ]
    maxima = {c: CRITERIA[c][0].max_level for c in members}
    verdict, failed, unmet = readiness(levels, maxima, profile.minimum_levels, incomplete=bool(gaps))
    result.update(verdict=verdict, failed_criteria=failed, must_have_unmet=unmet)
    errors = [c for c, m in members.items() if m["status"] == "error"]
    if errors:
        reason = "; ".join(f"{c}: {members[c]['diagnostic']['reason']}" for c in errors)
        return {**result, "status": "error", "diagnostic": {"reason": reason}, "explanation": reason}
    if gaps:
        return {
            **result,
            "coverage": {"missing_evidence": gaps, "unassessed_optional": []},
            "explanation": "composite unavailable: " + "; ".join(gaps),
        }
    limiting_criterion = min(members, key=lambda c: members[c]["score"])
    composite = members[limiting_criterion]["score"]
    limiting = {
        "criterion": limiting_criterion,
        "score": composite,
        "side": members[limiting_criterion]["evidence"]["limiting_side"],
    }
    return {
        **result,
        "status": "completed",
        "composite_score": composite,
        "coverage": {"missing_evidence": [], "unassessed_optional": []},
        "limiting": limiting,
        "explanation": (
            f"composite {composite:.3f}, limited by {limiting_criterion} on the {limiting['side']} side"
        ),
    }
