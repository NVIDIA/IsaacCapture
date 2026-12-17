# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``joint_quality`` gate: can the recorded movement be followed by a robot, smoothly and within its limits?"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..criteria import CRITERIA
from ..criteria.joint_quality import MEMBERS
from ..descriptors import GateDescriptor
from ..errors import ValidationError
from ..profile import Profile
from ..results import gate_result
from .readiness import readiness

DESCRIPTOR = GateDescriptor(
    id="joint_quality",
    version="1.2",
    purpose="Can the recorded movement be mapped onto the benchmark robot as smooth commands within its limits?",
    members={cid: desc.version for cid, (desc, _) in sorted(MEMBERS.items())},
    gate_rule_id="joint_quality_gate_rule",
    gate_rule_version="1.1",
    scoring_rule=(
        "composite = the lowest score among the required members. Verdict via the shared readiness rule: "
        "Incomplete if a required member is unavailable or errored (the composite is then null); else "
        "Not Ready if a member is at level 0; Ready when every member is at its top level; otherwise "
        "Partial. A member the profile lists under joint_quality.optional_members is advisory: when it "
        "cannot be measured it is reported and does not block the verdict."
    ),
    score_interpretation=(
        "The lowest member score: the smallest share of assessed time any required check was within its budget. "
        "Recorded-data defects are graded by the Tracking, Timing and Calibration checks, not here."
    ),
    min_coverage="every required member completed",
)


def _optional(profile: Profile) -> set[str]:
    """Members the profile treats as advisory."""
    return set((profile.joint_quality or {}).get("optional_members") or [])


def score(members: Mapping[str, dict[str, Any]], profile: Profile) -> dict[str, Any]:
    """The gate result from its member results.

    Raises ``ValidationError`` when members were judged on different converted artifacts, such as before and
    after an edit to the robot files."""
    conversions = {m["evidence"]["conversion"] for m in members.values() if "conversion" in (m["evidence"] or {})}
    if len(conversions) > 1:
        raise ValidationError(
            "the members were judged on different conversions of the episode; evaluate them again"
        )
    result = gate_result(DESCRIPTOR, members, profile)
    result["advisories"] = [a for m in members.values() for a in m["advisories"]]
    optional = _optional(profile)
    required = {c: m for c, m in members.items() if c not in optional or m["status"] == "completed"}
    gaps = [
        f"{c}: {(m['diagnostic'] or {}).get('reason', m['status'])}"
        for c, m in members.items()
        if m["status"] != "completed" and c not in optional
    ]
    unassessed = [
        f"{c}: {(m['diagnostic'] or {}).get('reason', m['status'])}"
        for c, m in members.items()
        if m["status"] != "completed" and c in optional
    ]
    if not required:  # every member is optional and unmeasured: there is nothing to score
        gaps.append("no member could be measured: " + "; ".join(unassessed))
    levels = {c: m["level"] for c, m in required.items()}
    maxima = {c: CRITERIA[c][0].max_level for c in required}
    errors = [c for c, m in members.items() if m["status"] == "error"]
    # An errored member, optional or not, cannot be assessed, so the gate is incomplete.
    verdict, failed, unmet = readiness(levels, maxima, profile.minimum_levels, incomplete=bool(gaps or errors))
    verdict = verdict or "Incomplete"  # readiness has no verdict for zero criteria; none measured is incomplete
    result.update(verdict=verdict, failed_criteria=failed, must_have_unmet=unmet)
    if errors:
        reason = "; ".join(f"{c}: {members[c]['diagnostic']['reason']}" for c in errors)
        return {**result, "status": "error", "diagnostic": {"reason": reason}, "explanation": reason}
    if gaps:
        return {
            **result,
            "coverage": {"missing_evidence": gaps, "unassessed_optional": unassessed},
            "explanation": "composite unavailable: " + "; ".join(gaps),
        }
    scores = {c: m["score"] for c, m in required.items()}
    limiting_criterion = min(scores, key=scores.get)
    composite = scores[limiting_criterion]
    limiting: dict[str, Any] = {"criterion": limiting_criterion, "score": composite}
    for key in ("limiting_side", "findings", "worst_frame"):
        if key in required[limiting_criterion]["evidence"]:
            limiting[key] = required[limiting_criterion]["evidence"][key]
    return {
        **result,
        "status": "completed",
        "composite_score": composite,
        "coverage": {"missing_evidence": [], "unassessed_optional": unassessed},
        "limiting": limiting,
        "explanation": f"composite {composite:.3f}, limited by {limiting_criterion}",
    }
