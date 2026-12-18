# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``timing`` gate: clean timestamps and cameras at their configured rate."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..config import GateSettings
from ..criteria import CRITERIA
from ..descriptors import GateDescriptor
from ..errors import ValidationError
from ..profile import Profile, StreamProfile
from ..results import gate_result
from .readiness import readiness

DESCRIPTOR = GateDescriptor(
    id="timing",
    version="5.0",
    purpose=(
        "Are the delivered observation timestamps clean and advancing, and did the cameras sample at their "
        "configured rate? The rate half needs acquisition evidence the delivery may not carry."
    ),
    members={"timestamp_integrity": "4.0", "minimum_camera_rate": "4.0"},
    gate_rule_id="timing_gate_rule",
    gate_rule_version="5.0",
    scoring_rule=(
        "composite = the lower of the two member scores. Verdict: Incomplete if a member is unavailable or "
        "errored, or one of its required streams or cameras cannot be assessed, even when the other member is "
        "at level 0 (the level-0 criteria are still listed in failed_criteria); else Not Ready if a member is at "
        "level 0; else Ready when every member is at its top level, otherwise Partial (unreachable for the two "
        "binary members under a valid profile). Members below a profile must-have minimum are listed in "
        "must_have_unmet whatever the verdict. Advisories are reported, not scored."
    ),
    score_interpretation=(
        "The lower of the two member scores: the share of clean timestamp rows or the slowest camera's share of "
        "its configured rate, whichever is smaller. 1 means both are fully met; a camera below the minimum rate "
        "threshold is carried by its level and the gate verdict, not the score."
    ),
    min_coverage="both member criteria completed with every required stream assessed",
)

_SETTINGS = ("streams", "camera_streams", "minimum_rate_threshold")


def _parse_settings(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The effective Timing settings, defaults applied; the stream and rate rules are the profile's own."""
    unknown = sorted(set(raw) - set(_SETTINGS))
    if unknown:
        raise ValidationError(f"unknown settings: {', '.join(unknown)}")
    profile = Profile.from_json({k: raw[k] for k in _SETTINGS if k in raw})
    return {
        "streams": {
            n: {"required": s.required, "expected_hz": s.expected_hz} for n, s in sorted(profile.streams.items())
        },
        "camera_streams": None if profile.camera_streams is None else list(profile.camera_streams),
        "minimum_rate_threshold": profile.minimum_rate_threshold,
    }


def _profile_fields(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The ``Profile`` fields the Timing criteria read, from effective settings."""
    cameras = settings["camera_streams"]
    return {
        "streams": {n: StreamProfile(**s) for n, s in settings["streams"].items()},
        "camera_streams": None if cameras is None else tuple(cameras),
        "minimum_rate_threshold": settings["minimum_rate_threshold"],
    }


#: How a ``gates/timing.json`` file is validated and mapped onto the profile the criteria read.
SETTINGS = GateSettings(parse=_parse_settings, profile_fields=_profile_fields)

#: The members whose entries list the streams a profile requires, by the evidence key that holds them.
_ENTRIES = {"timestamp_integrity": "streams", "minimum_camera_rate": "cameras"}


def _gaps(members: Mapping[str, dict[str, Any]]) -> list[str]:
    """What stops the composite: a member that did not complete, or a required stream it could not assess."""
    gaps: list[str] = []
    for criterion, key in _ENTRIES.items():
        member = members[criterion]
        # An unavailable result that still lists its streams names each required one it could not assess.
        listed = member["status"] in ("completed", "unavailable") and (member.get("evidence") or {}).get(key)
        named = [
            f"{criterion} cannot assess required stream {entry['stream']}: {entry['reason']}"
            for entry in listed or ()
            if entry["required"] and not entry["assessed"]
        ]
        if member["status"] != "completed" and not named:
            gaps.append(f"{criterion}: {(member['diagnostic'] or {}).get('reason', member['status'])}")
        gaps.extend(named)
    return gaps


def _unassessed_optional(members: Mapping[str, dict[str, Any]]) -> list[str]:
    """Optional streams or cameras a completed member could not assess; reported, never blocking."""
    return [
        f"{criterion}: {entry['stream']}: {entry['reason']}"
        for criterion, key in _ENTRIES.items()
        if members[criterion]["status"] == "completed"
        for entry in members[criterion]["evidence"][key]
        if not entry["required"] and not entry["assessed"]
    ]


def score(members: Mapping[str, dict[str, Any]], profile: Profile) -> dict[str, Any]:
    """The gate result from its two member results."""
    integrity, rate = members["timestamp_integrity"], members["minimum_camera_rate"]
    result = gate_result(DESCRIPTOR, members, profile)
    result["advisories"] = [a for m in members.values() for a in m["advisories"]]
    levels = {c: m["level"] for c, m in members.items()}
    gaps = _gaps(members)
    maxima = {c: CRITERIA[c][0].max_level for c in members}
    verdict, failed, unmet = readiness(levels, maxima, profile.minimum_levels, incomplete=bool(gaps))
    result.update(verdict=verdict, failed_criteria=failed, must_have_unmet=unmet)
    errors = [c for c, m in members.items() if m["status"] == "error"]
    if errors:
        reason = "; ".join(f"{c}: {members[c]['diagnostic']['reason']}" for c in errors)
        return {**result, "status": "error", "diagnostic": {"reason": reason}, "explanation": reason}
    optional = _unassessed_optional(members)
    if gaps:
        explanation = "composite unavailable: " + "; ".join(gaps)
        coverage = {"missing_evidence": gaps, "unassessed_optional": optional}
        return {**result, "coverage": coverage, "explanation": explanation}
    composite = min(integrity["score"], rate["score"])
    limiting_criterion = "timestamp_integrity" if integrity["score"] <= rate["score"] else "minimum_camera_rate"
    limiting: dict[str, Any] = {"criterion": limiting_criterion, "score": composite}
    if limiting_criterion == "minimum_camera_rate":
        worst = min((c for c in rate["evidence"]["cameras"] if c["assessed"]), key=lambda c: c["ratio"])
        limiting["stream"] = worst["stream"]
        limiting["measured_hz"], limiting["configured_hz"] = worst["measured_hz"], worst["configured_hz"]
    explanation = f"composite {composite:.3f}, limited by {limiting_criterion}"
    if rate["level"] == 0:
        below = [c["stream"] for c in rate["evidence"]["cameras"] if c["assessed"] and c["below_threshold"]]
        explanation += (
            f"; below {rate['metrics']['rate_threshold']:.0%} of the configured rate: {', '.join(below)}"
        )
    return {
        **result,
        "status": "completed",
        "composite_score": composite,
        "coverage": {"missing_evidence": [], "unassessed_optional": optional},
        "limiting": limiting,
        "explanation": explanation,
    }
