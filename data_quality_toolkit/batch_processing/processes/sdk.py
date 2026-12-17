# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The SDK's criteria and gates as batch processes.

Each criterion is one process whose product is the SDK's own result envelope (``result.json``); each gate is a
process that requires its member criteria and applies the gate rule to their cached results. The batch adds
scheduling, caching and resume, and no scoring of its own, so a result is the same through the SDK, the batch
or a shard run.

A profile's digest is part of every process revision, so a changed profile invalidates cached products and a resume
refuses a run planned under another one.
"""

from __future__ import annotations

import json
from typing import Any

from ...sdk.conversion.artifact import CONVERTER_VERSION
from ...sdk.conversion.robot import load_robot_profile
from ...sdk.criteria import CRITERIA
from ...sdk.criteria.joint_quality import MEMBERS as JOINT_MEMBERS
from ...sdk.dataset import apply_gate_rule, evaluate_criterion, validate_minimum_levels
from ...sdk.descriptors import RESULT_SCHEMA_VERSION, CriterionDescriptor, GateDescriptor
from ...sdk.errors import ValidationError
from ...sdk.gates import GATES
from ...sdk.gates.joint_quality import DESCRIPTOR as JOINT_GATE
from ...sdk.profile import Profile
from ...sdk.readers import READERS
from ..registry import JobContext, Payload, ProcessDefinition, ProcessResult, ProcessUnavailable

RESULT_FILE = "result.json"
RESULT_TYPE = "criterion_result"


#: Processes that depend on the robot profile file; per-episode calibration is part of the episode revision.
_ROBOT_DEPENDENT = frozenset({*JOINT_MEMBERS, JOINT_GATE.id})


def _robot_identity(profile: Profile) -> str:
    """Digest of the robot profile and URDF files the profile points at, which the profile digest cannot see."""
    path = (profile.joint_quality or {}).get("robot_profile")
    if not path:
        return "none"
    try:
        return load_robot_profile(path).digest
    except ValidationError:
        return "unreadable"


def _revision(descriptor: CriterionDescriptor | GateDescriptor, profile: Profile) -> str:
    """Implementation revision: descriptor version, gate rule id and version (gates), readers, profile digest.

    Joint-quality processes also carry the robot identity and the converter version, so a changed robot file or
    converter never reuses their products.
    """
    readers = ".".join(sorted(r.revision for r in READERS.values()))
    gate_rule = (
        f"+{descriptor.gate_rule_id}-{descriptor.gate_rule_version}"
        if isinstance(descriptor, GateDescriptor)
        else ""
    )
    robot = (
        f"+robot-{_robot_identity(profile)}+converter-{CONVERTER_VERSION}"
        if descriptor.id in _ROBOT_DEPENDENT
        else ""
    )
    return f"{descriptor.id}-{descriptor.version}{gate_rule}+{readers}+profile-{profile.digest[:12]}{robot}"


def _metadata(result: dict[str, Any]) -> dict[str, Any]:
    """What the batch summary shows about a result, without opening the product."""
    return {
        "status": result["status"],
        "verdict": result.get("verdict"),
        "level": result.get("level"),
        "score": result.get("score", result.get("composite_score")),
    }


def _publish(context: JobContext, result: dict[str, Any]) -> ProcessResult:
    """Write the envelope and describe it; an ``unavailable`` result is a product, an ``error`` one a failure."""
    if result["status"] == "error":
        raise RuntimeError((result.get("diagnostic") or {}).get("reason", "criterion failed"))
    (context.output_dir / RESULT_FILE).write_text(json.dumps(result, indent=2, sort_keys=True))
    return ProcessResult((Payload(RESULT_FILE, RESULT_TYPE),), metadata=_metadata(result))


def _criterion_process(descriptor: CriterionDescriptor, compute: Any, profile: Profile) -> ProcessDefinition:
    """One criterion as a process: the episode reference in, the SDK result envelope out."""

    def run(context: JobContext) -> ProcessResult:
        """Evaluate the criterion on the job's episode."""
        return _publish(context, evaluate_criterion(descriptor, compute, context.episode, profile))

    return ProcessDefinition(
        name=descriptor.id,
        revision=_revision(descriptor, profile),
        schema=f"criterion-result-v{RESULT_SCHEMA_VERSION}",
        run=run,
        description=descriptor.purpose,
        outputs=(RESULT_TYPE,),
    )


def _gate_process(descriptor: GateDescriptor, gate_rule: Any, profile: Profile) -> ProcessDefinition:
    """One gate as a process that scores its members' cached results."""

    def run(context: JobContext) -> ProcessResult:
        """Read each member's product and score them; nothing is recomputed."""
        try:
            members = {
                m: json.loads(context.inputs[m].payload(RESULT_FILE).read_text()) for m in descriptor.members
            }
        except (OSError, ValueError) as exc:
            raise ProcessUnavailable(f"a member result cannot be read: {exc}") from exc
        return _publish(context, apply_gate_rule(descriptor, gate_rule, members, profile))

    return ProcessDefinition(
        name=descriptor.id,
        revision=_revision(descriptor, profile),
        schema=f"gate-result-v{RESULT_SCHEMA_VERSION}",
        run=run,
        description=descriptor.purpose,
        requires=tuple(descriptor.members),
        outputs=(RESULT_TYPE,),
    )


def sdk_definitions(profile: Profile) -> tuple[ProcessDefinition, ...]:
    """Every SDK criterion and gate as a process, judged against ``profile``."""
    validate_minimum_levels(profile)
    criteria = tuple(_criterion_process(d, c, profile) for _, (d, c) in sorted(CRITERIA.items()))
    gates = tuple(_gate_process(d, s, profile) for _, (d, s) in sorted(GATES.items()))
    return criteria + gates
