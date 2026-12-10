# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The SDK's criteria and gates as batch processes.

Each criterion is one process whose product is the SDK's own result envelope (``result.json``); each gate is a
process that requires its member criteria and applies the gate rule to their cached results. The batch adds
scheduling, caching and resume, and no scoring of its own, so a result is the same through the SDK, the batch
or a shard run.

A gate that transforms the episode adds a ``<gate>_prepare`` process that its criteria require, so the derived
product is built once per episode and shared by every check of the gate. Its revision covers only the processor,
its settings and the assets it reads; each criterion and gate revision carries the owning gate's configuration
digest (the whole profile's, for a legacy profile). A changed threshold therefore reruns scoring against the same
prepared product, and a changed processor input or asset rebuilds it. A resume refuses a run planned under other
revisions.
"""

from __future__ import annotations

import json
from typing import Any

from ...sdk.config import Configuration, criterion_owner, resolve_configuration
from ...sdk.conversion.artifact import CONVERTER_VERSION
from ...sdk.conversion.robot import load_robot_profile
from ...sdk.criteria import CRITERIA
from ...sdk.criteria.joint_quality import MEMBERS as JOINT_MEMBERS
from ...sdk.dataset import apply_gate_rule, evaluate_criterion, validate_minimum_levels
from ...sdk.descriptors import RESULT_SCHEMA_VERSION, CriterionDescriptor, GateDescriptor
from ...sdk.errors import EvidenceUnavailable, ValidationError
from ...sdk.gates import GATES
from ...sdk.gates.joint_quality import DESCRIPTOR as JOINT_GATE
from ...sdk.preparation import Preparation
from ...sdk.profile import Profile
from ...sdk.readers import READERS
from ..registry import JobContext, Payload, ProcessDefinition, ProcessResult, ProcessUnavailable

RESULT_FILE = "result.json"
RESULT_TYPE = "criterion_result"
EVIDENCE_FILE = "evidence.json"
PREPARED_TYPE = "prepared"
EVIDENCE_TYPE = "prepared_evidence"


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


def prepare_name(gate_id: str) -> str:
    """The process that prepares episodes for ``gate_id``."""
    return f"{gate_id}_prepare"


def _episode_identity(preparation: Preparation) -> Any:
    """The preparation's per-episode identity, as the SDK computes it, for the job's cache key."""

    def identity(episode: Any) -> str:
        try:
            return preparation.identity(episode)
        except OSError as exc:
            # An unreadable dependency is reported by the processor when the job runs, not by the planner.
            return f"unreadable-{type(exc).__name__}"

    return identity


def _prepare_process(preparation: Preparation) -> ProcessDefinition:
    """A gate's preparation as a process: the episode in, the processor's product and evidence out."""
    processor = preparation.processor

    def run(context: JobContext) -> ProcessResult:
        """Build the product into the staging directory the store publishes."""
        try:
            evidence = dict(preparation.build(context.episode, context.output_dir))
        except EvidenceUnavailable as exc:
            raise ProcessUnavailable(str(exc)) from exc
        (context.output_dir / EVIDENCE_FILE).write_text(json.dumps(evidence, sort_keys=True))
        files = sorted(p for p in context.output_dir.rglob("*") if p.is_file())
        payloads = tuple(
            Payload(rel, EVIDENCE_TYPE if rel == EVIDENCE_FILE else PREPARED_TYPE)
            for rel in (p.relative_to(context.output_dir).as_posix() for p in files)
        )
        return ProcessResult(payloads, metadata={"evidence": evidence})

    return ProcessDefinition(
        name=prepare_name(preparation.gate_id),
        revision=f"{preparation.gate_id}-prepare-{processor.id}-{processor.version}+pre-{preparation.digest[:16]}",
        schema=f"prepared-{processor.id}-v{processor.version}",
        run=run,
        description=f"Prepare episodes for the {preparation.gate_id} gate with {processor.id}.",
        outputs=(EVIDENCE_TYPE,),
        episode_identity=_episode_identity(preparation),
    )


def _criterion_process(
    descriptor: CriterionDescriptor,
    compute: Any,
    profile: Profile,
    preparation: Preparation | None = None,
    unavailable: str | None = None,
) -> ProcessDefinition:
    """One criterion as a process: the episode reference in, the SDK result envelope out.

    With a ``preparation`` the criterion requires its product and reads that instead of the native episode.
    """
    requires = () if preparation is None else (prepare_name(preparation.gate_id),)

    def run(context: JobContext) -> ProcessResult:
        """Evaluate the criterion on the job's episode."""
        prepare = None
        if preparation is not None:
            handle = context.inputs[requires[0]]
            evidence = handle.manifest["metadata"]["evidence"]
            prepare = lambda: preparation.load(context.episode, handle.directory, evidence)  # noqa: E731
        return _publish(context, evaluate_criterion(descriptor, compute, context.episode, profile, prepare))

    return ProcessDefinition(
        name=descriptor.id,
        revision=_revision(descriptor, profile),
        schema=f"criterion-result-v{RESULT_SCHEMA_VERSION}",
        run=run,
        description=descriptor.purpose,
        requires=requires,
        outputs=(RESULT_TYPE,),
        criterion_inputs=None if unavailable is None else (lambda _episode: unavailable),
    )


def _gate_process(
    descriptor: GateDescriptor, gate_rule: Any, profile: Profile, unavailable: str | None = None
) -> ProcessDefinition:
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
        criterion_inputs=None if unavailable is None else (lambda _episode: unavailable),
    )


def sdk_definitions(configuration: Configuration | Profile | None) -> tuple[ProcessDefinition, ...]:
    """Every SDK criterion and gate as a process, judged against ``configuration``.

    A legacy ``Profile`` applies to every gate. A per-gate benchmark enables the gates it has files for; the
    others are planned as unavailable, and a criterion is measured under the configuration of its owning gate.
    """
    config = resolve_configuration(configuration)
    validate_minimum_levels(config.base_profile)
    if config.legacy is None:
        for gate_id, (descriptor, _) in GATES.items():
            foreign = [c for c in descriptor.members if criterion_owner(c) != gate_id]
            if foreign and config.configures(gate_id):
                raise ValidationError(
                    f"gate {gate_id!r} reuses {', '.join(foreign)}, which another gate owns; "
                    "a per-gate configuration needs one owner per criterion"
                )

    def reason(gate_id: str | None) -> str | None:
        return (
            None
            if config.configures(gate_id)
            else f"gate {gate_id!r} is not configured by profile {config.profile_id!r}"
        )

    preparations = {g: config.preparation_for(g) for g in sorted(GATES)}
    prepares = tuple(_prepare_process(p) for p in preparations.values() if p is not None)
    criteria = []
    for criterion_id, (descriptor, compute) in sorted(CRITERIA.items()):
        owner = criterion_owner(criterion_id)
        criteria.append(
            _criterion_process(
                descriptor, compute, config.profile_for(owner), preparations.get(owner), reason(owner)
            )
        )
    gates = tuple(
        _gate_process(d, rule, config.profile_for(g), reason(g)) for g, (d, rule) in sorted(GATES.items())
    )
    return prepares + tuple(criteria) + gates
