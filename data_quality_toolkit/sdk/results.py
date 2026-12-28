# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The result envelope every criterion and gate returns, built in one place so entry points cannot disagree."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .descriptors import RESULT_SCHEMA_VERSION, CriterionDescriptor, GateDescriptor
from .profile import Profile
from .refs import EpisodeRef


def source_block(ref: EpisodeRef, reader_id: str, reader_revision: str) -> dict[str, Any]:
    """What the result was computed from: the episode's source revision and the reader that mapped it."""
    return {
        "episode_revision": ref.revision,
        "reader": {"id": reader_id, "revision": reader_revision},
    }


def criterion_result(
    descriptor: CriterionDescriptor,
    ref: EpisodeRef,
    profile: Profile,
    reader: tuple[str, str],
    *,
    status: str,
    score: float | None = None,
    level: int | None = None,
    advisories: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
    diagnostic: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A criterion's result envelope. A non-completed status carries a null score and level by contract."""
    completed = status == "completed"
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "episode_id": ref.episode_id,
        "criterion": {"id": descriptor.id, "version": descriptor.version},
        "profile": profile.profile_id,
        "profile_digest": profile.digest,
        "source": source_block(ref, *reader),
        "status": status,
        "score": score if completed else None,
        "level": level if completed else None,
        "advisories": list(advisories or []),
        "metrics": metrics or {},
        "evidence": evidence or {},
        "files": [],
        "diagnostic": None if completed else (diagnostic or {"reason": "no reason recorded"}),
    }


def gate_result(
    descriptor: GateDescriptor, members: Mapping[str, dict[str, Any]], profile: Profile, **fields: Any
) -> dict[str, Any]:
    """A gate's result envelope; ``fields`` set the outcome (status, verdict, composite_score, explanation ...).

    The episode and source come from the first member, which ``apply_gate_rule`` has already checked are shared.
    """
    first = next(iter(members.values()))
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "episode_id": first["episode_id"],
        "gate": {"id": descriptor.id, "version": descriptor.version},
        "gate_rule": {"id": descriptor.gate_rule_id, "version": descriptor.gate_rule_version},
        "profile": profile.profile_id,
        "profile_digest": profile.digest,
        "source": first["source"],
        "status": "unavailable",
        "verdict": None,
        "composite_score": None,
        "coverage": {"missing_evidence": [], "unassessed_optional": []},
        "limiting": None,
        "explanation": "",
        "advisories": [],
        "failed_criteria": [],
        "must_have_unmet": [],
        "diagnostic": None,
        "members": dict(members),
        **fields,
    }
