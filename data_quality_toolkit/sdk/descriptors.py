# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Criterion and gate descriptors, and the JSON Schema each criterion's result is validated against.

A descriptor is the published contract of a criterion: its id and version, the evidence it needs, what each metric
means and how the score is formed. The result schema is generated from it, so the documented contract and the
validated one cannot drift apart.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import jsonschema

SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
RESULT_SCHEMA_VERSION = 4

STATUSES = ("completed", "unavailable", "error")
#: A gate's readiness verdict. Criteria carry a score and a level, never a verdict.
VERDICTS = ("Ready", "Partial", "Not Ready", "Incomplete")


@dataclass(frozen=True)
class MetricSpec:
    """One metric a completed criterion reports."""

    type: str
    meaning: str
    units: str
    #: What an absent value means: metrics here are always present on a completed result, or the result is not.
    missing_policy: str
    minimum: float | None = None
    maximum: float | None = None

    def schema(self) -> dict[str, Any]:
        """The metric's JSON Schema fragment."""
        fragment: dict[str, Any] = {"type": self.type, "description": f"{self.meaning} ({self.units})"}
        if self.minimum is not None:
            fragment["minimum"] = self.minimum
        if self.maximum is not None:
            fragment["maximum"] = self.maximum
        return fragment


@dataclass(frozen=True)
class CriterionDescriptor:
    """The contract of one criterion."""

    id: str
    version: str
    purpose: str
    requires: tuple[str, ...]
    optional: tuple[str, ...]
    metrics: dict[str, MetricSpec]
    #: How the 0-1 score is formed, written out so a reader can reproduce it.
    score_formula: str
    #: Fixed parameters of the method (window length, edge policy), part of the contract.
    parameters: dict[str, Any] = field(default_factory=dict)
    #: Fewest assessed streams' worth of evidence below which the criterion is unavailable rather than scored.
    min_coverage: str = "at least one assessable stream"
    files: tuple[str, ...] = ()
    #: What the score means in plain language; scores are unitless, the metrics carry units.
    score_interpretation: str = ""
    #: The level rubric: level number -> what it means. The highest level is "fully met"; 0 is "not met".
    levels: dict[int, str] = field(default_factory=lambda: {0: "not met", 2: "met"})
    #: Whether the criterion reads the delivered observation times; one that does not never has them loaded.
    reads_delivered_times: bool = True
    #: Whether the criterion reads the per-camera acquisition timing summary; only then can damage in it end
    #: the criterion in ``error``, and no other criterion opens it.
    reads_camera_timing: bool = False

    @property
    def max_level(self) -> int:
        """The level that means the criterion is fully met."""
        return max(self.levels)

    def result_schema(self) -> dict[str, Any]:
        """The complete JSON Schema (Draft 2020-12) of this criterion's result."""
        metrics = {
            "type": "object",
            "required": sorted(self.metrics),
            "properties": {name: spec.schema() for name, spec in sorted(self.metrics.items())},
            "additionalProperties": False,
        }
        return {
            "$schema": SCHEMA_DIALECT,
            "$id": f"https://isaaccapture.dev/schemas/data-quality/{self.id}/{self.version}",
            "type": "object",
            "required": [
                "schema_version",
                "episode_id",
                "criterion",
                "profile",
                "profile_digest",
                "source",
                "status",
                "score",
                "level",
                "advisories",
                "metrics",
                "evidence",
                "files",
                "diagnostic",
            ],
            "properties": {
                "schema_version": {"const": RESULT_SCHEMA_VERSION},
                "episode_id": {"type": "string"},
                "criterion": {
                    "type": "object",
                    "required": ["id", "version"],
                    "properties": {"id": {"const": self.id}, "version": {"const": self.version}},
                },
                "profile": {"type": "string"},
                "profile_digest": {"type": "string"},
                "source": {"type": "object", "required": ["episode_revision", "reader"]},
                "status": {"enum": list(STATUSES)},
                "evidence": {"type": "object"},
                "files": {"type": "array"},
                "advisories": {"type": "array", "items": {"type": "string"}},
            },
            "allOf": [
                {
                    "if": {"properties": {"status": {"const": "completed"}}},
                    "then": {
                        "properties": {
                            "score": {"type": "number", "minimum": 0, "maximum": 1},
                            "level": {"enum": sorted(self.levels)},
                            "metrics": metrics,
                            "diagnostic": {"type": "null"},
                        }
                    },
                },
                {
                    "if": {"properties": {"status": {"enum": ["unavailable", "error"]}}},
                    "then": {
                        "properties": {
                            "score": {"type": "null"},
                            "level": {"type": "null"},
                            "diagnostic": {"type": "object", "required": ["reason"]},
                        }
                    },
                },
            ],
        }

    def to_json(self) -> dict[str, Any]:
        """The descriptor as listed by catalog discovery, including its result schema."""
        return {
            "id": self.id,
            "version": self.version,
            "purpose": self.purpose,
            "levels": {str(level): meaning for level, meaning in sorted(self.levels.items())},
            "requires_evidence": list(self.requires),
            "optional_evidence": list(self.optional),
            "metrics": {
                name: {"type": m.type, "meaning": m.meaning, "units": m.units, "missing_policy": m.missing_policy}
                for name, m in sorted(self.metrics.items())
            },
            "score_formula": self.score_formula,
            "parameters": dict(self.parameters),
            "min_coverage": self.min_coverage,
            "score_interpretation": self.score_interpretation,
            "files": list(self.files),
            "result_schema": self.result_schema(),
        }


@dataclass(frozen=True)
class GateDescriptor:
    """The contract of one gate: pinned members, gate rule, applicability and expected behaviour."""

    id: str
    version: str
    purpose: str
    #: Member criterion id -> pinned criterion version; adding or changing a member is a new gate version.
    members: dict[str, str]
    gate_rule_id: str
    gate_rule_version: str
    scoring_rule: str
    min_coverage: str
    score_interpretation: str = ""

    def result_schema(self) -> dict[str, Any]:
        """The JSON Schema (Draft 2020-12) of this gate's result; each member has its own criterion schema."""
        return {
            "$schema": SCHEMA_DIALECT,
            "$id": f"https://isaaccapture.dev/schemas/data-quality/gate/{self.id}/{self.version}",
            "type": "object",
            "required": [
                "schema_version",
                "episode_id",
                "gate",
                "gate_rule",
                "profile",
                "profile_digest",
                "source",
                "status",
                "verdict",
                "composite_score",
                "coverage",
                "limiting",
                "explanation",
                "advisories",
                "failed_criteria",
                "must_have_unmet",
                "diagnostic",
                "members",
            ],
            "properties": {
                "schema_version": {"const": RESULT_SCHEMA_VERSION},
                "gate": {
                    "type": "object",
                    "properties": {"id": {"const": self.id}, "version": {"const": self.version}},
                    "required": ["id", "version"],
                },
                "gate_rule": {
                    "type": "object",
                    "properties": {
                        "id": {"const": self.gate_rule_id},
                        "version": {"const": self.gate_rule_version},
                    },
                    "required": ["id", "version"],
                },
                "status": {"enum": list(STATUSES)},
                "verdict": {"enum": [*VERDICTS, None]},
                "failed_criteria": {"type": "array", "items": {"type": "string"}},
                "must_have_unmet": {"type": "array", "items": {"type": "string"}},
                "composite_score": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                "members": {"type": "object", "required": sorted(self.members)},
            },
            "allOf": [
                {
                    "if": {"properties": {"status": {"const": "completed"}}},
                    "then": {
                        "properties": {"verdict": {"enum": list(VERDICTS)}, "composite_score": {"type": "number"}}
                    },
                },
                {
                    "if": {"properties": {"status": {"const": "error"}}},
                    "then": {
                        "properties": {
                            "diagnostic": {"type": "object", "required": ["reason"]},
                        }
                    },
                },
            ],
        }

    def to_json(self) -> dict[str, Any]:
        """The descriptor as listed by catalog discovery, including its result schema."""
        return {
            "id": self.id,
            "version": self.version,
            "purpose": self.purpose,
            "result_schema": self.result_schema(),
            "members": dict(self.members),
            "gate_rule": {"id": self.gate_rule_id, "version": self.gate_rule_version},
            "scoring_rule": self.scoring_rule,
            "min_coverage": self.min_coverage,
            "score_interpretation": self.score_interpretation,
        }


def validate_result(descriptor: CriterionDescriptor | GateDescriptor, result: dict[str, Any]) -> None:
    """Raise ``jsonschema.ValidationError`` unless ``result`` satisfies the descriptor's schema.

    The result must also survive a JSON round trip unchanged, so a value that would not serialize (NaN, a
    numpy scalar) is caught before publication rather than after.
    """
    jsonschema.Draft202012Validator(descriptor.result_schema()).validate(result)
    try:
        encoded = json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise jsonschema.ValidationError(f"the result is not JSON serializable: {exc}") from exc
    if json.loads(encoded) != result:
        raise jsonschema.ValidationError("the result does not survive a JSON round trip unchanged")
