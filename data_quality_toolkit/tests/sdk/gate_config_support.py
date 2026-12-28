# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A test-only gate whose preparation transforms the episode, and a writer for its benchmark directory.

The ``offset`` processor reads a model file that names a table file relative to itself (the nested reference),
and an optional per-episode ``calibration.json`` beside the session directory (a dependency the episode revision
does not cover). Its product is the total sample count scaled by ``gain`` plus the table's offset and bias.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.config import GATE_SETTINGS, GateSettings
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.errors import EvidenceUnavailable, ValidationError
from data_quality_toolkit.sdk.gates import GATES
from data_quality_toolkit.sdk.gates.readiness import readiness
from data_quality_toolkit.sdk.preparation import PASSTHROUGH, PrepareRequest, Processor
from data_quality_toolkit.sdk.readers import human1m
from data_quality_toolkit.sdk.storage import file_digest
from sdk_support import Ep, write_shard


def make_episode(path: Path, streams: Mapping[str, Any]) -> Path:
    """A one-episode Human-1M shard at ``path`` named after it, storing the first stream's times."""
    times = next(iter(streams.values()))
    return write_shard(path, [Ep(path.name, times=times)])


GATE = "prep_gate"
TOTAL, STREAMS = "prep_total", "prep_streams"


class OffsetProcessor(Processor):
    """Counts samples through a model file; records each build so tests can assert how often it ran."""

    id = "offset"
    version = "1"
    path_settings = ("model",)

    def __init__(self) -> None:
        self.builds: list[str] = []
        self.failures: list[BaseException] = []
        #: Called at the start of each build, to change files while a run is in progress.
        self.during_build: Callable[[], None] | None = None

    def parse(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(settings) - {"model", "gain"})
        if unknown:
            raise ValidationError(f"unknown settings: {', '.join(unknown)}")
        if settings.get("model") is None:
            raise ValidationError("model is required")
        gain = settings.get("gain", 1.0)
        if isinstance(gain, bool) or not isinstance(gain, int | float) or gain <= 0:
            raise ValidationError("gain must be a positive number")
        return {"model": settings["model"], "gain": float(gain)}

    def _table(self, model: Path) -> Path:
        return model.parent / json.loads(model.read_text())["table"]

    def assets(self, settings: Mapping[str, Any]) -> list[Path]:
        model = Path(settings["model"])
        return [model, self._table(model)]

    def _calibration(self, request: PrepareRequest) -> Path:
        return request.episode.path.parent / "calibration.json"

    def episode_dependencies(self, request: PrepareRequest) -> Mapping[str, str]:
        path = self._calibration(request)
        return {"calibration": file_digest(path)} if path.is_file() else {}

    def build(self, request: PrepareRequest, output_dir: Path) -> Mapping[str, Any]:
        if self.failures:
            raise self.failures.pop(0)
        self.builds.append(request.episode.episode_id)
        if self.during_build is not None:
            self.during_build()
        data = human1m.read(request.episode)
        table = json.loads(self._table(Path(request.settings["model"])).read_text())
        bias = 0.0
        if self._calibration(request).is_file():
            bias = json.loads(self._calibration(request).read_text())["bias"]
        samples = sum(len(t) for t in data.timestamps.values())
        total = samples * request.settings["gain"] + table["offset"] + bias
        # Names the framework also uses for its own bookkeeping: the processor owns its directory outright.
        (output_dir / "evidence.json").write_text("processor-owned")
        (output_dir / "prepared.json").write_text(json.dumps({"total": total}))
        return {"streams": len(data.timestamps)}

    def load(self, request: PrepareRequest, directory: Path, evidence: Mapping[str, Any]) -> Any:
        return {**json.loads((directory / "prepared.json").read_text()), "streams": evidence["streams"]}


def _criterion(criterion_id: str) -> sdk.CriterionDescriptor:
    return sdk.CriterionDescriptor(
        id=criterion_id,
        version="1.0",
        purpose="Test criterion over a prepared episode.",
        requires=(),
        optional=(),
        metrics={"value": sdk.MetricSpec("number", "A measured value", "units", "always present", 0)},
        score_formula="score = min(1, value / budget)",
    )


def _parse_gate(raw: Mapping[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(raw) - {"budget"})
    if unknown:
        raise ValidationError(f"unknown settings: {', '.join(unknown)}")
    budget = raw.get("budget", 100)
    if isinstance(budget, bool) or not isinstance(budget, int | float) or budget <= 0:
        raise ValidationError("budget must be a positive number")
    return {"budget": budget}


def install(reserve) -> OffsetProcessor:
    """Register the test gate and its criteria; ``reserve`` restores the registries at teardown."""
    processor = OffsetProcessor()
    descriptors = {c: _criterion(c) for c in (TOTAL, STREAMS)}

    def total(data: Mapping[str, Any], profile: sdk.Profile) -> dict[str, Any]:
        budget = profile.config["budget"]
        score = min(1.0, data["total"] / budget)
        return {
            "status": "completed",
            "score": score,
            "level": 2 if score >= 1.0 else 0,
            "metrics": {"value": data["total"]},
            "evidence": {"budget": budget},
        }

    def streams(data: Mapping[str, Any], profile: sdk.Profile) -> dict[str, Any]:
        if not data["streams"]:
            raise EvidenceUnavailable("no streams")
        return {
            "status": "completed",
            "score": 1.0,
            "level": 2,
            "metrics": {"value": data["streams"]},
            "evidence": {},
        }

    descriptor = sdk.GateDescriptor(
        id=GATE,
        version="1.0",
        purpose="Test gate over a prepared episode.",
        members={TOTAL: "1.0", STREAMS: "1.0"},
        gate_rule_id="prep_rule",
        gate_rule_version="1.0",
        scoring_rule="composite = the lower member score",
        min_coverage="both members completed",
    )

    def rule(members: Mapping[str, dict[str, Any]], profile: sdk.Profile) -> dict[str, Any]:
        levels = {c: m["level"] for c, m in members.items()}
        verdict, failed, unmet = readiness(levels, {c: 2 for c in members}, profile.minimum_levels)
        result = sdk.gate_result(descriptor, members, profile, verdict=verdict, failed_criteria=failed)
        result["must_have_unmet"] = unmet
        if any(m["status"] != "completed" for m in members.values()):
            return {**result, "explanation": "a member did not complete"}
        composite = min(m["score"] for m in members.values())
        return {**result, "status": "completed", "composite_score": composite, "explanation": f"{composite:.3f}"}

    for key, compute in ((TOTAL, total), (STREAMS, streams)):
        reserve(CRITERIA, key)
        sdk.register_criterion(descriptors[key], compute)
    reserve(GATES, GATE)
    reserve(GATE_SETTINGS, GATE)
    sdk.register_gate(descriptor, rule, GateSettings(parse=_parse_gate, processors=(PASSTHROUGH, processor)))
    return processor


def write_bundle(
    root: Path,
    *,
    budget: float = 100,
    gain: float = 1.0,
    offset: float = 3.0,
    timing: dict[str, Any] | None = None,
    gate: bool = True,
) -> Path:
    """Write a benchmark directory: identity, an optional Timing file, and the test gate with its assets."""
    (root / "gates").mkdir(parents=True, exist_ok=True)
    (root / "profile.json").write_text(json.dumps({"schema_version": 2, "profile_id": "bench/v1"}))
    if timing is not None:
        (root / "gates" / "timing.json").write_text(json.dumps({"schema_version": 1, **timing}))
    if gate:
        (root / "models" / "tables").mkdir(parents=True, exist_ok=True)
        (root / "models" / "tables" / "offset.json").write_text(json.dumps({"offset": offset}))
        (root / "models" / "model.json").write_text(json.dumps({"table": "tables/offset.json"}))
        (root / "gates" / f"{GATE}.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "budget": budget,
                    "preprocessing": {"processor": "offset", "model": "../models/model.json", "gain": gain},
                }
            )
        )
    return root
