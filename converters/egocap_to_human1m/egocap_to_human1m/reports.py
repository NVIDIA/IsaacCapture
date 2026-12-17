# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured reports returned by every operation and printed as JSON by the command line."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

SEVERITIES = ("error", "warning", "info")


@dataclass
class Finding:
    """One observation about a take or a delivery. An ``error`` blocks the requested operation."""

    code: str
    message: str
    severity: str = "error"
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def blocking(self) -> bool:
        return self.severity == "error"


@dataclass
class TakeReport:
    """What one native take contributed: identity, size, evidence, omissions and findings."""

    source: str
    episode_id: str | None = None
    #: Where ``episode_id`` came from: ``recorded`` (the take's own), ``supplied`` (the delivery file) or
    #: ``derived`` (from the take's content digest).
    episode_id_origin: str | None = None
    frames: int = 0
    findings: list[Finding] = field(default_factory=list)
    streams: dict[str, Any] = field(default_factory=dict)
    omissions: list[dict[str, Any]] = field(default_factory=list)
    source_hashes: dict[str, str] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(f.blocking for f in self.findings)

    def add(self, code: str, message: str, severity: str = "error", **detail: Any) -> None:
        self.findings.append(Finding(code, message, severity, detail))


@dataclass
class Report:
    """Result of ``inspect``, ``convert`` or ``validate``. ``ok`` means the operation passed its blocking checks."""

    operation: str
    takes: list[TakeReport] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    shards: list[str] = field(default_factory=list)
    output: str | None = None
    policy: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(f.blocking for f in self.findings) and all(t.ok for t in self.takes)

    def add(self, code: str, message: str, severity: str = "error", **detail: Any) -> None:
        self.findings.append(Finding(code, message, severity, detail))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["ok"] = self.ok
        for take, original in zip(out["takes"], self.takes, strict=True):
            take["ok"] = original.ok
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str)
