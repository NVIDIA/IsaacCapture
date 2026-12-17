# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scoring profile: which streams are required, their configured rates, the minimum rate
threshold and the must-have levels.

A profile is data, not code. Every result names the profile it was judged against and the batch cache key
includes the profile's digest, so changing a limit never reuses an older verdict.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .errors import ValidationError


def _is_number(value: Any) -> bool:
    """A finite real number; booleans, NaN and infinities are not."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class StreamProfile:
    """What one stream is expected to do. A stream the profile does not mention is required and has no rate."""

    required: bool = True
    #: The configured recording rate in Hz; without it the stream's rate is not assessed.
    expected_hz: float | None = None


@dataclass(frozen=True)
class Profile:
    """The streams and limits a take is judged against."""

    profile_id: str = "default/v1"
    streams: Mapping[str, StreamProfile] = field(default_factory=dict)
    #: The streams ``minimum_camera_rate`` measures. ``None`` uses the video sources the recording's own
    #: configuration declares.
    camera_streams: tuple[str, ...] | None = None
    #: A camera whose average rate is strictly below this fraction of its configured rate is rejected.
    minimum_rate_threshold: float = 0.86
    #: Must-have criteria: criterion id -> the lowest level that counts as met. A gate reports any that are unmet.
    minimum_levels: Mapping[str, int] = field(default_factory=dict)
    #: Settings of the ``joint_quality`` gate: ``robot_profile`` (path), ``solver``, ``fps`` and the per-criterion
    #: ``budgets``. ``None`` when the profile does not grade joint quality; the gate is then unavailable.
    joint_quality: Mapping[str, Any] | None = None
    #: Set on a per-gate view of a benchmark configuration: that gate's effective settings and configuration
    #: digest. A legacy profile leaves both unset and is identified by its own fields.
    config: Mapping[str, Any] = field(default_factory=dict)
    gate_digest: str | None = None

    def stream(self, name: str) -> StreamProfile:
        """The profile of one stream, defaulting to required with no configured rate."""
        return self.streams.get(name, StreamProfile())

    def to_json(self) -> dict[str, Any]:
        """A canonical, JSON-serializable form."""
        data = asdict(self)
        data["streams"] = {name: asdict(sp) for name, sp in sorted(self.streams.items())}
        data["minimum_levels"] = dict(sorted(self.minimum_levels.items()))
        data["camera_streams"] = None if self.camera_streams is None else list(self.camera_streams)
        data["joint_quality"] = None if self.joint_quality is None else json.loads(json.dumps(self.joint_quality))
        data.pop("gate_digest")
        if not data["config"] or self.gate_digest is not None:
            data.pop("config")
        return data

    @property
    def digest(self) -> str:
        """A short fingerprint of every limit, for cache keys; a gate view carries its gate's digest."""
        if self.gate_digest is not None:
            return self.gate_digest[:12]
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()[:12]

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Profile:
        """Build a profile from its JSON form.

        Raises ``ValidationError`` for anything that is not a well-formed profile: a non-object, unknown or
        mistyped fields, a malformed stream entry, or an impossible rate or floor.
        """
        if not isinstance(data, Mapping):
            raise ValidationError("a profile must be a JSON object")
        unknown = sorted(
            set(data)
            - {
                "profile_id",
                "streams",
                "camera_streams",
                "minimum_rate_threshold",
                "minimum_levels",
                "joint_quality",
            }
        )
        if unknown:
            raise ValidationError(f"unknown profile fields: {', '.join(unknown)}")
        raw = data.get("streams") or {}
        if not isinstance(raw, Mapping):
            raise ValidationError("profile streams must be an object of stream name to settings")
        streams = {}
        for name, spec in raw.items():
            if not isinstance(name, str) or not isinstance(spec, Mapping):
                raise ValidationError(f"stream {name!r}: settings must be an object keyed by a stream name")
            try:
                streams[name] = StreamProfile(**spec)
            except TypeError as exc:
                raise ValidationError(f"invalid stream profile {name!r}: {exc}") from exc
        values: dict[str, Any] = {
            k: v for k, v in data.items() if k in ("profile_id", "minimum_rate_threshold", "minimum_levels")
        }
        if "camera_streams" in data and data["camera_streams"] is not None:
            names = data["camera_streams"]
            if not isinstance(names, list | tuple) or not all(isinstance(n, str) and n for n in names):
                raise ValidationError("camera_streams must be a list of stream names")
            values["camera_streams"] = tuple(names)
        if data.get("joint_quality") is not None:
            if not isinstance(data["joint_quality"], Mapping):
                raise ValidationError("joint_quality must be an object")
            values["joint_quality"] = dict(data["joint_quality"])
        profile = cls(streams=streams, **values)
        profile.validate()
        return profile

    def validate(self) -> None:
        """Raise ``ValidationError`` for a field of the wrong type or a limit that cannot be applied."""
        if not isinstance(self.profile_id, str) or not self.profile_id:
            raise ValidationError("profile_id must be a non-empty string")
        floor = self.minimum_rate_threshold
        if not _is_number(floor) or not 0 < floor <= 1:
            raise ValidationError("minimum_rate_threshold must be a number in (0, 1]")
        if not isinstance(self.minimum_levels, Mapping) or not all(
            isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0
            for k, v in self.minimum_levels.items()
        ):
            raise ValidationError("minimum_levels must be an object of criterion id to a non-negative integer")
        budgets = (self.joint_quality or {}).get("budgets") or {}
        if not isinstance(budgets, Mapping):
            raise ValidationError("joint_quality.budgets must be an object")
        minimum, full = budgets.get("minimum_fraction", 0.85), budgets.get("full_fraction", 0.95)
        if not (_is_number(minimum) and _is_number(full) and 0 < minimum <= full <= 1):
            raise ValidationError(
                "joint_quality.budgets fractions must be numbers with 0 < minimum_fraction <= full_fraction <= 1"
            )
        for name, stream in self.streams.items():
            if not isinstance(stream.required, bool):
                raise ValidationError(f"stream {name!r}: required must be true or false")
            hz = stream.expected_hz
            if hz is not None and not (_is_number(hz) and hz > 0):
                raise ValidationError(f"stream {name!r}: expected_hz must be a positive number")

    @classmethod
    def load(cls, path: Path) -> Profile:
        """Read a profile from a JSON file."""
        try:
            return cls.from_json(json.loads(Path(path).read_text()))
        except (OSError, ValueError) as exc:
            raise ValidationError(f"profile {path} cannot be read: {exc}") from exc
