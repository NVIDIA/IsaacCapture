# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain values shared by writers and readers of a Human-1M shard: configuration, findings and results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Severity = Literal["warning", "error"]
Effect = Literal["continues", "input_rejected", "publication_blocked"]
Phase = Literal["declaration", "observation", "video", "episode_close", "shard_close"]


@dataclass(frozen=True)
class ValidationFinding:
    """One immutable validation result delivered to ``on_validation``.

    ``episode_index`` and ``frame_index`` are zero-based and None when the issue is wider than that level.
    ``effect`` says whether the writer carried on, refused the attempted operation, or can no longer publish
    the shard as verified.
    """

    destination: Path
    code: str
    severity: Severity
    message: str
    effect: Effect
    phase: Phase
    rule_version: int = 1
    episode_index: int | None = None
    frame_index: int | None = None
    episode_id: str | None = None
    field: str | None = None
    video_id: str | None = None
    source_id: str | None = None
    path: str | None = None
    observed: Any = None
    expected: Any = None
    unit: str | None = None


@dataclass(frozen=True)
class ViewGeometry:
    """Delivered pixel size of one camera view, after any crop, resize or rectification."""

    width: int
    height: int


@dataclass(frozen=True)
class ShardConfig:
    """Shard-level declarations.

    ``layout`` is ``collection`` or ``packaging`` (the latter needs ``vendor_id``). ``fps`` is the nominal
    frame rate of every delivered video. ``views`` maps each full video ID (``observation.images.<name>``,
    letters, digits and underscores) to its delivered pixel size. ``subtask_columns`` maps extra subtask
    column names to ``{"type": ..., "description": ...}``. ``calibration_features`` declares
    ``camera_intrinsics/<cam>`` and per-frame ``camera_extrinsics/T_<i>_<j>`` observation columns.
    ``capture_policy`` overrides recording-health thresholds (a mapping of
    :class:`~data_quality_toolkit.human1m.writer.validator.CapturePolicy` field names); it only matters at
    validation level ``capture`` and above.
    """

    layout: str
    fps: int
    views: Mapping[str, ViewGeometry]
    vendor_id: str | None = None
    subtask_columns: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    calibration_features: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    capture_policy: Mapping[str, float] | None = None


@dataclass(frozen=True)
class Measured:
    """A source value that one real measurement supplied, taken at ``at`` seconds on the episode clock."""

    at: float


@dataclass(frozen=True)
class Interpolated:
    """A source value interpolated between real samples taken at ``before`` and ``after`` (episode seconds)."""

    before: float
    after: float


@dataclass(frozen=True)
class ClockSegment:
    """Maps presented images ``start_index <= i < end_index`` of a video to the episode clock.

    The mapped time of an image with presentation time ``pts`` seconds is
    ``episode_anchor + (pts - pts_anchor) * rate``. ``synced_at`` is when the clock offset was measured, and
    ``uncertainty`` its bound, both in episode seconds; None leaves the assessment unknown.
    """

    start_index: int
    end_index: int
    pts_anchor: float
    episode_anchor: float
    rate: float = 1.0
    synced_at: float | None = None
    uncertainty: float | None = None


@dataclass(frozen=True)
class VideoTiming:
    """What the submitted MP4's presentation times mean.

    ``basis`` is ``"capture"`` when they preserve measured capture spacing, including gaps, and
    ``"playback"`` for a generated timeline. ``segments`` map image indices to the episode clock.
    """

    basis: str
    segments: Sequence[ClockSegment] = ()
