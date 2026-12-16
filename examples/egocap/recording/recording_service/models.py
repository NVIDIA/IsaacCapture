# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Value types for the recording service: configuration, samples, results and errors.

Everything here is recording-owned. Samples carry measured payloads and timestamps only;
nothing describes where a sample came from, how it was acquired, or whether it is
"live" -- the service treats every sample identically.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from egocap.recording.capture_qc import CaptureQcConfig, QcDecision
from egocap.recording.dataset_check import CheckResult, Outcome, QualityReport
from egocap.recording.episode_store import FieldSpec, NumericSourceSpec, VideoSourceSpec
from egocap.recording.route import RoutingConfig

__all__ = [
    "CaptureQcConfig",
    "CheckResult",
    "CalibrationAsset",
    "CloseResult",
    "ConfigurationError",
    "Disposition",
    "EpisodeInfo",
    "EpisodeResult",
    "FieldSpec",
    "NumericSample",
    "NumericSourceSpec",
    "Outcome",
    "PendingEpisode",
    "PixelFormat",
    "QcConfig",
    "QcDecision",
    "QualityReport",
    "RecordingError",
    "RecordingPhase",
    "RecordingSnapshot",
    "RoutingConfig",
    "ServiceConfig",
    "SessionInfo",
    "SourceCounts",
    "StateError",
    "SubmissionResult",
    "SubmissionStatus",
    "ValidationError",
    "VideoSample",
    "VideoSourceSpec",
]


class RecordingError(Exception):
    """Base class for every error the recording service raises on purpose."""


class ConfigurationError(RecordingError):
    """The configuration cannot be recorded with; raised before any effect."""


class SessionNotFoundError(ConfigurationError):
    """The session asked for is not under the recording output."""


class FrozenSessionError(ConfigurationError):
    """A session cannot be reopened: what it froze (source declarations, calibration files) no longer matches."""


class ValidationError(RecordingError):
    """A submitted sample does not match its declared source schema."""


class StateError(RecordingError):
    """The call is not allowed in the service's current state."""


class RecordingPhase(Enum):
    """Where the single recording lifecycle currently is."""

    IDLE = "IDLE"
    STARTING = "STARTING"
    RECORDING = "RECORDING"
    STOPPING = "STOPPING"
    FINALIZING = "FINALIZING"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    CLOSED = "CLOSED"


class SubmissionStatus(Enum):
    """Ordinary outcomes of submitting a sample; invalid input raises instead."""

    ACCEPTED = "ACCEPTED"
    FULL = "FULL"


class Disposition(Enum):
    """What ultimately happened to an episode's data."""

    KEPT = "KEPT"
    # Kept, but finalized in the quarantine folder because the capture checks marked it bad.
    QUARANTINED = "QUARANTINED"
    REJECTED = "REJECTED"
    DISCARDED = "DISCARDED"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    # Not an end: the take is sealed on disk and its checks have not ended. Its verdict follows.
    CHECKING = "CHECKING"


class PixelFormat(Enum):
    """Channel order of a submitted 8-bit, 3-channel image."""

    RGB8 = "rgb8"
    BGR8 = "bgr8"


@dataclass(frozen=True)
class QcConfig:
    """Quality policy. ``required_sources`` must contain data (a failed integrity check rejects the take).

    ``capture`` adds capture-quality checks over the sealed recording; ``None`` records them as SKIPPED.
    ``not_required_when_exempt`` names the required sources a take exempt from those checks may leave empty.
    ``posed_rows`` pairs a required source with the joint-stack fields a row must hold a pose in to count as
    its data; a source not named counts every row (see the service README).
    """

    required_sources: tuple[str, ...] = ()
    capture: CaptureQcConfig | None = None
    not_required_when_exempt: tuple[str, ...] = ()
    posed_rows: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class CalibrationAsset:
    """A caller-supplied calibration file copied into the session as ``name`` (never discovered or synthesized)."""

    name: str
    path: Path
    required: bool = True
    #: Whether the asset's name is part of the configuration a take is held to when it is finished later. False
    #: for a file that only describes a session and changes nothing about how its data is laid out or read: a
    #: take recorded before the file existed is then still of this configuration, and can be recovered.
    in_configuration: bool = True


@dataclass(frozen=True)
class ServiceConfig:
    """Everything the service needs to record: destination, source schemas, queue size, QC and deadlines."""

    output_root: Path
    numeric_sources: tuple[NumericSourceSpec, ...] = ()
    video_sources: tuple[VideoSourceSpec, ...] = ()
    qc: QcConfig = QcConfig()
    # Samples (not bytes) the single episode queue holds. Memory is bounded by queue_capacity times the largest
    # sample, e.g. 512 x one 1280x800 RGB frame (~3 MB) is about 1.5 GB. When the queue is full, submit_sample
    # returns FULL and consumes nothing: the recording and the service stay consistent, but a caller that ignores
    # FULL silently loses that sample (accepted == written still holds, so integrity checks cannot see the gap).
    # A caller must treat FULL as backpressure: wait and resubmit the same sample. If the encoder cannot keep up
    # at the submission rate, FULL repeats and a size-based or per-source budget would be needed before live use.
    queue_capacity: int = 512
    close_deadline_seconds: float = 30.0
    # True finalizes a take the capture checks marked bad at <output_root>/_quarantine/<session>/episode_<N>
    # instead of with the session's kept takes; False keeps it in place, flagged.
    quarantine: bool = False
    calibration_assets: tuple[CalibrationAsset, ...] = ()
    latency: dict[str, float] | None = None
    # None keeps the single-session layout (<session>/episode_N). Set, kept episodes are routed to
    # <output_root>/<Studio>/<timestamp>/episode_<k> and each group carries native dataset-level totals.
    routing: RoutingConfig | None = None
    # This station's configured identity (e.g. "Station 04"), written into each new session's
    # config.yaml meta.egocap_station_name so analytics tools (count_daily_trajectories.py) can map
    # a recorded session back to the station that produced it. None skips the write entirely.
    station_label: str | None = None
    # By source name, the declarations that source had in takes still on disk. A waiting take whose record
    # matches this configuration with one of them in the source's place is finished by that one, so a source
    # that gains a field strands no take. Nothing is recorded by them, and they are part of no digest.
    earlier_layouts: Mapping[str, tuple[NumericSourceSpec, ...]] = field(default_factory=dict)

    @property
    def earlier_numeric_sources(self) -> tuple[tuple[NumericSourceSpec, ...], ...]:
        """Each whole ``numeric_sources`` a take on disk may be laid out by: this one with one source's earlier
        declaration in that source's place."""
        return tuple(
            tuple(earlier if spec.name == name else spec for spec in self.numeric_sources)
            for name, layouts in self.earlier_layouts.items()
            for earlier in layouts
        )


@dataclass(frozen=True)
class NumericSample:
    """One row for a numeric source: named fields matching the source schema exactly, plus timestamps."""

    source: str
    capture_time: float
    receive_time: float
    fields: Mapping[str, Any]
    #: What stretch of the source this sample belongs to, as (scope, identity): the scope says what the identity
    #: covers. ``"clock_mapping"``: the mapping epoch that placed the time. ``"host_clock"``: the capture
    #: connection of a source polled on this host's clock, not the device behind it. ``"capture_session"``: the
    #: transport session, which says nothing about the device. A change of identity within a take is a break.
    #: None means the producer gave no evidence, which is not a claim of continuity.
    continuity: tuple[str, str | int] | None = None
    #: The producer's own sequence number for this sample, or None when it gives none (stored as -1).
    source_sequence: int | None = None


@dataclass(frozen=True)
class VideoSample:
    """One decoded camera frame (uint8, height x width x 3) with timestamps and per-frame intrinsics."""

    source: str
    image: np.ndarray
    pixel_format: PixelFormat
    capture_time: float
    receive_time: float
    intrinsics: np.ndarray | None = None
    #: As on ``NumericSample``: (scope, identity) of the stretch this frame belongs to, or None for no evidence.
    continuity: tuple[str, str | int] | None = None
    #: As on ``NumericSample``.
    source_sequence: int | None = None


@dataclass(frozen=True)
class SessionInfo:
    """An open session and where its data lives."""

    session_id: str
    output_root: Path
    session_path: Path


@dataclass(frozen=True)
class EpisodeInfo:
    """A started episode and its pending location."""

    session_id: str
    episode_id: str
    episode_index: int
    pending_path: Path


@dataclass(frozen=True)
class SubmissionResult:
    """Whether a sample was accepted (with its per-source admission index) or the queue was full."""

    status: SubmissionStatus
    source_name: str
    admission_index: int | None


@dataclass(frozen=True)
class SourceCounts:
    """Samples accepted into the queue versus rows/frames confirmed written, for one source."""

    source_name: str
    accepted: int
    written: int


@dataclass(frozen=True)
class EpisodeResult:
    """The real outcome of stopping, discarding or recovering an episode."""

    session_id: str
    episode_id: str
    episode_index: int
    disposition: Disposition
    final_path: Path | None
    pending_path: Path | None
    counts: tuple[SourceCounts, ...]
    duration_seconds: float
    quality: QualityReport | None
    issues: tuple[str, ...] = ()
    # What capture quality decided: None until a decision is made (a take discarded before the check, or not yet
    # checked); a take discarded or retained after the decision keeps it. ``capture_quality`` is the per-check
    # evidence behind it. Separate from ``quality`` (storage integrity) and from ``disposition``.
    qc_decision: QcDecision | None = None
    capture_quality: QualityReport | None = None
    # The kept output's slot in its routed group (None when not routed or not kept); ``episode_index`` stays the
    # attempt identity and never changes, so a rejected attempt leaves no gap in the output numbering.
    output_index: int | None = None
    # Where a quarantined take was finalized. Separate from ``final_path`` so that no consumer of published
    # output takes a quarantined take for one.
    quarantine_path: Path | None = None


@dataclass(frozen=True)
class PendingEpisode:
    """An episode on disk that waits for someone: unresolved, or rejected with its data kept.

    ``storage_phase`` is WRITING, SEALED or CHECKED for an unresolved episode, which must be recovered or
    discarded before the session records again. It is REJECTED for an episode the integrity check rejected
    whose data is still on disk: that one blocks nothing, cannot be recovered, and can be discarded.
    """

    session_id: str
    episode_id: str
    episode_index: int
    pending_path: Path
    storage_phase: str
    recoverable: bool
    issues: tuple[str, ...] = ()
    # What the take was recorded as, for a caller that lists pending takes to an operator.
    task: str = ""
    operator: str = ""
    duration_seconds: float = 0.0
    # The notes the recorder kept in the take's manifest (``issues`` holds only why it is pending now), and the
    # finalization intent recorded with its checks, which is what a recovery would finish; None before the checks.
    recorded_issues: tuple[str, ...] = ()
    finalization: str | None = None
    # True once a discard of the episode was started: its data may be partly gone, so it can only be discarded.
    discard_requested: bool = False
    # True for a record found in a session directory it was not written for (a copied or renamed directory).
    # It is listed so it can be seen; ``session_id`` and ``episode_id`` then name the directory it was found in,
    # ``written_for`` is the session the record names, and no command acts on it.
    misplaced: bool = False
    written_for: str = ""
    # True for a recoverable take that is still to be judged and was recorded under other checking rules than
    # the ones in force (thresholds, the quarantine switch, the checking algorithm): a recovery judges it by
    # today's and its record then names them.
    settings_changed: bool = False


@dataclass(frozen=True)
class CloseResult:
    """Whether every resource was actually released, and what is still unfinished if not."""

    released: bool
    unfinished_episode_ids: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecordingSnapshot:
    """Immutable recording facts at one moment."""

    session: SessionInfo | None
    phase: RecordingPhase
    episode: EpisodeInfo | None
    counts: tuple[SourceCounts, ...] = ()
    last_result: EpisodeResult | None = None
    pending: tuple[PendingEpisode, ...] = ()
    issues: tuple[str, ...] = field(default=())
