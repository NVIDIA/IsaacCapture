# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Recording service: submitted samples in, checked and finalized Zarr/MP4 episodes out.

Public API: :class:`RecordingService` configured by :class:`ServiceConfig`. All value types
are recording-owned; the service reaches storage and quality checking only through
``egocap.recording``.
"""

from .models import (
    CalibrationAsset,
    CaptureQcConfig,
    CheckResult,
    CloseResult,
    ConfigurationError,
    Disposition,
    EpisodeInfo,
    EpisodeResult,
    FieldSpec,
    FrozenSessionError,
    NumericSample,
    NumericSourceSpec,
    Outcome,
    PendingEpisode,
    PixelFormat,
    QcConfig,
    QcDecision,
    QualityReport,
    RecordingError,
    RecordingPhase,
    RecordingSnapshot,
    RoutingConfig,
    ServiceConfig,
    SessionInfo,
    SessionNotFoundError,
    SourceCounts,
    StateError,
    SubmissionResult,
    SubmissionStatus,
    ValidationError,
    VideoSample,
    VideoSourceSpec,
)
from .output_scan import OutputScan, SessionOpen, takes_left_behind
from .recording_service import RecordingService, storage_problem

__all__ = [
    "CalibrationAsset",
    "CaptureQcConfig",
    "CheckResult",
    "CloseResult",
    "ConfigurationError",
    "Disposition",
    "EpisodeInfo",
    "EpisodeResult",
    "FieldSpec",
    "FrozenSessionError",
    "NumericSample",
    "NumericSourceSpec",
    "Outcome",
    "OutputScan",
    "PendingEpisode",
    "PixelFormat",
    "QcConfig",
    "QcDecision",
    "QualityReport",
    "RecordingError",
    "RecordingPhase",
    "RecordingService",
    "RecordingSnapshot",
    "RoutingConfig",
    "ServiceConfig",
    "SessionInfo",
    "SessionNotFoundError",
    "SessionOpen",
    "SourceCounts",
    "StateError",
    "SubmissionResult",
    "SubmissionStatus",
    "ValidationError",
    "VideoSample",
    "VideoSourceSpec",
    "storage_problem",
    "takes_left_behind",
]
