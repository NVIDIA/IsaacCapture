# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The two private contracts between the recording service and a per-take storage format.

:class:`DataRecorder` is the live object that records one take: it takes the service's owned samples and seals.
:class:`EpisodeFormat` holds the stateless operations on a take's directory (checks, late attributes, locate,
publish, remove), so a take can be finished or recovered without constructing a recorder.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from egocap.recording.capture_qc import CaptureQcConfig
from egocap.recording.dataset_check import QualityReport
from egocap.recording.episode_layout import EpisodeManifest
from egocap.recording.episode_store import NumericSourceSpec, VideoSourceSpec

from .models import NumericSample, VideoSample


@dataclass(frozen=True)
class TakeContext:
    """What a recorder needs to open one take."""

    pending_dir: Path
    manifest: EpisodeManifest
    numeric_sources: tuple[NumericSourceSpec, ...]
    video_sources: tuple[VideoSourceSpec, ...]


class DataRecorder(Protocol):
    """Records one take. Every method runs on the take's storage thread."""

    def start(self) -> None:
        """Start the per-camera encoders and write the take's identity and encoder options.

        A failure is raised and the recorder stays valid; the service owns the cleanup and calls ``abandon`` (a
        take that failed to start) or ``abort``, so ``start`` need not release what it had already started.
        """

    def append(self, sample: NumericSample | VideoSample) -> None:
        """Consume one owned sample in admission order.

        An exception is terminal for the take: a storage append may have written part of the sample, so the
        service keeps the evidence and never retries it.
        """

    def seal(self) -> dict[str, int]:
        """Finish every file durably; the per-source counts only if every step succeeded."""

    def abort(self) -> bool:
        """Finish the encoders of a take whose data is kept; True only if each confirmed release."""

    def abandon(self) -> bool:
        """Stop the encoders of a take whose data is being removed; True only if none is left."""


class FormatInputsError(ValueError):
    """A format cannot record this take for a reason the operator can fix; the message says what to do."""


class EpisodeFormat(Protocol):
    """The operations that depend on how a take was written."""

    kind: str

    def unavailable(self, manifest: EpisodeManifest) -> list[str]:
        """What the format cannot record this take without; empty when it can. Raises ``FormatInputsError`` when
        it cannot say, for a reason worded for the operator."""

    def open_recorder(self, context: TakeContext) -> DataRecorder:
        """Create the pending directory and the recorder that fills it (encoders are started separately)."""

    def check_integrity(
        self,
        pending_dir: Path,
        numeric: tuple[NumericSourceSpec, ...],
        video: tuple[VideoSourceSpec, ...],
        required_sources: tuple[str, ...],
        expected_counts: Mapping[str, int],
        stand_aside: Callable[[], None] | None = None,
        posed_rows: Mapping[str, tuple[str, ...]] | None = None,
    ) -> QualityReport:
        """Check a sealed take's data (the storage-integrity contract).

        ``posed_rows`` is ``QcConfig.posed_rows`` by source: the rows of a required source that count as data.
        """

    def check_capture(self, pending_dir: Path, policy: CaptureQcConfig) -> QualityReport:
        """Judge a sealed take's capture quality."""

    def write_attributes(self, episode_dir: Path, attributes: dict[str, object]) -> None:
        """Merge attributes into a sealed take durably."""

    def locate(self, session_path: Path, manifest: EpisodeManifest) -> str:
        """``"pending"`` or ``"final"``: where the take's owned directory is."""

    def finalize(self, session_path: Path, manifest: EpisodeManifest) -> Path:
        """Publish the pending directory at its final place; a repeat after a crash returns the owned path."""

    def discardable_pending(self, session_path: Path, manifest: EpisodeManifest) -> Path | None:
        """Validate discard ownership without changing the take or its durable intent."""

    def remove(self, session_path: Path, manifest: EpisodeManifest) -> None:
        """Delete only this take's pending data."""
