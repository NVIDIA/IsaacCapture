# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The native EgoCap recorder: Zarr arrays and MP4 files through the native ``EpisodeStore``.

This is the default and the existing on-disk layout; nothing here changes what the store writes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import cv2

from egocap.recording.capture_qc import CaptureQcConfig, check_capture_quality
from egocap.recording.dataset_check import QualityReport, check_episode
from egocap.recording.episode_layout import (
    IDENTITY_ATTR,
    EpisodeManifest,
    discardable_pending,
    finalize_episode_dir,
    locate_episode,
    remove_owned_episode,
    write_episode_attributes,
)
from egocap.recording.episode_store import EpisodeStore, NumericSourceSpec, VideoSourceSpec

from .models import NumericSample, PixelFormat, VideoSample
from .recorder import DataRecorder, TakeContext

KIND = "egocap"


class EgoCapDataRecorder:
    """Wraps the native store: identity and options at start, typed-sample dispatch, release delegated."""

    def __init__(self, store: EpisodeStore, manifest: EpisodeManifest) -> None:
        """Hold ``store``, the already created pending store of ``manifest``'s take."""
        self.store = store
        self._manifest = manifest

    def start(self) -> None:
        """Start the encoders, then record the take's identity and the effective encoder options."""
        self.store.start_encoders()
        self.store.write_attributes(
            {
                IDENTITY_ATTR: self._manifest.episode_id,
                "session_id": self._manifest.session_id,
                "video_encoder_options": self.store.encoder_options,
            }
        )

    def append(self, sample: NumericSample | VideoSample) -> None:
        """Append one sample to the store; an RGB image is converted to BGR once."""
        if isinstance(sample, NumericSample):
            self.store.append_numeric(
                sample.source, sample.capture_time, sample.receive_time, sample.fields, sample.source_sequence
            )
            return
        frame = sample.image
        if sample.pixel_format is PixelFormat.RGB8:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        self.store.append_video(
            sample.source,
            frame,
            sample.capture_time,
            sample.receive_time,
            sample.intrinsics,
            sample.source_sequence,
        )

    def seal(self) -> dict[str, int]:
        """Finish the store; the per-source counts."""
        return self.store.seal()

    def abort(self) -> bool:
        """Finish the encoders of a kept take."""
        return self.store.abort()

    def abandon(self) -> bool:
        """Stop the encoders of a take being removed."""
        return self.store.abandon()


class NativeFormat:
    """The native layout; each operation is the existing function, looked up in this module when called."""

    kind = KIND

    @staticmethod
    def unavailable(manifest: EpisodeManifest) -> list[str]:
        """The native format needs nothing beyond the sources."""
        return []

    @staticmethod
    def open_recorder(context: TakeContext) -> DataRecorder:
        """Create the pending Zarr directory and its store."""
        return EgoCapDataRecorder(
            EpisodeStore(context.pending_dir, context.numeric_sources, context.video_sources), context.manifest
        )

    @staticmethod
    def check_integrity(
        pending_dir: Path,
        numeric: tuple[NumericSourceSpec, ...],
        video: tuple[VideoSourceSpec, ...],
        required_sources: tuple[str, ...],
        expected_counts: Mapping[str, int],
        stand_aside: Callable[[], None] | None = None,
        posed_rows: Mapping[str, tuple[str, ...]] | None = None,
    ) -> QualityReport:
        """The integrity check of a sealed native take."""
        return check_episode(
            pending_dir, numeric, video, required_sources, expected_counts, stand_aside, posed_rows
        )

    @staticmethod
    def check_capture(pending_dir: Path, policy: CaptureQcConfig) -> QualityReport:
        """The capture-quality check of a sealed native take."""
        return check_capture_quality(pending_dir, policy)

    @staticmethod
    def write_attributes(episode_dir: Path, attributes: dict[str, object]) -> None:
        """Merge attributes into a sealed native take."""
        write_episode_attributes(episode_dir, attributes)

    @staticmethod
    def locate(session_path: Path, manifest: EpisodeManifest) -> str:
        """Where the take's owned directory is."""
        return locate_episode(session_path, manifest)

    @staticmethod
    def finalize(session_path: Path, manifest: EpisodeManifest) -> Path:
        """Publish the pending directory at its final place."""
        return finalize_episode_dir(session_path, manifest)

    @staticmethod
    def discardable_pending(session_path: Path, manifest: EpisodeManifest) -> Path | None:
        """Validate native ownership before the service records a discard intent."""
        return discardable_pending(session_path, manifest)

    @staticmethod
    def remove(session_path: Path, manifest: EpisodeManifest) -> None:
        """Delete only this take's pending data."""
        remove_owned_episode(session_path, manifest)
