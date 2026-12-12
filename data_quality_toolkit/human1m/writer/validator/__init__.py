# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation levels and the rules that run above ``integrity``.

The writer owns the callback, buffering and publication; this package owns rule evaluation and its per-shard
state. See ``README.md`` for the API and ``checks.md`` for every rule.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import closing
from .policy import CapturePolicy
from .rules import DEFAULT_LEVEL, LEVELS, RULES, Rule, level_rank
from .tracking import EpisodeTracking
from .video import VideoWorker, check_timing

if TYPE_CHECKING:
    from ..core import EpisodeWriter, ShardWriter
    from ..tables import ShardSink

__all__ = [
    "DEFAULT_LEVEL",
    "LEVELS",
    "RULES",
    "CapturePolicy",
    "Rule",
    "Validator",
    "check_timing",
    "level_rank",
]


class Validator:
    """Per-shard rule state. Level ``integrity`` creates no helper thread and evaluates nothing here."""

    def __init__(self, shard: ShardWriter, level: str, policy: CapturePolicy) -> None:
        self.shard, self.level, self.policy = shard, level, policy
        self.rank = level_rank(level)
        self.capture = self.rank >= 1
        self.audit = self.rank >= 2
        self._worker: VideoWorker | None = None
        #: ``(episode index, field)`` pairs already reported by the numeric readback.
        self.numeric_reported: set[tuple[int, str]] = set()

    def enabled(self, code: str) -> bool:
        """True when ``code`` runs at this shard's level. Unregistered codes are integrity rules."""
        rule = RULES.get(code)
        return rule is None or rule.rank <= self.rank

    def start(self) -> None:
        if self.capture:
            self._worker = VideoWorker(self.shard, self.policy)

    # -- setup -------------------------------------------------------------------------------------------------
    def free_gib(self, parent: Path) -> float | None:
        """Free space at ``parent`` in GiB when the rule applies, else None."""
        if not self.capture:
            return None
        try:
            return shutil.disk_usage(parent).free / 2**30
        except OSError:
            return None

    # -- episode and frames ------------------------------------------------------------------------------------
    def episode_started(self, episode: EpisodeWriter) -> None:
        episode.tracking = None
        if self.capture:
            episode.tracking = EpisodeTracking(self.policy, self._tracking_emit(episode))

    def _tracking_emit(self, episode: EpisodeWriter):
        def emit(code: str, message: str, **where: Any) -> None:
            self.shard.emit(code, message, severity="warning", effect="continues", episode=episode, **where)

        return emit

    def rows_written(self, episode: EpisodeWriter, rows: list[dict[str, Any]]) -> None:
        if episode.tracking is not None:
            for row in rows:
                episode.tracking.observe(row)

    # -- video -------------------------------------------------------------------------------------------------
    def video_reserved(self, episode: EpisodeWriter, video_id: str, path: Path) -> None:
        if self._worker is not None:
            self._worker.watch(episode, video_id, path)

    def video_closed(self, episode: EpisodeWriter, video_id: str, *, analyse: bool) -> None:
        """The video was submitted (``analyse``) or reported failed: stop watching its file."""
        if self._worker is None:
            return
        self._worker.unwatch(episode, video_id)
        if analyse:
            self._worker.analyse(episode, video_id)
        else:
            episode.videos[video_id]["capture_done"].set()

    def await_video(self, episode: EpisodeWriter, video_id: str) -> None:
        entry = episode.videos.get(video_id)
        if entry is None or self._worker is None:
            return
        while not entry["capture_done"].wait(0.1):
            if self.shard._cancelled:
                return

    def close_admission(self) -> None:
        if self._worker is not None:
            self._worker.unwatch_all()

    # -- episode close -----------------------------------------------------------------------------------------
    def episode_verified(self, episode: EpisodeWriter, stamps: np.ndarray, decoded: dict[str, int]) -> None:
        if self.capture:
            closing.close_capture(self.shard, episode, stamps, decoded)

    def audit_episode(self, episode: EpisodeWriter, rows_path: Path) -> None:
        if self.audit and rows_path.exists():
            closing.audit_episode(self.shard, episode, rows_path)

    def audit_shard(self, sink: ShardSink) -> None:
        if self.audit:
            closing.audit_shard(self.shard, sink)

    def stop(self, *, cancel: bool = False) -> None:
        if self._worker is not None:
            self._worker.stop(cancel=cancel)
