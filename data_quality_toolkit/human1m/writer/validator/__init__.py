# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation levels and the rules that run above ``integrity``.

The writer owns the callback, buffering and publication; this package owns rule evaluation and its per-shard
state. See ``README.md`` for the API; the documentation site lists every rule.
"""

from __future__ import annotations

import itertools
import logging
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import closing
from .backlog import Backlog, BacklogLost
from .policy import CapturePolicy
from .rules import DEFAULT_LEVEL, LEVELS, RULES, Rule, level_rank
from .tracking import EpisodeTracking, compact_row
from .video import VideoWorker, check_timing

if TYPE_CHECKING:
    from ..core import EpisodeWriter, ShardWriter
    from ..tables import ShardSink

logger = logging.getLogger("isaaccapture.human1m.writer")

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
        self._backlog: Backlog | None = None
        self._marks: dict[int, threading.Event] = {}
        self._mark_ids = itertools.count()
        self._tracker: threading.Thread | None = None
        #: ``(episode index, field)`` pairs already reported by the numeric readback.
        self.numeric_reported: set[tuple[int, str]] = set()

    def enabled(self, code: str) -> bool:
        """True when ``code`` runs at this shard's level. Unregistered codes are integrity rules."""
        rule = RULES.get(code)
        return rule is None or rule.rank <= self.rank

    def start(self) -> None:
        if self.capture:
            self._worker = VideoWorker(self.shard, self.policy)
            # Tracking rules run behind the row writer; a bounded backlog spills to staging when they lag.
            self._backlog = Backlog(self.shard.staging / ".rows")
            self._tracker = threading.Thread(target=self._track, name="human1m-validator-tracking", daemon=True)
            self._tracker.start()

    @property
    def peak_backlog(self) -> int:
        """Most rows ever waiting for the tracking rules."""
        return 0 if self._backlog is None else self._backlog.peak

    def _track(self) -> None:
        backlog = self._backlog
        while True:
            try:
                item = backlog.get()
            except BacklogLost as gone:
                self._tracking_lost(gone)
                continue
            if item is None:
                break
            owner, payload = item  # an episode index and a row batch, or None and a mark id (both picklable)
            if owner is None:
                try:
                    self._marks.pop(payload).set()
                except Exception:  # noqa: BLE001 - a rule must never break recording
                    logger.exception("tracking rules failed")
                continue
            for row in payload:
                try:
                    if not self.shard._cancelled:
                        self.shard.episodes[owner].tracking.observe(row)
                except Exception as error:  # noqa: BLE001 - a rule must never break recording
                    logger.exception("tracking rules failed")
                    self.shard.emit(
                        "writer.io_failed",
                        f"tracking rules failed: {type(error).__name__}: {error}",
                        phase="observation",
                        effect="publication_blocked",
                        hard=True,
                        episode=self.shard.episodes[owner],
                        frame_index=row["frame_index"],
                    )
                self.shard._frame_validated(owner, row["frame_index"])

    def _tracking_lost(self, gone: BacklogLost) -> None:
        """Rows or marks were lost from the spill: block publication and release everything that waits."""
        logger.exception("tracking rules lost queued rows")
        try:
            self.shard.emit(
                "writer.io_failed",
                f"tracking rules lost queued rows: {gone}",
                phase="observation",
                effect="publication_blocked",
                hard=True,
            )
        finally:
            for key in list(self._marks):
                mark = self._marks.pop(key, None)
                if mark is not None:
                    mark.set()
            self.shard._release_waiters(failed=True)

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

    def rows_written(self, episode: EpisodeWriter, rows: list[dict[str, Any]]) -> bool:
        """Hand stored rows to the tracking rules without waiting; False when no rule will read them."""
        if episode.tracking is None or self._backlog is None:
            return False
        self._backlog.put((episode.index, [compact_row(row) for row in rows]), weight=len(rows))
        return True

    def await_tracking(self, episode: EpisodeWriter) -> None:
        """Wait, off the producer path, until the rules have seen every row handed over for ``episode``."""
        if self._backlog is None or episode.tracking is None:
            return
        mark = threading.Event()
        key = next(self._mark_ids)
        self._marks[key] = mark
        self._backlog.put((None, key))
        while not mark.wait(0.1):
            if self.shard._cancelled:
                return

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
            self.await_tracking(episode)
            closing.close_capture(self.shard, episode, stamps, decoded)

    def audit_episode(self, episode: EpisodeWriter, rows_path: Path) -> None:
        if self.audit and rows_path.exists():
            closing.audit_episode(self.shard, episode, rows_path)

    def audit_shard(self, sink: ShardSink) -> None:
        if self.audit:
            closing.audit_shard(self.shard, sink)

    def stop(self, *, cancel: bool = False) -> None:
        """Finish queued rules (or drop them when ``cancel``), then end the helper threads."""
        if self._backlog is not None:
            self._backlog.close()
            if self._tracker is not None and threading.current_thread() is not self._tracker:
                self._tracker.join()
            self._backlog.release()
        if self._worker is not None:
            self._worker.stop(cancel=cancel)
