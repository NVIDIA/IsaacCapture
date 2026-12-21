# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Video rules: open-file progress, and capture cadence and clock mapping from submitted timing.

One helper thread per shard (levels ``capture`` and above) polls reserved files and analyses submitted
videos, so file I/O and ``ffprobe`` never run on the capture thread.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ...types import ClockSegment, VideoTiming
from .. import media
from .policy import CapturePolicy

if TYPE_CHECKING:
    from ..core import EpisodeWriter, ShardWriter

logger = logging.getLogger("isaaccapture.human1m.writer")
_MAX_SAMPLE_BYTES = 1 << 28


@dataclass
class Capture:
    """Capture-basis image times of one submitted video, on the episode clock when fully mapped."""

    times: np.ndarray
    mapped: bool
    #: Largest segment uncertainty, or None when any segment does not state one.
    uncertainty: float | None


def check_timing(timing: Any, frame_count: int) -> str | None:
    """A message for the first malformed part of ``timing``, or None. Runs at every level."""
    if not isinstance(timing, VideoTiming):
        return "timing must be a VideoTiming"
    if timing.basis not in ("capture", "playback"):
        return "timing.basis must be 'capture' or 'playback'"
    if not isinstance(timing.omitted_frames, int) or isinstance(timing.omitted_frames, bool):
        return "timing.omitted_frames must be an integer"
    if timing.omitted_frames < 0:
        return "timing.omitted_frames must not be negative"
    try:
        segments = list(timing.segments)
    except TypeError:
        return "timing.segments must be a sequence"
    for seg in segments:
        if not isinstance(seg, ClockSegment):
            return "timing.segments must hold ClockSegment values"
        numbers = (seg.start_index, seg.end_index)
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in numbers):
            return "segment indices must be integers"
        if not 0 <= seg.start_index < seg.end_index <= frame_count:
            return f"segment [{seg.start_index}, {seg.end_index}) lies outside the {frame_count} submitted images"
        values = [seg.pts_anchor, seg.episode_anchor, seg.rate]
        values += [v for v in (seg.synced_at, seg.uncertainty) if v is not None]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in values):
            return "segment times must be finite numbers"
        if seg.rate <= 0 or (seg.uncertainty is not None and seg.uncertainty < 0):
            return "segment rate must be positive and uncertainty nonnegative"
    return None


def _looks_like_sample(head: bytes) -> bool:
    """True when ``head`` begins like a coded sample: a length-prefixed NAL unit or an AV1 temporal delimiter."""
    if len(head) >= 5:
        length = int.from_bytes(head[:4], "big")
        if 0 < length <= _MAX_SAMPLE_BYTES and not head[4] & 0x80:
            return True
    return head[:2] == b"\x12\x00"


def has_image_data(path: Path) -> bool:
    """True when the MP4 file holds a first readable sample.

    A sample is an ``mdat`` payload (progressive file) or the ``mdat`` that follows a complete ``moof`` (movie
    fragment) whose first bytes begin like a coded sample. Metadata alone, or an arbitrary payload, is not
    output. Only box headers and a few payload bytes are read.
    """
    try:
        size = path.stat().st_size
        with open(path, "rb") as handle:
            pos, fragment_open = 0, False
            while pos + 8 <= size:
                handle.seek(pos)
                head = handle.read(16)
                length, kind, header = int.from_bytes(head[:4], "big"), head[4:8], 8
                if length == 1 and len(head) == 16:
                    length, header = int.from_bytes(head[8:16], "big"), 16
                elif length == 0:
                    length = size - pos
                if length < header:
                    return False
                if kind == b"moof":
                    fragment_open = pos + length > size
                elif kind == b"mdat":
                    start = pos + header
                    handle.seek(start)
                    return (
                        not fragment_open
                        and min(pos + length, size) > start
                        and _looks_like_sample(handle.read(5))
                    )
                pos += length
    except OSError:
        return False
    return False


def map_times(pts: np.ndarray, segments: list[ClockSegment]) -> tuple[np.ndarray, bool]:
    """``(image times, fully mapped)``: episode-clock times when the segments cover every image, else the PTS."""
    out = np.full(len(pts), np.nan)
    for seg in segments:
        sl = slice(seg.start_index, seg.end_index)
        out[sl] = seg.episode_anchor + (pts[sl] - seg.pts_anchor) * seg.rate
    return (out, True) if len(pts) and not np.isnan(out).any() else (pts.copy(), False)


class VideoWorker:
    """Polls reserved files and analyses submitted videos on one thread."""

    def __init__(self, shard: ShardWriter, policy: CapturePolicy) -> None:
        self.shard, self.policy = shard, policy
        self._watch: dict[tuple[int, str], dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._tasks: queue.Queue = queue.Queue()
        self._cancelled = False
        self._ended = threading.Event()
        # Analysis can wait on a slow ffprobe, so live-file deadlines run on a thread of their own.
        self._thread = threading.Thread(target=self._run, name="human1m-validator", daemon=True)
        self._monitor = threading.Thread(target=self._watch_files, name="human1m-validator-monitor", daemon=True)
        self._thread.start()
        self._monitor.start()

    # -- called by the writer ----------------------------------------------------------------------------------
    def watch(self, episode: EpisodeWriter, video_id: str, path: Path) -> None:
        now = time.monotonic()
        with self._lock:
            self._watch[(episode.index, video_id)] = {
                "episode": episode, "video_id": video_id, "path": path, "t0": now, "size": 0, "growth": now,
                "seen": False, "late": False, "stalled": False,
            }  # fmt: skip

    def unwatch(self, episode: EpisodeWriter, video_id: str) -> None:
        with self._lock:
            self._watch.pop((episode.index, video_id), None)

    def unwatch_all(self) -> None:
        with self._lock:
            self._watch.clear()

    def analyse(self, episode: EpisodeWriter, video_id: str) -> None:
        self._tasks.put((episode, video_id))

    def stop(self, *, cancel: bool = False) -> None:
        """Finish queued analyses (or drop them when ``cancel``), then end the thread."""
        self._cancelled = self._cancelled or cancel
        self.unwatch_all()
        self._ended.set()
        self._tasks.put(None)
        if threading.current_thread() not in (self._thread, self._monitor):
            self._thread.join()
            self._monitor.join()

    # -- thread ------------------------------------------------------------------------------------------------
    def _run(self) -> None:
        while (task := self._tasks.get()) is not None:
            episode, video_id = task
            entry = episode.videos[video_id]
            try:
                if not self._cancelled:
                    self._analyse(episode, video_id, entry)
            except Exception as error:  # noqa: BLE001 - a rule must never break recording
                logger.exception("video timing analysis failed for %s", video_id)
                try:  # a skipped analysis must not let the shard publish as if it had passed
                    self.shard.emit(
                        "writer.io_failed",
                        f"video analysis of {video_id} failed: {type(error).__name__}: {error}",
                        phase="episode_close",
                        effect="publication_blocked",
                        hard=True,
                        episode=episode,
                        video_id=video_id,
                    )
                finally:
                    entry["capture_done"].set()
                continue
            entry["capture_done"].set()

    def _watch_files(self) -> None:
        while not self._ended.wait(self.policy.monitor_interval_s):
            try:
                self._poll()
            except Exception:  # noqa: BLE001 - a rule must never break recording
                logger.exception("video file monitoring failed")

    def _poll(self) -> None:
        now = time.monotonic()
        with self._lock:
            states = list(self._watch.values())
        due: list[tuple] = []
        for state in states:
            try:
                size = os.stat(state["path"]).st_size
            except OSError:
                size = 0
            if not state["seen"] and size > 0 and has_image_data(state["path"]):
                state["seen"], state["growth"] = True, now
            if state["seen"] and size != state["size"]:
                state["growth"], state["stalled"] = now, False
            state["size"] = size
            if not state["seen"] and not state["late"] and now - state["t0"] > self.policy.first_output_deadline_s:
                state["late"] = True
                due.append(("late", state, now - state["t0"], size))
            elif state["seen"] and not state["stalled"] and now - state["growth"] > self.policy.stall_s:
                state["stalled"] = True
                due.append(("stalled", state, now - state["growth"], size))
        if self._cancelled:
            return
        for kind, state, seconds, size in due:
            episode, video_id = state["episode"], state["video_id"]
            with self._lock:
                if self._watch.get((episode.index, video_id)) is not state:
                    continue
            if kind == "late":
                self._emit(
                    "video.first_output_late", episode, video_id,
                    f"{video_id} had no readable image data {seconds:.3g} s after reservation "
                    f"({size} bytes on disk; file-content measurement)",
                    seconds, self.policy.first_output_deadline_s, path=state["path"],
                )  # fmt: skip
            else:
                self._emit(
                    "video.output_stalled", episode, video_id,
                    f"{video_id} file stopped growing for {seconds:.3g} s (file-size measurement; "
                    "encoder buffering can delay it)",
                    seconds, self.policy.stall_s, path=state["path"],
                )  # fmt: skip

    def _emit(self, code, episode, video_id, message, observed, expected, *, unit="s", path=None, **where) -> None:
        rel = None
        if path is not None:
            try:
                rel = str(Path(path).relative_to(self.shard.staging))
            except ValueError:
                rel = Path(path).name
        self.shard.emit(
            code, message, phase=where.pop("phase", "video"), severity="warning", effect="continues",
            episode=episode, video_id=video_id, observed=observed, expected=expected, unit=unit, path=rel, **where,
        )  # fmt: skip

    # -- analysis ----------------------------------------------------------------------------------------------
    def _analyse(self, episode: EpisodeWriter, video_id: str, entry: dict[str, Any]) -> None:
        timing = entry.get("timing")
        if timing is None or timing.basis != "capture":
            return
        raw = media.presentation_times(entry["path"])
        if raw is None:
            return
        pts = np.asarray(raw)
        segments = sorted(timing.segments, key=lambda s: s.start_index)
        if any(not 0 <= s.start_index < s.end_index <= len(pts) for s in segments):
            return  # the file holds fewer images than reported; video.frame_count_mismatch already blocks it
        times, mapped = map_times(pts, segments)
        # A mapping with any segment of unknown uncertainty has unknown uncertainty: it is never taken as zero.
        known = [s.uncertainty for s in segments if s.uncertainty is not None]
        uncertainty = max(known) if segments and len(known) == len(segments) else None
        entry["capture"] = Capture(times, mapped, uncertainty)
        self._mapping(episode, video_id, segments, pts, times)
        self._cadence(episode, video_id, times)

    def _mapping(self, episode, video_id, segments, pts, times) -> None:
        p = self.policy
        reported: set[str] = set()

        def once(code, message, index, observed, expected, unit="s"):
            if code not in reported:
                reported.add(code)
                self._emit(code, episode, video_id, message, observed, expected, unit=unit, frame_index=int(index))

        for seg in segments:
            if seg.uncertainty is not None and seg.uncertainty > p.mapping_uncertainty_s:
                once(
                    "timing.mapping_uncertainty",
                    f"{video_id} clock mapping from image {seg.start_index} "
                    f"is uncertain by {seg.uncertainty:.3g} s",
                    seg.start_index, seg.uncertainty, p.mapping_uncertainty_s,
                )  # fmt: skip
            if seg.synced_at is not None:
                mapped = (
                    seg.episode_anchor + (pts[[seg.start_index, seg.end_index - 1]] - seg.pts_anchor) * seg.rate
                )
                age = float(np.max(np.abs(mapped - seg.synced_at)))
                if age > p.mapping_age_s:
                    once(
                        "timing.mapping_age",
                        f"{video_id} clock mapping from image {seg.start_index} "
                        f"is applied {age:.3g} s from its measurement",
                        seg.start_index, age, p.mapping_age_s,
                    )  # fmt: skip
        for a, b in zip(segments, segments[1:], strict=False):
            if a.end_index != b.start_index:
                once(
                    "timing.segment_boundary",
                    f"{video_id} segments {'overlap' if b.start_index < a.end_index else 'leave a gap'}: "
                    f"one ends at {a.end_index}, the next starts at {b.start_index}",
                    min(a.end_index, b.start_index), b.start_index, a.end_index, "image index",
                )  # fmt: skip
                continue
            last = a.episode_anchor + (pts[a.end_index - 1] - a.pts_anchor) * a.rate
            first = b.episode_anchor + (pts[b.start_index] - b.pts_anchor) * b.rate
            if first <= last:
                once(
                    "timing.segment_boundary",
                    f"{video_id} mapped capture time moves backward across image {b.start_index}: "
                    f"{last:.6g} s then {first:.6g} s",
                    b.start_index, [float(last), float(first)], "increasing",
                )  # fmt: skip

    def _cadence(self, episode, video_id, times) -> None:
        p, fps = self.policy, self.shard.config.fps
        n = len(times)
        span = float(times[-1] - times[0]) if n > 1 else 0.0
        if span < p.rate_span_s:
            self._emit(
                "video.rate_span", episode, video_id,
                f"{video_id} spans {span:.3g} s, too short to judge its capture rate", span, p.rate_span_s,
            )  # fmt: skip
            return
        measured = (n - 1) / span
        if measured < fps * p.rate_ratio:
            self._emit(
                "video.capture_rate", episode, video_id,
                f"{video_id} captured at {measured:.3g} fps", measured, fps * p.rate_ratio, unit="fps",
            )  # fmt: skip
        deviation = abs(measured - fps) / fps
        if deviation > p.rate_deviation:
            self._emit(
                "video.rate_deviation", episode, video_id,
                f"{video_id} averages {measured:.3g} fps against {fps} fps nominal ({deviation:.1%} off)",
                measured, fps, unit="fps",
            )  # fmt: skip
        drops = np.maximum(np.rint(np.diff(times) * fps) - 1, 0)
        ends = times[1:]
        worst, start, low = 0.0, 0, 0
        running = np.cumsum(drops)
        for hi in range(len(drops)):
            while ends[hi] - ends[low] >= p.gap_window_s:
                low += 1
            total = running[hi] - (running[low - 1] if low else 0)
            if total > worst:
                worst, start = float(total), low
        if worst > p.gap_drops:
            self._emit(
                "video.capture_gap", episode, video_id,
                f"{video_id} lost about {worst:.0f} images within {p.gap_window_s:g} s "
                f"(about {float(drops.sum()):.0f} over the take)",
                worst, p.gap_drops, unit="estimated drops", frame_index=int(start),
            )  # fmt: skip
