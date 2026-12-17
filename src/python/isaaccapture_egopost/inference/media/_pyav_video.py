# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Multi-threaded PyAV chunked video streaming and bounded-RAM random access.

Provides:
- ``iter_video_chunks_pyav``: sequential multi-threaded PyAV H.264/HEVC/MPEG4
  decoder yielding bounded chunks of ``(frames_bgr, frame_pts, keyframe_pts)``
  from a background prefetch thread (queue depth 2 by default) so video decode
  overlaps GPU compute. Falls back to ``video_io.read_video_frames_batched``
  when display rotation metadata is non-zero or ``EGOHAND_RUNTIME_PROFILE`` is
  ``"release"``.
- ``SeekablePyAVFrames``: sequence-like random-access frame view backed by an
  LRU cache, stateful keyframe PTS seek, and forward decode to exact
  ``frame_pts[t]`` for bounded-RAM on-demand verification.
"""

from __future__ import annotations

import queue
import threading
from collections import OrderedDict, deque
from collections.abc import Iterator, Sequence
from itertools import chain
from math import atan2, degrees
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import video_io
from .errors import VideoDecodeError
from .runtime_profile import get_runtime_profile

try:
    import av
except ImportError:  # pragma: no cover - optional when PyAV is unavailable
    av = None

_DONE = object()
_ERROR = object()


def _get_display_rotation(source: Any) -> int:
    """Read display rotation from a PyAV stream or decoded frame."""
    side_data = getattr(source, "side_data", None) or {}
    # PyAV 13 exposes degrees on the stream, but a native int32[9] on the frame.
    if isinstance(side_data, dict):
        matrix = side_data.get("DISPLAYMATRIX", side_data.get("displaymatrix"))
    else:
        matrix = next((s for s in side_data if s.type.name == "DISPLAYMATRIX"), None)
    if matrix is not None and not isinstance(matrix, (int, float, str)):
        try:
            values = np.frombuffer(matrix, dtype=np.int32, count=9)
            matrix = degrees(atan2(-float(values[1]), float(values[0])))
        except (TypeError, ValueError):
            matrix = None
    metadata = getattr(source, "metadata", None) or {}
    for angle in (getattr(source, "rotation", None), matrix, metadata.get("rotate")):
        if angle is None:
            continue
        try:
            mod_angle = float(angle) % 360.0
        except (TypeError, ValueError):
            continue
        if 1e-3 < mod_angle < 360.0 - 1e-3:
            return round(mod_angle) % 360 or 1
    return 0


def _prepare_decode(container: Any, stream: Any, threads: int) -> Iterator | None:
    """Return the unconsumed decode iterator, or None for the rotated fallback."""
    if _get_display_rotation(stream):
        return None
    stream.thread_type = "AUTO"
    stream.thread_count = threads
    frames = container.decode(stream)
    # PyAV 13 reports rotation on the stream. Keep decoding on the producer
    # thread when the stream API is available.
    if getattr(stream, "side_data", None) is not None:
        return frames
    # Newer PyAV exposes the display matrix only on decoded frames. Reuse the
    # first frame so the probe neither drops a PTS nor requires a second pass.
    first = next(frames, None)
    if first is None:
        return iter(())
    if _get_display_rotation(first):
        return None
    return chain((first,), frames)


def _put_with_stop(
    out_queue: queue.Queue,
    item: Any,
    stop_event: threading.Event,
) -> bool:
    """Enqueue ``item`` while periodically polling ``stop_event`` to prevent deadlock."""
    while not stop_event.is_set():
        try:
            out_queue.put(item, timeout=0.05)
            return True
        except queue.Full:
            continue
    return False


def _iter_fallback_chunks(
    video_path: str,
    chunk_size: int,
    max_frames: int | None,
) -> Iterator[tuple[list[np.ndarray], list[int], list[int]]]:
    """Stream chunks through ``video_io.read_video_frames_batched``."""
    for batch in video_io.read_video_frames_batched(
        video_path, chunk_size, max_frames=max_frames
    ):
        frames_bgr = [frame for _, frame in batch]
        frame_pts = [int(frame_idx) for frame_idx, _ in batch]
        keyframe_pts = [0] * len(frames_bgr)
        yield frames_bgr, frame_pts, keyframe_pts


def iter_video_chunks_pyav(
    video_path: str | Path,
    chunk_size: int = 64,
    *,
    threads: int = 8,
    prefetch_chunks: int = 2,
    max_frames: int | None = None,
) -> Iterator[tuple[list[np.ndarray], list[int], list[int]]]:
    """Stream BGR video frames in bounded chunks using multi-threaded PyAV.

    Decoded chunks are prefetched on a background thread into a bounded queue
    (``prefetch_chunks=2`` by default) so CPU decoding overlaps downstream GPU
    inference while capping peak host RAM.

    When ``EGOHAND_RUNTIME_PROFILE == "release"``, when PyAV is unavailable, or
    when the video stream carries non-zero display rotation metadata, this
    function falls back transparently to ``video_io.read_video_frames_batched``.

    Args:
        video_path: Path to the input video file.
        chunk_size: Maximum number of frames per yielded chunk.
        threads: Decoder thread count passed to PyAV/FFmpeg.
        prefetch_chunks: Bounded prefetch queue depth (in chunks).
        max_frames: Optional hard limit on total decoded frames.

    Yields:
        Tuples ``(frames_bgr, frame_pts, keyframe_pts)`` where:
        - ``frames_bgr``: List of ``(H, W, 3)`` ``uint8`` BGR numpy arrays.
        - ``frame_pts``: List of integer presentation timestamps (or frame
          indices on fallback).
        - ``keyframe_pts``: List of integer preceding keyframe PTS values for
          each frame (for :class:`SeekablePyAVFrames`).
    """
    for name, value in (
        ("chunk_size", chunk_size),
        ("threads", threads),
        ("prefetch_chunks", prefetch_chunks),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if max_frames is not None:
        if isinstance(max_frames, bool) or not isinstance(max_frames, int):
            raise ValueError("max_frames must be an integer or None")
        if max_frames <= 0:
            return

    path_str = str(video_path)

    # Release builds must exclusively use the approved restricted FFmpeg backend.
    if get_runtime_profile().name == "release" or av is None:
        yield from _iter_fallback_chunks(path_str, chunk_size, max_frames)
        return

    container = av.open(path_str)
    try:
        if not container.streams.video:
            raise VideoDecodeError(f"Input has no video stream: {path_str}")
        stream = container.streams.video[0]
        frames = _prepare_decode(container, stream, threads)
    except BaseException:
        container.close()
        raise

    # Rotated videos fall back to video_io so display orientation matches OpenCV/FFmpeg.
    if frames is None:
        container.close()
        yield from _iter_fallback_chunks(path_str, chunk_size, max_frames)
        return

    chunk_queue: queue.Queue = queue.Queue(maxsize=prefetch_chunks)
    stop_event = threading.Event()

    def _producer() -> None:
        frames_bgr: list[np.ndarray] = []
        frame_pts_list: list[int] = []
        keyframe_pts_list: list[int] = []
        last_kf_pts: int | None = None
        decoded = 0
        try:
            for frame in frames:
                if stop_event.is_set():
                    return
                if frame.pts is not None:
                    pts = int(frame.pts)
                elif frame.dts is not None:
                    pts = int(frame.dts)
                else:
                    pts = decoded
                if frame.key_frame or last_kf_pts is None:
                    last_kf_pts = pts
                frames_bgr.append(frame.to_ndarray(format="bgr24"))
                frame_pts_list.append(pts)
                keyframe_pts_list.append(last_kf_pts)
                decoded += 1

                if len(frames_bgr) == chunk_size:
                    if not _put_with_stop(
                        chunk_queue,
                        (frames_bgr, frame_pts_list, keyframe_pts_list),
                        stop_event,
                    ):
                        return
                    frames_bgr = []
                    frame_pts_list = []
                    keyframe_pts_list = []

                if max_frames is not None and decoded >= max_frames:
                    break

            if frames_bgr and not stop_event.is_set():
                if not _put_with_stop(
                    chunk_queue,
                    (frames_bgr, frame_pts_list, keyframe_pts_list),
                    stop_event,
                ):
                    return
            _put_with_stop(chunk_queue, _DONE, stop_event)
        except BaseException as exc:  # noqa: BLE001 - propagate to consumer
            _put_with_stop(chunk_queue, (_ERROR, exc), stop_event)
        finally:
            container.close()

    worker = threading.Thread(
        target=_producer,
        name="egohand-pyav-prefetch",
        daemon=True,
    )
    try:
        worker.start()
    except BaseException:
        container.close()
        raise

    try:
        while True:
            item = chunk_queue.get()
            if item is _DONE:
                return
            if isinstance(item, tuple) and len(item) == 2 and item[0] is _ERROR:
                raise item[1]
            yield item
    finally:
        stop_event.set()
        while True:
            try:
                chunk_queue.get_nowait()
            except queue.Empty:
                break
        # Producer polls stop_event every 50 ms in _put_with_stop and on every
        # decoded frame; bound the join so a wedged decoder cannot block exit.
        worker.join(timeout=5.0)


class SeekablePyAVFrames:
    """Bounded-RAM random-access BGR frame sequence backed by PyAV PTS seek.

    Implements ``__len__`` and ``__getitem__`` with an LRU cache (default 32
    frames, keeping RAM well below 300 MiB even at 1920x1456), stateful forward
    decoding within the same GOP (zero redundant seeks for nearby indices), and
    exact keyframe PTS seeking across GOP boundaries.

    Args:
        video_path: Path to the input video file.
        frame_pts: 1D array/sequence of per-frame PTS values recorded during
            sequential decoding.
        keyframe_pts: 1D array/sequence of per-frame preceding keyframe PTS
            values aligned with ``frame_pts``.
        cache_size: Maximum number of decoded BGR frames held in the LRU cache.
        threads: Decoder thread count for PyAV seek/decode.
    """

    def __init__(
        self,
        video_path: str | Path,
        frame_pts: np.ndarray | Sequence[int],
        keyframe_pts: np.ndarray | Sequence[int],
        *,
        cache_size: int = 32,
        threads: int = 4,
    ) -> None:
        if (
            isinstance(cache_size, bool)
            or not isinstance(cache_size, int)
            or cache_size < 0
        ):
            raise ValueError("cache_size must be a non-negative integer")
        if isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0:
            raise ValueError("threads must be a positive integer")

        pts_arr = np.asarray(frame_pts, dtype=np.int64)
        kf_arr = np.asarray(keyframe_pts, dtype=np.int64)
        if pts_arr.ndim != 1 or kf_arr.ndim != 1 or len(pts_arr) != len(kf_arr):
            raise ValueError(
                "frame_pts and keyframe_pts must be 1D arrays of equal length, "
                f"got shapes {pts_arr.shape} and {kf_arr.shape}"
            )

        self.video_path = str(video_path)
        self._frame_pts = pts_arr
        self._keyframe_pts = kf_arr
        self._cache_size = cache_size
        self._threads = threads

        self._lock = threading.RLock()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._closed = False
        self._mode: str | None = None

        # PyAV decoder state (opened lazily on first cache miss).
        self._container: Any = None
        self._stream: Any = None
        self._decode_iter: Iterator[Any] | None = None
        self._last_kf_pts: int | None = None
        self._last_pts: int | None = None

        # OpenCV fallback state for rotated non-release videos.
        self._cv_cap: cv2.VideoCapture | None = None
        self._cv_next_idx: int = 0

        # Stateful sequential video_io fallback (release profile / no PyAV).
        self._vio_gen: Any = None
        self._vio_buf: deque[tuple[int, np.ndarray]] = deque()
        self._vio_next_idx: int = 0

    @property
    def cache_size(self) -> int:
        return self._cache_size

    def __len__(self) -> int:
        return len(self._frame_pts)

    def __enter__(self) -> SeekablePyAVFrames:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def clear_cache(self) -> None:
        """Evict all cached frames without closing the underlying decoder."""
        with self._lock:
            self._cache.clear()

    def close(self) -> None:
        """Release the underlying video container and clear cached frames."""
        with self._lock:
            self._closed = True
            self._cache.clear()
            self._decode_iter = None
            self._last_kf_pts = None
            self._last_pts = None
            if self._container is not None:
                try:
                    self._container.close()
                finally:
                    self._container = None
                    self._stream = None
            if self._cv_cap is not None:
                try:
                    self._cv_cap.release()
                finally:
                    self._cv_cap = None
                    self._cv_next_idx = 0
            self._close_video_io()

    def _close_video_io(self) -> None:
        gen = self._vio_gen
        self._vio_gen = None
        self._vio_buf.clear()
        self._vio_next_idx = 0
        if gen is not None and hasattr(gen, "close"):
            gen.close()

    def _ensure_open(self) -> None:
        if self._mode is not None:
            return
        if get_runtime_profile().name == "release" or av is None:
            self._mode = "video_io"
            return

        container = av.open(self.video_path)
        try:
            if not container.streams.video:
                raise VideoDecodeError(f"Input has no video stream: {self.video_path}")
            stream = container.streams.video[0]
            if _prepare_decode(container, stream, self._threads) is None:
                container.close()
                self._mode = "opencv"
                return
        except BaseException:
            container.close()
            raise
        self._container = container
        self._stream = stream
        self._mode = "pyav"

    def _scan_pyav_for_pts(self, target_pts: int) -> np.ndarray | None:
        assert self._decode_iter is not None
        for frame in self._decode_iter:
            pts = (
                int(frame.pts)
                if frame.pts is not None
                else (int(frame.dts) if frame.dts is not None else None)
            )
            self._last_pts = pts
            if pts == target_pts:
                return frame.to_ndarray(format="bgr24")
            if pts is not None and pts > target_pts:
                return None
        # Iterator hit EOF; force seek on next call.
        self._decode_iter = None
        return None

    def _seek_and_scan_pyav(self, seek_pts: int, target_pts: int) -> np.ndarray | None:
        assert self._container is not None and self._stream is not None
        self._container.seek(
            int(seek_pts), stream=self._stream, backward=True, any_frame=False
        )
        self._decode_iter = self._container.decode(self._stream)
        self._last_kf_pts = int(seek_pts)
        self._last_pts = None
        return self._scan_pyav_for_pts(target_pts)

    def _decode_pyav(self, idx: int) -> np.ndarray:
        target_pts = int(self._frame_pts[idx])
        kf_pts = int(self._keyframe_pts[idx])

        # Fast path: continue forward in the current GOP without re-seeking.
        if (
            self._decode_iter is not None
            and self._last_kf_pts == kf_pts
            and self._last_pts is not None
            and target_pts > self._last_pts
        ):
            frame_bgr = self._scan_pyav_for_pts(target_pts)
            if frame_bgr is not None:
                return frame_bgr

        # Primary path: exact backward seek to the recorded keyframe PTS.
        frame_bgr = self._seek_and_scan_pyav(kf_pts, target_pts)
        if frame_bgr is not None:
            return frame_bgr

        # Defensive retry: if muxer seek table landed past target_pts, seek to
        # an earlier keyframe or the start of the stream and scan forward.
        earlier_kfs = np.unique(self._keyframe_pts[:idx])
        retry_targets = [int(k) for k in reversed(earlier_kfs) if int(k) < kf_pts]
        start_pts = min(0, int(self._frame_pts[0]))
        if not retry_targets or retry_targets[-1] > start_pts:
            retry_targets.append(start_pts)
        for fallback_kf in retry_targets:
            frame_bgr = self._seek_and_scan_pyav(fallback_kf, target_pts)
            if frame_bgr is not None:
                self._last_kf_pts = kf_pts
                return frame_bgr

        # Final fallback for timestamp-less streams: count frames from start.
        assert self._container is not None and self._stream is not None
        self._container.seek(0, stream=self._stream, backward=True, any_frame=False)
        self._decode_iter = self._container.decode(self._stream)
        self._last_kf_pts = None
        self._last_pts = None
        for cur_idx, frame in enumerate(self._decode_iter):
            if cur_idx == idx:
                return frame.to_ndarray(format="bgr24")
        raise VideoDecodeError(
            f"Could not decode frame {idx} (target_pts={target_pts}) from {self.video_path}"
        )

    def _decode_opencv(self, idx: int) -> np.ndarray:
        from ._opencv_video import _open_capture

        if self._cv_cap is None or idx < self._cv_next_idx:
            if self._cv_cap is not None:
                self._cv_cap.release()
            self._cv_cap = _open_capture(self.video_path)
            self._cv_next_idx = 0
        while self._cv_next_idx <= idx:
            ok, frame = self._cv_cap.read()
            if not ok:
                raise VideoDecodeError(
                    f"Could not decode frame {idx} via OpenCV from {self.video_path}"
                )
            cur = self._cv_next_idx
            self._cv_next_idx += 1
            if cur == idx:
                return frame
        raise VideoDecodeError(f"Could not decode frame {idx} from {self.video_path}")

    def _decode_video_io(self, idx: int) -> np.ndarray:
        if self._vio_gen is None or idx < self._vio_next_idx:
            self._close_video_io()
            self._vio_gen = video_io.read_video_frames_batched(
                self.video_path, batch_size=32
            )
        while True:
            while self._vio_buf:
                frame_idx, frame = self._vio_buf.popleft()
                self._vio_next_idx = frame_idx + 1
                if frame_idx == idx:
                    return frame
                if frame_idx > idx:
                    raise VideoDecodeError(
                        f"Could not decode frame {idx} via video_io from {self.video_path}"
                    )
            try:
                batch = next(self._vio_gen, None)
            except BaseException:
                self._close_video_io()
                raise
            if batch is None:
                self._close_video_io()
                raise VideoDecodeError(
                    f"Could not decode frame {idx} via video_io from {self.video_path}"
                )
            self._vio_buf = deque(batch)

    def __getitem__(self, index: int | slice) -> np.ndarray | list[np.ndarray]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError(
                f"SeekablePyAVFrames indices must be integers or slices, "
                f"not {type(index).__name__}"
            )
        n_frames = len(self)
        idx = int(index)
        if idx < 0:
            idx += n_frames
        if idx < 0 or idx >= n_frames:
            raise IndexError(
                f"frame index {index} out of range for video of length {n_frames}"
            )

        with self._lock:
            if self._closed:
                raise RuntimeError("SeekablePyAVFrames has been closed")
            cached = self._cache.get(idx)
            if cached is not None:
                self._cache.move_to_end(idx)
                return cached

            self._ensure_open()
            if self._mode == "pyav":
                frame_bgr = self._decode_pyav(idx)
            elif self._mode == "opencv":
                frame_bgr = self._decode_opencv(idx)
            else:
                frame_bgr = self._decode_video_io(idx)

            if self._cache_size > 0:
                self._cache[idx] = frame_bgr
                self._cache.move_to_end(idx)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
            return frame_bgr


__all__ = [
    "SeekablePyAVFrames",
    "iter_video_chunks_pyav",
]
