# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frames and presentation times of one view's episode segment, decoded with the optional PyAV module.

PyAV is imported, and an MP4 opened, only when a frame or timestamp is requested. A segment is the pictures of one
MP4 whose presentation time lies in ``[start_s, end_s)``; frame ``k`` is the ``k``-th of them in presentation
order. Presentation times come from container packet timing without decoding; no frame rate is used."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from .errors import MediaError

if TYPE_CHECKING:
    from .episode import VideoRef

#: Presentation times closer than this to a segment bound (seconds) count as being on it.
_EDGE_S = 1e-6


def _av():
    try:
        import av
    except ImportError as error:
        raise MediaError(
            "decoding video needs the optional PyAV module: install it with `pip install av` "
            "(the `human1m-video` extra of data_quality_toolkit)"
        ) from error
    return av


def _location(ref: VideoRef, **extra: Any) -> dict[str, Any]:
    return {**ref._where, "file": ref.filename.name, **extra}


def _open(ref: VideoRef, **extra: Any):
    """``(container, video stream)`` of the view's MP4, or ``MediaError`` naming the location."""
    av = _av()
    if not ref.filename.is_file():
        raise MediaError("the video file is missing", **_location(ref, **extra))
    try:
        container = av.open(str(ref.filename))
        stream = next((s for s in container.streams if s.type == "video"), None)
    except av.error.FFmpegError as error:
        raise MediaError(f"the video cannot be opened: {error}", **_location(ref, **extra)) from error
    if stream is None:
        container.close()
        raise MediaError("the file has no video stream", **_location(ref, **extra))
    return container, stream


def _file_timing(ref: VideoRef) -> tuple[np.ndarray, Any, np.ndarray]:
    """Sorted packet ticks of the whole file, the stream time base and the ticks in seconds (no pixel decoding)."""
    shard = ref._shard
    cache = shard._media
    # The shard lock makes concurrent first callers wait for one demux instead of each running their own.
    with shard._lock:
        if ref.filename not in cache:
            cache[ref.filename] = _demux_timing(ref)
        return cache[ref.filename]


def _demux_timing(ref: VideoRef) -> tuple[np.ndarray, Any, np.ndarray]:
    av = _av()
    container, stream = _open(ref)
    try:
        ticks = []
        for packet in container.demux(stream):
            if packet.size == 0 and packet.pts is None:
                continue  # end-of-stream flush
            if packet.pts is None:
                raise MediaError(
                    "a packet has no presentation time, so frame order is ambiguous", **_location(ref)
                )
            ticks.append(packet.pts)
        base = stream.time_base
    except av.error.FFmpegError as error:
        raise MediaError(f"the video timing cannot be read: {error}", **_location(ref)) from error
    finally:
        container.close()
    ordered = np.sort(np.asarray(ticks, dtype=np.int64))
    if len(ordered) > 1 and np.any(np.diff(ordered) == 0):
        raise MediaError("two pictures share a presentation time, so frame order is ambiguous", **_location(ref))
    return ordered, base, ordered * float(base)


def segment(ref: VideoRef) -> tuple[np.ndarray, Any]:
    """Presentation ticks of the segment's pictures, in presentation order, and the time base.

    ``MediaError`` when their number differs from the episode's frame count."""
    ticks, base, seconds = _file_timing(ref)
    low, high = np.searchsorted(seconds, [ref.start_s - _EDGE_S, ref.end_s - _EDGE_S], side="left")
    chosen = ticks[low:high]
    if len(chosen) != ref.frame_count:
        raise MediaError(
            f"the segment [{ref.start_s}, {ref.end_s}) holds {len(chosen)} pictures, expected {ref.frame_count}",
            **_location(ref),
        )
    return chosen, base


def timestamps(ref: VideoRef) -> np.ndarray:
    """Actual presentation times of the segment's pictures in seconds (``float64``, the MP4's own time origin)."""
    ticks, base = segment(ref)
    return ticks.astype(np.float64) * float(base)


def _decode(ref: VideoRef, first: int, count: int, ticks: np.ndarray, base: Any) -> Iterator[np.ndarray]:
    """RGB frames ``first .. first + count`` of the segment, decoded forward from the preceding keyframe."""
    av = _av()
    where = {"frames": f"{first}..{first + count}"}
    container, stream = _open(ref, **where)
    try:
        container.seek(int(ticks[first]), stream=stream, backward=True, any_frame=False)
        want, produced = first, 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise MediaError("a decoded picture has no presentation time", **_location(ref, **where))
            if frame.pts < ticks[first]:
                continue  # leading pictures between the keyframe and the requested start
            if frame.pts != ticks[want]:
                raise MediaError(
                    f"expected the picture at {float(ticks[want] * base):.6f} s for frame {want} but decoded "
                    f"{float(frame.pts * base):.6f} s",
                    **_location(ref, **where),
                )
            yield frame.to_ndarray(format="rgb24")
            want, produced = want + 1, produced + 1
            if produced == count:
                return
        raise MediaError(f"the video ended after {produced} of {count} frames", **_location(ref, **where))
    except av.error.FFmpegError as error:
        raise MediaError(f"the video cannot be decoded: {error}", **_location(ref, **where)) from error
    finally:
        container.close()


def _range(ref: VideoRef, first_frame: Any, num_frames: Any) -> tuple[int, int]:
    from .episode import _int_arg

    first = _int_arg(first_frame, "first_frame")
    if first < 0 or first > ref.frame_count:
        raise ValueError(f"first_frame {first} is outside the segment's {ref.frame_count} frames {ref._where}")
    count = ref.frame_count - first if num_frames is None else _int_arg(num_frames, "num_frames")
    if count < 0 or first + count > ref.frame_count:
        raise ValueError(
            f"frames {first}..{first + count} exceed the segment's {ref.frame_count} frames {ref._where}"
        )
    return first, count


def read_frame(ref: VideoRef, frame: int) -> np.ndarray:
    from .episode import _int_arg

    index = _int_arg(frame, "frame")
    if not 0 <= index < ref.frame_count:
        raise ValueError(f"frame {index} is outside the segment's {ref.frame_count} frames {ref._where}")
    ticks, base = segment(ref)
    return next(_decode(ref, index, 1, ticks, base))


def read(ref: VideoRef, first_frame: int = 0, num_frames: int | None = None) -> np.ndarray:
    first, count = _range(ref, first_frame, num_frames)
    if count == 0:
        return np.empty((0, ref.height or 0, ref.width or 0, 3), dtype=np.uint8)
    ticks, base = segment(ref)
    return np.stack(list(_decode(ref, first, count, ticks, base)))


def scan(
    ref: VideoRef, first_frame: int = 0, num_frames: int | None = None, *, batch_size: int = 32
) -> Iterator[np.ndarray]:
    from .episode import _int_arg

    size = _int_arg(batch_size, "batch_size")
    if size <= 0:
        raise ValueError("batch_size must be positive")
    first, count = _range(ref, first_frame, num_frames)
    return _scan(ref, first, count, size)


def _scan(ref: VideoRef, first: int, count: int, size: int) -> Iterator[np.ndarray]:
    if count == 0:
        return
    ticks, base = segment(ref)
    batch: list[np.ndarray] = []
    for image in _decode(ref, first, count, ticks, base):
        batch.append(image)
        if len(batch) == size:
            yield np.stack(batch)
            batch = []
    if batch:
        yield np.stack(batch)
