# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared infrastructure for televiz_cameras sources.

All vendor-SDK sources follow the same shape:

  1. Pre-allocate everything at construction (zero per-frame allocation):
     - two GPU buffers (double-buffered output, never reallocated)
     - one pinned host staging buffer (sized for the vendor's native layout)
     - a CUDA stream for async H2D + GPU color conversion

  2. Run a producer thread that:
     - polls / blocks on the SDK for the next frame,
     - memcpys into the pinned host buffer,
     - kicks off an async ``cudaMemcpyAsync`` H2D + color-convert on the
       producer stream,
     - synchronizes the stream so the consumer (renderer thread) can safely
       read the GPU buffer via ``submit(stream=0)`` — until the
       viz binding grows cross-stream sync (M6 review item #2), this is
       the only correct way to hand the buffer across threads,
     - flips the write/publish index atomically under a short lock.

  3. Survive disconnects without crashing the app:
     - the producer catches everything inside ``_grab()`` / ``_upload_and_convert()``,
     - transitions to a ``disconnected`` state with rate-limited reconnect,
     - subclasses classify fatal vs. transient via ``_grab()`` return value
       vs. exception (None = transient, exception = fatal).

Subclasses implement four hooks: ``_open_device``, ``_close_device``,
``_grab`` (returns host numpy or None), and ``_upload_and_convert`` (uploads
into the writable GPU buffer using ``self._stream``).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from abc import abstractmethod
from typing import Optional

import numpy as np

from ..pipeline import Frame, FrameSource, SourceSpec


_SINK = None


def set_notify_sink(sink) -> None:
    """Send notifications somewhere other than stderr.

    The status panel redraws stderr in place, so it hands its own writer in
    here: a lifecycle message printed underneath it would land mid-panel and
    leave every later repaint misaligned.
    """
    global _SINK
    _SINK = sink


def notify(tag: str, msg: str, level: int = logging.INFO) -> None:
    """Lifecycle events (opening/connected/streaming/errors); see notify_verbose for stats.

    *level* separates the two halves this one function carries: "connected" and
    "streaming" are INFO, a failed open or a forced reconnect is not.
    """
    # The sink still wins when one is installed: the status panel owns stderr
    # while it is up, and the console handler writes there too, so logging
    # instead of handing the line over would repaint the panel out of line.
    if _SINK is not None:
        _SINK(f"[{tag}] {msg}")
        return
    # With logging off televiz_cameras has no handler, and lastResort drops INFO. Read
    # directly: camera_streamer.py imports this module and no isaaccapture.
    if (os.environ.get("ISAACCAPTURE_LOGGING") or "").strip().lower() == "off":
        print(f"[{tag}] {msg}", file=sys.stderr, flush=True)
        return
    logger.log(level, "[%s] %s", tag, msg)


_VERBOSE = False


def set_verbose(enabled: bool) -> None:
    """Set by the entrypoint from the YAML ``verbose:`` flag."""
    global _VERBOSE
    _VERBOSE = bool(enabled)


def _verbose_enabled() -> bool:
    if _VERBOSE:
        return True
    return os.environ.get("TELEVIZ_CAMERAS_VERBOSE", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def notify_verbose(tag: str, msg: str) -> None:
    """Periodic stats; gated by YAML ``verbose:`` or TELEVIZ_CAMERAS_VERBOSE."""
    if _verbose_enabled():
        notify(tag, msg)


# Named under isaaccapture.* (not plain __name__) so the module actually
# nests under, and inherits handlers from, the root isaaccapture logger.
logger = logging.getLogger("isaaccapture.televiz_cameras.sources")


class CaptureMailbox:
    """Which of a source's buffers holds the newest capture, for a reader
    that borrows it.

    The producer asks where to write, fills that buffer, and publishes it
    with the capture's timestamp. The reader takes the newest capture it
    has not taken yet, and the buffer it took is not written again until
    it takes the next. Captures that were replaced untaken are counted in
    ``dropped``. Three buffers are the least that works: one published,
    one held, one being written.
    """

    def __init__(self, buffers: int = 3) -> None:
        if buffers < 3:
            raise ValueError("CaptureMailbox needs at least three buffers")
        self._buffers = buffers
        self._lock = threading.Lock()
        self._published: Optional[tuple] = None  # (buffer index, timestamp_ns)
        self._held: Optional[int] = None
        self._count = 0
        self._taken = 0
        self.dropped = 0

    def write_index(self) -> int:
        """The buffer the producer may fill now."""
        with self._lock:
            busy = {self._held, None if self._published is None else self._published[0]}
            return next(index for index in range(self._buffers) if index not in busy)

    def publish(self, index: int, timestamp_ns: int) -> None:
        with self._lock:
            self._published = (index, int(timestamp_ns))
            self._count += 1

    def reset(self) -> None:
        """Forget the published capture, when a source starts again. The
        buffer the reader holds stays its own."""
        with self._lock:
            self._published = None
            self._count = self._taken = 0

    def take(self) -> Optional[tuple]:
        """``(buffer index, timestamp_ns)`` of the newest capture not taken
        yet, or None."""
        with self._lock:
            if self._published is None or self._taken == self._count:
                return None
            if self._taken:
                self.dropped += self._count - self._taken - 1
            self._taken = self._count
            self._held = self._published[0]
            return self._published


def alloc_pinned_host(shape: tuple, dtype: np.dtype) -> np.ndarray:
    """Allocate page-locked (pinned) host memory as a numpy array.

    Pinned memory has ~2× the H2D bandwidth of pageable memory because the
    driver doesn't need a staging copy. We fall back to a pageable
    ``np.empty`` if pinned allocation fails (e.g., system limit reached) —
    the source still works, just with slower uploads.
    """
    try:
        import cupy as cp
    except ImportError:
        return np.empty(shape, dtype=dtype)
    nbytes = int(np.prod(shape) * np.dtype(dtype).itemsize)
    try:
        mem = cp.cuda.alloc_pinned_memory(nbytes)
    except Exception as e:  # cudaErrorMemoryAllocation, etc.
        logger.warning("pinned host alloc failed (%s); falling back to pageable", e)
        return np.empty(shape, dtype=dtype)
    arr = np.frombuffer(mem, dtype=dtype, count=int(np.prod(shape))).reshape(shape)
    # The reshape returns a view; ``arr.base`` chains back through the
    # frombuffer ndarray to the PinnedMemory object via numpy's buffer
    # protocol, so ``mem`` stays alive for as long as ``arr`` does.
    return arr


class PolledSource(FrameSource):
    """Base for sources with a producer thread that polls the SDK + uploads.

    Owns: a producer thread, a CUDA stream for async ops, two pre-allocated
    GPU output buffers (HxWx4 uint8 RGBA), and a pinned host staging buffer.

    Threading: subclass's ``_open_device`` / ``_close_device`` / ``_grab`` /
    ``_upload_and_convert`` all run on the producer thread. ``latest()`` runs
    on the consumer (renderer) thread. The publish slot is the only piece
    of shared state; everything else is private to the producer.
    """

    # Subclasses override to log a useful name in reconnect messages.
    _kind = "source"

    def __init__(
        self,
        name: str,
        width: int,
        height: int,
        staging_channels: int,
        staging_dtype: np.dtype = np.uint8,
        reconnect_delay_s: float = 2.0,
    ) -> None:
        try:
            import cupy as cp
        except ImportError as e:
            raise RuntimeError(
                f"{self._kind} source requires CuPy. Run `televiz.sh setup` "
                "to install the package matching your CUDA toolkit."
            ) from e

        self._cp = cp
        self._spec = SourceSpec(
            name=name, width=width, height=height, pixel_format="rgba8"
        )

        # Triple-buffer so the producer never spins waiting for the
        # consumer's read to clear. QuadLayer::submit synchronizes its
        # D2D copy before returning, so by the time the producer wraps
        # back to any slot the consumer is provably done with it; the
        # third buffer is overlap headroom, not a correctness margin.
        # Alpha is initialised to 255 once; subclasses that don't carry
        # alpha (BGR, GRAY, BGRA) write only the colour channels each frame.
        self._gpu_buffers = [
            cp.empty((height, width, 4), dtype=cp.uint8) for _ in range(3)
        ]
        for buf in self._gpu_buffers:
            buf[..., 3] = 255
        self._host_staging = alloc_pinned_host(
            (height, width, staging_channels), staging_dtype
        )

        # Non-blocking producer stream so the async H2D can overlap with the
        # next SDK grab. We synchronize() before publishing so the consumer
        # (which submits on stream 0) sees fully-written GPU data.
        self._stream = cp.cuda.Stream(non_blocking=True)

        # Publish state. Producer rotates ``_write_idx`` 0→1→2→0…; the
        # publish→consume handoff goes through ``_publish_idx`` under a lock.
        self._write_idx = 0
        self._publish_idx = -1
        self._consumed_idx = -2
        self._publish_lock = threading.Lock()
        # Set by a source whose reader keeps a frame while newer ones
        # arrive: it then picks the buffer to write, so the frame the
        # reader holds is not written.
        self._mailbox: Optional[CaptureMailbox] = None

        # Thread + reconnect state.
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._connected = False
        self._last_reconnect_attempt_s = 0.0
        self._reconnect_delay_s = reconnect_delay_s
        self._reconnect_count = 0
        self._frame_count = 0

    # ── FrameSource interface ─────────────────────────────────────────

    @property
    def spec(self) -> SourceSpec:
        return self._spec

    def start(self) -> None:
        if self._thread is not None:
            return
        if self._mailbox is not None:
            # Nothing of the last session is handed out in this one.
            self._mailbox.reset()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._produce_loop,
            name=f"{self._kind}_{self._spec.name}",
            daemon=False,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                # Thread is wedged inside a subclass _grab() or
                # _upload_and_convert() that has released the GIL.
                # Calling _close_device() now would race the live SDK
                # call (depthai/cv2/zed) — potential native UAF /
                # driver crash. Leak the device handle instead; the
                # thread keeps a self-reference via its bound method
                # so nothing gets freed until it exits.
                logger.warning(
                    "%s '%s': producer thread did not exit within 5s; "
                    "skipping _close_device (SDK handle leaked)",
                    self._kind,
                    self._spec.name,
                )
                return
            self._thread = None

        # Thread exited cleanly — safe to release the SDK handle.
        if self._connected:
            try:
                self._close_device()
            except Exception:
                pass
            self._connected = False

    def latest(self) -> Optional[Frame]:
        if self._mailbox is not None:
            taken = self._mailbox.take()
            if taken is None:
                return None
            idx = self._consumed_idx = taken[0]
            # When the capture was published, however long it then waited.
            timestamp_ns = taken[1]
        else:
            with self._publish_lock:
                if self._publish_idx < 0 or self._publish_idx == self._consumed_idx:
                    return None
                idx = self._publish_idx
                self._consumed_idx = idx
            timestamp_ns = time.monotonic_ns()
        # stream=0: producer already synchronized its stream before publishing,
        # so the GPU buffer is safe to read from any consumer stream.
        return Frame(
            image=self._gpu_buffers[idx],
            timestamp_ns=timestamp_ns,
            source_id=self._spec.name,
            stream=0,
        )

    # ── Subclass hooks ────────────────────────────────────────────────

    @abstractmethod
    def _open_device(self) -> bool:
        """Open the underlying device. Return True on success, False on
        soft failure (will retry); raise on hard configuration errors."""

    @abstractmethod
    def _close_device(self) -> None:
        """Release the device. Must be idempotent — may be called from
        the reconnect path, stop(), or a fatal-error handler."""

    @abstractmethod
    def _grab(self) -> Optional[np.ndarray]:
        """Pull the next frame from the SDK into ``self._host_staging``
        (writes in-place) and return the staging view, or None on a
        transient miss (e.g., empty queue). Raise to mark the device
        dead — the producer loop will close + reconnect."""

    @abstractmethod
    def _upload_and_convert(self, gpu_buf) -> None:
        """Upload ``self._host_staging`` into ``gpu_buf`` (HxWx4 RGBA8)
        on ``self._stream``, performing any colour-space conversion on
        the GPU. The base class synchronizes the stream after this
        returns; subclasses don't need to."""

    # ── Producer loop ─────────────────────────────────────────────────

    def _produce_loop(self) -> None:
        # Pin the producer thread to whichever GPU the pre-allocated buffers
        # + producer stream live on. On multi-GPU hosts VizSession picks the
        # Vulkan adapter (potentially non-default) and __init__ allocates on
        # that device; this thread otherwise defaults to GPU 0 and every
        # kernel + the stream itself fails the device-match check.
        with self._cp.cuda.Device(int(self._gpu_buffers[0].device.id)):
            self._produce_loop_inner()

    def _produce_loop_inner(self) -> None:
        first_frame_seen = False
        opening_notified = False
        while not self._stop.is_set():
            if not self._connected:
                now = time.monotonic()
                if now - self._last_reconnect_attempt_s < self._reconnect_delay_s:
                    # Sleep in small slices so stop() is responsive.
                    self._stop.wait(timeout=0.1)
                    continue
                self._last_reconnect_attempt_s = now
                if not opening_notified:
                    notify(self._kind, "opening...")
                    opening_notified = True
                try:
                    self._connected = self._open_device()
                except Exception as e:
                    notify(self._kind, f"open failed ({e})", logging.ERROR)
                    self._connected = False
                if not self._connected:
                    self._reconnect_count += 1
                    continue
                notify(self._kind, "connected")
                first_frame_seen = False
                opening_notified = False

            try:
                host = self._grab()
            except Exception as e:
                notify(self._kind, f"grab failed ({e}); reconnecting", logging.ERROR)
                self._mark_disconnected()
                continue
            if host is None:
                # Transient miss (empty queue, timeout); brief yield.
                self._stop.wait(timeout=0.001)
                continue

            if self._mailbox is not None:
                self._write_idx = self._mailbox.write_index()
            buf = self._gpu_buffers[self._write_idx]
            try:
                self._upload_and_convert(buf)
                self._stream.synchronize()
            except Exception as e:
                notify(self._kind, f"frame error ({e}); reconnecting", logging.ERROR)
                self._mark_disconnected()
                continue

            if not first_frame_seen:
                first_frame_seen = True
                notify(self._kind, "streaming")

            if self._mailbox is not None:
                self._mailbox.publish(self._write_idx, time.monotonic_ns())
            else:
                with self._publish_lock:
                    self._publish_idx = self._write_idx
                self._write_idx = (self._write_idx + 1) % len(self._gpu_buffers)
            self._frame_count += 1

    def _mark_disconnected(self) -> None:
        try:
            self._close_device()
        except Exception:
            pass
        self._connected = False
        self._last_reconnect_attempt_s = time.monotonic()


class PairedFrameSource(FrameSource):
    """Pair two per-eye FrameSources into one stereo source.

    Caches each child's latest Frame. By default it emits a pair whenever
    either side updates, preserving the historical behavior for SDKs that
    publish eyes in lockstep. ``emit_mode="both"`` waits until both eyes
    have refreshed since the last emit, which reduces redundant stereo
    submits for independent Argus sessions. Inter-eye drift is bounded to
    one producer frame.
    """

    def __init__(
        self,
        name: str,
        left: FrameSource,
        right: FrameSource,
        emit_mode: str = "either",
    ) -> None:
        if left.spec.width != right.spec.width or left.spec.height != right.spec.height:
            raise ValueError(
                f"PairedFrameSource: left/right resolution mismatch "
                f"({left.spec.width}x{left.spec.height} vs "
                f"{right.spec.width}x{right.spec.height})"
            )
        if left.spec.pixel_format != right.spec.pixel_format:
            raise ValueError(
                f"PairedFrameSource: left/right pixel_format mismatch "
                f"({left.spec.pixel_format!r} vs {right.spec.pixel_format!r})"
            )
        self._spec = SourceSpec(
            name=name,
            width=left.spec.width,
            height=left.spec.height,
            pixel_format=left.spec.pixel_format,
        )
        if emit_mode not in ("either", "both"):
            raise ValueError("PairedFrameSource emit_mode must be 'either' or 'both'")
        self._left = left
        self._right = right
        self._emit_mode = emit_mode
        self._cached_left: Optional[Frame] = None
        self._cached_right: Optional[Frame] = None
        self._left_dirty = False
        self._right_dirty = False

    @property
    def spec(self) -> SourceSpec:
        return self._spec

    @property
    def left(self) -> FrameSource:
        # camera_streamer fans out to two independent RTP senders.
        return self._left

    @property
    def right(self) -> FrameSource:
        return self._right

    def start(self) -> None:
        self._left.start()
        try:
            self._right.start()
        except Exception:
            try:
                self._left.stop()
            finally:
                raise

    def stop(self) -> None:
        self._left.stop()
        self._right.stop()

    def latest(self) -> Optional[Frame]:
        updated = False
        fl = self._left.latest()
        if fl is not None:
            self._cached_left = fl
            self._left_dirty = True
            updated = True
        fr = self._right.latest()
        if fr is not None:
            self._cached_right = fr
            self._right_dirty = True
            updated = True
        if not updated:
            return None
        # Both eyes must have produced at least once before we emit.
        if self._cached_left is None or self._cached_right is None:
            return None
        if self._emit_mode == "both":
            if not (self._left_dirty and self._right_dirty):
                return None
            self._left_dirty = False
            self._right_dirty = False
        return Frame(
            image=self._cached_left.image,
            image_right=self._cached_right.image,
            timestamp_ns=self._cached_left.timestamp_ns,
            source_id=self._spec.name,
            stream=self._cached_left.stream,
        )
