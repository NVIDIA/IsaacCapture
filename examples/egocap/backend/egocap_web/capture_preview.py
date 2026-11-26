# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Latest-sample preview cache: one tracking slot and at most three camera
slots, each holding its immutable callback value and backend-local receipt
time. Replacing a slot drops the superseded value -- there is no replay
queue or recording buffer here.

Beside the tracking slot the cache keeps the tracking samples that arrived
in the last few seconds, in order, for a reader that takes every one of
them (the calibration guide reads the head's motion over the samples
themselves; one sample per picture is too coarse for it). That run is
short and bounded, holds the same immutable values as the slot, and is
never decoded here.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

# Initial application limits for this preview relay, not hardware-capacity
# claims. An oversized sample marks that preview unavailable; it never stops
# capture.
MAX_TRACKING_PAYLOAD_BYTES = 64 * 1024
MAX_CAMERA_JPEG_BYTES = 8 * 1024 * 1024
MAX_CAMERAS = 3

# The tracking samples kept for a reader that takes them in order, bounded
# three ways. By age: longer than a tracking sample counts as live anywhere
# in this backend and than a reader takes between two looks, so a reader
# that keeps up misses none, and one that stalls finds a gap, not a backlog.
# By count: that many seconds at a few times the rate tracking is delivered
# at. By bytes: a run of ordinary payloads fits whole, and a run of payloads
# at the size limit is cut to a few dozen instead of to the count.
TRACKING_HISTORY_SECONDS = 5.0
MAX_TRACKING_HISTORY_SAMPLES = 1024
MAX_TRACKING_HISTORY_BYTES = 4 * 1024 * 1024


def _monotonic() -> float:
    """The clock a sample's receipt is stamped on; read at each call."""
    return time.monotonic()


@dataclass(frozen=True)
class TrackingSlot:
    """One immutable latest-tracking-sample value, with its backend-local receipt time."""

    sequence: int
    capture_time_ns: int
    receive_time_ns: int
    payload: bytes
    received_monotonic: float


@dataclass(frozen=True)
class CameraSlot:
    """One immutable latest-camera-image value, with its backend-local receipt time."""

    sequence: int
    capture_time_ns: int
    receive_time_ns: int
    jpeg: bytes
    received_monotonic: float


_TRACKING_OVERSIZE_DIAGNOSTIC = "tracking sample exceeded the preview size limit and was dropped"
_CAMERA_OVERSIZE_DIAGNOSTIC = "camera image exceeded the preview size limit and was dropped"


class LatestPreviewCache:
    """Owned by one CaptureStatusMonitor attempt. Written only from
    CaptureClient callbacks (the owning event loop thread); read from the
    WebSocket/MJPEG routes on the same loop, so no lock is needed.

    An oversized sample does not keep the previous (now stale) slot visible
    as if it were still current: this clears that stream's slot and
    records an explicit diagnostic, so the preview is honestly reported as
    unavailable rather than silently serving old data behind a still-fresh
    ``age_ms``. This is a per-preview-stream condition, not a capture
    failure -- capture itself is unaffected."""

    def __init__(self, monotonic: Callable[[], float] = _monotonic) -> None:
        """Starts with an empty tracking slot, no tracking history and no
        camera slots. ``monotonic`` stamps each sample's receipt and ages
        the tracking history."""
        self._monotonic = monotonic
        self._tracking: TrackingSlot | None = None
        self._tracking_diagnostic: str | None = None
        # The tracking samples that arrived last, oldest first, and the bytes their payloads hold.
        self._tracking_history: deque[TrackingSlot] = deque()
        self._tracking_history_bytes = 0
        self._cameras: dict[str, CameraSlot] = {}
        self._camera_diagnostics: dict[str, str] = {}

    def clear(self) -> None:
        """Drops every retained slot, the tracking history and every diagnostic (e.g. on terminal completion)."""
        self._tracking = None
        self._tracking_diagnostic = None
        self._forget_tracking_history()
        self._cameras = {}
        self._camera_diagnostics = {}

    def set_tracking(self, *, sequence: int, capture_time_ns: int, receive_time_ns: int, payload: bytes) -> None:
        """Replaces the tracking slot and adds the sample to the tracking
        history, or clears both with a diagnostic if oversized."""
        if len(payload) > MAX_TRACKING_PAYLOAD_BYTES:
            self._tracking = None
            self._tracking_diagnostic = _TRACKING_OVERSIZE_DIAGNOSTIC
            # The history is the run of samples that ends with the slot; with the slot unavailable there is
            # no such run, and samples from before the one that was dropped are not offered as if nothing
            # were missing.
            self._forget_tracking_history()
            return
        slot = TrackingSlot(
            sequence=sequence,
            capture_time_ns=capture_time_ns,
            receive_time_ns=receive_time_ns,
            payload=payload,
            received_monotonic=self._monotonic(),
        )
        self._tracking = slot
        self._tracking_diagnostic = None
        # The same immutable value as the slot: nothing is copied, and nothing is decoded here.
        self._tracking_history.append(slot)
        self._tracking_history_bytes += len(payload)
        self._trim_tracking_history(slot.received_monotonic)

    def tracking(self) -> TrackingSlot | None:
        """The latest tracking sample, or None if never set/cleared/oversized."""
        return self._tracking

    def tracking_after(self, sequence: int | None) -> tuple[TrackingSlot, ...]:
        """The tracking samples that arrived after the one numbered
        ``sequence``, oldest first, as far as they are still kept.

        For a reader that takes every sample in order: it passes the
        ``sequence`` of the last sample it was given. When that sample is
        no longer kept (the reader fell behind the bounds, or the numbering
        began again), and for None, every kept sample is returned: a gap
        is the reader's to notice, and what is still here is still handed
        over. Empty when nothing arrived since. Asked on the owning loop
        like every other read: it drops what has aged out meanwhile.
        """
        self._trim_tracking_history(self._monotonic())
        kept = tuple(self._tracking_history)
        # From the newest back: a reader that keeps up asks about one of the last few.
        for index in range(len(kept) - 1, -1, -1):
            if kept[index].sequence == sequence:
                return kept[index + 1 :]
        return kept

    def _trim_tracking_history(self, now: float) -> None:
        """Drop the oldest tracking samples until the history is within its bounds of age, count and bytes."""
        history = self._tracking_history
        while history and (
            now - history[0].received_monotonic > TRACKING_HISTORY_SECONDS
            or len(history) > MAX_TRACKING_HISTORY_SAMPLES
            or self._tracking_history_bytes > MAX_TRACKING_HISTORY_BYTES
        ):
            self._tracking_history_bytes -= len(history.popleft().payload)

    def _forget_tracking_history(self) -> None:
        """Drop every tracking sample kept for a reader that takes them in order."""
        self._tracking_history.clear()
        self._tracking_history_bytes = 0

    def tracking_diagnostic(self) -> str | None:
        """Why the tracking slot is empty/stale, if a diagnostic applies."""
        return self._tracking_diagnostic

    def set_camera(
        self, name: str, *, sequence: int, capture_time_ns: int, receive_time_ns: int, jpeg: bytes
    ) -> None:
        """Replaces one named camera's slot, or clears it with a diagnostic if oversized."""
        if len(jpeg) > MAX_CAMERA_JPEG_BYTES:
            self._cameras.pop(name, None)
            self._camera_diagnostics[name] = _CAMERA_OVERSIZE_DIAGNOSTIC
            return
        self._cameras[name] = CameraSlot(
            sequence=sequence,
            capture_time_ns=capture_time_ns,
            receive_time_ns=receive_time_ns,
            jpeg=jpeg,
            received_monotonic=self._monotonic(),
        )
        self._camera_diagnostics.pop(name, None)

    def camera(self, name: str) -> CameraSlot | None:
        """The latest image for one named camera, or None if never set/cleared/oversized."""
        return self._cameras.get(name)

    def camera_diagnostic(self, name: str) -> str | None:
        """Why one named camera's slot is empty/stale, if a diagnostic applies."""
        return self._camera_diagnostics.get(name)
