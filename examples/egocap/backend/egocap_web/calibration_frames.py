# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The newest decoded picture of each camera whose video reaches the recorder over LiveKit, for the calibration
tools' live guide.

A camera has no picture in the backend until a take records: the recorder then joins the room and is fed decoded
frames. This module notes each of those frames on its way into the take, so a calibration take of a camera is
guided by the same pictures it records.

Nothing here changes what is recorded: a frame is noted and then offered on as it came. A look at such a camera
that records nothing (the live check of an installed calibration) is fed the same way, through an ingress that
notes each frame and offers it no further.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from recording_service import PixelFormat, VideoSample


@dataclass(frozen=True)
class DecodedFrame:
    """One decoded picture of a camera, as the recorder was handed it."""

    #: The picture, height by width by three channels. The take records this array, so nothing may write to it.
    image: np.ndarray
    pixel_format: PixelFormat
    #: When it was taken, in seconds on this machine's monotonic clock: where the recorder's feed placed the
    #: publisher's time for it, which is the time a take records it at.
    capture_time: float
    #: When it was noted, on the monotonic clock the live pictures are aged by.
    received_monotonic: float
    #: Counts the frames noted for the camera, so a poll can tell a new picture from the one it looked at.
    sequence: int

    def bgr(self) -> np.ndarray:
        """The picture in the channel order the guides and OpenCV take, as an array of its own."""
        if self.pixel_format is PixelFormat.RGB8:
            return cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR)
        return self.image.copy()


class NewestFrames:
    """The newest decoded frame of each camera, by camera name, while a take is fed them.

    Written and read on the event loop: the LiveKit feed offers its frames there, and a poll asks there.
    """

    def __init__(self, monotonic: Callable[[], float] = time.monotonic) -> None:
        """``monotonic`` is the clock a frame's age is measured on."""
        self._monotonic = monotonic
        self._frames: dict[str, DecodedFrame] = {}
        self._noted = 0

    def note(self, sample: Any) -> None:
        """Keep a frame on its way into a take as its camera's newest. Anything but a decoded video frame is
        nothing to look at and is passed over."""
        if not isinstance(sample, VideoSample):
            return
        self._noted += 1
        self._frames[sample.source] = DecodedFrame(
            sample.image, sample.pixel_format, sample.capture_time, self._monotonic(), self._noted
        )

    def newest(self, camera: str | None) -> DecodedFrame | None:
        """The newest frame noted for a camera, or None when none was since the last take ended."""
        return None if camera is None else self._frames.get(camera)

    def clear(self) -> None:
        """Forget every frame: the take that was fed them has ended, and the next begins with its own."""
        self._frames.clear()


class _WatchedIngress:
    """A take's ingress as the LiveKit feed is handed it: each frame offered is noted, then offered on."""

    def __init__(self, ingress: Any, frames: NewestFrames) -> None:
        """``ingress`` is the take's own ingress, whose answer is passed back unchanged."""
        self._ingress = ingress
        self._frames = frames

    def offer(self, sample: Any) -> bool:
        """Note the frame and offer it to the take; whether the take accepted it."""
        self._frames.note(sample)
        return self._ingress.offer(sample)


class NotingIngress:
    """An ingress that is the end of the line: each frame offered is noted and goes no further.

    It stands where a take's ingress stands for the recorder's LiveKit source, for a look at a camera's video
    that records nothing.
    """

    def __init__(self, frames: NewestFrames) -> None:
        """``frames`` is where each frame is noted."""
        self._frames = frames

    def offer(self, sample: Any) -> bool:
        """Note the frame. Always accepted: nothing behind this ingress can fill or fail."""
        self._frames.note(sample)
        return True


class WatchedLiveKitSource:
    """The recorder's LiveKit source with the frames it feeds a take noted on the way.

    It stands where the source stood in the recording coordinator and passes every call on, so recording is
    what it was; the calibration service reads the noted frames.
    """

    def __init__(
        self, source: Any, frames: NewestFrames, before_join: Callable[[], Awaitable[None]] | None = None
    ) -> None:
        """``source`` is the recorder's LiveKit source and ``frames`` where its frames are noted.
        ``before_join`` is awaited before each take's join: whatever else is in the room for the same video
        (a live check) leaves first."""
        self._source = source
        self._frames = frames
        self._before_join = before_join

    def stand(self) -> None:
        """Have the source keep the video room joined between takes."""
        self._source.stand()

    def problem(self) -> str | None:
        """Why a take's video could not begin now, as the source says it; None when it could."""
        return self._source.problem()

    def readiness(self) -> Any:
        """What the source has observed of the video room and its cameras, as it reports it."""
        return self._source.readiness()

    async def close(self) -> None:
        """Have the source leave the video room for good: the frames noted are of a room that was left."""
        try:
            await self._source.close()
        finally:
            self._frames.clear()

    async def prepare(self) -> None:
        """Have the take's video ready before its storage opens, as the source does, once anything that had
        to end for the take has ended. ``before_join`` is awaited before every take's video begins, whether
        or not the source joins a room for it."""
        if self._before_join is not None:
            await self._before_join()
        await self._source.prepare()

    def start(
        self,
        ingress: Any,
        on_failure: Callable[[str], None],
        on_frame: Callable[[], None] | None = None,
    ) -> None:
        """Begin feeding the take, through an ingress that notes each frame."""
        self._source.start(_WatchedIngress(ingress, self._frames), on_failure, on_frame)

    def timing_evidence(self) -> dict[str, Any] | None:
        """The clock mappings the take's video was placed with, as the source reports them."""
        return self._source.timing_evidence()

    def mock_source_names(self) -> frozenset[str]:
        """The recording sources whose camera the producer declared mock, as the source reports them."""
        return self._source.mock_source_names()

    def loss(self) -> dict[str, dict[str, int]] | None:
        """What the receiver lost on the way to the take in progress, as the source counts it; None when no
        take is feeding. The recorder asks before it stops the feed and writes the counts into the take."""
        return self._source.loss()

    def stop_feeding(self) -> None:
        """End the take's video at this instant, as the source does; the room is left by ``stop()``."""
        self._source.stop_feeding()

    async def stop(self) -> None:
        """Stop feeding and leave the room; the frames noted are of a take that has ended."""
        try:
            await self._source.stop()
        finally:
            # Also when leaving fails: a picture of the last take must not guide the next one.
            self._frames.clear()
