# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The live pictures a calibration check looks at, wherever the camera's video reaches the backend.

A camera the capture server delivers has a JPEG in the backend at all times. A camera that arrives over LiveKit
has none outside a take. For the length of a check, and only then, the backend therefore joins the video room
as a subscriber of that one camera's track, through the recorder's own source (``LiveKitRecordingSource``): the
same join, the same first-frame and size check, the same wait for the publisher's clock mapping, and the same
placing of each frame's time on this machine's clock as for a take. The frames are noted the way a take's are
(``NewestFrames``) by an ingress that offers them no further, so nothing is recorded.

This is an operator's action for a bounded time. Nothing here keeps the backend in the room between checks.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol

from capture_server import protocol as p

from .calibration_frames import DecodedFrame, NewestFrames, NotingIngress
from .livekit_recording import CLOCK_MAPPING, FIRST_FRAME, JOINING, LiveKitRecordingSource, unrecordable_reason

logger = logging.getLogger("isaaccapture.egocap.calibration_check_pictures")

#: What a check says while it is on its way into the video room, by what the recorder's source is waiting for.
WAITING = {
    JOINING: "Joining the video room to see this camera.",
    FIRST_FRAME: "In the video room: waiting for this camera's first picture.",
    CLOCK_MAPPING: (
        "Pictures are arriving: waiting for the camera sender's clock to be matched to this computer's, so that "
        "each picture's time can be placed among the head poses."
    ),
}
#: How long a check waits for the room to answer its leave before it lets the leave finish on its own: a
#: take may be waiting behind it.
LEAVE_SECONDS = 1.5
#: Why a check cannot have a camera's video from the room. The reason that follows is the recorder's own
#: sentence, composed in this project: the check gets the video exactly as a take does, so what stops the one
#: stops the other.
AS_A_TAKE = "the check gets this camera's video the way a take does, and could not: {reason}"
#: Why the way into the room ended without pictures, by the stage it ended at. One sentence each, and nothing
#: of what the video library or the video server said: that can hold anything, and goes to the log.
JOIN_FAILED = {
    JOINING: (
        "the video room could not be joined, so the check has no picture of this camera: check that the video "
        "server is running and that this computer reaches it, then start the check again"
    ),
    FIRST_FRAME: (
        "the video room was joined, and this camera's first picture did not come as a take needs it, so the "
        "check has no picture of it: check the camera's sender, then start the check again"
    ),
    CLOCK_MAPPING: (
        "this camera's pictures arrive, and the camera sender's clock could not be matched to this computer's, "
        "so their times cannot be placed among the head poses: check the camera's sender, then start the check "
        "again"
    ),
}
#: The same for a way in that was given up from outside before it ended.
LEFT_EARLY = (
    "the video room was left before this camera's pictures came, so the check has no picture of it: start "
    "the check again"
)


@dataclass(frozen=True)
class Picture:
    """One live picture as a check looks at it."""

    #: What tells it from the picture before.
    key: tuple[Any, ...]
    #: When it was taken, in nanoseconds on the clock the tracking samples are stamped on.
    capture_time_ns: int
    #: When it reached the backend, on the monotonic clock live pictures are aged by.
    received_monotonic: float
    #: The picture itself: a JPEG the capture server delivered, or a frame the video room's feed decoded.
    content: bytes | DecodedFrame


class Pictures(Protocol):
    """Where one check's pictures come from."""

    #: Whether these pictures hold the backend's place in the video room, so that a check nobody asks about
    #: any more must not keep them.
    leased: bool

    @property
    def in_room(self) -> bool:
        """Whether the backend is in the video room for these pictures now, or on its way in."""

    def open(self) -> None:
        """Begin whatever it takes to have pictures. Returns at once."""

    def newest(self) -> Picture | None:
        """The newest picture there is, or None."""

    def waiting(self) -> str | None:
        """What is being waited for before a first picture can come, in words; None when nothing is."""

    def failure(self) -> str | None:
        """Why no further picture will come, in words; None while they may."""

    async def close(self) -> None:
        """Give up the pictures and whatever was held for them."""


class DeliveredPictures:
    """The pictures the capture server delivers of a camera: in the backend whenever the camera sends."""

    leased = False
    in_room = False

    def __init__(self, preview: Any, camera: str) -> None:
        """``preview`` is the capture monitor's cache of the newest picture of each camera."""
        self._preview = preview
        self._camera = camera

    def open(self) -> None:
        """Nothing to begin: the capture session already delivers them."""

    def newest(self) -> Picture | None:
        """The newest JPEG delivered, stamped with the capture server's own time for it."""
        slot = self._preview.camera(self._camera)
        if slot is None:
            return None
        return Picture(("delivered", slot.sequence), slot.capture_time_ns, slot.received_monotonic, slot.jpeg)

    def waiting(self) -> str | None:
        """Never: nothing is joined for these pictures."""
        return None

    def failure(self) -> str | None:
        """Never: a camera that stops sending only has no live picture."""
        return None

    async def close(self) -> None:
        """Nothing was held."""


class RoomPictures:
    """One LiveKit camera's pictures for the length of a check: the backend is in the video room from
    ``open()`` until ``close()``, or until its video fails, and at no other time."""

    leased = True

    def __init__(
        self,
        stream: p.LiveKitCameraStream,
        make_token: Callable[[str], str],
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        """``stream`` is the camera's stream as the capture session offers it and ``make_token`` signs the
        room token, as for the recorder. ``monotonic`` is the clock a picture's age is measured on."""
        self._stream = stream
        self._frames = NewestFrames(monotonic)
        # The recorder's own source, told of this one stream only: its join, its checks and its clock mapping.
        # Its leave is given a short limit: a take may be waiting for the check to be out of its way.
        self._source = LiveKitRecordingSource(lambda: (stream,), make_token, leave_timeout_s=LEAVE_SECONDS)
        self._joining: asyncio.Future[None] | None = None
        self._leaving: asyncio.Future[None] | None = None
        self._failure: str | None = None

    @property
    def in_room(self) -> bool:
        """Whether the backend is in the room for these pictures, or on its way in: not before ``open()``,
        not once the video failed, and not after ``close()``."""
        return self._joining is not None and self._failure is None

    def open(self) -> None:
        """Begin joining the room. The join, the first picture and the clock mapping are waited for in the
        background; ``waiting()`` says which, and ``failure()`` why it did not come to pictures."""
        self._joining = asyncio.ensure_future(self._join())

    async def _join(self) -> None:
        """Join as the recorder does for a take and, once its video is usable, have each frame noted."""
        try:
            await self._source.prepare()
        except asyncio.CancelledError:
            # Given up from outside: the source leaves the room it was entering, and nothing is waited for.
            self._failure = LEFT_EARLY
            raise
        except Exception as exc:  # noqa: BLE001 -- whatever stops the join ends it; the operator gets the stage
            # The source has already left the room it could not use, and still says how far it had come. What
            # was raised may be the video library's or the server's own text: it is logged, never shown.
            stage = self._source.stage or JOINING
            logger.warning(
                "The live check could not get %s from the video room (%s): %s", self._stream.name, stage, exc
            )
            self._failure = JOIN_FAILED[stage]
            return
        self._source.start(NotingIngress(self._frames), self._failed)

    def _failed(self, reason: str) -> None:
        """The feed stopped, for the reason it would have ended a take. Called from the feed's own task, so the
        room is left from another."""
        logger.warning("The live check lost %s in the video room: %s", self._stream.name, reason)
        self._failure = AS_A_TAKE.format(reason=reason)
        self._leaving = asyncio.ensure_future(self._left())

    def newest(self) -> Picture | None:
        """The newest frame the feed handed over, at the time the feed placed it on this machine's clock."""
        frame = self._frames.newest(self._stream.name)
        if frame is None:
            return None
        return Picture(
            ("decoded", frame.sequence), round(frame.capture_time * 1e9), frame.received_monotonic, frame
        )

    def waiting(self) -> str | None:
        """What stands between the check and a first picture: the join's stage while it is under way, and
        after it the first frame the feed has yet to hand over."""
        joining = self._joining
        if joining is None or self._failure is not None:
            return None
        if not joining.done():
            # Before the join's first step the source names no stage yet: it is about to join.
            return WAITING[self._source.stage or JOINING]
        return WAITING[FIRST_FRAME] if self._frames.newest(self._stream.name) is None else None

    def failure(self) -> str | None:
        """Why the room gives no pictures: the join's reason, or the feed's."""
        return self._failure

    async def _left(self) -> None:
        """Stop the source and leave the room. Never raises: a check that cannot leave cleanly says so in the
        log, and neither refuses a take nor fails whoever ended it."""
        try:
            await self._source.stop()
        except Exception:  # noqa: BLE001 -- the source has left the room by now; what it raised is for the log
            logger.exception("The live calibration check did not leave cleanly")

    async def close(self) -> None:
        """Leave the room, whatever stage the join had reached, and forget the frames noted. Never raises."""
        joining, leaving = self._joining, self._leaving
        self._joining = self._leaving = None
        try:
            if joining is not None:
                # A join still under way is abandoned; the source leaves the room it was entering.
                joining.cancel()
                _ = await asyncio.gather(joining, return_exceptions=True)
            if leaving is not None:
                # A leave begun when the feed failed is let finish, so the room is not left twice at once.
                _ = await asyncio.gather(leaving, return_exceptions=True)
        finally:
            # Whatever became of the steps before it, the source is stopped: that is what leaves the room.
            await self._left()
            self._frames.clear()


class VideoRoom:
    """How a check reaches the cameras that arrive over LiveKit: which they are, whether their video can be
    had as a take has it, and their pictures for the length of a check."""

    def __init__(
        self,
        stream_named: Callable[[str], p.LiveKitCameraStream | None],
        make_token: Callable[[str], str],
        capture_server_url: str | None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        """``stream_named`` gives the LiveKit stream the capture session offers under a camera's name, or
        None. ``make_token`` signs a room token, as for the recorder. ``capture_server_url`` is where the
        tracking comes from: frame times can be placed among the head poses only when that is this machine."""
        self._stream_named = stream_named
        self._make_token = make_token
        self._capture_server_url = capture_server_url
        self._monotonic = monotonic

    def stream(self, camera: str) -> p.LiveKitCameraStream | None:
        """The LiveKit stream a camera arrives as; None for a camera the capture server delivers."""
        return self._stream_named(camera)

    def refusal(self, stream: p.LiveKitCameraStream) -> str | None:
        """Why this stream's video cannot be had as a take has it, in words; None when it can. The rule is the
        recorder's, asked of this one stream."""
        reason = unrecordable_reason(SimpleNamespace(streams=(stream,)), self._capture_server_url)
        return None if reason is None else AS_A_TAKE.format(reason=reason)

    def pictures(self, stream: p.LiveKitCameraStream) -> RoomPictures:
        """The stream's pictures for one check, not yet joined."""
        return RoomPictures(stream, self._make_token, self._monotonic)
