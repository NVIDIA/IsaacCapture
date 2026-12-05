# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A live check of the installed head-camera calibration: no take, no solve, and nothing written.

The check hands the library's ``LiveCheck`` live pictures of the head camera and every head pose that arrived
since the last look, and reports what it says. It reads the installed head-camera files once, when it starts.
It records no take and writes no file, no ledger entry and no board note.

The pictures are the capture server's JPEGs for a camera it delivers. A camera that arrives over LiveKit has
no picture in the backend outside a take, so for such a camera the backend joins the video room for the length
of the check, as the recorder does for a take, and leaves when the check ends (calibration_check_pictures.py).

A look is made when the page asks, as the calibration take's guide is. For a check that is in the video room,
asking is also its lease: one no page has asked about for a while is ended, so a page that was closed cannot
leave the backend in the room. A check and a take never run together: a check is refused while a take records,
and a take that starts ends the check before the recorder joins the room.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from egocap.calibration.board import BoardSpec
from egocap.calibration.camera_lag import camera_lag_of_take
from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    CalibrationFileError,
    Intrinsics,
    load_headset_extrinsics,
    load_intrinsics,
    other_camera_problem,
    pose_source_problem,
    read_json_object,
)
from egocap.calibration.live_check import LiveCheck
from egocap.calibration.rectification_files import StreamsState

from .calibration_check_pictures import DeliveredPictures, Picture, Pictures, VideoRoom
from .calibration_common import (
    HEAD_ROLE,
    ROLE_PHRASES,
    CalibrationRefusal,
    bounded,
    decoded_jpeg,
    finite,
    jpeg_text,
    size_wh,
)
from .calibration_frames import DecodedFrame
from .calibration_service import CALIBRATE_HEADSET_FIRST, NO_LIVE_PICTURE, live_tracking, parse_board
from .rectification_service import RECTIFIED_UNKNOWN
from .streams_state import streams_unknown

logger = logging.getLogger("isaaccapture.egocap.calibration_check")

#: Where a check stands, as the page reads it.
CHECKING, STOPPED = "checking", "stopped"
#: What the check tells the operator of itself, whatever it finds.
READS_ONLY = (
    f"The check reads the installed {HEAD_INTRINSICS} and {HEAD_EXTRINSICS}. It records nothing and changes "
    "no file."
)
#: Said beside it of a camera that arrives over LiveKit, while the check runs.
JOINS_ROOM = (
    "While it runs the backend is in the video room to see this camera, as it is during a take, and it leaves "
    "when the check ends."
)
NO_CHECK = "no check is running"
#: What a page that still asks is told became of a check it did not stop itself.
ENDED_FOR_TAKE = "the check ended because a take started: the two never run together"
ENDED_UNASKED = "the check ended because the page that started it stopped asking about it"
ENDED_LONG = "the check ended after ten minutes, its longest: start it again to go on checking"
ENDED_FOR_CAPTURE = "the check ended because capture was restarted: start it again once capture is back"
#: Why a check is not started beside a take.
TAKE_RUNNING = "a take is being recorded, and the check never runs beside one: finish or discard the take first"
CHECK_FAILED = "the check could not read this picture; see the backend logs"
#: Why a picture of another size than the installed calibration describes is not judged: its camera matrix does
#: not fit the picture, and a verdict from it would say the calibration moved when the picture mode did.
OTHER_SIZE = (
    "this camera sends a {has[0]}x{has[1]} picture, and the installed calibration is for {had[0]}x{had[1]}, so "
    "it cannot be checked on this picture: set the camera's picture mode back, or calibrate again"
)
#: How old a picture may be and still be looked at.
_LIVE_SECONDS = 2.0
#: How long a check stays in the video room with no page asking about it. The page asks a few times a second,
#: so this long a silence is a page that was closed or lost its connection. The glove calibration's lease is
#: the same length.
LEASE_SECONDS = 20.0
#: The longest a check runs, whoever keeps asking about it: a tab left open must not keep the backend in the
#: video room, or at work on pictures, for the rest of the day. A check is a few minutes of an operator's time.
MAX_CHECK_SECONDS = 600.0
#: How long a take that starts waits for the check to leave the video room. The two join the room under
#: identities of their own, so a leave that takes longer finishes behind the take.
YIELD_SECONDS = 2.0
#: How often the lease is looked at.
_WATCH_SECONDS = 1.0
#: How long a picture newer than the tracking that has arrived waits for the tracking to reach its time. The two
#: arrive on their own schedules, and a picture's head pose lies between the samples either side of it.
_TRACKING_WAIT_S = 0.5
#: For how long head poses wait for a picture to be judged among them: longer than any picture waits to be
#: looked at, and than the library itself remembers a pose.
_POSES_KEPT_S = 4.0
#: Seen corners, predicted corners, and the line from one to the other, in the preview (BGR).
_SEEN, _PREDICTED = (0, 255, 0), (255, 0, 255)


@dataclass
class _Check:
    """One check: the calibration it was started with, and where its looking stands."""

    camera: str
    board: BoardSpec
    #: The camera as this run's pictures show it, and its installed position on the headset.
    lens: Intrinsics
    headset_camera: np.ndarray
    #: Whether ``lens`` is the camera a rectification made, since this run corrects the camera's video.
    corrected: bool
    #: How far a picture's time lies behind the tracking's, in seconds, as the installed position states it.
    lag_s: float
    started: float
    #: Where its pictures come from: the capture server, or the video room for the length of the check.
    pictures: Pictures
    #: When a page last asked about it, which is its lease.
    asked: float
    #: Built from the first picture, whose size it needs.
    check: LiveCheck | None = None
    #: The capture time the check's seconds are counted from, so that they stay small numbers.
    origin_ns: int | None = None
    #: The picture last taken in, by what tells it from another, and the last tracking sample handed over.
    seen: tuple[Any, ...] | None = None
    handed: int | None = None
    looking: bool = False
    #: What the last look found, and the picture it was found in with its overlay.
    record: dict[str, Any] | None = None
    unavailable: str | None = None
    preview: dict[str, Any] | None = None
    #: What must come before a first picture can, in words, while the video room is being joined.
    waiting_for: str | None = None
    #: The head poses that arrived and wait for a look to take them to the library.
    poses: list[tuple[float, np.ndarray]] = field(default_factory=list)
    #: The time of the newest tracking sample that arrived, on the check's clock.
    tracked_until: float | None = None
    #: A picture not yet looked at, kept until the tracking reaches its time: the picture, its time on the
    #: check's clock, and when it started to wait.
    held: tuple[bytes | DecodedFrame, float, float] | None = None


def _overlay(frame: np.ndarray, record: Mapping[str, Any]) -> np.ndarray:
    """A copy of the picture with each corner seen, each corner predicted, and the line between the two."""
    shown = frame.copy()
    width, height = record["image_size_wh"]
    scale = np.array([frame.shape[1] / width, frame.shape[0] / height])
    seen = np.asarray(record["corner_points"], dtype=np.float64).reshape(-1, 2) * scale
    predicted = np.asarray(record["predicted_points"], dtype=np.float64).reshape(-1, 2) * scale
    # A prediction far off the picture has numbers no line can be drawn to; ten pictures away is far enough.
    reach = 10.0 * max(frame.shape[:2])
    for corner, point in zip(seen, predicted):
        if np.all(np.abs(point) < reach):
            u, v = (int(round(value)) for value in point)
            cv2.line(shown, (int(round(corner[0])), int(round(corner[1]))), (u, v), _PREDICTED, 1, cv2.LINE_AA)
            cv2.circle(shown, (u, v), 4, _PREDICTED, 1, cv2.LINE_AA)
    for corner in seen:
        cv2.circle(shown, (int(round(corner[0])), int(round(corner[1]))), 2, _SEEN, -1, cv2.LINE_AA)
    return shown


class LiveCheckService:
    """The one live check a backend runs at a time, started, polled and stopped from the calibration tools."""

    def __init__(
        self,
        *,
        monitor: Any,
        calibration_dir: Callable[[], Path],
        streams: StreamsState | None,
        camera_for: Callable[[str], str | None],
        monotonic: Callable[[], float] = time.monotonic,
        video_room: VideoRoom | None = None,
        take_running: Callable[[], bool] = lambda: False,
        capture_away: Callable[[], str | None] = lambda: None,
        watch_seconds: float = _WATCH_SECONDS,
    ) -> None:
        """``monitor`` is the capture monitor, for the live picture and the tracking. ``calibration_dir``
        is read when a check starts. ``streams`` is what the launcher reported of this run's camera streams,
        and ``camera_for`` the camera the station assigns to a role. ``video_room`` reaches the cameras that
        arrive over LiveKit; without it none is known to. ``take_running`` says whether a take is being
        recorded or a recording command is under way. ``capture_away`` says what the backend itself is doing
        about capture that keeps it from running (it restarts it, or has given it up while the gloves are
        calibrated), or None. ``watch_seconds`` is how often the lease is looked at."""
        self._monitor = monitor
        self._calibration_dir = calibration_dir
        self._streams = streams if streams is not None else StreamsState()
        self._camera_for = camera_for
        self._monotonic = monotonic
        self._room = video_room
        self._take_running = take_running
        self._capture_away = capture_away
        self._watch_seconds = watch_seconds
        self._check: _Check | None = None
        # What became of the last check when it was not the page that stopped it, for a page that still asks.
        self._ended: str | None = None
        self._watcher: asyncio.Future[None] | None = None
        # One start, stop or other ending at a time: each may wait for the video room to be left.
        self._changing = asyncio.Lock()
        # Leaves that a take did not wait out, kept until they end.
        self._behind: set[asyncio.Future[None]] = set()

    # --- starting and stopping ---------------------------------------------------------------------------------

    async def start(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Start a check of the installed head-camera calibration against the board ``body`` describes, in
        place of any check started before; answers with its status. Refused (409) with the reason when the
        calibration cannot be judged at all, and while a take records. For a camera that arrives over LiveKit
        the video room is joined in the background, and the status says what is waited for."""
        board = parse_board(body.get("board"))
        async with self._changing:
            camera = self._camera_for(HEAD_ROLE)
            if camera is None:
                raise CalibrationRefusal(409, f"no camera is assigned to the {ROLE_PHRASES[HEAD_ROLE]} role")
            self._refuse_beside_a_take()
            # Without the launcher's report it is not known whether this camera's pictures are corrected, and
            # so which camera matrix they are pictures of.
            if streams_unknown(self._streams):
                raise CalibrationRefusal(409, RECTIFIED_UNKNOWN)
            stream = None if self._room is None else self._room.stream(camera)
            if stream is not None:
                # Said before the room is joined: nothing that waiting in it could change.
                unusable = self._room.refusal(stream)
                if unusable is not None:
                    raise CalibrationRefusal(409, bounded(unusable))
            elif self._monitor.preview.camera(camera) is None:
                raise CalibrationRefusal(409, NO_LIVE_PICTURE)
            lens, headset_camera, lag_s, corrected = await asyncio.to_thread(self._installed, camera)
            # A take may have started while the files were read.
            self._refuse_beside_a_take()
            # The check before this one leaves the room before this one joins it.
            await self._end(None)
            pictures: Pictures = (
                DeliveredPictures(self._monitor.preview, camera) if stream is None else self._room.pictures(stream)
            )
            pictures.open()
            now = self._monotonic()
            check = _Check(camera, board, lens, headset_camera, corrected, lag_s, now, pictures, now)
            check.waiting_for = pictures.waiting()
            self._check = check
            self._watcher = asyncio.ensure_future(self._watch(check))
            return self._status(check)

    def _refuse_beside_a_take(self) -> None:
        """Refuse (409) while a take is being recorded or a recording command is under way, and while the
        backend itself keeps capture from running, in the words it says that with everywhere else."""
        if self._take_running():
            raise CalibrationRefusal(409, TAKE_RUNNING)
        # Without capture there is no tracking to judge a picture by, and what picture there is may be stale.
        away = self._capture_away()
        if away is not None:
            raise CalibrationRefusal(409, bounded(away))

    def _installed(self, camera: str) -> tuple[Intrinsics, np.ndarray, float, bool]:
        """The installed head-camera calibration as the check uses it: the camera this run's pictures show,
        its position on the headset, how far its pictures lag the tracking, and whether the camera is a
        corrected one. Refused (409) when a file is missing, unreadable, another camera's or made with another
        tracking source; file work, for a worker thread. Reads, and writes nothing."""
        directory = Path(self._calibration_dir())
        try:
            lens = load_intrinsics(directory / HEAD_INTRINSICS)
            headset_camera = load_headset_extrinsics(directory / HEAD_EXTRINSICS)
            # Read once more for its stamps and its lag: the loader gives the pose alone.
            position = read_json_object(directory / HEAD_EXTRINSICS)
        except CalibrationFileError as exc:
            raise CalibrationRefusal(409, bounded(f"{CALIBRATE_HEADSET_FIRST}: {exc}")) from None
        stamps = (
            other_camera_problem(lens.record, camera, HEAD_INTRINSICS),
            other_camera_problem(position, camera, HEAD_EXTRINSICS),
            pose_source_problem(position, HEAD_EXTRINSICS),
        )
        elsewhere = next(filter(None, stamps), None)
        if elsewhere is not None:
            raise CalibrationRefusal(409, bounded(f"{CALIBRATE_HEADSET_FIRST}: {elsewhere}"))
        try:
            # A picture the bridge corrected is one of the corrected camera, which the lens's numbers do not fit.
            corrected = self._streams.corrected_camera(camera)
        except CalibrationFileError as unusable:
            raise CalibrationRefusal(
                409, bounded(f"this camera's video is being corrected, and {unusable}")
            ) from None
        # Live tracking times are the capture server's own, with no latency taken off them.
        lag_s = camera_lag_of_take(position, 0.0).seconds
        return (lens if corrected is None else corrected), headset_camera, lag_s, corrected is not None

    async def stop(self) -> dict[str, Any]:
        """End the check, if one runs, and leave the video room if it was in it. Nothing was written, so
        there is nothing to keep or to undo."""
        async with self._changing:
            await self._end(None)
        return {"phase": STOPPED, "note": READS_ONLY}

    async def yield_to_take(self) -> None:
        """End the check because a take is starting: the two never run together, and the recorder joins the
        video room for the take itself. Awaited before the recorder's join, which it never refuses and never
        holds for long: the check is over at once, and a leave the room is slow to answer finishes behind
        the take, which joins under an identity of its own."""
        async with self._changing:
            if self._check is None:
                return
            logger.info("The live calibration check ended for a take that is starting")
            leave = asyncio.ensure_future(self._end(ENDED_FOR_TAKE))
            _ = await asyncio.wait({leave}, timeout=YIELD_SECONDS)
            if not leave.done():
                logger.warning("The live calibration check is still leaving the video room as the take starts")
                self._behind.add(leave)
                leave.add_done_callback(self._behind.discard)

    async def aclose(self) -> None:
        """End the check at shutdown, so that the backend is not left in the video room, and give a leave
        that a take left behind a moment to finish."""
        async with self._changing:
            await self._end(None)
            if self._behind:
                _ = await asyncio.wait(set(self._behind), timeout=YIELD_SECONDS)

    async def _end(self, reason: str | None) -> None:
        """End the check that runs, if one does, and leave the video room if it was in it. ``reason`` is
        what a page that still asks is told became of it; None for an end the page itself asked for. Called
        under the lock. Never raises: whoever ends a check, a take or a shutdown among them, is not failed
        by how the check left."""
        check, watcher = self._check, self._watcher
        self._check, self._watcher, self._ended = None, None, reason
        # The watcher is this check's; when it is the watcher that ends it, the watcher is the caller.
        if watcher is not None and watcher is not asyncio.current_task():
            watcher.cancel()
        if check is not None:
            try:
                await check.pictures.close()
            except Exception:  # noqa: BLE001 -- the check is over either way; how it left is for the log
                logger.exception("The live calibration check did not leave cleanly")

    async def _watch(self, check: _Check) -> None:
        """End ``check`` when it has run for its longest length, and, when its pictures hold the backend's
        place in the video room, once no page has asked about it for the length of its lease. A page that was
        closed or lost its connection cannot stop its check, a tab left open never does, and the backend must
        not stay in the room or at work for either. Cancelled when the check ends any other way."""
        reason = None
        while reason is None:
            await asyncio.sleep(self._watch_seconds)
            now = self._monotonic()
            if now - check.started > MAX_CHECK_SECONDS:
                reason = ENDED_LONG
            # The lease is for what a forgotten check would hold: a check of a camera the capture server
            # delivers holds nothing between two polls.
            elif check.pictures.leased and now - check.asked > LEASE_SECONDS:
                reason = ENDED_UNASKED
            # Capture that the backend restarts comes back as another session: the check does not carry what
            # it gathered across it, and does not stay in the video room meanwhile.
            elif self._capture_away() is not None:
                reason = ENDED_FOR_CAPTURE
        async with self._changing:
            # Another check may have taken this one's place while the lock was waited for.
            if self._check is check:
                logger.info("The live calibration check ended on its own: %s", reason)
                await self._end(reason)

    # --- looking -----------------------------------------------------------------------------------------------

    async def poll(self) -> dict[str, Any]:
        """Where the check stands, after a look at the newest live picture when there is a new one. Refused
        (404) when no check runs, with what became of one that ended without the page stopping it."""
        check = self._check
        if check is None:
            raise CalibrationRefusal(404, self._ended or NO_CHECK)
        # Asking is the lease.
        check.asked = self._monotonic()
        # Polls must not pile up behind a detection: one that finds another at work answers with what is known.
        if not check.looking:
            await self._look(check)
        return self._status(check)

    async def _look(self, check: _Check) -> None:
        """Take the head poses that arrived, and look at a picture not yet seen once the tracking has reached
        its time."""
        self._collect_poses(check)
        pictures, now = check.pictures, self._monotonic()
        # A video room that gave up says why; no picture will come from it again.
        failure = pictures.failure()
        if failure is not None:
            check.waiting_for, check.unavailable, check.preview, check.held = None, bounded(failure), None, None
            return
        # While the room is being joined there is nothing to look at, and nothing wrong either.
        check.waiting_for = pictures.waiting()
        if check.waiting_for is not None:
            return
        picture = pictures.newest()
        if picture is None or now - picture.received_monotonic > _LIVE_SECONDS:
            check.unavailable, check.preview, check.held = NO_LIVE_PICTURE, None, None
            return
        if picture.key != check.seen:
            check.seen = picture.key
            if check.origin_ns is None:
                check.origin_ns = picture.capture_time_ns
            # A picture that already waits keeps its turn: the tracking reaches it before a newer one.
            if check.held is None:
                check.held = (picture.content, self._seconds(check, picture), now)
        if check.held is None:
            return
        content, seconds, since = check.held
        # The later of the two samples a picture's head pose lies between may not have arrived yet. Tracking
        # that stays away is the library's to report, so the wait for it is bounded.
        reached = check.tracked_until is not None and check.tracked_until >= seconds
        if not reached and now - since < _TRACKING_WAIT_S:
            return
        check.held, check.looking = None, True
        track, check.poses = check.poses, []
        try:
            looked = await asyncio.to_thread(self._observe, check, content, seconds, track)
        except Exception:  # noqa: BLE001 -- the check only reports; its failure must not fail the poll
            logger.exception("The live calibration check failed on a picture")
            looked = None
        finally:
            check.looking = False
        if looked is None:
            # What the check found before stands; only this picture said nothing.
            check.unavailable, check.preview = CHECK_FAILED, None
            return
        found, check.preview = looked
        if isinstance(found, str):
            # The picture is shown as it came: nothing in it is judged, and the sentence says why.
            check.unavailable = found
        else:
            check.unavailable, check.record = None, found

    @staticmethod
    def _seconds(check: _Check, picture: Picture) -> float:
        """A picture's time on the check's clock, which is the tracking's: the camera's stored lag behind the
        tracking comes off it. A capture server picture carries the capture server's time, and a video room
        picture the time the recorder's feed placed it at on this machine's clock, where the tracking's times
        are too."""
        assert check.origin_ns is not None  # set from the first picture or tracking sample, before any look
        return (picture.capture_time_ns - check.origin_ns) / 1e9 - check.lag_s

    def _collect_poses(self, check: _Check) -> None:
        """Queue the head pose of every tracking sample that arrived since the last look, on the check's
        clock. Each is placed by the capture server's own time for it, since arrivals bunch."""
        arrived = self._monitor.preview.tracking_after(check.handed)
        if not arrived:
            return
        check.handed = arrived[-1].sequence
        if check.origin_ns is None:
            check.origin_ns = arrived[0].capture_time_ns
        # Counted whether or not the sample holds a head: tracking that arrives without one is not waited for.
        check.tracked_until = (arrived[-1].capture_time_ns - check.origin_ns) / 1e9
        for sample in arrived:
            head = live_tracking(sample.payload).head
            if head is not None:
                check.poses.append(((sample.capture_time_ns - check.origin_ns) / 1e9, head))
        # While no picture is judged nothing takes the poses away. Only those a picture could still be placed
        # among are kept: a picture older than this is not looked at.
        oldest = check.tracked_until - _POSES_KEPT_S
        if check.poses and check.poses[0][0] < oldest:
            check.poses = [pose for pose in check.poses if pose[0] >= oldest]

    @staticmethod
    def _observe(
        check: _Check, content: bytes | DecodedFrame, seconds: float, track: list[tuple[float, np.ndarray]]
    ) -> tuple[dict[str, Any] | str, dict[str, Any]] | None:
        """One picture through the library's check: its record, and the picture with the corners seen and
        the corners predicted drawn on it. For a picture the installed calibration does not describe, the
        reason in words and the picture as it came. None for a picture that does not decode. ``content`` is
        a JPEG the capture server delivered or a frame the video room's feed decoded. Decoding and detection,
        for a worker thread; one call at a time."""
        # A decoded frame is the feed's own array, so the check is given a copy in the order OpenCV takes.
        frame = decoded_jpeg(content) if isinstance(content, bytes) else content.bgr()
        if frame is None:
            return None
        # A camera started in another picture mode sends pictures the installed camera matrix was not solved on.
        if size_wh(frame) != tuple(check.lens.image_size_wh):
            found: dict[str, Any] | str = OTHER_SIZE.format(
                has=size_wh(frame), had=tuple(check.lens.image_size_wh)
            )
            shown = frame
        else:
            if check.check is None:
                check.check = LiveCheck(check.board, check.lens, check.headset_camera, size_wh(frame))
            found = finite(check.check.observe(frame, seconds, track))
            shown = _overlay(frame, found)
        width, height = size_wh(shown)
        return found, {"jpeg": jpeg_text(shown), "width": width, "height": height}

    def _status(self, check: _Check) -> dict[str, Any]:
        """The check as the page reads it."""
        return {
            "phase": CHECKING,
            "camera": check.camera,
            # Which description of the camera the board is posed and its corners predicted with.
            "corrected": check.corrected,
            "camera_lag_ms": round(check.lag_s * 1000.0, 3),
            "elapsed_s": round(self._monotonic() - check.started, 1),
            "available": check.unavailable is None,
            "unavailable_reason": check.unavailable,
            # Whether the backend is in the video room for this check, and what it waits for there.
            "video_room": check.pictures.in_room,
            "waiting": check.waiting_for,
            "check": check.record,
            "preview": check.preview,
            "note": f"{READS_ONLY} {JOINS_ROOM}" if check.pictures.in_room else READS_ONLY,
        }
