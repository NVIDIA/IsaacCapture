# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Feeds received LiveKit camera frames into a take's recording ingress.

A frame is recorded only when its timestamp is on the publisher's monotonic clock: the time the frame was ready
to encode (``PUBLISHER_MONOTONIC_US``) or the sensor's capture event (``SENSOR_CAPTURE_MONOTONIC_US``). The
saved time means whichever the stream declares; frame-ready time is later than capture by the publisher's
capture and conversion delay, and neither is proof of physical alignment with tracking. It is placed on this
machine's monotonic clock, the one the tracking samples use, through the mapping the receiver's clock-sync
client builds from four-timestamp exchanges with the same publisher. There is one path: a stream with any other
basis, a missing or stale mapping, or a mapping that jumped during the take stops the feed with that reason
instead of recording a guessed time. Arrival time is never used as capture time. A mapping carries its
uncertainty (half the exchange round trip), not an accuracy claim about the sensor.

Tracking times come from CaptureServer's monotonic clock, which agrees with this process's only when both run on
one machine, so recording LiveKit video is refused unless CaptureServer's URL is a loopback address.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from capture_server import protocol as p
from capture_server.frame_timing import (
    BUDGET_ENV,
    DEFAULT_BUDGET_MS,
    frame_age_is_plausible,
    uncertainty_budget_ns,
)
from capture_server.livekit_receiver import LIVEKIT_MISSING, LiveKitFrameReceiver, livekit_available
from capture_server.network_check import is_loopback_url
from recording_service import PixelFormat, VideoSample
from recording_service.stage_clock import StageClock

from .recording_adapter import MANUS_GLOVE_SOURCE, PICO_CONTROLLER_SOURCE, RecordingIngress

logger = logging.getLogger("isaaccapture.egocap.livekit_recording")

#: How long a published stream may send nothing before the take ends. Normal frame gaps are tens of milliseconds.
_MAX_SILENCE_S = 5.0
#: How long the room join may take before the take's start is refused.
_JOIN_TIMEOUT_S = 15.0
#: How long leaving the room may take before teardown moves on and lets the leave finish in the background.
_LEAVE_TIMEOUT_S = 10.0
#: Most mappings recorded as a take's timing evidence, the newest ones; the estimator may have adopted more.
_MAX_EVIDENCE_MAPPINGS = 64
#: What a source's ``prepare()`` is waiting for, for a caller that says so while it waits: the room join, each
#: stream's first frame, or a usable clock mapping from the publisher.
JOINING, FIRST_FRAME, CLOCK_MAPPING = "joining", "first_frame", "clock_mapping"
#: Getting the video ready (join, first frames, clock mapping) is logged with its stages, as a warning when it
#: took longer than this. A source that stands in the room does it before a take is asked for, and again by
#: itself when the room is lost; one that joins for a single use makes its user wait for it.
_SLOW_PREPARE_SECONDS = 0.3
#: How long a source that stands in the room waits before it tries the room again, by how often it has failed
#: in a row; the last figure holds from then on.
_REJOIN_BACKOFF_S = (0.5, 1.0, 2.0, 5.0)
#: How often a standing source looks at the room it is in and at the streams the session offers.
_STANDING_POLL_S = 0.25
#: What a standing source says while it is not in the room, for readiness and for a refused start.
JOINING_ROOM = "joining the video room"
RECONNECTING = "reconnecting to the video room"
CANNOT_JOIN = "the video room could not be joined; see the backend log"

# The bases recorded, and what each one's time means in the saved take.
_RECORDABLE_BASES: dict[p.LiveKitTimestampBasis, str] = {
    p.LiveKitTimestampBasis.PUBLISHER_MONOTONIC_US: "frame_ready",
    p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US: "sensor_capture",
}

# What each tracking source's saved time means today; none is a physical acquisition time.
_TRACKING_SEMANTICS: dict[str, str] = {
    "recorded_time": "the host's poll time for every tracking source, less a configured latency where one is set",
    "controllers": "device value is the pose-evaluation time (a predicted XrTime), not an acquisition time",
    "manus_gloves": "device value is host monotonic time at push; the SDK publishTime is not used",
    "physical_alignment": "unavailable: no tracking source carries a mapped device measurement time",
}


def sensor_capture_names(streams: Sequence[p.LiveKitCameraStream]) -> frozenset[str]:
    """The names of the recordable streams whose time is the sensor's capture event, which alignment requires."""
    return frozenset(s.name for s in streams if _RECORDABLE_BASES.get(s.timestamp_basis) == "sensor_capture")


def camera_time_basis(streams: Sequence[p.LiveKitCameraStream]) -> dict[str, tuple[str, str | None]]:
    """What each recordable stream's saved times are, for the camera timing summary.

    A sensor capture time is qualified; a frame-ready time is when the frame was ready to publish, not when the
    sensor captured it, so it is recorded as unavailable for that reason.
    """
    return {
        s.name: ("mapped_capture", None)
        if _RECORDABLE_BASES.get(s.timestamp_basis) == "sensor_capture"
        else ("unavailable", "frame_ready_time")
        for s in streams
    }


def tracking_event_time(latency: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """What each tracking source's saved time is, and whether it is a qualified event time.

    A source with a configured latency is saved as its host poll time minus that latency: an estimate, marked as
    one with the latency used, never a measurement of the device. One without a latency is only the host poll
    time and stays unqualified.
    """
    return {
        name: {
            "meaning": "host_poll_minus_latency",
            "estimated": True,
            "latency_s": latency[name],
            "qualified": True,
        }
        if name in latency
        else {"meaning": "host_poll_time", "qualified": False}
        for name in (PICO_CONTROLLER_SOURCE, MANUS_GLOVE_SOURCE)
    }


#: A stream's name as a streams file writes it, for the sentences below that begin with one.
_STREAM = r"[A-Za-z0-9_.\-]{1,64}: "
#: Every sentence :meth:`LiveKitRecordingSource.prepare` refuses a start with. They are written here for an
#: operator; anything else a start can fail with (what the room connection raised) is not.
_START_REFUSALS = tuple(
    re.compile(pattern)
    for pattern in (
        _STREAM + r"the LiveKit track was lost before recording started",
        _STREAM
        + r"the first frame carries no capture time, so it cannot be recorded "
        + r"\(the bridge publishes none while time sync is not up\)",
        _STREAM + r"frames are \d+x\d+, expected \d+x\d+",
        r"a LiveKit stream sent no frame before the recording could start",
        r"joining the LiveKit room took longer than [0-9.]+ s",
        r"the publisher did not answer clock-sync requests, so its frame times cannot be placed",
        r"the publisher's clock mapping jumped before the take started",
        r"the clock mapping is uncertain by [0-9.]+ ms, over the [0-9.]+ ms budget \([A-Z_]+\)",
        re.escape(JOINING_ROOM),
        re.escape(RECONNECTING),
        re.escape(CANNOT_JOIN),
        _STREAM + r"its sender is not publishing it",
        _STREAM + r"no frame for \d+ s",
        _STREAM + r"the camera was republished since the network check; run it again",
    )
)


def own_start_refusal(text: str) -> str | None:
    """The sentence of this module that ``text`` begins with, or None when it begins with none of them.

    For a caller that passes a refused start on to an operator: only what this module wrote is passed on.
    """
    for pattern in _START_REFUSALS:
        found = pattern.match(text)
        if found:
            return found.group(0)
    return None


def unrecordable_reason(started: Any, capture_server_url: str | None = None) -> str | None:
    """Why a started session's LiveKit streams cannot all be recorded, naming the first that cannot; else None.

    A stream that cannot be recorded is never left out of a take silently: recording is refused until it is
    removed from the streams file or made recordable. When ``capture_server_url`` is given and is not a
    loopback address, every LiveKit stream is refused because the clocks cannot be assumed to be shared.
    """
    if started is None:
        return None
    for stream in started.streams:
        if not isinstance(stream, p.LiveKitCameraStream):
            continue
        # Without the optional package no LiveKit stream can be received, so say so before anything else.
        if not livekit_available():
            return f"LiveKit stream {stream.name!r}: {LIVEKIT_MISSING}"
        if capture_server_url is not None and not is_loopback_url(capture_server_url):
            return (
                f"LiveKit stream {stream.name!r}: recording needs CaptureServer on this machine "
                f"(its clock must match tracking's), but it is at {capture_server_url!r}"
            )
        if stream.timestamp_basis not in _RECORDABLE_BASES:
            return (
                f"LiveKit stream {stream.name!r}: its timestamps are not on the publisher's monotonic clock, "
                "so it cannot be recorded"
            )
        if None in (stream.width, stream.height, stream.fps):
            return f"LiveKit stream {stream.name!r}: width, height and fps must be configured to record it"
    return None


class LiveKitRecordingFeed:
    """Moves every offered stream's frames from the receiver into the ingress of one take.

    Stops, with the reason in ``failure``, at the first frame that cannot be recorded honestly or when the ingress
    stops accepting; the recorder settles the take from that, so a source never goes missing silently.
    """

    def __init__(
        self,
        receiver: LiveKitFrameReceiver,
        streams: Sequence[p.LiveKitCameraStream],
        ingress: RecordingIngress,
        source_names: Mapping[int, str],
        *,
        on_failure: Callable[[str], None] | None = None,
        on_frame: Callable[[], None] | None = None,
        max_uncertainty_ns: int | None = None,
        not_before_s: float | None = None,
    ) -> None:
        missing = [s.name for s in streams if s.stream_id not in source_names]
        if missing:
            raise ValueError(f"no recording source for LiveKit stream(s): {missing}")
        self._receiver = receiver
        self._streams = {s.stream_id: s for s in streams}
        self._ingress = ingress
        self._source_names = dict(source_names)
        # The receiver was started with clock sync, so its client maps the publisher's clock onto this one.
        clock_sync = receiver.clock_sync
        if clock_sync is None:
            raise ValueError("the receiver has no clock-sync client; start it with clock_sync=True")
        self._clock = clock_sync
        self._on_failure = on_failure
        self._on_frame = on_frame
        self._max_uncertainty_ns = uncertainty_budget_ns() if max_uncertainty_ns is None else max_uncertainty_ns
        # The take began then, on this host's monotonic clock: a frame captured earlier is no part of it. A
        # receiver that was already in the room hands over frames it took in just before the take began.
        self._not_before_s = not_before_s
        self._tasks: list[asyncio.Task[None]] = []
        self.failure: str | None = None
        # Receiver counters at the start of the take: (queue_overflow, publication_changes, received,
        # missing_frames, frame_id_resets). The receiver's own counters run for the whole connection.
        self._baseline: dict[int, tuple[int, int, int, int, int]] = {}

    def loss(self) -> dict[str, dict[str, int]]:
        """What the receiver lost on the way to this take, per stream name (counted since the take began)."""
        out: dict[str, dict[str, int]] = {}
        for stream_id, stream in self._streams.items():
            counters = self._receiver.counters[stream_id]
            overflow, changes, received, missing, resets = self._baseline.get(stream_id, (0, 0, 0, 0, 0))
            out[stream.name] = {
                "received": counters.received - received,
                "queue_overflow": counters.queue_overflow - overflow,
                "publication_changes": counters.publication_changes - changes,
                "missing_frames": counters.missing_frames - missing,
                "frame_id_resets": counters.frame_id_resets - resets,
            }
        return out

    def start(self) -> None:
        """Begin feeding; one task per stream so a slow stream never delays another."""
        for stream_id in self._streams:
            counters = self._receiver.counters[stream_id]
            self._baseline[stream_id] = (
                counters.queue_overflow,
                counters.publication_changes,
                counters.received,
                counters.missing_frames,
                counters.frame_id_resets,
            )
        loop = asyncio.get_running_loop()
        self._tasks = [loop.create_task(self._run(stream_id)) for stream_id in self._streams]

    def end(self) -> None:
        """End the feed at this instant: no frame is offered to the ingress once this has returned.

        A cancelled task raises at its next step, before it can offer the frame it was waiting for. ``stop()``
        waits for the tasks to end.
        """
        for task in self._tasks:
            task.cancel()

    async def stop(self) -> None:
        """Stop feeding. Frames already offered to the ingress stay with it."""
        self.end()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                _ = await task
        self._tasks = []

    def _fail(self, reason: str) -> None:
        """Record the first reason feeding had to stop, once, and tell the recorder."""
        if self.failure is None:
            self.failure = reason
            logger.error("LiveKit recording feed stopped: %s", reason)
            if self._on_failure is not None:
                self._on_failure(reason)

    def _clock_problem(self) -> str:
        """What is wrong with the publisher's clock mapping right now, as a suffix for a failure reason (or "")."""
        if self._clock.discontinuity:
            return "; the publisher's clock mapping jumped"
        mapping = self._clock.mapping()
        if mapping is None:
            return "; no current clock mapping from the publisher (its clock-sync replies stopped)"
        if mapping.uncertainty_ns > self._max_uncertainty_ns:
            return f"; the clock mapping is uncertain by {mapping.uncertainty_ns / 1e6:.2f} ms, over the budget"
        return ""

    async def _run(self, stream_id: int) -> None:
        """Feed one stream until the take fails or the feed is stopped."""
        stream = self._streams[stream_id]
        source = self._source_names[stream_id]
        if stream.timestamp_basis not in _RECORDABLE_BASES:
            # Checked before any frame arrives: this stream cannot become recordable by waiting.
            self._fail(f"{stream.name}: its timestamps are not on the publisher's monotonic clock")
            return
        while self.failure is None:
            try:
                frame = await self._receiver.next_frame_or_lost(stream_id, timeout=_MAX_SILENCE_S)
            except asyncio.TimeoutError:
                # A track can stay published and send nothing; a take must not wait on it forever. With no frame
                # to carry the check, the clock mapping is judged here too, so a dead publisher says that it is.
                self._fail(
                    f"{stream.name}: no frame for {_MAX_SILENCE_S:.0f} s although the track is still published"
                    + self._clock_problem()
                )
                return
            if frame is None:
                # Whatever was queued has been taken; the camera is gone, and a recorded source must not vanish.
                self._fail(f"{stream.name}: the LiveKit track was lost")
                return
            # What the receiver lost since this take began: video that was not recorded must not look like video
            # that was, so a gap or a replaced publication ends the take with its reason.
            counters = self._receiver.counters[stream_id]
            overflow, changes, *_ = self._baseline[stream_id]
            if counters.queue_overflow > overflow:
                self._fail(
                    f"{stream.name}: the recorder fell behind and dropped "
                    f"{counters.queue_overflow - overflow} frame(s)"
                )
                return
            if counters.publication_changes > changes:
                self._fail(f"{stream.name}: the camera's publication was replaced during the take")
                return
            if frame.user_timestamp_us is None:
                self._fail(f"{stream.name}: a frame arrived without the publisher's frame timestamp")
                return
            # A mapping that jumped during the take, or went missing or stale, ends it: frames already recorded
            # keep the mapping they were made under, and none after is recorded with a guessed one.
            if self._clock.discontinuity:
                self._fail(f"{stream.name}: the publisher's clock mapping jumped during the take")
                return
            mapping = self._clock.mapping()
            if mapping is None:
                self._fail(
                    f"{stream.name}: no current clock mapping from the publisher (its clock-sync replies stopped)"
                )
                return
            if mapping.uncertainty_ns > self._max_uncertainty_ns:
                self._fail(
                    f"{stream.name}: the clock mapping is uncertain by {mapping.uncertainty_ns / 1e6:.2f} ms, "
                    f"over the {self._max_uncertainty_ns / 1e6:.2f} ms budget ({BUDGET_ENV})"
                )
                return
            capture_time = mapping.to_local_ns(frame.user_timestamp_us * 1000) / 1e9
            receive_time = frame.receive_time_ns / 1e9
            age = receive_time - capture_time
            if not frame_age_is_plausible(age):
                # A coarse validity check: a frame time far from this host's clock is not a frame time here.
                self._fail(
                    f"{stream.name}: the publisher's clock disagrees with this host's (frame age {age:+.3f} s)"
                )
                return
            if self._not_before_s is not None and capture_time < self._not_before_s:
                continue
            sample = VideoSample(
                source=source,
                image=frame.image,
                pixel_format=PixelFormat.RGB8,
                capture_time=capture_time,
                receive_time=receive_time,
                # The mapping that placed this frame, read once here: a later refresh must not relabel it.
                continuity=("clock_mapping", mapping.epoch),
                # The publisher's own frame number, so a missing frame shows in the recorded sequence.
                source_sequence=frame.frame_id,
            )
            if not self._ingress.offer(sample):
                # The ingress refuses once it has failed or stopped; it reports its own reason.
                self._fail(f"{stream.name}: the recording ingress is no longer accepting frames")
                return
            if self._on_frame is not None:
                try:
                    self._on_frame()
                except Exception:  # noqa: BLE001 -- a readiness-hook bug must not stop this stream's feed
                    logger.exception("%s: the on-frame readiness hook raised", stream.name)


def recordable_livekit_streams(started: Any) -> tuple[p.LiveKitCameraStream, ...]:
    """The LiveKit streams of a started session that a recording may include.

    A stream is recordable when its timestamps are on the publisher's monotonic clock (frame-ready or sensor
    capture time) and its geometry is configured: the recording
    schema fixes each source's size and rate when the session opens. The rest remain preview-only.
    """
    if started is None:
        return ()
    return tuple(
        s
        for s in started.streams
        if isinstance(s, p.LiveKitCameraStream)
        and s.timestamp_basis in _RECORDABLE_BASES
        and None not in (s.width, s.height, s.fps)
    )


class LiveKitRecordingSource:
    """The recorder's LiveKit video: in the room before a take, feeding during it, and still there after it.

    A source told to ``stand()`` joins the room as soon as the session offers recordable streams and stays in it
    between takes, so a take's video begins at the press: nothing of the join (the room, a first frame of every
    camera checked against its configured size, a usable clock mapping) is waited for then. It rejoins by
    itself, with a bounded backoff, when the room is lost, the streams change or the publisher's clock mapping
    jumped, and says what it waits for in ``problem()``. It leaves when the session offers no stream any more
    and at ``close()``; never per take. Frames that arrive while no take is fed are decoded by the SDK, counted
    and let go.

    A source that was not told to stand joins in ``prepare()`` and leaves in ``stop()``: a single use, as the
    live calibration check makes of it. The browser's own connection is separate and unaffected.
    """

    def __init__(
        self,
        recordable_streams: Callable[[], Sequence[p.LiveKitCameraStream]],
        make_token: Callable[[str], str],
        *,
        first_frame_timeout_s: float = 10.0,
        join_timeout_s: float = _JOIN_TIMEOUT_S,
        leave_timeout_s: float = _LEAVE_TIMEOUT_S,
        rejoin_backoff_s: Sequence[float] = _REJOIN_BACKOFF_S,
        poll_s: float = _STANDING_POLL_S,
        silence_s: float = _MAX_SILENCE_S,
        tested_tracks: Callable[[], Mapping[int, str]] | None = None,
    ) -> None:
        # The LiveKit track each camera was network-checked on, when the server ran a check; a different track now
        # means the camera was republished since, so that verdict says nothing about it.
        self._tested_tracks = tested_tracks
        self._recordable_streams = recordable_streams
        self._make_token = make_token
        self._first_frame_timeout_s = first_frame_timeout_s
        self._join_timeout_s = join_timeout_s
        self._leave_timeout_s = leave_timeout_s
        self._rejoin_backoff_s = tuple(rejoin_backoff_s)
        self._poll_s = poll_s
        self._silence_s = silence_s
        # Room joins and leaves that outlived their deadline; held so they are not garbage-collected mid-flight.
        self._background: set[asyncio.Future[None]] = set()
        self._streams: tuple[p.LiveKitCameraStream, ...] = ()
        self._receiver: LiveKitFrameReceiver | None = None
        self._feed: LiveKitRecordingFeed | None = None
        # Read from the environment once per join, so the feed and the saved evidence use the same figure.
        self._budget_ns = int(DEFAULT_BUDGET_MS * 1e6)
        #: What a join is waiting for right now, or was waiting for when it failed; None before one runs and
        #: once it has succeeded.
        self.stage: str | None = None
        # The task that keeps a standing source in the room, and whether the source stands at all.
        self._keeper: asyncio.Task[None] | None = None
        self._standing = False
        # Whether the room is joined, every camera has sent a checked first frame and the clock mapping was usable.
        self._ready = False
        # What a standing source that is not in the room waits for, in words.
        self._waiting: str | None = None
        # When each stream's count of received frames last grew, on this host's monotonic clock.
        self._last_frame: dict[int, tuple[int, float]] = {}
        # Where the take being fed began in the clock-sync client's own counts, so that the take's evidence is
        # the take's and not the whole connection's: (monotonic ns, exchanges rejected, mappings trimmed).
        self._take_began: tuple[int, int, int] = (0, 0, 0)

    # --- standing in the room -------------------------------------------------------------------------------

    def stand(self) -> None:
        """Keep the room joined from now on, for as long as the session offers recordable streams."""
        self._standing = True
        if self._keeper is None or self._keeper.done():
            self._keeper = asyncio.get_running_loop().create_task(self._keep_joined())

    async def close(self) -> None:
        """Stop standing and leave the room: for shutdown. Safe to call at any point and more than once."""
        keeper, self._keeper = self._keeper, None
        self._standing = False
        if keeper is not None:
            keeper.cancel()
            # A join the keeper was in the middle of leaves the room it was entering as it is cancelled.
            _ = await asyncio.gather(keeper, return_exceptions=True)
        await self._leave_room()

    def problem(self) -> str | None:
        """Why a take's video could not begin right now, as a sentence for whoever shows readiness; None when
        it could, when the session offers no stream through a room, and while a take is fed (its feed ends it
        for anything that goes wrong, with the reason)."""
        detail = self._problem_detail()
        return None if detail is None else f"video not ready: {detail}"

    def _problem_detail(self) -> str | None:
        """What ``problem()`` says after its first words; a refused start says the same."""
        if not self._standing or self._feed is not None or not tuple(self._recordable_streams()):
            return None
        receiver = self._receiver
        if not self._ready or receiver is None:
            return self._waiting or JOINING_ROOM
        if self._rejoin_reason(tuple(self._recordable_streams())) is not None:
            return RECONNECTING
        now = time.monotonic()
        for stream in self._streams:
            # A track that went away comes back by itself when its sender publishes it again: nothing is rejoined.
            if not receiver.counters[stream.stream_id].subscribed:
                return f"{stream.name}: its sender is not publishing it"
            _count, since = self._last_frame.get(stream.stream_id, (0, now))
            if now - since > self._silence_s:
                return f"{stream.name}: no frame for {now - since:.0f} s"
        return self._mapping_problem(receiver)

    def readiness(self) -> dict[str, Any] | None:
        """What this source has observed of the video room and each recordable camera, for a status response.

        Only observed facts. A camera is ``None`` in every observed field while no room is joined, and while
        the join itself is still under way (the receiver exists then but no track can have been subscribed
        yet); that is not the same as a camera known to be missing. ``frames_received`` counts this join's
        frames. ``last_frame_age_s`` is None until the poll has seen one arrive (a positive count can precede it
        while another camera's first frame is awaited) and is measured from when the count was
        last seen to grow, at the poll's resolution. ``prepared`` is whether the join found a checked first
        frame of every camera and a usable clock mapping, not that frames still flow: read it with the ages.
        None when this source does not stand or the session offers no recordable stream.
        """
        recordable = tuple(self._recordable_streams())
        # A source that is not standing in the room, or has nothing to record, has nothing to report.
        if not self._standing or not recordable:
            return None
        # The receiver is held from before the join starts; until the join returns, nothing in it was observed.
        # Counters of a receiver made for other streams are not paired with these descriptors either.
        receiver = self._receiver if self.stage != JOINING and recordable == self._streams else None
        now = time.monotonic()
        cameras = []
        for stream in recordable:
            seen: dict[str, Any] = {
                "name": stream.name,
                "subscribed": None,
                "frames_received": None,
                "last_frame_age_s": None,
            }
            # Observed facts exist only for a room that is joined; before that every one stays unknown.
            if receiver is not None and stream.stream_id in receiver.counters:
                counter = receiver.counters[stream.stream_id]
                seen["subscribed"] = counter.subscribed
                seen["frames_received"] = counter.received
                # A count of zero has no last frame, however long the room has been joined.
                if counter.received > 0 and stream.stream_id in self._last_frame:
                    seen["last_frame_age_s"] = round(now - self._last_frame[stream.stream_id][1], 1)
            cameras.append(seen)
        return {
            "joined": receiver is not None,
            # Both describe the room joined for these streams, not one prepared for an earlier offer.
            "prepared": self._ready and receiver is not None,
            "feeding": self._feed is not None and recordable == self._streams,
            "stage": self.stage,
            "waiting": self._waiting,
            "timing_problem": None if receiver is None else self._mapping_problem(receiver),
            "cameras": cameras,
        }

    def _rejoin_reason(self, streams: tuple[p.LiveKitCameraStream, ...]) -> str | None:
        """Why the room joined now has to be left and joined again, for the log; None when it need not be."""
        receiver = self._receiver
        if receiver is None:
            return None
        if receiver.failed.is_set():
            return "the room connection was lost"
        if streams != self._streams:
            return "the session offers other streams"
        # A jump is remembered by the clock-sync client for the life of its connection. Left standing it would
        # refuse every later take, so the connection is replaced: a new one starts with a clean estimator.
        if receiver.clock_sync is not None and receiver.clock_sync.discontinuity:
            return "the publisher's clock mapping jumped"
        return None

    def _note_frames(self) -> None:
        """Remember when each stream last delivered a frame, from the receiver's own counts."""
        receiver = self._receiver
        if receiver is None:
            return
        now = time.monotonic()
        for stream in self._streams:
            received = receiver.counters[stream.stream_id].received
            if self._last_frame.get(stream.stream_id, (-1, now))[0] != received:
                self._last_frame[stream.stream_id] = (received, now)

    async def _keep_joined(self) -> None:
        """Join the room when the session offers streams, rejoin when it must be, leave when it offers none."""
        failures = 0
        while True:
            streams = tuple(self._recordable_streams())
            try:
                if self._feed is not None:
                    # A take is being fed. Its feed ends it for anything that goes wrong; the room is never
                    # taken from under it, and whatever is wrong is still wrong when the take is over.
                    pass
                elif not streams:
                    if self._receiver is not None:
                        logger.info("leaving the video room: the session offers no stream to record")
                        await self._leave_room()
                    self._waiting = None
                elif self._receiver is None:
                    await self._enter_room(streams)
                    failures = 0
                    self._waiting = None
                else:
                    why = self._rejoin_reason(streams)
                    if why is not None:
                        logger.warning("rejoining the video room: %s", why)
                        self._waiting = RECONNECTING
                        await self._leave_room()
                        continue
            except Exception as exc:  # noqa: BLE001 -- whatever a join fails with, the next try is made
                failures += 1
                self._waiting = own_start_refusal(str(exc)) or CANNOT_JOIN
                wait = self._rejoin_backoff_s[min(failures, len(self._rejoin_backoff_s)) - 1]
                logger.warning("the video room is not ready (try %d, next in %g s): %s", failures, wait, exc)
                await asyncio.sleep(wait)
                continue
            self._note_frames()
            await asyncio.sleep(self._poll_s)

    # --- a take's video -------------------------------------------------------------------------------------

    async def prepare(self) -> None:
        """Have the video ready for a take, or raise with what it waits for.

        A standing source is ready already and answers at once: it never joins here, so a take's start waits
        for no room. One that is not ready refuses in the sentence ``problem()`` gives readiness. A source that
        does not stand joins now and waits for a usable first frame from every stream. Either runs before the
        take's storage opens, so a missing camera fails the start instead of a half-written take. Does nothing
        when the session offers no recordable stream.
        """
        if self._standing:
            waiting = self._problem_detail()
            if waiting is not None:
                raise RuntimeError(waiting)
            return
        self.stage = None
        streams = tuple(self._recordable_streams())
        if not streams:
            self._streams = ()
            return
        await self._enter_room(streams)

    async def _enter_room(self, streams: tuple[p.LiveKitCameraStream, ...]) -> None:
        """Join the room of ``streams``, take a checked first frame of each and wait for a usable clock mapping;
        on any failure the room is left again and the failure raised."""
        self.stage = None
        self._streams = streams
        # Frame times of an earlier join say nothing of this one, even for a reused stream id.
        self._last_frame = {}
        # A bad budget setting fails the join here, before the room is joined.
        self._budget_ns = uncertainty_budget_ns()
        receiver = LiveKitFrameReceiver(streams, self._make_token(streams[0].room), clock_sync=True)
        self._receiver = receiver
        clock = StageClock()
        try:
            self.stage = JOINING
            with clock.stage("joining the room"):
                await self._join(receiver)
            self.stage = FIRST_FRAME
            with clock.stage("first frame of every camera"):
                await self._first_frames(receiver)
            self._require_current_tracks(receiver)
            self.stage = CLOCK_MAPPING
            with clock.stage("clock mapping"):
                await self._wait_for_mapping(receiver)
            self.stage = None
            clock.log(logger, _SLOW_PREPARE_SECONDS, "getting the take's video ready")
        except asyncio.TimeoutError as exc:
            await self._leave_room()
            raise RuntimeError("a LiveKit stream sent no frame before the recording could start") from exc
        except BaseException:
            await self._leave_room()
            raise
        if self._standing:
            # Nothing takes frames until a take begins: they are counted and let go from here on.
            receiver.hold(False)
        self._last_frame = {}
        self._note_frames()
        self._ready = True

    async def _first_frames(self, receiver: LiveKitFrameReceiver) -> None:
        """Take every stream's first frame and refuse one that is lost, carries no capture time or has the
        wrong size."""
        for stream in self._streams:
            frame = await asyncio.wait_for(
                receiver.next_frame_or_lost(stream.stream_id), self._first_frame_timeout_s
            )
            if frame is None:
                raise RuntimeError(f"{stream.name}: the LiveKit track was lost before recording started")
            # A take records the publisher's capture time, so a source that sends none cannot start one.
            if frame.user_timestamp_us is None:
                raise RuntimeError(
                    f"{stream.name}: the first frame carries no capture time, so it cannot be recorded "
                    "(the bridge publishes none while time sync is not up)"
                )
            if frame.image.shape[:2] != (stream.height, stream.width):
                raise RuntimeError(
                    f"{stream.name}: frames are {frame.image.shape[1]}x{frame.image.shape[0]}, "
                    f"expected {stream.width}x{stream.height}"
                )

    async def _join(self, receiver: LiveKitFrameReceiver) -> None:
        """Run ``receiver.start()`` with a deadline on the wait, never on the join itself.

        Cancelling ``Room.connect`` can strand the SDK's room-event handshake, so a join that is late (or whose
        caller is cancelled) keeps running and the receiver is retired once it finishes.
        """
        join = asyncio.ensure_future(receiver.start())
        try:
            _ = await asyncio.wait({join}, timeout=self._join_timeout_s)
        except BaseException:
            self._retire_after_join(join, receiver)
            raise
        if not join.done():
            self._retire_after_join(join, receiver)
            raise RuntimeError(f"joining the LiveKit room took longer than {self._join_timeout_s:g} s")
        # A join that failed raises here, with the receiver still ours to stop.
        join.result()

    def _retire_after_join(self, join: asyncio.Future[None], receiver: LiveKitFrameReceiver) -> None:
        """Hand an unfinished join to a background task that leaves the room as soon as the join ends."""
        if join.done():
            return
        # This source no longer owns the receiver: stop() must not leave a room that is still being joined.
        self._receiver = None
        self._background.add(join)

        def _leave(done: asyncio.Future[None]) -> None:
            self._background.discard(done)
            if not done.cancelled() and done.exception() is not None:
                logger.warning("late LiveKit room join failed: %s", done.exception())
            self._track(asyncio.ensure_future(receiver.stop()), "leaving the room after a late join")

        join.add_done_callback(_leave)

    def _track(self, task: asyncio.Future[None], what: str) -> None:
        """Keep a background task referenced until it ends, logging a failure instead of losing it."""
        self._background.add(task)

        def _done(finished: asyncio.Future[None]) -> None:
            self._background.discard(finished)
            if not finished.cancelled() and finished.exception() is not None:
                logger.warning("%s failed: %s", what, finished.exception())

        task.add_done_callback(_done)

    def _require_current_tracks(self, receiver: LiveKitFrameReceiver) -> None:
        """Refuse the start if a camera's track is lost, or is a different one than the check measured."""
        tested = self._tested_tracks() if self._tested_tracks is not None else {}
        now = receiver.track_ids()
        for stream in self._streams:
            # A frame can still be queued after its track ended, so loss is checked directly.
            if receiver.is_lost(stream.stream_id):
                raise RuntimeError(f"{stream.name}: the LiveKit track was lost before recording started")
            if stream.stream_id in tested and now.get(stream.stream_id) != tested[stream.stream_id]:
                raise RuntimeError(
                    f"{stream.name}: the camera was republished since the network check; run it again"
                )

    def _mapping_problem(self, receiver: LiveKitFrameReceiver) -> str | None:
        """Why the publisher's clock mapping cannot be used to start a take right now, or None when it can."""
        clock_sync = receiver.clock_sync
        mapping = None if clock_sync is None else clock_sync.mapping()
        if clock_sync is None or mapping is None:
            return "the publisher did not answer clock-sync requests, so its frame times cannot be placed"
        if clock_sync.discontinuity:
            return "the publisher's clock mapping jumped before the take started"
        if mapping.uncertainty_ns > self._budget_ns:
            return (
                f"the clock mapping is uncertain by {mapping.uncertainty_ns / 1e6:.2f} ms, "
                f"over the {self._budget_ns / 1e6:.2f} ms budget ({BUDGET_ENV})"
            )
        return None

    async def _wait_for_mapping(self, receiver: LiveKitFrameReceiver) -> None:
        """Wait for a usable clock mapping: present, continuous and within the uncertainty budget.

        A mapping the feed would reject on its first frame refuses the start instead, with the reason, rather
        than opening a take that ends at once. The mapping may improve while waiting, so the check repeats until
        the deadline.
        """
        deadline = asyncio.get_running_loop().time() + self._first_frame_timeout_s
        while (problem := self._mapping_problem(receiver)) is not None:
            if asyncio.get_running_loop().time() >= deadline:
                raise RuntimeError(problem)
            await asyncio.sleep(0.05)

    def start(
        self,
        ingress: RecordingIngress,
        on_failure: Callable[[str], None],
        on_frame: Callable[[], None] | None = None,
    ) -> None:
        """Begin feeding the take's ingress with frames captured from now on: the take begins here.
        ``on_frame`` runs after each frame is offered, so a source that falls silent while video keeps
        arriving is still noticed."""
        receiver = self._receiver
        if receiver is None:
            return
        # The camera may have been republished while storage opened; the take must record the tested publication.
        self._require_current_tracks(self._receiver)
        # What was queued was acquired before the take began. A standing receiver queued nothing; from here on
        # it holds its frames for the feed.
        receiver.clear_queued()
        if self._standing:
            receiver.hold(True)
        clock_sync = receiver.clock_sync
        # A connection joined for this one use has nothing before the take but its own join: all of it is the
        # take's. One that stood in the room is counted from here.
        self._take_began = (0, 0, 0)
        if self._standing and clock_sync is not None:
            self._take_began = (time.monotonic_ns(), clock_sync.rejected, clock_sync.estimator.trimmed_mappings)
        source_names = {s.stream_id: s.name for s in self._streams}
        self._feed = LiveKitRecordingFeed(
            receiver,
            self._streams,
            ingress,
            source_names,
            on_failure=on_failure,
            on_frame=on_frame,
            max_uncertainty_ns=self._budget_ns,
            # A receiver that stood in the room hands over frames it took in just before the take began.
            not_before_s=time.monotonic() if self._standing else None,
        )
        self._feed.start()

    def mock_source_names(self) -> frozenset[str]:
        """The recording sources whose camera the producer declared mock. Read before ``stop()``."""
        return frozenset(s.name for s in self._streams if s.mock)

    def loss(self) -> dict[str, dict[str, int]] | None:
        """What the receiver lost on the way to the take in progress, or None when no take is feeding.

        Read before ``stop()``, which discards the feed.
        """
        return None if self._feed is None else self._feed.loss()

    def timing_evidence(self) -> dict[str, Any] | None:
        """The clock mappings this take's video was placed on the PC's clock with, for the take's attributes.

        None when there is no clock sync (nothing LiveKit was recorded). Read before ``stop()``. The mappings
        are the take's own: the one in force when it began and those adopted since, whatever the connection
        adopted before. A long take keeps only the newest; ``mappings_omitted_oldest`` counts the rest.
        """
        receiver = self._receiver
        clock_sync = None if receiver is None else receiver.clock_sync
        if clock_sync is None:
            return None
        # The estimator re-reports one exchange with a growing age allowance while no newer one arrives; keep the
        # first report of each exchange.
        unique = {(m.epoch, m.accepted_at_ns): m for m in reversed(clock_sync.estimator.history)}
        ordered = sorted(unique.values(), key=lambda m: (m.accepted_at_ns, m.epoch))
        began_ns, rejected_before, trimmed_before = self._take_began
        # A connection that stood in the room adopted mappings before this take began: only the last of those
        # placed any frame of the take.
        earlier = [m for m in ordered if m.accepted_at_ns < began_ns]
        ordered = earlier[-1:] + [m for m in ordered if m.accepted_at_ns >= began_ns]
        mappings = ordered[-_MAX_EVIDENCE_MAPPINGS:]
        return {
            "clock_mapping": {
                "method": "four_timestamp_exchange",
                "local_clock": "pc_monotonic",
                "remote_clock": "publisher_monotonic",
                "streams": [
                    {
                        "name": s.name,
                        "timestamp_basis": s.timestamp_basis.name,
                        "time_meaning": _RECORDABLE_BASES[s.timestamp_basis],
                    }
                    for s in self._streams
                ],
                "mappings": [
                    {
                        "epoch": m.epoch,
                        "offset_ns": m.offset_ns,
                        "rtt_ns": m.rtt_ns,
                        "uncertainty_ns": m.uncertainty_ns,
                        "accepted_at_ns": m.accepted_at_ns,
                    }
                    for m in mappings
                ],
                # A long take keeps only the newest mappings; this counts the older ones left out.
                "mappings_omitted_oldest": max(0, clock_sync.estimator.trimmed_mappings - trimmed_before)
                + len(ordered)
                - len(mappings),
                "uncertainty_budget_ns": self._budget_ns,
                "discontinuity": clock_sync.discontinuity,
                "exchanges_rejected": clock_sync.rejected - rejected_before,
                "mapping_current_at_stop": clock_sync.mapping() is not None,
            },
            # Per recorded source: what its saved time means and whether it is a qualified event time. A camera is
            # qualified only when its time is the sensor's capture event; a frame-ready time is not.
            "event_time": {
                # A stream is recorded under its own name (see start()), which is the key readers look it up by.
                **{
                    s.name: {
                        "meaning": _RECORDABLE_BASES[s.timestamp_basis],
                        "qualified": _RECORDABLE_BASES[s.timestamp_basis] == "sensor_capture",
                    }
                    for s in self._streams
                },
            },
            "tracking_semantics": _TRACKING_SEMANTICS,
        }

    def stop_feeding(self) -> None:
        """End the take's video at this instant; the room stays joined until ``stop()``.

        The recorder closes the take's ingress in the same step, so the video and the tracking end together
        and the feed never offers a frame to an ingress that refuses it. Does nothing when no take is fed.
        """
        if self._feed is not None:
            self._feed.end()

    async def stop(self) -> None:
        """End the take's feed. A standing source stays in the room, ready for the next take; one that joined
        for this use leaves it. Safe to call at any point, including after a failed prepare."""
        if not self._standing:
            await self._leave_room()
            return
        feed, self._feed = self._feed, None
        receiver = self._receiver
        try:
            if feed is not None:
                await feed.stop()
        finally:
            if receiver is not None:
                # No take consumes the frames any more: what is queued is let go, and so is what arrives.
                receiver.hold(False)
                receiver.clear_queued()

    async def _leave_room(self) -> None:
        """Stop feeding and leave the room, whatever stopping the feed raised."""
        feed, receiver = self._feed, self._receiver
        self._feed = self._receiver = None
        self._ready = False
        try:
            if feed is not None:
                await feed.stop()
        finally:
            # The room is left whatever stopping the feed raised: a feed that died must not keep a subscriber
            # in the room.
            if receiver is not None:
                # A stalled room leave must not block retiring the take's ingress; it is left to finish on its own.
                leave = asyncio.ensure_future(receiver.stop())
                self._track(leave, "leaving the LiveKit room")
                _ = await asyncio.wait({leave}, timeout=self._leave_timeout_s)
                if not leave.done():
                    logger.warning(
                        "leaving the LiveKit room took longer than %g s; continuing teardown",
                        self._leave_timeout_s,
                    )
