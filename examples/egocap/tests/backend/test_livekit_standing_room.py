# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The recorder's video source standing in the room between takes, against the suite's stand-in receiver.

It joins before any take is asked for, a take's start joins nothing and its video begins at the press, the room
is rejoined by itself when it must be, readiness says what is waited for, and nothing is left behind over many
takes and many room drops.
"""

from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace

import pytest

from capture_server.clock_exchange import ClockMapping
from egocap_web import livekit_recording as lrec
from egocap_web.livekit_recording import LiveKitRecordingSource
from tests.backend.test_livekit_recording_source import FakeIngress, FakeReceiver, frame, livekit_stream


class Clock:
    """A clock-sync client's facts, as the test sets them: one mapping at first, a clean record."""

    def __init__(self) -> None:
        self.discontinuity = False
        self.rejected = 0
        self.current = True
        self.estimator = SimpleNamespace(history=[mapping(0)], trimmed_mappings=0)

    def mapping(self):
        return self.estimator.history[-1] if self.current else None


def mapping(accepted_at_ns: int, epoch: int = 1) -> ClockMapping:
    return ClockMapping(
        epoch=epoch, offset_ns=0, rtt_ns=2_000, uncertainty_ns=1_000, accepted_at_ns=accepted_at_ns
    )


class Room(FakeReceiver):
    """The stand-in receiver with what a standing source asks of the real one."""

    #: Streams whose first frame is given as soon as a receiver exists, as cameras that are sending.
    sending: tuple = ()

    def __init__(self, streams, token, clock_sync=False):
        super().__init__(streams, token, clock_sync)
        self.clock_sync = Clock()
        self.failed = asyncio.Event()
        self.holds: list[bool] = []
        for stream in streams:
            self.counters[stream.stream_id].subscribed = True
            if stream in Room.sending:
                self.queues[stream.stream_id].put_nowait(frame(stream.stream_id))

    def hold(self, holding: bool) -> None:
        self.holds.append(holding)

    def send(self, stream_id: int) -> None:
        self.counters[stream_id].received += 1
        if self.holds and self.holds[-1]:
            self.queues[stream_id].put_nowait(frame(stream_id))


@pytest.fixture(autouse=True)
def room(monkeypatch):
    FakeReceiver.instances = []
    FakeReceiver.start_error = None
    FakeReceiver.start_gate = FakeReceiver.stop_gate = None
    FakeReceiver.mapping_ready = True
    FakeReceiver.tracks = {}
    FakeReceiver.lost = set()
    Room.sending = ()
    monkeypatch.setattr(lrec, "LiveKitFrameReceiver", Room)


class Station:
    """A standing source and the streams the session offers it, which the test changes."""

    def __init__(self, *streams, **kwargs) -> None:
        self.offered = tuple(streams)
        Room.sending = self.offered
        self.source = LiveKitRecordingSource(
            lambda: self.offered,
            lambda room: "token",
            first_frame_timeout_s=1.0,
            poll_s=0.005,
            rejoin_backoff_s=(0.01, 0.02),
            **kwargs,
        )

    async def ready(self) -> Room:
        """Stand, and wait until the source has no problem; the receiver it is in the room with."""
        self.source.stand()
        await self.until(lambda: self.source.problem() is None and Room.instances)
        return Room.instances[-1]

    @staticmethod
    async def until(condition) -> None:
        for _ in range(1000):
            if condition():
                return
            await asyncio.sleep(0.002)
        raise AssertionError("the condition was not met in time")


HEAD, WRIST = livekit_stream(16), livekit_stream(17)


async def test_it_is_in_the_room_before_a_take_and_a_take_s_start_joins_nothing(caplog):
    station = Station(HEAD, WRIST)
    with caplog.at_level(logging.INFO):
        receiver = await station.ready()
        assert receiver.events == ["start"] and receiver.holds == [False]
        # Many takes: none joins, none leaves, each takes its frames and gives them up again.
        tasks = len(asyncio.all_tasks())
        for _ in range(200):
            await station.source.prepare()
            ingress = FakeIngress()
            station.source.start(ingress, lambda message: None)
            receiver.send(16)
            receiver.send(17)
            await station.until(lambda: len(ingress.offered) == 2)  # noqa: B023 -- awaited within the pass
            station.source.stop_feeding()
            await station.source.stop()
            assert len(asyncio.all_tasks()) == tasks
    assert Room.instances == [receiver] and receiver.stops == 0
    assert receiver.events.count("start") == 1 and receiver.holds == [False] + [True, False] * 200
    # The join is logged once, for the room; no take's start has one.
    assert sum(r.getMessage().startswith("getting the take's video ready") for r in caplog.records) == 1
    await station.source.close()
    assert receiver.stops == 1 and len(asyncio.all_tasks()) == 1


async def test_a_take_s_video_begins_with_the_first_frame_captured_at_or_after_the_press():
    station = Station(HEAD)
    receiver = await station.ready()
    early = frame(16)  # captured before the press, and still on its way through the receiver at the press
    await asyncio.sleep(0.01)
    ingress = FakeIngress()
    station.source.start(ingress, lambda message: None)
    receiver.queues[16].put_nowait(early)
    receiver.send(16)
    await station.until(lambda: ingress.offered)
    await asyncio.sleep(0.01)
    assert len(ingress.offered) == 1 and ingress.offered[0].capture_time * 1e9 > early.receive_time_ns
    await station.source.close()


async def test_readiness_says_what_is_waited_for_and_a_start_is_refused_in_the_same_words():
    station = Station(HEAD)
    FakeReceiver.start_gate = asyncio.Event()
    station.source.stand()
    await station.until(lambda: Room.instances)
    assert station.source.problem() == "video not ready: joining the video room"
    with pytest.raises(RuntimeError, match="^joining the video room$"):
        await station.source.prepare()
    FakeReceiver.start_gate.set()
    await station.until(lambda: station.source.problem() is None)
    await station.source.prepare()
    receiver = Room.instances[-1]
    # A camera whose sender stopped publishing, and one that sends nothing: said, and nothing is rejoined.
    receiver.counters[16].subscribed = False
    assert station.source.problem() == "video not ready: cam16: its sender is not publishing it"
    receiver.counters[16].subscribed = True
    receiver.clock_sync.current = False
    assert station.source.problem() == (
        "video not ready: the publisher did not answer clock-sync requests, so its frame times cannot be placed"
    )
    receiver.clock_sync.current = True
    assert station.source.problem() is None and Room.instances == [receiver]
    await station.source.close()


async def test_a_camera_that_sends_nothing_is_said_after_the_silence_limit_and_is_ready_again_when_it_sends():
    station = Station(HEAD, silence_s=0.05)
    receiver = await station.ready()
    await station.until(lambda: station.source.problem() is not None)
    assert station.source.problem() == "video not ready: cam16: no frame for 0 s"
    assert lrec.own_start_refusal("cam16: no frame for 0 s") == "cam16: no frame for 0 s"
    receiver.send(16)
    await station.until(lambda: station.source.problem() is None)
    await station.source.close()


async def test_a_room_that_is_lost_is_rejoined_by_itself_and_readiness_says_reconnecting(caplog):
    station = Station(HEAD)
    first = await station.ready()
    first.failed.set()
    assert station.source.problem() == "video not ready: reconnecting to the video room"
    await station.until(lambda: len(Room.instances) == 2 and station.source.problem() is None)
    assert first.stops == 1 and Room.instances[-1].stops == 0
    assert "rejoining the video room: the room connection was lost" in caplog.text
    # Over many drops nothing is left behind: one receiver in the room, every other one stopped.
    tasks = len(asyncio.all_tasks())
    for _ in range(30):
        current = Room.instances[-1]
        current.failed.set()
        await station.until(lambda: Room.instances[-1] is not current and station.source.problem() is None)  # noqa: B023
    assert [r.stops for r in Room.instances] == [1] * 31 + [0] and len(asyncio.all_tasks()) == tasks
    await station.source.close()


async def test_a_join_that_fails_is_tried_again_with_a_bounded_wait_and_says_why(monkeypatch, caplog):
    waits: list[float] = []
    sleep = asyncio.sleep

    async def noted_sleep(seconds):
        if seconds in (0.01, 0.02):
            waits.append(seconds)
        await sleep(0)

    monkeypatch.setattr(lrec.asyncio, "sleep", noted_sleep)
    station = Station(HEAD)
    FakeReceiver.start_error = ConnectionError("no route to the video server at an address")
    station.source.stand()
    for _ in range(2000):
        if len(waits) >= 4:
            break
        await sleep(0)
    # What the connection raised is for the log; the operator gets a sentence written for one.
    assert station.source.problem() == "video not ready: the video room could not be joined; see the backend log"
    assert waits[:4] == [0.01, 0.02, 0.02, 0.02]
    assert all(r.stops == 1 for r in Room.instances)
    FakeReceiver.start_error = None
    for _ in range(2000):
        if station.source.problem() is None:
            break
        await sleep(0)
    assert station.source.problem() is None and "the video room is not ready (try 1" in caplog.text
    await station.source.close()


async def test_a_clock_jump_is_cleared_by_a_new_connection_and_never_under_a_take():
    station = Station(HEAD)
    first = await station.ready()
    station.source.start(FakeIngress(), lambda message: None)
    first.clock_sync.discontinuity = True
    await asyncio.sleep(0.05)
    # The take's own feed ends it for the jump; the room is not taken from under it.
    assert Room.instances == [first] and first.stops == 0 and station.source.problem() is None
    station.source.stop_feeding()
    await station.source.stop()
    await station.until(lambda: len(Room.instances) == 2 and station.source.problem() is None)
    assert first.stops == 1 and Room.instances[-1].clock_sync.discontinuity is False
    await station.source.close()


async def test_it_leaves_when_the_session_offers_no_stream_and_joins_again_when_it_does():
    station = Station(HEAD)
    first = await station.ready()
    station.offered = ()
    await station.until(lambda: first.stops == 1)
    assert station.source.problem() is None
    await station.source.prepare()  # a session with no stream through a room starts its takes without one
    station.source.start(FakeIngress(), lambda message: None)
    Room.sending = station.offered = (HEAD, WRIST)
    await station.until(lambda: len(Room.instances) == 2 and station.source.problem() is None)
    assert [s.stream_id for s in Room.instances[-1].streams] == [16, 17]
    # Other streams than the room was joined for: joined again for them.
    station.offered = (WRIST,)
    assert station.source.problem() == "video not ready: reconnecting to the video room"
    await station.until(lambda: len(Room.instances) == 3 and station.source.problem() is None)
    await station.source.close()
    assert [r.stops for r in Room.instances] == [1, 1, 1]


async def test_closing_while_the_room_is_being_joined_leaves_it_and_ends_the_keeper():
    station = Station(HEAD)
    FakeReceiver.start_gate = asyncio.Event()
    station.source.stand()
    await station.until(lambda: Room.instances)
    closing = asyncio.ensure_future(station.source.close())
    await asyncio.sleep(0.01)
    FakeReceiver.start_gate.set()
    await closing
    await station.until(lambda: Room.instances[0].stops == 1)
    assert station.source.problem() is None
    await station.source.close()  # again: nothing to do


async def test_a_take_s_timing_evidence_is_its_own_not_the_whole_connection_s():
    station = Station(HEAD)
    receiver = await station.ready()
    clock = receiver.clock_sync
    clock.estimator.history = [mapping(10), mapping(20, epoch=2)]
    clock.rejected, clock.estimator.trimmed_mappings = 7, 3
    station.source.start(FakeIngress(), lambda message: None)
    began = time.monotonic_ns()
    clock.estimator.history.append(mapping(began + 1_000_000, epoch=3))
    clock.rejected, clock.estimator.trimmed_mappings = 9, 3
    evidence = station.source.timing_evidence()["clock_mapping"]
    # The mapping in force when the take began and the one adopted since; what was rejected since.
    assert [m["epoch"] for m in evidence["mappings"]] == [2, 3]
    assert evidence["exchanges_rejected"] == 2 and evidence["mappings_omitted_oldest"] == 0
    await station.source.close()
