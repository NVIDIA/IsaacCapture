# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The coordinator's optional LiveKit source: prepared before storage opens, fed after the ingress starts,
stopped before the ingress is retired."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from capture_server import protocol as p
from capture_server.livekit_receiver import ReceivedFrame, StreamCounters
from egocap_web.livekit_recording import LiveKitRecordingFeed
from egocap_web.recording_session import CoordinatorBusyError, RecordingSessionCoordinator
from recording_service import (
    Disposition,
    FieldSpec,
    NumericSourceSpec,
    RecordingPhase,
    RecordingService,
    ServiceConfig,
)

NUMERIC = NumericSourceSpec("s", (FieldSpec("v", "float64"),))


class FakeSource:
    """Records the order of prepare/start/stop calls; can be told to fail prepare."""

    def __init__(self, events: list[str], prepare_error: Exception | None = None) -> None:
        self.events = events
        self.prepare_error = prepare_error
        self.ingress = None
        self.on_failure = None
        self.on_frame = None

    async def prepare(self) -> None:
        self.events.append("prepare")
        if self.prepare_error is not None:
            raise self.prepare_error

    def start(self, ingress, on_failure, on_frame=None) -> None:
        self.events.append("start")
        self.ingress, self.on_failure, self.on_frame = ingress, on_failure, on_frame

    def joined(self) -> bool:
        return True

    mock = frozenset()  # the sources this fake declares generated

    def mock_source_names(self) -> frozenset[str]:
        return self.mock

    def stop_feeding(self) -> None:
        self.events.append("stop_feeding")

    async def stop(self) -> None:
        self.events.append("stop")

    def timing_evidence(self):
        return None

    def loss(self):
        return {
            "cam": {
                "received": 3,
                "queue_overflow": 0,
                "publication_changes": 0,
                "missing_frames": 1,
                "frame_id_resets": 0,
            }
        }


def make_coordinator(tmp_path: Path, source) -> RecordingSessionCoordinator:
    def factory() -> ServiceConfig:
        return ServiceConfig(output_root=tmp_path / "out", numeric_sources=(NUMERIC,), video_sources=())

    return RecordingSessionCoordinator(
        factory, queue_capacity=8, readiness_check=lambda: (True, None), livekit_source=source
    )


async def test_a_prepare_failure_refuses_the_start_before_storage_opens(tmp_path, monkeypatch):
    events: list[str] = []
    coordinator = make_coordinator(tmp_path, FakeSource(events, RuntimeError("cam16 sent no frame")))
    await coordinator.open()
    coordinator.set_task("t")
    opened: list[bool] = []
    original = coordinator._open_storage_if_needed

    async def counting_open():
        opened.append(True)
        return await original()

    monkeypatch.setattr(coordinator, "_open_storage_if_needed", counting_open)
    with pytest.raises(CoordinatorBusyError, match="LiveKit video is not ready: cam16 sent no frame"):
        await coordinator.start_episode()
    assert opened == []
    assert events == ["prepare"]
    assert coordinator.snapshot().service.phase is RecordingPhase.IDLE
    await coordinator.close()


async def test_a_start_that_fails_after_prepare_stops_the_source(tmp_path, monkeypatch):
    events: list[str] = []
    coordinator = make_coordinator(tmp_path, FakeSource(events))
    await coordinator.open()
    coordinator.set_task("t")

    async def failing(_context):
        raise RuntimeError("storage exploded")

    monkeypatch.setattr(coordinator, "_start_episode_with_storage", failing)
    with pytest.raises(RuntimeError, match="storage exploded"):
        await coordinator.start_episode()
    assert events == ["prepare", "stop"]
    await coordinator.close()


async def test_a_start_cancelled_after_prepare_stops_the_source(tmp_path, monkeypatch):
    events: list[str] = []
    coordinator = make_coordinator(tmp_path, FakeSource(events))
    await coordinator.open()
    coordinator.set_task("t")

    async def cancelled(_context):
        raise asyncio.CancelledError

    monkeypatch.setattr(coordinator, "_start_episode_with_storage", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await coordinator.start_episode()
    assert events == ["prepare", "stop"]
    await coordinator.close()


async def test_the_source_is_started_with_the_ingress_and_its_failure_settles_the_take(tmp_path):
    events: list[str] = []
    source = FakeSource(events)
    coordinator = make_coordinator(tmp_path, source)
    await coordinator.open()
    coordinator.set_task("t")
    await coordinator.start_episode()
    assert events == ["prepare", "start"]
    assert source.ingress is coordinator._current_ingress

    source.on_failure("cam16: the LiveKit track was lost")
    for _ in range(300):
        snap = coordinator.snapshot()
        if snap.service.phase is RecordingPhase.RECOVERY_REQUIRED and snap.active_operation is None:
            break
        await asyncio.sleep(0.01)
    assert coordinator.snapshot().service.phase is RecordingPhase.RECOVERY_REQUIRED
    await coordinator.close()


async def test_retiring_the_take_ends_the_feed_before_the_ingress_closes_and_leaves_the_room_meanwhile(tmp_path):
    events: list[str] = []
    coordinator = make_coordinator(tmp_path, FakeSource(events))
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    ingress = coordinator._current_ingress
    original_close, original_stop = ingress.close, ingress.stop

    def recording_close():
        events.append("ingress.close")
        original_close()

    async def recording_stop():
        events.append("ingress.stop")
        return await original_stop()

    ingress.close, ingress.stop = recording_close, recording_stop
    await coordinator.stop_episode(episode.episode_id)
    # The feed ends first, so it never offers a frame to an ingress that refuses it; the room is left while the
    # ingress drains, not before.
    assert events[2:5] == ["stop_feeding", "ingress.close", "ingress.stop"]
    assert events.count("stop") == 1 and events.index("stop") > events.index("ingress.stop")
    await coordinator.close()


class SlowToLeave(FakeSource):
    """A source whose room takes as long to leave as the test says."""

    def __init__(self, events: list[str]) -> None:
        super().__init__(events)
        self.leaving = asyncio.Event()
        self.may_leave = asyncio.Event()

    async def stop(self) -> None:
        self.leaving.set()
        await self.may_leave.wait()
        await super().stop()


async def test_the_take_ends_at_the_stop_and_is_finished_while_the_room_is_still_being_left(tmp_path):
    source = SlowToLeave([])
    coordinator = make_coordinator(tmp_path, source)
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    ingress = coordinator._current_ingress
    results = []
    coordinator.on_episode_result = results.append
    stopping = asyncio.ensure_future(coordinator.stop_episode(episode.episode_id))
    await source.leaving.wait()
    # The room has not been left, and the take takes nothing more: what capture delivers now is after the press.
    assert ingress.offer(object()) is False and ingress.offered == 0
    for _ in range(500):
        if results:
            break
        await asyncio.sleep(0.01)
    # Sealed, checked and published while the leave is still under way.
    assert [result.disposition for result in results] == [Disposition.KEPT]
    assert not source.may_leave.is_set() and not stopping.done()
    # The operation itself ends with the leave: the next take, or a live check, finds the room left.
    assert coordinator.snapshot().active_operation is not None
    source.may_leave.set()
    assert (await stopping).disposition is Disposition.KEPT
    assert coordinator.snapshot().active_operation is None and source.events[-1] == "stop"
    await coordinator.close()


async def test_a_leave_that_fails_costs_neither_the_take_nor_the_shutdown(tmp_path, caplog):
    class LeaveFails(FakeSource):
        async def stop(self) -> None:
            raise OSError("the room would not be left")

    coordinator = make_coordinator(tmp_path, LeaveFails([]))
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    result = await coordinator.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.KEPT
    assert "leaving the video room failed" in caplog.text
    # And a take that shutdown finds being recorded is retired the same way.
    await coordinator.start_episode()
    assert (await coordinator.close()).released


async def test_shutdown_waits_for_the_room_to_be_left(tmp_path):
    source = SlowToLeave([])
    coordinator = make_coordinator(tmp_path, source)
    await coordinator.open()
    coordinator.set_task("t")
    await coordinator.start_episode()
    closing = asyncio.ensure_future(coordinator.close())
    await source.leaving.wait()
    await asyncio.sleep(0.05)
    assert not closing.done()
    source.may_leave.set()
    assert (await closing).released and source.events[-1] == "stop"


class EvidenceSource(FakeSource):
    """A source whose timing evidence is read once per take, in the order given (None: no clock sync)."""

    def __init__(self, events: list[str], evidence: list) -> None:
        super().__init__(events)
        self.evidence = list(evidence)

    def timing_evidence(self):
        self.events.append("timing_evidence")
        return self.evidence.pop(0)


def spy_on_service(monkeypatch, events: list[str]) -> list[tuple[str, dict]]:
    """Record set_episode_timing calls (and their order against stop_episode) on the real service."""
    calls: list[tuple[str, dict]] = []
    set_timing, stop = RecordingService.set_episode_timing, RecordingService.stop_episode

    def recording_set_timing(self, episode_id, timing):
        events.append("set_timing")
        calls.append((episode_id, timing))
        return set_timing(self, episode_id, timing)

    async def recording_stop(self, episode_id, **how):
        events.append("stop_episode")
        return await stop(self, episode_id, **how)

    monkeypatch.setattr(RecordingService, "set_episode_timing", recording_set_timing)
    monkeypatch.setattr(RecordingService, "stop_episode", recording_stop)
    return calls


async def test_the_sources_timing_evidence_is_given_to_the_service_once_before_stop_and_not_reused(
    tmp_path, monkeypatch
):
    events: list[str] = []
    first = {"clock_mapping": {"mappings": [1]}, "event_time": {"cam16": {"qualified": True}}}
    tracking = {
        "pico_controller": {"meaning": "host_poll_time", "qualified": False},
        "manus_glove": {"meaning": "host_poll_time", "qualified": False},
    }
    calls = spy_on_service(monkeypatch, events)
    coordinator = make_coordinator(tmp_path, EvidenceSource(events, [first, None]))
    await coordinator.open()
    coordinator.set_task("t")

    one = await coordinator.start_episode()
    await coordinator.stop_episode(one.episode_id)
    merged = {**first, "event_time": {**first["event_time"], **tracking}}
    assert calls == [(one.episode_id, merged)]
    assert events.index("timing_evidence") < events.index("set_timing") < events.index("stop_episode")

    two = await coordinator.start_episode()
    await coordinator.stop_episode(two.episode_id)
    # the second take's source had none: only its tracking times are recorded, nothing carried over
    assert calls[1:] == [(two.episode_id, {"event_time": tracking})]
    await coordinator.close()


async def test_a_discarded_takes_evidence_does_not_describe_the_next_take(tmp_path, monkeypatch):
    events: list[str] = []
    calls = spy_on_service(monkeypatch, events)
    tracking = {
        "pico_controller": {"meaning": "host_poll_time", "qualified": False},
        "manus_glove": {"meaning": "host_poll_time", "qualified": False},
    }
    discarded = {"clock_mapping": {"mappings": ["discarded take"]}}
    coordinator = make_coordinator(tmp_path, EvidenceSource(events, [discarded, None]))
    await coordinator.open()
    coordinator.set_task("t")

    one = await coordinator.start_episode()
    await coordinator.discard_episode(one.episode_id)
    two = await coordinator.start_episode()
    await coordinator.stop_episode(two.episode_id)

    # the second take's source had none: only its tracking times are recorded, nothing inherited
    assert calls == [(two.episode_id, {"event_time": tracking})]
    await coordinator.close()


async def test_an_interrupted_takes_evidence_does_not_describe_the_next_take(tmp_path, monkeypatch):
    events: list[str] = []
    calls = spy_on_service(monkeypatch, events)
    tracking = {
        "pico_controller": {"meaning": "host_poll_time", "qualified": False},
        "manus_glove": {"meaning": "host_poll_time", "qualified": False},
    }
    interrupted = {"clock_mapping": {"mappings": ["interrupted take"]}}
    coordinator = make_coordinator(tmp_path, EvidenceSource(events, [interrupted, None]))
    await coordinator.open()
    coordinator.set_task("t")

    one = await coordinator.start_episode()
    coordinator._readiness_check = lambda: (False, "the camera went away")
    interrupted_result = await coordinator.stop_episode(one.episode_id)
    assert interrupted_result.disposition is not Disposition.KEPT
    _ = await coordinator.discard_pending(one.episode_id)  # a retained take must be settled before another starts
    coordinator._readiness_check = lambda: (True, None)
    two = await coordinator.start_episode()
    await coordinator.stop_episode(two.episode_id)

    # The interrupted take keeps its own evidence; the next take gets only its own, never the earlier mapping.
    assert calls == [
        (one.episode_id, {**interrupted, "event_time": tracking}),
        (two.episode_id, {"event_time": tracking}),
    ]
    await coordinator.close()


class _UnstampedReceiver:
    """Delivers one frame with no publisher timestamp, then stays quiet."""

    class _Clock:
        discontinuity = False

        def mapping(self):
            return None

    def __init__(self) -> None:
        self.clock_sync = self._Clock()
        self.counters = {16: StreamCounters()}
        self._sent = False
        self.may_send = asyncio.Event()
        self.may_send.set()

    async def next_frame_or_lost(self, stream_id, timeout=None):
        if self._sent:
            await asyncio.Event().wait()
        await self.may_send.wait()
        self._sent = True
        return ReceivedFrame(
            stream_id=stream_id,
            image=np.zeros((4, 6, 3), dtype=np.uint8),
            receive_time_ns=0,
            transport_timestamp_us=1,
            user_timestamp_us=None,
            frame_id=None,
            user_data=None,
        )


class _RealFeedSource(FakeSource):
    """A source whose ``start`` runs the real feed, so its own failure reason reaches the coordinator."""

    def __init__(self, events: list[str], after_start: bool = False) -> None:
        super().__init__(events)
        self.receiver = _UnstampedReceiver()
        if after_start:
            self.receiver.may_send.clear()

    def start(self, ingress, on_failure, on_frame=None) -> None:
        super().start(ingress, on_failure)
        stream = p.LiveKitCameraStream(
            stream_id=16,
            name="head",
            url="ws://lk",
            room="r",
            publisher="o",
            track="t",
            timestamp_basis=p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US,
        )
        self.feed = LiveKitRecordingFeed(self.receiver, [stream], ingress, {16: "head"}, on_failure=on_failure)
        self.feed.start()

    def stop_feeding(self) -> None:
        super().stop_feeding()
        self.feed.end()

    async def stop(self) -> None:
        await super().stop()
        await self.feed.stop()


async def test_a_frame_without_a_publisher_timestamp_while_the_take_is_only_held_refuses_the_start(tmp_path):
    # The feed runs from the press, while the take's files are still being opened: its failure then has no
    # take to settle, so the start is refused with the feed's reason and nothing is left recording.
    source = _RealFeedSource([])
    coordinator = make_coordinator(tmp_path, source)
    await coordinator.open()
    coordinator.set_task("t")
    with pytest.raises(CoordinatorBusyError, match="LiveKit video is not ready: head: a frame arrived without"):
        await coordinator.start_episode()
    snap = coordinator.snapshot()
    assert snap.service.phase is RecordingPhase.IDLE and coordinator._current_ingress is None
    assert coordinator.pending_episodes() == () and source.events[-1] == "stop"
    await coordinator.close()


async def test_a_frame_without_a_publisher_timestamp_ends_the_take_and_leaves_it_recoverable(tmp_path):
    source = _RealFeedSource([], after_start=True)
    coordinator = make_coordinator(tmp_path, source)
    await coordinator.open()
    coordinator.set_task("t")
    await coordinator.start_episode()
    source.receiver.may_send.set()
    for _ in range(300):
        snap = coordinator.snapshot()
        if snap.service.phase is RecordingPhase.RECOVERY_REQUIRED and snap.active_operation is None:
            break
        await asyncio.sleep(0.01)
    snap = coordinator.snapshot()
    assert snap.service.phase is RecordingPhase.RECOVERY_REQUIRED
    assert "a frame arrived without the publisher's frame timestamp" in (snap.issue or "")
    assert snap.service.last_result is None or snap.service.last_result.disposition is not Disposition.KEPT
    await coordinator.close()
