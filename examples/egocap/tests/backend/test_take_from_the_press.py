# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take begins where it was asked for and ends where it was stopped, against the real recording service.

What capture delivers while the take's storage opens is in the take, a start that is refused after it was
announced leaves nothing, a take with video from a room begins only once it can write, and whoever shows the take
is told of its beginning and of its end at once.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path

import pytest
import zarr

from egocap_web import recording_session
from egocap_web.calibration_frames import NewestFrames, WatchedLiveKitSource
from egocap_web.recording_adapter import MANUS_GLOVE_SPEC, PICO_CONTROLLER_SPEC, RecordingIngress
from egocap_web.recording_command import RecordingContext, handle_recording_command
from egocap_web.recording_session import CoordinatorBusyError, RecordingSessionCoordinator
from recording_service import Disposition, RecordingPhase, RecordingService, ServiceConfig, SubmissionStatus
from tests.backend.test_recording_command import TEST_CONTROL_TOKEN, _command
from tests.backend.test_recording_session import _fake_tracking_frame
from tests.backend.test_recording_session_livekit import FakeSource

TRACKING = (PICO_CONTROLLER_SPEC, MANUS_GLOVE_SPEC)


class Station:
    """A coordinator whose storage opens only when the test says so, and whose readiness the test sets."""

    def __init__(self, tmp_path: Path, monkeypatch, *, livekit_source=None, queue_capacity: int = 8) -> None:
        self.ready: tuple[bool, str | None] = (True, None)
        self.opening = asyncio.Event()
        self.may_open = asyncio.Event()
        self.may_open.set()
        self.events: list[str] = []
        start_episode = RecordingService.start_episode
        station = self

        async def held_start(service, *args, **kwargs):
            station.opening.set()
            await station.may_open.wait()
            return await start_episode(service, *args, **kwargs)

        monkeypatch.setattr(RecordingService, "start_episode", held_start)
        self.coordinator = RecordingSessionCoordinator(
            lambda: ServiceConfig(output_root=tmp_path / "out", numeric_sources=TRACKING, video_sources=()),
            queue_capacity=queue_capacity,
            readiness_check=lambda: self.ready,
            livekit_source=livekit_source,
        )
        self.coordinator.set_task("pour water")
        self.coordinator.on_episode_started = lambda: self.events.append("started")
        self.coordinator.on_episode_not_started = lambda: self.events.append("not started")
        self.coordinator.on_episode_ending = lambda: self.events.append("ending")
        self.coordinator.on_episode_result = lambda result: self.events.append(result.disposition.value)

    async def asked(self) -> asyncio.Future:
        """Ask for a take and return once its storage is being opened, held there until ``may_open`` is set."""
        self.may_open.clear()
        self.opening.clear()
        starting = asyncio.ensure_future(self.coordinator.start_episode("alex"))
        await self.opening.wait()
        return starting

    def deliver(self, head_x: float) -> None:
        self.coordinator.on_capture_frame(_fake_tracking_frame(head_x=head_x, capture_time_ns=int(head_x * 1e9)))


def head_x(result) -> list[float]:
    group = zarr.open_group(str(result.final_path), mode="r")
    return list(group["pico_controller"]["head_pose"][:, 0, 3])


async def test_what_capture_delivers_while_the_take_s_storage_opens_is_in_the_take_in_order(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    station.deliver(0.5)  # before the take was asked for: no part of it
    starting = await station.asked()
    assert station.events == ["started"]
    assert station.coordinator.snapshot().service.phase is RecordingPhase.IDLE
    station.deliver(1.0)
    station.deliver(2.0)
    station.may_open.set()
    episode = await starting
    station.deliver(3.0)
    result = await station.coordinator.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.KEPT
    assert head_x(result) == [1.0, 2.0, 3.0]
    assert station.events == ["started", "ending", "KEPT"]
    await station.coordinator.close()


async def test_a_start_refused_after_it_was_announced_holds_nothing_and_says_so(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    starting = await station.asked()
    station.deliver(1.0)
    # Storage opens after capture stopped being ready.
    station.ready = (False, "the headset stopped")
    station.may_open.set()
    with pytest.raises(CoordinatorBusyError, match="start was superseded before activation"):
        await starting
    assert station.events == ["started", "not started"]
    coordinator = station.coordinator
    assert coordinator._current_ingress is None
    assert coordinator.snapshot().service.phase is RecordingPhase.IDLE
    # The next take holds nothing of the one that was refused.
    station.ready = (True, None)
    episode = await coordinator.start_episode("alex")
    station.deliver(4.0)
    assert head_x(await coordinator.stop_episode(episode.episode_id)) == [4.0]
    await coordinator.close()


async def test_capture_lost_while_the_take_starts_refuses_the_start_whatever_capture_does_next(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch)
    starting = await station.asked()
    station.deliver(1.0)
    held = station.coordinator._current_ingress
    station.coordinator.on_capture_lost("the capture server went away")
    # Capture is back by the time storage has opened: what was held has a hole in it all the same.
    station.deliver(2.0)
    station.may_open.set()
    with pytest.raises(CoordinatorBusyError, match="start was superseded before activation"):
        await starting
    assert held.offered == 1 and not held.accepting
    assert station.events == ["started", "not started"]
    assert station.coordinator.pending_episodes() == ()
    await station.coordinator.close()


async def test_a_start_that_takes_longer_than_the_ingress_can_hold_is_refused_and_says_why(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch, queue_capacity=2)
    context = RecordingContext(coordinator=station.coordinator, control_token=TEST_CONTROL_TOKEN)
    station.may_open.clear()
    replying = asyncio.ensure_future(
        handle_recording_command(_command("start_episode", {"batch_id": context.batch_id}), context)
    )
    await station.opening.wait()
    for x in (1.0, 2.0, 3.0):
        station.deliver(x)
    station.may_open.set()
    reply = await replying
    assert reply["outcome"] == "rejected"
    assert reply["reason"] == "The take took too long to start to keep everything captured meanwhile; try again."
    assert reply["snapshot"]["current_episode_elapsed_ms"] is None
    assert reply["snapshot"]["episode_phase"] == "IDLE" and reply["snapshot"]["pending_takes"] == []
    await station.coordinator.close()


async def test_a_take_with_video_from_a_room_begins_at_the_press_and_its_feed_runs_from_then(
    tmp_path, monkeypatch
):
    source = FakeSource([])
    station = Station(tmp_path, monkeypatch, livekit_source=source)
    starting = await station.asked()
    # The recorder stands in the room: the take is held, and the feed has the ingress, before any file is open.
    assert station.events == ["started"] and source.events == ["prepare", "start"]
    assert source.ingress is station.coordinator._current_ingress and not source.ingress.bound
    station.deliver(1.0)
    station.may_open.set()
    episode = await starting
    station.deliver(3.0)
    assert head_x(await station.coordinator.stop_episode(episode.episode_id)) == [1.0, 3.0]
    await station.coordinator.close()


async def test_a_video_feed_that_fails_while_the_take_is_only_held_refuses_the_start(tmp_path, monkeypatch):
    source = FakeSource([])
    station = Station(tmp_path, monkeypatch, livekit_source=source)
    starting = await station.asked()
    source.on_failure("head: the LiveKit track was lost")
    assert not source.ingress.accepting
    station.may_open.set()
    with pytest.raises(CoordinatorBusyError, match="LiveKit video is not ready: head: the LiveKit track was lost"):
        await starting
    assert station.events == ["started", "not started"] and source.events[-1] == "stop"
    assert station.coordinator.pending_episodes() == ()
    # Once the take records, the same failure settles the take instead.
    episode = await station.coordinator.start_episode("alex")
    source.on_failure("head: the LiveKit track was lost")
    for _ in range(300):
        if station.coordinator.snapshot().service.phase is RecordingPhase.RECOVERY_REQUIRED:
            break
        await asyncio.sleep(0.01)
    assert [p.episode_id for p in station.coordinator.pending_episodes()] == [episode.episode_id]
    await station.coordinator.close()


class ManualClock:
    """Stands in for the ``time`` module inside ``recording_session`` so a test drives ``monotonic`` alone."""

    def __init__(self, monkeypatch) -> None:
        self.now = 1000.0
        monkeypatch.setattr(recording_session, "time", self)

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


async def test_a_tracking_source_that_stops_while_video_keeps_arriving_interrupts_the_take_before_stop(
    tmp_path, monkeypatch
):
    clock = ManualClock(monkeypatch)
    source = FakeSource([])
    station = Station(tmp_path, monkeypatch, livekit_source=WatchedLiveKitSource(source, NewestFrames()))
    episode = await station.coordinator.start_episode("alex")
    station.deliver(1.0)
    assert source.on_frame is not None
    source.on_frame()
    assert station.coordinator.snapshot().service.phase is not RecordingPhase.RECOVERY_REQUIRED
    # No tracking arrives from here on; the next video frame past the throttle interval runs the check.
    station.ready = (False, "tracking source is stale or has no sample yet")
    clock.now += recording_session._VIDEO_READINESS_INTERVAL_S
    source.on_frame()
    for _ in range(300):
        if station.coordinator.snapshot().service.phase is RecordingPhase.RECOVERY_REQUIRED:
            break
        await asyncio.sleep(0.01)
    assert [p.episode_id for p in station.coordinator.pending_episodes()] == [episode.episode_id]
    await station.coordinator.close()


async def test_many_video_frames_within_one_interval_run_the_readiness_check_once(tmp_path, monkeypatch):
    clock = ManualClock(monkeypatch)
    source = FakeSource([])
    station = Station(tmp_path, monkeypatch, livekit_source=WatchedLiveKitSource(source, NewestFrames()))
    await station.coordinator.start_episode("alex")
    checks: list[int] = []
    station.coordinator._readiness_check = lambda: (checks.append(1), (True, None))[1]
    interval = recording_session._VIDEO_READINESS_INTERVAL_S
    clock.now += interval
    for _ in range(200):
        source.on_frame()
    assert len(checks) == 1
    clock.now += interval / 2
    source.on_frame()
    assert len(checks) == 1
    clock.now += interval / 2
    source.on_frame()
    assert len(checks) == 2
    await station.coordinator.close()


ECHO = "head: the recording ingress is no longer accepting frames"


async def test_a_hold_that_overflowed_is_what_the_start_is_refused_for_whatever_the_video_feed_then_says(
    tmp_path, monkeypatch
):
    source = FakeSource([])
    station = Station(tmp_path, monkeypatch, livekit_source=source, queue_capacity=2)
    starting = await station.asked()
    for x in (1.0, 2.0, 3.0):
        station.deliver(x)
    assert source.ingress.failure is not None
    # The feed finds the ingress closed and says so: that is the overflow's echo, not a fault of the video.
    source.on_failure(ECHO)
    station.may_open.set()
    with pytest.raises(CoordinatorBusyError) as refused:
        await starting
    assert "could not hold what capture delivered" in str(refused.value) and "LiveKit" not in str(refused.value)
    await station.coordinator.close()


async def test_capture_lost_while_held_is_not_blamed_on_the_video_feed(tmp_path, monkeypatch):
    source = FakeSource([])
    station = Station(tmp_path, monkeypatch, livekit_source=source)
    starting = await station.asked()
    station.coordinator.on_capture_lost("the capture server went away")
    source.on_failure(ECHO)
    station.may_open.set()
    with pytest.raises(CoordinatorBusyError) as refused:
        await starting
    assert "start was superseded before activation" in str(refused.value) and "LiveKit" not in str(refused.value)
    await station.coordinator.close()


async def test_a_refused_stop_leaves_the_take_recording_with_nothing_said_to_be_ending_it(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    context = RecordingContext(coordinator=station.coordinator, control_token=TEST_CONTROL_TOKEN)
    started = await handle_recording_command(_command("start_episode", {"batch_id": context.batch_id}), context)
    episode_id = started["snapshot"]["current_episode_id"]
    station.deliver(1.0)
    settle = RecordingIngress.stop

    async def still_draining(ingress):
        ingress.close()
        return False

    monkeypatch.setattr(RecordingIngress, "stop", still_draining)
    for action in ("stop_episode", "discard_episode"):
        refused = await handle_recording_command(
            _command(action, {"batch_id": context.batch_id, "episode_id": episode_id}, "r2"), context
        )
        assert refused["outcome"] == "rejected"
        # The take is still the recorder's and no operation is ending it: the page offers the command again.
        said = refused["snapshot"]
        assert (said["episode_phase"], said["current_episode_id"]) == ("RECORDING", episode_id)
        assert said["current_episode_ending"] is False and said["current_episode_elapsed_ms"] is not None
    monkeypatch.setattr(RecordingIngress, "stop", settle)
    stopped = await handle_recording_command(
        _command("stop_episode", {"batch_id": context.batch_id, "episode_id": episode_id}, "r3"), context
    )
    assert stopped["outcome"] == "ok" and stopped["snapshot"]["current_episode_elapsed_ms"] is None
    await station.coordinator.close()


async def test_a_feed_that_cannot_be_started_refuses_the_start_and_holds_nothing(tmp_path, monkeypatch):
    class FeedCannotStart(FakeSource):
        def start(self, ingress, on_failure, on_frame=None) -> None:
            raise ValueError("no recording source for a stream")

    station = Station(tmp_path, monkeypatch, livekit_source=FeedCannotStart([]))
    with pytest.raises(ValueError, match="no recording source"):
        await station.coordinator.start_episode("alex")
    coordinator = station.coordinator
    assert coordinator._current_ingress is None and station.events == ["started", "not started"]
    await coordinator.close()


async def test_the_page_is_told_the_take_runs_from_the_press_and_stands_still_from_the_stop(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    context = RecordingContext(coordinator=station.coordinator, control_token=TEST_CONTROL_TOKEN)
    woken = context.watch()
    assert context.snapshot()["current_episode_elapsed_ms"] is None
    woken.clear()
    station.may_open.clear()
    replying = asyncio.ensure_future(
        handle_recording_command(_command("start_episode", {"batch_id": context.batch_id}), context)
    )
    await station.opening.wait()
    # Before the recorder has an episode: the take runs, its clock counts, and the viewers were woken for it.
    assert woken.is_set()
    held = context.snapshot()
    assert held["current_episode_elapsed_ms"] is not None and held["current_episode_ending"] is False
    assert held["current_episode_id"] is None and held["ready_to_record"] is False
    station.may_open.set()
    reply = await replying
    assert reply["outcome"] == "ok" and reply["snapshot"]["episode_phase"] == "RECORDING"

    # The stop: woken at the instant the take stops taking data, and the clock stands still while it is finished.
    seal = RecordingService.stop_episode
    sealing, may_seal = asyncio.Event(), asyncio.Event()

    async def held_stop(service, episode_id, **how):
        sealing.set()
        await may_seal.wait()
        return await seal(service, episode_id, **how)

    monkeypatch.setattr(RecordingService, "stop_episode", held_stop)
    woken.clear()
    stop = _command("stop_episode", {"batch_id": context.batch_id, "episode_id": held_episode(context)}, "r2")
    stopping = asyncio.ensure_future(handle_recording_command(stop, context))
    await sealing.wait()
    assert woken.is_set()
    first = context.snapshot()
    await asyncio.sleep(0.05)
    second = context.snapshot()
    assert first["current_episode_ending"] is True and second["current_episode_ending"] is True
    assert first["current_episode_elapsed_ms"] == second["current_episode_elapsed_ms"]
    may_seal.set()
    saved = (await stopping)["snapshot"]
    # Answered with the take safe on disk; what the checks make of it follows.
    assert saved["last_result"]["disposition"] == "CHECKING"
    await station.coordinator.verdicts_published()
    assert context.snapshot()["last_result"]["disposition"] == "KEPT"
    assert saved["current_episode_elapsed_ms"] is None and saved["current_episode_ending"] is False
    context.unwatch(woken)
    await station.coordinator.close()


def held_episode(context: RecordingContext) -> str:
    return context.snapshot()["current_episode_id"]


async def test_a_look_that_finds_a_change_wakes_no_viewer(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    context = RecordingContext(coordinator=station.coordinator, control_token=TEST_CONTROL_TOKEN)
    woken = context.watch()
    context.snapshot()
    woken.clear()
    before = context.revision
    # Readiness changed with no callback: the viewer that looks finds it, and no other is woken for it.
    station.ready = (False, "no camera selected")
    context.refresh()
    assert context.revision == before + 1 and not woken.is_set()
    # A task that was set changed at a known instant: every viewer is woken.
    station.ready = (True, None)
    context.refresh()
    command = _command("set_task", {"batch_id": context.batch_id, "task": "stack cups"})
    assert (await handle_recording_command(command, context))["outcome"] == "ok"
    assert woken.is_set()
    context.unwatch(woken)
    woken.clear()
    assert (await handle_recording_command(command, context))["outcome"] == "ok"
    assert not woken.is_set()


async def test_an_ingress_built_ahead_holds_what_it_is_offered_and_feeds_it_in_order_once_bound():
    submitted: list[float] = []

    class Accepted:
        status = SubmissionStatus.ACCEPTED

    def submit(sample):
        submitted.append(sample)
        return Accepted()

    failures: list[str] = []
    ingress = RecordingIngress(queue_capacity=2, convert=lambda item: [item])
    assert not ingress.bound and ingress.accepting
    with pytest.raises(RuntimeError, match="call bind\\(\\) first"):
        await ingress.start()
    assert ingress.offer(1.0) and ingress.offer(2.0)
    # Held, not consumed: a third item overflows the queue, which is the ingress's own failure.
    assert ingress.offer(3.0) is False
    assert ingress.failure == "ingress queue overflow" and not ingress.accepting
    ingress.bind(submit, failures.append)
    assert ingress.bound
    with pytest.raises(RuntimeError, match="already feeds a take"):
        ingress.bind(submit)
    await ingress.start()
    assert await ingress.stop() is True
    # What was held reaches the take in the order it was offered; the failure before the bind told nobody.
    assert submitted == [1.0, 2.0] and failures == []


async def test_a_take_says_where_the_time_of_its_start_and_of_its_stop_went(tmp_path, monkeypatch, caplog):
    station = Station(tmp_path, monkeypatch, livekit_source=FakeSource([]))
    with caplog.at_level(logging.INFO):
        episode = await station.coordinator.start_episode("alex")
        station.deliver(1.0)
        await station.coordinator.stop_episode(episode.episode_id)
    lines = [record.getMessage() for record in caplog.records if " took " in record.getMessage()]
    ms = r"\d+ ms"
    name = re.escape(episode.episode_id)
    assert re.fullmatch(
        rf"the start of take {name} took {ms} \(video room {ms}, recording session {ms}, files and encoders {ms}, "
        rf"the rest {ms}\)",
        lines[0],
    )
    # The recorder's own line for the stop names what the take was held for; the coordinator's has the whole.
    assert re.fullmatch(
        rf"episode {name}: stop took {ms} \(writing out what was accepted {ms}, seal {ms}, integrity check {ms}, "
        rf"the rest {ms}\)",
        lines[1],
    )
    assert re.fullmatch(
        rf"the stop of take {name} took {ms} \(draining what was captured {ms}, sealing, checking and publishing "
        rf"{ms}, the rest {ms}\)",
        lines[2],
    )
    await station.coordinator.close()


async def test_a_slow_start_is_a_warning_with_what_was_done_before_the_take(tmp_path, monkeypatch, caplog):
    station = Station(tmp_path, monkeypatch)

    async def gloves_loaded(operator, devices):
        await asyncio.sleep(0.35)

    station.coordinator.before_take = gloves_loaded
    with caplog.at_level(logging.INFO):
        episode = await station.coordinator.start_episode("alex")
    (line,) = [record for record in caplog.records if record.getMessage().startswith("the start of take")]
    assert line.levelno == logging.WARNING
    assert re.search(r"took \d+ ms \(before the take 3\d\d ms, recording session", line.getMessage())
    await station.coordinator.discard_episode(episode.episode_id)
    await station.coordinator.close()
