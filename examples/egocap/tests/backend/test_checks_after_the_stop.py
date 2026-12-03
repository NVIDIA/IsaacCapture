# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Record is offered again once a take is safe on disk; its checks follow and their verdict is published then.

Against the real recording service. The real integrity check is held where a test needs a take to stay
"being checked", and is otherwise the one that runs.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

import recording_service.recording_service as recorder
from egocap_web.recording_adapter import MANUS_GLOVE_SPEC, PICO_CONTROLLER_SPEC
from egocap_web.recording_command import RecordingContext, _public_refusal, handle_recording_command
from egocap_web.recording_session import TAKES_BEING_CHECKED, CoordinatorBusyError, RecordingSessionCoordinator
from recording_service import Disposition, ServiceConfig
from tests.backend.test_recording_command import TEST_CONTROL_TOKEN, _command
from tests.backend.test_recording_session import _fake_tracking_frame

TRACKING = (PICO_CONTROLLER_SPEC, MANUS_GLOVE_SPEC)


class Station:
    """A coordinator over real storage whose integrity check waits until the test lets it go."""

    def __init__(self, tmp_path, monkeypatch) -> None:
        self.may_check = threading.Event()
        self.may_check.set()
        self.fail_check = False
        self.events: list[str] = []
        self.kept: list[str] = []
        check = recorder.check_episode
        station = self

        def held_check(*args):
            assert station.may_check.wait(20)
            if station.fail_check:
                raise OSError("the disk went away")
            return check(*args)

        monkeypatch.setattr(recorder, "check_episode", held_check)
        self.coordinator = RecordingSessionCoordinator(
            lambda: ServiceConfig(output_root=tmp_path / "out", numeric_sources=TRACKING, video_sources=()),
            queue_capacity=8,
            readiness_check=lambda: (True, None),
        )
        self.coordinator.set_task("pour water")
        self.coordinator.on_episode_kept = lambda result: self.kept.append(result.episode_id)
        self.context = RecordingContext(coordinator=self.coordinator, control_token=TEST_CONTROL_TOKEN)
        published = self.coordinator.on_episode_result
        rotated = self.coordinator.on_batch_rotated

        def on_result(result):
            self.events.append(result.disposition.value)
            published(result)

        def on_rotated():
            self.events.append("rotated")
            rotated()

        self.coordinator.on_episode_result = on_result
        self.coordinator.on_batch_rotated = on_rotated

    def deliver(self, head_x: float = 1.0) -> None:
        self.coordinator.on_capture_frame(_fake_tracking_frame(head_x=head_x, capture_time_ns=int(head_x * 1e9)))

    async def command(self, action: str, **payload) -> dict:
        payload = {"batch_id": self.context.batch_id, **payload}
        return await handle_recording_command(_command(action, payload), self.context)

    async def take(self) -> str:
        """Record a take from the page and stop it; the id of the take."""
        assert (await self.command("start_episode"))["outcome"] == "ok"
        self.deliver()
        episode_id = self.context.snapshot()["current_episode_id"]
        assert (await self.command("stop_episode", episode_id=episode_id))["outcome"] == "ok"
        return episode_id

    async def verdicts(self) -> None:
        """Let the checks go and wait until every verdict has been published."""
        self.may_check.set()
        await self.coordinator.verdicts_published()


async def test_the_stop_is_answered_with_the_take_safe_and_record_offered_while_it_is_checked(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch)
    station.may_check.clear()
    episode_id = await station.take()

    said = station.context.snapshot()
    assert said["last_result"]["outcome"] == "checking" and said["last_result"]["disposition"] == "CHECKING"
    assert said["checking_takes"] == [episode_id] and said["checked_takes"] == []
    # Offered again, the take's clock gone, and nothing counted before anybody knows what to count it as.
    assert said["ready_to_record"] is True and said["episode_phase"] == "IDLE"
    assert said["current_episode_elapsed_ms"] is None and said["current_episode_ending"] is False
    assert said["saved_count"] == 0 and station.kept == []
    assert station.coordinator.takes_being_checked() == (episode_id,)

    await station.verdicts()
    said = station.context.snapshot()
    assert said["last_result"]["outcome"] == "kept" and said["last_result"]["episode_id"] == episode_id
    assert said["checking_takes"] == [] and said["checked_takes"] == []
    assert said["saved_count"] == 1 and station.kept == [episode_id]
    assert station.events == ["CHECKING", "KEPT"]
    await station.coordinator.close()


async def test_a_verdict_that_arrives_during_the_next_take_leaves_that_take_alone_and_is_not_lost(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch)
    station.may_check.clear()
    first = await station.take()
    assert (await station.command("start_episode"))["outcome"] == "ok"
    station.deliver(2.0)
    second = station.context.snapshot()["current_episode_id"]
    assert second != first

    # The first take's check ends badly while the second is being recorded.
    station.fail_check = True
    station.may_check.set()
    while station.context.checking_takes:
        await asyncio.sleep(0.01)
    said = station.context.snapshot()
    assert said["episode_phase"] == "RECORDING" and said["current_episode_id"] == second
    assert said["current_episode_elapsed_ms"] is not None
    assert [take["episode_id"] for take in said["checked_takes"]] == [first]
    assert said["checked_takes"][0]["outcome"] == "interrupted"
    assert said["saved_count"] == 0

    # The second take's own result takes the place of the last result; the first's stays listed.
    station.fail_check = False
    assert (await station.command("stop_episode", episode_id=second))["outcome"] == "ok"
    await station.verdicts()
    said = station.context.snapshot()
    assert said["last_result"]["episode_id"] == second and said["last_result"]["outcome"] == "kept"
    assert [take["episode_id"] for take in said["checked_takes"]] == [first]
    assert said["saved_count"] == 1
    await station.coordinator.close()


async def test_a_new_batch_waits_for_the_verdicts_and_counts_them_in_the_batch_that_recorded_them(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch)
    station.may_check.clear()
    await station.take()
    rotating = asyncio.ensure_future(station.command("new_batch"))
    await asyncio.sleep(0.2)
    assert not rotating.done() and station.context.saved_count == 0

    station.may_check.set()
    assert (await rotating)["outcome"] == "ok"
    assert station.events == ["CHECKING", "KEPT", "rotated"]
    said = station.context.snapshot()
    assert said["saved_count"] == 0 and said["checking_takes"] == [] and said["last_result"] is None
    assert len(station.kept) == 1
    await station.coordinator.close()


async def test_shutdown_publishes_the_last_verdicts(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    station.may_check.clear()
    episode_id = await station.take()
    closing = asyncio.ensure_future(station.coordinator.close(final=True))
    await asyncio.sleep(0.1)
    station.may_check.set()

    assert (await closing).released
    assert station.kept == [episode_id] and station.events == ["CHECKING", "KEPT"]


async def test_a_take_a_tool_started_is_answered_with_its_verdict(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    episode = await station.coordinator.start_episode("alex")
    station.deliver()

    assert (await station.command("stop_episode", episode_id=episode.episode_id))["outcome"] == "ok"

    said = station.context.snapshot()
    assert said["last_result"]["outcome"] == "kept" and said["checking_takes"] == []
    assert station.events == ["KEPT"]
    await station.coordinator.close()


async def test_a_stop_that_waits_is_what_every_other_caller_gets(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    episode = await station.coordinator.start_episode("alex")
    station.deliver()
    result = await station.coordinator.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.KEPT and station.coordinator.takes_being_checked() == ()
    await station.coordinator.close()


async def test_a_waiting_take_is_not_resolved_beside_the_checker_and_the_refusal_says_so(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    # The first take's check fails: it waits to be recovered or discarded.
    station.fail_check = True
    first = await station.take()
    await station.verdicts()
    assert [take.episode.episode_id for take in station.coordinator.pending_takes()] == [first]
    station.fail_check = False

    # A take recorded meanwhile cannot exist (the waiting one holds Record), so the checker is made busy by hand.
    service = station.coordinator._service
    service._checking["another take"] = object()
    try:
        with pytest.raises(CoordinatorBusyError, match=TAKES_BEING_CHECKED):
            await station.coordinator.recover_episode(first)
    finally:
        del service._checking["another take"]
    assert _public_refusal(CoordinatorBusyError(TAKES_BEING_CHECKED)) == (
        "Takes are still being checked. Try again when their outcomes are shown."
    )
    assert (await station.coordinator.recover_episode(first)).disposition is Disposition.KEPT
    await station.coordinator.close()
