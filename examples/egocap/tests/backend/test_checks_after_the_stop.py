# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Record is offered again once a take is safe on disk; its checks follow and their verdict is published then.

Against the real recording service. The real integrity check is held where a test needs a take to stay
"being checked", and is otherwise the one that runs.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import threading

import pytest

import recording_service.recording_service as recorder
from egocap.recording.capture_qc_policy import CaptureQcPolicy, resolve_policy
from egocap.recording.episode_layout import manifest_path, read_manifest
from egocap_web import alignment_state
from egocap_web.auto_align import AutoAligner
from egocap_web.recording_adapter import MANUS_GLOVE_SPEC, PICO_CONTROLLER_SPEC
from egocap_web.recording_command import RecordingContext, _public_refusal, handle_recording_command
from egocap_web.recording_session import (
    TAKES_BEING_CHECKED,
    CoordinatorBusyError,
    RecordingSessionCoordinator,
)
from egocap_web.take_outcome import CHECKS_GAVE_NO_VERDICT, CHECKS_NOT_FINISHED
from recording_service import Disposition, RecordingService, ServiceConfig
from tests.backend.qc_takes import make_coordinator, offer, take_frames
from tests.backend.test_recording_command import TEST_CONTROL_TOKEN, _command
from tests.backend.test_recording_session import _fake_tracking_frame

TRACKING = (PICO_CONTROLLER_SPEC, MANUS_GLOVE_SPEC)
#: A tracking delay for each source, which makes its saved time a qualified event time, and the source the
#: aligner in these tests takes its timeline from.
QUALIFIED = {spec.name: 0.02 for spec in TRACKING}
INDEX = PICO_CONTROLLER_SPEC.name


class Station:
    """A coordinator over real storage whose integrity check waits until the test lets it go."""

    def __init__(
        self, tmp_path, monkeypatch, *, judged: CaptureQcPolicy | None = None, tracking_latency=None, **config
    ) -> None:
        self.root = tmp_path / "out"
        self.may_check = threading.Event()
        self.may_check.set()
        self.fail_check = False
        self.events: list[str] = []
        self.kept: list[str] = []
        # For each result published: whose it was, and whose result the page showed as the last one right after.
        self.shown: list[tuple[str, str]] = []
        check = recorder.check_episode
        station = self

        def held_check(*args):
            assert station.may_check.wait(20)
            if station.fail_check:
                raise OSError("the disk went away")
            return check(*args)

        monkeypatch.setattr(recorder, "check_episode", held_check)
        if judged is not None:
            # A camera and the capture checks, as the backend configures them: takes that can be marked bad.
            self.coordinator = make_coordinator(self.root, judged)
        else:
            self.coordinator = RecordingSessionCoordinator(
                lambda: ServiceConfig(output_root=self.root, numeric_sources=TRACKING, video_sources=(), **config),
                queue_capacity=8,
                readiness_check=lambda: (True, None),
                watch_seconds=0.0,
                # Set, each tracking source's time is a qualified event time, and a take can be time-aligned.
                tracking_latency=tracking_latency,
            )
        self.coordinator.set_task("pour water")
        self.coordinator.on_episode_kept = lambda result: self.kept.append(result.episode_id)
        self.context = RecordingContext(coordinator=self.coordinator, control_token=TEST_CONTROL_TOKEN)
        published = self.coordinator.on_episode_result
        rotated = self.coordinator.on_batch_rotated

        def on_result(result):
            self.events.append(result.disposition.value)
            published(result)
            self.shown.append((result.episode_id, self.context.last_result["episode_id"]))

        def on_rotated():
            self.events.append("rotated")
            rotated()

        self.coordinator.on_episode_result = on_result
        self.coordinator.on_batch_rotated = on_rotated

    def deliver(self, head_x: float = 1.0) -> None:
        self.coordinator.on_capture_frame(_fake_tracking_frame(head_x=head_x, capture_time_ns=int(head_x * 1e9)))

    async def command(self, action: str, **payload) -> dict:
        payload = {"batch_id": self.context.batch_id, **payload}
        # Bounded: a command that waits for something the test holds back fails the test, and does not hang it.
        return await asyncio.wait_for(handle_recording_command(_command(action, payload), self.context), 15)

    async def take(self, frames=None) -> str:
        """Record a take from the page and stop it; the id of the take."""
        assert (await self.command("start_episode"))["outcome"] == "ok"
        if frames is None:
            self.deliver()
        else:
            offer(self.coordinator, frames)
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


STILL_CHECKED = "Takes are still being checked. Try again when their outcomes are shown."
#: Takes the capture checks reject (a camera that stalls) and mark bad (a headset that never moves), and a
#: station that keeps a take marked bad with its session where the default sets it apart.
STALLED, FROZEN = dict(camera_hole=1.0), dict(frozen_head=True)
FLAGS = resolve_policy({}, {"guardrails": {"quarantine": False}})


@pytest.mark.parametrize(
    ("frames", "policy", "outcome", "counted"),
    [
        (STALLED, CaptureQcPolicy(), "rejected", "rejected_count"),
        (FROZEN, CaptureQcPolicy(), "quarantined", "quarantined_count"),
        (FROZEN, FLAGS, "flagged", "flagged_count"),
        ({}, CaptureQcPolicy(), "kept", "saved_count"),
    ],
)
async def test_a_new_batch_is_refused_while_a_take_is_checked_so_its_verdict_is_shown_before_the_batch_ends(
    tmp_path, monkeypatch, frames, policy, outcome, counted
):
    station = Station(tmp_path, monkeypatch, judged=policy)
    station.may_check.clear()
    episode_id = await station.take(take_frames(**frames))
    batch = station.context.batch_id

    refused = await station.command("new_batch")
    assert (refused["outcome"], refused["reason"]) == ("rejected", STILL_CHECKED)
    said = refused["snapshot"]
    assert said["batch_id"] == batch and said["checking_takes"] == [episode_id]
    assert said["last_result"]["outcome"] == "checking"
    assert "rotated" not in station.events

    # The verdict is published into the batch that recorded the take, and stays there to be read.
    await station.verdicts()
    said = station.context.snapshot()
    assert said["batch_id"] == batch
    assert (said["last_result"]["episode_id"], said["last_result"]["outcome"]) == (episode_id, outcome)
    assert said[counted] == 1 and said["checking_takes"] == []
    # And then the batch can be ended.
    assert (await station.command("new_batch"))["outcome"] == "ok"
    assert station.events[-1] == "rotated" and station.context.batch_id != batch
    await station.coordinator.close()


async def test_a_new_batch_is_refused_until_the_verdict_is_published_not_only_until_the_check_ends(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch)
    verdict = RecordingService.episode_verdict
    may_publish = asyncio.Event()

    async def slow_verdict(service, episode_id):
        result = await verdict(service, episode_id)
        await may_publish.wait()
        return result

    monkeypatch.setattr(RecordingService, "episode_verdict", slow_verdict)
    await station.take()
    while station.coordinator.takes_being_checked():
        await asyncio.sleep(0.01)
    # Checked, and its verdict not out yet: the batch still holds a take the page says is being checked.
    assert station.context.checking_takes and station.events == ["CHECKING"]
    assert (await station.command("new_batch"))["reason"] == STILL_CHECKED
    may_publish.set()
    await station.coordinator.verdicts_published()
    assert (await station.command("new_batch"))["outcome"] == "ok"
    assert station.events == ["CHECKING", "KEPT", "rotated"]
    await station.coordinator.close()


async def test_checks_that_outlast_the_close_deadline_cannot_fail_a_new_batch(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch, close_deadline_seconds=0.2)
    station.may_check.clear()
    await station.take()

    refused = await station.command("new_batch")
    await asyncio.sleep(0.4)  # longer than the session may take to close

    # Nothing was closed: the session did not fail, and Record is still offered.
    assert (refused["outcome"], refused["reason"]) == ("rejected", STILL_CHECKED)
    said = station.context.snapshot()
    assert station.coordinator.snapshot().status.value != "failed" and said["ready_to_record"] is True
    await station.verdicts()
    assert (await station.command("new_batch"))["outcome"] == "ok"
    assert station.context.snapshot()["ready_to_record"] is True
    await station.coordinator.close()


def _stored_phase(root, episode_id: str) -> str:
    session, episode = episode_id.split("/")
    return json.loads((root / session / ".recording" / f"{episode}.json").read_text())["storage_phase"]


async def test_a_shutdown_the_checks_outlast_leaves_the_take_sealed_and_a_restart_lists_it_to_be_recovered(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch, close_deadline_seconds=0.2)
    station.may_check.clear()
    episode_id = await station.take()

    closed = await station.coordinator.close(final=True)

    # Not released, and said so: the take's check is still running. Its data is complete under a SEALED record.
    assert not closed.released and closed.unfinished_episode_ids == (episode_id,)
    assert _stored_phase(station.root, episode_id) == "SEALED" and station.kept == []
    # What the next backend finds: the disk as it is now.
    after = tmp_path / "after"
    shutil.copytree(station.root, after)
    station.may_check.set()

    restarted = RecordingSessionCoordinator(
        lambda: ServiceConfig(output_root=after, numeric_sources=TRACKING, video_sources=()),
        queue_capacity=8,
        readiness_check=lambda: (True, None),
        watch_seconds=0.0,
    )
    recovered: list[str] = []
    restarted.on_episode_kept = lambda result: recovered.append(result.episode_id)
    await restarted.refresh_pending()
    (waiting,) = restarted.pending_takes()
    assert waiting.episode.episode_id == episode_id and waiting.episode.storage_phase == "SEALED"
    assert (await restarted.recover_episode(episode_id)).disposition is Disposition.KEPT
    assert recovered == [episode_id] and _stored_phase(after, episode_id) == "FINALIZED"
    await restarted.close()
    # The first backend's check ends by itself; closing it again releases it.
    await station.coordinator.verdicts_published()
    assert (await station.coordinator.close(final=True)).released


async def test_a_late_verdict_does_not_take_the_place_of_a_later_takes_result(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    station.may_check.clear()
    first = await station.take()
    second = await station.take()
    assert station.context.last_result["episode_id"] == second

    await station.verdicts()

    # The first take's verdict came while the page showed the second take: it was counted, not shown in its place.
    assert (first, second) in station.shown and (first, first) not in station.shown[1:]
    assert station.context.last_result["episode_id"] == second and station.context.saved_count == 2
    await station.coordinator.close()


async def test_shutdown_publishes_the_last_verdicts(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    verdict = RecordingService.episode_verdict

    async def slow_verdict(service, episode_id):
        # Whoever follows the verdict is slower than the close itself: only waiting for it publishes it.
        result = await verdict(service, episode_id)
        await asyncio.sleep(0.2)
        return result

    monkeypatch.setattr(RecordingService, "episode_verdict", slow_verdict)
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


# --- where the checks after the stop meet practice batches and time alignment ----------------------------------


async def test_a_practice_batch_is_neither_started_nor_ended_while_a_take_is_being_checked(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    station.may_check.clear()
    await station.take()
    # New practice batch is a new batch: refused like one, with nothing rotated and the batch still a real one.
    refused = await station.command("new_batch", practice=True)
    assert (refused["outcome"], refused["reason"]) == ("rejected", STILL_CHECKED)
    assert station.context.snapshot()["practice"] is False and station.coordinator.practice is False
    assert "rotated" not in station.events
    await station.verdicts()
    assert station.context.snapshot()["saved_count"] == 1
    started = await station.command("new_batch", practice=True)
    assert started["outcome"] == "ok" and started["snapshot"]["practice"] is True

    # End practice is a new batch too: a practice take that is being checked holds it, and practice stays on.
    station.may_check.clear()
    checked = await station.take()
    refused = await station.command("new_batch", practice=False)
    assert (refused["outcome"], refused["reason"]) == ("rejected", STILL_CHECKED)
    said = station.context.snapshot()
    assert said["practice"] is True and said["checking_takes"] == [checked]
    await station.verdicts()
    # The take was counted in the practice batch that recorded it, and only then does practice end.
    assert station.context.snapshot()["saved_count"] == 1
    ended = await station.command("new_batch", practice=False)
    assert ended["outcome"] == "ok" and ended["snapshot"]["practice"] is False
    await station.coordinator.close()


async def test_time_alignment_hears_of_a_take_at_its_verdict_and_a_take_being_checked_has_no_alignment_state(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch, tracking_latency=QUALIFIED)
    # Wired as the backend wires them: the aligner is told of a kept take, and the page reads its last take's
    # alignment from the aligner. No worker runs, so a take the aligner was told of stays waiting. The take's
    # own timing evidence qualifies its sources, as a station with a tracking delay records it: the aligner
    # reads that evidence when the take is kept.
    aligner = AutoAligner(station.root, INDEX)
    station.coordinator.on_episode_kept = aligner.submit
    station.context.alignment = aligner.last_take_state
    station.may_check.clear()
    episode_id = await station.take()
    session_id, index = episode_id.split("/episode_")

    def record():
        return read_manifest(manifest_path(station.root / session_id, int(index)))

    # Being checked: safe on disk and nothing more. The aligner has not heard of it, so the page shows no
    # alignment for it, a scan (a backend start, or the switch turned on) does not take it up, and the day's
    # report gives it no state: it is counted neither as left unaligned nor as switched off.
    said = station.context.snapshot()
    assert said["last_result"]["outcome"] == "checking" and said["last_result"]["alignment"] is None
    assert record().storage_phase == "SEALED"
    assert aligner.last_take_state(episode_id) is None and not aligner._queued
    assert aligner.scan() == [] and aligner.describe(record()) is None
    assert alignment_state.kept_for_alignment(record()) is False

    # The verdict is what the aligner hears of: from then the take waits for its copy, on the page and in the
    # report alike.
    await station.verdicts()
    said = station.context.snapshot()
    assert said["last_result"]["outcome"] == "kept"
    assert said["last_result"]["alignment"]["state"] == alignment_state.WAITING
    assert [job.final for job in aligner._queue._queue] == [station.root / session_id / f"episode_{index}"]
    assert aligner.describe(record())["state"] == alignment_state.WAITING
    await station.coordinator.close()


async def test_a_practice_take_kept_at_its_verdict_is_not_time_aligned_and_the_next_real_take_is(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch, tracking_latency=QUALIFIED)
    aligner = AutoAligner(station.root, INDEX)
    station.coordinator.on_episode_kept = aligner.submit
    station.context.alignment = aligner.last_take_state
    not_needed = alignment_state.stated(alignment_state.NOT_NEEDED, alignment_state.PRACTICE)

    def record(episode_id):
        session_id, index = episode_id.split("/episode_")
        return read_manifest(manifest_path(station.root / session_id, int(index)))

    assert (await station.command("new_batch", practice=True))["snapshot"]["practice"] is True
    station.may_check.clear()
    practice = await station.take()
    # Being checked, a practice take has no alignment state, like any take.
    assert (
        station.context.snapshot()["last_result"]["alignment"] is None
        and aligner.describe(record(practice)) is None
    )
    await station.verdicts()
    # Kept by its verdict, which the aligner hears of like any other: it queues nothing, and the page says the
    # copy is not needed, with the sentence for practice takes and nothing to ask for.
    said = station.context.snapshot()
    assert said["last_result"]["outcome"] == "kept" and record(practice).practice is True
    assert said["last_result"]["alignment"] == not_needed and not_needed["again"] is False
    assert not aligner._queued and aligner._queue.empty() and aligner.scan() == []
    assert aligner.describe(record(practice)) == not_needed

    # Practice ended: the next take is data, and its verdict queues it as ever. The practice take stays out.
    assert (await station.command("new_batch", practice=False))["snapshot"]["practice"] is False
    real = await station.take()
    await station.verdicts()
    session_id, index = real.split("/episode_")
    assert station.context.snapshot()["last_result"]["alignment"]["state"] == alignment_state.WAITING
    assert [job.final for job in aligner._queue._queue] == [station.root / session_id / f"episode_{index}"]
    assert aligner.describe(record(practice)) == not_needed
    await station.coordinator.close()


async def test_a_take_kept_at_its_verdict_on_a_station_with_no_tracking_delay_is_not_handed_to_the_aligner(
    tmp_path, monkeypatch
):
    # No tracking delay: the take's own evidence qualifies no tracking source, and the aligner would refuse it.
    station = Station(tmp_path, monkeypatch)
    aligner = AutoAligner(station.root, INDEX)
    station.coordinator.on_episode_kept = aligner.submit
    station.context.alignment = aligner.last_take_state
    await station.take()
    await station.verdicts()
    said = station.context.snapshot()["last_result"]
    assert said["outcome"] == "kept"
    assert said["alignment"] == alignment_state.stated(
        alignment_state.NOT_NEEDED, alignment_state.NO_TIMING_EVIDENCE
    )
    # As the scan at a start reads the same take: nothing to align.
    assert not aligner._queued and aligner.scan() == []
    await station.coordinator.close()


async def test_a_take_being_checked_already_holds_its_evidence_in_its_record(tmp_path, monkeypatch):
    # The stop is answered once the take is sealed. What the take knows of its timing and of its pipeline is
    # in its record from then, so a take whose check never finishes still describes itself when recovered.
    station = Station(tmp_path, monkeypatch, tracking_latency=QUALIFIED)
    station.may_check.clear()
    episode_id = await station.take()
    session_id, index = episode_id.split("/episode_")
    sealed = read_manifest(manifest_path(station.root / session_id, int(index)))
    assert sealed.storage_phase == "SEALED"
    assert set(sealed.evidence) == {"timing", "capture_session"}
    assert {name for name, said in sealed.evidence["timing"]["event_time"].items() if said["qualified"]} == set(
        QUALIFIED
    )
    # Counted from the press: the one tracking frame the take was given is in its counts.
    pipeline = sealed.evidence["capture_session"]["pipeline"]
    assert pipeline["status"] == "complete" and pipeline["ingress"]["offered"] == 1
    await station.verdicts()
    kept = read_manifest(manifest_path(station.root / session_id, int(index)))
    assert kept.storage_phase == "FINALIZED" and kept.evidence == sealed.evidence
    await station.coordinator.close()


# --- a verdict that never comes -------------------------------------------------------------------------------


async def test_checks_that_raise_past_their_own_handling_leave_the_take_waiting_to_be_recovered(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch)
    station.may_check.clear()
    station.fail_check = True
    retain = RecordingService._retain

    async def no_retain(service, take, message):
        raise RuntimeError("the record could not be kept either")

    # The check fails, and so does the step that keeps a take whose check failed: nothing judged the take.
    monkeypatch.setattr(RecordingService, "_retain", no_retain)
    episode_id = await station.take()
    assert station.context.snapshot()["checking_takes"] == [episode_id]
    await station.verdicts()

    # It is published as a take that waits, and is no longer "being checked" anywhere.
    said = station.context.snapshot()
    assert said["checking_takes"] == [] and station.coordinator.takes_being_checked() == ()
    assert station.events[-1] == Disposition.RECOVERY_REQUIRED.value
    assert (said["last_result"]["episode_id"], said["last_result"]["outcome"]) == (episode_id, "interrupted")
    assert [listed["episode_id"] for listed in said["checked_takes"]] == [episode_id]
    assert said["last_result"]["reasons"] == [CHECKS_NOT_FINISHED]
    (waiting,) = station.coordinator.pending_takes()
    assert waiting.episode.episode_id == episode_id
    assert any("its checks could not be finished" in issue for issue in waiting.episode.issues)
    assert _stored_phase(station.root, episode_id) == "SEALED"

    # Recover runs the checks again, without a restart, and the batch can then be ended.
    monkeypatch.setattr(RecordingService, "_retain", retain)
    station.fail_check = False
    assert (await station.command("recover_pending", episode_id=episode_id))["outcome"] == "ok"
    assert station.context.snapshot()["last_result"]["outcome"] == "kept"
    assert (await station.command("new_batch"))["outcome"] == "ok"
    await station.coordinator.close()


async def test_a_verdict_that_cannot_be_read_is_published_as_interrupted_and_a_new_batch_is_accepted(
    tmp_path, monkeypatch
):
    station = Station(tmp_path, monkeypatch)
    verdict = RecordingService.episode_verdict

    async def no_verdict(service, episode_id):
        await verdict(service, episode_id)
        raise RuntimeError("the verdict was lost")

    monkeypatch.setattr(RecordingService, "episode_verdict", no_verdict)
    station.may_check.clear()
    episode_id = await station.take()
    batch = station.context.batch_id
    assert station.context.snapshot()["checking_takes"] == [episode_id]
    await station.verdicts()

    said = station.context.snapshot()
    assert said["checking_takes"] == []
    assert station.events[-1] == Disposition.RECOVERY_REQUIRED.value
    assert (said["last_result"]["episode_id"], said["last_result"]["outcome"]) == (episode_id, "interrupted")
    assert said["checked_takes"][0]["reasons"] == [CHECKS_GAVE_NO_VERDICT]
    assert (await station.command("new_batch"))["outcome"] == "ok"
    assert station.events[-1] == "rotated" and station.context.batch_id != batch
    await station.coordinator.close()


async def test_a_checker_that_is_stopped_answers_every_verdict_it_owed(tmp_path, monkeypatch):
    station = Station(tmp_path, monkeypatch)
    station.may_check.clear()
    first = await station.take()
    second = await station.take()
    service = station.coordinator._service
    assert service.checking_episodes() == (first, second)

    service._checker.cancel()
    await asyncio.wait_for(station.coordinator.verdicts_published(), 10)

    said = station.context.snapshot()
    assert said["checking_takes"] == [] and service.checking_episodes() == ()
    assert [listed["episode_id"] for listed in said["checked_takes"]] == [first, second]
    assert {listed["outcome"] for listed in said["checked_takes"]} == {"interrupted"}
    station.may_check.set()
    await station.coordinator.close()
