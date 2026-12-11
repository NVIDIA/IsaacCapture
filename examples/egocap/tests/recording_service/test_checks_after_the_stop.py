# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A stop that does not wait for the verdict: the take is sealed, the session records again, the checks follow.

Real takes through the real service. The checks are watched by wrapping the real ones, never replaced.
"""

import asyncio
import logging
import threading

import pytest
from synthetic import make_config, record, submit_all, take_samples

import recording_service.native_recorder as native
import recording_service.recording_service as impl
from egocap.recording.episode_layout import manifest_path, read_manifest
from recording_service import Disposition, RecordingPhase, RecordingService, StateError


async def _open(tmp_path, own, **overrides):
    service = own(RecordingService(make_config(tmp_path / "out", **overrides)))
    await service.open_session()
    return service


async def _stop_at_once(service, samples=None):
    """Record a take and stop it without waiting for its verdict."""
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples() if samples is None else samples)
    return episode, await service.stop_episode(episode.episode_id, wait_for_verdict=False)


def _phase_on_disk(service, index):
    return read_manifest(manifest_path(service.snapshot().session.session_path, index)).storage_phase


@pytest.fixture
def checked(monkeypatch):
    """The episodes the real integrity check was run on, in the order it began."""
    seen = []
    real = native.check_episode

    def watched(pending_dir, *args):
        seen.append(pending_dir.name)
        return real(pending_dir, *args)

    monkeypatch.setattr(native, "check_episode", watched)
    return seen


async def test_a_stop_that_does_not_wait_answers_with_the_take_sealed_and_the_session_free(tmp_path, own):
    service = await _open(tmp_path, own)
    episode, answered = await _stop_at_once(service)

    assert answered.disposition is Disposition.CHECKING
    assert answered.final_path is None and answered.pending_path.is_dir()
    # Free for the next take, with this one's data complete under a record a restart can finish from.
    assert service.snapshot().phase is RecordingPhase.IDLE
    assert _phase_on_disk(service, episode.episode_index) in ("SEALED", "CHECKED", "FINALIZED")
    assert [s.written for s in answered.counts] == [s.accepted for s in answered.counts]

    verdict = await service.episode_verdict(episode.episode_id)
    assert verdict.disposition is Disposition.KEPT and verdict.final_path.is_dir()
    assert _phase_on_disk(service, episode.episode_index) == "FINALIZED"
    assert service.checking_episodes() == ()


async def test_the_verdict_is_the_one_a_stop_that_waits_gives(tmp_path, own):
    waited = await record(await _open(tmp_path / "a", own), take_samples(camera_hole=1.0))
    service = await _open(tmp_path / "b", own)
    episode, answered = await _stop_at_once(service, take_samples(camera_hole=1.0))
    verdict = await service.episode_verdict(episode.episode_id)

    assert answered.disposition is Disposition.CHECKING
    assert waited.disposition is not Disposition.KEPT
    assert (verdict.disposition, verdict.qc_decision) == (waited.disposition, waited.qc_decision)
    assert verdict.capture_quality == waited.capture_quality


async def test_the_checks_stand_aside_while_the_next_take_is_recorded_and_run_in_order(
    tmp_path, own, checked, caplog
):
    caplog.set_level(logging.INFO, logger=impl.logger.name)
    service = await _open(tmp_path, own)
    first, _ = await _stop_at_once(service)
    # Pressed again at once: the second take records while the first has no verdict.
    second = await service.start_episode("t", "op")
    await submit_all(service, second.episode_id, take_samples(start=200.0))
    await asyncio.sleep(0.6)
    held = service._verdicts[first.episode_id]
    assert not held.done()
    assert service.checking_episodes() == (first.episode_id,)
    # Nothing of the first take's video was decoded beside the second take.
    assert _phase_on_disk(service, first.episode_index) == "SEALED"

    answered = await service.stop_episode(second.episode_id, wait_for_verdict=False)
    assert answered.disposition is Disposition.CHECKING
    verdicts = [await service.episode_verdict(e.episode_id) for e in (first, second)]

    assert [v.disposition for v in verdicts] == [Disposition.KEPT, Disposition.KEPT]
    assert checked == [first.pending_path.name, second.pending_path.name]
    said = [r.getMessage() for r in caplog.records]
    assert any("the checks after its stop was answered took" in line for line in said)
    aside = [line for line in said if "it stood aside for a take" in line and first.episode_id in line]
    assert len(aside) == 1
    # Waiting for a take is not held against the check: no warning that it was slow.
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING and "checks after" in r.getMessage()]


async def test_a_stop_that_waits_lets_the_takes_stopped_before_it_go_first(tmp_path, own, checked):
    service = await _open(tmp_path, own)
    first, _ = await _stop_at_once(service)
    second = await service.start_episode("t", "op")
    await submit_all(service, second.episode_id, take_samples(start=200.0))

    result = await service.stop_episode(second.episode_id)

    assert result.disposition is Disposition.KEPT
    assert service._verdicts[first.episode_id].done()
    assert checked == [first.pending_path.name, second.pending_path.name]
    assert service.snapshot().phase is RecordingPhase.IDLE


async def test_a_repeated_stop_is_answered_as_the_first_and_then_with_the_verdict(tmp_path, own):
    service = await _open(tmp_path, own)
    first, _ = await _stop_at_once(service)
    held_by = await service.start_episode("t", "op")  # keeps the first take's checks waiting

    again = await service.stop_episode(first.episode_id, wait_for_verdict=False)
    assert again.disposition is Disposition.CHECKING
    waiting = asyncio.ensure_future(service.stop_episode(first.episode_id))
    await asyncio.sleep(0.05)
    assert not waiting.done()

    await service.discard_episode(held_by.episode_id)
    assert (await waiting).disposition is Disposition.KEPT
    assert (await service.stop_episode(first.episode_id, wait_for_verdict=False)).disposition is Disposition.KEPT
    with pytest.raises(StateError, match="was not handed over"):
        await service.episode_verdict("no such take")


async def test_nothing_is_recovered_or_discarded_beside_the_checker(tmp_path, own):
    service = await _open(tmp_path, own)
    first, _ = await _stop_at_once(service)
    held_by = await service.start_episode("t", "op")

    for resolve in (service.recover_episode, service.discard_pending):
        with pytest.raises(StateError, match="still being checked"):
            await resolve(first.episode_id)

    await service.discard_episode(held_by.episode_id)
    assert (await service.episode_verdict(first.episode_id)).disposition is Disposition.KEPT


async def test_closing_gives_the_waiting_takes_their_verdicts_first(tmp_path):
    service = RecordingService(make_config(tmp_path / "out"))
    await service.open_session()
    first, _ = await _stop_at_once(service)
    recording = await service.start_episode("t", "op")

    closed = await service.close()

    assert closed.released and closed.issues == ()
    assert (await service.episode_verdict(first.episode_id)).disposition is Disposition.KEPT
    assert (
        read_manifest(manifest_path(first.pending_path.parent, first.episode_index)).storage_phase == "FINALIZED"
    )
    assert (
        read_manifest(manifest_path(first.pending_path.parent, recording.episode_index)).storage_phase
        == "DISCARDED"
    )


async def test_a_take_whose_check_fails_waits_to_be_resolved_and_holds_the_next_start(tmp_path, own, monkeypatch):
    service = await _open(tmp_path, own)
    real = native.check_episode

    def unreadable(*_args):
        raise OSError("the disk went away")

    monkeypatch.setattr(native, "check_episode", unreadable)
    first, answered = await _stop_at_once(service)
    verdict = await service.episode_verdict(first.episode_id)

    assert answered.disposition is Disposition.CHECKING
    assert verdict.disposition is Disposition.RECOVERY_REQUIRED
    assert [p.episode_id for p in service.pending_episodes()] == [first.episode_id]
    # As after a stop that waited: the take is the session's current one and the session says it needs resolving.
    snapshot = service.snapshot()
    assert snapshot.phase is RecordingPhase.RECOVERY_REQUIRED and snapshot.episode.episode_id == first.episode_id
    assert snapshot.last_result is verdict
    with pytest.raises(StateError, match="RECOVERY_REQUIRED"):
        await service.start_episode("t", "op")
    # Sealed, so the same step can be run again once the cause is gone.
    monkeypatch.setattr(native, "check_episode", real)
    assert (await service.recover_episode(first.episode_id)).disposition is Disposition.KEPT
    assert service.snapshot().phase is RecordingPhase.IDLE and service.snapshot().episode is None


async def test_a_take_left_waiting_while_the_next_is_recorded_holds_the_session_once_that_one_has_ended(
    tmp_path, own, monkeypatch
):
    service = await _open(tmp_path, own)
    real = native.check_episode

    def first_fails(pending_dir, *args):
        # Reached once the second take has stopped: the check stands aside until then.
        service._stand_aside()
        if pending_dir.name == "episode_0.pending":
            raise OSError("the disk went away")
        return real(pending_dir, *args)

    monkeypatch.setattr(native, "check_episode", first_fails)
    first, _ = await _stop_at_once(service)
    second = await service.start_episode("t", "op")
    await submit_all(service, second.episode_id, take_samples(start=200.0))
    answered = await service.stop_episode(second.episode_id, wait_for_verdict=False)
    verdicts = [await service.episode_verdict(e.episode_id) for e in (first, second)]

    assert answered.disposition is Disposition.CHECKING
    assert [v.disposition for v in verdicts] == [Disposition.RECOVERY_REQUIRED, Disposition.KEPT]
    # The second take is filed; the first waits, as the current take, and holds the next start.
    snapshot = service.snapshot()
    assert snapshot.phase is RecordingPhase.RECOVERY_REQUIRED and snapshot.episode.episode_id == first.episode_id
    monkeypatch.setattr(native, "check_episode", real)
    assert (await service.recover_episode(first.episode_id)).disposition is Disposition.KEPT
    assert service.snapshot().phase is RecordingPhase.IDLE


async def test_a_take_that_cannot_be_sealed_is_answered_as_it_always_was(tmp_path, own, monkeypatch):
    service = await _open(tmp_path, own)
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples())

    def fail():
        raise OSError("no room")

    monkeypatch.setattr(service._take.recorder, "seal", fail)
    answered = await service.stop_episode(episode.episode_id, wait_for_verdict=False)

    assert answered.disposition is Disposition.RECOVERY_REQUIRED
    assert service.checking_episodes() == ()
    assert service.snapshot().phase is RecordingPhase.RECOVERY_REQUIRED


async def test_three_takes_recorded_with_no_pause_are_checked_in_the_order_they_were_stopped(
    tmp_path, own, checked
):
    service = await _open(tmp_path, own)
    takes = []
    for number in range(3):
        episode, answered = await _stop_at_once(service, take_samples(start=100.0 * (number + 1)))
        assert answered.disposition is Disposition.CHECKING
        takes.append(episode)
    # Two takes wait behind the one being checked: the checker has a choice to make, twice.
    assert service.checking_episodes() == tuple(e.episode_id for e in takes)

    verdicts = [await service.episode_verdict(e.episode_id) for e in takes]

    assert checked == [e.pending_path.name for e in takes]
    assert [v.disposition for v in verdicts] == [Disposition.KEPT] * 3
    assert [v.final_path.name for v in verdicts] == ["episode_0", "episode_1", "episode_2"]


async def test_the_decode_of_a_take_handed_over_is_told_to_stand_aside_and_that_of_a_stop_that_waits_is_not(
    tmp_path, own, monkeypatch
):
    service = await _open(tmp_path, own)
    real, told = native.check_episode, []

    def watched(*args):
        told.append(args[5] if len(args) > 5 else None)
        return real(*args)

    monkeypatch.setattr(native, "check_episode", watched)
    episode, _ = await _stop_at_once(service)
    await service.episode_verdict(episode.episode_id)
    await record(service, take_samples(start=200.0))

    assert told == [service._stand_aside, None]


async def test_the_decode_alone_stands_aside_for_a_take(tmp_path, own, monkeypatch):
    service = await _open(tmp_path, own)
    real, decoded = native.check_episode, threading.Event()

    def watched(*args):
        report = real(*args)
        decoded.set()
        return report

    monkeypatch.setattr(native, "check_episode", watched)
    # The capture checks are let through at once, so only the decode can be what waits.
    aside = service._stand_aside

    def only_in_the_decode():
        if threading.current_thread().name.startswith("video-check"):
            aside()

    monkeypatch.setattr(service, "_stand_aside", only_in_the_decode)
    first, _ = await _stop_at_once(service)
    second = await service.start_episode("t", "op")
    await submit_all(service, second.episode_id, take_samples(start=200.0))
    await asyncio.sleep(0.6)

    assert not decoded.is_set() and _phase_on_disk(service, first.episode_index) == "SEALED"
    await service.discard_episode(second.episode_id)
    assert (await service.episode_verdict(first.episode_id)).disposition is Disposition.KEPT


async def test_the_capture_checks_alone_do_not_begin_beside_a_take(tmp_path, own, monkeypatch):
    service = await _open(tmp_path, own)
    real_integrity, real_capture = native.check_episode, native.check_capture_quality
    decoded, judged = threading.Event(), threading.Event()
    held = threading.Event()

    def integrity_at_once(*args):
        # The decode is let through, so only the capture checks can be what waits. Held until the second take
        # records, so that it ends beside that take.
        assert held.wait(10)
        report = real_integrity(*args[:5])
        decoded.set()
        return report

    def capture(*args):
        judged.set()
        return real_capture(*args)

    monkeypatch.setattr(native, "check_episode", integrity_at_once)
    monkeypatch.setattr(native, "check_capture_quality", capture)
    first, _ = await _stop_at_once(service)
    second = await service.start_episode("t", "op")
    await submit_all(service, second.episode_id, take_samples(start=200.0))
    held.set()
    for _ in range(500):
        if decoded.is_set():
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.3)

    # The integrity check has ended beside the second take; the capture checks have not begun.
    assert decoded.is_set() and not judged.is_set()
    assert _phase_on_disk(service, first.episode_index) == "SEALED"
    await service.discard_episode(second.episode_id)
    verdict = await service.episode_verdict(first.episode_id)
    assert judged.is_set() and verdict.disposition is Disposition.KEPT and verdict.capture_quality is not None


async def test_a_check_still_running_at_the_close_deadline_keeps_the_session_and_its_lock(tmp_path, monkeypatch):
    service = RecordingService(make_config(tmp_path / "out", close_deadline_seconds=0.2))
    await service.open_session()
    real, may_check = native.check_episode, threading.Event()

    def held(*args):
        assert may_check.wait(20)
        return real(*args)

    monkeypatch.setattr(native, "check_episode", held)
    first, _ = await _stop_at_once(service)

    closed = await service.close()

    # Not released: the take is still being checked, so nothing else may open the session under it.
    assert not closed.released and closed.unfinished_episode_ids == (first.episode_id,)
    assert any("did not settle" in issue for issue in closed.issues)
    assert service.snapshot().phase is not RecordingPhase.CLOSED
    assert _phase_on_disk(service, first.episode_index) == "SEALED"
    # The check goes on to its end, and a second close then releases the session.
    may_check.set()
    assert (await service.episode_verdict(first.episode_id)).disposition is Disposition.KEPT
    assert (await service.close()).released
