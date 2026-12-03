# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A stop that does not wait for the verdict: the take is sealed, the session records again, the checks follow.

Real takes through the real service. The checks are watched by wrapping the real ones, never replaced.
"""

import asyncio
import logging

import pytest
from synthetic import make_config, record, submit_all, take_samples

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
    real = impl.check_episode

    def watched(pending_dir, *args):
        seen.append(pending_dir.name)
        return real(pending_dir, *args)

    monkeypatch.setattr(impl, "check_episode", watched)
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
    real = impl.check_episode

    def unreadable(*_args):
        raise OSError("the disk went away")

    monkeypatch.setattr(impl, "check_episode", unreadable)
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
    monkeypatch.setattr(impl, "check_episode", real)
    assert (await service.recover_episode(first.episode_id)).disposition is Disposition.KEPT
    assert service.snapshot().phase is RecordingPhase.IDLE and service.snapshot().episode is None


async def test_a_take_left_waiting_while_the_next_is_recorded_holds_the_session_once_that_one_has_ended(
    tmp_path, own, monkeypatch
):
    service = await _open(tmp_path, own)
    real = impl.check_episode

    def first_fails(pending_dir, *args):
        # Reached once the second take has stopped: the check stands aside until then.
        service._stand_aside()
        if pending_dir.name == "episode_0.pending":
            raise OSError("the disk went away")
        return real(pending_dir, *args)

    monkeypatch.setattr(impl, "check_episode", first_fails)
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
    monkeypatch.setattr(impl, "check_episode", real)
    assert (await service.recover_episode(first.episode_id)).disposition is Disposition.KEPT
    assert service.snapshot().phase is RecordingPhase.IDLE


async def test_a_take_that_cannot_be_sealed_is_answered_as_it_always_was(tmp_path, own, monkeypatch):
    service = await _open(tmp_path, own)
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples())

    def fail():
        raise OSError("no room")

    monkeypatch.setattr(service._take.store, "seal", fail)
    answered = await service.stop_episode(episode.episode_id, wait_for_verdict=False)

    assert answered.disposition is Disposition.RECOVERY_REQUIRED
    assert service.checking_episodes() == ()
    assert service.snapshot().phase is RecordingPhase.RECOVERY_REQUIRED
