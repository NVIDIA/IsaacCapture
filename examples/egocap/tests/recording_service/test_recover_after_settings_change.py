# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take that was written but not yet judged is finished after the checking rules changed, and says so.

The recorder can stop between sealing a take and judging it. If a threshold is edited, the quarantine switch is
flipped or the software is upgraded before the take is recovered, the take is still complete and laid out as
this configuration lays it out, so it is finished: judged by the rules in force now, exactly as a take judged on
time would be, with its record naming those rules. A changed layout still refuses it, and a take that already
holds its verdict keeps the verdict and the policy that made it.

The same holds for a take stopped without waiting for its verdict: what a recorder that dies between the seal
and the verdict leaves behind is a sealed take like any other.
"""

import asyncio
import dataclasses
import json
import shutil
import threading

import pytest
from synthetic import CAPTURE, make_config, record, submit_all, take_samples

import recording_service.native_recorder as native
import recording_service.recording_service as impl
from egocap.recording import capture_qc
from egocap.recording.capture_qc import policy_to_dict
from egocap.recording.episode_layout import read_manifest
from recording_service import Disposition, QcConfig, QcDecision, RecordingPhase, RecordingService, StateError

#: The same checks with one threshold edited: a pose may now hold still for longer than these takes last.
EDITED = dataclasses.replace(CAPTURE, freeze_seconds=10.0)
#: The recorder's note of what left the take unjudged.
STOPPED = "sealed step failed: checker unavailable"


def _manifest(session):
    return read_manifest(session.session_path / ".recording" / "episode_0.json")


def _stored(policy) -> dict:
    """A policy as a manifest holds it."""
    return json.loads(json.dumps(policy_to_dict(policy)))


def _attrs(path) -> dict:
    return json.loads((path / "zarr.json").read_text())["attributes"]


async def _sealed(root, own, monkeypatch, *, exempt=False, **samples):
    """A session with one take that was written and sealed, and whose checks never ran."""
    service = own(RecordingService(make_config(root)))
    session = await service.open_session()
    with monkeypatch.context() as patched:
        patched.setattr(native, "check_episode", lambda *_: (_ for _ in ()).throw(OSError("checker unavailable")))
        episode = await service.start_episode("t", "op", exempt_from_capture_checks=exempt)
        for sample in take_samples(**samples):
            service.submit_sample(episode.episode_id, sample)
        result = await service.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    assert _manifest(session).storage_phase == "SEALED"
    await service.close()
    return session, result.episode_id


async def _reopened(config, session, own):
    service = own(RecordingService(config))
    await service.open_session(session.session_id)
    (pending,) = service.pending_episodes()
    return service, pending


async def test_with_nothing_changed_the_take_is_finished_as_before_and_no_note_is_made(tmp_path, own, monkeypatch):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch, frozen=True)
    recorded = _manifest(session)
    service, pending = await _reopened(make_config(tmp_path / "out"), session, own)
    assert pending.recoverable and not pending.settings_changed
    result = await service.recover_episode(episode_id)
    assert result.disposition is Disposition.KEPT and result.issues == (STOPPED,)
    assert result.qc_decision is QcDecision.FLAGGED_BAD  # the pose held still for the whole take
    finished = _manifest(session)
    assert (finished.config_digest, finished.layout_digest) == (recorded.config_digest, recorded.layout_digest)
    assert finished.capture_policy == recorded.capture_policy and finished.issues == [STOPPED]


async def test_after_a_threshold_edit_the_take_is_judged_by_the_edited_threshold_and_its_record_names_it(
    tmp_path, own, monkeypatch
):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch, frozen=True)
    recorded = _manifest(session)
    edited = make_config(tmp_path / "out", capture=EDITED)
    (listed,) = RecordingService(edited).pending_under_output_root()
    assert listed.recoverable and listed.settings_changed
    service, pending = await _reopened(edited, session, own)
    assert pending.recoverable and pending.settings_changed and pending.issues == ()
    result = await service.recover_episode(episode_id)
    # Under the threshold it was recorded with the same take is flagged (the test above).
    assert result.qc_decision is QcDecision.PASSED and result.disposition is Disposition.KEPT
    assert result.issues == (STOPPED, impl.JUDGED_LATER_NOTE)
    finished = _manifest(session)
    assert finished.capture_policy == _stored(service._config.qc.capture) != recorded.capture_policy
    assert (recorded.capture_policy["freeze_seconds"], finished.capture_policy["freeze_seconds"]) == (
        CAPTURE.freeze_seconds,
        10.0,
    )
    assert finished.config_digest == impl._digest(service._config) != recorded.config_digest
    assert finished.layout_digest == recorded.layout_digest
    assert finished.issues == [STOPPED, impl.JUDGED_LATER_NOTE]
    attributes = _attrs(result.final_path)
    assert attributes["capture_qc_policy"] == finished.capture_policy and attributes["bad_episode"] is False
    assert attributes["config_digest"] == finished.config_digest


async def test_after_a_software_upgrade_the_take_is_judged_by_the_new_algorithm_and_its_record_names_it(
    tmp_path, own, monkeypatch
):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch)
    recorded = _manifest(session)
    newer = capture_qc.ALGORITHM_VERSION + 1
    monkeypatch.setattr(capture_qc, "ALGORITHM_VERSION", newer)
    monkeypatch.setattr(impl, "ALGORITHM_VERSION", newer)
    service, pending = await _reopened(make_config(tmp_path / "out"), session, own)
    assert pending.recoverable and pending.settings_changed
    result = await service.recover_episode(episode_id)
    assert result.disposition is Disposition.KEPT and result.issues == (STOPPED, impl.JUDGED_LATER_NOTE)
    finished = _manifest(session)
    assert recorded.capture_policy["algorithm_version"] == newer - 1
    assert finished.capture_policy["algorithm_version"] == newer
    assert _attrs(result.final_path)["capture_qc_policy"]["algorithm_version"] == newer


async def test_with_the_capture_checks_switched_off_since_the_take_is_kept_unjudged_and_names_no_policy(
    tmp_path, own, monkeypatch
):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch, frozen=True)
    service, pending = await _reopened(make_config(tmp_path / "out", capture=None), session, own)
    assert pending.recoverable and pending.settings_changed
    result = await service.recover_episode(episode_id)
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.SKIPPED
    finished = _manifest(session)
    assert finished.capture_policy is None and finished.issues == [STOPPED, impl.JUDGED_LATER_NOTE]
    attributes = _attrs(result.final_path)
    assert attributes["domain_checks"] == "SKIPPED" and attributes["capture_qc_policy"] is None


async def test_a_take_started_as_exempt_stays_unjudged_under_the_edited_threshold(tmp_path, own, monkeypatch):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch, exempt=True)
    service, pending = await _reopened(make_config(tmp_path / "out", capture=EDITED), session, own)
    assert pending.recoverable and pending.settings_changed
    result = await service.recover_episode(episode_id)
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.SKIPPED
    attributes = _attrs(result.final_path)
    assert attributes["capture_qc_exempt"] is True and attributes["bad_episode"] is False


async def test_a_changed_layout_still_refuses_the_take_and_leaves_its_record_alone(tmp_path, own, monkeypatch):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch)
    recorded = _manifest(session)
    fewer_required = dataclasses.replace(
        make_config(tmp_path / "out", capture=EDITED), qc=QcConfig(required_sources=("tracker",))
    )
    service, pending = await _reopened(fewer_required, session, own)
    assert not pending.recoverable and not pending.settings_changed
    assert pending.issues == ("recorded with a different configuration",)
    with pytest.raises(StateError, match="was recorded with a different configuration"):
        await service.recover_episode(episode_id)
    assert _manifest(session) == recorded


async def test_a_take_that_already_holds_its_verdict_keeps_it_and_the_policy_that_made_it(
    tmp_path, own, monkeypatch
):
    service = own(RecordingService(make_config(tmp_path / "out")))
    session = await service.open_session()
    with monkeypatch.context() as patched:
        patched.setattr(
            native, "finalize_episode_dir", lambda *_: (_ for _ in ()).throw(OSError("rename refused"))
        )
        result = await record(service)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    checked = _manifest(session)
    assert checked.storage_phase == "CHECKED" and checked.qc_decision == QcDecision.PASSED.value
    await service.close()
    again, pending = await _reopened(make_config(tmp_path / "out", capture=EDITED), session, own)
    assert pending.recoverable and not pending.settings_changed
    finished = await again.recover_episode(result.episode_id)
    assert finished.disposition is Disposition.KEPT and finished.qc_decision is QcDecision.PASSED
    final = _manifest(session)
    assert (final.capture_policy, final.config_digest) == (checked.capture_policy, checked.config_digest)
    assert impl.JUDGED_LATER_NOTE not in final.issues
    assert _attrs(finished.final_path)["capture_qc_policy"] == checked.capture_policy


async def test_checks_that_fail_to_run_again_leave_the_record_naming_the_policy_it_was_recorded_under(
    tmp_path, own, monkeypatch
):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch)
    recorded = _manifest(session)
    service, _pending = await _reopened(make_config(tmp_path / "out", capture=EDITED), session, own)
    with monkeypatch.context() as patched:
        patched.setattr(
            native, "check_capture_quality", lambda *_: (_ for _ in ()).throw(OSError("checker unavailable"))
        )
        again = await service.recover_episode(episode_id)
    assert again.disposition is Disposition.RECOVERY_REQUIRED
    waiting = _manifest(session)
    # Nothing was judged, so nothing says it was: the note and today's policy are written with the verdict only.
    assert waiting.storage_phase == "SEALED" and waiting.capture_policy == recorded.capture_policy
    assert impl.JUDGED_LATER_NOTE not in waiting.issues
    result = await service.recover_episode(episode_id)
    assert result.disposition is Disposition.KEPT and _manifest(session).issues.count(impl.JUDGED_LATER_NOTE) == 1


# --- a stop that did not wait for the verdict -------------------------------------------------


async def _stop_at_once(service, **samples):
    """Record a take and stop it without waiting for its verdict."""
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples(**samples))
    return episode, await service.stop_episode(episode.episode_id, wait_for_verdict=False)


async def test_a_recorder_that_died_between_the_seal_and_the_verdict_leaves_a_take_the_edited_settings_judge(
    tmp_path, own, monkeypatch
):
    service = own(RecordingService(make_config(tmp_path / "out")))
    session = await service.open_session()
    real, reached, go_on = native.check_episode, threading.Event(), threading.Event()

    def held(*args):
        reached.set()
        assert go_on.wait(30.0)
        return real(*args)

    monkeypatch.setattr(native, "check_episode", held)
    episode, answered = await _stop_at_once(service, frozen=True)
    assert answered.disposition is Disposition.CHECKING
    await asyncio.to_thread(reached.wait, 30.0)
    # What the disk holds when the recorder dies now: the take sealed, its checks not yet made.
    shutil.copytree(tmp_path / "out", tmp_path / "after_the_crash")
    go_on.set()
    on_time = await service.episode_verdict(episode.episode_id)
    assert on_time.qc_decision is QcDecision.FLAGGED_BAD and on_time.issues == ()
    monkeypatch.setattr(native, "check_episode", real)

    restarted = own(RecordingService(make_config(tmp_path / "after_the_crash", capture=EDITED)))
    left = await restarted.open_session(session.session_id)
    (pending,) = restarted.pending_episodes()
    assert (pending.storage_phase, pending.recoverable, pending.settings_changed) == ("SEALED", True, True)
    result = await restarted.recover_episode(pending.episode_id)
    # Judged as a take that stops now is: by the edited threshold, with the record naming it.
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    assert result.issues == (impl.JUDGED_LATER_NOTE,)
    finished = _manifest(left)
    assert finished.capture_policy["freeze_seconds"] == 10.0 and finished.issues == [impl.JUDGED_LATER_NOTE]
    assert _attrs(result.final_path)["capture_qc_policy"] == finished.capture_policy
    # The session records again, and a take checked after its stop under unchanged settings carries no note.
    following, answered = await _stop_at_once(restarted, start=200.0)
    assert answered.disposition is Disposition.CHECKING
    verdict = await restarted.episode_verdict(following.episode_id)
    assert verdict.disposition is Disposition.KEPT and verdict.issues == ()


async def test_checks_after_the_stop_that_could_not_run_are_made_by_the_upgraded_software_after_a_restart(
    tmp_path, own, monkeypatch
):
    service = own(RecordingService(make_config(tmp_path / "out")))
    session = await service.open_session()
    with monkeypatch.context() as patched:
        patched.setattr(
            native, "check_capture_quality", lambda *_: (_ for _ in ()).throw(OSError("checker unavailable"))
        )
        episode, answered = await _stop_at_once(service)
        assert answered.disposition is Disposition.CHECKING
        verdict = await service.episode_verdict(episode.episode_id)
    assert verdict.disposition is Disposition.RECOVERY_REQUIRED and _manifest(session).storage_phase == "SEALED"
    await service.close()
    newer = capture_qc.ALGORITHM_VERSION + 1
    monkeypatch.setattr(capture_qc, "ALGORITHM_VERSION", newer)
    monkeypatch.setattr(impl, "ALGORITHM_VERSION", newer)
    upgraded, pending = await _reopened(make_config(tmp_path / "out"), session, own)
    assert pending.recoverable and pending.settings_changed
    result = await upgraded.recover_episode(episode.episode_id)
    assert result.disposition is Disposition.KEPT and impl.JUDGED_LATER_NOTE in result.issues
    assert _manifest(session).capture_policy["algorithm_version"] == newer
    assert upgraded.snapshot().phase is RecordingPhase.IDLE


async def test_a_take_left_by_a_stop_that_did_not_wait_is_still_refused_under_another_layout(
    tmp_path, own, monkeypatch
):
    service = own(RecordingService(make_config(tmp_path / "out")))
    session = await service.open_session()
    with monkeypatch.context() as patched:
        patched.setattr(native, "check_episode", lambda *_: (_ for _ in ()).throw(OSError("checker unavailable")))
        episode, _answered = await _stop_at_once(service)
        verdict = await service.episode_verdict(episode.episode_id)
    assert verdict.disposition is Disposition.RECOVERY_REQUIRED
    await service.close()
    recorded = _manifest(session)
    fewer_required = dataclasses.replace(make_config(tmp_path / "out"), qc=QcConfig(required_sources=("tracker",)))
    again, pending = await _reopened(fewer_required, session, own)
    assert not pending.recoverable and pending.issues == ("recorded with a different configuration",)
    with pytest.raises(StateError, match="was recorded with a different configuration"):
        await again.recover_episode(episode.episode_id)
    assert _manifest(session) == recorded
