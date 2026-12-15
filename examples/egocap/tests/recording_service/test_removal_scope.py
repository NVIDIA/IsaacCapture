# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Every path that deletes recorded media deletes only the take it was asked about, and survives a failure.

Removing a take's media cannot be undone, so each deleting path (a camera rejection, discarding a pending take,
discarding the take being recorded) is run inside an output root that already holds other sessions, kept and
quarantined takes and stray files, and the whole tree is compared file by file before and after. A removal that
fails part-way must leave the take pending with its decision recorded, so that a recovery, in this process or
after a restart, finishes it.

Takes are built in the test (see synthetic.py) and recorded through the real service and the real backend.
"""

import dataclasses
import shutil
from pathlib import Path

import pytest
from synthetic import changed, make_config, record, submit_all, take_samples, tree

import recording_service.native_recorder as native
import recording_service.recording_service as impl
from egocap.recording import episode_layout
from egocap.recording.episode_error_log import ERROR_LOG_FILENAME
from egocap.recording.episode_layout import read_manifest
from recording_service import Disposition, QcConfig, QcDecision, RecordingPhase, RecordingService, StateError

REJECTED_TAKE = take_samples(camera_hole=1.0)


async def _populated(tmp_path, own):
    """An open session inside an output root that already holds data no removal may touch.

    Another session with a kept take, and in the open session a kept take (episode_0) and a quarantined one
    (episode_1), plus files that belong to no take.
    """
    root = tmp_path / "out"
    other = own(RecordingService(make_config(root, quarantine=True)))
    await other.open_session()
    assert (await record(other)).disposition is Disposition.KEPT
    await other.close()
    service = own(RecordingService(make_config(root, quarantine=True)))
    session = await service.open_session()
    assert (await record(service)).disposition is Disposition.KEPT
    assert (await record(service, take_samples(frozen=True))).disposition is Disposition.QUARANTINED
    (root / "notes.txt").write_text("operator notes")
    (session.session_path / "sidecar.txt").write_text("belongs to no take")
    return root, service, session


def _manifest(session, index):
    return read_manifest(session.session_path / ".recording" / f"episode_{index}.json")


def _log(session):
    """The session's failure log, which gains a line when a take of the session is refused."""
    return f"{session.session_id}/{ERROR_LOG_FILENAME}"


def _under(session, index):
    """The relative-path prefix of one take's pending directory, and of its manifest."""
    return (
        f"{session.session_id}/episode_{index}.pending/",
        f"{session.session_id}/.recording/episode_{index}.json",
    )


async def test_a_camera_rejection_removes_the_rejected_takes_own_media_and_nothing_else(
    tmp_path, own, monkeypatch
):
    root, service, session = await _populated(tmp_path, own)
    before_take = tree(root)
    seen = {}
    real_remove = native.remove_owned_episode

    def remove(session_path, manifest):
        seen["before_removal"] = tree(root)
        real_remove(session_path, manifest)

    monkeypatch.setattr(native, "remove_owned_episode", remove)
    result = await record(service, REJECTED_TAKE)
    assert result.disposition is Disposition.REJECTED and result.qc_decision is QcDecision.REJECTED_CAMERA
    assert result.final_path is None and result.pending_path is None and result.quarantine_path is None
    after = tree(root)
    pending, manifest = _under(session, 2)
    # What the removal took away: every file of the rejected take's pending directory, its video among them.
    removed, added, modified = changed(seen["before_removal"], after)
    assert removed and all(path.startswith(pending) for path in removed)
    assert f"{pending}cam.mp4" in removed and added == set() and modified == {manifest}
    assert not (session.session_path / "episode_2.pending").exists()
    # Against the tree as it was before the take started, only the take's manifest is new and the session's
    # failure log has its line: no other file of the session, of the other session, of the quarantine folder or
    # beside them was removed or rewritten.
    assert changed(before_take, after) == (set(), {manifest}, {_log(session)})
    assert (_manifest(session, 2).storage_phase, _manifest(session, 2).finalization) == ("REJECTED", "REMOVE")
    assert service.snapshot().phase is RecordingPhase.IDLE and service.pending_episodes() == ()


async def test_the_rejected_takes_reports_stay_in_its_manifest_after_its_media_is_gone(tmp_path, own):
    _root, service, session = await _populated(tmp_path, own)
    result = await record(service, REJECTED_TAKE)
    manifest = _manifest(session, 2)
    assert manifest.qc_decision == "REJECTED_CAMERA" and manifest.quality["outcome"] == "PASSED"
    assert manifest.capture_quality["issues"] == list(result.capture_quality.issues)
    # A camera that withheld a second of a two second take is slow over its own frames and short of the take's.
    assert manifest.capture_quality["issues"] == [
        "cam: 15.50 fps average is below 0.86 x 30.0 = 25.80",
        "cam: 32 frame(s) recorded of the 60.0 a 2.00s take holds at 30.0 fps (needs 49.0)",
    ]
    assert manifest.capture_policy["camera_min_fps_ratio"] == 0.86


def _fail_removal_after(monkeypatch, deleted_directories: int):
    """Let a removal delete that many of the take's directories, then fail it; returns a function that lets
    later removals through. Only the removal itself is affected, not other uses of the same library call."""
    real_remove, real_rmtree = native.remove_owned_episode, shutil.rmtree
    state = {"failing": True}

    def remove(session_path, manifest):
        if not state["failing"]:
            return real_remove(session_path, manifest)
        deleted = 0

        def rmtree(path, *args, **kwargs):
            nonlocal deleted
            if deleted >= deleted_directories:
                raise OSError("device error")
            deleted += 1
            real_rmtree(path, *args, **kwargs)

        episode_layout.shutil.rmtree = rmtree
        try:
            return real_remove(session_path, manifest)
        finally:
            episode_layout.shutil.rmtree = real_rmtree

    monkeypatch.setattr(native, "remove_owned_episode", remove)
    return lambda: state.update(failing=False)


async def test_a_removal_that_fails_part_way_leaves_the_take_pending_and_recovery_finishes_it(
    tmp_path, own, monkeypatch
):
    root, service, session = await _populated(tmp_path, own)
    before_take = tree(root)
    restore = _fail_removal_after(monkeypatch, 1)
    result = await record(service, REJECTED_TAKE)
    assert result.disposition is Disposition.RECOVERY_REQUIRED and result.qc_decision is QcDecision.REJECTED_CAMERA
    pending_dir = session.session_path / "episode_2.pending"
    pending, manifest = _under(session, 2)
    # Part of the take is gone, the rest is still there with the stamp that proves whose it is, and the decision
    # to remove it is on disk.
    left = sorted(entry.name for entry in pending_dir.iterdir())
    assert "zarr.json" in left and len([name for name in left if name in ("cam", "tracker")]) == 1
    assert (_manifest(session, 2).storage_phase, _manifest(session, 2).finalization) == ("CHECKED", "REMOVE")
    removed, added, modified = changed(before_take, tree(root))
    assert (
        removed == set()
        and modified == {_log(session)}
        and all(p.startswith(pending) or p == manifest for p in added)
    )
    (listed,) = service.pending_episodes()
    assert listed.recoverable and listed.storage_phase == "CHECKED"
    # A new take is refused until the pending one is resolved.
    with pytest.raises(StateError):
        await service.start_episode("t")
    restore()
    recovered = await service.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.REJECTED and not pending_dir.exists()
    assert changed(before_take, tree(root)) == (set(), {manifest}, {_log(session)})
    assert service.snapshot().phase is RecordingPhase.IDLE and service.pending_episodes() == ()


async def test_after_a_restart_the_half_removed_take_is_listed_and_recovery_finishes_the_removal(
    tmp_path, own, monkeypatch
):
    root, service, session = await _populated(tmp_path, own)
    before_take = tree(root)
    restore = _fail_removal_after(monkeypatch, 1)
    result = await record(service, REJECTED_TAKE)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    await service.close()
    restore()
    restarted = own(RecordingService(make_config(root, quarantine=True)))
    await restarted.open_session(session.session_id)
    (listed,) = restarted.pending_episodes()
    assert listed.episode_id == result.episode_id and listed.recoverable
    with pytest.raises(StateError, match="unresolved pending episodes"):
        await restarted.start_episode("t")
    recovered = await restarted.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.REJECTED and recovered.qc_decision is QcDecision.REJECTED_CAMERA
    _pending, manifest = _under(session, 2)
    assert changed(before_take, tree(root)) == (set(), {manifest}, {_log(session)})
    # The session records again.
    assert (await record(restarted)).disposition is Disposition.KEPT


async def test_a_removal_interrupted_after_the_last_file_is_finished_from_the_empty_directory(
    tmp_path, own, monkeypatch
):
    root, service, session = await _populated(tmp_path, own)
    before_take = tree(root)
    real_rmdir = Path.rmdir
    pending_dir = session.session_path / "episode_2.pending"

    def rmdir(self):
        if self == pending_dir:
            raise OSError("interrupted")
        real_rmdir(self)

    monkeypatch.setattr(Path, "rmdir", rmdir)
    result = await record(service, REJECTED_TAKE)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    # Everything was deleted, the ownership stamp last; only the emptied directory is left.
    assert pending_dir.is_dir() and not any(pending_dir.iterdir())
    monkeypatch.setattr(Path, "rmdir", real_rmdir)
    recovered = await service.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.REJECTED and not pending_dir.exists()
    _pending, manifest = _under(session, 2)
    assert changed(before_take, tree(root)) == (set(), {manifest}, {_log(session)})


async def test_a_removal_that_finished_without_its_last_checkpoint_is_closed_by_recovery(
    tmp_path, own, monkeypatch
):
    root, service, session = await _populated(tmp_path, own)
    before_take = tree(root)
    real_write = impl.write_manifest

    def fail_the_rejected_checkpoint(session_path, manifest):
        if manifest.storage_phase == "REJECTED":
            raise OSError("disk full")
        real_write(session_path, manifest)

    monkeypatch.setattr(impl, "write_manifest", fail_the_rejected_checkpoint)
    result = await record(service, REJECTED_TAKE)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    assert not (session.session_path / "episode_2.pending").exists()
    assert _manifest(session, 2).storage_phase == "CHECKED"
    monkeypatch.setattr(impl, "write_manifest", real_write)
    recovered = await service.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.REJECTED
    _pending, manifest = _under(session, 2)
    assert changed(before_take, tree(root)) == (set(), {manifest}, {_log(session)})


async def test_a_half_removed_take_can_also_be_discarded_and_only_its_own_remains_go(tmp_path, own, monkeypatch):
    root, service, session = await _populated(tmp_path, own)
    before_take = tree(root)
    restore = _fail_removal_after(monkeypatch, 1)
    result = await record(service, REJECTED_TAKE)
    restore()
    discarded = await service.discard_pending(result.episode_id)
    assert discarded.disposition is Disposition.DISCARDED
    _pending, manifest = _under(session, 2)
    assert changed(before_take, tree(root)) == (set(), {manifest}, {_log(session)})
    assert _manifest(session, 2).storage_phase == "DISCARDED"


async def _interrupted_take(service):
    """A take cut off while it was being written: pending, and its completeness unknown."""
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples(seconds=1.0))
    result = await service.interrupt_episode(episode.episode_id, "the capture pipeline stopped")
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    return result


async def test_discarding_a_pending_take_removes_that_takes_own_data_and_nothing_else(tmp_path, own):
    root, service, session = await _populated(tmp_path, own)
    result = await _interrupted_take(service)
    before = tree(root)
    pending, manifest = _under(session, 2)
    assert any(path.startswith(pending) for path in before)
    discarded = await service.discard_pending(result.episode_id)
    assert discarded.disposition is Disposition.DISCARDED and discarded.pending_path is None
    removed, added, modified = changed(before, tree(root))
    assert removed == {path for path in before if path.startswith(pending)} and removed
    assert added == set() and modified == {manifest}
    assert not (session.session_path / "episode_2.pending").exists()
    assert service.snapshot().phase is RecordingPhase.IDLE and service.pending_episodes() == ()


async def test_a_discard_that_fails_part_way_leaves_the_take_pending_and_a_second_discard_finishes(
    tmp_path, own, monkeypatch
):
    root, service, session = await _populated(tmp_path, own)
    result = await _interrupted_take(service)
    before = tree(root)
    pending, manifest = _under(session, 2)
    restore = _fail_removal_after(monkeypatch, 1)
    failed = await service.discard_pending(result.episode_id)
    assert failed.disposition is Disposition.RECOVERY_REQUIRED
    removed, added, modified = changed(before, tree(root))
    assert all(path.startswith(pending) for path in removed) and added == set() and modified <= {manifest}
    assert (session.session_path / "episode_2.pending" / "zarr.json").is_file()
    assert _manifest(session, 2).storage_phase == "WRITING"
    (listed,) = service.pending_episodes()
    assert not listed.recoverable  # a take cut off while writing can only be discarded
    restore()
    discarded = await service.discard_pending(result.episode_id)
    assert discarded.disposition is Disposition.DISCARDED
    removed, added, modified = changed(before, tree(root))
    assert removed == {path for path in before if path.startswith(pending)}
    assert added == set() and modified == {manifest}


async def test_after_a_restart_a_take_left_while_writing_is_listed_and_can_only_be_discarded(tmp_path, own):
    root, service, session = await _populated(tmp_path, own)
    result = await _interrupted_take(service)
    await service.close()
    restarted = own(RecordingService(make_config(root, quarantine=True)))
    await restarted.open_session(session.session_id)
    (listed,) = restarted.pending_episodes()
    assert (listed.storage_phase, listed.recoverable) == ("WRITING", False)
    assert (listed.task, listed.operator) == ("t", "op")
    with pytest.raises(StateError, match="still marked WRITING"):
        await restarted.recover_episode(result.episode_id)
    before = tree(root)
    pending, manifest = _under(session, 2)
    assert (await restarted.discard_pending(result.episode_id)).disposition is Disposition.DISCARDED
    removed, added, modified = changed(before, tree(root))
    assert removed == {path for path in before if path.startswith(pending)} and removed
    assert added == set() and modified == {manifest}


async def test_discarding_the_take_being_recorded_removes_that_takes_own_data_and_nothing_else(tmp_path, own):
    root, service, session = await _populated(tmp_path, own)
    before_take = tree(root)
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples(seconds=1.0))
    discarded = await service.discard_episode(episode.episode_id)
    assert discarded.disposition is Disposition.DISCARDED
    _pending, manifest = _under(session, 2)
    assert changed(before_take, tree(root)) == (set(), {manifest}, set())
    assert not (session.session_path / "episode_2.pending").exists()


# --- what earlier sessions left behind -------------------------------------------------------


async def test_the_output_is_scanned_for_pending_takes_of_every_session_without_opening_any(tmp_path, own):
    root, service, session = await _populated(tmp_path, own)
    interrupted = await _interrupted_take(service)
    await service.close()
    another = RecordingService(make_config(root, quarantine=True))
    other_session = await another.open_session()
    second = await _interrupted_take(another)
    await another.close()
    before = tree(root)
    scanner = RecordingService(make_config(root, quarantine=True))
    found = scanner.pending_under_output_root()
    assert [(p.episode_id, p.storage_phase, p.recoverable) for p in found] == sorted(
        [(interrupted.episode_id, "WRITING", False), (second.episode_id, "WRITING", False)]
    )
    by_id = {p.episode_id: p for p in found}
    listed = by_id[interrupted.episode_id]
    assert listed.pending_path == session.session_path / "episode_2.pending"
    assert (listed.task, listed.operator, listed.finalization) == ("t", "op", None)
    assert listed.recorded_issues == ("the capture pipeline stopped",)
    assert listed.issues == ("interrupted while writing; completeness cannot be established",)
    # A caller that has one session open leaves it out: that session's own service answers for it.
    skipped = scanner.pending_under_output_root(skip_session=other_session.session_id)
    assert [p.episode_id for p in skipped] == [interrupted.episode_id]
    # Reading changed nothing and kept no lock: either session can still be opened and its take resolved.
    assert tree(root) == before
    reopened = own(RecordingService(make_config(root, quarantine=True)))
    await reopened.open_session(other_session.session_id)
    assert (await reopened.discard_pending(second.episode_id)).disposition is Disposition.DISCARDED


async def test_the_scan_says_whether_a_judged_take_can_be_finished_under_the_scanning_configuration(
    tmp_path, own, monkeypatch
):
    root, service, session = await _populated(tmp_path, own)
    restore = _fail_removal_after(monkeypatch, 1)
    result = await record(service, REJECTED_TAKE)
    restore()
    await service.close()
    (same,) = RecordingService(make_config(root, quarantine=True)).pending_under_output_root()
    assert (same.episode_id, same.storage_phase, same.recoverable) == (result.episode_id, "CHECKED", True)
    assert same.finalization == "REMOVE" and same.duration_seconds == pytest.approx(2.0)
    # A checked take needs only the same data layout, so another capture policy does not strand it...
    (other_policy,) = RecordingService(make_config(root, capture=None)).pending_under_output_root()
    assert other_policy.recoverable
    # ...while another set of sources does.
    other_layout = dataclasses.replace(
        make_config(root), video_sources=(), qc=QcConfig(required_sources=("tracker",))
    )
    (stranded,) = RecordingService(other_layout).pending_under_output_root()
    assert not stranded.recoverable and stranded.issues == ("recorded with a different configuration",)


def test_an_output_that_does_not_exist_or_holds_no_session_has_nothing_pending(tmp_path):
    assert RecordingService(make_config(tmp_path / "missing")).pending_under_output_root() == ()
    root = tmp_path / "out"
    (root / "_quarantine" / "session_1").mkdir(parents=True)
    (root / "Kitchen" / "2026-10-20-09-30-00").mkdir(parents=True)
    (root / ".hidden" / ".recording").mkdir(parents=True)
    (root / "notes.txt").write_text("not a session")
    assert RecordingService(make_config(root)).pending_under_output_root() == ()


# --- a discard says what it is about to do before it deletes ---------------------------------


async def test_a_discard_records_its_intent_before_it_deletes_anything(tmp_path, own, monkeypatch):
    root, service, session = await _populated(tmp_path, own)
    interrupted = await _interrupted_take(service)
    seen = {}
    real_remove = native.remove_owned_episode

    def remove(session_path, manifest):
        # What is on disk at the moment the removal starts.
        seen["record"] = _manifest(session, 2)
        seen["data"] = sorted(p.name for p in (session.session_path / "episode_2.pending").iterdir())
        return real_remove(session_path, manifest)

    monkeypatch.setattr(native, "remove_owned_episode", remove)
    assert _manifest(session, 2).discard_requested is False
    assert (await service.discard_pending(interrupted.episode_id)).disposition is Disposition.DISCARDED
    assert seen["record"].discard_requested is True and seen["record"].storage_phase == "WRITING"
    assert "zarr.json" in seen["data"] and "cam.mp4" in seen["data"]
    assert _manifest(session, 2).storage_phase == "DISCARDED"


async def test_a_take_whose_discard_began_is_never_recovered_and_is_discarded_by_a_second_discard(
    tmp_path, own, monkeypatch
):
    """A sealed take: nothing but the intent on record says that its data may be partly gone."""
    root, service, session = await _populated(tmp_path, own)
    real_check = native.check_capture_quality
    monkeypatch.setattr(native, "check_capture_quality", lambda *_: (_ for _ in ()).throw(RuntimeError("busy")))
    sealed = await record(service)
    monkeypatch.setattr(native, "check_capture_quality", real_check)
    assert sealed.disposition is Disposition.RECOVERY_REQUIRED and _manifest(session, 2).storage_phase == "SEALED"
    restore = _fail_removal_after(monkeypatch, 1)
    assert (await service.discard_pending(sealed.episode_id)).disposition is Disposition.RECOVERY_REQUIRED
    restore()
    (pending,) = service.pending_episodes()
    assert pending.discard_requested and not pending.recoverable and pending.storage_phase == "SEALED"
    assert pending.issues[-1] == "a discard of this take was started and did not finish"
    before = tree(root)
    with pytest.raises(StateError, match="a discard of episode .* was started"):
        await service.recover_episode(sealed.episode_id)
    assert tree(root) == before
    assert (await service.discard_pending(sealed.episode_id)).disposition is Disposition.DISCARDED
    removed, added, modified = changed(before, tree(root))
    pending_prefix, manifest_path = _under(session, 2)
    assert all(path.startswith(pending_prefix) for path in removed) and added == set()
    assert modified == {manifest_path} and service.snapshot().phase is RecordingPhase.IDLE


async def test_after_a_restart_a_discard_stopped_after_the_last_file_is_finished_from_the_empty_directory(
    tmp_path, own
):
    """The state a kill leaves between deleting the ownership stamp and removing the directory."""
    root, service, session = await _populated(tmp_path, own)
    real_check = native.check_capture_quality
    native.check_capture_quality = lambda *_: (_ for _ in ()).throw(RuntimeError("busy"))
    try:
        sealed = await record(service)
    finally:
        native.check_capture_quality = real_check
    await service.close()
    manifest = _manifest(session, 2)
    manifest.discard_requested = True
    episode_layout.write_manifest(session.session_path, manifest)
    pending_dir = session.session_path / "episode_2.pending"
    shutil.rmtree(pending_dir)
    pending_dir.mkdir()
    restarted = own(RecordingService(make_config(root, quarantine=True)))
    await restarted.open_session(session.session_id)
    (pending,) = restarted.pending_episodes()
    assert pending.discard_requested and not pending.recoverable
    before = tree(root)
    assert (await restarted.discard_pending(sealed.episode_id)).disposition is Disposition.DISCARDED
    removed, added, modified = changed(before, tree(root))
    assert removed == set() and added == set() and modified == {_under(session, 2)[1]}
    assert not pending_dir.exists() and restarted.pending_episodes() == ()


async def test_a_discard_that_is_refused_leaves_no_intent_behind_so_the_take_can_still_be_recovered(
    tmp_path, own, monkeypatch
):
    """The take is already in its final place; only its last checkpoint is missing."""
    root, service, session = await _populated(tmp_path, own)
    real_write = impl.write_manifest

    def fail_the_last_checkpoint(session_path, manifest):
        if manifest.storage_phase == "FINALIZED" and manifest.episode_index == 2:
            raise OSError("disk full")
        real_write(session_path, manifest)

    monkeypatch.setattr(impl, "write_manifest", fail_the_last_checkpoint)
    result = await record(service)
    monkeypatch.setattr(impl, "write_manifest", real_write)
    assert result.disposition is Disposition.RECOVERY_REQUIRED and (session.session_path / "episode_2").is_dir()
    before = tree(root)
    refused = await service.discard_pending(result.episode_id)
    assert refused.disposition is Disposition.RECOVERY_REQUIRED
    assert _manifest(session, 2).discard_requested is False
    removed, added, _modified = changed(before, tree(root))
    assert removed == set() and added == set()
    assert (await service.recover_episode(result.episode_id)).disposition is Disposition.KEPT
