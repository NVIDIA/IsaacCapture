# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take the capture checks mark bad is quarantined where the switch is on, and kept flagged where it is off.

Takes are built in the test (see synthetic.py) and recorded through the real service and the real backend.
"""

import dataclasses
import json
import time
from pathlib import Path

import pytest
import yaml
import zarr
from synthetic import CAPTURE, changed, make_config, record, take_samples, tree

import recording_service.native_recorder as native
import recording_service.recording_service as impl
from egocap.analytics.count_daily_trajectories import count_trajectories
from egocap.recording.capture_qc import policy_to_dict
from egocap.recording.episode_layout import ROUTE_ATTR, read_manifest, route_id
from recording_service import (
    CalibrationAsset,
    Disposition,
    QcConfig,
    QcDecision,
    RecordingPhase,
    RecordingService,
    RoutingConfig,
    StateError,
)


def _manifest(session_path: Path, index: int = 0):
    return read_manifest(session_path / ".recording" / f"episode_{index}.json")


def _attrs(path: Path) -> dict:
    return json.loads((path / "zarr.json").read_text())["attributes"]


async def _open(config, own):
    service = own(RecordingService(config))
    return service, await service.open_session()


async def test_with_the_switch_on_a_frozen_take_is_finalized_in_the_quarantine_folder(tmp_path, own):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True, station_label="Bench A"), own)
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.QUARANTINED and result.qc_decision is QcDecision.FLAGGED_BAD
    expected = root / "_quarantine" / session.session_id / "episode_0"
    assert result.quarantine_path == expected and expected.is_dir()
    assert result.final_path is None and result.pending_path is None and result.output_index is None
    # The session holds no episode folder for it, pending or final.
    assert not (session.session_path / "episode_0").exists()
    assert not (session.session_path / "episode_0.pending").exists()
    manifest = _manifest(session.session_path)
    assert (manifest.storage_phase, manifest.finalization) == ("QUARANTINED", "QUARANTINE")
    assert service.snapshot().phase is RecordingPhase.IDLE and service.pending_episodes() == ()


async def test_a_quarantined_episode_says_what_failed_and_that_it_was_set_apart(tmp_path, own):
    service, _session = await _open(make_config(tmp_path / "out", quarantine=True), own)
    result = await record(service, take_samples(frozen=True))
    attrs = zarr.open_group(str(result.quarantine_path), mode="r").attrs
    assert attrs["quarantined"] is True and attrs["bad_episode"] is True
    assert attrs["capture_qc_decision"] == "FLAGGED_BAD" and attrs["freeze_check_passed"] is False
    assert attrs["freeze_check_issues"] == ["tracker/pose: no motion for 2.00s (limit 1.0s, eps 1e-06)"]
    assert attrs["capture_qc_issues"] == attrs["freeze_check_issues"]
    assert attrs["integrity_check_passed"] is True and attrs["episode_duration"] == pytest.approx(2.0)


async def test_the_quarantine_folder_is_this_sessions_and_carries_its_config_and_totals(tmp_path, own):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True, station_label="Bench A"), own)
    await record(service, take_samples(frozen=True))
    folder = root / "_quarantine" / session.session_id
    stamp = _attrs(folder)
    assert stamp[ROUTE_ATTR] == route_id(session.session_id, f"_quarantine/{session.session_id}")
    assert stamp["quarantine"] is True and stamp["num_episodes"] == 1
    assert stamp["discarded_episode_indices"] == [0]
    assert stamp["discarded_reasons"] == {"0": "tracker/pose: no motion for 2.00s (limit 1.0s, eps 1e-06)"}
    assert yaml.safe_load((folder / "config.yaml").read_text()) == yaml.safe_load(
        (session.session_path / "config.yaml").read_text()
    )


async def test_with_the_switch_off_the_same_take_is_kept_in_its_session_and_flagged(tmp_path, own):
    root = tmp_path / "out"
    service, session = await _open(make_config(root), own)
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.FLAGGED_BAD
    assert result.final_path == session.session_path / "episode_0" and result.quarantine_path is None
    assert not (root / "_quarantine").exists()
    attrs = zarr.open_group(str(result.final_path), mode="r").attrs
    assert attrs["bad_episode"] is True and attrs["quarantined"] is False
    manifest = _manifest(session.session_path)
    assert (manifest.storage_phase, manifest.finalization) == ("FINALIZED", "KEEP")


async def test_with_the_switch_on_a_healthy_take_is_kept_in_its_session_as_before(tmp_path, own):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    result = await record(service)
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    assert result.final_path == session.session_path / "episode_0" and not (root / "_quarantine").exists()
    assert zarr.open_group(str(result.final_path), mode="r").attrs["quarantined"] is False


async def test_with_the_switch_on_a_camera_rejection_is_still_removed_not_quarantined(tmp_path, own):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    result = await record(service, take_samples(camera_hole=1.0, frozen=True))
    assert result.disposition is Disposition.REJECTED and result.qc_decision is QcDecision.REJECTED_CAMERA
    assert not (root / "_quarantine").exists() and not (session.session_path / "episode_0.pending").exists()


async def test_two_quarantined_takes_of_a_session_share_its_folder_under_their_own_take_index(tmp_path, own):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    first = await record(service, take_samples(frozen=True))
    kept = await record(service)
    second = await record(service, take_samples(frozen=True))
    folder = root / "_quarantine" / session.session_id
    assert (first.quarantine_path, second.quarantine_path) == (folder / "episode_0", folder / "episode_2")
    assert kept.final_path == session.session_path / "episode_1"
    assert _attrs(folder)["discarded_episode_indices"] == [0, 2] and _attrs(folder)["num_episodes"] == 2


async def test_a_quarantined_take_takes_no_slot_in_a_routed_group(tmp_path, own):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True, routing=RoutingConfig()), own)
    bad = await record(service, take_samples(frozen=True))
    good = await record(service)
    assert bad.quarantine_path == root / "_quarantine" / session.session_id / "episode_0"
    assert _manifest(session.session_path, 0).assignment is None
    # The kept take gets the first slot of its group: the quarantined attempt left no gap in the numbering.
    assert good.disposition is Disposition.KEPT and good.output_index == 0
    assert good.final_path.parent.parent.name == "_unmatched" and good.final_path.name == "episode_0"


async def test_the_quarantine_folder_gets_the_sessions_preserved_calibration_files(tmp_path, own):
    asset = tmp_path / "head_camera_intrinsics.json"
    asset.write_text('{"fx": 1.0}')
    config = make_config(
        tmp_path / "out", quarantine=True, calibration_assets=(CalibrationAsset(asset.name, asset),)
    )
    service, session = await _open(config, own)
    result = await record(service, take_samples(frozen=True))
    assert (result.quarantine_path.parent / asset.name).read_text() == '{"fx": 1.0}'


async def test_the_quarantine_folder_is_given_all_of_the_sessions_files_or_none_of_them(
    tmp_path, own, monkeypatch
):
    """Two files that belong together, as the two of a glove calibration do: never one without the other."""
    left, right = tmp_path / "left.cal", tmp_path / "right.cal"
    left.write_bytes(b"left")
    right.write_bytes(b"right")
    assets = (CalibrationAsset(left.name, left), CalibrationAsset(right.name, right))
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True, calibration_assets=assets), own)
    folder = root / "_quarantine" / session.session_id
    real_copy = impl._copy_file_atomic

    def no_room_for_the_second(source, dest):
        if dest == folder / right.name:
            raise OSError("disk full")
        real_copy(source, dest)

    monkeypatch.setattr(impl, "_copy_file_atomic", no_room_for_the_second)
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    # The first file had been copied when the second failed: it was taken away again. The session's own two
    # stay, and the take waits where it was.
    assert not (folder / left.name).exists() and not (folder / right.name).exists()
    assert (session.session_path / left.name).read_bytes() == b"left"
    assert (session.session_path / right.name).read_bytes() == b"right"
    assert (session.session_path / "episode_0.pending").is_dir()
    # Finishing the take seeds the folder again, with both.
    monkeypatch.setattr(impl, "_copy_file_atomic", real_copy)
    recovered = await service.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.QUARANTINED
    assert ((folder / left.name).read_bytes(), (folder / right.name).read_bytes()) == (b"left", b"right")
    # A later take finds both in place and copies nothing.
    monkeypatch.setattr(impl, "_copy_file_atomic", lambda *_: pytest.fail("nothing is left to copy"))
    assert (await record(service, take_samples(frozen=True))).disposition is Disposition.QUARANTINED


async def test_a_failure_between_the_rename_and_the_checkpoint_recovers_to_the_same_place(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    real_write = impl.write_manifest

    def fail_the_quarantined_checkpoint(session_path, manifest):
        if manifest.storage_phase == "QUARANTINED":
            raise OSError("disk full")
        real_write(session_path, manifest)

    monkeypatch.setattr(impl, "write_manifest", fail_the_quarantined_checkpoint)
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    quarantined = root / "_quarantine" / session.session_id / "episode_0"
    # The rename happened; the durable record still says CHECKED with the quarantine intent.
    assert quarantined.is_dir() and not (session.session_path / "episode_0.pending").exists()
    assert (_manifest(session.session_path).storage_phase, _manifest(session.session_path).finalization) == (
        "CHECKED",
        "QUARANTINE",
    )
    (pending,) = service.pending_episodes()
    assert pending.recoverable and pending.storage_phase == "CHECKED"
    before = tree(quarantined)
    monkeypatch.setattr(impl, "write_manifest", real_write)
    recovered = await service.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.QUARANTINED and recovered.quarantine_path == quarantined
    assert tree(quarantined) == before  # found by identity: the data was not written again
    assert _manifest(session.session_path).storage_phase == "QUARANTINED"
    assert not (session.session_path / "episode_0").exists()


async def test_after_a_restart_the_renamed_take_is_recovered_by_identity_whatever_the_switch_says_now(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    real_write = impl.write_manifest

    def fail_the_quarantined_checkpoint(session_path, manifest):
        if manifest.storage_phase == "QUARANTINED":
            raise OSError("disk full")
        real_write(session_path, manifest)

    monkeypatch.setattr(impl, "write_manifest", fail_the_quarantined_checkpoint)
    result = await record(service, take_samples(frozen=True))
    await service.close()
    monkeypatch.setattr(impl, "write_manifest", real_write)
    # The station switched quarantine off in between: a checked take still finishes by its recorded intent.
    restarted = own(RecordingService(make_config(root)))
    await restarted.open_session(session.session_id)
    (pending,) = restarted.pending_episodes()
    assert pending.recoverable
    recovered = await restarted.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.QUARANTINED
    assert recovered.quarantine_path == root / "_quarantine" / session.session_id / "episode_0"


async def test_a_failure_before_the_rename_leaves_the_take_pending_and_recovery_quarantines_it(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    real_claim = impl.claim_quarantine_group

    def fail_the_claim(session_path, session_id):
        raise OSError("read-only file system")

    monkeypatch.setattr(impl, "claim_quarantine_group", fail_the_claim)
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    assert (session.session_path / "episode_0.pending").is_dir() and not (root / "_quarantine").exists()
    monkeypatch.setattr(impl, "claim_quarantine_group", real_claim)
    recovered = await service.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.QUARANTINED and recovered.quarantine_path.is_dir()


async def test_discard_never_deletes_quarantined_output(tmp_path, own, monkeypatch):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    real_write = impl.write_manifest

    def fail_the_quarantined_checkpoint(session_path, manifest):
        if manifest.storage_phase == "QUARANTINED":
            raise OSError("disk full")
        real_write(session_path, manifest)

    monkeypatch.setattr(impl, "write_manifest", fail_the_quarantined_checkpoint)
    result = await record(service, take_samples(frozen=True))
    monkeypatch.setattr(impl, "write_manifest", real_write)
    quarantined = root / "_quarantine" / session.session_id / "episode_0"
    before, episode_before = tree(root), tree(quarantined)
    # The take is listed as pending (its checkpoint is missing), but its data is already published.
    refused = await service.discard_pending(result.episode_id)
    assert refused.disposition is Disposition.RECOVERY_REQUIRED
    # Said as a refusal, with what to do instead: the take is saved, and a second discard would fare no better.
    assert refused.issues[-1] == "discard refused: the take is already in its final place; recover it to finish"
    removed, added, _modified = changed(before, tree(root))
    assert removed == set() and added == set() and quarantined.is_dir()
    # Once it is durably quarantined it is not pending at all, so there is nothing to discard.
    await service.recover_episode(result.episode_id)
    with pytest.raises(StateError, match="no pending episode"):
        await service.discard_pending(result.episode_id)
    assert episode_before and tree(quarantined) == episode_before


async def test_a_take_pending_with_the_quarantine_intent_can_still_be_discarded(tmp_path, own, monkeypatch):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    earlier = await record(service, take_samples(frozen=True))
    monkeypatch.setattr(native, "write_episode_attributes", lambda *_: (_ for _ in ()).throw(OSError("io error")))
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    before = tree(root)
    discarded = await service.discard_pending(result.episode_id)
    assert discarded.disposition is Disposition.DISCARDED
    removed, added, modified = changed(before, tree(root))
    pending = f"{session.session_id}/episode_1.pending/"
    assert removed and all(path.startswith(pending) for path in removed) and added == set()
    assert modified == {f"{session.session_id}/.recording/episode_1.json"}
    assert earlier.quarantine_path.is_dir()


def test_the_switch_is_part_of_the_full_digest_only_when_it_is_on():
    off, on = make_config(Path("out")), make_config(Path("out"), quarantine=True)
    assert impl._digest(off) == impl._digest(dataclasses.replace(off, quarantine=False))
    assert impl._digest(off) != impl._digest(on)
    # A checked take already recorded where it goes, so the switch is not part of what it must still match.
    assert impl._layout_digest(off) == impl._layout_digest(on)
    without_capture = make_config(Path("out"), capture=None)
    assert impl._digest(without_capture) == impl._layout_digest(off)


async def test_a_sealed_take_recorded_under_the_other_switch_setting_is_finished_by_the_switch_in_force(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service, session = await _open(make_config(root), own)
    # The capture check cannot run, so the take stays SEALED and is still to be judged.
    unreadable = dataclasses.replace(CAPTURE, pose_streams=(("tracker", "pose"),))
    monkeypatch.setattr(native, "check_capture_quality", lambda *_: (_ for _ in ()).throw(OSError("unreadable")))
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    await service.close()
    monkeypatch.undo()
    switched = own(RecordingService(make_config(root, quarantine=True, capture=unreadable)))
    await switched.open_session(session.session_id)
    (pending,) = switched.pending_episodes()
    assert pending.storage_phase == "SEALED" and pending.recoverable and pending.settings_changed
    recovered = await switched.recover_episode(result.episode_id)
    # Judged now, so by the policy and the switch in force now: the frozen take is set aside, and its record
    # names the policy that judged it and says that it is not the one the take was recorded under.
    assert recovered.disposition is Disposition.QUARANTINED and impl.JUDGED_LATER_NOTE in recovered.issues
    finished = _manifest(session.session_path)
    assert finished.capture_policy == json.loads(json.dumps(policy_to_dict(switched._config.qc.capture)))
    assert finished.config_digest == impl._digest(switched._config)
    assert _attrs(recovered.quarantine_path)["capture_qc_policy"] == finished.capture_policy


async def test_a_sealed_take_recorded_under_another_layout_is_still_refused(tmp_path, own, monkeypatch):
    root = tmp_path / "out"
    service, session = await _open(make_config(root), own)
    monkeypatch.setattr(native, "check_capture_quality", lambda *_: (_ for _ in ()).throw(OSError("unreadable")))
    result = await record(service, take_samples())
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    await service.close()
    monkeypatch.undo()
    other_layout = dataclasses.replace(make_config(root), qc=QcConfig(required_sources=()))
    again = own(RecordingService(other_layout))
    await again.open_session(session.session_id)
    (pending,) = again.pending_episodes()
    assert pending.storage_phase == "SEALED" and not pending.recoverable and not pending.settings_changed
    assert pending.issues == ("recorded with a different configuration",)
    with pytest.raises(StateError, match="different configuration"):
        await again.recover_episode(result.episode_id)
    assert _manifest(session.session_path).storage_phase == "SEALED"


# --- a quarantined take is never counted as valid ---------------------------------------------


async def test_the_folders_totals_list_the_take_before_its_record_says_quarantined(tmp_path, own, monkeypatch):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    folder = root / "_quarantine" / session.session_id
    seen = {}
    real_write = impl.write_manifest

    def at_the_quarantined_checkpoint(session_path, manifest):
        if manifest.storage_phase == "QUARANTINED":
            seen["discarded"] = _attrs(folder)["discarded_episode_indices"]
        real_write(session_path, manifest)

    monkeypatch.setattr(impl, "write_manifest", at_the_quarantined_checkpoint)
    assert (await record(service, take_samples(frozen=True))).disposition is Disposition.QUARANTINED
    assert seen["discarded"] == [0]


async def test_a_recorder_stopped_before_the_totals_leaves_the_take_pending_and_a_recovery_writes_them(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    folder = root / "_quarantine" / session.session_id

    class Stopped(BaseException):
        """Stands for the recorder's process dying: nothing after it runs."""

    def stop_here(group_dir):
        raise Stopped

    with monkeypatch.context() as patched:
        patched.setattr(impl, "refresh_group_totals", stop_here)
        with pytest.raises(Stopped):
            await record(service, take_samples(frozen=True))
    service._lock.release()  # what the system does when the process dies
    # The take is in the folder, the folder does not list it yet, and its record is still waiting.
    assert (folder / "episode_0").is_dir() and _attrs(folder)["discarded_episode_indices"] == []
    assert _manifest(session.session_path).storage_phase == "CHECKED"
    counted = count_trajectories(root, time.strftime("%Y-%m-%d"))[f"_quarantine/{session.session_id}"]
    assert (counted["valid"], counted["excluded"]) == (0, 1)  # never valid, even in this state
    restarted = own(RecordingService(make_config(root, quarantine=True)))
    await restarted.open_session(session.session_id)
    (pending,) = restarted.pending_episodes()
    recovered = await restarted.recover_episode(pending.episode_id)
    assert recovered.disposition is Disposition.QUARANTINED
    assert _attrs(folder)["discarded_episode_indices"] == [0] and _attrs(folder)["num_episodes"] == 1


async def test_totals_that_cannot_be_written_do_not_make_a_quarantined_take_count_as_valid(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    monkeypatch.setattr(impl, "refresh_group_totals", lambda group_dir: (_ for _ in ()).throw(OSError("io error")))
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.QUARANTINED
    assert any("group totals were not refreshed" in issue for issue in result.issues)
    assert _attrs(root / "_quarantine" / session.session_id)["discarded_episode_indices"] == []
    counted = count_trajectories(root, time.strftime("%Y-%m-%d"))[f"_quarantine/{session.session_id}"]
    assert (counted["total"], counted["valid"], counted["excluded"]) == (1, 0, 1)
