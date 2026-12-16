# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Where a quarantined take is published, the folder that holds it, and the guards on both.

Everything runs on real directories and real JSON metadata files; no filesystem call is substituted.
"""

import json
from pathlib import Path

import pytest

from egocap.recording.capture_qc import QcDecision, finalization_for
from egocap.recording.dataset_check import Outcome
from egocap.recording.episode_layout import (
    FINALIZATION_KEEP,
    FINALIZATION_QUARANTINE,
    FINALIZATION_REMOVE,
    FINALIZATION_RETAIN,
    MANIFEST_SCHEMA_VERSION,
    PHASES,
    QUARANTINE_DIR,
    READABLE_SCHEMA_VERSIONS,
    ROUTE_ATTR,
    EpisodeManifest,
    final_dir,
    finalize_episode_dir,
    locate_episode,
    quarantine_destination,
    quarantine_group,
    read_manifest,
    remove_owned_episode,
    route_id,
    scan_manifests,
    write_manifest,
)
from egocap.recording.route import claim_quarantine_group, refresh_group_totals
from egocap.studio.studio_path_names import sanitize_studio_dir_name

SESSION_ID = "session_1"


def _session(tmp_path: Path, session_id: str = SESSION_ID) -> Path:
    session = tmp_path / "out" / session_id
    (session / ".recording").mkdir(parents=True)
    return session


def _manifest(
    index: int = 0, *, session_id: str = SESSION_ID, phase: str = "CHECKED", **changes
) -> EpisodeManifest:
    manifest = EpisodeManifest(
        session_id=session_id,
        episode_id=f"{session_id}/episode_{index}",
        episode_index=index,
        config_digest="d",
        task="stack blocks",
        operator="op",
        sources=[],
        pending_path=f"episode_{index}.pending",
        final_path=f"episode_{index}",
        storage_phase=phase,
        quality={"outcome": "PASSED"},
        qc_decision="FLAGGED_BAD",
        finalization=FINALIZATION_QUARANTINE,
    )
    for name, value in changes.items():
        setattr(manifest, name, value)
    return manifest


def _pending(session: Path, manifest: EpisodeManifest) -> Path:
    pending = session / manifest.pending_path
    pending.mkdir()
    (pending / "zarr.json").write_text(json.dumps({"attributes": {"recording_episode_id": manifest.episode_id}}))
    (pending / "cam.mp4").write_bytes(b"frames")
    return pending


def _attrs(path: Path) -> dict:
    return json.loads((path / "zarr.json").read_text())["attributes"]


def _episode(group: Path, index: int, **attributes) -> Path:
    path = group / f"episode_{index}"
    path.mkdir(parents=True)
    (path / "zarr.json").write_text(json.dumps({"attributes": attributes, "zarr_format": 3, "node_type": "group"}))
    return path


# --- the finalization intent -----------------------------------------------------------------


def test_only_a_take_marked_bad_is_quarantined_and_only_where_the_switch_is_on():
    assert finalization_for(Outcome.PASSED, QcDecision.FLAGGED_BAD, True) == FINALIZATION_QUARANTINE
    assert finalization_for(Outcome.PASSED, QcDecision.FLAGGED_BAD, False) == FINALIZATION_KEEP
    assert finalization_for(Outcome.PASSED, QcDecision.FLAGGED_BAD) == FINALIZATION_KEEP
    for decision in (QcDecision.PASSED, QcDecision.SKIPPED, QcDecision.ERROR):
        assert finalization_for(Outcome.PASSED, decision, True) == FINALIZATION_KEEP


def test_the_switch_never_keeps_a_camera_rejection_or_moves_data_that_failed_integrity():
    assert finalization_for(Outcome.PASSED, QcDecision.REJECTED_CAMERA, True) == FINALIZATION_REMOVE
    for integrity in (Outcome.FAILED, Outcome.ERROR):
        for decision in QcDecision:
            assert finalization_for(integrity, decision, True) == FINALIZATION_RETAIN


# --- the manifest ----------------------------------------------------------------------------


def test_the_quarantined_phase_and_intent_are_part_of_the_current_manifest_schema(tmp_path):
    # The phase came with version 5 of the record; every version since holds it.
    assert MANIFEST_SCHEMA_VERSION >= 5 and MANIFEST_SCHEMA_VERSION in READABLE_SCHEMA_VERSIONS
    assert "QUARANTINED" in PHASES
    session = _session(tmp_path)
    write_manifest(session, _manifest(phase="QUARANTINED"))
    (stored,), problems = scan_manifests(session)
    assert problems == [] and stored.storage_phase == "QUARANTINED"
    assert stored.finalization == FINALIZATION_QUARANTINE and stored.schema_version == MANIFEST_SCHEMA_VERSION


def test_a_reader_of_the_previous_schema_would_refuse_the_record_rather_than_misread_it(tmp_path):
    session = _session(tmp_path)
    write_manifest(session, _manifest(phase="QUARANTINED"))
    path = session / ".recording" / "episode_0.json"
    data = json.loads(path.read_text())
    # What an older reader checks first, and does not know.
    assert data["schema_version"] == MANIFEST_SCHEMA_VERSION
    data["storage_phase"] = "SOMEWHERE_ELSE"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unsupported storage_phase"):
        read_manifest(path)


def test_older_manifests_are_still_read(tmp_path):
    session = _session(tmp_path)
    write_manifest(session, _manifest(phase="FINALIZED", finalization=FINALIZATION_KEEP, qc_decision="PASSED"))
    path = session / ".recording" / "episode_0.json"
    data = json.loads(path.read_text())
    data["schema_version"] = 4
    path.write_text(json.dumps(data))
    assert read_manifest(path).storage_phase == "FINALIZED"


# --- the path --------------------------------------------------------------------------------


def test_a_quarantined_take_lives_under_the_quarantine_folder_by_session_and_take_index(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest(3)
    assert quarantine_group(SESSION_ID) == "_quarantine/session_1"
    assert quarantine_destination(manifest) == "_quarantine/session_1/episode_3"
    assert final_dir(session, manifest) == (tmp_path / "out").resolve() / QUARANTINE_DIR / SESSION_ID / "episode_3"


def test_a_routed_slot_is_never_used_for_a_take_whose_intent_is_quarantine(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest(studio="Kitchen", assignment={"group": "Kitchen/2026-10-20-09-30-00", "slot": 0})
    assert final_dir(session, manifest).parent.parent.name == QUARANTINE_DIR


def test_the_path_is_built_from_the_session_and_the_index_never_from_other_manifest_data(tmp_path):
    session = _session(tmp_path)
    with pytest.raises(ValueError, match="not the canonical"):
        final_dir(session, _manifest(final_path="../../elsewhere"))
    with pytest.raises(ValueError, match="is not the session"):
        final_dir(session, _manifest(session_id="session_2"))
    with pytest.raises(ValueError, match="is not the session"):
        final_dir(session, _manifest(session_id="../outside"))


def test_a_symlinked_quarantine_root_session_folder_or_episode_is_refused(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "out" / QUARANTINE_DIR
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        final_dir(session, manifest)
    root.unlink()
    root.mkdir()
    (root / SESSION_ID).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        final_dir(session, manifest)
    (root / SESSION_ID).unlink()
    claim_quarantine_group(session, SESSION_ID)
    (root / SESSION_ID / "episode_0").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        final_dir(session, manifest)
    assert list(outside.iterdir()) == []


def test_a_folder_not_stamped_as_this_sessions_quarantine_is_refused(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    group = tmp_path / "out" / QUARANTINE_DIR / SESSION_ID
    _episode(group, 4, recording_episode_id="someone/episode_4")
    with pytest.raises(PermissionError, match="not the quarantine folder"):
        final_dir(session, manifest)  # it holds something and has no stamp at all
    (group / "zarr.json").write_text(json.dumps({"attributes": {ROUTE_ATTR: "session_2|_quarantine/session_2"}}))
    with pytest.raises(PermissionError, match="not the quarantine folder"):
        final_dir(session, manifest)
    (group / "zarr.json").write_text("not json")
    with pytest.raises(PermissionError):
        final_dir(session, manifest)


# --- publishing and recovery by identity -----------------------------------------------------


def test_a_take_is_renamed_into_quarantine_and_found_there_after_a_crash_before_its_checkpoint(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    group = claim_quarantine_group(session, SESSION_ID)
    _pending(session, manifest)
    assert locate_episode(session, manifest) == "pending"
    final = finalize_episode_dir(session, manifest)
    assert final == group.resolve() / "episode_0" and (final / "cam.mp4").read_bytes() == b"frames"
    assert not (session / manifest.pending_path).exists() and not (session / "episode_0").exists()
    # The rename happened and the QUARANTINED checkpoint did not: the manifest still says CHECKED.
    assert locate_episode(session, manifest) == "final"
    assert finalize_episode_dir(session, manifest) == final  # the repeat changes nothing


def test_a_quarantine_slot_held_by_another_take_is_a_collision_not_an_overwrite(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    group = claim_quarantine_group(session, SESSION_ID)
    _pending(session, manifest)
    other = _episode(group, 0, recording_episode_id="session_1/episode_9")
    with pytest.raises(FileExistsError, match="both"):
        finalize_episode_dir(session, manifest)
    (session / manifest.pending_path / "cam.mp4").unlink()
    (session / manifest.pending_path / "zarr.json").unlink()
    (session / manifest.pending_path).rmdir()
    with pytest.raises(FileExistsError, match="not owned"):
        locate_episode(session, manifest)
    assert _attrs(other) == {"recording_episode_id": "session_1/episode_9"}


@pytest.mark.parametrize("phase", ["CHECKED", "QUARANTINED"])
def test_removal_never_deletes_quarantined_output(tmp_path, phase):
    session = _session(tmp_path)
    manifest = _manifest()
    claim_quarantine_group(session, SESSION_ID)
    _pending(session, manifest)
    final = finalize_episode_dir(session, manifest)
    manifest.storage_phase = phase
    with pytest.raises(PermissionError, match="finalized output"):
        remove_owned_episode(session, manifest)
    assert (final / "cam.mp4").read_bytes() == b"frames"


def test_a_quarantined_manifest_refuses_removal_even_when_its_folder_was_taken_away(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest(phase="QUARANTINED")
    stray = _pending(session, manifest)  # a directory of the take's pending name that is not this take's to lose
    with pytest.raises(PermissionError, match="finalized output"):
        remove_owned_episode(session, manifest)
    assert (stray / "cam.mp4").exists()


def test_a_take_still_pending_with_the_quarantine_intent_can_be_discarded(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    group = claim_quarantine_group(session, SESSION_ID)
    earlier = _episode(group, 7, recording_episode_id="session_1/episode_7")
    _pending(session, manifest)
    remove_owned_episode(session, manifest)
    assert not (session / manifest.pending_path).exists()
    assert earlier.is_dir() and sorted(p.name for p in group.iterdir()) == ["episode_7", "zarr.json"]


# --- the folder ------------------------------------------------------------------------------


def test_the_quarantine_folder_is_created_once_and_stamped_as_this_sessions(tmp_path):
    session = _session(tmp_path)
    group = claim_quarantine_group(session, SESSION_ID)
    assert group == tmp_path / "out" / QUARANTINE_DIR / SESSION_ID
    stamp = _attrs(group)
    assert stamp[ROUTE_ATTR] == route_id(SESSION_ID, "_quarantine/session_1") and stamp["quarantine"] is True
    assert stamp["discarded_episode_indices"] == [] and stamp["discarded_reasons"] == {}
    before = (group / "zarr.json").read_bytes()
    assert claim_quarantine_group(session, SESSION_ID) == group
    assert (group / "zarr.json").read_bytes() == before


def test_each_session_has_its_own_quarantine_folder(tmp_path):
    first, second = _session(tmp_path), _session(tmp_path, "session_2")
    assert claim_quarantine_group(first, SESSION_ID) != claim_quarantine_group(second, "session_2")
    assert sorted(p.name for p in (tmp_path / "out" / QUARANTINE_DIR).iterdir()) == ["session_1", "session_2"]


def test_an_empty_folder_with_no_stamp_is_replaced_by_the_stamped_one(tmp_path):
    session = _session(tmp_path)
    (tmp_path / "out" / QUARANTINE_DIR / SESSION_ID).mkdir(parents=True)
    group = claim_quarantine_group(session, SESSION_ID)
    assert _attrs(group)[ROUTE_ATTR] == route_id(SESSION_ID, "_quarantine/session_1")
    assert sorted(p.name for p in group.iterdir()) == ["zarr.json"]


def test_a_folder_that_holds_something_without_this_sessions_stamp_is_never_adopted(tmp_path):
    session = _session(tmp_path)
    group = tmp_path / "out" / QUARANTINE_DIR / SESSION_ID
    _episode(group, 0, recording_episode_id="someone/episode_0")
    with pytest.raises(PermissionError, match="not the quarantine folder"):
        claim_quarantine_group(session, SESSION_ID)  # holds data, has no stamp
    assert not (session / ".recording" / "quarantine_claim").exists()
    (group / "zarr.json").write_text(json.dumps({"attributes": {ROUTE_ATTR: "session_2|_quarantine/session_2"}}))
    with pytest.raises(PermissionError, match="not the quarantine folder"):
        claim_quarantine_group(session, SESSION_ID)
    assert (group / "episode_0").is_dir()


def test_a_symlinked_quarantine_root_or_session_folder_is_refused_before_anything_is_written(tmp_path):
    session = _session(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "out" / QUARANTINE_DIR
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        claim_quarantine_group(session, SESSION_ID)
    root.unlink()
    root.mkdir()
    (root / SESSION_ID).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        claim_quarantine_group(session, SESSION_ID)
    assert list(outside.iterdir()) == []


def test_the_folders_totals_list_every_quarantined_episode_as_discarded_with_its_reasons(tmp_path):
    session = _session(tmp_path)
    group = claim_quarantine_group(session, SESSION_ID)
    _episode(group, 2, episode_duration=1800.0, episode_length=50, bad_episode=True, capture_qc_issues=["frozen"])
    _episode(group, 5, episode_duration=1800.0, bad_episode=True, capture_qc_issues=["gap", "short"])
    totals = refresh_group_totals(group)
    assert totals["num_episodes"] == 2 and totals["total_data_time_hours"] == 1.0
    assert totals["discarded_episode_indices"] == [2, 5]
    assert totals["discarded_reasons"] == {"2": "frozen", "5": "gap; short"}
    assert totals[ROUTE_ATTR] == route_id(SESSION_ID, "_quarantine/session_1") and totals["quarantine"] is True


@pytest.mark.parametrize("name", ["_quarantine", " _quarantine ", "__quarantine", "_quarantine_", "/_quarantine"])
def test_no_studio_name_becomes_the_quarantine_folder(name):
    # Routing publishes into the sanitized studio name; the quarantine folder must never be one.
    assert sanitize_studio_dir_name(name) != QUARANTINE_DIR
