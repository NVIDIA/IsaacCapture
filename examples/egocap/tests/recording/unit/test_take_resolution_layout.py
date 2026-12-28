# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""No take ends where it can be neither finished nor discarded, and no record acts outside its own session.

Each test builds the state a failure or an odd recording output leaves on real directories, then shows what the
layout rules allow: which take may be finished, which may be removed, and that a removal takes that take's own
pending directory and nothing else.
"""

import errno
import fcntl
import json
import logging
import os
import threading
import time
from pathlib import Path

import pytest

from egocap.recording import episode_layout, route
from egocap.recording.episode_layout import (
    FINALIZATION_KEEP,
    FINALIZATION_QUARANTINE,
    FINALIZATION_RETAIN,
    QUARANTINE_DIR,
    ROUTE_ATTR,
    EpisodeManifest,
    SessionHold,
    SessionLock,
    final_dir,
    finalize_episode_dir,
    locate_episode,
    read_manifest,
    remove_owned_episode,
    route_id,
    scan_manifests,
    write_manifest,
)
from egocap.recording.route import claim_quarantine_group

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


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` with its bytes, so two of these show exactly what an operation changed."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _attrs(path: Path) -> dict:
    return json.loads((path / "zarr.json").read_text())["attributes"]


# --- the quarantine folder never exists without its stamp ------------------------------------


def test_the_folder_appears_in_one_step_already_stamped(tmp_path, monkeypatch):
    session = _session(tmp_path)
    group = tmp_path / "out" / QUARANTINE_DIR / SESSION_ID
    seen = []
    real_rename = os.rename

    def watched_rename(source, target, *args, **kwargs):
        if Path(target) == group:
            # The instant before the folder appears, and what it is the instant after.
            seen.append(("before", group.exists()))
            real_rename(source, target, *args, **kwargs)
            seen.append(("after", _attrs(group)[ROUTE_ATTR]))
        else:
            real_rename(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "rename", watched_rename)
    claim_quarantine_group(session, SESSION_ID)
    assert seen == [("before", False), ("after", route_id(SESSION_ID, "_quarantine/session_1"))]
    assert not (session / ".recording" / route.QUARANTINE_CLAIM).exists()


@pytest.mark.parametrize("fails_at", ["mkdir", "stamp", "rename"])
def test_a_claim_that_fails_at_any_step_leaves_no_unstamped_folder_and_can_be_repeated(
    tmp_path, monkeypatch, fails_at
):
    session = _session(tmp_path)
    group = tmp_path / "out" / QUARANTINE_DIR / SESSION_ID
    staging = session / ".recording" / route.QUARANTINE_CLAIM
    with monkeypatch.context() as patched:
        if fails_at == "mkdir":
            real_mkdir = os.mkdir

            def mkdir(path, *args, **kwargs):
                if Path(path) == staging:
                    raise OSError(errno.ENOSPC, "no space left on device")
                real_mkdir(path, *args, **kwargs)

            patched.setattr(os, "mkdir", mkdir)
        elif fails_at == "stamp":

            def no_stamp(path, data):
                raise OSError(errno.ENOSPC, "no space left on device")

            patched.setattr(route, "write_json_atomic", no_stamp)
        else:

            def no_rename(source, target, *args, **kwargs):
                raise OSError(errno.EIO, "input/output error")

            patched.setattr(os, "rename", no_rename)
        with pytest.raises(OSError):
            claim_quarantine_group(session, SESSION_ID)
    # Whatever failed, the folder is not there half made: a take of this session can still be located.
    assert not group.exists()
    manifest = _manifest()
    _pending(session, manifest)
    assert locate_episode(session, manifest) == "pending"
    claimed = claim_quarantine_group(session, SESSION_ID)
    assert _attrs(claimed)[ROUTE_ATTR] == route_id(SESSION_ID, "_quarantine/session_1")
    assert finalize_episode_dir(session, manifest) == claimed / "episode_0"


def test_what_an_interrupted_claim_left_in_the_sidecar_is_cleared_and_nothing_else_there_is(tmp_path):
    session = _session(tmp_path)
    write_manifest(session, _manifest())
    staging = session / ".recording" / route.QUARANTINE_CLAIM
    staging.mkdir()
    (staging / "zarr.abc.tmp").write_text("half a stamp")
    before = _tree(session)
    claim_quarantine_group(session, SESSION_ID)
    after = _tree(session)
    assert set(before) - set(after) == {".recording/quarantine_claim/zarr.abc.tmp"}
    assert {name: after[name] for name in after} == {name: before[name] for name in after}
    assert not staging.exists()


def test_an_empty_unstamped_folder_counts_as_absent_so_the_take_is_neither_lost_nor_stuck(tmp_path):
    """What a claim interrupted between creating the folder and stamping it used to leave."""
    session = _session(tmp_path)
    manifest = _manifest()
    pending = _pending(session, manifest)
    group = tmp_path / "out" / QUARANTINE_DIR / SESSION_ID
    group.mkdir(parents=True)
    assert final_dir(session, manifest) == group / "episode_0"
    assert locate_episode(session, manifest) == "pending"
    # Recover: the claim replaces the empty folder and the take is renamed into it.
    assert claim_quarantine_group(session, SESSION_ID) == group
    assert finalize_episode_dir(session, manifest) == group / "episode_0" and not pending.exists()
    assert (group / "episode_0" / "cam.mp4").read_bytes() == b"frames"


def test_a_take_is_never_renamed_into_a_folder_that_was_not_claimed(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    pending = _pending(session, manifest)
    (tmp_path / "out" / QUARANTINE_DIR / SESSION_ID).mkdir(parents=True)
    with pytest.raises(PermissionError, match="has not been claimed"):
        finalize_episode_dir(session, manifest)
    assert (pending / "cam.mp4").read_bytes() == b"frames"


def test_a_folder_that_cannot_be_renamed_onto_for_another_reason_reports_that_reason(tmp_path):
    session = _session(tmp_path)
    root = tmp_path / "out" / QUARANTINE_DIR
    root.mkdir()
    (root / SESSION_ID).write_text("a file where the folder should be")
    with pytest.raises(NotADirectoryError):
        claim_quarantine_group(session, SESSION_ID)
    assert (root / SESSION_ID).read_text() == "a file where the folder should be"
    assert not (session / ".recording" / route.QUARANTINE_CLAIM).exists()


def test_a_discard_clears_what_an_interrupted_claim_left_and_nothing_else_in_the_sidecar(tmp_path):
    session = _session(tmp_path)
    write_manifest(session, _manifest())
    route.discard_quarantine_claim(session)  # nothing was left: nothing happens
    staging = session / ".recording" / route.QUARANTINE_CLAIM
    staging.mkdir()
    (staging / "zarr.json").write_text("{}")
    before = _tree(session)
    route.discard_quarantine_claim(session)
    after = _tree(session)
    assert set(before) - set(after) == {".recording/quarantine_claim/zarr.json"} and not staging.exists()
    assert {name: before[name] for name in after} == after


@pytest.mark.parametrize("put_there", ["a link to a directory", "a file"])
def test_a_discard_removes_nothing_through_a_link_or_a_file_under_the_claims_name(tmp_path, put_there):
    session = _session(tmp_path)
    write_manifest(session, _manifest())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "kept.bin").write_bytes(b"someone's data")
    staging = session / ".recording" / route.QUARANTINE_CLAIM
    if put_there == "a file":
        staging.write_text("not a claim")
    else:
        staging.symlink_to(elsewhere, target_is_directory=True)
    before = _tree(tmp_path)
    route.discard_quarantine_claim(session)
    # Whatever is under the name stays, and what a link names is never reached.
    assert _tree(tmp_path) == before and (elsewhere / "kept.bin").read_bytes() == b"someone's data"
    assert staging.is_symlink() or staging.is_file()


# --- a pending directory that is the take's own can always be discarded -----------------------


def _expect_only_the_pending_directory_removed(session: Path, manifest: EpisodeManifest) -> None:
    root = session.parent
    before = _tree(root)
    remove_owned_episode(session, manifest)
    after = _tree(root)
    assert set(before) - set(after) == {
        f"{SESSION_ID}/episode_0.pending/zarr.json",
        f"{SESSION_ID}/episode_0.pending/cam.mp4",
    }
    assert {name: before[name] for name in after} == after
    assert not (session / manifest.pending_path).exists()


def test_a_take_is_discarded_though_the_quarantine_folder_is_a_link(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    _pending(session, manifest)
    elsewhere = tmp_path / "other_disk"
    elsewhere.mkdir()
    (elsewhere / "kept.bin").write_bytes(b"someone else's")
    (tmp_path / "out" / QUARANTINE_DIR).symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        locate_episode(session, manifest)  # it cannot be finished there
    _expect_only_the_pending_directory_removed(session, manifest)
    assert (elsewhere / "kept.bin").read_bytes() == b"someone else's"


def test_a_take_is_discarded_though_the_quarantine_folder_is_a_file(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    _pending(session, manifest)
    (tmp_path / "out" / QUARANTINE_DIR).write_text("not a folder")
    _expect_only_the_pending_directory_removed(session, manifest)
    assert (tmp_path / "out" / QUARANTINE_DIR).read_text() == "not a folder"


def test_a_take_is_discarded_though_something_else_holds_its_place_in_quarantine(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    group = claim_quarantine_group(session, SESSION_ID)
    other = group / "episode_0"
    other.mkdir()
    (other / "zarr.json").write_text(json.dumps({"attributes": {"recording_episode_id": "someone/episode_0"}}))
    _pending(session, manifest)
    with pytest.raises(FileExistsError, match="refusing to choose"):
        locate_episode(session, manifest)  # recover never overwrites what is there
    _expect_only_the_pending_directory_removed(session, manifest)
    assert _attrs(other) == {"recording_episode_id": "someone/episode_0"}


def test_a_take_is_discarded_though_its_quarantine_folder_is_stamped_for_another_session(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    _pending(session, manifest)
    group = tmp_path / "out" / QUARANTINE_DIR / SESSION_ID
    group.mkdir(parents=True)
    (group / "zarr.json").write_text(json.dumps({"attributes": {ROUTE_ATTR: "session_2|_quarantine/session_2"}}))
    with pytest.raises(PermissionError, match="not the quarantine folder"):
        locate_episode(session, manifest)
    _expect_only_the_pending_directory_removed(session, manifest)


def test_a_pending_directory_that_is_not_the_takes_own_is_still_never_removed(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    stray = session / manifest.pending_path
    stray.mkdir()
    (stray / "zarr.json").write_text(json.dumps({"attributes": {"recording_episode_id": "session_1/episode_9"}}))
    (stray / "cam.mp4").write_bytes(b"another take's frames")
    (tmp_path / "out" / QUARANTINE_DIR).write_text("not a folder")
    with pytest.raises(PermissionError, match="not owned"):
        remove_owned_episode(session, manifest)
    assert (stray / "cam.mp4").read_bytes() == b"another take's frames"


def test_with_no_pending_directory_a_take_already_in_its_final_place_is_refused_not_marked_gone(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest()
    claim_quarantine_group(session, SESSION_ID)
    _pending(session, manifest)
    final = finalize_episode_dir(session, manifest)
    # Said as what it is, so that a caller can tell the operator the take is saved and not "try again".
    with pytest.raises(episode_layout.AlreadyPublished, match="finalized output"):
        remove_owned_episode(session, manifest)  # still CHECKED: the rename happened, its checkpoint did not
    with pytest.raises(episode_layout.AlreadyPublished):
        episode_layout.discardable_pending(session, _manifest(phase="QUARANTINED"))
    assert (final / "cam.mp4").read_bytes() == b"frames"
    remove_owned_episode(session, _manifest(1))  # nothing pending and nothing published: nothing to do


# --- the quarantine location is judged before a take needs it ---------------------------------


def test_a_quarantine_location_that_is_absent_or_a_plain_folder_is_no_problem(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    assert episode_layout.quarantine_location_problem(out) is None
    (out / QUARANTINE_DIR).mkdir()
    assert episode_layout.quarantine_location_problem(out) is None
    assert episode_layout.quarantine_location_problem(out, SESSION_ID) is None
    (out / QUARANTINE_DIR / SESSION_ID).mkdir()
    assert episode_layout.quarantine_location_problem(out, SESSION_ID) is None


def test_a_quarantine_location_that_is_a_link_or_a_file_is_named_without_any_directory(tmp_path):
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    out.mkdir()
    elsewhere.mkdir()
    (out / QUARANTINE_DIR).symlink_to(elsewhere, target_is_directory=True)
    assert episode_layout.quarantine_location_problem(out) == "is a link"
    (out / QUARANTINE_DIR).unlink()
    (out / QUARANTINE_DIR).write_text("x")
    assert episode_layout.quarantine_location_problem(out) == "is not a directory"
    (out / QUARANTINE_DIR).unlink()
    (out / QUARANTINE_DIR).mkdir()
    (out / QUARANTINE_DIR / SESSION_ID).symlink_to(elsewhere, target_is_directory=True)
    assert episode_layout.quarantine_location_problem(out) is None  # the session's folder is asked for by name
    assert episode_layout.quarantine_location_problem(out, SESSION_ID) == "is a link"


def test_a_quarantine_location_on_another_file_system_is_a_problem(tmp_path, monkeypatch):
    out = tmp_path / "out"
    (out / QUARANTINE_DIR).mkdir(parents=True)
    # Another file system cannot be mounted in a test, so the device the system reports is substituted.
    monkeypatch.setattr(episode_layout, "_device", lambda path: 7 if path.name == QUARANTINE_DIR else 1)
    assert episode_layout.quarantine_location_problem(out) == "is on another file system"


def test_the_device_of_a_folder_is_the_one_the_system_reports(tmp_path):
    assert episode_layout._device(tmp_path) == os.stat(tmp_path).st_dev


# --- a discard records its intent before it deletes -------------------------------------------


def test_older_records_have_no_discard_intent(tmp_path):
    session = _session(tmp_path)
    write_manifest(session, _manifest())
    path = session / ".recording" / "episode_0.json"
    data = json.loads(path.read_text())
    assert data["discard_requested"] is False
    del data["discard_requested"]
    path.write_text(json.dumps(data))
    assert read_manifest(path).discard_requested is False


@pytest.mark.parametrize(
    ("phase", "finalization"),
    [
        ("SEALED", None),
        ("CHECKED", FINALIZATION_KEEP),
        ("CHECKED", FINALIZATION_QUARANTINE),
        ("REJECTED", FINALIZATION_RETAIN),
    ],
)
def test_the_emptied_directory_of_a_take_being_discarded_is_still_its_own(tmp_path, phase, finalization):
    """What a discard leaves when it stops between deleting the ownership stamp and removing the directory."""
    session = _session(tmp_path)
    manifest = _manifest(
        phase=phase, finalization=finalization, quality=None if phase == "SEALED" else {"outcome": "PASSED"}
    )
    emptied = session / manifest.pending_path
    emptied.mkdir()
    with pytest.raises(PermissionError, match="not owned"):
        remove_owned_episode(session, manifest)  # no intent on record: an empty directory proves nothing
    manifest.discard_requested = True
    remove_owned_episode(session, manifest)
    assert not emptied.exists()


def test_the_discard_intent_does_not_make_a_directory_with_content_the_takes_own(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest(discard_requested=True)
    foreign = session / manifest.pending_path
    foreign.mkdir()
    (foreign / "cam.mp4").write_bytes(b"unstamped frames")
    with pytest.raises(PermissionError, match="not owned"):
        remove_owned_episode(session, manifest)
    with pytest.raises(PermissionError, match="not owned"):
        locate_episode(session, manifest)
    assert (foreign / "cam.mp4").read_bytes() == b"unstamped frames"


def test_a_take_being_discarded_is_located_by_its_emptied_directory(tmp_path):
    session = _session(tmp_path)
    manifest = _manifest(phase="SEALED", finalization=None, quality=None, discard_requested=True)
    (session / manifest.pending_path).mkdir()
    assert locate_episode(session, manifest) == "pending"


# --- a record acts only in the session it was written for -------------------------------------


def test_records_of_a_copied_session_directory_are_reported_and_not_returned(tmp_path):
    session = _session(tmp_path)
    write_manifest(session, _manifest(0, phase="WRITING", quality=None, finalization=None))
    write_manifest(session, _manifest(1))
    copy = tmp_path / "out" / "session_1_copy"
    (copy / ".recording").mkdir(parents=True)
    for name in ("episode_0.json", "episode_1.json"):
        (copy / ".recording" / name).write_bytes((session / ".recording" / name).read_bytes())
    own, no_problems = scan_manifests(session)
    assert [m.episode_index for m in own] == [0, 1] and no_problems == []
    found, problems = scan_manifests(copy)
    assert found == []
    assert problems == [
        "episode_0.json: written for another session; this session directory was copied or renamed",
        "episode_1.json: written for another session; this session directory was copied or renamed",
    ]
    scan = episode_layout.scan_session(copy)
    assert [m.episode_id for m in scan.misplaced] == ["session_1/episode_0", "session_1/episode_1"]
    assert scan.manifests == () and list(scan.problems) == problems


def test_a_diagnostic_names_the_file_and_never_the_directory_it_is_in(tmp_path, monkeypatch):
    session = _session(tmp_path)
    write_manifest(session, _manifest(0))
    sidecar = session / ".recording"
    data = json.loads((sidecar / "episode_0.json").read_text())
    (sidecar / "episode_1.json").write_text(json.dumps({**data, "schema_version": 99}))
    (sidecar / "episode_2.json").write_text("{ not json")
    (sidecar / "episode_3.json").write_text(json.dumps({**data, "episode_index": 3, "surprise": 1}))
    (sidecar / "episode_4.json").write_text("[]")
    (sidecar / "episode_5.json").write_text(json.dumps(data))
    real_read = Path.read_text

    def read_text(self, *args, **kwargs):
        if self.name == "episode_5.json":
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    older = {**data, "episode_index": 6, "pending_path": "episode_6.pending", "final_path": "episode_6"}
    del older["finalization"]
    (sidecar / "episode_6.json").write_text(json.dumps({**older, "schema_version": 2, "quality": "oops"}))
    found, problems = scan_manifests(session)
    assert [m.episode_index for m in found] == [0]
    # What this code decided about a record is said in its own words; what a parser, the interpreter or the
    # system said about a file that is no record is not repeated.
    assert problems == [
        "episode_1.json: unsupported manifest schema_version 99",
        "episode_2.json: not a take record",
        "episode_3.json: not a take record",
        "episode_4.json: not a take record",
        "episode_5.json: the file cannot be read",
        "episode_6.json: schema 2 record's check results are missing or damaged",
    ]
    said = " ".join(problems)
    assert str(tmp_path) not in said
    for theirs in ("Error", "__init__", "line 1", "object has no attribute", "Expecting", "Errno", "KeyError"):
        assert theirs not in said


def test_a_session_whose_config_cannot_be_read_is_told_apart_from_one_that_names_no_station(tmp_path):
    session = _session(tmp_path)
    # Not there yet (a session has its sidecar before its config), or there and not readable as YAML.
    assert episode_layout.frozen_station(session) == (False, None)
    config = session / "config.yaml"
    config.write_text(": :\n  - [")
    assert episode_layout.frozen_station(session) == (False, None)
    config.write_text("meta:\n  egocap_station_name: Bench A\n")
    assert episode_layout.frozen_station(session) == (True, "Bench A")
    # Read, and it names no station: that is a fact about the session, not a failed read.
    for unnamed in (
        "meta: {}\n",
        "meta:\n  egocap_station_name: ''\n",
        "meta:\n  egocap_station_name: 4\n",
        "- a\n",
    ):
        config.write_text(unnamed)
        assert episode_layout.frozen_station(session) == (True, None)


# --- telling a recorder that holds a session from a reader that only looks ---------------------


def test_a_session_nobody_holds_is_free_and_one_a_recorder_holds_is_not(tmp_path):
    session = _session(tmp_path)
    assert episode_layout.session_lock_is_free(session)  # never opened: there is no lock file, and none is made
    assert not (session / ".recording" / "session.lock").exists()
    lock = SessionLock(session)
    assert not episode_layout.session_lock_is_free(session)
    lock.release()
    assert episode_layout.session_lock_is_free(session)
    SessionLock(session).release()  # the probe kept nothing


def _put_under_the_lock_name(session, kind: str) -> None:
    """Put something that is no file of the session's own where its lock file would be."""
    place = session / ".recording" / "session.lock"
    if kind == "link":
        elsewhere = session.parent / "elsewhere.lock"
        elsewhere.write_bytes(b"another session's beat")
        place.symlink_to(elsewhere)
    elif kind == "folder":
        place.mkdir()
    else:
        os.mkfifo(place)


@pytest.mark.parametrize("kind", ["link", "folder", "pipe"])
def test_a_look_at_a_lock_that_is_no_file_of_the_sessions_own_does_not_wait_and_reads_nothing(tmp_path, kind):
    session = _session(tmp_path)
    _put_under_the_lock_name(session, kind)
    # A pipe with no writer would hold a plain open for ever, and a link would be read where it leads.
    assert episode_layout.session_beat(session) is None
    assert episode_layout.session_lock_is_free(session)


@pytest.mark.parametrize("kind", ["link", "folder", "pipe", "second name"])
def test_a_recorder_does_not_hold_a_session_through_a_lock_that_is_no_file_of_its_own(tmp_path, kind):
    # What a look takes for no lock, a recorder must not hold: the two would disagree about the session.
    session = _session(tmp_path)
    place = session / ".recording" / "session.lock"
    if kind == "second name":
        elsewhere = session.parent / "elsewhere.lock"
        elsewhere.write_bytes(b"another session's beat")
        os.link(elsewhere, place)
    else:
        _put_under_the_lock_name(session, kind)
    with pytest.raises(episode_layout.LockFileNotPlain, match="not an ordinary file"):
        SessionLock(session)
    # Nothing was written through it, no beat was started, and a look still finds nobody.
    if kind in ("link", "second name"):
        assert (session.parent / "elsewhere.lock").read_bytes() == b"another session's beat"
    if kind != "second name":
        assert episode_layout.session_beat(session) is None and episode_layout.session_lock_is_free(session)
    assert not [thread for thread in threading.enumerate() if thread.name == "session-beat"]


def test_a_session_folder_reached_through_a_link_is_held_and_seen_held_like_any_other(tmp_path):
    session = _session(tmp_path)
    (tmp_path / "linked_output").symlink_to(session.parent, target_is_directory=True)
    through_the_link = tmp_path / "linked_output" / session.name
    lock = SessionLock(through_the_link)
    try:
        # Only the lock file must be the session's own: a folder above it may be a link, from either side.
        for way in (session, through_the_link):
            assert episode_layout.session_beat(way) is not None
            assert not episode_layout.session_lock_is_free(way)
        with pytest.raises(BlockingIOError):
            SessionLock(session)
    finally:
        lock.release()
    assert episode_layout.session_lock_is_free(through_the_link)


def test_a_lock_file_the_recorder_cannot_open_fails_as_the_system_said(tmp_path, monkeypatch):
    session = _session(tmp_path)

    def denied(path, flags, *args, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(episode_layout.os, "open", denied)
    with pytest.raises(PermissionError) as raised:
        SessionLock(session)
    assert not isinstance(raised.value, episode_layout.LockFileNotPlain)


def test_a_look_at_a_lock_file_that_cannot_be_reached_says_why(tmp_path):
    session = _session(tmp_path)
    (session / ".recording").rmdir()
    (session / ".recording").write_text("not a folder")
    with pytest.raises(NotADirectoryError):
        episode_layout.session_beat(session)
    with pytest.raises(NotADirectoryError):
        episode_layout.session_lock_is_free(session)


# --- the beat: a session that is open says so wherever its directory can be seen ---------------


def _wait_for(condition, seconds: float = 5.0) -> bool:
    """Whether ``condition`` came true within ``seconds``, asked every few milliseconds."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


def test_a_session_that_is_held_changes_its_beat_and_one_that_was_released_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 0.02)
    session = _session(tmp_path)
    assert episode_layout.session_beat(session) is None  # nobody ever opened it
    lock = SessionLock(session)
    first = episode_layout.session_beat(session)
    assert first is not None and first[0]  # the first beat is written at once
    # It keeps changing for as long as the session is held, whatever else the holder does.
    assert _wait_for(lambda: episode_layout.session_beat(session) != first)
    second = episode_layout.session_beat(session)
    assert _wait_for(lambda: episode_layout.session_beat(session) != second)
    lock.release()
    last = episode_layout.session_beat(session)
    time.sleep(0.2)  # ten beat periods
    assert episode_layout.session_beat(session) == last
    lock.release()  # twice is harmless


def test_a_release_writes_a_last_beat_so_the_lock_it_leaves_is_one_the_holding_never_showed(tmp_path, monkeypatch):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 3600.0)  # only the beat written at once
    session = _session(tmp_path)
    lock = SessionLock(session)
    held = episode_layout.session_beat(session)[0]
    lock.release()
    left = episode_layout.session_beat(session)[0]
    # The same holder's token and the next count: a copy taken at any moment of the holding, however short it
    # was, differs from the session as the holder left it.
    assert held.split() == [left.split()[0], b"1"] and left.split()[1] == b"2"
    # Released all the same: another recorder takes the session at once.
    SessionLock(session).release()
    after_another = episode_layout.session_beat(session)[0]
    lock.release()  # twice is harmless, and writes nothing more
    assert episode_layout.session_beat(session)[0] == after_another


def test_a_last_beat_that_cannot_be_written_is_logged_and_the_lock_is_released_all_the_same(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 3600.0)
    session = _session(tmp_path)
    lock = SessionLock(session)
    held = episode_layout.session_beat(session)

    def utime(target, *args, **kwargs):
        raise OSError(errno.EIO, "input/output error")

    monkeypatch.setattr(episode_layout.os, "utime", utime)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.episode_layout"):
        lock.release()
    assert [record.getMessage() for record in caplog.records] == [
        "the session's last beat could not be written; the lock is released all the same"
    ]
    monkeypatch.undo()
    # Nothing keeps the session: its beat thread has ended and another recorder takes it.
    assert not _beating(session)
    assert episode_layout.session_beat(session)[0].split()[0] == held[0].split()[0]
    SessionLock(session).release()


def test_what_a_recorder_left_in_the_lock_file_is_read_without_following_a_link_and_an_empty_file_says_nothing(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 3600.0)
    session = _session(tmp_path)
    lock_file = session / episode_layout.MANIFEST_DIR / episode_layout.SESSION_LOCK_FILE
    # Nobody ever opened it: there is no lock file to say anything.
    assert episode_layout.session_lock_value(session) is None
    SessionLock(session).release()
    left = episode_layout.session_lock_value(session)
    # The recorder's token and count, as a look at the beat reads them, without the file's time.
    assert left == episode_layout.session_beat(session)[0] and left.split()[1] == b"2"
    # What a recorder that wrote no beat left: the same in every such session, so no value at all.
    lock_file.write_bytes(b"")
    assert episode_layout.session_lock_value(session) is None
    # A link in the lock file's place is not followed, wherever it leads, and neither is it by a look at the beat.
    elsewhere = tmp_path / "elsewhere.lock"
    elsewhere.write_bytes(left)
    lock_file.unlink()
    lock_file.symlink_to(elsewhere)
    assert episode_layout.session_lock_value(session) is None
    assert episode_layout.session_beat(session) is None
    # Neither a folder nor a pipe under the name is a recorder's word, and a pipe nobody writes to is not
    # waited on: the look runs in a thread so that a wait would fail this test and not hang it.
    for stand_in in (os.mkdir, os.mkfifo):
        lock_file.unlink()
        stand_in(lock_file)
        found: list[bytes | None] = []
        look = threading.Thread(
            target=lambda: found.append(episode_layout.session_lock_value(session)), daemon=True
        )
        look.start()
        look.join(5.0)
        assert found == [None], stand_in.__name__
        (os.rmdir if stand_in is os.mkdir else os.unlink)(lock_file)
        lock_file.write_bytes(b"")
    # Anything else that keeps the file from being read is the caller's to hear of.
    lock_file.unlink()
    (session / episode_layout.MANIFEST_DIR).rename(tmp_path / "moved-aside")
    (session / episode_layout.MANIFEST_DIR).write_text("no directory")
    with pytest.raises(NotADirectoryError):
        episode_layout.session_lock_value(session)


def test_a_new_holder_never_writes_a_beat_an_earlier_holder_wrote(tmp_path, monkeypatch):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 3600.0)  # only the beat written at once
    session = _session(tmp_path)
    seen = set()
    for _ in range(5):
        lock = SessionLock(session)
        seen.add(episode_layout.session_beat(session)[0])
        lock.release()
    assert len(seen) == 5


def test_a_recorder_that_is_turned_away_leaves_the_holders_beat_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 3600.0)
    monkeypatch.setattr(episode_layout.time, "sleep", lambda seconds: None)
    session = _session(tmp_path)
    holder = SessionLock(session)
    before = episode_layout.session_beat(session)
    with pytest.raises(BlockingIOError):
        SessionLock(session)
    assert episode_layout.session_beat(session) == before
    holder.release()


def test_a_beat_that_cannot_be_written_is_skipped_and_the_next_one_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 0.02)
    session = _session(tmp_path)
    real_utime, failures = os.utime, []

    def utime(target, *args, **kwargs):
        if len(failures) < 3:
            failures.append(target)
            raise OSError(errno.EIO, "input/output error")
        return real_utime(target, *args, **kwargs)

    lock = SessionLock(session)
    monkeypatch.setattr(episode_layout.os, "utime", utime)
    assert _wait_for(lambda: len(failures) == 3)
    after_failures = episode_layout.session_beat(session)
    assert _wait_for(lambda: episode_layout.session_beat(session) != after_failures)
    lock.release()
    lock.beat()  # after the release there is nothing to write to, and nothing is raised


def _beating(session: Path) -> list[threading.Thread]:
    """The threads that beat right now; a test holds one session at a time."""
    return [thread for thread in threading.enumerate() if thread.name == "session-beat" and thread.is_alive()]


def test_a_beat_that_fails_with_anything_at_all_is_logged_once_and_the_thread_goes_on_beating(
    tmp_path, monkeypatch, caplog
):
    """Not an operating-system error: nothing a beat can raise may end the thread that beats."""
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 0.02)
    monkeypatch.setattr(episode_layout, "BEAT_WATCH_SECONDS", 0.3)
    session = _session(tmp_path)
    real_beat, failures, broken = SessionLock.beat, [], threading.Event()

    def beat(lock):
        if broken.is_set():
            failures.append(lock)
            raise RuntimeError("nothing a beat expects")
        real_beat(lock)

    lock = SessionLock(session)
    assert len(_beating(session)) == 1 and lock.silence() is None and lock.stalls == 0
    monkeypatch.setattr(SessionLock, "beat", beat)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.episode_layout"):
        broken.set()
        assert _wait_for(lambda: len(failures) >= 5)
        assert len(_beating(session)) == 1  # five failures on, the same thread is still trying
        # The holder knows its beat has been missing for as long as a reader watches.
        assert _wait_for(lambda: lock.silence() is not None) and lock.silence() >= 0.3
        stopped_at = episode_layout.session_beat(session)
        broken.clear()
        assert _wait_for(lambda: episode_layout.session_beat(session) != stopped_at)
        assert _wait_for(lambda: lock.silence() is None)
        # The beat that got through came a watch time after the one before it: one stall.
        assert lock.stalls == 1
        said = [record for record in caplog.records if "beat could not be written" in record.getMessage()]
        assert len(said) == 1 and said[0].exc_info is not None  # once, with what was raised
        # A failure that begins after a beat got through is said again.
        so_far = len(failures)
        broken.set()
        assert _wait_for(lambda: len(failures) > so_far + 2)
        said = [record for record in caplog.records if "beat could not be written" in record.getMessage()]
        assert len(said) == 2
    broken.clear()
    lock.release()
    assert _wait_for(lambda: _beating(session) == [])


def test_a_beat_that_hangs_in_its_write_is_known_to_the_holder_while_it_hangs(tmp_path, monkeypatch):
    """A stalled disk: one beat's write does not return for a while. Nothing else of the holder waits for it."""
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 0.02)
    monkeypatch.setattr(episode_layout, "BEAT_WATCH_SECONDS", 0.3)
    session = _session(tmp_path)
    real_utime, hanging, let_go = os.utime, threading.Event(), threading.Event()

    def utime(target, *args, **kwargs):
        if not let_go.is_set():
            hanging.set()
            let_go.wait(5.0)
        return real_utime(target, *args, **kwargs)

    lock = SessionLock(session)
    monkeypatch.setattr(episode_layout.os, "utime", utime)
    assert hanging.wait(2.0)
    # Asked from another thread while the beat is stuck: answered at once, with a time that grows.
    assert _wait_for(lambda: lock.silence() is not None)
    first = lock.silence()
    time.sleep(0.05)
    assert lock.silence() > first and lock.stalls == 0
    let_go.set()
    assert _wait_for(lambda: lock.silence() is None)
    assert lock.stalls == 1  # the late beat is counted once it is written
    lock.release()


def test_a_look_at_the_beat_reads_no_clock(tmp_path, monkeypatch):
    """The value is compared with an earlier look, never with the time: stamps in the future change nothing."""
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 3600.0)
    session = _session(tmp_path)
    lock = SessionLock(session)
    lock.release()
    ahead = time.time() + 3600
    os.utime(session / ".recording" / "session.lock", (ahead, ahead))
    first = episode_layout.session_beat(session)
    assert episode_layout.session_beat(session) == first


def test_a_recorder_is_not_turned_away_by_a_reader_that_held_the_lock_for_an_instant(tmp_path, monkeypatch):
    session = _session(tmp_path)
    probe = open(session / ".recording" / "session.lock", "w")  # noqa: SIM115 - released inside the wait below
    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    waited = []

    def the_probe_lets_go(seconds):
        waited.append(seconds)
        fcntl.flock(probe, fcntl.LOCK_UN)
        probe.close()

    monkeypatch.setattr(episode_layout.time, "sleep", the_probe_lets_go)
    lock = SessionLock(session)
    assert waited == [episode_layout._PROBE_GRACE_SECONDS]
    lock.release()


def test_a_recorder_is_still_turned_away_by_another_recorder_that_keeps_the_lock(tmp_path, monkeypatch):
    session = _session(tmp_path)
    owner = SessionLock(session)
    monkeypatch.setattr(episode_layout.time, "sleep", lambda seconds: None)
    with pytest.raises(BlockingIOError):
        SessionLock(session)
    owner.release()


# --- a writer that is not a recorder holds a closed session without a beat ----------------------


def test_a_hold_keeps_recorders_out_and_leaves_the_last_recorders_beat_as_it_was(tmp_path, monkeypatch):
    monkeypatch.setattr(episode_layout.time, "sleep", lambda seconds: None)
    session = _session(tmp_path)
    recorder = SessionLock(session)
    recorder.release()
    lock_file = session / ".recording" / "session.lock"
    left, written = lock_file.read_bytes(), lock_file.stat().st_mtime_ns
    assert episode_layout.session_has_lock_file(session)
    hold = SessionHold(session)
    # No recorder opens the session meanwhile, and a reader's probe finds it taken.
    with pytest.raises(BlockingIOError):
        SessionLock(session)
    assert not episode_layout.session_lock_is_free(session)
    # Nothing was written: no beat of the hold's own, and the refused recorder wrote none either.
    assert _beating(session) == []
    assert episode_layout.session_beat(session) == (left, written)
    hold.release()
    hold.release()  # a second release is nothing
    assert episode_layout.session_lock_is_free(session)
    assert (lock_file.read_bytes(), lock_file.stat().st_mtime_ns) == (left, written)
    again = SessionLock(session)
    again.release()


def test_a_hold_is_refused_while_a_recorder_has_the_session_and_does_not_touch_its_beat(tmp_path, monkeypatch):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 3600.0)
    monkeypatch.setattr(episode_layout.time, "sleep", lambda seconds: None)
    session = _session(tmp_path)
    recorder = SessionLock(session)
    beat = episode_layout.session_beat(session)
    with pytest.raises(BlockingIOError):
        SessionHold(session)
    assert episode_layout.session_beat(session) == beat
    recorder.release()


def test_a_hold_is_not_turned_away_by_a_reader_that_held_the_lock_for_an_instant(tmp_path, monkeypatch):
    session = _session(tmp_path)
    SessionLock(session).release()
    probe = open(session / ".recording" / "session.lock")  # noqa: SIM115 - released inside the wait below
    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    waited = []

    def the_probe_lets_go(seconds):
        waited.append(seconds)
        fcntl.flock(probe, fcntl.LOCK_UN)
        probe.close()

    monkeypatch.setattr(episode_layout.time, "sleep", the_probe_lets_go)
    hold = SessionHold(session)
    assert waited == [episode_layout._PROBE_GRACE_SECONDS]
    hold.release()


def test_a_session_no_recorder_ever_opened_has_no_lock_to_hold_and_none_is_made(tmp_path):
    session = _session(tmp_path)
    assert not episode_layout.session_has_lock_file(session)
    with pytest.raises(FileNotFoundError):
        SessionHold(session)
    assert list((session / ".recording").iterdir()) == []
    # A session that is gone, or whose sidecar is no directory, has none either.
    assert not episode_layout.session_has_lock_file(tmp_path / "out" / "gone")
    (tmp_path / "out" / "flat").mkdir()
    (tmp_path / "out" / "flat" / ".recording").write_text("not a directory")
    assert not episode_layout.session_has_lock_file(tmp_path / "out" / "flat")


@pytest.mark.parametrize("shape", ["a link out", "a second name", "a folder", "a pipe"])
def test_a_lock_file_that_is_no_ordinary_file_is_refused_and_nothing_is_done_through_it(tmp_path, shape):
    session = _session(tmp_path)
    lock_file = session / ".recording" / "session.lock"
    outside = tmp_path / "outside.txt"
    outside.write_text("kept")
    if shape == "a link out":
        lock_file.symlink_to(outside)
    elif shape == "a second name":
        os.link(outside, lock_file)
    elif shape == "a folder":
        lock_file.mkdir()
    else:
        os.mkfifo(lock_file)
    with pytest.raises(episode_layout.LockFileNotPlain):
        episode_layout.session_has_lock_file(session)
    with pytest.raises(episode_layout.LockFileNotPlain):
        SessionHold(session)
    assert outside.read_text() == "kept"


def test_a_lock_file_that_cannot_be_opened_fails_as_the_system_said(tmp_path, monkeypatch):
    session = _session(tmp_path)
    SessionLock(session).release()

    def denied(path, flags, *args, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(episode_layout.os, "open", denied)
    with pytest.raises(PermissionError) as raised:
        SessionHold(session)
    assert not isinstance(raised.value, episode_layout.LockFileNotPlain)


# --- a failed write is given the name of the file it was writing -------------------------------


def _no_room(*_args, **_kwargs):
    """What the system raises when a write or a sync finds the disk full: an error that names no file."""
    raise OSError(errno.ENOSPC, "No space left on device")


@pytest.mark.parametrize("write", [episode_layout.write_json_atomic, episode_layout.write_yaml_atomic])
def test_a_record_that_cannot_be_synced_names_the_record_and_leaves_no_temporary_file(
    tmp_path, monkeypatch, write
):
    target = tmp_path / "sidecar" / "episode_0.json"
    target.parent.mkdir()
    monkeypatch.setattr(episode_layout.os, "fsync", _no_room)
    with pytest.raises(OSError) as raised:
        write(target, {"a": 1})
    assert raised.value.errno == errno.ENOSPC and raised.value.filename == str(target)
    assert list(target.parent.iterdir()) == []


def test_a_failure_that_names_its_own_file_keeps_that_name(tmp_path):
    elsewhere = str(tmp_path / "elsewhere" / "program")
    with pytest.raises(PermissionError) as raised, episode_layout.naming_the_file(tmp_path / "record.json"):
        raise PermissionError(errno.EACCES, "Permission denied", elsewhere)
    assert raised.value.filename == elsewhere
    # A failure that is not the system's is passed on as it is.
    with pytest.raises(ValueError, match="not a file matter"), episode_layout.naming_the_file(tmp_path / "x"):
        raise ValueError("not a file matter")
    # So is one raised without the system's error number: naming a file would replace its only text.
    with pytest.raises(OSError, match="said in words") as worded, episode_layout.naming_the_file(tmp_path / "x"):
        raise OSError("said in words")
    assert worded.value.filename is None and str(worded.value) == "said in words"
