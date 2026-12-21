# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which takes of a batch upload plans to send, read from records the recorder leaves."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from egocap.recording.capture_qc_policy import CaptureQcPolicy
from egocap.recording.episode_layout import SessionLock, manifest_path
from egocap_web import upload_plan as plan
from tests.backend import qc_takes
from tests.backend.upload_fakes import add_take, make_session, session_name


def _plan(root: Path, session: Path) -> plan.BatchPlan:
    return plan.plan_batch(root.resolve(), root.resolve() / session.name)


def test_each_outcome_goes_to_its_folder_or_nowhere(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept")
    add_take(session, 1, "flagged")
    add_take(session, 2, "quarantined")
    add_take(session, 3, "rejected")
    add_take(session, 4, "discarded")
    add_take(session, 5, "pending")
    add_take(session, 6, "kept", exempt=True)
    add_take(session, 7, "discarded")
    add_take(session, 8, "kept", mock=True)
    add_take(session, 9, "quarantined", mock=True)
    add_take(session, 10, "kept", mock=False)
    batch = _plan(tmp_path, session)
    name = session.name
    assert [(take.index, take.outcome, take.folder, take.location) for take in batch.takes] == [
        (0, "kept", "kept", f"{name}/episode_0"),
        (1, "flagged", "flagged", f"{name}/episode_1"),
        (2, "quarantined", "flagged", f"_quarantine/{name}/episode_2"),
        (10, "kept", "kept", f"{name}/episode_10"),
    ]
    assert batch.never == {"rejected": 1, "discarded": 2, "pending": 1, "calibration": 1, "mock": 2}
    assert batch.skipped[f"{name}/episode_8"] == "mock" and batch.skipped[f"{name}/episode_3"] == "rejected"
    assert len(batch.skipped) == 7
    assert batch.unreadable == 0 and batch.session_id == name
    assert batch.changed_at == pytest.approx(manifest_path(session, 10).stat().st_mtime)
    assert batch.takes[0].directory == tmp_path.resolve() / name / "episode_0"


def test_the_plan_says_which_of_its_takes_do_not_say_where_they_came_from(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept", mock=False)
    add_take(session, 2, "quarantined")
    add_take(session, 3, "kept", mock=True)
    # A record written before the mark existed has no such word at all.
    record = manifest_path(session, 1)
    stored = json.loads(record.read_text())
    assert stored.pop("synthetic_capture") is False
    add_take(session, 4, "flagged", mock=False)
    batch = _plan(tmp_path, session)
    # All of them are sent, as before; the plan only says which ones gave no word.
    assert [(take.index, take.unmarked) for take in batch.takes] == [(0, True), (1, False), (2, True), (4, False)]
    record.write_text(json.dumps(stored))
    again = _plan(tmp_path, session)
    assert [(take.index, take.unmarked) for take in again.takes] == [(0, True), (1, True), (2, True), (4, False)]


def test_a_routed_take_keeps_its_studio_and_group_in_its_name(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept", studio="Studio")
    add_take(session, 1, "flagged", studio="Studio")
    batch = _plan(tmp_path, session)
    assert [take.location for take in batch.takes] == [
        "Studio/20261127_081500/episode_0",
        "Studio/20261127_081500/episode_1",
    ]
    assert [take.folder for take in batch.takes] == ["kept", "flagged"]


def test_a_take_whose_data_is_not_its_own_is_not_uploaded(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    add_take(session, 2, "kept")
    add_take(session, 3, "kept")
    # Gone, swapped for another take's directory, replaced by a link, and a record that vanishes mid-read.
    (session / "episode_0" / "zarr.json").unlink()
    stamp = json.loads((session / "episode_1" / "zarr.json").read_text())
    stamp["attributes"]["recording_episode_id"] = "another take"
    (session / "episode_1" / "zarr.json").write_text(json.dumps(stamp))
    elsewhere = tmp_path / "elsewhere"
    (session / "episode_2").rename(elsewhere)
    (session / "episode_2").symlink_to(elsewhere)
    batch = _plan(tmp_path, session)
    assert [take.index for take in batch.takes] == [3]
    assert batch.never == {"missing": 3}


def test_a_record_that_goes_away_during_the_read_is_left_out(tmp_path: Path, monkeypatch):
    session = make_session(tmp_path)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    real = plan.manifest_path

    def vanishing(session_path, index):
        return real(session_path, index) if index == 1 else session_path / "gone.json"

    monkeypatch.setattr(plan, "manifest_path", vanishing)
    assert [take.index for take in _plan(tmp_path, session).takes] == [1]


def test_records_nothing_may_act_on_are_counted(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept")
    (session / ".recording" / "episode_1.json").write_text("not a record")
    copied = make_session(tmp_path, session_name(clock="090000", tail="copy00"))
    for record in (session / ".recording").glob("episode_0.json"):
        (copied / ".recording" / record.name).write_text(record.read_text())
    assert _plan(tmp_path, session).unreadable == 1
    # A copied session's records were written for another session: its takes are not uploaded from the copy.
    assert (_plan(tmp_path, copied).takes, _plan(tmp_path, copied).unreadable) == ((), 1)


def test_a_batch_says_when_it_was_started(tmp_path: Path):
    started = _plan(tmp_path, make_session(tmp_path, "session_20261127-081500_abc123")).started_at
    assert started == "2026-11-27T08:15:00"
    assert _plan(tmp_path, make_session(tmp_path, "renamed-by-hand")).started_at is None


def test_a_takes_files_are_listed_without_links_or_special_files(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept")
    take = _plan(tmp_path, session).takes[0]
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("not this take's")
    (take.directory / "linked-file").symlink_to(outside / "secret.txt")
    (take.directory / "linked-dir").symlink_to(outside)
    os.mkfifo(take.directory / "pipe")
    (take.directory / ".hidden").write_text("part of the take")
    assert [name for name, _path in plan.take_files(take.directory)] == [
        ".hidden",
        "head.mp4",
        "zarr.json",
        "pico/c/0",
    ]


def test_only_the_files_the_recorder_wrote_beside_the_takes_are_a_groups_own(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept")
    (session / "head_camera_intrinsics.json").write_text("{}")
    (session / "operator-notes.txt").write_text("left here by someone")
    (session / "link.json").symlink_to(session / "config.yaml")
    record = session / ".recording" / "calibration_assets.json"
    # No record yet: the recorder vouches for its configuration and the root's metadata alone.
    assert plan.recorder_group_names(session) == {"zarr.json", "config.yaml"}
    record.write_text(json.dumps({"head_camera_intrinsics.json": "digest", "absent.json": None, "link.json": "d"}))
    names = plan.recorder_group_names(session)
    assert names == {"zarr.json", "config.yaml", "head_camera_intrinsics.json", "link.json"}
    # Of those names, the plain files that are there: a note someone left and a link are nobody's to send.
    assert [name for name, _path in plan.group_files(session, names)] == [
        "config.yaml",
        "head_camera_intrinsics.json",
    ]
    assert plan.group_files(tmp_path / "no such group", names) == []
    for damaged in ("not json", "[1, 2]"):
        record.write_text(damaged)
        assert plan.recorder_group_names(session) == {"zarr.json", "config.yaml"}
    # What the aligner carries over beside the aligned copies is its own list.
    assert {"zarr.json", "config.yaml", "head_camera_intrinsics.json"} <= plan.ALIGNED_GROUP_NAMES


def test_an_aligned_copy_is_found_only_for_a_kept_take_that_has_one(tmp_path: Path):
    session = make_session(tmp_path)
    add_take(session, 0, "kept", studio="Studio", aligned=True)
    add_take(session, 1, "kept", studio="Studio")
    add_take(session, 2, "flagged", studio="Studio", aligned=True)
    kept, without, flagged = _plan(tmp_path, session).takes
    assert plan.aligned_copy(kept) == tmp_path.resolve() / "Studio" / "20261127_081500_aligned" / "episode_0"
    assert plan.aligned_copy(without) is None and plan.aligned_copy(flagged) is None
    # A copy that is a link is not the station's own output.
    copy = plan.aligned_copy(kept)
    copy.rename(tmp_path / "moved")
    copy.symlink_to(tmp_path / "moved")
    assert plan.aligned_copy(kept) is None


def test_sessions_are_found_oldest_first_and_nothing_else_is_one(tmp_path: Path, monkeypatch):
    later = make_session(tmp_path, session_name(clock="100000", tail="bbbbbb"))
    earlier = make_session(tmp_path, session_name(clock="080000", tail="aaaaaa"))
    make_session(tmp_path, ".hidden-session")
    (tmp_path / "Studio").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    # A link to a session somewhere else is not a session of this output.
    elsewhere = make_session(
        tmp_path.parent / f"{tmp_path.name}-elsewhere", session_name(clock="110000", tail="linked")
    )
    (tmp_path / elsewhere.name).symlink_to(elsewhere, target_is_directory=True)
    assert plan.session_paths(tmp_path) == [earlier, later]
    assert plan.session_paths(tmp_path / "no such output") == []

    def unreadable(_self):
        raise PermissionError

    monkeypatch.setattr(Path, "is_dir", unreadable)
    assert plan.is_session(earlier) is False


def test_a_batch_has_ended_only_when_no_recorder_has_it_open(tmp_path: Path):
    session = make_session(tmp_path)
    ended = plan.EndedBatches(watch_seconds=0.0)
    # The backend's own open session is never ended, whatever its lock says.
    assert ended.ended(session, session.name) == (False, 0.0)
    assert ended.ended(session, None) == (True, 0.0)
    lock = SessionLock(session)
    try:
        assert ended.ended(session, None) == (False, 0.0)
    finally:
        lock.release()
    # A beat that changed since the last look (the lock was held meanwhile) is "not known yet", not "open":
    # the look after it tells.
    known, wait = ended.ended(session, None)
    assert known is None and wait > 0
    assert ended.ended(session, None) == (True, 0.0)
    # With the backend's watch time, the first look cannot tell yet and says when to look again.
    watched = plan.EndedBatches()
    known, wait = watched.ended(session, None)
    assert known is None and wait > 0


async def test_real_takes_are_planned_by_what_the_checks_made_of_them(tmp_path: Path):
    coordinator = qc_takes.make_coordinator(tmp_path, replace(CaptureQcPolicy(), quarantine=True))
    coordinator.set_task("Pour water.")
    kept = await qc_takes.record(coordinator)
    quarantined = await qc_takes.record(coordinator, qc_takes.take_frames(frozen_head=True))
    episode = await coordinator.start_episode("alex", exempt_from_capture_checks=True)
    qc_takes.offer(coordinator, qc_takes.take_frames())
    await coordinator.stop_episode(episode.episode_id)
    session = kept.final_path.parent
    before = qc_takes.tree(tmp_path)
    # While the recorder has the batch open it has not ended.
    assert plan.EndedBatches(0.0).ended(session, None) == (False, 0.0)
    await coordinator.close(final=True)
    assert plan.EndedBatches(0.0).ended(session, None) == (True, 0.0)
    batch = _plan(tmp_path, session)
    assert [(take.outcome, take.directory) for take in batch.takes] == [
        ("kept", kept.final_path.resolve()),
        ("quarantined", quarantined.quarantine_path.resolve()),
    ]
    assert batch.never == {"calibration": 1}
    names = [name for name, _path in plan.take_files(batch.takes[0].directory)]
    assert "head_human_camera.mp4" in names and "zarr.json" in names
    names = plan.recorder_group_names(session)
    assert [name for name, _path in plan.group_files(session, names)] == ["config.yaml"]
    # Planning read the session and wrote nothing, in it or beside it.
    assert qc_takes.changed(before, qc_takes.tree(tmp_path)) == (set(), set(), set())


def test_a_file_that_went_away_is_not_a_file_of_the_take(tmp_path: Path):
    assert plan._own_file(tmp_path / "gone") is False


def test_a_kept_human1m_take_is_planned_by_the_owner_in_its_episode_table(tmp_path: Path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    schema = pytest.importorskip("data_quality_toolkit.human1m.schema")
    session = make_session(tmp_path)
    mine = add_take(session, 0, "kept")
    theirs = add_take(session, 1, "kept")
    for index, owner in ((0, mine.episode_id), (1, "another/episode_9")):
        shard = session / f"episode_{index}"
        (shard / "zarr.json").write_text("{}")  # no Zarr stamp: ownership lives in the episode table
        table_path = shard / schema.EPISODES_PATH.format(chunk_index=0, file_index=0)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"episode_id": [owner]}), table_path)
    planned = {take.episode_id for take in _plan(tmp_path, session).takes}
    assert planned == {mine.episode_id} and theirs.episode_id not in planned
