# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Upload's own record of what was sent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from egocap_web.upload_ledger import ALIGNED, LEDGER_DIR, TAKES, UPLOADED, Ledger, part_way, sent_there


def test_a_record_survives_a_restart_and_progress_is_written_when_asked(tmp_path: Path):
    ledger = Ledger(tmp_path)
    assert ledger.entry("batch", TAKES, "batch/episode_0") is None and not ledger.is_uploaded("batch", TAKES, "x")
    ledger.record(
        "batch", TAKES, "batch/episode_0", {"state": "partial", "done": {"a": [1, 2, "digest"]}}, save=False
    )
    assert not (tmp_path / LEDGER_DIR).exists()
    ledger.save("batch")
    entry = Ledger(tmp_path).entry("batch", TAKES, "batch/episode_0")
    assert entry == {"state": "partial", "done": {"a": [1, 2, "digest"]}}
    # A copy is handed out.
    entry["state"] = "changed"
    assert ledger.entry("batch", TAKES, "batch/episode_0")["state"] == "partial"
    ledger.record("batch", TAKES, "batch/episode_0", {"state": UPLOADED})
    ledger.record("batch", ALIGNED, "batch/episode_0", {"state": UPLOADED})
    assert Ledger(tmp_path).is_uploaded("batch", TAKES, "batch/episode_0")
    assert ledger.group("batch", "kept:batch", "here") == {}
    ledger.record_group("batch", "kept:batch", "here", {"config.yaml": "digest"})
    assert Ledger(tmp_path).group("batch", "kept:batch", "here") == {"config.yaml": "digest"}


def test_what_was_sent_part_way_counts_only_for_the_destination_and_task_it_was_sent_under():
    done = {"head.mp4": [1, 2, "digest"]}
    entry = part_way("batch/episode_0", done, "here", "stack_blocks")
    assert entry == {
        "state": "partial",
        "episode_id": "batch/episode_0",
        "done": done,
        "sent_to": "here",
        "task": "stack_blocks",
    }
    assert sent_there(entry, "here", "stack_blocks") == done
    # Another destination, no record, and a destination that could not be named: nothing counts.
    assert sent_there(entry, "elsewhere", "stack_blocks") == {} and sent_there(None, "here", "stack_blocks") == {}
    assert (
        sent_there({"state": "partial", "done": done, "sent_to": "", "task": "stack_blocks"}, "", "stack_blocks")
        == {}
    )
    # Another task's folder: the files lie under that one.
    assert sent_there(entry, "here", "sort_cups") == {}
    # A record written before destinations were noted says nothing of where its files lie, and one written
    # before takes were filed by task says they lie under no task.
    assert sent_there({"state": "partial", "done": done, "task": "stack_blocks"}, "here", "stack_blocks") == {}
    assert sent_there({"state": "partial", "done": done, "sent_to": "here"}, "here", "stack_blocks") == {}
    # A damaged list of files is no list.
    damaged = {"state": "partial", "done": "damaged", "sent_to": "here", "task": "stack_blocks"}
    assert sent_there(damaged, "here", "stack_blocks") == {}


def test_where_a_forgotten_take_was_uploaded_is_kept_once_for_each_place(tmp_path: Path):
    ledger = Ledger(tmp_path)
    take = "batch/episode_0"
    ledger.record("batch", TAKES, take, {"state": UPLOADED, "sent_to": "here"})
    ledger.send_again("batch", {take})
    for task in ("stack_blocks", "stack_blocks", "sort_cups"):
        ledger.record("batch", TAKES, take, {"state": UPLOADED, "sent_to": "here", "task": task})
        ledger.send_again("batch", {take})
    # Part-way, it left no take's record anywhere; and what went elsewhere is not listed for here.
    ledger.record("batch", TAKES, take, part_way(take, {}, "here", "fold_towel"))
    ledger.send_again("batch", {take})
    ledger.record("batch", TAKES, take, {"state": UPLOADED, "sent_to": "elsewhere", "task": "fold_towel"})
    ledger.send_again("batch", {take})
    again = Ledger(tmp_path)
    assert again.earlier("batch", TAKES, take, "here") == [None, "stack_blocks", "sort_cups"]
    assert again.earlier("batch", TAKES, take, "elsewhere") == ["fold_towel"]
    assert again.earlier("batch", ALIGNED, take, "here") == [] and again.earlier("batch", TAKES, take, "") == []


def test_a_damaged_note_of_earlier_places_is_none(tmp_path: Path):
    (tmp_path / LEDGER_DIR).mkdir(parents=True)
    stored = {"schema": 1, "session_id": "batch", "earlier": {"takes:batch/episode_0": "damaged", "x": ["y"]}}
    (tmp_path / LEDGER_DIR / "batch.json").write_text(json.dumps(stored))
    ledger = Ledger(tmp_path)
    assert ledger.earlier("batch", TAKES, "batch/episode_0", "here") == []
    assert ledger.earlier("batch", TAKES, "x", "here") == []
    ledger.record("batch", TAKES, "batch/episode_0", {"state": UPLOADED, "sent_to": "here", "task": "a"})
    ledger.send_again("batch", {"batch/episode_0"})
    assert Ledger(tmp_path).earlier("batch", TAKES, "batch/episode_0", "here") == ["a"]


def test_a_groups_files_count_only_for_the_destination_they_were_sent_to(tmp_path: Path):
    ledger = Ledger(tmp_path)
    ledger.record_group("batch", "kept:batch", "here", {"config.yaml": "digest"})
    assert ledger.group("batch", "kept:batch", "elsewhere") == {} and ledger.group("batch", "kept:batch", "") == {}
    # Sent to the other destination, the record is that destination's: one group has one record.
    ledger.record_group("batch", "kept:batch", "elsewhere", {"config.yaml": "digest"})
    again = Ledger(tmp_path)
    assert again.group("batch", "kept:batch", "elsewhere") == {"config.yaml": "digest"}
    assert again.group("batch", "kept:batch", "here") == {}


@pytest.mark.parametrize(
    "held",
    [
        # As written before destinations were noted: the files' digests alone, here with misleading names.
        {"config.yaml": "digest"},
        {"sent_to": "here", "files": "digest"},
        {"sent_to": "here"},
        "damaged",
    ],
)
def test_a_groups_record_that_names_no_destination_is_taken_for_none(tmp_path: Path, held):
    (tmp_path / LEDGER_DIR).mkdir(parents=True)
    stored = {"schema": 1, "session_id": "batch", "groups": {"kept:batch": held}}
    (tmp_path / LEDGER_DIR / "batch.json").write_text(json.dumps(stored))
    assert Ledger(tmp_path).group("batch", "kept:batch", "here") == {}


def test_takes_that_changed_are_forgotten_with_their_aligned_copies(tmp_path: Path):
    ledger = Ledger(tmp_path)
    for section in (TAKES, ALIGNED):
        ledger.record("batch", section, "batch/episode_0", {"state": UPLOADED})
    ledger.record("batch", TAKES, "batch/episode_1", {"state": UPLOADED})
    assert ledger.send_again("batch", {"batch/episode_0", "batch/episode_7"}) == 2
    again = Ledger(tmp_path)
    assert not again.is_uploaded("batch", TAKES, "batch/episode_0") and again.is_uploaded(
        "batch", TAKES, "batch/episode_1"
    )
    assert ledger.send_again("batch", {"batch/episode_7"}) == 0


@pytest.mark.parametrize(
    "content", ["not json", "[]", json.dumps({"schema": 99, "takes": {"x": {"state": UPLOADED}}})]
)
def test_a_record_that_cannot_be_trusted_reads_as_empty(tmp_path: Path, content):
    (tmp_path / LEDGER_DIR).mkdir(parents=True)
    (tmp_path / LEDGER_DIR / "batch.json").write_text(content)
    assert not Ledger(tmp_path).is_uploaded("batch", TAKES, "x")


def test_a_record_with_a_damaged_part_keeps_the_rest(tmp_path: Path):
    (tmp_path / LEDGER_DIR).mkdir(parents=True)
    stored = {"schema": 1, "session_id": "batch", "takes": {"x": {"state": UPLOADED}}, "aligned": "damaged"}
    (tmp_path / LEDGER_DIR / "batch.json").write_text(json.dumps(stored))
    ledger = Ledger(tmp_path)
    assert ledger.is_uploaded("batch", TAKES, "x") and ledger.entry("batch", ALIGNED, "x") is None


def test_what_cannot_be_written_is_not_kept_in_memory_either(tmp_path: Path):
    ledger = Ledger(tmp_path)
    ledger.record("batch", TAKES, "x", {"state": "partial"})
    record = tmp_path / LEDGER_DIR / "batch.json"
    (tmp_path / LEDGER_DIR).chmod(0o500)
    try:
        with pytest.raises(OSError):
            ledger.record("batch", TAKES, "x", {"state": UPLOADED})
        with pytest.raises(OSError):
            ledger.record("batch", TAKES, "y", {"state": UPLOADED})
        with pytest.raises(OSError):
            ledger.record_group("batch", "kept:batch", "here", {"config.yaml": "digest"})
    finally:
        (tmp_path / LEDGER_DIR).chmod(0o700)
    assert ledger.entry("batch", TAKES, "x") == {"state": "partial"} and ledger.entry("batch", TAKES, "y") is None
    assert ledger.group("batch", "kept:batch", "here") == {} and json.loads(record.read_text())["takes"] == {
        "x": {"state": "partial"}
    }


def test_a_take_reported_as_rewritten_while_it_was_sent_is_not_recorded_as_uploaded(tmp_path: Path):
    ledger = Ledger(tmp_path)
    assert ledger.changes("batch", "batch/episode_0") == 0
    seen = ledger.changes("batch", "batch/episode_0")
    # The report arrives while the take is on its way: nothing was recorded for it yet.
    assert ledger.send_again("batch", {"batch/episode_0"}) == 0
    assert (
        ledger.changes("batch", "batch/episode_0") == 1
        and Ledger(tmp_path).changes("batch", "batch/episode_0") == 1
    )
    assert ledger.record_uploaded("batch", TAKES, "batch/episode_0", {"state": UPLOADED}, seen) is False
    assert ledger.entry("batch", TAKES, "batch/episode_0") is None
    # Sent again with the count as it is now, it is recorded; another take's count is its own.
    assert ledger.record_uploaded("batch", TAKES, "batch/episode_0", {"state": UPLOADED}, 1) is True
    assert ledger.record_uploaded("batch", TAKES, "batch/episode_1", {"state": UPLOADED}, 0) is True
    assert Ledger(tmp_path).is_uploaded("batch", TAKES, "batch/episode_0")


def test_a_damaged_count_reads_as_none_and_an_unwritable_record_is_not_kept(tmp_path: Path):
    (tmp_path / LEDGER_DIR).mkdir(parents=True)
    stored = {"schema": 1, "session_id": "batch", "changes": {"x": "many", "y": True}}
    (tmp_path / LEDGER_DIR / "batch.json").write_text(json.dumps(stored))
    ledger = Ledger(tmp_path)
    assert ledger.changes("batch", "x") == 0 and ledger.changes("batch", "y") == 0
    (tmp_path / LEDGER_DIR).chmod(0o500)
    try:
        with pytest.raises(OSError):
            ledger.record_uploaded("batch", TAKES, "x", {"state": UPLOADED}, 0)
    finally:
        (tmp_path / LEDGER_DIR).chmod(0o700)
    assert ledger.entry("batch", TAKES, "x") is None


def test_a_copy_left_at_the_storage_is_remembered_when_its_note_cannot_be_written(tmp_path: Path):
    ledger = Ledger(tmp_path)
    ledger.record("s", TAKES, "s/episode_0", part_way("s/episode_0", {}, "there", "stack_blocks"))
    (tmp_path / LEDGER_DIR).chmod(0o500)
    try:
        with pytest.raises(OSError):
            ledger.left_behind("s", TAKES, "s/episode_0", "there", "stack_blocks")
        # The copy is at the storage whatever the disk says: this run still names it.
        assert ledger.earlier("s", TAKES, "s/episode_0", "there") == ["stack_blocks"]
        assert ledger.write_unsaved() == 1
    finally:
        (tmp_path / LEDGER_DIR).chmod(0o700)
    # Written as soon as it can be, so a later run names it too.
    assert ledger.write_unsaved() == 0
    assert Ledger(tmp_path).earlier("s", TAKES, "s/episode_0", "there") == ["stack_blocks"]
