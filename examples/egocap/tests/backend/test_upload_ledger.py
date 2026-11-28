# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Upload's own record of what was sent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from egocap_web.upload_ledger import ALIGNED, LEDGER_DIR, TAKES, UPLOADED, Ledger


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
    assert ledger.group("batch", "kept:batch") == {}
    ledger.record_group("batch", "kept:batch", {"config.yaml": "digest"})
    assert Ledger(tmp_path).group("batch", "kept:batch") == {"config.yaml": "digest"}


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
            ledger.record_group("batch", "kept:batch", {"config.yaml": "digest"})
    finally:
        (tmp_path / LEDGER_DIR).chmod(0o700)
    assert ledger.entry("batch", TAKES, "x") == {"state": "partial"} and ledger.entry("batch", TAKES, "y") is None
    assert ledger.group("batch", "kept:batch") == {} and json.loads(record.read_text())["takes"] == {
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
