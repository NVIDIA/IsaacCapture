# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A batch an operator holds back: sent by no path until it is released, and never left unsaid.

The hold is a small file under the recording output, so a restart finds it; a hold or a release is answered by
what the disk holds afterwards, and refused when that is not what was asked for. The header and the state line
never read "up to date" while a batch is held back.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import threading
from pathlib import Path

import pytest

from egocap_web import upload_status as st
from egocap_web import upload_text as text
from egocap_web.upload_hold import HOLD_DIR, BatchHolds
from egocap_web.upload_ledger import LEDGER_DIR, SENT_TO, TAKES, Ledger
from egocap_web.upload_service import UploadRefused
from egocap_web.upload_unavailable import (
    HOLD_NOT_CLEARED,
    HOLD_NOT_NOTED,
    NO_SUCH_BATCH,
    UNAVAILABLE,
    UnavailableUpload,
)
from tests.backend.test_upload_status import _row, _snap, _state, _told
from tests.backend.upload_fakes import FILED, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn

BUCKET = "example-bucket"
ONE_HELD_BACK = "1 batch is held back on this station: no more takes of it are uploaded until released."


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in)


def _mark(station: Station, session: Path) -> Path:
    return station.out / HOLD_DIR / session.name


def _of(station: Station, session: Path) -> list[str]:
    """What the storage holds of one batch."""
    return [name for name in station.sent() if session.name in name]


def _batch(station: Station, session: Path) -> dict:
    return next(row for row in station.service.describe(True)["batches"] if row["id"] == session.name)


def _refused(call, *arguments) -> str:
    with pytest.raises(UploadRefused) as refused:
        call(*arguments)
    return refused.value.reason


# --- no path sends it, and releasing it does ---------------------------------------------------------------------


def test_a_batch_held_back_is_sent_by_no_path_until_it_is_released(station: Station):
    held = make_session(station.out)
    add_take(held, 0, "kept", aligned=True)
    add_take(held, 1, "flagged")
    other = make_session(station.out, session_name(clock="100000", tail="other"))
    add_take(other, 0, "kept")
    station.set_up()
    station.service.hold_batch(held.name)
    # On disk beside the sessions, private, and in none of them.
    mark = _mark(station, held)
    assert mark.read_text() == "held back\n" and mark.stat().st_mode & 0o077 == 0
    assert not any(".egocap" in str(path) for path in held.rglob("*"))
    told = station.service.describe(True)
    row = _batch(station, held)
    assert (
        row["held"] is True
        and row["can_hold"] is True
        and (row["word"], row["state"]) == ("Held back", "held_back")
    )
    assert row["sentence"].endswith(text.HELD_BACK_ROW)
    assert _batch(station, other)["held"] is False and _batch(station, other)["word"] == "Waiting"
    # Counted apart from what waits, and said beside it.
    assert told["state"] == "waiting" and told["waiting"]["batches"] == 1 and told["waiting"]["takes"] == 1
    assert told["held_back"] == {"batches": 1, "takes": 2}
    assert told["line"] == {"text": "Upload off: 1 batch waiting; 1 batch held back", "shape": "waiting"}
    assert told["notices"] == [{"id": "held_back", "headline": ONE_HELD_BACK, "detail": text.HELD_BACK_DETAIL}]
    # Upload now sends the other batch and nothing of the held one.
    station.service.upload_now()
    station.service.round()
    assert _of(station, held) == [] and station.puts(other.name, "head.mp4") == 1
    told = station.service.describe(True)
    # Never "up to date": the state line and the header say the hold themselves, so not once more as a notice.
    assert told["state"] == "held_back" and told["ready"] is True and told["actions"] == []
    assert told["headline"] == ONE_HELD_BACK and told["notices"] == []
    assert told["detail"] == f"{text.HELD_BACK_NOTHING_ELSE} {text.HELD_BACK_DETAIL}"
    assert told["line"] == {"text": "Upload: 1 batch held back", "shape": "waiting"}
    assert "up to date" not in json.dumps(told).lower() and "Every finished batch" not in json.dumps(told)
    assert told["waiting"] == {"batches": 0, "takes": 0, "bytes": 0}
    # Neither does the switch.
    station.service.set_auto(True)
    station.service.round()
    assert _of(station, held) == [] and station.state() == "held_back"
    # Nor the pass after a restart: the hold is read from the disk.
    station.service = station.new_service()
    station.service.round()
    station.service.round()
    assert _of(station, held) == [] and station.state() == "held_back" and _batch(station, held)["held"] is True
    # The day's report names its takes as held back, not as waiting.
    states = station.service.take_states(held.name)
    assert {state["state"] for state in states.values()} == {"held_back"}
    assert states[f"{held.name}/episode_0"]["word"] == "Held back: not uploaded until its batch is released"
    # Released, it is uploaded like any other batch: its takes, the aligned copy and the files beside them.
    station.service.release_batch(held.name)
    assert not mark.exists() and _batch(station, held)["held"] is False
    assert station.state() == "queued" and station.service.describe(True)["held_back"] == {
        "batches": 0,
        "takes": 0,
    }
    station.service.round()
    assert station.state() == "up_to_date" and station.puts(held.name, "head.mp4") == 3
    assert (BUCKET, f"incoming/bench/{FILED}/{held.name}/config.yaml") in station.store.objects
    assert station.service.take_states(held.name)[f"{held.name}/episode_0"]["state"] == "uploaded"


def test_retry_now_after_a_stop_does_not_send_a_batch_held_back(station: Station):
    held = make_session(station.out)
    add_take(held, 0, "kept")
    other = make_session(station.out, session_name(clock="100000", tail="other"))
    add_take(other, 0, "kept")
    station.set_up()
    station.service.hold_batch(held.name)
    station.store.fail(
        5, status=503, code="SlowDown", matches=lambda sent, path: sent == "PUT" and "head.mp4" in path
    )
    station.service.upload_now()
    station.service.round()
    stopped = station.service.describe(True)
    assert stopped["state"] == "stopped" and stopped["line"]["text"].endswith("; 1 batch held back")
    assert [notice["id"] for notice in stopped["notices"]] == ["held_back"]
    station.service.upload_now()
    station.service.round()
    assert (
        station.state() == "held_back" and _of(station, held) == [] and station.puts(other.name, "head.mp4") == 6
    )


def test_a_hold_that_comes_while_a_take_is_being_sent_lets_that_take_finish_and_starts_no_other(station: Station):
    session = make_session(station.out)
    for index in range(3):
        add_take(session, index, "kept")
    station.set_up()

    def hold_once(method: str, path: str) -> None:
        if method == "PUT" and "/episode_0/" in path:
            station.store.on_request = None
            station.service.hold_batch(session.name)

    station.store.on_request = hold_once
    station.service.upload_now()
    station.service.round()
    # The take in flight was finished, with the files beside it; nothing after it was started.
    row = _batch(station, session)
    assert row["takes_uploaded"] == 1 and row["word"] == "Held back" and station.state() == "held_back"
    assert (
        station.puts("episode_0/head.mp4") == 1 and station.puts("episode_1/") == station.puts("episode_2/") == 0
    )
    assert (BUCKET, f"incoming/bench/{FILED}/{session.name}/config.yaml") in station.store.objects
    assert station.service.describe(True)["held_back"] == {"batches": 1, "takes": 2}
    states = station.service.take_states(session.name)
    assert [states[f"{session.name}/episode_{index}"]["state"] for index in range(3)] == [
        "uploaded",
        "held_back",
        "held_back",
    ]
    # What was uploaded stays uploaded: a release sends only the rest.
    station.service.release_batch(session.name)
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    assert [station.puts(f"episode_{index}/head.mp4") for index in range(3)] == [1, 1, 1]


def test_takes_sent_before_a_pause_get_the_files_beside_them_when_the_batch_is_then_held_back(station: Station):
    session = make_session(station.out)
    for index in range(3):
        add_take(session, index, "kept")
    station.set_up()
    beside = (BUCKET, f"incoming/bench/{FILED}/{session.name}/config.yaml")

    def pause_once(method: str, path: str) -> None:
        if method == "PUT" and "/episode_1/" in path:
            station.store.on_request = None
            station.service.pause()

    # Pause once the first take is at the storage, before the files beside the takes are sent.
    station.store.on_request = pause_once
    station.service.upload_now()
    station.service.round()
    assert _batch(station, session)["takes_uploaded"] == 1 and beside not in station.store.objects
    # Hold back, then Carry on: the take that is there gets the batch's own files, and no take follows it.
    station.service.hold_batch(session.name)
    later = [station.puts(f"episode_{index}/") for index in (1, 2)]
    station.service.resume()
    station.service.upload_now()
    station.service.round()
    assert beside in station.store.objects and station.puts(f"{session.name}/config.yaml") == 1
    assert [station.puts(f"episode_{index}/") for index in (1, 2)] == later
    row = _batch(station, session)
    assert row["takes_uploaded"] == 1 and row["word"] == "Held back" and station.state() == "held_back"
    # Sent once: a file that changes while the batch is held back stays held, as a correction does.
    (session / "config.yaml").write_text("meta: {corrected: true}\n")
    station.service.upload_now()
    station.service.round()
    station.service.round()
    assert station.puts(f"{session.name}/config.yaml") == 1
    # Released, the rest goes, with the file as it now is.
    station.service.release_batch(session.name)
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts(f"{session.name}/config.yaml") == 2


def _pause_at(station: Station, marker: str) -> None:
    """Have Pause pressed at the first file whose name holds ``marker``."""

    def pause_once(method: str, path: str) -> None:
        if method == "PUT" and marker in path:
            station.store.on_request = None
            station.service.pause()

    station.store.on_request = pause_once


def _partly_sent_then_held(station: Station) -> Path:
    """A batch of three takes: the first at the storage, the batch's own files not, then held back."""
    session = make_session(station.out)
    for index in range(3):
        add_take(session, index, "kept")
    station.set_up()
    _pause_at(station, "/episode_1/")
    station.service.upload_now()
    station.service.round()
    assert _batch(station, session)["takes_uploaded"] == 1
    station.service.hold_batch(session.name)
    station.service.resume()
    return session


def _own_file_puts(station: Station, session: Path) -> int:
    return station.puts(f"{session.name}/config.yaml")


def test_a_held_batch_gets_no_file_where_none_of_its_takes_is(station: Station):
    session = make_session(station.out)
    for index in range(2):
        add_take(session, index, "kept")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and _own_file_puts(station, session) == 1
    # Held back, a file of it corrected, and the kept takes' folder changed: nothing of it is at the new place.
    station.service.hold_batch(session.name)
    (session / "config.yaml").write_text("meta: {corrected: true}\n")
    station.set_up(kept_folder="incoming/elsewhere")
    station.service.upload_now()
    station.service.round()
    station.service.round()
    assert [name for name in station.sent() if "elsewhere" in name and session.name in name] == []
    assert _own_file_puts(station, session) == 1 and station.service.describe(True)["actions"] == []


def test_a_record_that_names_no_place_does_not_make_a_held_batch_send_its_files_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    # As a record written before places were noted: the takes name none, and neither do the files beside them.
    record = station.out / LEDGER_DIR / f"{session.name}.json"
    kept = json.loads(record.read_text())
    for entry in kept[TAKES].values():
        named = entry.pop(SENT_TO)
        assert named
    kept["groups"] = {name: files["files"] for name, files in kept["groups"].items()}
    record.write_text(json.dumps(kept))
    station.service = station.new_service()
    station.service.round()
    station.service.hold_batch(session.name)
    station.service.upload_now()
    station.service.round()
    station.service.round()
    told = station.service.describe(True)
    assert _own_file_puts(station, session) == 1 and told["state"] == "held_back" and told["actions"] == []
    ledger = Ledger(station.out)
    assert ledger.is_uploaded(session.name, TAKES, f"{session.name}/episode_0") is True
    assert ledger.uploaded_to(session.name, TAKES, f"{session.name}/episode_0", "any place") is False


@pytest.mark.skipif(os.geteuid() == 0, reason="the administrator reads every file")
def test_a_held_batch_whose_own_file_cannot_be_read_does_not_stop_the_batches_behind_it(station: Station, caplog):
    session = _partly_sent_then_held(station)
    other = make_session(station.out, session_name(clock="100000", tail="other0"))
    add_take(other, 0, "kept")
    (session / "config.yaml").chmod(0)
    try:
        station.service.upload_now()
        with caplog.at_level(logging.WARNING):
            station.service.round()
        # The batch behind it went, nothing stopped, and nothing reads "stopped at take".
        told = station.service.describe(True)
        assert station.puts(other.name, "head.mp4") == 1 and told["state"] == "held_back"
        assert "stopped" not in told["detail"] and _own_file_puts(station, session) == 0
        assert "the files beside a held batch's uploaded takes could not be sent (disk)" in caplog.text
        # Put off, not tried round after round: the file is read again only when its time has come.
        before = len(station.store.requests)
        station.service.set_auto(True)
        for _ in range(3):
            station.service.round()
        assert len(station.store.requests) == before and station.state() == "held_back"
    finally:
        (session / "config.yaml").chmod(0o600)
    # A press tries at once.
    station.service.upload_now()
    station.service.round()
    assert _own_file_puts(station, session) == 1


def test_files_owed_by_a_held_batch_are_offered_after_a_restart_with_the_switch_off(station: Station):
    session = _partly_sent_then_held(station)
    station.service = station.new_service()
    for _ in range(2):
        station.service.round()
    told = station.service.describe(True)
    # Nothing sends them by itself, so the page says that they wait and offers the press.
    assert _own_file_puts(station, session) == 0 and told["state"] == "held_back"
    assert told["actions"] == ["upload_now"] and text.HELD_BACK_NOTHING_ELSE not in told["detail"]
    assert told["detail"].startswith(f"{text.HELD_BACK_FILES_OWED} {text.HELD_BACK_FILES_PRESS}")
    station.service.upload_now()
    station.service.round()
    told = station.service.describe(True)
    assert _own_file_puts(station, session) == 1 and told["actions"] == []
    assert told["detail"].startswith(text.HELD_BACK_NOTHING_ELSE)


def test_only_the_batchs_own_files_are_said_to_be_sent_while_a_held_batch_gets_them(station: Station):
    session = _partly_sent_then_held(station)
    seen = []

    def watch(method: str, path: str) -> None:
        if method == "PUT" and "config.yaml" in path:
            told = station.service.describe(True)
            seen.append((told["state"], told["headline"], told["detail"], told["line"]["text"]))

    station.store.on_request = watch
    station.service.upload_now()
    station.service.round()
    assert seen == [
        (
            "uploading",
            "Sending the files beside the uploaded takes of today's batch 1.",
            text.SENDING_OWN_FILES,
            "Uploading: a batch's own files; 1 batch held back",
        )
    ]
    assert _batch(station, session)["word"] == "Held back"


def test_takes_sent_before_a_pause_get_the_files_beside_them_when_the_batch_is_not_held(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    # Pause between the last take and the files beside it: the take is recorded, the files are not.
    _pause_at(station, "episode_0.json")
    station.service.upload_now()
    station.service.round()
    assert _batch(station, session)["takes_uploaded"] == 1
    station.service.resume()
    station.service = station.new_service()
    station.service.round()
    told = station.service.describe(True)
    # Not "up to date": the files still wait, and the page offers the press.
    assert told["state"] == "waiting" and told["actions"] == ["upload_now"]
    assert told["headline"] == "1 batch is waiting to be uploaded: the files beside takes already uploaded."
    before = _own_file_puts(station, session)
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and _own_file_puts(station, session) == before + 1
    assert station.puts("episode_0/head.mp4") == 1


def test_a_batch_held_back_before_anything_of_it_was_sent_gets_no_file_at_the_storage(station: Station):
    held = make_session(station.out)
    add_take(held, 0, "kept")
    station.set_up()
    station.service.hold_batch(held.name)
    station.service.upload_now()
    station.service.round()
    station.service.round()
    assert station.sent() == []


def test_a_look_that_holds_and_releases_keep_overtaking_gives_up_for_the_round(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.round()
    looks = []
    monkeypatch.setattr(station.service, "_looked", lambda: looks.append(1) is not None and False)
    station.service._wake.clear()
    station.service.upload_now()
    station.service.round()
    # Not read without end, nothing sent from the older list, and Upload now is still asked for at the next wake.
    assert 0 < len(looks) <= 3 and station.sent() == []
    assert station.service._wake.is_set() and station.service.describe(True)["state"] != "up_to_date"
    monkeypatch.undo()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts(session.name, "head.mp4") == 1


def test_a_hold_found_only_at_the_send_sends_nothing_of_the_batch(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    # Written after the look and before the first take: as a hold from another thread would land.
    monkeypatch.setattr(
        station.service, "_land_left_behind", lambda _epoch: BatchHolds(station.out).hold(session.name)
    )
    station.service.upload_now()
    station.service.round()
    assert station.sent() == [] and station.state() == "held_back" and _batch(station, session)["held"] is True


def test_a_correction_is_not_sent_again_while_its_batch_is_held_back(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    station.service.set_auto(True)
    station.service.round()
    assert station.state() == "up_to_date"
    # Held back once everything of it was uploaded: its row still reads uploaded, and the hold is still said.
    station.service.hold_batch(session.name)
    row = _batch(station, session)
    assert row["state"] == "uploaded" and row["sentence"].endswith(text.HELD_BACK_ROW)
    assert station.state() == "held_back" and station.service.describe(True)["held_back"] == {
        "batches": 1,
        "takes": 0,
    }
    station.service.takes_changed(session, ["episode_0"])
    station.service.round()
    station.service.round()
    assert station.puts("episode_0/head.mp4") == 1 and _batch(station, session)["word"] == "Held back"
    assert station.service.describe(True)["held_back"] == {"batches": 1, "takes": 1}
    station.service.release_batch(session.name)
    station.service.round()
    assert station.state() == "up_to_date"
    assert station.puts("episode_0/head.mp4") == 2 and station.puts("episode_1/head.mp4") == 1


def test_a_batch_of_an_earlier_day_stays_listed_while_it_is_held_back(station: Station):
    long_ago = datetime.date.today() - datetime.timedelta(days=5)
    session = make_session(station.out, session_name(long_ago, "090000", "aaaaaa"))
    add_take(session, 0, "kept")
    station.set_up()
    station.service.hold_batch(session.name)
    station.service.upload_now()
    station.service.round()
    assert _of(station, session) == [] and _batch(station, session)["held"] is True
    station.service.release_batch(session.name)
    station.service.upload_now()
    station.service.round()
    # Uploaded whole and no longer held: counted and left out, as every batch of an earlier day is.
    told = station.service.describe(True)
    assert told["batches"] == [] and told["older_uploaded"] == 1 and told["state"] == "up_to_date"


def test_an_open_batch_held_back_is_not_uploaded_when_it_ends(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    station.service.observe(recording=False, open_session=session.name)
    station.service.round()
    assert station.service.describe(True)["end_of_day"] == text.END_OF_DAY_WILL_END
    station.service.hold_batch(session.name)
    told = station.service.describe(True)
    row = _batch(station, session)
    assert row["open"] is True and (row["word"], row["state"]) == ("Held back", "held_back")
    assert row["sentence"].endswith(text.HELD_BACK_OPEN_HERE)
    # End of day would end it to no purpose: it says that it leaves it open, and what that means.
    assert told["end_of_day"] == text.END_OF_DAY_LEAVES_HELD and told["state"] == "held_back"
    # The take saved before the hold went while the batch was open; one saved under the hold never does.
    add_take(session, 1, "kept")
    station.service.observe(recording=False, open_session=None)
    station.service.round()
    station.service.round()
    assert not any("episode_1" in name or name.endswith(".batch.json") for name in station.sent())
    assert _batch(station, session)["open"] is False and station.state() == "held_back"


# --- what cannot be written is refused, and a restart agrees with the page ---------------------------------------


@pytest.mark.parametrize(
    "fault",
    [
        "folder_is_a_file",
        pytest.param(
            "folder_not_writable",
            marks=pytest.mark.skipif(os.geteuid() == 0, reason="the administrator writes into any directory"),
        ),
    ],
)
def test_a_hold_that_cannot_be_written_is_refused_and_the_batch_is_uploaded(station: Station, fault: str, caplog):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    folder = station.out / HOLD_DIR
    folder.parent.mkdir(exist_ok=True)
    if fault == "folder_is_a_file":
        folder.write_text("not a folder")
    else:
        folder.mkdir()
        folder.chmod(0o500)
    try:
        with caplog.at_level(logging.ERROR):
            assert _refused(station.service.hold_batch, session.name) == HOLD_NOT_NOTED
        # Nothing half-written is left, and nothing of the path is said.
        assert fault == "folder_is_a_file" or os.listdir(folder) == []
        assert "a batch's hold could not be written" in caplog.text and str(station.out) not in caplog.text
        # The page and a restart agree: the batch is not held back, and it is uploaded.
        assert _batch(station, session)["held"] is False and station.state() == "waiting"
        assert station.new_service()._holds.is_held(session.name) is False
        # A release where no mark can be is what was asked for.
        station.service.release_batch(session.name)
        station.service.upload_now()
        station.service.round()
        assert station.state() == "up_to_date" and station.puts(session.name, "head.mp4") == 1
    finally:
        folder.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="the administrator writes into any directory")
def test_a_hold_that_cannot_be_removed_or_read_keeps_the_batch_held_back(station: Station, caplog):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    station.service.hold_batch(session.name)
    folder = station.out / HOLD_DIR
    folder.chmod(0o500)
    try:
        with caplog.at_level(logging.ERROR):
            assert _refused(station.service.release_batch, session.name) == HOLD_NOT_CLEARED
        assert "a batch's hold could not be removed" in caplog.text and str(station.out) not in caplog.text
        assert _batch(station, session)["held"] is True
        # A mark that cannot even be looked at is taken for one that is there, and said once in the log.
        folder.chmod(0o000)
        with caplog.at_level(logging.WARNING):
            station.service = station.new_service()
            station.service.round()
            station.service.round()
        assert caplog.text.count("whether a batch is held back could not be read (PermissionError)") == 1
        assert station.sent() == [] and station.state() == "held_back" and _batch(station, session)["held"] is True
        assert _refused(station.service.release_batch, session.name) == HOLD_NOT_CLEARED
    finally:
        folder.chmod(0o700)
    station.service.release_batch(session.name)
    station.service.round()
    assert station.state() == "up_to_date"


def _failing_sync() -> None:
    """The last step of a hold or a release, failing after the mark was written or removed."""
    raise OSError("the folder could not be synced")


def test_a_hold_whose_last_step_fails_is_answered_by_what_the_disk_holds(station: Station, caplog, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    monkeypatch.setattr(station.service._holds, "_sync", _failing_sync)
    with caplog.at_level(logging.ERROR):
        # The mark is on the disk, so the batch is held back, and nobody is told that nothing changed.
        station.service.hold_batch(session.name)
    assert "a batch's hold could not be written (OSError)" in caplog.text
    assert _mark(station, session).is_file() and _batch(station, session)["held"] is True
    assert station.new_service()._holds.is_held(session.name) is True
    station.service.round()
    assert station.sent() == [] and station.state() == "held_back"
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        # The mark is gone, so the batch is released, and nobody is told it is still held back.
        station.service.release_batch(session.name)
    assert "a batch's hold could not be removed (OSError)" in caplog.text
    assert not _mark(station, session).exists() and _batch(station, session)["held"] is False
    station.service.round()
    assert station.state() == "up_to_date" and station.puts(session.name, "head.mp4") == 1


def test_a_folder_in_the_place_of_a_mark_is_a_hold_that_can_be_released(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    mark = _mark(station, session)
    mark.mkdir(parents=True)
    station.service.round()
    assert station.sent() == [] and _batch(station, session)["held"] is True
    # Holding it writes nothing over the folder, and is not refused: the batch is held back, as was asked.
    station.service.hold_batch(session.name)
    assert _batch(station, session)["held"] is True and os.listdir(mark.parent) == [session.name]
    # A folder that holds something is left alone, and the batch stays held back, which is what is said.
    (mark / "kept").write_text("not the station's")
    assert _refused(station.service.release_batch, session.name) == HOLD_NOT_CLEARED
    assert _batch(station, session)["held"] is True and (mark / "kept").exists()
    # An empty one is taken away like a mark.
    (mark / "kept").unlink()
    station.service.release_batch(session.name)
    assert not mark.exists() and _batch(station, session)["held"] is False
    station.service.round()
    assert station.state() == "up_to_date"


@pytest.mark.parametrize("recorded", ["practice", "mock"])
def test_the_open_batch_of_practice_or_mock_capture_is_not_held_back(station: Station, recorded: str):
    session = make_session(station.out)
    station.set_up()
    said = {"practice": recorded == "practice", "mock_capture": recorded == "mock"}
    station.service.observe(recording=False, open_session=session.name, **said)
    station.service.round()
    # Before its first take the batch says nothing of itself: what is being recorded does.
    row = _batch(station, session)
    assert row["open"] is True and row["can_hold"] is False
    assert _refused(station.service.hold_batch, session.name) == NO_SUCH_BATCH
    assert not _mark(station, session).exists()
    # Once neither is being recorded, the same open batch can be held back.
    station.service.observe(recording=False, open_session=session.name, practice=False, mock_capture=False)
    assert _batch(station, session)["can_hold"] is True
    station.service.hold_batch(session.name)
    assert _batch(station, session)["held"] is True


def test_a_hold_that_lands_while_the_station_looks_is_not_put_back(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    looked = station.service._holds.is_held
    landed = []

    def held_while_looking(session_id: str) -> bool:
        """What the look reads of the disk, with a hold landing right after its first read."""
        answer = looked(session_id)
        if not landed:
            landed.append(session_id)
            station.service.hold_batch(session_id)
        return answer

    monkeypatch.setattr(station.service._holds, "is_held", held_while_looking)
    station.service.round()
    # The look read "not held" before the hold landed; its rows are not the ones that are shown.
    assert landed == [session.name] and _batch(station, session)["held"] is True
    station.service.upload_now()
    station.service.round()
    assert station.sent() == [] and station.state() == "held_back"


@pytest.mark.skipif(os.geteuid() == 0, reason="the administrator writes into any directory")
def test_a_hold_is_not_acknowledged_by_a_folder_that_cannot_be_looked_into(station: Station, caplog):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    folder = station.out / HOLD_DIR
    folder.mkdir(parents=True)
    folder.chmod(0o000)
    try:
        with caplog.at_level(logging.ERROR):
            # Nothing was written, and nothing can be seen: the hold is not said to have been noted.
            assert _refused(station.service.hold_batch, session.name) == HOLD_NOT_NOTED
        assert "a batch's hold could not be written (PermissionError)" in caplog.text
        # While nobody can vouch for the batch it stays on the station, and a notice points at the disk.
        station.service.upload_now()
        station.service.round()
        assert station.sent() == [] and _batch(station, session)["held"] is True
        notices = {notice["id"]: notice for notice in station.service.describe(True)["notices"]}
        assert notices["holds_unreadable"]["headline"] == text.HOLDS_UNREADABLE_NOTICE["headline"]
        # A name that is asked about once and is no batch: it must not keep the notice up afterwards.
        assert _refused(station.service.release_batch, "session_of_nobody") == HOLD_NOT_CLEARED
    finally:
        folder.chmod(0o700)
    # The refusal claims nothing about an upload, which the row would have contradicted.
    assert "uploaded like every other" not in text.REFUSALS[HOLD_NOT_NOTED]
    assert os.listdir(folder) == [] and BatchHolds(station.out).is_marked(session.name) is False
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts(session.name, "head.mp4") == 1
    assert "holds_unreadable" not in [notice["id"] for notice in station.service.describe(True)["notices"]]


def test_a_release_and_upload_now_that_land_while_the_station_looks_send_the_batch(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.hold_batch(session.name)
    station.service.round()
    looked = station.service._holds.is_held
    landed = []

    def released_while_looking(session_id: str) -> bool:
        """What the look reads of the disk, with a release and Upload now landing right after its first read."""
        answer = looked(session_id)
        if not landed:
            landed.append(answer)
            station.service.release_batch(session_id)
            station.service.upload_now()
        return answer

    monkeypatch.setattr(station.service._holds, "is_held", released_while_looking)
    # Upload automatically is off: this one round is all that Upload now asked for.
    station.service.round()
    assert landed == [True] and _batch(station, session)["held"] is False
    assert station.state() == "up_to_date" and station.puts(session.name, "head.mp4") == 1


def test_a_hold_and_a_release_at_once_leave_the_row_saying_what_the_disk_holds(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    holds = station.service._holds
    read_back, released = threading.Event(), threading.Event()
    read = holds.is_held

    def read_then_wait(session_id: str) -> bool:
        """The hold's reading of its own mark, kept back so that a release asked for meanwhile could get in
        between the reading and the row; every later reading answers at once."""
        answer = read(session_id)
        if not read_back.is_set():
            read_back.set()
            released.wait(0.5)
        return answer

    monkeypatch.setattr(holds, "is_held", read_then_wait)

    def release() -> None:
        station.service.release_batch(session.name)
        released.set()

    holding = threading.Thread(target=station.service.hold_batch, args=(session.name,))
    releasing = threading.Thread(target=release)
    holding.start()
    assert read_back.wait(5)
    # The hold is at the disk, and the guard is free: a status read on the event loop does not wait for it.
    assert station.service._guard.acquire(blocking=False)
    station.service._guard.release()
    releasing.start()
    holding.join(5)
    releasing.join(5)
    assert not holding.is_alive() and not releasing.is_alive()
    # The release waited for the whole hold, so it came last, on the disk and on the row alike.
    assert not _mark(station, session).exists() and _batch(station, session)["held"] is False


def test_the_status_is_put_together_without_reading_the_disk(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.hold_batch(session.name)

    def no_reading(session_id: str) -> bool:
        raise AssertionError("the status read the recordings disk")

    monkeypatch.setattr(station.service._holds, "is_held", no_reading)
    assert _batch(station, session)["held"] is True


def test_only_a_listed_batch_that_can_be_uploaded_is_held_back(station: Station):
    real = make_session(station.out)
    add_take(real, 0, "kept")
    practice = make_session(station.out, session_name(clock="100000", tail="practice"))
    add_take(practice, 0, "kept", practice=True)
    mock = make_session(station.out, session_name(clock="110000", tail="mock"))
    add_take(mock, 0, "kept", mock=True)
    station.set_up()
    rows = {row["id"]: row for row in station.service.describe(True)["batches"]}
    assert [rows[session.name]["can_hold"] for session in (real, practice, mock)] == [True, False, False]
    for batch in (practice.name, mock.name, "session_of_nobody", "../elsewhere", None, 7):
        assert _refused(station.service.hold_batch, batch) == NO_SUCH_BATCH
    for batch in ("../elsewhere", ".hidden", None, 7):
        assert _refused(station.service.release_batch, batch) == NO_SUCH_BATCH
    assert not (station.out / HOLD_DIR).exists()
    # Releasing a batch that is not held back changes nothing and is not refused.
    station.service.release_batch(real.name)
    assert station.service.describe(True)["held_back"] == {"batches": 0, "takes": 0}


def test_the_stand_in_refuses_a_hold_and_a_release():
    for command in ("hold_batch", "release_batch"):
        assert _refused(getattr(UnavailableUpload(), command), "a session") == UNAVAILABLE


# --- the sentences -----------------------------------------------------------------------------------------------


def test_batches_held_back_are_said_at_the_end_of_whatever_the_header_is_about():
    held = [_row("one", held=True), _row("two", number=2, held=True, takes_uploaded=30)]
    told = _told(_snap(held))
    assert told["state"] == "held_back" and told["line"] == {
        "text": "Upload: 2 batches held back",
        "shape": "waiting",
    }
    assert (
        told["headline"]
        == "2 batches are held back on this station: no more takes of them are uploaded until released."
    )
    assert told["held_back"] == {"batches": 2, "takes": 44} and told["ready"] is True
    # Beside takes that are held for a file: both are said, the takes first.
    odd = _row("three", number=3, takes=1, takes_uploaded=1, never={"odd": 2})
    both = _told(_snap([held[0], odd]))
    assert both["state"] == "takes_held"
    assert both["line"] == {
        "text": "Upload needs attention: 2 takes held; 1 batch held back",
        "shape": "attention",
    }
    assert [notice["id"] for notice in both["notices"]] == ["held_back"]
    # While another batch is being sent.
    sending = _row("four", number=4, takes_uploaded=22)
    busy = _told(_snap([held[0], sending], running="four", state=_state(auto=True)))
    assert busy["line"]["text"] == "Uploading: 22 of 37 takes; 1 batch held back"
    assert busy["batches"][0]["word"] == "Held back" and busy["batches"][1]["word"] == "Uploading"
    # Not while the station could not upload anyway: that line is about what has to be done first.
    assert _told(_snap(held, state=_state(key=None)))["line"]["text"] == "Upload waiting: no access key"
    assert _told(_snap(held, state=_state(key=None)))["held_back"]["batches"] == 2


def test_a_batch_not_yet_seen_to_have_ended_says_its_hold():
    row = _told(_snap([_row(ended=None, held=True)]))["batches"][0]
    assert (row["word"], row["state"]) == ("Held back", "held_back")
    assert text.BATCH_JUST_ENDED in row["sentence"] and row["sentence"].endswith(text.HELD_BACK_ROW)
    plain = _told(_snap([_row(ended=None)]))["batches"][0]
    assert plain["word"] == "Not yet" and text.HELD_BACK_ROW not in plain["sentence"]


def test_end_of_day_speaks_of_the_batch_this_recorder_has_open():
    on = {"state": _state(auto=True), "open_known": True}
    own_held = _row("own", ended=False, held=True)
    other = _row("other", number=2, ended=False)
    # Its own batch is held back: left open, whatever another recorder has open.
    assert _told(_snap([own_held, other], open_session="own", **on))["end_of_day"] == text.END_OF_DAY_LEAVES_HELD
    # Another recorder's batch is held back: its own is ended.
    other_held = _row("other", number=2, ended=False, held=True)
    own = _row("own", ended=False)
    assert _told(_snap([own, other_held], open_session="own", **on))["end_of_day"] == text.END_OF_DAY_WILL_END
    # Nothing open here, or a practice batch: nothing is said, as nothing is done.
    assert _told(_snap([other_held], open_session=None, **on))["end_of_day"] is None
    assert _told(_snap([own_held], open_session="own", practice=True, **on))["end_of_day"] is None


def test_files_beside_uploaded_takes_wait_and_are_said():
    full = {"takes_uploaded": 37, "bytes_uploaded": 3_900_000_000}
    waiting = _told(_snap([_row(files_owed=True, **full)]))
    assert waiting["state"] == "waiting" and waiting["batches"][0]["state"] != "uploaded"
    assert waiting["headline"] == "1 batch is waiting to be uploaded: the files beside takes already uploaded."
    held = _told(_snap([_row(files_owed=True, held=True, takes_uploaded=1)]))
    assert held["state"] == "held_back" and held["actions"] == ["upload_now"]
    assert held["waiting"] == {"batches": 0, "takes": 0, "bytes": 0}
    by_itself = _told(_snap([_row(files_owed=True, held=True, takes_uploaded=1)], state=_state(auto=True)))
    assert by_itself["actions"] == [] and text.HELD_BACK_FILES_BY_THEMSELVES in by_itself["detail"]
    # A batch held back with nothing at the storage owes nothing, whatever its row says.
    assert _told(_snap([_row(held=True)]))["actions"] == []


def test_holds_that_cannot_be_read_have_a_notice_of_their_own():
    told = _told(_snap([_row(held=True)], holds_unreadable=True))
    assert [notice["id"] for notice in told["notices"]] == ["holds_unreadable"]
    assert "recordings disk" in told["notices"][0]["detail"]
    assert _told(_snap([_row(held=True)]))["notices"] == []


def test_a_hold_left_on_a_batch_that_never_leaves_the_station_is_not_counted():
    # A mark found on the open batch of mock capture: the batch keeps its own word, and holds nothing back.
    open_row = _row(ended=False, counts={}, takes=0, bytes=0, held=True)
    told = _told(_snap([open_row], mock_capture=True))
    row = told["batches"][0]
    assert (row["word"], row["state"]) == ("Mock capture", "mock") and text.MOCK_BATCH_OPEN in row["sentence"]
    assert (row["held"], row["can_hold"]) == (True, False)
    assert told["held_back"] == {"batches": 0, "takes": 0} and told["state"] != "held_back"
    assert "held back" not in told["line"]["text"]
    # The same of the open batch while practice is recorded, and of a batch whose takes are all practice.
    practising = _told(_snap([_row(ended=False, held=True)], practice=True))
    assert practising["batches"][0]["can_hold"] is False and practising["held_back"]["batches"] == 0
    ended = _told(_snap([_row(held=True, counts={}, takes=0, bytes=0, never={"practice": 3})]))
    assert ended["batches"][0]["can_hold"] is False and ended["held_back"]["batches"] == 0
    # What is being recorded says nothing of a batch that has ended, nor of an open one with takes to upload.
    assert st.can_hold(_row(), mock_capture=True, practice=True) is True
    assert st.can_hold(_row(ended=False), mock_capture=True) is True
    assert st.can_hold(open_row) is True and st.can_hold(open_row, mock_capture=None) is True


def test_marks_are_read_from_the_disk_alone(tmp_path: Path):
    holds = BatchHolds(tmp_path)
    assert holds.is_held("session_a") is False
    holds.release("session_a")
    holds.hold("session_a")
    assert holds.is_held("session_a") is True and BatchHolds(tmp_path).is_held("session_a") is True
    assert BatchHolds(tmp_path).is_held("session_b") is False
    assert (holds.is_marked("session_a"), holds.is_marked("session_b")) == (True, False)
    # Held twice is held once, and nothing is left beside the mark.
    holds.hold("session_a")
    assert os.listdir(tmp_path / HOLD_DIR) == ["session_a"]
    holds.release("session_a")
    assert os.listdir(tmp_path / HOLD_DIR) == [] and holds.is_held("session_a") is False
