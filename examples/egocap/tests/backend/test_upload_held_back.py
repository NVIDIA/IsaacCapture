# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A batch an operator holds back: sent by no path until it is released, and never left unsaid.

The hold is a small file under the recording output, so a restart finds it; a hold or a release that cannot be
written is refused with nothing changed. The header and the state line never read "up to date" while a batch
is held back.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from pathlib import Path

import pytest

from egocap_web import upload_status as st
from egocap_web import upload_text as text
from egocap_web.upload_hold import HOLD_DIR, BatchHolds
from egocap_web.upload_service import UploadRefused
from egocap_web.upload_unavailable import (
    HOLD_NOT_CLEARED,
    HOLD_NOT_NOTED,
    NO_SUCH_BATCH,
    UNAVAILABLE,
    UnavailableUpload,
)
from tests.backend.test_upload_status import _row, _snap, _state, _told
from tests.backend.upload_fakes import Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn

BUCKET = "example-bucket"
ONE_HELD_BACK = "1 batch is held back on this station: not uploaded until released."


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
    assert (BUCKET, f"incoming/bench/{held.name}/config.yaml") in station.store.objects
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
    assert (BUCKET, f"incoming/bench/{session.name}/config.yaml") in station.store.objects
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
    assert row["sentence"].endswith(text.HELD_BACK_OPEN)
    # End of day would end it to no purpose, so it promises nothing.
    assert told["end_of_day"] is None and told["state"] == "held_back"
    station.service.observe(recording=False, open_session=None)
    station.service.round()
    station.service.round()
    assert station.sent() == [] and _batch(station, session)["open"] is False and station.state() == "held_back"


# --- what cannot be written is refused, and a restart agrees with the page ---------------------------------------


@pytest.mark.parametrize("fault", ["folder_is_a_file", "folder_not_writable"])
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
    assert told["headline"] == "2 batches are held back on this station: not uploaded until released."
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


def test_an_open_batch_of_mock_capture_keeps_its_own_word_while_held_back():
    open_row = _row(ended=False, counts={}, takes=0, bytes=0, held=True)
    row = _told(_snap([open_row], mock_capture=True))["batches"][0]
    assert (row["word"], row["state"]) == ("Mock capture", "mock") and text.MOCK_BATCH_OPEN in row["sentence"]
    assert st.can_hold(open_row) is True


def test_marks_are_read_from_the_disk_alone(tmp_path: Path):
    holds = BatchHolds(tmp_path)
    assert holds.is_held("session_a") is False
    holds.release("session_a")
    holds.hold("session_a")
    assert holds.is_held("session_a") is True and BatchHolds(tmp_path).is_held("session_a") is True
    assert BatchHolds(tmp_path).is_held("session_b") is False
    # Held twice is held once, and nothing is left beside the mark.
    holds.hold("session_a")
    assert os.listdir(tmp_path / HOLD_DIR) == ["session_a"]
    holds.release("session_a")
    assert os.listdir(tmp_path / HOLD_DIR) == [] and holds.is_held("session_a") is False
