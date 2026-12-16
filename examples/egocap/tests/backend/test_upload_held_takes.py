# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Takes that are held for a file that is not sent as it is: never "up to date" while there are any.

The header and the state line say how many are held and what to do; what can be sent goes on and is said as
ever; the log names each held take's directory and the rule that held it, once in a run, and never the file's
other name. The worker thread is the real one where a test says so.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from pathlib import Path

import pytest

from egocap_web import upload_plan as plan
from egocap_web import upload_service as service_module
from egocap_web import upload_text as text
from tests.backend.conftest import STAND_IN_BUCKET
from tests.backend.upload_fakes import FILED, FOLDERS, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn

LOGGER = "isaaccapture.egocap.upload_service"


def _outside(tmp_path: Path) -> Path:
    outside = tmp_path / "somewhere-else" / "other-name.bin"
    outside.parent.mkdir(exist_ok=True)
    outside.write_text("PRIVATE and not a recording")
    return outside


def _snapshot_with_hard_links(output: Path, snapshot: Path) -> None:
    """What a backup tool that links instead of copying leaves: every file of the output has a second name."""
    for current, _names, files in os.walk(output):
        target = snapshot / Path(current).relative_to(output)
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            os.link(Path(current) / name, target / name)


def _held_lines(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOGGER and record.levelno == logging.WARNING and "a take is held" in record.getMessage()
    ]


def test_one_held_take_among_three_is_said_in_the_header_and_the_other_two_are_uploaded(
    tmp_path: Path, stand_in: StandIn, caplog
):
    station = Station(tmp_path, stand_in, look_seconds=0.1)
    session = make_session(station.out)
    for index in range(3):
        add_take(session, index, "kept")
    outside = _outside(tmp_path)
    os.link(outside, session / "episode_1" / "also-named-here.bin")
    station.set_up()
    station.service.start()
    try:
        # Before anything is sent: two takes wait, one is held, and both are said.
        station.wait_for(lambda: station.state() == "waiting")
        waiting = station.service.describe(True)
        assert waiting["waiting"]["takes"] == 2 and waiting["takes_held"] == {"batches": 1, "takes": 1}
        assert waiting["line"] == {"text": "Upload off: 1 batch waiting; 1 take held", "shape": "waiting"}
        assert [notice["id"] for notice in waiting["notices"]] == ["takes_held"]
        station.service.upload_now()
        station.wait_for(lambda: station.state() == "takes_held")
        # A few more looks: the take stays held, and stays said once.
        station.wait_for(lambda: station.service.describe(True)["batches"][0]["takes_uploaded"] == 2)
        told = station.service.describe(True)
    finally:
        station.service.close()
    # Not "up to date", in the state line or in the header.
    assert told["state"] == "takes_held" and told["ready"] is True and told["actions"] == []
    assert told["headline"] == "1 take is held: a file in it cannot be sent as it is."
    assert told["line"] == {"text": "Upload needs attention: 1 take held", "shape": "attention"}
    assert "up to date" not in json.dumps(told).lower() and "Every finished batch" not in json.dumps(told)
    assert "A backup tool that makes hard links inside the recordings folder" in told["detail"]
    assert told["steps"] == list(text.TAKES_HELD_STEPS) and "Restart the station's services" in told["steps"][2]
    # Counted apart from what waits, and said by the state line itself, so not once more as a notice.
    assert told["waiting"] == {"batches": 0, "takes": 0, "bytes": 0}
    assert told["takes_held"] == {"batches": 1, "takes": 1} and told["notices"] == []
    # The two that can be sent were, and nothing of the third or of the file's other content.
    sent = station.sent()
    assert sum(name.endswith("/head.mp4") for name in sent) == 2 and not any(
        "/episode_1/" in name for name in sent
    )
    assert not any(b"PRIVATE" in body for body in stand_in.objects.values())
    # The log names the take's directory and the rule, once, and never the file's other name.
    assert _held_lines(caplog) == [
        f"a take is held and not uploaded (a file with a link count above one): {session / 'episode_1'}"
    ]
    assert str(outside) not in caplog.text and outside.name not in caplog.text
    # The day's report keeps its word for it.
    states = station.service.take_states(session.name)
    assert states[f"{session.name}/episode_1"]["word"] == "Held: a file in it cannot be sent as it is"


def test_a_recordings_folder_snapshotted_with_hard_links_never_reads_up_to_date(
    tmp_path: Path, stand_in: StandIn, caplog
):
    station = Station(tmp_path, stand_in, look_seconds=0.1)
    first = make_session(station.out)
    add_take(first, 0, "kept", aligned=True)
    add_take(first, 1, "flagged")
    second = make_session(station.out, session_name(clock="100000", tail="second"))
    add_take(second, 0, "kept")
    _snapshot_with_hard_links(station.out, tmp_path / "snapshot-of-the-recordings")
    station.set_up()
    station.service.set_auto(True)
    station.service.start()
    try:
        station.wait_for(lambda: station.state() == "takes_held")
        told = station.service.describe(True)
    finally:
        station.service.close()
    assert told["line"] == {"text": "Upload needs attention: 3 takes held", "shape": "attention"}
    assert told["headline"] == "3 takes are held: a file in them cannot be sent as it is."
    assert told["takes_held"] == {"batches": 2, "takes": 3} and "up to date" not in json.dumps(told).lower()
    assert "Nothing is waiting" not in json.dumps(told)
    # Nothing of any take was sent, and each held take is named once.
    assert station.sent() == []
    assert sorted(_held_lines(caplog)) == sorted(
        f"a take is held and not uploaded (a file with a link count above one): {take}"
        for take in (first / "episode_0", first / "episode_1", second / "episode_0")
    )


def test_a_take_held_for_a_name_is_logged_with_the_name_spelled_out(tmp_path: Path, stand_in: StandIn, caplog):
    station = Station(tmp_path, stand_in)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    (session / "episode_0" / "esc\x1b[31m.json").write_text("{}")
    station.set_up()
    station.service.round()
    station.service.round()
    assert station.state() == "takes_held"
    assert _held_lines(caplog) == [
        f"a take is held and not uploaded (a name with a control character): {session / 'episode_0'}"
    ]
    assert "\x1b" not in caplog.text


def test_a_held_copy_is_named_in_the_log_too_and_its_take_is_uploaded(tmp_path: Path, stand_in: StandIn, caplog):
    station = Station(tmp_path, stand_in)
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    copy = station.out / f"{session.name}_aligned" / "episode_0"
    os.link(_outside(tmp_path), copy / "also-named-here.bin")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    station.service.round()
    # A copy that is held holds no take: the take is uploaded, and the station is up to date.
    assert station.state() == "up_to_date" and station.service.describe(True)["takes_held"]["takes"] == 0
    assert _held_lines(caplog) == [f"a take is held and not uploaded (a file with a link count above one): {copy}"]


def test_an_old_batch_with_a_held_take_stays_on_the_list(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in)
    long_ago = datetime.date.today() - datetime.timedelta(days=5)
    session = make_session(station.out, session_name(long_ago, "080000", "oldone"))
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    os.link(_outside(tmp_path), session / "episode_1" / "also-named-here.bin")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    station.service.round()
    told = station.service.describe(True)
    # Uploaded whole but for the held take: it is not dropped from the list with the batches that are done.
    assert [row["id"] for row in told["batches"]] == [session.name] and told["state"] == "takes_held"
    assert told["older_uploaded"] == 0


def test_a_take_none_of_whose_files_can_be_listed_is_never_recorded_as_uploaded(
    tmp_path: Path, stand_in: StandIn, monkeypatch, caplog
):
    station = Station(tmp_path, stand_in)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    real = service_module.take_files
    # At the send, the listing of one take's files comes back empty (a file system that answers oddly).
    monkeypatch.setattr(
        service_module, "take_files", lambda directory: [] if directory.name == "episode_0" else real(directory)
    )
    station.service.upload_now()
    station.service.round()
    station.service.round()
    told = station.service.describe(True)
    assert told["state"] == "takes_held" and told["takes_held"] == {"batches": 1, "takes": 1}
    assert not station.service._ledger.is_uploaded(session.name, "takes", f"{session.name}/episode_0")
    records = [name for name in station.sent() if ".upload-records" in name]
    assert records == [f"{FOLDERS['kept_folder']}/.upload-records/{FILED}/{session.name}/episode_1.json"]
    assert _held_lines(caplog) == [f"a take is held and not uploaded (no file to send): {session / 'episode_0'}"]
    # Held, not tried again and again.
    requests = len(stand_in.requests)
    station.service.round()
    assert len(stand_in.requests) == requests


def test_a_directory_with_no_file_to_send_is_held_by_a_rule_of_its_own(tmp_path: Path):
    empty = tmp_path / "episode_0"
    (empty / "only-a-directory").mkdir(parents=True)
    os.mkfifo(empty / "a-pipe")
    assert plan.why_held(empty) == plan.UNLISTED and plan.holds_odd_file(empty)
    (empty / "a-file").write_text("x")
    assert plan.why_held(empty) is None


class _CountsNoLinks:
    """What ``os.lstat`` answers on a file system that does not count names: everything as it is, and a link
    count of 0."""

    st_nlink = 0

    def __init__(self, real: os.stat_result) -> None:
        self._real = real

    def __getattr__(self, name: str):
        return getattr(self._real, name)


def test_a_file_system_that_reports_a_link_count_of_0_has_its_takes_uploaded_with_their_files(
    tmp_path: Path, stand_in: StandIn, monkeypatch
):
    station = Station(tmp_path, stand_in)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    real = os.lstat
    monkeypatch.setattr(
        plan.os, "lstat", lambda path, *arguments, **named: _CountsNoLinks(real(path, *arguments, **named))
    )
    assert [name for name, _path in plan.take_files(session / "episode_0")] == [
        "head.mp4",
        "zarr.json",
        "pico/c/0",
    ]
    assert plan.why_held(session / "episode_0") is None
    station.service.upload_now()
    station.service.round()
    monkeypatch.undo()
    assert station.state() == "up_to_date"
    record = f"{FOLDERS['kept_folder']}/.upload-records/{FILED}/{session.name}/episode_0.json"
    listed = json.loads(stand_in.objects[(STAND_IN_BUCKET, record)])["files"]
    # The list of the take's files at the storage names every file, and every file is there.
    assert [file["name"] for file in listed] == ["head.mp4", "zarr.json", "pico/c/0"]
    assert sum(f"/{session.name}/episode_0/" in name for name in station.sent()) == 3


@pytest.mark.parametrize("number", [1, 4])
def test_the_sentences_about_held_takes_follow_their_number(number):
    said = text.takes_held(number)
    assert said == (
        "1 take is held: a file in it cannot be sent as it is."
        if number == 1
        else "4 takes are held: a file in them cannot be sent as it is."
    )
