# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The batch's own record at the storage: sent last and once when a batch is complete, and never before."""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import shutil
import threading
from pathlib import Path

import pytest

from egocap_web import alignment_state, upload_ledger
from egocap_web import upload_status as status
from egocap_web.upload_ledger import ALIGNED as COPIES
from egocap_web.upload_ledger import LEDGER_DIR, TAKES, UPLOADED, Ledger
from egocap_web.upload_plan import GROUP_METADATA
from tests.backend.conftest import STAND_IN_BUCKET, STAND_IN_KEY_ID
from tests.backend.upload_fakes import FILED, FOLDERS, TODAY, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn

KEPT, ALIGNED, ASIDE = FOLDERS["kept_folder"], FOLDERS["aligned_folder"], FOLDERS["flagged_folder"]
#: A directory whose mode forbids writing does not stop the superuser.
needs_file_modes = pytest.mark.skipif(os.geteuid() == 0, reason="the superuser writes whatever the mode says")


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in)


def _name(folder: str, session: Path) -> str:
    return f"{folder}/.upload-records/{session.name}.batch.json"


def _batch_records(station: Station) -> list[str]:
    return [name for name in station.sent() if name.endswith(".batch.json")]


def _puts(station: Station) -> list[str]:
    """Every object written, in the order it was, leaving out the connection test's own."""
    return [
        path.split(f"/{STAND_IN_BUCKET}/", 1)[1].split("?", 1)[0]
        for method, path, _headers in station.store.requests
        if method == "PUT" and "/.upload-check/" not in path
    ]


def _upload(station: Station) -> None:
    station.service.upload_now()
    station.service.round()


def _ledger_file(station: Station, session: Path) -> Path:
    return station.out / LEDGER_DIR / f"{session.name}.json"


def _record_put(method: str, path: str) -> bool:
    return method == "PUT" and path.endswith(".batch.json")


def _stopped_before_its_record(station: Station) -> None:
    """Every take of what waits is uploaded, the batch's record is not, and the backend starts again."""
    station.store.fail(5, matches=_record_put)
    _upload(station)
    assert station.state() == "stopped" and _batch_records(station) == []
    station.service = station.new_service()
    station.service.round()


def test_a_complete_batch_gets_one_record_in_each_folder_after_everything_else(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    add_take(session, 1, "flagged")
    add_take(session, 2, "rejected")
    add_take(session, 3, "discarded")
    add_take(session, 4, "kept", exempt=True)
    station.set_up()
    _upload(station)
    assert station.state() == "up_to_date"
    names = [_name(folder, session) for folder in (ALIGNED, KEPT, ASIDE)]
    assert _batch_records(station) == names
    # Sent last, once each, after every take's record and the files beside the takes.
    puts = _puts(station)
    assert sorted(puts[-3:]) == sorted(names) and all(puts.count(name) == 1 for name in names)
    contents = {station.store.objects[(STAND_IN_BUCKET, name)] for name in names}
    assert len(contents) == 1
    content = contents.pop()
    take_record = station.store.objects[
        (STAND_IN_BUCKET, f"{KEPT}/.upload-records/{FILED}/{session.name}/episode_0.json")
    ]
    copy_record = station.store.objects[
        (STAND_IN_BUCKET, f"{ALIGNED}/.upload-records/{FILED}/{session.name}/episode_0.json")
    ]
    flagged_record = station.store.objects[
        (STAND_IN_BUCKET, f"{ASIDE}/.upload-records/{FILED}/{session.name}/episode_1.json")
    ]
    assert json.loads(content) == {
        "egocap_batch_complete": 1,
        "batch": session.name,
        "uploaded": [
            {
                "take": f"{FILED}/{session.name}/episode_0",
                "task": FILED,
                "episode": f"{session.name}/episode_0",
                "outcome": "kept",
                "files": 3,
                "bytes": json.loads(take_record)["bytes"],
                "record_sha256": hashlib.sha256(take_record).hexdigest(),
                "aligned_copy": {
                    "files": 3,
                    "bytes": json.loads(copy_record)["bytes"],
                    "record_sha256": hashlib.sha256(copy_record).hexdigest(),
                },
            },
            {
                "take": f"{FILED}/{session.name}/episode_1",
                "task": FILED,
                "episode": f"{session.name}/episode_1",
                "outcome": "flagged",
                "files": 3,
                "bytes": json.loads(flagged_record)["bytes"],
                "record_sha256": hashlib.sha256(flagged_record).hexdigest(),
            },
        ],
        "counts": {
            "takes": 5,
            "uploaded": {"kept": 1, "flagged": 1},
            "not_sent": {"rejected": 1, "discarded": 1, "calibration": 1},
            "aligned_copies": 1,
        },
    }
    # Of the takes that stay on the station it holds how many, and no name of one.
    assert not any(f"episode_{index}".encode() in content for index in (2, 3, 4))
    # Nothing goes again: not at the next round, a press, or a switch that is on.
    before = len(station.store.requests)
    station.service.round()
    _upload(station)
    station.service.set_auto(True)
    station.service.round()
    assert len(station.store.requests) == before


def test_a_batch_with_a_pending_take_is_not_called_complete(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "pending")
    station.set_up()
    _upload(station)
    # It may still be recovered and sent.
    assert station.state() == "up_to_date" and _batch_records(station) == []


def test_a_take_that_is_never_sent_does_not_keep_its_batch_from_being_complete(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "rejected")
    station.set_up()
    _upload(station)
    assert station.state() == "up_to_date" and _batch_records(station) == [_name(KEPT, session)]


def test_a_batch_with_a_take_whose_data_is_missing_and_was_not_uploaded_is_never_called_complete(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    shutil.rmtree(session / "episode_1")
    station.set_up()
    _upload(station)
    # It may be found again, and "no other take will come" must stay true.
    assert station.state() == "up_to_date" and station.sent(f"{KEPT}/{FILED}/{session.name}/episode_0/")
    assert _batch_records(station) == []


def test_a_take_whose_data_was_removed_after_it_was_uploaded_stays_in_the_record(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    add_take(session, 1, "kept")
    add_take(session, 2, "flagged")
    add_take(session, 3, "rejected")
    station.set_up()
    _upload(station)
    names = [_name(folder, session) for folder in (ALIGNED, KEPT, ASIDE)]
    first = {name: station.store.objects[(STAND_IN_BUCKET, name)] for name in names}
    assert [take["take"][-9:] for take in json.loads(first[names[1]])["uploaded"]] == [
        "episode_0",
        "episode_1",
        "episode_2",
    ]
    # Room is made on the recordings disk: a kept take, the only flagged one and the copy go, and the
    # backend starts again.
    shutil.rmtree(session / "episode_1")
    shutil.rmtree(session / "episode_2")
    shutil.rmtree(station.out / f"{session.name}_aligned")
    before = len(station.store.requests)
    station.service = station.new_service()
    station.service.round()
    assert station.service._batches[0].plan.skipped[f"{session.name}/episode_1"] == "missing"
    assert station.state() == "up_to_date"
    _upload(station)
    station.service.set_auto(True)
    station.service.round()
    # The record at the storage still lists every take that is there, and nothing was sent again.
    assert len(station.store.requests) == before
    assert {name: station.store.objects[(STAND_IN_BUCKET, name)] for name in names} == first


def test_a_batch_with_a_record_that_cannot_be_read_is_not_called_complete(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    (session / ".recording" / "episode_000007.json").write_text("not a record")
    station.set_up()
    _upload(station)
    assert station.service._batches[0].plan.unreadable == 1
    assert station.sent(f"{KEPT}/{FILED}/{session.name}/episode_0/") and _batch_records(station) == []


def test_a_batch_with_a_held_take_is_not_called_complete(station: Station, tmp_path: Path):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    os.link(session / "episode_1" / "head.mp4", tmp_path / "a-second-name.mp4")
    station.set_up()
    _upload(station)
    assert station.state() == "takes_held"
    assert station.sent(f"{KEPT}/{FILED}/{session.name}/episode_0/") and _batch_records(station) == []


def test_a_take_found_held_at_its_send_keeps_the_batch_from_being_complete(station: Station, tmp_path: Path):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()

    def link_the_next_take(method: str, path: str) -> None:
        if method == "PUT" and path.endswith("/episode_0/head.mp4"):
            station.store.on_request = None
            os.link(session / "episode_1" / "head.mp4", tmp_path / "a-second-name.mp4")

    station.store.on_request = link_the_next_take
    _upload(station)
    station.service.round()
    assert station.state() == "takes_held" and _batch_records(station) == []


def test_a_batch_with_a_held_copy_is_not_called_complete(station: Station, tmp_path: Path):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    os.link(station.out / f"{session.name}_aligned" / "episode_0" / "pico" / "c" / "0", tmp_path / "a-second-name")
    station.set_up()
    _upload(station)
    assert station.sent(f"{KEPT}/{FILED}/{session.name}/episode_0/") and not station.sent(ALIGNED)
    assert _batch_records(station) == []


def test_a_batch_with_a_take_that_stays_waiting_is_not_called_complete_until_it_is_sent(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    # The storage is busy for one take's file until the tries run out: the other take is uploaded.
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.endswith("/episode_1/head.mp4"))
    _upload(station)
    assert station.state() == "stopped" and station.sent(
        f"{KEPT}/.upload-records/{FILED}/{session.name}/episode_0.json"
    )
    assert _batch_records(station) == []
    _upload(station)
    assert station.state() == "up_to_date" and _batch_records(station) == [_name(KEPT, session)]


def test_a_take_that_changed_while_it_was_sent_keeps_the_record_back_until_it_went_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()

    def change(method: str, path: str) -> None:
        if method == "PUT" and path.endswith("/episode_0/pico/c/0"):
            station.store.on_request = None
            (session / "episode_0" / "late.bin").write_bytes(b"written after the listing")

    station.store.on_request = change
    station.service.upload_now()
    # One pass: the take is sent and is not what is on disk any more, so it stays part-way.
    station.service._look()
    station.service._send(station.service._epoch)
    assert _batch_records(station) == []
    _upload(station)
    assert station.state() == "up_to_date" and _puts(station).count(_name(KEPT, session)) == 1


def test_a_station_stopped_between_the_last_take_and_the_record_sends_it_once_at_the_next_run(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "flagged")
    station.set_up()
    station.service.set_auto(True)
    # Every take arrives; the batch's record does not, until the tries run out.
    station.store.fail(5, matches=_record_put)
    station.service.round()
    assert station.state() == "stopped" and _batch_records(station) == []
    assert station.service._ledger.is_uploaded(session.name, TAKES, f"{session.name}/episode_1")
    # No take is named as the one it stopped at: both are there.
    assert station.service.describe(True)["detail"].startswith(
        "Today's batch 1 stopped after its last take, at what is sent after the takes, after 5 tries. The 2 "
        "takes already uploaded are safe and are not sent again. Recording is not affected."
    )
    # The backend starts again: nothing of the takes is sent a second time, and the record goes, once.
    said: list[str] = []

    def while_it_is_sent(method: str, path: str) -> None:
        if _record_put(method, path):
            said.append(station.service.describe(True)["line"]["text"])

    station.store.on_request = while_it_is_sent
    station.service = station.new_service()
    station.service.round()
    assert station.state() == "up_to_date"
    assert _batch_records(station) == [_name(KEPT, session), _name(ASIDE, session)]
    assert station.puts("head.mp4") == 2
    assert station.puts(f"{KEPT}/.upload-records/{FILED}/{session.name}/episode_0.json") == 1
    # While the record was on its way the header did not say that everything is uploaded.
    assert said == ["Uploading: 2 of 2 takes"] * 2
    before = len(station.store.requests)
    station.service = station.new_service()
    station.service.round()
    station.service.round()
    assert len(station.store.requests) == before


def test_a_record_that_is_due_is_said_as_a_batch_that_waits(station: Station):
    session = make_session(station.out, session_name(day=TODAY - datetime.timedelta(days=3)))
    add_take(session, 0, "kept")
    station.set_up()
    _stopped_before_its_record(station)
    # Its takes are all there, and it is days old: it stays on the list all the same, and waits.
    told = station.service.describe(True)
    assert told["state"] == "waiting" and told["line"]["text"] == "Upload off: 1 batch waiting"
    assert told["headline"] == "1 batch is waiting to be uploaded." and told["actions"] == ["upload_now"]
    assert [row["id"] for row in told["batches"]] == [session.name] and told["older_uploaded"] == 0
    assert told["batches"][0]["state"] == "waiting" and _batch_records(station) == []
    _upload(station)
    told = station.service.describe(True)
    assert told["state"] == "up_to_date" and told["batches"] == [] and told["older_uploaded"] == 1
    assert _batch_records(station) == [_name(KEPT, session)]


def test_carry_on_takes_up_a_run_that_was_paused_while_only_a_record_was_on_its_way(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _stopped_before_its_record(station)

    left = threading.Event()

    def pause(method: str, path: str) -> None:
        if _record_put(method, path):
            station.store.on_request = None
            station.service.pause()
            # Answered only once the worker saw the pause and left the request behind.
            left.wait(30)

    station.store.on_request = pause
    _upload(station)
    left.set()
    assert station.state() == "paused" and station.service._ledger.completed(session.name) is None
    # No second press: the pause and its Carry on belong to one run.
    station.service.resume()
    station.service.round()
    assert station.state() == "up_to_date" and station.service._ledger.completed(session.name) is not None


def test_a_take_sent_again_after_a_correction_has_the_batchs_record_sent_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    _upload(station)
    name = _name(KEPT, session)
    first = station.store.objects[(STAND_IN_BUCKET, name)]
    station.correct_task(session, ["episode_0"], "Stack.")
    assert station.service._ledger.completed(session.name) is None
    station.service.round()
    # Not sent while the corrected take waits.
    assert station.state() == "waiting" and _puts(station).count(name) == 1
    _upload(station)
    assert station.state() == "up_to_date"
    puts = _puts(station)
    assert puts.count(name) == 2 and puts[-1] == name
    second = json.loads(station.store.objects[(STAND_IN_BUCKET, name)])
    # The corrected take lies under its new task's folder, and so does its record.
    filed = "Stack-3b217e26"
    corrected = station.store.objects[
        (STAND_IN_BUCKET, f"{KEPT}/.upload-records/{filed}/{session.name}/episode_0.json")
    ]
    assert second["uploaded"][0]["take"] == f"{filed}/{session.name}/episode_0"
    assert second["uploaded"][0]["superseded"] == [f"{FILED}/{session.name}/episode_0"]
    assert second["uploaded"][0]["record_sha256"] == hashlib.sha256(corrected).hexdigest()
    assert second["uploaded"][0] != json.loads(first)["uploaded"][0]
    assert second["uploaded"][1] == json.loads(first)["uploaded"][1]


def test_a_correction_whose_take_comes_out_the_same_still_has_the_record_sent_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    station.service.takes_changed(session, ["episode_0"])
    _upload(station)
    assert station.state() == "up_to_date" and _puts(station).count(_name(KEPT, session)) == 2


def test_a_correction_of_a_take_that_was_never_sent_does_not_send_the_record_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "rejected")
    station.set_up()
    _upload(station)
    before = len(station.store.requests)
    station.service.takes_changed(session, ["episode_1"])
    station.service.round()
    assert station.state() == "up_to_date"
    _upload(station)
    assert len(station.store.requests) == before and _puts(station).count(_name(KEPT, session)) == 1


def test_a_correction_reported_while_the_record_is_sent_is_not_lost(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()

    def correct(method: str, path: str) -> None:
        if _record_put(method, path):
            station.store.on_request = None
            station.service.takes_changed(session, ["episode_0"])

    station.store.on_request = correct
    station.service.upload_now()
    station.service._look()
    station.service._send(station.service._epoch)
    # What was sent names the take as it was: it is not kept as the batch's record.
    assert station.service._ledger.completed(session.name) is None
    _upload(station)
    assert station.state() == "up_to_date" and _puts(station).count(_name(KEPT, session)) == 2
    assert station.service._ledger.completed(session.name) is not None


def test_a_copy_made_after_its_take_was_uploaded_has_the_record_sent_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    assert _batch_records(station) == [_name(KEPT, session)]
    shutil.copytree(session / "episode_0", station.out / f"{session.name}_aligned" / "episode_0")
    _upload(station)
    assert _batch_records(station) == [_name(ALIGNED, session), _name(KEPT, session)]
    record = json.loads(station.store.objects[(STAND_IN_BUCKET, _name(KEPT, session))])
    assert record["counts"]["aligned_copies"] == 1 and "aligned_copy" in record["uploaded"][0]


def test_a_batch_of_which_nothing_is_sent_has_no_record(station: Station):
    practice = make_session(station.out)
    for index in range(2):
        add_take(practice, index, "kept", aligned=True, practice=True)
    mock = make_session(station.out, session_name(clock="090000", tail="mock"))
    add_take(mock, 0, "kept", mock=True)
    rejected = make_session(station.out, session_name(clock="100000", tail="none"))
    add_take(rejected, 0, "rejected")
    station.set_up()
    station.service.set_auto(True)
    _upload(station)
    assert station.state() == "up_to_date"
    assert station.sent() == []


def test_a_record_the_key_may_not_write_holds_the_upload_and_is_not_tried_in_a_loop(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    station.store.keys[STAND_IN_KEY_ID].no_writing_under = (f"{KEPT}/.upload-records/{session.name}.batch",)
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "held"
    assert described["headline"] == "This key may not write to the folder for kept takes."
    before = len(station.store.signed_requests())
    station.service.round()
    station.service.round()
    assert len(station.store.signed_requests()) == before and _batch_records(station) == []


@needs_file_modes
def test_a_record_that_cannot_be_noted_stops_the_upload(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    ledger = station.out / LEDGER_DIR

    def block(method: str, path: str) -> None:
        if _record_put(method, path):
            station.store.on_request = None
            ledger.chmod(0o500)

    station.store.on_request = block
    try:
        _upload(station)
    finally:
        ledger.chmod(0o700)
    described = station.service.describe(True)
    assert described["state"] == "stopped" and "could not be written" in described["headline"]
    assert station.service._ledger.completed(session.name) is None
    # Retry now sends the record again and notes it.
    _upload(station)
    assert station.state() == "up_to_date" and _puts(station).count(_name(KEPT, session)) == 2
    assert json.loads(_ledger_file(station, session).read_text())["complete"]["folders"] == ["kept"]


def test_a_batch_is_called_complete_only_where_its_takes_lie(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    assert _batch_records(station) == [_name(KEPT, session)]
    # The destination is corrected: the take stays where it went, so nothing says "complete" at the new place.
    station.service.save_settings({"kept_folder": "incoming/elsewhere"}, "alex", merge=True)
    station.service.start_test()
    station.service.round()
    _upload(station)
    assert station.state() == "up_to_date" and _batch_records(station) == [_name(KEPT, session)]


def test_a_batch_uploaded_before_takes_said_where_they_lie_gets_no_record(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    _upload(station)
    station.store.objects.pop((STAND_IN_BUCKET, _name(KEPT, session)))
    # The batch's upload record as an earlier build left it: no word of where a take lies or what became of
    # it, and no batch record noted. One take says where and not what.
    path = _ledger_file(station, session)
    kept = json.loads(path.read_text())
    kept.pop("complete")
    kept["takes"][f"{session.name}/episode_0"].pop("sent_to")
    kept["takes"][f"{session.name}/episode_1"].pop("outcome")
    path.write_text(json.dumps(kept))
    before = len(station.store.requests)
    station.service = station.new_service()
    station.service.set_auto(True)
    station.service.round()
    _upload(station)
    # The settings were not saved again since, and still the station does not guess.
    assert station.state() == "up_to_date" and len(station.store.requests) == before


def test_the_record_is_worked_out_again_only_when_something_it_is_made_from_changed(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    made: list[str] = []
    real = station.service._batch_record

    def counted(batch, listed):
        made.append(batch.plan.session_id)
        return real(batch, listed)

    monkeypatch.setattr(station.service, "_batch_record", counted)
    for _ in range(3):
        station.service.round()
    assert made == []
    station.service.takes_changed(session, ["episode_0"])
    _upload(station)
    assert made and station.state() == "up_to_date"
    again = len(made)
    station.service.round()
    assert len(made) == again


def test_the_ledger_keeps_the_batchs_record_until_a_take_it_lists_changed(tmp_path: Path):
    ledger = Ledger(tmp_path)
    assert ledger.completed("batch") is None and ledger.unlisted("batch") == 0 and ledger.version("batch") == 0
    assert ledger.record_completed("batch", {"sha256": "digest"}, 0)
    assert Ledger(tmp_path).completed("batch") == {"sha256": "digest"}
    ledger.record("batch", TAKES, "x", {"state": UPLOADED})
    ledger.record("batch", TAKES, "y", {"state": "partial"})
    ledger.record("batch", COPIES, "x", {"state": UPLOADED})
    assert ledger.uploaded("batch", TAKES) == {"x": {"state": UPLOADED}} and ledger.uploaded("other", TAKES) == {}
    # A take that was not recorded as uploaded is not one the record lists: the record stands.
    version = ledger.version("batch")
    assert ledger.send_again("batch", {"y", "z"}) == 1
    assert ledger.completed("batch") == {"sha256": "digest"} and ledger.unlisted("batch") == 0
    assert ledger.version("batch") > version
    # One that was: the record is forgotten, also for a reader of the file.
    assert ledger.send_again("batch", {"x"}) == 2
    assert ledger.completed("batch") is None and Ledger(tmp_path).completed("batch") is None
    assert ledger.unlisted("batch") == 1
    # Read before the take was forgotten: what was sent is not kept.
    assert not ledger.record_completed("batch", {"sha256": "digest"}, 0)
    assert ledger.completed("batch") is None


@needs_file_modes
def test_a_batchs_record_that_cannot_be_written_or_trusted_is_not_kept(tmp_path: Path):
    ledger = Ledger(tmp_path)
    ledger.record_completed("batch", {"sha256": "first"}, 0)
    (tmp_path / LEDGER_DIR).chmod(0o500)
    try:
        with pytest.raises(OSError):
            ledger.record_completed("batch", {"sha256": "second"}, 0)
        with pytest.raises(OSError):
            ledger.record_completed("other", {"sha256": "second"}, 0)
    finally:
        (tmp_path / LEDGER_DIR).chmod(0o700)
    assert ledger.completed("batch") == {"sha256": "first"} and ledger.completed("other") is None
    damaged = {"schema": 1, "complete": "yes", "takes": {"x": "uploaded"}}
    (tmp_path / LEDGER_DIR / "damaged.json").write_text(json.dumps(damaged))
    assert Ledger(tmp_path).completed("damaged") is None and Ledger(tmp_path).uploaded("damaged", TAKES) == {}


# --- nothing of the batch may still be owed when its record goes ------------------------------------------------


def _one_pass(station: Station) -> None:
    """One look and one send, so that what a single send did can be told from what a later one made good."""
    station.service.upload_now()
    station.service._look()
    station.service._send(station.service._epoch)


def test_a_correction_the_ledger_could_not_write_is_written_later_and_survives_a_restart(
    station: Station, monkeypatch, caplog
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    real = upload_ledger.write_private_json

    def full(*_arguments, **_named) -> None:
        raise OSError("no room left")

    monkeypatch.setattr(upload_ledger, "write_private_json", full)
    station.service.takes_changed(session, ["episode_0"])
    with caplog.at_level(logging.ERROR):
        station.service.round()
    assert "a correction is still to be written to the upload record of 1 batch(es)" in caplog.text
    caplog.clear()
    # Only this run knows: the file still says the take is uploaded and the batch complete.
    saved = json.loads(_ledger_file(station, session).read_text())
    assert saved["takes"][f"{session.name}/episode_0"]["state"] == UPLOADED and "complete" in saved
    assert station.state() == "waiting"
    # The disk takes writes again: the next round writes what the correction changed.
    monkeypatch.setattr(upload_ledger, "write_private_json", real)
    with caplog.at_level(logging.ERROR):
        station.service.round()
    assert "still to be written" not in caplog.text
    saved = json.loads(_ledger_file(station, session).read_text())
    assert saved["takes"] == {} and "complete" not in saved
    assert station.service._ledger.write_unsaved() == 0
    station.service = station.new_service()
    _upload(station)
    assert station.state() == "up_to_date"
    assert station.puts("episode_0/head.mp4") == 2 and _puts(station).count(_name(KEPT, session)) == 2


def test_the_files_beside_the_takes_go_before_the_record_also_when_their_take_left_the_station(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    config = f"{KEPT}/{FILED}/{session.name}/config.yaml"
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.endswith(f"/{config}"))
    _upload(station)
    assert station.state() == "stopped"
    assert station.service._ledger.is_uploaded(session.name, TAKES, f"{session.name}/episode_0")
    # The take's directory is removed to make room, and the backend starts again.
    shutil.rmtree(session / "episode_0")
    station.service = station.new_service()
    station.service.round()
    assert station.state() == "waiting" and _batch_records(station) == [] and config not in station.sent()
    _upload(station)
    assert station.state() == "up_to_date"
    puts = _puts(station)
    assert puts[-2:] == [config, _name(KEPT, session)] and station.puts("episode_0/head.mp4") == 1


def test_a_group_that_left_the_station_before_its_files_were_sent_leaves_the_batch_without_a_record(
    station: Station, tmp_path: Path
):
    session = make_session(station.out)
    add_take(session, 0, "kept", studio="Studio")
    station.set_up()
    station.store.fail(
        5, matches=lambda method, path: method == "PUT" and path.endswith("/20261127_081500/zarr.json")
    )
    _upload(station)
    assert station.state() == "stopped"
    shutil.move(station.out / "Studio", tmp_path / "elsewhere")
    before = len(station.store.requests)
    station.service = station.new_service()
    station.service.set_auto(True)
    station.service.round()
    _upload(station)
    # Nothing can say the group's files arrived, and nothing is tried in a loop.
    assert station.state() == "up_to_date" and len(station.store.requests) == before
    assert _batch_records(station) == []
    # The disk's answer is not kept: a group that is back has its files sent, and the record after them.
    shutil.move(tmp_path / "elsewhere", station.out / "Studio")
    station.service.round()
    assert station.state() == "up_to_date" and _batch_records(station) == [_name(KEPT, session)]


def test_a_take_whose_group_left_the_station_stays_in_the_record_when_another_take_is_corrected(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept", studio="Studio")
    station.set_up()
    _upload(station)
    first = json.loads(station.store.objects[(STAND_IN_BUCKET, _name(KEPT, session))])
    shutil.rmtree(station.out / "Studio")
    station.service.takes_changed(session, ["episode_0"])
    _upload(station)
    assert station.state() == "up_to_date" and _puts(station).count(_name(KEPT, session)) == 2
    second = json.loads(station.store.objects[(STAND_IN_BUCKET, _name(KEPT, session))])
    assert [take["take"] for take in second["uploaded"]] == [take["take"] for take in first["uploaded"]]
    assert station.puts("Studio/20261127_081500/episode_1/head.mp4") == 1


def test_a_copy_still_on_the_station_holds_the_record_back_though_its_take_was_removed(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    station.set_up()
    video = f"/{ALIGNED}/{FILED}/{session.name}/episode_0/head.mp4"
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.endswith(video))
    _upload(station)
    assert station.state() == "stopped" and not station.sent(f"{ALIGNED}/.upload-records/")
    # The take is at the storage and its copy is not; the take's own directory is removed.
    shutil.rmtree(session / "episode_0")
    before = len(station.store.requests)
    station.service = station.new_service()
    station.service.set_auto(True)
    station.service.round()
    _upload(station)
    assert station.state() == "up_to_date" and len(station.store.requests) == before
    assert _batch_records(station) == [] and (station.out / f"{session.name}_aligned" / "episode_0").is_dir()
    # With the copy gone too, nothing of the batch is owed any more: seen by the same run.
    shutil.rmtree(station.out / f"{session.name}_aligned")
    station.service.round()
    assert _batch_records(station) == [_name(KEPT, session)]
    assert station.puts(f"{KEPT}/{FILED}/{session.name}/episode_0/head.mp4") == 1
    record = json.loads(station.store.objects[(STAND_IN_BUCKET, _name(KEPT, session))])
    assert record["counts"]["aligned_copies"] == 0


def test_a_copy_made_since_the_batch_was_looked_at_holds_the_record_back_for_that_send(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.upload_now()
    station.service._look()
    shutil.copytree(session / "episode_0", station.out / f"{session.name}_aligned" / "episode_0")
    station.service._send(station.service._epoch)
    assert station.sent(f"{KEPT}/{FILED}/{session.name}/episode_0/") and _batch_records(station) == []
    _upload(station)
    assert station.state() == "up_to_date"
    assert _batch_records(station) == [_name(ALIGNED, session), _name(KEPT, session)]
    assert _puts(station).count(_name(KEPT, session)) == 1


def test_a_correction_that_comes_while_one_folders_record_is_sent_keeps_the_next_folders_back(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "flagged")
    station.set_up()

    def correct(method: str, path: str) -> None:
        if _record_put(method, path):
            station.store.on_request = None
            station.service.takes_changed(session, ["episode_0"])

    station.store.on_request = correct
    _one_pass(station)
    # The folder whose request was on its way got what was worked out before; no other folder did.
    assert _batch_records(station) == [_name(ASIDE, session)]
    _upload(station)
    assert station.state() == "up_to_date"
    assert _puts(station).count(_name(ASIDE, session)) == 2 and _puts(station).count(_name(KEPT, session)) == 1
    assert (
        station.store.objects[(STAND_IN_BUCKET, _name(ASIDE, session))]
        == station.store.objects[(STAND_IN_BUCKET, _name(KEPT, session))]
    )


@pytest.mark.parametrize("what", ["the batch is reopened", "a record is written into it"])
def test_the_record_stops_going_when_the_batch_changes_between_two_folders(station: Station, what: str):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "flagged")
    station.set_up()

    def change(method: str, path: str) -> None:
        if _record_put(method, path):
            station.store.on_request = None
            if what == "the batch is reopened":
                station.service.observe(recording=False, open_session=session.name)
            else:
                add_take(session, 5, "rejected")

    station.store.on_request = change
    _one_pass(station)
    assert _batch_records(station) == [_name(ASIDE, session)]
    station.service.observe(recording=False, open_session=None)
    _upload(station)
    assert station.state() == "up_to_date"
    records = [
        json.loads(station.store.objects[(STAND_IN_BUCKET, _name(folder, session))]) for folder in (ASIDE, KEPT)
    ]
    assert records[0] == records[1]
    assert records[0]["counts"]["not_sent"] == ({} if what == "the batch is reopened" else {"rejected": 1})


@pytest.mark.parametrize(
    ("name", "value"), [("outcome", ["kept"]), ("outcome", {"kept": 1}), ("outcome", 7), ("episode_id", ["one"])]
)
def test_a_damaged_word_in_the_ledger_counts_for_nothing_and_stops_no_upload(station: Station, name: str, value):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    station.store.objects.pop((STAND_IN_BUCKET, _name(KEPT, session)))
    path = _ledger_file(station, session)
    kept = json.loads(path.read_text())
    kept.pop("complete")
    kept["takes"][f"{session.name}/episode_0"][name] = value
    path.write_text(json.dumps(kept))
    station.service = station.new_service()
    later = make_session(station.out, session_name(clock="100000", tail="later0"))
    add_take(later, 0, "kept")
    _upload(station)
    # The other batch is uploaded with its record; the damaged one is not called complete.
    assert station.state() == "up_to_date" and _batch_records(station) == [_name(KEPT, later)]


def test_a_ledger_record_under_a_name_that_is_no_plain_location_is_not_listed(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    path = _ledger_file(station, session)
    kept = json.loads(path.read_text())
    real = kept["takes"][f"{session.name}/episode_0"]
    kept["takes"]["../elsewhere/episode_9"] = dict(real, episode_id="another")
    kept["takes"]["episode_9"] = dict(real, episode_id="yet another")
    path.write_text(json.dumps(kept))
    before = len(station.store.requests)
    station.service = station.new_service()
    _upload(station)
    assert station.state() == "up_to_date" and len(station.store.requests) == before


def _aligning(tmp_path: Path, stand_in: StandIn, **options) -> tuple[Station, Path]:
    """A station that aligns by itself, with an ended batch of one kept take that has no copy yet."""
    station = Station(tmp_path, stand_in, **{"auto_align": lambda: True, **options})
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    station.service.round()
    return station, session


def test_a_kept_take_whose_copy_is_still_to_be_made_holds_the_record_back_until_the_copy_is_sent(
    tmp_path: Path, stand_in: StandIn
):
    station, session = _aligning(tmp_path, stand_in)
    # The take is there, and nothing of the batch waits: only the aligner still owes it something.
    assert station.sent(f"{KEPT}/{FILED}/{session.name}/episode_0/") and _batch_records(station) == []
    assert station.state() == "up_to_date"
    station.service.round()
    assert _batch_records(station) == []
    shutil.copytree(session / "episode_0", station.out / f"{session.name}_aligned" / "episode_0")
    station.service.round()
    assert _batch_records(station) == [_name(ALIGNED, session), _name(KEPT, session)]
    assert _puts(station).count(_name(KEPT, session)) == 1
    record = json.loads(station.store.objects[(STAND_IN_BUCKET, _name(KEPT, session))])
    assert record["counts"]["aligned_copies"] == 1


def test_a_failure_the_aligner_does_not_try_again_releases_the_batchs_record(tmp_path: Path, stand_in: StandIn):
    station, session = _aligning(tmp_path, stand_in)
    station.service.round()
    assert _batch_records(station) == []
    # The aligner gave the take up: the same run, with nothing else changed, calls the batch complete.
    alignment_state.note_failure(session / "episode_0", alignment_state.RECORD_UNREADABLE)
    station.service.round()
    assert _batch_records(station) == [_name(KEPT, session)]
    record = json.loads(station.store.objects[(STAND_IN_BUCKET, _name(KEPT, session))])
    assert record["counts"]["aligned_copies"] == 0


def test_a_switch_that_cannot_be_read_holds_the_record_back_like_one_that_is_on(tmp_path: Path, stand_in: StandIn):
    def unreadable() -> bool:
        raise OSError(f"cannot read {tmp_path}")

    station, _session = _aligning(tmp_path, stand_in, auto_align=unreadable)
    assert _batch_records(station) == []


@pytest.mark.parametrize(
    "options",
    [
        # Switched off, and a station that aligns nothing: no copy is coming.
        {"auto_align": lambda: False},
        {"auto_align": None},
        # Recorded without the timing the aligner goes by, or with timing that cannot be read: it passes the
        # take by, and records nothing for it.
        {"timing_evidence": lambda _take: False},
        {"timing_evidence": lambda _take: None},
    ],
)
def test_a_take_no_copy_is_coming_for_does_not_hold_the_record_back(tmp_path: Path, stand_in: StandIn, options):
    station, session = _aligning(tmp_path, stand_in, **options)
    assert _batch_records(station) == [_name(KEPT, session)]


def test_a_take_with_the_aligners_timing_holds_the_record_back_and_is_asked_of_once(
    tmp_path: Path, stand_in: StandIn
):
    asked: list[Path] = []

    def evidence(take: Path) -> bool:
        asked.append(take)
        return True

    station, session = _aligning(tmp_path, stand_in, timing_evidence=evidence)
    station.service.round()
    assert _batch_records(station) == [] and asked == [session / "episode_0"]


def test_a_station_that_uploads_no_copies_waits_for_none(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, auto_align=lambda: True)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up(aligned_folder="")
    _upload(station)
    assert _batch_records(station) == [_name(KEPT, session)]


def test_alignment_switched_on_after_the_look_holds_the_record_back_at_the_send(tmp_path: Path, stand_in: StandIn):
    on: list[bool] = [False]
    station = Station(tmp_path, stand_in, auto_align=lambda: on[0])
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.upload_now()
    station.service._look()
    on[0] = True
    station.service._send(station.service._epoch)
    assert station.sent(f"{KEPT}/{FILED}/{session.name}/episode_0/") and _batch_records(station) == []


def test_a_hold_that_comes_while_a_batch_is_sent_sends_no_record_until_the_release(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()

    def hold_once(method: str, path: str) -> None:
        if method == "PUT" and "/episode_0/" in path:
            station.store.on_request = None
            station.service.hold_batch(session.name)

    station.store.on_request = hold_once
    _upload(station)
    assert station.puts("episode_0/head.mp4") == 1 and station.puts("episode_1/") == 0
    assert station.state() == "held_back" and _batch_records(station) == []
    station.service.release_batch(session.name)
    _upload(station)
    assert station.state() == "up_to_date" and _puts(station)[-1] == _name(KEPT, session)
    assert _puts(station).count(_name(KEPT, session)) == 1


def test_a_held_batch_whose_takes_are_all_uploaded_sends_no_record_and_does_not_wait(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _stopped_before_its_record(station)
    assert station.state() == "waiting"
    station.service.hold_batch(session.name)
    # Said at once, before the worker looked again: held back, and as uploaded as its takes are.
    assert station.state() == "held_back"
    assert station.service.describe(True)["batches"][0]["state"] == "uploaded"
    before = len(station.store.requests)
    station.service.set_auto(True)
    _upload(station)
    station.service = station.new_service()
    _upload(station)
    told = station.service.describe(True)
    assert told["state"] == "held_back" and told["waiting"]["takes"] == 0
    # Its takes are all there, so its row says uploaded, and that it is held back.
    assert told["batches"][0]["state"] == "uploaded" and told["batches"][0]["held"] is True
    assert _batch_records(station) == [] and len(station.store.requests) == before
    # Released: the same run sends the record, with no press and no restart.
    station.service.release_batch(session.name)
    station.service.round()
    assert station.state() == "up_to_date" and _batch_records(station) == [_name(KEPT, session)]
    assert station.puts("episode_0/head.mp4") == 1


def test_carry_on_after_a_pause_and_a_hold_sends_the_files_beside_the_takes_and_no_record(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    beside = f"{KEPT}/{FILED}/{session.name}/config.yaml"
    left = threading.Event()

    def pause_once(method: str, path: str) -> None:
        if method == "PUT" and path.split("?", 1)[0].endswith(f"/{beside}"):
            station.store.on_request = None
            station.service.pause()
            # Answered only once the worker left the request behind: it is at the storage, and not noted.
            left.wait(30)

    # Every take is there; the pause comes while the first of the files beside them is on its way.
    station.store.on_request = pause_once
    _upload(station)
    left.set()
    assert station.service._ledger.is_uploaded(session.name, TAKES, f"{session.name}/episode_0")
    assert _batch_records(station) == []
    # Hold back, then Carry on: the files beside the take go, and the batch is not called complete.
    station.service.hold_batch(session.name)
    station.service.resume()
    _upload(station)
    assert station.puts(beside) == 2 and station.state() == "held_back" and _batch_records(station) == []
    station.service.round()
    assert _batch_records(station) == []
    # Released, the record follows, after the files beside the takes were gone through whole.
    (session / "config.yaml").write_text("meta: {corrected: true}\n")
    station.service.release_batch(session.name)
    _upload(station)
    assert station.state() == "up_to_date"
    assert _puts(station)[-2:] == [beside, _name(KEPT, session)] and station.puts(beside) == 3


def test_a_hold_that_comes_while_one_folders_record_is_sent_keeps_the_next_folders_back(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "flagged")
    station.set_up()

    def hold_once(method: str, path: str) -> None:
        if _record_put(method, path):
            station.store.on_request = None
            station.service.hold_batch(session.name)

    station.store.on_request = hold_once
    _upload(station)
    assert len(_batch_records(station)) == 1 and station.service._ledger.completed(session.name) is None
    assert station.state() == "held_back"
    station.service.release_batch(session.name)
    _upload(station)
    assert station.state() == "up_to_date"
    assert _batch_records(station) == [_name(KEPT, session), _name(ASIDE, session)]


def test_a_failure_the_aligner_tries_again_keeps_the_record_back_until_its_tries_ran_out(
    tmp_path: Path, stand_in: StandIn
):
    station, session = _aligning(tmp_path, stand_in)
    take = session / "episode_0"
    for _ in range(alignment_state.MAX_ATTEMPTS - 1):
        failure = alignment_state.note_failure(take, alignment_state.TOOK_TOO_LONG)
        assert alignment_state.next_try(failure) is not None
        station.service.round()
        assert _batch_records(station) == []
    # The last try failed too: the same run calls the batch complete, without the copy.
    assert alignment_state.next_try(alignment_state.note_failure(take, alignment_state.TOOK_TOO_LONG)) is None
    station.service.round()
    assert _batch_records(station) == [_name(KEPT, session)]


def test_a_take_whose_second_try_made_its_copy_gets_one_record(tmp_path: Path, stand_in: StandIn):
    station, session = _aligning(tmp_path, stand_in)
    alignment_state.note_failure(session / "episode_0", alignment_state.TOOK_TOO_LONG)
    station.service.round()
    station.service.round()
    assert _batch_records(station) == []
    shutil.copytree(session / "episode_0", station.out / f"{session.name}_aligned" / "episode_0")
    alignment_state.clear_failure(session / "episode_0")
    station.service.round()
    station.service.round()
    assert _batch_records(station) == [_name(ALIGNED, session), _name(KEPT, session)]
    assert _puts(station).count(_name(KEPT, session)) == _puts(station).count(_name(ALIGNED, session)) == 1


def test_a_hold_that_lands_while_the_look_works_the_record_out_does_not_outlive_its_release(
    tmp_path: Path, stand_in: StandIn, monkeypatch
):
    station, session = _aligning(tmp_path, stand_in)
    service = station.service
    real = service._holds.is_held
    asked: list[str] = []

    def held_from_the_second_question(name: str) -> bool:
        asked.append(name)
        if len(asked) == 2:
            # After the look read the row's hold, and before the record is worked out.
            monkeypatch.setattr(service._holds, "is_held", real)
            service.hold_batch(name)
        return real(name)

    # The aligner gives the take up, so the next look works the record out anew.
    alignment_state.note_failure(session / "episode_0", alignment_state.RECORD_UNREADABLE)
    monkeypatch.setattr(service._holds, "is_held", held_from_the_second_question)
    service._look()
    assert len(asked) == 2 and real(session.name)
    service.round()
    assert station.state() == "held_back" and _batch_records(station) == []
    service.release_batch(session.name)
    service.round()
    assert station.state() == "up_to_date" and _batch_records(station) == [_name(KEPT, session)]


def test_a_mark_on_the_disk_alone_keeps_a_batch_from_being_complete(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _stopped_before_its_record(station)
    service = station.service
    (batch,) = service._batches
    assert service._due_record(batch, service._settings, fresh=True) is not None
    # Put there by nothing the uploader was told of: no row says it, and the record is still not due.
    service._holds.hold(session.name)
    assert batch.row.held is False and service._due_record(batch, service._settings, fresh=True) is None
    service._holds.release(session.name)
    assert service._due_record(batch, service._settings) is not None


def test_a_batch_of_an_earlier_day_that_owes_the_files_beside_its_takes_stays_listed(station: Station):
    session = make_session(station.out, session_name(day=TODAY - datetime.timedelta(days=3)))
    add_take(session, 0, "kept")
    # A take that may still be recovered: the batch is not complete, so no record is due for it.
    add_take(session, 1, "pending")
    station.set_up()
    beside = f"{KEPT}/{FILED}/{session.name}/config.yaml"
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.split("?", 1)[0].endswith(beside))
    _upload(station)
    assert station.state() == "stopped" and beside not in station.sent()
    station.service = station.new_service()
    station.service.round()
    told = station.service.describe(True)
    assert [row["id"] for row in told["batches"]] == [session.name] and told["older_uploaded"] == 0
    assert told["state"] == "waiting"
    assert told["headline"] == "1 batch is waiting to be uploaded: the files beside takes already uploaded."
    _upload(station)
    assert beside in station.sent() and _batch_records(station) == []
    assert station.service.describe(True)["older_uploaded"] == 1


def test_a_copy_made_since_the_look_holds_the_record_back_when_only_the_record_was_to_go(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _stopped_before_its_record(station)
    station.service.upload_now()
    station.service._look()
    shutil.copytree(session / "episode_0", station.out / f"{session.name}_aligned" / "episode_0")
    # Nothing the look kept changed, and the send does not go by what the look kept.
    tried = _puts(station).count(_name(KEPT, session))
    station.service._send(station.service._epoch)
    assert _batch_records(station) == [] and _puts(station).count(_name(KEPT, session)) == tried
    _upload(station)
    assert _batch_records(station) == [_name(ALIGNED, session), _name(KEPT, session)]
    assert _puts(station).count(_name(KEPT, session)) == tried + 1


def test_a_held_batch_gets_a_file_that_was_never_sent_and_not_one_that_changed(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    config, metadata = (f"{KEPT}/{FILED}/{session.name}/{name}" for name in ("config.yaml", GROUP_METADATA))
    assert station.puts(config) == 1 and station.puts(metadata) == 0
    station.service.hold_batch(session.name)
    (session / "config.yaml").write_text("meta: {corrected: true}\n")
    (session / GROUP_METADATA).write_text("{}\n")
    _upload(station)
    _upload(station)
    assert station.puts(metadata) == 1 and station.puts(config) == 1 and station.state() == "held_back"


def test_the_sentence_for_batches_that_wait_with_no_take_says_which_wait_for_files():
    none = {"batches": 2, "takes": 0, "bytes": 0}
    assert status._waiting_sentence(none, 0) == "2 batches are waiting to be uploaded."
    assert status._waiting_sentence(none, 2) == (
        "2 batches are waiting to be uploaded: the files beside takes already uploaded."
    )
    assert status._waiting_sentence(none, 1) == (
        "2 batches are waiting to be uploaded: the files beside takes already uploaded, for 1 of them."
    )
