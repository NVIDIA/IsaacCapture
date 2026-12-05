# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The batch's own record at the storage: sent last and once when a batch is complete, and never before."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from egocap_web.upload_ledger import LEDGER_DIR, TAKES, UPLOADED, Ledger
from tests.backend.conftest import STAND_IN_BUCKET, STAND_IN_KEY_ID
from tests.backend.upload_fakes import FOLDERS, TODAY, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn

KEPT, ALIGNED, ASIDE = FOLDERS["kept_folder"], FOLDERS["aligned_folder"], FOLDERS["flagged_folder"]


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
    record = json.loads(contents.pop())
    take_record = station.store.objects[(STAND_IN_BUCKET, f"{KEPT}/.upload-records/{session.name}/episode_0.json")]
    copy_record = station.store.objects[
        (STAND_IN_BUCKET, f"{ALIGNED}/.upload-records/{session.name}/episode_0.json")
    ]
    flagged_record = station.store.objects[
        (STAND_IN_BUCKET, f"{ASIDE}/.upload-records/{session.name}/episode_1.json")
    ]
    assert record == {
        "egocap_batch_complete": 1,
        "batch": session.name,
        "uploaded": [
            {
                "take": f"{session.name}/episode_0",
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
                "take": f"{session.name}/episode_1",
                "episode": f"{session.name}/episode_1",
                "outcome": "flagged",
                "files": 3,
                "bytes": json.loads(flagged_record)["bytes"],
                "record_sha256": hashlib.sha256(flagged_record).hexdigest(),
            },
        ],
        "not_sent": [
            {"episode": f"{session.name}/episode_2", "why": "rejected"},
            {"episode": f"{session.name}/episode_3", "why": "discarded"},
            {"episode": f"{session.name}/episode_4", "why": "calibration"},
        ],
        "counts": {
            "takes": 5,
            "uploaded": {"kept": 1, "flagged": 1},
            "not_sent": {"rejected": 1, "discarded": 1, "calibration": 1},
            "aligned_copies": 1,
        },
    }
    # Nothing goes again: not at the next round, a press, or a switch that is on.
    before = len(station.store.requests)
    station.service.round()
    _upload(station)
    station.service.set_auto(True)
    station.service.round()
    assert len(station.store.requests) == before


@pytest.mark.parametrize("outcome", ["pending", "rejected"])
def test_a_batch_with_a_pending_take_is_not_called_complete(station: Station, outcome: str):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, outcome)
    station.set_up()
    _upload(station)
    assert station.state() == "up_to_date"
    # A pending take may still be recovered and sent; a rejected one never is.
    assert _batch_records(station) == ([] if outcome == "pending" else [_name(KEPT, session)])


def test_a_batch_with_a_record_that_cannot_be_read_is_not_called_complete(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    (session / ".recording" / "episode_000007.json").write_text("not a record")
    station.set_up()
    _upload(station)
    assert station.service._batches[0].plan.unreadable == 1
    assert station.sent(f"{KEPT}/{session.name}/episode_0/") and _batch_records(station) == []


def test_a_batch_with_a_held_take_is_not_called_complete(station: Station, tmp_path: Path):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    os.link(session / "episode_1" / "head.mp4", tmp_path / "a-second-name.mp4")
    station.set_up()
    _upload(station)
    assert station.state() == "takes_held"
    assert station.sent(f"{KEPT}/{session.name}/episode_0/") and _batch_records(station) == []


def test_a_take_found_held_at_its_send_keeps_the_batch_from_being_called_complete(
    station: Station, tmp_path: Path
):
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
    assert station.sent(f"{KEPT}/{session.name}/episode_0/") and not station.sent(ALIGNED)
    assert _batch_records(station) == []


def test_a_batch_with_a_take_that_stays_waiting_is_not_called_complete_until_it_is_sent(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    # The storage is busy for one take's file until the tries run out: the other take is uploaded.
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.endswith("/episode_1/head.mp4"))
    _upload(station)
    assert station.state() == "stopped" and station.sent(f"{KEPT}/.upload-records/{session.name}/episode_0.json")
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
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.endswith(".batch.json"))
    station.service.round()
    assert station.state() == "stopped" and _batch_records(station) == []
    assert station.service._ledger.is_uploaded(session.name, TAKES, f"{session.name}/episode_1")
    # The backend starts again: nothing of the takes is sent a second time, and the record goes, once.
    station.service = station.new_service()
    station.service.round()
    assert station.state() == "up_to_date"
    assert _batch_records(station) == [_name(KEPT, session), _name(ASIDE, session)]
    assert (
        station.puts("head.mp4") == 2
        and station.puts(f"{KEPT}/.upload-records/{session.name}/episode_0.json") == 1
    )
    before = len(station.store.requests)
    station.service = station.new_service()
    station.service.round()
    station.service.round()
    assert len(station.store.requests) == before


def test_with_the_switch_off_a_record_that_is_due_goes_with_the_next_press(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.store.fail(5, matches=lambda method, path: method == "PUT" and path.endswith(".batch.json"))
    _upload(station)
    station.service = station.new_service()
    station.service.round()
    # Nothing leaves the station unless someone presses; the page counts no take as waiting.
    assert station.state() == "up_to_date" and _batch_records(station) == []
    _upload(station)
    assert _batch_records(station) == [_name(KEPT, session)]


def test_a_take_sent_again_after_a_correction_has_the_batchs_record_sent_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    _upload(station)
    name = _name(KEPT, session)
    first = station.store.objects[(STAND_IN_BUCKET, name)]
    (session / "episode_0" / "zarr.json").write_text(json.dumps({"attributes": {"task_description": "Stack."}}))
    station.service.takes_changed(session, ["episode_0"])
    assert station.service._ledger.completed(session.name) is None
    station.service.round()
    # Not sent while the corrected take waits.
    assert station.state() == "waiting" and _puts(station).count(name) == 1
    _upload(station)
    assert station.state() == "up_to_date"
    puts = _puts(station)
    assert puts.count(name) == 2 and puts[-1] == name
    second = json.loads(station.store.objects[(STAND_IN_BUCKET, name)])
    corrected = station.store.objects[(STAND_IN_BUCKET, f"{KEPT}/.upload-records/{session.name}/episode_0.json")]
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


def test_a_correction_reported_while_the_record_is_sent_is_not_lost(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()

    def correct(method: str, path: str) -> None:
        if method == "PUT" and path.endswith(".batch.json"):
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


def test_a_record_that_cannot_be_noted_stops_the_upload(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    ledger = station.out / LEDGER_DIR

    def block(method: str, path: str) -> None:
        if method == "PUT" and path.endswith(".batch.json"):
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


def _as_an_earlier_build_left_it(station: Station, session: Path) -> None:
    """The batch's upload record with no word of where a take lies and no batch record noted."""
    path = _ledger_file(station, session)
    kept = json.loads(path.read_text())
    kept.pop("complete")
    for entry in kept["takes"].values():
        entry.pop("sent_to")
    path.write_text(json.dumps(kept))
    station.service = station.new_service()


def test_a_batch_uploaded_by_an_earlier_build_gets_its_record_also_when_it_left_the_list(station: Station):
    session = make_session(station.out, session_name(day=TODAY - datetime.timedelta(days=3)))
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    station.store.objects.pop((STAND_IN_BUCKET, _name(KEPT, session)))
    _as_an_earlier_build_left_it(station, session)
    station.service.round()
    told = station.service.describe(True)
    assert told["batches"] == [] and told["older_uploaded"] == 1 and told["state"] == "up_to_date"
    _upload(station)
    assert _batch_records(station) == [_name(KEPT, session)] and station.puts("head.mp4") == 1
    assert station.state() == "up_to_date"


def test_a_take_of_an_earlier_build_counts_only_while_its_settings_were_not_saved_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    _upload(station)
    station.store.objects.pop((STAND_IN_BUCKET, _name(KEPT, session)))
    station.service.save_settings({"speed_limit_mb_s": 1}, "alex", merge=True)
    station.service.start_test()
    station.service.round()
    _as_an_earlier_build_left_it(station, session)
    _upload(station)
    # Nothing says the take lies where these settings point.
    assert station.state() == "up_to_date" and _batch_records(station) == []


def test_the_ledger_keeps_the_batchs_record_until_a_take_changed(tmp_path: Path):
    ledger = Ledger(tmp_path)
    assert ledger.completed("batch") is None and ledger.total_changes("batch") == 0
    assert ledger.record_completed("batch", {"sha256": "digest"}, 0)
    assert Ledger(tmp_path).completed("batch") == {"sha256": "digest"}
    ledger.record("batch", TAKES, "x", {"state": UPLOADED})
    assert ledger.send_again("batch", {"x", "y"}) == 1
    assert ledger.completed("batch") is None and Ledger(tmp_path).completed("batch") is None
    assert ledger.total_changes("batch") == 2
    # Read before the takes changed: what was sent is not kept.
    assert not ledger.record_completed("batch", {"sha256": "digest"}, 1)
    assert ledger.completed("batch") is None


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
    (tmp_path / LEDGER_DIR / "damaged.json").write_text(json.dumps({"schema": 1, "complete": "yes"}))
    assert Ledger(tmp_path).completed("damaged") is None
