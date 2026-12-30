# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The uploader against the stand-in storage: what it sends and where, when it waits, and how it stops."""

from __future__ import annotations

import datetime
import json
import logging
import os
import resource
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.recording.episode_layout import SessionLock
from egocap_web import day_report_routes
from egocap_web import upload_client as client
from egocap_web import upload_service as service_module
from egocap_web import upload_settings as us
from egocap_web import upload_text as text
from egocap_web.session_locks import SessionLocks
from egocap_web.station_uptime import UptimeLog
from egocap_web.upload_keychain import KeyStore
from egocap_web.upload_ledger import LEDGER_DIR
from egocap_web.upload_service import UploadRefused
from egocap_web.upload_unavailable import UNAVAILABLE, UnavailableUpload, started
from recording_service import OutputScan
from tests.backend import qc_takes
from tests.backend.upload_fakes import FILED, FOLDERS, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import UPLOAD_ONLY, Key, StandIn

BUCKET = "example-bucket"
KEY_ID = "example-key-id"


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in)


@pytest.fixture(autouse=True)
def _no_waiting_between_listings(monkeypatch):
    """Listings are read again without the real waits; the waits themselves are tested by name."""
    monkeypatch.setattr(service_module, "_RECHECK_SECONDS", (0.0, 0.0))


def _lists(station: Station) -> int:
    """How many listings the storage was asked for."""
    return sum(1 for method, path, _headers in station.store.requests if method == "GET" and "list-type=2" in path)


def _recordings(station: Station) -> dict[str, str]:
    """Every recorded file with its digest, leaving out upload's own ledger."""
    return {name: digest for name, digest in qc_takes.tree(station.out).items() if not name.startswith(".egocap/")}


def test_the_report_reads_a_batch_again_only_when_one_of_its_records_was_written(station: Station, monkeypatch):
    """The day's report asks for a batch's takes on every read and save; the plan is the worker's cached one."""
    session = make_session(station.out)
    add_take(session, 0, "kept")
    plans: list[str] = []
    real = service_module.plan_batch

    def counted(root: Path, session_path: Path):
        plans.append(session_path.name)
        return real(root, session_path)

    monkeypatch.setattr(service_module, "plan_batch", counted)
    first = station.service.take_states(session.name)
    assert first[f"{session.name}/episode_0"]["state"] == "waiting"
    assert station.service.take_states(session.name) == first
    station.service.round()
    assert plans == [session.name]
    # A take recorded since is a record written since: the batch is read again, and the take is there.
    add_take(session, 1, "kept")
    assert set(station.service.take_states(session.name)) == {
        f"{session.name}/episode_0",
        f"{session.name}/episode_1",
    }
    assert plans == [session.name, session.name]


def _on(method: str, marker: str):
    return lambda sent, path: sent == method and marker in path


# --- what is uploaded, and where --------------------------------------------------------------------------------


def test_each_kind_of_take_goes_to_its_own_folder_and_the_rest_nowhere(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    add_take(session, 1, "flagged")
    add_take(session, 2, "quarantined")
    add_take(session, 3, "rejected")
    add_take(session, 4, "discarded")
    add_take(session, 5, "pending")
    add_take(session, 6, "kept", exempt=True)
    # What the recorder preserved beside the takes, by its own record; and a note someone left there.
    (session / "head_camera_intrinsics.json").write_text("{}")
    (session / ".recording" / "calibration_assets.json").write_text(
        json.dumps({"head_camera_intrinsics.json": "d"})
    )
    (session / "operator-notes.txt").write_text("a note that is nobody's to upload")
    (station.out / "_quarantine" / session.name / "stray.txt").write_text("neither is this")
    before = _recordings(station)
    station.set_up()
    station.service.upload_now()
    station.service.round()
    name = session.name
    kept, aligned, aside = FOLDERS["kept_folder"], FOLDERS["aligned_folder"], FOLDERS["flagged_folder"]
    assert station.sent() == sorted(
        [
            f"{kept}/.upload-records/{FILED}/{name}/episode_0.json",
            f"{kept}/{FILED}/{name}/config.yaml",
            f"{kept}/{FILED}/{name}/head_camera_intrinsics.json",
            f"{kept}/{FILED}/{name}/episode_0/head.mp4",
            f"{kept}/{FILED}/{name}/episode_0/pico/c/0",
            f"{kept}/{FILED}/{name}/episode_0/zarr.json",
            f"{aligned}/.upload-records/{FILED}/{name}/episode_0.json",
            f"{aligned}/{FILED}/{name}/config.yaml",
            f"{aligned}/{FILED}/{name}/episode_0/head.mp4",
            f"{aligned}/{FILED}/{name}/episode_0/pico/c/0",
            f"{aligned}/{FILED}/{name}/episode_0/zarr.json",
            f"{aside}/.upload-records/{FILED}/{name}/episode_1.json",
            f"{aside}/.upload-records/{FILED}/_quarantine/{name}/episode_2.json",
            f"{aside}/{FILED}/{name}/config.yaml",
            f"{aside}/{FILED}/{name}/head_camera_intrinsics.json",
            f"{aside}/{FILED}/{name}/episode_1/head.mp4",
            f"{aside}/{FILED}/{name}/episode_1/pico/c/0",
            f"{aside}/{FILED}/{name}/episode_1/zarr.json",
            f"{aside}/{FILED}/_quarantine/{name}/config.yaml",
            f"{aside}/{FILED}/_quarantine/{name}/zarr.json",
            f"{aside}/{FILED}/_quarantine/{name}/episode_2/head.mp4",
            f"{aside}/{FILED}/_quarantine/{name}/episode_2/pico/c/0",
            f"{aside}/{FILED}/_quarantine/{name}/episode_2/zarr.json",
        ]
    )
    # What arrived is what was recorded, byte for byte, and the list of a take's files says so.
    video = session / "episode_0" / "head.mp4"
    assert station.store.objects[(BUCKET, f"{kept}/{FILED}/{name}/episode_0/head.mp4")] == video.read_bytes()
    listed = json.loads(station.store.objects[(BUCKET, f"{kept}/.upload-records/{FILED}/{name}/episode_0.json")])
    assert listed["take"] == f"{FILED}/{name}/episode_0" and listed["bytes"] == sum(
        file["bytes"] for file in listed["files"]
    )
    assert [file["name"] for file in listed["files"]] == ["head.mp4", "zarr.json", "pico/c/0"]
    # A file the recorder did not write beside the takes is never sent, to any folder.
    assert not any(
        b"nobody's to upload" in body or b"neither is this" in body for body in station.store.objects.values()
    )
    # Uploading read the recordings and changed none of them; nothing was added to a session.
    assert _recordings(station) == before
    described = station.service.describe(True)
    (row,) = described["batches"]
    assert described["state"] == "up_to_date" and row["state"] == "uploaded"
    assert (row["takes"], row["takes_uploaded"], row["copies"], row["copies_uploaded"]) == (3, 3, 1, 1)
    assert row["kinds"] == {"kept": 1, "flagged": 1, "quarantined": 1}
    assert row["never"] == {"rejected": 1, "discarded": 1, "pending": 1, "calibration": 1}
    states = station.service.take_states(name)
    sent = {take: state for take, state in states.items() if state["state"] == "uploaded"}
    assert len(sent) == 3 and all(state["at"] and state["word"].startswith("Uploaded ") for state in sent.values())
    # The takes that are never uploaded are said to be so, in a word of their own.
    never = {take: state for take, state in states.items() if take not in sent}
    assert len(never) == 4 and all(
        state == {"state": "never", "at": None, "word": "Never"} for state in never.values()
    )


def test_the_ledger_is_private_names_no_destination_and_sits_outside_every_session(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    # A key that can only upload: nothing is listed, and the storage's own confirmations stand alone.
    station.store.keys[KEY_ID].may = UPLOAD_ONLY
    station.set_up()
    assert station.service._state.read()["test"]["may_list"] is False
    station.service.upload_now()
    station.service.round()
    assert not any(method == "GET" and "episode_0" in path for method, path, _headers in station.store.requests)
    ledger = station.out / LEDGER_DIR
    (record,) = list(ledger.iterdir())
    assert stat.S_IMODE(os.lstat(record).st_mode) == 0o600 and stat.S_IMODE(os.lstat(ledger).st_mode) == 0o700
    text = record.read_text()
    # The address as host and port together: the port alone is five digits, and a digest can hold the same.
    for value in (f"127.0.0.1:{station.store.port}", BUCKET, *FOLDERS.values(), KEY_ID):
        assert value not in text
    entry = json.loads(text)["takes"][f"{session.name}/episode_0"]
    assert entry["state"] == "uploaded" and entry["files"] == 3 and len(entry["sha256"]) == 64
    assert "done" not in entry and entry["destination"]


def test_without_a_folder_for_them_no_aligned_copy_is_uploaded(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    station.set_up(aligned_folder="")
    station.service.upload_now()
    station.service.round()
    assert not any(name.startswith("aligned") for name in station.sent())
    assert station.service.describe(True)["batches"][0]["copies"] == 0


def test_a_routed_take_keeps_its_studio_and_group_under_the_folder(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", studio="Studio")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    kept = FOLDERS["kept_folder"]
    assert f"{kept}/{FILED}/Studio/20261127_081500/episode_0/head.mp4" in station.sent()
    assert f"{kept}/{FILED}/Studio/20261127_081500/zarr.json" in station.sent()


def test_a_batch_is_complete_only_once_it_has_ended_and_another_recorders_open_one_sends_nothing(
    station: Station,
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    lock = SessionLock(session)
    try:
        station.service.round()
        assert station.sent() == [] and station.service.describe(True)["batches"][0]["open"] is True
        assert station.service.describe(True)["batches"][0]["sentence"].endswith("It is uploaded when it ends.")
    finally:
        lock.release()
    # The recorder's own open session sends its settled takes, and is not called complete.
    station.service.observe(recording=False, open_session=session.name)
    station.service.round()
    sent_open = station.sent()
    assert sent_open != [] and not any(name.endswith(".batch.json") for name in sent_open)
    station.service.observe(recording=False, open_session=None)
    # Its beat changed while it was held, so the first look after that still counts it as open.
    station.service.round()
    assert station.sent() == sent_open
    station.service.round()
    assert any(name.endswith(".batch.json") for name in station.sent()) and station.state() == "up_to_date"


def test_a_batch_whose_end_is_not_known_yet_is_looked_at_again_soon(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, watch_seconds=30.0)
    add_take(make_session(station.out), 0, "kept")
    station.service.round()
    assert station.service._look_again == pytest.approx(30.0)
    # Not open on this station, and not yet seen to have ended: said as neither.
    (row,) = station.service.describe(True)["batches"]
    assert row["open"] is False and row["state"] == "will_wait" and row["sentence"].endswith(text.BATCH_JUST_ENDED)


def test_earlier_days_batches_are_numbered_by_day_and_left_out_once_uploaded(station: Station):
    today = datetime.date.today()
    long_ago = today - datetime.timedelta(days=5)
    add_take(make_session(station.out, session_name(long_ago, "090000", "aaaaaa")), 0, "kept")
    add_take(make_session(station.out, session_name(long_ago, "100000", "bbbbbb")), 0, "discarded")
    add_take(make_session(station.out, session_name(today, "080000", "cccccc")), 0, "kept")
    add_take(make_session(station.out, session_name(today, "090000", "dddddd")), 0, "kept")
    add_take(make_session(station.out, "renamed-by-hand"), 0, "kept")
    station.set_up()
    names = [row["name"] for row in station.service.describe(True)["batches"]]
    assert names == [
        "Earlier batch",
        f"{long_ago.day} {long_ago.strftime('%B')}, batch 1",
        "Today, batch 1",
        "Today, batch 2",
    ]
    assert station.service.describe(True)["waiting"]["batches"] == 4
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    # The old batch that was sent whole is counted; the old one with nothing to send is simply not listed.
    assert [row["name"] for row in described["batches"]] == ["Earlier batch", "Today, batch 1", "Today, batch 2"]
    assert described["older_uploaded"] == 1


# --- when it sends ----------------------------------------------------------------------------------------------


def test_nothing_is_sent_before_the_test_has_passed(station: Station):
    add_take(make_session(station.out), 0, "kept")
    station.service.round()
    assert station.state() == "not_set_up"
    for command in (station.service.upload_now, lambda: station.service.set_auto(True)):
        with pytest.raises(UploadRefused) as refused:
            command()
        assert refused.value.reason == service_module.NOT_READY
    with pytest.raises(UploadRefused) as refused:
        station.service.start_test()
    assert refused.value.reason == service_module.NO_SETTINGS
    with pytest.raises(UploadRefused) as refused:
        station.service.save_key(station.key(), "alex")
    assert refused.value.reason == service_module.NO_SETTINGS
    station.service.save_settings(station.settings(), "alex", merge=False)
    with pytest.raises(UploadRefused) as refused:
        station.service.start_test()
    assert refused.value.reason == service_module.NO_KEY
    station.service.save_key(station.key(), "alex")
    station.service.round()
    assert station.state() == "needs_test" and station.store.requests == []
    with pytest.raises(UploadRefused):
        station.service.upload_now()


def test_with_the_switch_off_batches_wait_for_upload_now(station: Station):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.service.round()
    assert station.state() == "waiting" and station.sent() == []
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.sent() != []
    # What was asked for once is not a standing order: the next batch waits again.
    add_take(make_session(station.out, session_name(clock="100000", tail="later0")), 0, "kept")
    station.service.round()
    assert station.state() == "waiting"


def test_with_the_switch_on_each_batch_is_sent_when_it_ends(station: Station):
    station.set_up()
    station.service.set_auto(True)
    add_take(make_session(station.out), 0, "kept")
    station.service.round()
    # The take's files, its record, the file beside it, and the batch's own record.
    assert station.state() == "up_to_date" and len(station.sent()) == 6
    station.service.set_auto(False)
    assert station.service.describe(True)["auto"]["on"] is False


def test_a_pause_holds_the_queue_until_carry_on(station: Station):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    station.service.pause()
    station.service.round()
    assert station.state() == "paused" and station.sent() == []
    station.service.resume()
    station.service.round()
    assert station.state() == "up_to_date"
    # Upload now lifts a pause too.
    add_take(make_session(station.out, session_name(clock="100000", tail="later0")), 0, "kept")
    station.service.pause()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"


def test_uploading_waits_while_a_take_is_being_recorded(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, look_seconds=0.05)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.service.observe(recording=True, open_session=None)
    station.service.set_auto(True)
    station.service.start()
    try:
        station.wait_for(lambda: station.state() == "paused_recording")
        assert (
            station.sent() == []
            and station.service.describe(True)["line"]["text"] == "Upload paused while recording"
        )
        station.service.observe(recording=False, open_session=None)
        station.wait_for(lambda: station.state() == "up_to_date")
        assert len(station.sent()) == 6
    finally:
        station.service.close()


def test_a_take_that_starts_mid_file_lets_the_parts_in_flight_finish_and_starts_no_new_one(
    tmp_path: Path, stand_in: StandIn
):
    station = Station(tmp_path, stand_in, look_seconds=0.05)
    session = make_session(station.out)
    add_take(session, 0, "kept", size=60_000)
    station.set_up(parts_at_once=2)
    release = threading.Event()

    def take_starts(method: str, path: str) -> None:
        if method == "PUT" and "partNumber=1" in path and "head.mp4" in path:
            station.service.observe(recording=True, open_session=None)
            release.set()

    stand_in.on_request = take_starts
    station.service.set_auto(True)
    station.service.start()
    try:
        assert release.wait(10)
        station.wait_for(lambda: station.state() == "paused_recording")
        # Twelve parts in all; only the ones already in flight when the take began were sent.
        in_flight = station.puts("head.mp4", "partNumber")
        assert 1 <= in_flight <= 3
        assert f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/episode_0/head.mp4" not in station.sent()
        stand_in.on_request = None
        station.service.observe(recording=False, open_session=None)
        station.wait_for(lambda: station.state() == "up_to_date")
    finally:
        station.service.close()
    sent = stand_in.objects[(BUCKET, f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/episode_0/head.mp4")]
    assert sent == (session / "episode_0" / "head.mp4").read_bytes()
    assert station.service._state.read()["in_flight"] == []


# --- large files ------------------------------------------------------------------------------------------------


def test_a_large_file_is_sent_in_parts_and_confirmed(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", size=23_000)
    station.set_up()
    station.service.upload_now()
    station.service.round()
    name = f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/episode_0/head.mp4"
    assert stand_in_object(station, name) == (session / "episode_0" / "head.mp4").read_bytes()
    # 23 KB in parts of 5 KB: five parts, the last one short.
    assert station.puts("head.mp4", "partNumber") == 5 and station.store.parts == {}
    listed = json.loads(
        stand_in_object(station, f"{FOLDERS['kept_folder']}/.upload-records/{FILED}/{session.name}/episode_0.json")
    )
    assert listed["files"][0] == {
        "name": "head.mp4",
        "bytes": 23_000,
        "sha256": qc_takes.tree(session)["episode_0/head.mp4"],
    }


def stand_in_object(station: Station, name: str) -> bytes:
    return station.store.objects[(BUCKET, name)]


def test_a_pause_mid_file_abandons_its_parts_and_carry_on_sends_it_whole(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", size=40_000)
    station.set_up()

    def pause_once(method: str, path: str) -> None:
        if method == "PUT" and "partNumber=2" in path:
            station.store.on_request = None
            station.service.pause()

    station.store.on_request = pause_once
    station.service.upload_now()
    station.service.round()
    assert station.state() == "paused" and station.store.parts == {}
    assert not any(name.endswith("head.mp4") for name in station.sent())
    assert station.service._state.read()["in_flight"] == []
    station.service.resume()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    assert (
        stand_in_object(station, f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/episode_0/head.mp4")
        == (session / "episode_0" / "head.mp4").read_bytes()
    )


def test_parts_that_could_not_be_abandoned_are_abandoned_by_the_next_run(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", size=40_000)
    station.set_up()

    def pause_once(method: str, path: str) -> None:
        if method == "PUT" and "partNumber=2" in path:
            station.store.on_request = None
            station.service.pause()

    station.store.on_request = pause_once
    station.store.fail(1, status=503, code="SlowDown", matches=_on("DELETE", "uploadId"))
    station.service.upload_now()
    station.service.round()
    left = station.service._state.read()["in_flight"]
    assert len(left) == 1 and len(station.store.parts) == 1
    # The storage is busy again when the next run tries: the note stays, and the run goes on.
    station.store.fail(1, status=503, code="SlowDown", matches=_on("DELETE", "uploadId"))
    station.service.resume()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.service._state.read()["in_flight"] == left
    # At the run after that it is abandoned, and a note of something the storage no longer has is dropped too.
    add_take(session, 1, "kept")
    station.service.upload_now()
    station.service.round()
    assert station.store.parts == {} and station.service._state.read()["in_flight"] == []
    station.service._state.change(lambda state: state.update(in_flight=left))
    assert station.service._state.read()["in_flight"] == left
    add_take(session, 2, "kept")
    station.service.upload_now()
    station.service.round()
    assert station.service._state.read()["in_flight"] == []


def test_a_file_the_storage_lost_track_of_is_started_over(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", size=23_000)
    station.set_up()

    def lose_once(method: str, path: str) -> None:
        if method == "PUT" and "partNumber=3" in path:
            station.store.on_request = None
            station.store.parts.clear()

    station.store.on_request = lose_once
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    assert (
        stand_in_object(station, f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/episode_0/head.mp4")
        == (session / "episode_0" / "head.mp4").read_bytes()
    )
    # A storage that keeps losing it stops the upload after the station's number of tries.
    add_take(session, 1, "kept", size=23_000)
    station.store.on_request = lambda method, path: station.store.parts.clear() if "partNumber=3" in path else None
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "stopped" and "losing a file sent in parts" in described["headline"]
    assert station.puts("episode_1/head.mp4", "partNumber=1") == 5


# --- failures that trying again can cure ------------------------------------------------------------------------


def test_a_busy_storage_is_tried_again_and_then_uploading_stops_until_retry_now(station: Station):
    session = make_session(station.out)
    for index in range(3):
        add_take(session, index, "kept")
    station.set_up()
    station.store.fail(2, status=503, code="SlowDown", matches=_on("PUT", "episode_0/head.mp4"))
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 3
    # Five tries, all refused: uploading stops with the takes already sent kept as sent.
    add_take(session, 3, "kept")
    add_take(session, 4, "kept")
    station.store.fail(5, status=503, code="SlowDown", matches=_on("PUT", "episode_4/head.mp4"))
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert (
        described["state"] == "stopped" and described["headline"] == "Uploading stopped: the storage stayed busy."
    )
    assert "stopped at take 5 of 5, after 5 tries. The 4 takes already uploaded are safe" in described["detail"]
    assert described["actions"] == ["upload_now"] and described["batches"][0]["word"] == "Stopped"
    assert station.puts("episode_4/head.mp4") == 5
    # Nothing is tried again at once, also with the switch on: a stop waits minutes before it comes back.
    station.service.set_auto(True)
    station.service.round()
    assert station.puts("episode_4/head.mp4") == 5 and station.state() == "stopped"
    # Retry now carries on from the take that stopped; what was sent is not sent again.
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    assert station.puts("episode_3/head.mp4") == 1 and station.puts("episode_4/head.mp4") == 6


def test_a_take_stopped_part_way_carries_on_without_sending_its_files_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.store.fail(5, status=503, code="SlowDown", matches=_on("PUT", "pico/c/0"))
    station.service.upload_now()
    station.service.round()
    assert station.state() == "stopped"
    entry = json.loads((station.out / LEDGER_DIR / f"{session.name}.json").read_text())["takes"][
        f"{session.name}/episode_0"
    ]
    assert entry["state"] == "partial" and sorted(entry["done"]) == ["head.mp4", "zarr.json"]
    # A file that changed since it was sent is sent again; one that did not is not.
    (session / "episode_0" / "zarr.json").write_text(
        json.dumps({"attributes": {"recording_episode_id": f"{session.name}/episode_0", "changed": True}})
    )
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    assert station.puts("episode_0/head.mp4") == 1 and station.puts("episode_0/zarr.json") == 2


def test_a_part_that_arrives_damaged_is_sent_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", size=23_000)
    station.set_up()
    station.store.damage_next = 1
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    assert (
        stand_in_object(station, f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/episode_0/head.mp4")
        == (session / "episode_0" / "head.mp4").read_bytes()
    )


def test_an_unreachable_storage_stops_the_upload_with_what_to_check(station: Station):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.store.fail(5, cut=True)
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert (
        described["state"] == "stopped"
        and described["headline"] == "Uploading stopped: the storage could not be reached."
    )
    assert described["steps"][-1] == "Press Retry now." and described["line"]["text"] == "Upload needs attention"
    # A passing test lifts the stop.
    station.service.start_test()
    station.service.round()
    assert station.state() == "waiting"


def test_with_a_key_that_may_list_names_and_sizes_are_compared(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    assert station.service._state.read()["test"]["may_list"] is True
    kept = FOLDERS["kept_folder"]

    def shorten(method: str, path: str) -> None:
        if method == "GET" and "episode_1" in path:
            station.store.objects[(BUCKET, f"{kept}/{FILED}/{session.name}/episode_1/head.mp4")] = b"shorter"

    station.store.on_request = shorten
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    # One take's own copy differing sets that take aside; it is no stop.
    assert described["state"] == "takes_held" and described["headline"] == text.takes_set_aside(1)
    assert station.service.take_states(session.name)[f"{session.name}/episode_1"] == {
        "state": "waiting",
        "at": None,
        "word": text.UPLOAD_WORDS["aside"],
    }
    # The take whose listing differed is sent again whole.
    station.store.on_request = None
    station.service.upload_now()
    station.service.round()
    assert (
        station.state() == "up_to_date"
        and station.puts("episode_1/head.mp4") == 2
        and station.puts("episode_0/head.mp4") == 1
    )


def test_a_listing_that_lags_once_is_read_again_and_nothing_is_sent_twice(station: Station, caplog):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    before = _lists(station)
    station.store.omit_from_listings = (1, "episode_0/head.mp4")
    station.service.upload_now()
    with caplog.at_level(logging.INFO):
        station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 1
    # Two reads of the take's listing, and the take's own record was written after them.
    assert _lists(station) - before == 2
    assert any(".upload-records/" in name for name in station.sent())
    assert "list_objects_v2, read 1, 1 page(s), 1 absent, 0 of the wrong size," in caplog.text
    assert "agreed on read 2" in caplog.text
    # Nothing that names the destination or the key is logged.
    assert "example-bucket" not in caplog.text and "example-secret-value" not in caplog.text


def test_a_listing_in_another_order_with_extra_objects_agrees(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    real = client.Storage._call

    def reordered(self, operation, **arguments):
        answer = real(self, operation, **arguments)
        if operation == "list_objects_v2":
            extra = {"Key": arguments["Prefix"] + "stray.bin", "Size": 3}
            answer["Contents"] = [extra, *reversed(answer.get("Contents", []))]
        return answer

    monkeypatch.setattr(client.Storage, "_call", reordered)
    before = _lists(station)
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and _lists(station) - before == 1


def test_a_file_that_stays_absent_is_read_for_a_bounded_number_of_times_and_the_take_goes_again(
    station: Station, monkeypatch
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    waits: list[float] = []
    monkeypatch.setattr(service_module, "_RECHECK_SECONDS", (0.5, 2.0))
    monkeypatch.setattr(station.service, "_sleep", lambda seconds, epoch: waits.append(seconds))
    before = _lists(station)
    station.store.omit_from_listings = (3, "episode_0/head.mp4")
    station.service.upload_now()
    station.service.round()
    # The first read and two more, after 0.5 and 2 seconds; the take is set aside, as before.
    assert waits == [0.5, 2.0] and _lists(station) - before == 3
    assert station.state() == "takes_held"
    # Its progress was forgotten: it is sent again whole once the listing is whole.
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 2


def test_a_file_of_the_wrong_size_that_stays_so_is_read_for_a_bounded_number_of_times(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    kept = FOLDERS["kept_folder"]

    def shorten(method: str, path: str) -> None:
        if method == "GET" and "list-type=2" in path:
            station.store.objects[(BUCKET, f"{kept}/{FILED}/{session.name}/episode_0/head.mp4")] = b"shorter"

    station.store.on_request = shorten
    before = _lists(station)
    station.service.upload_now()
    station.service.round()
    assert station.state() == "takes_held" and _lists(station) - before == 3


def test_stopping_cuts_the_rereading_of_a_listing_short_and_forgets_nothing(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    waits: list[float] = []
    real_sleep = station.service._sleep

    def stopped(seconds: float, epoch: int) -> None:
        waits.append(seconds)
        raise service_module._Stopped

    monkeypatch.setattr(station.service, "_sleep", stopped)
    before = _lists(station)
    station.store.omit_from_listings = (1, "episode_0/head.mp4")
    station.service.upload_now()
    station.service.round()
    # One read, one wait that was cut, no further read, and the take is not set aside or marked damaged.
    assert len(waits) == 1 and _lists(station) - before == 1
    assert station.state() != "takes_held"
    assert not any(".upload-records/" in name for name in station.sent())
    monkeypatch.setattr(station.service, "_sleep", real_sleep)
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 1


def test_a_broken_listing_holds_uploading_and_keeps_progress_so_nothing_is_sent_twice(
    station: Station, monkeypatch
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    real = client.Storage.listing

    def broken(self, prefix):
        raise client.StorageError(client.UNEXPECTED, "ListingIncomplete")

    monkeypatch.setattr(client.Storage, "listing", broken)
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "held" and "test" in described["actions"]
    sent = station.puts("episode_0/")
    assert sent > 0 and not any(".upload-records/" in name for name in station.sent())
    # Once the hold is lifted, the files are not sent again and the take is completed.
    monkeypatch.setattr(client.Storage, "listing", real)
    station.service.start_test()
    station.service.round()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/") == sent
    assert any(".upload-records/" in name for name in station.sent())


def test_transport_failures_and_mismatches_share_one_allowance(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    before = _lists(station)
    # Four of the five tries fail in transport across the reads; the listing is also behind once.
    station.store.fail(3, status=503, code="SlowDown", matches=lambda m, p: m == "GET" and "list-type=2" in p)
    station.store.omit_from_listings = (1, "episode_0/head.mp4")
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 1
    # 3 refused, 1 behind, 1 whole.
    assert _lists(station) - before == 5


def test_rereads_do_not_start_a_fresh_allowance_of_tries(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    reads = [0]

    def count(method: str, path: str) -> None:
        if method == "GET" and "list-type=2" in path:
            reads[0] += 1

    station.store.on_request = count
    # Three refused reads, one that answers but lags, then two more refused: the fifth failure of the
    # allowance ends it. Were each reread to start afresh, a seventh read would follow.
    station.store.fail(
        5,
        status=503,
        code="SlowDown",
        matches=lambda m, p: m == "GET" and "list-type=2" in p and reads[0] != 4,
    )
    station.store.omit_from_listings = (1, "episode_0/head.mp4")
    station.service.upload_now()
    station.service.round()
    assert station.state() == "stopped" and reads[0] == 6
    assert not any(".upload-records/" in name for name in station.sent())


# --- refusals that need someone to act -----------------------------------------------------------------------


def test_a_key_the_storage_no_longer_knows_is_tried_once_and_held(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    del station.store.keys[KEY_ID]
    before = len(station.store.signed_requests())
    station.service.set_auto(True)
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "held" and described["headline"] == "The storage does not know this access key."
    assert described["actions"] == ["replace_key"] and not described["ready"]
    assert len(station.store.signed_requests()) == before + 1
    # Not in a loop: further rounds, Upload now and the test all leave the key unsent.
    for _round in range(3):
        station.service.round()
    with pytest.raises(UploadRefused):
        station.service.upload_now()
    with pytest.raises(UploadRefused) as refused:
        station.service.start_test()
    assert refused.value.reason == service_module.KEY_NOT_ACCEPTED
    assert len(station.store.signed_requests()) == before + 1
    # The hold survives a restart of the backend.
    restarted = station.new_service()
    restarted.round()
    assert restarted.describe(True)["state"] == "held" and len(station.store.signed_requests()) == before + 1
    # Entering a key lifts it; the new key must pass the test before anything is sent.
    station.store.keys["second-key-id"] = Key("second-secret")
    station.service.save_key(station.key("second-key-id", "second-secret"), "sam")
    station.service.round()
    assert station.state() == "needs_test"
    station.service.start_test()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_1/head.mp4") == 1


def test_a_key_that_runs_out_mid_upload_is_removed_and_nothing_is_lost(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.store.keys["dated"] = Key("dated-secret", token="dated-token")
    station.service.save_settings(station.settings(), "alex", merge=False)
    station.service.save_key(station.key("dated", "dated-secret", "dated-token"), "alex")
    station.service.start_test()
    station.service.round()

    def run_out(method: str, path: str) -> None:
        if "episode_1" in path:
            station.store.keys["dated"].expired = True

    station.store.on_request = run_out
    station.service.set_auto(True)
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "key_run_out" and described["headline"] == "The access key has run out."
    assert described["line"]["text"] == "Upload waiting: access key run out"
    assert (
        described["setup"]["key"]["present"] is False
        and "Run out today at" in described["setup"]["key"]["sentence"]
    )
    assert "Cannot be tested with a key that has run out." in described["setup"]["connection"]["sentence"]
    assert station.keychain.items == {}
    assert station.service.take_states(session.name)[f"{session.name}/episode_0"]["state"] == "uploaded"
    # A fresh key carries on from the take that waited; the switch stayed on.
    station.store.on_request = None
    station.store.keys["fresh"] = Key("fresh-secret")
    station.service.save_key(station.key("fresh", "fresh-secret"), "alex")
    station.service.start_test()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 1


def test_a_key_that_has_run_out_fails_the_test_and_is_removed(station: Station):
    station.store.keys["dated"] = Key("dated-secret", token="dated-token", expired=True)
    station.service.save_settings(station.settings(), "alex", merge=False)
    station.service.save_key(station.key("dated", "dated-secret", "dated-token"), "alex")
    station.service.start_test()
    station.service.round()
    assert station.state() == "key_run_out" and station.keychain.items == {}
    # A keychain that will not let go of it: the key is not said to be removed, and it is not sent again.
    station.service.save_key(station.key("dated", "dated-secret", "dated-token"), "alex")
    station.keychain.failing.add("delete")
    station.service.start_test()
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "held" and described["headline"] == "The access key has run out."
    assert described["setup"]["key"]["present"] is True and len(station.keychain.items) == 1
    before = len(station.store.signed_requests())
    with pytest.raises(UploadRefused) as refused:
        station.service.start_test()
    assert refused.value.reason == service_module.KEY_NOT_ACCEPTED
    station.service.round()
    assert len(station.store.signed_requests()) == before


def test_a_folder_that_may_no_longer_be_written_to_holds_the_upload(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "flagged")
    station.set_up()
    station.store.keys[KEY_ID].no_writing_under = (FOLDERS["flagged_folder"],)
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "held"
    assert described["headline"] == "This key may not write to the folder for flagged and quarantined takes."
    assert station.puts("episode_1/head.mp4") == 1
    station.service.round()
    assert station.puts("episode_1/head.mp4") == 1
    # The test says the same, and passing it lifts the hold.
    station.service.start_test()
    station.service.round()
    assert (
        station.state() == "test_failed"
        and "It may write to the other 2 folders." in station.service.describe(True)["detail"]
    )
    station.store.keys[KEY_ID].no_writing_under = ()
    station.service.start_test()
    station.service.round()
    # The press made before the hold does not outlive it: with the switch off, what waits goes at a new press.
    assert station.state() == "waiting" and station.puts("episode_1/head.mp4") == 1
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_1/head.mp4") == 2


def test_a_clock_the_storage_refuses_mid_upload_holds_with_the_difference(station: Station):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.store.clock_ahead_s = -1380
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "held" and described["headline"] == "This computer's clock is 23 minutes off."


# --- this computer's own failures -------------------------------------------------------------------------------


def test_a_take_that_cannot_be_read_is_set_aside_and_a_sessions_own_file_stops_the_upload(
    station: Station, monkeypatch
):
    session = make_session(station.out)
    add_take(session, 0, "kept", size=23_000)
    station.set_up()
    video = session / "episode_0" / "head.mp4"
    video.chmod(0)
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "takes_held" and described["headline"] == text.takes_set_aside(1)
    video.chmod(0o644)
    # A file that is shorter than it was a moment ago is not vouched for either.
    real = os.pread
    monkeypatch.setattr(os, "pread", lambda fd, length, offset: real(fd, length, offset)[:-1])
    station.service.upload_now()
    station.service.round()
    assert station.state() == "takes_held"
    monkeypatch.setattr(os, "pread", real)
    # One that vanishes between the listing and the read, and a group file that cannot be read.
    real_stat = os.stat
    monkeypatch.setattr(
        os,
        "stat",
        lambda path, *a, **k: (
            (_ for _ in ()).throw(OSError()) if str(path).endswith("head.mp4") else real_stat(path, *a, **k)
        ),
    )
    station.service.upload_now()
    station.service.round()
    assert station.state() == "takes_held"
    monkeypatch.setattr(os, "stat", real_stat)
    # A file of the session itself is no one take's: that is still a stop.
    (session / "config.yaml").chmod(0)
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert (
        described["state"] == "stopped" and "could not be read from this computer's disk" in described["headline"]
    )
    assert described["steps"][-1] == "Press Retry now."
    (session / "config.yaml").chmod(0o644)
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"


def test_a_ledger_that_cannot_be_written_stops_the_upload(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    (station.out / ".egocap").mkdir()
    (station.out / LEDGER_DIR).write_text("in the way")
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert (
        described["state"] == "stopped"
        and "the list of what was uploaded could not be written" in described["headline"]
    )
    (station.out / LEDGER_DIR).unlink()
    # The record of a group's files failing is the same kind of stop.
    real = station.service._ledger.record_group
    monkeypatch.setattr(station.service._ledger, "record_group", lambda *a: (_ for _ in ()).throw(OSError()))
    station.service.upload_now()
    station.service.round()
    assert station.state() == "stopped"
    monkeypatch.setattr(station.service._ledger, "record_group", real)
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"


# --- settings and the key ---------------------------------------------------------------------------------------


def test_a_change_of_settings_needs_a_new_test_and_keeps_what_is_not_named(station: Station):
    station.set_up()
    assert station.state() == "up_to_date"
    station.service.save_settings({"region": station.store.region, "parts_at_once": 2}, "sam", merge=True)
    described = station.service.describe(True)
    assert described["state"] == "needs_test" and described["setup"]["key"]["present"] is True
    assert "by sam" in described["setup"]["settings"]["sentence"]
    assert station.service._settings.parts_at_once == 2 and station.service._settings.bucket == BUCKET
    # Without merge every value must be given again.
    with pytest.raises(us.SettingsInvalid):
        station.service.save_settings({"region": "region-1"}, "sam", merge=False)


def test_a_key_is_forgotten_when_the_storage_it_was_entered_for_changes(station: Station):
    station.set_up()
    other = StandIn()
    try:
        station.service.save_settings({"endpoint": other.url}, "sam", merge=True)
    finally:
        other.close()
    described = station.service.describe(True)
    assert described["state"] == "key_dropped" and station.keychain.items == {}
    assert (
        described["setup"]["key"]["present"] is False
        and "when the storage address" in described["setup"]["key"]["sentence"]
    )
    assert station.service.keys_in_memory() is False if hasattr(station.service, "keys_in_memory") else True


def test_the_address_is_not_changed_while_the_keychain_holds_on_to_the_key(station: Station):
    station.set_up()
    station.keychain.failing.add("delete")
    with pytest.raises(UploadRefused) as refused:
        station.service.save_settings({"proxy": "system"}, "sam", merge=True)
    assert refused.value.reason == service_module.KEYCHAIN_FAILED
    assert station.service._settings.proxy == "none" and station.state() == "up_to_date"
    with pytest.raises(UploadRefused):
        station.service.forget_key("sam")
    assert station.service.describe(True)["setup"]["key"]["present"] is True


def test_forgetting_the_key_stops_uploading_and_leaves_the_switch_on(station: Station):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    station.service.forget_key("sam")
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "key_forgotten" and described["auto"]["on"] is True
    assert described["auto"]["sentence"].startswith("On, and waiting for an access key.")
    assert station.keychain.items == {} and station.sent() == []
    assert described["batches"][0]["word"] == "Waiting for a key"
    assert (
        "Forgotten today at" in described["setup"]["key"]["sentence"]
        and "by sam" in described["setup"]["key"]["sentence"]
    )
    # Entering a key and passing the test carries on without touching the switch.
    station.service.save_key(station.key(), "alex")
    station.service.start_test()
    station.service.round()
    assert station.state() == "up_to_date" and station.sent() != []


def test_without_a_keychain_the_key_lives_in_memory_and_is_gone_after_a_restart(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, keychain=False)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    described = station.service.describe(True)
    assert described["setup"]["key"]["where"] == "memory" and [
        notice["id"] for notice in described["notices"]
    ] == ["memory"]
    assert "Held in memory since today at" in described["setup"]["key"]["sentence"]
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    # Nothing on disk holds it: another run of the backend has no key.
    for path in tmp_path.rglob("*"):
        assert not path.is_file() or b"example-secret-value" not in path.read_bytes()
    restarted = station.new_service(KeyStore(lambda: []))
    restarted._drop_lost_key()
    described = restarted.describe(True)
    assert described["state"] == "key_lost" and "held in memory" in described["setup"]["key"]["sentence"]
    # A key in a keychain is not dropped at a restart.
    with_keychain = Station(tmp_path / "other", stand_in)
    with_keychain.set_up()
    again = with_keychain.new_service()
    again._drop_lost_key()
    assert again.describe(True)["setup"]["key"]["present"] is True


def test_a_keychain_that_fails_or_lost_the_key_is_said_and_nothing_is_sent(station: Station):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.keychain.failing.add("get")
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert (
        described["state"] == "held"
        and described["headline"] == "This computer's keychain did not give the access key back."
    )
    assert station.sent() == []
    # The test asks the keychain too; once it answers, a passing test lifts the hold.
    station.service.start_test()
    station.service.round()
    assert station.state() == "held"
    station.keychain.failing.clear()
    station.service.start_test()
    station.service.round()
    # The press made before the keychain failed does not outlive the hold: a new one sends what waits.
    assert station.state() == "waiting" and station.sent() == []
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.sent() != []
    # A key removed from the keychain outside the page: there is none any more.
    add_take(make_session(station.out, session_name(clock="100000", tail="later0")), 0, "kept")
    station.keychain.items.clear()
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert (
        described["state"] == "key_forgotten"
        and "no longer in this computer's keychain" in described["setup"]["key"]["sentence"]
    )
    station.service.save_key(station.key(), "alex")
    station.keychain.items.clear()
    station.service.start_test()
    station.service.round()
    assert station.state() == "key_forgotten"


def test_settings_in_a_refused_place_are_reported_and_tested_as_such(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in)
    (tmp_path / "config" / ".git").mkdir(parents=True)
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "settings_refused" and described["actions"] == ["enter_settings"]
    assert (
        described["headline"] == "The folder for this station's storage settings is inside a source code folder."
    )
    with pytest.raises(us.SettingsRefused):
        station.service.save_settings(station.settings(), "alex", merge=False)
    station.service.start_test()
    station.service.round()
    test = station.service.describe(True)["test"]
    assert test["passed"] is None or test["passed"] is False
    assert station.service._state.read()["test"] is None  # nothing can be kept in a refused place
    # With no settings at all there is nothing to test.
    (tmp_path / "config" / ".git").rmdir()
    station.service._test_wanted = True
    station.service.round()
    assert station.state() == "not_set_up" and station.store.requests == []


def test_a_test_can_be_stopped_and_keeps_what_was_known_before(station: Station):
    station.set_up()
    passed_at = station.service._state.read()["test"]["at"]

    def stop_once(method: str, path: str) -> None:
        if method == "PUT":
            station.store.on_request = None
            station.service.stop_test()

    station.store.on_request = stop_once
    station.service.start_test()
    station.service.round()
    assert station.service._state.read()["test"]["at"] == passed_at and station.service._testing is None
    assert station.state() == "up_to_date"
    # Stopping before it began simply takes the request back.
    station.service.start_test()
    station.service.stop_test()
    before = len(station.store.requests)
    station.service.round()
    assert len(station.store.requests) == before


# --- what changed after it was uploaded -------------------------------------------------------------------------


def test_takes_whose_files_were_rewritten_are_sent_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    add_take(session, 1, "kept")
    routed = make_session(station.out, session_name(clock="100000", tail="routed"))
    add_take(routed, 0, "kept", studio="Studio")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    (session / "config.yaml").write_text("meta: {corrected: true}\n")
    station.service.takes_changed(session, ["episode_0"])
    station.service.takes_changed(station.out / "Studio" / "20261127_081500", ["episode_0"])
    station.service.takes_changed(station.out / "no such group", ["episode_0"])
    station.service.round()
    assert station.state() == "waiting" and station.service.describe(True)["waiting"]["takes"] == 2
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    # The corrected take and its aligned copy went again, with the group's rewritten file; the other take did not.
    assert station.puts(f"incoming/bench/{FILED}/{session.name}/episode_0/head.mp4") == 2
    assert station.puts(f"aligned/bench/{FILED}/{session.name}/episode_0/head.mp4") == 2
    assert station.puts(f"incoming/bench/{FILED}/{session.name}/episode_1/head.mp4") == 1
    assert station.puts("Studio/20261127_081500/episode_0/head.mp4") == 2
    assert (
        stand_in_object(station, f"incoming/bench/{FILED}/{session.name}/config.yaml")
        == b"meta: {corrected: true}\n"
    )


# --- the worker thread ------------------------------------------------------------------------------------------


def test_the_worker_keeps_going_after_a_round_that_failed_and_stops_when_closed(
    tmp_path: Path, stand_in: StandIn, caplog, monkeypatch
):
    station = Station(tmp_path, stand_in, look_seconds=0.02)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    real, failures = station.service.round, []

    def failing_once() -> None:
        if not failures:
            failures.append(1)
            raise RuntimeError("with a value in it")
        real()

    monkeypatch.setattr(station.service, "round", failing_once)
    with caplog.at_level(logging.DEBUG):
        station.service.start()
        station.service.set_auto(True)
        station.wait_for(lambda: station.state() == "up_to_date")
        station.service.close()
    assert not station.service._thread.is_alive()
    assert "an upload round failed (RuntimeError)" in caplog.text and "with a value in it" not in caplog.text
    # Closing one that was never started is not an error.
    Station(tmp_path / "other", stand_in).service.close()


def _other_threads() -> set[threading.Thread]:
    """Threads that would keep the interpreter from exiting."""
    return {
        thread for thread in threading.enumerate() if not thread.daemon and thread is not threading.main_thread()
    }


@pytest.mark.parametrize("silent_at", ["a part", "a whole file", "the first request"])
def test_closing_does_not_wait_for_a_storage_that_stopped_answering(tmp_path: Path, stand_in: StandIn, silent_at):
    station = Station(tmp_path, stand_in, look_seconds=0.02)
    session = make_session(station.out)
    add_take(session, 0, "kept", size=60_000)
    # The client itself would wait two minutes for an answer.
    station.set_up(read_timeout_s=120)
    marker = {"a part": "partNumber=2", "a whole file": "zarr.json", "the first request": "head.mp4?uploads"}[
        silent_at
    ]
    reached = threading.Event()

    def note(method: str, path: str) -> None:
        if marker in path:
            reached.set()

    stand_in.on_request = note
    stand_in.fail(1, hang=60.0, matches=lambda method, path: marker in path)
    before = _other_threads()
    station.service.set_auto(True)
    station.service.start()
    assert reached.wait(10)
    began = time.monotonic()
    station.service.close()
    assert time.monotonic() - began < 1.5
    # The worker is gone, and nothing it left behind would keep the backend's process from ending.
    assert not station.service._thread.is_alive() and _other_threads() == before
    stand_in.on_request = None
    if silent_at != "a whole file":
        # A file in parts was not abandoned (that would have been one more request to wait for): it stays
        # noted, and the next run abandons it before it sends anything.
        assert len(station.service._state.read()["in_flight"]) <= 1
    assert not any(name.endswith("head.mp4") for name in station.sent()) or silent_at == "a whole file"
    stand_in.faults.clear()
    restarted = station.new_service()
    restarted.round()
    assert restarted.describe(True)["state"] == "up_to_date" and restarted._state.read()["in_flight"] == []
    assert (
        stand_in.objects[(BUCKET, f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/episode_0/head.mp4")]
        == (session / "episode_0" / "head.mp4").read_bytes()
    )


def test_a_pause_whose_clean_up_gets_no_answer_does_not_hold_the_shutdown(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, look_seconds=0.02)
    add_take(make_session(station.out), 0, "kept", size=60_000)
    station.set_up(read_timeout_s=120)
    asked = threading.Event()

    def pause_then_note(method: str, path: str) -> None:
        if method == "PUT" and "partNumber=2" in path:
            station.service.pause()
        if method == "DELETE" and "uploadId" in path:
            asked.set()

    stand_in.on_request = pause_then_note
    stand_in.fail(1, hang=60.0, matches=_on("DELETE", "uploadId"))
    station.service.upload_now()
    station.service.start()
    # The pause abandons the file in parts; the storage does not answer that request.
    assert asked.wait(10)
    began = time.monotonic()
    station.service.close()
    assert time.monotonic() - began < 1.5 and not station.service._thread.is_alive()
    assert len(station.service._state.read()["in_flight"]) == 1


def test_the_workers_threads_are_scheduled_below_the_recorder_where_that_is_per_thread(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "setpriority", lambda *args: calls.append(args), raising=False)
    monkeypatch.setattr(os, "PRIO_PROCESS", 0, raising=False)
    service_module._lower_priority()
    assert calls == [(0, threading.get_native_id(), 10)]
    monkeypatch.setattr(os, "setpriority", lambda *args: (_ for _ in ()).throw(OSError()), raising=False)
    service_module._lower_priority()
    # Elsewhere the call would lower the whole process, recorder included, so it is not made.
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "setpriority", lambda *args: calls.append(args), raising=False)
    service_module._lower_priority()
    assert len(calls) == 1


def test_no_core_file_is_written_once_a_key_is_held(monkeypatch):
    limits: list[tuple] = []
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1000, 2000))
    monkeypatch.setattr(resource, "setrlimit", lambda which, limit: limits.append((which, limit)))
    service_module._no_core_dumps()
    assert limits == [(resource.RLIMIT_CORE, (0, 2000))]
    monkeypatch.setattr(resource, "setrlimit", lambda which, limit: (_ for _ in ()).throw(ValueError()))
    service_module._no_core_dumps()


def test_a_system_with_no_core_file_limit_still_has_upload(monkeypatch):
    """Windows has no ``resource`` module: the uploader is imported and run there without the limit."""
    monkeypatch.setattr(service_module, "resource", None)
    service_module._no_core_dumps()


def test_tries_are_spaced_further_apart_each_time_and_never_the_same():
    waits = [service_module._backoff(attempt) for attempt in (1, 2, 3, 10)]
    assert (
        1.0 <= waits[0] <= 2.0 and 2.0 <= waits[1] <= 4.0 and 4.0 <= waits[2] <= 8.0 and 30.0 <= waits[3] <= 60.0
    )


def test_a_state_that_cannot_be_saved_is_logged_and_does_not_end_the_worker(station: Station, caplog):
    station.set_up()
    (station.config.parent.parent / ".git").mkdir()
    with caplog.at_level(logging.ERROR):
        station.service._change_state(lambda state: state.update(paused=True))
    assert "upload's state could not be saved (SettingsRefused)" in caplog.text


def test_a_request_that_waits_to_be_tried_again_is_shown_and_can_be_stopped(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, look_seconds=0.02, backoff=lambda attempt: 30.0)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    stand_in.fail(1, status=503, code="SlowDown", matches=_on("PUT", "head.mp4"))
    station.service.set_auto(True)
    station.service.start()
    try:
        station.wait_for(lambda: station.state() == "trying_again")
        described = station.service.describe(True)
        assert described["headline"].startswith("The storage is busy. Trying again in ")
        assert "This is try 2 of 5." in described["detail"] and described["batches"][0]["word"] == "Trying again"
        # A pause does not wait out the thirty seconds.
        station.service.pause()
        station.wait_for(lambda: station.state() == "paused", seconds=3)
    finally:
        station.service.close()


def test_a_session_or_file_that_went_away_since_the_listing_is_passed_over(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    gone = station.out.resolve() / "session_20261127-000000_gone00"
    assert station.service._plan(gone).takes == ()
    monkeypatch.setattr(service_module, "take_files", lambda directory: [("gone", directory / "gone")])
    station.service._sizes.clear()
    station.service.round()
    assert station.service.describe(True)["batches"][0]["bytes"] == 0


def test_a_damaged_upload_record_means_the_batch_is_sent_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    (station.out / LEDGER_DIR / f"{session.name}.json").write_text("not a record")
    restarted = station.new_service()
    restarted.upload_now()
    restarted.round()
    assert restarted.describe(True)["state"] == "up_to_date" and station.puts("episode_0/head.mp4") == 2


# --- found by the review ----------------------------------------------------------------------------------------


def test_settings_key_and_test_sent_one_after_the_other_always_run_the_test(tmp_path: Path, stand_in: StandIn):
    # What "Save and test" sends, with the worker running as it does in the application. A round that began
    # for the first command must not take the test for itself and drop it as out of date.
    for attempt in range(25):
        station = Station(tmp_path / f"station-{attempt}", stand_in, look_seconds=0.05)
        station.service.start()
        try:
            station.service.save_settings(station.settings(), "alex", merge=False)
            station.service.save_key(station.key(), "alex")
            station.service.start_test()
            station.wait_for(
                lambda: station.service._state.read()["test"] is not None and station.service._testing is None
            )
            assert station.state() == "up_to_date", f"attempt {attempt}: {station.state()}"
        finally:
            station.service.close()


def test_upload_now_pressed_before_a_batch_is_known_to_have_ended_is_not_lost(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, watch_seconds=0.3, look_seconds=0.05)
    station.service.save_settings(station.settings(), "alex", merge=False)
    station.service.save_key(station.key(), "alex")
    station.service.start_test()
    station.service.start()
    try:
        station.wait_for(lambda: station.state() == "up_to_date")
        # A batch ends, and Upload now is pressed at once: its end is known only a watch time later.
        add_take(make_session(station.out), 0, "kept")
        station.service.upload_now()
        station.wait_for(lambda: station.sent() != [] and station.state() == "up_to_date")
        # The press is used up once the worker has looked again and found nothing more to send, which is a
        # moment after the take is seen at the storage: waited for here, while the worker still runs.
        station.wait_for(lambda: station.service._requested is False)
    finally:
        station.service.close()


def test_a_press_stays_wanted_only_while_a_batchs_end_is_unknown_and_the_press_is_fresh(station: Station):
    station.set_up()
    station.service.upload_now()
    station.service._look_again = 1.0
    assert station.service._send(station.service._epoch) is False and station.service._requested is True
    station.service._requested_until = 0.0
    assert station.service._send(station.service._epoch) is False and station.service._requested is False


def test_an_uploader_that_cannot_be_built_told_or_started_leaves_a_stand_in(station: Station, caplog):
    told: list[object] = []
    assert started(lambda: station.service, told.append) is station.service
    assert told == [station.service] and station.service._thread.is_alive()
    station.service.close()

    def fail(*_arguments):
        raise RuntimeError("with a path in it")

    class CannotStart:
        def start(self) -> None:
            raise RuntimeError("no thread to be had")

    with caplog.at_level(logging.ERROR):
        for make, tell in ((fail, told.append), (lambda: station.service, fail), (CannotStart, told.append)):
            assert isinstance(started(make, tell), UnavailableUpload)
    assert caplog.text.count("upload could not start (RuntimeError); recording is not affected") == 3
    assert "with a path in it" not in caplog.text


def test_the_stand_in_answers_the_page_and_refuses_every_command():
    stand_in_upload = UnavailableUpload()
    told = stand_in_upload.describe(True)
    assert told["state"] == "unavailable" and told["actions"] == [] and told["ready"] is False
    assert stand_in_upload.describe(False, "address")["notices"][0]["id"] == "address"
    stand_in_upload.observe(recording=True, open_session=None)
    stand_in_upload.start()
    stand_in_upload.close()
    stand_in_upload.takes_changed(Path("anywhere"), ["episode_0"])
    assert stand_in_upload.take_states("a session") is None
    for command in ("save_settings", "save_key", "forget_key", "set_auto", "upload_now", "pause", "resume"):
        with pytest.raises(UploadRefused) as refused:
            getattr(stand_in_upload, command)("anything", by="anyone")
        assert refused.value.reason == UNAVAILABLE


def test_a_worker_whose_first_look_at_its_state_fails_still_runs(
    tmp_path: Path, stand_in: StandIn, monkeypatch, caplog
):
    station = Station(tmp_path, stand_in, look_seconds=0.02)
    add_take(make_session(station.out), 0, "kept")
    monkeypatch.setattr(station.service, "_drop_lost_key", lambda: (_ for _ in ()).throw(TypeError("a value")))
    with caplog.at_level(logging.ERROR):
        station.service.start()
        try:
            station.wait_for(lambda: station.service.describe(True)["batches"] != [])
        finally:
            station.service.close()
    assert "could not be looked at (TypeError)" in caplog.text and "a value" not in caplog.text


def test_a_key_is_forgotten_when_settings_are_entered_and_the_old_ones_cannot_be_read(station: Station):
    station.set_up()
    (station.config / us.SETTINGS_FILE_NAME).write_text("damaged")
    station.service.round()
    assert station.state() == "settings_refused" and len(station.keychain.items) == 1
    # Nobody can say that what is entered now is the storage the key was entered for.
    other = StandIn()
    try:
        station.service.save_settings(station.settings(endpoint=other.url), "sam", merge=False)
        station.service.round()
        assert other.requests == []
    finally:
        other.close()
    described = station.service.describe(True)
    assert described["state"] == "key_dropped" and station.keychain.items == {}
    assert described["setup"]["key"]["present"] is False


def test_a_keychain_that_cannot_be_reached_is_never_taken_for_a_station_without_a_key(station: Station):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    reachable = station.keys._keychains
    # The services run in a session without the login's keychain: none is listed.
    station.keys._keychains = lambda: []
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "held" and described["setup"]["key"]["present"] is True
    assert described["headline"] == "This computer's keychain did not give the access key back."
    # Forget key does not say removed, and a changed address is refused: the key is still in the keychain.
    with pytest.raises(UploadRefused) as refused:
        station.service.forget_key("sam")
    assert refused.value.reason == service_module.KEYCHAIN_FAILED
    with pytest.raises(UploadRefused) as refused:
        station.service.save_settings({"endpoint": "https://storage.example.com"}, "sam", merge=True)
    assert refused.value.reason == service_module.KEYCHAIN_FAILED
    assert station.service._settings.endpoint == station.store.url and len(station.keychain.items) == 1
    assert station.service.describe(True)["setup"]["key"]["present"] is True
    # With the keychain back, a test lifts the hold and, the switch being on, uploading resumes by itself.
    station.keys._keychains = reachable
    station.service.start_test()
    station.service.round()
    assert station.state() == "up_to_date" and station.sent() != []
    assert station.service.describe(True)["notices"] == []


def test_a_key_that_ran_out_stays_recorded_while_the_keychain_cannot_be_reached(station: Station):
    add_take(make_session(station.out), 0, "kept")
    station.store.keys["dated"] = Key("dated-secret", token="dated-token")
    station.service.save_settings(station.settings(), "alex", merge=False)
    station.service.save_key(station.key("dated", "dated-secret", "dated-token"), "alex")
    station.service.start_test()
    station.service.round()
    station.store.keys["dated"].expired = True
    station.keychain.failing.add("delete")
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "held" and described["headline"] == "The access key has run out."
    assert described["setup"]["key"]["present"] is True and len(station.keychain.items) == 1


def _report_app(station: Station) -> TestClient:
    """The day report's routes over the station's recordings and its uploader, as the application wires them."""
    app = FastAPI()
    app.include_router(day_report_routes.router)
    recorder = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(service=None, active_operation=None),
        # A correction holds the session closed to recorders by the recorder's own rule.
        hold_closed_session=lambda session: OutputScan(watch_seconds=0.0).held_closed(session),
    )
    app.state.recording_context = SimpleNamespace(control_token="t" * 43, coordinator=recorder)
    app.state.station_service = SimpleNamespace(label=lambda: "Bench A")
    app.state.station_uptime = UptimeLog(station.out / "station_status")
    app.state.recording_output_root = station.out
    app.state.session_locks = SessionLocks()
    app.state.upload = station.service
    return TestClient(app, headers={"X-Control-Token": "t" * 43})


def _task_at(station: Station, name: str) -> str:
    return json.loads(station.store.objects[(BUCKET, name)])["attributes"]["task_description"]


def test_a_task_corrected_while_that_take_is_being_sent_is_sent_again(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    report = _report_app(station)
    corrected: list[int] = []

    def correct_now(method: str, path: str) -> None:
        # The take's own metadata has been sent; a later file of the same take is arriving now.
        if method == "PUT" and path.endswith("/episode_0/pico/c/0") and not corrected:
            body = {"session": session.name, "episodes": "0", "task": "Pour juice (corrected)."}
            corrected.append(report.post("/api/day-report/correct", json=body).status_code)

    station.store.on_request = correct_now
    station.service.upload_now()
    station.service.round()
    assert corrected == [200]
    # Under the folder of the task it was corrected to: what was on its way under the old one does not count.
    remote = f"{FOLDERS['kept_folder']}/Pour_juice_corrected-081b7616/{session.name}/episode_0/zarr.json"
    assert _task_at(station, remote) == "Pour juice (corrected)."
    assert json.loads((session / "episode_0" / "zarr.json").read_text())["attributes"][
        "task_description"
    ] == _task_at(station, remote)
    assert station.state() == "up_to_date" and station.puts("episode_0/zarr.json") == 2
    assert station.service.take_states(session.name)[f"{session.name}/episode_0"]["state"] == "uploaded"
    # The take that was not corrected went once.
    assert station.puts("episode_1/zarr.json") == 1


def test_a_take_reported_as_rewritten_mid_send_goes_again_whole_whatever_its_files_look_like(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()

    def report_once(method: str, path: str) -> None:
        if method == "PUT" and path.endswith("/episode_0/pico/c/0"):
            station.store.on_request = None
            station.service.takes_changed(session, ["episode_0"])

    station.store.on_request = report_once
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    assert station.puts("episode_0/head.mp4") == 2 and station.puts("episode_0/zarr.json") == 2


@pytest.mark.parametrize("change", ["rewritten", "added", "removed"])
def test_a_file_that_changed_while_its_take_was_sent_keeps_the_take_from_being_recorded_as_uploaded(
    station: Station, change
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    take = session / "episode_0"
    (take / "extra.bin").write_bytes(b"there from the start")
    station.set_up()

    def change_once(method: str, path: str) -> None:
        if method == "PUT" and path.endswith("/episode_0/pico/c/0"):
            station.store.on_request = None
            if change == "rewritten":
                (take / "zarr.json").write_text(
                    json.dumps(
                        {
                            "attributes": {
                                "recording_episode_id": f"{session.name}/episode_0",
                                "task_description": "Changed.",
                            }
                        }
                    )
                )
            elif change == "added":
                (take / "late.bin").write_bytes(b"written after the listing")
            else:
                (take / "extra.bin").unlink()

    station.store.on_request = change_once
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    prefix = f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/episode_0/"
    listed = json.loads(
        station.store.objects[
            (BUCKET, f"{FOLDERS['kept_folder']}/.upload-records/{FILED}/{session.name}/episode_0.json")
        ]
    )
    on_disk = sorted(path.relative_to(take).as_posix() for path in take.rglob("*") if path.is_file())
    # The list of the take's files that says it is complete names what is on disk now, no more and no less.
    assert sorted(file["name"] for file in listed["files"]) == on_disk
    if change == "rewritten":
        assert _task_at(station, prefix + "zarr.json") == "Changed." and station.puts("episode_0/zarr.json") == 2
    if change == "added":
        assert station.store.objects[(BUCKET, prefix + "late.bin")] == b"written after the listing"
    # What did not change was sent once.
    assert station.puts("episode_0/head.mp4") == 1


def test_a_file_that_vanishes_between_the_sending_and_the_last_look_is_a_difference(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    real, vanished = os.stat, []

    def stat_once_missing(path, *arguments, **named):
        # The second look at this file, after everything was sent, finds it gone for a moment.
        if str(path).endswith("episode_0/pico/c/0") and station.puts("episode_0.json") == 1 and not vanished:
            vanished.append(path)
            raise FileNotFoundError(path)
        return real(path, *arguments, **named)

    monkeypatch.setattr(os, "stat", stat_once_missing)
    station.service.upload_now()
    station.service.round()
    assert vanished and station.state() == "up_to_date" and station.puts("episode_0.json") == 2


def test_a_batch_reopened_while_it_waits_in_the_queue_is_not_sent(station: Station):
    first = make_session(station.out, session_name(clock="080000", tail="first0"))
    add_take(first, 0, "kept")
    second = make_session(station.out, session_name(clock="090000", tail="second"))
    add_take(second, 0, "kept")
    station.set_up()
    held: list[SessionLock] = []

    def reopen(method: str, path: str) -> None:
        if method == "PUT" and "first0" in path and not held:
            # The recorder reopens the second batch while the first is being sent.
            held.append(SessionLock(second))

    station.store.on_request = reopen
    station.service.upload_now()
    station.service.round()
    try:
        assert any("first0" in name for name in station.sent())
        assert not any("second" in name for name in station.sent())
    finally:
        held[0].release()


def test_settings_no_client_can_be_built_from_fail_the_test_and_hold_an_upload(
    station: Station, monkeypatch, caplog
):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    real = client.Storage

    def refuse(*_arguments, **_named):
        raise ValueError("Invalid endpoint: https://storage.example.com")

    monkeypatch.setattr(client, "Storage", refuse)
    with caplog.at_level(logging.DEBUG):
        station.service.upload_now()
        station.service.round()
        held = station.service.describe(True)
        station.service.start_test()
        station.service.round()
    assert (
        held["state"] == "held" and held["headline"] == "The storage settings cannot be used to reach a storage."
    )
    tested = station.service.describe(True)
    assert tested["state"] == "test_failed" and tested["actions"] == ["change_settings", "test"]
    first = tested["test"]["groups"][0]["checks"][0]
    assert (first["id"], first["state"], first["word"]) == ("settings", "failed", "Not usable")
    assert (
        "storage.example.com" not in caplog.text
        and "the storage client could not be built (ValueError)" in caplog.text
    )
    # The certificate authority's file that cannot be put in place is the same finding.
    monkeypatch.setattr(client, "Storage", real)
    monkeypatch.setattr(
        station.service._settings_store, "ca_file", lambda settings: (_ for _ in ()).throw(OSError())
    )
    station.service.start_test()
    station.service.round()
    assert station.service.describe(True)["test"]["groups"][0]["checks"][0]["word"] == "Not usable"


def test_a_ledger_that_cannot_be_written_does_not_fail_the_word_that_takes_changed(station: Station, caplog):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    ledger = station.out / LEDGER_DIR
    ledger.chmod(0o500)
    try:
        with caplog.at_level(logging.ERROR):
            station.service.takes_changed(session, ["episode_0"])
    finally:
        ledger.chmod(0o700)
    assert "the upload record could not be written (PermissionError)" in caplog.text
    # Noted in memory all the same: the take is sent again by this run of the backend.
    station.service.round()
    assert station.service.describe(True)["waiting"]["takes"] == 1


def test_progress_that_cannot_be_noted_stops_the_upload(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()

    def change_and_block(method: str, path: str) -> None:
        if method == "PUT" and path.endswith("/episode_0/pico/c/0"):
            station.store.on_request = None
            (session / "episode_0" / "late.bin").write_bytes(b"written after the listing")
            (station.out / ".egocap").mkdir(exist_ok=True)
            (station.out / LEDGER_DIR).write_text("in the way")

    station.store.on_request = change_and_block
    station.service.upload_now()
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "stopped" and "could not be written" in described["headline"]


def test_an_abandoning_that_takes_a_while_is_waited_for_and_one_that_fails_stays_noted(station: Station):
    add_take(make_session(station.out), 0, "kept", size=40_000)
    station.set_up()

    def pause_once(method: str, path: str) -> None:
        if method == "PUT" and "partNumber=2" in path:
            station.store.on_request = None
            station.service.pause()

    station.store.on_request = pause_once
    # The storage takes its time over the request that abandons the file, and then cuts the connection.
    station.store.fail(1, hang=0.35, matches=_on("DELETE", "uploadId"))
    station.service.upload_now()
    station.service.round()
    assert station.state() == "paused" and len(station.service._state.read()["in_flight"]) == 1


def test_a_key_that_may_not_abandon_parts_does_not_leave_their_names_noted_for_good(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", size=40_000)
    station.store.keys[KEY_ID].may = frozenset({"put", "list"})
    station.set_up()

    def pause_once(method: str, path: str) -> None:
        if method == "PUT" and "partNumber=2" in path:
            station.store.on_request = None
            station.service.pause()

    station.store.on_request = pause_once
    station.service.upload_now()
    station.service.round()
    assert len(station.service._state.read()["in_flight"]) == 1
    # The next run asks once more, is refused again, and lets the note go; the file itself is sent whole.
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.service._state.read()["in_flight"] == []


def test_a_read_of_the_settings_that_began_before_a_save_does_not_put_the_older_ones_back(
    station: Station, monkeypatch
):
    station.set_up(test=False)
    service, store = station.service, station.service._settings_store
    reading, go_on = threading.Event(), threading.Event()
    real_load = store.load

    def slow_load():
        loaded = real_load()
        reading.set()
        go_on.wait(5)
        return loaded

    monkeypatch.setattr(store, "load", slow_load)
    reader = threading.Thread(target=service.round)
    reader.start()
    assert reading.wait(5)
    # The worker's round holds the older settings in its hand. A save, then a key for what was saved, arrive now.
    saver = threading.Thread(
        target=lambda: (
            service.save_settings({"proxy": "system"}, "alex", merge=True),
            service.save_key(station.key(), "alex"),
        )
    )
    saver.start()
    time.sleep(0.05)
    go_on.set()
    reader.join(5)
    saver.join(5)
    # The key was entered for the saved settings and is kept: the round did not take it for another server's.
    described = service.describe(True)
    assert described["state"] == "needs_test" and described["setup"]["key"]["present"] is True
