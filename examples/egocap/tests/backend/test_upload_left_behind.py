# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Requests a stopped run left on their way.

A command that makes a run out of date lets the worker give up waiting at once, and the request it was waiting
for may still reach the storage. Nothing new is sent before that request has come in, so an older request can
never land after a newer one for the same name and put old content back under a take recorded as uploaded.
Closing the backend waits for nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import pytest

from egocap_web import upload_service as service_module
from tests.backend.conftest import STAND_IN_BUCKET
from tests.backend.upload_fakes import FILED, FOLDERS, Station, add_take, make_session
from tests.support.s3_stand_in import StandIn


def _correct_studio(take: Path, studio: str) -> None:
    """Rewrite a take's studio as the correction does: a new file put in the old one's place. A label that
    leaves the take's name at the storage as it is, so the old request and the new one are for one object."""
    stamped = json.loads((take / "zarr.json").read_text())
    stamped["attributes"]["studio"] = studio
    staged = take / "zarr.json.tmp"
    staged.write_text(json.dumps(stamped))
    os.replace(staged, take / "zarr.json")


def test_a_slow_request_of_a_stopped_run_lands_before_anything_new_is_sent(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, look_seconds=0.1)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    take = session / "episode_0"
    station.set_up()
    arrived, let_through = threading.Event(), threading.Event()
    name = f"{FOLDERS['kept_folder']}/{FILED}/{session.name}/episode_0/zarr.json"

    def slow_first(method: str, path: str) -> None:
        # The first PUT of the take's metadata crawls, as over a slow link; later ones do not.
        if method == "PUT" and path.endswith("/episode_0/zarr.json") and not arrived.is_set():
            arrived.set()
            let_through.wait(10.0)

    stand_in.on_request = slow_first
    station.service.start()
    try:
        station.service.upload_now()
        assert arrived.wait(5.0)
        # The operator corrects the studio and presses Upload now, while the old request is still on its way.
        _correct_studio(take, "Kitchen (corrected)")
        station.service.takes_changed(session, ["episode_0"])
        station.service.upload_now()
        # The new run sends nothing while the old request may still land: the take is not said to be uploaded,
        # and the page is told what is being waited for, not that an upload stands still.
        station.wait_for(lambda: station.state() == "settling")
        until = time.monotonic() + 0.8
        while time.monotonic() < until:
            assert station.puts("/episode_0/zarr.json") == 1 and station.state() == "settling"
            assert not station.service._ledger.is_uploaded(session.name, "takes", f"{session.name}/episode_0")
            time.sleep(0.05)
        assert (
            station.service.describe(True)["headline"] == "Waiting for the storage to answer an earlier request."
        )
        let_through.set()
        station.wait_for(lambda: station.state() == "up_to_date")
    finally:
        let_through.set()
        stand_in.on_request = None
        station.service.close()
    at_storage = stand_in.objects[(STAND_IN_BUCKET, name)]
    # What the storage ends with is what is on this computer, and the record at the storage vouches for it.
    assert json.loads(at_storage)["attributes"]["studio"] == "Kitchen (corrected)"
    assert at_storage == (take / "zarr.json").read_bytes() and station.puts("/episode_0/zarr.json") == 2
    record_name = f"{FOLDERS['kept_folder']}/.upload-records/{FILED}/{session.name}/episode_0.json"
    listed = json.loads(stand_in.objects[(STAND_IN_BUCKET, record_name)])["files"]
    assert next(file for file in listed if file["name"] == "zarr.json")["sha256"] == (
        hashlib.sha256(at_storage).hexdigest()
    )
    assert station.service._ledger.is_uploaded(session.name, "takes", f"{session.name}/episode_0")
    assert station.service._flying == set()


def test_closing_does_not_wait_for_a_request_that_was_left_behind(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, look_seconds=0.1)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    arrived, let_through = threading.Event(), threading.Event()

    def stall(method: str, path: str) -> None:
        if method == "PUT" and path.endswith("/head.mp4"):
            arrived.set()
            let_through.wait(10.0)

    stand_in.on_request = stall
    station.service.start()
    try:
        station.service.upload_now()
        assert arrived.wait(5.0)
        # A command leaves the request behind; the next run waits for it; closing waits for neither.
        station.service.upload_now()
        station.wait_for(lambda: station.service._running is None)
        assert len(station.service._flying) == 1
        began = time.monotonic()
        station.service.close()
        assert time.monotonic() - began < 1.0 and not station.service._thread.is_alive()
    finally:
        let_through.set()
        stand_in.on_request = None


def test_waiting_for_a_left_behind_request_gives_way_to_the_next_command(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in)
    still_out = threading.Event()
    station.service._flying.add(still_out)
    epoch = station.service._epoch
    threading.Timer(0.2, station.service.pause).start()
    with pytest.raises(service_module._Stopped):
        station.service._land_left_behind(epoch)
    # Once it is in, there is nothing to wait for.
    station.service._flying.discard(still_out)
    station.service._land_left_behind(station.service._epoch)


def test_a_request_that_never_set_off_is_not_waited_for(tmp_path: Path, stand_in: StandIn, monkeypatch):
    station = Station(tmp_path, stand_in)

    class NoThread:
        def __init__(self, **_named) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("no thread to be had")

    monkeypatch.setattr(service_module.threading, "Thread", NoThread)
    with pytest.raises(RuntimeError):
        station.service._spawn(lambda: None)
    assert station.service._flying == set()


def test_every_request_is_counted_as_on_its_way_until_it_is_in(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in)
    release = threading.Event()
    outcome, finished = station.service._spawn(release.wait)
    failing = station.service._spawn(lambda: 1 // 0)
    assert finished in station.service._flying
    release.set()
    assert finished.wait(5.0) and failing[1].wait(5.0)
    assert station.service._flying == set() and outcome.result() is True
    assert isinstance(failing[0].exception(), ZeroDivisionError)


@pytest.mark.parametrize("clearing_up", [True, False])
def test_only_a_request_that_clears_up_after_an_earlier_run_is_said_to_be_waited_for(
    tmp_path: Path, stand_in: StandIn, clearing_up
):
    station = Station(tmp_path, stand_in)
    release = threading.Event()
    seen: list[bool] = []
    spawned = station.service._spawn(lambda: release.wait(5.0))
    threading.Timer(0.3, lambda: (seen.append(station.service._settling), release.set())).start()
    station.service._await(spawned, station.service._epoch, settling=clearing_up)
    # Said while it took more than a moment, and no longer once it is in; an ordinary request is "uploading".
    assert seen == [clearing_up] and station.service._settling is False
