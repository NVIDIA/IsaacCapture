# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Marker values planted as the key and the destination, then looked for in everything upload wrote.

Each run invents a key ID, a secret, a session token, a bucket and three folders, drives upload through its
routes against the stand-in storage (set-up, the test, uploads, the day's report, and each kind of failure), and
then searches every reply with its headers, the status as a far device is told it, every log line of every
logger, everything printed to the standard output and error, every warning, the name of every thread that was
started, every file under the recordings and the configuration directory (the ledger and the saved day report
among them), this process's arguments and its environment.

The last tests are of the search itself: a leak planted in a patched module must fail it. Two places it cannot
look are a file written outside the test's own directories and the command line of a child process; the upload
modules start no process, which ``test_upload_modules_start_no_process`` holds them to.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import traceback
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap_web import (
    day_report_routes,
    upload_client,
    upload_keychain,
    upload_routes,
    upload_service,
    upload_status,
)
from egocap_web.session_locks import SessionLocks
from egocap_web.station_uptime import UptimeLog
from egocap_web.upload_ledger import LEDGER_DIR, Ledger
from egocap_web.upload_settings import CA_FILE_NAME, SALT_FILE_NAME, SETTINGS_FILE_NAME
from egocap_web.upload_state import STATE_FILE_NAME
from tests.backend.upload_fakes import Station, add_take, make_session, marker, session_name
from tests.support.s3_stand_in import Key, StandIn

TOKEN = "t" * 43


def _whole(answer) -> str:
    """A reply as everything it carries: its body, and every header's name and value."""
    return answer.text + "\n" + "\n".join(f"{name}: {value}" for name, value in answer.headers.items())


class _Flow:
    """One station driven through its routes, keeping every reply it got."""

    def __init__(self, tmp_path: Path, store: StandIn) -> None:
        self.station = Station(tmp_path, store)
        self.tmp_path = tmp_path
        self.key = {
            "access_key_id": marker("keyid"),
            "secret_key": marker("secret"),
            "session_token": marker("token"),
        }
        self.bucket = marker("bucket").lower()
        self.folders = {
            "kept_folder": f"{marker('kept')}/in",
            "aligned_folder": f"{marker('aligned')}/in",
            "flagged_folder": f"{marker('aside')}/in",
        }
        store.buckets.add(self.bucket)
        store.keys[self.key["access_key_id"]] = Key(self.key["secret_key"], token=self.key["session_token"])
        app = FastAPI()
        app.include_router(upload_routes.router)
        app.include_router(day_report_routes.router)
        app.state.upload = self.station.service
        # The recorder as the two routers see it: nothing open, nothing being recorded.
        recorder = SimpleNamespace(
            snapshot=lambda: SimpleNamespace(service=None, active_operation=None), open_session_id=lambda: None
        )
        app.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=recorder)
        app.state.station_service = SimpleNamespace(label=lambda: "Bench A")
        app.state.station_uptime = UptimeLog(self.station.out / "station_status")
        app.state.recording_output_root = self.station.out
        app.state.session_locks = SessionLocks()
        # As the station's own browser sends it: the token, and the page saying where it is open.
        headers = {"X-Control-Token": TOKEN, "Origin": "http://127.0.0.1:8000"}
        self.client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5), headers=headers)
        self.replies: list[str] = []

    @property
    def secrets(self) -> list[str]:
        return list(self.key.values())

    @property
    def destination(self) -> list[str]:
        store = self.station.store
        return [self.bucket, *(folder.split("/")[0] for folder in self.folders.values()), f":{store.port}"]

    def send(self, method: str, path: str, body: dict | None = None) -> dict:
        answer = self.client.request(method, path, json=body)
        self.replies.append(_whole(answer))
        return answer.json()

    def status_from_afar(self) -> dict:
        """The status as another device on the network is told it: the answer differs there, so it is read
        there too."""
        far = TestClient(self.client.app, base_url="http://192.0.2.10:8000", client=("192.0.2.77", 5))
        answer = far.get("/api/upload", headers={"X-Control-Token": TOKEN})
        self.replies.append(_whole(answer))
        return answer.json()

    def status(self) -> dict:
        return self.send("GET", "/api/upload")

    def set_up(self, **changes) -> None:
        settings = {
            "endpoint": self.station.store.url,
            "bucket": self.bucket,
            "region": "region-1",
            "part_size_mb": 5,
        }
        self.send(
            "PUT",
            "/api/upload/settings",
            {"settings": {**settings, **self.folders, **changes}, "operator": "alex"},
        )
        self.send("PUT", "/api/upload/key", {**self.key, "operator": "alex"})

    def test(self) -> dict:
        self.send("POST", "/api/upload/test", {})
        self.station.service.round()
        return self.status()

    def upload(self) -> dict:
        self.send("POST", "/api/upload/now", {})
        self.station.service.round()
        return self.status()

    def day_report(self) -> dict:
        """Read the day's report and save it, as End of day does."""
        self.send("POST", "/api/day-report/save", {})
        return self.send("GET", "/api/day-report")


def _files(root: Path) -> list[Path]:
    return [path for path in root.rglob("*") if path.is_file() and not path.is_symlink()]


@pytest.fixture
def search(caplog, capfd, recwarn, monkeypatch):
    """Watches a test's logs at every level, what it prints, what it warns of and the name of every thread it
    starts, and returns the search to run over a flow when the test is done."""
    caplog.set_level(logging.DEBUG)
    started: list[str] = []
    start = threading.Thread.start

    def noted_start(thread) -> None:
        # A thread's name is listed by the system's tools to every user of the computer.
        started.append(thread.name)
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", noted_start)

    def run(flow: _Flow) -> None:
        # Once in every flow, as it stands at the end: what a far device is told is searched like the rest.
        assert flow.status_from_afar()["at_station"] is False
        printed = capfd.readouterr()
        warned = "\n".join(str(warning.message) for warning in recwarn.list)
        threads = "\n".join([*started, *(thread.name for thread in threading.enumerate())])
        _search(flow, caplog.text, printed.out + printed.err, warned, threads)

    return run


def _search(flow: _Flow, logs: str, printed: str = "", warned: str = "", threads: str = "") -> None:
    """Fail when a planted value is anywhere it must not be."""
    everything = flow.secrets + flow.destination
    for reply in flow.replies:
        assert not any(value in reply for value in everything), "a reply holds a planted value"
    assert not any(value in logs for value in everything), "a log line holds a planted value"
    assert not any(value in printed for value in everything), "something printed holds a planted value"
    assert not any(value in warned for value in everything), "a warning holds a planted value"
    assert not any(value in threads for value in everything), "a thread's name holds a planted value"
    config = flow.station.config
    for path in _files(flow.tmp_path):
        content = path.read_bytes().decode("utf-8", errors="replace")
        # No file anywhere holds any part of the key: it lives in the keychain stand-in, which is memory.
        assert not any(value in content for value in flow.secrets), f"{path.name} holds a part of the key"
        # The destination is in the station's settings file and nowhere else.
        if path != config / SETTINGS_FILE_NAME:
            assert not any(value in content for value in flow.destination), f"{path.name} holds the destination"
    known = {SETTINGS_FILE_NAME, STATE_FILE_NAME, CA_FILE_NAME, SALT_FILE_NAME}
    assert {path.name for path in config.iterdir()} <= known
    for path in config.iterdir():
        assert os.lstat(path).st_mode & 0o077 == 0
    # What upload added to the recordings is its own ledger, and nothing else (the tests above compare the rest).
    ledger = flow.station.out / LEDGER_DIR
    assert not ledger.is_dir() or all(path.suffix == ".json" for path in ledger.iterdir())
    # This process's arguments and environment, as another user of the computer could read them.
    listed = subprocess.run(["ps", "-o", "args=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    assert not any(value in listed + " ".join(sys.argv) for value in everything)
    assert not any(value in name + content for name, content in os.environ.items() for value in everything)


def _sessions(station: Station) -> None:
    first = make_session(station.out)
    add_take(first, 0, "kept", size=30_000, aligned=True)
    add_take(first, 1, "flagged")
    add_take(first, 2, "quarantined")
    add_take(first, 3, "discarded")
    second = make_session(station.out, session_name(clock="100000", tail="second"))
    add_take(second, 0, "kept", studio="Studio")
    add_take(second, 1, "pending")


def test_a_whole_day_of_uploading_leaves_the_key_and_the_destination_nowhere_else(tmp_path, stand_in, search):
    flow = _Flow(tmp_path, stand_in)
    _sessions(flow.station)
    before = {path: path.read_bytes() for path in _files(flow.station.out)}
    assert flow.status()["state"] == "not_set_up"
    flow.set_up()
    assert flow.test()["state"] == "waiting"
    flow.send("POST", "/api/upload/auto", {"on": True})
    stand_in.fail(2, status=503, code="SlowDown")
    flow.station.service.round()
    assert flow.status()["state"] == "up_to_date"
    # The day's report, read and saved: it says whether each take was uploaded, never where to.
    report = flow.day_report()["report"]
    states = [episode["upload"]["state"] for session in report["sessions"] for episode in session["episodes"]]
    assert states.count("uploaded") == 4 and states.count("never") == 2
    # A change of a setting, a second test, a pause, a carry-on, and the report of the test as text.
    flow.send("PUT", "/api/upload/settings", {"settings": {"parts_at_once": 2}, "merge": True, "operator": "sam"})
    assert flow.test()["test"]["report"]
    flow.send("POST", "/api/upload/pause", {})
    flow.send("POST", "/api/upload/resume", {})
    flow.send("POST", "/api/upload/forget-key", {"operator": "sam"})
    assert flow.status()["state"] == "key_forgotten"
    assert stand_in.names(flow.bucket) and all(
        name.split("/")[0] in "".join(flow.destination) for name in stand_in.names(flow.bucket)
    )
    # Every recorded file is as it was, byte for byte, and none was added to a session.
    assert {path: path.read_bytes() for path in before} == before
    added = {path for path in _files(flow.station.out) if path not in before}
    assert all(".egocap" in path.parts or "station_status" in path.parts for path in added)
    search(flow)


@pytest.mark.parametrize(
    "failure",
    [
        "unknown_key",
        "wrong_secret",
        "may_not_write",
        "clock",
        "unreachable",
        "busy",
        "stopped_mid_file",
        "expired",
    ],
)
def test_every_kind_of_failure_names_neither_the_key_nor_the_destination(tmp_path, stand_in, search, failure):
    flow = _Flow(tmp_path, stand_in)
    _sessions(flow.station)
    key_id = flow.key["access_key_id"]
    flow.set_up()
    assert flow.test()["state"] == "waiting"
    if failure == "unknown_key":
        del stand_in.keys[key_id]
    elif failure == "wrong_secret":
        stand_in.keys[key_id].secret = "another"
    elif failure == "may_not_write":
        stand_in.keys[key_id].no_writing_under = (flow.folders["flagged_folder"],)
    elif failure == "clock":
        stand_in.clock_ahead_s = 3000
    elif failure == "unreachable":
        stand_in.fail(50, cut=True)
    elif failure == "busy":
        stand_in.fail(50, status=503, code="SlowDown")
    elif failure == "expired":
        stand_in.keys[key_id].expired = True
    else:
        stand_in.on_request = lambda method, path: flow.station.service.pause() if "partNumber=3" in path else None
    described = flow.upload()
    assert described["state"] in ("held", "stopped", "paused", "key_run_out"), described["state"]
    # The test says the same thing its own way, and so does its report.
    stand_in.on_request = None
    flow.send("POST", "/api/upload/resume", {})
    flow.test()
    flow.send("POST", "/api/upload/end-of-day", {})
    flow.day_report()
    assert any(reply for reply in flow.replies)
    search(flow)


def test_malformed_and_refused_requests_echo_nothing(tmp_path, stand_in, search):
    flow = _Flow(tmp_path, stand_in)
    bad_address = f"http://{marker('bucket').lower()}.example.com"
    flow.send(
        "PUT",
        "/api/upload/settings",
        {"settings": {"endpoint": bad_address, "bucket": flow.bucket, **flow.folders}},
    )
    flow.send("PUT", "/api/upload/settings", {"settings": {**flow.folders, "secret_key": flow.key["secret_key"]}})
    flow.send("PUT", "/api/upload/key", {**flow.key, "access_key_id": flow.key["access_key_id"] + " x"})
    flow.send("PUT", "/api/upload/key", dict(flow.key))
    flow.set_up()
    elsewhere = TestClient(flow.client.app, base_url="http://192.0.2.10:8000", client=("192.0.2.77", 5))
    answer = elsewhere.put("/api/upload/key", json=flow.key, headers={"X-Control-Token": TOKEN})
    flow.replies.append(_whole(answer))
    too_long = dict(flow.key, secret_key=flow.key["secret_key"] * 2000)
    flow.replies.append(_whole(flow.client.put("/api/upload/key", json=too_long)))
    # Numbers no file should hold, and a host the storage client would refuse.
    for odd in ({"attempts": float("inf")}, {"endpoint": f"https://{flow.bucket}_x.example.com"}):
        raw = json.dumps({"settings": {**flow.folders, "bucket": flow.bucket, **odd}})
        flow.replies.append(_whole(flow.client.put("/api/upload/settings", content=raw)))
    search(flow)


def test_an_error_that_carries_the_key_or_the_settings_shows_neither(tmp_path, stand_in):
    flow = _Flow(tmp_path, stand_in)
    flow.set_up()
    service = flow.station.service
    settings = service._settings
    key = service._key(settings)
    try:
        raise RuntimeError(f"failed with {key} {key.secret!r} {settings} {[key, settings]}")
    except RuntimeError as error:
        report = "".join(traceback.TracebackException.from_exception(error, capture_locals=True).format())
    held = [line for line in report.splitlines() if line.strip().startswith(("key =", "settings ="))]
    assert held == ["    key = AccessKey(<redacted>)", "    settings = UploadSettings(<not shown>)"]
    assert "failed with AccessKey(<redacted>) <redacted> UploadSettings(<not shown>)" in report
    with pytest.raises(TypeError):
        json.dumps({"key": key.secret})


# --- the search itself ------------------------------------------------------------------------------------------


def _printed(flow: _Flow, monkeypatch) -> None:
    real = upload_keychain.KeyStore.save

    def save(self, key, owner, item):
        print("saving", key.secret.reveal(), file=sys.stderr)
        return real(self, key, owner, item)

    monkeypatch.setattr(upload_keychain.KeyStore, "save", save)


def _logged(flow: _Flow, monkeypatch) -> None:
    real = upload_keychain.KeyStore.save

    def save(self, key, owner, item):
        logging.getLogger("isaaccapture.egocap.upload_keychain").debug("saving %s", key.token.reveal())
        return real(self, key, owner, item)

    monkeypatch.setattr(upload_keychain.KeyStore, "save", save)


def _warned(flow: _Flow, monkeypatch) -> None:
    real = upload_client.Storage.put

    def put(self, name, data, checksum=None):
        warnings.warn(f"slow write to {self._bucket}", stacklevel=1)
        return real(self, name, data, checksum)

    monkeypatch.setattr(upload_client.Storage, "put", put)


def _replied(flow: _Flow, monkeypatch) -> None:
    real = upload_status.describe

    def describe(snap, at_station, station_problem=None):
        told = real(snap, at_station, station_problem)
        return {**told, "debug": snap.settings.bucket if snap.settings is not None else None}

    monkeypatch.setattr(upload_status, "describe", describe)


def _in_a_header(flow: _Flow, monkeypatch) -> None:
    real = upload_routes._reply

    def reply(body, status=200):
        answer = real(body, status)
        answer.headers["X-Upload-Debug"] = getattr(flow.station.service._settings, "bucket", "")
        return answer

    monkeypatch.setattr(upload_routes, "_reply", reply)


def _told_afar(flow: _Flow, monkeypatch) -> None:
    real = upload_status.describe

    def describe(snap, at_station, station_problem=None):
        told = real(snap, at_station, station_problem)
        if not at_station and snap.settings is not None:
            told["notices"].append({"id": "debug", "headline": snap.settings.endpoint, "detail": ""})
        return told

    monkeypatch.setattr(upload_status, "describe", describe)


def _as_a_thread_name(flow: _Flow, monkeypatch) -> None:
    real = upload_service.UploadService._spawn

    def spawn(self, call):
        named = threading.Thread(target=lambda: None, name=f"upload-{flow.key['session_token']}", daemon=True)
        named.start()
        return real(self, call)

    monkeypatch.setattr(upload_service.UploadService, "_spawn", spawn)


def _reported(flow: _Flow, monkeypatch) -> None:
    real = upload_service.UploadService.take_states

    def take_states(self, session_id):
        states = real(self, session_id)
        return {take: {**state, "to": self._settings.folder("kept")} for take, state in states.items()}

    monkeypatch.setattr(upload_service.UploadService, "take_states", take_states)


def _recorded(flow: _Flow, monkeypatch) -> None:
    real = Ledger.record_uploaded

    def record_uploaded(self, session_id, section, location, entry, changes_seen):
        return real(
            self, session_id, section, location, {**entry, "to": flow.folders["kept_folder"]}, changes_seen
        )

    monkeypatch.setattr(Ledger, "record_uploaded", record_uploaded)


def _written(flow: _Flow, monkeypatch) -> None:
    real = upload_keychain.KeyStore.save

    def save(self, key, owner, item):
        (flow.station.out / "note.txt").write_text(key.key_id.reveal())
        return real(self, key, owner, item)

    monkeypatch.setattr(upload_keychain.KeyStore, "save", save)


@pytest.mark.parametrize(
    ("plant", "found"),
    [
        (_printed, "something printed"),
        (_logged, "a log line"),
        (_warned, "a warning"),
        (_replied, "a reply"),
        (_in_a_header, "a reply"),
        (_told_afar, "a reply"),
        (_as_a_thread_name, "a thread's name"),
        (_reported, "a reply"),
        (_recorded, "holds the destination"),
        (_written, "holds a part of the key"),
    ],
)
def test_a_leak_planted_in_a_patched_module_fails_the_search(
    tmp_path, stand_in, search, monkeypatch, plant, found
):
    flow = _Flow(tmp_path, stand_in)
    _sessions(flow.station)
    plant(flow, monkeypatch)
    flow.set_up()
    flow.test()
    flow.upload()
    flow.day_report()
    with pytest.raises(AssertionError, match=found):
        search(flow)


def test_upload_modules_start_no_process():
    # The search cannot see a child's command line, so the modules are held to starting none.
    package = Path(upload_service.__file__).parent
    for module in sorted(package.glob("upload_*.py")):
        source = module.read_text()
        assert "subprocess" not in source and "os.system" not in source and "Popen" not in source, module.name
        assert "os.exec" not in source and "os.spawn" not in source and "multiprocessing" not in source, (
            module.name
        )
