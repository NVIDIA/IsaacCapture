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

Every planted value is one that nothing else can produce: a word, "Mark" and random digits. The storage's
address is planted that way too, as a marker in its path, and looked for besides as its host and port together.
It is not looked for as a bare port: a port is a number, and a reply that counts bytes can hold the same
number. When the search fails it says which kind of value it found and where, never the value.

The last tests are of the search itself: a leak planted in a patched module must fail it. Two places it cannot
look are a file written outside the test's own directories and the command line of a child process; the upload
modules start no process, which ``test_upload_modules_start_no_process`` holds them to.
"""

from __future__ import annotations

import json
import logging
import os
import re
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
from egocap_web.upload_client import Storage, StorageError
from egocap_web.upload_keychain import AccessKey, Secret
from egocap_web.upload_ledger import LEDGER_DIR, Ledger
from egocap_web.upload_settings import CA_FILE_NAME, SALT_FILE_NAME, SETTINGS_FILE_NAME, parse_settings
from egocap_web.upload_state import STATE_FILE_NAME
from tests.backend.upload_fakes import Station, add_take, make_session, marker, session_name
from tests.support.s3_stand_in import Key, StandIn

TOKEN = "t" * 43


def _whole(answer) -> str:
    """A reply as everything it carries: its body, and every header's name and value."""
    return answer.text + "\n" + "\n".join(f"{name}: {value}" for name, value in answer.headers.items())


def _held(kinds: dict[str, str], text: str) -> list[str]:
    """The kinds of planted value a text holds, by what each is called. A failure names these and never the
    values: its output is read by whoever runs the tests."""
    return [kind for kind, value in kinds.items() if value in text]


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
        # The storage is reached under a path that is a marker: its address then holds a text nothing else can
        # produce, where its port alone is a number that a count of bytes can equal.
        self.address = marker("address")
        store.base = self.address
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
        #: Which request each reply answered, in the same order: its method and path, which hold no value.
        self.asked: list[str] = []

    @property
    def key_kinds(self) -> dict[str, str]:
        """The parts of the planted key, each by what it is called."""
        names = {
            "access_key_id": "the key ID",
            "secret_key": "the secret key",
            "session_token": "the session token",
        }
        return {names[part]: value for part, value in self.key.items()}

    @property
    def destination_kinds(self) -> dict[str, str]:
        """The planted destination, each value by what it is called. The address twice: the marker in its path,
        and its host and port together, which is how a client library writes where it connects."""
        names = {
            "kept_folder": "kept takes",
            "aligned_folder": "aligned copies",
            "flagged_folder": "flagged takes",
        }
        folders = {f"the folder for {names[kind]}": folder.split("/")[0] for kind, folder in self.folders.items()}
        return {
            "the bucket": self.bucket,
            **folders,
            "the storage address (its path)": self.address,
            "the storage address (its host and port)": f"127.0.0.1:{self.station.store.port}",
        }

    @property
    def secrets(self) -> list[str]:
        return list(self.key_kinds.values())

    @property
    def destination(self) -> list[str]:
        return list(self.destination_kinds.values())

    def keep(self, answer) -> None:
        """Keep a reply, with its headers, and which request it answered."""
        self.replies.append(_whole(answer))
        self.asked.append(f"{answer.request.method} {answer.request.url.path}, {answer.status_code}")

    def send(self, method: str, path: str, body: dict | None = None) -> dict:
        answer = self.client.request(method, path, json=body)
        self.keep(answer)
        return answer.json()

    def status_from_afar(self) -> dict:
        """The status as another device on the network is told it: the answer differs there, so it is read
        there too."""
        far = TestClient(self.client.app, base_url="http://192.0.2.10:8000", client=("192.0.2.77", 5))
        answer = far.get("/api/upload", headers={"X-Control-Token": TOKEN})
        self.keep(answer)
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
    """Fail when a planted value is anywhere it must not be, saying which kind of value and where, and never
    the value itself."""
    everything = {**flow.key_kinds, **flow.destination_kinds}
    for asked, reply in zip(flow.asked, flow.replies, strict=True):
        found = _held(everything, reply)
        assert not found, f"a reply holds a planted value: {', '.join(found)}, in the answer to {asked}"
    for where, text in (
        ("a log line", logs),
        ("something printed", printed),
        ("a warning", warned),
        ("a thread's name", threads),
    ):
        found = _held(everything, text)
        assert not found, f"{where} holds a planted value: {', '.join(found)}"
    config = flow.station.config
    for path in _files(flow.tmp_path):
        content = path.read_bytes().decode("utf-8", errors="replace")
        # No file anywhere holds any part of the key: it lives in the keychain stand-in, which is memory.
        found = _held(flow.key_kinds, content)
        assert not found, f"{path.name} holds a part of the key: {', '.join(found)}"
        # The destination is in the station's settings file and nowhere else.
        if path != config / SETTINGS_FILE_NAME:
            found = _held(flow.destination_kinds, content)
            assert not found, f"{path.name} holds the destination: {', '.join(found)}"
    known = {SETTINGS_FILE_NAME, STATE_FILE_NAME, CA_FILE_NAME, SALT_FILE_NAME}
    assert {path.name for path in config.iterdir()} <= known
    for path in config.iterdir():
        assert os.lstat(path).st_mode & 0o077 == 0
    # What upload added to the recordings is its own ledger, and nothing else (the tests above compare the rest).
    ledger = flow.station.out / LEDGER_DIR
    assert not ledger.is_dir() or all(path.suffix == ".json" for path in ledger.iterdir())
    # This process's arguments and environment, as another user of the computer could read them.
    listed = subprocess.run(["ps", "-o", "args=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    found = _held(everything, listed + " ".join(sys.argv))
    assert not found, f"this process's arguments hold a planted value: {', '.join(found)}"
    for name, content in os.environ.items():
        found = _held(everything, name + content)
        # The variable's name is said only when it holds no planted value itself.
        said = name if not _held(everything, name) else "a variable"
        assert not found, f"the environment holds a planted value: {', '.join(found)}, in {said}"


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
    flow.keep(answer)
    too_long = dict(flow.key, secret_key=flow.key["secret_key"] * 2000)
    flow.keep(flow.client.put("/api/upload/key", json=too_long))
    # Numbers no file should hold, and a host the storage client would refuse.
    for odd in ({"attempts": float("inf")}, {"endpoint": f"https://{flow.bucket}_x.example.com"}):
        raw = json.dumps({"settings": {**flow.folders, "bucket": flow.bucket, **odd}})
        flow.keep(flow.client.put("/api/upload/settings", content=raw))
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


def test_a_number_that_equals_the_storages_port_is_not_taken_for_its_address(tmp_path, stand_in, search):
    flow = _Flow(tmp_path, stand_in)
    _sessions(flow.station)
    flow.set_up()
    assert flow.test()["state"] == "waiting"
    port = stand_in.port
    # A count of bytes, a time in seconds, a size in a header: numbers that can be the very number of the port.
    flow.replies.append(f'{{"bytes":{port},"bytes_uploaded":{port},"since":{port}123}}\ncontent-length: {port}')
    flow.asked.append("a reply that counts")
    search(flow)
    # The address itself, as a client library or a careless sentence would write it, is found in every form.
    for leaked in (flow.station.store.url, f"http://127.0.0.1:{port}", f"connecting to 127.0.0.1:{port}"):
        flow.replies.append(leaked)
        flow.asked.append("a reply that names the storage")
        with pytest.raises(AssertionError, match="the storage address"):
            search(flow)
        flow.replies.pop()
        flow.asked.pop()


def test_every_planted_value_is_one_that_nothing_else_produces(tmp_path, stand_in):
    flow = _Flow(tmp_path, stand_in)
    planted = {**flow.key_kinds, **flow.destination_kinds}
    host_and_port = planted.pop("the storage address (its host and port)")
    # A word, "Mark" and twelve random digits: no digest, tag, time or count has that shape.
    assert len(planted) == 8 and all(
        re.fullmatch(r"[a-z]+mark[0-9a-f]{12}", value.lower()) for value in planted.values()
    )
    assert len(set(planted.values())) == len(planted)
    # The one value that is not a marker cannot stand in a text unless the text names this storage.
    assert host_and_port == f"127.0.0.1:{stand_in.port}" and flow.address in stand_in.url
    assert flow.secrets + flow.destination == [*flow.key_kinds.values(), *flow.destination_kinds.values()]


def test_a_failed_search_says_which_kind_of_value_and_where_and_never_the_value(
    tmp_path, stand_in, search, monkeypatch
):
    flow = _Flow(tmp_path, stand_in)
    _sessions(flow.station)
    _told_afar(flow, monkeypatch)
    flow.set_up()
    flow.test()
    with pytest.raises(AssertionError) as failed:
        search(flow)
    said = str(failed.value)
    assert said.startswith("a reply holds a planted value: ")
    assert "the storage address (its path), the storage address (its host and port)" in said
    assert "in the answer to GET /api/upload, 200" in said
    assert not any(value in said for value in flow.secrets + flow.destination)


def test_the_stand_in_storage_is_reached_under_its_base_path_only(stand_in):
    stand_in.base = "behind-a-gateway"
    assert stand_in.url == f"http://127.0.0.1:{stand_in.port}/behind-a-gateway"
    settings = parse_settings(
        {
            "endpoint": stand_in.url,
            "bucket": "example-bucket",
            "region": stand_in.region,
            "kept_folder": "kept",
            "flagged_folder": "aside",
            "connect_timeout_s": 2,
            "read_timeout_s": 2,
        }
    )
    key = AccessKey(Secret("example-key-id"), Secret("example-secret-value"))
    Storage(settings, key, None).put("kept/a", b"x")
    assert stand_in.objects[("example-bucket", "kept/a")] == b"x"
    assert all(
        path.startswith("/behind-a-gateway/example-bucket") for _method, path, _headers in stand_in.requests
    )
    # Without the base in its address, a client reaches no bucket.
    stand_in.base = "another-base"
    with pytest.raises(StorageError) as refused:
        Storage(settings, key, None).put("kept/b", b"x")
    assert refused.value.kind == "no_bucket" and ("example-bucket", "kept/b") not in stand_in.objects


def test_upload_modules_start_no_process():
    # The search cannot see a child's command line, so the modules are held to starting none.
    package = Path(upload_service.__file__).parent
    for module in sorted(package.glob("upload_*.py")):
        source = module.read_text()
        assert "subprocess" not in source and "os.system" not in source and "Popen" not in source, module.name
        assert "os.exec" not in source and "os.spawn" not in source and "multiprocessing" not in source, (
            module.name
        )
