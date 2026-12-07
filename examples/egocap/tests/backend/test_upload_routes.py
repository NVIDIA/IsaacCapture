# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Upload's routes: who may send what, and that nothing typed comes back."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from egocap_web import upload_routes
from egocap_web import upload_text as text
from egocap_web.recording_session import CoordinatorBusyError
from egocap_web.upload_unavailable import UnavailableUpload
from tests.backend.upload_fakes import FOLDERS, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
KEY = {"access_key_id": "example-key-id", "secret_key": "example-secret-value"}


class _Recorder:
    """The recorder as the end-of-day route sees it: an open session it can be asked to end."""

    def __init__(self) -> None:
        self.open: str | None = None
        self.ended = 0
        self.busy = False
        self.practice = False

    def open_session_id(self) -> str | None:
        return self.open

    async def new_batch(self) -> None:
        if self.busy:
            raise CoordinatorBusyError("an episode is active")
        self.ended += 1
        self.open = None


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in)


def _app(station: Station | None) -> tuple[FastAPI, _Recorder]:
    app = FastAPI()
    app.include_router(upload_routes.router)
    recorder = _Recorder()
    if station is not None:
        app.state.upload = station.service
        app.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=recorder)
    return app, recorder


#: What the station's own browser sends: the page says where it is open.
PAGE = {"Origin": "http://127.0.0.1:8000"}


def _at_station(app: FastAPI) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000), headers={**AUTH, **PAGE})


def _elsewhere(app: FastAPI) -> TestClient:
    return TestClient(app, base_url="http://192.0.2.10:8000", client=("192.0.2.77", 50000), headers=AUTH)


def _request(client: tuple[str, int] | None, **headers: str) -> Request:
    raw = [(name.lower().encode(), value.encode()) for name, value in headers.items()]
    return Request({"type": "http", "method": "GET", "path": "/", "headers": raw, "client": client})


LOCAL = ("127.0.0.1", 5)
HERE = {"Host": "localhost:8000", "Origin": "http://localhost:8000"}


@pytest.mark.parametrize(
    ("client", "headers", "status_says", "entry_says"),
    [
        # The station's own browser: a fetch that reads names its page in a Referer, one that writes in an Origin.
        (LOCAL, {"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1:8000"}, None, None),
        (LOCAL, {**HERE, "Sec-Fetch-Site": "same-origin"}, None, None),
        (("::1", 5), {"Host": "[::1]:8000", "Origin": "http://[::1]:8000"}, None, None),
        (LOCAL, {"Host": "localhost:8000", "Referer": "http://localhost:8000/settings"}, None, "origin"),
        # A request that does not say which page sent it: a script, or a browser too old to say.
        (LOCAL, {"Host": "localhost:8000"}, "origin", "origin"),
        # Another device, or this computer under a name that is not a loopback name.
        (("192.0.2.77", 5), {"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1:8000"}, "remote", "remote"),
        (None, HERE, "remote", "remote"),
        (LOCAL, {"Host": "station.example:8000", "Origin": "http://station.example:8000"}, "remote", "remote"),
        (LOCAL, {"Host": "192.0.2.10:8000", "Origin": "http://192.0.2.10:8000"}, "remote", "remote"),
        (LOCAL, {"Origin": "http://localhost:8000"}, "remote", "remote"),
        (LOCAL, {"Host": "[not a host", "Origin": "http://localhost:8000"}, "remote", "remote"),
        # What a forwarder on this computer makes of a request from elsewhere: a header of its own, or a page
        # that says it is open under the forwarder's name, even when the forwarder hides everything else.
        (LOCAL, {**HERE, "X-Forwarded-For": "192.0.2.77"}, "remote", "remote"),
        (LOCAL, {**HERE, "Forwarded": "for=192.0.2.77"}, "remote", "remote"),
        (LOCAL, {**HERE, "Via": "1.1 proxy"}, "remote", "remote"),
        (LOCAL, {**HERE, "X-Real-IP": "192.0.2.77"}, "remote", "remote"),
        (LOCAL, {**HERE, "X-Forwarded-Server": "proxy.example"}, "remote", "remote"),
        (LOCAL, {**HERE, "X-Forwarded-Port": "443"}, "remote", "remote"),
        (LOCAL, {**HERE, "X-Forwarded-Anything-Else": "1"}, "remote", "remote"),
        (LOCAL, {**HERE, "X-Client-IP": "192.0.2.77"}, "remote", "remote"),
        (LOCAL, {**HERE, "True-Client-IP": "192.0.2.77"}, "remote", "remote"),
        (LOCAL, {"Host": "localhost:8000", "Referer": "http://station.example/settings"}, "remote", "origin"),
        (LOCAL, {"Host": "localhost:8000", "Origin": "http://station.example"}, "remote", "remote"),
        # Another site's page in the same browser.
        (LOCAL, {**HERE, "Sec-Fetch-Site": "cross-site"}, "remote", "remote"),
        (LOCAL, {"Host": "localhost:8000", "Origin": "https://elsewhere.example"}, "remote", "remote"),
        (LOCAL, {"Host": "localhost:8000", "Origin": "null"}, "remote", "remote"),
        (LOCAL, {"Host": "localhost:8000", "Origin": "http://[not an origin"}, "remote", "remote"),
        # The page of another service on this computer: a loopback address too, at another port. A browser
        # that says nothing of where a request comes from (no Sec-Fetch-Site) is told apart by the port.
        (LOCAL, {"Host": "localhost:8000", "Origin": "http://localhost:9000"}, "remote", "remote"),
        (LOCAL, {"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1"}, "remote", "remote"),
        (LOCAL, {"Host": "localhost:8000", "Referer": "http://localhost:5173/settings"}, "remote", "origin"),
        (LOCAL, {"Host": "localhost:8000", "Origin": "http://127.0.0.1:8000"}, "remote", "remote"),
        (LOCAL, {"Host": "localhost:8000", "Origin": "http://localhost:99999"}, "remote", "remote"),
        (LOCAL, {"Host": "localhost:99999", "Origin": "http://localhost:8000"}, "remote", "remote"),
        # A port that is its scheme's own need not be written, by the page or by the request.
        (LOCAL, {"Host": "localhost", "Origin": "http://localhost"}, None, None),
        (LOCAL, {"Host": "localhost:80", "Origin": "http://localhost"}, None, None),
        (LOCAL, {"Host": "localhost", "Origin": "https://localhost:443"}, None, None),
        # A page served through the development server names that server in both, and is the station's own.
        (LOCAL, {"Host": "localhost:5173", "Origin": "http://localhost:5173"}, None, None),
        # The station's browser at the unspecified address: this computer, under a name that names none.
        (LOCAL, {"Host": "0.0.0.0:8000", "Origin": "http://0.0.0.0:8000"}, "address", "address"),
        (LOCAL, {"Host": "[::]:8000", "Origin": "http://[::]:8000"}, "address", "address"),
        (LOCAL, {"Host": "localhost:8000", "Origin": "http://0.0.0.0:8000"}, "address", "address"),
    ],
)
def test_the_station_computers_own_page_is_told_from_the_request_itself(client, headers, status_says, entry_says):
    request = _request(client, **headers)
    assert upload_routes.station_problem(request) == status_says
    assert upload_routes.station_problem(request, entry=True) == entry_says
    assert upload_routes.at_station(request) is (status_says is None)


def test_nothing_answers_without_the_token_in_the_header_or_before_startup(station: Station):
    app, _recorder = _app(station)
    for client in (TestClient(app), TestClient(app, headers={"X-Control-Token": "wrong" * 9})):
        assert client.get("/api/upload").status_code == 403
        assert client.post("/api/upload/pause", json={}).status_code == 403
        assert client.put("/api/upload/key", json=KEY).status_code == 403
    # A token in the body is not enough for these routes.
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5)) as client:
        assert client.post("/api/upload/pause", json={"control_token": TOKEN}).status_code == 403
        assert client.put("/api/upload/key", json={**KEY, "control_token": TOKEN}).status_code == 403
    assert station.keychain.items == {}
    not_started, _recorder = _app(None)
    answer = TestClient(not_started, headers=AUTH).get("/api/upload")
    assert answer.status_code == 503 and answer.json() == {"detail": text.NOT_AVAILABLE}
    assert TestClient(not_started, headers=AUTH).post("/api/upload/now", json={}).status_code == 503


def test_the_status_says_where_it_is_read_from_and_is_never_cached(station: Station):
    app, _recorder = _app(station)
    here = _at_station(app).get("/api/upload")
    assert here.status_code == 200 and here.headers["cache-control"] == "no-store"
    assert (
        here.json()["at_station"] is True and here.json()["state"] == "not_set_up" and here.json()["notices"] == []
    )
    there = _elsewhere(app).get("/api/upload").json()
    assert there["at_station"] is False and [notice["id"] for notice in there["notices"]] == ["remote"]


def test_settings_and_a_key_are_saved_at_the_station_and_never_come_back(station: Station):
    app, _recorder = _app(station)
    client = _at_station(app)
    saved = client.put("/api/upload/settings", json={"settings": station.settings(), "operator": "Alex  Kim"})
    assert saved.status_code == 200 and saved.json()["state"] == "needs_key"
    assert (
        saved.json()["setup"]["settings"]["saved_by"] == "Alex_Kim"
        and saved.headers["cache-control"] == "no-store"
    )
    keyed = client.put("/api/upload/key", json={**KEY, "operator": "alex"})
    assert keyed.status_code == 200 and keyed.json()["state"] == "needs_test"
    assert keyed.json()["setup"]["key"] == {
        "present": True,
        "where": "keychain",
        "since": keyed.json()["setup"]["key"]["since"],
        "by": "alex",
        "sentence": keyed.json()["setup"]["key"]["sentence"],
    }
    for answer in (saved, keyed, client.get("/api/upload")):
        for value in (
            station.store.url,
            # Host and port together: the port alone is a number like any other, and a reply holds numbers.
            f"127.0.0.1:{station.store.port}",
            "example-bucket",
            *FOLDERS.values(),
            *KEY.values(),
        ):
            assert value not in answer.text
    # A change that names one value keeps the rest; who saved it is said even when nobody is named.
    merged = client.put("/api/upload/settings", json={"settings": {"parts_at_once": 2}, "merge": True})
    assert merged.status_code == 200 and merged.json()["setup"]["settings"]["saved_by"] == "someone at the station"
    assert station.service._settings.parts_at_once == 2 and station.service._settings.bucket == "example-bucket"


def test_a_bad_value_is_refused_by_name_and_never_repeated(station: Station):
    app, _recorder = _app(station)
    client = _at_station(app)
    bad = station.settings(endpoint="http://storage-of-ours.example.com")
    answer = client.put("/api/upload/settings", json={"settings": bad})
    assert answer.status_code == 400 and answer.json() == {
        "detail": "The storage address must start with https://.",
        "field": "endpoint",
    }
    assert "storage-of-ours" not in answer.text and answer.headers["cache-control"] == "no-store"
    with_key = client.put(
        "/api/upload/settings", json={"settings": {**station.settings(), "secret_key": "s3cr3t-of-ours"}}
    )
    assert with_key.status_code == 400 and "must not hold a key" in with_key.json()["detail"]
    assert "s3cr3t-of-ours" not in with_key.text
    assert client.put("/api/upload/settings", json={"settings": "a string"}).status_code == 400
    client.put("/api/upload/settings", json={"settings": station.settings()})
    part = client.put("/api/upload/key", json={"access_key_id": "two words", "secret_key": "whole"})
    assert part.status_code == 400 and part.json()["field"] == "access_key_id" and "two words" not in part.text
    assert station.keychain.items == {}


def test_a_key_or_a_setting_typed_on_another_device_is_refused_unread(station: Station):
    app, _recorder = _app(station)
    client = _elsewhere(app)
    for path, body in (("/api/upload/settings", {"settings": station.settings()}), ("/api/upload/key", KEY)):
        answer = client.put(path, json=body)
        assert answer.status_code == 403 and answer.json() == {"detail": text.NOT_AT_STATION}
        # The body is not even parsed: one that is not JSON gets the same answer.
        assert client.put(path, content=b"not json").status_code == 403
    assert station.keychain.items == {} and station.service.describe(True)["state"] == "not_set_up"
    # Behind a reverse proxy on the station itself, a request from elsewhere arrives from a loopback address.
    proxied = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5), headers=AUTH)
    assert proxied.put("/api/upload/key", json=KEY, headers={"X-Forwarded-For": "192.0.2.77"}).status_code == 403


def test_bodies_are_bounded_and_must_be_objects(station: Station):
    app, _recorder = _app(station)
    client = _at_station(app)
    assert client.put("/api/upload/key", content=b"x" * (40 * 1024)).status_code == 413
    assert client.put("/api/upload/settings", content=b"x" * (600 * 1024)).status_code == 413
    assert client.post("/api/upload/pause", content=b"x" * (5 * 1024)).status_code == 413
    assert client.put("/api/upload/key", content=b"[1]").status_code == 400
    assert client.post("/api/upload/pause", content=b"not json").status_code == 400


def test_commands_are_refused_with_a_sentence_until_the_station_can_upload(station: Station):
    app, _recorder = _app(station)
    client = _at_station(app)
    for path, body, reason in (
        ("/api/upload/now", {}, "not_ready"),
        ("/api/upload/auto", {"on": True}, "not_ready"),
        ("/api/upload/test", {}, "no_settings"),
    ):
        answer = client.post(path, json=body)
        assert answer.status_code == 409 and answer.json() == {"detail": text.REFUSALS[reason], "reason": reason}
    assert client.put("/api/upload/key", json=KEY).json()["reason"] == "no_settings"
    assert client.post("/api/upload/unknown", json={}).status_code == 404
    # Switching the switch off is never refused, and a value that is not true is off.
    assert client.post("/api/upload/auto", json={"on": "yes"}).json()["auto"]["on"] is False


def test_another_device_may_watch_test_start_pause_switch_off_and_forget(station: Station):
    add_take(make_session(station.out), 0, "kept")
    app, _recorder = _app(station)
    _at_station(app).put("/api/upload/settings", json={"settings": station.settings()})
    _at_station(app).put("/api/upload/key", json=KEY)
    client = _elsewhere(app)
    assert client.post("/api/upload/test", json={}).status_code == 200
    station.service.round()
    assert client.get("/api/upload").json()["state"] == "waiting"
    assert client.post("/api/upload/stop-test", json={}).status_code == 200
    assert client.post("/api/upload/pause", json={}).json()["paused"] is True
    assert client.post("/api/upload/resume", json={}).json()["paused"] is False
    assert client.post("/api/upload/now", json={}).status_code == 200
    station.service.round()
    assert client.get("/api/upload").json()["state"] == "up_to_date"
    forgotten = client.post("/api/upload/forget-key", json={"operator": "sam"})
    assert forgotten.json()["state"] == "key_forgotten" and station.keychain.items == {}
    assert "by sam" in forgotten.json()["setup"]["key"]["sentence"]


def test_the_switch_is_switched_on_at_the_station_and_off_from_anywhere(station: Station):
    app, _recorder = _app(station)
    station.set_up()
    there, here = _elsewhere(app), _at_station(app)
    # From another device the switch is held, with the sentence that says where it is switched on.
    told = there.get("/api/upload").json()
    assert told["ready"] is True and told["auto"] == {
        "on": False,
        "sentence": "Off, and it stays off until someone switches it on.",
        "held": text.AUTO_AT_STATION,
    }
    refused = there.post("/api/upload/auto", json={"on": True})
    assert refused.status_code == 403 and refused.json() == {"detail": text.AUTO_AT_STATION}
    assert station.service.describe(True)["auto"]["on"] is False
    # Neither from a script on the station that names no page, nor from the page at the unspecified address.
    script = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5), headers=AUTH)
    assert script.post("/api/upload/auto", json={"on": True}).json() == {"detail": text.NOT_FROM_THE_PAGE}
    odd = TestClient(app, base_url="http://0.0.0.0:8000", client=("127.0.0.1", 5), headers=AUTH)
    answer = odd.post("/api/upload/auto", json={"on": True}, headers={"Origin": "http://0.0.0.0:8000"})
    assert answer.status_code == 403 and answer.json() == {"detail": text.NOT_A_LOOPBACK_ADDRESS}
    # At the station it is switched on; nothing holds it there.
    assert here.get("/api/upload").json()["auto"]["held"] is None
    assert here.post("/api/upload/auto", json={"on": True}).json()["auto"]["on"] is True
    # Once on, any device may switch it off, and the answer says nothing holds that.
    assert there.get("/api/upload").json()["auto"]["held"] is None
    assert there.post("/api/upload/auto", json={"on": False}).json()["auto"]["on"] is False
    assert script.post("/api/upload/auto", json={"on": False}).status_code == 200


def test_a_page_open_at_the_unspecified_address_is_told_so_and_may_not_enter_a_key(station: Station):
    app, _recorder = _app(station)
    odd = TestClient(
        app,
        base_url="http://0.0.0.0:8000",
        client=("127.0.0.1", 5),
        headers={**AUTH, "Origin": "http://0.0.0.0:8000"},
    )
    told = odd.get("/api/upload").json()
    assert told["at_station"] is False and [notice["id"] for notice in told["notices"]] == ["address"]
    for path, body in (("/api/upload/settings", {"settings": station.settings()}), ("/api/upload/key", KEY)):
        answer = odd.put(path, json=body)
        assert answer.status_code == 403 and answer.json() == {"detail": text.NOT_A_LOOPBACK_ADDRESS}
    assert station.keychain.items == {}


def test_a_key_or_a_setting_is_taken_only_from_a_request_that_names_its_page(station: Station):
    app, _recorder = _app(station)
    script = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5), headers=AUTH)
    for path, body in (("/api/upload/settings", {"settings": station.settings()}), ("/api/upload/key", KEY)):
        answer = script.put(path, json=body)
        assert answer.status_code == 403 and answer.json() == {"detail": text.NOT_FROM_THE_PAGE}
        # A Referer is not enough for a request that writes: a browser always sends an Origin with one.
        assert script.put(path, json=body, headers={"Referer": "http://127.0.0.1:8000/"}).status_code == 403
    # The status, read without naming a page, is told what another device is told.
    told = script.get("/api/upload").json()
    assert told["at_station"] is False and [notice["id"] for notice in told["notices"]] == ["remote"]
    assert script.get("/api/upload", headers={"Referer": "http://127.0.0.1:8000/"}).json()["at_station"] is True
    assert station.keychain.items == {} and station.service.describe(True)["state"] == "not_set_up"


def test_forget_key_never_says_removed_while_the_key_is_still_in_the_keychain(station: Station):
    app, _recorder = _app(station)
    station.set_up()
    client = _elsewhere(app)
    for fault in ("delete", "unreachable"):
        if fault == "delete":
            station.keychain.failing.add("delete")
        else:
            station.keychain.failing.clear()
            station.keys._keychains = lambda: []
        answer = client.post("/api/upload/forget-key", json={"operator": "sam"})
        assert answer.status_code == 409 and answer.json() == {
            "detail": text.REFUSALS["keychain_failed"],
            "reason": "keychain_failed",
        }
        assert client.get("/api/upload").json()["setup"]["key"]["present"] is True
    assert len(station.keychain.items) == 1


def test_an_uploader_that_could_not_start_says_so_and_refuses_every_command(station: Station):
    app, _recorder = _app(station)
    app.state.upload = UnavailableUpload()
    client = _at_station(app)
    told = client.get("/api/upload")
    assert told.status_code == 200 and told.json()["state"] == "unavailable"
    assert told.json()["headline"] == "Upload could not start on this station."
    assert told.json()["line"] == {"text": "Upload needs attention", "shape": "attention"}
    assert told.json()["ready"] is False and told.json()["auto"]["held"] == text.REFUSALS["unavailable"]
    assert told.json()["batches"] == [] and told.json()["setup"]["connection"]["testable"] is False
    for method, path, body in (
        ("PUT", "/api/upload/settings", {"settings": station.settings()}),
        ("PUT", "/api/upload/key", KEY),
        ("POST", "/api/upload/test", {}),
        ("POST", "/api/upload/now", {}),
        ("POST", "/api/upload/auto", {"on": True}),
        ("POST", "/api/upload/pause", {}),
        ("POST", "/api/upload/forget-key", {}),
        ("POST", "/api/upload/hold", {"batch": "session_a"}),
        ("POST", "/api/upload/release", {"batch": "session_a"}),
    ):
        answer = client.request(method, path, json=body)
        assert answer.status_code == 503, path
        assert answer.json() == {"detail": text.REFUSALS["unavailable"], "reason": "unavailable"}
    # End of day changes nothing and still answers.
    assert client.post("/api/upload/end-of-day", json={}).json()["ended_open_batch"] is False


def test_a_status_that_cannot_be_put_together_is_answered_as_upload_needing_attention(
    station: Station, monkeypatch, caplog
):
    app, _recorder = _app(station)
    monkeypatch.setattr(
        station.service, "describe", lambda *_arguments: (_ for _ in ()).throw(TypeError("a value"))
    )
    with caplog.at_level(logging.ERROR):
        told = _elsewhere(app).get("/api/upload")
    assert told.status_code == 200 and told.json()["state"] == "unavailable" and told.json()["at_station"] is False
    assert "could not be put together (TypeError)" in caplog.text and "a value" not in caplog.text


def test_what_cannot_be_saved_or_kept_is_said_without_a_path(station: Station, tmp_path: Path, monkeypatch):
    app, _recorder = _app(station)
    client = _at_station(app)
    monkeypatch.setattr(station.service, "pause", lambda: (_ for _ in ()).throw(OSError(f"{tmp_path}/somewhere")))
    answer = client.post("/api/upload/pause", json={})
    assert answer.status_code == 503 and str(tmp_path) not in answer.text
    (tmp_path / "config" / ".git").mkdir(parents=True)
    refused = client.put("/api/upload/settings", json={"settings": station.settings()})
    assert refused.status_code == 409 and refused.json()["reason"] == "settings_in_source"
    assert "inside a source code folder" in refused.json()["detail"] and str(tmp_path) not in refused.text


def test_end_of_day_ends_the_open_batch_only_when_it_will_be_uploaded(station: Station):
    app, recorder = _app(station)
    client = _at_station(app)
    recorder.open = "session_open"
    # Not set up, or the switch off: the batch is left as the operator left it.
    untouched = client.post("/api/upload/end-of-day", json={}).json()
    assert untouched["ended_open_batch"] is False and untouched["ended_sentence"] is None
    station.set_up()
    assert client.post("/api/upload/end-of-day", json={}).json()["ended_open_batch"] is False
    assert recorder.ended == 0
    station.service.set_auto(True)
    recorder.busy = True
    busy = client.post("/api/upload/end-of-day", json={})
    assert busy.status_code == 409 and busy.json() == {"detail": text.END_OF_DAY_BUSY}
    recorder.busy = False
    ended = client.post("/api/upload/end-of-day", json={})
    assert ended.status_code == 200 and ended.json()["ended_open_batch"] is True and recorder.ended == 1
    assert ended.json()["ended_sentence"] == text.END_OF_DAY_ENDED
    # With nothing open there is nothing to end.
    assert (
        client.post("/api/upload/end-of-day", json={}).json()["ended_open_batch"] is False and recorder.ended == 1
    )
    # A practice batch is left open: nothing of it is uploaded, and leaving practice is the operator's own step.
    recorder.open, recorder.practice = "session_practice", True
    left = client.post("/api/upload/end-of-day", json={}).json()
    assert left["ended_open_batch"] is False and left["ended_sentence"] is None and recorder.ended == 1
    assert recorder.open == "session_practice"


def test_the_answer_to_end_of_day_does_not_call_the_batch_it_just_ended_open(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    app, recorder = _app(station)
    client = _at_station(app)
    station.set_up()
    station.service.set_auto(True)
    recorder.open = session.name
    station.service.observe(recording=False, open_session=session.name)
    station.service.round()
    before = client.get("/api/upload").json()
    assert before["batches"][0]["open"] is True and "is still open" in before["detail"]
    # The answer is put together before the uploader has looked again: it must not contradict itself.
    answer = client.post("/api/upload/end-of-day", json={}).json()
    assert answer["ended_open_batch"] is True and answer["ended_sentence"] == text.END_OF_DAY_ENDED
    (row,) = answer["batches"]
    assert row["open"] is False and row["sentence"].endswith(text.BATCH_JUST_ENDED)
    assert "still open" not in json.dumps(answer)
    # The uploader then looks, takes the batch for ended, and sends it.
    station.service.round()
    station.service.round()
    assert client.get("/api/upload").json()["batches"][0]["state"] == "uploaded"


def test_a_refused_request_body_still_holds_no_key_afterwards():
    body = dict(KEY, operator="alex")
    upload_routes.key_from_request(body)
    assert json.dumps(body) == '{"operator": "alex"}'


def test_a_batch_is_held_back_and_released_from_any_device(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    app, _recorder = _app(station)
    station.set_up()
    far = _elsewhere(app)
    held = far.post("/api/upload/hold", json={"batch": session.name})
    assert held.status_code == 200 and held.headers["cache-control"] == "no-store"
    # The answer is the status with the hold already in it.
    assert held.json()["batches"][0]["held"] is True and held.json()["held_back"] == {"batches": 1, "takes": 1}
    assert held.json()["line"]["text"] == "Upload: 1 batch held back"
    released = _at_station(app).post("/api/upload/release", json={"batch": session.name})
    assert released.status_code == 200 and released.json()["batches"][0]["held"] is False
    assert released.json()["state"] == "waiting"
    # A batch that is not listed, or no batch at all, is refused with a sentence and changes nothing.
    for body in ({"batch": "session_of_nobody"}, {"batch": "../elsewhere"}, {}):
        for action in ("hold", "release") if body != {"batch": "session_of_nobody"} else ("hold",):
            answer = far.post(f"/api/upload/{action}", json=body)
            assert answer.status_code == 409, (action, body)
            assert answer.json() == {"detail": text.REFUSALS["no_such_batch"], "reason": "no_such_batch"}
    assert (
        far.post(
            "/api/upload/hold", json={"batch": session.name}, headers={"X-Control-Token": "wrong"}
        ).status_code
        == 403
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="the administrator writes into any directory")
def test_a_hold_that_cannot_be_written_is_said_without_a_path(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    app, _recorder = _app(station)
    station.set_up()
    client = _at_station(app)
    folder = station.out / ".egocap" / "held-batches"
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o500)
    try:
        refused = client.post("/api/upload/hold", json={"batch": session.name})
        assert refused.status_code == 503 and str(station.out) not in refused.text
        assert refused.json() == {"detail": text.REFUSALS["hold_not_noted"], "reason": "hold_not_noted"}
        assert client.get("/api/upload").json()["batches"][0]["held"] is False
        folder.chmod(0o700)
        assert client.post("/api/upload/hold", json={"batch": session.name}).status_code == 200
        folder.chmod(0o500)
        stuck = client.post("/api/upload/release", json={"batch": session.name})
        assert stuck.status_code == 503 and str(station.out) not in stuck.text
        assert stuck.json() == {"detail": text.REFUSALS["hold_not_cleared"], "reason": "hold_not_cleared"}
        assert client.get("/api/upload").json()["batches"][0]["held"] is True
    finally:
        folder.chmod(0o700)


def test_end_of_day_leaves_an_open_batch_that_is_held_back_open(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    app, recorder = _app(station)
    client = _at_station(app)
    station.set_up()
    station.service.set_auto(True)
    recorder.open = session.name
    station.service.observe(recording=False, open_session=session.name)
    station.service.round()
    held = client.post("/api/upload/hold", json={"batch": session.name}).json()
    assert held["end_of_day"] == text.END_OF_DAY_LEAVES_HELD
    left = client.post("/api/upload/end-of-day", json={}).json()
    # Left open, and said to be: takes recorded into it later join the hold.
    assert left["ended_open_batch"] is False and left["ended_sentence"] == text.END_OF_DAY_LEAVES_HELD
    assert recorder.ended == 0 and recorder.open == session.name
    # Released, it is ended and uploaded like every other open batch.
    client.post("/api/upload/release", json={"batch": session.name})
    assert (
        client.post("/api/upload/end-of-day", json={}).json()["ended_open_batch"] is True and recorder.ended == 1
    )


def test_end_of_day_ends_its_own_batch_whatever_another_recorder_holds_back(station: Station):
    own = make_session(station.out)
    add_take(own, 0, "kept")
    other = make_session(station.out, session_name(clock="110000", tail="other0"))
    add_take(other, 0, "kept")
    app, recorder = _app(station)
    client = _at_station(app)
    station.set_up()
    station.service.set_auto(True)
    # The uploader takes the other batch for an open one, and it is held back; this recorder has its own open.
    station.service.observe(recording=False, open_session=other.name)
    station.service.round()
    held = client.post("/api/upload/hold", json={"batch": other.name}).json()
    assert [(row["open"], row["held"]) for row in held["batches"] if row["id"] == other.name] == [(True, True)]
    recorder.open = own.name
    ended = client.post("/api/upload/end-of-day", json={}).json()
    assert ended["ended_open_batch"] is True and recorder.ended == 1
