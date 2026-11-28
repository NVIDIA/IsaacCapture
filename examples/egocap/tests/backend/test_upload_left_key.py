# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A key that may be left in a keychain that could not be reached: noted, said, never used, and taken out as
soon as the keychain can be reached. And no state of the station without a way out from the page.

"Unreachable" is an empty listing of keychains (a session without the login's keychain); "locked" is a keychain
that is listed and refuses every call.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap_web import upload_routes
from egocap_web import upload_settings as us
from egocap_web import upload_text as text
from egocap_web.upload_keychain import KeyStore
from tests.backend.conftest import STAND_IN_KEY_ID
from tests.backend.upload_fakes import Station, add_take, make_session
from tests.support.s3_stand_in import Key, StandIn

TOKEN = "t" * 43
PAGE = "http://127.0.0.1:8000"
KEY = {"access_key_id": "example-key-id", "secret_key": "example-secret-value", "operator": "alex"}


class _Rig:
    """A station set up with its key in the keychain, then served through the routes by an uploader whose
    listing of keychains can be emptied."""

    def __init__(self, tmp_path: Path, store: StandIn) -> None:
        self.station = Station(tmp_path, store)
        add_take(make_session(self.station.out), 0, "kept")
        self.station.set_up()
        self.reachable = True
        keys = KeyStore(lambda: [self.station.keychain] if self.reachable else [])
        self.service = self.station.new_service(keys)
        # Asked at every round here, where the real one asks a keychain that failed only once a minute.
        self.service._left_key_seconds = 0.0
        app = FastAPI()
        app.include_router(upload_routes.router)
        app.state.upload = self.service
        app.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=None)
        headers = {"X-Control-Token": TOKEN, "Origin": PAGE}
        self.http = TestClient(app, base_url=PAGE, client=("127.0.0.1", 5), headers=headers)

    def told(self) -> dict:
        return self.http.get("/api/upload").json()

    @property
    def in_keychain(self) -> bool:
        return bool(self.station.keychain.items)

    def notices(self) -> list[str]:
        return [notice["id"] for notice in self.told()["notices"]]


@pytest.fixture
def rig(tmp_path: Path, stand_in: StandIn) -> _Rig:
    return _Rig(tmp_path, stand_in)


def _says_removed(told: dict) -> bool:
    said = json.dumps([told["headline"], told["detail"], told["setup"]["key"]["sentence"], told["notices"]])
    return "was removed" in said or "removed from this" in said


def test_a_key_replaced_while_its_keychain_cannot_be_reached_is_noted_said_and_taken_out_later(rig: _Rig):
    rig.reachable = False
    rig.service.round()
    # Forget key is refused: the key is still in the keychain, and that is what is said.
    refused = rig.http.post("/api/upload/forget-key", json={})
    assert refused.status_code == 409 and refused.json()["reason"] == "keychain_failed"
    # The key is entered again: it is held in memory, and the first one may still be in the keychain.
    entered = rig.http.put("/api/upload/key", json=dict(KEY))
    assert entered.status_code == 200 and entered.json()["setup"]["key"]["where"] == "memory"
    assert rig.in_keychain and rig.service._state.read()["key_left"] is True
    assert rig.notices() == ["memory", "key_left"]
    # Forget key, now of the key in memory: it is not said to be removed, since the first may still be there.
    forgotten = rig.http.post("/api/upload/forget-key", json={})
    assert forgotten.status_code == 200 and forgotten.json()["state"] == "key_forgotten"
    assert not _says_removed(forgotten.json()) and forgotten.json()["detail"].startswith(text.KEY_LEFT)
    assert rig.notices() == ["key_left"] and rig.in_keychain
    # The item left behind is never used: nothing is signed, whatever is pressed.
    signed = len(rig.station.store.signed_requests())
    rig.service._state.change(lambda state: state.update(auto=True))
    rig.service.round()
    assert len(rig.station.store.signed_requests()) == signed
    # The keychain can be reached again: at the next round the key is taken out, and the page then says so.
    rig.reachable = True
    rig.service.round()
    assert not rig.in_keychain and rig.notices() == []
    assert rig.told()["detail"].startswith("It was removed from this computer")


def test_a_locked_keychain_is_asked_again_seldom_and_the_note_goes_when_it_lets_go(rig: _Rig):
    rig.station.keychain.failing = {"get", "set", "delete"}
    rig.service.round()
    entered = rig.http.put("/api/upload/key", json=dict(KEY))
    assert entered.json()["setup"]["key"]["where"] == "memory" and rig.notices() == ["memory", "key_left"]
    asked: list[str] = []
    remove_item = rig.service._keys.remove_item
    rig.service._keys.remove_item = lambda name: (asked.append(name), remove_item(name))[1]
    # Once a minute at the most: a locked keychain may ask the person at the screen each time it is asked.
    rig.service._left_key_seconds = 3600.0
    rig.service._left_key_asked = float("-inf")
    for _ in range(3):
        rig.service.round()
    # One round asked, under the names a key of this directory can be under; the others did not.
    assert len(asked) == len(set(asked)) == 2 and rig.in_keychain
    rig.station.keychain.failing = set()
    rig.service._left_key_seconds = 0.0
    rig.service.round()
    assert not rig.in_keychain and rig.notices() == ["memory"]
    # The key in memory is the station's key all along.
    assert rig.told()["setup"]["key"]["present"] is True


def test_with_the_keychain_unreachable_and_the_settings_unreadable_the_page_still_leads_out(rig: _Rig):
    rig.reachable = False
    (rig.station.config / us.SETTINGS_FILE_NAME).write_text("{ damaged")
    rig.service.round()
    assert rig.told()["state"] == "settings_refused" and rig.told()["actions"] == ["enter_settings"]
    # The settings can be entered. Nobody can say they name the storage the key was entered for, so the key
    # is to be forgotten; it cannot be taken out of the keychain now, and the page says what happens.
    saved = rig.http.put("/api/upload/settings", json={"settings": rig.station.settings()})
    assert saved.status_code == 200 and saved.json()["state"] == "key_dropped"
    assert rig.notices() == ["key_left"] and rig.in_keychain and not _says_removed(saved.json())
    assert saved.json()["setup"]["key"]["sentence"].endswith(text.KEY_LEFT)
    # From there the key is entered and tested, and the station uploads.
    assert rig.http.put("/api/upload/key", json=dict(KEY)).status_code == 200
    assert rig.http.post("/api/upload/test", json={}).status_code == 200
    rig.service.round()
    assert rig.told()["state"] == "waiting"
    assert rig.http.post("/api/upload/now", json={}).status_code == 200
    rig.service.round()
    assert rig.told()["state"] == "up_to_date" and rig.notices() == ["memory", "key_left"]
    rig.reachable = True
    rig.service.round()
    assert not rig.in_keychain and rig.notices() == ["memory"]


def test_a_changed_address_is_still_refused_while_the_settings_can_be_read(rig: _Rig):
    rig.reachable = False
    rig.service.round()
    changed = {"settings": {"endpoint": "https://storage.example.com"}, "merge": True}
    refused = rig.http.put("/api/upload/settings", json=changed)
    assert refused.status_code == 409 and refused.json()["reason"] == "keychain_failed"
    assert rig.service._settings.endpoint == rig.station.store.url and rig.told()["setup"]["key"]["present"]
    # The way out of this state is on the page: unlock the keychain and test, or replace the key.
    rig.http.post("/api/upload/test", json={})
    rig.service.round()
    told = rig.told()
    assert told["state"] == "held" and told["actions"] == ["test", "replace_key"]
    assert told["steps"][0].startswith("Unlock this computer's keychain") and "Only if" in told["steps"][2]


def test_a_keychain_that_garbles_keeps_nothing_and_nothing_is_noted(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in)
    station.service.save_settings(station.settings(), "alex", merge=False)
    station.keychain.gives_back = "something else"
    assert station.service.save_key(station.key(), "alex") == "memory"
    # What the keychain took was taken out again at once: no item, so no note.
    assert station.keychain.items == {} and station.service._state.read()["key_left"] is False


def test_a_computer_with_no_keychain_is_never_told_a_key_may_be_left(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, keychain=False)
    station.set_up()
    station.service.save_key(station.key(), "alex")
    station.service.forget_key("alex")
    told = station.service.describe(True)
    assert station.service._state.read()["key_left"] is False and told["notices"] == []
    assert told["detail"].startswith("It was removed from this computer")
    # Forget key with no key at all changes nothing and fails nothing.
    station.service.forget_key("alex")
    assert station.state() == "key_forgotten"


def test_a_key_put_in_the_keychain_is_the_item_there_and_nothing_is_left(rig: _Rig):
    rig.reachable = False
    rig.service.round()
    rig.http.put("/api/upload/key", json=dict(KEY))
    assert rig.service._state.read()["key_left"] is True
    # The keychain is back before any round: the next key goes into it, over whatever was there.
    rig.reachable = True
    rig.http.put("/api/upload/key", json=dict(KEY))
    assert rig.service._state.read()["key_left"] is False and rig.in_keychain and rig.notices() == []
    # A note that outlived that (a state file from another moment) is dropped without touching the key.
    rig.service._state.change(lambda state: state.update(key_left=True))
    rig.service.round()
    assert rig.service._state.read()["key_left"] is False and rig.in_keychain
    assert rig.service._key(rig.service._settings) is not None


def test_a_key_that_ran_out_and_was_held_in_memory_is_dropped_and_the_earlier_one_stays_noted(rig: _Rig):
    rig.station.store.keys["dated"] = Key("dated-secret", token="dated-token")
    rig.reachable = False
    rig.service.round()
    dated = {"access_key_id": "dated", "secret_key": "dated-secret", "session_token": "dated-token"}
    assert rig.http.put("/api/upload/key", json=dated).status_code == 200
    rig.station.store.keys["dated"].expired = True
    rig.http.post("/api/upload/test", json={})
    rig.service.round()
    told = rig.told()
    # The key in memory is gone; the first one may still be in the keychain, so nothing says "removed".
    assert told["state"] == "key_run_out" and rig.notices() == ["key_left"] and not _says_removed(told)
    assert told["setup"]["key"]["sentence"].startswith("Run out today") and rig.in_keychain


def test_a_key_recorded_in_memory_that_memory_no_longer_holds_is_said_to_be_lost(rig: _Rig):
    rig.reachable = False
    rig.service.round()
    rig.http.put("/api/upload/key", json=dict(KEY))
    rig.service._keys.drop_from_memory()
    assert rig.service._key(rig.service._settings) is None
    state = rig.service._state.read()
    # Not "removed from the keychain": it never was in one. And the earlier item stays noted.
    assert state["key_gone"]["why"] == "restarted" and state["key_left"] is True


def test_a_key_someone_took_out_of_the_keychain_leaves_nothing_to_note(rig: _Rig):
    rig.service._state.change(lambda state: state.update(key_left=True))
    rig.station.keychain.items.clear()
    assert rig.service._key(rig.service._settings) is None
    state = rig.service._state.read()
    assert state["key_gone"]["why"] == "missing" and state["key_left"] is False
    assert STAND_IN_KEY_ID not in json.dumps(state)
