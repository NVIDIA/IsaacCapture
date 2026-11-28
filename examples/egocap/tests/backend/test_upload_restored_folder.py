# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The configuration folder can be copied and put back; the keychain cannot.

The key's item in the keychain says whose it is: the server it was entered for and the station's record of it.
A folder put back from another day, a state file that was lost, an item of an older form: in each the key in
the keychain is not the station's, is never used, is taken out, and the page says so. The digests in the state
file are made with a random value kept beside the settings, so the state file alone confirms no guess.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import stat
from dataclasses import replace
from pathlib import Path

import pytest

from egocap_web import upload_settings as us
from egocap_web import upload_text as text
from egocap_web.upload_keychain import KeyStore
from egocap_web.upload_state import STATE_FILE_NAME
from tests.backend.upload_fakes import Station, add_take, make_session
from tests.support.s3_stand_in import Key, StandIn

ITEM = ("egocap-upload", "access-key")


def _storage(key_id: str, secret: str) -> StandIn:
    store = StandIn()
    store.buckets.add("example-bucket")
    store.keys[key_id] = Key(secret)
    return store


def _try_everything(service) -> None:
    """What an operator, or the switch, would do next: test, switch on, upload."""
    for command in (service.start_test, lambda: service.set_auto(True), service.upload_now):
        try:
            command()
        except Exception:  # noqa: BLE001, S110 - a refusal is one of the answers looked for
            pass
        service.round()


def test_a_folder_put_back_from_another_day_does_not_send_the_present_key_to_the_older_server(tmp_path: Path):
    older, present = _storage("key-for-older", "secret-older"), _storage("key-for-present", "secret-present")
    # The older server happens to know the present key too, so that anything sent to it would be accepted.
    older.keys["key-for-present"] = Key("secret-present")
    try:
        station = Station(tmp_path, older)
        add_take(make_session(station.out), 0, "kept")
        # Day 1: set up for the older server with its key, tested; the folder is copied away.
        station.service.save_settings(station.settings(endpoint=older.url), "alex", merge=False)
        station.service.save_key(station.key("key-for-older", "secret-older"), "alex")
        station.service.start_test()
        station.service.round()
        assert station.state() == "waiting"
        backup = tmp_path / "backup-of-day-1"
        shutil.copytree(station.config, backup)
        # Day 2: the station is moved to the present server, and the key replaced by that server's.
        station.service.save_settings(station.settings(endpoint=present.url), "alex", merge=False)
        station.service.save_key(station.key("key-for-present", "secret-present"), "alex")
        station.service.start_test()
        station.service.round()
        assert station.state() == "waiting" and json.loads(station.keychain.items[ITEM])["id"] == "key-for-present"
        # Day 3: the folder is put back whole from the copy; the keychain is as it is now.
        shutil.rmtree(station.config)
        shutil.copytree(backup, station.config)
        signed = len(older.signed_requests())
        service = station.new_service()
        _try_everything(service)
        # The key in the keychain is not the one the record put back was made for: nothing is signed with it.
        assert len(older.signed_requests()) == signed and len(present.signed_requests()) > 0
        assert not [name for name in older.names("example-bucket") if name.endswith("head.mp4")]
        told = service.describe(True)
        assert told["state"] == "key_forgotten" and told["actions"] == ["enter_key"]
        assert "was not the one this station had recorded" in told["setup"]["key"]["sentence"]
        # It was taken out of the keychain, and the page asks for the key again.
        assert station.keychain.items == {} and told["notices"] == []
    finally:
        older.close()
        present.close()


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    station = Station(tmp_path, stand_in)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    return station


def test_an_item_written_before_items_said_whose_they_are_is_not_used(station: Station, stand_in: StandIn):
    item = json.loads(station.keychain.items[ITEM])
    station.keychain.items[ITEM] = json.dumps({name: item[name] for name in ("id", "secret", "token")})
    signed = len(stand_in.signed_requests())
    _try_everything(station.service)
    assert len(stand_in.signed_requests()) == signed and station.sent() == []
    assert station.state() == "key_forgotten" and station.keychain.items == {}


def test_a_key_in_memory_is_not_used_under_another_record_either(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, keychain=False)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    signed = len(stand_in.signed_requests())
    station.service._state.change(lambda state: state["key"].update(id="another-record"))
    _try_everything(station.service)
    assert len(stand_in.signed_requests()) == signed and station.state() == "key_forgotten"
    assert not station.keys.in_memory


def test_a_key_that_is_not_the_stations_and_cannot_be_taken_out_is_said_to_be_left(station: Station):
    station.service._state.change(lambda state: state["key"].update(id="another-record"))
    station.keychain.failing.add("delete")
    station.service._left_key_seconds = 0.0
    _try_everything(station.service)
    told = station.service.describe(True)
    assert told["state"] == "key_forgotten" and [notice["id"] for notice in told["notices"]] == ["key_left"]
    assert told["setup"]["key"]["sentence"].endswith(text.KEY_LEFT) and station.keychain.items
    station.keychain.failing.clear()
    station.service.round()
    assert station.keychain.items == {} and station.service.describe(True)["notices"] == []


# --- a state file that was lost ----------------------------------------------------------------------------------


def test_a_key_whose_record_was_lost_is_taken_out_at_the_next_start(station: Station, stand_in: StandIn):
    (station.config / STATE_FILE_NAME).unlink()
    again = station.new_service()
    signed = len(stand_in.signed_requests())
    again.round()
    # No record owns the item: it is taken out, and only then is the page right to say there is no key.
    assert station.keychain.items == {}
    told = again.describe(True)
    assert told["state"] == "needs_key" and told["setup"]["key"]["sentence"] == "None on this station."
    assert told["notices"] == [] and len(stand_in.signed_requests()) == signed
    # Asked once: a keychain that holds nothing of upload's is not asked at every round.
    asked: list[int] = []
    remove_item = again._keys.remove_item
    again._keys.remove_item = lambda: (asked.append(1), remove_item())[1]
    again.round()
    assert asked == []


def test_while_such_a_key_cannot_be_taken_out_the_page_does_not_say_there_is_none(station: Station):
    (station.config / STATE_FILE_NAME).unlink()
    station.keychain.failing = {"get", "delete"}
    again = station.new_service()
    again.round()
    told = again.describe(True)
    assert told["state"] == "needs_key" and told["setup"]["key"]["sentence"] == text.KEY_UNRECORDED
    assert "None on this station" not in told["setup"]["key"]["sentence"]
    assert [notice["id"] for notice in told["notices"]] == ["key_left"]
    # A keychain that would not answer is asked again seldom, not at every round.
    asked: list[int] = []
    remove_item = again._keys.remove_item
    again._keys.remove_item = lambda: (asked.append(1), remove_item())[1]
    again.round()
    assert asked == []
    again._left_key_seconds = 0.0
    station.keychain.failing = set()
    again.round()
    assert asked == [1] and station.keychain.items == {}
    assert again.describe(True)["setup"]["key"]["sentence"] == "None on this station."


def test_a_station_that_never_set_upload_up_does_not_ask_the_keychain(tmp_path: Path, stand_in: StandIn):
    asked: list[str] = []

    class Watched:
        def get_password(self, *_names):
            asked.append("get")

        def delete_password(self, *_names):
            asked.append("delete")

    station = Station(tmp_path, stand_in)
    service = station.new_service(KeyStore(lambda: [Watched()]))
    for _ in range(3):
        service.round()
    assert asked == [] and service.describe(True)["state"] == "not_set_up"
    # Once it has settings, the keychain is asked, once, for a key no record owns.
    service.save_settings(station.settings(), "alex", merge=False)
    for _ in range(3):
        service.round()
    assert asked == ["get"]


def test_with_no_keychain_at_all_nothing_is_known_and_nothing_is_said(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, keychain=False)
    station.service.save_settings(station.settings(), "alex", merge=False)
    station.service._left_key_seconds = 0.0
    station.service.round()
    told = station.service.describe(True)
    assert told["notices"] == [] and told["setup"]["key"]["sentence"] == "None on this station."
    assert station.service._unrecorded_possible is True


# --- the random value in the digests -----------------------------------------------------------------------------


def test_the_state_file_alone_confirms_no_guessed_address_or_bucket(station: Station, stand_in: StandIn):
    state_text = (station.config / STATE_FILE_NAME).read_text()
    saved = station.service._settings
    record = json.loads(state_text)
    guesses = [saved.endpoint, stand_in.url, "example-bucket", saved.proxy, saved.ca_pem]
    plain = {
        hashlib.sha256(json.dumps(values).encode()).hexdigest()
        for values in ([saved.endpoint, saved.proxy, saved.ca_pem], [saved.endpoint], ["example-bucket"])
    }
    unkeyed = hmac.new(b"", json.dumps([saved.endpoint, saved.proxy, saved.ca_pem]).encode(), "sha256").hexdigest()
    # Neither a value, nor a digest anybody can make of the right guess without the station's random value.
    assert not any(guess and guess in state_text for guess in guesses)
    assert record["key"]["server"] not in plain | {unkeyed} and record["test"]["destination"] not in plain
    # With the value, which is in a file of its own beside the settings, the digests are the station's.
    salt_file = station.config / us.SALT_FILE_NAME
    salt = salt_file.read_text().strip()
    assert saved.salt == salt and len(salt) == 64 and salt not in state_text
    assert stat.S_IMODE(os.lstat(salt_file).st_mode) == 0o600
    assert record["key"]["server"] == saved.server_digest() == replace(saved, salt=salt).server_digest()
    assert replace(saved, salt="another").server_digest() != saved.server_digest()
    assert replace(saved, salt="another").destination_digest() != saved.destination_digest()
    # It is not in the settings file, and a settings file that carries the name is refused like any unknown name.
    settings_file = json.loads((station.config / us.SETTINGS_FILE_NAME).read_text())
    assert "salt" not in settings_file and salt not in json.dumps(settings_file)
    with pytest.raises(us.SettingsInvalid):
        us.parse_settings({**station.settings(), "salt": "x"})
    assert "salt" not in us.SETTING_NAMES and "salt" not in saved.which_are_set()


def test_the_random_value_is_kept_across_starts_and_saves(station: Station):
    before = station.service._settings.salt
    station.service.save_settings({"read_timeout_s": 30}, "alex", merge=True)
    assert station.service._settings.salt == before
    again = station.new_service()
    again.round()
    assert again._settings.salt == before and again.describe(True)["setup"]["key"]["present"] is True


@pytest.mark.parametrize("damage", ["lost", "emptied", "not a value", "readable by others", "a link"])
def test_a_random_value_that_is_lost_forgets_the_key_and_the_test(station: Station, stand_in: StandIn, damage):
    salt_file = station.config / us.SALT_FILE_NAME
    before = salt_file.read_text()
    if damage == "lost":
        salt_file.unlink()
    elif damage == "emptied":
        salt_file.write_text("")
    elif damage == "not a value":
        salt_file.write_text("Z" * 64)
    elif damage == "readable by others":
        salt_file.chmod(0o644)
    else:
        kept = station.config.parent / "kept-elsewhere"
        salt_file.rename(kept)
        salt_file.symlink_to(kept)
    signed = len(stand_in.signed_requests())
    again = station.new_service()
    _try_everything(again)
    told = again.describe(True)
    # The safe side: under a new value every digest made before is another's, so the key is forgotten (and
    # taken out of the keychain) and the test is not made. Nothing is signed.
    assert told["state"] == "key_dropped" and told["test"]["current"] is False
    assert station.keychain.items == {} and len(stand_in.signed_requests()) == signed
    after = (station.config / us.SALT_FILE_NAME).read_text()
    assert after != before and len(after.strip()) == 64
    assert stat.S_IMODE(os.lstat(station.config / us.SALT_FILE_NAME).st_mode) == 0o600
    assert not (station.config / us.SALT_FILE_NAME).is_symlink()


def test_a_random_value_that_cannot_be_written_is_kept_for_the_run_and_said_in_the_log(tmp_path: Path, caplog):
    store = us.SettingsStore(tmp_path / "upload")
    (tmp_path / "upload").mkdir(mode=0o700)
    (tmp_path / "upload" / us.SALT_FILE_NAME).mkdir()
    value = store.salt()
    assert len(value) == 64 and store.salt() == value
    assert "the value for upload's digests could not be kept (" in caplog.text and value not in caplog.text
    # Another start has another value: what was made under the first is not taken for its own.
    assert us.SettingsStore(tmp_path / "upload").salt() != value


def test_a_place_that_is_refused_gives_a_value_for_the_run_and_writes_nothing(tmp_path: Path):
    repository = tmp_path / "repository"
    (repository / ".git").mkdir(parents=True)
    store = us.SettingsStore(repository)
    assert len(store.salt()) == 64 and not (repository / us.SALT_FILE_NAME).exists()
