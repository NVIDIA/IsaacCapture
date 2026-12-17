# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A settings file replaced on disk by something other than the page: a copied-over file, a tool that hands
settings out.

The key's record holds a digest of the server it was entered for, and the test's result a digest of everything
that decides where data goes. Settings read from disk that give another digest get neither the key nor the
test, whatever ``revision`` text the file carries: the other server receives no signed request.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from egocap_web import upload_settings as us
from egocap_web.upload_service import UploadRefused
from tests.backend.conftest import STAND_IN_BUCKET, STAND_IN_KEY_ID, STAND_IN_SECRET
from tests.backend.upload_fakes import Station, add_take, make_session
from tests.support.s3_stand_in import Key, StandIn


def _replace_on_disk(station: Station, keep_revision: bool, **changes) -> None:
    """Put another settings file in the place of the station's, as a copy or a sync tool would."""
    path = station.config / us.SETTINGS_FILE_NAME
    stored = json.loads(path.read_text())
    stored.update(changes)
    if not keep_revision:
        stored["revision"] = "another-revision"
    staged = path.with_suffix(".new")
    staged.write_text(json.dumps(stored))
    staged.chmod(0o600)
    os.replace(staged, path)


@pytest.fixture
def other():
    """A second storage that knows the same key: it would take the station's requests, if any were sent."""
    store = StandIn()
    store.buckets.add(STAND_IN_BUCKET)
    store.keys[STAND_IN_KEY_ID] = Key(STAND_IN_SECRET)
    yield store
    store.close()


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    station = Station(tmp_path, stand_in)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    return station


def _try_everything(station: Station, service) -> None:
    """What an operator, or the switch, would do next: test, switch on, upload."""
    for command in (service.start_test, lambda: service.set_auto(True), service.upload_now):
        try:
            command()
        except UploadRefused:
            pass
        service.round()


@pytest.mark.parametrize("keep_revision", [True, False])
def test_a_file_that_names_another_server_gets_neither_the_key_nor_the_test(
    station: Station, other: StandIn, keep_revision, caplog
):
    station.service.set_auto(True)
    station.service.pause()
    _replace_on_disk(station, keep_revision, endpoint=other.url)
    station.service.resume()
    station.service.round()
    told = station.service.describe(True)
    # The key is forgotten: its record is gone and so is its item in the keychain.
    assert told["state"] == "key_dropped" and told["setup"]["key"]["present"] is False
    assert station.service._state.read()["key"] is None and station.keychain.items == {}
    assert told["ready"] is False and told["test"]["current"] is False
    _try_everything(station, station.service)
    assert other.requests == [] and station.sent() == []
    assert "name another server than the key's" in caplog.text and other.url not in caplog.text


def test_a_file_replaced_while_the_backend_was_stopped_is_treated_the_same(station: Station, other: StandIn):
    _replace_on_disk(station, True, endpoint=other.url)
    again = station.new_service()
    # Before its first round: nothing may be sent on the word of the old test, and a press is refused.
    assert again.describe(True)["state"] == "needs_test"
    with pytest.raises(UploadRefused):
        again.upload_now()
    _try_everything(station, again)
    assert again.describe(True)["state"] == "key_dropped" and station.keychain.items == {}
    assert other.requests == [] and station.sent() == []


@pytest.mark.parametrize(
    "changes",
    [
        {"proxy": "http://proxy.example.com:3128"},
        {"ca_pem": "-----BEGIN CERTIFICATE-----\nnot the same authority\n-----END CERTIFICATE-----"},
    ],
)
def test_another_proxy_or_authority_is_another_server_too(station: Station, changes):
    _replace_on_disk(station, True, **changes)
    station.service.round()
    assert station.state() == "key_dropped" and station.keychain.items == {}


@pytest.mark.parametrize(
    "changes",
    [
        {"bucket": "another-bucket"},
        {"region": "another-region"},
        {"addressing_style": "virtual"},
        {"kept_folder": "elsewhere/kept"},
        {"flagged_folder": "elsewhere/aside"},
        {"aligned_folder": "elsewhere/aligned"},
    ],
)
def test_the_same_server_with_another_destination_keeps_the_key_and_needs_a_test(
    station: Station, stand_in: StandIn, changes
):
    stand_in.buckets.add("another-bucket")
    signed = len(stand_in.signed_requests())
    # The revision is kept: the file says it is the settings that were tested, and it is not.
    _replace_on_disk(station, True, **changes)
    station.service.round()
    told = station.service.describe(True)
    assert told["state"] == "needs_test" and told["setup"]["key"]["present"] is True
    assert told["test"]["current"] is False and told["ready"] is False
    for command in (station.service.upload_now, lambda: station.service.set_auto(True)):
        with pytest.raises(UploadRefused):
            command()
    station.service.round()
    # Nothing was signed for the destination nobody tested.
    assert len(stand_in.signed_requests()) == signed and station.sent() == []
    assert stand_in.names("another-bucket") == []


def test_values_that_do_not_decide_where_data_goes_leave_the_test_standing(station: Station):
    _replace_on_disk(station, True, read_timeout_s=30, attempts=2, speed_limit_mb_s=5)
    station.service.round()
    assert station.state() == "waiting" and station.service._settings.attempts == 2
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"


def test_the_two_digests_say_which_values_each_speaks_for(station: Station):
    saved = station.service._settings
    record = station.service._state.read()
    assert record["key"]["server"] == saved.server_digest()
    assert record["test"]["destination"] == saved.destination_digest()
    names = {"endpoint": "https://storage.example.com", "proxy": "system", "ca_pem": "-----BEGIN CERTIFICATE-----"}
    for name, value in names.items():
        moved = replace(saved, **{name: value})
        assert moved.server_digest() != saved.server_digest() and not moved.same_server(saved)
        assert moved.destination_digest() != saved.destination_digest()
    for name in ("bucket", "region", "kept_folder", "flagged_folder", "aligned_folder"):
        moved = replace(saved, **{name: "another"})
        assert moved.same_server(saved) and moved.destination_digest() != saved.destination_digest()
    styled = replace(saved, addressing_style="virtual")
    assert styled.same_server(saved) and styled.destination_digest() != saved.destination_digest()
    for name in ("connect_timeout_s", "read_timeout_s", "part_size_mb", "parts_at_once", "speed_limit_mb_s"):
        tuned = replace(saved, **{name: 7})
        assert tuned.destination_digest() == saved.destination_digest()
    # A value is kept apart from the next: moving a letter from one to the other is another destination.
    one, two = replace(saved, bucket="ab", region="c"), replace(saved, bucket="a", region="bc")
    assert one.destination_digest() != two.destination_digest()
    # Neither digest is the address or holds it.
    assert saved.endpoint not in json.dumps(record) and station.store.url not in json.dumps(record)


def test_the_key_is_never_read_for_settings_it_was_not_entered_for(station: Station, other: StandIn):
    elsewhere = replace(station.service._settings, endpoint=other.url)
    assert station.service._key(station.service._settings) is not None
    assert station.service._key(elsewhere) is None
    # Nothing was noted about the key: it is still the station's, for its own server.
    assert station.service._state.read()["key"] is not None and station.keychain.items
    # However a run came to hold other settings than the tested ones, it signs nothing with them.
    station.service.upload_now()
    station.service._settings = elsewhere
    assert station.service._send(station.service._epoch) is False
    assert other.requests == [] and station.sent() == []


def test_a_key_that_cannot_be_taken_out_of_the_keychain_is_dropped_all_the_same_and_said_to_be_left(
    station: Station, other: StandIn
):
    reachable = station.keys._keychains
    station.keys._keychains = lambda: []
    station.service._left_key_seconds = 0.0
    _replace_on_disk(station, True, endpoint=other.url)
    station.service.round()
    told = station.service.describe(True)
    assert told["state"] == "key_dropped" and station.service._state.read()["key_left"] is True
    assert [notice["id"] for notice in told["notices"]] == ["key_left"]
    _try_everything(station, station.service)
    assert other.requests == [] and len(station.keychain.items) == 1
    # The keychain can be reached again: the key is taken out of it at the next round.
    station.keys._keychains = reachable
    station.service.round()
    assert station.keychain.items == {} and station.service.describe(True)["notices"] == []


def test_a_station_whose_state_cannot_be_written_still_sends_nothing_to_the_other_server(
    station: Station, other: StandIn, monkeypatch
):
    _replace_on_disk(station, True, endpoint=other.url)
    monkeypatch.setattr(
        station.service._state, "change", lambda apply: (_ for _ in ()).throw(OSError("a full disk"))
    )
    station.service._requested = True
    station.service.round()
    # The record could not be changed, so it still names a key: the key is not read for these settings.
    assert station.service._state.read()["key"] is not None
    assert station.service._send(station.service._epoch) is False and other.requests == []
