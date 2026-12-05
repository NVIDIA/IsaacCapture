# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What upload remembers between runs."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from egocap_web.upload_settings import SettingsRefused, SettingsStore
from egocap_web.upload_state import STATE_FILE_NAME, StateStore


def test_a_fresh_station_has_the_switch_off_and_nothing_else(tmp_path: Path):
    state = StateStore(SettingsStore(tmp_path / "upload")).read()
    assert state == {
        "auto": False,
        "paused": False,
        "key": None,
        "key_gone": None,
        "key_left": False,
        "left_item": None,
        "test": None,
        "hold": None,
        "in_flight": [],
    }
    assert not (tmp_path / "upload").exists()


def test_a_change_is_written_privately_and_survives_a_restart(tmp_path: Path):
    settings = SettingsStore(tmp_path / "upload")
    store = StateStore(settings)
    key = {"where": "keychain", "since": "2026-11-27T08:52:00", "by": "alex", "id": "one", "server": "a server"}
    key["item"] = "an item"
    returned = store.change(lambda state: state.update(auto=True, key=dict(key)))
    assert returned["auto"] is True
    path = settings.directory / STATE_FILE_NAME
    assert stat.S_IMODE(os.lstat(path).st_mode) == 0o600
    # A copy is handed out: changing it changes nothing kept.
    returned["auto"] = False
    store.read()["key"]["where"] = "elsewhere"
    assert store.read()["auto"] is True and store.read()["key"] == key
    assert StateStore(settings).read()["key"] == key


@pytest.mark.parametrize("content", ["not json", "[1]", json.dumps({"auto": True, "unknown": 1})])
def test_a_damaged_or_older_file_reads_as_far_as_it_can_be_trusted(tmp_path: Path, content):
    settings = SettingsStore(tmp_path / "upload")
    settings.directory.mkdir(mode=0o700)
    (settings.directory / STATE_FILE_NAME).write_text(content)
    state = StateStore(settings).read()
    assert set(state) == {
        "auto",
        "paused",
        "key",
        "key_gone",
        "key_left",
        "left_item",
        "test",
        "hold",
        "in_flight",
    }
    assert state["auto"] is (content.startswith("{"))


def test_state_in_a_refused_place_is_neither_read_nor_written(tmp_path: Path):
    repository = tmp_path / "repository"
    (repository / ".git").mkdir(parents=True)
    (repository / STATE_FILE_NAME).write_text(json.dumps({"auto": True}))
    store = StateStore(SettingsStore(repository))
    assert store.read()["auto"] is False
    with pytest.raises(SettingsRefused):
        store.change(lambda state: state.update(paused=True))
    assert store.read()["paused"] is False
    assert json.loads((repository / STATE_FILE_NAME).read_text()) == {"auto": True}


_CHECK = {"id": "key", "group": "reaching", "title": "Access key", "state": "passed", "word": "Accepted"}
_TEST = {
    "revision": "r",
    "destination": "a destination",
    "key": "one",
    "at": "2026-11-27T08:57:00",
    "passed": True,
    "kind": None,
    "folder": None,
    "clock_ahead_s": None,
    "writable": 3,
    "tags": True,
    "arrival": True,
    "may_list": False,
    "may_delete": False,
    "bytes_per_second": 4.1e7,
    "checks": [{**_CHECK, "sentence": "Accepted by the storage.", "steps": []}],
}
_GOOD = {
    "auto": True,
    "paused": False,
    "key": {
        "where": "memory",
        "since": "2026-11-27T08:52:00",
        "by": "alex",
        "id": "one",
        "server": "a server",
        "item": "an item",
    },
    "key_gone": {"why": "forgotten", "at": "2026-11-27T15:02:00", "by": "sam"},
    "key_left": True,
    "left_item": "an item",
    "test": _TEST,
    "hold": {"kind": "key_unknown", "at": "2026-11-27T09:00:00"},
    "in_flight": [{"name": "a/b", "attempt": "one"}],
}


def _stored(tmp_path: Path, content: dict) -> dict:
    settings = SettingsStore(tmp_path / "upload")
    settings.directory.mkdir(mode=0o700, exist_ok=True)
    (settings.directory / STATE_FILE_NAME).write_text(json.dumps(content))
    return StateStore(settings).read()


def test_a_state_this_code_wrote_is_read_back_whole(tmp_path: Path):
    assert _stored(tmp_path, _GOOD) == _GOOD


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("auto", "yes"),
        ("paused", 1),
        ("key", "x"),
        ("key", {"where": "a file", "since": "s", "by": "b", "id": "i", "server": "d", "item": "n"}),
        ("key", {"where": "keychain", "since": 5, "by": "b", "id": "i", "server": "d", "item": "n"}),
        # A key's record that does not say which server it was entered for is not a record to act on.
        ("key", {"where": "keychain", "since": "s", "by": "b", "id": "i"}),
        ("key_left", "perhaps"),
        ("key_gone", {"why": "stolen", "at": "a", "by": "b"}),
        ("key_gone", ["forgotten"]),
        ("test", 3),
        ("test", {**_TEST, "passed": "yes"}),
        # Nor is a test that does not say which destination it was made for.
        ("test", {name: value for name, value in _TEST.items() if name != "destination"}),
        ("test", {**_TEST, "writable": True}),
        ("test", {**_TEST, "bytes_per_second": None}),
        ("test", {**_TEST, "checks": ["not a check"]}),
        ("test", {**_TEST, "checks": [{**_CHECK, "sentence": "s", "steps": [1]}]}),
        ("test", {**_TEST, "checks": [{**_CHECK, "sentence": 7, "steps": []}]}),
        ("hold", "y"),
        ("hold", {"kind": "clock", "at": "a", "clock_ahead_s": "far"}),
        ("in_flight", 7),
    ],
)
def test_a_field_of_another_shape_reads_as_if_it_were_not_there(tmp_path: Path, name, value):
    state = _stored(tmp_path, {**_GOOD, name: value})
    fresh = {"auto": False, "paused": False, "key_left": False, "in_flight": []}
    assert _stored(tmp_path, {**_GOOD, "left_item": 7})["left_item"] is None
    assert state[name] == fresh.get(name)
    # The other fields are read as they are.
    assert all(state[other] == _GOOD[other] for other in _GOOD if other != name)


def test_entries_of_another_shape_are_dropped_from_the_files_in_parts(tmp_path: Path):
    left = [{"name": "a/b", "attempt": "one"}, {"name": 5, "attempt": "two"}, "three"]
    assert _stored(tmp_path, {**_GOOD, "in_flight": left})["in_flight"] == [{"name": "a/b", "attempt": "one"}]


def test_a_state_file_too_deep_to_parse_reads_as_fresh(tmp_path: Path):
    settings = SettingsStore(tmp_path / "upload")
    settings.directory.mkdir(mode=0o700)
    (settings.directory / STATE_FILE_NAME).write_text('{"auto": ' + "[" * 100000 + "]" * 100000 + "}")
    assert StateStore(settings).read()["auto"] is False


@pytest.mark.parametrize(
    "content", ["not json", "[1]", '"a text"', '{"auto": ' + "[" * 100000 + "]" * 100000 + "}"]
)
def test_a_state_file_that_could_not_be_read_is_said_to_be_so_and_is_not_a_state_without_a_key(
    tmp_path: Path, content
):
    settings = SettingsStore(tmp_path / "upload")
    settings.directory.mkdir(mode=0o700)
    (settings.directory / STATE_FILE_NAME).write_text(content)
    store = StateStore(settings)
    assert store.unreadable is True and store.read()["key"] is None
    # Once a record is written it can be read: the one that could not be is replaced.
    store.change(lambda state: state.update(paused=True))
    assert store.unreadable is False and StateStore(settings).unreadable is False


def test_a_state_file_that_is_absent_or_names_no_key_was_read(tmp_path: Path):
    settings = SettingsStore(tmp_path / "upload")
    assert StateStore(settings).unreadable is False
    settings.directory.mkdir(mode=0o700)
    (settings.directory / STATE_FILE_NAME).write_text(json.dumps({"auto": True, "key": {"where": "nowhere"}}))
    store = StateStore(settings)
    assert store.unreadable is False and store.read()["key"] is None


def test_a_state_file_this_login_may_not_read_or_in_a_refused_place_could_not_be_read(tmp_path: Path):
    settings = SettingsStore(tmp_path / "upload")
    settings.directory.mkdir(mode=0o700)
    path = settings.directory / STATE_FILE_NAME
    path.write_text(json.dumps({"auto": True}))
    path.chmod(0o000)
    try:
        assert StateStore(settings).unreadable is True
    finally:
        path.chmod(0o600)
    repository = tmp_path / "repository"
    (repository / ".git").mkdir(parents=True)
    assert StateStore(SettingsStore(repository)).unreadable is True
