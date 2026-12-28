# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The access key: where it is kept, and that it never shows itself."""

from __future__ import annotations

import importlib
import json
import logging
import pickle
import traceback
from types import SimpleNamespace

import pytest

from egocap_web import upload_keychain as uk
from egocap_web.upload_keychain import AccessKey, KeychainFailed, KeyRefused, KeyStore, Secret
from tests.backend.upload_fakes import REAL_SYSTEM_KEYCHAINS, FakeKeychain, marker


def _key(token: bool = False) -> tuple[AccessKey, list[str]]:
    values = [marker("keyid"), marker("secret"), *([marker("token")] if token else [])]
    return AccessKey(*(Secret(value) for value in values)), values


def test_a_secret_never_shows_itself():
    value = marker("secret")
    secret = Secret(value)
    shown = [
        repr(secret),
        str(secret),
        f"{secret}",
        f"{secret!r:>20}",
        "%s %r" % (secret, secret),
        format(secret, "x"),
    ]
    assert all(value not in text and "<redacted>" in text for text in shown)
    assert secret.reveal() == value
    with pytest.raises(TypeError):
        json.dumps({"key": secret})
    with pytest.raises(TypeError):
        pickle.dumps(secret)
    assert not hasattr(secret, "__dict__")


def _fail_holding(key: AccessKey) -> None:
    holding = key  # noqa: F841 - a local variable for the traceback to list
    raise RuntimeError(f"failed with {key} and {key.secret}")


def test_a_key_never_shows_itself_in_an_error_or_its_local_variables():
    key, values = _key(token=True)
    assert repr(key) == "AccessKey(<redacted>)" and str(key) == repr(key)
    try:
        _fail_holding(key)
    except RuntimeError as error:
        frames = traceback.TracebackException.from_exception(error, capture_locals=True).stack
        # The frame that held the key, with its local variables as an error report would list them.
        report = "".join(traceback.StackSummary.from_list([frames[-1]]).format()) + str(error)
    assert "holding = AccessKey(<redacted>)" in report and "failed with AccessKey(<redacted>)" in report
    assert not any(value in report for value in values)


def test_a_key_is_taken_out_of_the_request_that_carried_it():
    body = {"access_key_id": "  id-part  ", "secret_key": "secret-part", "session_token": "", "operator": "alex"}
    key = uk.key_from_request(body)
    assert (key.key_id.reveal(), key.secret.reveal(), key.token) == ("id-part", "secret-part", None)
    assert body == {"operator": "alex"}
    with_token = uk.key_from_request({"access_key_id": "a", "secret_key": "b", "session_token": " c "})
    assert with_token.token.reveal() == "c"


@pytest.mark.parametrize(
    ("body", "part"),
    [
        ({"secret_key": "b"}, "access_key_id"),
        ({"access_key_id": "", "secret_key": "b"}, "access_key_id"),
        ({"access_key_id": "a"}, "secret_key"),
        ({"access_key_id": 7, "secret_key": "b"}, "access_key_id"),
        ({"access_key_id": "a", "secret_key": "b" * (uk.MAX_KEY_PART_CHARS + 1)}, "secret_key"),
        ({"access_key_id": "a b", "secret_key": "b"}, "access_key_id"),
        ({"access_key_id": "a", "secret_key": "b\nc"}, "secret_key"),
        ({"access_key_id": "a", "secret_key": "   "}, "secret_key"),
        ({"access_key_id": "a", "secret_key": "b", "session_token": ["c"]}, "session_token"),
        ({"access_key_id": "a", "secret_key": "b", "session_token": "c\x7fd"}, "session_token"),
    ],
)
def test_a_key_part_that_is_not_whole_text_is_refused_by_name_only(body, part):
    sent = dict(body)
    with pytest.raises(KeyRefused) as refused:
        uk.key_from_request(sent)
    assert refused.value.part == part and str(refused.value) == part
    # The request no longer holds any part, refused or not.
    assert sent == {}


def test_a_key_goes_to_the_keychain_and_comes_back():
    keychain = FakeKeychain()
    store = KeyStore(lambda: [keychain])
    assert store.load(in_keychain=True) is None
    key, values = _key(token=True)
    assert store.save(key) == uk.KEYCHAIN
    assert list(keychain.items) == [("egocap-upload", "access-key")]
    loaded = KeyStore(lambda: [keychain]).load(in_keychain=True)
    assert [loaded.key_id.reveal(), loaded.secret.reveal(), loaded.token.reveal()] == values
    plain, plain_values = _key()
    store.save(plain)
    back = store.load(in_keychain=True)
    assert back.token is None and back.secret.reveal() == plain_values[1]
    assert store.remove_item() is True
    assert keychain.items == {} and store.load(in_keychain=True) is None
    # Removing when there is nothing to remove is not an error: the keychain holds no item of ours.
    assert store.remove_item() is True


def test_without_a_keychain_the_key_is_held_in_memory_only():
    store = KeyStore(lambda: [])
    key, values = _key()
    assert store.save(key) == uk.MEMORY
    assert store.load() is key
    # Another run of the program has nothing.
    assert KeyStore(lambda: []).load() is None
    # With no keychain there is nobody to ask about an item: that is said, as neither gone nor still there.
    assert store.remove_item() is None and store.load() is key
    store.drop_from_memory()
    assert store.load() is None and not store.in_memory


@pytest.mark.parametrize("fault", ["set", "get", "garbled"])
def test_a_keychain_that_fails_or_garbles_leaves_the_key_in_memory(fault, caplog):
    keychain = FakeKeychain()
    if fault == "garbled":
        keychain.gives_back = "something else"
    else:
        keychain.failing.add(fault)
    store = KeyStore(lambda: [keychain])
    key, values = _key()
    with caplog.at_level(logging.DEBUG):
        assert store.save(key) == uk.MEMORY
    assert store.load() is key
    assert not any(value in caplog.text for value in values) and "the keychain is locked" not in caplog.text
    # A keychain that works again takes the key, and memory lets go of it.
    keychain.failing.clear()
    keychain.gives_back = None
    assert store.save(key) == uk.KEYCHAIN
    assert store._in_memory is None


@pytest.mark.parametrize(
    "stored", ["not json", "[]", json.dumps({"id": "a"}), json.dumps({"id": 1, "secret": "b"})]
)
def test_a_keychain_item_that_is_not_a_key_is_a_failed_read(stored):
    keychain = FakeKeychain()
    keychain.items[("egocap-upload", "access-key")] = stored
    with pytest.raises(KeychainFailed) as failed:
        KeyStore(lambda: [keychain]).load(in_keychain=True)
    assert str(failed.value) == "" and failed.value.__cause__ is None


def test_a_keychain_that_does_not_answer_fails_the_read_and_is_not_said_to_have_let_go(caplog):
    keychain = FakeKeychain()
    store = KeyStore(lambda: [keychain])
    key, values = _key()
    store.save(key)
    keychain.failing.add("get")
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(KeychainFailed):
            store.load(in_keychain=True)
        # The item may still be there: that is the answer, whichever call the keychain refuses.
        assert store.remove_item() is False
        keychain.failing = {"delete"}
        assert store.remove_item() is False
    assert keychain.items and "RuntimeError" in caplog.text and "the keychain is locked" not in caplog.text
    assert not any(value in caplog.text for value in values)


def test_only_the_operating_systems_own_keychains_are_listed_best_first(monkeypatch):
    class Low:
        priority = 1

    class High:
        priority = 5

    class Unusable:
        @property
        def priority(self):  # pragma: no cover - replaced below by a class-level failure
            raise RuntimeError

    def fake_import(name):
        if name.endswith("macOS"):
            return SimpleNamespace(Keyring=Low)
        if name.endswith("SecretService"):
            return SimpleNamespace(Keyring=High)
        if name.endswith("libsecret"):
            return SimpleNamespace()
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    monkeypatch.setattr(uk, "system_keychains", REAL_SYSTEM_KEYCHAINS)
    found = uk.system_keychains()
    assert [type(keychain) for keychain in found] == [High, Low]
    assert KeyStore()._keychain().__class__ is High


def test_the_real_listing_names_no_file_store():
    # Listing asks no keychain for anything; it only says which stores this computer has.
    for keychain in REAL_SYSTEM_KEYCHAINS():
        assert type(keychain).__module__.startswith("keyring.backends.")
        assert (
            "file" not in type(keychain).__module__.lower() and "plaintext" not in type(keychain).__name__.lower()
        )


def test_a_key_recorded_as_in_a_keychain_is_never_taken_for_gone_when_none_can_be_reached(caplog):
    keychain = FakeKeychain()
    reachable = [keychain]
    store = KeyStore(lambda: list(reachable))
    key, values = _key()
    assert store.save(key) == uk.KEYCHAIN
    # The services start in a session without the login's keychain: none is listed.
    reachable.clear()
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(KeychainFailed):
            store.load(in_keychain=True)
        assert store.remove_item() is None
    assert "cannot be reached" in caplog.text and not any(value in caplog.text for value in values)
    # A station whose record names no keychain has simply no key there.
    assert store.load() is None and store.load(in_keychain=False) is None
    # The keychain is back: the key was in it all along, and can now be read and removed.
    reachable.append(keychain)
    assert store.load(in_keychain=True).secret.reveal() == values[1]
    assert store.remove_item() is True and keychain.items == {}


def test_a_key_held_in_memory_needs_no_keychain_to_be_read_or_forgotten():
    store = KeyStore(lambda: [])
    key, _values = _key()
    assert store.save(key) == uk.MEMORY and store.in_memory
    assert store.load(in_keychain=False) is key
    store.drop_from_memory()
    assert not store.in_memory


OURS, THEIRS = ("server-digest", "record-one"), ("server-digest", "record-two")


@pytest.mark.parametrize("keychain", [True, False])
def test_a_key_is_handed_out_only_to_the_record_it_was_saved_for(keychain):
    store_of = FakeKeychain()
    store = KeyStore(lambda: [store_of] if keychain else [])
    key, values = _key(token=True)
    store.save(key, OURS)
    assert store.load(keychain, OURS).secret.reveal() == values[1]
    # Another record, another server, or a record that names nobody: a key is there, and it is not theirs.
    for other in (THEIRS, ("another-server", "record-one"), uk.NO_OWNER):
        with pytest.raises(uk.KeyOfAnother) as refused:
            store.load(keychain, other)
        assert str(refused.value) == ""
    # It is still there for its owner, untouched.
    assert store.load(keychain, OURS).key_id.reveal() == values[0]


def test_whose_a_key_is_is_written_in_the_item_and_an_item_that_does_not_say_is_nobodys():
    keychain = FakeKeychain()
    store = KeyStore(lambda: [keychain])
    key, values = _key()
    store.save(key, OURS)
    (stored,) = keychain.items.values()
    assert json.loads(stored) == {
        "id": values[0],
        "secret": values[1],
        "token": None,
        "server": "server-digest",
        "record": "record-one",
    }
    # An item written before items said whose they are: a key, and no record's.
    keychain.items[("egocap-upload", "access-key")] = json.dumps({"id": "a", "secret": "b", "token": None})
    with pytest.raises(uk.KeyOfAnother):
        store.load(True, OURS)
    assert store.load(True, uk.NO_OWNER).secret.reveal() == "b"


def test_an_item_an_earlier_key_left_in_the_keychain_is_never_taken_for_the_stations_key():
    keychain = FakeKeychain()
    store = KeyStore(lambda: [keychain])
    earlier, _values = _key()
    assert store.save(earlier) == uk.KEYCHAIN
    # The keychain stops taking keys: the next key is held in memory, and the earlier item is still there.
    keychain.failing.add("set")
    later, later_values = _key()
    assert store.save(later) == uk.MEMORY and keychain.items
    # A station whose record says "memory" is given the key in memory and nothing from the keychain,
    assert store.load(in_keychain=False).secret.reveal() == later_values[1]
    # and once memory has let go of it, nothing at all: the item left behind is nobody's key.
    store.drop_from_memory()
    assert store.load(in_keychain=False) is None and keychain.items
