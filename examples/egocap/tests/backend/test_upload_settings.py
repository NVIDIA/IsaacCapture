# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station's upload settings: where the file may be, what it may hold, and who may read it."""

from __future__ import annotations

import json
import logging
import os
import stat
from dataclasses import replace
from pathlib import Path

import pytest

from egocap_web import upload_settings as us
from egocap_web.upload_settings import SettingsInvalid, SettingsRefused, SettingsStore

#: Names reserved for documentation: nothing here is a storage anyone runs.
GOOD = {
    "endpoint": "https://storage.example.com",
    "bucket": "example-bucket",
    "kept_folder": "incoming/bench-a",
    "aligned_folder": "aligned/bench-a",
    "flagged_folder": "set-aside/bench-a",
    "region": "region-1",
}
CERTIFICATE = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----"
#: A user name and password as an address would carry them, put together here so this file passes the leak scan.
LOGIN = "someone:" + "word@"


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def test_the_directory_follows_the_logins_configuration_directory(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert us.default_directory() == tmp_path / "egocap" / "upload"
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert us.default_directory() == Path.home() / ".config" / "egocap" / "upload"
    assert SettingsStore().directory == us.default_directory()


def test_a_directory_in_a_source_tree_is_refused(tmp_path: Path):
    repository = tmp_path / "repository"
    (repository / ".git").mkdir(parents=True)
    (repository / "deep" / "inside").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(repository / "deep")
    assert us.location_problem(repository) == us.IN_SOURCE
    assert us.location_problem(repository / "deep" / "inside" / "not-made-yet") == us.IN_SOURCE
    # A link into a tree is that tree.
    assert us.location_problem(link / "inside") == us.IN_SOURCE
    # This code's own tree, whether or not it is a checkout.
    assert us.location_problem(us._SOURCE_ROOT / "backend" / "upload") == us.IN_SOURCE


def test_a_home_directory_kept_in_git_does_not_make_every_directory_a_source_tree(tmp_path: Path, monkeypatch):
    """A login whose home is itself a checkout still has its default settings directory; a checkout below the
    home is a source tree as anywhere."""
    home = tmp_path / "home"
    (home / ".git").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    assert us.location_problem(home / ".config" / "egocap" / "upload") is None
    (home / "work" / "checkout" / ".git").mkdir(parents=True)
    assert us.location_problem(home / "work" / "checkout" / "station") == us.IN_SOURCE
    # The home directory itself is the checkout's top: nothing is kept there.
    assert us.location_problem(home) == us.IN_SOURCE
    # A checkout above the home directory is not this login's own settings in git either.
    (tmp_path / ".git").mkdir()
    assert us.location_problem(home / ".config" / "egocap" / "upload") is None


def test_a_directory_among_the_recordings_is_refused(tmp_path: Path):
    recordings, calibration = tmp_path / "recordings", tmp_path / "calibration"
    keep_out = (recordings, calibration)
    assert us.location_problem(recordings / ".egocap" / "upload", keep_out) == us.IN_RECORDINGS
    assert us.location_problem(calibration, keep_out) == us.IN_RECORDINGS
    assert us.location_problem(tmp_path / "config", keep_out) is None


def test_a_directory_others_could_change_is_refused(tmp_path: Path, monkeypatch):
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    assert us.location_problem(private) is None
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o770)
    assert us.location_problem(shared) == us.NOT_PRIVATE
    link = tmp_path / "link"
    link.symlink_to(private)
    assert us.location_problem(link) == us.NOT_PRIVATE
    monkeypatch.setattr(os, "getuid", lambda: os.lstat(private).st_uid + 1)
    assert us.location_problem(private) == us.NOT_PRIVATE


def test_a_private_file_is_written_whole_and_for_this_login_only(tmp_path: Path, monkeypatch):
    target = tmp_path / "file.json"
    target.write_text("old")
    target.chmod(0o644)
    us.write_private_json(target, {"b": 1, "a": 2})
    assert json.loads(target.read_text()) == {"a": 2, "b": 1}
    assert _mode(target) == 0o600

    def fail(*_args):
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        us.write_private(target, "new")
    # The old content stays and no temporary file is left behind.
    assert json.loads(target.read_text()) == {"a": 2, "b": 1}
    assert [entry.name for entry in tmp_path.iterdir()] == ["file.json"]


def test_the_directory_is_made_private_or_refused(tmp_path: Path):
    made = tmp_path / "a" / "b"
    us.make_private_directory(made)
    assert _mode(made) == 0o700
    made.chmod(0o755)
    us.make_private_directory(made)
    assert _mode(made) == 0o700
    link = tmp_path / "link"
    link.symlink_to(made)
    with pytest.raises(SettingsRefused) as refused:
        us.make_private_directory(link)
    assert refused.value.code == us.NOT_PRIVATE and str(refused.value) == us.NOT_PRIVATE


def test_settings_are_parsed_with_their_defaults():
    settings = us.parse_settings(
        {**GOOD, "endpoint": " https://storage.example.com/ ", "kept_folder": "/incoming/bench-a/"}
    )
    assert settings.endpoint == "https://storage.example.com"
    assert (settings.kept_folder, settings.folder(us.KEPT)) == ("incoming/bench-a", "incoming/bench-a")
    assert settings.folder(us.ALIGNED) == "aligned/bench-a" and settings.folder(us.FLAGGED) == "set-aside/bench-a"
    assert (settings.addressing_style, settings.proxy, settings.ca_pem) == ("path", "none", "")
    assert (settings.connect_timeout_s, settings.read_timeout_s) == (10.0, 120.0)
    assert (settings.part_size_mb, settings.parts_at_once, settings.speed_limit_mb_s, settings.attempts) == (
        16,
        4,
        0.0,
        5,
    )


def test_every_setting_can_be_given():
    settings = us.parse_settings(
        {
            **GOOD,
            "endpoint": "http://127.0.0.1:9000/base",
            "aligned_folder": "",
            "addressing_style": "virtual",
            "ca_pem": CERTIFICATE + "\r\n",
            "proxy": "http://proxy.example.com:3128",
            "connect_timeout_s": 5,
            "read_timeout_s": 60.5,
            "part_size_mb": 64,
            "parts_at_once": 8,
            "speed_limit_mb_s": 20,
            "attempts": 3,
            # What a saved file carries besides the settings is accepted and not taken over.
            us.SETTINGS_MARKER: 1,
            "revision": "x",
            "saved_at": "y",
            "saved_by": "z",
        }
    )
    assert settings.endpoint == "http://127.0.0.1:9000/base" and settings.aligned_folder == ""
    assert settings.ca_pem == CERTIFICATE and settings.proxy == "http://proxy.example.com:3128"
    assert (settings.part_size_mb, settings.parts_at_once, settings.attempts) == (64, 8, 3)
    assert (settings.revision, settings.saved_at, settings.saved_by) == ("", "", "")
    assert us.parse_settings({**GOOD, "proxy": "system"}).proxy == "system"
    assert us.parse_settings({**GOOD, "proxy": "https://proxy.example.com"}).proxy == "https://proxy.example.com"


@pytest.mark.parametrize(
    ("typed", "saved"),
    [
        ("HTTPS://Storage.Example.COM", "https://storage.example.com"),
        ("Https://storage.example.com/", "https://storage.example.com"),
        ("https://STORAGE.example.com:8443/Base/Path/", "https://storage.example.com:8443/Base/Path"),
        ("HTTP://LocalHost:9000", "http://localhost:9000"),
        ("Http://127.0.0.1:9000/", "http://127.0.0.1:9000"),
        ("HTTP://[::1]:9000", "http://[::1]:9000"),
    ],
)
def test_an_address_is_saved_with_its_scheme_and_host_in_lower_case(typed, saved):
    settings = us.parse_settings({**GOOD, "endpoint": typed, "proxy": typed.replace("9000", "3128")})
    # One spelling for one server: every later question about it is asked of this text.
    assert settings.endpoint == saved and settings.proxy == saved.replace("9000", "3128")
    assert settings.same_server(us.parse_settings({**GOOD, "endpoint": saved, "proxy": settings.proxy}))


def test_an_unencrypted_address_is_refused_for_another_computer_however_it_is_written():
    for typed in ("HTTP://storage.example.com", "Http://Storage.Example.com:9000"):
        with pytest.raises(us.SettingsInvalid) as refused:
            us.parse_settings({**GOOD, "endpoint": typed})
        assert (refused.value.field, refused.value.problem) == ("endpoint", us.NOT_HTTPS)


def test_an_absent_value_keeps_what_is_saved():
    saved = us.parse_settings({**GOOD, "parts_at_once": 2})
    changed = us.parse_settings({"bucket": "example-other", "aligned_folder": ""}, saved)
    assert (changed.bucket, changed.aligned_folder, changed.parts_at_once) == ("example-other", "", 2)
    assert changed.endpoint == saved.endpoint and changed.kept_folder == saved.kept_folder


@pytest.mark.parametrize(
    ("change", "field", "problem"),
    [
        ({"endpoint": None}, "endpoint", us.MISSING),
        ({"endpoint": 7}, "endpoint", us.NOT_TEXT),
        ({"endpoint": "https://" + "h" * 3000 + ".example.com"}, "endpoint", us.OUT_OF_RANGE),
        ({"endpoint": "https://storage.example.com/\x07"}, "endpoint", us.OUT_OF_RANGE),
        ({"endpoint": "https://storage.example.com\nx"}, "endpoint", us.OUT_OF_RANGE),
        ({"endpoint": "https://[::1"}, "endpoint", us.BAD_ADDRESS),
        ({"endpoint": "https://storage.example.com:port"}, "endpoint", us.BAD_ADDRESS),
        ({"endpoint": "ftp://storage.example.com"}, "endpoint", us.BAD_ADDRESS),
        ({"endpoint": "storage.example.com"}, "endpoint", us.BAD_ADDRESS),
        ({"endpoint": "https://"}, "endpoint", us.BAD_ADDRESS),
        ({"endpoint": "https://storage.example.com/?x=1"}, "endpoint", us.BAD_ADDRESS),
        ({"endpoint": "https://storage.example.com/#x"}, "endpoint", us.BAD_ADDRESS),
        ({"endpoint": "https://someone@storage.example.com"}, "endpoint", us.HOLDS_LOGIN),
        ({"endpoint": f"https://{LOGIN}storage.example.com"}, "endpoint", us.HOLDS_LOGIN),
        ({"endpoint": "http://storage.example.com"}, "endpoint", us.NOT_HTTPS),
        ({"bucket": ""}, "bucket", us.BAD_NAME),
        ({"bucket": "a/b"}, "bucket", us.BAD_NAME),
        ({"region": ""}, "region", us.BAD_NAME),
        ({"region": "region 1"}, "region", us.BAD_NAME),
        ({"kept_folder": ""}, "kept_folder", us.MISSING),
        ({"flagged_folder": "/"}, "flagged_folder", us.MISSING),
        ({"kept_folder": "a//b"}, "kept_folder", us.BAD_FOLDER),
        ({"kept_folder": "a/../b"}, "kept_folder", us.BAD_FOLDER),
        ({"kept_folder": "a/./b"}, "kept_folder", us.BAD_FOLDER),
        ({"aligned_folder": "a\\b"}, "aligned_folder", us.BAD_FOLDER),
        ({"aligned_folder": "incoming/bench-a"}, "kept_folder", us.FOLDERS_OVERLAP),
        ({"flagged_folder": "incoming/bench-a/aside"}, "flagged_folder", us.FOLDERS_OVERLAP),
        ({"addressing_style": "host"}, "addressing_style", us.NOT_A_CHOICE),
        ({"ca_pem": "not a certificate"}, "ca_pem", us.NOT_A_CERTIFICATE),
        ({"ca_pem": CERTIFICATE + "\n-----BEGIN " + "PRIVATE" + " KEY-----"}, "ca_pem", us.NOT_A_CERTIFICATE),
        ({"proxy": "direct"}, "proxy", us.BAD_ADDRESS),
        ({"proxy": f"http://{LOGIN}proxy.example.com"}, "proxy", us.HOLDS_LOGIN),
        ({"connect_timeout_s": "10"}, "connect_timeout_s", us.NOT_NUMBER),
        ({"connect_timeout_s": True}, "connect_timeout_s", us.NOT_NUMBER),
        ({"read_timeout_s": 0}, "read_timeout_s", us.OUT_OF_RANGE),
        ({"part_size_mb": 16.5}, "part_size_mb", us.NOT_NUMBER),
        ({"part_size_mb": 4}, "part_size_mb", us.OUT_OF_RANGE),
        ({"parts_at_once": 17}, "parts_at_once", us.OUT_OF_RANGE),
        ({"speed_limit_mb_s": -1}, "speed_limit_mb_s", us.OUT_OF_RANGE),
        ({"attempts": 0}, "attempts", us.OUT_OF_RANGE),
        # Not-a-number and the infinities, which a parser reads as numbers.
        ({"attempts": float("inf")}, "attempts", us.NOT_NUMBER),
        ({"attempts": float("nan")}, "attempts", us.NOT_NUMBER),
        ({"speed_limit_mb_s": float("-inf")}, "speed_limit_mb_s", us.NOT_NUMBER),
        # A host the storage client would refuse when it is built.
        ({"endpoint": "https://my_storage.example.com"}, "endpoint", us.BAD_ADDRESS),
        ({"endpoint": "https://sto rage.example.com"}, "endpoint", us.BAD_ADDRESS),
        ({"endpoint": "https://st\u00f6rage.example.com"}, "endpoint", us.BAD_ADDRESS),
        ({"proxy": "http://my_proxy.example.com:3128"}, "proxy", us.BAD_ADDRESS),
        # More held in memory at once than the uploader may take beside the recorder.
        ({"part_size_mb": 512, "parts_at_once": 16}, "parts_at_once", us.TOO_MUCH_AT_ONCE),
        ({"part_size_mb": 129, "parts_at_once": 4}, "parts_at_once", us.TOO_MUCH_AT_ONCE),
        ({"nickname": "ours"}, "settings", us.UNKNOWN_FIELD),
        ({"secret_key": "x"}, "settings", us.HOLDS_KEY),
        ({"Session_Token": "x"}, "settings", us.HOLDS_KEY),
        ({7: "x"}, "settings", us.UNKNOWN_FIELD),
    ],
)
def test_a_bad_value_is_refused_by_field_and_problem_without_the_value(change, field, problem):
    with pytest.raises(SettingsInvalid) as refused:
        us.parse_settings({**GOOD, **change})
    assert (refused.value.field, refused.value.problem) == (field, problem)
    assert str(refused.value) == f"{field}: {problem}"


def test_settings_must_be_an_object_and_complete():
    with pytest.raises(SettingsInvalid) as refused:
        us.parse_settings(["endpoint"])
    assert (refused.value.field, refused.value.problem) == ("settings", us.NOT_TEXT)
    with pytest.raises(SettingsInvalid) as refused:
        us.parse_settings({"bucket": "example-bucket"})
    assert (refused.value.field, refused.value.problem) == ("endpoint", us.MISSING)


def test_settings_never_print_their_values():
    settings = us.parse_settings(GOOD)
    for text in (repr(settings), str(settings), f"{settings}", f"{settings!r}", "%s" % (settings,)):
        assert text == "UploadSettings(<not shown>)"


def test_the_page_is_told_only_which_values_are_set():
    settings = us.parse_settings({**GOOD, "aligned_folder": ""})
    told = settings.which_are_set()
    assert set(told) == set(us.SETTING_NAMES) and all(isinstance(value, bool) for value in told.values())
    assert told["endpoint"] and told["bucket"] and told["part_size_mb"]
    assert not (told["aligned_folder"] or told["ca_pem"] or told["proxy"] or told["speed_limit_mb_s"])
    full = us.parse_settings({**GOOD, "ca_pem": CERTIFICATE, "proxy": "system", "speed_limit_mb_s": 5})
    assert all(full.which_are_set().values())


def test_a_key_stays_with_the_server_it_was_entered_for():
    settings = us.parse_settings(GOOD)
    assert settings.same_server(replace(settings, bucket="example-other", region="region-2", kept_folder="x"))
    assert not settings.same_server(replace(settings, endpoint="https://other.example.com"))
    assert not settings.same_server(replace(settings, proxy="system"))
    assert not settings.same_server(replace(settings, ca_pem=CERTIFICATE))


def test_settings_are_saved_privately_and_read_back(tmp_path: Path):
    store = SettingsStore(tmp_path / "config" / "egocap" / "upload")
    assert store.load() is None
    saved = store.save(us.parse_settings(GOOD), "alex")
    path = store.directory / us.SETTINGS_FILE_NAME
    assert _mode(path) == 0o600 and _mode(store.directory) == 0o700
    assert json.loads(path.read_text())[us.SETTINGS_MARKER] == us.SETTINGS_SCHEMA
    assert saved.saved_by == "alex" and saved.saved_at and saved.revision
    assert store.load() == saved
    again = store.save(us.parse_settings(GOOD), "sam")
    assert again.revision != saved.revision and store.load().saved_by == "sam"


def test_settings_in_a_source_tree_are_neither_read_nor_written(tmp_path: Path, caplog):
    repository = tmp_path / "repository"
    (repository / ".git").mkdir(parents=True)
    store = SettingsStore(repository / "station")
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.upload_settings"):
        for attempt in (store.load, store.check_location, lambda: store.save(us.parse_settings(GOOD), "alex")):
            with pytest.raises(SettingsRefused) as refused:
                attempt()
            assert refused.value.code == us.IN_SOURCE
    # The folder is named in the log, once, and nowhere else; nothing was created.
    assert [record.getMessage() for record in caplog.records] == [
        f"upload settings are refused ({us.IN_SOURCE}): {repository / 'station'}"
    ]
    assert not (repository / "station").exists()


def test_a_refusal_that_ended_is_logged_again_when_it_comes_back(tmp_path: Path, caplog):
    store = SettingsStore(tmp_path / "upload")
    store.save(us.parse_settings(GOOD), "alex")
    path = store.directory / us.SETTINGS_FILE_NAME
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.upload_settings"):
        for _round in range(2):
            path.chmod(0o644)
            with pytest.raises(SettingsRefused):
                store.load()
            path.chmod(0o600)
            store.check_location()
    assert len(caplog.records) == 2


def test_settings_among_the_recordings_are_refused(tmp_path: Path):
    recordings = tmp_path / "recordings"
    with pytest.raises(SettingsRefused) as refused:
        SettingsStore(recordings / ".egocap", keep_out=(recordings,)).load()
    assert refused.value.code == us.IN_RECORDINGS


def test_a_settings_file_others_can_read_is_refused(tmp_path: Path):
    store = SettingsStore(tmp_path / "upload")
    store.save(us.parse_settings(GOOD), "alex")
    path = store.directory / us.SETTINGS_FILE_NAME
    path.chmod(0o640)
    with pytest.raises(SettingsRefused) as refused:
        store.load()
    assert refused.value.code == us.NOT_PRIVATE
    path.chmod(0o600)
    elsewhere = tmp_path / "elsewhere.json"
    path.rename(elsewhere)
    path.symlink_to(elsewhere)
    with pytest.raises(SettingsRefused) as refused:
        store.load()
    assert refused.value.code == us.NOT_PRIVATE
    # Saving again replaces the link with this login's own file.
    store.save(us.parse_settings(GOOD), "alex")
    assert not path.is_symlink() and store.load() is not None


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        json.dumps({**GOOD}),
        json.dumps({**GOOD, us.SETTINGS_MARKER: 99}),
        json.dumps({us.SETTINGS_MARKER: us.SETTINGS_SCHEMA, **GOOD, "bucket": "a/b"}),
    ],
)
def test_a_damaged_settings_file_is_refused_without_quoting_it(tmp_path: Path, content):
    store = SettingsStore(tmp_path / "upload")
    us.make_private_directory(store.directory)
    us.write_private(store.directory / us.SETTINGS_FILE_NAME, content)
    with pytest.raises(SettingsRefused) as refused:
        store.load()
    assert refused.value.code == us.UNREADABLE and refused.value.__cause__ is None


def test_the_certificate_authority_file_follows_the_settings(tmp_path: Path):
    store = SettingsStore(tmp_path / "upload")
    plain = store.save(us.parse_settings(GOOD), "alex")
    ca = store.directory / us.CA_FILE_NAME
    assert store.ca_file(plain) is None and not ca.exists()
    with_ca = store.save(us.parse_settings({**GOOD, "ca_pem": CERTIFICATE}), "alex")
    assert store.ca_file(with_ca) == ca and ca.read_text() == CERTIFICATE and _mode(ca) == 0o600
    # A copy that went missing, was changed or was opened to others is written again from the settings.
    ca.unlink()
    assert store.ca_file(with_ca).read_text() == CERTIFICATE
    ca.write_text("changed")
    assert store.ca_file(with_ca).read_text() == CERTIFICATE
    ca.chmod(0o644)
    assert _mode(store.ca_file(with_ca)) == 0o600
    # A copy that is no text at all is a changed copy too, read as the file is written: as UTF-8.
    ca.write_bytes(b"\xff\xfe not a certificate")
    assert store.ca_file(with_ca).read_text(encoding="utf-8") == CERTIFICATE
    # Settings saved without one take the file away.
    store.save(us.parse_settings(GOOD), "alex")
    assert not ca.exists()


def test_the_most_held_in_memory_at_once_is_allowed_and_no_more(tmp_path: Path):
    most = us.parse_settings({**GOOD, "part_size_mb": 128, "parts_at_once": 4})
    assert most.part_size_mb * most.parts_at_once == us.MAX_AT_ONCE_MB
    assert us.parse_settings({**GOOD, "endpoint": "https://[::1]:9000"}).endpoint == "https://[::1]:9000"


@pytest.mark.parametrize("case", ["a_file_in_the_way", "not_searchable", "link_loop"])
def test_a_place_that_cannot_even_be_looked_at_is_refused_like_any_other(tmp_path: Path, case, caplog):
    parent = tmp_path / "egocap"
    directory = parent / "upload"
    if case == "a_file_in_the_way":
        parent.write_text("left here by something else")
    elif case == "not_searchable":
        directory.mkdir(parents=True)
        parent.chmod(0)
    else:
        parent.mkdir()
        directory.symlink_to(directory)
    store = SettingsStore(directory)
    try:
        with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.upload_settings"):
            for attempt in (store.load, store.check_location):
                with pytest.raises(SettingsRefused) as refused:
                    attempt()
                assert refused.value.code == us.UNREADABLE
    finally:
        if case == "not_searchable":
            parent.chmod(0o700)
    assert "cannot be looked at" in caplog.text


@pytest.mark.parametrize(
    "content",
    [
        '{"egocap_upload_settings": 1, "attempts": 1e999}',
        '{"egocap_upload_settings": ' + "[" * 100000 + "]" * 100000 + "}",
        '{"egocap_upload_settings": 1, "endpoint": NaN}',
    ],
)
def test_a_settings_file_no_parser_can_take_is_refused_and_not_raised(tmp_path: Path, content):
    store = SettingsStore(tmp_path / "upload")
    us.make_private_directory(store.directory)
    us.write_private(store.directory / us.SETTINGS_FILE_NAME, content)
    with pytest.raises(SettingsRefused) as refused:
        store.load()
    assert refused.value.code == us.UNREADABLE and refused.value.__cause__ is None
