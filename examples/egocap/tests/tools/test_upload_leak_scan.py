# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The scan that keeps a station's storage values out of the tree.

Every planted value is put together when the test runs, so this file passes the scan it tests. Planted hosts
are built on names reserved for documentation; where the scan must find one, its own list of such names is
emptied for the test.
"""

from __future__ import annotations

import json
import secrets
import string
import sys
from pathlib import Path

import pytest

from egocap_web import upload_settings

EGOCAP = Path(__file__).resolve().parents[2]
# tools/ is a plain scripts directory, not a package.
sys.path.insert(0, str(EGOCAP / "tools"))

import upload_leak_scan as scan  # noqa: E402

SCHEME = "s3" + ":" + "//"
WEB = "https" + ":" + "//"
ALLOW = "leak-scan: " + "allow-address"


def _key_id() -> str:
    return "AK" + "IA" + "".join(secrets.choice(string.ascii_uppercase + string.digits) for _ in range(16))


def _secret() -> str:
    # One of each kind first, so the value is mixed whatever the rest draws.
    return "aB3" + secrets.token_urlsafe(30)


def _rules(line: str, bare: bool = False, example: bool = False) -> list[str]:
    return list(scan.line_rules(line, bare, example))


@pytest.fixture
def no_placeholders(monkeypatch):
    """Judge every host by its shape alone, so a planted host can stand on a reserved name."""
    monkeypatch.setattr(scan, "_PLACEHOLDER_HOSTS", frozenset())
    monkeypatch.setattr(scan, "_PLACEHOLDER_SUFFIXES", ())


@pytest.mark.parametrize(
    ("line", "rule"),
    [
        (lambda: f"key = '{_key_id()}'", "access-key-id"),
        (lambda: f'secret_key = "{_secret()}"', "secret-value"),
        (lambda: f'  "session_token": "{_secret()}",', "secret-value"),
        (lambda: f"copy to {SCHEME}recordings-of-a-station/raw", "object-store-address"),
        (lambda: f"{WEB}storage.station.example", "endpoint-like-address"),
        (lambda: f"{WEB}objects-east.station.test/v1", "endpoint-like-address"),
        (lambda: f"{WEB}files.station.internal", "endpoint-like-address"),
        (lambda: "http" + "://10.20.30.40:9000", "endpoint-like-address"),
        (lambda: f"{WEB}someone:{_secret()}@host.station.example/", "credentials-in-address"),
    ],
)
def test_a_planted_value_is_found(no_placeholders, line, rule):
    assert _rules(line()) == [rule]


@pytest.mark.parametrize(
    "line",
    [
        f"{WEB}storage.example.com",
        f"{WEB}objects.example/bucket",
        f"{SCHEME}example-bucket/incoming",
        f"{SCHEME}<bucket>/<folder>",
        "http" + "://127.0.0.1:9000 and http" + "://[::1]:9000 and http" + "://192.0.2.7",
        f"{WEB}github.com/astral-sh/ruff",
        f"{WEB}docs.astral.sh/uv/",
        "TOKEN = 't' * 43",
        'SECRET_ENV = "EGOCAP_SOME_LONG_ENVIRONMENT_NAME"',
        'password = "correct horse battery staple"',
        "http" + "://[not an address",
        "ws" + "://192.168.1.20:7880",
    ],
)
def test_a_placeholder_or_an_ordinary_line_passes(line):
    assert _rules(line) == []


@pytest.mark.parametrize("after", [".", ",", ";", ":", "!", "?", "**", "…", ", typed", ". Next", ")."])
def test_a_placeholder_passes_whatever_punctuation_follows_it(after):
    assert _rules(f"Use {WEB}storage.example.com{after}") == []
    assert _rules(f"**{WEB}storage.example.com**") == []


def test_what_follows_an_address_does_not_hide_it(no_placeholders):
    assert _rules(f"Use {WEB}storage.station.example.") == ["endpoint-like-address"]
    assert _rules(f"({WEB}storage.station.example), then") == ["endpoint-like-address"]


def test_a_line_names_each_rule_once(no_placeholders):
    line = f"{WEB}storage.station.example and {WEB}blob.station.example"
    assert _rules(line) == ["endpoint-like-address"]


def test_an_unquoted_secret_is_found_where_values_are_written_without_quotes():
    secret = _secret()
    for line in (
        f"secret_key: {secret}",
        f"export UPLOAD_ACCESS_KEY={secret}",
        f"  api-token = {secret}  ",
        # A comment after the value does not hide it, with the allow marker in it or without.
        f"token: {secret} # rotated",
        f"token: {secret}# rotated",
        f"secret_key: {secret}  # {ALLOW}",
        f"secret_key: {secret}\t# checked",
        # An item of a list, as an environment is written in a compose file.
        f"  - STORAGE_SECRET_KEY={secret}",
    ):
        assert _rules(line, bare=True) == ["secret-value"], line.replace(secret, "<the secret>")
        # In program text an unquoted value is a name.
        assert _rules(line) == []
    # A value that is a plain word, a name without a credential's word, and a tokenizer, which is no token.
    assert _rules("secret_key: not-set-on-this-station-yet", bare=True) == []
    assert _rules(f"folder: {secret}", bare=True) == []
    assert _rules(f"tokenizer_revision: {secret}", bare=True) == []
    assert _rules(f'tokenizer_revision = "{secret}"') == []
    # A value that goes on with something that is no comment is not a value of this shape.
    assert _rules(f"token: {secret}.and.more", bare=True) == []


def test_a_secret_in_lower_case_or_in_hexadecimal_is_found_like_a_mixed_one():
    """Many stores issue such secrets: the rule asks for a digit and a letter, not for both cases."""
    lower = "a1" + "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(36))
    hexadecimal = "0f" + secrets.token_hex(15)
    token = "ghp_" + "b2" + "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(34))
    assert _rules(f"secret_key: {lower}", bare=True) == ["secret-value"]
    assert _rules(f'api_key = "{hexadecimal}"') == ["secret-value"]
    assert _rules(f'token = "{token}"') == ["secret-value"]
    # A long value with no digit is a name or a sentence, in either case.
    assert _rules("secret_key: not-set-on-this-station-yet", bare=True) == []
    assert _rules('secret = "THE_NAME_OF_A_CONSTANT_OF_THIS_MODULE"') == []


@pytest.mark.parametrize(
    "path",
    [
        "/etc/egocap/Keys/storage-key-2026",
        "/usr/local/bin/Credential-Helper-v2",
        "./Secrets/dev/station-key-01",
        "../shared/Keys/station-7/access",
        "/run/Secrets/upload_token_file_1/",
    ],
)
def test_an_unquoted_value_that_is_a_path_is_not_taken_for_a_secret(path):
    assert len(path) >= 24 and scan._generated(path)
    for name in ("secret_key_file", "credential_helper", "UPLOAD_TOKEN_PATH"):
        assert _rules(f"{name}: {path}", bare=True) == []
        assert _rules(f"{name}={path}  # where the key is kept", bare=True) == []


def test_a_value_of_a_credentials_shape_is_no_path_whatever_it_begins_with():
    secret = _secret()
    for value in (
        # At the root, and too few parts; with what a generated value has and a file name has not.
        f"/{secret}",
        f"/{secret[:12]}/{secret[12:]}",
        f"/a/b/{secret}+{secret[:4]}",
        f"/a/b/{secret}=",
        # Not at the root or at a dot: a generated value with separators in it.
        f"{secret[:10]}/{secret[10:20]}/{secret[20:]}/x",
    ):
        assert _rules(f"secret_key: {value}", bare=True) == ["secret-value"], "a value built on the secret"


def test_a_stand_in_passes_in_a_file_named_as_an_example_and_nowhere_else(tmp_path: Path):
    secret = _secret()
    stand_ins = (
        "Dev-Only-Not-A-Real-Secret-0000000000",
        "ChangeMe-ChangeMe-ChangeMe-123",
        "Your-Access-Key-Goes-Here-1234567",
        "Example0Example0Example0Example0",
        "REPLACE_ME_with_the_key_your_team_gave_you_1",
    )
    for value in stand_ins:
        assert scan._generated(value) and len(value) >= 24
        assert _rules(f"SECRET_KEY={value}", bare=True, example=True) == []
        # The same line in a file that is not named as an example is a finding.
        assert _rules(f"SECRET_KEY={value}", bare=True) == ["secret-value"]
    # A value of a credential's shape is found in an example file like anywhere else.
    assert _rules(f"SECRET_KEY={secret}", bare=True, example=True) == ["secret-value"]
    assert _rules(f"key = '{_key_id()}'", bare=True, example=True) == ["access-key-id"]
    assert _rules(f'secret = "{secret}"', bare=True, example=True) == ["secret-value"]
    # Which files are named so: an example, an example of a kind, a sample.
    for name, found in (
        (".env.example", []),
        ("settings.example.yaml", []),
        ("station.EXAMPLE", []),
        ("upload.sample", []),
        ("config.example.toml", []),
        (".env", [(1, "secret-value")]),
        ("example.yaml", [(1, "secret-value")]),
        ("samples.txt", [(1, "secret-value")]),
    ):
        file = tmp_path / name
        file.write_text(f"SECRET_KEY={stand_ins[0]}\n")
        assert scan.file_findings(file) == (found, 0), name
        file.write_text(f"SECRET_KEY={secret}\n")
        assert scan.file_findings(file) == ([(1, "secret-value")], 0), name


def test_only_an_endpoint_like_address_can_be_allowed_and_only_on_its_own_line(no_placeholders, tmp_path: Path):
    address = f"{WEB}storage.station.example/models/weights.bin"
    assert _rules(f"download: {address}  # {ALLOW}") == []
    assert _rules(f"download: {address}") == ["endpoint-like-address"]
    # Nothing else is answered by the words: a key, a secret, a login in an address, an object store's address.
    assert _rules(f"key = '{_key_id()}'  # {ALLOW}") == ["access-key-id"]
    assert _rules(f'secret = "{_secret()}"  # {ALLOW}') == ["secret-value"]
    assert _rules(f"{WEB}someone:{_secret()}@storage.station.example  # {ALLOW}") == ["credentials-in-address"]
    assert _rules(f"{SCHEME}recordings-of-a-station/raw  # {ALLOW}") == ["object-store-address"]
    # Nor the settings file, nor a station's own value.
    settings = tmp_path / scan.SETTINGS_FILE_NAME
    settings.write_text(f"# {ALLOW}\n{{}}\n")
    assert scan.file_findings(settings) == ([(0, "settings-file")], 0)
    values = _values(tmp_path / "station.json", bucket="takes-of-a-station")
    assert scan.holds_station_value(f"bucket takes-of-a-station  # {ALLOW}", values)


def _values(path: Path, **settings: str):
    path.write_text(json.dumps({"endpoint": f"{WEB}depot.station.example:8443", **settings}))
    return scan.station_values(path)


def test_the_values_of_this_machine_are_found_as_words_of_their_own(tmp_path: Path):
    values = _values(tmp_path / "station.json", bucket="recordings-7", kept_folder="incoming/bench-a")
    assert scan.holds_station_value("mirror of Depot.Station.Example today", values)
    assert scan.holds_station_value("the bucket is 'recordings-7'.", values)
    assert scan.holds_station_value("under incoming/bench-a/episode_0", values)
    # Not inside a longer word, which is where an ordinary word of the tree would be.
    assert not scan.holds_station_value("recordings-7_frontend/ and my_recordings-7", values)
    assert not scan.holds_station_value("nothing of this station here", values)


def test_station_values_come_from_the_settings_file_and_ordinary_words_are_left_out(tmp_path: Path):
    settings = tmp_path / "station.json"
    values = _values(
        settings,
        bucket="takes-of-a-station",
        kept_folder="incoming/bench-a",
        aligned_folder="",
        flagged_folder="aside",
    )
    # The folder of five letters is too short to look for; the empty one names nothing.
    found = [pattern.pattern for pattern in values]
    assert len(found) == 3 and all(
        any(word in pattern for pattern in found) for word in ("depot", "takes", "incoming")
    )
    assert scan.station_values_left_out(settings) == 1


@pytest.mark.parametrize(
    ("value", "looked_for"),
    [
        # Ordinary words of this tree, which would be found on hundreds of lines.
        ("recordings", False),
        ("calibration", False),
        ("incoming", False),
        ("short", False),
        ("bench-a", False),
        # Twelve characters and more, or a digit or a separator in eight and more.
        ("recordingsofstation", True),
        ("recordings2", True),
        ("station7", True),
        ("robot-data", True),
        ("incoming/kept", True),
        ("takes_kept", True),
        ("depot.station.example", True),
    ],
)
def test_a_station_value_is_looked_for_only_when_it_can_be_told_from_an_ordinary_word(tmp_path, value, looked_for):
    settings = tmp_path / "station.json"
    settings.write_text(json.dumps({"endpoint": "", "bucket": value}))
    assert len(scan.station_values(settings)) == int(looked_for)
    assert scan.station_values_left_out(settings) == int(not looked_for)


@pytest.mark.parametrize("content", [None, "not json", "[1, 2]", json.dumps({"endpoint": 7})])
def test_no_settings_file_means_no_station_values(tmp_path: Path, content):
    settings = tmp_path / scan.SETTINGS_FILE_NAME
    if content is not None:
        settings.write_text(content)
    assert scan.station_values(settings) == ()


def test_the_default_settings_path_follows_the_configuration_directory(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert scan.station_values() == ()
    assert scan._settings_path() == tmp_path / "egocap" / "upload" / scan.SETTINGS_FILE_NAME
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert scan._settings_path() == Path.home() / ".config" / "egocap" / "upload" / scan.SETTINGS_FILE_NAME


def test_the_scan_and_the_backend_name_the_settings_file_alike(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert scan.SETTINGS_FILE_NAME == upload_settings.SETTINGS_FILE_NAME
    assert scan.SETTINGS_MARKER == upload_settings.SETTINGS_MARKER
    assert scan._settings_path() == upload_settings.default_directory() / upload_settings.SETTINGS_FILE_NAME


def test_a_settings_file_is_found_by_its_name_and_by_its_content(tmp_path: Path):
    for name in (
        scan.SETTINGS_FILE_NAME,
        "Station-Upload.JSON",
        "station-upload.json.bak",
        "station-upload.json~",
        "station-upload.json.orig",
        "station-upload.json (1)",
        # As a file manager, a browser or a hand names a copy of it.
        "station-upload (1).json",
        "station-upload(2).json",
        "station-upload-copy.json",
        "station-upload copy.json",
        "station-upload copy 2.json",
        "Station-Upload - Copy.json",
        "station-upload - Copy (3).json",
        "station-upload (copy).json",
        "Copy of station-upload.json",
        "station-upload.old.json",
        "station-upload-backup.json",
        "station-upload_bak.json.orig",
        "station-upload-2.json",
        # The same two words joined another way.
        "station_upload.json",
        "Station_Upload (2).JSON",
        "stationupload.json",
        "station upload.json",
    ):
        by_name = tmp_path / name
        by_name.write_text("{}")
        assert scan.file_findings(by_name) == ([(0, "settings-file")], 0), name
    for name in ("handed-out.json", "handed-out.YAML"):
        by_content = tmp_path / name
        by_content.write_text(json.dumps({scan.SETTINGS_MARKER: 1, "bucket": "b"}))
        assert scan.file_findings(by_content) == ([(0, "settings-file")], 0), name
    # A file that begins as the settings file does is one, whatever it is called.
    for name in ("handed-out.txt", "settings.bak", "notes"):
        renamed = tmp_path / name
        renamed.write_text("\n " + json.dumps({scan.SETTINGS_MARKER: 1, "bucket": "b"}, indent=2))
        assert scan.file_findings(renamed) == ([(0, "settings-file")], 0), name
    mentioned = tmp_path / "guide.md"
    mentioned.write_text(f'The file begins with "{scan.SETTINGS_MARKER}": 1.\n')
    assert scan.file_findings(mentioned) == ([], 0)
    # A name that only holds the two words is some other file, and so is program text or a document.
    for name in (
        "workstation-uploader.jsonl",
        "station_uploads_summary.json",
        "stationupload.schema.json",
        "station-upload.jsonl",
        "station-upload.json5",
        "station-upload-bench-a.json",
        "my-station-upload.json",
        "station-uploader.json",
        "station_upload.py",
        "test_station_upload.py",
        "station-upload.md",
        "station-uploads.txt",
    ):
        ordinary = tmp_path / name
        ordinary.write_text("nothing of a station here\n")
        assert scan.file_findings(ordinary) == ([], 0), name


def test_a_file_of_unquoted_values_is_read_as_one(tmp_path: Path):
    secret = _secret()
    for name in (".env", ".env.local", "station.yaml", "settings.INI", "notes"):
        file = tmp_path / name
        file.write_text(f"first: line\nsecret_key: {secret}\n")
        assert scan.file_findings(file) == ([(2, "secret-value")], 0), name
    program = tmp_path / "module.py"
    program.write_text(f"secret_key = {secret}\n")
    assert scan.file_findings(program) == ([], 0)


def test_lock_files_pictures_and_unreadable_files_are_passed_over(tmp_path: Path):
    lock = tmp_path / "uv.lock"
    lock.write_text(f"key = '{_key_id()}'\n")
    picture = tmp_path / "shot.png"
    picture.write_bytes(b"\x89PNG\x00\x00" + _key_id().encode())
    assert scan.file_findings(lock) == ([], 0)
    assert scan.file_findings(picture) == ([], 0)
    assert scan.file_findings(tmp_path / "gone.txt") == ([], 0)


def test_output_names_file_line_and_rule_and_never_the_text(tmp_path: Path):
    key, secret = _key_id(), _secret()
    planted = tmp_path / "notes.md"
    planted.write_text(f"first line\nkey = '{key}'\nsecret = '{secret}'\n")
    link = tmp_path / "link.txt"
    link.symlink_to(planted)
    lines, own = scan.scan([planted, link, tmp_path / "missing", tmp_path])
    assert (lines, own) == ([f"{planted}:2: access-key-id", f"{planted}:3: secret-value"], 0)
    assert key not in "".join(lines) and secret not in "".join(lines)


def test_the_tree_walk_leaves_out_other_projects_files(tmp_path: Path):
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("x")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x")
    (tmp_path / "b.py").write_text("x")
    assert list(scan.tree_files(tmp_path)) == [tmp_path / "b.py", tmp_path / "src" / "a.py"]


def test_main_reads_only_this_trees_files_and_fails_on_a_finding(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    outside = tmp_path / "elsewhere.txt"
    outside.write_text(f"key = '{_key_id()}'\n")
    # A file outside the tree is not this scan's to judge, even when the hook is handed it.
    assert scan.main([str(outside)]) == 0
    assert capsys.readouterr().out == ""
    tree = tmp_path / "tree"
    (tree / "docs").mkdir(parents=True)
    key = _key_id()
    (tree / "docs" / "guide.md").write_text(f"paste {key}\n")
    monkeypatch.setattr(scan, "TREE", tree)
    assert scan.main([str(tree / "docs" / "guide.md")]) == 1
    assert scan.main([]) == 1
    printed = capsys.readouterr()
    assert "access-key-id" in printed.out and key not in printed.out + printed.err


def test_a_stations_own_values_are_counted_and_never_located(tmp_path: Path, monkeypatch, capsys):
    config = tmp_path / "config" / "egocap" / "upload"
    config.mkdir(parents=True)
    _values(config / scan.SETTINGS_FILE_NAME, bucket="recordings-7", kept_folder="incoming/bench-a")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    tree = tmp_path / "tree"
    (tree / "docs").mkdir(parents=True)
    (tree / "docs" / "guide.md").write_text(
        "kept in recordings-7 today\nunder incoming/bench-a\nan ordinary line\n"
    )
    (tree / "notes.txt").write_text("recordings-7 again\nrecordings-7_frontend is not it\n")
    monkeypatch.setattr(scan, "TREE", tree)
    assert scan.main([]) == 1
    printed = capsys.readouterr()
    # How many lines, and nothing that says which: neither a file nor a line nor the value.
    assert printed.out == "station-value: 3 line(s) hold a value of this machine's own upload settings\n"
    assert "guide.md" not in printed.out + printed.err and "notes.txt" not in printed.out + printed.err
    assert "recordings" not in printed.out + printed.err and "3 finding(s)" in printed.err


def test_a_station_value_that_is_an_ordinary_word_is_said_to_be_left_out_and_fails_nothing(
    tmp_path: Path, monkeypatch, capsys
):
    config = tmp_path / "config" / "egocap" / "upload"
    config.mkdir(parents=True)
    _values(
        config / scan.SETTINGS_FILE_NAME, bucket="recordings", kept_folder="calibration", flagged_folder="aside"
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "guide.md").write_text("the recordings and the calibration, set aside\n" * 50)
    monkeypatch.setattr(scan, "TREE", tree)
    # A commit on a station whose bucket is an ordinary word is not failed by every line that holds the word.
    assert scan.main([]) == 0
    printed = capsys.readouterr()
    assert printed.out == (
        "station-value: 3 value(s) of this machine's own upload settings read like ordinary words and were not "
        "looked for\n"
    )
    assert "recordings" not in printed.out + printed.err and "calibration" not in printed.out + printed.err
    # The host of that station is still looked for.
    (tree / "guide.md").write_text("mirror at depot.station.example\n")
    assert scan.main([]) == 1


def test_the_tree_itself_is_clean(monkeypatch, tmp_path: Path, capsys):
    # With no station settings on this machine, as on every machine that is not a station.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert scan.main([]) == 0, capsys.readouterr().out
