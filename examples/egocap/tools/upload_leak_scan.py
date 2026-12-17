#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fails when a file of the Ego Capture tree holds what only a station may hold about its remote storage.

    python3 examples/egocap/tools/upload_leak_scan.py [FILE ...]

Given files (as pre-commit gives the staged ones) it reads those; given none it reads the whole Ego Capture tree,
untracked and ignored files included. It looks for shapes only and names no storage: an access key ID, a secret
assigned to a credential's name, an address with a user and password in it, an object-store address, an address
whose host reads like a storage endpoint, and the station's upload settings file, by its name or by its content.
A host or a bucket reserved for documentation passes.

When this machine has a station upload settings file, its own storage host, bucket and folders are looked for
as well, so the values of a machine cannot be committed from that machine. For those the scan says only how
many lines hold one, never which file or line: a list of the lines of a public file that hold a station's
bucket would let a reader work the bucket out. A value that reads like an ordinary word (shorter than twelve
characters, with no digit and no ``.``, ``-``, ``_`` or ``/`` in it) is not looked for, since it would be found
all over the tree; the scan says how many values it left out for that, and does not fail over them.

A finding of a shape is printed as its file, line and rule. The text that matched is never printed, so the
output of a failed run can be shown to anyone. Standard library only: the commit hook runs it with the system's
Python.

One rule can be answered for one line: an address that only reads like a storage endpoint (a public download,
a product's documentation, a camera on a bench network) passes when its line also says
``leak-scan: allow-address``. Nothing else can be allowed: not a credential's shape, not an address with a
login in it, not an object-store address, not the settings file, not a station's own value.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from urllib.parse import urlsplit

#: The Ego Capture tree, which is all this scan reads.
TREE = Path(__file__).resolve().parents[1]

#: The station's upload settings file and the key its content begins with. The backend names both the same way
#: (``egocap_web.upload_settings``); ``tests/tools/test_upload_leak_scan.py`` holds the two together.
SETTINGS_FILE_NAME = "station-upload.json"
SETTINGS_MARKER = "egocap_upload_settings"

#: Directories that hold other projects' files or build output, never this tree's own text.
_PRUNED = frozenset({".git", ".venv", "node_modules", "dist", "__pycache__", ".pytest_cache", ".ruff_cache"})
#: Files of digests and package addresses, which are random by nature and reviewed by their own tools.
_LOCK_FILES = frozenset({"uv.lock", "package-lock.json"})
#: Longer than any line of text here; a longer one is generated data and is cut, not skipped.
_MAX_LINE = 4000
#: A file that parses as data, where the settings marker is a settings file and not a mention of one.
_DATA_SUFFIXES = frozenset({".json", ".yaml", ".yml", ".toml"})
#: The settings file by its name, and a copy of it as a file manager, a browser or a hand names one: exactly
#: the two words, joined by ``-``, ``_``, a space or nothing; then nothing or what marks a copy (a number, a
#: number in brackets, "copy", "bak", "backup", "old", "orig", "new", each set off or not); then ``.json``; then
#: nothing or a suffix that does not make it another kind of file (``.bak``, ``~``, ``.orig``, not ``l`` or
#: ``5``). A name that only holds both words is some other file: a summary, a schema, an uploader's log.
_COPY_MARK = r"(?:\(\d+\)|\(copy\)|\d+|copy|bak|backup|old|orig|new)"
_SETTINGS_NAME = re.compile(rf"(?:copy of )?station[-_ ]?upload(?:[ ._-]*{_COPY_MARK})*\.json(?:[^a-z0-9].*)?")
#: The settings file by how it begins, whatever it is called: an object whose first name is the marker.
_SETTINGS_START = re.compile(rf"\A\s*\{{\s*\"{SETTINGS_MARKER}\"\s*:")

#: The first letters of the access key IDs the best-known S3 service issues, each followed by sixteen more.
_KEY_ID_PREFIXES = ("AKIA", "ASIA", "AIDA", "AROA", "AGPA", "ANPA", "ANVA", "AIPA")
_KEY_ID = re.compile(r"\b(?:" + "|".join(_KEY_ID_PREFIXES) + r")[A-Z0-9]{16}\b")
#: A quoted value given to a name that says credential. A tokenizer is not a token.
_CREDENTIAL_NAME = r"(?:secret|passw(?:or)?d|token(?!i[sz])|api[_-]?key|access[_-]?key|credential)"
_SECRET_ASSIGNMENT = re.compile(
    rf"(?i){_CREDENTIAL_NAME}[\w.\-\"']{{0,24}}\s*[:=]\s*[\"']([A-Za-z0-9/+_=\-]{{24,}})[\"']"
)
#: The same without quotes, as a settings or environment file writes it, also as an item of a list. The value
#: ends at white space or at a ``#``: a comment after it does not hide it.
_BARE_ASSIGNMENT = re.compile(
    rf"(?i)^\s*(?:-\s+)?(?:export\s+)?[\w.\-]*{_CREDENTIAL_NAME}[\w.\-]*\s*[:=]\s*"
    r"([A-Za-z0-9/+_=\-]{24,})(?=\s|#|$)"
)
#: Files that assign values without quoting them. In program text an unquoted value is a name, not a secret.
_BARE_VALUE_SUFFIXES = frozenset(
    {".yaml", ".yml", ".env", ".ini", ".cfg", ".conf", ".toml", ".properties", ".txt", ""}
)
#: An unquoted value that is a path to a file, not a secret: it begins at the root or at ``.`` or ``..``, has
#: at least three parts of plain file-name characters, and none of the ``+`` and ``=`` a generated value has.
_PATH_VALUE = re.compile(r"(?:\.{1,2})?(?:/[A-Za-z0-9._\-]+){3,}/?")
#: A file that shows what a settings file looks like: ``name.example``, ``name.example.ext``, ``name.sample``.
_EXAMPLE_FILE = re.compile(r"(?i)\.example(?:\.[a-z0-9]+)?$|\.sample$")
#: What an unquoted value in such a file says of itself when it is a stand-in and not a secret.
_PLACEHOLDER_WORDS = (
    "example",
    "placeholder",
    "changeme",
    "change-me",
    "change_me",
    "replace-me",
    "replace_me",
    "your-",
    "your_",
    "dummy",
    "not-a-real",
    "not_a_real",
    "dev-only",
    "dev_only",
    "xxxxxxxx",
)
#: What ends a sentence or sets a word off, when it follows an address: not a part of the address.
_TRAILING = ".,;:!?*\u2026"
#: On a line that says this, an address that only reads like a storage endpoint passes. No other rule can be
#: answered this way.
ALLOW_ADDRESS = "leak-scan: allow-address"
#: Any address with a scheme; what follows the scheme is judged by :func:`_address_rule`.
_ADDRESS = re.compile(r"\b([a-z][a-z0-9+.\-]{1,15}):/{2}([^\s\"'`<>()\[\]{}|\\^]+)")
#: The schemes of an object store's own addresses, where the first part is a bucket.
_OBJECT_STORE_SCHEMES = frozenset({"s3", "s3a", "s3n"})
#: Words that make a host name read like a storage endpoint, as a whole label or a part of one set off by "-".
_STORAGE_WORDS = frozenset(
    {
        "s3",
        "storage",
        "objectstore",
        "objstore",
        "object",
        "objects",
        "blob",
        "blobstore",
        "minio",
        "ceph",
        "rgw",
        "radosgw",
        "bucket",
        "buckets",
        "datastore",
    }
)
#: Endings of names that exist only inside an organisation's network.
_INTERNAL_SUFFIXES = (".internal", ".corp", ".intranet", ".lan")
#: Hosts reserved for documentation and testing, and this machine itself.
_PLACEHOLDER_HOSTS = frozenset({"localhost", "example.com", "example.org", "example.net"})
_PLACEHOLDER_SUFFIXES = (
    ".example",
    ".example.com",
    ".example.org",
    ".example.net",
    ".test",
    ".invalid",
    ".localhost",
)
#: The address blocks set aside for documentation.
_DOCUMENTATION_NETWORKS = tuple(
    ipaddress.ip_network(block) for block in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24", "2001:db8::/32")
)
#: A station value shorter than this is never looked for, and one shorter than :data:`_LONG_STATION_VALUE` only
#: when it holds a digit or a separator: without either it is too easily an ordinary word of this tree.
_MIN_STATION_VALUE = 8
_LONG_STATION_VALUE = 12
_STATION_SEPARATORS = frozenset("._-/")


def _placeholder_host(host: str) -> bool:
    """Whether a host is one nobody runs a storage on: this machine, or a name or block kept for documentation."""
    if host in _PLACEHOLDER_HOSTS or host.endswith(_PLACEHOLDER_SUFFIXES):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified or any(address in net for net in _DOCUMENTATION_NETWORKS)


def _placeholder_bucket(bucket: str) -> bool:
    """Whether a bucket in an object-store address is a stand-in: an example name or a template's blank."""
    return bucket.startswith("example") or any(mark in bucket for mark in "<{$%*")


def _endpoint_like(host: str) -> bool:
    """Whether a host reads like a storage endpoint: a storage word in its name, a name of an internal
    network, or a bare network address."""
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    words = {word for label in host.split(".") for word in (label, *label.split("-"))}
    return bool(words & _STORAGE_WORDS) or host.endswith(_INTERNAL_SUFFIXES)


def _address_rule(scheme: str, rest: str) -> str | None:
    """The rule an address breaks, or None. ``rest`` is everything after the scheme's two slashes."""
    if scheme in _OBJECT_STORE_SCHEMES:
        return None if _placeholder_bucket(rest.split("/", 1)[0]) else "object-store-address"
    try:
        parts = urlsplit(f"{scheme}://{rest}")
        host = (parts.hostname or "").lower()
        credentials = parts.username is not None and parts.password is not None
    except ValueError:
        # Not an address a client could use, so not one that names a storage.
        return None
    if credentials:
        return "credentials-in-address"
    if scheme in ("http", "https") and host and _endpoint_like(host) and not _placeholder_host(host):
        return "endpoint-like-address"
    return None


def _generated(value: str) -> bool:
    """Whether a long value given to a credential's name looks generated: it holds a digit and a letter. Many
    stores issue secrets in lower case or in hexadecimal, so the case of the letters is not asked. A constant's
    name and a sentence written with hyphens hold no digit."""
    return any(c.isdigit() for c in value) and any(c.isalpha() for c in value)


def _bare_secret(line: str, example_file: bool) -> str | None:
    """The unquoted value a line gives to a credential's name, when it could be a secret; None otherwise.

    Two values are not taken for one: a path to a file (see ``_PATH_VALUE``), and, in a file named as an
    example or a sample, a value that says it is a stand-in (see ``_PLACEHOLDER_WORDS``). Neither answer is a
    line's own to give: a value of a credential's shape is found wherever it stands and whatever its line says.
    """
    match = _BARE_ASSIGNMENT.match(line)
    if match is None:
        return None
    value = match.group(1)
    if _PATH_VALUE.fullmatch(value):
        return None
    if example_file and any(word in value.lower() for word in _PLACEHOLDER_WORDS):
        return None
    return value


def line_rules(line: str, bare_values: bool = False, example_file: bool = False) -> Iterator[str]:
    """The rules of shape one line of text breaks, each at most once. ``bare_values`` is for a file that
    assigns values without quoting them, ``example_file`` for one named as an example or a sample."""
    line = line[:_MAX_LINE]
    found: list[str] = []
    if _KEY_ID.search(line):
        found.append("access-key-id")
    assigned = [match.group(1) for match in _SECRET_ASSIGNMENT.finditer(line)]
    bare = _bare_secret(line, example_file) if bare_values else None
    if any(_generated(value) for value in (*assigned, *([bare] if bare else []))):
        found.append("secret-value")
    for match in _ADDRESS.finditer(line):
        # What ends the sentence the address stands in is not a part of it.
        rule = _address_rule(match.group(1).lower(), match.group(2).rstrip(_TRAILING))
        # The one rule a line may answer for itself; a login in an address or an object store's is never allowed.
        if rule is not None and not (rule == "endpoint-like-address" and ALLOW_ADDRESS in line):
            found.append(rule)
    yield from dict.fromkeys(found)


def holds_station_value(line: str, values: Iterable[re.Pattern[str]]) -> bool:
    """Whether a line holds one of this machine's own station values, as a word of its own."""
    lowered = line[:_MAX_LINE].lower()
    return any(value.search(lowered) for value in values)


def _settings_path() -> Path:
    """Where this machine's station upload settings would be, by the rule the backend follows."""
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "egocap" / "upload" / SETTINGS_FILE_NAME


def _station_named(path: Path | None) -> list[str]:
    """This machine's own storage host, bucket and folders, in lower case, when it has a settings file; empty
    when there is none or it cannot be read."""
    try:
        data = json.loads((path or _settings_path()).read_text(encoding="utf-8"))
        host = urlsplit(str(data.get("endpoint", ""))).hostname or ""
        named = [host, *(data.get(key) for key in ("bucket", "kept_folder", "aligned_folder", "flagged_folder"))]
    except (OSError, ValueError, AttributeError):
        return []
    return [value.lower() for value in named if isinstance(value, str) and value]


def _tells_apart(value: str) -> bool:
    """Whether a station value can be told from an ordinary word of this tree: long, or with a digit or a
    separator in it. "recordings" or "calibration" as a bucket would be found on hundreds of lines."""
    if len(value) < _MIN_STATION_VALUE:
        return False
    marked = any(char.isdigit() or char in _STATION_SEPARATORS for char in value)
    return len(value) >= _LONG_STATION_VALUE or marked


def station_values(path: Path | None = None) -> tuple[re.Pattern[str], ...]:
    """This machine's own storage host, bucket and folders, when it has a settings file, each as a pattern
    that finds it standing as a word of its own in lower-cased text.

    Empty when there is none or it cannot be read: the scan then has only its shapes, which is every machine
    that is not a station. A value that cannot be told from an ordinary word is not looked for.
    """
    # Not inside a longer word: "recordings" in a station's bucket must not find "recordings_frontend".
    return tuple(
        re.compile(rf"(?<![a-z0-9_]){re.escape(value)}(?![a-z0-9_])")
        for value in _station_named(path)
        if _tells_apart(value)
    )


def station_values_left_out(path: Path | None = None) -> int:
    """How many of this machine's own station values are not looked for, because they read like ordinary
    words. A number and nothing more, so that the run can say so without saying which."""
    return sum(not _tells_apart(value) for value in _station_named(path))


def _text(path: Path) -> str | None:
    """A file's text, or None for one that is not text or cannot be read."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    # A NUL byte early on is a picture, a video or an archive.
    if b"\x00" in raw[:8192]:
        return None
    return raw.decode("utf-8", errors="replace")


def file_findings(path: Path, values: Iterable[re.Pattern[str]] = ()) -> tuple[list[tuple[int, str]], int]:
    """One file's findings of shape as (line, rule), line 0 being the file as a whole; and how many of its
    lines hold one of this machine's own station values."""
    name = path.name.lower()
    if _SETTINGS_NAME.fullmatch(name):
        # Its place is outside every source tree, whatever it holds, however it is cased and however a copy
        # of it was named: with something before, between or after its two words.
        return [(0, "settings-file")], 0
    if path.name in _LOCK_FILES:
        return [], 0
    text = _text(path)
    if text is None:
        return [], 0
    findings: list[tuple[int, str]] = []
    in_data = path.suffix.lower() in _DATA_SUFFIXES and re.search(rf"[\"']?{SETTINGS_MARKER}[\"']?\s*[:=]", text)
    if in_data or _SETTINGS_START.search(text):
        findings.append((0, "settings-file"))
    example = bool(_EXAMPLE_FILE.search(name))
    bare = path.suffix.lower() in _BARE_VALUE_SUFFIXES or name.startswith(".env") or example
    values, own = tuple(values), 0
    for number, line in enumerate(text.splitlines(), start=1):
        findings += [(number, rule) for rule in line_rules(line, bare, example)]
        own += holds_station_value(line, values)
    return findings, own


def tree_files(root: Path) -> Iterator[Path]:
    """Every file under ``root``, leaving out other projects' files and build output."""
    for directory, names, files in os.walk(root):
        names[:] = sorted(name for name in names if name not in _PRUNED)
        yield from (Path(directory) / name for name in sorted(files))


def scan(paths: Iterable[Path], values: Iterable[re.Pattern[str]] = ()) -> tuple[list[str], int]:
    """One printable line per finding of shape in ``paths`` (file, line and rule, never the text that
    matched), and how many lines in all hold one of this machine's own station values."""
    values = tuple(values)
    lines, own = [], 0
    for path in paths:
        if path.is_symlink() or not path.is_file():
            continue
        found, held = file_findings(path, values)
        lines += [f"{path}:{number}: {rule}" for number, rule in found]
        own += held
    return lines, own


def main(argv: list[str]) -> int:
    """Scan the named files, or the whole tree; 1 when anything was found."""
    named = [Path(name) for name in argv]
    # The hook passes paths of the whole repository; only this tree's are this scan's to judge.
    inside = [path for path in named if TREE in path.resolve().parents]
    findings, own = scan(inside if named else tree_files(TREE), station_values())
    for line in findings:
        print(line)
    if own:
        # A count and nothing more: which lines they are would say what the values are.
        print(f"station-value: {own} line(s) hold a value of this machine's own upload settings")
    left_out = station_values_left_out()
    if left_out:
        # Said, so that nobody takes a clean run for more than it is; it fails nothing.
        print(
            f"station-value: {left_out} value(s) of this machine's own upload settings read like ordinary words "
            "and were not looked for"
        )
    if findings or own:
        print(
            f"upload leak scan: {len(findings) + own} finding(s). A storage address, bucket, key or station "
            "settings file belongs on the station, never in this tree; see examples/egocap/AGENTS.md.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
