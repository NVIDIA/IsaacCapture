# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Where recordings are uploaded to: the station's own settings file, outside every source tree.

One JSON file in this login's configuration directory holds the storage's address, the bucket, the folders and
the client settings a storage may need. It never holds a key (upload_keychain.py). The directory is refused when
it lies inside a source tree, the recording output or the calibration directory, so the values cannot be
committed with the code or copied with a recording; the file is written whole, readable by this login only, and
refused when another user could read or change it.

Nothing here puts a value into a message: a refusal is a code and a field, worded in upload_text.py, and the
settings do not print themselves.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import stat
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger("isaaccapture.egocap.upload_settings")

#: The file's name and the key its content begins with. ``tools/upload_leak_scan.py`` looks for both in the tree
#: and names them the same way; ``tests/tools/test_upload_leak_scan.py`` holds the two together.
SETTINGS_FILE_NAME = "station-upload.json"
SETTINGS_MARKER = "egocap_upload_settings"
SETTINGS_SCHEMA = 1
#: The certificate authority a storage needs, written beside the settings for the client to read.
CA_FILE_NAME = "storage-ca.pem"
#: A random value of this station's own, kept beside the settings and mixed into every digest of them, so that
#: a digest found without it confirms no guessed address or bucket.
SALT_FILE_NAME = "digest-salt"

#: The Ego Capture source tree this code runs from; nothing of upload is kept under it, checkout or not.
_SOURCE_ROOT = Path(__file__).resolve().parents[2]

#: Why the settings cannot be used where they are, as the codes upload_text.py words.
IN_SOURCE = "settings_in_source"
IN_RECORDINGS = "settings_in_recordings"
NOT_PRIVATE = "settings_not_private"
UNREADABLE = "settings_unreadable"

#: The three folders, by the kind of take each receives.
KEPT, ALIGNED, FLAGGED = FOLDER_KINDS = ("kept", "aligned", "flagged")
_FOLDER_FIELDS = {KEPT: "kept_folder", ALIGNED: "aligned_folder", FLAGGED: "flagged_folder"}

_MAX_ENDPOINT_CHARS = 2048
_MAX_BUCKET_CHARS = 255
_MAX_FOLDER_CHARS = 512
_MAX_REGION_CHARS = 64
_MAX_CA_CHARS = 256 * 1024
#: How long the random value for digests is, written as hexadecimal digits.
_SALT_HEX_CHARS = 64
#: How much of the digest that names a directory's keychain item is in the name.
_ITEM_TAG_CHARS = 16
_BUCKET_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
_REGION_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
#: Field names a settings file must never carry: a key belongs to the keychain alone.
_KEY_WORDS = ("key", "secret", "token", "password", "credential")
#: What a saved file carries besides the settings themselves; accepted and ignored when a file is imported.
_RECORD_FIELDS = frozenset({SETTINGS_MARKER, "revision", "saved_at", "saved_by"})
#: What a settings object carries that is in no settings file at all.
_NEVER_IN_THE_FILE = frozenset({"salt"})

# Problems of one submitted value, as the codes upload_text.py words.
MISSING, NOT_TEXT, NOT_NUMBER, OUT_OF_RANGE, NOT_A_CHOICE = "missing", "not_text", "not_number", "range", "choice"
NOT_HTTPS, BAD_ADDRESS, HOLDS_LOGIN, BAD_NAME, BAD_FOLDER = "not_https", "address", "login", "name", "folder"
FOLDERS_OVERLAP, NOT_A_CERTIFICATE, UNKNOWN_FIELD, HOLDS_KEY = "overlap", "certificate", "unknown", "key"
TOO_MUCH_AT_ONCE = "at_once"

#: The most megabytes of parts held in memory at once: the size of a part times the parts sent at once. The
#: uploader shares its process with the recorder, whose own queues are budgeted at a quarter of a gigabyte.
MAX_AT_ONCE_MB = 512


class SettingsRefused(Exception):
    """The settings cannot be read or kept where they are. ``code`` is one of the module's location codes; the
    message is the code alone, so no path travels with the exception."""

    def __init__(self, code: str) -> None:
        """Keep the code; the directory it is about goes to the log where the refusal is found."""
        super().__init__(code)
        self.code = code


class SettingsInvalid(ValueError):
    """A submitted value is not acceptable. ``field`` and ``problem`` name which and why; the value itself is
    never kept, so it cannot reach a log or a reply."""

    def __init__(self, field: str, problem: str) -> None:
        """Keep which field and which problem."""
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


@dataclass(frozen=True, repr=False)
class UploadSettings:
    """Everything the station knows about its remote storage, except the key."""

    endpoint: str
    bucket: str
    kept_folder: str
    flagged_folder: str
    region: str
    #: Empty on a station that uploads no time-aligned copies.
    aligned_folder: str = ""
    #: ``path`` puts the bucket in the address's path, ``virtual`` in its host name.
    addressing_style: str = "path"
    #: The certificate authority that signed the storage's certificate, as PEM text; empty for the built-in list.
    ca_pem: str = ""
    #: ``none``, ``system`` (this computer's proxy settings) or a proxy's address.
    proxy: str = "none"
    connect_timeout_s: float = 10.0
    read_timeout_s: float = 120.0
    part_size_mb: int = 16
    parts_at_once: int = 4
    #: Megabytes a second; 0 is no limit.
    speed_limit_mb_s: float = 0.0
    #: How often one request is tried before the upload stops.
    attempts: int = 5
    #: A random name for this saved state: what a test result and an upload record refer to in place of the
    #: destination itself.
    revision: str = ""
    saved_at: str = ""
    saved_by: str = ""
    #: The station's random value for digests (see :data:`SALT_FILE_NAME`), given by the store that loaded or
    #: saved these settings; never written into the settings file.
    salt: str = ""

    def __repr__(self) -> str:
        """Never the values: a settings object in a log line or an error must not name the storage."""
        return "UploadSettings(<not shown>)"

    def folder(self, kind: str) -> str:
        """The folder for one kind of take; empty when that kind is not uploaded."""
        return getattr(self, _FOLDER_FIELDS[kind])

    def same_server(self, other: UploadSettings) -> bool:
        """Whether a key entered for ``other`` would be sent to the same place under these settings: the same
        address, through the same proxy, verified against the same authority."""
        return (self.endpoint, self.proxy, self.ca_pem) == (other.endpoint, other.proxy, other.ca_pem)

    def server_digest(self) -> str:
        """What a key is kept for, as a digest: the address, the proxy and the certificate authority. A key
        entered under one digest is never sent under another."""
        return _digest(self.salt, self.endpoint, self.proxy, self.ca_pem)

    def destination_digest(self) -> str:
        """What a connection test speaks for, as a digest: every value that decides where data goes. The
        server a key is kept for, and with it the bucket, the region, how the bucket is addressed and the
        three folders. The time-outs, the sizes and the speed limit decide how, not where."""
        folders = [self.folder(kind) for kind in FOLDER_KINDS]
        return _digest(self.salt, self.server_digest(), self.bucket, self.region, self.addressing_style, *folders)

    def which_are_set(self) -> dict[str, bool]:
        """Whether each value is set, which is all the page is ever told about them."""
        optional = {"aligned_folder": bool(self.aligned_folder), "ca_pem": bool(self.ca_pem)}
        optional["proxy"] = self.proxy != "none"
        optional["speed_limit_mb_s"] = self.speed_limit_mb_s > 0
        return {name: optional.get(name, True) for name in SETTING_NAMES}


#: The names a settings file or a request may carry, in the order the form lists them.
SETTING_NAMES = tuple(
    f.name for f in fields(UploadSettings) if f.name not in _RECORD_FIELDS and f.name not in _NEVER_IN_THE_FILE
)
_DEFAULTS = {
    f.name: f.default
    for f in fields(UploadSettings)
    if f.name in SETTING_NAMES and isinstance(f.default, (str, int, float))
}


def _digest(salt: str, *values: str) -> str:
    """One digest of several values, each kept apart from the next, keyed with the station's random value.

    It stands for the values in upload's own state file and in the keychain item. Without the random value,
    which is kept in a file of its own, a digest confirms no guess at an address or a bucket.
    """
    return hmac.new(salt.encode(), json.dumps(values).encode(), hashlib.sha256).hexdigest()


def default_directory() -> Path:
    """This login's directory for upload settings: under ``XDG_CONFIG_HOME``, by default ``~/.config``."""
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "egocap" / "upload"


def _inside(path: Path, root: Path) -> bool:
    """Whether a resolved path is ``root`` or under it."""
    return path == root or root in path.parents


def location_problem(directory: Path, keep_out: Iterable[Path] = ()) -> str | None:
    """Why upload may keep nothing in ``directory``, or None when it may.

    Links are followed first, so a link into a source tree is that tree. ``keep_out`` are the recording output
    and the calibration directory, whose contents are copied and shared.
    """
    resolved = directory.resolve()
    # A source tree is this code's own, or anything under version control. A login's home directory that is
    # itself a checkout (its settings files kept in git) is not one: every directory of the login lies in it,
    # the default place for these settings included, and a station that never set upload up would be refused.
    home = Path.home().resolve()
    under_git = any(
        (parent / ".git").exists()
        for parent in (resolved, *resolved.parents)
        if not (resolved != home and _inside(home, parent))
    )
    if _inside(resolved, _SOURCE_ROOT) or under_git:
        return IN_SOURCE
    if any(_inside(resolved, other.resolve()) for other in keep_out):
        return IN_RECORDINGS
    return _private_problem(directory, stat.S_IWGRP | stat.S_IWOTH)


def _private_problem(path: Path, forbidden_bits: int) -> str | None:
    """Why an existing directory or file is not this login's own, or None for one that is or does not exist."""
    try:
        found = os.lstat(path)
    except FileNotFoundError:
        return None
    # A link could be repointed by whoever owns it; another owner or an open mode lets others in.
    if stat.S_ISLNK(found.st_mode) or found.st_uid != os.getuid() or found.st_mode & forbidden_bits:
        return NOT_PRIVATE
    return None


def write_private(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one step, readable and writable by this login only."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.stem + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            # Set on the open file, so the content is never readable by others, however the file was made.
            os.fchmod(stream.fileno(), stat.S_IRUSR | stat.S_IWUSR)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_private_json(path: Path, data: Any) -> None:
    """:func:`write_private` for a JSON value."""
    write_private(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def make_private_directory(directory: Path) -> None:
    """Create ``directory`` for this login only, or make an existing one of this login's so."""
    directory.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
    # Refused before the mode is touched: a link or another user's directory is not this login's to change.
    if _private_problem(directory, 0) is not None:
        raise SettingsRefused(NOT_PRIVATE)
    os.chmod(directory, stat.S_IRWXU)


def _text(raw: Mapping[str, Any], name: str, limit: int, lines: bool = False) -> str:
    """One submitted text value, trimmed; refused when it is not text, too long or holds a control character.
    ``lines`` allows line ends, for the one value that is a block of text."""
    value = raw[name]
    if not isinstance(value, str):
        raise SettingsInvalid(name, NOT_TEXT)
    value = value.strip()
    checked = value.replace("\n", "").replace("\r", "") if lines else value
    if len(value) > limit or any(ord(char) < 32 or ord(char) == 127 for char in checked):
        raise SettingsInvalid(name, OUT_OF_RANGE)
    return value


def _number(raw: Mapping[str, Any], name: str, low: float, high: float, whole: bool = False) -> float | int:
    """One submitted number within its limits; a boolean is not a number here."""
    value = raw[name]
    # Not-a-number and the infinities are numbers to the parser and to nothing else.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SettingsInvalid(name, NOT_NUMBER)
    if whole and int(value) != value:
        raise SettingsInvalid(name, NOT_NUMBER)
    if not low <= value <= high:
        raise SettingsInvalid(name, OUT_OF_RANGE)
    return int(value) if whole else float(value)


def _address(value: str, name: str, *, plain_anywhere: bool = False) -> str:
    """A web address a client can be pointed at: a scheme and a host, with no login, question or fragment.
    Unencrypted is accepted for this computer itself, and for any host with ``plain_anywhere``. Returned with
    its scheme and host in lower case, which is how every later look at it reads them."""
    try:
        parts = urlsplit(value)
        host, _port = parts.hostname, parts.port
    except ValueError:
        raise SettingsInvalid(name, BAD_ADDRESS) from None
    if parts.scheme not in ("https", "http") or not host or parts.query or parts.fragment:
        raise SettingsInvalid(name, BAD_ADDRESS)
    # A login in an address is a credential, and this file holds none.
    if parts.username is not None or parts.password is not None:
        raise SettingsInvalid(name, HOLDS_LOGIN)
    # A storage is reached unencrypted only on this computer itself, which is what a test's stand-in is.
    if parts.scheme == "http" and not (plain_anywhere or host in _LOOPBACK_HOSTS):
        raise SettingsInvalid(name, NOT_HTTPS)
    # The client library's own rule for a host name, asked here so that what is saved is what it will take.
    # Imported here: the settings can be read, and upload said to be unavailable, without that library.
    from botocore.utils import is_valid_endpoint_url, is_valid_ipv6_endpoint_url  # noqa: PLC0415

    if not (is_valid_endpoint_url(value) or is_valid_ipv6_endpoint_url(value)):
        raise SettingsInvalid(name, BAD_ADDRESS)
    # One spelling for one server: capitals in the scheme or the host name another address to nothing but a
    # comparison of text, and every rule that asks "is this unencrypted" or "is this the same server" is one.
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, "", "")).rstrip("/")


def _folder(value: str, name: str) -> str:
    """A folder inside the bucket, cleaned: no empty, ``.`` or ``..`` part and no backslash."""
    parts = value.strip("/").split("/") if value.strip("/") else []
    if any(part in ("", ".", "..") or "\\" in part for part in parts):
        raise SettingsInvalid(name, BAD_FOLDER)
    return "/".join(parts)


def _refuse_overlap(folders: Mapping[str, str]) -> None:
    """Refuse two kinds of take sharing a folder, or one kind's folder inside another's: each kind is read
    from its own root, and a take set aside must never sit among the kept ones."""
    used = [(name, folder) for name, folder in folders.items() if folder]
    for name, folder in used:
        for other_name, other in used:
            if name != other_name and (folder == other or folder.startswith(other + "/")):
                raise SettingsInvalid(name, FOLDERS_OVERLAP)


def _certificate(value: str) -> str:
    """A certificate authority as PEM text; anything else, a private key above all, is refused."""
    if value and ("-----BEGIN CERTIFICATE-----" not in value or "PRIVATE KEY" in value):
        raise SettingsInvalid("ca_pem", NOT_A_CERTIFICATE)
    return value


def _proxy(value: str) -> str:
    """``none``, ``system`` or a proxy's address. A proxy is usually reached unencrypted: what it carries to
    the storage is encrypted end to end all the same."""
    if value in ("none", "system"):
        return value
    return _address(value, "proxy", plain_anywhere=True)


def parse_settings(raw: Any, base: UploadSettings | None = None) -> UploadSettings:
    """The settings a request or an imported file describes, checked value by value.

    A name that is absent keeps the value of ``base`` (what is saved), or its default when nothing is saved; a
    value without a default must then be given. A name this file does not know is refused, and one that reads
    like a key is refused as such: nothing here accepts a credential.
    """
    if not isinstance(raw, Mapping):
        raise SettingsInvalid("settings", NOT_TEXT)
    for name in raw:
        if name in SETTING_NAMES or name in _RECORD_FIELDS:
            continue
        holds_key = isinstance(name, str) and any(word in name.lower() for word in _KEY_WORDS)
        raise SettingsInvalid("settings", HOLDS_KEY if holds_key else UNKNOWN_FIELD)
    kept = asdict(base) if base is not None else dict(_DEFAULTS)
    merged = {name: raw.get(name, kept.get(name)) for name in SETTING_NAMES}
    for name, value in merged.items():
        if value is None:
            raise SettingsInvalid(name, MISSING)
    endpoint = _address(_text(merged, "endpoint", _MAX_ENDPOINT_CHARS), "endpoint")
    bucket = _text(merged, "bucket", _MAX_BUCKET_CHARS)
    if not bucket or not set(bucket) <= _BUCKET_CHARS:
        raise SettingsInvalid("bucket", BAD_NAME)
    region = _text(merged, "region", _MAX_REGION_CHARS)
    if not region or not set(region) <= _REGION_CHARS:
        raise SettingsInvalid("region", BAD_NAME)
    folders = {name: _folder(_text(merged, name, _MAX_FOLDER_CHARS), name) for name in _FOLDER_FIELDS.values()}
    for required in ("kept_folder", "flagged_folder"):
        if not folders[required]:
            raise SettingsInvalid(required, MISSING)
    _refuse_overlap(folders)
    style = merged["addressing_style"]
    if style not in ("path", "virtual"):
        raise SettingsInvalid("addressing_style", NOT_A_CHOICE)
    part_size_mb = _number(merged, "part_size_mb", 5, 512, whole=True)
    parts_at_once = _number(merged, "parts_at_once", 1, 16, whole=True)
    if part_size_mb * parts_at_once > MAX_AT_ONCE_MB:
        raise SettingsInvalid("parts_at_once", TOO_MUCH_AT_ONCE)
    return UploadSettings(
        endpoint=endpoint,
        bucket=bucket,
        region=region,
        addressing_style=style,
        ca_pem=_certificate(_text(merged, "ca_pem", _MAX_CA_CHARS, lines=True)),
        proxy=_proxy(_text(merged, "proxy", _MAX_ENDPOINT_CHARS)),
        connect_timeout_s=_number(merged, "connect_timeout_s", 1, 600),
        read_timeout_s=_number(merged, "read_timeout_s", 1, 3600),
        # The storage protocol's smallest part is 5 MB; a part is held in memory, so it is bounded above too.
        part_size_mb=part_size_mb,
        parts_at_once=parts_at_once,
        speed_limit_mb_s=_number(merged, "speed_limit_mb_s", 0, 100_000),
        attempts=_number(merged, "attempts", 1, 10, whole=True),
        **folders,
    )


class SettingsStore:
    """The one reader and writer of the station's upload settings file."""

    def __init__(self, directory: Path | None = None, keep_out: Iterable[Path] = ()) -> None:
        """``directory`` defaults to this login's configuration directory; ``keep_out`` are the recording
        output and the calibration directory."""
        self._directory = directory if directory is not None else default_directory()
        self._keep_out = tuple(keep_out)
        self._logged: str | None = None
        self._salt: str | None = None
        self._salt_lost = False

    @property
    def directory(self) -> Path:
        """The directory that holds the settings and upload's other private files."""
        return self._directory

    def _refuse(self, code: str) -> SettingsRefused:
        """The refusal to raise, with the directory named once in the log: the page is never told it."""
        if self._logged != code:
            self._logged = code
            logger.error("upload settings are refused (%s): %s", code, self._directory)
        return SettingsRefused(code)

    def check_location(self) -> None:
        """Raise :class:`SettingsRefused` unless upload may keep its files in the directory. A place that
        cannot even be looked at (a file in the way, a directory this login may not search, a link that leads
        back to itself) is refused like any other, never passed on as the system's own error."""
        try:
            problem = location_problem(self._directory, self._keep_out)
        except Exception as error:  # noqa: BLE001 - whatever looking at the place raises, it is not usable
            logger.error("the place for upload settings cannot be looked at (%s)", type(error).__name__)
            problem = UNREADABLE
        if problem is not None:
            raise self._refuse(problem)
        self._logged = None

    def load(self) -> UploadSettings | None:
        """The saved settings; None when none were ever saved. Raises :class:`SettingsRefused` when the place,
        the file's ownership or its content cannot be trusted."""
        self.check_location()
        path = self._directory / SETTINGS_FILE_NAME
        try:
            # Readable by anyone else, the address and folders are no longer this station's alone.
            private = _private_problem(path, stat.S_IRWXG | stat.S_IRWXO) is None
            stored = json.loads(path.read_text(encoding="utf-8")) if private else None
            if private and (not isinstance(stored, dict) or stored.get(SETTINGS_MARKER) != SETTINGS_SCHEMA):
                raise ValueError("not a settings file of this version")
            loaded = parse_settings(stored) if private else None
        except FileNotFoundError:
            return None
        except Exception as error:  # noqa: BLE001 - a file that cannot be read or parsed, however it fails
            # What the parser said can quote the file; only the kind of failure is passed on.
            logger.error("the upload settings file cannot be read (%s)", type(error).__name__)
            raise self._refuse(UNREADABLE) from None
        if loaded is None:
            raise self._refuse(NOT_PRIVATE)
        record = {name: str(stored.get(name, "")) for name in ("revision", "saved_at", "saved_by")}
        return replace(loaded, **record, salt=self.salt())

    def salt(self) -> str:
        """The station's random value for digests, read from its file beside the settings, or made and written
        there when there is none that can be trusted.

        It is read once and then kept: this never fails. A value that cannot be read back at a later start (the
        file lost, damaged, not private, or never written because the place refused it) is replaced by a new
        one, under which every digest made before is another: the key is then forgotten and the test not made,
        which is the safe side.
        """
        if self._salt is None:
            stored = self._stored_salt()
            # Settings that are there without their value had one once: it is lost, not new.
            self._salt_lost = not stored and self._has_settings_file()
            self._salt = stored or self._new_salt()
        return self._salt

    def _has_settings_file(self) -> bool:
        """Whether a settings file is in the directory, as far as it can be looked at."""
        return os.path.exists(self._directory / SETTINGS_FILE_NAME)

    @property
    def salt_lost(self) -> bool:
        """Whether the random value had to be made anew at this run although the station already had settings:
        it was lost, damaged or not private. Every digest made before is then another's."""
        self.salt()
        return self._salt_lost

    def item_name(self) -> str:
        """The name of this configuration directory's item in the keychain: derived from its random value, so
        that it is the directory's own, and in a way that does not give the value away."""
        own = hmac.new(self.salt().encode(), b"keychain item", hashlib.sha256).hexdigest()[:_ITEM_TAG_CHARS]
        return f"access-key-{own}"

    def _stored_salt(self) -> str:
        """The value in the file when the place and the file are this login's own and it is one; else empty."""
        path = self._directory / SALT_FILE_NAME
        try:
            self.check_location()
            private = _private_problem(path, stat.S_IRWXG | stat.S_IRWXO) is None
            value = path.read_text(encoding="utf-8").strip() if private else ""
        except Exception:  # noqa: BLE001 - no value that can be trusted, however reading it failed
            return ""
        return value if len(value) >= _SALT_HEX_CHARS and all(char in "0123456789abcdef" for char in value) else ""

    def _new_salt(self) -> str:
        """A new random value, written beside the settings; kept for this run alone when it cannot be."""
        value = secrets.token_hex(_SALT_HEX_CHARS // 2)
        try:
            self.check_location()
            make_private_directory(self._directory)
            write_private(self._directory / SALT_FILE_NAME, value + "\n")
        except Exception as error:  # noqa: BLE001 - whatever keeps it from being written
            logger.error("the value for upload's digests could not be kept (%s)", type(error).__name__)
        return value

    def save(self, settings: UploadSettings, saved_by: str) -> UploadSettings:
        """Write ``settings`` as the station's, under a new revision, and return them as saved."""
        self.check_location()
        make_private_directory(self._directory)
        saved = replace(
            settings,
            revision=secrets.token_urlsafe(12),
            saved_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            saved_by=saved_by,
            salt=self.salt(),
        )
        written = {name: value for name, value in asdict(saved).items() if name not in _NEVER_IN_THE_FILE}
        write_private_json(self._directory / SETTINGS_FILE_NAME, {SETTINGS_MARKER: SETTINGS_SCHEMA, **written})
        self._write_ca(saved)
        return saved

    def _write_ca(self, settings: UploadSettings) -> None:
        """Keep the certificate authority file beside the settings equal to what they hold."""
        path = self._directory / CA_FILE_NAME
        if settings.ca_pem:
            write_private(path, settings.ca_pem)
        else:
            path.unlink(missing_ok=True)

    def ca_file(self, settings: UploadSettings) -> Path | None:
        """The certificate authority file for the client, written again when it went missing; None when the
        storage is verified against the built-in list."""
        if not settings.ca_pem:
            return None
        path = self._directory / CA_FILE_NAME
        try:
            private = _private_problem(path, stat.S_IRWXG | stat.S_IRWXO) is None
            intact = private and path.read_text(encoding="utf-8") == settings.ca_pem
        except (OSError, UnicodeDecodeError):
            # A copy that cannot be read as text is a changed copy.
            intact = False
        # The settings are the authority: a copy that is missing, changed or another user's is replaced.
        if not intact:
            path.unlink(missing_ok=True)
            self._write_ca(settings)
        return path
