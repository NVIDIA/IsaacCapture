# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The connection test: what must hold before the first recording is sent.

It asks the storage's address for an answer before any key is sent to it, then asks one question with the key,
then writes small test files of random bytes: one to each folder that is set, one in two parts, one with a wrong
checksum on purpose, and one that it stops part-way. It finds out what the uploads need to know (whether the
storage refuses a damaged file, whether its tags are checksums, what the key may do, how fast it is) and tells
each refusal apart. Test files go under ``.upload-check/`` in each folder; no recording is read.

A failed check ends the test, except that every folder is tried, so that the result says which of them the key
may write to. A wrong key is asked about once: the caller holds the test until another key is entered.
"""

from __future__ import annotations

import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import upload_client as client
from . import upload_text as text
from .upload_keychain import AccessKey
from .upload_settings import FOLDER_KINDS, KEPT, UploadSettings

#: Where test files go inside each folder, apart from every take.
CHECK_AREA = ".upload-check"
#: The first of the two parts: the smallest a storage accepts for a part that is not the last.
PART_BYTES = 5 * 1024 * 1024
_SMALL_BYTES = 1024

UNVERIFIABLE = "unverifiable"
#: The settings were saved, yet no client can be built from them.
UNUSABLE = "settings_unusable"
PASSED, WARNING, FAILED = "passed", "warning", "failed"


@dataclass
class TestOutcome:
    """What a finished test found."""

    __test__ = False  # not a test class, whatever its name suggests to a test runner

    passed: bool = False
    #: The kind of the failure that ended it, with what its sentence needs; None when it passed.
    kind: str | None = None
    folder: str | None = None
    clock_ahead_s: float | None = None
    #: How many of the folders that are set could be written to.
    writable: int = 0
    #: Whether the storage's tags are checksums, and whether it refuses a damaged arrival itself.
    tags: bool = False
    arrival: bool = False
    may_list: bool = False
    may_delete: bool = False
    bytes_per_second: float = 0.0
    checks: list[dict[str, Any]] = field(default_factory=list)


class _Ended(Exception):
    """A check failed in a way that ends the test."""


class ConnectionTest:
    """One run of the test. ``gate`` is called before each check and may wait or raise to stop the run;
    ``changed`` is called with the checks as they stand whenever one of them changes."""

    def __init__(
        self,
        settings: UploadSettings,
        key: AccessKey,
        ca_file: Path | None,
        *,
        gate: Callable[[], None],
        changed: Callable[[list[dict[str, Any]]], None],
        part_bytes: int = PART_BYTES,
    ) -> None:
        """Nothing is sent until :meth:`run`."""
        self._settings, self._key, self._ca_file = settings, key, ca_file
        self._gate, self._changed, self._part_bytes = gate, changed, part_bytes
        self._folders = [kind for kind in FOLDER_KINDS if settings.folder(kind)]
        # A folder that is not set has no check: the test has a line for each folder that is.
        unset = {text.FOLDER_CHECKS[kind] for kind in FOLDER_KINDS if kind not in self._folders}
        self._rows = {row["id"]: row for row in _blank_rows() if row["id"] not in unset}
        # A name of its own for this run's test files, so two stations testing at once do not collide.
        self._area = f"{CHECK_AREA}/{secrets.token_hex(4)}"
        self._written: list[str] = []
        self.outcome = TestOutcome()

    def rows(self) -> list[dict[str, Any]]:
        """The checks as they stand, in order."""
        return [dict(row) for row in self._rows.values()]

    def _set(
        self, check: str, state: str, word: str, sentence: str, steps: tuple[str, ...] | list[str] = ()
    ) -> None:
        """Record one check's state and tell the listener."""
        self._rows[check].update(state=state, word=word, sentence=sentence, steps=list(steps))
        self._changed(self.rows())

    def _begin(self, check: str) -> None:
        """Wait for the gate, then show the check as running."""
        self._gate()
        self._set(check, text.TESTING[0], text.TESTING[1], text.TESTING_SENTENCES.get(check, ""))

    def _pass(self, check: str, words: tuple[str, str], state: str = PASSED) -> None:
        """Record a check that passed, or passed with a warning."""
        self._set(check, state, words[0], words[1])

    def _fail(
        self, check: str, kind: str, *, clock_ahead_s: float | None = None, folder: str | None = None
    ) -> _Ended:
        """Record the check that failed and why, and return the exception that ends the test."""
        worded = text.failure(kind, clock_ahead_s=clock_ahead_s, folder=folder)
        self._set(check, FAILED, worded["word"], worded["found"], worded["steps"])
        self.outcome.kind, self.outcome.folder, self.outcome.clock_ahead_s = kind, folder, clock_ahead_s
        return _Ended()

    def _name(self, folder: str, file: str) -> str:
        """A test file's name inside one of the folders."""
        return f"{self._settings.folder(folder)}/{self._area}/{file}"

    def run(self) -> TestOutcome:
        """Make every check in order and return what was found. Whatever stops the gate passes through."""
        try:
            self._reach_and_ask()
            self._write()
            self.outcome.passed = True
        except _Ended:
            self._tidy()
        self.outcome.checks = self.rows()
        return self.outcome

    def _tidy(self) -> None:
        """Take away what a test that ended early had written, where the key may.

        Nothing of the result depends on it: no check is made of it and no right is concluded from it. It stops
        at the first file the storage does not remove, so a storage that stopped answering is asked once more
        and a key that may not delete is refused once.
        """
        for name in self._written:
            try:
                self._storage.delete(name)
            except client.StorageError:
                return

    def _reach_and_ask(self) -> None:
        """The first group: the address, its certificate, the clock and the key."""
        try:
            unsigned = client.Storage(self._settings, None, self._ca_file)
            self._storage = client.Storage(self._settings, self._key, self._ca_file)
        except Exception:  # noqa: BLE001 - whatever the client library refuses, and however it says so
            # What it says names the address, so nothing of it is kept: the check failed, and that is all.
            raise self._fail("settings", UNUSABLE) from None
        self._pass("settings", text.PASSED_SETTINGS)
        self._begin("address")
        try:
            # No key is sent to an address that has not answered and been verified.
            took, ahead = unsigned.reach()
        except client.StorageError as failure:
            if failure.kind in (client.CERTIFICATE, client.TLS_FAILED):
                self._pass("address", ("Reachable", "The address answered."))
                raise self._fail("secure", failure.kind) from None
            raise self._fail("address", failure.kind) from None
        self._pass("address", text.passed_address(took))
        if urlsplit(self._settings.endpoint).scheme == "https":
            self._pass("secure", text.passed_secure(client.certificate_days_left(self._settings, self._ca_file)))
        else:
            self._pass("secure", text.LOCAL_ADDRESS)
        self._begin("clock")
        try:
            self.outcome.may_list = self._storage.check_key(self._name(KEPT, ""))
        except client.StorageError as failure:
            if failure.kind == client.CLOCK:
                known = failure.clock_ahead_s if failure.clock_ahead_s is not None else ahead
                raise self._fail("clock", failure.kind, clock_ahead_s=known) from None
            # The storage looked at the key, so it had no quarrel with the request's time.
            self._pass("clock", text.passed_clock(ahead))
            raise self._fail("key", failure.kind) from None
        self._pass("clock", text.passed_clock(ahead))
        self._pass("key", text.PASSED_KEY)

    def _put(self, name: str, data: bytes) -> bool:
        """Write one test file and say whether its tag is the checksum of what was sent."""
        tag = self._storage.put(name, data)
        self._written.append(name)
        return tag == client.md5_of(data).hex()

    def _write(self) -> None:
        """The second group: every folder, a file in parts, damage, stopping, the key's rights, the speed."""
        confirmed, refused = [], []
        for folder in self._folders:
            check = text.FOLDER_CHECKS[folder]
            self._begin(check)
            try:
                confirmed.append(self._put(self._name(folder, "small"), os.urandom(_SMALL_BYTES)))
            except client.StorageError as failure:
                if failure.kind != client.FORBIDDEN:
                    raise self._fail(check, failure.kind, folder=folder) from None
                # Every folder is tried, so the result says which of them this key may write to.
                refused.append(folder)
                self._fail(check, failure.kind, folder=folder)
                continue
            self._pass(check, text.PASSED_FOLDER if confirmed[-1] else text.PASSED_FOLDER_UNCONFIRMED)
        self.outcome.writable = len(self._folders) - len(refused)
        if refused:
            self.outcome.kind, self.outcome.folder = client.FORBIDDEN, refused[0]
            raise _Ended()
        joined = self._in_parts()
        self.outcome.tags = all(confirmed) and joined
        self._damage()
        self._stopping()
        self._rights()
        self._pass("speed", text.passed_speed(self.outcome.bytes_per_second))

    def _in_parts(self) -> bool:
        """Send a file in two parts, timed, and say whether the joined file's tag is the expected one."""
        self._begin("parts")
        name = self._name(KEPT, "parts")
        parts = [os.urandom(self._part_bytes), os.urandom(max(1, self._part_bytes // 5))]
        attempt: str | None = None
        try:
            attempt = self._storage.start_parts(name)
            started = time.monotonic()
            tags = [self._storage.put_part(name, attempt, number, part) for number, part in enumerate(parts, 1)]
            elapsed = max(time.monotonic() - started, 1e-6)
            checksums = [client.md5_of(part) for part in parts]
            joined = self._storage.finish_parts(name, attempt, tags, checksums) == client.parts_tag(checksums)
        except client.StorageError as failure:
            self._drop(name, attempt)
            raise self._fail("parts", failure.kind) from None
        self._written.append(name)
        self.outcome.bytes_per_second = sum(len(part) for part in parts) / elapsed
        self._pass("parts", text.PASSED_PARTS if joined else text.PASSED_PARTS_UNCONFIRMED)
        return joined

    def _drop(self, name: str, attempt: str | None) -> None:
        """Abandon a file in parts that failed, as far as the storage lets this key."""
        if attempt is not None:
            try:
                self._storage.abandon_parts(name, attempt)
            except client.StorageError:
                pass

    def _damage(self) -> None:
        """Send a file with a wrong checksum: a storage that checks on arrival refuses it."""
        self._begin("damage")
        name = self._name(KEPT, "damaged")
        try:
            self._storage.put(name, os.urandom(_SMALL_BYTES), checksum=client.md5_of(b"not what was sent"))
            self._written.append(name)
        except client.StorageError as failure:
            if failure.kind != client.DAMAGED:
                raise self._fail("damage", failure.kind) from None
            self.outcome.arrival = True
        if self.outcome.arrival:
            self._pass("damage", text.PASSED_DAMAGE)
        elif self.outcome.tags:
            self._pass("damage", text.WARNED_DAMAGE, WARNING)
        else:
            # Neither check holds: nothing sent to this storage could be confirmed.
            raise self._fail("damage", UNVERIFIABLE)

    def _stopping(self) -> None:
        """Start a file in parts and abandon it: what is stopped must leave nothing behind."""
        self._begin("stopping")
        name = self._name(KEPT, "stopped")
        try:
            attempt = self._storage.start_parts(name)
            self._storage.put_part(name, attempt, 1, os.urandom(_SMALL_BYTES))
        except client.StorageError as failure:
            raise self._fail("stopping", failure.kind) from None
        try:
            self._storage.abandon_parts(name, attempt)
        except client.StorageError as failure:
            if failure.kind != client.FORBIDDEN:
                raise self._fail("stopping", failure.kind) from None
            return self._pass("stopping", text.WARNED_STOPPING, WARNING)
        self._pass("stopping", text.PASSED_STOPPING)

    def _rights(self) -> None:
        """Find out whether the key may also delete, by removing the test files; a key that may not leaves
        them in the check area."""
        self._begin("rights")
        try:
            for name in self._written:
                self._storage.delete(name)
            self.outcome.may_delete = True
        except client.StorageError as failure:
            if failure.kind != client.FORBIDDEN:
                raise self._fail("rights", failure.kind) from None
        if self.outcome.may_list or self.outcome.may_delete:
            self._pass("rights", text.rights_more(self.outcome.may_list, self.outcome.may_delete), WARNING)
        else:
            self._pass("rights", text.RIGHTS_UPLOAD_ONLY)


def _blank_rows() -> list[dict[str, Any]]:
    """Every check as it stands before it is made."""
    state, word, sentence = text.NOT_TESTED
    return [
        {
            "id": check,
            "group": group,
            "title": title,
            "state": state,
            "word": word,
            "sentence": sentence,
            "steps": [],
        }
        for check, group, title in text.CHECKS
    ]


def refused_settings(code: str) -> TestOutcome:
    """The test's result when the settings themselves are refused: its first check failed, the rest not made."""
    worded = text.failure(code)
    rows = _blank_rows()
    rows[0].update(state=FAILED, word=worded["word"], sentence=worded["found"], steps=worded["steps"])
    return TestOutcome(kind=code, checks=rows)
