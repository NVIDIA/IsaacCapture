# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What upload remembers about itself between runs, beside the station's settings.

One private JSON file: the Upload automatically switch, whether uploading is paused, when and by whom the key
was saved or forgotten (never the key), the last connection test, a problem that holds uploading until someone
acts, and the large files whose parts were sent and neither joined nor abandoned yet. It sits in the settings'
directory, which is checked before every read and write (upload_settings.py). The note of a file in parts names
the file as the storage knows it, which is why this file is kept there and not among the recordings.

The key's record and the test's result each carry a digest of the settings they were made for (the server for
the key; everything that decides where data goes for the test). The settings file can be replaced on disk by
anything that runs as this login; a key or a test is then not taken for settings it was not made for.
"""

from __future__ import annotations

import copy
import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .upload_keychain import KEYCHAIN, MEMORY
from .upload_settings import SettingsStore, make_private_directory, write_private_json

logger = logging.getLogger("isaaccapture.egocap.upload_state")

STATE_FILE_NAME = "state.json"

#: A station that never set upload up: the switch is off, and there is no key, test or problem.
_FRESH: dict[str, Any] = {
    "auto": False,
    "paused": False,
    "key": None,
    "key_gone": None,
    # Whether an item of an earlier key may still be in a keychain that could not be asked to remove it, and
    # the name of that item in the keychain.
    "key_left": False,
    "left_item": None,
    "test": None,
    "hold": None,
    "in_flight": [],
}


_TEXT, _MAYBE_TEXT, _FLAG = (str,), (str, type(None)), (bool,)
_NUMBER, _MAYBE_NUMBER = (int, float), (int, float, type(None))
#: Why a station has no key any more, as the status words it.
KEY_GONE_REASONS = ("forgotten", "missing", "run_out", "address_changed", "restarted", "replaced", "value_lost")
#: The fields of each record and the types each may have. A field that is absent reads as None.
_KEY = {"where": _TEXT, "since": _TEXT, "by": _TEXT, "id": _TEXT, "server": _TEXT, "item": _TEXT}
_KEY_GONE = {"why": _TEXT, "at": _TEXT, "by": _TEXT}
_HOLD = {"kind": _TEXT, "at": _TEXT, "batch": _MAYBE_TEXT, "clock_ahead_s": _MAYBE_NUMBER, "folder": _MAYBE_TEXT}
_TEST = {
    "revision": _TEXT,
    "destination": _TEXT,
    "key": _TEXT,
    "at": _TEXT,
    "passed": _FLAG,
    "kind": _MAYBE_TEXT,
    "folder": _MAYBE_TEXT,
    "clock_ahead_s": _MAYBE_NUMBER,
    "writable": (int,),
    "tags": _FLAG,
    "arrival": _FLAG,
    "may_list": _FLAG,
    "may_delete": _FLAG,
    "bytes_per_second": _NUMBER,
    "checks": (list,),
}
_CHECK = {name: _TEXT for name in ("id", "group", "title", "state", "word", "sentence")} | {"steps": (list,)}
_IN_FLIGHT = {"name": _TEXT, "attempt": _TEXT}


def _fits(value: Any, fields: dict[str, tuple[type, ...]]) -> bool:
    """Whether a stored value is an object whose named fields each have one of their types. A truth value
    is not taken for a number."""
    if not isinstance(value, dict):
        return False
    return all(
        isinstance(value.get(name), kinds) and (bool in kinds or not isinstance(value.get(name), bool))
        for name, kinds in fields.items()
    )


def _trusted(name: str, value: Any) -> Any:
    """One stored field when it has the shape this code wrote, else None: the page and the uploader read these
    fields without looking again, so a file edited by hand or left by another version must not reach them."""
    if name in ("auto", "paused", "key_left"):
        return value if isinstance(value, bool) else None
    if name == "left_item":
        return value if isinstance(value, str) else None
    if name == "key":
        return value if _fits(value, _KEY) and value["where"] in (KEYCHAIN, MEMORY) else None
    if name == "key_gone":
        return value if _fits(value, _KEY_GONE) and value["why"] in KEY_GONE_REASONS else None
    if name == "hold":
        return value if _fits(value, _HOLD) else None
    if name == "test":
        checked = _fits(value, _TEST) and all(
            _fits(check, _CHECK) and all(isinstance(step, str) for step in check["steps"])
            for check in value["checks"]
        )
        return value if checked else None
    # What is left is the list of files in parts: entries of another shape are dropped one by one.
    return [left for left in value if _fits(left, _IN_FLIGHT)] if isinstance(value, list) else None


class StateStore:
    """Reads and writes the state file; one change at a time, each written whole."""

    def __init__(self, settings: SettingsStore) -> None:
        """The state lives in the directory ``settings`` vouches for."""
        self._settings = settings
        self._guard = threading.Lock()
        self._cached: dict[str, Any] | None = None
        self._unreadable = False

    @property
    def unreadable(self) -> bool:
        """Whether the state file was there, or may have been, and could not be read when this run first
        looked: its place refused, the file unreadable, or its content not a state. The station then runs as a
        fresh one, and what the file may have said (a key in the keychain, above all) is not taken for unsaid:
        nothing is tidied away on the word of a file that could not be read."""
        with self._guard:
            self._load()
            return self._unreadable

    @property
    def _path(self) -> Path:
        """The state file."""
        return self._settings.directory / STATE_FILE_NAME

    def _load(self) -> dict[str, Any]:
        """The state as stored, with every field present. A file that is missing, damaged or in a refused
        place reads as a fresh station: nothing is uploaded on the word of a file that cannot be trusted."""
        if self._cached is None:
            stored: Any = None
            try:
                self._settings.check_location()
                stored = json.loads(self._path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                pass
            except Exception as error:  # noqa: BLE001 - unreadable however it fails, a deep nesting included
                logger.warning("upload's saved state could not be read (%s); starting fresh", type(error).__name__)
                self._unreadable = True
            if stored is not None and not isinstance(stored, dict):
                # Read, and not a state: as little to go by as a file that could not be read.
                logger.warning("upload's saved state is not a state; starting fresh")
                self._unreadable = True
            known = stored if isinstance(stored, dict) else {}
            self._cached = {}
            for name, default in _FRESH.items():
                trusted = _trusted(name, known[name]) if known.get(name) is not None else None
                self._cached[name] = copy.deepcopy(default) if trusted is None else trusted
        return self._cached

    def read(self) -> dict[str, Any]:
        """A copy of the whole state."""
        with self._guard:
            return copy.deepcopy(self._load())

    def change(self, apply: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Let ``apply`` change the state in place, write it, and return a copy of the result.

        Raises :class:`SettingsRefused` when the directory may not be used; the state in memory then stays as
        it was, so what is shown never runs ahead of what is saved.
        """
        with self._guard:
            changed = copy.deepcopy(self._load())
            apply(changed)
            self._settings.check_location()
            make_private_directory(self._settings.directory)
            write_private_json(self._path, changed)
            self._cached = changed
            # What is written now is a record that can be read: the one that could not be is replaced.
            self._unreadable = False
            return copy.deepcopy(changed)
