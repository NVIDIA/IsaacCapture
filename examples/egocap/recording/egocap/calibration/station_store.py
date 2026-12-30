# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Installing solved calibrations into a station's calibration directory.

Beside the live files the recorder copies into every session, the directory keeps a ``history`` of every file
installed through here and a ledger of when each kind of calibration was last done, and by whom. Errors here
name a file, never a directory: they are shown to an operator in a browser.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import re
import threading
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any

from egocap.recording.episode_layout import fsync_dir

from . import provenance
from .files import (
    CAMERA_LATENCY,
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    RIGHT_WRIST_INTRINSICS,
    ROLE_INTRINSICS,
    WRIST_OFFSETS,
    CalibrationFileError,
    read_json_object,
    write_json,
)

logger = logging.getLogger("isaaccapture.egocap.station_store")

#: Every calibration file a station keeps, in the order an operator is shown them.
CALIBRATION_FILES = (
    HEAD_INTRINSICS,
    HEAD_EXTRINSICS,
    LEFT_WRIST_INTRINSICS,
    RIGHT_WRIST_INTRINSICS,
    WRIST_OFFSETS,
    CAMERA_LATENCY,
)
#: The ledger of the last calibration of each kind, hidden so nothing mistakes it for a calibration file.
LEDGER_NAME = ".calibration_log.json"
#: The directory of dated copies of every installed file.
HISTORY_DIR = "history"
#: Where a tool's work files go, under the calibration directory: never inside a recording.
RUNS_DIR = "runs"
#: The tool a camera solve's run folder is named for: what the page's solve and the command line's both hand
#: to ``run_directory``.
CAMERA_RUN_TOOL = "camera"
#: The ledger kind each camera role's files are installed under. The page and the command line both install
#: through here, so one station's ledger never splits a camera in two.
ROLE_KINDS = {"ego": "headset", "wrist_left": "wrist_left_camera", "wrist_right": "wrist_right_camera"}
#: The ledger kind the camera latency measurement is installed under: one file holds every role's figure.
CAMERA_LATENCY_KIND = "camera_latency"
#: The longest operator name: the bound the recording controls put on the name a take carries.
MAX_OPERATOR_LENGTH = 128
#: The note a move of lens files after a change of the camera roles leaves here until it is whole. The backend
#: writes and ends it (``egocap_web.calibration_moves``); an install only refuses while it stands.
ROLE_CHANGE_JOURNAL = "role_change_journal.json"
#: Why nothing is installed while that note stands: ending the move archives, removes and replaces lens files
#: by the bytes it found, so a file installed in between would be taken out of its place again.
INSTALL_HELD = (
    f"a change of the camera roles is not finished ({ROLE_CHANGE_JOURNAL} stands in the calibration directory), "
    "so nothing was installed. Start the backend once, which ends the change or says what to do, and install again"
)

#: The files whose headline quality is a solve's reprojection error.
_INTRINSICS_FILES = frozenset(ROLE_INTRINSICS.values())
#: A kind is a ledger key chosen by code, never free text: bounded so a route cannot grow the ledger with it.
_KIND = re.compile(r"[a-z][a-z0-9_]{0,39}")
#: The longest a line of text read from a file is shown, such as the time a file says it was made.
_MAX_TEXT_LENGTH = 80
#: Control characters, and lone surrogates, which cannot be encoded when the text is later sent to a page.
_UNPRINTABLE_CATEGORIES = ("Cc", "Cs")
#: One install at a time among this process's threads; ``_exclusive`` adds the other processes.
_INSTALL_LOCK = threading.Lock()


class StationStoreError(ValueError):
    """A calibration that cannot be installed as asked; the message is fit to show an operator."""


def _one_line(text: Any, limit: int = _MAX_TEXT_LENGTH) -> str:
    """Text typed on a page, or read from a file that may have been edited by hand, made fit to store and
    show: printable, one line, at most ``limit`` characters. Anything that is not text gives none."""
    text = text if isinstance(text, str) else ""
    # Replaced by a space, not dropped, so the words either side of a line break stay apart.
    printable = "".join(" " if unicodedata.category(char) in _UNPRINTABLE_CATEGORIES else char for char in text)
    return " ".join(printable.split())[:limit].rstrip()


def operator_name(raw: Any) -> str | None:
    """An operator's name as takes carry it and as the ledger records it, or None for one that is refused.

    Trimmed, each run of white space one underscore: the recording controls' spelling, so one person's takes
    and installs go under one name. None for anything that is not text, for a blank or over-long name, and
    for one holding a character the ledger would not keep (an install would then be recorded under a name
    its operator's takes do not carry). Every installer asks here, so the rule cannot differ between them.
    """
    if not isinstance(raw, str) or len(raw) > MAX_OPERATOR_LENGTH:
        return None
    name = "_".join(raw.split())
    # White space is gone by now, so what is left of these categories is a character with no spelling.
    if not name or any(unicodedata.category(char) in _UNPRINTABLE_CATEGORIES for char in name):
        return None
    return name


def run_directory(directory: Path, tool: str, role: str, now: datetime | None = None) -> Path:
    """A folder of its own for one run of ``tool`` on ``role``, under the calibration directory's runs.

    The page's solves and the command line's are named alike, so a station's review folders sort as one
    series. The folder is not created here.
    """
    moment = now or datetime.now()
    base = Path(directory) / RUNS_DIR / f"{moment:%Y%m%d-%H%M%S}_{tool}_{role}"
    out, attempt = base, 1
    # Two runs within one second would otherwise share a folder, and the second show the first's frames.
    while os.path.exists(out):
        attempt += 1
        out = base.with_name(f"{base.name}_{attempt}")
    return out


def _number(value: Any) -> int | float | None:
    """``value`` when it is a real, finite number; a bool is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        # A whole number too large for a float is no measurement, and arithmetic on it fails the same way.
        return None


def _known_files(files: Any) -> list[str]:
    """The calibration file names in a ledger entry's list, each once, and nothing else a hand edit left."""
    # A hand edit can leave anything where the list was.
    if not isinstance(files, list):
        return []
    return list(dict.fromkeys(name for name in files if name in CALIBRATION_FILES))


def _stored_ledger(directory: Path) -> dict[str, Any]:
    """The ledger exactly as its file holds it; empty when there is no readable ledger."""
    try:
        return read_json_object(Path(directory) / LEDGER_NAME)
    except CalibrationFileError:
        # A damaged ledger costs a hint; it must never stand between an operator and calibrating.
        return {}


def _shown_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """One ledger entry as far as it has the shape this store writes, its text fit to show."""
    # A day or a time with nothing printable in it is left out, so a page falls back on the other one.
    shown: dict[str, Any] = {key: text for key in ("date", "at") if (text := _one_line(entry.get(key)))}
    # A blank operator stays: that is how an install made without a name is recorded.
    if isinstance(entry.get("operator"), str):
        shown["operator"] = _one_line(entry["operator"], MAX_OPERATOR_LENGTH)
    shown["files"] = _known_files(entry.get("files"))
    # Said only where it says something: the entry's own files that its last install left as they were.
    unchanged = [name for name in _known_files(entry.get("unchanged")) if name in shown["files"]]
    if unchanged:
        shown["unchanged"] = unchanged
    return shown


def _shown(entries: dict[str, Any]) -> dict[str, Any]:
    """A stored ledger as far as this store could have written it: its kinds, each entry's text fit to show."""
    return {
        kind: _shown_entry(entry)
        for kind, entry in entries.items()
        if _KIND.fullmatch(kind) is not None and isinstance(entry, dict)
    }


def ledger(directory: Path) -> dict[str, Any]:
    """When each kind of calibration was last installed and by whom; empty when there is no readable ledger.

    The file can be edited by hand and what is returned is sent to a page, so only kinds and file names this
    store could have written are passed on, and text only as one printable, bounded line.
    """
    return _shown(_stored_ledger(directory))


@contextmanager
def _exclusive(directory: Path) -> Iterator[None]:
    """Hold a station's calibration directory against every other install, in this process or another.

    An install reads the archive and the ledger and then writes both; two at once would each write back
    what the other had not yet added.
    """
    with _INSTALL_LOCK:
        # The directory is locked, not the ledger: a rename replaces the ledger, and a lock on the file that
        # was replaced excludes nobody. It also leaves no lock file among the calibration files.
        handle = os.open(directory, os.O_RDONLY)
        try:
            try:
                # flock, not lockf: every durable write opens and closes this directory to sync it, and
                # closing any descriptor of a file drops a POSIX lock on it.
                fcntl.flock(handle, fcntl.LOCK_EX)
            except OSError as exc:
                # A filesystem that cannot lock a directory still gets its calibration: the thread lock
                # holds, and only an install from another process at the same moment is unguarded.
                logger.warning("The calibration directory could not be locked against other programs: %s", exc)
            yield
        finally:
            # Closing releases the lock, whether or not the install succeeded.
            os.close(handle)


def _note(
    directory: Path, kind: str, name: str, operator: Any, moment: datetime, changed: bool = True
) -> dict[str, Any]:
    """Record in the ledger that ``name`` was installed under ``kind`` at ``moment``; returns the entry.

    With ``changed`` false the install found the record already installed and left the file as it was: the
    entry then lists the file under ``unchanged`` as well, so that nothing reads the note as a calibration
    that was made. The ledger is read, changed and written back whole, so the caller holds the directory
    (``_exclusive``).
    """
    # Bounded as the name itself is, so the ledger holds every accepted name whole, as the takes carry it.
    day, who = moment.strftime("%Y-%m-%d"), _one_line(operator, MAX_OPERATOR_LENGTH)
    # Read as stored, not as shown: whatever else the file holds goes back as it was found, where it can.
    entries = _stored_ledger(directory)
    previous = entries.get(kind)
    # Files one operator installs under one kind on one day are one calibration, so they are listed together.
    # Another operator's are not carried over: the entry names one person, who did not install those.
    same = isinstance(previous, dict) and previous.get("date") == day and previous.get("operator") == who
    earlier = _known_files(previous.get("files")) if same else []
    # Installed again, a file moves to the end and is not listed twice.
    files = [*(listed for listed in earlier if listed != name), name]
    entry = {"date": day, "at": moment.isoformat(timespec="seconds"), "operator": who, "files": files}
    # What the same operator's earlier installs of the day left unchanged still is, until that file is really
    # replaced. The key is written only when it names a file, so an entry of real installs reads as it always did.
    noted = _known_files(previous.get("unchanged")) if same else []
    left = [listed for listed in noted if listed in earlier and listed != name]
    unchanged = left if changed else [*left, name]
    if unchanged:
        entry["unchanged"] = unchanged
    entries[kind] = entry
    try:
        write_json(directory / LEDGER_NAME, entries)
    except RecursionError:
        # The reader follows nesting deeper than the writer does, so a hand edit can be read and still not go
        # back. The calibration is live by now and must have its entry: what this store could have written
        # always can be written, so that much is kept and the rest given up.
        logger.warning("The calibration ledger is nested too deep to write back whole; only its entries are kept")
        write_json(directory / LEDGER_NAME, _shown(entries))
    return entry


def _archived_order(path: Path, name: str) -> tuple[str, str, int, bool, str]:
    """Where an archived copy of ``name`` falls in time: by day, by stamp, by its turn within one second, and
    within one install the copy it kept as replaced before the copy it installed."""
    stamp, _, turn = path.name.partition("_")[0].partition("-")
    # A name without a counter is the first of its second. The file name last, so the order is total even
    # among copies someone dropped in by hand.
    return (
        path.parent.name,
        stamp,
        int(turn) if turn.isdecimal() else 1,
        not path.name.endswith(f"_replaced_{name}"),
        path.name,
    )


def _newest_archived(directory: Path, name: str) -> bytes | None:
    """The content of the most recent archived copy of ``name``, or None when there is none to read."""
    try:
        copies = (directory / HISTORY_DIR).glob(f"*/*_{name}")
        newest = max(copies, key=lambda path: _archived_order(path, name), default=None)
        return None if newest is None else newest.read_bytes()
    except OSError:
        # History that cannot be read vouches for nothing.
        return None


def _free_prefix(day: Path, stamp: str, name: str) -> str:
    """``stamp``, or ``stamp`` with a counter, under which the archive holds no copy of ``name`` that day."""
    prefix, turn = stamp, 1
    # Two installs within one second share a stamp, and the later one must not overwrite the earlier one's
    # copies: nothing else holds them.
    while any(os.path.exists(day / f"{prefix}{middle}{name}") for middle in ("_", "_replaced_")):
        turn += 1
        prefix = f"{stamp}-{turn}"
    return prefix


def _keep_replaced(directory: Path, name: str, destination: Path) -> None:
    """Copy the installed ``name`` to ``destination`` before it is replaced, unless the archive already holds
    exactly that content as its newest copy (the usual case: this store installed it)."""
    try:
        current = (directory / name).read_bytes()
    except OSError:
        # Nothing installed yet, or nothing readable to keep.
        return
    if current != _newest_archived(directory, name):
        # The archived copy written next syncs the directory entry.
        _write_kept(destination, current)


def _write_kept(destination: Path, content: bytes) -> None:
    """Write a kept copy's bytes, synced like every other write here: once the live file is gone nothing else
    holds this content. Created, never overwritten: an existing copy is somebody's only one too."""
    with open(destination, "xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


@contextmanager
def holding(directory: Path) -> Iterator[None]:
    """Hold a station's calibration directory against every install while something other than an install
    moves, removes or rewrites its files: an install in between would archive or replace half of that."""
    with _exclusive(Path(directory)):
        yield


def keep_copy(directory: Path, name: str, now: datetime | None = None) -> Path | None:
    """Keep the installed ``name`` in the history, as an install keeps the file it replaces, before something
    other than an install removes or rewrites it. Answers with the copy written; None when the history
    already holds exactly this content as its newest copy.

    Unlike an install, which replaces a file it cannot read all the same, this raises ``OSError`` for a file
    that cannot be read or kept: its caller is about to remove it. The caller holds the directory (``holding``).
    """
    # Only the station's own file names are ever joined to the directory.
    if name not in CALIBRATION_FILES:
        raise StationStoreError("that is not a calibration file a station keeps")
    directory = Path(directory)
    current = (directory / name).read_bytes()
    if current == _newest_archived(directory, name):
        return None
    moment = now or datetime.now().astimezone()
    day = directory / HISTORY_DIR / moment.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    destination = day / f"{_free_prefix(day, moment.strftime('%H%M%S'), name)}_replaced_{name}"
    _write_kept(destination, current)
    # Nothing is written after it here, so the copy's own directory entry is synced now.
    fsync_dir(day)
    return destination


def _made_at(content: bytes) -> str | None:
    """When a calibration file says it was made, carried on only when it is a date and time, and then in the
    one form this store writes dates in. The key may hold anything in a file placed by hand, and what is
    carried is copied into every later file and session: the date as read, never the text as written, which
    may be a date followed by any length of digits."""
    try:
        return datetime.fromisoformat(json.loads(content).get("calibrated_at")).isoformat()
    except (ValueError, TypeError, AttributeError, RecursionError):
        # No JSON object, no such key, or nothing that reads as a time.
        return None


def _superseded(directory: Path, name: str) -> dict[str, Any] | None:
    """The installed ``name`` as the file that replaces it names it: the hash of its bytes and, where it
    says, when it was made. None when nothing is installed. A file that is there and cannot be read is
    replaced all the same, and is named with no hash: that something was replaced is still said."""
    path = directory / name
    if not os.path.lexists(path):
        return None
    try:
        current = path.read_bytes()
    except OSError:
        return {"sha256": None, "calibrated_at": None}
    return {"sha256": hashlib.sha256(current).hexdigest(), "calibrated_at": _made_at(current)}


def _is_installed(directory: Path, name: str, record: dict[str, Any]) -> bool:
    """Whether the installed ``name`` is an install of ``record``: the same content with only what an
    install adds beside it. A copy placed by hand without that is not one."""
    try:
        current = json.loads((directory / name).read_bytes())
    except (OSError, ValueError, RecursionError):
        return False
    if not isinstance(current, dict):
        return False
    statement = current.get(provenance.PROVENANCE_KEY)
    installed = isinstance(statement, dict) and "validity" in statement
    return installed and provenance.without_validity(current) == record


def install(
    directory: Path,
    name: str,
    record: dict[str, Any],
    *,
    kind: str,
    operator: str,
    now: datetime | None = None,
    archive: bool = True,
) -> dict[str, Any]:
    """Install ``record`` as the station's calibration file ``name`` and return its ledger entry.

    ``kind`` groups the files of one calibration in the ledger. With ``archive`` a dated copy is kept under
    ``history`` so an earlier calibration can be recovered, and so is the file being replaced when the archive
    does not already hold it. ``StationStoreError`` for a name, kind or record that is not acceptable.

    The file written is ``record`` with what only an install knows added (``provenance.with_validity``): the
    moment it became the station's calibration and the file it replaced. ``record`` itself is not changed;
    ``provenance.without_validity`` of the file's content is the record again. Installing the record that is
    already installed writes no file and only notes the ledger, where the entry names the file as unchanged.
    ``StationStoreError`` (``INSTALL_HELD``), with nothing written, while a move of lens files is not finished.
    """
    _checked_target(name, kind)
    # Any other value would be written as valid JSON that no reader of a calibration file accepts.
    if not isinstance(record, dict):
        raise StationStoreError(f"{name} must hold a JSON object")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # The page and the command line both install here. What the archive and the ledger hold is read and
    # then added to, so one install finishes before the next begins.
    with _exclusive(directory):
        _refuse_standing_move(directory)
        return _install_held(directory, name, record, kind, operator, now, archive)


def _checked_target(name: str, kind: str) -> None:
    """Refuse a file name or a ledger kind an install may not take, before anything is touched."""
    # Reachable from a web route: only the station's own file names are ever joined to the directory, and
    # what was sent is not echoed back.
    if name not in CALIBRATION_FILES:
        raise StationStoreError("that is not a calibration file a station keeps")
    # The kind becomes a key of the ledger, which arbitrary text from a request must not be able to grow.
    if not isinstance(kind, str) or _KIND.fullmatch(kind) is None:
        raise StationStoreError("a calibration kind is a short lower-case name")


def _refuse_standing_move(directory: Path) -> None:
    """Refuse an install while a move of lens files is not finished; the caller holds the directory."""
    # Asked once the directory is held: a move holds it from before its note is written until it is whole,
    # so a note seen here is one a stopped backend left, and only a backend start ends that move.
    if os.path.lexists(directory / ROLE_CHANGE_JOURNAL):
        raise StationStoreError(INSTALL_HELD)


def _install_held(
    directory: Path,
    name: str,
    record: dict[str, Any],
    kind: str,
    operator: str,
    now: datetime | None,
    archive: bool,
) -> dict[str, Any]:
    """Install ``record`` as ``name`` and note the ledger; the caller holds the directory and has found no
    move of lens files standing."""
    # One moment stamps the archive and the ledger alike. It is local time: a station's "today" is its
    # own day. With none given it is read once the directory is held, so an install that waited its turn
    # is not archived as earlier than the one ahead of it. A caller's moment is used as given: one taken
    # before the wait (several files stamped alike) can precede an install that went in meanwhile.
    moment = now or datetime.now().astimezone()
    # The record that is already installed stays as it is: sessions hold the file's hash, and a file that
    # superseded its own earlier install would say the calibration changed when it did not. Who installed
    # it again, and when, is the ledger's to say.
    if _is_installed(directory, name, record):
        return _note(directory, kind, name, operator, moment, changed=False)
    # Stated before either copy is written, so the archive and the live file say the same.
    record = provenance.with_validity(
        record, valid_from=moment.isoformat(timespec="seconds"), supersedes=_superseded(directory, name)
    )
    if archive:
        day = directory / HISTORY_DIR / moment.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        # One prefix for the copy kept and the copy installed, so the two of one install stay together.
        prefix = _free_prefix(day, moment.strftime("%H%M%S"), name)
        # A file this store did not archive (placed by hand, or by another tool) would be lost here.
        _keep_replaced(directory, name, day / f"{prefix}_replaced_{name}")
        # Archived before it goes live, so a calibration in use has a copy that outlasts its replacement.
        write_json(day / f"{prefix}_{name}", record)
    # Replaced by one rename, so a recorder copying the calibration never reads half a file.
    write_json(directory / name, record)
    return _note(directory, kind, name, operator, moment)


def _installed_record(directory: Path, name: str) -> dict[str, Any] | None:
    """The installed ``name`` as the record it was installed from, without what the install added; None when
    no such file is installed or it cannot be read as a JSON object."""
    try:
        current = json.loads((directory / name).read_bytes())
    except (OSError, ValueError, RecursionError):
        return None
    return provenance.without_validity(current) if isinstance(current, dict) else None


def install_changed(
    directory: Path,
    name: str,
    change: Callable[[dict[str, Any] | None], dict[str, Any]],
    *,
    kind: str,
    operator: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Install as ``name`` what ``change`` makes of the record installed now, and return the ledger entry.

    For a file that several installs each change a part of. ``change`` is handed the installed record without
    what its install added (None when there is none that can be read) and answers the record to install,
    while the directory is held: two installs cannot each write back what the other had not yet added.
    ``change`` may read the directory's other files, and refuses with ``StationStoreError``, with nothing
    written. Everything else is as ``install`` does it, the archive of the file replaced included.
    """
    _checked_target(name, kind)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with _exclusive(directory):
        _refuse_standing_move(directory)
        record = change(_installed_record(directory, name))
        # Held to the same rule as a record handed to ``install``.
        if not isinstance(record, dict):
            raise StationStoreError(f"{name} must hold a JSON object")
        return _install_held(directory, name, record, kind, operator, now, True)


def _headline(name: str, record: dict[str, Any]) -> dict[str, int | float]:
    """The one number that says how good a calibration is, under the name its record gives it."""
    # Each kind of file measures itself differently: a solve's error, a board's apparent wander, a sample count.
    if name in _INTRINSICS_FILES:
        key, value = "rms_calibrate_camera", record.get("rms_calibrate_camera")
    elif name == HEAD_EXTRINSICS:
        # Several methods are solved and compared; the one the solver chose is the one in use.
        methods, best = record.get("methods"), record.get("best_method")
        chosen = methods.get(best) if isinstance(methods, dict) and isinstance(best, str) else None
        key = "board_position_std_norm_m"
        value = chosen.get(key) if isinstance(chosen, dict) else None
    else:
        key, value = "n_samples", record.get("n_samples")
    number = _number(value)
    return {} if number is None else {key: number}


def _described(path: Path) -> dict[str, Any]:
    """One calibration file for a page: whether it is there and readable, when it was made, how good it is."""
    # os.path swallows every error, where Path.exists raises on a directory it may not search.
    if not os.path.exists(path):
        return {"name": path.name, "present": False}
    try:
        record = read_json_object(path)
        modified = path.stat().st_mtime
    except (CalibrationFileError, OSError):
        # There but unusable is something a page shows about one file, not a failure of the whole listing.
        return {"name": path.name, "present": True, "readable": False}
    # What the file says may have been typed into it by hand, so it is shown only as one printable line. A
    # file that does not say when it was made was at least made no later than it was last written.
    stated = _one_line(record.get("calibrated_at"))
    written = datetime.fromtimestamp(modified).astimezone().isoformat(timespec="seconds")
    return {
        "name": path.name,
        "present": True,
        "readable": True,
        "calibrated_at": stated or written,
        **_headline(path.name, record),
    }


def installed(directory: Path) -> list[dict[str, Any]]:
    """The state of every calibration file a station keeps, in a fixed order; a bad file is listed, not raised."""
    return [_described(Path(directory) / name) for name in CALIBRATION_FILES]


def done_today(directory: Path, kind: str, today: date) -> bool:
    """Whether the ledger says a calibration of ``kind`` was installed on the day ``today``. A note of
    installs that all found their record already installed is not one: nothing was calibrated."""
    # Only a well-formed entry counts: the ledger may have been edited by hand.
    entry = ledger(directory).get(kind)
    if not isinstance(entry, dict) or entry.get("date") != today.strftime("%Y-%m-%d"):
        return False
    return not entry["files"] or set(entry.get("unchanged", ())) != set(entry["files"])
