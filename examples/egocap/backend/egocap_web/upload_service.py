# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The uploader: sends every settled take to the station's remote storage, on a thread of its own.

It lives for as long as the backend does, so uploading carries on after the page is closed. One worker thread
does all the work off the event loop: it reads which batches may be sent (``upload_plan.sends_now``: one that
has ended, and the one this station's recorder has open, whose settled takes go between takes), runs the
connection test when asked, and sends what waits, oldest batch first. A batch is called complete at the
storage only once it has ended. It reads recordings and never writes into one; what it sent is noted in its
own ledger (upload_ledger.py). A batch an operator holds back (upload_hold.py) is listed and never sent until
it is released.

Recording always comes first. The event loop tells the worker whether a take is being recorded
(:meth:`UploadService.observe`), and the worker asks before every file and every part: while a take is being
recorded it finishes what is in flight and starts nothing new. Its threads run at a lower priority, and what it
sends is held to the station's speed limit.

Nothing is sent until the connection test has passed with the settings and the key in force. A refusal that
needs someone to act (a key the storage does not know, a folder that may not be written to) stops the uploader
at once and holds it until that is done: a wrong key is tried once, never in a loop. A failure that trying
again can cure is tried again a few times, and then uploading stops. A stop whose cause passes by itself (no
network, a storage that is busy or down for now) is lifted by the worker on a slow timer while Upload
automatically is on; every other stop stays until someone presses Retry now.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import random
import secrets
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from egocap.analytics.day_report import KEPT
from egocap.recording.episode_layout import BEAT_WATCH_SECONDS, MANIFEST_DIR, ROUTE_ATTR

from . import upload_client as client
from . import upload_status as status
from . import upload_text as text
from .alignment_state import left_unaligned, next_try, read_failure, refused_marker
from .upload_check import PART_BYTES, UNUSABLE, ConnectionTest, TestOutcome, refused_settings
from .upload_hold import BatchHolds
from .upload_keychain import KEYCHAIN as IN_KEYCHAIN
from .upload_keychain import MEMORY, OLD_ITEM, AccessKey, KeychainFailed, KeyOfAnother, KeyStore
from .upload_ledger import ALIGNED, SECTIONS, SENT_TO, TAKES, TASK, UPLOADED, Ledger, part_way, sent_there
from .upload_plan import (
    ALIGNED_GROUP_NAMES,
    FOLDER_OF_OUTCOME,
    MISSING,
    MOCK,
    ODD,
    PENDING,
    PRACTICE,
    UNLISTED,
    BatchPlan,
    EndedBatches,
    PlannedTake,
    aligned_copy,
    group_files,
    has_control_character,
    is_plain_name,
    place_under,
    plan_batch,
    recorder_group_names,
    sends_now,
    session_paths,
    take_files,
    why_held,
)
from .upload_settings import ALIGNED as ALIGNED_FOLDER
from .upload_settings import SettingsRefused, SettingsStore, UploadSettings, parse_settings
from .upload_state import StateStore
from .upload_unavailable import (
    HOLD_NOT_CLEARED,
    HOLD_NOT_NOTED,
    KEY_NOT_ACCEPTED,
    KEYCHAIN_FAILED,
    NO_KEY,
    NO_SETTINGS,
    NO_SUCH_BATCH,
    NOT_READY,
    UploadRefused,
)

try:
    import resource
except ImportError:  # Windows has no such module; an import that failed here would leave the station no upload
    resource = None  # type: ignore[assignment]

logger = logging.getLogger("isaaccapture.egocap.upload_service")

#: Where each take's list of files goes inside its folder, apart from the takes themselves. No task's folder
#: can have this name: a task's segment never begins with a dot (``upload_plan.task_segment``).
RECORDS_AREA = ".upload-records"
#: How a batch's own record is named there, after the batch's name. It lies directly in the area, where no
#: take's record does: a take's is named after its task and directory, so always inside a folder there.
BATCH_RECORD_SUFFIX = ".batch.json"
#: What marks a batch's own record as one, with the version of its form.
BATCH_RECORD_MARK = "egocap_batch_complete"
_MEGABYTE = 1024 * 1024
#: How often the worker looks for batches that ended when nothing tells it to.
_LOOK_SECONDS = 5.0
#: How often one look reads the batches again for holds and releases that landed while it read.
_LOOKS_AT_MOST = 3
#: How much of a large file is read at a time for its digest.
_DIGEST_BLOCK = 8 * _MEGABYTE
#: How often progress within one take is written to the ledger.
_PROGRESS_SAVE_SECONDS = 2.0
#: How much lower than the backend's own the worker's threads are scheduled.
_NICENESS = 10
#: How often a wait for the storage looks up to see whether the uploader must stop.
_STEP_SECONDS = 0.1
#: How long closing waits for the worker. It stops within a step of a request it is waiting for; this bounds
#: what it does in between (a file it is reading, a test's request to a storage that stopped answering).
_CLOSE_SECONDS = 2.0
#: How often a keychain that could not be reached is asked again to remove the item an earlier key left in it:
#: seldom enough that a locked keychain does not ask the person at the screen over and over.
_LEFT_KEY_SECONDS = 60.0

#: How long after a stop whose cause passes by itself uploading is first tried again without anyone asking,
#: and the longest such wait: each stop in a row doubles the wait up to it.
_COME_BACK_SECONDS = 5 * 60.0
_COME_BACK_CAP_SECONDS = 30 * 60.0
#: The least share of that wait a station really waits. Each picks its own between this and the whole, so
#: that stations that lost the same network do not all come back in the same second.
_COME_BACK_SPREAD = 0.75
#: Past this many stops in a row the wait is the longest one whatever the count.
_COME_BACK_DOUBLINGS = 16

# Why an upload stopped for a reason of this computer's own, beside the storage's kinds.
DISK, RECORD, KEYCHAIN = "disk", "record", "keychain"
#: What a row counts the takes under that were set aside at their send (see :meth:`UploadService._set_aside`).
ASIDE = "aside"
#: The failures that are one take's own when they come while its files are sent, with the reason the log
#: gives: a file of it that cannot be read or changes while it is read, and files that keep arriving damaged.
_ASIDE_REASONS = {DISK: "a file that could not be read", client.DAMAGED: "files that kept arriving damaged"}
#: How many different takes may fail so one after the other, with nothing sent between them, before the
#: cause is taken to be this computer's disk or the storage, and uploading stops as it would for either.
_ASIDE_IN_A_ROW = 3
# Seconds slept before each further reading of a listing that differs from what was sent, which a storage
# can serve out of date for a moment after a write. Reads that fail in transport wait their own backoff too.
_RECHECK_SECONDS = (0.5, 2.0)
#: A key the storage will not take: not tried again, by a test either, until another key is entered.
_KEY_KINDS = frozenset({client.KEY_UNKNOWN, client.KEY_EXPIRED})


#: For :meth:`UploadService.observe`: leave what was last told about the capture's source as it was.
_AS_IT_WAS: Any = object()


def upload_word(state: str, at: str | None = None) -> str:
    """The word the day's report shows for a take's upload state, with the time of day when it was uploaded."""
    word = text.UPLOAD_WORDS[state]
    return f"{word} {text.clock(at)}".strip() if state == "uploaded" else word


class _Stopped(Exception):
    """The run was told to stop: paused, a key or setting changed, or the backend is closing."""


class _LocalFailure(Exception):
    """Something on this computer failed: a recording could not be read (``DISK``), or the ledger could not be
    written (``RECORD``)."""

    def __init__(self, kind: str) -> None:
        """Keep the kind; what the system said goes to the log where it happened."""
        super().__init__(kind)
        self.kind = kind


def object_name(*parts: str) -> str:
    """The name of one object at the storage, made here and nowhere else: its parts joined by ``/``.

    Every piece of it is a plain relative name. One that is empty (which a leading ``/`` makes), ``.`` or
    ``..``, or that holds a control character, is refused, so no object is ever named after an absolute path
    of this computer, after a place outside the folder it belongs to, or with an escape or a line end in its
    name, whatever a recording's own files say.
    """
    name = "/".join(parts)
    if any(piece in ("", ".", "..") or has_control_character(piece) for piece in name.split("/")):
        logger.error("an object whose name is not a plain relative one was not sent")
        raise _LocalFailure(DISK)
    return name


@dataclass(frozen=True)
class _Tree:
    """One directory to send: a take, or a take's time-aligned copy."""

    session_id: str
    section: str
    #: Which of the destination's folders it goes to, and the take's directory relative to the recording
    #: output, which the ledger knows it by.
    folder: str
    location: str
    directory: Path
    episode_id: str
    #: What became of the take: ``kept``, ``flagged`` or ``quarantined``.
    outcome: str
    #: The segment its task files it under, and how many label corrections of its batch had been reported
    #: when that task was read: after another, the task may be a different one.
    task: str
    labels: int = 0

    @property
    def place(self) -> str:
        """Its name under its destination folder: its task, then its directory."""
        return place_under(self.task, self.location)


@dataclass(frozen=True)
class _Aside:
    """A take or copy that was set aside at its send: why, how often, and when it is tried again."""

    kind: str
    tries: int
    #: On the worker's clock; a press of Upload now after ``press`` tries it at once.
    again: float
    press: int


def _aside_wait(tries: int) -> float:
    """How long a take set aside for the ``tries``-th time waits for its next try: minutes, doubled each
    time up to the longest wait a stop has, so a take that stays unreadable costs a few reads an hour."""
    return min(_COME_BACK_CAP_SECONDS, _COME_BACK_SECONDS * 2.0 ** min(tries - 1, _COME_BACK_DOUBLINGS))


@dataclass
class _Batch:
    """A batch as the last look found it: its plan, whether it has ended, and what of it waits."""

    plan: BatchPlan
    ended: bool | None
    trees: list[_Tree]
    waiting: list[_Tree]
    row: status.BatchRow
    #: Whether takes of it are at this destination while a file beside them was never sent there.
    files_owed: bool = False


def _backoff(attempt: int) -> float:
    """How long to wait before try ``attempt + 1``: longer each time, and never the same twice, so that
    stations do not all come back at the same moment."""
    return min(60.0, 2.0**attempt) * random.uniform(0.5, 1.0)


def _come_back_after(stops: int) -> float:
    """How many seconds after stop number ``stops`` in a row uploading is tried again by itself: minutes,
    longer after each stop up to the cap, and spread so that stations do not come back together."""
    whole = min(_COME_BACK_CAP_SECONDS, _COME_BACK_SECONDS * 2.0 ** min(stops - 1, _COME_BACK_DOUBLINGS))
    return whole * random.uniform(_COME_BACK_SPREAD, 1.0)


def _lower_priority() -> None:
    """Schedule the calling thread below the rest of the backend, where the system can do that for one thread.

    Linux gives each thread a niceness of its own; elsewhere the call would lower the whole process, recorder
    included, so it is not made.
    """
    if sys.platform.startswith("linux"):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), _NICENESS)
        except OSError:
            logger.debug("the upload thread's priority could not be lowered")


def _no_core_dumps() -> None:
    """Keep this process from writing a core file from now on: a core file would hold the key in memory.
    Where the system has no such limit to set (Windows), nothing is done."""
    if resource is None:
        logger.debug("this system has no core file limit to switch off")
        return
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    except (OSError, ValueError):
        logger.debug("core files could not be switched off")


def _now() -> str:
    """This moment as it is stored: local time with its offset, to the second."""
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _left_unaligned(take: PlannedTake) -> bool:
    """Whether a kept take is sent without a time-aligned copy because the aligner failed on it or refused
    it, by the aligner's own files beside the take's group. Read-only; a folder that cannot be read says
    nothing."""
    try:
        return take.outcome == KEPT and left_unaligned(take.directory)
    except OSError:
        return False


#: What :meth:`UploadService._still_open` answers for a batch that is not complete: by what the ledger, the
#: plan and what was looked at say, or by a question that only the disk answers, which may change unseen.
_OPEN, _OPEN_ON_DISK = "open", "open on disk"


def _counts_as_listed(section: str, location: str, entry: dict[str, Any], here: str) -> bool:
    """Whether a ledger record of an uploaded take or copy is one a batch's record may be made from: sent to
    the destination whose digest is ``here``, under a location of plain names inside a group, and for a take
    with its outcome and episode as text. The ledger is a file's word: any other shape counts for nothing."""
    plain = "/" in location and all(is_plain_name(piece) for piece in location.split("/"))
    # No task is a take sent before takes were filed by task; any other must be one segment.
    filed = entry.get(TASK) is None or is_plain_name(entry.get(TASK))
    if not plain or not filed or entry.get(SENT_TO) != here:
        return False
    if section == ALIGNED:
        return True
    outcome, episode = entry.get("outcome"), entry.get("episode_id")
    return isinstance(outcome, str) and outcome in FOLDER_OF_OUTCOME and isinstance(episode, str)


def _copy_on_disk(root: Path, location: str) -> bool:
    """Whether the time-aligned copy of the take at ``location`` under the recording output ``root`` is on
    this computer, by the same rule as :func:`upload_plan.aligned_copy`, asked of the place alone: also of a
    take whose own data is gone."""
    take = root / location
    copy = take.parent.with_name(f"{take.parent.name}_aligned") / take.name
    return copy.is_dir() and not copy.is_symlink() and not copy.parent.is_symlink()


def _vouched(entry: dict[str, Any]) -> dict[str, Any]:
    """What a batch's record says of one uploaded take or copy, from its ledger entry: how many files and
    bytes, and the digest of its own record at the storage, which a reader can hold that record against."""
    return {"files": entry.get("files"), "bytes": entry.get("bytes"), "record_sha256": entry.get("sha256")}


def _tally(words: Iterable[str]) -> dict[str, int]:
    """How often each word occurs."""
    counts: dict[str, int] = {}
    for word in words:
        counts[word] = counts.get(word, 0) + 1
    return counts


def _without_copy(take: PlannedTake) -> bool:
    """Whether a kept take has no time-aligned copy and no failure or refusal recorded for it: one that was
    simply never aligned. Read-only; a folder that cannot be read says nothing."""
    try:
        return take.outcome == KEPT and aligned_copy(take) is None and not left_unaligned(take.directory)
    except OSError:
        return False


class UploadService:
    """The station's uploader. Commands may be called from any thread and return at once; the worker thread
    does everything that reads a recording or talks to the storage."""

    def __init__(
        self,
        output_root: Path,
        settings: SettingsStore,
        keys: KeyStore | None = None,
        *,
        watch_seconds: float = BEAT_WATCH_SECONDS,
        look_seconds: float = _LOOK_SECONDS,
        backoff: Callable[[int], float] = _backoff,
        megabyte: int = _MEGABYTE,
        come_back: Callable[[int], float] = _come_back_after,
        clock: Callable[[], float] = time.monotonic,
        auto_align: Callable[[], bool] | None = None,
        timing_evidence: Callable[[Path], bool | None] | None = None,
    ) -> None:
        """``output_root`` is the recording output. ``megabyte`` is what the settings' megabytes are counted
        in, which a test makes small so that a small file is sent in parts. ``come_back`` is how long after a
        stop uploading is tried again by itself, and ``clock`` the clock that wait is measured on.
        ``auto_align`` reads whether the station time-aligns its takes by itself (None on a station that aligns
        nothing), asked on the worker's thread. ``timing_evidence`` reads whether a take's data carries the
        timing the aligner goes by, without which it makes no copy of the take; None takes every take to."""
        self._root = output_root
        self._auto_align = auto_align
        self._timing_evidence = timing_evidence
        #: What ``timing_evidence`` said of a take's directory: frozen with the take, so asked once.
        self._evidence: dict[Path, bool] = {}
        #: Whether copies are uploaded and the station aligns by itself, as the worker last read it.
        self._aligning = False
        self._settings_store = settings
        self._state = StateStore(settings)
        self._keys = keys if keys is not None else KeyStore()
        self._ledger = Ledger(output_root)
        self._holds = BatchHolds(output_root)
        self._ended = EndedBatches(watch_seconds)
        self._look_seconds = look_seconds
        self._backoff = backoff
        self._megabyte = megabyte
        self._come_back_after = come_back
        self._clock = clock
        #: How many stops whose cause passes by itself came one after the other with nothing sent between.
        self._stops_in_a_row = 0
        # Guards everything below that both the worker and a command touch.
        self._guard = threading.RLock()
        # Held across every change to where the key is kept together with its record, so that a key entered
        # on the page and the worker's own tidying of the keychain never cross.
        self._key_lock = threading.RLock()
        #: The requests that were started and have not come in yet, each by the event set when it has.
        self._flying: set[threading.Event] = set()
        self._left_key_seconds = _LEFT_KEY_SECONDS
        self._left_key_asked = float("-inf")
        #: Whether the keychain may hold a key under upload's name that the station has no record of: so at
        #: every start, until a keychain was asked and holds none (a state file lost or put back does that).
        self._unrecorded_possible = True
        #: Whether the worker is waiting for the storage to answer a request of an earlier run.
        self._settling = False
        #: Takes and copies found to hold a file that is not sent as it is, by section and location.
        self._odd: dict[tuple[str, str], bool] = {}
        #: Raised wherever ``_odd`` is written: what was worked out from it still holds while it is the same.
        self._odd_changes = 0
        #: The held takes and copies this run has already named in the log.
        self._held_logged: set[Path] = set()
        self._wake = threading.Event()
        self._closing = threading.Event()
        #: Raised by every command that makes what the worker is doing out of date.
        self._epoch = 0
        self._recording = False
        #: How many takes of the open session the recorder said still wait for their verdict.
        self._checking = 0
        self._mock_capture: bool | None = None
        #: Whether the recorder says the batch being recorded is a practice batch.
        self._practice = False
        #: Raised by every hold and release, so that a look they landed in does not put an older answer back.
        self._hold_changes = 0
        # One hold or release at a time, from the change on disk to the row that says it, so that two of them
        # never leave the row of the earlier one. Taken before the guard, and held across the disk, which the
        # guard never is.
        self._hold_commands = threading.Lock()
        #: Whether the last look gave up, so that what is listed is older than a hold or a release. The worker's.
        self._look_given_up = False
        #: Whether a hold could not be looked at when the batches were last read.
        self._holds_unreadable = False
        #: The held batches whose own files could not be sent, and when each is tried again, on the worker's
        #: clock: a failure there must neither stop the batches behind it nor be tried in a tight loop.
        self._files_again: dict[str, float] = {}
        self._open_session: str | None = None
        #: The sessions this recorder had open in this run, also once it let go of them: one a batch.
        self._opened_here: set[str] = set()
        self._settings: UploadSettings | None = None
        self._settings_problem: str | None = None
        self._batches: list[_Batch] = []
        #: Each batch's own record as it was last worked out, with what that was worked out from.
        self._records: dict[str, tuple[BatchPlan, tuple[Any, ...], Any]] = {}
        self._older_uploaded = 0
        self._plans: dict[str, tuple[int, int, BatchPlan]] = {}
        #: How often a label correction was reported for each batch in this run (:meth:`takes_changed`).
        self._labels: dict[str, int] = {}
        #: The count above at each take's own last correction, by batch and location.
        self._corrected: dict[tuple[str, str], int] = {}
        #: The takes and copies set aside at their send, by section and location. In memory only: a restart
        #: tries each again. The worker's, read by the report.
        self._aside: dict[tuple[str, str], _Aside] = {}
        #: The takes newly set aside one after the other with nothing sent between them, by location, with
        #: when on the worker's clock: a take and its copy are one, whatever each failed with.
        self._aside_row: dict[str, float] = {}
        #: Whether the failure being raised is the last of such a row, for the stop's own words.
        self._several = False
        #: How often Upload now was pressed: a press tries at once what was set aside before it.
        self._presses = 0
        #: That count as the last look read it: a press since is not in the list the look made.
        self._looked_presses = 0
        self._sizes: dict[tuple[str, str], int] = {}
        self._look_again: float | None = None
        #: The session the recorder had open when the batches were last looked at.
        self._looked_open: str | None = None
        self._requested = False
        # How long an Upload now stays wanted while some batch's end is not known yet, so that a press made
        # right after a batch ended is not lost to the watch time; and when the last press runs out.
        self._settle_seconds = 4 * watch_seconds + 2 * look_seconds
        self._requested_until = 0.0
        self._test_wanted = False
        self._testing: list[dict[str, Any]] | None = None
        self._running: str | None = None
        self._retry: dict[str, Any] | None = None
        self._stopped: dict[str, Any] | None = None
        self._thread: threading.Thread | None = None
        self._parts_at_once = 1
        #: Which folder the take being sent goes to, for a refusal that names none itself.
        self._sending_folder: str | None = None
        self._load_settings()

    # --- what the event loop tells the worker ----------------------------------------------------------------

    def observe(
        self,
        *,
        recording: bool,
        open_session: str | None,
        mock_capture: Any = _AS_IT_WAS,
        practice: Any = _AS_IT_WAS,
        checking: Any = _AS_IT_WAS,
    ) -> None:
        """Note whether a take is being recorded and which session the recorder has open.

        Called from the event loop a few times a second with the same fact the calibration tools go by. The
        worker reads it before every file and every part. ``mock_capture`` is whether the capture side says it
        serves its mock (None while that is not known), which the page is told, ``practice`` whether the
        batch being recorded is a practice batch, and ``checking`` how many takes of the open session still
        wait for their verdict; left out, each stays as it was.
        """
        with self._guard:
            changed = open_session != self._open_session or (self._recording and not recording)
            if checking is not _AS_IT_WAS:
                # Fewer than before: a take's verdict is in, and it may be one to send now.
                changed = changed or checking < self._checking
                self._checking = checking
            self._recording, self._open_session = recording, open_session
            if open_session is not None:
                self._opened_here.add(open_session)
            if mock_capture is not _AS_IT_WAS:
                self._mock_capture = mock_capture
            if practice is not _AS_IT_WAS:
                self._practice = bool(practice)
        if changed:
            # A batch that ended, a take that ended, or one whose verdict is in: there may be something to do.
            self._wake.set()

    def take_asked_for(self) -> None:
        """Note at once that a take is coming, so that no new file or part is started for it: called from
        the event loop where the other work in the background is told. What is in flight finishes. The next
        :meth:`observe` says what the recorder says by then."""
        with self._guard:
            self._recording = True

    # --- commands --------------------------------------------------------------------------------------------

    def _invalidate(self) -> None:
        """Make what the worker is doing out of date and have it look again. A test that is running is over
        from this moment, for the page too: the answer to a command describes what the command made."""
        with self._guard:
            self._epoch += 1
            self._testing = None
        self._wake.set()

    def _drop_wish(self) -> None:
        """Forget an Upload now that was pressed. A press asks for what waits to go with the key, the settings
        and the test of that moment; it never carries over to another key, other settings or a later test."""
        with self._guard:
            self._requested = False

    def _load_settings(self) -> None:
        """Read the station's settings again; a refusal is kept as its code and no settings."""
        # Under the lock a save holds while it writes the file: a read that began before a save must not put
        # the older settings back over the saved ones, or a key entered for the saved ones would be taken for
        # a key of another server and forgotten.
        with self._key_lock:
            try:
                loaded, problem = self._settings_store.load(), None
            except SettingsRefused as refused:
                loaded, problem = None, refused.code
            with self._guard:
                self._settings, self._settings_problem = loaded, problem

    def save_settings(self, raw: Any, saved_by: str, *, merge: bool) -> None:
        """Save where recordings go. ``merge`` keeps every saved value that ``raw`` does not name.

        Raises ``SettingsInvalid`` for a value that is not acceptable and ``SettingsRefused`` when the settings
        may not be kept where they are. A key is kept for the storage it was entered for: when the address, its
        certificate authority or the proxy changes, the key is forgotten first, and the change is refused
        (``KEYCHAIN_FAILED``) if the keychain cannot be reached or will not let go of it. With no settings
        that can be read to compare with, nobody can say the storage is the same one, so the key goes too; the
        settings are then saved even if the keychain cannot be reached, and the key is noted as one that may
        be left there, to be removed as soon as it can be: a station is never left with no way to be set up.
        """
        self._settings_store.check_location()
        with self._guard:
            old = self._settings
        # With the station's random value, so that its digests can be held against the recorded ones.
        new = replace(parse_settings(raw, old if merge else None), salt=self._settings_store.salt())
        with self._key_lock:
            record = self._state.read()["key"]
            dropped = record is not None and (old is None or record["server"] != new.server_digest())
            left = self._let_go_of_key(record, must=old is not None) if dropped else {}
            saved = self._settings_store.save(new, saved_by)

            def apply(state: dict[str, Any]) -> None:
                """A new revision: the last test no longer speaks for it, and nothing holds it yet."""
                state["hold"] = None
                if dropped:
                    state.update(
                        key=None, key_gone={"why": "address_changed", "at": _now(), "by": saved_by}, **left
                    )

            self._state.change(apply)
        with self._guard:
            self._settings, self._settings_problem = saved, None
        self._lift_stop()
        self._drop_wish()
        self._invalidate()

    def _let_go_of_key(self, record: dict[str, Any] | None, *, must: bool) -> dict[str, Any]:
        """Remove the station's key from where it is kept; returns what the state is to say about an item
        that may be left in a keychain that could not be asked (see :meth:`_left_after`). The caller holds the
        key lock.

        ``record`` is the key's record. With ``must``, a key the record says is in a keychain is either
        removed there or the command is refused (``KEYCHAIN_FAILED``) with nothing changed: a key that may
        still be in a keychain is never said to be gone. Without it the key is let go of all the same, and
        what may be left is said.
        """
        in_keychain = record is not None and record["where"] == IN_KEYCHAIN
        # Under the name the record itself gives: the directory's present name for its item may be another.
        item = record["item"] if record is not None else self._settings_store.item_name()
        gone = self._keys.remove_item(item)
        if must and in_keychain and gone is not True:
            raise UploadRefused(KEYCHAIN_FAILED)
        self._keys.drop_from_memory()
        return self._left_after(gone, item, in_keychain)

    def _left_after(self, gone: bool | None, item: str, was_there: bool) -> dict[str, Any]:
        """What the state is to say about a key that may be left in a keychain, after the item ``item`` was
        asked to be removed: ``gone`` is the keychain's answer (removed or not there, not removed, nobody to
        ask) and ``was_there`` whether a key was put under that name.

        Noted with the item's name, so that it can be taken out later under that very name; an earlier note
        about an item of another name stands until that item is gone.
        """
        state = self._state.read()
        if gone is False or (gone is None and was_there):
            return {"key_left": True, "left_item": item}
        if gone and state["left_item"] in (None, item):
            return {"key_left": False, "left_item": None}
        return {"key_left": state["key_left"], "left_item": state["left_item"]}

    def save_key(self, key: AccessKey, saved_by: str) -> str:
        """Keep ``key`` as the station's access key and return where it is kept.

        Refused (``NO_SETTINGS``) before where recordings go is set: a key is kept for one storage.
        """
        with self._guard:
            settings = self._settings
            if settings is None:
                raise UploadRefused(NO_SETTINGS)
        _no_core_dumps()
        with self._key_lock:
            before = self._state.read()
            # The item says whose it is: this server's, under this record. A record put back from another day
            # then finds a key that is not its own.
            record_id, server = secrets.token_urlsafe(9), settings.server_digest()
            # The item's name is this configuration directory's own: another directory of the same login has
            # another, and neither finds, uses nor removes the other's key.
            item = self._settings_store.item_name()
            where = self._keys.save(key, (server, record_id), item)
            if where == MEMORY:
                # The keychain did not take the key. Whatever it holds under the key's name is not the
                # station's key any more: removed now when it can be, else noted and removed later.
                gone = self._keys.remove_item(item)
                was_there = before["key"] is not None and before["key"]["where"] == IN_KEYCHAIN
                left = self._left_after(gone, item, was_there)
            else:
                left = self._left_after(True, item, False)
            record = {
                "where": where,
                "since": _now(),
                "by": saved_by,
                "id": record_id,
                # The server this key was entered for: it is never handed out for settings that name another.
                "server": server,
                "item": item,
            }
            self._state.change(lambda state: state.update(key=record, key_gone=None, hold=None, **left))
        self._lift_stop()
        self._drop_wish()
        self._invalidate()
        return where

    def forget_key(self, forgotten_by: str) -> None:
        """Remove the station's key. Nothing more is uploaded until one is entered; the switch stays as it is."""
        with self._key_lock:
            left = self._let_go_of_key(self._state.read()["key"], must=True)
            gone = {"why": "forgotten", "at": _now(), "by": forgotten_by}
            self._state.change(lambda state: state.update(key=None, key_gone=gone, hold=None, **left))
        self._drop_wish()
        self._invalidate()

    def _lift_stop(self) -> None:
        """Lift a stop because someone acted (Retry now, a key, settings, a test that passed). The next stop
        is then the first of its row, so uploading is tried again after the shortest wait."""
        with self._guard:
            self._stopped, self._stops_in_a_row = None, 0

    def _ready(self) -> bool:
        """Whether the station could upload if asked to: set up, with a key, tested, and held by nothing."""
        return self._snapshot_state() in status._READY

    def _snapshot_state(self) -> str:
        """The state the page would be shown now."""
        return status._state(self._snapshot())

    def set_auto(self, on: bool) -> None:
        """Switch Upload automatically. Switching it on is refused (``NOT_READY``) until the test has passed;
        switching it off never is."""
        if on and not self._ready():
            raise UploadRefused(NOT_READY)
        self._state.change(lambda saved: saved.update(auto=bool(on)))
        self._invalidate()

    def upload_now(self) -> None:
        """Send what waits now, and again after it stopped: Upload now and Retry now."""
        if not self._ready():
            raise UploadRefused(NOT_READY)
        self._state.change(lambda state: state.update(paused=False))
        with self._guard:
            self._requested = True
            self._requested_until = time.monotonic() + self._settle_seconds
            self._presses += 1
            self._lift_stop()
            # A press tries at once what a failure had put off.
            self._files_again = {}
        self._invalidate()

    def pause(self) -> None:
        """Stop sending until :meth:`resume`; a file sent in parts is abandoned cleanly. A run that this stops
        is taken up again by :meth:`resume`: the pause and its Carry on belong to one run."""
        self._state.change(lambda state: state.update(paused=True))
        with self._guard:
            self._requested = self._requested or self._running is not None
        self._invalidate()

    def resume(self) -> None:
        """Carry on after :meth:`pause`."""
        self._state.change(lambda state: state.update(paused=False))
        self._invalidate()

    def start_test(self) -> None:
        """Have the worker run the connection test next.

        Refused without settings (unless they are refused, which the test then reports), without a key, and
        with a key the storage already said it does not take: that one is not sent again.
        """
        state = self._state.read()
        with self._guard:
            if self._settings is None and self._settings_problem is None:
                raise UploadRefused(NO_SETTINGS)
            if self._settings is not None and state["key"] is None:
                raise UploadRefused(NO_KEY)
            if state["hold"] is not None and state["hold"]["kind"] in _KEY_KINDS:
                raise UploadRefused(KEY_NOT_ACCEPTED)
            self._test_wanted = True
        self._invalidate()

    def stop_test(self) -> None:
        """Stop a test that is running; what it had found so far is dropped."""
        with self._guard:
            self._test_wanted = False
        self._invalidate()

    def hold_batch(self, session_id: Any) -> None:
        """Hold a listed batch back: no more takes of it are sent until :meth:`release_batch`.

        Refused (``NO_SUCH_BATCH``) for a batch that is not listed or never leaves the station anyway, and
        (``HOLD_NOT_NOTED``) when the mark is not seen on the disk afterwards. Touches the disk: call it off
        the event loop.
        """
        with self._guard:
            listed = next((batch for batch in self._batches if batch.row.session_id == session_id), None)
            holdable = listed is not None and status.can_hold(
                listed.row, mock_capture=self._mock_capture, practice=self._practice
            )
        if not holdable:
            raise UploadRefused(NO_SUCH_BATCH)
        with self._hold_commands:
            noted = True
            try:
                self._holds.hold(session_id)
            except OSError as error:
                logger.error("a batch's hold could not be written (%s)", type(error).__name__)
                # A mark that is in place is a hold, whatever failed after it. One that cannot be looked at
                # is not: the batch would be uploaded once the folder can be read again.
                noted = self._holds.is_marked(session_id)
            held = self._held_now(session_id)
        if not (noted and held):
            raise UploadRefused(HOLD_NOT_NOTED)

    def release_batch(self, session_id: Any) -> None:
        """Release a batch that was held back: it is sent like every other from now on.

        Refused (``NO_SUCH_BATCH``) for what is not a session's name, and (``HOLD_NOT_CLEARED``) when the mark
        is still there afterwards. A batch that is not listed or not held is not refused, so that no hold is
        left without a way out. Touches the disk: call it off the event loop.
        """
        if not is_plain_name(session_id):
            raise UploadRefused(NO_SUCH_BATCH)
        with self._hold_commands:
            try:
                self._holds.release(session_id)
            except OSError as error:
                logger.error("a batch's hold could not be removed (%s)", type(error).__name__)
            # By what the disk says now: a mark that is gone is a release, whatever failed after it.
            held = self._held_now(session_id)
        if held:
            raise UploadRefused(HOLD_NOT_CLEARED)

    def _held_now(self, session_id: str) -> bool:
        """Read whether a batch is held back, put it on its row and have the worker look again; returns what
        was read. Called with the lock of the hold commands held."""
        # Read before the guard is taken: the event loop waits for the guard, and must not wait for a disk.
        held = self._holds.is_held(session_id)
        with self._guard:
            self._hold_changes += 1
            for batch in self._batches:
                if batch.row.session_id == session_id:
                    batch.row.held = held
        self._wake.set()
        return held

    def takes_changed(self, group: Path, names: Iterable[str]) -> None:
        """Note that takes of a group had their files rewritten (a corrected task), so they are sent again.

        ``group`` is the session or routed group that holds them; ``names`` their directory names in it.
        """
        try:
            root, resolved = self._root.resolve(), group.resolve()
            if (resolved / MANIFEST_DIR).is_dir():
                session_id = resolved.name
            else:
                stamped = json.loads((resolved / "zarr.json").read_text()).get("attributes", {})
                session_id = str(stamped[ROUTE_ATTR]).split("|", 1)[0]
                # The stamp is a file's word. It names a record of this output's own sessions or nothing: a
                # name with a separator in it would be a path to a record somewhere else.
                if not is_plain_name(session_id) or not (root / session_id / MANIFEST_DIR).is_dir():
                    raise ValueError("not a session of this output")
            prefix = resolved.relative_to(root).as_posix()
        except (OSError, ValueError, KeyError, AttributeError):
            # Not a group this uploader can name: nothing of it was recorded as uploaded under that name.
            return
        # Made once: ``names`` may be read a single time.
        locations = {f"{prefix}/{name}" for name in names}
        with self._guard:
            # Before the ledger is told: a take planned under the task it had is then not sent under it.
            self._labels[session_id] = count = self._labels.get(session_id, 0) + 1
            for location in locations:
                self._corrected[(session_id, location)] = count
        try:
            self._ledger.send_again(session_id, locations)
        except OSError as error:
            # Noted in memory all the same, so the takes are sent again by this run of the backend.
            logger.error("the upload record could not be written (%s)", type(error).__name__)
        self._wake.set()

    def take_states(self, session_id: str) -> dict[str, dict[str, Any]]:
        """Whether each take of a batch was uploaded, by take: ``uploaded`` with when, ``waiting``, ``never``,
        ``mock`` for a take recorded with mock capture or ``practice`` for one of a practice batch, neither
        of which is ever uploaded or waiting, and ``held_back`` for a take not yet uploaded whose batch an
        operator holds back. Each with the word the report shows. For the day's report,
        which says whether and never where. Reads the batch's records: call it off the event loop."""
        states: dict[str, dict[str, Any]] = {}
        if not is_plain_name(session_id):
            # Not the name of a session directly under the output: nothing is read for it.
            return states
        # The worker's plan of the batch, read again only when one of its records was written: the report
        # asks on every read and save, and a plan walks the batch's uploadable takes.
        plan = self._plan(self._root.resolve() / session_id)
        # A take that is not uploaded does not wait while its batch is held back: the report says which it is.
        unsent = status.HELD_BACK if self._holds.is_held(session_id) else "waiting"
        for take in plan.takes:
            entry = self._ledger.entry(session_id, TAKES, take.location)
            sent = entry is not None and entry.get("state") == UPLOADED
            at = entry.get("uploaded_at") if sent else None
            state = "uploaded" if sent else unsent
            states[take.episode_id] = {"state": state, "at": at, "word": upload_word(state, at)}
            if not sent and state == "waiting" and (TAKES, take.location) in self._aside:
                # It waits, and for more than its turn: said in its own words.
                states[take.episode_id]["word"] = upload_word(ASIDE)
        for episode_id, reason in plan.skipped.items():
            state = reason if reason in (MOCK, PRACTICE) else "never"
            # A take held for a file that is not sent as it is has a word of its own: it is not simply "never".
            word = upload_word(ODD) if reason == ODD else upload_word(state)
            states[episode_id] = {"state": state, "at": None, "word": word}
        return states

    # --- what the page is told -------------------------------------------------------------------------------

    def _snapshot(self) -> status.Snapshot:
        """Everything the page's answer is built from, as it stands now."""
        with self._guard:
            # A batch the recorder let go of since the last look is no longer open, and not yet seen to have
            # ended: said so at once, not at the next look.
            let_go = self._looked_open if self._looked_open != self._open_session else None
            # From memory alone: this is read on the event loop, which must never wait for the recordings disk.
            rows = [
                replace(batch.row, ended=None)
                if batch.row.ended is False and batch.row.session_id == let_go
                else batch.row
                for batch in self._batches
            ]
            return status.Snapshot(
                now=datetime.datetime.now().astimezone(),
                settings=self._settings,
                settings_problem=self._settings_problem,
                state=self._state.read(),
                rows=rows,
                recording=self._recording,
                testing=self._testing,
                running=self._running,
                retry=dict(self._retry, in_s=max(0.0, self._retry["at"] - time.monotonic()))
                if self._retry
                else None,
                stopped=self._stopped_now(),
                older_uploaded=self._older_uploaded,
                mock_capture=self._mock_capture,
                requested=self._requested,
                settling=self._settling,
                state_unreadable=self._state.unreadable,
                practice=self._practice,
                holds_unreadable=self._holds_unreadable,
                open_session=self._open_session,
                open_known=True,
            )

    def _stopped_now(self) -> dict[str, Any] | None:
        """Why sending stopped, with how many seconds are left until it is tried again by itself (None for a
        stop that is not). The caller holds the guard."""
        if self._stopped is None:
            return None
        due = self._stopped["again_due"]
        return dict(self._stopped, again_in_s=None if due is None else max(0.0, due - self._clock()))

    def describe(self, at_station: bool, station_problem: str | None = None) -> dict[str, Any]:
        """The page's answer: one state with its sentences, the set-up, the test and the batches. It holds no
        address, bucket, folder or key. ``station_problem`` is why the request is not taken for the station
        computer's, when it is not."""
        return status.describe(self._snapshot(), at_station, station_problem)

    # --- the worker ------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Start the worker thread."""
        self._thread = threading.Thread(target=self._work, name="upload", daemon=True)
        self._thread.start()

    def close(self, timeout: float = _CLOSE_SECONDS) -> None:
        """Stop the worker and return promptly, whatever the storage is doing.

        The worker waits for the storage in short steps and gives up at once; a request that is in flight is
        left on its own thread, which ends with the request or with the process. A file in parts is not
        abandoned now (that would be one more request to wait for): it stays noted, and the next run abandons
        it before it sends anything. What waits is sent after the next start.
        """
        self._closing.set()
        self._invalidate()
        if self._thread is not None:
            self._thread.join(timeout)

    def _work(self) -> None:
        """Look, test and send until the backend closes. One failed round is logged by its kind and the next
        still runs: the uploader must never take the backend down, and never put a value into the log."""
        _lower_priority()
        try:
            self._drop_lost_key()
        except Exception as error:  # noqa: BLE001 - see the docstring
            logger.error("upload's saved state could not be looked at (%s)", type(error).__name__)
        while not self._closing.is_set():
            try:
                self.round()
            except Exception as error:  # noqa: BLE001 - see the docstring
                logger.error("an upload round failed (%s)", type(error).__name__)
            with self._guard:
                pause = (
                    self._look_seconds if self._look_again is None else min(self._look_seconds, self._look_again)
                )
            self._wake.wait(pause)
            self._wake.clear()

    def _drop_lost_key(self) -> None:
        """Note, once at the start, that a key which was held in memory is gone with the process that held it."""
        key = self._state.read()["key"]
        if key is not None and key["where"] == MEMORY and not self._keys.in_memory:
            gone = {"why": "restarted", "at": _now(), "by": key["by"]}
            self._change_state(lambda state: state.update(key=None, key_gone=gone))

    def _change_state(self, apply: Callable[[dict[str, Any]], None]) -> None:
        """Change the saved state from the worker; a state that cannot be written is logged, not raised."""
        try:
            self._state.change(apply)
        except (OSError, SettingsRefused) as error:
            logger.error("upload's state could not be saved (%s)", type(error).__name__)

    def round(self) -> None:
        """One round of the worker: look at the batches, run a test that was asked for, send what may be sent."""
        # A correction the ledger could not write is written as soon as it can be: until then only this run
        # knows that its takes go again.
        unsaved = self._ledger.write_unsaved()
        if unsaved:
            logger.error("a correction is still to be written to the upload record of %d batch(es)", unsaved)
        self._load_settings()
        self._keep_key_for_its_server()
        self._tidy_keychain()
        self._look()
        with self._guard:
            # Taken together and last: a command that arrives while this round loads and looks must not make
            # the test it asked for out of date before it began.
            epoch = self._epoch
            test_wanted, self._test_wanted = self._test_wanted, False
        if test_wanted:
            self._test(epoch)
            self._look()
        self._come_back()
        while self._may_send(epoch) and self._send(epoch):
            self._look()

    def _come_back(self) -> None:
        """Lift a stop whose cause passes by itself once its wait is over, so that this round sends again.

        Only while Upload automatically is on: with the switch off nothing leaves the station unless someone
        presses, and a press is for one run. Not while uploading is paused, not while a take is being
        recorded (the round after the take does it), and not while the station is not ready (a failed test,
        a hold). A stop for any other cause carries no wait and is never lifted here.
        """
        state, ready = self._state.read(), self._ready()
        with self._guard:
            due = self._stopped["again_due"] if self._stopped is not None else None
            if due is None or self._clock() < due:
                return
            if not (state["auto"] and ready) or state["paused"] or self._recording:
                return
            self._stopped = None
        logger.info("uploading is tried again by itself after a stop")

    def _may_send(self, epoch: int) -> bool:
        """Whether sending is allowed now: ready, not paused or stopped, and either switched on or asked for."""
        state, ready = self._state.read(), self._ready()
        with self._guard:
            if not ready:
                # A press does not wait for the station to become ready again: by then it may have another
                # key, other settings or another storage, and what goes there needs a press of its own.
                self._requested = False
            wanted = state["auto"] or self._requested
            current = epoch == self._epoch and not self._closing.is_set()
            return current and wanted and not state["paused"] and self._stopped is None and ready

    def _keep_key_for_its_server(self) -> None:
        """Forget the key when the settings read from disk name another server than the one it was entered
        for: another address, proxy or certificate authority.

        The page's own save does this itself. This is for a settings file replaced on disk by something else
        (copied over, handed out by a tool), whatever revision it carries: the key's record holds the digest
        of its server, and a key is never sent to another. The key is removed from the keychain when that can
        be done, and noted as one that may be left there when it cannot.
        """
        with self._guard:
            settings = self._settings
        if settings is None:
            return
        with self._key_lock:
            record = self._state.read()["key"]
            if record is None or record["server"] == settings.server_digest():
                return
            left = self._let_go_of_key(record, must=False)
            # Said for what it was: the station's own value lost at this start, or settings that name another
            # server.
            why = "value_lost" if self._settings_store.salt_lost else "address_changed"
            gone = {"why": why, "at": _now(), "by": ""}
            self._change_state(lambda state: state.update(key=None, key_gone=gone, hold=None, **left))
        self._drop_wish()
        told = {
            "value_lost": "the value for upload's digests was lost",
            "address_changed": "the settings on disk name another server than the key's",
        }
        logger.warning("%s; the key is forgotten", told[why])

    def _tidy_keychain(self) -> None:
        """Take out of the keychain a key under upload's name that is not the station's key.

        Three ways there can be one: an earlier key was replaced or dropped while the keychain could not be
        reached (noted in the state as left, with its item's name); the station's record of a key was lost
        (the state file is absent, or was read and names no key), which is looked for after every start of a
        station that has upload settings; or an item of the name every directory once shared. None is ever
        used. Only this configuration directory's own item names are asked for, so another directory of the
        same login keeps its key.

        A state file that could not be read is not a state without a key: the keychain is then left alone,
        and the page says so. A keychain that is there and would not answer or let go is asked again seldom
        (``_LEFT_KEY_SECONDS``): asking a locked keychain can put a question on the screen, which is also why
        a station that never set upload up is not asked at all. The page is then told a key may be in it.
        While no keychain is there at all, nothing can be known; every round looks for one.
        """
        if self._state.unreadable:
            return
        with self._guard:
            set_up = self._settings is not None or self._settings_problem is not None
        with self._key_lock:
            state = self._state.read()
            if not (state["key_left"] or (set_up and self._unrecorded_possible)):
                return
            if time.monotonic() - self._left_key_asked < self._left_key_seconds:
                return
            own = self._settings_store.item_name()
            names = {OLD_ITEM, own, state["left_item"] or own}
            if state["key"] is not None and state["key"]["where"] == IN_KEYCHAIN:
                # The item of that name is the station's key (whether it is, is asked each time it is read).
                names.discard(state["key"]["item"])
            answers = [self._keys.remove_item(name) for name in sorted(names)]
            # Known to be gone, known to be perhaps there, or not known at all (no keychain to ask).
            gone = False if False in answers else None if None in answers else True
            if gone:
                self._unrecorded_possible = False
            elif gone is False:
                self._left_key_asked = time.monotonic()
            left = state["key_left"] if gone is None else not gone
            if left != state["key_left"]:
                noted = (state["left_item"] or own) if left else None
                self._change_state(lambda state: state.update(key_left=left, left_item=noted))

    # --- looking at the batches ------------------------------------------------------------------------------

    def _plan(self, session: Path) -> BatchPlan:
        """A batch's plan, read again only when one of its records was written since the last look, or a
        label of its takes was corrected: a take's task, which a correction writes into the take and not
        into its record, is part of the plan."""
        # Read before the plan is: a correction reported while it is read makes it out of date.
        labels = self._labels.get(session.name, 0)
        try:
            written = os.stat(session / MANIFEST_DIR).st_mtime_ns
        except OSError:
            written = -1
        cached = self._plans.get(session.name)
        if cached is None or cached[:2] != (written, labels):
            cached = (written, labels, plan_batch(session.parent, session))
            self._plans[session.name] = cached
            for directory, rule in cached[2].held.values():
                self._log_held(directory, rule)
        return cached[2]

    def _log_held(self, directory: Path, rule: str) -> None:
        """Name a held take, or a held copy, in the log: its directory and the rule that held it, once in a
        run. The page says how many are held; which they are is a path, and paths belong in the log. Never the
        file's other name: that is somewhere this station has no business looking."""
        if directory not in self._held_logged:
            self._held_logged.add(directory)
            # Written with its control characters spelled out, which is what one of the rules is about.
            shown = str(directory).encode("unicode_escape").decode("ascii")
            logger.warning("a take is held and not uploaded (%s): %s", rule, shown)

    def _size(self, tree: _Tree) -> int:
        """The bytes of a take or copy, counted once: a finished take's files do not change in size."""
        key = (tree.section, tree.location)
        if key not in self._sizes:
            total = 0
            try:
                files = take_files(tree.directory)
            except OSError:
                # Not counted and not remembered: its send says what is wrong with it.
                return 0
            for _name, path in files:
                try:
                    total += os.lstat(path).st_size
                except OSError:
                    continue
            self._sizes[key] = total
        return self._sizes[key]

    def _trees(self, plan: BatchPlan, planned: list[PlannedTake], with_copies: bool, labels: int) -> list[_Tree]:
        """Everything of a batch there is to send: its takes, then the aligned copies the station has made,
        each filed under its take's task. ``labels`` is the count of label corrections the plan was read at."""
        takes = [
            _Tree(
                plan.session_id,
                TAKES,
                take.folder,
                take.location,
                take.directory,
                take.episode_id,
                take.outcome,
                take.task,
                labels,
            )
            for take in planned
        ]
        copies = []
        for take in planned if with_copies else ():
            copy = aligned_copy(take)
            if copy is not None and not self._copy_is_held(take, copy):
                copies.append(
                    _Tree(
                        plan.session_id,
                        ALIGNED,
                        ALIGNED_FOLDER,
                        take.location,
                        copy,
                        take.episode_id,
                        take.outcome,
                        take.task,
                        labels,
                    )
                )
        return takes + copies

    def _auto_alignment(self) -> bool | None:
        """The station's switch for automatic time alignment; None on a station that aligns nothing. A
        setting that cannot be read is taken as on: nothing is then said about a switch, and a copy may come."""
        if self._auto_align is None:
            return None
        try:
            return bool(self._auto_align())
        except Exception as exc:  # noqa: BLE001 -- whatever the settings' file does
            logger.error("Whether time alignment is switched on could not be read: %s", type(exc).__name__)
            return True

    def _awaits_copy(self, take: PlannedTake) -> bool:
        """Whether the aligner still owes a kept take its copy: it has none and no refusal, and either its
        last attempt failed and the aligner says it tries again by itself, or nothing tried it yet and its
        data carries the timing the aligner needs. Reads files; a folder that cannot be read says no."""
        try:
            if take.outcome != KEPT or aligned_copy(take) is not None or refused_marker(take.directory).exists():
                return False
            failure = read_failure(take.directory)
        except OSError:
            return False
        if failure is not None:
            # The aligner's own reading of its tries: none is left once they ran out, or for a failure that
            # waiting does not mend.
            return next_try(failure) is not None
        if self._timing_evidence is None:
            return True
        if take.directory not in self._evidence:
            said = self._timing_evidence(take.directory)
            if said is None:
                # Not readable now: the aligner's own scan passes such a take by, and it is asked again.
                return False
            self._evidence[take.directory] = said
        return self._evidence[take.directory]

    def _copy_is_held(self, take: PlannedTake, copy: Path) -> bool:
        """Whether a time-aligned copy holds a file that is not sent as it is: looked at once, then kept, and
        named in the log when it does."""
        key = (ALIGNED, take.location)
        if key not in self._odd:
            rule = why_held(copy)
            self._odd[key] = rule is not None
            self._odd_changes += 1
            if rule is not None:
                self._log_held(copy, rule)
        return self._odd[key]

    def _look(self) -> None:
        """Read which batches there are, which have ended and what of each waits. Read-only."""
        # A hold or a release that landed while the batches were read makes the whole reading out of date,
        # what waits of the batch included: it is made again, never patched, before anything is shown or sent.
        # Not without end, so that commands that keep coming cannot keep the worker reading: it gives up for
        # this round, sends nothing from the older list and looks again at the next wake.
        for _ in range(_LOOKS_AT_MOST):
            if self._looked():
                self._look_given_up = False
                return
        self._look_given_up = True
        self._wake.set()

    def _looked(self) -> bool:
        """Read the batches once and put them in place; False, with nothing put in place, when a hold or a
        release landed meanwhile."""
        with self._guard:
            settings, open_session, hold_changes = self._settings, self._open_session, self._hold_changes
            opened_here = set(self._opened_here)
            # Read before any take is judged: a press during the look counts as later than it.
            presses = self._presses
        root = self._root.resolve()
        with_copies = settings is not None and bool(settings.folder(ALIGNED_FOLDER))
        switch = self._auto_alignment() if with_copies else None
        alignment_off, self._aligning = switch is False, switch is True
        here = settings.destination_digest() if settings is not None else ""
        today = datetime.date.today()
        numbers: dict[datetime.date, int] = {}
        batches: list[_Batch] = []
        older, look_again = 0, None
        for session in session_paths(root):
            # Read before the plan: the tasks its takes are filed under are no older than this count.
            labels = self._labels.get(session.name, 0)
            plan = self._plan(session)
            started = plan.started_at
            day = datetime.date.fromisoformat(started[:10]) if started else None
            if day is not None:
                numbers[day] = numbers.get(day, 0) + 1
            ended, wait = self._ended.ended(session, open_session)
            if ended is None:
                look_again = wait if look_again is None else min(look_again, wait)
            # A take found held at a send (a second name that appeared after the batch was planned) is held
            # from then on, whatever a later plan makes of it, and is counted with the held ones.
            planned = [take for take in plan.takes if not self._odd.get((TAKES, take.location))]
            never = dict(plan.never)
            if len(planned) < len(plan.takes):
                never[ODD] = never.get(ODD, 0) + len(plan.takes) - len(planned)
            # This recorder's own open batch sends its settled takes; another's, and one not yet seen to
            # have ended, send nothing. Of those only one this recorder had open itself is looked into, so
            # that its row keeps what went of it, after End of day and after New batch alike: any other may
            # be a recorder's elsewhere.
            open_here = ended is False and session.name == open_session
            sends = sends_now(ended, session.name, open_session)
            let_go = ended is None and session.name in opened_here
            every = self._trees(plan, planned, with_copies, labels) if sends or let_go else []
            # What was set aside at its send is counted apart, like a held take, and is no part of what the
            # row says is going; it is tried again when its wait is over, or after a press.
            aside = [tree for tree in every if (tree.section, tree.location) in self._aside]
            trees = [tree for tree in every if tree not in aside]
            if aside:
                never[ASIDE] = len({tree.location for tree in aside})
                planned = [take for take in planned if (TAKES, take.location) not in self._aside]
            unsent = [
                tree
                for tree in trees
                if not self._ledger.is_uploaded(plan.session_id, tree.section, tree.location)
            ]
            row = self._row(plan, planned, never, day, numbers.get(day) if day else None, ended, trees, unsent)
            # Asked of the disk at every look, so a restart finds what the page was shown. Nothing of a batch
            # held back waits: this list is what every send starts from.
            row.held, row.open_here = self._holds.is_held(plan.session_id), open_here
            waiting = [] if row.held or not sends else unsent + [tree for tree in aside if self._aside_due(tree)]
            # Takes that are at this destination are not left without the files beside them, held or not:
            # a run can end between the last take and those files. Only of a batch that may be sent: one
            # listed as work and then passed by would be handed over again at once.
            owed = sends and bool(trees) and bool(here) and any(self._group_files_never_sent(plan, trees, here))
            row.files_owed = owed
            # Said of the open batch, which has no record to wait for them: the copies the aligner owes.
            row.copies_awaited = sum(self._awaits_copy(take) for take in planned) if open_here and switch else 0
            # Only where aligned copies are uploaded at all: elsewhere no take is sent with one.
            row.unaligned = sum(_left_unaligned(take) for take in planned) if with_copies else 0
            # While the station has alignment switched off: the kept takes with no copy and no fault recorded.
            row.unaligned_off = sum(_without_copy(take) for take in planned) if alignment_off else 0
            # A batch of an earlier day that is sent whole is counted and left out of the list, and so is one
            # that never had anything to send; but never one with takes that are held, which must stay said,
            # nor one that is held back, which must stay there to be released.
            old = day is not None and day < today - datetime.timedelta(days=1)
            # With what was set aside, which keeps the batch from being called complete.
            batch = _Batch(plan, ended, trees + aside, waiting, row, owed)
            # Asked only of one that has ended, once nothing of it waits: until then it is not complete. A
            # record that is due is something to send like a take, so the batch waits, and stays on the list
            # however old it is.
            # Never of a batch held back: nothing of it is sent, its record included. ``_due_record`` would
            # say the same of one; here it is only spared the reading.
            row.record_due = (
                settings is not None
                and ended is True
                and not waiting
                and not row.held
                and self._due_record(batch, settings) is not None
            )
            sent_whole = not waiting and not row.record_due and not owed
            if ended and sent_whole and old and not never.get(ODD) and not never.get(ASIDE) and not row.held:
                older += bool(trees)
                continue
            batches.append(batch)
        # Of the batches listed now: a name asked about once and never listed says nothing of this look.
        unreadable = self._holds.unread_among(batch.plan.session_id for batch in batches)
        with self._guard:
            if hold_changes != self._hold_changes:
                return False
            self._batches, self._older_uploaded, self._look_again = batches, older, look_again
            self._looked_presses = presses
            self._looked_open, self._holds_unreadable = open_session, unreadable
        return True

    def _row(
        self,
        plan: BatchPlan,
        planned: list[PlannedTake],
        never: dict[str, int],
        day: datetime.date | None,
        number: int | None,
        ended: bool | None,
        trees: list[_Tree],
        waiting: list[_Tree],
    ) -> status.BatchRow:
        """A batch's numbers for the page."""
        counts: dict[str, int] = {}
        for take in planned:
            counts[take.outcome] = counts.get(take.outcome, 0) + 1
        sent = [tree for tree in trees if tree not in waiting]
        stamps = [
            (self._ledger.entry(plan.session_id, tree.section, tree.location) or {}).get("uploaded_at")
            for tree in sent
        ]
        changed = datetime.datetime.fromtimestamp(plan.changed_at).astimezone() if plan.changed_at else None
        return status.BatchRow(
            session_id=plan.session_id,
            day=day,
            number=number,
            started_at=plan.started_at,
            ended_at=changed.isoformat(timespec="seconds") if changed else None,
            ended=ended,
            counts=counts,
            never=never,
            takes=len(planned),
            takes_uploaded=sum(tree.section == TAKES for tree in sent),
            # Asked of the ledger and not of ``waiting``, which is empty for a batch that has not ended.
            unmarked=sum(
                take.unmarked and not self._ledger.is_uploaded(plan.session_id, TAKES, take.location)
                for take in planned
            ),
            copies=sum(tree.section == ALIGNED for tree in trees),
            copies_uploaded=sum(tree.section == ALIGNED for tree in sent),
            bytes=sum(self._size(tree) for tree in trees),
            bytes_uploaded=sum(self._size(tree) for tree in sent),
            uploaded_at=max((stamp for stamp in stamps if stamp), default=None),
        )

    # --- waiting for the recorder, and stopping --------------------------------------------------------------

    def _check(self, epoch: int) -> None:
        """Raise when the run must stop: the backend is closing, or a command made it out of date."""
        if self._closing.is_set() or epoch != self._epoch:
            raise _Stopped

    def _gate(self, epoch: int) -> None:
        """Wait while a take is being recorded, then return; raises when the run must stop.

        Asked before every file and every part, so that nothing new is started during a take.
        """
        self._check(epoch)
        while self._recording:
            self._closing.wait(0.1)
            self._check(epoch)

    def _sleep(self, seconds: float, epoch: int) -> None:
        """Wait ``seconds`` before a request is tried again, in steps short enough to stop promptly."""
        until = time.monotonic() + seconds
        while (left := until - time.monotonic()) > 0:
            self._closing.wait(min(0.1, left))
            self._check(epoch)

    def _spawn(self, call: Callable[[], Any]) -> tuple[Future, threading.Event]:
        """Run ``call`` on a daemon thread of its own; returns its outcome and the event set when it is in.

        A daemon, so that a request to a storage that stopped answering can be left behind: it ends with the
        request's own time-out or with the process, and holds neither the worker nor a shutdown. Every call
        is counted as on its way until it is in, so that the next send can wait for the ones a stopped run
        left behind (:meth:`_land_left_behind`).
        """
        outcome: Future = Future()
        finished = threading.Event()

        def run() -> None:
            """Make the call and hand over what it returned or raised."""
            _lower_priority()
            try:
                outcome.set_result(call())
            except BaseException as error:  # noqa: BLE001 - handed to whoever waits, whatever it is
                outcome.set_exception(error)
            finally:
                with self._guard:
                    self._flying.discard(finished)
                finished.set()

        with self._guard:
            self._flying.add(finished)
        try:
            threading.Thread(target=run, name="upload-request", daemon=True).start()
        except BaseException:
            # It never set off, so there is nothing of it to wait for.
            with self._guard:
                self._flying.discard(finished)
            raise
        return outcome, finished

    def _land_left_behind(self, epoch: int) -> None:
        """Wait until every request a stopped run left on its way has come in; raises when this run must stop.

        A run that a command made out of date gives up waiting for its requests at once, and a request it
        left behind may still reach the storage. Nothing new is sent before it has: a file sent by this run
        could otherwise be overwritten by the older request for the same name, after the take was recorded as
        uploaded. Each such request ends with its own time-outs, so the wait is bounded by them.
        """
        try:
            while True:
                with self._guard:
                    flying = next(iter(self._flying), None)
                if flying is None:
                    return
                if not flying.wait(_STEP_SECONDS):
                    # More than a moment: said on the page, so that nobody takes it for an upload that stands.
                    self._settling = True
                self._check(epoch)
        finally:
            self._settling = False

    def _await(self, spawned: tuple[Future, threading.Event], epoch: int, settling: bool = False) -> Any:
        """What a spawned call returned, or raise what it raised; raises when the run must stop meanwhile.
        ``settling`` is for a request that only clears up after an earlier run: while it takes more than a
        moment the page is told that the storage is being waited for."""
        outcome, finished = spawned
        try:
            while not finished.wait(_STEP_SECONDS):
                self._settling = settling
                self._check(epoch)
        finally:
            self._settling = False
        return outcome.result()

    def _off_thread(self, call: Callable[[], Any], epoch: int) -> Any:
        """Make one request on a thread of its own and wait for it in steps (see :meth:`_spawn`)."""
        return self._await(self._spawn(call), epoch)

    def _retrying(
        self, call: Callable[[], Any], epoch: int, *, own_thread: bool = True, used: list[int] | None = None
    ) -> Any:
        """Make one request, trying again when the failure is one that trying again can cure.

        A storage that lost track of a file in parts is not tried again here: the file is started over by its
        own caller. Every other failure, and the last of the tries, is raised. ``own_thread`` False is for a
        caller that already runs on a spawned thread, which its own caller waits for in steps. ``used`` holds the
        number of the next try, shared by several calls so that together their retries stay within the
        allowance; a call that succeeds spends none, so successful mismatch reads are additional.
        """
        attempts = self._settings.attempts
        attempt = used[0] if used else 1
        while True:
            self._check(epoch)
            try:
                result = self._off_thread(call, epoch) if own_thread else call()
            except client.StorageError as failure:
                if not failure.retryable or failure.kind == client.BROKEN_PARTS or attempt >= attempts:
                    raise
                delay = self._backoff(attempt)
                attempt += 1
                if used is not None:
                    used[:] = [attempt]
                with self._guard:
                    self._retry = {"kind": failure.kind, "try": attempt, "of": attempts}
                    self._retry["at"] = time.monotonic() + delay
                self._sleep(delay, epoch)
                continue
            with self._guard:
                self._retry = None
            return result

    # --- the connection test ---------------------------------------------------------------------------------

    def _hold(self, hold: dict[str, Any]) -> None:
        """Hold uploading until someone acts. A press of Upload now made before does not outlive the hold."""
        self._change_state(lambda state: state.update(hold=hold))
        self._drop_wish()

    def _key(self, settings: UploadSettings) -> AccessKey | None:
        """The station's key from where it is kept, to be used with ``settings``, or None.

        This is the one place the key is read, and it is handed out only for the server it was entered for:
        when ``settings`` name another address, proxy or certificate authority than the key's record does,
        there is no key for them. A station with no key recorded has none, and nothing is noted about it. A
        keychain that fails is a hold of its own.
        """
        with self._key_lock:
            record = self._state.read()["key"]
            if record is None or record["server"] != settings.server_digest():
                return None
            in_keychain = record["where"] == IN_KEYCHAIN
            try:
                key = self._keys.load(in_keychain, (record["server"], record["id"]), record["item"])
            except KeychainFailed:
                self._hold({"kind": KEYCHAIN, "at": _now()})
                return None
            except KeyOfAnother:
                # A key is there, and it is not this record's: entered for another server, or under another
                # record (the configuration folder put back from another day). It is never used; it is taken
                # out, or noted as left when it cannot be, and the page asks for the key again.
                left = self._let_go_of_key(record, must=False)
                replaced = {"why": "replaced", "at": _now(), "by": ""}
                self._change_state(lambda state: state.update(key=None, key_gone=replaced, **left))
                self._drop_wish()
                return None
            if key is None:
                # Recorded and not there: removed from the keychain by something other than this page, or
                # held in a memory that is no longer this process's. There is no key any more.
                gone = {"why": "missing" if in_keychain else "restarted", "at": _now(), "by": ""}
                # A keychain that answered and holds none has nothing left under that name.
                left = self._left_after(True, record["item"], False) if in_keychain else {}
                self._change_state(lambda state: state.update(key=None, key_gone=gone, **left))
                self._drop_wish()
                return None
        _no_core_dumps()
        return key

    def _test(self, epoch: int) -> None:
        """Run the connection test and keep what it found."""
        with self._guard:
            settings, problem = self._settings, self._settings_problem
        if settings is None:
            # Refused settings are the test's first finding; with none at all there is nothing to test.
            if problem is not None:
                self._keep_test(refused_settings(problem), None, "")
            return
        key = self._key(settings)
        key_record = self._state.read()["key"]
        if key is None or key_record is None:
            return
        try:
            authority = self._settings_store.ca_file(settings)
        except OSError as error:
            # The certificate authority's file cannot be put where the client reads it: nothing to test with.
            logger.error("the certificate authority file could not be written (%s)", type(error).__name__)
            self._keep_test(refused_settings(UNUSABLE), settings, key_record["id"])
            return
        test = ConnectionTest(
            settings,
            key,
            authority,
            gate=lambda: self._gate(epoch),
            changed=lambda rows: self._show_test(rows, epoch),
            part_bytes=PART_BYTES // _MEGABYTE * self._megabyte,
        )
        self._show_test(test.rows(), epoch)
        try:
            # On a thread of its own, like every request: a test whose storage stopped answering holds
            # neither a command nor a shutdown. Left behind, it ends at its next check.
            outcome = self._off_thread(test.run, epoch)
        except _Stopped:
            return
        finally:
            self._show_test(None, epoch)
        self._keep_test(outcome, settings, key_record["id"])

    def _show_test(self, rows: list[dict[str, Any]] | None, epoch: int) -> None:
        """Show the running test's checks to the page, or that no test is running. A test that a command made
        out of date shows nothing more: it is over for the page, while its last request still ends."""
        with self._guard:
            if epoch == self._epoch:
                self._testing = rows

    def _keep_test(self, outcome: TestOutcome, settings: UploadSettings | None, key_id: str) -> None:
        """Save a finished test; one that passed lifts a hold, and a key the storage will not take sets one.

        ``settings`` are the ones the test was made with (None when there were none to test). The result
        speaks for them by their saved revision and by the digest of everything in them that decides where
        data goes: a settings file replaced on disk under the same revision is not what was tested.
        """
        kept = {
            "revision": settings.revision if settings is not None else "",
            "destination": settings.destination_digest() if settings is not None else "",
            "key": key_id,
            "at": _now(),
            "passed": outcome.passed,
            "kind": outcome.kind,
            "folder": outcome.folder,
            "clock_ahead_s": outcome.clock_ahead_s,
            "writable": outcome.writable,
            "tags": outcome.tags,
            "arrival": outcome.arrival,
            "may_list": outcome.may_list,
            "may_delete": outcome.may_delete,
            "bytes_per_second": outcome.bytes_per_second,
            "checks": outcome.checks,
        }

        def apply(state: dict[str, Any]) -> None:
            """Keep the test, and what follows from it for the hold."""
            state["test"] = kept
            # The test speaks for the station now: it lifts what an upload was held by, and holds only for a
            # key the storage will not take, which must not be sent again.
            state["hold"] = {"kind": outcome.kind, "at": kept["at"]} if outcome.kind in _KEY_KINDS else None

        self._change_state(apply)
        if outcome.passed:
            self._lift_stop()
        else:
            # Whatever is sent once a later test passes is sent because someone asks then.
            self._drop_wish()
        if outcome.kind == client.KEY_EXPIRED:
            self._drop_expired_key()

    def _drop_expired_key(self) -> None:
        """Remove a key that has run out: it is of no use, and a key at rest is one more place it can be found.

        When the keychain cannot be reached or will not let go of it, the key is not said to be removed: its
        record stays, and it is held as a key the storage does not take, so it is not sent again.
        """
        with self._key_lock:
            try:
                left = self._let_go_of_key(self._state.read()["key"], must=True)
            except UploadRefused:
                self._hold({"kind": client.KEY_EXPIRED, "at": _now()})
                return
            gone = {"why": "run_out", "at": _now(), "by": ""}
            self._change_state(lambda state: state.update(key=None, key_gone=gone, hold=None, **left))
        self._drop_wish()

    # --- sending ---------------------------------------------------------------------------------------------

    def _send(self, epoch: int) -> bool:
        """Send every batch that waits, oldest first; returns whether anything was sent, so the caller looks
        again for what appeared meanwhile."""
        if self._look_given_up:
            # The list is older than a hold or a release: nothing is sent from it, and what was asked for
            # stays asked for until the next look.
            return False
        with self._guard:
            # A batch with nothing waiting is visited for the files its uploaded takes still lack at the
            # storage, and not before its time when sending them failed; or, unless it is held back, for
            # its own record: a hold put on its row since the look spares the visit that would send nothing.
            due = self._clock()
            work = [
                batch
                for batch in self._batches
                if batch.waiting
                or (batch.files_owed and self._files_again.get(batch.plan.session_id, due) <= due)
                or (batch.row.record_due and not batch.row.held)
            ]
            settings = self._settings
        if not work:
            with self._guard:
                # An Upload now stays wanted while a batch's end is not known yet: the next look may find it
                # ended. Once every batch is judged, or the press is old, there is nothing left to wait for.
                # Judged means by a look made since the press: what a press makes due (a take set aside) is
                # not in a list made before it, and the press is kept for the next look.
                judged = self._look_again is None and self._presses == self._looked_presses
                if judged or time.monotonic() >= self._requested_until:
                    self._requested = False
            return False
        state = self._state.read()
        test, record = state["test"], state["key"]
        # Asked again here, with the very settings that are about to be used: nothing is signed for settings
        # the test in hand was not made with, however this run came to hold them.
        if settings is None or test is None or record is None or not status.speaks_for(test, settings, record):
            return False
        key = self._key(settings)
        if key is None:
            return False
        try:
            storage = client.Storage(
                settings, key, self._settings_store.ca_file(settings), check_tags=bool(test["tags"])
            )
        except Exception as error:  # noqa: BLE001 - whatever the client library refuses; its text names the address
            logger.error("the storage client could not be built (%s)", type(error).__name__)
            self._hold({"kind": UNUSABLE, "at": _now()})
            return False
        self._parts_at_once = settings.parts_at_once
        current: _Batch | None = None
        try:
            # First of all: a request an earlier run left on its way must not land after one of this run's.
            self._land_left_behind(epoch)
            self._abandon_left_over(storage, epoch)
            for current in work:
                # Asked again now, not taken from the look: a batch let go of since, and not yet seen to
                # have ended, is not sent. The recorder's own open one is told by its name, with no look
                # at its lock.
                path = current.plan.session_path
                with self._guard:
                    # Read for each batch: the recorder may have let go of its own since the run began.
                    open_session = self._open_session
                ended = path.name != open_session and self._ended.ended(path, open_session)[0]
                if not sends_now(ended, path.name, open_session):
                    continue
                try:
                    self._send_batch(
                        current, storage, settings, bool(test["may_list"]), epoch, open_here=ended is False
                    )
                except (client.StorageError, _LocalFailure) as failure:
                    if not self._put_off(current, failure.kind):
                        raise
            # A run that came through says nothing of the storage by itself: every batch may have been left
            # alone. The row of stops ends where something was sent (``_sent``).
            return True
        except _Stopped:
            return False
        except client.StorageError as failure:
            self._failed(failure.kind, current, failure)
            return False
        except _LocalFailure as failure:
            self._failed(failure.kind, current, None)
            return False
        finally:
            with self._guard:
                self._running, self._retry = None, None

    def _put_off(self, batch: _Batch, kind: str) -> bool:
        """Whether a failure is one of sending a held batch's own files that only trying again may cure: it
        is then logged and put off, so that the batches behind it are sent. Anything else stops the run."""
        only_files = not batch.waiting and batch.files_owed and self._holds.is_held(batch.plan.session_id)
        if not only_files or not (kind in client.RETRYABLE or kind in (DISK, RECORD)):
            return False
        logger.warning("the files beside a held batch's uploaded takes could not be sent (%s)", kind)
        self._files_again[batch.plan.session_id] = self._clock() + _COME_BACK_SECONDS
        return True

    def _failed(self, kind: str, batch: _Batch | None, failure: client.StorageError | None) -> None:
        """Note why sending ended: stopped for what trying again may cure, held for the rest.

        A stop is tried again by itself, after a wait, only when the storage's client said that its cause
        passes by itself. A recording that cannot be read, a ledger that cannot be written, files that keep
        arriving damaged and every failure the client could not vouch for stay stopped until Retry now. One
        take's own unreadable or damaged files never get here: ``_set_aside`` takes them.
        """
        logger.warning("uploading ended: %s", kind)
        session_id = batch.plan.session_id if batch is not None else None
        if kind in client.RETRYABLE or kind in (DISK, RECORD):
            passes = failure is not None and failure.passes_by_itself
            with self._guard:
                stopped = {"kind": kind, "batch": session_id, "tries": self._settings.attempts, "at": _now()}
                # Whether it is the end of a row of takes that failed alike, which the page says in words.
                stopped.update(again_due=None, again_at=None, several=self._several)
                self._several = False
                if passes:
                    self._stops_in_a_row += 1
                    wait = self._come_back_after(self._stops_in_a_row)
                    # On the worker's clock for the wait itself, and as a time of day for the page.
                    told = datetime.datetime.now().astimezone() + datetime.timedelta(seconds=wait)
                    stopped.update(again_due=self._clock() + wait, again_at=told.isoformat(timespec="seconds"))
                self._stopped, self._requested = stopped, False
            return
        # What the sentence for this kind needs: how far the clock is off, and which folder was refused.
        hold = {
            "kind": kind,
            "at": _now(),
            "batch": session_id,
            "clock_ahead_s": failure.clock_ahead_s if failure is not None else None,
            "folder": self._sending_folder if kind == client.FORBIDDEN else None,
        }
        self._hold(hold)
        if kind == client.KEY_EXPIRED:
            self._drop_expired_key()

    def _abandon_left_over(self, storage: client.Storage, epoch: int) -> None:
        """Abandon the files in parts that an earlier run could not abandon, so nothing of them stays behind."""
        for left in self._state.read()["in_flight"]:
            try:
                clearing = self._spawn(lambda left=left: storage.abandon_parts(left["name"], left["attempt"]))
                self._await(clearing, epoch, settling=True)
            except client.StorageError as failure:
                # The storage no longer knows it: that is what was wanted. A key that may not abandon parts
                # will not be let to at the next run either, so the note is dropped and not kept for good.
                # Anything else is tried at the next run.
                if failure.kind not in (client.BROKEN_PARTS, client.FORBIDDEN):
                    continue
            self._landed(left)

    def _in_flight(self, name: str, attempt: str) -> dict[str, str]:
        """Note a file whose parts are being sent, so that a run that ends badly can still be cleaned up after."""
        noted = {"name": name, "attempt": attempt}
        self._change_state(lambda state: state["in_flight"].append(noted))
        return noted

    def _landed(self, noted: dict[str, str]) -> None:
        """Drop the note of a file in parts that was joined or abandoned."""
        self._change_state(
            lambda state: state.update(in_flight=[left for left in state["in_flight"] if left != noted])
        )

    def _send_batch(
        self,
        batch: _Batch,
        storage: client.Storage,
        settings: UploadSettings,
        may_list: bool,
        epoch: int,
        *,
        open_here: bool = False,
    ) -> None:
        """Send what waits of one batch, then the files that describe its groups, and last the batch's own
        record when that made it complete. ``open_here`` says it is sent as the batch this recorder has
        open: let go of meanwhile, no further take of it goes until it is seen to have ended."""
        with self._guard:
            self._running = batch.plan.session_id
        sent_any = False
        try:
            for tree in batch.waiting:
                self._gate(epoch)
                # Asked of the disk before every take and copy: a batch held back since the look sends
                # nothing more. The one that was being sent when the hold came was finished.
                if self._holds.is_held(batch.plan.session_id):
                    break
                with self._guard:
                    let_go = open_here and self._open_session != batch.plan.session_id
                    # Read before the try: a press made while it fails is not spent on it.
                    presses = self._presses
                if let_go:
                    break
                self._sending_folder = tree.folder
                try:
                    sent = self._send_tree(tree, storage, settings, may_list, epoch)
                except (client.StorageError, _LocalFailure) as failure:
                    # One take's own files: it is set aside and the rest goes on. Anything else, and a row
                    # of takes set aside, ends the run as before. It is no take this run sent: a hold that
                    # landed meanwhile keeps the batch's changed files held.
                    if not self._set_aside(tree, failure.kind, presses):
                        raise
                    continue
                sent_any = True
                # A take whose files changed while it was sent stays waiting, and is sent again.
                if sent:
                    self._sent(batch, tree)
            if any(self._relabelled(tree) for tree in batch.trees):
                # A label was corrected since the look: where the files beside the takes belong is read
                # again first, at the next look.
                return
            # The files beside the takes go with what this run sent, also when a hold then stopped the rest.
            # A batch held back before this run gets only those that were never sent for its uploaded takes,
            # so that a take at the storage is never left without them, and a changed file stays held.
            held = self._holds.is_held(batch.plan.session_id)
            if sent_any or not held:
                self._send_group_files(batch, storage, settings, epoch)
            elif batch.files_owed:
                self._send_group_files(batch, storage, settings, epoch, never_sent_only=True)
            # The record follows the whole of the files beside the takes, and nothing of a batch held back
            # is called complete. Whether it is due is the ledger's word, not this loop having reached its end.
            if not held:
                self._send_batch_record(batch, storage, settings, epoch)
        finally:
            # Progress noted since the last write is written now, so a stop loses none of it.
            try:
                self._ledger.save(batch.plan.session_id)
            except OSError as error:
                logger.error("the upload record could not be written (%s)", type(error).__name__)

    def _relabelled(self, tree: _Tree) -> bool:
        """Whether a label correction of the take's batch was reported since its task was read: the task it
        is filed under may no longer be its own, and nothing is sent under it."""
        with self._guard:
            return self._labels.get(tree.session_id, 0) != tree.labels

    def _corrected_since(self, tree: _Tree) -> bool:
        """Whether this very take's label was corrected since its task was read. A correction of another take
        of its batch leaves what was sent of this one as good as it was."""
        with self._guard:
            return self._corrected.get((tree.session_id, tree.location), 0) > tree.labels

    def _aside_due(self, tree: _Tree) -> bool:
        """Whether a take or copy that was set aside is tried again now: its wait is over, or Upload now was
        pressed since."""
        aside = self._aside[(tree.section, tree.location)]
        with self._guard:
            pressed = self._presses != aside.press
        return pressed or self._clock() >= aside.again

    def _set_aside(self, tree: _Tree, kind: str, presses: int) -> bool:
        """Set a take or copy aside whose send failed for a cause in its own files, and say whether the run
        goes on; False for any other failure, which is not this take's.

        It is named in the log and tried again after a wait that grows. One that was set aside before says
        nothing new. A row of different takes failing so, with nothing sent between them, is taken for the
        disk or the storage: the last of them is set aside too, and the run ends with that failure. A take
        and its copy count once, and it does not matter which of the two causes each failed with.

        ``presses`` is how often Upload now had been pressed when the try began: a press made while it
        failed is later than it, and tries the take again at once.
        """
        if kind not in _ASIDE_REASONS:
            return False
        key = (tree.section, tree.location)
        before = self._aside.get(key)
        tries = before.tries + 1 if before is not None else 1
        with self._guard:
            # Nothing is being tried again any more: the next take starts with a clean line on the page.
            self._retry = None
        self._aside[key] = _Aside(kind, tries, self._clock() + _aside_wait(tries), presses)
        self._odd_changes += 1
        # Its folder is a path, and paths belong in the log: the page says how many, never which.
        shown = str(tree.directory).encode("unicode_escape").decode("ascii")
        logger.warning("a take is set aside and not uploaded (%s): %s", _ASIDE_REASONS[kind], shown)
        if before is not None:
            return True
        # One set aside longer ago than the longest wait before a take is tried again is no part of a row:
        # a bad take in the morning and one in the afternoon are two takes, not a failing disk.
        now = self._clock()
        recent = {at: when for at, when in self._aside_row.items() if now - when <= _COME_BACK_CAP_SECONDS}
        recent[tree.location] = now
        self._several = len(recent) >= _ASIDE_IN_A_ROW
        # A stop starts the count anew, so that a press carries on past the takes it set aside.
        self._aside_row = {} if self._several else recent
        return not self._several

    def _sent(self, batch: _Batch, tree: _Tree) -> None:
        """Count one take or copy as sent, for the page."""
        # Something of another take arrived: the takes set aside before it were their own doing.
        self._aside_row = {}
        if self._aside.pop((tree.section, tree.location), None) is not None:
            # No part of what the row counts as going: the next look counts it with the others.
            self._odd_changes += 1
            with self._guard:
                self._stops_in_a_row = 0
            return
        with self._guard:
            row = batch.row
            if tree.section == TAKES:
                row.takes_uploaded += 1
            else:
                row.copies_uploaded += 1
            row.bytes_uploaded += self._size(tree)
            row.uploaded_at = _now()
            # Something got through: the storage answers, so the next stop is the first of its row again.
            self._stops_in_a_row = 0

    def _note(self, tree: _Tree, entry: dict[str, Any], save: bool = True) -> None:
        """Write a take's or copy's record; a ledger that cannot be written stops the upload."""
        try:
            self._ledger.record(tree.session_id, tree.section, tree.location, entry, save=save)
        except OSError as error:
            logger.error("the upload record could not be written (%s)", type(error).__name__)
            raise _LocalFailure(RECORD) from None

    def _send_tree(
        self, tree: _Tree, storage: client.Storage, settings: UploadSettings, may_list: bool, epoch: int
    ) -> bool:
        """Send one take or copy: every file not already sent, then the list of its files, which says it is
        complete. Files sent by an earlier run that have not changed since are not sent again, when it sent
        them to the destination these settings name: a file that lies at another bucket, folder or storage is
        not there, and the list would say that it is.

        Returns whether it is now recorded as uploaded. It is not when what was sent is no longer what is on
        disk: a file changed since it was read, or the take was reported as rewritten meanwhile (a corrected
        task). It then stays part-way and is sent again.
        """
        rule = why_held(tree.directory)
        if rule == UNLISTED:
            # No file was found, which a directory that cannot be listed looks like too: that one raises
            # here and is tried again, and only a take with truly nothing to send is held.
            self._files_of(tree)
        if rule is not None or self._odd.get((TAKES, tree.location)):
            # A file with a second name, or a name with a control character, appeared since the batch was
            # looked at: the take is held whole, and its copy with it, from now on.
            return self._hold_tree(tree, rule)
        prefix = object_name(settings.folder(tree.folder), tree.place)
        # Read before the first file is looked at: a report that arrives from here on is seen at the end.
        changes = self._ledger.changes(tree.session_id, tree.location)
        if self._corrected_since(tree):
            # Asked after that count was read, so a correction is seen here or at the end. The take waits
            # for the next look, which reads its task again.
            return False
        # Where the files go, as the digest the records keep: progress is noted for it and read back for it
        # only, and only under the task the take is filed under.
        here = settings.destination_digest()
        done = sent_there(self._ledger.entry(tree.session_id, tree.section, tree.location), here, tree.task)
        listed: list[dict[str, Any]] = []
        sent_now = 0
        saved_at = time.monotonic()
        for name, path in self._files_of(tree):
            self._gate(epoch)
            try:
                found = os.stat(path)
            except OSError as error:
                logger.error("a recording's file could not be read (%s)", type(error).__name__)
                raise _LocalFailure(DISK) from None
            known = done.get(name)
            if known is not None and known[:2] == [found.st_size, found.st_mtime_ns]:
                digest = known[2]
            else:
                digest = self._send_file(storage, object_name(prefix, name), path, found.st_size, settings, epoch)
                done[name] = [found.st_size, found.st_mtime_ns, digest]
                sent_now += 1
                due = time.monotonic() - saved_at >= _PROGRESS_SAVE_SECONDS
                self._note(tree, part_way(tree.episode_id, done, here, tree.task), save=due)
                saved_at = time.monotonic() if due else saved_at
            listed.append({"name": name, "bytes": found.st_size, "sha256": digest})
        if not listed:
            # Nothing of it could be listed to be sent: a take is never called uploaded with no file in it.
            return self._hold_tree(tree, UNLISTED)
        if may_list:
            self._compare_listing(storage, prefix, listed, tree, here, epoch, sent_now)
        total = sum(file["bytes"] for file in listed)
        manifest = json.dumps(
            {"take": tree.place, "files": listed, "bytes": total}, indent=1, sort_keys=True
        ).encode()
        record_name = object_name(settings.folder(tree.folder), RECORDS_AREA, f"{tree.place}.json")
        if self._corrected_since(tree):
            # Corrected while its files went: no record calls what lies under the task it had a take.
            self._note(tree, part_way(tree.episode_id, {}, here, tree.task))
            return False
        self._retrying(lambda: storage.put(record_name, manifest), epoch)
        try:
            still, same = self._still_as_sent(tree, done)
        except _LocalFailure:
            # Its record is at the storage under this task all the same: noted before it is set aside.
            self._left_behind(tree, here)
            raise
        if not same:
            # A file was rewritten, added or removed while the take was sent: what did not change is kept.
            self._note(tree, part_way(tree.episode_id, still, here, tree.task))
            self._left_behind(tree, here)
            return False
        uploaded = {
            "state": UPLOADED,
            "episode_id": tree.episode_id,
            "files": len(listed),
            "bytes": total,
            "sha256": hashlib.sha256(manifest).hexdigest(),
            "uploaded_at": _now(),
            "destination": settings.revision,
            # Where it lies, as the digest the files beside it and the batch's own record keep, and what
            # became of it: files are owed only where a take is, and the record is made from these, also
            # once the take's data is gone from this computer.
            SENT_TO: here,
            "outcome": tree.outcome,
            # The segment it is filed under there: its name at the storage is made from this, not from the
            # task the take has on disk by then.
            TASK: tree.task,
        }
        try:
            recorded = self._ledger.record_uploaded(
                tree.session_id, tree.section, tree.location, uploaded, changes
            )
        except OSError as error:
            logger.error("the upload record could not be written (%s)", type(error).__name__)
            raise _LocalFailure(RECORD) from None
        if not recorded:
            # Reported as rewritten while it was sent: nothing of it is taken as sent, and it goes again whole.
            self._note(tree, part_way(tree.episode_id, {}, here, tree.task))
            self._left_behind(tree, here)
        return recorded

    def _files_of(self, tree: _Tree) -> list[tuple[str, Path]]:
        """The files of a take or copy to send. A folder of it that cannot be listed is the take's own file
        that cannot be read: sent without that folder, the take would be recorded as whole."""
        try:
            return take_files(tree.directory)
        except OSError as error:
            logger.error("a recording's folder could not be listed (%s)", type(error).__name__)
            raise _LocalFailure(DISK) from None

    def _left_behind(self, tree: _Tree, here: str) -> None:
        """Note, for a take or copy whose record reached the storage and is not kept, that it lies there
        under the task it had: should it go under another, the batch's record must name that copy.

        Noted whether or not a correction was reported: the correction's route writes the take first and
        reports it afterwards, so a take finished in between is not known to be corrected yet. Sent again
        under the same task, it names nothing (``_filed``). A ledger that cannot be written stops the upload.
        """
        try:
            self._ledger.left_behind(tree.session_id, tree.section, tree.location, here, tree.task)
        except OSError as error:
            logger.error("the upload record could not be written (%s)", type(error).__name__)
            raise _LocalFailure(RECORD) from None

    def _hold_tree(self, tree: _Tree, rule: str | None) -> bool:
        """Hold a take or a copy that turned out, at its send, not to be sendable as it is; returns False, as
        the send of something that was not recorded as uploaded does. ``rule`` is why, or None for a copy that
        is held only because its take is. The batch is planned again, so that the page says it."""
        if rule is not None:
            self._log_held(tree.directory, rule)
        self._odd[(tree.section, tree.location)] = True
        self._odd_changes += 1
        self._plans.pop(tree.session_id, None)
        return False

    def _still_as_sent(self, tree: _Tree, done: dict[str, list[Any]]) -> tuple[dict[str, list[Any]], bool]:
        """What of a take is on disk now exactly as it was when it was sent, by size and time: the records of
        the files that are, and whether that is every file sent and every file there is."""
        now: dict[str, list[int]] = {}
        for name, path in self._files_of(tree):
            try:
                found = os.stat(path)
            except OSError:
                # Gone since the listing: it is not as it was sent.
                continue
            now[name] = [found.st_size, found.st_mtime_ns]
        still = {name: done[name] for name, seen in now.items() if name in done and done[name][:2] == seen}
        return still, len(still) == len(now) == len(done)

    def _compare_listing(
        self,
        storage: client.Storage,
        prefix: str,
        listed: list[dict[str, Any]],
        tree: _Tree,
        destination: str,
        epoch: int,
        sent_now: int,
    ) -> None:
        """With a key that may list, compare the names and sizes at the storage with what was sent.

        A listing that differs is read again a few times, after short waits that a stop cuts short, before
        it is believed: the files were all accepted, and a listing can be behind. Only a difference that
        stays forgets the take's progress, so that it is sent again whole. Reading is all a recheck does.
        ``destination`` is the digest of where it was sent, which its record keeps; ``sent_now`` is how many
        of the files this run sent, the rest having been sent by an earlier one.
        """
        reads = 0
        # One transport allowance for every read, so that rereading does not multiply the tries.
        used = [1]
        while True:
            found, pages = self._retrying(lambda: storage.listing(f"{prefix}/"), epoch, used=used)
            reads += 1
            absent = sum(f"{prefix}/{file['name']}" not in found for file in listed)
            wrong = sum(found.get(f"{prefix}/{file['name']}", file["bytes"]) != file["bytes"] for file in listed)
            if not absent and not wrong:
                if reads > 1:
                    logger.info("the storage's listing agreed on read %d", reads)
                return
            # Counts only: no name, address or key goes to the log.
            logger.warning(
                "the storage's listing differs from what was sent (list_objects_v2, read %d, %d page(s), "
                "%d absent, %d of the wrong size, %d sent now, %d sent earlier)",
                reads,
                pages,
                absent,
                wrong,
                sent_now,
                len(listed) - sent_now,
            )
            if reads > len(_RECHECK_SECONDS):
                break
            self._sleep(_RECHECK_SECONDS[reads - 1], epoch)
        self._note(tree, part_way(tree.episode_id, {}, destination, tree.task))
        raise client.StorageError(client.DAMAGED, "ListingDiffers")

    def _read(self, path: Path, offset: int, length: int) -> bytes:
        """``length`` bytes of a recording's file from ``offset``; the file is opened for reading only."""
        try:
            with open(path, "rb") as handle:
                data = os.pread(handle.fileno(), length, offset)
        except OSError as error:
            logger.error("a recording's file could not be read (%s)", type(error).__name__)
            raise _LocalFailure(DISK) from None
        if len(data) != length:
            # Shorter than it was a moment ago: not a file to vouch for.
            logger.error("a recording's file changed while it was read")
            raise _LocalFailure(DISK)
        return data

    def _send_file(
        self, storage: client.Storage, name: str, path: Path, size: int, settings: UploadSettings, epoch: int
    ) -> str:
        """Send one file and return the SHA-256 of what was sent: whole when it fits one part, else in parts."""
        part = max(settings.part_size_mb * self._megabyte, -(-size // client.MAX_PARTS))
        if size <= part:
            data = self._read(path, 0, size)
            self._retrying(lambda: storage.put(name, data), epoch)
            return hashlib.sha256(data).hexdigest()
        attempt = 1
        while True:
            try:
                return self._send_in_parts(storage, name, path, size, part, epoch)
            except client.StorageError as failure:
                # The storage lost track of the parts: the file is started over, a few times at most.
                if failure.kind != client.BROKEN_PARTS or attempt >= settings.attempts:
                    raise
                attempt += 1

    def _send_in_parts(
        self, storage: client.Storage, name: str, path: Path, size: int, part: int, epoch: int
    ) -> str:
        """Send a large file part by part, several at once, and join them. Whatever ends it early abandons the
        parts, so nothing is left at the storage; if that cannot be done now, the next run does it."""
        digest = hashlib.sha256()
        for offset in range(0, size, _DIGEST_BLOCK):
            self._gate(epoch)
            digest.update(self._read(path, offset, min(_DIGEST_BLOCK, size - offset)))
        attempt = self._retrying(lambda: storage.start_parts(name), epoch)
        noted = self._in_flight(name, attempt)
        in_flight: deque[tuple[Future, threading.Event]] = deque()
        results: list[tuple[str, bytes]] = []
        try:
            for number, offset in enumerate(range(0, size, part), start=1):
                # Before each part: during a take the parts in flight finish and no new one starts.
                self._gate(epoch)
                while len(in_flight) >= self._parts_at_once:
                    results.append(self._await(in_flight.popleft(), epoch))
                length = min(part, size - offset)
                in_flight.append(
                    self._spawn(
                        lambda number=number, offset=offset, length=length: self._send_part(
                            storage, name, attempt, number, path, offset, length, epoch
                        )
                    )
                )
            while in_flight:
                results.append(self._await(in_flight.popleft(), epoch))
            tags, checksums = [tag for tag, _sum in results], [checksum for _tag, checksum in results]
            self._retrying(lambda: storage.finish_parts(name, attempt, tags, checksums), epoch)
        except BaseException:
            # Parts still in flight are left to end by themselves: to wait for them would be to wait for a
            # storage that may have stopped answering. The storage refuses them once the file is abandoned.
            self._abandon(storage, noted)
            raise
        self._landed(noted)
        return digest.hexdigest()

    def _abandon(self, storage: client.Storage, noted: dict[str, str]) -> None:
        """Have the storage drop a file in parts, unless the backend is closing.

        When it is closing, or the storage does not answer before it closes, or the request fails, the file
        stays noted in the state, and the next run abandons it before it sends anything.
        """
        if self._closing.is_set():
            return
        outcome, finished = self._spawn(lambda: storage.abandon_parts(noted["name"], noted["attempt"]))
        try:
            while not finished.wait(_STEP_SECONDS):
                if self._closing.is_set():
                    return
                # More than a moment: the page is told that the storage is being waited for.
                self._settling = True
        finally:
            self._settling = False
        if outcome.exception() is None:
            self._landed(noted)

    def _send_part(
        self,
        storage: client.Storage,
        name: str,
        attempt: str,
        number: int,
        path: Path,
        offset: int,
        length: int,
        epoch: int,
    ) -> tuple[str, bytes]:
        """Send one part from its own thread and return its tag and checksum."""
        data = self._read(path, offset, length)
        tag = self._retrying(lambda: storage.put_part(name, attempt, number, data), epoch, own_thread=False)
        return tag, client.md5_of(data)

    def _group_states(
        self, plan: BatchPlan, trees: list[_Tree], here: str, with_uploads_only: bool = False
    ) -> Iterator[tuple[str, str, str, dict[str, str], list[tuple[str, Path]]]]:
        """Each group of a batch that is on this computer, once for each task its takes are filed under: its
        name in the record, its folder and its place there, the digests last sent to ``here`` and its files
        on disk. They are those of :meth:`_groups`; ``with_uploads_only`` takes only the groups of what there
        is to send that hold a take or copy recorded as uploaded to ``here``."""
        listed = self._listed(plan.session_id, here)
        groups = self._groups(plan, listed, among=trees if with_uploads_only else None)
        # Only what the recorder itself wrote beside the takes, by its own record; for aligned copies, what the
        # aligner carries over. A note or any other file someone put there is not sent.
        written = recorder_group_names(plan.session_path)
        for folder, location, directory, aligned in sorted(groups, key=lambda group: group[:2]):
            if not directory.is_dir():
                # Gone with its takes: nothing of it can be sent, and nothing is noted as sent.
                continue
            name = f"{folder}:{location}"
            files = list(group_files(directory, ALIGNED_GROUP_NAMES if aligned else written))
            yield name, folder, location, self._ledger.group(plan.session_id, name, here), files

    def _group_files_never_sent(self, plan: BatchPlan, trees: list[_Tree], here: str) -> Iterator[str]:
        """The files beside the takes a batch has at ``here`` that have no record of being sent there."""
        for _name, _folder, _location, sent, files in self._group_states(plan, trees, here, True):
            yield from (file for file, _path in files if file not in sent)

    def _send_group_files(
        self,
        batch: _Batch,
        storage: client.Storage,
        settings: UploadSettings,
        epoch: int,
        never_sent_only: bool = False,
    ) -> None:
        """Send the files beside a batch's takes that describe them all, to each folder its takes went to.

        They are sent after the takes and again whenever they changed, and remembered for the destination
        they went to, also for a group whose takes left this computer since. ``never_sent_only`` is for a
        batch held back: only beside takes that are uploaded, and only a file with no record there, so that
        a changed one stays held.
        """
        here = settings.destination_digest()
        states = self._group_states(batch.plan, batch.trees, here, never_sent_only)
        for name, folder, location, sent, files in states:
            now: dict[str, str] = dict(sent) if never_sent_only else {}
            for file, path in files:
                if never_sent_only and file in sent:
                    continue
                self._gate(epoch)
                data = self._read_whole(path)
                now[file] = hashlib.sha256(data).hexdigest()
                if sent.get(file) != now[file]:
                    target = object_name(settings.folder(folder), location, file)
                    self._retrying(lambda data=data, target=target: storage.put(target, data), epoch)
            # Noted also for a group with no such file: the batch's record waits for every group's word.
            if now != sent or not self._ledger.group_sent(batch.plan.session_id, name, here):
                try:
                    self._ledger.record_group(batch.plan.session_id, name, here, now)
                except OSError as error:
                    logger.error("the upload record could not be written (%s)", type(error).__name__)
                    raise _LocalFailure(RECORD) from None

    def _listed(self, session_id: str, here: str) -> dict[str, dict[str, dict[str, Any]]]:
        """What the ledger holds as uploaded whole to the destination whose digest is ``here``: the takes and
        the copies of a batch, by section and location (see :func:`_counts_as_listed`)."""
        return {
            section: {
                location: entry
                for location, entry in self._ledger.uploaded(session_id, section).items()
                if _counts_as_listed(section, location, entry, here)
            }
            for section in SECTIONS
        }

    def _groups(
        self,
        plan: BatchPlan,
        listed: dict[str, dict[str, dict[str, Any]]],
        among: list[_Tree] | None = None,
    ) -> set[tuple[str, str, Path, bool]]:
        """Every place whose files belong with a batch at the storage: the folder it is in, its name there
        (a task, then the group), the group's directory, and whether it is a group of time-aligned copies.
        A group whose takes are filed under several tasks is one place under each, so that the files beside
        the takes are beside them under every task.

        Only those of a take or copy ``listed`` as already there, under the task the ledger says it was filed
        under, whose own directory may be gone: a place with no take of the batch at the storage gets none
        of its files, whether its takes are still to send, held back or set aside. ``among`` keeps of the
        listed ones only those that are among these trees.
        """
        root = plan.session_path.parent
        groups: set[tuple[str, str, Path, bool]] = set()
        wanted = None if among is None else {(tree.section, tree.location) for tree in among}
        for location, entry in listed[TAKES].items():
            if wanted is None or (TAKES, location) in wanted:
                place = place_under(entry.get(TASK), location).rsplit("/", 1)[0]
                groups.add((FOLDER_OF_OUTCOME[entry["outcome"]], place, root / location.rsplit("/", 1)[0], False))
        for location, entry in listed[ALIGNED].items():
            if wanted is None or (ALIGNED, location) in wanted:
                place = place_under(entry.get(TASK), location).rsplit("/", 1)[0]
                groups.add((ALIGNED_FOLDER, place, root / f"{location.rsplit('/', 1)[0]}_aligned", True))
        return groups

    def _still_open(
        self,
        batch: _Batch,
        listed: dict[str, dict[str, dict[str, Any]]],
        settings: UploadSettings,
        held: bool,
        awaited: int,
    ) -> str | None:
        """Why a batch may not be called complete, None when it may: something of it may still come, or
        nothing of it is at the destination ``listed`` was read for. The one statement of it: a new reason is
        one more line, before the questions asked of the disk. A listed take holds nothing. ``held`` and
        ``awaited`` (the copies the aligner still owes) are handed in as :meth:`_due_record` read them."""
        plan = batch.plan
        # Open, or not yet seen to have ended: a take may still be recorded into it.
        if batch.ended is not True:
            return _OPEN
        # A record that cannot be read is a take nobody can account for.
        if plan.unreadable:
            return _OPEN
        # Nothing of it is there: such a batch, a practice batch among them, has no record.
        if not listed[TAKES]:
            return _OPEN
        # A pending take may be recovered, a held one is sent once its file is put right, and one whose
        # data is not where its record says may be found again.
        sent = {entry["episode_id"] for entry in listed[TAKES].values()}
        if any(why in (PENDING, ODD, MISSING) for episode, why in plan.skipped.items() if episode not in sent):
            return _OPEN
        # Held since the batch was planned: a take found so at its send, or a copy.
        if any(
            self._odd.get((section, take.location)) and take.location not in listed[section]
            for take in plan.takes
            for section in SECTIONS
        ):
            return _OPEN
        # Still to send, part-way, or lying at an earlier destination.
        if any(tree.location not in listed[tree.section] for tree in batch.trees):
            return _OPEN
        # Held back by an operator, or by a mark nobody can look at: nothing more of it is sent, and a
        # release makes it whole again. The look, the send's list of work and one batch's send each leave a
        # held batch's record out too, on purpose: none of them is the one that decides it.
        if held:
            return _OPEN
        # A copy the aligner still owes a kept take: one nothing tried yet, or one it tries again by itself.
        # A refusal, or a failure with no further try, releases the batch.
        if awaited:
            return _OPEN
        # A copy on this computer that is not at the storage: one made since the batch was looked at, and
        # one of a take whose own data is gone, are in no list above.
        root = plan.session_path.parent
        if settings.folder(ALIGNED_FOLDER) and any(
            entry["outcome"] == KEPT and location not in listed[ALIGNED] and _copy_on_disk(root, location)
            for location, entry in listed[TAKES].items()
        ):
            return _OPEN_ON_DISK
        return None

    def _batch_record(
        self, batch: _Batch, listed: dict[str, dict[str, dict[str, Any]]]
    ) -> tuple[bytes, list[str]]:
        """A complete batch's own record, with the folders it goes to, made from what is ``listed`` as
        uploaded.

        The takes it lists are the ledger's, not the disk's: one that was uploaded stays listed as it was
        sent when its data is removed from this computer. The content holds no time of its own, so the same
        batch gives the same bytes.
        """
        takes, copies = listed[TAKES], listed[ALIGNED]
        uploaded = []
        for location in sorted(takes):
            entry = takes[location]
            take = {"episode": entry["episode_id"], "outcome": entry["outcome"]}
            take.update(self._filed(batch, TAKES, location, entry))
            if location in copies:
                copy = self._filed(batch, ALIGNED, location, copies[location])
                if copy["take"] == take["take"]:
                    # Named as its take is, in the folder for the copies: said once.
                    del copy["take"]
                    copy.pop("task", None)
                take["aligned_copy"] = copy
            uploaded.append(take)
        # Of the takes that stay on the station only how many, by why: nothing that names one leaves it.
        sent = {take["episode"] for take in uploaded}
        not_sent = _tally(why for episode, why in batch.plan.skipped.items() if episode not in sent)
        copied = sum("aligned_copy" in take for take in uploaded)
        record = {
            BATCH_RECORD_MARK: 1,
            "batch": batch.plan.session_id,
            "uploaded": uploaded,
            "counts": {
                "takes": len(uploaded) + sum(not_sent.values()),
                "uploaded": _tally(take["outcome"] for take in uploaded),
                "not_sent": not_sent,
                "aligned_copies": copied,
            },
        }
        # Every folder something of it lies in, from the same records: the same whatever the disk holds now.
        folders = {FOLDER_OF_OUTCOME[take["outcome"]] for take in uploaded} | (
            {ALIGNED_FOLDER} if copied else set()
        )
        return json.dumps(record, indent=1, sort_keys=True).encode(), sorted(folders)

    def _filed(self, batch: _Batch, section: str, location: str, entry: dict[str, Any]) -> dict[str, Any]:
        """What a batch's record says of where one uploaded take or copy lies and what vouches for it: its
        name under its folder (``take``), the task segment in it when it has one (``task``), and under
        ``superseded`` the names an earlier sending of it was left at, which the station cannot remove."""
        here, task = entry.get(SENT_TO), entry.get(TASK)
        said = {"take": place_under(task, location), **_vouched(entry)}
        if task is not None:
            said["task"] = task
        earlier = self._ledger.earlier(batch.plan.session_id, section, location, here)
        left = sorted({place_under(was, location) for was in earlier} - {said["take"]})
        if left:
            said["superseded"] = left
        return said

    def _record_now(
        self, batch: _Batch, settings: UploadSettings, held: bool, awaited: int
    ) -> tuple[tuple[bytes, list[str], dict[str, Any], bool] | None, bool]:
        """What :meth:`_due_record` answers, worked out from the ledger and the disk as they are now, and
        whether that answer holds until something it is kept by changes."""
        session_id, here = batch.plan.session_id, settings.destination_digest()
        listed = self._listed(session_id, here)
        why = self._still_open(batch, listed, settings, held, awaited)
        if why is not None:
            return None, why != _OPEN_ON_DISK
        content, folders = self._batch_record(batch, listed)
        entry = {"sha256": hashlib.sha256(content).hexdigest(), SENT_TO: here, "folders": folders}
        noted = self._ledger.completed(session_id) or {}
        if all(noted.get(name) == value for name, value in entry.items()):
            return None, True
        # The files beside the takes are part of what the record vouches for: every group's must be noted
        # as sent. One that is not goes first while its directory is here; once only groups whose directory
        # is gone are left, nothing can say their files arrived, and the batch is not called complete.
        owed = [
            directory
            for folder, group, directory, _aligned in self._groups(batch.plan, listed)
            if not self._ledger.group_sent(session_id, f"{folder}:{group}", here)
        ]
        if owed and not any(directory.is_dir() for directory in owed):
            return None, False
        return (content, folders, entry, not owed), not owed

    def _due_record(
        self, batch: _Batch, settings: UploadSettings, *, fresh: bool = False
    ) -> tuple[bytes, list[str], dict[str, Any], bool] | None:
        """What a complete batch still owes the storage of its own record: its content, the folders it goes
        to, what the ledger keeps of it, and whether it may go now (not while a group's files are to go).
        None for a batch that is not complete, or whose record is at these folders with this content.

        Kept while what it is made from (``seen``) is the same; an answer only the disk decided is never
        kept, and ``fresh`` works it out now, as a send does. The hold and the awaited copies are read once,
        here, and the answer is worked out from those very readings: one read a second time could be kept
        under a reading it was not made from.
        """
        session_id = batch.plan.session_id
        held = self._holds.is_held(session_id)
        # A try that failed, or the last of them, changes this and nothing else that is seen here.
        awaited = sum(self._awaits_copy(take) for take in batch.plan.takes) if self._aligning else 0
        seen = (
            self._ledger.version(session_id),
            settings.destination_digest(),
            batch.ended,
            self._odd_changes,
            tuple((tree.section, tree.location) for tree in batch.trees),
            awaited,
            held,
        )
        kept = self._records.get(session_id)
        if not fresh and kept is not None and kept[0] is batch.plan and kept[1] == seen:
            return kept[2]
        due, holds = self._record_now(batch, settings, held, awaited)
        if holds:
            # Also what a send found: a look that kept another answer would hand the batch over again.
            self._records[session_id] = (batch.plan, seen, due)
        else:
            self._records.pop(session_id, None)
        return due

    def _may_publish(self, batch: _Batch, unlisted: int) -> bool:
        """Whether a batch's record worked out a moment ago may still go: no take it lists was reported as
        rewritten since ``unlisted`` was read, the batch is still ended and not held back, and its plan is the
        one the record was made from. Asked before each folder's request: any of these can change meanwhile."""
        with self._guard:
            open_session = self._open_session
        path = batch.plan.session_path
        return (
            self._ledger.unlisted(batch.plan.session_id) == unlisted
            and self._ended.ended(path, open_session)[0] is True
            and self._plan(path) is batch.plan
            and not self._holds.is_held(batch.plan.session_id)
        )

    def _send_batch_record(
        self, batch: _Batch, storage: client.Storage, settings: UploadSettings, epoch: int
    ) -> None:
        """Send a batch's own record to every folder something of it lies in, once the batch is complete.

        It goes after every take's record and the files beside the takes, so that it is never at the storage
        before what it vouches for, and again whenever what it says changed. A failure is raised like any
        other request's, and stops or holds uploading by the same rules.
        """
        session_id = batch.plan.session_id
        # Read before the takes' records are: a correction reported from here on is seen before a request.
        unlisted = self._ledger.unlisted(session_id)
        # Read now, like all the record is made from: the switch may have changed since the look.
        self._aligning = bool(settings.folder(ALIGNED_FOLDER)) and self._auto_alignment() is True
        due = self._due_record(batch, settings, fresh=True)
        if due is None or not due[3]:
            return
        content, folders, entry, _ready = due
        for folder in folders:
            self._gate(epoch)
            if not self._may_publish(batch, unlisted):
                # What was worked out is out of date: nothing more of it goes, and the next look plans anew.
                return
            self._sending_folder = folder
            name = object_name(settings.folder(folder), RECORDS_AREA, f"{session_id}{BATCH_RECORD_SUFFIX}")
            self._retrying(lambda name=name: storage.put(name, content), epoch)
        try:
            # Not recorded when a take it lists was reported as rewritten meanwhile: it follows that take.
            recorded = self._ledger.record_completed(session_id, {**entry, "at": _now()}, unlisted)
        except OSError as error:
            logger.error("the upload record could not be written (%s)", type(error).__name__)
            raise _LocalFailure(RECORD) from None
        with self._guard:
            # Said at once, not at the next look: nothing of the batch waits any more.
            batch.row.record_due = not recorded

    def _read_whole(self, path: Path) -> bytes:
        """A small file's content; a recording's file is opened for reading only."""
        try:
            return path.read_bytes()
        except OSError as error:
            logger.error("a recording's file could not be read (%s)", type(error).__name__)
            raise _LocalFailure(DISK) from None
