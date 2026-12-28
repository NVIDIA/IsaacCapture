# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The gloves at this station: whose calibration files capture runs with, and the glove maker's guided
calibration.

The glove maker's software calibrates a pair of gloves to one operator's hands and writes a file for each hand.
CaptureServer keeps those files in one folder and gives the chosen two to the glove plugin when a capture
session starts, so a session runs with one operator's pair for its whole life. This service keeps capture in
step with the operator in use: it asks CaptureServer which files it offers, takes the operator's pair by name
(glove_pairs.py), and has capture restarted when another pair is to be loaded.

The operator in use is the one whose take was last asked for. Nothing else changes it: a page that says who
its operator is has that operator's pair looked up and shown, and capture is left alone. Capture is restarted
for the gloves only when a take is asked for by an operator whose pair is not the one loaded, when the pair
of the operator in use is found to have changed, in CaptureServer's list or in the folder itself, and around
a guided calibration; never under a take, and for one operator at a time: while capture is away for one
operator's pair, or has only just come back with it, another operator's take does not have it restarted
again. That hold ends by itself when no session comes to run, so a pair capture cannot start with gives way
to the next operator's; and the operator refused first meanwhile is served first afterwards. Files are told
changed by their bytes, not by their times. An answer CaptureServer could not give is never taken for "this
operator has no pair": what is loaded is kept, and CaptureServer is asked again.

It also runs CaptureServer's guided calibration for the page. CaptureServer runs a calibration or a capture
session, never both, and the backend holds the capture session, so the service gives the session up for the
calibration and brings it back whatever becomes of the calibration: finished, failed, cancelled, or left by a
page that went away. What the calibration made is saved under the operator's names, both files or neither.

A pair made with the glove maker's own software can be given in its place (``use_files``): it is stored under
the same names in the same way, never read for what it holds, and loaded like any pair found in the folder.
A pair is handed out the other way, to be carried to another station or kept: its bytes to a page
(``stored_file``), or copies of both files into a folder somebody names on this computer (``copy_out``).

Everything is asked on the event loop and answers from memory, except what is marked as awaiting CaptureServer
or the folder, and every such wait is bounded. Every sentence here is written for the operator, as in
glove_pairs.py; the ones the capture status and the station checklist show, on routes that need no token, name
no operator and no file.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import queue
import stat
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from websockets.exceptions import WebSocketException

from capture_server import protocol as p
from capture_server.client import (
    CalibrationEndedError,
    CalibrationStopped,
    CaptureClient,
    DeviceQueryError,
    ManusPluginConfig,
    RequestRejectedError,
    StoppedBeforeAcceptedError,
)
from recording_service import CalibrationAsset

from .capture_status import CaptureStatusMonitor
from .glove_pairs import (
    ARCHIVE_NAMES,
    CASE_CLASH,
    GIVEN_NOT_SENT,
    GIVEN_SLOW,
    HAND_REFUSED,
    LEFT,
    NO_OPERATOR,
    PUBLIC_PROBLEM,
    RIGHT,
    SIDES,
    TOO_LONG,
    Choice,
    CopyExists,
    FolderLook,
    NoPairToTake,
    Pair,
    SaveError,
    choose,
    copy_destination,
    given_files,
    look,
    offered_by,
    pair_for,
    refused_hands,
    save,
    save_given,
    stored_files,
    write_copies,
)
from .glove_step_words import station_title
from .reasons import quoted
from .recording_command import normalize_operator
from .setup_checks import GloveFact
from .stations import GLOVE_DEVICES

logger = logging.getLogger("isaaccapture.egocap.glove_service")

__all__ = ["GloveRefusal", "GloveService"]

#: How long CaptureServer is given to say which files it offers: longer than the ten seconds it allows itself
#: for the scan, so its own answer, "unavailable" included, is the one that is heard.
_CATALOG_SECONDS = 12.0
#: How long the folder is given to answer a look. One that does not is left alone until that look returns.
_FOLDER_SECONDS = 5.0
#: How long the folder is given to take a finished calibration's two files.
_SAVE_SECONDS = 30.0
#: How long after CaptureServer could not say what it has it is asked again.
_ASK_AGAIN_SECONDS = 5.0
#: How long a take that is asked for waits for one answer it needs: whether calibration is required, and which
#: pair its operator has. CaptureServer answers a healthy station in a fraction of this; a press of Record is
#: not kept waiting for one that does not.
_TAKE_WAIT_SECONDS = 1.5
#: How long after it began a look that a take stopped waiting for still answers that operator's next take:
#: longer than any look lasts, so the answer is there for a press made a moment after it came.
_LOOK_SERVES_SECONDS = 30.0
#: How long capture must have run, after this service restarted it or brought it back, before a take of
#: another operator may have it restarted again: long enough for the operator it came back for to see that it
#: runs and press Record.
_SETTLED_SECONDS = 3.0
#: How long a change of pair holds other operators' takes back while no session runs. After that, capture
#: that has not come back with one operator's pair may be restarted with another's: a pair capture cannot
#: start with must not keep the station without capture until somebody removes the files.
_HOLD_SECONDS = 30.0
#: How long the operator whose take was refused first while capture changed is served before anyone else,
#: from when capture is free for another change: long enough for someone told to record again in a moment to
#: press again, and no longer, since an operator who gave up holds the others for it once.
_TURN_SECONDS = 5.0
#: How much of a calibration file is read, from its beginning, to tell its bytes from another file's: more than
#: a calibration is expected to hold, so one is read whole, and a bound on what is read of a file that is none.
_HASHED_BYTES = 8 * 1024 * 1024
#: How long the recorder is given to end the batch when the calibration files capture runs with change. A
#: recorder that takes longer goes on ending it by itself; the take is not kept waiting for it.
_BATCH_SECONDS = 5.0
#: How long a calibration's start is asked again while CaptureServer is still letting go of the capture session.
_START_SECONDS = 10.0
_START_RETRY_SECONDS = 0.25
#: How long after a cancel CaptureServer is given to confirm the end: its own bound for stopping a worker that
#: does not answer is shorter.
_CANCEL_SECONDS = 30.0
#: How long a calibration goes on with no page asking after it before it is cancelled. The page asks about
#: twice a second while its dialog is open.
LEASE_SECONDS = 20.0
#: How long shutdown waits for a calibration to be cancelled on CaptureServer.
_CLOSE_SECONDS = 5.0
#: How long after capture is accepted again a station still counts as coming back, not as down: the devices
#: and the checklist take a moment to follow.
_BACK_GRACE_SECONDS = 5.0
#: How long capture that is away for the gloves counts as a station in use, not as one that is down. A guided
#: calibration of both gloves takes a few minutes; one left waiting longer than this is a station nobody
#: records at.
_PAUSE_SECONDS = 600.0
#: How many operators' looks are kept for the pages that show them.
_SHOWN_OPERATORS = 8

ENTER_OPERATOR = "enter an operator name first: glove calibration files are kept under it"
RESTARTING_WITH = "capture is restarting to load the operator's glove calibration"
RESTARTING_WITHOUT = "capture is restarting without glove calibration files, as the operator has none"
WAITING = "the glove calibration for {operator} is not loaded yet: {why}; capture then restarts for it"
LOOKING_UP = "the glove calibration for {operator} is being looked up; record again in a moment"
TAKE_UNSURE = (
    "the capture server could not say whether {operator} has glove calibration files ({reason}), so capture "
    "was left as it is; record again in a moment"
)
KEPT = (
    "the capture server could not say which glove calibration files it has now ({reason}); capture keeps the "
    "files it loaded, and the capture server is asked again"
)
#: Why CaptureServer has not said which files an operator has, where a sentence for a take quotes the reason.
NOT_YET = "it has not answered yet"
LOOK_FAILED = "the look failed; see the backend log"
ONLY_JUST_BACK = "capture has only just come back; record again in a moment"
TURN_KEPT = "a take that was asked for before this one is served first; record again in a moment"
FILES_CHANGED = (
    "the glove calibration files in the folder changed since capture loaded them; capture restarts between "
    "takes to load them as they are now"
)
NEW_BATCH_FIRST = "start a new batch first: this one was opened with another glove calibration"
CHECKING_COPY = "the glove calibration files are still being checked for the takes' copy; record again in a moment"
STORING_FILES = "glove calibration files are being stored for an operator; record again in a moment"
CALIBRATING = (
    "the gloves are being calibrated, so the cameras and tracking are paused; they come back when it is "
    "finished or cancelled"
)
COMING_BACK = "capture is coming back after the glove calibration"
BEGIN_REFUSED = (
    "the capture server refused the glove calibration files for {operator} when capture started, so capture "
    "runs without them; calibrate the gloves again"
)
BEGIN_REFUSED_UNLISTED = (
    "the capture server refused the glove calibration files for {operator} when capture started, since it "
    "cannot list the glove calibration files ({reason}), so capture runs without them; whoever looks after "
    "the station checks that folder"
)
NO_FOLDER_TO_SAVE = (
    "glove calibration cannot be saved from this page: the backend was not told where the glove calibration "
    "files are kept; whoever looks after the station sets that when starting it"
)
NO_FOLDER_TO_COPY = (
    "the glove calibration files cannot be copied into takes: the backend was not told where they are kept; "
    "whoever looks after the station sets that when starting it"
)
COPY_UNREADABLE = (
    "the glove calibration folder cannot be read, so takes cannot keep a copy of the files; whoever looks after "
    "the station checks that folder"
)
FILES_GONE = (
    "{names} is no longer in the glove calibration folder, so takes cannot keep a copy; calibrate the gloves "
    "again or put it back"
)
NO_FOLDER_TO_TAKE = (
    "glove calibration files cannot be taken from this page: the backend was not told where they are kept; "
    "whoever looks after the station sets that when starting it"
)
WHICH_GLOVE = "name the glove whose file is wanted: left or right"
TAKE_NO_ANSWER = (
    "the glove calibration folder is not answering, so the files could not be read; whoever looks after the "
    "station checks that folder"
)
COPY_SLOW = (
    "that folder did not take the copy in time; the files may still arrive there, so look in the folder before "
    "trying again"
)
COPY_STILL_OUT = (
    "a copy sent to a folder earlier has still not been answered, so no other is sent after it; check that "
    "folder, or restart the backend"
)
COPY_STOPPING = "the backend is stopping, so no copy was written"
ALREADY_CALIBRATING = "the gloves are already being calibrated"
NO_RUN = "no glove calibration has been started"
ANOTHER_RUN = "another glove calibration has taken the place of the one this page shows"
RUN_ENDED = "that glove calibration has ended"
NOT_STARTED_YET = "the calibration has not reached its first step yet"
STALE_STEP = "that step is no longer the one waiting for you; the page shows the current step"
ENDED_FIRST = "the calibration ended before the step was started"
SAVED = "{operator}'s glove calibration is saved for both gloves; capture loads it whenever {operator} records"
SAVED_UNUSABLE = "{operator}'s glove calibration was saved, but it cannot be loaded: {problem}"
SAVE_SLOW = (
    "the calibration finished, but the glove calibration folder did not take its files in time; if it takes "
    "them later, capture restarts between takes to load them; whoever looks after the station checks that folder"
)
SAVE_NOT_SENT = (
    "the calibration finished, but the glove calibration folder is not answering, so its files were not saved "
    "and the calibration there was before stays; whoever looks after the station checks that folder"
)
CANCELLED = "the calibration was cancelled; nothing was saved, and the calibration there was before stays"
PAGE_GONE = (
    "the calibration was cancelled because the page that started it stopped answering; nothing was saved, and "
    "the calibration there was before stays"
)
SERVER_CANCELLED = (
    "the capture server ended the calibration, as it does when it is stopped or restarted; nothing was saved, "
    "and the calibration there was before stays"
)
FAILED = (
    "the glove software did not complete the calibration ({reason}); nothing was saved, and the calibration "
    "there was before stays"
)
UNCERTAIN = (
    "the capture server could not establish what the glove software did ({reason}); nothing was saved, and "
    "the gloves may still be in use: restart the capture server if capture does not come back"
)
LOST = "the connection to the capture server was lost during the calibration; nothing was saved"
NO_REPLY_TO_CANCEL = (
    "the capture server did not confirm that the calibration stopped; nothing was saved: restart the capture "
    "server if capture does not come back"
)
INCOMPLETE = "the calibration finished without a file for each glove; nothing was saved"
NOT_AVAILABLE = "glove calibration is not available on this capture server ({reason})"
SERVER_BUSY = (
    "the capture server is still busy with another session ({reason}); try again in a moment, and restart the "
    "capture server if this repeats"
)
NOT_REACHED = (
    "the capture server could not be reached to calibrate the gloves; check that it is running, then try again"
)
UNEXPECTED = "the calibration stopped unexpectedly; see the backend log"
#: What the station checklist says of a pair that is loaded, on a route that needs no token.
PUBLIC_LOADED = "the operator's glove calibration is loaded"

#: The phases of a guided calibration, as the page reads them. The first is this service's own: capture is
#: being given up and CaptureServer asked. The next five are CaptureServer's. The last three are how it ended.
STARTING = "starting"
_PHASES = {
    p.CalibrationPhase.CONNECTING: "connecting",
    p.CalibrationPhase.AWAITING_STEP: "awaiting_step",
    p.CalibrationPhase.CAPTURING_STEP: "capturing_step",
    p.CalibrationPhase.SAVING: "saving",
    p.CalibrationPhase.STOPPING: "stopping",
}
SAVED_PHASE, CANCELLED_PHASE, FAILED_PHASE = "saved", "cancelled", "failed"
_ENDED = (SAVED_PHASE, CANCELLED_PHASE, FAILED_PHASE)

_SIDE_NAMES = {p.HandSide.LEFT: LEFT, p.HandSide.RIGHT: RIGHT}
#: A path that is never a file: what a session is told to copy for a hand that has no file loaded, so the
#: session's own record says the gloves had none.
_NEVER_A_FILE = Path(os.devnull)


def _records_gloves(devices: Collection[str] | None) -> bool:
    """Whether a take records with a glove, from the tracking devices it is said to record with: every take
    does unless it names its devices and names no glove, as the headset calibration's does."""
    return devices is None or not GLOVE_DEVICES.isdisjoint(devices)


#: What folder work answers when the folder did not answer in time.
_NO_ANSWER: Any = object()


def _refuses_the_files(reason: str) -> bool:
    """Whether CaptureServer's reason for refusing a start is its refusal of the selected calibration files.

    The protocol gives every refused configuration one code, so the sentence is all that tells them apart:
    each one ``capture_server.mcal_catalog.selection_refusal`` composes begins with these words.
    """
    return reason.startswith("calibration file")


class GloveRefusal(Exception):
    """Why a request about the gloves is not carried out: an HTTP status and the operator's sentence."""

    def __init__(self, status: int, detail: str, exists: tuple[str, ...] = ()) -> None:
        """Keep the status and the sentence; ``exists`` names the hands whose files a copy found in its folder
        already, which a page may ask to replace."""
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.exists = exists


@dataclass(eq=False)
class _Run:
    """One guided calibration, from the request that started it to its end."""

    id: str
    #: The pair it is saved as when it completes.
    pair: Pair
    phase: str = STARTING
    #: The hands whose gloves CaptureServer has found.
    gloves: tuple[str, ...] = ()
    #: The step waiting for the operator or being captured, as CaptureServer gave it.
    step: p.CalibrationStep | None = None
    elapsed: float | None = None
    #: Every step offered so far, by its token, in order: the page lists them as the software named them.
    offered: dict[str, p.CalibrationStep] = field(default_factory=dict)
    #: How it ended, as a sentence; None while it runs.
    message: str | None = None
    #: The client the calibration runs on, once there is one; its own connection, never the capture session's.
    client: CaptureClient | None = None
    #: Whether CaptureServer accepted the calibration, so steps can be confirmed.
    accepted: bool = False
    #: Set when this side asks for the calibration to end without completing; ``cancel_message`` is then what
    #: is said of it.
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    cancel_message: str = CANCELLED
    #: When a page last asked after it, on the monotonic clock.
    seen: float = 0.0
    #: Whether its two files were put in place under the operator's names, and what looking for the pair
    #: found afterwards.
    saved: bool = False
    found: Choice | None = None
    #: Whether capture has been asked to come back.
    handed_back: bool = False
    task: asyncio.Task[None] | None = None

    @property
    def active(self) -> bool:
        """Whether the calibration has not ended yet."""
        return self.phase not in _ENDED

    def end(self, phase: str, message: str) -> None:
        """Record how the calibration ended; the first ending stands."""
        if self.active:
            self.phase, self.message = phase, message
            self.step, self.elapsed = None, None

    def to_json(self, capture_running: bool) -> dict[str, Any]:
        """The wire form: where the calibration stands and every step offered so far. ``capture_back`` is
        true only once a capture session runs again, not as soon as one was asked for."""
        return {
            "id": self.id,
            "operator": self.pair.operator,
            "files": self.pair.to_json(),
            "phase": self.phase,
            "active": self.active,
            "gloves": list(self.gloves),
            "step": None if self.step is None else _step_json(self.step),
            "elapsed_seconds": self.elapsed,
            "offered": [_step_json(step) for step in self.offered.values()],
            "message": self.message,
            "capture_back": self.handed_back and capture_running,
        }


def _step_json(step: p.CalibrationStep) -> dict[str, Any]:
    """One step as the page shows it. ``instruction`` and ``software_title`` are the glove software's own
    words; ``title`` is the name the page shows, which is the station's own for a step it renames
    (glove_step_words.py) and the software's for every other."""
    return {
        "token": step.token,
        "side": _SIDE_NAMES[step.side],
        "index": step.index,
        "count": step.count,
        "title": station_title(step.title) or step.title,
        "software_title": step.title,
        "instruction": step.instruction,
        "mode": "motion" if step.mode is p.CalibrationStepMode.MOTION else "hold",
        "duration_seconds": step.duration_seconds,
        "continuous": step.continuous,
        "estimated_seconds": step.estimated_seconds,
    }


def _save_said(folder: Path, pair: Pair, made: dict[str, str]) -> str | None:
    """Save a pair and return the refusal's sentence, or None when it is in place; for a worker thread."""
    try:
        save(folder, pair, made)
    except SaveError as unsaved:
        return str(unsaved)
    return None


def _given_said(folder: Path, pair: Pair, files: dict[str, bytes]) -> str | None:
    """Store a given pair and return the refusal's sentence, or None when it is in place; for a worker thread."""
    try:
        save_given(folder, pair, files)
    except SaveError as unsaved:
        return str(unsaved)
    return None


def _taken(folder: Path, operator: str) -> dict[str, bytes] | SaveError:
    """Read an operator's pair to hand it out: its bytes per hand, or the refusal; for a worker thread."""
    try:
        return stored_files(folder, operator)
    except SaveError as nothing:
        return nothing


def _copied(
    destination: Path, pair: Pair, files: dict[str, bytes], replace: bool, station: Path, recordings: Path | None
) -> Path | SaveError:
    """Write copies of a pair into a named folder: the folder they are in, or the refusal; for a worker thread."""
    try:
        return write_copies(destination, pair, files, replace=replace, station=station, recordings=recordings)
    except SaveError as unwritten:
        return unwritten


def _folder_look(folder: Path, own: Pair, entry: p.DeviceEntry | None) -> FolderLook:
    """What the folder holds of the pair an operator's name selects from the catalog; for a worker thread.

    ``own`` is the pair a calibration is saved as. It is looked at first, as one of its files that is in the
    folder at all keeps the choice with it. A pair read under the other spelling is then looked at for
    itself, so what is said of a pair is always said of the files that were chosen.
    """
    seen = look(folder, own)
    chosen = pair_for(own.operator, offered_by(entry), seen.present)
    return seen if chosen == own else look(folder, chosen)


def _stamp(path: Path) -> tuple[int, int] | None:
    """A file's size and time of last change, or None where there is no file of that name: while both stay
    as they were, the file is taken to hold the bytes it held. Reads the folder; an error looking is an
    OSError."""
    try:
        found = path.stat()
    except FileNotFoundError:
        return None
    return (found.st_size, found.st_mtime_ns) if stat.S_ISREG(found.st_mode) else None


def _digest(path: Path) -> bytes:
    """The hash of a file's beginning, ``_HASHED_BYTES`` of it at most: with the file's size, what tells the
    bytes capture loaded from others put in their place under the same name. Reads the file; an error
    reading is an OSError."""
    with path.open("rb") as file:
        return hashlib.sha256(file.read(_HASHED_BYTES)).digest()


@dataclass(frozen=True)
class _Seen:
    """One calibration file as the folder showed it."""

    #: Its size and time of last change, by which a look knows whether to read it again.
    stamp: tuple[int, int]
    #: The hash of its beginning.
    digest: bytes

    @property
    def content(self) -> tuple[int, bytes]:
        """What the file holds, as far as it is told: its size and the hash of its beginning. The time is
        no part of it, so a file that was only touched holds what it held."""
        return self.stamp[0], self.digest


def _seen(path: Path, known: _Seen | None) -> _Seen | None:
    """A file as the folder shows it now, or None where there is no file of that name. It is read only when
    its size or time differ from ``known``, what the last look showed. Reads the folder; an error is an
    OSError."""
    stamp = _stamp(path)
    if stamp is None:
        return None
    # A folder may report another time for a file nobody wrote: only the bytes say whether it changed.
    if known is not None and known.stamp == stamp:
        return known
    return _Seen(stamp, _digest(path))


def _contents(files: tuple[_Seen | None, ...]) -> tuple[tuple[int, bytes] | None, ...]:
    """What each of some files holds, None for one that is not there: what two looks are compared by."""
    return tuple(None if file is None else file.content for file in files)


def _deliver(answer: asyncio.Future[Any], result: Any, failure: BaseException | None) -> None:
    """Give folder work's result, or its failure, to whoever waits for it; runs on the loop that asked."""
    if failure is None:
        answer.set_result(result)
    else:
        answer.set_exception(failure)


class _FolderThread:
    """Does folder work off the event loop, one piece at a time, in a thread that never holds the process.

    A folder on a network can stop answering in the middle of a call, and nothing ends that call. The thread
    is a daemon, so a backend that shuts down meanwhile exits without waiting for it, which the threads of an
    executor do not allow: the interpreter joins those as it exits.
    """

    def __init__(self) -> None:
        """Start nothing yet: the thread starts with the first piece of work."""
        self._jobs: queue.SimpleQueue[tuple[Any, ...] | None] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._closed = False

    def submit(self, work: Callable[..., Any], *args: Any) -> asyncio.Future[Any] | None:
        """Queue one piece of work and return the future of its result on the running loop; None once the
        thread is closed. Called on the event loop only."""
        if self._closed:
            return None
        loop = asyncio.get_running_loop()
        answer: asyncio.Future[Any] = loop.create_future()
        self._jobs.put((loop, answer, work, args))
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="glove-folder", daemon=True)
            self._thread.start()
        return answer

    def _run(self) -> None:
        """Do each piece of work in turn and hand what came of it to the loop that asked."""
        while (job := self._jobs.get()) is not None:
            loop, answer, work, args = job
            try:
                result, failure = work(*args), None
            except BaseException as exc:  # noqa: BLE001 -- whatever it is, it is for whoever asked
                result, failure = None, exc
            try:
                loop.call_soon_threadsafe(_deliver, answer, result, failure)
            except RuntimeError:
                # The loop that asked is closed: the backend has stopped, and nobody is left to tell.
                return

    def close(self) -> None:
        """Take no more work. Work that was not begun is answered as a folder that did not answer, and the
        thread ends once it is idle; work under way is left behind with it. Called on the event loop."""
        self._closed = True
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            # Only the end mark of an earlier close is not a piece of work.
            if job is not None:
                job[1].set_result(_NO_ANSWER)
        self._jobs.put(None)


@dataclass
class _Pause:
    """Capture away because this service asked for it: restarted for a pair, or given up for a calibration."""

    #: When it was asked, on the monotonic clock.
    since: float
    #: Whether the session that ran has been ended. Until then a session still runs, which is not capture
    #: having come back.
    gone: bool = False
    #: When capture was first seen accepted again, and the session it was accepted as; None until then.
    back: float | None = None
    session: str | None = None


class _StartRefused(Exception):
    """CaptureServer did not start the calibration; the message is the operator's sentence."""


class GloveService:
    """Keeps capture running with the calibration files of the operator in use, and runs a guided calibration."""

    def __init__(
        self,
        *,
        monitor: CaptureStatusMonitor,
        plugins: tuple[p.PluginType, ...],
        capture_server_url: str,
        folder: Path | None,
        required: Callable[[], bool],
        change_blocked: Callable[[], str | None],
        session_open: Callable[[], bool],
        rotate_batch: Callable[[], Awaitable[Any]],
        monotonic: Callable[[], float] = time.monotonic,
        recordings: Path | None = None,
    ) -> None:
        """``plugins`` are the plugins the deployment asks capture for; the station uses gloves when the glove
        plugin is among them. ``folder`` is the folder of calibration files when the backend was given it
        (``egocap.core.data_root.glove_calibration_dir``): without it pairs are still chosen by name, but none
        can be saved or copied into a session.
        ``required`` is whether a station holds takes for a missing calibration; it reads a settings file, so
        it is asked in a worker thread (by ``settle``, and as a take is asked for) and remembered.
        ``change_blocked`` says why capture must not be restarted or given up now (a take is being recorded
        or waits), ``session_open`` whether the recorder holds an open session, and ``rotate_batch`` ends the
        batch so the next session copies the files then loaded. ``recordings`` is the recordings output, into
        which a copy of an operator's files is never written."""
        self._monitor = monitor
        self._plugins = tuple(plugins)
        self._uses_gloves = p.PluginType.MANUS in self._plugins
        self._url = capture_server_url
        self._folder = folder
        self._recordings = recordings
        self._require = required
        # As last read; not required until then. A read that fails or does not answer leaves it as it was.
        self._required = False
        # The read of the setting that is under way or was made last: one at a time, so a settings file that
        # does not answer holds one worker thread however many takes are asked for meanwhile. And why it
        # could not be read, as last logged: said when the cause changes, not at every read.
        self._reading: asyncio.Future[bool] | None = None
        self._unread: str | None = None
        self._change_blocked = change_blocked
        self._session_open = session_open
        self._rotate_batch = rotate_batch
        self._monotonic = monotonic
        # The operator in use, as takes carry the name, and the answer acted on for that operator: the last
        # one CaptureServer could give, or the only one there is.
        self._operator: str | None = None
        self._choice = Choice(None, problem=NO_OPERATOR, public=NO_OPERATOR)
        # Why CaptureServer could not say what it has when it was last asked about the operator in use, and
        # when it is to be asked again; both None once it has answered.
        self._unsure: str | None = None
        self._ask_again: float | None = None
        # The pair capture was last started with, and CaptureServer's refusal of it at that start, if any.
        self._loaded: Pair | None = None
        self._begin_refused: str | None = None
        # Counts the changes of what is loaded: another pair, or the same names holding a new calibration.
        # ``_copied`` is the count when the open session copied the files; compared only while one is open.
        self._load_count = 0
        self._copied = 0
        # Why the loaded pair cannot be copied into a session, and whether the folder was looked at for it
        # since the pair was loaded: a take that must keep a copy waits for that look.
        self._copy_problem: str | None = None
        self._copy_looked = True
        # Each of the loaded pair's files as the folder last showed it; None until the folder was looked at
        # for the pair, which is before capture is started with it.
        self._copy_seen: tuple[_Seen | None, ...] | None = None
        # Why a change of pair for the operator in use is held back, while a take holds it back.
        self._waiting: str | None = None
        # Whether a change of pair is under way: capture was asked to restart and the restart has not returned.
        self._changing = False
        # Why the take last asked for by an operator who is not the one in use left things as they are.
        self._held: tuple[str, str] | None = None
        # What looking found for each operator a page asked about, newest last, for that page to show.
        self._shown: OrderedDict[str, Choice] = OrderedDict()
        # Looks that a take stopped waiting for, by operator, each with the time until which its answer still
        # serves that operator's next take.
        self._out: dict[str, tuple[asyncio.Task[Choice], float]] = {}
        # Whether capture was restarted or brought back by this service and has not been seen to run for a
        # while since: no other operator's take has it restarted meanwhile.
        self._settling = False
        # When the change capture is away for, or not settled after, was asked for; for capture that went
        # away by itself, when that was first seen. None while capture is settled.
        self._change_at: float | None = None
        # The operator whose take was refused first while capture was away or settling, who is served first
        # once it is free for a change; and until when, counted from the moment it was seen free.
        self._turn: str | None = None
        self._turn_until: float | None = None
        # Capture away on this service's account, for the uptime log; None when it is not, or no longer.
        self._pause: _Pause | None = None
        # One change of pair, one hand-back and one start of a calibration at a time.
        self._lock = asyncio.Lock()
        self._run: _Run | None = None
        self._closing = False
        # Folder work has a thread of its own, one piece at a time, so a folder that stops answering holds up
        # neither the event loop, nor the threads the rest of the backend works in, nor the process's exit.
        self._folder_thread = _FolderThread()
        self._folder_stuck: asyncio.Future[Any] | None = None
        # Copies go to a folder somebody typed, which may hang as any folder may: it has a thread of its own, so
        # it never holds up the glove calibration folder's work.
        self._copy_thread = _FolderThread()
        self._copy_stuck: asyncio.Future[Any] | None = None
        # A save the folder did not take in time, and the pair it is of: it may still go through later.
        self._late_save: tuple[asyncio.Future[Any], Pair] | None = None
        # Whether files a page sent are being written into the folder now: no take is admitted meanwhile.
        self._storing = False
        # Why capture is still to be started again with what is chosen, as the sentence said meanwhile: the
        # loaded files changed in the folder, or a restart that was begun did not go through. None otherwise.
        self._reload: str | None = None
        # Whoever chose the files takes them back when CaptureServer refuses them at a start.
        monitor.on_begin_refused = self._begin_was_refused

    # --- what the station is --------------------------------------------------------------------------------

    @property
    def uses_gloves(self) -> bool:
        """Whether the deployment asks capture for the glove plugin."""
        return self._uses_gloves

    def _calibrating(self) -> bool:
        """Whether capture is given up for a guided calibration that has not handed it back yet."""
        return self._run is not None and not self._run.handed_back

    async def _in_folder(self, seconds: float, work: Callable[..., Any], *args: Any) -> Any:
        """Do folder work off the event loop and wait for it, bounded: ``_NO_ANSWER`` when the folder did not
        answer in time, as a network folder that hangs does not. While such work is still out, nothing more
        is sent after it; nor once shutdown has closed the folder's thread."""
        stuck = self._folder_stuck
        if stuck is not None and not stuck.done():
            return _NO_ANSWER
        answer = self._folder_thread.submit(work, *args)
        if answer is None:
            # Shutdown closed the thread while a look was still waiting for CaptureServer: that look ends
            # without the folder instead of failing whoever asked.
            return _NO_ANSWER
        # Read when it comes, however late, so a failure of work nobody waits for any more is not reported
        # as never retrieved.
        answer.add_done_callback(lambda done: done.cancelled() or done.exception())
        try:
            return await asyncio.wait_for(asyncio.shield(answer), timeout=seconds)
        except TimeoutError:
            logger.warning("the glove calibration folder did not answer within %.0f s", seconds)
            self._folder_stuck = answer
            return _NO_ANSWER

    # --- which pair an operator has -------------------------------------------------------------------------

    async def _catalog(self) -> p.DeviceEntry | None:
        """CaptureServer's catalog entry for the gloves, or None when it gave no answer in time. The query has
        a connection of its own, so it is answered whatever the capture session is doing."""
        try:
            async with asyncio.timeout(_CATALOG_SECONDS):
                devices = await CaptureClient(self._url).query_devices()
        except (DeviceQueryError, TimeoutError) as exc:
            logger.warning("CaptureServer did not list the glove calibration files: %s", exc)
            return None
        return next((entry for entry in devices if entry.device is p.PluginType.MANUS), None)

    async def _look(self, operator: str) -> Choice:
        """Look for an operator's pair now: asks CaptureServer, and the folder where the backend has it. Both
        waits are bounded, nothing is changed, and what was found is kept for the pages that show it."""
        own = pair_for(operator)
        if own is None:
            # A name too long to name files needs no look: there is nothing to look for.
            choice = choose(operator, None)
        else:
            entry = await self._catalog()
            seen = None
            if self._folder is not None:
                seen = await self._in_folder(_FOLDER_SECONDS, _folder_look, self._folder, own, entry)
            # A folder that did not answer showed nothing; the catalog's own answer then stands alone.
            choice = choose(operator, entry, None if seen is _NO_ANSWER else seen)
        self._shown[operator] = choice
        self._shown.move_to_end(operator)
        while len(self._shown) > _SHOWN_OPERATORS:
            self._shown.popitem(last=False)
        return choice

    def _take_answer(self, choice: Choice) -> None:
        """Take what looking found for the operator in use. An answer CaptureServer could give is acted on.
        One it could not give changes nothing that is loaded: it is noted, and asked again later."""
        if choice.definite:
            self._choice, self._unsure, self._ask_again = choice, None, None
            return
        self._unsure = choice.unsure
        self._ask_again = self._monotonic() + _ASK_AGAIN_SECONDS
        # Where nothing is loaded there is nothing to keep, and the page is told why nothing is: an earlier
        # answer that there was no pair may no longer be true, and CaptureServer cannot say.
        if not self._choice.definite or self._choice.operator != choice.operator or self._loaded is None:
            self._choice = choice

    def _load(self, pair: Pair | None, *, remade: bool = False) -> None:
        """Choose what the next capture start gives the glove plugin: a pair's two files, or none. ``remade``
        says the files were written anew under the same names, which a session open since must not go on
        standing for."""
        if pair != self._loaded or remade:
            self._load_count += 1
            # Whether a session can copy these files, and what they are, is not known until the folder was
            # looked at for them.
            self._copy_problem, self._copy_looked, self._copy_seen = None, pair is None, None
        self._loaded = pair
        self._monitor.set_plugins(
            tuple(
                ManusPluginConfig(left_calibration=pair.left, right_calibration=pair.right)
                if plugin is p.PluginType.MANUS and pair is not None
                else plugin
                for plugin in self._plugins
            )
        )

    def _begin_was_refused(self, reason: str) -> bool:
        """CaptureServer refused a start for its configuration. When it refused the files that were chosen they
        are taken back, so capture starts without them and says so; True then, for the start to be asked again.
        Any other refused configuration (a camera, a source, a session id) is not the files' fault: False."""
        if self._loaded is None or not _refuses_the_files(reason):
            return False
        logger.warning("CaptureServer refused the glove calibration files at a capture start: %s", reason)
        operator = self._loaded.operator
        # While CaptureServer cannot list its folder it loads nothing from it, and the remedy is the folder:
        # another calibration would only add files to it.
        self._begin_refused = (
            BEGIN_REFUSED.format(operator=operator)
            if self._unsure is None
            else BEGIN_REFUSED_UNLISTED.format(operator=operator, reason=self._unsure)
        )
        self._load(None)
        return True

    async def start_capture(self, operator: str | None = None) -> None:
        """Start the backend's first capture attempt. With gloves and an operator the deployment names, that
        operator's pair is looked for first, so the usual operator's day begins without a restart."""
        name = normalize_operator(operator)
        if self._uses_gloves and name is not None:
            choice = await self._look(name)
            async with self._lock:
                self._operator = name
                self._take_answer(choice)
                self._load(self._choice.pair)
                # The files as they are before capture reads them.
                await self._see_copy()
        await self._monitor.start()

    async def look_up(self, raw: Any) -> str:
        """Look for the pair of the operator a page names, for that page to show, and return the name as takes
        carry it. Capture is left alone for any other operator than the one in use; for the operator in use
        a pair found changed is loaded, between takes.

        The page asks when its dialog opens and to have the folder looked at afresh. Awaits CaptureServer's
        answer, bounded.
        """
        operator = normalize_operator(raw)
        if operator is None:
            raise GloveRefusal(400, ENTER_OPERATOR)
        # Without gloves the name is kept for the page and nothing follows from it.
        if not self._uses_gloves:
            return operator
        choice = await self._look(operator)
        if operator == self._operator:
            async with self._lock:
                # The operator in use may have changed while CaptureServer was asked.
                if operator == self._operator:
                    self._take_answer(choice)
                    await self._bring_in_line()
        return operator

    async def before_take(self, operator: str, devices: Collection[str] | None = None) -> None:
        """Make the operator of a take that is asked for the operator in use, and bring capture in line with
        that operator's pair. Awaited by the recorder before it checks anything about the take, the
        calibration tools' takes included; ``take_gate`` then says what, if anything, holds the take.

        ``devices`` are the tracking devices the take records with, None for all. A take that records with
        no glove (the headset tool's) changes nothing here: nobody's pair is looked up, the operator in use
        stays, and capture goes on with what it has loaded. Whether calibration is required is read all the same.

        The pair of an operator who is not the one in use is looked up first, for a moment only. Capture
        restarts only when that pair is another than the one loaded; the take is then refused for as long
        as the restart lasts. Everything is left as it is, and the gate says why, while a take holds a change
        back, while capture is away for another operator's pair or has only just come back with it, while
        an operator refused earlier is served first, where CaptureServer could not say and somebody's files
        are loaded, and where calibration is required and the operator has no pair. For the operator already
        in use nothing is looked up: the folder is looked at for files changed under capture, and a change
        that waited is carried out.

        Every wait in it is bounded, and it never raises: what goes wrong is logged, and the gate answers
        from what is known.
        """
        if not self._uses_gloves or self._closing or not operator or self._calibrating():
            return
        # Left as it is, an answer held for another operator's take included. Only the setting is read, as
        # for any take: the gate answers by it as it is now.
        if not _records_gloves(devices):
            await self._read_required()
            return
        self._held = None
        try:
            await self._ready_for(operator)
        except Exception:  # noqa: BLE001 -- the gate holds the take in words; a take is never failed from here
            logger.exception(
                "capture could not be brought in line with the glove calibration of a take's operator"
            )

    async def _ready_for(self, operator: str) -> None:
        """The whole of ``before_take``, which catches what this raises."""
        # Read as the take is asked for: the gate, asked next, answers by the setting as it is.
        await self._read_required()
        self._take_late_save()
        choice: Choice | None = None
        if operator == self._operator:
            # Before a session copies them: files changed in the folder since capture loaded them.
            if not await self._see_copy():
                # What the folder holds by now is not known to be what capture loaded: until a look answers,
                # a session is given neither file, and a take that must keep a copy waits.
                self._copy_looked = False
            # Nothing waits to be carried out, so nothing is waited for either.
            if self._waiting is None and self._reload is None:
                return
        else:
            held = self._change_held(operator)
            if held is not None:
                self._held = (operator, held)
                return
            choice = await self._look_for(operator)
        async with self._lock:
            if self._closing or self._calibrating():
                return
            if operator != self._operator:
                # Asked again: a take, or another operator's change, may have begun while this one looked.
                held = self._change_held(operator)
                if held is None:
                    held = self._answer_held(operator, choice)
                    # Served, or refused for what is known of the pair: this operator waits for capture
                    # no longer, and whoever is refused next is the next to be served first.
                    self._turn_over(operator)
                if held is not None:
                    self._held = (operator, held)
                    return
                self._operator = operator
                self._take_answer(choice)
                # A look that is still out is waited for by the duty, which acts on its answer.
                if operator in self._out:
                    self._ask_again = self._monotonic()
                await self._bring_in_line()
            elif self._waiting is not None or self._reload is not None:
                # A take of the operator in use brings no answer of its own, so it carries out only what
                # waited: files CaptureServer refused at a start are not asked for again on the answer that
                # chose them, which would restart capture at every take.
                await self._bring_in_line()

    async def _read_required(self) -> None:
        """Read whether the station holds takes for a missing calibration: a settings file, read off the event
        loop and not waited for long. A file that does not answer in time, or cannot be read, leaves what was
        last read."""
        reading = self._reading
        if reading is None or reading.done():
            reading = self._reading = asyncio.ensure_future(asyncio.to_thread(self._require))
            # Read when it comes, so a failure nobody waits for any more is not reported as never retrieved.
            reading.add_done_callback(lambda done: done.cancelled() or done.exception())
        try:
            required = await asyncio.wait_for(asyncio.shield(reading), timeout=_TAKE_WAIT_SECONDS)
        except TimeoutError:
            self._unread_said("it did not answer in time")
        except Exception as exc:  # noqa: BLE001 -- an unreadable setting changes nothing; the cause is for the log
            self._unread_said(repr(exc))
        else:
            self._required, self._unread = bool(required), None

    def _unread_said(self, why: str) -> None:
        """Log that the setting could not be read, once for as long as the cause stays the same: it is read
        at every take and every pass of the duty."""
        if why != self._unread:
            self._unread = why
            logger.warning(
                "whether calibration is required could not be read (%s); what was last read stands", why
            )

    def _change_held(self, operator: str | None = None) -> str | None:
        """Why a take of ``operator``, who is not the one in use, may not change what capture runs with now,
        or None: a take forbids it, capture is not settled yet after the last change, or an operator refused
        earlier is served first. Operators pressing Record under different names would otherwise take capture
        from each other for as long as they press. With no operator in use there is nobody to take it from,
        and only a take forbids. The duty asks for nobody, to keep what is noted here current between takes."""
        blocked = self._change_blocked()
        unsettled = None if blocked is not None or self._operator is None else self._unsettled()
        # The first to be refused keeps the turn: were it the last, the operators waiting would take it
        # from each other at every press, and who had waited longest would be served by chance.
        if unsettled is not None and self._turn is None:
            self._turn = operator
        # A turn's time counts from when capture is free for a change, and anew when its operator presses
        # during a take. No other press during a take stops it: the takes of the operator in use, one after
        # the other, would keep the turn for an operator who walked away.
        if unsettled is not None or (blocked is not None and operator == self._turn):
            self._turn_until = None
        return blocked or unsettled or self._turn_kept(operator)

    def _turn_kept(self, operator: str | None) -> str | None:
        """Why capture, free for a change, is not ``operator``'s to change yet, or None: the operator whose
        take was refused first while it was away is served first, for ``_TURN_SECONDS`` from when capture was
        seen free for it. One name is kept: whoever else waits is not, and is served as they press. The
        operator in use is never asked this: capture runs for that operator already."""
        if self._turn is None or self._turn == operator:
            return None
        now = self._monotonic()
        if self._turn_until is None:
            self._turn_until = now + _TURN_SECONDS
        if now < self._turn_until:
            return TURN_KEPT
        # The operator did not press again in time: capture is anybody's.
        self._turn = self._turn_until = None
        return None

    def _turn_over(self, operator: str) -> None:
        """An operator's take was answered for what is known of their pair: the turn, if theirs, is free."""
        if self._turn == operator:
            self._turn = self._turn_until = None

    def _unsettled(self) -> str | None:
        """Why capture is not another operator's to have restarted yet, or None: it is away for a change this
        service made, or was brought back by one and has not run for a while since. While no session runs
        that holds for ``_HOLD_SECONDS`` from when the change was asked for, and no longer: capture that does
        not come back with what it was given may be given something else. A session that runs has its while
        to settle whenever it came. Capture that ended and is not asked for again holds nobody back."""
        doing = self._monitor.doing
        if doing is None:
            # No change of this service's is waited for: nothing is away, and nothing came back unseen.
            if not self._settling:
                self._change_at = None
                return None
            ran = self._monitor.running_for()
            # A session that runs is the change done; the operator it came back for has a while to use it.
            if ran is not None:
                if ran < _SETTLED_SECONDS:
                    return ONLY_JUST_BACK
                self._settling, self._change_at = False, None
                return None
            # Accepted and still coming up is not there yet; a session that has ended is not waited for.
            if self._monitor.native.stopped is not None:
                return None
        now = self._monotonic()
        # Away with no change of this service's on record: capture that had settled went by itself, and is
        # being asked for again. Its time counts from here, where that is first seen.
        if self._change_at is None:
            self._change_at = now
        if now - self._change_at >= _HOLD_SECONDS:
            return None
        return doing or ONLY_JUST_BACK

    async def _look_for(self, operator: str) -> Choice:
        """What looking finds for the operator of a take, waited for a moment only. A look that takes longer
        goes on by itself and answers that operator's next take, or the duty; this take is told that nothing
        is known yet. A look that fails is logged and counts as no answer."""
        now = self._monotonic()
        # A look nobody came back for in time is forgotten: an answer is not acted on long after it was given.
        self._out = {name: kept for name, kept in self._out.items() if now < kept[1]}
        kept = self._out.get(operator)
        if kept is None:
            looking = asyncio.ensure_future(self._look(operator))
            # Read when it comes, so a failure nobody waits for any more is not reported as never retrieved.
            looking.add_done_callback(lambda done: done.cancelled() or done.exception())
            kept = self._out[operator] = (looking, now + _LOOK_SERVES_SECONDS)
        looking = kept[0]
        try:
            choice = await asyncio.wait_for(asyncio.shield(looking), timeout=_TAKE_WAIT_SECONDS)
        except TimeoutError:
            return replace(choose(operator, None), unsure=NOT_YET)
        except asyncio.CancelledError:
            # A take that is given up is given up, and its look goes on. A look that shutdown ended leaves
            # nothing known, and nothing follows.
            if not looking.cancelled():
                raise
            return replace(choose(operator, None), unsure=NOT_YET)
        except Exception:  # noqa: BLE001 -- a take is never failed by its look; the cause is for the log
            logger.exception("the look for an operator's glove calibration files failed")
            choice = replace(choose(operator, None), unsure=LOOK_FAILED)
        self._out.pop(operator, None)
        return choice

    def _answer_held(self, operator: str, choice: Choice | None) -> str | None:
        """Why what is known of an operator's pair does not let a take make that operator the one in use, or
        None when it does."""
        if choice is None:
            # No look was made: the operator in use changed while this take waited its turn.
            return LOOKING_UP.format(operator=operator)
        if choice.definite:
            # Where calibration is required an operator without a pair cannot record whatever is loaded, so
            # capture is not restarted, and no batch ended, for a take that would be refused all the same.
            return choice.problem if self._required and choice.pair is None else None
        # Not known. With nobody's files loaded there is no calibration to protect: the operator records,
        # and where calibration is required the gate says what is not known. With files loaded, capture
        # would run with someone else's.
        if self._loaded is None:
            return None
        return TAKE_UNSURE.format(operator=operator, reason=choice.unsure)

    async def _bring_in_line(self) -> None:
        """Have capture run with the pair chosen for the operator in use, restarting it when that is another
        than the one loaded, or the same names holding other files. Never under a take: the change then
        waits, and is carried out when that operator's next take is asked for, or by ``settle`` once nothing
        holds it back. The caller holds the lock."""
        # Without an answer to act on, what is loaded stays.
        wanted = self._choice.pair if self._choice.definite else self._loaded
        self._waiting = None
        # The same names holding other files than capture loaded are a change like any other.
        if wanted == self._loaded and self._reload is None:
            return
        # Capture is given up for a calibration; what is chosen by then is loaded when it comes back.
        if self._calibrating():
            return
        # A look that was still out when shutdown began restarts nothing: the application stops capture next.
        if self._closing:
            return
        self._waiting = self._change_blocked()
        if self._waiting is not None:
            return
        self._begin_refused = None
        # What every page is shown meanwhile: which pair is loaded, or why the same one is loaded again.
        if wanted != self._loaded:
            note = RESTARTING_WITH if wanted is not None else RESTARTING_WITHOUT
        else:
            note = self._reload
        self._changing = True
        pause = self._pause = _Pause(self._monotonic())
        try:
            self._load(wanted, remade=self._reload is not None)
            # Owed until capture was asked to start with what is chosen: should that fail, no take records
            # with the files of before, and the restart is asked for again.
            self._reload = note
            # The files as they are before capture reads them.
            await self._see_copy()
            # From here other operators' takes are held for this change, for a bounded time.
            self._change_at = self._monotonic()
            await self._monitor.restart(note)
            pause.gone, self._settling, self._reload = True, True, None
            await self._new_batch()
        finally:
            self._changing = False

    async def _new_batch(self) -> None:
        """End the recording batch, so the session the next take opens copies the files loaded now. The
        recorder is given a bounded time for it. A batch that is not ended is left to ``take_gate``, which
        holds a take against a session that copied other files."""
        try:
            await asyncio.wait_for(self._rotate_batch(), timeout=_BATCH_SECONDS)
        except Exception:  # noqa: BLE001 -- the gate holds the take; the cause is for the log
            logger.warning("the batch could not be ended for the gloves' calibration files", exc_info=True)

    async def settle(self) -> None:
        """Carry out what was waiting, as a background duty: a change of pair a take held back, files that
        changed in the folder under capture, a question CaptureServer could not answer, the end of a
        calibration whose page went away."""
        run = self._run
        # A calibration nobody asks after has no page: the station must not stay without capture for it.
        if run is not None and run.active and self._monotonic() - run.seen > LEASE_SECONDS:
            logger.warning("the glove calibration's page stopped asking after it; cancelling")
            run.cancel_message = PAGE_GONE
            await self._cancel(run)
        if not self._uses_gloves or self._closing:
            return
        self._follow_pause()
        # Between takes too: whether capture has settled, and the time of a turn nobody presses for. A
        # calibration is no change of pair, and its time is not counted as one.
        if not self._calibrating():
            self._change_held()
        await self._read_required()
        self._take_late_save()
        # Whether a session can still copy the loaded pair's files, and whether they are the ones capture loaded.
        await self._see_copy()
        operator, now = self._operator, self._monotonic()
        if operator is not None and self._ask_again is not None and now >= self._ask_again:
            # One asking at a time: the next is not due before this one has had its answer.
            self._ask_again = now + _ASK_AGAIN_SECONDS
            # A look a take stopped waiting for is the one to wait for, not a second one beside it.
            kept = self._out.pop(operator, None)
            choice = await (kept[0] if kept is not None else self._look(operator))
            async with self._lock:
                if operator == self._operator:
                    self._take_answer(choice)
                    await self._bring_in_line()
        elif self._waiting is not None or self._reload is not None:
            async with self._lock:
                await self._bring_in_line()

    def _take_late_save(self) -> None:
        """Take note of a save that went through after it was given up as too slow: the files are in place
        though the calibration was not called saved. The pair is looked for again when it is the operator in
        use's, and capture is to load it again when it holds the names capture runs with."""
        late = self._late_save
        if late is None or not late[0].done():
            return
        self._late_save = None
        answer, pair = late
        # Failed, refused with a sentence, or never begun because the backend shut down: nothing was put in
        # place.
        if answer.exception() is not None or answer.result() is not None:
            return
        logger.warning("a glove calibration the folder took late is in place")
        if pair.operator == self._operator:
            self._ask_again = self._monotonic()
        if pair == self._loaded:
            self._reload = self._reload or FILES_CHANGED

    async def _see_copy(self) -> bool:
        """Look at the loaded pair's files in the folder: whether a session could copy them, remembered for
        the gate, and whether they still hold the bytes capture loaded. The first look after a pair was
        chosen notes each file, before capture is started with them; a later look that shows other bytes
        has capture load the pair again, between takes, and one that shows the same bytes at another time
        has nothing follow. Returns whether the folder said how the loaded pair stands; one that does not
        answer leaves what was known."""
        pair, count = self._loaded, self._load_count
        if pair is None:
            return True
        found = await self._in_folder(_FOLDER_SECONDS, self._copy_now, pair, self._copy_seen)
        # Another choice may have been loaded while the folder was looked at; what was found is not about it.
        if self._load_count != count:
            return True
        if found is _NO_ANSWER:
            return False
        self._copy_problem, seen = found
        self._copy_looked = True
        # Without the folder, or with one that cannot be read, there is nothing to compare.
        if seen is None:
            return True
        known = self._copy_seen
        if known is not None and _contents(seen) != _contents(known):
            logger.warning(
                "the loaded glove calibration files changed in the folder; capture is to load them again"
            )
            self._reload = self._reload or FILES_CHANGED
            # What the pair is by now is CaptureServer's to say: a file may be gone.
            self._ask_again = self._monotonic()
        self._copy_seen = seen
        return True

    def _copy_now(
        self, pair: Pair, known: tuple[_Seen | None, ...] | None
    ) -> tuple[str | None, tuple[_Seen | None, ...] | None]:
        """Why a session could not copy a loaded pair's files, or None, and each file as the folder shows it
        (None for one that is not there). ``known`` is what the last look showed, by which a file that kept
        its size and time is not read again. There is nothing to compare where the backend was not given the
        folder or cannot read it. Looks at the folder, in a worker thread."""
        if self._folder is None:
            return NO_FOLDER_TO_COPY, None
        names = (pair.left, pair.right)
        before = known if known is not None else (None,) * len(names)
        try:
            seen = tuple(_seen(self._folder / name, was) for name, was in zip(names, before, strict=True))
        except OSError:
            # A folder that cannot be read gives no copy either. It is said in words here, where the recorder
            # would say it with the folder's path.
            return COPY_UNREADABLE, None
        gone = [name for name, file in zip(names, seen, strict=True) if file is None]
        return (FILES_GONE.format(names=" and ".join(gone)) if gone else None), seen

    # --- what the recorder, the checklist and the uptime log ask -------------------------------------------

    def take_gate(self, operator: str, devices: Collection[str] | None = None) -> str | None:
        """Why a take of ``operator`` may not start now on account of the gloves, else None. Asked on the event
        loop as the take is admitted, after ``before_take``, so it answers from memory.

        It refuses while the gloves are calibrated, while files a page sent are being stored, while a change
        of pair is under way, held back or still owed, for an operator ``before_take`` did not make the one in
        use, against a session that copied other files, and, where calibration is required, for an operator
        without a calibration that stands.

        ``devices`` are the tracking devices the take records with, None for all. A take that records with
        no glove is not asked whose it is (see ``_session_gate``).
        """
        # Capture is given up for a calibration at any station, with gloves or without.
        if self._calibrating():
            return CALIBRATING
        if not self._uses_gloves or not operator:
            return None
        # Whatever the take records with: the session it opens copies the loaded pair, which may be the one
        # being replaced in the folder at this moment.
        if self._storing:
            return STORING_FILES
        if not _records_gloves(devices):
            return self._session_gate()
        if operator != self._operator:
            held = self._held
            return held[1] if held is not None and held[0] == operator else LOOKING_UP.format(operator=operator)
        if self._changing:
            return self._monitor.doing or LOOKING_UP.format(operator=operator)
        # The sentence names what holds the change back: waiting a moment would not help.
        if self._waiting is not None:
            return self._waiting_said()
        # Capture has yet to be started again with the files as they are: it still runs with others.
        if self._reload is not None:
            return self._reload
        # A session copies the calibration files once, when it opens.
        if self._session_open() and self._copied != self._load_count:
            return NEW_BATCH_FIRST
        if not self._required:
            return None
        problem = self.problem()
        if problem is not None:
            return problem
        # The recorder would refuse the session over a required file it cannot copy, in words with a directory.
        return None if self._copy_looked else CHECKING_COPY

    def _session_gate(self) -> str | None:
        """Why a take that records with no glove may not start now, else None: what would have the session it
        is recorded into hold another copy of the pair than capture runs with, and nothing about its operator.

        Such a take does not wait for a pair, its operator's or anybody's. It waits while capture is being
        restarted for one, while capture has yet to load files that changed under it, against a session that
        copied other files, and, where calibration is required, until a session can copy the loaded pair.
        """
        # A change of pair is under way: capture is about to go, is away, or has just come back and the batch
        # is being ended for it.
        if self._changing:
            return self._monitor.doing or self._reload or ONLY_JUST_BACK
        # A session opened now would copy the files as they are, which capture has not loaded yet.
        if self._reload is not None:
            return self._reload
        # A session copies the calibration files once, when it opens.
        if self._session_open():
            # Recorded into the open session, which has its copy: nothing more is copied for this take.
            return NEW_BATCH_FIRST if self._copied != self._load_count else None
        # With nothing loaded there is nothing a session must keep; with nothing required, nothing it must.
        if not self._required or self._loaded is None:
            return None
        # A session the take opens would be given neither file, and takes with the gloves would follow in it.
        if self._copy_problem is not None:
            return self._copy_problem
        return None if self._copy_looked else CHECKING_COPY

    def capture_note(self) -> str | None:
        """What the backend is doing about capture that keeps it from running, or None: a restart for the
        gloves that is not accepted yet, a calibration, or a session that ended by itself and is being asked
        for again. It is the reason recording readiness gives meanwhile, and names no operator."""
        return self._monitor.doing

    def _session(self) -> str | None:
        """The capture session CaptureServer accepted last, by its id; None while there is none."""
        started = self._monitor.native.started
        return None if started is None else started.session_id

    def _follow_pause(self) -> None:
        """Note when capture, away on this service's account, is first accepted again, and as which session:
        the station counts as coming back for a moment from then, once for each time this service asked."""
        pause = self._pause
        if pause is not None and pause.gone and pause.back is None and self._monitor.doing is None:
            pause.back, pause.session = self._monotonic(), self._session()

    def pausing_capture(self) -> bool:
        """Whether capture is away, or only just back, because this service restarted it for an operator's
        pair or gave it up for a calibration, and nothing has gone wrong with that. The uptime log does not
        count such a moment as the station being down.

        It is a pause for a bounded time, and only until capture has come back once: capture that fails to
        come back, a session that came back and did not hold, however often another is accepted after it,
        and a calibration left waiting for longer than one takes are a station that is down.
        """
        pause = self._pause
        if pause is None:
            return False
        self._follow_pause()
        now = self._monotonic()
        if pause.back is None:
            # Away still: in use for the gloves unless a try has failed or it has gone on for too long.
            return self._monitor.retrying is None and now - pause.since < _PAUSE_SECONDS
        # It came back. A session that is away again, or another in its place, did not hold; from there on,
        # and once the moment has passed, capture is judged as at any other time.
        held = self._monitor.doing is None and self._session() == pause.session
        if not held or now - pause.back >= _BACK_GRACE_SECONDS:
            self._pause = None
            return False
        return True

    def session_assets(self) -> tuple[CalibrationAsset, ...]:
        """The copy of the loaded pair a new session keeps beside the station's calibration files; asked as
        the session opens. The two names are always declared at a station with gloves, so a session's
        configuration does not change with the operator; a hand with no file loaded is declared with a path
        that is never a file, which the session records as absent. A session is given both files or neither,
        never one. The files are required when the station requires calibration."""
        if not self._uses_gloves:
            return ()
        pair = self._loaded
        self._copied = self._load_count
        # Only a pair the folder was seen to hold whole is handed to the recorder. With a file gone, a folder
        # that cannot be read, or one that has not answered since the pair was chosen or when the take
        # looked, the session records both files absent.
        copied = pair is not None and self._folder is not None and self._copy_looked and self._copy_problem is None
        return tuple(
            CalibrationAsset(
                name=ARCHIVE_NAMES[side],
                path=self._folder / pair.name(side) if copied else _NEVER_A_FILE / ARCHIVE_NAMES[side],
                required=copied and self._required,
            )
            for side in SIDES
        )

    def archive_names(self) -> tuple[CalibrationAsset, ...]:
        """The two files a session of a station with gloves keeps, by name alone, for a configuration that
        looks at what earlier sessions left and reopens one to resolve a take.

        Such a configuration is built every few seconds and during a take, so this notes nothing: it is not
        the open session's copy (see ``session_assets``). It names the files, so a take recorded here is found
        recorded under the same configuration, and requires neither: a session reopened to resolve a take
        reads its own copies, whoever its operator was and whether or not it was given a pair.
        """
        if not self._uses_gloves:
            return ()
        return tuple(
            CalibrationAsset(name=ARCHIVE_NAMES[side], path=_NEVER_A_FILE / ARCHIVE_NAMES[side], required=False)
            for side in SIDES
        )

    def _hand_problems(self) -> dict[str, str | None]:
        """What each glove said of the file it was given: a sentence for a hand whose glove refused it."""
        native, pair = self._monitor.native, self._loaded
        running = native.stopped is None and native.status is not None and native.status.running
        # A glove can only refuse a file it was given, and says so once the session runs.
        if pair is None or not running:
            return dict.fromkeys(SIDES)
        refused = refused_hands(native.latest_status)
        return {
            side: HAND_REFUSED.format(side=side, name=pair.name(side)) if side in refused else None
            for side in SIDES
        }

    def _waiting_said(self) -> str | None:
        """The sentence for a change of pair that a take holds back, or None when none waits."""
        return None if self._waiting is None else WAITING.format(operator=self._operator, why=self._waiting)

    def problem(self) -> str | None:
        """Why the operator in use has no calibration that stands, as one sentence, or None: no pair to load,
        a pair that waits for a take to end, files CaptureServer refused at the start, a file a glove refused,
        or files a session cannot copy."""
        hands = [said for said in self._hand_problems().values() if said is not None]
        candidates = [self._choice.problem, self._waiting_said(), self._begin_refused, *hands, self._copy_problem]
        return next((said for said in candidates if said is not None), None)

    def fact(self) -> GloveFact | None:
        """How the gloves' calibration stands, for the station checklist; None at a station without gloves.
        The checklist is read without a token, so this names no operator and no file: a sentence that does
        is replaced by one that points at the tool, which says it in full."""
        if not self._uses_gloves:
            return None
        if self.problem() is None:
            return GloveFact(None, PUBLIC_LOADED)
        # Only the choice knows which of its sentences names nobody; every other problem names a file.
        return GloveFact(self._choice.public if self._choice.problem is not None else PUBLIC_PROBLEM)

    def named_detail(self) -> str | None:
        """The checklist item's detail for a request that holds the control token: the operator in use and
        the two files loaded, or the problem in full. None at a station without gloves."""
        if not self._uses_gloves:
            return None
        problem, pair = self.problem(), self._loaded
        if problem is not None or pair is None:
            return problem
        return f"for {pair.operator}: {pair.left} and {pair.right}"

    def state(self, shown: Any = None) -> dict[str, Any]:
        """Everything a page shows of the gloves, for the operator it names (``shown``; the operator in use
        when it names none): the files looked for and whether they were found, the operator in use and the
        files capture runs with, what stands in the way, and the guided calibration."""
        viewed = normalize_operator(shown) or self._operator
        current = viewed == self._operator
        # Of another operator only what a look found is known; nothing of what capture runs with is theirs.
        choice = self._choice if current else self._shown.get(viewed)
        if choice is not None:
            # The files a look chose: the ones that are there, under whichever spelling they are read.
            expected = choice.expected
        else:
            # Never looked for: the names a calibration would be saved under.
            expected = pair_for(viewed) if viewed is not None else None
        problem = self.problem() if current else (None if choice is None else choice.problem)
        capture = self._monitor.snapshot()
        return {
            "uses_gloves": self._uses_gloves,
            "required": self._uses_gloves and self._required,
            "operator": viewed,
            "in_use": self._operator,
            "current": current,
            "expected": None if expected is None else expected.to_json(),
            # Whether the pair was there to load when it was last looked for; None when that is not known.
            "found": choice.usable if choice is not None and choice.definite and self._uses_gloves else None,
            "loaded": None if self._loaded is None else self._loaded.to_json(),
            "problem": problem if self._uses_gloves else None,
            "note": (self._owed_said() or self._kept_said()) if current else None,
            "hands": self._hand_problems() if current else dict.fromkeys(SIDES),
            "waiting": self._waiting_said() if current else None,
            # What the backend is doing about capture, with the reason while a start is being asked again.
            "capture": capture.error_message if self._monitor.doing is not None else None,
            # Whether a capture session is running now: what a page says of the cameras after a calibration.
            "capture_running": capture.running,
            "can_save": self._folder is not None,
            "calibration": None if self._run is None else self._run.to_json(capture.running),
        }

    def _owed_said(self) -> str | None:
        """The sentence for a restart of capture that is still to come: the loaded files changed in the folder,
        or a restart did not go through. None once the restart is under way, which the capture status says."""
        return None if self._changing else self._reload

    def _kept_said(self) -> str | None:
        """The sentence for files that stay loaded although CaptureServer could not say what it has now."""
        if self._unsure is None or self._loaded is None:
            return None
        return KEPT.format(reason=self._unsure)

    # --- the guided calibration ----------------------------------------------------------------------------

    def _meant(self, run_id: Any) -> _Run:
        """The calibration a request names, or the refusal: there is none, or another took its place."""
        run = self._run
        if run is None:
            raise GloveRefusal(404, NO_RUN)
        if run_id != run.id:
            raise GloveRefusal(409, ANOTHER_RUN)
        return run

    def watched(self, run_id: Any) -> None:
        """Note that a page is asking after the calibration it names, which keeps that calibration going."""
        run = self._run
        if run is not None and run.id == run_id:
            run.seen = self._monotonic()

    async def start_calibration(self, raw: Any) -> str:
        """Start the glove maker's guided calibration for an operator and give capture up for it; returns the
        operator's name as takes carry it.

        Refused while a take is being recorded or waits, without an operator, for a name too long to name
        files or one whose files this disk would confuse with another operator's, and where the backend could
        not save the result. Returns once the calibration is under way in a task of its own, which brings
        capture back whatever becomes of it.
        """
        operator = normalize_operator(raw)
        if operator is None:
            raise GloveRefusal(400, ENTER_OPERATOR)
        # The names a calibration is saved under, whichever spelling the operator's files are read under.
        pair = pair_for(operator)
        if pair is None:
            raise GloveRefusal(400, TOO_LONG.format(operator=operator))
        # Asked before anything is given up: a calibration whose files could not be saved is an operator's
        # time lost.
        if self._folder is None:
            raise GloveRefusal(409, NO_FOLDER_TO_SAVE)
        seen = await self._in_folder(_FOLDER_SECONDS, look, self._folder, pair)
        if isinstance(seen, FolderLook) and seen.clash:
            raise GloveRefusal(409, CASE_CLASH.format(operator=operator))
        async with self._lock:
            if self._calibrating():
                raise GloveRefusal(409, ALREADY_CALIBRATING)
            blocked = self._change_blocked()
            if blocked is not None:
                raise GloveRefusal(409, blocked)
            run = _Run(id=uuid.uuid4().hex, pair=pair, seen=self._monotonic())
            self._run = run
            run.task = asyncio.ensure_future(self._drive(run))
        return operator

    async def use_files(self, raw: Any, left: Any, right: Any) -> str:
        """Store two calibration files made with the glove maker's own software as an operator's pair, in place
        of a guided calibration; returns the operator's name as takes carry it.

        ``left`` and ``right`` are the files as a page sent them (``glove_pairs.given_files``). Refused for
        whatever a guided calibration is refused for before it starts, and while one runs: the pair is not
        changed under a take or under a calibration that is about to save one. The files are stored as they
        are, both or neither. From there they are a pair found in the folder like any other: looked for at
        once for the page to show, loaded when the operator next records, and, where they replace the pair
        capture runs with, loaded again between takes as files changed in the folder are.
        """
        operator = normalize_operator(raw)
        if operator is None:
            raise GloveRefusal(400, ENTER_OPERATOR)
        # The names a calibration is saved under: the only names files are ever stored under.
        pair = pair_for(operator)
        if pair is None:
            raise GloveRefusal(400, TOO_LONG.format(operator=operator))
        if self._folder is None:
            raise GloveRefusal(409, NO_FOLDER_TO_SAVE)
        # What was sent is judged before anything is asked of the station: one file for each hand, or nothing.
        try:
            files = given_files(left, right)
        except SaveError as wrong:
            raise GloveRefusal(400, str(wrong)) from None
        # Held for the checks and the write together, so neither a calibration nor a change of pair begins between.
        async with self._lock:
            if self._calibrating():
                raise GloveRefusal(409, ALREADY_CALIBRATING)
            # A take is never recorded over a pair that is being replaced.
            blocked = self._change_blocked()
            if blocked is not None:
                raise GloveRefusal(409, blocked)
            stuck = self._folder_stuck
            # Set with no wait since the check above: a take admitted before it is one that check saw, and one
            # asked for from here is held by ``take_gate``. A take of the operator in use takes no lock, and a
            # session it opened now would copy the pair half replaced, or another than capture runs with.
            self._storing = True
            try:
                # Two small files: the folder is given the time a look is given; the operator can send them again.
                unsaved = await self._in_folder(_FOLDER_SECONDS, _given_said, self._folder, pair, files)
            finally:
                self._storing = False
            # A folder that was already not answering, or is closed, was never sent the files.
            sent = self._folder_stuck is not stuck
            if unsaved is _NO_ANSWER and sent:
                # Still out, and it may yet go through: ``settle`` takes note of it when it does.
                self._late_save = (self._folder_stuck, pair)
        if unsaved is _NO_ANSWER:
            raise GloveRefusal(503, GIVEN_SLOW if sent else GIVEN_NOT_SENT)
        if unsaved is not None:
            raise GloveRefusal(409, unsaved)
        logger.info("glove calibration files made with the glove software were stored as an operator's pair")
        # Where these are the names capture runs with, other bytes under them are a change found now.
        await self._see_copy()
        return await self.look_up(operator)

    # --- handing a pair out ---------------------------------------------------------------------------------

    async def _take_out(self, raw: Any) -> tuple[Pair, dict[str, bytes]]:
        """Read the pair of the operator a page names, to hand it out: the names its copies carry, which are the
        ones a calibration is saved under, and each hand's bytes as the folder holds them.

        Refused without an operator, where the backend was not given the folder, while a calibration runs (it
        is about to replace a pair), and where the operator has no whole pair. Nothing is changed.
        """
        operator = normalize_operator(raw)
        if operator is None:
            raise GloveRefusal(400, ENTER_OPERATOR)
        pair = pair_for(operator)
        if pair is None:
            raise GloveRefusal(400, TOO_LONG.format(operator=operator))
        if self._folder is None:
            raise GloveRefusal(409, NO_FOLDER_TO_TAKE)
        # Held for the check and the read together, so no pair is stored or saved between the two files.
        async with self._lock:
            if self._calibrating():
                raise GloveRefusal(409, ALREADY_CALIBRATING)
            found = await self._in_folder(_FOLDER_SECONDS, _taken, self._folder, operator)
        if found is _NO_ANSWER:
            raise GloveRefusal(503, TAKE_NO_ANSWER)
        if isinstance(found, SaveError):
            raise GloveRefusal(404 if isinstance(found, NoPairToTake) else 409, str(found))
        return pair, found

    async def stored_file(self, raw: Any, side: Any) -> tuple[str, bytes]:
        """One hand's calibration file of the operator a page names, for that page to download: the name to
        save it under and its bytes as they are. The name comes from the operator and the hand."""
        if side not in SIDES:
            raise GloveRefusal(400, WHICH_GLOVE)
        pair, files = await self._take_out(raw)
        return pair.name(side), files[side]

    async def copy_out(self, raw: Any, folder: Any, replacing: Any = False) -> dict[str, str]:
        """Write copies of an operator's two files into a folder on this computer that a page names, both or
        neither; returns that folder with its links resolved and the two names written there.

        The folder is the only thing taken from the page, and ``glove_pairs.write_copies`` holds it to its
        rules: a full path, there already, and neither the glove calibration folder nor the recordings. Files
        already there are replaced only when ``replacing`` is exactly true; otherwise the refusal names the hands
        (``GloveRefusal.exists``) for the page to ask. Refused as ``_take_out`` refuses.
        """
        try:
            destination = copy_destination(folder)
        except SaveError as wrong:
            raise GloveRefusal(400, str(wrong)) from None
        pair, files = await self._take_out(raw)
        stuck = self._copy_stuck
        # A folder that hangs holds the one thread copies have; nothing more is queued behind it.
        if stuck is not None and not stuck.done():
            raise GloveRefusal(503, COPY_STILL_OUT)
        # The pair is in memory by now, so nothing is held while a slow folder takes it.
        answer = self._copy_thread.submit(
            _copied, destination, pair, files, replacing is True, self._folder, self._recordings
        )
        if answer is None:
            # Shutdown closed the thread while the pair was being read.
            raise GloveRefusal(503, COPY_STOPPING)
        # Read when it comes, however late, so a failure nobody waits for any more is not reported as lost.
        answer.add_done_callback(lambda done: done.cancelled() or done.exception())
        try:
            written = await asyncio.wait_for(asyncio.shield(answer), timeout=_SAVE_SECONDS)
        except TimeoutError:
            logger.warning("a folder named for a copy of glove calibration files did not answer in time")
            self._copy_stuck = answer
            raise GloveRefusal(503, COPY_SLOW) from None
        if isinstance(written, CopyExists):
            raise GloveRefusal(409, str(written), written.sides)
        if isinstance(written, SaveError):
            raise GloveRefusal(409, str(written))
        # The folder is the operator's own choice on their own station, and says where the files went.
        logger.info("an operator's glove calibration files were copied to the folder %s", written)
        return {"folder": str(written), **pair.to_json()}

    async def _drive(self, run: _Run) -> None:
        """One calibration from giving capture up to bringing it back. Capture comes back on every path."""
        try:
            # Asked again as capture is about to be given up: a take may have been admitted since the start.
            blocked = self._change_blocked()
            if blocked is not None:
                raise _StartRefused(blocked)
            pause = self._pause = _Pause(self._monotonic())
            await self._monitor.release(CALIBRATING)
            pause.gone = True
            stopped = await self._calibrate(run)
            await self._conclude(run, stopped)
        except _StartRefused as refused:
            run.end(FAILED_PHASE, str(refused))
        except Exception:  # noqa: BLE001 -- whatever went wrong, the run must end and capture come back
            logger.exception("the glove calibration failed unexpectedly")
            run.end(FAILED_PHASE, UNEXPECTED)
        finally:
            # Only a task cancelled at shutdown gets here with the run still going; it has ended all the same.
            run.end(FAILED_PHASE, UNEXPECTED)
            # Shielded, so that a cancelled task still sees the hand-back through.
            await asyncio.shield(self._hand_back(run))

    async def _calibrate(self, run: _Run) -> CalibrationStopped | None:
        """Run the calibration on CaptureServer and return how it ended; None when a cancel was not confirmed.

        CaptureServer frees its one owner connection a moment after the capture session's closes, and may
        still be letting that session go, so the start is asked again for a while before it is given up.
        """
        finished: asyncio.Future[CalibrationStopped] = asyncio.get_running_loop().create_future()
        client = CaptureClient(self._url)
        run.client = client
        deadline = self._monotonic() + _START_SECONDS
        while True:
            if run.cancel.is_set():
                return CalibrationStopped(run.id, p.CalibrationStopReason.CANCELLED, None, None)
            try:
                await client.start_calibration(
                    sides=(p.HandSide.LEFT, p.HandSide.RIGHT),
                    on_status=lambda status: self._on_status(run, status),
                    on_stopped=lambda stopped: None if finished.done() else finished.set_result(stopped),
                )
                break
            except RequestRejectedError as exc:
                # Anything but busy is CaptureServer saying it cannot calibrate at all.
                if exc.reason is not p.RejectionReason.BUSY:
                    reason = quoted(str(exc)).removeprefix("calibration is not available: ")
                    raise _StartRefused(NOT_AVAILABLE.format(reason=reason)) from None
                if self._monotonic() >= deadline:
                    raise _StartRefused(SERVER_BUSY.format(reason=quoted(str(exc)))) from None
            except StoppedBeforeAcceptedError:
                # A cancel reached the start before CaptureServer answered it.
                continue
            except (OSError, WebSocketException, p.ProtocolError) as exc:
                logger.warning("the glove calibration could not be started yet: %s", exc)
                if self._monotonic() >= deadline:
                    raise _StartRefused(NOT_REACHED) from None
            await asyncio.sleep(_START_RETRY_SECONDS)
        run.accepted = True
        if run.cancel.is_set():
            await client.stop_calibration()
        cancelled = asyncio.ensure_future(run.cancel.wait())
        try:
            await asyncio.wait({finished, cancelled}, return_when=asyncio.FIRST_COMPLETED)
            if finished.done():
                return finished.result()
            # CaptureServer answers a cancel once its own cleanup is over; that is not waited for without end.
            return await asyncio.wait_for(asyncio.shield(finished), timeout=_CANCEL_SECONDS)
        except TimeoutError:
            return None
        finally:
            cancelled.cancel()

    def _on_status(self, run: _Run, status: p.CalibrationStatus) -> None:
        """Take CaptureServer's snapshot of the calibration: its phase, the gloves found, and the step as the
        glove software names it."""
        if not run.active:
            return
        run.phase = _PHASES[status.phase]
        # A snapshot lists the gloves discovered so far, and one that names fewer is not a glove lost: losing a
        # glove fails the calibration. So a glove found once stays found for as long as the calibration runs.
        named = {_SIDE_NAMES[glove.side] for glove in status.gloves}
        run.gloves = tuple(side for side in SIDES if side in named or side in run.gloves)
        run.step, run.elapsed = status.step, status.step_elapsed_seconds
        if status.step is not None:
            run.offered.setdefault(status.step.token, status.step)

    async def _conclude(self, run: _Run, stopped: CalibrationStopped | None) -> None:
        """Word how the calibration ended and, when it completed, save its files as the operator's pair."""
        # A cancel CaptureServer never confirmed: what the glove software did is not known, and nothing is saved.
        if stopped is None:
            run.end(FAILED_PHASE, NO_REPLY_TO_CANCEL)
            return
        if stopped.reason is p.CalibrationStopReason.CANCELLED:
            # The protocol's last message does not say who cancelled; this side knows whether it asked.
            run.end(CANCELLED_PHASE, run.cancel_message if run.cancel.is_set() else SERVER_CANCELLED)
        elif stopped.reason is p.CalibrationStopReason.FAILED:
            run.end(FAILED_PHASE, FAILED.format(reason=quoted(stopped.error_message)))
        elif stopped.reason is p.CalibrationStopReason.UNCERTAIN:
            # CaptureServer's own account is passed on as it is: it names no cause, and neither does this.
            run.end(FAILED_PHASE, UNCERTAIN.format(reason=quoted(stopped.error_message)))
        elif stopped.reason is None or stopped.result is None:
            # No terminal message arrived: the connection or the protocol failed first.
            logger.warning("the glove calibration ended unconfirmed: %s", stopped.error_message)
            run.end(FAILED_PHASE, LOST)
        else:
            made = {_SIDE_NAMES[file.side]: file.filename for file in stopped.result.files}
            # Only a calibration of both gloves is a pair; one glove's file is never saved alone.
            if set(made) != set(SIDES):
                run.end(FAILED_PHASE, INCOMPLETE)
                return
            run.phase, run.step, run.elapsed = _PHASES[p.CalibrationPhase.SAVING], None, None
            await self._save(run, made)

    async def _save(self, run: _Run, made: dict[str, str]) -> None:
        """Put a completed calibration's files in place and end the run. "Saved" is said only once the pair
        was looked for again and found there to load: files CaptureServer will not offer are no calibration."""
        stuck = self._folder_stuck
        unsaved = await self._in_folder(_SAVE_SECONDS, _save_said, self._folder, run.pair, made)
        if unsaved is _NO_ANSWER:
            if self._folder_stuck is stuck:
                # The folder was already not answering, or is closed: the save was never sent after it.
                run.end(FAILED_PHASE, SAVE_NOT_SENT)
                return
            # The save is still out, and may yet go through: ``settle`` takes note of it when it does.
            self._late_save = (self._folder_stuck, run.pair)
            run.end(FAILED_PHASE, SAVE_SLOW)
            return
        if unsaved is not None:
            run.end(FAILED_PHASE, unsaved)
            return
        run.saved = True
        operator = run.pair.operator
        run.found = await self._look(operator)
        if run.found.usable:
            run.end(SAVED_PHASE, SAVED.format(operator=operator))
        else:
            run.end(FAILED_PHASE, SAVED_UNUSABLE.format(operator=operator, problem=run.found.problem))

    async def _hand_back(self, run: _Run) -> None:
        """Bring capture back after a calibration, with the pair the operator in use has by now, and end the
        batch when that is another pair than a session opened with. Capture is asked for whatever the look
        for that pair does. A calibration that ended before capture was given up leaves capture, and what it
        is said to run with, as they are. Nothing is started while the backend is shutting down."""
        async with self._lock:
            before = self._load_count
            try:
                # Only capture that was given up starts again with what is chosen here. Capture that went on
                # running keeps the files it was started with, so nothing else may be noted as loaded.
                if not self._closing and self._monitor.released is not None:
                    await self._choose_after(run)
                    # The files as they are before capture reads them.
                    await self._see_copy()
            except Exception:  # noqa: BLE001 -- capture comes back with what was loaded; the cause is for the log
                logger.exception("the glove calibration files could not be chosen as capture comes back")
            finally:
                try:
                    if not self._closing:
                        # Back for the operator in use: no other operator's take has it restarted at once,
                        # nor is one held for longer than a change of pair holds it.
                        self._change_at = self._monotonic()
                        await self._monitor.resume(COMING_BACK)
                        self._settling = True
                finally:
                    run.handed_back = True
            if self._load_count != before:
                await self._new_batch()

    async def _choose_after(self, run: _Run) -> None:
        """Choose what capture comes back with after a calibration: the pair the operator in use has now. An
        answer CaptureServer could not give keeps what was loaded."""
        if not self._uses_gloves or self._operator is None:
            return
        # A calibration saved for the operator in use was looked for a moment ago, as it was saved.
        mine = run.found is not None and run.pair.operator == self._operator
        choice = run.found if mine else await self._look(self._operator)
        self._take_answer(choice)
        self._begin_refused = None
        # A calibration that was saved wrote new files under the names it was saved as.
        if choice.definite:
            self._load(choice.pair, remade=run.saved and run.pair == choice.pair)
        elif run.saved and run.pair == self._loaded:
            self._load(self._loaded, remade=True)

    async def confirm(self, run_id: Any, token: Any) -> None:
        """Start the step offered under ``token``, on the operator's word. CaptureServer decides whether that
        step is still the one waiting, and refuses a token of a step that is not."""
        run = self._meant(run_id)
        if not isinstance(token, str) or token == "":
            raise GloveRefusal(400, "token must name the step to start")
        if not run.active:
            raise GloveRefusal(409, RUN_ENDED)
        # Before CaptureServer accepted the calibration there is no step, and nothing to send a token to.
        if run.client is None or not run.accepted:
            raise GloveRefusal(409, NOT_STARTED_YET)
        # A press is a page asking after the calibration as much as a read is.
        run.seen = self._monotonic()
        try:
            await run.client.confirm_calibration_step(step_token=token)
        except RequestRejectedError as exc:
            logger.info("CaptureServer refused a step confirmation: %s", exc)
            raise GloveRefusal(409, STALE_STEP) from None
        except (CalibrationEndedError, RuntimeError):
            # The client raises RuntimeError once the calibration it ran is no longer its active one.
            raise GloveRefusal(409, ENDED_FIRST) from None

    async def cancel_calibration(self, run_id: Any) -> None:
        """Cancel the calibration a request names. One that has ended is left as it ended."""
        await self._cancel(self._meant(run_id))

    async def _cancel(self, run: _Run) -> None:
        """Ask for a calibration to end without completing; its task words the end and brings capture back."""
        if not run.active:
            return
        run.cancel.set()
        if run.client is not None:
            await run.client.stop_calibration()

    async def aclose(self) -> None:
        """Shutdown: cancel a calibration on CaptureServer and end this service's work. Capture is not
        started again, by this service or by the monitor; the application stops it next."""
        self._closing = True
        # First: the application has more to close before it stops capture, and a session that ends
        # meanwhile is not to be asked for again.
        self._monitor.wind_down()
        run = self._run
        if run is not None and run.task is not None and not run.task.done():
            run.cancel.set()
            try:
                async with asyncio.timeout(_CLOSE_SECONDS):
                    if run.client is not None:
                        await run.client.stop_calibration()
                    await asyncio.shield(run.task)
            except Exception:  # noqa: BLE001 -- shutdown goes on whatever the calibration does, in time or not
                run.task.cancel()
            await asyncio.gather(run.task, return_exceptions=True)
        # A look a take stopped waiting for has nobody left to answer.
        for looking, _ in self._out.values():
            looking.cancel()
        self._out.clear()
        # Folder work still out is left behind with its thread, which does not hold the process.
        self._folder_thread.close()
        self._copy_thread.close()
