# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the page is told about upload: one state, its sentences, the set-up, the test and the batches.

A pure function of what the upload service knows at one moment (:class:`Snapshot`). Every field of the answer
is listed here and built from counts, sizes, times and fixed sentences (upload_text.py). The settings are in the
snapshot only so that "which values are set" can be told: no address, bucket, folder or key is put into the
answer, and the tests search the whole answer for them.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Any

from . import upload_kinds as client
from . import upload_text as text
from .upload_keychain import MEMORY
from .upload_settings import ALIGNED, UploadSettings

# The states of the Upload tab. Exactly one holds at a time.
NOT_SET_UP = "not_set_up"
SETTINGS_REFUSED = "settings_refused"
NEEDS_KEY = "needs_key"
KEY_FORGOTTEN = "key_forgotten"
KEY_RUN_OUT = "key_run_out"
KEY_DROPPED = "key_dropped"
KEY_LOST = "key_lost"
NEEDS_TEST = "needs_test"
TESTING = "testing"
TEST_FAILED = "test_failed"
HELD = "held"
WAITING = "waiting"
QUEUED = "queued"
UPLOADING = "uploading"
PAUSED_RECORDING = "paused_recording"
TRYING_AGAIN = "trying_again"
#: Ready and wanted, and waiting for the storage to answer a request an earlier run left on its way.
SETTLING = "settling"
STOPPED = "stopped"
PAUSED = "paused"
#: Nothing waits and nothing is being sent, and takes are held for a file that is not sent as it is.
TAKES_HELD = "takes_held"
#: Nothing waits, nothing is being sent and no take is held, and an operator holds a batch back.
HELD_BACK = "held_back"
UP_TO_DATE = "up_to_date"
#: Upload itself could not start; nothing of it can be used until the station's services start again.
UNAVAILABLE = "unavailable"

#: Why a request is not taken for the station computer's own page: it comes from another device (or cannot be
#: told from one), or the page is open at an address that does not name this computer.
REMOTE, ODD_ADDRESS = "remote", "address"

#: Why there is no key, as the state it puts the tab in.
_STATE_OF_GONE = {
    "forgotten": KEY_FORGOTTEN,
    "missing": KEY_FORGOTTEN,
    "run_out": KEY_RUN_OUT,
    "address_changed": KEY_DROPPED,
    "restarted": KEY_LOST,
    "replaced": KEY_FORGOTTEN,
    "value_lost": KEY_DROPPED,
}
#: The states in which the station could upload if asked to.
_READY = frozenset(
    {
        WAITING,
        QUEUED,
        UPLOADING,
        PAUSED_RECORDING,
        TRYING_AGAIN,
        SETTLING,
        STOPPED,
        PAUSED,
        TAKES_HELD,
        HELD_BACK,
        UP_TO_DATE,
    }
)


@dataclass
class BatchRow:
    """One batch as the worker last saw it."""

    session_id: str
    day: datetime.date | None
    number: int | None
    started_at: str | None
    ended_at: str | None
    #: True once no recorder has it open, False while one has, None while that is not known yet.
    ended: bool | None
    #: Takes that are uploaded, by outcome (kept, flagged, quarantined), and takes that never are, by why.
    counts: dict[str, int] = field(default_factory=dict)
    never: dict[str, int] = field(default_factory=dict)
    takes: int = 0
    takes_uploaded: int = 0
    #: Of the takes still to send, those whose record does not say whether their capture was synthetic.
    unmarked: int = 0
    #: Time-aligned copies the station has made of this batch's kept takes, and how many of them were sent.
    copies: int = 0
    copies_uploaded: int = 0
    #: Kept takes of this batch that have no aligned copy because their alignment failed or was refused, on a
    #: station that uploads aligned copies: they are sent without one.
    unaligned: int = 0
    #: Kept takes of this batch that have no aligned copy and no fault recorded, counted only while the
    #: station has time alignment switched off: they are sent without one by the station's own choice.
    unaligned_off: int = 0
    bytes: int = 0
    bytes_uploaded: int = 0
    uploaded_at: str | None = None
    #: Whether its takes are all at the storage and its own record, which says so there, is still to send.
    record_due: bool = False
    #: Whether an operator holds the batch back: no more takes of it are sent until it is released.
    held: bool = False
    #: Whether takes of it are at this destination while a file beside them was never sent there.
    files_owed: bool = False
    #: Whether it is the batch this station's own recorder has open: its settled takes are sent between
    #: takes. An open batch without this is another recorder's, and waits for its end.
    open_here: bool = False
    #: Of the open batch here: kept takes whose time-aligned copy the aligner still owes.
    copies_awaited: int = 0

    @property
    def unsent(self) -> bool:
        """Whether a take or a copy of it is not uploaded."""
        return self.takes_uploaded < self.takes or self.copies_uploaded < self.copies

    @property
    def sends(self) -> bool:
        """Whether takes of it may be sent now: it has ended, or this station's recorder has it open (the
        worker's ``upload_plan.sends_now``, by the row)."""
        return self.ended is True or (self.ended is False and self.open_here)

    @property
    def waits(self) -> bool:
        """Whether it may be sent now and something of it is still to send: a take, a copy, the files beside
        takes already sent, or its own record. No take of a batch held back is, nor its record; see
        :attr:`owes_files` for its files."""
        return self.sends and not self.held and (self.unsent or self.files_owed or self.record_due)

    @property
    def owes_files(self) -> bool:
        """Whether it is held back and the files beside its uploaded takes are still to send."""
        return self.sends and self.held and self.files_owed

    @property
    def only_files(self) -> bool:
        """Whether all that is sent of it now is the files beside takes already uploaded."""
        return self.files_owed and (self.held or not self.unsent)

    @property
    def done(self) -> bool:
        """Whether it has ended, had something to send, and all of it was sent."""
        owes_record = self.record_due and not self.held
        sent = not self.unsent and not self.files_owed and not owes_record
        return self.ended is True and self.takes > 0 and sent


@dataclass
class Snapshot:
    """Everything the answer is built from."""

    now: datetime.datetime
    settings: UploadSettings | None
    settings_problem: str | None
    #: The saved state (upload_state.py): the switch, the pause, the key's record, the last test, a hold.
    state: dict[str, Any]
    rows: list[BatchRow]
    recording: bool = False
    #: The checks of a test that is running now, else None.
    testing: list[dict[str, Any]] | None = None
    #: The batch being sent now, else None; with ``retry`` set while a failed request waits to be tried again.
    running: str | None = None
    retry: dict[str, Any] | None = None
    #: Why sending stopped, else None. ``again_at`` is when it is tried again by itself and ``again_in_s`` how
    #: many seconds are left until then; both None for a stop that stays until someone presses Retry now.
    stopped: dict[str, Any] | None = None
    #: Batches uploaded whole on earlier days, which the list leaves out.
    older_uploaded: int = 0
    #: Whether the capture side says it serves its mock now; None while that is not known.
    mock_capture: bool | None = None
    #: Whether an Upload now was pressed and is still to be carried out.
    requested: bool = False
    #: Whether the uploader is waiting for the storage to answer a request of an earlier run.
    settling: bool = False
    #: Whether upload's own record could not be read when this run first looked at it.
    state_unreadable: bool = False
    #: Whether the batch being recorded is a practice batch, as the recorder says.
    practice: bool = False
    #: Whether a batch's hold could not be looked at when the batches were last read.
    holds_unreadable: bool = False
    #: The session this recorder has open, where ``open_known`` says that this is known: End of day is about
    #: that batch, not about one another recorder has open.
    open_session: str | None = None
    open_known: bool = False


def _comes_back(snap: Snapshot) -> bool:
    """Whether uploading has stopped and is tried again by itself: the cause is one that passes by itself,
    Upload automatically is on and nobody paused. The uploader lifts such a stop by the same rule."""
    stopped = snap.stopped
    waits = stopped is not None and stopped.get("again_at") is not None
    return waits and bool(snap.state["auto"]) and not snap.state["paused"]


def _again(snap: Snapshot) -> str:
    """When a stop is tried again by itself, as it is said: "at 14:35", or "shortly" once that time has come.

    The wait runs on a clock that stands still while the computer sleeps, and a take being recorded holds the
    try a little longer, so the try can come after the time of day noted at the stop. A time already past is
    never shown.
    """
    stopped = snap.stopped
    due = text.instant(stopped["again_at"])
    ahead = bool(stopped.get("again_in_s")) and due is not None and due > snap.now
    return f"at {text.clock(stopped['again_at'])}" if ahead else "shortly"


def _kinds_sentence(row: BatchRow) -> str:
    """What a batch holds: "35 kept and 2 flagged", or what there is when nothing of it is uploaded."""
    parts = [f"{number} {outcome}" for outcome, number in row.counts.items() if number]
    if not parts:
        never, mock = sum(row.never.values()), row.never.get("mock", 0)
        if _only(row, "practice"):
            # Said for what it is: a practice batch is not one whose upload went wrong.
            return f"{text.count(never, 'practice take')}, never uploaded"
        if never and mock == never:
            # And so is a batch of nothing but mock capture.
            return f"{text.count(mock, 'take')} recorded with mock capture, never uploaded"
        return f"{text.count(never, 'take')}, none of them uploaded" if never else "no takes"
    return " and ".join([", ".join(parts[:-1]), parts[-1]]) if len(parts) > 1 else parts[0]


def _only(row: BatchRow, why: str) -> bool:
    """Whether a batch holds takes and every one of them is never uploaded for the one reason ``why``."""
    return row.takes == 0 and row.never.get(why, 0) > 0 and row.never[why] == sum(row.never.values())


def _only_mock(row: BatchRow) -> bool:
    """Whether a batch holds takes and every one of them was recorded with mock capture."""
    return _only(row, "mock")


def _mock_batch(row: BatchRow, snap: Snapshot) -> bool:
    """Whether an open batch is one of mock capture: the capture side serves its mock and it holds no real take."""
    return bool(snap.mock_capture) and row.takes == 0


def _mixed(row: BatchRow, snap: Snapshot) -> bool:
    """Whether an open batch holds real takes and also takes that are never uploaded for being recorded with
    mock capture, or is getting such takes now."""
    return row.takes > 0 and (bool(snap.mock_capture) or row.never.get("mock", 0) > 0)


def can_hold(row: BatchRow, *, mock_capture: bool | None = False, practice: bool = False) -> bool:
    """Whether a batch can be held back: one that is, or may come to hold, takes that are uploaded. A practice
    batch and one of mock capture never leave the station, so there is nothing of them to hold. An open batch
    is one of those by what is being recorded now (``practice``, ``mock_capture``), also before its first take."""
    if _only(row, "practice") or _only_mock(row):
        return False
    return not (row.ended is False and (practice or (bool(mock_capture) and row.takes == 0)))


def _holdable(row: BatchRow, snap: Snapshot) -> bool:
    """:func:`can_hold` by what a snapshot says is being recorded."""
    return can_hold(row, mock_capture=snap.mock_capture, practice=snap.practice)


def _progress(row: BatchRow) -> str:
    """How far a batch is: "22 of 38 takes, 2.3 of 4.0 GB"."""
    takes = f"{row.takes_uploaded} of {text.count(row.takes, 'take')}"
    return f"{takes}, {text.size(row.bytes_uploaded)} of {text.size(row.bytes)}"


def _open_here_why(snap: Snapshot, state: str, has_key: bool) -> str:
    """What is said of the batch this station's recorder has open, when nothing else is: whether its takes
    go by themselves, at a press, or wait for a key."""
    if not has_key:
        return text.OPEN_WAITS_FOR_KEY
    if not (snap.state["auto"] and state in _READY):
        return text.OPEN_TAKES_CAN_GO
    return text.OPEN_TAKE_RECORDING if snap.recording else text.OPEN_TAKES_GO


def _open_here_held(row: BatchRow) -> str:
    """What is added to this station's open batch about what does not go now, each with a space before it:
    takes held or set aside, which must not look lost, and copies the aligner still owes."""
    said = ""
    if row.never.get("odd"):
        said += f" {text.odd_takes(row.never['odd'])}"
    if row.never.get("aside"):
        said += f" {text.set_aside_takes(row.never['aside'])}"
    if row.copies_awaited:
        said += f" {text.copies_awaited(row.copies_awaited)}"
    return said


def _going_word(row: BatchRow, snap: Snapshot, state: str, next_up: str | None) -> tuple[str, str]:
    """The word, and its state, of a batch with something to send: being sent, stopped, next, or waiting."""
    if snap.running == row.session_id:
        return {
            TRYING_AGAIN: ("Trying again", "trying_again"),
            PAUSED_RECORDING: ("Paused", "paused"),
        }.get(state, ("Uploading", "uploading"))
    if snap.stopped is not None and snap.stopped.get("batch") == row.session_id:
        return (f"Trying again {_again(snap)}", "trying_again") if _comes_back(snap) else ("Stopped", "stopped")
    if snap.state["key"] is None:
        return "Waiting for a key", "waiting_for_key"
    if snap.running is not None and next_up == row.session_id:
        return "Next", "next"
    return ("Paused", "paused") if state == PAUSED else ("Waiting", "waiting")


def _row(row: BatchRow, snap: Snapshot, state: str, next_up: str | None) -> dict[str, Any]:
    """One batch as the page lists it: its name, a sentence, a word for its state and its numbers."""
    today = snap.now.date()
    name = text.batch_name(row.day, row.number, today)
    span = f"{text.clock(row.started_at)} to {text.clock(row.ended_at)}".strip()
    has_key = snap.state["key"] is not None
    if row.ended is None:
        # Not open on this station and not yet seen to have ended: said as that, never as open.
        began = f"Started at {text.clock(row.started_at)}. " if row.started_at else ""
        sentence = f"{began}{text.BATCH_JUST_ENDED}"
        word, word_state = ("Will wait", "will_wait") if not has_key else ("Not yet", "not_yet")
        if row.held:
            # Its button reads Release and it is counted as held back: the row says so too.
            sentence += f" {text.HELD_BACK_ROW}"
            word, word_state = "Held back", "held_back"
    elif row.ended is False:
        # Open. Another recorder's is sent once it has ended; this station's own sends its settled takes
        # between takes. One that holds no real take while the capture side serves its mock is a batch of
        # mock capture, and one started as practice a practice batch: each is said so, rather than as one
        # that will be sent.
        mock_batch = _mock_batch(row, snap)
        if _only(row, "practice"):
            # Started as a practice batch, by its takes' own records: never promised an upload.
            why = text.PRACTICE_BATCH_OPEN
        elif mock_batch:
            why = text.MOCK_BATCH_OPEN
        elif row.held:
            # Said before anything else about it: no upload is promised for it while it is held back.
            why = text.HELD_BACK_OPEN_HERE if row.open_here else text.HELD_BACK_OPEN
        elif row.open_here:
            why = _open_here_why(snap, state, has_key)
        elif snap.recording:
            why = "A take is being recorded."
        elif not has_key:
            why = "When it ends it waits here for a key."
        elif snap.state["auto"] and state in _READY:
            why = "It is uploaded when it ends."
        else:
            why = "It can be uploaded once it has ended."
        if _mixed(row, snap):
            why += f" {text.MOCK_TAKES_NEVER}"
        if row.open_here and row.takes:
            # How far it is, by the takes that are saved and checked: what the reason after it is about.
            why = f"{text.open_progress(row.takes_uploaded, row.takes)} {why}"
        if row.open_here:
            why += _open_here_held(row)
        sentence = f"Open since {text.clock(row.started_at)}. {why}" if row.started_at else f"Open. {why}"
        word, word_state = ("Will wait", "will_wait") if not has_key else ("Not yet", "not_yet")
        if row.open_here and has_key and row.takes:
            # Never "Uploaded": it is not complete while it is open, whatever of it is at the storage.
            going = row.waits or row.session_id in (snap.running, (snap.stopped or {}).get("batch"))
            word, word_state = _going_word(row, snap, state, next_up) if going else ("Open", "not_yet")
        if mock_batch:
            word, word_state = "Mock capture", "mock"
        if _only(row, "practice"):
            word, word_state = "Practice", "practice"
        elif row.held and not mock_batch:
            word, word_state = "Held back", "held_back"
    else:
        sentence = (
            f"{span}. {_kinds_sentence(row)}, {text.size(row.bytes)}."
            if row.takes
            else f"{span}. {_kinds_sentence(row)}."
        )
        if row.takes and row.never.get("mock"):
            # Beside the takes that are uploaded, the ones that never are, so nobody looks for them.
            sentence += f" {text.count(row.never['mock'], 'take')} recorded with mock capture: never uploaded."
        if row.takes and row.never.get("practice"):
            sentence += f" {text.count(row.never['practice'], 'practice take')}: never uploaded."
        if row.never.get("odd"):
            # Held, and said to be: a take that is not sent for what one of its files is must not look lost.
            sentence += f" {text.odd_takes(row.never['odd'])}"
        if row.never.get("aside"):
            # And so is one set aside at its send, which is tried again.
            sentence += f" {text.set_aside_takes(row.never['aside'])}"
        if row.held:
            sentence += f" {text.HELD_BACK_ROW}"
        if _only_mock(row):
            word, word_state = "Mock capture", "mock"
        elif _only(row, "practice"):
            word, word_state = "Practice", "practice"
        elif row.takes == 0:
            word, word_state = "Nothing to upload", "nothing"
        elif row.held and row.unsent:
            # Before every word about sending: nothing of it is sent, whatever else is going on.
            word, word_state = "Held back", "held_back"
        elif row.done:
            at = text.clock(row.uploaded_at)
            same_day = text.when(row.uploaded_at, today).startswith("today")
            word = f"Uploaded at {at}" if at and same_day else "Uploaded"
            word_state = "uploaded"
        else:
            word, word_state = _going_word(row, snap, state, next_up)
    return {
        "id": row.session_id,
        "name": name,
        "day": row.day.isoformat() if row.day is not None else None,
        "number": row.number,
        "open": row.ended is False,
        "sentence": sentence,
        "word": word,
        "state": word_state,
        "progress": _progress(row) if row.takes else "",
        "takes": row.takes,
        "takes_uploaded": row.takes_uploaded,
        "copies": row.copies,
        "copies_uploaded": row.copies_uploaded,
        "bytes": row.bytes,
        "bytes_uploaded": row.bytes_uploaded,
        "kinds": dict(row.counts),
        "never": dict(row.never),
        "uploaded_at": row.uploaded_at,
        "held": row.held,
        "can_hold": _holdable(row, snap),
    }


def _setup(snap: Snapshot, at_station: bool) -> dict[str, Any]:
    """The set-up at the side: where recordings go, the key and the connection, each said without its value."""
    today = snap.now.date()
    saved, key, gone, test = snap.settings, snap.state["key"], snap.state["key_gone"], snap.state["test"]
    if saved is not None:
        sentence = f"Set {text.when(saved.saved_at, today)} by {saved.saved_by}. "
        sentence += "The address, bucket and folders are not shown."
        if not at_station:
            sentence += " They are changed at the station computer."
        where = {
            "set": True,
            "saved_at": saved.saved_at,
            "saved_by": saved.saved_by,
            "which": saved.which_are_set(),
        }
    else:
        sentence = "Not set on this station."
        where = {"set": False, "saved_at": None, "saved_by": None, "which": {}}
    where["sentence"] = sentence
    place = "this computer's" if at_station else "the station computer's"
    if key is not None and key["where"] == MEMORY:
        about = (
            f"Held in memory since {text.when(key['since'], today)}, entered by {key['by']}. This computer has no "
            "keychain the station can use, so the key is gone when the station's services stop. It is never shown."
        )
    elif key is not None:
        about = (
            f"In {place} keychain since {text.when(key['since'], today)}, saved by {key['by']}. It is never shown."
        )
        about += (
            " Anyone using this computer's login can upload with it."
            if at_station
            else " A key is entered at the station computer."
        )
    elif gone is not None:
        left = bool(snap.state.get("key_left"))
        about = {
            "forgotten": f"None on this station. Forgotten {text.when(gone['at'], today)} by {gone['by']}.",
            "run_out": f"Run out {text.when(gone['at'], today)}."
            + ("" if left else " It was removed from this station."),
            "address_changed": (
                f"None on this station. It was forgotten {text.when(gone['at'], today)}, when the storage "
                "address, its certificate authority or the proxy was changed: a key is kept for the storage it "
                "was entered for."
            ),
            "value_lost": (
                f"None on this station. It was forgotten {text.when(gone['at'], today)}: a file that upload keeps "
                "beside its storage settings was lost or could not be trusted, and without it the station "
                "cannot tell which storage the key was entered for."
            ),
            "restarted": (
                "None on this station. It was held in memory, and the station's services were restarted since."
            ),
            "missing": (
                f"None on this station. Since {text.when(gone['at'], today)} it is no longer in this computer's "
                "keychain: it was removed there, not on this page."
            ),
            "replaced": (
                f"None on this station. The key found in this computer's keychain {text.when(gone['at'], today)} "
                "was not the one this station had recorded, as happens when the configuration folder is put "
                "back from another day. It was not used."
            ),
        }[gone["why"]]
        # While the key may still be in a keychain that could not be asked, that is said, and never "removed".
        about += f" {text.KEY_LEFT}" if left else ""
    else:
        # Never "none" while a key is known to be perhaps there, or while the record could not be read.
        about = text.KEY_UNRECORDED if snap.state.get("key_left") else "None on this station."
        about = text.KEY_NOT_KNOWN if snap.state_unreadable else about
    key_part = {
        "present": key is not None,
        "where": key["where"] if key is not None else None,
        "since": key["since"] if key is not None else None,
        "by": key["by"] if key is not None else None,
        "sentence": about,
    }
    current = _current_test(snap)
    passed_at = test["at"] if test is not None and test["passed"] else None
    last = f" It last passed {text.when(passed_at, today)}." if passed_at else ""
    if key is None:
        run_out = gone is not None and gone["why"] == "run_out"
        connection = (
            "Cannot be tested with a key that has run out." if run_out else "Cannot be tested without a key."
        ) + last
    elif current is not None and current["passed"]:
        connection = f"Passed the test {text.when(current['at'], today)}."
    elif current is not None:
        connection = f"Failed the test {text.when(current['at'], today)}." + last
    else:
        connection = "Not tested with these settings and this key." + last
    return {
        "settings": where,
        "key": key_part,
        "connection": {
            "sentence": connection,
            "passed_at": passed_at,
            "testable": saved is not None and key is not None,
        },
    }


def speaks_for(test: dict[str, Any], saved: UploadSettings, key: dict[str, Any]) -> bool:
    """Whether a test's result was made with these settings and this key.

    The settings by their saved revision and by the digest of everything in them that decides where data
    goes: the revision is a text the settings file itself carries, so it alone is not taken for the settings.
    """
    made_for = (test["revision"], test["destination"], test["key"])
    return made_for == (saved.revision, saved.destination_digest(), key["id"])


def _current_test(snap: Snapshot) -> dict[str, Any] | None:
    """The last test, when it was made with the settings and the key that are in force now."""
    test, key, saved = snap.state["test"], snap.state["key"], snap.settings
    if test is None or key is None or saved is None:
        return None
    return test if speaks_for(test, saved, key) else None


def _state(snap: Snapshot) -> str:
    """The one state the tab is in."""
    state, key = snap.state, snap.state["key"]
    if snap.settings_problem is not None:
        return SETTINGS_REFUSED
    if snap.settings is None:
        return NOT_SET_UP
    if snap.testing is not None:
        return TESTING
    if key is None:
        gone = state["key_gone"]
        return _STATE_OF_GONE[gone["why"]] if gone is not None else NEEDS_KEY
    if state["hold"] is not None:
        return HELD
    current = _current_test(snap)
    if current is None:
        return NEEDS_TEST
    if not current["passed"]:
        return TEST_FAILED
    if state["paused"] and snap.stopped is None:
        # Said from the moment Pause is pressed, also while the worker is still letting go of what it sent.
        return PAUSED
    if snap.settling and (state["auto"] or snap.requested):
        # Wanted, and held up by a request of an earlier run: said as that, not as an upload that stands still.
        return SETTLING
    if snap.running is not None:
        if snap.retry is not None:
            return TRYING_AGAIN
        return PAUSED_RECORDING if snap.recording else UPLOADING
    if snap.stopped is not None:
        return STOPPED
    if any(row.waits for row in snap.rows):
        # About to be sent: the switch is on, or Upload now was pressed and the worker has not begun yet.
        return QUEUED if state["auto"] or snap.requested else WAITING
    # Never "up to date" while takes are held: nothing waits, and not everything is uploaded.
    if _held_totals(snap.rows)["takes"]:
        return TAKES_HELD
    # Nor while a batch is held back: a hold that was forgotten must stay said.
    return HELD_BACK if _held_back_totals(snap)["batches"] else UP_TO_DATE


def _held_totals(rows: list[BatchRow]) -> dict[str, int]:
    """The takes that are held for a file that is not sent as it is, or set aside for one that could not be
    sent, and the batches they are in: counted apart from what waits, since neither is sent now."""
    held = [row.never.get("odd", 0) + row.never.get("aside", 0) for row in rows]
    return {"batches": sum(1 for number in held if number), "takes": sum(held)}


def _held_words(rows: list[BatchRow]) -> dict[str, Any]:
    """What is said of those takes, for the state line and for the notice: the held ones first, then the ones
    set aside, each in its own words, and what there is to do. A take set aside can be tried at a press."""
    odd = sum(row.never.get("odd", 0) for row in rows)
    aside = sum(row.never.get("aside", 0) for row in rows)
    parts = [(text.takes_held(odd), text.TAKES_HELD_DETAIL, text.TAKES_HELD_STEPS, text.TAKES_HELD_WHAT_TO_DO)]
    if aside:
        said = (
            text.takes_set_aside(aside),
            text.TAKES_SET_ASIDE_DETAIL,
            text.TAKES_SET_ASIDE_STEPS,
            text.TAKES_SET_ASIDE_WHAT_TO_DO,
        )
        parts = [*parts, said] if odd else [said]
    return {
        "headline": " ".join(part[0] for part in parts),
        "detail": " ".join(part[1] for part in parts),
        "steps": [step for part in parts for step in part[2]],
        "what_to_do": " ".join(part[3] for part in parts),
        "actions": ["upload_now"] if aside else [],
        "count": text.held_words(odd, aside),
    }


def _held_back_totals(snap: Snapshot) -> dict[str, int]:
    """The batches an operator holds back, and the takes of them that are not uploaded: counted apart from
    what waits, since nothing sends them until someone releases the batch. A hold on a batch that turned out
    to be one that never leaves the station keeps nothing back, and is not counted."""
    held = [row for row in snap.rows if row.held and _holdable(row, snap)]
    return {"batches": len(held), "takes": sum(row.takes - row.takes_uploaded for row in held)}


def _waiting_totals(rows: list[BatchRow]) -> dict[str, int]:
    """What waits to be sent: batches, takes and bytes."""
    waiting = [row for row in rows if row.waits]
    return {
        "batches": len(waiting),
        "takes": sum(row.takes - row.takes_uploaded for row in waiting),
        "bytes": sum(row.bytes - row.bytes_uploaded for row in waiting),
    }


def _files_wait(rows: list[BatchRow]) -> int:
    """How many of the batches that wait do so for the files beside takes already uploaded."""
    return sum(row.waits and row.files_owed for row in rows)


def _waiting_sentence(waiting: dict[str, int], files: int) -> str:
    """ "2 batches are waiting to be uploaded: 75 takes, 7.9 GB." """
    verb = "is" if waiting["batches"] == 1 else "are"
    takes = f"{text.count(waiting['takes'], 'take')}, " if waiting["takes"] else ""
    batches = text.count(waiting["batches"], "batch", "batches")
    if not waiting["takes"] and not waiting["bytes"]:
        if not files:
            # Only a batch's own record is still to send: there is no take and no size to name.
            return f"{batches} {verb} waiting to be uploaded."
        # Every take is at the storage; what waits is the files that describe them, and where that is so of
        # some batches only, of how many.
        some = "" if files == waiting["batches"] else f", for {files} of them"
        return f"{batches} {verb} waiting to be uploaded: the files beside takes already uploaded{some}."
    return f"{batches} {verb} waiting to be uploaded: {takes}{text.size(waiting['bytes'])}."


def _failure_lines(kind: str, record: dict[str, Any]) -> dict[str, Any]:
    """A failure of the test or of an upload as the state line's sentences and buttons."""
    worded = text.failure(kind, clock_ahead_s=record.get("clock_ahead_s"), folder=record.get("folder"))
    detail = worded["detail"]
    if kind == client.FORBIDDEN and "writable" in record:
        detail = f"{text.may_write_elsewhere(record['writable'])} {detail}"
    return {
        "headline": worded["headline"],
        "detail": detail,
        "actions": worded["actions"],
        "steps": worded["steps"],
    }


def _lines(snap: Snapshot, state: str) -> dict[str, Any]:
    """The state line: the sentence, the line under it, and the buttons it offers."""
    today = snap.now.date()
    rows = {row.session_id: row for row in snap.rows}
    waiting = _waiting_totals(snap.rows)
    # This station's own open batch before one another recorder has open: the line is about what goes here.
    still_open = sorted((row for row in snap.rows if row.ended is False), key=lambda row: not row.open_here)
    open_row = still_open[0] if still_open else None
    open_name = text.batch_name(open_row.day, open_row.number, today, possessive=True) if open_row else ""
    gone = snap.state["key_gone"] or {}
    steps: list[str] = []
    if state == SETTINGS_REFUSED:
        return _failure_lines(snap.settings_problem, {})
    if state == NOT_SET_UP:
        headline = "Upload is not set up on this station."
        detail = (
            "Recordings stay on this computer until it is. You need two things from your team: the storage "
            "settings file and an access key."
        )
        actions = ["set_up"]
    elif state == TESTING:
        headline = "Testing the connection to the remote storage."
        detail = "Only small test files are sent. No recording is touched."
        actions = ["stop_test"]
    elif state == NEEDS_KEY:
        headline = "Where recordings go is set. Enter the access key."
        detail = "Nothing is uploaded from this station until a key is entered and the connection is tested."
        actions = ["enter_key"]
    elif state == KEY_FORGOTTEN:
        headline = "The access key is forgotten. Nothing more is uploaded."
        detail = (
            f"{text.KEY_LEFT} "
            if snap.state.get("key_left")
            else f"It was removed from this computer {text.when(gone.get('at'), today)}. "
        )
        if open_row is not None and open_row.open_here:
            detail += f"{open_name[0].upper()}{open_name[1:]}'s takes wait on this station. "
        elif open_name:
            detail += f"{open_name[0].upper()}{open_name[1:]} will wait on this station when it ends. "
        detail += "Enter a key to carry on."
        actions = ["enter_key"]
    elif state == KEY_RUN_OUT:
        worded = text.failure(client.KEY_EXPIRED)
        headline, detail, actions = worded["headline"], worded["detail"], ["enter_key"]
    elif state == KEY_DROPPED and gone.get("why") == "value_lost":
        headline, detail, actions = text.VALUE_LOST["headline"], text.VALUE_LOST["detail"], ["enter_key"]
    elif state == KEY_DROPPED:
        headline = "The storage address was changed, so the access key was forgotten."
        detail = (
            "A key is kept only for the storage it was entered for, so it can never be sent to another. Enter "
            "the key for the storage that is set now."
        )
        actions = ["enter_key"]
    elif state == KEY_LOST:
        headline = "The access key is gone: it was held in memory only."
        detail = (
            "This computer has no keychain the station can use, and the station's services were restarted. "
            "Nothing is lost. Enter the key again to carry on."
        )
        actions = ["enter_key"]
    elif state == HELD:
        hold = snap.state["hold"]
        return _failure_lines(hold["kind"], hold)
    elif state == NEEDS_TEST:
        headline = "The connection has not been tested with these settings and this key."
        detail = "Nothing is sent until the test has passed. " + text.TEST_HOLDS
        actions = ["test"]
    elif state == TEST_FAILED:
        test = _current_test(snap)
        return _failure_lines(test["kind"], test)
    elif state in (UPLOADING, PAUSED_RECORDING, TRYING_AGAIN):
        row = rows.get(snap.running)
        name = text.batch_name(row.day, row.number, today, possessive=True) if row else "a batch"
        to_go = text.size(row.bytes - row.bytes_uploaded) if row else ""
        after = [other for other in snap.rows if other.waits and other.session_id != snap.running]
        then = f", then {text.batch_name(after[0].day, after[0].number, today, possessive=True)}" if after else ""
        actions = ["pause"]
        if state == UPLOADING and row is not None and row.only_files:
            # Not said as takes going: of a batch held back none does, and of another none is left.
            headline, detail = text.sending_own_files(name), text.SENDING_OWN_FILES
        elif state == UPLOADING:
            headline = (
                f"Uploading {name}: {row.takes_uploaded} of {text.count(row.takes, 'take')}."
                if row
                else "Uploading."
            )
            detail = (
                f"{to_go} to go{then}. Recording can carry on: uploading waits while a take is being recorded."
            )
        elif state == PAUSED_RECORDING:
            headline = "Uploading is paused while a take is being recorded."
            detail = f"It carries on by itself when the take ends. {name[0].upper()}{name[1:]} has {to_go} to go."
            actions = []
        else:
            retry = snap.retry
            busy = retry["kind"] == client.BUSY
            cause = "The storage is busy." if busy else "The storage did not answer."
            headline = f"{cause} Trying again in {text.count(max(1, round(retry['in_s'])), 'second')}."
            sent = sum(other.takes_uploaded for other in snap.rows)
            detail = (
                f"This is try {retry['try']} of {retry['of']}. The {text.count(sent, 'take')} already uploaded "
                "stay uploaded. There is nothing you need to do."
            )
    elif state == SETTLING:
        headline, detail, actions = text.SETTLING["headline"], text.SETTLING["detail"], ["pause"]
    elif state == TAKES_HELD:
        said = _held_words(snap.rows)
        headline, detail, steps, actions = said["headline"], said["detail"], said["steps"], said["actions"]
    elif state == HELD_BACK:
        headline = text.batches_held_back(_held_back_totals(snap)["batches"])
        detail, actions = f"{text.HELD_BACK_NOTHING_ELSE} {text.HELD_BACK_DETAIL}", []
        if any(row.owes_files for row in snap.rows):
            # Something is still to send, and with the switch off only a press sends it: said, and offered.
            wanted = snap.state["auto"] or snap.requested
            how = text.HELD_BACK_FILES_BY_THEMSELVES if wanted else text.HELD_BACK_FILES_PRESS
            detail = f"{text.HELD_BACK_FILES_OWED} {how} {text.HELD_BACK_DETAIL}"
            actions = [] if wanted else ["upload_now"]
    elif state == STOPPED:
        stopped = snap.stopped
        worded = text.failure(stopped["kind"])
        row = rows.get(stopped.get("batch"))
        cause = {
            client.UNREACHABLE: "the storage could not be reached",
            client.BUSY: "the storage stayed busy",
            client.DAMAGED: "files kept arriving damaged",
            client.BROKEN_PARTS: "the storage kept losing a file sent in parts",
            "disk": "a recording could not be read from this computer's disk",
            "record": "the list of what was uploaded could not be written",
        }.get(stopped["kind"], "the storage could not be reached")
        comes_back = _comes_back(snap)
        if comes_back:
            headline = f"Uploading stopped: {cause}. Trying again {_again(snap)}."
        elif stopped.get("again_at") is not None:
            # A cause that passes by itself, on a station that does not send by itself now.
            headline = f"Uploading stopped: {cause}."
        else:
            headline = f"{text.STOPPED_UNTIL_FIXED}: {cause}."
        if row is not None:
            name = text.batch_name(row.day, row.number, today, possessive=True)
            # With every take there, what stopped is sent after them: a copy, a file beside the takes, or the
            # batch's own record. There is no next take to name.
            where = (
                f"at take {row.takes_uploaded + 1} of {row.takes}"
                if row.takes_uploaded < row.takes
                else "after its last take, at what is sent after the takes"
            )
            detail = (
                f"{name[0].upper()}{name[1:]} stopped {where}, after "
                f"{text.count(stopped['tries'], 'try', 'tries')}. The {text.count(row.takes_uploaded, 'take')} "
                "already uploaded are safe and are not sent again. Recording is not affected."
            )
        else:
            detail = "What was uploaded is safe and is not sent again. Recording is not affected."
        if stopped.get("several"):
            # Not one take's doing any more: said first, with what became of the takes.
            detail = f"{text.SEVERAL_IN_A_ROW} {detail}"
        if comes_back:
            detail += f" {text.COMES_BACK}"
        elif stopped.get("again_at") is not None:
            detail += f" {text.NOT_BY_ITSELF_PAUSED if snap.state['paused'] else text.NOT_BY_ITSELF_OFF}"
        else:
            detail += f" {text.STAYS_STOPPED}"
        local = stopped["kind"] in ("disk", "record")
        steps = (
            [
                "Check this computer's recordings disk: this station's log says what could not be read or "
                "written.",
                "Press Retry now.",
            ]
            if local
            else [
                worded["steps"][0],
                "Press Test connection. It says which part does not answer.",
                text.RETRY_AT_ONCE if comes_back else "Press Retry now.",
            ]
        )
        actions = ["upload_now"]
    elif state == PAUSED:
        headline = "Uploading is paused."
        # Carry on takes up what was being sent. With the switch off and nothing asked for, it only lifts the
        # pause, and that is said.
        carries_on = snap.state["auto"] or snap.requested
        detail = (
            "Nothing is sent until you press Carry on."
            if carries_on
            else "Nothing is sent. Upload automatically is off: press Carry on, then Upload now."
        )
        detail += f" {_waiting_sentence(waiting, _files_wait(snap.rows))}" if waiting["batches"] else ""
        actions = ["resume"]
    elif state == WAITING:
        headline = _waiting_sentence(waiting, _files_wait(snap.rows))
        detail = "Upload automatically is off, so nothing leaves this station until you press Upload now."
        actions = ["upload_now"]
    elif state == QUEUED:
        headline = _waiting_sentence(waiting, _files_wait(snap.rows))
        detail = (
            "Uploading starts by itself. Recording can carry on: uploading waits while a take is being recorded."
        )
        actions = ["pause"]
    else:
        headline = (
            "Every finished batch is uploaded."
            if any(row.done for row in snap.rows) or snap.older_uploaded
            else "Nothing is waiting to be uploaded."
        )
        detail = ""
        if open_row is not None:
            # What is promised for the open batch is what its own row says: nothing for a practice batch or
            # one of mock capture.
            if _only(open_row, "practice"):
                ends = text.PRACTICE_BATCH_OPEN
            elif _mock_batch(open_row, snap):
                ends = text.MOCK_BATCH_OPEN
            else:
                if open_row.open_here:
                    ends = text.OPEN_TAKES_GO if snap.state["auto"] else text.OPEN_TAKES_CAN_GO
                else:
                    ends = (
                        "It is uploaded when it ends."
                        if snap.state["auto"]
                        else "It can be uploaded once it has ended."
                    )
                ends += f" {text.MOCK_TAKES_NEVER}" if _mixed(open_row, snap) else ""
            detail = f"{open_name[0].upper()}{open_name[1:]} is still open. {ends}"
        actions = []
    return {"headline": headline, "detail": detail, "actions": actions, "steps": steps}


#: The header's one line, by state: its words and the shape the page draws beside them.
_HEADER = {
    NOT_SET_UP: ("Upload not set up", "off"),
    SETTINGS_REFUSED: ("Upload needs attention", "attention"),
    NEEDS_KEY: ("Upload waiting: no access key", "waiting"),
    KEY_FORGOTTEN: ("Upload waiting: no access key", "waiting"),
    KEY_DROPPED: ("Upload waiting: no access key", "waiting"),
    KEY_LOST: ("Upload waiting: no access key", "waiting"),
    KEY_RUN_OUT: ("Upload waiting: access key run out", "waiting"),
    NEEDS_TEST: ("Upload needs attention", "attention"),
    TESTING: ("Upload: testing the connection", "active"),
    TEST_FAILED: ("Upload needs attention", "attention"),
    HELD: ("Upload needs attention", "attention"),
    PAUSED_RECORDING: ("Upload paused while recording", "paused"),
    TRYING_AGAIN: ("Upload: trying again", "retry"),
    SETTLING: ("Upload: waiting for the storage", "retry"),
    STOPPED: ("Upload needs attention", "attention"),
    PAUSED: ("Upload paused", "paused"),
    UP_TO_DATE: ("Upload up to date", "ok"),
}


def _header(snap: Snapshot, state: str) -> dict[str, str]:
    """Upload's line in the header of every screen."""
    waiting = _waiting_totals(snap.rows)
    held = _held_totals(snap.rows)["takes"]
    back = _held_back_totals(snap)["batches"]
    # Said at the end of whatever the line is about, while the station could upload: never left out.
    held_back = f"; {text.count(back, 'batch', 'batches')} held back" if back and state in _READY else ""
    if state == TAKES_HELD:
        words = f"Upload needs attention: {_held_words(snap.rows)['count']}{held_back}"
        return {"text": words, "shape": "attention"}
    if state == HELD_BACK:
        return {"text": f"Upload: {text.count(back, 'batch', 'batches')} held back", "shape": "waiting"}
    if state == UPLOADING:
        row = next((row for row in snap.rows if row.session_id == snap.running), None)
        words = f"Uploading: {row.takes_uploaded} of {text.count(row.takes, 'take')}" if row else "Uploading"
        if row is not None and row.only_files:
            words = "Uploading: a batch's own files"
        shape = "active"
    elif state in (WAITING, QUEUED):
        lead = "Upload off" if state == WAITING else "Upload"
        words, shape = f"{lead}: {text.count(waiting['batches'], 'batch', 'batches')} waiting", "waiting"
    elif state == STOPPED and _comes_back(snap):
        # Not "needs attention": the station is waiting out a cause that passes by itself.
        words, shape = f"Upload stopped: trying again {_again(snap)}", "retry"
    else:
        words, shape = _HEADER[state]
    if held and state in _READY:
        # What can be sent goes on and is said as ever; the held takes are said beside it, never left out.
        words += f"; {_held_words(snap.rows)['count']}"
    return {"text": f"{words}{held_back}", "shape": shape}


def _switch_sentence(snap: Snapshot, state: str) -> str:
    """What stands under the Upload automatically switch."""
    on = snap.state["auto"]
    if on and snap.state["key"] is None:
        return "On, and waiting for an access key. It carries on by itself once a key is entered."
    if on:
        return (
            f"{text.AUTO_ON} Uploading waits while a take is being recorded. The switch belongs to this station "
            "computer, not to one operator."
        )
    if state in _READY:
        return "Off, and it stays off until someone switches it on."
    return "Off, and it stays off until someone switches it on. It can be switched on once upload is set up."


def _test_part(snap: Snapshot) -> dict[str, Any]:
    """The connection test: its checks in their two groups, how far it is, and the report as text."""
    test = snap.state["test"]
    running = snap.testing is not None
    checks = snap.testing if running else (test["checks"] if test is not None else [])
    made = [check for check in checks if check["state"] not in ("waiting", "running")]
    groups = [
        {
            "id": group,
            "title": title,
            "note": note,
            "checks": [check for check in checks if check["group"] == group],
        }
        for group, title, note in text.TEST_GROUPS
    ]
    at = test["at"] if test is not None and not running else None
    return {
        "running": running,
        "checked": len(made),
        "of": len(checks),
        "passed": None if running or test is None else bool(test["passed"]),
        "current": _current_test(snap) is not None and not running,
        "at": at,
        "groups": groups,
        "report": text.report_text(checks, text.when(at, snap.now.date())) if checks and not running else "",
        "report_note": text.TEST_REPORT_NOTE,
    }


REMOTE_NOTICE = {
    "headline": "Upload is set up and changed at the station computer only.",
    "detail": (
        "This page is open on another device. From here you can watch uploads, pause and start them, hold a "
        "batch back and release it, test the connection and forget the key. Keys and storage settings are typed "
        "at the station, so they never travel over the network."
    ),
}
ADDRESS_NOTICE = {
    "headline": "This page is open at an address that does not name this computer.",
    "detail": (
        "A key and a storage setting are entered only where the page is open at http://localhost or 127.0.0.1 "
        "on the station computer. Open it there, with the same port, to set upload up or change it. Everything "
        "else works from here."
    ),
}
MEMORY_NOTICE = {
    "headline": "This computer has no keychain the station can use: the key is held in memory.",
    "detail": (
        "It is never written to a file. It lasts until the station's services are stopped or this computer is "
        "shut down, restarted or logged out; then enter the key again. Uploading works as usual until then."
    ),
}


def _switch_held(on: bool, ready: bool, at_station: bool, station_problem: str | None) -> str | None:
    """Why the switch cannot be switched on from this page now, or None. Switching it off is never held."""
    if on:
        return None
    if not ready:
        return text.TEST_HOLDS
    if at_station:
        return None
    return text.NOT_A_LOOPBACK_ADDRESS if station_problem == ODD_ADDRESS else text.AUTO_AT_STATION


def _own_open(snap: Snapshot) -> list[BatchRow]:
    """The open batches End of day is about: the one this recorder has open where that is known, and no
    practice batch, whose end is the operator's own step."""
    own = [row for row in snap.rows if row.ended is False and not _only(row, "practice")]
    if snap.open_known:
        own = [] if snap.practice else [row for row in own if row.session_id == snap.open_session]
    return own


def _end_of_day(snap: Snapshot, on: bool, ready: bool) -> str | None:
    """What End of day says of the open batch: that saving ends it so that it is uploaded, or that it is
    left open for its hold. None while saving does nothing to say. The command goes by the same answer."""
    if not (on and ready):
        return None
    own = _own_open(snap)
    if any(not row.held for row in own):
        return text.END_OF_DAY_WILL_END
    return text.END_OF_DAY_LEAVES_HELD if own else None


def describe(snap: Snapshot, at_station: bool, station_problem: str | None = None) -> dict[str, Any]:
    """The whole answer for the page. ``at_station`` is whether the request came from the station computer's
    own page, which is where a key or a setting may be typed and the switch switched on; when it did not,
    ``station_problem`` says why (``REMOTE`` when not given)."""
    state = _state(snap)
    lines = _lines(snap, state)
    waiting_rows = [row for row in snap.rows if row.waits]
    next_up = next((row.session_id for row in waiting_rows if row.session_id != snap.running), None)
    key = snap.state["key"]
    notices = []
    if not at_station and station_problem == ODD_ADDRESS:
        notices.append({"id": "address", **ADDRESS_NOTICE})
    elif not at_station:
        notices.append({"id": "remote", **REMOTE_NOTICE})
    if key is not None and key["where"] == MEMORY:
        notices.append({"id": "memory", **MEMORY_NOTICE})
    if snap.state.get("key_left"):
        notices.append({"id": "key_left", **text.KEY_LEFT_NOTICE})
    if snap.state_unreadable and snap.settings_problem is None:
        notices.append({"id": "state_unreadable", **text.STATE_UNREADABLE_NOTICE})
    held = _held_totals(snap.rows)
    if held["takes"] and state != TAKES_HELD:
        # Beside whatever else the state line is about; when it is about nothing else, it says this itself.
        said = _held_words(snap.rows)
        detail = f"{said['detail']} {said['what_to_do']}"
        notices.append({"id": "takes_held", "headline": said["headline"], "detail": detail})
    if snap.holds_unreadable:
        # Beside the count of batches held back, which then holds batches nobody held: this points at the disk.
        notices.append({"id": "holds_unreadable", **text.HOLDS_UNREADABLE_NOTICE})
    back = _held_back_totals(snap)
    if back["batches"] and state != HELD_BACK:
        # Beside whatever else the state line is about; when it is about nothing else, it says this itself.
        headline = text.batches_held_back(back["batches"])
        notices.append({"id": "held_back", "headline": headline, "detail": text.HELD_BACK_DETAIL})
    if snap.mock_capture:
        notices.append({"id": "mock", **text.MOCK_NOTICE})
    # Counted over every batch listed, an open one too: how many practice takes are held back.
    practice = sum(row.never.get("practice", 0) for row in snap.rows)
    if practice:
        notices.append(
            {"id": "practice", "headline": text.practice_takes(practice), "detail": text.PRACTICE_DETAIL}
        )
    ready = state in _READY
    on = bool(snap.state["auto"])
    # Counted over every batch, an open one too.
    unmarked = sum(row.unmarked for row in snap.rows)
    aligned_set = snap.settings is not None and bool(snap.settings.folder(ALIGNED))
    # Counted over every batch listed, a sent one too: its row reads "Uploaded" and its copies never existed.
    unaligned = sum(row.unaligned for row in snap.rows)
    unaligned_off = sum(row.unaligned_off for row in snap.rows)
    # Each cause in its own sentence: a fault to look into, and a switch someone chose.
    unaligned_said = [
        *([text.unaligned_takes(unaligned)] if unaligned else []),
        *([text.unaligned_switched_off(unaligned_off)] if unaligned_off else []),
    ]
    return {
        "at_station": at_station,
        "state": state,
        "headline": lines["headline"],
        "detail": lines["detail"],
        "actions": lines["actions"],
        "steps": lines["steps"],
        "notices": notices,
        "line": _header(snap, state),
        "ready": ready,
        "held": None if ready else text.TEST_HOLDS,
        "auto": {
            "on": on,
            "sentence": _switch_sentence(snap, state),
            "held": _switch_held(on, ready, at_station, station_problem),
        },
        # Said before the day's report is saved, by the rule the end-of-day command goes by.
        "end_of_day": _end_of_day(snap, on, ready),
        "paused": bool(snap.state["paused"]),
        # When a stop is tried again by itself, as the backend stored it; None for every other state and stop.
        "again_at": snap.stopped["again_at"] if state == STOPPED and _comes_back(snap) else None,
        "recording": snap.recording,
        "setup": _setup(snap, at_station),
        "test": _test_part(snap),
        "batches": [_row(row, snap, state, next_up) for row in snap.rows],
        "batches_note": text.BATCHES_NOTE,
        "waiting": _waiting_totals(snap.rows),
        "takes_held": held,
        # The batches an operator holds back, which stay said for as long as they are held.
        "held_back": back,
        # The practice takes of the batches listed, which are never uploaded; said in a notice while there are any.
        "practice_takes": practice,
        # Said while such takes are still to send, so it is read before they leave the station.
        "unmarked_takes": unmarked,
        "unmarked_note": text.unmarked_takes(unmarked) if unmarked else None,
        # Said for as long as such a take is listed: nothing else on this page tells it from an aligned one.
        "unaligned_takes": unaligned,
        "unaligned_switched_off": unaligned_off,
        "unaligned_note": " ".join(unaligned_said) or None,
        "older_uploaded": snap.older_uploaded,
        "never_note": text.NEVER_UPLOADED,
        "what_goes_where": [{"take": take, "to": to} for take, to in text.WHAT_GOES_WHERE],
        "what_goes_where_note": text.WHAT_GOES_WHERE_NOTE
        if aligned_set or snap.settings is None
        else f"{text.WHAT_GOES_WHERE_NOTE} {text.NO_ALIGNED_COPIES}",
    }


def unavailable(at_station: bool, station_problem: str | None = None) -> dict[str, Any]:
    """The answer for the page when upload itself could not start: every field the page reads, saying that
    upload needs attention and that nothing of it can be used. Recording does not depend on it."""
    nothing = {"auto": False, "paused": False, "key": None, "key_gone": None, "test": None, "hold": None}
    empty = Snapshot(
        now=datetime.datetime.now().astimezone(), settings=None, settings_problem=None, state=nothing, rows=[]
    )
    told = describe(empty, at_station, station_problem)
    refused = text.REFUSALS["unavailable"]
    told.update(
        state=UNAVAILABLE,
        headline=text.COULD_NOT_START["headline"],
        detail=text.COULD_NOT_START["detail"],
        actions=[],
        steps=[],
        line={"text": "Upload needs attention", "shape": "attention"},
        ready=False,
        held=refused,
    )
    told["auto"] = {"on": False, "sentence": refused, "held": refused}
    told["setup"]["connection"]["testable"] = False
    return told
