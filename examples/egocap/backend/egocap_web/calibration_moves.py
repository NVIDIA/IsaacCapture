# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The lens files follow their camera when the camera roles change: the one authority for that move.

A station keeps one lens (intrinsics) file per camera role, named for the role, and a solve stamps each with the
camera it was made for. When the roles change, a stamped lens file moves to the name of the role its camera now
fills; one whose camera fills no role makes way for the role's new camera by going into the calibration history.
The head camera's position and the wrist offsets are never moved: they are not a lens.

A file that names no camera is never given one as a side effect. When its role changes hands (its camera
becomes another camera or none) nothing can tell whether the camera moved or the assignment was wrong, so the
plan asks (``MovePlan.asks``), about the role's lens file and for the head role the head camera's position too.
A plan made with no answer leaves the file where it is, and the backend saves no change with a question open
(``choice_needed``). Answered "stay" it stays under its role's name, byte for byte, with its warning; "follow"
it is recorded as the camera's that had the role and is from there a stamped file like any other. A role that
had no camera asks nothing, and a file that names no camera never moves: a change that would have to move one
out of the way is refused. A ``camera`` entry that is not a camera's name is never written over: such a file is
not asked about, and stays.

A change is all or nothing. ``plan_moves`` only reads and says what would happen; ``apply_moves`` stages every
file it will put in place under a temporary name, writes a journal (the commit point), records the files that
are to follow their camera, archives and removes the role files that leave, renames the staged ones into place,
saves the roles and removes the journal. ``recover`` ends a journalled move at the next backend start: it
finishes it, or drops it when it can no longer be finished and had changed no file, and otherwise leaves the
journal with a sentence that says what to do (``standing_move``). While the journal exists no take is recorded
and the launcher does not start. backend/README.md states the whole rule.

Nothing here knows the station registry: the roles are saved through the callable it is given, and no file
outside the calibration directory is touched.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from egocap.calibration import station_store
from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    ROLE_INTRINSICS,
    CalibrationFileError,
    absent,
    camera_stamp,
    camera_stamp_note,
    read_json_object,
    read_json_object_with_sha256,
    write_json,
)
from egocap.recording.episode_layout import fsync_dir

logger = logging.getLogger("isaaccapture.egocap.calibration_moves")

#: Named by the library, whose install refuses while it stands: the command line installs without this module.
JOURNAL_NAME = station_store.ROLE_CHANGE_JOURNAL
#: The layout of the journal this software writes and carries out; a journal of a later one is left alone.
JOURNAL_VERSION = 1

#: Why no take is recorded, and why the launcher does not start, while a journal stands that a backend start
#: finishes. A reason is carried without its closing full stop.
HALF_DONE = (
    "the lens files were being moved to follow a change of the camera roles and the move is not finished; "
    "no take is recorded until the backend has finished it"
)
#: The same for a journal whose prepared copies are gone while no calibration file was changed yet: a backend
#: start drops it.
WILL_DROP = (
    "a change of the camera roles stopped before any calibration file was changed and can no longer be finished; "
    "no take is recorded until the backend is started again, which drops the change and leaves the files and "
    "the roles as they were"
)
#: What removing the journal by hand leaves, said wherever a sentence asks for that.
_AFTER_REMOVAL = (
    "the saved camera roles stay as they are, every file the move took from its place is in the calibration "
    "history, and a file that names another camera than the one in its role holds takes until that camera is "
    "calibrated again"
)
#: A journal that is damaged, or is not one this software wrote: no start can carry it out.
JOURNAL_UNREADABLE = (
    f"a change of the camera roles left {JOURNAL_NAME} in the calibration directory, and it cannot be read, so "
    "the move of the lens files cannot be finished; no take is recorded. Remove that file and start the backend "
    f"again: {_AFTER_REMOVAL}"
)
#: A journal of a later layout than this software carries out.
JOURNAL_NEWER = (
    f"a change of the camera roles left {JOURNAL_NAME} in the calibration directory, written by a newer version "
    "of this software; no take is recorded. Start that version's backend once, which finishes the move of the "
    "lens files"
)
#: A journal whose prepared copies are gone after files were already changed: it can be neither finished nor
#: dropped.
COPIES_LOST = (
    "the lens files were being moved to follow a change of the camera roles, and the copies prepared for the "
    f"move are gone, so it cannot be finished; no take is recorded. Remove {JOURNAL_NAME} from the calibration "
    f"directory and start the backend again: {_AFTER_REMOVAL}"
)
#: What a start says once it has dropped a move that had changed no file.
DROPPED = (
    "a change of the camera roles that stopped before any calibration file was changed could not be finished and "
    "was dropped: the files and the roles are as they were; make the change again on Settings, Station"
)
#: What a start says after the sentences of a move whose files are in place and whose roles were refused.
ROLES_NOT_SAVED = (
    "the camera roles of that change could not be saved, so the files now lie where that change put them and "
    "the roles are as they were: assign the cameras again on Settings, Station; a file that names another camera "
    "than the one in its role holds takes until then"
)

#: The role a head camera's position on the headset belongs to.
_HEAD_ROLE = "ego"
#: Each role in the words of a sentence: "the left wrist role".
ROLE_WORDS = {"ego": "head", "wrist_left": "left wrist", "wrist_right": "right wrist"}
#: The files that name the camera they were made for, which a "follow" or a confirmation can record.
STAMPED_FILES = (*ROLE_INTRINSICS.values(), HEAD_EXTRINSICS)
#: The two answers to what becomes of a file that names no camera when its role changes hands. A plan is made
#: as if an unanswered file stayed, so that no caller records a camera in a file without saying so; whether a
#: change may be saved with a question unanswered is ``choice_needed``'s to say.
STAY, FOLLOW = "stay", "follow"
#: Why answers of another shape are refused.
ANSWERS_MALFORMED = 'unnamed must be an object of calibration file name to "stay" or "follow"'
#: How a file is spoken of whose ``camera`` entry is there and is no name: nothing ever writes over it.
ODD_STAMP = 'has a "camera" entry that is not a camera\'s name'
#: What ends the name of a staged copy; only this module writes such a name.
_STAGED_SUFFIX = ".role_change"
#: A staged copy's name: hidden, beside its destination, and never taken for a calibration file.
_STAGED_NAME = re.compile(r"\.(?P<destination>[a-z_]+\.json)\.[0-9a-f]{32}\.role_change")
#: The temporaries the journal's own atomic write can leave when the backend stops in the middle of it.
_JOURNAL_STRAYS = f".{JOURNAL_NAME}.*.tmp"
#: The longest a camera name read from a file is repeated in a sentence.
_MAX_CAMERA_CHARS = 64


class MoveRefused(Exception):
    """A change of roles, or a confirmation, that was not made: nothing was changed. The message is one
    sentence for an operator, naming a file and never a directory."""


class MoveUnfinished(Exception):
    """A move that passed its commit point and is not ended: the journal stays and no take is recorded. The
    message is the sentence ``standing_move`` gives for the journal."""


class _Unprepared(Exception):
    """A journalled move one of whose prepared copies is gone and not in place: it cannot be finished."""


class _RolesRefused(Exception):
    """The roles a journalled move was to end with were refused by what saves them: no start can save them."""


class _Unusable(Exception):
    """A journal no start of this software carries out. The message is the sentence for an operator."""


@dataclass(frozen=True)
class MoveStep:
    """One thing a change of roles does to a calibration file: record a file that names no camera as its
    camera's, or take a stamped lens file from the name of the role it is under."""

    #: The file's name now.
    source: str
    #: The camera it is stamped for, or is recorded as the camera's.
    camera: str
    #: The file name it ends under: the role's that camera fills after the change, its own for a file that is
    #: only recorded, or None when its camera fills no role and the file is set aside in the calibration history.
    destination: str | None
    #: The SHA-256 of the file's bytes as this step finds them. A file that changed before the journal is
    #: written refuses the move; none changes after it, since no install is accepted while the journal stands.
    sha256: str = ""
    #: Whether the step records the file as the camera's, in place, and moves nothing.
    stamps: bool = False


@dataclass(frozen=True)
class Ask:
    """What a change of roles asks of a file that names no camera under a role that changes hands: whether
    it was made with the camera that had the role, and so follows it, or stays where it is."""

    file: str
    role: str
    #: The camera that had the role until this change: the one "follow" records the file for.
    camera: str
    #: The question, as one sentence for an operator, with both cases in it.
    question: str
    #: The answer the plan was made with.
    answer: str = STAY

    def to_json(self) -> dict[str, str]:
        """The wire form; ``kind`` is ``lens`` or ``head_position``, as the Station tab's listing has it."""
        kind = "head_position" if self.file == HEAD_EXTRINSICS else "lens"
        return {
            "file": self.file,
            "role": self.role,
            "camera": self.camera,
            "kind": kind,
            "answer": self.answer,
            "question": self.question,
        }


@dataclass(frozen=True)
class MovePlan:
    """What a change of the camera roles does to the calibration files, decided before anything is touched."""

    #: Empty when no file is changed. The steps that record a file come first.
    steps: tuple[MoveStep, ...] = ()
    #: Why the change cannot be made; nothing is done then.
    refusal: str | None = None
    #: Sentences for before the save, in order. A file that stays is spoken of too, so a plan with no step
    #: can have some.
    will: tuple[str, ...] = ()
    #: The same in the past tense, for after the save.
    did: tuple[str, ...] = ()
    #: Each file the change asks about, with the answer this plan was made with; stated for a refused plan
    #: too, since another answer may clear the refusal.
    asks: tuple[Ask, ...] = ()


@dataclass(frozen=True)
class StandingMove:
    """A journal that stands in the calibration directory, as an operator is told of it."""

    #: Why no take is recorded, and what ends it.
    sentence: str
    #: Whether starting the backend ends it, by finishing or dropping the move. When not, the sentence says
    #: what to do, and a backend start changes nothing.
    start_ends_it: bool


@dataclass(frozen=True)
class _Lens:
    """A calibration file that names its camera, as a plan reads it."""

    #: The camera it is stamped for; None when it names none or cannot be read.
    camera: str | None
    #: The hash of its bytes; None when it cannot be read.
    sha256: str | None
    #: Its content; None when it cannot be read.
    record: Mapping[str, Any] | None = None

    @property
    def odd(self) -> bool:
        """Whether the file can be read and has a ``camera`` entry that is no name: it is never written over."""
        return self.camera is None and self.record is not None and "camera" in self.record

    @property
    def waits(self) -> bool:
        """Whether the file can be read and has no ``camera`` entry: a change of hands asks about it."""
        return self.camera is None and self.record is not None and "camera" not in self.record


def _whole(roles: Mapping[str, str | None]) -> dict[str, str | None]:
    """An assignment with every role present, None where no camera is assigned."""
    return {role: roles.get(role) for role in ROLE_INTRINSICS}


def _lens(path: Path) -> _Lens | None:
    """The calibration file at ``path``; None when nothing stands there. Reads the file."""
    if absent(path):
        return None
    try:
        record, digest = read_json_object_with_sha256(path)
    except CalibrationFileError:
        # There and unusable: it names no camera, and it is in the way of whatever would move there.
        return _Lens(None, None)
    # The stamp is read as every check of a role's camera reads it.
    return _Lens(record["camera"] if camera_stamp_note(record, path.name) is None else None, digest, record)


def _stamped_bytes(record: Mapping[str, Any], camera: str) -> bytes:
    """A calibration record with the one key a solve names its camera with, as the bytes of its file: the form
    ``write_json`` gives every calibration file. A confirmation and a file told to follow both get these."""
    return json.dumps({**record, **camera_stamp(camera)}, indent=2, sort_keys=True).encode("utf-8")


def _recorded(lens: _Lens, camera: str) -> _Lens:
    """A file that names no camera as it stands once it is recorded as ``camera``'s."""
    content = _stamped_bytes(lens.record, camera)
    return _Lens(camera, hashlib.sha256(content).hexdigest(), {**lens.record, **camera_stamp(camera)})


def quoted(camera: str) -> str:
    """A camera name quoted for a sentence, cut short: a name read from a file or a request can be any length."""
    return repr(camera if len(camera) <= _MAX_CAMERA_CHARS else camera[:_MAX_CAMERA_CHARS] + "…")


def _labelled(camera: str, labels: Mapping[str, str] | None) -> str:
    """A camera as a sentence names it: quoted, with the port label its station states for it."""
    label = (labels or {}).get(camera)
    return quoted(camera) if label is None else f"{quoted(camera)} (port label {label!r})"


def _of_camera(camera: str, labels: Mapping[str, str] | None) -> str:
    """The words in brackets after a file's name that say whose lens it is."""
    label = (labels or {}).get(camera)
    return f"(camera {quoted(camera)})" if label is None else f"(camera {quoted(camera)}, port label {label!r})"


def file_words(name: str) -> str:
    """What a file that names its camera is to that camera, in the words of a sentence."""
    return "head position" if name == HEAD_EXTRINSICS else "lens"


def head_position_words(stamped_for: str, head: str, labels: Mapping[str, str] | None = None) -> str:
    """What is said of the head camera's position while the head role is filled by another camera than the one
    the file is stamped for, without the verb that opens it and whatever closes it: the plan, the Station tab
    and the checklist say this one thing."""
    return (
        f"it is where camera {quoted(stamped_for)} sits on the headset. Run the headset calibration again for "
        f"{_labelled(head, labels)} before recording"
    )


def odd_stamp(record: Mapping[str, Any]) -> bool:
    """Whether a calibration record has a ``camera`` entry that is not a camera's name. It counts as naming
    no camera wherever a file is held against one, and unlike a file with no entry it is never recorded for a
    camera: what stands there is not known to be nothing."""
    return "camera" in record and camera_stamp_note(record, "") is not None


def not_asked(file: Any) -> str:
    """Why an answer given for ``file`` refuses the change it came with: the change does not ask about it.
    A name that is no calibration file's is not repeated."""
    name = file if file in STAMPED_FILES else "that file"
    return (
        f"{name} is not asked about by this change, so the answer given for it does not apply; nothing was "
        "changed. Look again at what the change does"
    )


def refuse_answers(unnamed: Any) -> None:
    """``MoveRefused`` unless ``unnamed`` answers nothing: for a change that reads no file and so asks about
    none, where an answer can only have been given to another change."""
    _asks((), {}, {}, None, _answers(unnamed))


def _answers(unnamed: Any) -> dict[str, str]:
    """The answers a caller gave, by file; ``MoveRefused`` for anything but file names to the two answers."""
    if unnamed is None:
        return {}
    if not isinstance(unnamed, Mapping) or any(answer not in (STAY, FOLLOW) for answer in unnamed.values()):
        raise MoveRefused(ANSWERS_MALFORMED)
    return dict(unnamed)


def choice_needed(plan: MovePlan, unnamed: Any) -> str | None:
    """Why a change whose plan asks about files that name no camera is not saved yet: a question that was
    given no answer. None when every question was answered, to follow or to stay. Nothing is assumed for
    such a file: left where it is by default, it would pass to the camera that takes its role unnoticed."""
    answered = _answers(unnamed)
    files = [ask.file for ask in plan.asks if ask.file not in answered]
    if not files:
        return None
    names = ", ".join(files[:-1]) + (" and " if len(files) > 1 else "") + files[-1]
    return (
        f"{names} {'names' if len(files) == 1 else 'name'} no camera, so it cannot be told which camera each "
        "belongs to. Choose for each whether it moves with the camera that had its role or stays where it is; "
        "the change is saved once that is chosen"
    )


def _question(name: str, role: str, camera: str, labels: Mapping[str, str] | None, successor: bool) -> str:
    """What is asked of the file ``name``, which names no camera, when ``role`` passes from ``camera``:
    both stories that fit a file with no name in it, and what each answer does. ``successor`` is whether
    another camera takes the role."""
    words = ROLE_WORDS[role]
    opening = f"Was {name} made with {_labelled(camera, labels)}, the camera in the {words} role until now?"
    wrong_way = (
        f"If the cameras were only assigned the wrong way round and the file was right for the {words} role"
    )
    if name == HEAD_EXTRINSICS:
        # A recorded head position holds takes once another camera is the head; with none it holds nothing.
        held = ", and takes are held until the headset calibration is run again for the new head camera"
        return (
            f"{opening} Then let it follow that camera: it is recorded as where that camera sits on the "
            f"headset{held if successor else ''}. {wrong_way} all along, leave it as it is"
        )
    return (
        f"{opening} Then let it follow that camera: it is recorded as that camera's lens and goes where the "
        f"camera goes. {wrong_way} all along, leave it where it is"
    )


def _stays_words(name: str, role: str, odd: bool, warned: bool) -> tuple[str, str]:
    """What a plan says of a file that names no camera and is left as it is while its role changes hands,
    before the save and after it. ``warned`` is whether the role has a camera afterwards: only a file of an
    assigned role is listed with a warning."""
    where = "where it is" if name == HEAD_EXTRINSICS else f"under the {ROLE_WORDS[role]} role"
    tail = ", and keeps its warning" if warned else ""
    if odd:
        return (
            f"{name} {ODD_STAMP}: it stays {where}, unchanged{tail}",
            f"{name} {ODD_STAMP}: it stayed {where}, unchanged{tail}",
        )
    return (
        f"{name} names no camera: it stays {where}, with no camera recorded in it{tail}",
        f"{name} named no camera: it stayed {where}, with no camera recorded in it{tail}",
    )


def _recorded_words(name: str, camera: str, role: str, labels: Mapping[str, str] | None) -> tuple[str, str]:
    """What a plan says of a file that names no camera and is to follow the camera its role passes from,
    before the save and after it: whose it is recorded as. What then becomes of the file is said after this."""
    whose = f"the {file_words(name)} of {_labelled(camera, labels)}"
    words = ROLE_WORDS[role]
    return (
        f"{name} names no camera: it is recorded as {whose}, which fills the {words} role now",
        f"{name} named no camera: it was recorded as {whose}, which filled the {words} role until this change",
    )


def _changes_hands(role: str, was: Mapping[str, str | None], will_be: Mapping[str, str | None]) -> bool:
    """Whether a role that has a camera gets another, or none. A role that had no camera changes no hands:
    nothing says whose a file under it is."""
    return was[role] is not None and will_be[role] != was[role]


def _targets(lenses: Mapping[str, _Lens | None], will_be: Mapping[str, str | None]) -> dict[str, str | None]:
    """Where each stamped lens file that leaves its role's name goes, by its present role: the role its camera
    fills after the change, or None to be set aside. A file that stays is not named."""
    role_of = {camera: role for role, camera in will_be.items() if camera is not None}
    targets: dict[str, str | None] = {}
    for role, lens in lenses.items():
        if lens is None or lens.camera is None:
            continue
        target = role_of.get(lens.camera)
        if target == role:
            continue
        there = lenses[target] if target is not None else None
        if there is not None and there.camera == lens.camera:
            # Its camera's role already holds that camera's lens: this one is a spare, and follows nothing.
            target = None
        if target is not None:
            targets[role] = target
        elif will_be[role] is not None:
            # Its camera fills no role and another camera takes this one: it makes way.
            targets[role] = None
    return targets


def _in_the_way(
    name: str,
    there: _Lens,
    camera: str,
    role: str,
    was: Mapping[str, str | None],
    will_be: Mapping[str, str | None],
) -> str:
    """Why the file ``name``, which names no camera and stands where the lens of ``camera`` would move to,
    refuses the change, with what clears it."""
    if there.sha256 is None:
        return (
            f"{name} cannot be read, so it cannot make way for the lens of {camera}; calibrate the lens of "
            "the camera now in its role, then save again"
        )
    if there.odd:
        return (
            f"{name} {ODD_STAMP}, so it cannot make way for the lens of {camera}; calibrate the lens of the "
            "camera now in its role to replace it, then save again"
        )
    if _changes_hands(role, was, will_be):
        # Asked about, and it stays: the lens that would arrive is not put over it, and it is not set aside
        # on a guess. Either way out records it by the operator's word.
        return (
            f"{name} names no camera and stays where it is, so the lens of {camera} cannot move to its name; "
            f"either answer that {name} was made with {quoted(was[role])} and let it follow that camera, or "
            "confirm on Settings, Station whose lens it is, and then make this change"
        )
    if was[role] is None:
        # Nobody can confirm a file under a role no camera fills, and nothing says whose it is.
        return (
            f"{name} names no camera and no camera fills its role, so it cannot make way for the lens of "
            f"{camera}; first give the {ROLE_WORDS[role]} role to the camera that file was made with and save, "
            "then make this change"
        )
    return (
        f"{name} names no camera, so it cannot make way for the lens of {camera}; confirm whose lens that "
        "file is on Settings, Station, or calibrate the lens of the camera now in its role, then save again"
    )


def _refusal(
    lenses: Mapping[str, _Lens | None],
    targets: Mapping[str, str | None],
    was: Mapping[str, str | None],
    will_be: Mapping[str, str | None],
    recorded: Sequence[str],
) -> str | None:
    """Why the files cannot follow the change, in a sentence naming the file in the way; None when they can.
    ``recorded`` are the roles whose file the change would first record as its camera's."""
    claimed: dict[str, str] = {}
    for role, target in targets.items():
        if target is None:
            continue
        camera = quoted(lenses[role].camera)
        if target in claimed:
            # Two files for one camera: no rule says which of them is its lens.
            first, second = ROLE_INTRINSICS[claimed[target]], ROLE_INTRINSICS[role]
            cure = "calibrate the lens of the camera in one of those roles, then save again"
            unnamed = next((name for name in (first, second) if _role_of_file(name) in recorded), None)
            if unnamed is None:
                return f"{first} and {second} both name camera {camera}, so neither can follow it; {cure}"
            named = second if unnamed == first else first
            return (
                f"{unnamed} names no camera and would be recorded as the lens of {camera}, which {named} "
                f"already names, so neither can follow it; {cure}"
            )
        claimed[target] = role
        there = lenses[target]
        # A stamped file at the destination leaves it by the same plan; one that still names no camera stays.
        if there is None or there.camera is not None:
            continue
        return _in_the_way(ROLE_INTRINSICS[target], there, camera, target, was, will_be)
    return None


def _role_of_file(name: str) -> str:
    """The role a lens file is named for."""
    return next(role for role, file in ROLE_INTRINSICS.items() if file == name)


class _Sentences:
    """What a plan says before the save and after it, built side by side so the two never differ in order."""

    def __init__(self) -> None:
        """Nothing is said yet."""
        self.will: list[str] = []
        self.did: list[str] = []

    def say(self, will: str, did: str) -> None:
        """One thing the change does, in the words of before and of after."""
        self.will.append(will)
        self.did.append(did)


def _asks(
    files: Sequence[tuple[str, str, _Lens | None]],
    was: Mapping[str, str | None],
    will_be: Mapping[str, str | None],
    labels: Mapping[str, str] | None,
    answers: Mapping[str, str],
) -> tuple[Ask, ...]:
    """The question for each file (name, role, what was read) that names no camera under a role that changes
    hands, with the answer given for it. ``MoveRefused`` for an answer to anything else: it was given for
    another state of the files or the roles than the one the change finds."""
    asks = tuple(
        Ask(name, role, was[role], _question(name, role, was[role], labels, will_be[role] is not None))
        for name, role, lens in files
        if lens is not None and lens.waits and _changes_hands(role, was, will_be)
    )
    asked = {ask.file for ask in asks}
    for file in answers:
        if file not in asked:
            raise MoveRefused(not_asked(file))
    return tuple(Ask(ask.file, ask.role, ask.camera, ask.question, answers.get(ask.file, STAY)) for ask in asks)


def _follows(
    name: str,
    role: str,
    lens: _Lens | None,
    was: Mapping[str, str | None],
    will_be: Mapping[str, str | None],
    labels: Mapping[str, str] | None,
    said: _Sentences,
    followed: frozenset[str],
) -> bool:
    """Whether the file ``name`` is recorded as the camera's its role passes from, saying so; a file that
    names no camera and is left as it is under a role that changes hands is said to stay."""
    if lens is None or not (lens.waits or lens.odd) or not _changes_hands(role, was, will_be):
        return False
    if name in followed:
        said.say(*_recorded_words(name, was[role], role, labels))
        return True
    said.say(*_stays_words(name, role, lens.odd, will_be[role] is not None))
    return False


def _record_steps(
    found: Mapping[str, _Lens | None],
    was: Mapping[str, str | None],
    will_be: Mapping[str, str | None],
    labels: Mapping[str, str] | None,
    said: _Sentences,
    followed: frozenset[str],
) -> tuple[list[MoveStep], dict[str, _Lens]]:
    """The steps that record each lens file answered to follow its camera as the lens of the camera its role
    passes from; with each such file as it stands once recorded, by role."""
    steps: list[MoveStep] = []
    recorded: dict[str, _Lens] = {}
    for role, lens in found.items():
        name = ROLE_INTRINSICS[role]
        if not _follows(name, role, lens, was, will_be, labels, said, followed):
            continue
        steps.append(MoveStep(name, was[role], name, lens.sha256, stamps=True))
        recorded[role] = _recorded(lens, was[role])
    return steps, recorded


def _head_position_steps(
    position: _Lens | None,
    was: Mapping[str, str | None],
    will_be: Mapping[str, str | None],
    labels: Mapping[str, str] | None,
    said: _Sentences,
    followed: frozenset[str],
) -> tuple[list[MoveStep], str | None]:
    """The step that records a head camera's position answered to follow its camera as the position of the
    camera the head role loses, and the camera the file names once that is done (None for a file that is not
    there, cannot be read, or still names none). The file never moves."""
    if position is None:
        return [], None
    if not _follows(HEAD_EXTRINSICS, _HEAD_ROLE, position, was, will_be, labels, said, followed):
        return [], position.camera
    camera = was[_HEAD_ROLE]
    return [MoveStep(HEAD_EXTRINSICS, camera, HEAD_EXTRINSICS, position.sha256, stamps=True)], camera


def _move_steps(
    lenses: Mapping[str, _Lens | None],
    targets: Mapping[str, str | None],
    will_be: Mapping[str, str | None],
    labels: Mapping[str, str] | None,
    said: _Sentences,
) -> list[MoveStep]:
    """The steps that take each stamped lens file from its role's name, to the name of its camera's role or
    into the calibration history, with their sentences."""
    steps = []
    role_of = {camera: role for role, camera in will_be.items() if camera is not None}
    for role, target in targets.items():
        source, camera = ROLE_INTRINSICS[role], lenses[role].camera
        destination = None if target is None else ROLE_INTRINSICS[target]
        steps.append(MoveStep(source, camera, destination, lenses[role].sha256))
        whose = f"{source} {_of_camera(camera, labels)}"
        if destination is None:
            # Set aside for one of two reasons, and the sentence gives the true one: its camera fills no role,
            # or it is a spare copy and that camera's role already holds the camera's lens.
            home = role_of.get(camera)
            why = "fills no role" if home is None else f"has its lens under {ROLE_INTRINSICS[home]}"
            aside = f"set aside in the calibration history: {quoted(camera)} {why}"
            said.say(f"{whose} is {aside}", f"{whose} was {aside}")
        else:
            said.say(f"{whose} moves to {destination}", f"{whose} moved to {destination}")
    return steps


#: Why a change of the roles is refused when the files it was planned for are no longer what it would meet.
CHANGED_SINCE_PLAN = "the calibration files changed while the change was prepared; nothing was changed"


@contextmanager
def directory_held(directory: Path) -> Iterator[None]:
    """Hold the calibration directory, as an install does, while its files are read for a plan or the roles
    are saved by one: no install and no other change of the roles comes in between. A directory that is not
    there holds no file to protect."""
    if Path(directory).is_dir():
        with station_store.holding(Path(directory)):
            yield
    else:
        yield


def plan_moves(
    directory: Path,
    before: Mapping[str, str | None],
    after: Mapping[str, str | None],
    labels: Mapping[str, str] | None = None,
    unnamed: Any = None,
) -> MovePlan:
    """``plan_moves_in_hold`` with the directory held while its files are read, so that the plan is of one
    state of them and never of an install half made."""
    with directory_held(directory):
        return plan_moves_in_hold(directory, before, after, labels, unnamed)


def plan_moves_in_hold(
    directory: Path,
    before: Mapping[str, str | None],
    after: Mapping[str, str | None],
    labels: Mapping[str, str] | None = None,
    unnamed: Any = None,
) -> MovePlan:
    """Decide, reading only, what changing the roles in effect from ``before`` to ``after`` does to the
    calibration files in ``directory``. ``labels`` are the port labels a station states, by camera, for the
    sentences. ``unnamed`` answers the plan's questions, by file: "follow" or "stay"; a file with no answer
    stays, so a caller that gives none records a camera in no file.

    The same roles plan nothing, whatever the files say: only a change of roles records or moves a file.
    ``MoveRefused`` for answers of another shape, and for an answer to a file the change does not ask about.
    """
    answers = _answers(unnamed)
    was, will_be = _whole(before), _whole(after)
    if was == will_be:
        # Nothing is asked, so whatever was answered was answered to another change.
        refuse_answers(answers)
        return MovePlan()
    directory = Path(directory)
    found = {role: _lens(directory / name) for role, name in ROLE_INTRINSICS.items()}
    position = _lens(directory / HEAD_EXTRINSICS)
    files = [*((ROLE_INTRINSICS[role], role, lens) for role, lens in found.items())]
    files.append((HEAD_EXTRINSICS, _HEAD_ROLE, position))
    asks = _asks(files, was, will_be, labels, answers)
    followed = frozenset(ask.file for ask in asks if ask.answer == FOLLOW)
    said = _Sentences()
    # A file answered to follow its camera becomes that camera's first; from there on it is a stamped file
    # like any other. One that stays is as it was: it names no camera, and nothing moves over it.
    steps, recorded = _record_steps(found, was, will_be, labels, said, followed)
    lenses = {**found, **recorded}
    targets = _targets(lenses, will_be)
    refusal = _refusal(lenses, targets, was, will_be, list(recorded))
    if refusal is not None:
        return MovePlan(refusal=refusal, asks=asks)
    position_steps, position_camera = _head_position_steps(position, was, will_be, labels, said, followed)
    steps += position_steps
    steps += _move_steps(lenses, targets, will_be, labels, said)
    if not said.will:
        return MovePlan()
    # A role that changes hands and ends with no lens file under its name: said, so nobody takes it for moved.
    arrivals = {target for target in targets.values() if target is not None}
    for role, camera in will_be.items():
        emptied = lenses[role] is None or role in targets
        if camera is not None and camera != was[role] and emptied and role not in arrivals:
            needs = f"no lens file: calibrate the lens of {_labelled(camera, labels)}"
            said.say(f"the {ROLE_WORDS[role]} role will have {needs}", f"the {ROLE_WORDS[role]} role has {needs}")
    # The head camera's position stays where it is, and is another camera's once the head role has a new one.
    head = will_be[_HEAD_ROLE]
    if head is not None and head != was[_HEAD_ROLE] and position_camera not in (None, head):
        position_words = head_position_words(position_camera, head, labels)
        said.say(f"{HEAD_EXTRINSICS} stays: {position_words}", f"{HEAD_EXTRINSICS} stayed: {position_words}")
    return MovePlan(tuple(steps), None, tuple(said.will), tuple(said.did), asks)


def _sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _holds(path: Path, sha256: str) -> bool:
    """Whether a file is there with exactly these bytes; one that cannot be read does not hold them."""
    try:
        return _sha256(path) == sha256
    except OSError:
        return False


def _write_staged(path: Path, content: bytes) -> None:
    """Write a file's bytes under its staged name, on disk before the journal names it. Created, never
    overwritten: the name is this move's own."""
    with open(path, "xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _remove(path: Path) -> None:
    """Remove one file of the calibration directory."""
    os.unlink(path)


def _rename(staged: Path, destination: Path) -> None:
    """Give a staged copy its file's name, in one rename: a reader never sees half a calibration file."""
    os.replace(staged, destination)


def _discard(paths: Sequence[Path]) -> None:
    """Remove what a move that is given up had written; one that is already gone is no failure."""
    for path in paths:
        with contextlib.suppress(OSError):
            _remove(path)


def _take_back(kept: Sequence[Path]) -> None:
    """Remove the history copies a change that is given up had written, and the history's folders it made
    when nothing else is in them."""
    _discard(kept)
    for folder in dict.fromkeys(path.parent for path in kept):
        with contextlib.suppress(OSError):
            os.rmdir(folder)
            os.rmdir(folder.parent)


def _staged_name(destination: str) -> str:
    """A name of this move's own for the copy that will take ``destination``'s place."""
    return f".{destination}.{uuid.uuid4().hex}{_STAGED_SUFFIX}"


def _stage(directory: Path, steps: Sequence[MoveStep]) -> list[dict[str, Any]]:
    """Write beside its destination, under a temporary name, what each step will put in place: a file that
    names no camera with its camera recorded, a moving file's bytes. Answers with the journal's entries.
    ``MoveRefused``, with nothing left behind, for a file that changed since the plan or a copy that cannot
    be written."""
    entries: list[dict[str, Any]] = []
    staged: list[Path] = []
    # What a file will hold once the steps before this one are made: a recorded file moves as recorded.
    holds: dict[str, bytes] = {}
    try:
        for step in steps:
            try:
                content = holds[step.source] if step.source in holds else (directory / step.source).read_bytes()
            except OSError:
                raise MoveRefused(f"{step.source} could not be read; nothing was changed") from None
            # An install between the plan and now put another calibration under the name.
            if hashlib.sha256(content).hexdigest() != step.sha256:
                raise MoveRefused(f"{step.source} changed while the move was prepared; nothing was changed")
            if step.stamps:
                content = holds[step.source] = _stamped_bytes(json.loads(content.decode("utf-8")), step.camera)
            name = None
            if step.destination is not None:
                name = _staged_name(step.destination)
                staged.append(directory / name)
                try:
                    _write_staged(directory / name, content)
                except OSError as failed:
                    raise MoveRefused(
                        f"{step.destination} could not be written ({failed.strerror}); nothing was changed"
                    ) from None
            arrives = None if name is None else hashlib.sha256(content).hexdigest()
            entries.append({**_entry(step), "staged": name, "arrives": arrives})
        try:
            fsync_dir(directory)
        except OSError as failed:
            # The copies are written and may not outlast a power cut: a journal must not name them.
            refusal = f"the lens files could not be moved ({failed.strerror}); nothing was changed"
            raise MoveRefused(refusal) from None
    except BaseException:
        # Whatever stopped it, a move that never reached its journal leaves no temporary behind.
        _discard(staged)
        raise
    return entries


def _entry(step: MoveStep) -> dict[str, Any]:
    """One step as the journal states it."""
    return {
        "source": step.source,
        "camera": step.camera,
        "destination": step.destination,
        "sha256": step.sha256,
        "stamps": step.stamps,
    }


def _staged_paths(directory: Path, entries: Sequence[Mapping[str, Any]]) -> list[Path]:
    """The staged copies a journal's entries name."""
    return [directory / entry["staged"] for entry in entries if entry["staged"] is not None]


def _give_up(directory: Path, entries: Sequence[Mapping[str, Any]], kept: Sequence[Path], refusal: str) -> None:
    """Take back a move that failed before any calibration file was touched: the journal, the staged copies and
    the history copies it wrote. Raises ``MoveRefused`` with ``refusal``; when the journal cannot be removed
    the staged copies stay for the start that finishes the move, and ``MoveUnfinished`` is raised."""
    journal = directory / JOURNAL_NAME
    with contextlib.suppress(OSError):
        _remove(journal)
    if os.path.lexists(journal):
        logger.error("A move of lens files failed and its journal could not be removed (%s)", refusal)
        raise MoveUnfinished(HALF_DONE)
    _discard(_staged_paths(directory, entries))
    _take_back(kept)
    raise MoveRefused(refusal)


def _prepared(directory: Path, entry: Mapping[str, Any]) -> bool:
    """Whether what a journalled step puts in place is there: its staged copy whole, or the result itself."""
    if entry["staged"] is None:
        return True
    if _holds(directory / entry["staged"], entry["arrives"]):
        return True
    if entry["stamps"]:
        # A file that no longer holds what the plan found was recorded already, and may since have moved on.
        return not _holds(directory / entry["source"], entry["sha256"])
    return _holds(directory / entry["destination"], entry["arrives"])


def _untouched(directory: Path, entries: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a journalled move has changed no calibration file yet: every file it starts from still holds
    what the plan found. A file is first touched where it is recorded, else where it is taken from its name."""
    recorded = {entry["source"] for entry in entries if entry["stamps"]}
    first = [entry for entry in entries if entry["stamps"] or entry["source"] not in recorded]
    return all(_holds(directory / entry["source"], entry["sha256"]) for entry in first)


def _finish(
    directory: Path, entries: Sequence[Mapping[str, Any]], save_roles: Callable[[], None], now: datetime | None
) -> None:
    """Carry a journalled move through, from whatever point it had reached: record each file that names no
    camera, archive and remove every role file that leaves, rename each staged copy to its destination, save
    the roles and remove the journal. Each part does nothing where it is already done, so a start may run it
    again after any stop. ``_Unprepared``, before anything is archived or removed, when a copy the move
    prepared is neither there nor in place."""
    missing = [entry["destination"] for entry in entries if not _prepared(directory, entry)]
    if missing:
        raise _Unprepared(f"the copy prepared for {missing[0]} is gone")
    moves = [entry for entry in entries if not entry["stamps"]]
    for entry in entries:
        if not entry["stamps"]:
            continue
        staged, path = directory / entry["staged"], directory / entry["source"]
        # Recorded already once its staged copy has taken the file's place.
        if not _holds(staged, entry["arrives"]):
            continue
        # In the history as it was before it names a camera, the way a confirmation keeps it.
        if not absent(path):
            station_store.keep_copy(directory, entry["source"], now)
        _rename(staged, path)
    arriving = {entry["destination"]: entry["arrives"] for entry in moves if entry["destination"] is not None}
    for entry in moves:
        path = directory / entry["source"]
        # Gone already, or already the file that was to arrive under this name.
        if absent(path) or _sha256(path) == arriving.get(entry["source"]):
            continue
        # In the history before it leaves its name: an install archives a replaced file the same way.
        station_store.keep_copy(directory, entry["source"], now)
        _remove(path)
    # From here every role a file leaves has no lens file under its name, until its own arrives.
    fsync_dir(directory)
    for entry in moves:
        # Set aside, or in place already: nothing arrives.
        if entry["staged"] is not None and _holds(directory / entry["staged"], entry["arrives"]):
            _rename(directory / entry["staged"], directory / entry["destination"])
    fsync_dir(directory)
    save_roles()
    _remove(directory / JOURNAL_NAME)
    fsync_dir(directory)


def apply_moves(
    directory: Path,
    plan: MovePlan,
    save_roles: Callable[[], None],
    journal_roles: Mapping,
    *,
    now: datetime | None = None,
    again: Callable[[], MovePlan] | None = None,
) -> None:
    """Carry out ``plan`` all or nothing, saving the roles through ``save_roles`` once the files are in place.

    The directory is held from before the roles are saved, with or without a step. ``again`` makes the plan
    once more inside that hold (``plan_moves_in_hold``): a plan that no longer comes out the same is refused
    with nothing changed, so nothing written between the plan and the save is worked past.

    ``journal_roles`` is what the journal states of the new roles and who holds them, as JSON: it is handed
    back to the callable ``recover`` is given, should a later start have to save the roles itself.

    ``MoveRefused`` when nothing was changed: the plan's own refusal, a file that changed since the plan, or a
    copy or archive that could not be written. ``MoveUnfinished`` when it failed after the journal was written:
    the journal stays and holds recording until a start ends the move. A plan with no step only saves.
    """
    if plan.refusal is not None:
        raise MoveRefused(plan.refusal)
    directory = Path(directory)
    if plan.steps:
        standing = standing_move(directory)
        if standing is not None:
            raise MoveUnfinished(standing.sentence)
    # Held for the whole move: an install in between would archive or replace half of it.
    with directory_held(directory):
        if again is not None and again() != plan:
            raise MoveRefused(CHANGED_SINCE_PLAN)
        if not plan.steps:
            save_roles()
            return
        entries = _stage(directory, plan.steps)
        journal = {
            "version": JOURNAL_VERSION,
            "started_at": (now or datetime.now().astimezone()).isoformat(timespec="seconds"),
            "steps": entries,
            "roles": journal_roles,
            "did": list(plan.did),
        }
        try:
            # The commit point: from the moment this file exists, a start finishes the move.
            write_json(directory / JOURNAL_NAME, journal)
        except OSError as failed:
            refusal = f"the lens files could not be moved ({failed.strerror}); nothing was changed"
            _give_up(directory, entries, [], refusal)
        kept: list[Path] = []
        for entry in entries:
            try:
                copy = station_store.keep_copy(directory, entry["source"], now)
            except OSError as failed:
                # No calibration file has been touched yet, so the whole move can still be taken back.
                refusal = f"{entry['source']} could not be archived ({failed.strerror}); nothing was changed"
                _give_up(directory, entries, kept, refusal)
            if copy is not None:
                kept.append(copy)
        try:
            _finish(directory, entries, save_roles, now)
        except Exception:  # noqa: BLE001 -- whatever stops it, the journal stays and a start finishes the move
            logger.exception("A move of lens files stopped after its journal was written; a start finishes it")
            raise MoveUnfinished(HALF_DONE) from None
    logger.info("Lens files followed a change of the camera roles: %s", "; ".join(plan.did))


def _checked_step(step: Any) -> None:
    """Refuse one step of a journal read from disk unless this module could have written it: only names it
    could have written are ever joined to the directory. ``CalibrationFileError`` for anything else."""
    problem = CalibrationFileError(f"{JOURNAL_NAME} is not a journal this software wrote")
    if not isinstance(step, dict) or not isinstance(step.get("stamps"), bool):
        raise problem
    # Any file that names its camera can be recorded; only a role's lens file ever leaves its name.
    names = STAMPED_FILES if step["stamps"] else tuple(ROLE_INTRINSICS.values())
    if step.get("source") not in names or not isinstance(step.get("sha256"), str):
        raise problem
    destination, staged, arrives = step.get("destination"), step.get("staged"), step.get("arrives")
    if destination is None and staged is None and arrives is None and not step["stamps"]:
        return
    named = _STAGED_NAME.fullmatch(staged) if isinstance(staged, str) else None
    if destination not in names or named is None or named["destination"] != destination:
        raise problem
    # A file is recorded under its own name, and what its staged copy holds is stated.
    if not isinstance(arrives, str) or (step["stamps"] and destination != step["source"]):
        raise problem


def _read_journal(directory: Path) -> dict[str, Any]:
    """The journal in ``directory``, checked whole before any of it is acted on. ``_Unusable``, with the
    sentence for an operator, for one that cannot be read, is of a later layout than this software carries
    out, or is not one it wrote."""
    try:
        journal = read_json_object(directory / JOURNAL_NAME)
    except CalibrationFileError:
        raise _Unusable(JOURNAL_UNREADABLE) from None
    version = journal.get("version")
    # A bool is an int to Python and no version to a journal.
    if not isinstance(version, int) or isinstance(version, bool) or version < JOURNAL_VERSION:
        raise _Unusable(JOURNAL_UNREADABLE)
    if version > JOURNAL_VERSION:
        # Its keys may mean something else there: nothing of it is carried out.
        raise _Unusable(JOURNAL_NEWER)
    steps, did = journal.get("steps"), journal.get("did")
    if not isinstance(steps, list) or not isinstance(did, list) or not all(isinstance(line, str) for line in did):
        raise _Unusable(JOURNAL_UNREADABLE)
    # A change with no step is saved without a journal: one that states none only names roles to save.
    if not steps or "roles" not in journal:
        raise _Unusable(JOURNAL_UNREADABLE)
    try:
        for step in steps:
            _checked_step(step)
    except CalibrationFileError:
        raise _Unusable(JOURNAL_UNREADABLE) from None
    return journal


def standing_move(directory: Path) -> StandingMove | None:
    """The journal that stands in ``directory``, in a sentence that says why no take is recorded and what ends
    it; None when there is none. Reads the journal and looks at the files it names, changes nothing and never
    raises, so the launcher can ask before it reads anything else."""
    directory = Path(directory)
    if not os.path.lexists(directory / JOURNAL_NAME):
        return None
    try:
        entries = _read_journal(directory)["steps"]
    except _Unusable as unusable:
        return StandingMove(str(unusable), False)
    if all(_prepared(directory, entry) for entry in entries):
        return StandingMove(HALF_DONE, True)
    # It cannot be finished: a start drops it while no file was changed, and nobody can undo it afterwards.
    return StandingMove(WILL_DROP, True) if _untouched(directory, entries) else StandingMove(COPIES_LOST, False)


def move_in_progress(directory: Path) -> str | None:
    """Why no take is recorded and the launcher does not start while a journal stands in ``directory``, in the
    sentence ``standing_move`` gives; None when there is none."""
    standing = standing_move(directory)
    return None if standing is None else standing.sentence


def _ended(directory: Path, save_roles: Callable[[Mapping], None], now: datetime | None) -> tuple[str, ...]:
    """End the journalled move in ``directory`` at a start, the caller holding the directory: finish it, drop
    it when it cannot be finished and changed no file, or end it with the files in place when its roles are
    refused. Answers with the sentences of what was done; ``MoveUnfinished`` when the journal stays."""
    try:
        journal = _read_journal(directory)
    except _Unusable as unusable:
        logger.error("The journal of a move of lens files is left as it is: %s", unusable)
        raise MoveUnfinished(str(unusable)) from None
    entries, did = journal["steps"], tuple(journal["did"])

    def saving() -> None:
        """Save the journal's roles. A failure of the disk is left for a later start; a refusal is final."""
        try:
            save_roles(journal["roles"])
        except OSError:
            raise
        except Exception:  # noqa: BLE001 -- whatever refuses these roles refuses them at every start
            logger.exception("The camera roles a move of lens files was to end with were refused")
            raise _RolesRefused from None

    try:
        _finish(directory, entries, saving, now)
    except _Unprepared as unprepared:
        if not _untouched(directory, entries):
            logger.error("A move of lens files can be neither finished nor dropped (%s)", unprepared)
            raise MoveUnfinished(COPIES_LOST) from None
        # The journal first: were it to stay, the copies must stay with it.
        _remove(directory / JOURNAL_NAME)
        _discard(_staged_paths(directory, entries))
        fsync_dir(directory)
        logger.warning("Dropped a move of lens files that had changed no file (%s)", unprepared)
        return (DROPPED,)
    except _RolesRefused:
        # The files are where the move put them, each naming its camera: the checklist holds what is wrong.
        _remove(directory / JOURNAL_NAME)
        fsync_dir(directory)
        return (*did, ROLES_NOT_SAVED)
    for line in did:
        logger.warning("Finished a move of lens files that a stopped backend left half-done: %s", line)
    return did


def recover(
    directory: Path, save_roles: Callable[[Mapping], None], *, now: datetime | None = None
) -> tuple[str, ...]:
    """Bring the calibration directory to one whole state when the backend starts, before anything reads it.

    With no journal, the temporaries of a move that never reached its journal are removed and nothing was
    done: the roles were never saved. With a journal, the move is finished from wherever it stopped, the roles
    are saved through ``save_roles``, which is handed what ``apply_moves`` was given as ``journal_roles``, and
    the journal is removed; the answer is the sentences of what the move did. A move that can no longer be
    finished is dropped while it has changed no file (``DROPPED``), and one whose roles are refused ends with
    its files in place (``ROLES_NOT_SAVED``). ``MoveUnfinished`` when the journal stays, with the sentence that
    says what to do: no take is recorded.
    """
    directory = Path(directory)
    if not os.path.lexists(directory / JOURNAL_NAME):
        for stray in (*directory.glob(f".*{_STAGED_SUFFIX}"), *directory.glob(_JOURNAL_STRAYS)):
            logger.warning("Removing %s, left by a move of lens files that never began", stray.name)
            _discard([stray])
        return ()
    try:
        with station_store.holding(directory):
            return _ended(directory, save_roles, now)
    except MoveUnfinished:
        raise
    except Exception:  # noqa: BLE001 -- whatever stops it, the journal stays and holds recording
        logger.exception("A move of lens files left half-done could not be finished; no take is recorded")
        raise MoveUnfinished(HALF_DONE) from None


def _unconfirmed_record(directory: Path, file: str) -> Mapping[str, Any]:
    """The record of a file a confirmation may stamp: one that reads and has no ``camera`` entry.
    ``MoveRefused`` for any other."""
    try:
        record = read_json_object(directory / file)
    except CalibrationFileError as unreadable:
        # The library's sentence names the file and what is wrong with it, and no directory.
        raise MoveRefused(str(unreadable)) from None
    if camera_stamp_note(record, file) is None:
        raise MoveRefused(f"{file} already names camera {quoted(record['camera'])}")
    if odd_stamp(record):
        # What stands there is not known to be nothing, so a confirmation does not write over it.
        raise MoveRefused(f"{file} {ODD_STAMP}; nothing was recorded in it. Calibrate again to replace the file")
    return record


def _prepare_confirmations(
    directory: Path, pairs: Sequence[tuple[str, str]], now: datetime | None
) -> tuple[list[Path], dict[str, Path]]:
    """Stage the stamped copy of every file and keep each file as it is in the history; answers with the
    staged copies, in order, and the history copies written, by file. ``MoveRefused``, with everything written
    here removed again, for a file that may not be confirmed and a copy that cannot be written."""
    staged: list[Path] = []
    kept: dict[str, Path] = {}
    try:
        for file, camera in pairs:
            record = _unconfirmed_record(directory, file)
            staged.append(directory / _staged_name(file))
            try:
                _write_staged(staged[-1], _stamped_bytes(record, camera))
            except OSError as failed:
                refusal = f"{file} could not be written ({failed.strerror}); nothing was changed"
                raise MoveRefused(refusal) from None
        for file, _camera in pairs:
            try:
                copy = station_store.keep_copy(directory, file, now)
            except OSError as failed:
                refusal = f"{file} could not be archived ({failed.strerror}); nothing was changed"
                raise MoveRefused(refusal) from None
            if copy is not None:
                kept[file] = copy
    except MoveRefused:
        _discard(staged)
        _take_back(list(kept.values()))
        raise
    return staged, kept


def confirm_lenses(
    directory: Path,
    pairs: Sequence[tuple[str, str]],
    labels: Mapping[str, str] | None = None,
    *,
    now: datetime | None = None,
) -> tuple[str, ...]:
    """Record each calibration file of ``pairs``, which has no ``camera`` entry, as the camera's named with
    it, the one now in its role; answers with a sentence of what was done for each. A role's lens file and the
    head camera's position are confirmed alike.

    Every file is checked, staged and kept in the calibration history before the first takes its new content,
    so a request that names several confirms all or, for anything found before that point, none.
    ``MoveRefused`` then says nothing was changed: a name that is no such file, a file that cannot be read,
    already names a camera or has a ``camera`` entry that is no name, a copy that cannot be written. Where a
    rename fails after others were made, its sentence names the files confirmed before it.
    """
    # Reachable from a web route: only the station's own file names are ever joined to the directory.
    if any(file not in STAMPED_FILES for file, _camera in pairs):
        raise MoveRefused("that is not a calibration file that names a camera")
    directory = Path(directory)
    try:
        held = contextlib.ExitStack()
        held.enter_context(station_store.holding(directory))
    except OSError:
        raise MoveRefused(f"{pairs[0][0]} could not be read") from None
    with held:
        staged, kept = _prepare_confirmations(directory, pairs, now)
        done: list[str] = []
        for (file, _camera), copy in zip(pairs, staged, strict=True):
            try:
                _rename(copy, directory / file)
            except OSError as failed:
                # A history copy of a file that keeps its content would say the file had been replaced.
                _discard(staged[len(done) :])
                _take_back([kept[name] for name, _ in pairs[len(done) :] if name in kept])
                ending = f"confirmed before it: {', '.join(done)}" if done else "nothing was changed"
                raise MoveRefused(f"{file} could not be written ({failed.strerror}); {ending}") from None
            done.append(file)
        # The files are in place whatever the sync of their directory then says.
        with contextlib.suppress(OSError):
            fsync_dir(directory)
    for file, camera in pairs:
        logger.info("%s was confirmed as the %s of camera %r", file, file_words(file), camera)
    return tuple(
        f"{file} is confirmed as the {file_words(file)} of camera {_labelled(camera, labels)}"
        for file, camera in pairs
    )


def confirm_lens(
    directory: Path,
    file: str,
    camera: str,
    labels: Mapping[str, str] | None = None,
    *,
    now: datetime | None = None,
) -> str:
    """Record one calibration file as ``camera``'s and answer with the sentence of what was done:
    ``confirm_lenses`` for a single file."""
    return confirm_lenses(directory, [(file, camera)], labels, now=now)[0]
