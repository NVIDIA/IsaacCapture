# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An operator's glove calibration files: how they are named, which pair a name selects from what CaptureServer
offers, what a glove said of a file it was given, and how a pair a calibration made is put in place.

The glove maker's software writes one calibration file for each hand (extension ``.mcal``). CaptureServer keeps
them in one folder, lists the ones it will load (its catalog) and writes a new calibration there as
``<attempt>_<side>.mcal``. An operator's pair has that shape with the operator in the attempt's place:
``<operator>_left.mcal`` and ``<operator>_right.mcal``. The operator is the name as takes carry it, written with
the characters CaptureServer admits in a file name (``encode_operator``): a name of the letters A to Z, digits
and ``_`` is written as it is, and any other character is written out by its number, so no two names share
files. A name that looks the same typed with an accent as one character or as a letter and a mark is one name
here: it is composed (Unicode NFC) before it is written. ``pair_for`` is the one place a name becomes file
names.

Those are the names a calibration is saved under. A pair spelled ``<operator>Left.mcal`` and
``<operator>Right.mcal`` is read as well, for a name that is written as it is: it is the operator's pair while
neither file of the names above is there, and the names above win as soon as either of them is. That spelling
is only ever read: no file is written, moved or removed under it.

A pair made with the glove maker's own software, outside this program, is put in place under those names too
(``save_given``): its two files arrive as bytes, are never read for what they hold, and are tried as they are.

Writing a character by its number takes room, and a file name has only so much: a name can have up to 122
letters from A to Z, digits and "_", or about 24 letters of an alphabet such as Greek or Cyrillic, or about 20
characters of Chinese, Japanese or Korean script. A longer name has no files and is refused in words
(``TOO_LONG``).

Everything here is a plain function. The ones that touch the folder say so and are for a worker thread;
glove_service.py decides when to ask and what to do with the answer. Every sentence is written for the operator:
lower-case and without a full stop, as the page reads the backend's reasons mid-sentence, and with no directory
in it.
"""

from __future__ import annotations

import base64
import contextlib
import logging
import os
import re
import stat
import string
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from capture_server import protocol as p

from .reasons import quoted

logger = logging.getLogger("isaaccapture.egocap.glove_pairs")

LEFT, RIGHT = "left", "right"
#: The hands, in the order their files are named, made and put in place.
SIDES = (LEFT, RIGHT)

#: What a session's copy of each hand's file is called, whoever the operator is: the recorder counts the names
#: of the files a session carries as part of its configuration, which must not change with the operator. The
#: two names are part of every session's configuration at a station that runs the glove plugin, so a take left
#: pending from before the plugin was switched on or off cannot be resumed afterwards.
ARCHIVE_NAMES = {LEFT: "glove_calibration_left.mcal", RIGHT: "glove_calibration_right.mcal"}

#: The characters of an operator's name a file name keeps as they are.
_PLAIN = frozenset(string.ascii_letters + string.digits + "_")
#: What CaptureServer's rule lets a file name begin with.
_FIRST = frozenset(string.ascii_letters + string.digits)
#: Put before an encoding that would not begin with a letter or a digit. No other encoding begins this way: a
#: "-" otherwise only ever closes a character written by its number, which opens with ".".
_LEAD = "0-"
#: The longest encoding both of whose file names CaptureServer's rule for a file name still admits.
MAX_ENCODED_CHARS = 128 - len("_right")
#: How many characters of a name written by their numbers fit: the room that is left once ``_LEAD`` stands in
#: front, shared out at five characters of a file name for a letter of an alphabet such as Greek or Cyrillic
#: (a number of three hexadecimal digits) and at six for a character of Chinese, Japanese or Korean script (a
#: number of four).
_ALPHABET_LETTERS = (MAX_ENCODED_CHARS - len(_LEAD)) // len(".3bb-")
_CJK_CHARACTERS = (MAX_ENCODED_CHARS - len(_LEAD)) // len(".674e-")

#: The file CaptureServer writes for the left hand of a calibration attempt: ``cal-``, twelve hexadecimal
#: digits, the hand. The right hand's differs in the hand alone. No operator's file is spelled so: the encoding
#: writes a ``-`` only at its start, after ``0``, and to close a character's number.
_ATTEMPT_LEFT = re.compile(rf"(cal-[0-9a-f]{{12}})_{LEFT}\.mcal")

#: Nobody is the operator in use. The backend hears an operator's name only with a take, so this says what
#: brings the calibration in, and not that a page has no name: the page may well show one.
NO_OPERATOR = (
    "no take naming an operator has been asked for in this run yet, so no glove calibration is loaded; it is "
    "loaded for the operator named on the recording page when Record is pressed"
)
TOO_LONG = (
    'the operator name "{operator}" is too long to name glove calibration files: a name can have up to '
    f'{MAX_ENCODED_CHARS} letters from A to Z, digits and "_", or about {_ALPHABET_LETTERS} letters of an '
    f"alphabet such as Greek or Cyrillic, or about {_CJK_CHARACTERS} characters of Chinese, Japanese or Korean "
    "script; shorten the name"
)
NO_PAIR = (
    "there is no glove calibration for {operator}; open Glove calibration under Settings, Devices to make one"
)
ONE_SIDE = (
    "only the {have} glove has a calibration file for {operator}, {missing} is missing; calibrate the gloves "
    "again, the two files are made together"
)
NOT_OFFERED = (
    "the capture server does not accept {names}: an empty file, a link or a file it cannot read is never "
    "loaded; calibrate the gloves again"
)
CUT_SHORT = (
    "saving the glove calibration for {operator} was cut short, so one of its two files is missing; calibrate "
    "the gloves again"
)
CASE_CLASH = (
    "another operator's glove calibration files differ from {operator}'s only in capital and small letters, and "
    "this station's disk does not tell the two apart; one of the two operators has to use another name"
)
CATALOG_OFF = (
    "the capture server was started without a glove calibration folder, so no glove calibration can be loaded; "
    "whoever looks after the station starts it with one"
)
CATALOG_UNAVAILABLE = (
    "the capture server cannot list the glove calibration files ({reason}); whoever looks after the station "
    "checks that folder"
)
NO_ANSWER = (
    "the capture server did not say which glove calibration files it has, so none is loaded; it is being asked "
    "again"
)
#: Why the catalog gave no answer, where a sentence quotes the reason.
DID_NOT_ANSWER = "it did not answer in time"
HAND_REFUSED = (
    "the {side} glove did not accept {name}: a file made for another glove is refused this way; calibrate the "
    "gloves again with the gloves this station uses"
)
FILES_NOT_FOUND = (
    "the calibration finished, but its files are not in the folder this backend was given: the backend and the "
    "capture server must be started with the same glove calibration folder; nothing was changed"
)
NOT_AN_ATTEMPT = (
    "the calibration finished, but the capture server named files that are not a calibration attempt's, so they "
    "were not saved; nothing was changed; calibrate the gloves again"
)
NOT_SAVED = (
    "the calibration finished, but its files could not be saved under {operator}'s name; nothing was changed, "
    "and the calibration there was before stays"
)
NOT_UNDONE = (
    "saving the glove calibration for {operator} failed part-way and could not be undone; calibrate the gloves "
    "again"
)
#: The most one given calibration file may hold. Nothing here says how large the glove software writes one, so
#: this is a generous bound on what a page may send, not a property of the format.
MAX_GIVEN_BYTES = 1024 * 1024
GIVEN_ONE_EACH = (
    "choose two calibration files made with the glove software: one for the left glove, one for the right"
)
GIVEN_NOT_MCAL = "the file chosen for the {side} glove is not a glove calibration file: its name must end in .mcal"
GIVEN_UNREADABLE = "the file chosen for the {side} glove did not arrive whole; choose it again"
GIVEN_EMPTY = "the file chosen for the {side} glove is empty"
GIVEN_TOO_LARGE = (
    f"the file chosen for the {{side}} glove is larger than {MAX_GIVEN_BYTES // (1024 * 1024)} MiB, which is more "
    "than this page takes for a glove calibration file"
)
GIVEN_NOT_SAVED = (
    "the two files could not be saved under {operator}'s name; nothing was changed, and the calibration there was "
    "before stays"
)
GIVEN_SLOW = (
    "the glove calibration folder did not take the two files in time; if it takes them later, capture restarts "
    "between takes to load them; whoever looks after the station checks that folder"
)
GIVEN_NOT_SENT = (
    "the glove calibration folder is not answering, so the two files were not saved and the calibration there "
    "was before stays; whoever looks after the station checks that folder"
)
#: What a route that needs no token says in place of a sentence that names an operator or a file.
PUBLIC_PROBLEM = (
    "the operator in use has no glove calibration that can be used; Glove calibration under Settings, Devices "
    "says why"
)


def encode_operator(operator: str) -> str:
    """An operator's name as file names carry it: only characters CaptureServer admits in a file name, and a
    different result for every different name.

    A letter from A to Z, a digit and ``_`` stand for themselves. Any other character is written as ``.``, its
    Unicode number in lower-case hexadecimal, and ``-``: ``José`` is ``Jos.e9-`` and ``Anne-Marie`` is
    ``Anne.2d-Marie``. A result that would not begin with a letter or a digit is given ``0-`` in front. A name
    of plain characters that begins with a letter or a digit is therefore unchanged.

    The text is written as it is given. A name that is not in composed form (Unicode NFC), such as an ``e``
    followed by a combining accent, gets an encoding of its own, different from the composed spelling's:
    ``pair_for`` composes a name before it comes here, so no file is ever named from such text.
    """
    body = "".join(char if char in _PLAIN else f".{ord(char):x}-" for char in operator)
    return body if body[:1] in _FIRST else _LEAD + body


def decode_operator(encoded: str) -> str | None:
    """The operator a file name's first part stands for, or None when ``encode_operator`` writes no such text:
    how a person looking into the folder, or a tool, reads the name back.

    The exact inverse of ``encode_operator``. A file ``pair_for`` named reads back in composed form (Unicode
    NFC), which for a name typed otherwise is that name's composed spelling and not the characters typed. Text
    that reads back in another form was never written by ``pair_for``, and is no operator's file."""
    body = encoded.removeprefix(_LEAD)
    chars: list[str] = []
    at = 0
    while at < len(body):
        char = body[at]
        if char in _PLAIN:
            chars.append(char)
            at += 1
            continue
        end = body.find("-", at)
        digits = body[at + 1 : end] if char == "." and end != -1 else ""
        try:
            chars.append(chr(int(digits, 16)))
        except (ValueError, OverflowError):
            return None
        at = end + 1
    operator = "".join(chars)
    # Only the one spelling the encoder itself writes counts, so reading back is exact.
    return operator if operator and encode_operator(operator) == encoded else None


@dataclass(frozen=True)
class Pair:
    """The two calibration files of one operator, by the names CaptureServer lists and loads them under. Two
    pairs are the same pair when their files are: a name typed in two Unicode forms has one pair."""

    #: The name as takes carry it, for the sentences; it takes no part in whether two pairs are the same.
    operator: str = field(compare=False)
    left: str
    right: str

    def name(self, side: str) -> str:
        """The file of one hand."""
        return self.left if side == LEFT else self.right

    def to_json(self) -> dict[str, str]:
        """The wire form: each hand's file name."""
        return {LEFT: self.left, RIGHT: self.right}


def pair_for(operator: str, offered: Iterable[str] | None = None, present: Iterable[str] = ()) -> Pair | None:
    """The files an operator's pair is kept as, or None when the name's encoding is too long for a file name.
    This is the one place a name becomes file names, and the one place a spelling is chosen.

    ``operator`` is the name as takes carry it, and the pair keeps it so for the sentences. The files are named
    from its composed form (Unicode NFC): a letter with an accent typed as one character, and typed as a letter
    and a mark, look alike and are one operator's files.

    Without ``offered`` the answer is the pair a calibration is saved as, ``<encoded>_left.mcal`` and
    ``<encoded>_right.mcal``. With ``offered``, the names CaptureServer's catalog lists, and ``present``, the
    names the folder itself was seen to hold, it is the pair to read: the same pair whenever either of its
    files is offered or present, else ``<operator>Left.mcal`` and ``<operator>Right.mcal`` when either of
    those is offered, else the same pair again. The two spellings are never mixed. The second is looked for
    only under a name that is written as it is, with no character written by its number, and a name too long
    for the first has no pair under either.
    """
    composed = unicodedata.normalize("NFC", operator)
    stem = encode_operator(composed)
    if len(stem) > MAX_ENCODED_CHARS:
        return None
    own = Pair(operator, f"{stem}_{LEFT}.mcal", f"{stem}_{RIGHT}.mcal")
    # With no catalog in hand there is nothing to read, and these are the names to write.
    if offered is None:
        return own
    offered = frozenset(offered)
    # A file under these names that is there at all, whatever CaptureServer makes of it, keeps the choice
    # here: what is wrong with it is then said, where the other spelling would hide it.
    if not {own.left, own.right}.isdisjoint(offered.union(present)):
        return own
    other = Pair(operator, f"{stem}Left.mcal", f"{stem}Right.mcal")
    # Only a name that needs no encoding is a file name as it stands, and CaptureServer's rule has the last
    # word on what it lists.
    as_it_stands = stem == composed and p.is_mcal_name(other.left) and p.is_mcal_name(other.right)
    if as_it_stands and not {other.left, other.right}.isdisjoint(offered):
        return other
    return own


def offered_by(entry: p.DeviceEntry | None) -> tuple[str, ...] | None:
    """The file names a catalog's entry offers, for ``pair_for`` to choose a spelling by; None when
    CaptureServer gave no answer, which offers nothing to choose by."""
    return None if entry is None else entry.mcal_files


@dataclass(frozen=True)
class FolderLook:
    """What the backend itself saw of an operator's pair in the folder, where it was given the folder."""

    #: Which of the pair's two names the folder lists, whatever CaptureServer makes of them.
    present: frozenset[str] = frozenset()
    #: Whether a save of this operator's pair began, was never seen through, and left a file missing.
    cut_short: bool = False
    #: Whether the disk answers to one of the names with a file that is spelled in another case.
    clash: bool = False


@dataclass(frozen=True)
class Choice:
    """The result of looking for an operator's pair: the pair to load, or why there is none to load."""

    operator: str | None
    #: The names looked for; None when there is no operator or the name is too long to name files.
    expected: Pair | None = None
    #: Whether both files can be loaded; then there is no problem.
    usable: bool = False
    #: Why no pair is loaded, as a sentence for the operator; None for a usable pair.
    problem: str | None = None
    #: The same for a route that needs no token: it names no operator and no file.
    public: str | None = None
    #: False when CaptureServer could not say what it has: nothing is then known of the pair, and what
    #: capture runs with is kept.
    definite: bool = True
    #: Why CaptureServer could not say, in a few words, when it could not.
    unsure: str | None = None

    @property
    def pair(self) -> Pair | None:
        """The pair to load, or None."""
        return self.expected if self.usable else None


def _refused(operator: str, expected: Pair | None, problem: str) -> Choice:
    """A definite answer that there is no pair to load, with the sentence that names the operator or a file."""
    return Choice(operator, expected, problem=problem, public=PUBLIC_PROBLEM)


def _unanswered(operator: str, expected: Pair, entry: p.DeviceEntry | None) -> Choice | None:
    """The answer when the catalog names no file at all, or None when it is a listing to look in. A catalog
    that is switched off is a definite answer; one that did not answer or cannot list for now is not."""
    if entry is None:
        return Choice(
            operator, expected, problem=NO_ANSWER, public=NO_ANSWER, definite=False, unsure=DID_NOT_ANSWER
        )
    if entry.mcal_status is p.ManusCalibrationCatalogStatus.DISABLED:
        return Choice(operator, expected, problem=CATALOG_OFF, public=CATALOG_OFF)
    if entry.mcal_status is p.ManusCalibrationCatalogStatus.UNAVAILABLE:
        reason = quoted(entry.error_message)
        said = CATALOG_UNAVAILABLE.format(reason=reason)
        return Choice(operator, expected, problem=said, public=said, definite=False, unsure=reason)
    return None


def choose(operator: str | None, entry: p.DeviceEntry | None, seen: FolderLook | None = None) -> Choice:
    """The pair an operator's name selects from CaptureServer's catalog, or the reason there is none.

    ``entry`` is the catalog's entry for the gloves, or None when CaptureServer gave no answer. ``seen`` is the
    backend's own look at the folder (``look``) for the pair the name selects from that entry, which tells a
    file CaptureServer will not load from one that is not there; without it every unlisted file reads as
    missing. Two files the catalog lists are a pair whatever else the folder holds: ``save`` never lets a new
    file stand beside an old one. Everything said names the files of the pair ``pair_for`` chose.
    """
    if operator is None:
        return Choice(None, problem=NO_OPERATOR, public=NO_OPERATOR)
    seen = seen or FolderLook()
    expected = pair_for(operator, offered_by(entry), seen.present)
    if expected is None:
        return _refused(operator, None, TOO_LONG.format(operator=operator))
    # What the backend saw for itself needs no answer from the catalog.
    if seen.clash:
        return _refused(operator, expected, CASE_CLASH.format(operator=operator))
    unanswered = _unanswered(operator, expected, entry)
    if unanswered is not None:
        return unanswered
    offered = set(entry.mcal_files)
    wanted = {side: expected.name(side) for side in SIDES}
    listed = [side for side in SIDES if wanted[side] in offered]
    if len(listed) == len(SIDES):
        return Choice(operator, expected, usable=True)
    if seen.cut_short:
        return _refused(operator, expected, CUT_SHORT.format(operator=operator))
    # There, but not listed: CaptureServer's own policy turned the file down.
    turned_down = [wanted[side] for side in SIDES if wanted[side] not in offered and wanted[side] in seen.present]
    if turned_down:
        return _refused(operator, expected, NOT_OFFERED.format(names=" and ".join(turned_down)))
    if not listed:
        return _refused(operator, expected, NO_PAIR.format(operator=operator))
    have = listed[0]
    missing = wanted[RIGHT if have == LEFT else LEFT]
    return _refused(operator, expected, ONE_SIDE.format(have=have, operator=operator, missing=missing))


def _written(pair: Pair) -> bool:
    """Whether a pair has the names a calibration is saved under. Only such a pair is ever written, so only
    such a pair has a marker and working files; a pair of the spelling that is only read has neither."""
    return pair == pair_for(pair.operator)


def _stem(pair: Pair) -> str:
    """The part of a written pair's file names that stands for the operator."""
    return pair.left.removesuffix(f"_{LEFT}.mcal")


def _marker(folder: Path, pair: Pair) -> Path:
    """The file that stands in the folder while an operator's written pair is being put in place. Its name
    begins with a dot and does not end in ``.mcal``, so CaptureServer never lists it."""
    return folder / f".{_stem(pair)}.glove-save"


def look(folder: Path, pair: Pair) -> FolderLook:
    """What is in the folder of an operator's pair; reads the folder, so it is for a worker thread. A folder
    that cannot be read shows nothing, and the catalog's own answer then stands alone."""
    names = (pair.left, pair.right)
    try:
        listed = set(os.listdir(folder))
        # A name the disk finds, though the folder lists no entry spelled so, is another operator's file whose
        # name differs only in case: this disk folds the two onto one.
        clash = any(name not in listed and os.path.lexists(folder / name) for name in names)
    except OSError:
        return FolderLook()
    present = frozenset(name for name in names if name in listed)
    # Only a save leaves a marker, and only a pair of the names a calibration is saved under is ever saved.
    marked = _written(pair) and _marker(folder, pair).name in listed
    return FolderLook(present, marked and len(present) < len(names), clash)


def refused_hands(status: p.StatusSnapshot | None) -> tuple[str, ...]:
    """The hands whose glove reports that the calibration file it was given could not be applied.

    The glove plugin reports it per hand, as that hand's device with the reason ``CALIBRATION_FAILED``, once
    the session runs and the glove is found. Which hand a device is comes from the end of its path or id.
    """
    sides = []
    for device in status.devices if status is not None else ():
        if device.reason is not p.StatusReason.CALIBRATION_FAILED:
            continue
        for side in SIDES:
            if (device.path.endswith(f"/{side}") or device.id.endswith(side)) and side not in sides:
                sides.append(side)
    return tuple(side for side in SIDES if side in sides)


class SaveError(Exception):
    """A pair could not be put in place; the message is the sentence for the operator."""


# --- the steps of a save -----------------------------------------------------------------------------------------
#
# Every change ``save`` makes to the folder is one call to one of the four functions below, and nothing in
# ``save`` cleans up in a ``finally``: what the folder holds when a step is never reached is exactly what a
# process that died there would leave. The tests interrupt a save at each step on that footing.

#: Opening a file without following a link, where the platform can say so.
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _write_new(path: Path, data: bytes) -> None:
    """Create a file that must not exist yet, never through a link, and wait until its bytes are on disk."""
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NO_FOLLOW, 0o644)
    with os.fdopen(handle, "wb") as writer:
        writer.write(data)
        writer.flush()
        os.fsync(writer.fileno())


def _copy_new(source: Path, destination: Path) -> None:
    """Copy a file's bytes into a file that must not exist yet; neither end is reached through a link."""
    handle = os.open(source, os.O_RDONLY | _NO_FOLLOW)
    with os.fdopen(handle, "rb") as reader:
        _write_new(destination, reader.read())


def _rename(source: Path, destination: Path) -> None:
    """Give a file another name in the folder, in place of whatever file had that name."""
    os.replace(source, destination)


def _remove(path: Path) -> None:
    """Remove a file, or a link itself, by name; one that is not there is not an error."""
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


def _sync(folder: Path) -> None:
    """Make the folder's own entries durable where the filesystem can; one that cannot is left as it is."""
    with contextlib.suppress(OSError):
        handle = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)


def _there(path: Path) -> bool:
    """Whether a name is taken, by a file, a link or a folder. An error other than "no such file" is an
    OSError: a name that cannot be examined is never taken for a free one."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    return True


def _is_file(path: Path) -> bool:
    """Whether a path is a regular file and not a link or a folder; an error looking is an OSError."""
    return stat.S_ISREG(os.lstat(path).st_mode)


def _is_plain_file(path: Path) -> bool:
    """Whether a path is a regular, nonempty file and not a link: what CaptureServer would list."""
    try:
        return _is_file(path) and os.lstat(path).st_size > 0
    except OSError:
        return False


@dataclass(frozen=True)
class _Places:
    """Every name a save of one operator's pair reads, writes or removes."""

    sources: Mapping[str, Path]
    finals: Mapping[str, Path]
    #: The new files, copied beside their final names before anything is renamed.
    fresh: Mapping[str, Path]
    #: What the pair held before, kept until the save is over.
    kept: Mapping[str, Path]
    #: The copy of the left file while it is being written; ``kept`` only ever names a whole copy.
    keeping: Path
    marker: Path
    #: The marker while it is being written; ``marker`` only ever names a whole one.
    marking: Path

    @property
    def working(self) -> tuple[Path, ...]:
        """The save's own working files, the marker apart: none is ever listed by CaptureServer."""
        return (*self.fresh.values(), *self.kept.values(), self.keeping, self.marking)


def _places(folder: Path, pair: Pair, made: Mapping[str, str]) -> _Places:
    """The names a save uses. Working names begin with a dot and do not end in ``.mcal``."""
    finals = {side: folder / pair.name(side) for side in SIDES}
    marker = _marker(folder, pair)
    return _Places(
        sources={side: folder / made[side] for side in SIDES},
        finals=finals,
        fresh={side: folder / f".{finals[side].name}.new" for side in SIDES},
        kept={side: folder / f".{finals[side].name}.previous" for side in SIDES},
        keeping=folder / f".{finals[LEFT].name}.previous.part",
        marker=marker,
        marking=marker.with_name(f"{marker.name}.part"),
    )


def _had(marker: Path) -> frozenset[str] | None:
    """Which of the pair's files there were before the save a marker belongs to, as that save wrote it down;
    None for a marker this module did not write (a link, a folder, other words)."""
    try:
        if not _is_file(marker):
            return None
        words = marker.read_text(encoding="ascii").split()
    except (OSError, ValueError):
        return None
    return frozenset(words) if set(words) <= set(SIDES) else None


def _check(folder: Path, pair: Pair, places: _Places, not_saved: str) -> None:
    """Refuse a save that cannot be carried out, before the pair is touched; ``not_saved`` words a pair whose
    names are taken by something else."""
    # An attempt whose files this backend cannot see.
    if not all(_is_plain_file(source) for source in places.sources.values()):
        raise SaveError(FILES_NOT_FOUND)
    # On a disk that folds case, the pair's names would open another operator's files.
    if look(folder, pair).clash:
        raise SaveError(f"{CASE_CLASH.format(operator=pair.operator)}; nothing was saved")
    try:
        # A link or a folder under one of the pair's names is not replaced: whoever put it there meant something.
        replaceable = all(not _there(final) or _is_file(final) for final in places.finals.values())
        # A marker that is not this module's own cannot be read for what the save before it had done.
        replaceable = replaceable and not (_there(places.marker) and _had(places.marker) is None)
    except OSError:
        replaceable = False
    if not replaceable:
        logger.warning("a glove calibration pair cannot be saved: a name it needs is taken by something else")
        raise SaveError(not_saved.format(operator=pair.operator))


def _put_right(places: _Places) -> None:
    """Undo a save that did not reach its end, from what its marker wrote down: the pair is again what it was
    before that save, and the marker and working files are gone.

    The right file is moved aside before the new left file is placed and comes back last, so while it is
    missing the left file is the one to put back; while it is there the two files belong together and are left
    as they are. Each step leaves a state from which this can be run again.
    """
    had = _had(places.marker)
    left, right = places.finals[LEFT], places.finals[RIGHT]
    # Without a marker the save never came to change the pair, and there is nothing to put back.
    if had is not None and not _there(right):
        if LEFT not in had:
            # There was no left file, so one that is there now is the new one.
            _remove(left)
        elif _there(places.kept[LEFT]):
            _rename(places.kept[LEFT], left)
        if RIGHT in had:
            _rename(places.kept[RIGHT], right)
    for path in places.working:
        _remove(path)
    _remove(places.marker)


def _stage(folder: Path, places: _Places, had: frozenset[str]) -> None:
    """Everything a save does before the pair itself changes: write down what there was, copy the new files
    beside their names, and keep a copy of the left file there was."""
    for path in places.working:
        _remove(path)
    _write_new(places.marking, " ".join(side for side in SIDES if side in had).encode("ascii"))
    _rename(places.marking, places.marker)
    _sync(folder)
    for side in SIDES:
        _copy_new(places.sources[side], places.fresh[side])
    if LEFT in had:
        _copy_new(places.finals[LEFT], places.keeping)
        _rename(places.keeping, places.kept[LEFT])
    _sync(folder)


def _swap(folder: Path, places: _Places, had: frozenset[str]) -> None:
    """Change the pair. The right file there was is moved aside first and the new right file comes last, so in
    every state between them the pair has one file at most: a state every reader of the folder refuses. No
    state holds a new file beside an old one."""
    if RIGHT in had:
        _rename(places.finals[RIGHT], places.kept[RIGHT])
    _rename(places.fresh[LEFT], places.finals[LEFT])
    _rename(places.fresh[RIGHT], places.finals[RIGHT])
    _sync(folder)


def _names_one_attempt(made: Mapping[str, str]) -> bool:
    """Whether a calibration's result names the two files CaptureServer writes for one attempt, each for its
    own hand. Nothing else is taken for an attempt's files: not a path, not another attempt's file, and not a
    name that reads back as an operator's."""
    left = made.get(LEFT)
    attempt = _ATTEMPT_LEFT.fullmatch(left) if isinstance(left, str) else None
    return attempt is not None and made.get(RIGHT) == f"{attempt.group(1)}_{RIGHT}.mcal"


def save(folder: Path, pair: Pair, made: Mapping[str, str]) -> None:
    """Put the two files a calibration made in place as an operator's pair: both, or neither.

    ``pair`` is the operator's pair as ``pair_for`` names it with no catalog in hand; a pair of the spelling
    that is only read is refused (``NOT_SAVED``). ``made`` names, per hand, the file CaptureServer wrote for the
    attempt; a result that names anything but the two files of one attempt is refused (``NOT_AN_ATTEMPT``).
    The new files are copied beside their final
    names and renamed onto them, so no reader ever sees half a file, and the order of the renames
    (``_swap``) is such that no reader ever sees a new file beside an old one, whether or not it knows of this
    function's marker. If a step fails, the pair is put back as it was. If the process dies, the marker stays,
    and the next save first puts the pair back (``_put_right``); until then the pair is whole or lacks a file.
    Once the pair is in place the attempt's two files, which hold the same bytes, are removed, so calibrations
    do not fill the folder. Only the pair's two names, the attempt's two files, the marker and this function's
    own working files are ever written or removed.

    Blocking file work, for a worker thread. ``SaveError`` carries the operator's sentence.
    """
    # Before a path is made of them: the names come from CaptureServer, and the two files they name are removed
    # once the pair is in place. Only names of the shape CaptureServer gives an attempt's files are taken, so
    # what is removed is never another operator's file, nor this operator's own.
    if not _names_one_attempt(made):
        raise SaveError(NOT_AN_ATTEMPT)
    # The spelling that is only read is never written: a calibration is saved as ``pair_for(operator)``.
    if not _written(pair):
        logger.warning("a glove calibration is not saved under names that are only read")
        raise SaveError(NOT_SAVED.format(operator=pair.operator))
    _put_in_place(folder, pair, _places(folder, pair, made), NOT_SAVED)


def _put_in_place(folder: Path, pair: Pair, places: _Places, not_saved: str) -> None:
    """Carry out a save whose source files are in the folder: check, stage, swap and tidy, as ``save`` describes.
    ``not_saved`` is the sentence, with a place for the operator, for a pair that was left as it was."""
    _check(folder, pair, places, not_saved)
    try:
        # An earlier save of this pair that was cut short is undone first, so this one starts from a pair that
        # is whole and has that pair to go back to.
        if _there(places.marker):
            _put_right(places)
        had = frozenset(side for side in SIDES if _there(places.finals[side]))
    except OSError as exc:
        logger.error("a glove calibration save that was cut short could not be put right: %s", exc)
        raise SaveError(NOT_UNDONE.format(operator=pair.operator)) from None
    try:
        _stage(folder, places, had)
        _swap(folder, places, had)
    except OSError as exc:
        logger.warning("a glove calibration could not be put in place: %s", exc)
        try:
            _put_right(places)
        except OSError as again:
            logger.error("a glove calibration that was half put in place could not be undone: %s", again)
            raise SaveError(NOT_UNDONE.format(operator=pair.operator)) from None
        raise SaveError(not_saved.format(operator=pair.operator)) from None
    # The pair is in place. What is left is tidying, the marker last: a failure here leaves the pair whole.
    for path in (*places.sources.values(), *places.working, places.marker):
        try:
            _remove(path)
        except OSError as exc:
            logger.warning("a file left over from saving a glove calibration could not be removed: %s", exc)
    _sync(folder)


# --- a pair made with the glove software itself ------------------------------------------------------------------


def given_files(left: object, right: object) -> dict[str, bytes]:
    """The bytes of the two files a page sent for an operator's pair, per hand, or ``SaveError`` with the
    sentence for what is wrong with them.

    Each file arrives as ``{"name", "content"}``: the name it had where it was chosen and its bytes in base64.
    The name is read for its extension and for nothing else, so no path a client sends is ever used. What the
    bytes hold is not looked at: only the glove software can say whether they are a calibration.
    """
    files: dict[str, bytes] = {}
    for side, sent in zip(SIDES, (left, right), strict=True):
        name, content = (sent.get("name"), sent.get("content")) if isinstance(sent, dict) else (None, None)
        # A hand with no file: the two are only ever stored together.
        if not isinstance(name, str) or not isinstance(content, str):
            raise SaveError(GIVEN_ONE_EACH)
        if not name.lower().endswith(".mcal"):
            raise SaveError(GIVEN_NOT_MCAL.format(side=side))
        # Told from the text's length, before it is decoded into memory a second time.
        if len(content) > (MAX_GIVEN_BYTES + 2) // 3 * 4:
            raise SaveError(GIVEN_TOO_LARGE.format(side=side))
        try:
            data = base64.b64decode(content, validate=True)
        except ValueError:
            raise SaveError(GIVEN_UNREADABLE.format(side=side)) from None
        # The text's length is that of a whole group of three bytes; the bytes themselves are the measure.
        if len(data) > MAX_GIVEN_BYTES:
            raise SaveError(GIVEN_TOO_LARGE.format(side=side))
        # CaptureServer never lists an empty file, so one would only read as a pair that cannot be loaded.
        if not data:
            raise SaveError(GIVEN_EMPTY.format(side=side))
        files[side] = data
    return files


def save_given(folder: Path, pair: Pair, files: Mapping[str, bytes]) -> None:
    """Put two given files in place as an operator's pair, both or neither, exactly as ``save`` puts a
    calibration's: the bytes are first written to working files of this function's own (names that begin with a
    dot and do not end in ``.mcal``, so CaptureServer never lists them), which then stand where an attempt's
    files stand in ``save``. A pair there was before is replaced, and stays whole if a step fails.

    Blocking file work, for a worker thread. ``SaveError`` carries the operator's sentence.
    """
    # Only the names a calibration is saved under are ever written, and only both hands together.
    if not _written(pair) or set(files) != set(SIDES):
        raise SaveError(GIVEN_NOT_SAVED.format(operator=pair.operator))
    places = _places(folder, pair, {side: f".{pair.name(side)}.given" for side in SIDES})
    try:
        for side in SIDES:
            # One left by an earlier attempt that died is no reason to refuse this one.
            _remove(places.sources[side])
            _write_new(places.sources[side], files[side])
        _put_in_place(folder, pair, places, GIVEN_NOT_SAVED)
    except (OSError, SaveError) as exc:
        # The pair is as it was, or as ``_put_in_place`` said; the working files must not stay behind.
        for source in places.sources.values():
            with contextlib.suppress(OSError):
                _remove(source)
        if isinstance(exc, SaveError):
            raise
        logger.warning("given glove calibration files could not be written: %s", exc)
        raise SaveError(GIVEN_NOT_SAVED.format(operator=pair.operator)) from None
