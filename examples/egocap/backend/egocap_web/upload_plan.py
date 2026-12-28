# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which takes of a batch are uploaded, and which of their files, read from the recorder's own records.

A batch is one recording session. What became of each of its takes is what the day's report says of it
(``egocap.analytics.day_report.episode_disposition``), so upload and the report never disagree: a kept take goes
to the folder for kept takes, a flagged take (which stays in its session) and a quarantined one (which was
finalized under the quarantine folder) go to the folder for those, and a take that is pending, rejected or
discarded is never uploaded. Neither is a take recorded exempt from the capture checks, which is how a
calibration recording is marked.

Where a take's data is comes from the recording library's own validated lookup, so a damaged record cannot point
an upload at another directory. Everything here only reads: no file is opened for writing, and nothing is created
in or beside a session.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from egocap.analytics.day_report import (
    FLAGGED,
    KEPT,
    QUARANTINED,
    episode_disposition,
    is_practice,
    take_task,
)
from egocap.recording.aligned_writer import ALIGNED_SESSION_SIDECARS, staging_prefix
from egocap.recording.episode_layout import (
    BEAT_WATCH_SECONDS,
    CALIBRATION_RECORD,
    MANIFEST_DIR,
    SESSION_CONFIG_FILE,
    EpisodeManifest,
    final_dir,
    manifest_path,
    read_identity,
    scan_session,
    session_lock_is_free,
)
from recording_service.human1m_recorder import shard_identity
from recording_service.output_scan import OutputScan

from .upload_settings import FLAGGED as FLAGGED_FOLDER
from .upload_settings import KEPT as KEPT_FOLDER

__all__ = [
    "BatchPlan",
    "EndedBatches",
    "PlannedTake",
    "aligned_copy",
    "group_files",
    "has_control_character",
    "holds_odd_file",
    "why_held",
    "is_plain_name",
    "plan_batch",
    "place_under",
    "sends_now",
    "stays_on_station",
    "take_files",
    "task_segment",
]

#: The folder each uploaded outcome goes to. A flagged and a quarantined take share one, apart from kept takes.
FOLDER_OF_OUTCOME = {KEPT: KEPT_FOLDER, FLAGGED: FLAGGED_FOLDER, QUARANTINED: FLAGGED_FOLDER}
#: Why a take is never uploaded, in the order the page lists them.
PENDING, REJECTED, DISCARDED, CALIBRATION, MOCK, PRACTICE, ODD, MISSING = NEVER = (
    "pending",
    "rejected",
    "discarded",
    "calibration",
    "mock",
    "practice",
    "odd",
    "missing",
)
#: The kinds of character that are no part of a name: control characters (everything below a space, DEL and
#: the block after it), and the line and the paragraph separator.
_CONTROL_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})
_SESSION_STARTED = re.compile(r"^session_(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})_")

#: The folder, under each destination folder, of the takes that have no task. It begins with an underscore,
#: which no task's own segment does, so no task can be filed into it.
NO_TASK = "_no_task"
#: The longest a task's own part of its segment is, before the digest that tells shortened names apart.
_TASK_SEGMENT_CHARS = 80
#: How many digits of the task's digest a segment ends with when the segment is not the task as it was typed.
_TASK_DIGEST_DIGITS = 8
#: What stands for a task's own words in its segment when none of them can be part of a name.
_UNNAMED_TASK = "task"
_NOT_IN_A_SEGMENT = re.compile(r"[^A-Za-z0-9._-]+")
_ENDS_LIKE_A_DIGEST = re.compile(rf"-[0-9a-f]{{{_TASK_DIGEST_DIGITS}}}$")


def task_segment(task: object) -> str:
    """The folder a take is filed under at the storage for its task: the one rule that turns a task, as an
    operator typed it, into a single path segment.

    Letters, digits, ``.``, ``_`` and ``-`` of ASCII stay; every run of anything else becomes one ``_``; dots,
    underscores and hyphens at either end are dropped, so a segment never begins with a dot; the rest is cut
    to a fixed length. A task that is exactly its segment keeps it. Any other gets ``-`` and the first digits
    of its own SHA-256 appended, and so does one that already ends like that, so two tasks share a segment
    only if those digits agree too. A task with nothing left of it (one in another script, or of marks
    only) is ``task`` and those digits, so each such task has a folder of its own. Only no task at all, or
    one of nothing but space, is :data:`NO_TASK`.
    """
    typed = task.strip() if isinstance(task, str) else ""
    if not typed:
        return NO_TASK
    kept = _NOT_IN_A_SEGMENT.sub("_", typed).strip("._-")[:_TASK_SEGMENT_CHARS].rstrip("._-")
    if kept == typed and _ENDS_LIKE_A_DIGEST.search(kept) is None:
        return kept
    digest = hashlib.sha256(typed.encode("utf-8", "surrogatepass")).hexdigest()
    return f"{kept or _UNNAMED_TASK}-{digest[:_TASK_DIGEST_DIGITS]}"


def place_under(task: object, location: str) -> str:
    """What a take, or its time-aligned copy, is called under its destination folder: its task's segment and
    then its directory relative to the recording output. ``task`` is a segment as the ledger keeps it; one
    that is not a plain name, as in a record of a take sent before takes were filed by task, gives the
    directory alone, which is where such a take lies."""
    return f"{task}/{location}" if is_plain_name(task) else location


@dataclass(frozen=True)
class PlannedTake:
    """One take that is uploaded: what became of it, where its data is, and what it is called at the storage."""

    episode_id: str
    index: int
    #: ``kept``, ``flagged`` or ``quarantined``.
    outcome: str
    #: The take's directory, relative to the recording output: what upload's own records know it by.
    location: str
    directory: Path
    #: True when the take's record does not say whether its capture was synthetic: it was recorded before
    #: takes were marked, or by a recorder that was not told. Such a take is sent as a real one.
    unmarked: bool = False
    #: The segment its task files it under at the storage (see :func:`task_segment`).
    task: str = NO_TASK

    @property
    def folder(self) -> str:
        """Which of the destination's folders this take goes to."""
        return FOLDER_OF_OUTCOME[self.outcome]


@dataclass(frozen=True)
class BatchPlan:
    """One batch as upload sees it: the takes that are uploaded and a count of those that never are."""

    session_id: str
    session_path: Path
    takes: tuple[PlannedTake, ...]
    #: How many takes are never uploaded, by why (see :data:`NEVER`); a reason with none is absent.
    never: dict[str, int] = field(default_factory=dict)
    #: The same takes one by one: why each is never uploaded, by take.
    skipped: dict[str, str] = field(default_factory=dict)
    #: The takes that are held for a file that is not sent as it is: each one's directory and which rule held
    #: it (see :func:`why_held`), by take.
    held: dict[str, tuple[Path, str]] = field(default_factory=dict)
    #: Records that could not be read: takes the plan cannot account for.
    unreadable: int = 0
    #: When the last of its records was written, as the file system's time.
    changed_at: float = 0.0

    @property
    def started_at(self) -> str | None:
        """When the batch was started, from its name; None for a name of another shape."""
        match = _SESSION_STARTED.match(self.session_id)
        if match is None:
            return None
        year, month, day, hour, minute, second = match.groups()
        return f"{year}-{month}-{day}T{hour}:{minute}:{second}"


def has_control_character(text: str) -> bool:
    """Whether a text holds a character that is no part of a name: a control character, an escape, a tab, a
    line end, or a line or paragraph separator. Such a name would be written into an object's name as it is."""
    return any(unicodedata.category(char) in _CONTROL_CATEGORIES for char in text)


def is_plain_name(name: object) -> bool:
    """Whether a name read from a file is one plain file name: text with no separator and no control
    character in it, that does not begin with a dot (so neither ``.`` nor ``..`` nor a hidden file) and is not
    empty.

    Every name that comes from a file inside a session or an aligned copy, and is then joined to a path, is
    asked this first: a session directory may have been written by someone else.
    """
    return (
        isinstance(name, str)
        and bool(name)
        and not name.startswith(".")
        and not any(char in name for char in ("/", "\\"))
        and not has_control_character(name)
    )


#: How the folder of a group's time-aligned copies is named beside the group.
_ALIGNED_SUFFIX = "_aligned"


def _aligned_twin(directory: Path, path: Path) -> Path | None:
    """Where the time aligner gives a take's video its second name: the same name in the take's time-aligned
    copy, or, for a file of that copy, in the take it was made from. None for a file that does not lie directly
    in ``directory``, the take or the copy: the aligner links the videos at a take's root and nothing else.

    The aligner does not copy a kept take's videos into its aligned copy, it links them, so that the copy costs
    no disk. Such a video then has two names, both the recorder's and the aligner's own.
    """
    if path.parent != directory:
        return None
    group = directory.parent
    other = (
        group.with_name(group.name[: -len(_ALIGNED_SUFFIX)])
        if group.name.endswith(_ALIGNED_SUFFIX)
        else group.with_name(f"{group.name}{_ALIGNED_SUFFIX}")
    )
    return other / directory.name / path.name


def _aligner_names(directory: Path, path: Path) -> list[Path]:
    """Every place the time aligner gives the file ``path`` of the take or copy ``directory`` a second name:
    the one function that knows them. Its staging directories first, where it links a take's videos while it
    builds the copy (named by its own ``staging_prefix``, beside the folder of copies), then the published
    twin (:func:`_aligned_twin`); in that order, since a publication renames the one into the other. Empty
    for a file the aligner links nowhere.

    A staging directory a stopped aligner left behind is one of these places too: its link is the aligner's,
    whoever removes it later, so it holds no take.
    """
    twin = _aligned_twin(directory, path)
    if twin is None:
        return []
    group = directory.parent
    copies = group.name if group.name.endswith(_ALIGNED_SUFFIX) else f"{group.name}{_ALIGNED_SUFFIX}"
    prefix = staging_prefix(copies)
    try:
        staged = sorted(name for name in os.listdir(group.parent) if name.startswith(prefix))
    except OSError:
        staged = []
    return [*(group.parent / name / directory.name / path.name for name in staged), twin]


def _is_that_file(found: os.stat_result, place: Path) -> bool:
    """Whether the regular file ``found`` has a name at ``place``, standing in two directories that are
    there themselves. Reached through a link, the place could be anywhere, and a file from outside the
    recordings would pass for the aligner's; a link standing at the place is not that file's name either."""
    try:
        if not all(stat.S_ISDIR(os.lstat(above).st_mode) for above in (place.parent, place.parent.parent)):
            return False
        other = os.lstat(place)
    except OSError:
        return False
    return stat.S_ISREG(other.st_mode) and (other.st_dev, other.st_ino) == (found.st_dev, found.st_ino)


#: How often a file's names are counted and looked for before it is held for one: the aligner links, renames
#: and removes while a take is looked at.
_NAME_LOOKS = 3


def _only_names_are_its_own(found: os.stat_result, directory: Path | None, path: Path) -> bool:
    """Whether a regular file has no name but its own and the ones the time aligner gave it
    (:func:`_aligner_names`, for a file of the take or copy ``directory``; none with no directory). Every
    name it has must be found at one of those places, so none is left for a place outside them."""
    for _ in range(_NAME_LOOKS):
        # One name, or none where a file system does not count them: either way no second name is known.
        if found.st_nlink <= 1:
            return True
        places = _aligner_names(directory, path) if directory is not None else []
        if found.st_nlink == 1 + sum(_is_that_file(found, place) for place in places):
            return True
        # Not every name was found, or one was found twice: the aligner may have linked, removed or, with no
        # change to the count, renamed its staging into the copy between the count and the looks at the
        # places. Counted and looked for once more; a name that is somewhere else is still there afterwards.
        try:
            found = os.lstat(path)
        except OSError:
            return False
    return False


def _own_file(path: Path, directory: Path | None = None) -> bool:
    """Whether a path is a plain file that is nobody else's: never a link, a device or a pipe, and with no
    second name anywhere but where the time aligner links a video of the take or copy ``directory``. A file
    with any other second name (a hard link) may be another file's content put here."""
    try:
        found = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(found.st_mode) and _only_names_are_its_own(found, directory, path)


#: Why a take is held, as the log names it: a file of it has a second name; a name in it holds a control
#: character; or none of its files can be listed to be sent.
LINKED, NAMED, UNLISTED = (
    "a file with a link count above one",
    "a name with a control character",
    "no file to send",
)


def why_held(directory: Path) -> str | None:
    """Why a take, or a time-aligned copy, is not sent as it is, or None when it is: a regular file that has a
    second name somewhere (a hard link), a file or directory whose name holds a control character, or no file
    at all that could be sent. A video the time aligner linked, into the take's aligned copy or into the
    staging it builds one in, has its second names there and nowhere else, and holds neither.

    Such a take is held whole, and said to be: sending it without the file would call an incomplete take
    complete, and sending the file would send what may be another file's content, or name an object after an
    escape or a line end; and a take is never called uploaded with nothing of it sent.
    """
    sendable = 0
    for current, names, files in os.walk(directory, followlinks=False):
        if any(has_control_character(name) for name in (*names, *files)):
            return NAMED
        for name in files:
            try:
                found = os.lstat(Path(current) / name)
            except OSError:
                # Gone since the listing: nothing of it to send.
                continue
            if stat.S_ISREG(found.st_mode) and not _only_names_are_its_own(found, directory, Path(current) / name):
                return LINKED
            sendable += stat.S_ISREG(found.st_mode)
    return None if sendable else UNLISTED


def holds_odd_file(directory: Path) -> bool:
    """Whether a take, or a time-aligned copy, is held: see :func:`why_held`."""
    return why_held(directory) is not None


def _uploadable(
    root: Path, session_path: Path, manifest: EpisodeManifest, outcome: str
) -> tuple[PlannedTake | None, str, tuple[Path, str] | None]:
    """The take as planned; or None, with why, when its data is not where its record says or not its own
    (``MISSING``), or is held for a file that is not sent as it is (``ODD``, with its directory and the rule
    that held it)."""
    try:
        directory = final_dir(session_path, manifest)
        # The directory must carry this take's own stamp: one that was copied over or swapped is not uploaded.
        owned = (
            directory.is_dir()
            and not directory.is_symlink()
            and manifest.episode_id in (read_identity(directory), shard_identity(directory))
        )
        location = directory.relative_to(root).as_posix()
    except (OSError, ValueError, KeyError, TypeError):
        # Not where its record says, or a record whose words about the place are not of the expected shape.
        return None, MISSING, None
    if not owned:
        return None, MISSING, None
    # Its place has a control character in its name, or it holds a file that is not sent as it is.
    rule = NAMED if has_control_character(location) else why_held(directory)
    if rule is not None:
        return None, ODD, (directory, rule)
    unmarked = manifest.synthetic_capture is None
    # The task as the day's report reads it, so a corrected take is filed under what it was corrected to.
    task = task_segment(take_task(session_path, manifest))
    take = PlannedTake(manifest.episode_id, manifest.episode_index, outcome, location, directory, unmarked, task)
    return take, MISSING, None


def stays_on_station(manifest: EpisodeManifest) -> str | None:
    """Why a take never leaves the station, whatever became of it, by its own record: ``PRACTICE`` for one
    recorded in a practice batch, ``MOCK`` for one recorded from the capture side's mock or a replay, None for
    a real take. The one rule for both marks, which every way a take is uploaded goes through.

    Only a record that says no is a real take (and, for the capture's source, one that does not say): any
    other word in either place, of whatever shape and whoever wrote it, is not taken for "real". What counts
    as practice is the day report's reading, so the report and upload never disagree about a take.
    """
    if is_practice(manifest):
        return PRACTICE
    if manifest.synthetic_capture is not None and manifest.synthetic_capture is not False:
        return MOCK
    return None


def plan_batch(root: Path, session_path: Path) -> BatchPlan:
    """Read one session's records into a plan. ``root`` is the recording output with links resolved, and
    ``session_path`` a session directly under it."""
    scan = scan_session(session_path)
    takes: list[PlannedTake] = []
    never: dict[str, int] = {}
    skipped: dict[str, str] = {}
    held: dict[str, tuple[Path, str]] = {}
    changed_at = 0.0
    for manifest in sorted(scan.manifests, key=lambda record: record.episode_index):
        try:
            changed_at = max(changed_at, manifest_path(session_path, manifest.episode_index).stat().st_mtime)
        except OSError:
            # The record went away since the scan (a discard finishing); the next plan no longer has it.
            continue
        outcome = episode_disposition(manifest)
        planned, why = None, None
        local = stays_on_station(manifest)
        if local is not None:
            # A practice take or one recorded with mock capture, by the take's own record: asked first, so
            # that nothing a take became can send it.
            reason = local
        elif manifest.capture_checks_exempt:
            reason = CALIBRATION
        elif outcome in FOLDER_OF_OUTCOME:
            planned, reason, why = _uploadable(root, session_path, manifest, outcome)
        else:
            reason = outcome
        if planned is not None:
            takes.append(planned)
        else:
            never[reason] = never.get(reason, 0) + 1
            skipped[manifest.episode_id] = reason
        if why is not None:
            held[manifest.episode_id] = why
    # A record written for another session is one nothing may act on; it is counted with the unreadable ones.
    return BatchPlan(
        session_path.name, session_path, tuple(takes), never, skipped, held, len(scan.problems), changed_at
    )


def take_files(directory: Path) -> list[tuple[str, Path]]:
    """Every file of a take as (name relative to the take, path), in a fixed order.

    Links are neither followed nor uploaded, whether they are files or directories: what a link points at is
    not this take's data. Neither is a file with a second name other than the one the time aligner gives a
    video, nor anything whose name holds a control character; a take that holds one of those is not sent at
    all (:func:`holds_odd_file`), and this listing leaves them out whoever asks.

    Raises ``OSError`` for a folder of the take that cannot be listed, and for a file that is there and
    cannot be looked at: a listing without them would pass for the whole take. A take whose own directory
    is gone lists nothing, and neither does a file that went since its folder was listed.
    """
    found: list[tuple[str, Path]] = []
    if not os.path.lexists(directory):
        return found

    def refuse(error: OSError) -> None:
        raise error

    for current, names, files in os.walk(directory, followlinks=False, onerror=refuse):
        names[:] = sorted(
            name for name in names if not (Path(current) / name).is_symlink() and not has_control_character(name)
        )
        for name in sorted(files):
            path = Path(current) / name
            try:
                seen = os.lstat(path)
            except FileNotFoundError:
                continue
            own = stat.S_ISREG(seen.st_mode) and _only_names_are_its_own(seen, directory, path)
            if own and not has_control_character(name):
                found.append((path.relative_to(directory).as_posix(), path))
    return found


#: The file every group of takes has at its root: the dataset format's own metadata.
GROUP_METADATA = "zarr.json"
#: The files the aligner writes beside the aligned copies: the ones it carries over, and the root's metadata.
ALIGNED_GROUP_NAMES = frozenset({GROUP_METADATA, *ALIGNED_SESSION_SIDECARS})


def recorder_group_names(session_path: Path) -> frozenset[str]:
    """The names of the files the recorder itself puts beside a session's takes: the root's metadata, the
    session's frozen configuration, and the calibration files it preserved, as its own record lists them.

    The recorder's record is the authority; with none that can be read, only the first two are named.
    """
    try:
        preserved = json.loads((session_path / MANIFEST_DIR / CALIBRATION_RECORD).read_text(encoding="utf-8"))
        # A file recorded with no digest was absent when the session was made: the recorder wrote none. The
        # record is a file's word: a name that is not one plain file name is not taken from it.
        kept = {name for name, digest in preserved.items() if is_plain_name(name) and digest is not None}
    except (OSError, ValueError, AttributeError):
        kept = set()
    return frozenset({GROUP_METADATA, SESSION_CONFIG_FILE, *kept})


def group_files(group: Path, names: frozenset[str]) -> list[tuple[str, Path]]:
    """The files beside a group's takes that describe them all, among ``names``: the ones the recorder (or,
    for aligned copies, the aligner) writes there. Anything else that was put beside the takes, a note or a
    stray file, is nobody's to upload.

    Whatever list the names come from, each is taken only when it is one plain file name, spelled as the
    directory itself spells it, and the file it names is a regular file of its own (never a link, and with no
    second name anywhere) that sits in the group itself: a name can lead to nothing outside the group, to
    nothing hidden in it, and to no file twice under two spellings where the file system is blind to case."""
    home = group.resolve()
    try:
        entries = set(os.listdir(group))
    except OSError:
        entries = set()
    return [
        (name, group / name)
        for name in sorted(names)
        if is_plain_name(name)
        and name in entries
        and _own_file(group / name)
        and (group / name).resolve().parent == home
    ]


def aligned_copy(take: PlannedTake) -> Path | None:
    """A kept take's time-aligned copy, when the station has made one; None otherwise.

    The copy is published by one rename, so one that is there is complete.
    """
    if take.outcome != KEPT:
        return None
    group = take.directory.parent
    copy = group.with_name(f"{group.name}_aligned") / take.directory.name
    return copy if copy.is_dir() and not copy.is_symlink() and not copy.parent.is_symlink() else None


def is_session(entry: Path) -> bool:
    """Whether an entry of the recording output is a recorder's session; one that cannot be looked into is not,
    and neither is a link (what a link points at is a directory somewhere else, not a session of this output)
    nor a directory whose name is not a plain one: hidden, or with a control character in it."""
    try:
        return is_plain_name(entry.name) and not entry.is_symlink() and (entry / MANIFEST_DIR).is_dir()
    except OSError:
        return False


def session_paths(root: Path) -> list[Path]:
    """Every session directly under the recording output, oldest name first."""
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    return [entry for entry in entries if is_session(entry)]


def sends_now(ended: bool | None, session_id: str, open_session_id: str | None) -> bool:
    """Whether takes of a batch may be sent now: the one rule every send and the status go by.

    A batch that has ended, or the one this backend's own recorder has open (``open_session_id``): only takes
    whose record says finalized or quarantined are in its plan, and the recorder does not touch those again,
    so they go in the gaps between takes. A batch another recorder has open, or whose end is not known yet,
    sends nothing: nobody here knows when that recorder writes a take.
    """
    return ended is True or (ended is False and session_id == open_session_id)


#: How soon a batch whose end is not known yet is looked at again, at the least.
_SOONEST_LOOK_SECONDS = 0.05


class EndedBatches:
    """Tells a batch that has ended from one a recorder still has open.

    The same two signs the list of takes left behind goes by: the session's lock, which reaches a recorder on
    this computer, and its beat, which reaches wherever the directory can be seen. A batch counts as ended
    only once two looks a watch time apart found its beat unchanged. The session this backend's own recorder
    has open is answered by its name alone: its lock is never asked for, so no look can meet a take's start.
    """

    def __init__(self, watch_seconds: float = BEAT_WATCH_SECONDS) -> None:
        """``watch_seconds`` is how far apart the two looks must be."""
        self._scan = OutputScan(watch_seconds)

    def ended(self, session_path: Path, open_session_id: str | None) -> tuple[bool | None, float]:
        """Whether the batch has ended, and for an answer of None after how many seconds to ask again.

        ``open_session_id`` is the session this backend's recorder has open, which is never ended.
        """
        if session_path.name == open_session_id or not session_lock_is_free(session_path):
            return False, 0.0
        quiet, wait = self._scan.judge(session_path)
        if quiet is False:
            # Its beat changed since the last look: a recorder elsewhere has it open, or its own recorder let
            # go a moment ago. Which of the two, the next look a watch time from now can tell.
            return None, max(self._scan.watch_seconds, _SOONEST_LOOK_SECONDS)
        return quiet, wait
