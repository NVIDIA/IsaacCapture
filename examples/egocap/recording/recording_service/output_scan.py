# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which takes the sessions under a recording output left for someone to resolve.

A caller that shows an operator what earlier sessions left behind reads the whole output, and reads it again from
time to time. :class:`OutputScan` keeps what it learned between reads, so a repeated read costs one listing of the
output, one small read of each settled session's lock file, and the few sessions that can still change, however
many takes the output holds. A session whose lock file says nothing cannot be remembered and is among those
few at every read, with all its records: an output that holds many of them is read slowly for as long as it does.

A session some recorder has open is never listed and never remembered. Two things say so. Its lock, where the
lock reaches. And its beat, which reaches wherever the directory can be seen: the recorder rewrites the lock
file about once a second, so a session whose lock file changed between two looks of this reader's own, far enough
apart, is open. No clock of this machine is compared with any time on the disk.

Reading is read-only: it opens no session for writing, takes no lock for longer than a probe, and creates no
file. The one exception is :meth:`OutputScan.held_closed`, for a writer that is not a recorder (a correction of a
closed session's labels): it holds a session the same rule calls closed, and writes nothing to its lock file.
"""

from __future__ import annotations

import logging
import os
import stat
import threading
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from egocap.recording.episode_layout import (
    BEAT_WATCH_SECONDS,
    MANIFEST_DIR,
    RECORDS_UNLISTABLE,
    UNRESOLVED_PHASES,
    EpisodeManifest,
    SessionHold,
    SessionScan,
    frozen_station,
    scan_session,
    session_beat,
    session_has_lock_file,
    session_lock_is_free,
    session_lock_value,
)

__all__ = ["LeftBehind", "OutputScan", "SessionOpen", "takes_left_behind"]

logger = logging.getLogger("isaaccapture.egocap.output_scan")


@dataclass(frozen=True)
class LeftBehind:
    """One take a session left for someone to resolve, with the directory its record was found in.

    ``misplaced`` is True for a record written for another session than that directory (the directory was
    copied or renamed): it is listed so the operator sees it, and nothing may act on it.
    """

    session_path: Path
    manifest: EpisodeManifest
    misplaced: bool = False


def takes_left_behind(session_path: Path, scan: SessionScan) -> list[LeftBehind]:
    """The takes a session's records leave for someone to resolve: the one rule for which takes wait.

    A take that was not finished, whatever stopped it, and such a take's record found in a directory it was not
    written for. A take the integrity check rejected is finished, also while its data is still on disk: it is
    not one of these, and neither is a record that cannot be read, which ``scan.problems`` names.
    """
    found = [
        LeftBehind(session_path, manifest)
        for manifest in scan.manifests
        if manifest.storage_phase in UNRESOLVED_PHASES
    ]
    found += [
        LeftBehind(session_path, manifest, misplaced=True)
        for manifest in scan.misplaced
        if manifest.storage_phase in UNRESOLVED_PHASES
    ]
    return found


class SessionOpen(Exception):
    """A recorder has the session open: its lock is held, or its beat changed between two looks."""


@dataclass
class _Watch:
    """The last beat seen in a session's lock file and when this reader first saw that value."""

    beat: tuple[bytes, int] | None
    since: float


class OutputScan:
    """Reads what the sessions of one station left behind under a recording output, remembering between reads.

    A session is settled, and not opened again, when it was read with nothing left to resolve or when its
    ``config.yaml`` was read and names a station that is not this reader's. A session that still holds a take is
    read again every time, and so is one that appeared since the last read, one whose ``config.yaml`` could not
    be read yet, and one whose lock file says nothing: a session no recorder ever locked, one whose lock file
    is empty (a recorder that wrote no beat left it so), and one whose lock file is a link.

    A settled session is known again by what its last recorder left in its lock file: a token drawn for that
    one holding of the session and the count of its beats, which only a recorder writes. A directory put in
    its place under the same name, and the session itself once a recorder has opened it again, hold another
    value and are read as new. Nothing the file system assigns is compared: it may hand a directory's number
    to the next one made, and stamp both within one tick of its clock.

    A session is listed only once two looks of this reader, :data:`BEAT_WATCH_SECONDS` apart or more, found its
    lock free and its beat unchanged; so a take first appears one look after its session is first seen. A
    session whose lock is held or whose beat changed is neither listed nor settled.
    """

    def __init__(self, watch_seconds: float = BEAT_WATCH_SECONDS, clock: Callable[[], float] = time.monotonic):
        """Start with nothing remembered: the first read looks at every session and lists none.

        ``watch_seconds`` is how far apart two looks at a beat must be; with zero one look is enough, which
        asks the lock alone and is for a reader that looks once. ``clock`` is this reader's own monotonic clock,
        used only to measure the time between its looks.
        """
        self._watch_seconds = watch_seconds
        self._clock = clock
        self._key: tuple[Path, frozenset[str]] | None = None
        # Settled sessions by name, each with what its lock file held when it was read: see the class.
        self._settled: dict[str, bytes] = {}
        self._watches: dict[str, _Watch] = {}
        self._reported: set[str] = set()
        self._first_looks = 0
        # The scan runs in a worker thread while its owner asks about one session from the event loop.
        self._guard = threading.Lock()

    def read(
        self,
        output_root: Path,
        stations: Collection[str] | str | None,
        *,
        skip_session: str | None = None,
    ) -> list[LeftBehind]:
        """Every take left for someone to resolve by the sessions this station recorded under ``output_root``.

        ``stations`` holds every name the station has had (one name may be given by itself). A session is this
        station's when the name frozen in it is one of them, and also when it carries no name at all: a session
        recorded before the station was named is nobody else's. ``skip_session`` leaves out a session the caller
        has open itself. An entry that cannot be read is passed over and logged once. Blocking: call it off the
        event loop.
        """
        names = frozenset((stations,) if isinstance(stations, str) else (stations or ()))
        with self._guard:
            if self._key != (output_root, names):
                # What was settled for one output or set of names says nothing about another.
                self._key, self._settled, self._watches, self._reported = (output_root, names), {}, {}, set()
            self._first_looks = 0
            try:
                with os.scandir(output_root) as listing:
                    entries = sorted(entry.name for entry in listing)
            except OSError:  # no output yet, so nothing was left behind
                return []
            found: list[LeftBehind] = []
            for name in entries:
                # Hidden entries are never sessions; the caller's own session is its own to report.
                if name.startswith(".") or name == skip_session:
                    continue
                try:
                    # One small read tells a settled session that is as it was from anything else under its name.
                    known = self._settled.get(name)
                    if known is not None and known == session_lock_value(output_root / name):
                        continue
                    left, settled_as = self._read_session(output_root / name, names)
                except OSError as exc:
                    if name not in self._reported:
                        self._reported.add(name)
                        logger.warning(
                            "an entry of the recording output cannot be read and is passed over: %s (%s)",
                            name,
                            type(exc).__name__,
                        )
                    continue
                found += left
                if settled_as is not None:
                    self._settled[name] = settled_as
                    self._watches.pop(name, None)
            present = set(entries)
            # A name that is gone could be used again for something else.
            self._settled = {name: held for name, held in self._settled.items() if name in present}
            self._watches = {name: watch for name, watch in self._watches.items() if name in present}
            return found

    def first_looks(self) -> int:
        """How many sessions the last read saw for the first time and so could not judge yet.

        A caller that wants their takes listed soon reads again once the watch time has passed.
        """
        return self._first_looks

    @property
    def watch_seconds(self) -> float:
        """How far apart two looks at a session's beat must be."""
        return self._watch_seconds

    def judge(self, session_path: Path) -> tuple[bool | None, float]:
        """Whether a session may be acted on now, from this reader's looks at its beat.

        ``(True, 0)``: two looks far enough apart saw the same beat, the last of them just now: no recorder has
        it open. ``(False, 0)``: its beat changed since the last look, so one has. ``(None, seconds)``: not
        known yet; look again after that long. Blocking for one small file read.
        """
        with self._guard:
            quiet, wait = self._look(session_path)
            return (None, wait) if wait > 0 else (quiet, 0.0)

    def note_closed(self, session_path: Path) -> None:
        """Record that the caller itself held this session until now and has released it.

        Its own beat is the one that just stopped, and nobody else can have had the session while it did: the
        session counts as watched and quiet from this moment, with no second look to wait for.
        """
        with self._guard:
            self._watches[session_path.name] = _Watch(session_beat(session_path), float("-inf"))

    @contextmanager
    def held_closed(self, session_path: Path, sleep: Callable[[float], None] = time.sleep) -> Iterator[None]:
        """Hold a session no recorder has open, for the block of a writer that is not a recorder.

        For a correction of a closed session's labels. The session is judged as before a take of it is resolved:
        its beat unchanged between two looks a watch time apart (the second is waited for when this reader has
        not watched the session), then its lock, held for the block. :class:`SessionOpen` when a recorder has
        it by either sign; ``LockFileNotPlain`` for a lock file that is no ordinary file.

        The hold writes no beat, and what this reader knew of the session before it is what it knows after, so
        a read that meets the hold takes it for a recorder only while it lasts. A session without a lock file
        was never a recorder's: the block runs with nothing held. Blocking: call it off the event loop.
        """
        # Every session a recorder opened has a lock file; one without was never anybody's to keep out.
        if not session_has_lock_file(session_path):
            yield
            return
        # The beat first: it is the only sign of a recorder the lock does not reach.
        quiet, wait = self.judge(session_path)
        if quiet is None:
            sleep(wait)
            quiet, _wait = self.judge(session_path)
        if not quiet:
            raise SessionOpen
        with self._guard:
            known = self._watches.get(session_path.name)
        # Taken outside the block's own ``try``, so that only the hold's refusal is read as a recorder.
        try:
            hold = SessionHold(session_path)
        except BlockingIOError:
            raise SessionOpen from None
        try:
            yield
        finally:
            hold.release()
            with self._guard:
                met = self._watches.get(session_path.name)
                # A read that met the hold started its watch over, as for a recorder. The beat is the one judged
                # quiet before, so that judgment still stands; a beat that changed is a recorder's, and is kept.
                if known is not None and met is not None and met.beat == known.beat:
                    self._watches[session_path.name] = known

    def _look(self, session_path: Path) -> tuple[bool, float]:
        """One look at a session's beat: (whether it is known to be quiet, seconds until a look can tell)."""
        now, beat = self._clock(), session_beat(session_path)
        watch = self._watches.get(session_path.name)
        if watch is None or watch.beat != beat:
            # A first look, or a beat: either way the watch starts over from this value.
            first = watch is None
            self._watches[session_path.name] = _Watch(beat, now)
            if first and self._watch_seconds <= 0:
                return True, 0.0
            return False, (self._watch_seconds if first else 0.0)
        remaining = self._watch_seconds - (now - watch.since)
        return remaining <= 0, max(remaining, 0.0)

    def _read_session(self, session_path: Path, names: frozenset[str]) -> tuple[list[LeftBehind], bytes | None]:
        """What one entry of the output left behind, and what its lock file held if it can be settled for good;
        None when it must be read again."""
        try:
            sidecar = os.stat(session_path / MANIFEST_DIR)
        except (FileNotFoundError, NotADirectoryError):
            # Not a session: a studio folder, the quarantine folder, a stray file. Not remembered, since a session
            # being created right now looks the same for an instant.
            return [], None
        if not stat.S_ISDIR(sidecar.st_mode):
            return [], None
        # Whether a recorder has it open comes before anything is concluded from its files.
        if not session_lock_is_free(session_path):
            self._watches[session_path.name] = _Watch(session_beat(session_path), self._clock())
            return [], None
        first = session_path.name not in self._watches
        quiet, _wait = self._look(session_path)
        if not quiet:
            self._first_looks += first
            return [], None
        # The value judged quiet, taken before the files are read: a recorder that opens the session while they
        # are leaves another, and the session is then read again. None for a session that holds nothing to
        # know it by: one no recorder ever locked or whose lock is no file of its own, and one whose lock file
        # is empty, which the look at the beat reads as it is and ``session_lock_value`` as no value.
        beat = self._watches[session_path.name].beat
        held = None if beat is None else beat[0]
        if held != session_lock_value(session_path):
            held = None
        read, station = frozen_station(session_path)
        if read and station is not None and station not in names:
            # Another station's session is that station's to resolve, and its name never changes.
            return [], held
        scan = scan_session(session_path)
        found = takes_left_behind(session_path, scan)
        # A session whose configuration could not be read is looked at again: it may still be written. So is
        # one whose records could not be listed: nothing says that no take waits in it.
        settles = read and not found and RECORDS_UNLISTABLE not in scan.problems
        return found, held if settles else None
