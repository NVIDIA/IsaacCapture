# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Time-aligns each kept episode in the background, right after its take is finalized.

One worker handles episodes in the order they were kept. Each alignment runs as a low-priority child process (the
same ``recording/tools/align_episode.py`` an operator can run by hand), so its CPU and memory never compete with a
live take inside the recorder's own process, and a shutdown can stop it. A take the capture checks marked bad is
not aligned, whether it stayed with its session or was quarantined. An episode that cannot be aligned is
logged with the reason and left as recorded; the raw episode is never modified. Output is published by one rename,
so an alignment that is killed leaves no partial result. At startup the worker re-queues the kept episodes that
still have no aligned copy. Only an episode the tool refuses for what it is gets a marker and is passed over
from then on; one the tool cannot read yet (a session file of a newer layout) or could not vouch for (an
unreadable manifest) is tried again at every start. The log line of an aligned episode carries the tool's own
summary: the frames kept, and how much camera lag was taken off the cameras' times (the lag the session's
head-camera extrinsics state).

An alignment has a time limit that grows with the take's recorded length. A child still running at its limit is
told to stop, then killed, the staging directory it left is removed, and the take is filed as failed with the
sentence that it took too long; the worker goes on with the next take.

A take whose attempt failed is tried again by itself: after a wait that doubles with each failure, up to a cap,
and for a bounded number of attempts (the constants are alignment_state.py's), after which it stays failed until
someone asks for it again or the backend is next started. One that failed for a cause waiting does not mend (its
record cannot be read, or a session file needs newer software) is not tried again by itself at all. A refused
take is never tried again by itself. A retry
is an alignment like any other: it runs in the same low-priority child, one at a time, and does not wait for a
take being recorded any more than the alignment of the take before it does.

An operator can ask for a take that failed or was refused to be aligned again (``align_again``, behind the
day's report). That removes the refusal marker or the count of failed attempts and queues the take behind the
ones already waiting. It runs whenever it is asked, during a take too, like every other alignment.

The station has a switch for all of this (the operator setting ``auto_align``, on unless someone switched it
off). Off, the worker aligns nothing by itself: a kept take is not queued, the scan at start is not made, and no
failed take is tried again. The alignment in hand when it is switched off is left to finish, since its copy is
published whole or not at all, and the takes still queued are dropped from the queue. A take an operator asks
for is still aligned. Switched on again, the same scan a start makes finds the takes kept meanwhile and queues
them, one at a time like any others, without a restart; a take that had failed before is left to its retries
and is not tried beyond their bound for the switch being flipped. The setting is read from its file at each
look, so the worker's copy of it is never older than one look.

What became of each take is read back from the folder of copies (alignment_state.py): the copy, the refusal
marker, and a record this worker writes there when an attempt fails for a cause that is not the take's. The
worker keeps no list of outcomes of its own; it only says which take it has in hand and which are queued.

The child copies an episode's labels into the aligned copy, so the worker holds the session's lock
(session_locks.py) for the whole alignment: a task correction of that session is refused meanwhile, and an
episode waiting its turn does not start while a correction is being written.
"""

from __future__ import annotations

import asyncio
import contextlib
import glob
import logging
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from egocap.recording.aligned_writer import episode_qualification, staging_prefix
from egocap.recording.capture_qc import QcDecision
from egocap.recording.episode_layout import MANIFEST_DIR, EpisodeManifest, manifest_path, read_manifest
from recording_service import Disposition, EpisodeResult

from . import alignment_state
from .alignment_state import ALIGNING, WAITING
from .session_locks import ALIGNER, SessionLocks, identity

logger = logging.getLogger("isaaccapture.egocap_web.auto_align")

#: The command-line aligner, run once per episode.
_ALIGN_TOOL = Path(__file__).resolve().parents[2] / "recording" / "tools" / "align_episode.py"
#: A staging directory untouched this long belongs to a run that is no longer going.
_STALE_STAGING_SECONDS = 24 * 3600
#: How soon the worker looks again when a correction holds the session it is about to align.
_LOCK_RETRY_SECONDS = 0.2
#: The most of the tool's summary line that goes into the log.
_MAX_SUMMARY_CHARS = 300


def _summary_line(stdout: bytes) -> str:
    """The last line the align tool printed, cut to a length a log line can carry; empty when it printed none.

    The tool ends with its one summary line. Anything a library printed before it, at whatever length, stays
    out of the backend's log.
    """
    lines = [line.strip() for line in stdout.decode(errors="replace").splitlines() if line.strip()]
    return lines[-1][:_MAX_SUMMARY_CHARS] if lines else ""


#: The longest one alignment may take, whatever the take: generous, since an alignment reads the take's
#: tracking, writes the aligned rows and links the videos, and encodes nothing. A child still running after
#: its limit is taken to hang, and is stopped so that the takes queued behind it are aligned.
ALIGN_TIME_LIMIT_SECONDS = 600.0
#: Added to that limit for each recorded second of the take, so that a long take is not cut short.
ALIGN_SECONDS_PER_RECORDED_SECOND = 2.0
#: How long a child that was told to stop is given to end before it is killed.
_TERMINATE_GRACE_SECONDS = 5.0
#: How often the worker looks for a failed take whose next try has come.
_RETRY_LOOK_SECONDS = 15.0
#: The tool's exit statuses that are not the take's fault, and the kind of failure each is filed as. Every
#: other status but 0 and 1 (a child that was killed or broke) is filed as a stopped aligner.
_FAILURE_KINDS = {2: alignment_state.RECORD_UNREADABLE, 3: alignment_state.NEWER_SOFTWARE}
#: The tool's exit status for a refusal: the same input is refused every time.
_REFUSED_STATUS = 1


class AlignAgainRefused(ValueError):
    """Why a take was not queued again, as a sentence for the operator: no path, and nothing a child said."""


class _NotAligned(RuntimeError):
    """An attempt that published no copy, with the reason for the log. ``kind`` is how a failure is filed in
    the take's failure record; None for a refusal, which has its marker instead and is not a failure."""

    def __init__(self, reason: str, kind: str | None) -> None:
        """``reason`` is what the child said, for the log only."""
        super().__init__(reason)
        self.kind = kind


@dataclass(frozen=True)
class _Job:
    """One kept episode to align: its recording session, its index there, and where it was kept."""

    session_id: str
    episode_index: int
    final: Path
    #: The take's recorded length, which its time limit grows with; not part of which take this is.
    duration_seconds: float = field(default=0.0, compare=False)

    @property
    def time_limit(self) -> float:
        """How long this take's alignment may run before it is taken to hang, in seconds. A record whose
        length is not a number gets the limit of a take of no length: it never shortens the limit."""
        length = self.duration_seconds if isinstance(self.duration_seconds, (int, float)) else 0.0
        return ALIGN_TIME_LIMIT_SECONDS + ALIGN_SECONDS_PER_RECORDED_SECOND * max(0.0, length)

    @property
    def aligned(self) -> Path:
        """Where this episode's aligned copy goes, beside its group."""
        return alignment_state.aligned_copy(self.final)

    @property
    def refused_marker(self) -> Path:
        """A hidden file in the aligned session recording that this episode was refused; deleting it retries."""
        return alignment_state.refused_marker(self.final)


def _record_order(record: Path) -> tuple[str, int, str]:
    """Where a take's record comes in the scan: its session's name, then its number; a name that holds no
    number sorts by itself after the session's numbered ones."""
    number = record.stem.removeprefix("episode_")
    return (record.parent.parent.name, int(number) if number.isdigit() else sys.maxsize, record.name)


def _staging_of(job: _Job, pid: int) -> list[Path]:
    """The staging directories the process ``pid`` made beside ``job``'s folder of copies: where the tool
    builds a copy before it publishes it by one rename. The tool names its staging after its own process, and
    the child is that process: ``nice`` replaces itself with the tool."""
    copies = job.aligned.parent
    # Escaped: a group's name is a name, and one with a bracket or a star in it is no pattern.
    return list(copies.parent.glob(f"{glob.escape(staging_prefix(copies.name))}{pid}-*"))


def _clear_staging(job: _Job, pid: int) -> None:
    """Remove the staging a stopped child left for ``job``, and no other run's: a tool run by hand, or by
    another backend, on another take of the same group builds its copy beside this one. The published copies
    and the recorded take are not touched: a staging directory lies beside the folder of copies, under a
    hidden name."""
    for left in _staging_of(job, pid):
        shutil.rmtree(left, ignore_errors=True)


class AutoAligner:
    """Aligns kept episodes one at a time on its own worker task."""

    def __init__(
        self,
        output_root: Path,
        index_source: str,
        locks: SessionLocks | None = None,
        enabled: Callable[[], bool] | None = None,
    ) -> None:
        """``output_root`` holds the recording sessions; ``index_source`` is the camera that sets the timeline;
        ``locks`` is shared with whatever else rewrites a session's labels (none does when it is omitted);
        ``enabled`` reads the station's switch for automatic alignment (always on when it is omitted). It may
        read a file: it is only ever called in a worker thread."""
        self._output_root = output_root
        self._index_source = index_source
        self._locks = locks if locks is not None else SessionLocks()
        # Unbounded: a job is three small fields, and the number waiting is the number of kept episodes.
        self._queue: asyncio.Queue[_Job] = asyncio.Queue()
        self._process: asyncio.subprocess.Process | None = None
        # False while the open session cannot be aligned; set once per session open.
        self._session_alignable = True
        # Where the takes that are queued or in hand lie, and the one in hand: what the worker alone knows of
        # a take's state. Everything else about a take is read from the folder of copies.
        self._queued: set[Path] = set()
        self._current: Path | None = None
        # The takes whose attempt failed in this run, to look at when their next try comes. Only where to
        # look: when a take is due, and how often it failed, is read from its record each time.
        self._failed: dict[Path, _Job] = {}
        # The takes an operator asked for that are queued or in hand: aligned even while the switch is off.
        # Kept by take and not on the queued job: asking for a take that is queued already must count, and a
        # later retry by the timer must not inherit it.
        self._asked: set[Path] = set()
        # The last kept take this run was told of, with its state as last read: the page shows it under the
        # take's outcome, and the event loop that sends it reads no file.
        self._last: tuple[str, Path, dict[str, Any]] | None = None
        # The station's switch, and its position as last read. On until the first read: the default.
        self._enabled = enabled
        self._on = True
        # One look at a time: a look reads the switch's last position, then scans in a thread, and two at
        # once (the timer's and one a change of the setting asks for) would both scan and queue the same takes.
        self._looking = asyncio.Lock()

    @property
    def on(self) -> bool:
        """Whether automatic alignment is switched on, as the worker last read the setting."""
        return self._on

    def _read_switch(self) -> bool:
        """The switch's position now. A setting that cannot be read leaves it where it was. May read a file."""
        if self._enabled is None:
            return True
        try:
            return bool(self._enabled())
        except Exception as exc:  # noqa: BLE001 - whatever the setting's file does
            logger.warning("the switch for time alignment could not be read: %s", type(exc).__name__)
            return self._on

    async def settings_changed(self) -> None:
        """Take up a change of the switch at once, instead of at the worker's next look. Never raises: the
        setting is saved by then, and the next look reads it again."""
        try:
            await self._look()
        except Exception as exc:  # noqa: BLE001 - the next look is made in a few seconds
            logger.warning("the change of the switch for time alignment was not taken up yet: %s", exc)

    async def _look(self) -> None:
        """Read the switch, and queue what is due for it: nothing while it is off; every take the start-up
        scan finds when it was just switched on; else the failed takes whose wait is over. Looks take turns,
        so the second of two sees what the first one read and queued."""
        async with self._looking:
            was = self._on
            self._on = await asyncio.to_thread(self._read_switch)
            if not self._on:
                # Nothing new starts: what waits is dropped, except a take an operator asked for.
                self._drop_queued()
                jobs: list[_Job] = []
            elif not was:
                logger.info("time alignment was switched on: looking for the takes kept meanwhile")
                jobs = await asyncio.to_thread(self._backlog)
            else:
                jobs = await asyncio.to_thread(self._due)
            for job in jobs:
                self._enqueue(job)
            if was != self._on and self._last is not None:
                await asyncio.to_thread(self._refresh_last, self._last[1])

    def _drop_queued(self) -> None:
        """Take out of the queue every take nobody asked for. The take in hand is not in the queue."""
        asked = []
        while not self._queue.empty():
            job = self._queue.get_nowait()
            self._queue.task_done()
            if job.final in self._asked:
                asked.append(job)
            else:
                self._queued.discard(job.final)
        for job in asked:
            self._queue.put_nowait(job)

    def note_video_sources(self, recorded: frozenset[str], qualified: frozenset[str]) -> None:
        """Note whether the session being opened can be aligned; if not, its episodes are not queued.

        It can when the index camera is among the cameras recorded with a sensor capture time and every recorded
        camera has one, since an episode with any other camera is refused whole.
        """
        alignable = self._index_source in qualified and recorded <= qualified
        if not alignable and self._session_alignable:
            logger.warning(
                "automatic time alignment is off: index source %r and every recorded camera need a sensor "
                "capture time (recorded: %s; with one: %s)",
                self._index_source,
                sorted(recorded),
                sorted(qualified),
            )
        self._session_alignable = alignable

    def submit(self, result: EpisodeResult) -> None:
        """Queue a finished take for alignment; anything other than a kept episode the checks did not mark bad
        is ignored. A quarantined take is not a kept one, so it never reaches the queue either, and a take of
        a practice batch or of a calibration tool is never queued."""
        if result.disposition is not Disposition.KEPT or result.final_path is None:
            return
        # Said without a look at the folder of copies: a take kept a moment ago has no copy, marker or record
        # of a failure yet.
        never = self._never_aligned(result)
        if never is not None:
            # Said first, also of a take the checks marked bad: it is why no copy would be made of the take
            # whatever the checks said, and what the day's report says of it (``manifest_alignment``).
            state = alignment_state.stated(alignment_state.NOT_NEEDED, never)
        elif result.qc_decision is QcDecision.FLAGGED_BAD:
            state = alignment_state.stated(alignment_state.NOT_NEEDED, alignment_state.MARKED_BAD)
        elif not self._session_alignable or self._evidence_says_no(result.final_path):
            state = alignment_state.stated(alignment_state.NOT_NEEDED, alignment_state.NO_TIMING_EVIDENCE)
        elif not self._on:
            # Left alone by the station's choice; switching alignment on again finds it.
            state = alignment_state.stated(alignment_state.SWITCHED_OFF, alignment_state.ALIGNMENT_OFF)
        else:
            state = alignment_state.stated(WAITING)
            self._enqueue(
                _Job(result.session_id, result.episode_index, result.final_path, result.duration_seconds)
            )
        self._last = (result.episode_id, result.final_path, state)

    def _evidence_says_no(self, final: Path) -> bool:
        """Whether a kept take's own timing evidence says it cannot be aligned: a source that took part has no
        qualified event time (a station with no tracking delay set, say). The scan at a start skips such a
        take by the same reading, so the take reads "not needed" whichever of the two met it; handed to the
        child it would be refused, and read as a fault. The session's cameras, noted when it opened, cannot
        say this: they know nothing of the tracking sources. Evidence that cannot be read says nothing here,
        and that take goes to the child, which files what it finds. Two small files are read."""
        return alignment_state.timing_evidence(final, self._index_source) is False

    def _never_aligned(self, result: EpisodeResult) -> str | None:
        """Why a kept take is never aligned by what it was recorded as (a practice take, a calibration take),
        from its own record; None for a take that is data. The record is asked and not the batch that is open
        now, which may be another than the one that recorded the take (a take recovered from an earlier
        session). One small file is read. A record that cannot be read says nothing here: the take goes on as
        any other, and the aligner's child, which reads the same record, files it as unreadable."""
        try:
            manifest = read_manifest(manifest_path(self._output_root / result.session_id, result.episode_index))
        except Exception:  # noqa: BLE001 - no record there, or one that cannot be read as a take's
            return None
        return alignment_state.never_aligned(manifest)

    def _enqueue(self, job: _Job) -> None:
        """Queue a take unless it is queued or in hand already: one take is never aligned twice at a time."""
        if job.final not in self._queued:
            self._queued.add(job.final)
            self._queue.put_nowait(job)

    def last_take_state(self, episode_id: str) -> dict[str, Any] | None:
        """The state of the last kept take this run was told of, when ``episode_id`` names it; else None.
        Read from memory: it is refreshed from the disk whenever the worker takes that take up or lets it go."""
        if self._last is None or self._last[0] != episode_id:
            return None
        return self._last[2]

    def describe(self, manifest: EpisodeManifest) -> dict[str, Any] | None:
        """The alignment state of the take a record describes, as the day's report lists it; None for a take
        with no finished data. Blocking file work, for a worker thread."""
        final = alignment_state.manifest_final(self._output_root, manifest)
        return alignment_state.manifest_alignment(
            self._output_root, manifest, self._index_source, self._busy(final), self._on
        )

    async def align_again(self, session_id: str, episode_index: int) -> dict[str, Any]:
        """Queue the take ``episode_index`` of the recording session ``session_id`` to be aligned again, and
        answer with its state as it then stands. Only for a take that failed, was refused, or was left alone
        while alignment is switched off: its refusal marker, or its count of failed attempts, is removed
        first, so the take starts over. It is aligned whatever the switch says, since someone asked for it.
        Raises ``AlignAgainRefused`` with a sentence for any other take. The recorded take is not touched."""
        job = await asyncio.to_thread(self._asked_again, session_id, episode_index)
        self._failed.pop(job.final, None)
        # Also when the take is queued already, for a retry: it is now one somebody asked for.
        self._asked.add(job.final)
        self._enqueue(job)
        await asyncio.to_thread(self._refresh_last, job.final)
        return alignment_state.stated(WAITING)

    def _asked_again(self, session_id: str, episode_index: int) -> _Job:
        """Check that "Align again" applies to a take and clear what holds it back; the job to queue.
        Blocking file work."""
        try:
            manifest = read_manifest(manifest_path(self._output_root / session_id, episode_index))
        except Exception:  # noqa: BLE001 - no record there, or one that cannot be read as a take's
            raise AlignAgainRefused(alignment_state.NO_SUCH_TAKE) from None
        # A record written for another session vouches for no take of this one.
        refusal = (
            alignment_state.NO_SUCH_TAKE
            if manifest.session_id != session_id
            else alignment_state.why_not_again(self.describe(manifest))
        )
        if refusal is not None:
            raise AlignAgainRefused(refusal)
        final = alignment_state.manifest_final(self._output_root, manifest)
        try:
            alignment_state.refused_marker(final).unlink(missing_ok=True)
        except OSError:
            raise AlignAgainRefused(alignment_state.MARKER_STAYS) from None
        alignment_state.clear_failure(final)
        return _Job(manifest.session_id, manifest.episode_index, final, manifest.duration_seconds)

    def _busy(self, final: Path) -> str | None:
        """What the worker is doing with the take at ``final``: aligning it, holding it queued, or nothing."""
        if final == self._current:
            return ALIGNING
        return WAITING if final in self._queued else None

    def _refresh_last(self, final: Path) -> None:
        """Read the last kept take's state again when ``final`` is that take. Blocking file work."""
        last = self._last
        # A take said to be not needed at its verdict (marked bad, practice, calibration, no timing evidence)
        # stays so: the worker never has it, and the switch does not change it.
        if last is not None and last[1] == final and last[2]["state"] != alignment_state.NOT_NEEDED:
            state = alignment_state.take_alignment(
                final, kept=True, index_source=self._index_source, busy=self._busy(final), on=self._on
            )
            self._last = (last[0], final, state)

    def scan(self) -> list[_Job]:
        """Every kept episode, in any session, that has no aligned copy and whose evidence allows one.

        Skips a take the capture checks marked bad, a take of a practice batch or of a calibration tool,
        episodes already refused (see ``_Job.refused_marker``), and an episode recorded without qualified timing
        evidence (an older recording, or a station with no tracking delay set), so history is not retried at
        every start. Also removes staging
        directories left by a run that was killed long ago. Blocking file work.
        """
        jobs: list[_Job] = []
        groups: set[Path] = set()
        records = self._output_root.glob(f"*/{MANIFEST_DIR}/episode_*.json")
        # By session, then by the take's number as a number: the names are not padded, and take 10 was not
        # kept before take 2.
        for path in sorted(records, key=_record_order):
            try:
                manifest = read_manifest(path)
                final = alignment_state.manifest_final(self._output_root, manifest)
                job = _Job(manifest.session_id, manifest.episode_index, final, manifest.duration_seconds)
                groups.add(final.parent)
                eligible = (
                    alignment_state.kept_for_alignment(manifest)
                    # A copy is a directory, as the state reads it: anything else lying there is none.
                    and not job.aligned.is_dir()
                    and not job.refused_marker.exists()
                    and all(
                        episode_qualification(
                            final.parent, int(final.name.removeprefix("episode_")), self._index_source
                        ).values()
                    )
                )
            except Exception:  # noqa: BLE001, S112 - an unreadable record is simply not eligible
                continue
            if eligible:
                jobs.append(job)
        for group in groups:
            # Escaped, so that a group's name with a bracket or a star in it finds its own and no other's.
            for stale in group.parent.glob(f"{glob.escape(staging_prefix(f'{group.name}_aligned'))}*"):
                with contextlib.suppress(OSError):
                    if time.time() - stale.stat().st_mtime > _STALE_STAGING_SECONDS:
                        shutil.rmtree(stale, ignore_errors=True)
        return jobs

    async def run(self) -> None:
        """Re-queue unfinished work, then align queued episodes, and try failed ones again when they are due,
        until cancelled; failures never stop the worker."""
        self._on = await asyncio.to_thread(self._read_switch)
        try:
            # Not while the station has alignment switched off: switching it on makes this scan then.
            for job in await asyncio.to_thread(self.scan) if self._on else ():
                self._enqueue(job)
        except Exception as exc:  # noqa: BLE001 - recovery is best effort; live episodes are still aligned
            logger.warning("time-alignment recovery failed: %s", exc)
        # The retries end with this task, and this task ends only once the alignment in hand has been stopped:
        # a shutdown that cancels it must find no child left when the cancellation returns.
        retries = asyncio.create_task(self._retry_when_due())
        try:
            await self._work()
        finally:
            retries.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await retries

    async def _retry_when_due(self) -> None:
        """Look every few seconds, for as long as the worker runs: at the switch, and for each failed take
        whose wait is over."""
        while True:
            await asyncio.sleep(_RETRY_LOOK_SECONDS)
            try:
                await self._look()
            except Exception as exc:  # noqa: BLE001 - a look that failed is made again at the next one
                logger.warning("the failed alignments could not be looked at: %s", type(exc).__name__)

    def _backlog(self) -> list[_Job]:
        """What switching alignment on queues: the takes without a copy that nothing has tried, in the
        scan's order, and the failed ones whose next try has come. A take with failed attempts is handed to
        the retries and not tried at once, so that flipping the switch never tries a take beyond its bound,
        nor one whose failure waiting does not mend. Blocking file work."""
        untried = []
        for job in self.scan():
            if alignment_state.read_failure(job.final) is None:
                untried.append(job)
            else:
                self._failed.setdefault(job.final, job)
        return untried + self._due()

    def _due(self) -> list[_Job]:
        """The takes that failed in this run and whose next try has come. A take that has a copy or a refusal
        by now is no longer looked at; one that used up its attempts stays listed and is never due. Blocking
        file work."""
        due = []
        now = time.time()
        for final, job in list(self._failed.items()):
            if final in self._queued:
                continue
            if job.aligned.is_dir() or job.refused_marker.exists():
                self._failed.pop(final, None)
                continue
            failure = alignment_state.read_failure(final)
            # No record: someone removed it by hand, which asks for the take as "Align again" does.
            again = now if failure is None else alignment_state.next_try(failure)
            if again is not None and again <= now:
                due.append(job)
        return due

    async def _work(self) -> None:
        """Align queued episodes, one at a time, in the order they were queued."""
        while True:
            job = await self._queue.get()
            self._current = job.final
            try:
                await self._attempt(job)
            finally:
                # Whatever ended the attempt, a shutdown included: the take is in nobody's hand any more.
                self._current = None
                self._queued.discard(job.final)
                # The request is spent with the attempt: a retry of it is the timer's, and stands down when off.
                self._asked.discard(job.final)
                self._queue.task_done()
            await self._settled(job)

    async def _attempt(self, job: _Job) -> None:
        """Align one queued episode and file what became of the attempt; a failure never ends the worker."""
        try:
            await asyncio.to_thread(self._refresh_last, job.final)
            await self._align_holding(job)
            # A copy ends the count of failed attempts, as a refusal does.
            self._failed.pop(job.final, None)
            await asyncio.to_thread(alignment_state.clear_failure, job.final)
        except Exception as exc:  # noqa: BLE001 - one episode's failure must not end the worker
            logger.warning("%s episode %d was not time-aligned: %s", job.session_id, job.episode_index, exc)
            await self._file(job, exc)

    async def _file(self, job: _Job, exc: Exception) -> None:
        """Record a failed attempt beside the take's copies, so that its state outlasts this run. A refusal
        has its marker and is not a failure; an attempt that never reached the child is one."""
        refused = isinstance(exc, _NotAligned) and exc.kind is None
        kind = exc.kind if isinstance(exc, _NotAligned) else alignment_state.NOT_STARTED
        try:
            if refused:
                self._failed.pop(job.final, None)
                await asyncio.to_thread(alignment_state.clear_failure, job.final)
            else:
                await asyncio.to_thread(alignment_state.note_failure, job.final, kind)
                # Listed only once its record is written: the record is what bounds the tries.
                self._failed[job.final] = job
        except OSError as failure:
            # The take is left as it is: with no record it reads as waiting, and the next start takes it.
            # It is not tried again in this run, since nothing would count the tries.
            self._failed.pop(job.final, None)
            logger.warning(
                "%s episode %d: the failed alignment could not be recorded: %s",
                job.session_id,
                job.episode_index,
                type(failure).__name__,
            )

    async def _settled(self, job: _Job) -> None:
        """After an attempt: show the last kept take as the disk now has it. Never ends the worker."""
        try:
            await asyncio.to_thread(self._refresh_last, job.final)
        except Exception as exc:  # noqa: BLE001 - the page's copy of one take's state is not worth the worker
            logger.warning("the last take's alignment state could not be read: %s", type(exc).__name__)

    async def _align_holding(self, job: _Job) -> None:
        """Align one episode while holding its session's lock, so its labels cannot change under the copy."""

        def located() -> tuple[Path, tuple[int, int] | Path]:
            """The episode's group and what its lock is kept under: both ask the filesystem."""
            group = job.final.parent.resolve()
            return group, identity(group)

        # Off the event loop, and once: each try at the lock below then only looks at the registry.
        group, key = await asyncio.to_thread(located)
        # A correction is brief; waiting here, not in a thread, keeps a shutdown able to cancel the wait.
        while self._locks.acquire(group, ALIGNER, key=key) is not None:
            await asyncio.sleep(_LOCK_RETRY_SECONDS)
        try:
            await self._align(job)
        finally:
            self._locks.release(group)

    async def close(self, task: asyncio.Task[None], timeout: float) -> None:
        """Let the queued episodes finish for up to ``timeout`` seconds, then stop the worker ``task``.

        Call after the recorder has closed, so the last kept episode is already queued. An alignment still running
        at the deadline is killed; it publishes only by one rename, so nothing partial appears, and the episode is
        picked up again at the next start.
        """
        try:
            await asyncio.wait_for(self._queue.join(), timeout)
        except asyncio.TimeoutError:
            logger.warning("time alignment still has queued episodes at shutdown; they are retried at next start")
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            _ = await task

    @staticmethod
    async def _stop(process: asyncio.subprocess.Process) -> None:
        """End a child that ran past its limit: ask it to stop, give it a moment, then kill it. Returns only
        once the child is gone, whatever interrupts the wait: no process is ever left behind."""
        try:
            # A child that ended in this very moment has nothing to be told.
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            await asyncio.wait_for(process.wait(), _TERMINATE_GRACE_SECONDS)
        except asyncio.TimeoutError:
            pass
        finally:
            # Still there: it ignored the request, or a shutdown cut the wait short.
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()

    async def _align(self, job: _Job) -> None:
        """Align one kept episode in a child process; raises with the reason when it is refused or fails."""
        # A copy is a directory. Anything else at its place is left to the tool, which refuses it and says so.
        if job.aligned.is_dir():
            return
        # The manifest stays in the recording session; a routed episode sits elsewhere, under its slot.
        command = [
            "nice",
            "-n",
            "10",
            sys.executable,
            str(_ALIGN_TOOL),
            str(job.final.parent),
            "--episode",
            str(int(job.final.name.removeprefix("episode_"))),
            "--index-source",
            self._index_source,
            "--manifest-session",
            str(self._output_root / job.session_id),
            "--manifest-episode",
            str(job.episode_index),
        ]
        # Worked out before there is a child: whatever fails from here on has no process to leave behind.
        limit = job.time_limit
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        self._process = process
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), limit)
        except asyncio.TimeoutError:
            # A child that hangs would hold every take queued behind it. It is stopped, what it had built
            # is cleared, and the take is filed as failed, to be tried again like any other failure.
            await self._stop(process)
            await asyncio.to_thread(_clear_staging, job, process.pid)
            raise _NotAligned(
                f"the aligner was stopped after its limit of {limit:.0f} s", alignment_state.TOOK_TOO_LONG
            ) from None
        except asyncio.CancelledError:
            # Cancelled at shutdown: stop the child rather than leave it running past the recorder. A child
            # that ended in this very moment has nothing to kill, and saying so must not take the place of
            # the cancellation: the worker would go back to its queue and whoever stops it would wait for ever.
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            raise
        finally:
            self._process = None
        reason = stderr.decode(errors="replace").strip()
        if process.returncode == _REFUSED_STATUS:
            # Exit 1 is a refusal, which is the same every time, so remember it instead of retrying at every start;
            # any other failure stays retryable: an unreadable manifest, a killed child, and a session file
            # written in a layout newer than this software reads (the tool's status 3), which the take is
            # aligned from once the software is updated.
            job.refused_marker.parent.mkdir(parents=True, exist_ok=True)
            job.refused_marker.write_text(reason + "\n", encoding="utf-8")
        if process.returncode != 0:
            refused = process.returncode == _REFUSED_STATUS
            kind = None if refused else _FAILURE_KINDS.get(process.returncode, alignment_state.STOPPED)
            raise _NotAligned(reason or f"aligner exited with status {process.returncode}", kind)
        # The tool's one line says how many frames were kept and what camera lag was taken off: nothing else
        # in this log would show a take that was aligned without the lag.
        said = _summary_line(stdout)
        logger.info(
            "%s episode %d was time-aligned%s", job.session_id, job.episode_index, f" ({said})" if said else ""
        )
