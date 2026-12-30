# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Owns the real ``RecordingService`` instance for this backend process:
one immutable committed/next-task context, at most one in-flight lifecycle
operation, a per-take recording ingress, and a small coordinator-owned
session status layered on top of the service's own real phase -- see
``recording/recording_service/README.md`` for the service's own lifecycle
contract.

This is NOT a second recording state machine: ``snapshot()`` always
derives from the real ``RecordingService.snapshot()`` plus this
coordinator's own "what operation, if any, is currently in flight" fact.
The frontend's own interaction FSM (idle/starting/recording/...) is
untouched; this module's job is to tell it the truth about what actually
happened.

A damaged take must NEVER report as a normal successful save, and its
data must NEVER be silently deleted either: if the per-take
``RecordingIngress`` ever actually fails (queue overflow, a FULL-retry
deadline, a conversion/submission exception) -- whether that is
discovered at stop time or happens mid-RECORDING -- this coordinator
settles that episode via the service's own ``interrupt_episode``, which
RETAINS the partial output and marks it recovery-required with the real
cause, exactly like a write failure the service detects itself. This is
deliberately never ``discard_episode`` (which deletes the take's data) --
storage/retention is the service's responsibility; this module's job is
only to report the real ingress-level cause honestly. A mid-recording
failure is settled as soon as possible via the ingress's own
``on_failure`` callback, which records the intent on retained coordinator
state (``_pending_interruption``) rather than a fire-and-forget task --
whichever operation next actually completes (including shutdown) is
guaranteed to be the thing that settles it, even if something unrelated
(e.g. a concurrent ``recover_episode``) was holding admission at the
moment of failure.

Every mutating operation's real work runs in an OWNED ``asyncio.Task``
(``_run_operation``), shielded from the calling coroutine's own
cancellation: a browser disconnect cancelling a WebSocket handler task
must not abandon real, possibly-shielded service work mid-flight (writer
startup, drain, a QC pass) -- the operation keeps running and this
coordinator keeps correctly tracking it regardless of whether anyone is
still awaiting the result. ``close()`` registers its own closing intent
synchronously (blocking further admission immediately), then joins
whatever operation is already in flight under one overall deadline, so
shutdown can always actually settle in-progress work rather than either
racing it or waiting forever.

A take left pending (interrupted, or stopped part-way through its checks) is resolved from the page with
``recover_episode`` or ``discard_pending``. One left by the session open for recording is resolved by the open
service, which then returns to idle. One left by an earlier session (the usual case after a restart, or after New
batch) is listed from its manifest by ``refresh_pending`` and resolved by a second service opened on that
session for the one step and closed again, inside one owned operation. Either way only the recording service
finishes, removes or discards anything: this module deletes nothing.

The same list holds a take of the open session that the integrity check rejected, for as long as its data is on
disk (it blocks nothing and can only be discarded), and a record found in a session directory it was not written
for, which no command acts on. Reading the list never fails an operation: a read that cannot be done keeps the
last list, and what a resolution did is always reported.

A session some recorder has open is never listed and never acted on. Its lock says so where the lock reaches;
everywhere else its beat does (see ``recording_service.OutputScan``): this module looks at a session twice, a
few seconds apart, before it lists a take of it, and looks once more before it reopens the session for a command.
A correction of a closed session's labels asks the same looks through ``hold_closed_session``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections.abc import Awaitable, Callable, Collection, Coroutine, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from capture_server.client import CaptureFrame
from egocap_web.livekit_recording import tracking_event_time
from egocap_web.recording_adapter import (
    RecordingIngress,
    TrackingSkipLog,
    convert_raw_item,
    mock_tracking_sources,
    validate_tracking_descriptor,
)
from recording_service import (
    CloseResult,
    Disposition,
    EpisodeInfo,
    EpisodeResult,
    OutputScan,
    PendingEpisode,
    RecordingPhase,
    ServiceConfig,
    StateError,
    storage_problem,
)

if TYPE_CHECKING:
    from egocap_web.livekit_recording import LiveKitRecordingSource
from recording_service import RecordingService as _RecordingService
from recording_service import RecordingSnapshot as ServiceSnapshot
from recording_service.recorder import EpisodeFormat
from recording_service.stage_clock import StageClock

_T = TypeVar("_T")

logger = logging.getLogger("isaaccapture.egocap.recording_session")


def _episode_format(inputs_for: Callable[[Any], Any] | None = None) -> EpisodeFormat | None:
    """A new episode-format instance of the startup choice; None is native.

    One per recording service: the format holds the inputs of the take being admitted, so services must not
    share one and an interleaved recovery scan cannot hand a take another's calibration read.
    """
    from egocap_web.operator_settings import EPISODE_WRITER_ENV

    if os.environ.get(EPISODE_WRITER_ENV, "egocap") != "human1m":
        return None
    from recording_service.human1m_recorder import Human1MFormat

    return Human1MFormat(inputs_for=inputs_for)


#: Overall bound on close()'s own settlement work (joining an in-flight
#: operation, draining the current ingress, closing the service) --
#: deliberately distinct from ServiceConfig.close_deadline_seconds (the
#: service's own internal bound for its close()), since this wraps that
#: call plus this coordinator's own additional settlement steps.
_CLOSE_DEADLINE_SECONDS = 35.0
#: A start, or a stop, that takes longer than this is logged as a warning with its stages: what an operator waits
#: for at the press, and before the next take. A stop's own stages are in the recording service's line.
_SLOW_START_SECONDS = 0.3
_SLOW_STOP_SECONDS = 1.0


class SessionStatus(Enum):
    """Coordinator-owned session lifecycle, layered on top of the
    service's own ``RecordingPhase`` -- distinct because "opening"/
    "closing" describe work this coordinator's own
    ``open()``/``close()`` calls are doing, not a phase the
    service itself reports."""

    CLOSED = "closed"
    OPENING = "opening"
    OPEN = "open"
    CLOSING = "closing"
    FAILED = "failed"


class OperationKind(Enum):
    """The one lifecycle operation that may be in flight at a time."""

    OPENING = "opening"
    STARTING = "starting"
    STOPPING = "stopping"
    DISCARDING = "discarding"
    RECOVERING = "recovering"
    DISCARDING_PENDING = "discarding_pending"
    CLOSING = "closing"
    NEW_BATCH = "new_batch"


class CoordinatorBusyError(Exception):
    """Raised when a caller tries to start an operation while a
    conflicting one is already in flight, or when a precondition (open
    session, idle phase, matching episode identity, ...) isn't met. The
    caller translates this into the existing business-rejection reply,
    never a protocol error -- this is an ordinary, expected outcome, not
    a bug."""


class TakeHeld(CoordinatorBusyError):
    """A take refused before anything was opened, in a sentence that is already written for the operator:
    the readiness check's reason, which the recording snapshot publishes too, or what the operator's gate
    said. A caller that words refusals for the page shows this one as it is."""


@dataclass(frozen=True)
class TaskContext:
    """The committed next-task context, validated/stored outside
    RECORDING; frozen into a take's own record at start. Deliberately
    narrow for this stage -- only what the existing inline task edit
    already provides: no task-catalog/mode fields yet, and nothing here
    waits for that to exist."""

    task_text: str
    operator: str = ""
    task_details: str = ""
    #: Set only on the copy frozen for one take, like the operator: that take is not judged by the capture
    #: checks. The committed context never holds it, so it cannot carry over to the next take.
    exempt_from_capture_checks: bool = False


#: Why a command for a listed take is refused before any service is asked. Written for the operator.
MISPLACED_TAKE = (
    "This take's record was written for another session: its folder was copied or renamed by hand. "
    "Nothing was changed."
)
REJECTED_TAKE_NOT_RECOVERABLE = (
    "This take failed its integrity check and cannot be recovered. It can only be discarded."
)
RECORDING_IN_THE_WAY = "finish or discard the take being recorded first"
#: Why a waiting take is not recovered or discarded yet: the session's earlier takes are being given their places.
TAKES_BEING_CHECKED = "takes of this session are still being checked"
#: Said of a take whose checks ended without an answer: nothing judged it, and it is on disk as it was sealed.
NO_VERDICT = "the take's checks ended without a verdict; it is on disk as it was sealed"
SESSION_OPEN_ELSEWHERE = "That take's session is open in another recorder."
#: How often video frames drive the readiness check; a source goes stale over seconds.
_VIDEO_READINESS_INTERVAL_S = 0.25
SESSION_GONE = "This take's session is no longer in the recordings folder. Nothing was changed."
#: Why Record is refused while the recorder's own sign that its session is open has stopped being written (see
#: ``SessionLock``): a take recorded now could look left behind to another machine that shares the recordings.
SESSION_BEAT_STOPPED = (
    "The recorder has not been able to write to the recordings folder for a few seconds. "
    "Check the recordings disk; if this stays, finish any take in progress and restart the backend."
)


@dataclass(frozen=True)
class PendingTake:
    """A take that waits for the operator. ``current`` is True for an unresolved take of the session open for
    recording, which blocks the next take until it is resolved; any other blocks nothing. ``cameras_known`` is
    False when the take was last looked at while no camera had been accepted, so that whether its settings match
    could not be told."""

    episode: PendingEpisode
    current: bool
    cameras_known: bool = True


@dataclass(frozen=True)
class _IngressRetirement:
    """The real outcome of one ``_retire_current_ingress`` attempt --
    ``settled`` is the load-bearing fact: an unsettled (still genuinely
    in-flight) ingress is NOT the same thing as a settled-but-damaged one,
    and callers must never conflate the two. ``failure``, if set, is a
    real diagnostic either way (the cause of non-settlement, or a data
    error discovered once settlement completed)."""

    settled: bool
    failure: str | None


@dataclass(frozen=True)
class CoordinatorSnapshot:
    """Everything the recording-command layer needs to publish an
    observation: the service's own real facts (``None`` before the first
    successful open), plus what operation (if any) this coordinator
    currently owns and the committed next-task context."""

    status: SessionStatus
    service: ServiceSnapshot | None
    active_operation: OperationKind | None
    context: TaskContext
    issue: str | None = None


#: Returns (ready, reason-if-not) from real, backend-local capture facts --
#: injected rather than owned here, since this coordinator must not import
#: CaptureStatusMonitor/CaptureClient: the backend holds one capture
#: connection at a time, kept by the monitor, and this coordinator
#: must not open a second one. REQUIRED (no default): an always-ready fallback
#: is a genuinely dangerous production default, not a convenience worth
#: keeping -- callers (including tests) must supply a real decision.
ReadinessCheck = Callable[[], tuple[bool, str | None]]

_logger = logging.getLogger(__name__)


#: Where a station notes that the batch being recorded is a practice batch, under the recording output: a
#: backend that starts again finds it and goes on in practice.
PRACTICE_MARKER = Path(".egocap") / "practice-batch"


#: What a batch is refused with when its kind cannot be noted on disk. The command's handler knows both by
#: their first words and says them to the operator in sentences of its own.
PRACTICE_NOT_NOTED = "practice batch could not be noted"
PRACTICE_NOT_CLEARED = "practice batch's note could not be removed"


def _practice_was_left(marker: Path | None) -> bool:
    """Whether the run before this one was recording a practice batch, by the marker it left.

    A marker that cannot be looked at is taken for one that is there: a station that cannot tell goes on in
    practice, where nothing leaves it, and the page says so until the operator ends practice. Where the
    marker's folder is not a folder there can be no marker, and no practice batch could have been started.
    """
    if marker is None:
        return False
    try:
        os.lstat(marker)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        logger.warning("whether the last batch was a practice batch could not be read (%s)", type(exc).__name__)
    return True


def _write_marker(marker: Path) -> None:
    """Put the marker in place whole and on the disk: written beside it, synced, renamed over it, and the
    folder synced, so that a power cut leaves either no marker or a complete one."""
    marker.parent.mkdir(parents=True, exist_ok=True)
    beside = marker.with_name(f"{marker.name}.writing")
    try:
        with open(beside, "w", encoding="utf-8") as handle:
            handle.write("practice\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(beside, marker)
    except OSError:
        # Nothing half-written is left beside a marker that could not be put in place.
        with contextlib.suppress(OSError):
            beside.unlink()
        raise
    folder = os.open(marker.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def _note_practice(marker: Path | None, practice: bool) -> bool:
    """Leave the marker for a practice batch, or take it away for a real one; returns whether the disk now
    says what was asked. Never raises: what failed is logged by its kind, and the caller refuses the batch,
    so that what the page shows and what a restart would find never differ."""
    if marker is None:
        return True
    try:
        if practice:
            _write_marker(marker)
        else:
            marker.unlink(missing_ok=True)
    except NotADirectoryError:
        # The marker's folder is not a folder: no marker can be there, which is what a real batch asks for.
        return not practice
    except OSError as exc:
        logger.warning(
            "the note of a %s batch could not be kept (%s)", "practice" if practice else "real", type(exc).__name__
        )
        return False
    return True


class RecordingSessionCoordinator:
    """Owns one ``RecordingService`` instance for this backend process's
    lifetime (one slot, ``self._service`` -- a close that fails to
    release keeps the SAME reference rather than tracking a second
    "unreleased" slot, so ownership is never ambiguous: a non-``None``
    ``self._service`` always means "this is the one instance that still
    needs releasing," whether or not it is currently healthy)."""

    def __init__(
        self,
        config_factory: Callable[[], ServiceConfig],
        *,
        queue_capacity: int,
        queue_bytes: int | Callable[[], int] | None = None,
        readiness_check: ReadinessCheck,
        initial_context: TaskContext | None = None,
        livekit_source: LiveKitRecordingSource | None = None,
        tracking_latency: dict[str, float] | None = None,
        scan_config_factory: Callable[[], ServiceConfig] | None = None,
        station_names: Callable[[], Collection[str]] | None = None,
        watch_seconds: float | None = None,
        capture_facts: Callable[[], dict[str, Any] | None] | None = None,
        practice_marker: Path | None = None,
        network_gate: Callable[[], str | None] | None = None,
        manus_plugin: bool = False,
        human1m_inputs: Callable[[Any], Any] | None = None,
    ) -> None:
        self._config_factory = config_factory
        # Reads one take's Human-1M inputs at admission; each recording service gets its own format around it.
        self._human1m_inputs = human1m_inputs
        # Sensor fields must match the declaration frozen for this recording session.
        self._manus_plugin = manus_plugin
        # The file that says, across a restart of the backend, that the batch being recorded is a practice
        # batch. Without it (a test, a tool) a coordinator starts with a real batch and notes nothing.
        self._practice_marker = practice_marker
        # Reads the capture session's own facts when a take stops; injected because this coordinator must not
        # import the capture client.
        self._capture_facts = capture_facts
        # Why CaptureServer's camera delivery check does not allow a take, or None. Asked at admission and again
        # after storage opens, because the verdict can change while storage opens; never during a take.
        self._network_gate = network_gate
        # Every name the station in use has had, so that what it left under an earlier name is still listed.
        # It may read files, so it is asked in the worker thread that reads the output. Without it the scanning
        # configuration's own station name is the only one.
        self._station_names = station_names
        # The same configuration without the side effects of opening a session for recording: it is built to
        # look at, and to resolve, takes earlier sessions left pending. Defaults to the recording one.
        self._scan_config_factory = scan_config_factory if scan_config_factory is not None else config_factory
        #: Pending takes of sessions other than the open one, as last read from their manifests; None until the
        #: first read, which is the one that finds what a previous run of the backend left behind.
        self._earlier_pending: tuple[PendingEpisode, ...] | None = None
        #: Whether that read was made with a camera accepted: without one no take's settings can be compared.
        self._earlier_cameras_known = True
        # What earlier reads learned, so that reading again opens only the sessions that can still change, and
        # the looks at each session's beat that tell an open session from one left behind. ``watch_seconds`` is
        # how far apart two looks must be; the default spans the recorder's one-second beat.
        self._output_scan = OutputScan() if watch_seconds is None else OutputScan(watch_seconds=watch_seconds)
        # The one read that follows a read which saw a session for the first time, a watch time later.
        self._second_look: asyncio.Task[None] | None = None
        # The reads an owned operation asked for and did not wait for; held so they are not collected mid-run.
        self._asked_reads: set[asyncio.Task[None]] = set()
        # The kind of failure of the last read that could not be done, so that a read repeated every few
        # seconds reports a standing problem once.
        self._scan_failure: str | None = None
        # One read at a time, so a read that started earlier can never overwrite the result of a later one.
        self._scan_lock = asyncio.Lock()
        # Optional LiveKit video for each take: ready before the take is admitted (the application's source
        # stands in the room between takes), fed from the press, its feed ended as the ingress is closed.
        self._livekit_source = livekit_source
        # The station's estimated delay per tracking source, applied to every take's tracking times.
        self._tracking_latency = dict(tracking_latency or {})
        # Times the start or the stop under way and its stages, for the line logged when it ends.
        self._clock = StageClock()
        # The leave of the video room begun when the last take was cut, until it has ended.
        self._room_leave: asyncio.Task[None] | None = None
        #: The clock-mapping evidence of the take in progress, gathered when its video source stops.
        self._timing_evidence: dict[str, Any] | None = None
        # Generated sources of the take in progress; see _start_episode.
        self._take_video_mock: frozenset[str] = frozenset()
        self._take_tracking_mock: frozenset[str] | None = None
        self._take_tracking_description: Any = None
        #: Per-stage counters of the take in progress (receiver loss, ingress queue), gathered when it stops.
        self._pipeline_evidence: dict[str, Any] | None = None
        # Hand ticks the take's conversion omitted on purpose; fresh for every take.
        self._skip_log = TrackingSkipLog()
        self._queue_capacity = queue_capacity
        self._queue_bytes = queue_bytes
        self._readiness_check = readiness_check
        self._service: _RecordingService | None = None
        self._status = SessionStatus.CLOSED
        self._operation: OperationKind | None = None
        self._operation_task: asyncio.Task[Any] | None = None
        # One task per take answered CHECKING, kept until that take's verdict has been published.
        self._verdict_tasks: set[asyncio.Task[None]] = set()
        # A configured deployment station YAML seeds this before the first snapshot can ever be
        # published (see app.py's lifespan) -- None (the untouched default) preserves today's
        # empty-task development start.
        self._context = initial_context if initial_context is not None else TaskContext(task_text="")
        # Scoped to exactly one take -- see RecordingIngress's own
        # docstring for why a new take always gets a new instance.
        self._current_ingress: RecordingIngress | None = None
        self._last_issue: str | None = None
        # Per-attempt descriptor-compatibility check (see on_capture_frame),
        # reset whenever a fresh RecordingService instance is opened.
        self._tracking_descriptor_checked = False
        self._tracking_supported = False
        self._last_video_readiness_check = 0.0
        # The descriptor that was checked last. A recording session can outlive the capture session it began
        # with (capture is restarted for another glove pair check, or after it stopped), and each capture
        # session brings a descriptor of its own.
        self._checked_descriptor: Any = None
        # Registered synchronously at the top of close(), before any await
        # -- blocks further admission (open/set_task/start/.../new_batch)
        # immediately, and lets a second concurrent close() call join the
        # first rather than racing it.
        self._closing = False
        self._close_task: asyncio.Task[CloseResult] | None = None
        self._final_close = False
        # A recorded ingress-failure intent not yet settled -- set
        # synchronously by _schedule_failure_settlement (the ingress's own
        # on_failure callback), retried from _run_operation's own done
        # callback after EVERY operation completes and as an explicit
        # backstop in close() -- never a single fire-and-forget attempt.
        self._pending_interruption: tuple[str, str] | None = None
        self._settle_tasks: set[asyncio.Task[None]] = set()
        self._service_for_pending_interruption: _RecordingService | None = None
        # Public, settable hooks -- invoked synchronously, INSIDE the same
        # retained/shielded operation task this coordinator already owns
        # (never a second, independently-created task), right after the
        # real underlying event actually happens. This is how a caller
        # (RecordingContext) ties its own wire-protocol projection update
        # to the SAME task that survives a disconnecting requester's own
        # cancellation -- covering both a user-initiated command AND the
        # automatic mid-recording interruption path through one mechanism,
        # since both already run through _run_operation/these same impl
        # methods. None (the default) means no one is listening yet.
        #: Called as a take is about to start, so that work which would compete with the take for the
        #: processor can stand aside first: before ``before_take``, the one thing a start waits for that can
        #: take a while, and otherwise before the recorder opens anything. For every take, a calibration
        #: tool's too. A take that is refused or held after ``before_take`` was announced all the same;
        #: ``take_asked_for`` says when its start has been answered. A start refused before anything was
        #: waited for is not announced.
        self.on_episode_starting: Callable[[], None] | None = None
        # The starts that were asked for and have not been answered yet.
        self._takes_asked = 0
        #: Called when a take's data begins: where the take was asked for. A take announced here that then
        #: does not start is followed by ``on_episode_not_started``.
        self.on_episode_started: Callable[[], None] | None = None
        #: Called when a take announced by ``on_episode_started`` did not start after all, and holds nothing.
        self.on_episode_not_started: Callable[[], None] | None = None
        #: Called at the instant a take stops taking data, before it is drained and finished.
        self.on_episode_ending: Callable[[], None] | None = None
        #: Called when a stop or a discard that ``on_episode_ending`` announced is refused: the take is still the
        #: recorder's, nothing is ending it, and the command can be sent again.
        self.on_episode_not_ended: Callable[[], None] | None = None
        self.on_episode_result: Callable[[EpisodeResult], None] | None = None
        #: Called with each episode finalized as kept, including one recovered after an interruption.
        self.on_episode_kept: Callable[[EpisodeResult], None] | None = None
        #: File work a new session rests on, done in a worker thread before the session's configuration is read
        #: on the event loop. It must not raise; what it finds is its owner's to report.
        self.before_session_opens: Callable[[], Any] | None = None
        self.on_batch_rotated: Callable[[], None] | None = None
        #: Whether the batch being recorded is a practice batch: every take started in it is marked as
        #: practice in its own record and never uploaded. Set only as a batch starts (``new_batch``), so one
        #: recording session holds takes of one kind. A backend that starts goes on as the run before it
        #: left off: a restart in the middle of a rehearsal must not turn what follows into data.
        self._practice = _practice_was_left(practice_marker)
        #: Awaited when a take is asked for, with the take's operator and the tracking devices the take
        #: records with (None for all of them), before anything about the take is checked: what belongs to
        #: that operator is brought in line then (the glove service looks the operator's calibration files up
        #: and has capture load them, for a take that records with the gloves). Only a take asked for does
        #: this; no other command says who the operator in use is. Every wait in it is bounded and it never
        #: raises: what it could not do, ``operator_gate`` says next.
        self.before_take: Callable[[str, Collection[str] | None], Awaitable[None]] | None = None
        #: Asked as a take is admitted, with the same two: why what belongs to that operator is not in place
        #: (the operator's glove calibration, loaded by capture), or None. Every take passes here, the
        #: calibration tools' own too; what a take does not record with holds it only where the session it
        #: is recorded into is concerned. It answers from memory, on the event loop.
        self.operator_gate: Callable[[str, Collection[str] | None], str | None] | None = None

    @property
    def status(self) -> SessionStatus:
        return self._status

    # --- operation admission -------------------------------------------------

    async def _run_operation(self, kind: OperationKind, make_coro: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
        """Registers ``kind`` as the one in-flight operation (a plain
        synchronous check -- so two callers can never both pass it, since
        nothing can interleave between the check and the registration on
        a single-threaded event loop), then runs the real work in an
        OWNED task, shielded from this caller's own cancellation. If the
        calling coroutine is itself cancelled (e.g. a browser disconnect),
        ``asyncio.shield`` re-raises that cancellation to the caller
        WITHOUT cancelling the owned task -- the real operation keeps
        running in the background and still correctly clears
        ``self._operation``/``self._operation_task`` once it actually
        finishes, via the done callback below, regardless of whether
        anyone is still awaiting it. If nobody ends up awaiting the task
        again (the caller already detached via cancellation) and it later
        raises a real exception, that exception is still surfaced into
        ``self._last_issue`` rather than only ever reaching an
        "exception was never retrieved" asyncio log line."""
        if self._closing:
            raise CoordinatorBusyError("recording session is closing")
        if self._operation is not None:
            raise CoordinatorBusyError(f"{self._operation.value} already in progress")
        self._operation = kind
        task: asyncio.Task[_T] = asyncio.create_task(self._until_room_left(make_coro()))
        self._operation_task = task

        def _on_done(t: asyncio.Task[_T]) -> None:
            if self._operation_task is t:
                self._operation_task = None
                self._operation = None
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    self._last_issue = f"{kind.value} failed: {exc}"
            # Whichever operation just finished is the one responsible for
            # retrying a still-unsettled ingress-failure intent -- not only
            # the specific operation that happened to observe it.
            self._try_settle_pending_interruption()

        task.add_done_callback(_on_done)
        return await asyncio.shield(task)

    async def _until_room_left(self, work: Coroutine[Any, Any, _T]) -> _T:
        """Run an operation's work, and end only once the take's video source, which it began to stop, has
        stopped.

        A take is cut and finished while its video source is stopped (``_leave_room``): the recorder's own
        source ends its feed and stays in the room, a source joined for one use leaves it. The operation that
        follows finds the source stopped either way.
        """
        try:
            return await work
        finally:
            await self._room_left()

    def _leave_room(self) -> None:
        """Begin stopping the take's video source without waiting for it; ``_room_left`` waits.

        Stopping can wait on the network (a source that leaves its room), and nothing that finishes a take
        needs it: the take is drained, sealed and checked meanwhile.
        """
        if self._room_leave is None or self._room_leave.done():
            self._room_leave = asyncio.create_task(self._leave_quietly())

    async def _leave_quietly(self) -> None:
        """Stop the take's video source; what that raises is logged and fails neither a take nor a shutdown."""
        assert self._livekit_source is not None
        try:
            await self._livekit_source.stop()
        except Exception:  # noqa: BLE001 -- the take's data is already cut; a failed leave must not cost it
            logger.exception("leaving the video room failed")

    async def _room_left(self) -> None:
        """Wait for a stop of the video source that is under way; returns at once when there is none."""
        leave = self._room_leave
        if leave is None:
            return
        # Shielded: a cancelled waiter must not cancel the leave. The task stays referenced until it has ended.
        await asyncio.shield(leave)
        if self._room_leave is leave:
            self._room_leave = None

    def _require_open(self) -> _RecordingService:
        if self._closing:
            raise CoordinatorBusyError("recording session is closing")
        if self._service is None or self._status is not SessionStatus.OPEN:
            raise CoordinatorBusyError("no open recording session")
        return self._service

    # --- session lifecycle ----------------------------------------------------

    async def open(self) -> None:
        """Constructs and opens a fresh ``RecordingService`` -- raises if
        a session already exists in ANY state (open/opening, or a
        previous one not yet confirmed released) or this coordinator is
        closing; a closed/failed coordinator with no retained service can
        otherwise always retry. An explicit, standalone open -- real
        usage never calls this directly; ``start_episode`` opens storage
        itself, lazily, the moment it actually needs it (see
        ``_open_storage_if_needed``)."""
        if self._closing:
            raise CoordinatorBusyError("recording session is closing")
        if self._service is not None:
            raise CoordinatorBusyError(
                f"a recording session ({self._status.value}) already exists; close it before opening a new one"
            )
        await self._run_operation(OperationKind.OPENING, self._open_impl)

    async def _open_impl(self) -> None:
        await self._open_storage_if_needed()

    async def _open_storage_if_needed(self) -> _RecordingService:
        """Returns the real storage session, opening one for real if none
        exists yet -- called from inside ``start_episode``'s own single
        retained operation (never a nested ``_run_operation``), so real
        storage (output directories, a frozen source schema) only ever
        gets created at the one point a committed Record attempt actually
        needs it, never on an earlier set_task/new_batch/stale command. A
        FAILED or not-yet-released previous session blocks this the same
        as ``open()`` itself -- never treated as if it were simply
        absent."""
        if self._service is not None:
            if self._status is not SessionStatus.OPEN:
                raise CoordinatorBusyError(
                    f"a recording session ({self._status.value}) already exists; close it before opening a new one"
                )
            return self._service
        if self.before_session_opens is not None:
            await asyncio.to_thread(self.before_session_opens)
        self._status = SessionStatus.OPENING
        service = _RecordingService(self._config_factory(), episode_format=_episode_format(self._human1m_inputs))
        # Assigned BEFORE the await below: a failure or cancellation here
        # must not orphan a service instance that may have already
        # acquired real resources -- self._service is the one place close()
        # looks to find and release it.
        self._service = service
        self._tracking_descriptor_checked = False
        self._tracking_supported = False
        try:
            await service.open_session()
        except (Exception, asyncio.CancelledError) as exc:
            self._status = SessionStatus.FAILED
            self._last_issue = "open_session failed"
            if isinstance(exc, Exception):
                # A failed open leaves the service holding nothing worth
                # keeping: release it now so the next Record starts fresh
                # instead of waiting for a restart. If the release itself
                # does not finish, the instance stays owned (FAILED) and
                # New batch retries it.
                released = False
                with contextlib.suppress(Exception):
                    released = (await service.close()).released
                if released:
                    self._service = None
                    self._status = SessionStatus.CLOSED
            raise
        self._status = SessionStatus.OPEN
        self._last_issue = None
        return service

    def set_task(self, task_text: str, task_details: str = "") -> None:
        """Commits the next-task context -- backend-local state that
        requires no open storage session (and never opens one): only
        ``start_episode`` opens real storage, since freezing output
        directories/source schema on an earlier, possibly-stale or
        empty-text command would be a real filesystem side effect nothing
        asked for yet. Requires no operation already in flight and, if a
        session happens to already be open, that it isn't
        STARTING/RECORDING. A take already stopping/finalizing keeps its
        own frozen context; this only ever affects the NEXT take."""
        if self._closing:
            raise CoordinatorBusyError("recording session is closing")
        if self._operation is not None:
            raise CoordinatorBusyError(f"{self._operation.value} already in progress")
        if self._service is not None:
            phase = self._service.snapshot().phase
            if phase in (RecordingPhase.STARTING, RecordingPhase.RECORDING):
                raise CoordinatorBusyError("cannot edit task while recording")
        self._context = replace(self._context, task_text=task_text, task_details=task_details)

    async def start_episode(
        self,
        operator: str = "",
        *,
        exempt_from_capture_checks: bool = False,
        devices: Collection[str] | None = None,
    ) -> EpisodeInfo:
        """The one place real storage is opened: requires current
        readiness (so the schema it opens with reflects actually accepted
        sources, not a guess made too early) and a committed task, then
        opens storage (if not already open) and starts the take as ONE
        retained operation -- see ``_start_episode_impl``. ``operator`` is
        the caller's already-validated, already-normalized name
        (attribution only, never authentication).

        Combined into a LOCAL frozen copy of ``self._context``, never
        written back to it: ``self._context`` is long-lived committed
        state shared with ``set_task``, and admission can still be
        rejected after this point (e.g. a duplicate start while already
        RECORDING, inside the real service's own state machine) -- so a
        rejected attempt must never leak its operator into shared state.

        ``exempt_from_capture_checks`` starts a take the capture checks do
        not judge. It is for backend code that records a calibration take
        through this method. The page's start command has no field for it
        and the command handler never passes it, so an operator's take is
        always judged.

        ``devices`` names the tracking devices the take records with, for
        a calibration tool's take that does not use them all; None, as for
        every take from the page, means all of them. It is handed to
        ``before_take`` and ``operator_gate`` and changes nothing else."""
        self._takes_asked += 1
        try:
            return await self._admitted_start(operator, exempt_from_capture_checks, devices)
        finally:
            # Answered: the take is being recorded, or was refused or held.
            self._takes_asked -= 1

    @property
    def take_asked_for(self) -> bool:
        """Whether a take was asked for and its start has not been answered yet: it is being checked, waits
        for what ``before_take`` does, or is about to be registered as the operation under way. Until then
        nothing else here says a take is coming."""
        return self._takes_asked > 0

    def _announce_take(self) -> None:
        """Tell whoever stands aside for a take that one is coming. A listener that fails is logged and the take
        starts all the same: standing aside is a courtesy to the take, never a condition of it."""
        try:
            assert self.on_episode_starting is not None
            self.on_episode_starting()
        except Exception:  # noqa: BLE001 -- a listener's fault must not refuse the take
            logger.exception("on_episode_starting raised; the take starts all the same")

    async def _admitted_start(
        self, operator: str, exempt_from_capture_checks: bool, devices: Collection[str] | None
    ) -> EpisodeInfo:
        """The whole of ``start_episode``: what is done before the take, its checks in their order, and the
        start itself as one retained operation. The take is announced (``on_episode_starting``) before the
        first thing here that can take time."""
        announce = self._announce_take if self.on_episode_starting is not None else None
        # From here, where the take was asked for: what the operator waits for is all of it.
        clock = StageClock()
        # First, so that every check below is made of the station as it stands for this operator.
        if self.before_take is not None:
            # Announced before it: what is done before a take can last seconds, and nothing else says a take
            # is coming until the start is under way.
            if announce is not None:
                announce()
                announce = None
            with clock.stage("before the take"):
                await self.before_take(operator, devices)
        if self._closing:
            raise CoordinatorBusyError("recording session is closing")
        if self._service is not None and self._status is SessionStatus.FAILED:
            raise CoordinatorBusyError("recording session failed; use New batch before recording again")
        ready, reason = self.readiness()
        if not ready:
            raise TakeHeld(reason or "required sources are not ready")
        self._require_network_ready("", TakeHeld)
        # After readiness: what holds every operator comes first, and is said first.
        held = self.operator_gate(operator, devices) if self.operator_gate is not None else None
        if held is not None:
            raise TakeHeld(held)
        frozen_context = replace(
            self._context, operator=operator, exempt_from_capture_checks=exempt_from_capture_checks
        )
        # Nothing above was waited for: announced now, before the recorder opens anything. A start refused
        # above was refused at once, and no take was coming.
        if announce is not None:
            announce()
        return await self._run_operation(OperationKind.STARTING, partial(self._timed_start, frozen_context, clock))

    async def _timed_start(self, frozen_context: TaskContext, clock: StageClock) -> EpisodeInfo:
        """Start the take, and say in one line how long that took since it was asked for and where it went."""
        self._clock = clock
        episode = await self._start_episode_impl(frozen_context)
        clock.log(logger, _SLOW_START_SECONDS, f"the start of take {episode.episode_id}")
        return episode

    async def _start_episode_impl(self, frozen_context: TaskContext) -> EpisodeInfo:
        if self._current_ingress is not None:
            # A previous take's ingress is still the live one (its own
            # stop/discard/settle attempt found it unsettled) -- never
            # construct a new ingress over it; the old consumer thread
            # would be left with nothing owning it.
            raise CoordinatorBusyError("a previous take's ingress has not yet settled")
        # A take that was discarded or interrupted never consumed its evidence; it must not describe this take.
        # Operations run one at a time and an unsettled take's ingress is still current (refused above), so no
        # pending stop can still need the evidence cleared here.
        self._timing_evidence = None
        self._pipeline_evidence = None
        # Which sources are generated is bound once per take: video when its feed starts, tracking from the first
        # validated descriptor that reaches the take.
        self._take_video_mock = frozenset()
        self._take_tracking_mock = None
        self._take_tracking_description = None
        self._skip_log = TrackingSkipLog()
        if self._livekit_source is None:
            return await self._start_episode_with_storage(frozen_context)
        # LiveKit video must be flowing before any storage is opened, so a missing camera fails the start itself.
        try:
            with self._clock.stage("video room"):
                await self._livekit_source.prepare()
        except Exception as exc:  # noqa: BLE001 -- any prepare failure is a refused start, never a half-open take
            raise CoordinatorBusyError(f"LiveKit video is not ready: {exc}") from exc
        try:
            return await self._start_episode_with_storage(frozen_context)
        except BaseException:
            # A start that fails or is cancelled after prepare must not leave the room joined.
            await self._livekit_source.stop()
            raise

    def _require_network_ready(
        self, when: str, refusal: type[CoordinatorBusyError] = CoordinatorBusyError
    ) -> None:
        """Refuse the start while the server's delivery check does not allow it; ``when`` prefixes the reason."""
        reason = self._network_gate() if self._network_gate is not None else None
        if reason is not None:
            raise refusal(f"{when}{reason}")

    async def _start_episode_with_storage(self, frozen_context: TaskContext) -> EpisodeInfo:
        """Start the take from where it was asked for: hold what is captured, then open what writes it.

        The take begins here, at the press. Its ingress holds the tracking and the pictures capture delivers,
        and the frames of the video room the recorder already stands in, while storage opens and the encoders
        start, and hands them over in order once the take can write. Tracking and video begin together: the
        capture checks judge a camera over the take's span.
        """
        # A callable is resolved per take: LiveKit frame sizes are known only once the session has started.
        ingress = RecordingIngress(
            queue_capacity=self._queue_capacity,
            queue_bytes=self._queue_bytes() if callable(self._queue_bytes) else self._queue_bytes,
            convert=partial(
                convert_raw_item,
                latency=self._tracking_latency,
                skips=self._skip_log,
                manus_plugin=self._manus_plugin,
            ),
        )
        # Whom a failure of the video feed is told to: the episode once there is one. Before that the take is
        # only held, so the feed's failure closes the ingress and the start refuses with the feed's reason.
        episode_of: list[tuple[_RecordingService, str]] = []
        feed_failures: list[str] = []

        def video_failed(message: str) -> None:
            """Settle the take the feed failed under, or fail the start that has no take yet."""
            if episode_of:
                self._schedule_failure_settlement(*episode_of[0], message)
            elif ingress.accepting:
                # The feed's own failure. One that only says the ingress takes nothing more is not: the hold
                # overflowed or capture was lost, and the start is refused with that.
                feed_failures.append(message)
                ingress.close()

        try:
            self._begin_take(ingress)
            if self._livekit_source is not None:
                self._take_video_mock = self._livekit_source.mock_source_names()
                self._livekit_source.start(ingress, video_failed, self._check_ready_after_video_frame)
            return await self._open_take(frozen_context, ingress, episode_of, feed_failures)
        except BaseException:
            # A start that ended before its ingress was given an episode leaves nothing behind: what was held
            # is dropped with the ingress. One that failed later keeps its ingress, as a take that records.
            if not ingress.bound:
                self._abandon_take_start(ingress)
            raise

    def _begin_take(self, ingress: RecordingIngress) -> None:
        """The take's data begins: capture's callbacks reach ``ingress`` from now on, and whoever shows the
        take is told (``on_episode_started``)."""
        self._current_ingress = ingress
        if self.on_episode_started is not None:
            self.on_episode_started()

    def _abandon_take_start(self, ingress: RecordingIngress) -> None:
        """Let go of the ingress of a take that did not start, and say so if the take had been announced."""
        ingress.close()
        if self._current_ingress is ingress:
            self._current_ingress = None
            if self.on_episode_not_started is not None:
                self.on_episode_not_started()

    async def _open_take(
        self,
        frozen_context: TaskContext,
        ingress: RecordingIngress,
        episode_of: list[tuple[_RecordingService, str]],
        feed_failures: list[str],
    ) -> EpisodeInfo:
        """Open storage, start the episode and give ``ingress`` to it; refuse, with the episode settled,
        when the start was overtaken meanwhile. ``episode_of`` is given the episode for the video feed's
        failures; ``feed_failures`` holds what the feed failed with while the take was only held."""
        with self._clock.stage("recording session"):
            service = await self._open_storage_if_needed()
        # Recheck readiness/closing intent right after storage finished
        # opening -- the same "don't trust state from before the last
        # await" pattern as the recheck below, just one await earlier.
        ready, _ = self._readiness_check()
        if not ready or self._closing:
            raise CoordinatorBusyError("start was superseded while storage was opening")
        self._require_network_ready("start was superseded while storage was opening: ")
        before = service.snapshot().last_result
        try:
            with self._clock.stage("files and encoders"):
                episode = await service.start_episode(
                    frozen_context.task_text,
                    frozen_context.operator,
                    task_details=frozen_context.task_details,
                    exempt_from_capture_checks=frozen_context.exempt_from_capture_checks,
                    # What the batch was started as: it cannot change while this session is open.
                    practice=self._practice,
                )
        except Exception:
            # A start that failed after the take's record was written leaves that take waiting to be discarded.
            # Its result is published like any interrupted take's: otherwise the last result shown would still
            # be the take before it, beside a take that holds Record.
            failed = service.snapshot().last_result
            if failed is not None and failed is not before and failed.disposition is Disposition.RECOVERY_REQUIRED:
                self._emit_result(failed)
            raise
        # Recheck readiness AND the service's own phase after the await:
        # start_episode can succeed at the storage level after something
        # else has already superseded this attempt (a source going stale,
        # a shutdown intent). service.phase == RECORDING alone does not
        # prove capture is still actually available -- the readiness
        # check is real-time backend-local capture state, re-run here
        # rather than trusted from before the await.
        ready, _ = self._readiness_check()
        network_reason = self._network_gate() if self._network_gate is not None else None
        # Also recheck closing intent: a close() could have been requested
        # concurrently while this start was still in flight -- activating
        # a brand new ingress for a session that's already shutting down
        # would hand it work nothing is going to retire. And the ingress
        # itself: one that held the take from the press may have been
        # closed by a capture loss, or have overflowed, while storage opened.
        if (
            not ready
            or network_reason is not None
            or self._closing
            or service.snapshot().phase is not RecordingPhase.RECORDING
            or not ingress.accepting
        ):
            # A superseded storage-level start must be explicitly settled,
            # not merely raised past -- discard it so the service doesn't
            # retain an orphaned RECORDING take nothing will ever stop.
            settled = None
            with contextlib.suppress(Exception):
                settled = await service.discard_episode(episode.episode_id)
            if settled is not None and settled.disposition is Disposition.RECOVERY_REQUIRED:
                # The discard could not remove the take, so it waits. Said, for the same reason as above.
                self._emit_result(settled)
            # The ingress's own failure first: once it has failed, whatever the video feed says is its echo.
            if ingress.failure is not None:
                raise CoordinatorBusyError(f"the take could not hold what capture delivered: {ingress.failure}")
            if feed_failures:
                raise CoordinatorBusyError(f"LiveKit video is not ready: {feed_failures[0]}")
            raise CoordinatorBusyError(
                "start was superseded before activation" + (f": {network_reason}" if network_reason else "")
            )
        episode_id = episode.episode_id
        # From here a failure of the ingress or of the video feed settles the take, through one path.
        episode_of.append((service, episode_id))
        ingress.bind(
            partial(service.submit_sample, episode_id),
            lambda message: self._schedule_failure_settlement(service, episode_id, message),
        )
        await ingress.start()
        return episode

    def _schedule_failure_settlement(self, service: _RecordingService, episode_id: str, message: str) -> None:
        """Called synchronously (on the event loop thread) the moment the
        current take's ingress actually fails, including mid-RECORDING.
        Records the intent on retained coordinator state -- never only a
        fire-and-forget task -- so settlement is guaranteed to eventually
        happen via whichever operation next completes (see
        ``_try_settle_pending_interruption``), not merely "probably,
        because something else will likely observe it."""
        if self._pending_interruption is None:
            self._pending_interruption = (episode_id, message)
        self._service_for_pending_interruption = service
        self._try_settle_pending_interruption()

    def _try_settle_pending_interruption(self) -> None:
        """Attempts to settle a recorded ingress-failure intent right now.
        Called after EVERY operation completes (via ``_run_operation``'s
        own done callback) and explicitly from ``close()``, so whichever
        operation finishes next -- not necessarily the one whose own work
        observed the failure -- is what actually settles it. No-ops if
        there is nothing pending or admission is already owned; the state
        persists untouched for the next retry in that case."""
        if self._pending_interruption is None:
            return
        task = asyncio.create_task(self._attempt_settle_pending_interruption())
        self._settle_tasks.add(task)  # a held reference: the loop keeps only weak ones
        task.add_done_callback(self._settle_tasks.discard)

    async def _attempt_settle_pending_interruption(self) -> None:
        if self._pending_interruption is None:
            return
        service = self._service_for_pending_interruption
        if service is None:
            return
        episode_id, message = self._pending_interruption
        try:
            await self._run_operation(
                OperationKind.STOPPING, partial(self._settle_failed_episode_impl, service, episode_id, message)
            )
        except CoordinatorBusyError:
            # Admission is owned by something else right now -- left
            # pending for the NEXT operation's own completion to retry
            # (see _on_done above), never silently dropped.
            return
        if self._pending_interruption == (episode_id, message):
            self._pending_interruption = None

    async def _settle_failed_episode_impl(
        self, service: _RecordingService, episode_id: str, message: str
    ) -> EpisodeResult | None:
        current = service.snapshot().episode
        if current is None or current.episode_id != episode_id or self._current_ingress is None:
            return None  # already settled by something else
        retirement = await self._retire_current_ingress()
        if not retirement.settled:
            # Still genuinely in flight -- do not interrupt the service
            # out from under a consumer that's still actually running;
            # _pending_interruption stays set for the next retry (see
            # _attempt_settle_pending_interruption's own CoordinatorBusyError handling).
            raise CoordinatorBusyError(retirement.failure or "ingress did not settle yet")
        self._last_issue = f"recording pipeline failed during recording: {retirement.failure or message}"
        self._attach_evidence(service, episode_id, interrupted=retirement.failure or message)
        result = await service.interrupt_episode(episode_id, self._last_issue)
        self._emit_result(result)
        return result

    def _say_not_ended(self) -> None:
        """Tell whoever shows the take that its end was refused: nothing is ending it now."""
        if self.on_episode_not_ended is not None:
            self.on_episode_not_ended()

    def _emit_result(self, result: EpisodeResult) -> None:
        """The one place ``on_episode_result`` is invoked -- covers the
        user-initiated stop/discard paths AND the automatic mid-recording
        interruption path, since all three already run inside this
        coordinator's own retained operation task."""
        if self.on_episode_result is not None:
            self.on_episode_result(result)
        self._emit_kept(result)

    def _emit_kept(self, result: EpisodeResult) -> None:
        """Tell ``on_episode_kept`` about an episode that was kept."""
        if result.disposition is Disposition.KEPT and self.on_episode_kept is not None:
            self.on_episode_kept(result)

    async def stop_episode(self, episode_id: str, *, wait_for_verdict: bool = True) -> EpisodeResult:
        """End the take and return what became of it.

        With ``wait_for_verdict`` false the call returns once the take is sealed on disk, with the disposition
        CHECKING: the next take can be started at once. Its checks follow in the background, and their verdict
        is published like any take's result (``on_episode_result``, and ``on_episode_kept`` for a kept one)
        when it is in. A caller that needs the verdict itself (a calibration tool) waits, as before.
        """
        service = self._require_open()
        self._require_matching_active_episode(service, episode_id)
        return await self._run_operation(
            OperationKind.STOPPING, partial(self._stop_episode_impl, service, episode_id, wait_for_verdict)
        )

    def _follow_verdict(self, service: _RecordingService, answered: EpisodeResult) -> None:
        """Publish the verdict of a take that was answered CHECKING, when its checks have ended.

        In a task this coordinator keeps, so that the notice of a kept take outlives whoever asked for the stop.
        """
        task = asyncio.create_task(self._publish_verdict(service, answered), name=f"verdict-{answered.episode_id}")
        self._verdict_tasks.add(task)
        task.add_done_callback(self._verdict_tasks.discard)

    async def _publish_verdict(self, service: _RecordingService, answered: EpisodeResult) -> None:
        """Wait for one take's verdict and publish it.

        Something is always published: a take said to be "being checked" holds New batch, Recover and Discard
        until its outcome is out. When the wait itself fails, the take is published as interrupted, with the
        failure: its data is on disk as it was sealed.
        """
        try:
            result = await service.episode_verdict(answered.episode_id)
        except Exception as exc:  # noqa: BLE001 - said to the operator below
            logger.exception("the verdict of take %s could not be read", answered.episode_id)
            result = replace(
                answered,
                disposition=Disposition.RECOVERY_REQUIRED,
                issues=(*answered.issues, f"{NO_VERDICT}: {exc}"),
            )
        self._emit_result(result)

    async def verdicts_published(self) -> None:
        """Wait until every verdict being followed has been published."""
        while self._verdict_tasks:
            await asyncio.wait(set(self._verdict_tasks))

    def takes_being_checked(self) -> tuple[str, ...]:
        """The open session's takes that are sealed on disk and have no verdict yet, in the order recorded."""
        return self._service.checking_episodes() if self._service is not None else ()

    async def _stop_episode_impl(
        self, service: _RecordingService, episode_id: str, wait_for_verdict: bool = True
    ) -> EpisodeResult:
        # A capture loss or stale source that no settlement has reached
        # yet must not let this Stop save a truncated take as KEPT -- but
        # only a pending interruption for THIS episode: a leftover from a
        # previous, already-replaced take must never turn a good Stop into
        # RECOVERY_REQUIRED.
        interruption: str | None = (
            self._pending_interruption[1]
            if self._pending_interruption is not None and self._pending_interruption[0] == episode_id
            else None
        )
        if interruption is None:
            ready, reason = self._readiness_check()
            if not ready:
                interruption = f"capture lost: {reason or 'a required source is no longer ready'}"
        clock = self._clock = StageClock()
        with clock.stage("draining what was captured"):
            retirement = await self._retire_current_ingress()
        if not retirement.settled:
            # Still genuinely in flight -- refuse this Stop rather than
            # act past an ingress that hasn't actually released yet; the
            # caller sees an ordinary busy rejection and may retry.
            self._say_not_ended()
            raise CoordinatorBusyError(retirement.failure or "ingress did not settle yet")
        failure = retirement.failure or interruption
        if failure is not None:
            # A damaged take must NEVER report as a normal successful
            # save -- a real pipeline-level failure (queue overflow, a
            # conversion/submission exception, a FULL-retry timeout) can
            # drop a sample before it ever reaches the service's own
            # accepted-count, so the service's own accepted==written
            # integrity check cannot see it and would otherwise report a
            # false KEPT. Retain it as recovery-required instead -- never
            # discard_episode, which would delete the data outright; the
            # operator's own "stop" intent doesn't change the fact that
            # this specific take's data is not trustworthy as recorded.
            self._last_issue = f"recording pipeline failed before stop: {failure}"
            self._attach_evidence(service, episode_id, interrupted=failure)
            result = await service.interrupt_episode(episode_id, self._last_issue)
            self._emit_result(result)
            return result
        self._attach_evidence(service, episode_id)
        # Named for what the operator waited for: a stop that does not wait is answered once the take is sealed.
        with clock.stage("sealing, checking and publishing" if wait_for_verdict else "sealing"):
            result = await service.stop_episode(episode_id, wait_for_verdict=wait_for_verdict)
        self._emit_result(result)
        if result.disposition is Disposition.CHECKING:
            self._follow_verdict(service, result)
        clock.log(logger, _SLOW_STOP_SECONDS, f"the stop of take {episode_id}")
        return result

    async def discard_episode(self, episode_id: str) -> EpisodeResult:
        service = self._require_open()
        self._require_matching_active_episode(service, episode_id)
        return await self._run_operation(
            OperationKind.DISCARDING, partial(self._discard_episode_impl, service, episode_id)
        )

    async def _discard_episode_impl(self, service: _RecordingService, episode_id: str) -> EpisodeResult:
        # Being discarded anyway -- a settled ingress failure changes
        # nothing about the outcome, just retire it and move on. An
        # UNSETTLED ingress is different: its consumer/conversion work is
        # still genuinely running, so discarding the episode out from
        # under it now would leave that work with nothing left owning it
        # -- refuse until it's actually confirmed retired.
        retirement = await self._retire_current_ingress()
        if not retirement.settled:
            self._say_not_ended()
            raise CoordinatorBusyError(retirement.failure or "ingress did not settle yet")
        result = await service.discard_episode(episode_id)
        self._emit_result(result)
        return result

    def _attach_evidence(
        self, service: _RecordingService, episode_id: str, *, interrupted: str | None = None
    ) -> None:
        """Hand the take its timing evidence and capture session; diagnostics never stop it being saved or kept.

        ``interrupted`` is the reason a take is being retained instead of saved: its counters are then marked
        partial, since the take ended before its sources did. Whatever cannot be read or written is logged and left
        out, so a missing block means unavailable and never changes the take's disposition.
        """
        # Provenance is not a diagnostic: a failed handoff fails the stop, and never seals the take as real.
        service.set_episode_mock_sources(
            episode_id, self._take_video_mock | (self._take_tracking_mock or frozenset())
        )
        timing, self._timing_evidence = self._timing_evidence, None
        if timing is not None:
            try:
                service.set_episode_timing(episode_id, timing)
            except Exception:  # noqa: BLE001 -- metadata is best effort; the recording itself is what matters
                _logger.exception("the timing evidence could not be recorded")
        facts = self._read_capture_facts()
        pipeline, self._pipeline_evidence = self._pipeline_evidence, None
        if interrupted is not None:
            base = pipeline if pipeline is not None else {"status": "unavailable"}
            pipeline = {
                **base,
                "interrupted": interrupted,
                "status": "partial" if base["status"] == "complete" else base["status"],
            }
        self._attach_capture_session(service, episode_id, facts, pipeline)

    @staticmethod
    def _attach_capture_session(
        service: _RecordingService, episode_id: str, facts: dict[str, Any] | None, pipeline: dict[str, Any] | None
    ) -> None:
        """Attach the capture facts and pipeline counters to the take; metadata never stops it being saved.

        Facts that cannot be written fall back to the pipeline block alone.
        """
        merged = {**(facts or {}), **({"pipeline": pipeline} if pipeline is not None else {})}
        for candidate in (merged, {"pipeline": pipeline} if pipeline is not None else {}):
            if not candidate:
                return
            try:
                service.set_episode_capture_session(episode_id, candidate)
                return
            except Exception:  # noqa: BLE001 -- metadata is best effort; the recording itself is what matters
                _logger.exception("the capture session facts could not be recorded")

    def _read_capture_facts(self) -> dict[str, Any] | None:
        """The capture session's facts for the take being stopped, or None when unavailable."""
        if self._capture_facts is None:
            return None
        try:
            return self._capture_facts()
        except Exception:  # noqa: BLE001 -- metadata is best effort; the recording itself is what matters
            _logger.exception("reading the capture session facts failed")
            return None

    async def _retire_current_ingress(self) -> _IngressRetirement:
        """The ONE place a take's ingress is ever retired: ``ingress.stop()``
        is itself the single bounded retirement call (closes admission,
        waits under one overall budget for genuine settlement, then stops
        the consumer task) -- see its own docstring.

        Deliberately does NOT clear ``self._current_ingress`` unless
        ``stop()`` reports genuine settlement -- dropping the only
        reference on a mere timeout would mean a concurrent ``close()``
        has nothing left to find and retry; keeping it lets a later
        operation's own ``stop()`` call idempotently retry the SAME still-
        unresolved work. Every caller must check ``.settled`` before
        treating this take as retired -- an unsettled result means the
        old ingress is STILL the live one; nothing may replace, delete or
        otherwise act past it yet."""
        ingress = self._current_ingress
        if ingress is None:
            return _IngressRetirement(settled=True, failure=None)
        # The take ends here, in one step with no await in it: the video feed first, so that it never offers a
        # frame to an ingress that refuses it, then the ingress, which takes nothing more from capture. What
        # was offered before this instant is the take; what the rest of this method waits for is not.
        if self._livekit_source is not None:
            self._livekit_source.stop_feeding()
        ingress.close()
        if self.on_episode_ending is not None:
            self.on_episode_ending()
        # What the tracking times are, whatever media the take has: the same latency its conversion applied.
        # Diagnostics are best effort: an unreadable source leaves its block out and never blocks retirement.
        unavailable: list[str] = []
        evidence: dict[str, Any] = {"event_time": tracking_event_time(self._tracking_latency)}
        receiver_loss = None
        if self._livekit_source is not None:
            # Read before the room is left: the clock mappings the take was recorded under, merged with the above.
            try:
                media = self._livekit_source.timing_evidence()
                if media is not None:
                    evidence = {**media, "event_time": {**media.get("event_time", {}), **evidence["event_time"]}}
            except Exception:  # noqa: BLE001 -- see above
                _logger.exception("reading the LiveKit timing evidence failed")
                unavailable.append("livekit_timing")
            try:
                receiver_loss = self._livekit_source.loss()
            except Exception:  # noqa: BLE001 -- see above
                _logger.exception("reading the LiveKit receiver loss failed")
            if receiver_loss is None:
                unavailable.append("livekit_receiver")
        self._timing_evidence = evidence
        if self._livekit_source is not None:
            # Begun now and waited for when the operation ends: the drain below does not wait for the network.
            self._leave_room()
        settled = await ingress.stop()
        if not settled:
            return _IngressRetirement(
                settled=False,
                failure=ingress.failure or "ingress did not settle (conversion work still unresolved)",
            )
        # Counters are read once the ingress has drained, so every offered item is accounted for.
        self._pipeline_evidence = self._pipeline_counters(ingress, receiver_loss, self._skip_log, unavailable)
        if self._current_ingress is ingress:
            self._current_ingress = None
        return _IngressRetirement(settled=True, failure=ingress.failure)

    @staticmethod
    def _pipeline_counters(
        ingress: RecordingIngress,
        receiver_loss: dict[str, Any] | None,
        skips: TrackingSkipLog,
        unavailable: Sequence[str] = (),
    ) -> dict[str, Any]:
        """What each stage between the camera and the store counted for this take.

        Every count starts at zero when the take begins: the ingress is created for the take, and receiver loss
        is the change since then. Items offered before the take are in no count. ``unavailable`` names a stage
        whose counters or timing could not be read; ``status`` is then ``partial`` rather than ``complete``.
        Rows written are in the episode's sealed counts. Stages outside this process (the camera sender and
        sensor) are visible only through the per-row source sequence.
        """
        stages: dict[str, Any] = {"ingress": ingress.counters()}
        if receiver_loss is not None:
            stages["livekit_receiver"] = receiver_loss
        stages["tracking_skips"] = skips.summary()
        stages["status"] = "partial" if unavailable else "complete"
        if unavailable:
            stages["unavailable"] = list(unavailable)
        return stages

    def _require_matching_active_episode(self, service: _RecordingService, episode_id: str) -> None:
        """Validates the EXACT active episode identity BEFORE any
        gate/ingress mutation -- a stale/wrong target must have literally
        zero effect on whatever take is actually recording. Only once
        this passes does stop/discard touch the real ingress."""
        current = service.snapshot().episode
        if current is None or current.episode_id != episode_id:
            raise CoordinatorBusyError("no matching active episode")

    async def recover_episode(self, episode_id: str) -> EpisodeResult:
        """Finish a pending take: of the session open for recording, or of an earlier session."""
        return await self._resolve_pending(episode_id, discard=False)

    async def discard_pending(self, episode_id: str) -> EpisodeResult:
        """Remove a pending take's unfinished data: of the session open for recording, or of an earlier one."""
        return await self._resolve_pending(episode_id, discard=True)

    async def _resolve_pending(self, episode_id: str, *, discard: bool) -> EpisodeResult:
        """Route one resolution to the service that can perform it, as one owned operation."""
        if self._closing:
            raise CoordinatorBusyError("recording session is closing")
        kind = OperationKind.DISCARDING_PENDING if discard else OperationKind.RECOVERING
        listed = next(
            (take.episode for take in self.pending_takes() if take.episode.episode_id == episode_id), None
        )
        if listed is not None:
            # Said here, before any service is asked: these two are refused whatever the service would do.
            if listed.misplaced:
                raise CoordinatorBusyError(MISPLACED_TAKE)
            if listed.storage_phase == "REJECTED" and not discard:
                raise CoordinatorBusyError(REJECTED_TAKE_NOT_RECOVERABLE)
        # Nothing is resolved beside a take that is being written: a discard of a rejected take would run in the
        # recording service's own session, and a second service would be finishing files next to it.
        writing = self._service is not None and self._service.snapshot().phase not in (
            RecordingPhase.IDLE,
            RecordingPhase.RECOVERY_REQUIRED,
        )
        in_open_session = self._service is not None and any(
            waiting.episode_id == episode_id
            for waiting in (*self._service.pending_episodes(), *self._service.retained_rejections())
        )
        earlier = next((p for p in self._earlier_pending or () if p.episode_id == episode_id), None)
        if in_open_session or earlier is None:
            if in_open_session and (writing or self._current_ingress is not None):
                raise CoordinatorBusyError(RECORDING_IN_THE_WAY)
            if in_open_session and self.takes_being_checked():
                # Takes are given their places one at a time: a waiting one is resolved after the checker.
                raise CoordinatorBusyError(TAKES_BEING_CHECKED)
            # The open service answers for its own takes, and refuses an id it does not know.
            service = self._require_open()
            return await self._run_operation(
                kind, partial(self._resolve_in_open_session_impl, service, episode_id, discard)
            )
        if writing or self._current_ingress is not None:
            raise CoordinatorBusyError(RECORDING_IN_THE_WAY)
        return await self._run_operation(kind, partial(self._resolve_in_earlier_session_impl, earlier, discard))

    async def _resolve_in_open_session_impl(
        self, service: _RecordingService, episode_id: str, discard: bool
    ) -> EpisodeResult:
        """Resolve inside the owned operation, so a cancelled caller cannot skip telling what became of it."""
        result = await (service.discard_pending(episode_id) if discard else service.recover_episode(episode_id))
        self._emit_result(result)
        return result

    async def _resolve_in_earlier_session_impl(self, pending: PendingEpisode, discard: bool) -> EpisodeResult:
        """Open a second service on the take's own session, resolve the take there, and close it again.

        The session is reopened under the current configuration, so the service refuses it when its frozen
        source declarations or required calibration files no longer match, and the take stays untouched.

        Before it is reopened its beat is looked at once more. Unchanged since a look a watch time ago or
        longer, the step runs at once, which is the usual case for a take that has been listed for a while.
        Otherwise the step waits for its own second look, and is refused when a recorder turns out to have the
        session open.
        """
        session_path = pending.pending_path.parent
        quiet, wait = await asyncio.to_thread(self._output_scan.judge, session_path)
        if quiet is None:
            await asyncio.sleep(wait)
            quiet, _wait = await asyncio.to_thread(self._output_scan.judge, session_path)
        if not quiet:
            # A folder taken away since the take was listed also reads as a changed beat; it is not a recorder.
            if not await asyncio.to_thread(session_path.is_dir):
                raise CoordinatorBusyError(SESSION_GONE)
            raise CoordinatorBusyError(SESSION_OPEN_ELSEWHERE)
        service = _RecordingService(
            self._scan_config_factory(), episode_format=_episode_format(self._human1m_inputs)
        )
        # Whether the beat that stops when this service closes was this process's own. It was not when the
        # session's lock was refused: then another recorder holds it, and its beat goes on.
        own_beat = True
        try:
            try:
                await service.open_session(pending.session_id)
            except StateError:
                own_beat = False
                raise
            episode_id = pending.episode_id
            result = await (
                service.discard_pending(episode_id) if discard else service.recover_episode(episode_id)
            )
        finally:
            # The second service exists for this one step: it is closed whatever happened, and a read is asked
            # for so the list shows what the take is now. Neither may hide what the step did.
            try:
                closed = await service.close()
                if not closed.released:
                    logger.error("an earlier session did not fully release: %s", "; ".join(closed.issues))
                    self._last_issue = "an earlier session did not fully release"
                elif own_beat:
                    # The session was at rest before this process took it, so it is at rest again now: without
                    # this its own beat would hide the session's other takes for a watch time. In a thread: the
                    # note reads the lock file and waits for a read of the whole output that is in flight.
                    await asyncio.to_thread(self._output_scan.note_closed, session_path)
            finally:
                self._refresh_pending_soon()
        # What the step did is reported without waiting for the read.
        self._forget_earlier(result)
        self._emit_result(result)
        return result

    def _forget_earlier(self, result: EpisodeResult) -> None:
        """Take a resolved take off the list of earlier sessions' takes.

        The read after a resolution does this too. When that read could not be done the list would otherwise go
        on showing a take that is gone.
        """
        if result.disposition is Disposition.RECOVERY_REQUIRED or self._earlier_pending is None:
            return
        self._earlier_pending = tuple(p for p in self._earlier_pending if p.episode_id != result.episode_id)

    def pending_takes(self) -> tuple[PendingTake, ...]:
        """Every take that waits for the operator.

        The open session's unresolved takes first (they block Record), then its takes rejected for integrity
        whose data is still on disk, then the unresolved takes earlier sessions left behind. An earlier
        session's take that was rejected for integrity is not listed: its data stays on disk, as it always did.
        """
        current = self._service.pending_episodes() if self._service is not None else ()
        rejected = self._service.retained_rejections() if self._service is not None else ()
        listed = {waiting.episode_id for waiting in (*current, *rejected)}
        earlier = tuple(p for p in self._earlier_pending or () if p.episode_id not in listed)
        known = self._earlier_cameras_known
        return (
            tuple(PendingTake(p, True) for p in current)
            + tuple(PendingTake(p, False) for p in rejected)
            + tuple(PendingTake(p, False, known) for p in earlier)
        )

    def hold_closed_session(self, session_path: Path) -> contextlib.AbstractContextManager[None]:
        """Hold a session no recorder has open, for a writer that is not a recorder: a correction of its labels.

        The session is judged by the same looks at its beat as a take that is listed or resolved here, and its
        lock is held for the block (see ``OutputScan.held_closed``). ``SessionOpen`` when a recorder has it.
        The hold writes no beat, so a take the session left behind stays listed and can be resolved right
        after. Blocking: entered and left in a worker thread.
        """
        return self._output_scan.held_closed(session_path)

    def recordings_disk_problem(self, exc: BaseException) -> str | None:
        """What the recordings disk refused, when ``exc`` failed on a file under the recording output.

        The recorder's word for it (full, quota, read-only, denied), or None: for a failure anywhere else,
        for one that names no file, and when the recording output is not known because the configuration
        cannot be built.
        """
        try:
            root = self._scan_config_factory().output_root
        except Exception:  # noqa: BLE001 -- with no configuration there is no output to hold the failure against
            return None
        return storage_problem(exc, root)

    def pending_episodes(self) -> tuple[PendingEpisode, ...]:
        """The pending takes of the session open for recording."""
        return self._service.pending_episodes() if self._service is not None else ()

    def open_session_id(self) -> str | None:
        """The id of the session open for recording, or None when there is none."""
        session = self._service.snapshot().session if self._service is not None else None
        return session.session_id if session is not None else None

    async def refresh_pending(self) -> None:
        """Read again which takes earlier sessions of this station left behind, from their manifests.

        Called at backend start, after New batch (which leaves an interrupted take behind), after each
        resolution, and from time to time, since whether a take can be recovered depends on the cameras accepted
        by now and another recorder's session may have ended. After the first read a settled session is not
        opened again; one that still holds a take, one that appeared since, one whose ``config.yaml`` could not
        be read and one whose lock file says nothing are (``OutputScan``). A session of another station costs
        its ``config.yaml`` once. The file reading runs in a worker thread.

        A session is listed from the second look at it on, once its beat was found unchanged a watch time
        apart: a take a previous run left behind appears a few seconds after the backend starts, not at once.
        A read that saw a session for the first time is followed by one more, a watch time later, so that this
        does not wait for the next periodic read.

        Best effort, and it never raises: a configuration that cannot be built yet, or an output that cannot be
        read, keeps the last list. An operation that reads the list afterwards must not fail because of it.
        """
        async with self._scan_lock:
            try:
                config = self._scan_config_factory()
                scanner = _RecordingService(config, episode_format=_episode_format(self._human1m_inputs))
                skip = self.open_session_id()

                def read() -> tuple[PendingEpisode, ...]:
                    """The blocking part: the station's names (a file read) and the output itself."""
                    names = self._station_names() if self._station_names is not None else None
                    return scanner.pending_under_output_root(
                        skip_session=skip, scan=self._output_scan, stations=names
                    )

                found = await asyncio.to_thread(read)
            except Exception as exc:  # noqa: BLE001 -- e.g. the capture-QC policy could not be read
                kind = type(exc).__name__
                if kind != self._scan_failure:
                    self._scan_failure = kind
                    logger.warning("takes left by earlier sessions were not read: %s", exc)
                return
            self._scan_failure = None
            self._earlier_pending = found
            self._earlier_cameras_known = bool(config.video_sources)
            if self._output_scan.first_looks() and (self._second_look is None or self._second_look.done()):
                self._second_look = asyncio.create_task(self._look_again(self._output_scan.watch_seconds))

    def _refresh_pending_soon(self) -> None:
        """Start a read of the takes left behind without waiting for it.

        For an owned operation: awaited there, the read queues behind one in flight and Record stays refused
        for as long as a slow output takes to walk.
        """
        task = asyncio.create_task(self.refresh_pending())
        self._asked_reads.add(task)
        task.add_done_callback(self._asked_reads.discard)

    async def _look_again(self, delay: float) -> None:
        """Read the output once more after ``delay``: the second look at the sessions just seen for the first
        time, which is the one that can list their takes."""
        await asyncio.sleep(delay)
        await self.refresh_pending()

    @property
    def practice(self) -> bool:
        """Whether the batch being recorded is a practice batch, whose takes are never uploaded."""
        return self._practice

    async def new_batch(self, *, practice: bool | None = None) -> None:
        """Releases the current storage session, if any, and rotates the
        batch -- it does NOT eagerly open a replacement.
        ``practice`` says what the new batch is: True for a practice batch,
        False for a real one. None keeps what the batch before it was,
        which is what every rotation that no operator chose does (a change
        of station, new glove files, End of day) and what a page that does
        not say gets: leaving practice is the operator's own, deliberate
        step, never a side effect. A change of kind that cannot be noted
        on disk is refused after the old session was closed: the next
        take then opens a session of the kind the batch had.
        Real storage for the new batch is opened fresh, with the
        then-current valid profile, by the NEXT ``start_episode`` call
        (see ``_open_storage_if_needed``); opening it here would freeze a
        schema before anything has committed to actually recording with
        it. If no storage session exists yet (New batch used before any
        recording this process), this only rotates local batch/task
        facts -- there is nothing to close. It is also how a failed
        session is cleared, and it may be used past an interrupted take
        (RECOVERY_REQUIRED): the old session is closed, the take stays on
        disk as pending and stays listed for recovery or discard as an
        earlier session's, and the next ``start_episode`` opens a fresh
        session."""
        if self._closing:
            raise CoordinatorBusyError("recording session is closing")
        if self.takes_being_checked() or self._verdict_tasks:
            # Rotating the batch clears what the page shows of its takes. A take whose verdict is not
            # published yet would lose it there, and a rejected one would pass unseen: the batch stays
            # until every verdict is out. Asked before anything is closed, so a backlog of checks can
            # never run a close into its deadline.
            raise CoordinatorBusyError(TAKES_BEING_CHECKED)
        if self._current_ingress is not None:
            # A previous take's ingress is still the live one -- never
            # release/rotate storage out from under a consumer that's
            # still genuinely running.
            raise CoordinatorBusyError("a previous take's ingress has not yet settled")
        if self._service is not None:
            # IDLE is the normal case. RECOVERY_REQUIRED (an interrupted
            # take) and a FAILED session are exactly the states New batch
            # exists to clear: closing the service releases it and leaves
            # any retained take on disk as pending, never deleted.
            phase = self._service.snapshot().phase
            if phase not in (RecordingPhase.IDLE, RecordingPhase.RECOVERY_REQUIRED):
                raise CoordinatorBusyError("an episode is active")
        await self._run_operation(OperationKind.NEW_BATCH, lambda: self._new_batch_impl(practice))

    async def _new_batch_impl(self, practice: bool | None = None) -> None:
        """Close the open session, if any, then start the next batch as ``practice`` says (None: of the same
        kind as the one that ends)."""
        service = self._service
        if service is not None:
            session = service.snapshot().session
            left = service.pending_episodes()
            close_result = await service.close()
            if not close_result.released:
                # self._service deliberately stays pointing at the
                # not-yet-released instance -- a later close()/new_batch
                # retry can still find and finish releasing it.
                self._status = SessionStatus.FAILED
                self._last_issue = "previous session did not fully release: " + "; ".join(close_result.issues)
                raise CoordinatorBusyError(self._last_issue)
            self._service = None
            self._status = SessionStatus.CLOSED
            if session is not None:
                # The beat that just stopped was this process's own, so the session needs no second look. In a
                # thread, as every other call into the reader: it waits for a read of the output in flight.
                await asyncio.to_thread(self._output_scan.note_closed, session.session_path)
            # A take the closed session left pending is now an earlier session's, reachable only by this list.
            # It is put there as it was last known and a read is asked for, not awaited: the batch rotates
            # whether or not the output can be read, and without waiting behind a read in flight.
            known = {p.episode_id for p in self._earlier_pending or ()}
            self._earlier_pending = (
                *(self._earlier_pending or ()),
                *(p for p in left if p.episode_id not in known),
            )
            self._refresh_pending_soon()
        if practice is not None and practice != self._practice:
            # Noted on disk first, in a thread as every file write here, so that a restart finds it. A kind
            # that cannot be noted is refused: the batch stays of the kind it was, on the page and on disk.
            if not await asyncio.to_thread(_note_practice, self._practice_marker, practice):
                raise CoordinatorBusyError(PRACTICE_NOT_NOTED if practice else PRACTICE_NOT_CLEARED)
            # Only here, with the session of the batch before released: no open session ever changes its kind.
            self._practice = practice
        if self.on_batch_rotated is not None:
            self.on_batch_rotated()

    async def close(self, *, final: bool = False) -> CloseResult:
        """Backend-owned shutdown -- not a browser Quit command. Registers
        its own closing intent SYNCHRONOUSLY (blocking further admission
        immediately, before any await), then joins whatever operation is
        already in flight and settles the current ingress/service under
        one overall deadline. A second concurrent ``close()`` call joins
        the first rather than racing it. Safe to call with nothing open.

        ``final=True`` is the application shutdown call: admission stays
        blocked once it returns, so nothing can start a take while the
        capture owner is still being stopped. Without it, admission
        reopens when the close finishes."""
        if self._closing and self._close_task is not None:
            return await asyncio.shield(self._close_task)
        if self._second_look is not None:
            self._second_look.cancel()
        for read in tuple(self._asked_reads):
            read.cancel()
        self._closing = True
        self._final_close = final
        self._close_task = asyncio.create_task(self._close_impl())
        return await asyncio.shield(self._close_task)  # _close_impl clears _close_task/_closing itself

    async def _close_impl(self) -> CloseResult:
        try:
            async with asyncio.timeout(_CLOSE_DEADLINE_SECONDS):
                return await self._close_body()
        except TimeoutError:
            self._status = SessionStatus.FAILED
            self._last_issue = f"close did not complete within {_CLOSE_DEADLINE_SECONDS:.0f}s"
            return CloseResult(released=False, issues=(self._last_issue,))
        finally:
            self._closing = self._final_close
            self._close_task = None

    async def _close_body(self) -> CloseResult:
        if self._operation_task is not None:
            try:
                await asyncio.shield(self._operation_task)
            except asyncio.CancelledError:
                raise  # a real external cancellation of THIS close() call -- propagate, never swallow
            except Exception:  # noqa: BLE001 -- the operation itself failing doesn't block settling close
                pass
        # Explicit backstop: close() has exclusive ownership past this
        # point (self._closing already blocks any new admission), so if a
        # mid-recording failure is still pending (nothing else ever got a
        # turn to settle it), settle it directly here rather than leaving
        # it to a retry that will never come once the session is closed.
        if self._pending_interruption is not None and self._service_for_pending_interruption is not None:
            episode_id, message = self._pending_interruption
            self._pending_interruption = None
            with contextlib.suppress(Exception):
                await self._settle_failed_episode_impl(self._service_for_pending_interruption, episode_id, message)
        if self._current_ingress is not None:
            # Not redundant: this is the fallback used below if
            # _retire_current_ingress() raises -- contextlib.suppress swallows
            # the exception and leaves `retirement` at this value.
            retirement = _IngressRetirement(settled=False, failure="ingress retirement raised during close")
            with contextlib.suppress(Exception):
                retirement = await self._retire_current_ingress()
            # Shutdown leaves no subscriber behind: the leave the retirement began is waited for here.
            await self._room_left()
            if not retirement.settled:
                # Genuinely still unresolved (e.g. a stuck conversion) --
                # retained, not cleared, so a later close() retry can
                # still find and rejoin this same ingress; reporting
                # released here would be a false claim of release.
                self._status = SessionStatus.FAILED
                issue = retirement.failure or "ingress did not settle before close"
                self._last_issue = issue
                return CloseResult(released=False, issues=(issue,))
        if self._service is None:
            self._status = SessionStatus.CLOSED
            return CloseResult(released=True)
        self._status = SessionStatus.CLOSING
        result = await self._service.close()
        if result.released:
            # Whoever is told of a kept take (the aligner, upload) hears of the last ones before shutdown goes
            # on. A service that did not release may never give a verdict, so it is not waited for.
            await self.verdicts_published()
            self._service = None
        self._status = SessionStatus.CLOSED if result.released else SessionStatus.FAILED
        if not result.released:
            self._last_issue = "close did not fully release: " + "; ".join(result.issues)
        return result

    def snapshot(self) -> CoordinatorSnapshot:
        return CoordinatorSnapshot(
            status=self._status,
            service=self._service.snapshot() if self._service is not None else None,
            active_operation=self._operation,
            context=self._context,
            issue=self._last_issue,
        )

    def readiness(self) -> tuple[bool, str | None]:
        """The real, current admission readiness -- the exact same check
        ``start_episode`` itself runs, exposed read-only so a caller
        publishing state (e.g. ``RecordingContext``) can report "not
        ready, because X" without duplicating or guessing at the
        underlying source/freshness logic.

        An open session whose beat stopped is not ready either, whatever the
        sources say: the recorder watches its own beat, and a take started
        while it is missing could look left behind to another machine. A
        take already being recorded is not interrupted for it; the recorder
        notes it on the take."""
        if self._service is not None and self._service.beat_silence() is not None:
            return False, SESSION_BEAT_STOPPED
        return self._readiness_check()

    # --- capture callbacks (synchronous, called directly from CaptureStatusMonitor) ---

    def on_capture_frame(self, frame: CaptureFrame) -> None:
        """Offers one raw tracking frame to the currently-active take's
        ingress, if any -- never blocks, never converts/decodes here (see
        ``RecordingIngress``). Validates the descriptor once per recording
        session and again whenever a frame brings another one, which is
        what a new capture session does while the recording session stays
        open; a descriptor mismatch disables recording tracking data
        until then (the primary gate is the injected
        ``readiness_check`` at ``start_episode`` time, see
        ``_open_storage_if_needed``/``start_episode`` -- this is a
        defensive backstop for a descriptor that changes mid-attempt,
        not the only check).

        Also re-runs the SAME readiness check on every accepted frame
        while a take is active; the LiveKit video feed runs it per video
        frame too, which is what notices tracking falling silent while
        video keeps arriving. See ``_check_still_ready_while_recording``."""
        if self._current_ingress is None:
            return
        self._check_still_ready_while_recording()
        description = frame.description
        # One capture session hands every frame the same object, so the comparison is made only when it changed.
        changed = description is not self._checked_descriptor and description != self._checked_descriptor
        if not self._tracking_descriptor_checked or changed:
            self._tracking_descriptor_checked = True
            self._checked_descriptor = description
            try:
                validate_tracking_descriptor(frame.description)
                self._tracking_supported = True
            except Exception as exc:  # noqa: BLE001 -- recorded, never raised into the capture callback
                self._tracking_supported = False
                self._last_issue = f"tracking descriptor unsupported for recording: {exc}"
        if not self._tracking_supported:
            return
        if description is not self._take_tracking_description:
            mock = mock_tracking_sources(description)
            if self._take_tracking_mock is None:
                self._take_tracking_mock = mock
            elif mock != self._take_tracking_mock:
                # A source that changed from generated to real (or back) mid-take cannot be labelled once.
                self.on_capture_lost("a tracking source changed between generated and real during the take")
                return
            self._take_tracking_description = description
        self._current_ingress.offer(frame)

    def _check_ready_after_video_frame(self) -> None:
        """The readiness check, run from the video feed at most once per ``_VIDEO_READINESS_INTERVAL_S``: video
        arrives far faster than a source can go stale, and each check reads the whole readiness state."""
        now = time.monotonic()
        if now - self._last_video_readiness_check < _VIDEO_READINESS_INTERVAL_S:
            return
        self._last_video_readiness_check = now
        self._check_still_ready_while_recording()

    def _check_still_ready_while_recording(self) -> None:
        """Forwards a required-source readiness failure discovered WHILE a
        take is active into the same retained-interruption path as
        ``on_capture_lost``/an ingress pipeline failure -- a take must
        never silently keep recording (or admit a normal Stop) once a
        source it depends on is no longer actually ready."""
        if self._current_ingress is None:
            return
        ready, reason = self._readiness_check()
        if not ready:
            self.on_capture_lost(reason or "a required source is no longer ready")

    def on_capture_lost(self, reason: str) -> None:
        """Called when the underlying capture attempt has terminated for
        real (``CaptureStatusMonitor``'s own terminal callback) or a
        required source has gone stale mid-take (see
        ``_check_still_ready_while_recording``) -- forwarded into the
        SAME retained-interruption mechanism as an ingress pipeline
        failure, so an active take that loses its capture source
        mid-recording is retained as recovery-required, never silently
        admitted to a normal Stop as if nothing happened. A take that has
        already been deliberately cut off for a normal save (no current
        ingress, or the episode has already moved on) is left alone --
        ``_settle_failed_episode_impl``'s own existing identity/ingress
        check already enforces that boundary, exactly as it does for an
        ingress-reported failure."""
        if self._current_ingress is None:
            return
        if not self._current_ingress.bound:
            # A take that is still starting has no episode to settle. Its ingress takes nothing more, and the
            # start refuses when it finds it closed.
            self._current_ingress.close()
            return
        if self._service is None or self._pending_interruption is not None:
            return
        episode = self._service.snapshot().episode
        if episode is None:
            return
        # Closes admission synchronously, right now -- the actual
        # settlement below still only runs via the retained-operation
        # retry path, but no further sample should be accepted into a
        # take already known to have lost its source.
        self._current_ingress.close()
        self._schedule_failure_settlement(self._service, episode.episode_id, f"capture lost: {reason}")
