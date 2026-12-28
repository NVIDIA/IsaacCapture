# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Working command handlers for the browser's recording-command channel.

This module owns the structural payload parsing/validation and the small
batch-identity/elapsed-time/saved-count bookkeeping the frontend's wire
protocol needs on top of the real ``RecordingService`` -- ``RecordingContext``
is a thin wrapper around ``RecordingSessionCoordinator``
(``recording_session.py``), which owns the actual service instance. Real
episodes are written, checked and finalized through it; this module's own
job is just projecting its real facts into the existing wire snapshot
shape and translating a real rejection into the existing reply protocol.

A recording "batch" (the group of episodes sharing one batch_id) is a
concept scoped entirely to this module and its frontend counterpart -- it
is distinct from the capture server's own session (``/api/session``,
``CaptureStatusMonitor``) AND from ``RecordingService``'s own internal
session identity, which this module never touches or renames. There is no
``open_session``/``close_session`` action here -- the live recording strip
only ever rotates to a fresh batch via ``new_batch``, it never opens/
closes anything.
"""

from __future__ import annotations

import asyncio
import logging
import re
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from recording_service import (
    ConfigurationError,
    EpisodeResult,
    FrozenSessionError,
    RecordingPhase,
    SessionNotFoundError,
    StateError,
)

from .livekit_recording import own_start_refusal
from .recording_session import (
    MISPLACED_TAKE,
    PRACTICE_NOT_CLEARED,
    PRACTICE_NOT_NOTED,
    RECORDING_IN_THE_WAY,
    REJECTED_TAKE_NOT_RECOVERABLE,
    SESSION_GONE,
    SESSION_OPEN_ELSEWHERE,
    TAKES_BEING_CHECKED,
    CoordinatorBusyError,
    CoordinatorSnapshot,
    PendingTake,
    RecordingSessionCoordinator,
    SessionStatus,
    TakeHeld,
)
from .take_outcome import (
    CHECKING,
    FLAGGED,
    KEPT,
    NEEDS_SAME_SETUP,
    NOT_RECOVERABLE_ENCODER_RUNNING,
    QUARANTINED,
    REJECTED,
    REJECTED_DATA_KEPT,
    SETUP_NOT_KNOWN_YET,
    STILL_RUNNING_AFTER_KILL,
    STILL_RUNNING_AFTER_RETRY,
    STORAGE_SENTENCES,
    describe_pending,
    describe_result,
    encoder_held,
    needs_restart,
)

#: How many outcomes that came in after Record was offered again are listed for a batch.
_CHECKED_TAKES_LISTED = 50

#: Which of the batch's counts a take's outcome adds to; an outcome not listed (discarded, interrupted) adds to
#: none. "Saved" is good takes only: one the checks marked bad is counted as flagged or quarantined instead.
_COUNT_OF_OUTCOME = {
    KEPT: "saved_count",
    FLAGGED: "flagged_count",
    QUARANTINED: "quarantined_count",
    REJECTED: "rejected_count",
    REJECTED_DATA_KEPT: "rejected_count",
}

#: What a quarantine folder that cannot take a take needs, said wherever the recorder refuses because of it.
_QUARANTINE_FOLDER = {
    "quarantine location is a link": "is a link",
    "quarantine location is not a directory": "is a file, not a folder",
    "quarantine location is on another file system": "is on another disk than the recordings",
}
_QUARANTINE_FIX = "Make it a plain folder on the recordings disk."

#: Why a pending take could not be resolved, by what the recording service said. The service's own text names
#: directories and ids, so it stays in the log and the operator gets the sentence for its kind. A take that is
#: complete is never said to need discarding: the sentence says what it needs instead.
_PENDING_REFUSALS = (
    (
        "still marked WRITING",
        "This take was cut off while it was being written and cannot be recovered; discard it.",
    ),
    ("different configuration", NEEDS_SAME_SETUP),
    (
        "a discard of episode",
        "A discard of this take was started, so its data may be incomplete; discard it again to finish.",
    ),
    ("rejected by the integrity check", REJECTED_TAKE_NOT_RECOVERABLE),
    ("owned by another recorder", SESSION_OPEN_ELSEWHERE),
    ("is still running", "Work on this take is still running; try again in a moment."),
    ("no pending episode", "That take is no longer pending."),
    *(
        (
            marker,
            f"This take cannot be set aside: the quarantine folder in the recording output {problem}. "
            f"{_QUARANTINE_FIX} The take was left as it is; it can also be discarded.",
        )
        for marker, problem in _QUARANTINE_FOLDER.items()
    ),
)
#: A session that cannot be reopened: its frozen source declarations or required calibration files differ now.
_CANNOT_REOPEN = (
    "This take's session cannot be reopened under the current settings: its source declarations or calibration "
    "files have changed. The take was left on disk."
)
_SETTINGS_NOT_VALID = (
    "This take's session cannot be reopened while the station's recording settings are not valid; see the "
    "backend log. The take was left on disk."
)
_CANNOT_RESOLVE = "The take could not be resolved; see the backend log."
_NOT_PENDING = "That take is no longer pending."

#: A take that waits blocks the next one; said for every way the recorder reports it.
_TAKE_WAITING = (
    "A take is waiting to be recovered or discarded. Resolve it, or start a new batch, before recording."
)
#: What a start and a new batch are refused with when the take that waits is one whose encoder outlived a kill:
#: another discard may end it, and a restart of the backend does when that fails.
RESTART_BEFORE_RECORDING = (
    "A take is waiting whose video encoder was still running when it was stopped. Discard that take again; if "
    "that fails, restart the backend before recording again."
)
#: What they are refused with while this backend holds an encoder of the take that waits which a discard of the
#: take stops: "start a new batch" is no way out, since its session cannot be closed until then.
DISCARD_BEFORE_RECORDING = (
    "A take is waiting whose video encoder did not confirm that it stopped. Discard that take before recording."
)
DISCARD_BEFORE_NEW_BATCH = (
    "A take is waiting whose video encoder did not confirm that it stopped, so its session cannot be closed. "
    "Discard that take before starting a new batch."
)
_STILL_WRITING = "The take is still being written; try again in a moment."
#: The sentence for each refusal of a recording command, by a part of what the coordinator or the recording
#: service said. Their own texts are written for the log: they name recorder states, ids and directories, and
#: several end in whatever a lower layer raised. None of that is passed on.
_COMMAND_REFUSALS = (
    (
        PRACTICE_NOT_NOTED,
        "A practice batch was not started: this station could not note it on the recordings disk, so a restart "
        "would have recorded what follows as data. The batch is still a real batch. Check the recordings disk; "
        "the backend log says what failed.",
    ),
    (
        PRACTICE_NOT_CLEARED,
        "Practice was not ended: this station could not remove its note from the recordings disk, so a restart "
        "would have gone back to practice. The batch is still a practice batch. Check the recordings disk; the "
        "backend log says what failed.",
    ),
    ("recording session is closing", "The recorder is shutting down; no recording command is accepted."),
    ("service is closing or closed", "The recorder is shutting down; no recording command is accepted."),
    ("already in progress", "Another recording command is still running; try again in a moment."),
    ("already has a", "Another recording command is still running; try again in a moment."),
    ("recording session failed", "The recording session failed; use New batch before recording again."),
    ("a recording session (", "The recording session did not close; use New batch before recording again."),
    ("did not fully release", "The previous session did not close; restart the backend before recording again."),
    ("has not yet settled", _STILL_WRITING),
    ("did not settle", _STILL_WRITING),
    ("start was superseded", "Capture stopped being ready while the take was starting; try again."),
    (
        "could not hold what capture delivered",
        "The take took too long to start to keep everything captured meanwhile; try again.",
    ),
    ("no matching active episode", "That take is not the one being recorded."),
    ("no active episode", "That take is not the one being recorded."),
    (RECORDING_IN_THE_WAY, "Finish or discard the take being recorded first."),
    (TAKES_BEING_CHECKED, "Takes are still being checked. Try again when their outcomes are shown."),
    ("an episode is active", "Stop or discard the take being recorded first."),
    ("while RECOVERY_REQUIRED", _TAKE_WAITING),
    ("needs recovery", _TAKE_WAITING),
    ("unresolved pending episodes", _TAKE_WAITING),
    (
        "unreadable episode manifests",
        "This session holds a take record that cannot be read; start a new batch to record.",
    ),
    ("cannot start an episode while", "A take is still being started, recorded or finished."),
    ("cannot stop while", "That take is not being recorded any more."),
    ("cannot discard while", "That take is not being recorded any more."),
    ("no open recording session", "No recording session is open."),
    ("no open session", "No recording session is open."),
    ("no frozen source declarations", "This session cannot record; start a new batch."),
    ("owned by another recorder", "That session is open in another recorder."),
    ("calibration asset", "A calibration file this station requires is missing or changed; see the backend log."),
    ("quality-check configuration is invalid", "The quality-check configuration is invalid; see the backend log."),
    *(
        (
            marker,
            f"The quarantine folder in the recording output {problem}, so a take marked bad could not be set "
            f"aside. {_QUARANTINE_FIX}",
        )
        for marker, problem in _QUARANTINE_FOLDER.items()
    ),
)
_REFUSED = "The recorder refused the command; see the backend log."
_CONFIGURATION_REFUSED = "The recording configuration is not valid; see the backend log."
_COMMAND_FAILED = "The recording command failed; see the backend log."
#: How the coordinator begins its refusal of a start whose LiveKit video is not flowing; the reason follows.
_LIVEKIT_NOT_READY = "LiveKit video is not ready"


def _public_refusal(exc: Exception) -> str:
    """The sentence an operator reads for a refused recording command; what was raised stays in the log."""
    text = str(exc)
    # A take held by readiness or by the operator's gate is refused in a sentence written for the operator.
    if isinstance(exc, TakeHeld):
        return text
    if text.startswith(_LIVEKIT_NOT_READY):
        # The reason is passed on when the LiveKit recording code wrote it, and only as far as it wrote it:
        # what a room connection raised is not for the page.
        reason = own_start_refusal(text.removeprefix(_LIVEKIT_NOT_READY).removeprefix(": "))
        return f"{_LIVEKIT_NOT_READY}: {reason}." if reason else f"{_LIVEKIT_NOT_READY}; see the backend log."
    known = next((sentence for marker, sentence in _COMMAND_REFUSALS if marker in text), None)
    if known is not None:
        return known
    return _CONFIGURATION_REFUSED if isinstance(exc, ConfigurationError) else _REFUSED


def _public_failure(disk_problem: str | None, otherwise: str) -> str:
    """The sentence for a command that failed with something unexpected.

    A recordings disk that is full, over quota, read-only or not writable is said in words: it is the one
    failure an operator can act on. ``disk_problem`` is the recorder's word for it, which it gives only for a
    failure on a file under the recording output. Anything else gets ``otherwise``.
    """
    return STORAGE_SENTENCES.get(disk_problem or "", otherwise)


#: What the coordinator and the recording service raise on purpose to refuse a command. Anything else that
#: comes out of one is a failure.
RECORDER_REFUSALS = (CoordinatorBusyError, StateError, ConfigurationError)


def refusal_sentence(coordinator: RecordingSessionCoordinator, exc: BaseException, otherwise: str) -> str:
    """The sentence an operator reads when the coordinator would not start, stop or discard a take.

    For backend code that records takes of its own through the coordinator (the calibration tools): it words a
    refusal as the page's commands are answered, so a recorder's refusal is never worded a second way. A
    refusal raised on purpose is worded by its kind; anything else is a failure, named when the recordings disk
    caused it and ``otherwise`` when not. What was raised is the caller's to log and is never returned.
    """
    # Raised on purpose, it is of a kind that has a sentence. Anything else is told by what the disk refused.
    if isinstance(exc, RECORDER_REFUSALS):
        return _public_refusal(exc)
    return _public_failure(coordinator.recordings_disk_problem(exc), otherwise)


_logger = logging.getLogger(__name__)

#: Longest free-text task details a set_task command may carry.
MAX_TASK_DETAILS_CHARS = 1000


class RecordingCommandError(ValueError):
    """Raised for a malformed recording command -- a real protocol violation
    (wrong shape/type), not a business rejection."""


@dataclass(frozen=True)
class RecordingCommand:
    """One parsed, structurally valid recording command from the browser.
    ``operator_token`` is intentionally untyped/unvalidated here -- a
    missing, blank or malformed operator name is an ordinary business
    rejection (see ``normalize_operator``), not a protocol violation that
    should close the connection. ``control_token`` is likewise
    untyped/unvalidated -- apply()'s own check decides whether it actually
    matches the server's secret, not this parse step. ``repr=False`` so a
    logged/printed ``RecordingCommand`` never displays it."""

    request_id: str
    action: str
    payload: dict[str, Any]
    operator_token: object = None
    control_token: object = field(default=None, repr=False)


#: Bound for a normalized operator name (see normalize_operator and
#: apply()'s own gate).
_MAX_OPERATOR_LENGTH = 128


def normalize_operator(raw_value: object) -> str | None:
    """Normalizes the operator attribution name by trimming and replacing
    internal whitespace with a single underscore. Returns ``None``
    for anything that isn't a reasonably-sized string, or that normalizes
    to empty -- both are ordinary rejections, not protocol errors."""
    if not isinstance(raw_value, str) or len(raw_value) > _MAX_OPERATOR_LENGTH:
        return None
    normalized = re.sub(r"\s+", "_", raw_value.strip())
    return normalized or None


def _require_str(payload: dict[str, Any], field_name: str) -> None:
    """Raises unless ``payload[field_name]`` is a nonempty string."""
    value = payload.get(field_name)
    if not isinstance(value, str) or value == "":
        raise RecordingCommandError(f"payload.{field_name} must be a nonempty string")


def _require_str_type(payload: dict[str, Any], field_name: str) -> None:
    """Raises unless ``payload[field_name]`` is a string -- empty is a
    structurally valid value here, left to business-rule validation, not a
    protocol violation (an empty task text is an ordinary rejected
    outcome, not a reason to tear down the connection)."""
    if not isinstance(payload.get(field_name), str):
        raise RecordingCommandError(f"payload.{field_name} must be a string")


def _validate_set_task(payload: dict[str, Any]) -> None:
    """Requires a batch id and a string next-task instruction (any string,
    including empty -- whether empty text is acceptable is a business rule
    the handler decides, not a shape check), plus an optional string
    ``details`` of free-text context. This component only ever edits those,
    never a mode/catalog/metadata object."""
    _require_str(payload, "batch_id")
    _require_str_type(payload, "task")
    # Optional free-text details; absent means none, but a present value must be a string.
    if "details" in payload:
        _require_str_type(payload, "details")


def _validate_batch_target(payload: dict[str, Any]) -> None:
    """Requires a batch id -- used by the action that targets the batch alone (start)."""
    _require_str(payload, "batch_id")


def _validate_new_batch(payload: dict[str, Any]) -> None:
    """Requires a batch id, and takes ``practice``: whether the batch that starts is a practice batch, whose
    takes are never uploaded. It is a plain yes or no; left out, the batch is of the kind the one before it
    was, so that a page which does not know of practice batches cannot end one."""
    _require_str(payload, "batch_id")
    if "practice" in payload and not isinstance(payload["practice"], bool):
        raise RecordingCommandError("payload.practice must be true or false")


def _validate_episode_target(payload: dict[str, Any]) -> None:
    """Requires a batch id and an episode id -- used by actions that target one episode (stop/discard)."""
    _require_str(payload, "batch_id")
    _require_str(payload, "episode_id")


#: Per-action payload validators -- each checks exactly the fields that
#: action's real frontend caller sends (see recordingTypes.ts's
#: RecordingActions/RecordingBatchIdentity/RecordingEpisodeIdentity), not
#: a generic schema system.
_PAYLOAD_VALIDATORS: dict[str, Any] = {
    "set_task": _validate_set_task,
    "start_episode": _validate_batch_target,
    "stop_episode": _validate_episode_target,
    "discard_episode": _validate_episode_target,
    "new_batch": _validate_new_batch,
    # A pending take is named by its episode id, which holds its session: one of the open session and one of
    # an earlier session are resolved by the same two commands.
    "recover_pending": _validate_episode_target,
    "discard_pending": _validate_episode_target,
    "run_network_check": _validate_batch_target,
}


def parse_recording_command(raw: dict[str, Any]) -> RecordingCommand:
    """Validates the minimal required shape of a recording command,
    including the specific fields each action's real payload needs.

    Raises :class:`RecordingCommandError` for any missing/wrong-typed field
    or an unrecognized action -- the caller treats this the same as any
    other protocol violation on this socket."""
    request_id = raw.get("request_id")
    action = raw.get("action")
    payload = raw.get("payload")
    if not isinstance(request_id, str) or request_id == "":
        raise RecordingCommandError("request_id must be a nonempty string")
    if not isinstance(action, str) or action not in _PAYLOAD_VALIDATORS:
        # Deliberately doesn't echo the raw `action` value: a client could
        # put an arbitrary string (including a real control_token, hoping
        # it leaks back out through a log line) in this field instead of
        # the actual top-level control_token field.
        raise RecordingCommandError("unknown recording action")
    if not isinstance(payload, dict):
        raise RecordingCommandError("payload must be an object")
    _PAYLOAD_VALIDATORS[action](payload)
    return RecordingCommand(
        request_id=request_id,
        action=action,
        payload=payload,
        operator_token=raw.get("operator_token"),
        control_token=raw.get("control_token"),
    )


def _new_batch_id() -> str:
    """A fresh batch identity, distinct from the capture server's own session id."""
    return f"egocap-batch-{uuid.uuid4()}"


def control_token_valid(candidate: object, expected: str) -> bool:
    """Timing-safe comparison against the server's one generated secret.
    Rejects a non-``str``, wrong-length, or non-ASCII candidate before
    ``compare_digest`` itself, which raises ``TypeError`` on non-ASCII
    ``str`` input rather than just returning ``False``."""
    if not isinstance(candidate, str) or len(candidate) != len(expected) or not candidate.isascii():
        return False
    return secrets.compare_digest(candidate, expected)


def restart_needed(coordinator: RecordingSessionCoordinator) -> bool:
    """Whether the open session's take that holds the recorder is one only a restart of the backend lets go of:
    a video encoder of it outlived a kill, so it can be neither recovered nor discarded by this process."""
    return any(take.current and needs_restart(take.episode) for take in coordinator.pending_takes())


def encoder_holds_session(coordinator: RecordingSessionCoordinator) -> bool:
    """Whether this backend holds a video encoder of a take of the open session, so that the session cannot be
    closed: until that take is discarded or, when a restart is needed, until the backend is restarted."""
    return any(take.current and encoder_held(take.episode) for take in coordinator.pending_takes())


def held_by_encoder(coordinator: RecordingSessionCoordinator, to_discard: str, to_restart: str) -> str | None:
    """Which of two sentences says what a take that holds an encoder asks for before anything else is done: to
    be discarded, or the backend to be restarted. None when no encoder of the open session's takes is held."""
    if restart_needed(coordinator):
        return to_restart
    return to_discard if encoder_holds_session(coordinator) else None


def interrupted_take(service: Any) -> bool:
    """Whether the recording service (a snapshot of it, or None) holds a take that was interrupted and waits
    to be recovered or discarded. The service keeps such a take as its episode, but nothing is writing it."""
    return (
        service is not None and service.episode is not None and service.phase is RecordingPhase.RECOVERY_REQUIRED
    )


@dataclass
class RecordingContext:
    """Thin wrapper around one ``RecordingSessionCoordinator``: owns the
    web-protocol-only facts the coordinator itself has no reason to know
    about (the batch identity, confirmed-kept count, and the current
    episode's live elapsed-time basis), and projects the coordinator's
    real facts into the existing wire snapshot shape.

    Owned once for the whole backend process lifetime (same pattern as
    ``CaptureStatusMonitor``): constructed in app.py's lifespan, shared by
    every WebSocket connection via ``app.state.recording_context``. This
    keeps the active episode/task/totals intact across a reconnect and
    gives every viewer the same episode identity space. There is no
    terminal/closed state: ``new_batch`` rotates ``batch_id`` in place
    within this same owner rather than closing and requiring a restart.
    """

    coordinator: RecordingSessionCoordinator
    #: The one secret generated for this backend process (see app.py's
    #: lifespan) -- every mutating command must present it. repr=False so
    #: it never appears in a logged/printed RecordingContext.
    control_token: str = field(repr=False)
    #: Whether the frontend should prefill the operator entry field's DRAFT text from
    #: coordinator_snapshot.context.operator -- off by default (see station_config.py's
    #: auto_fill_operator_name). Never a signal to commit an operator automatically: that
    #: still always requires the operator's own explicit "Set operator" action.
    auto_fill_operator_name: bool = False
    #: Why station setup does not allow a take right now, or None when it does (see app.py's lifespan for
    #: what it checks). It decides admission and the readiness that is published, and never interrupts a
    #: take: a setup fact changing mid-take does not stop it, unlike a capture source going stale. It is asked
    #: on the event loop at any time, during a take too, so it must answer from memory.
    setup_gate: Callable[[], str | None] | None = field(default=None, repr=False)
    #: Brings up to date what another tool holds over the recorder, before the recording facts are read or a
    #: take is admitted. The calibration tools record their takes under a task text of their own and put the
    #: operator's back through this, so a calibration take ended from this page never lends its text to the
    #: next take. Called on the event loop at any time, so it must answer from memory and never raise.
    #: Keyword-only, so the fields after it keep their places for a caller that passes them by position.
    settle_tools: Callable[[], None] | None = field(default=None, repr=False, kw_only=True)
    #: Whether the time-aligned copy of the take named by an episode id was made, as the page words it, or
    #: None when nothing is known of that take (see auto_align.py's ``last_take_state``). Published under the
    #: last take's outcome. Called on the event loop at any time, so it must answer from memory.
    alignment: Callable[[str], dict[str, Any] | None] | None = field(default=None, repr=False, kw_only=True)
    #: Why CaptureServer's camera delivery check does not allow a take, or None. Like the setup gate it decides
    #: admission and never interrupts a take; it is not station downtime, because the verdict ages out by design.
    network_gate: Callable[[], str | None] | None = field(default=None, repr=False, kw_only=True)
    #: Asks CaptureServer to run its delivery check again; None when this backend has no capture connection to ask.
    run_network_check: Callable[[], Awaitable[None]] | None = field(default=None, repr=False, kw_only=True)
    batch_id: str = field(default_factory=_new_batch_id)
    #: The batch's takes by outcome. ``saved_count`` is good takes only; a take the checks marked bad adds to
    #: ``flagged_count`` or ``quarantined_count``, a rejected one (media removed or data kept) to
    #: ``rejected_count``. A take of an earlier session resolved from the page adds to none: it was not
    #: recorded in this batch.
    saved_count: int = 0
    flagged_count: int = 0
    quarantined_count: int = 0
    rejected_count: int = 0
    last_result: dict[str, Any] | None = None
    #: The batch's takes that are safe on disk and whose checks have not ended, in the order recorded.
    checking_takes: list[str] = field(default_factory=list)
    #: What the checks made of each take of the batch whose outcome came after Record was offered again and
    #: was not simply "kept", oldest first. Kept for the whole batch, so that a take rejected while the next
    #: one was recorded is still said when the operator looks; the newest are kept when there are very many.
    checked_takes: list[dict[str, Any]] = field(default_factory=list)
    #: The last take that a command of the page started, as opposed to one a tool recorded for itself.
    _own_take: str | None = field(default=None, repr=False)
    #: Monotonic clock basis (time.monotonic()) the current episode started
    #: at, or None when idle -- process-local, never serialized directly;
    #: used only to compute current_episode_elapsed_ms fresh at snapshot
    #: time. Set once the coordinator's own on_episode_started fires (not
    #: re-derived from the service, which has no live elapsed-time concept
    #: of its own -- only a finished EpisodeResult's duration_seconds).
    _episode_started_monotonic: float | None = field(default=None, repr=False)
    #: When the current episode stopped taking data (the coordinator's on_episode_ending), or None while it
    #: still does: the elapsed time published stands still from then until the take's result is known.
    _episode_ended_monotonic: float | None = field(default=None, repr=False)
    #: One event per viewer that asked to be woken (``watch``), set whenever ``revision`` advances.
    _watchers: set[asyncio.Event] = field(default_factory=set, repr=False)
    #: Bumped exactly once a real projection change has actually happened
    #: -- a plain counter, not a derived/hashed value. Two sources feed it:
    #: (1) the coordinator's own on_episode_started/on_episode_result/
    #: on_batch_rotated callbacks, or synchronously for set_task (see
    #: __post_init__ for why these are driven by the coordinator's own
    #: retained operation task rather than this wrapper's own code after
    #: an await); (2) snapshot()'s own plain equality check against
    #: ``_last_decision_state`` (phase/operation/readiness), which is what
    #: makes a mid-operation transition (STARTING/STOPPING/...) or a
    #: readiness change visible even though no discrete callback fires for
    #: either -- not a hash, not a timer, just a comparison run each time
    #: _observe() runs (each viewer's sender loop calls refresh() on every
    #: iteration; see preview_routes.py).
    revision: int = field(default=0, repr=False)
    #: The last (status, phase, active_operation, ready, reason, pending
    #: takes) tuple snapshot() observed -- compared on every call so a real
    #: change with no dedicated callback still advances ``revision``. None before the
    #: first snapshot() call, so that call always counts as a real first
    #: observation (not implicitly "no change").
    _last_decision_state: tuple[Any, ...] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Registers this wrapper's own projection-update methods as the
        coordinator's callbacks -- see their own docstrings for why this
        is what makes these updates survive a disconnecting requester AND
        cover the automatic mid-recording interruption path, which never
        goes through ``apply()`` at all: both paths already run inside the
        coordinator's own retained/shielded operation task, and these
        callbacks are invoked synchronously from within that same task,
        not a second independently-created one."""
        self.coordinator.on_episode_started = self._on_episode_started
        self.coordinator.on_episode_not_started = self._on_episode_not_started
        self.coordinator.on_episode_ending = self._on_episode_ending
        self.coordinator.on_episode_not_ended = self._on_episode_not_ended
        self.coordinator.on_episode_result = self._on_episode_result
        self.coordinator.on_batch_rotated = self._on_batch_rotated

    def watch(self) -> asyncio.Event:
        """An event set whenever the recording facts change, for a viewer's sender to wait on beside its own
        poll: a take that began, or stopped taking data, is then pushed at once. The caller clears the event
        before it reads ``revision`` and hands it back with ``unwatch``."""
        event = asyncio.Event()
        self._watchers.add(event)
        return event

    def unwatch(self, event: asyncio.Event) -> None:
        """Stop setting an event ``watch`` gave out; unknown events are ignored."""
        self._watchers.discard(event)

    def _changed(self) -> None:
        """Advance ``revision`` and wake every watching viewer: for a fact that changed at a known instant."""
        self.revision += 1
        for event in self._watchers:
            event.set()

    def _on_episode_started(self) -> None:
        """The take's data begins now: its elapsed time counts from here."""
        self._episode_started_monotonic = time.monotonic()
        self._episode_ended_monotonic = None
        self._changed()

    def _on_episode_not_started(self) -> None:
        """A take that was announced did not start: no take is running, and its refusal is in the reply."""
        self._episode_started_monotonic = None
        self._changed()

    def _on_episode_ending(self) -> None:
        """The take takes no more data: its elapsed time stands still while it is drained and finished."""
        if self._episode_started_monotonic is not None and self._episode_ended_monotonic is None:
            self._episode_ended_monotonic = time.monotonic()
            self._changed()

    def _on_episode_not_ended(self) -> None:
        """The take's stop or discard was refused: it is not being ended, so the page offers the command again."""
        if self._episode_ended_monotonic is not None:
            self._episode_ended_monotonic = None
            self._changed()

    def _on_episode_result(self, result: EpisodeResult) -> None:
        """Publish what became of a take: one just stopped, discarded or interrupted, or a pending one resolved.

        An interrupted take is published too, with the reason it waits, so the page can offer to recover or
        discard it instead of showing the previous take's outcome in its place.
        """
        # A take of an earlier session, resolved from the page, was not recorded in this batch: the page names
        # its session, since its number alone could be a take of this batch, and it adds to no count.
        earlier = result.session_id != self.coordinator.open_session_id()
        described = {**describe_result(result), "earlier_session": earlier}
        if result.episode_id in self.checking_takes:
            self._on_verdict(result, described)
            return
        self._episode_started_monotonic = None
        self.last_result = described
        if described["outcome"] == CHECKING:
            # Counted when its verdict is in, not now: nobody knows yet which count it adds to.
            self.checking_takes.append(result.episode_id)
        self._count(described)
        self._changed()

    def _count(self, described: dict[str, Any]) -> None:
        """Add a take to the count of the batch its outcome belongs to, if to any."""
        counted = _COUNT_OF_OUTCOME.get(described["outcome"])
        if counted is not None and not described["earlier_session"]:
            setattr(self, counted, getattr(self, counted) + 1)

    def _on_verdict(self, result: EpisodeResult, described: dict[str, Any]) -> None:
        """Publish the verdict of a take whose stop was answered before its checks had ended.

        Another take may be recording by now, so nothing of the current take's is touched. The verdict takes
        the place of the take's own "checking" where that is still what is shown, and one that is not simply
        "kept" is also listed for the batch, where a later take's result cannot displace it.
        """
        self.checking_takes.remove(result.episode_id)
        self._count(described)
        if self.last_result is not None and self.last_result["episode_id"] == result.episode_id:
            self.last_result = described
        if described["outcome"] != KEPT:
            self.checked_takes = [*self.checked_takes, described][-_CHECKED_TAKES_LISTED:]
        self._changed()

    def _on_batch_rotated(self) -> None:
        self.batch_id = _new_batch_id()
        self.saved_count = self.flagged_count = self.quarantined_count = self.rejected_count = 0
        self.last_result = None
        self.checking_takes = []
        self.checked_takes = []
        self._episode_started_monotonic = None
        self._changed()

    def _decision_state(
        self, coordinator_snapshot: CoordinatorSnapshot, ready: bool, reason: str | None
    ) -> tuple[Any, ...]:
        """The small, stable set of real facts that can change ready_to_record
        or the published phase/operation WITHOUT any discrete callback
        firing for the transition -- compared against the last-observed
        tuple on every ``snapshot()`` call (see ``revision``'s own
        docstring)."""
        service_snapshot = coordinator_snapshot.service
        phase_value = service_snapshot.phase.value if service_snapshot is not None else "IDLE"
        # The pending takes change with no callback either: a read of earlier sessions' manifests finds one, or
        # finds that one can be recovered now that the cameras are accepted.
        pending = tuple(
            (
                take.episode.episode_id,
                take.episode.storage_phase,
                take.episode.recoverable,
                take.episode.discard_requested,
                take.current,
                take.cameras_known,
            )
            for take in self.coordinator.pending_takes()
        )
        # The last take's alignment changes with no callback either: its copy is made in the background.
        alignment = self._last_alignment()
        return (
            coordinator_snapshot.status,
            phase_value,
            coordinator_snapshot.active_operation,
            ready,
            reason,
            pending,
            None if alignment is None else (alignment.get("state"), alignment.get("note")),
        )

    def _last_alignment(self) -> dict[str, Any] | None:
        """Whether the last take's time-aligned copy was made, as the aligner says it now; None with no last
        take, with no aligner, and for a take the aligner was not told of (one that was not kept)."""
        if self.alignment is None or self.last_result is None:
            return None
        return self.alignment(self.last_result["episode_id"])

    def _settle_tools(self) -> None:
        """Lets another tool put back what it holds over the recorder (see ``settle_tools``), when one does."""
        if self.settle_tools is not None:
            self.settle_tools()

    def _observe(self) -> tuple[CoordinatorSnapshot, tuple[Any, ...]]:
        """Reads the coordinator and advances ``revision`` if the decision state changed since the last look."""
        # Before the read, so the task text published is the operator's as soon as a tool's take has ended.
        self._settle_tools()
        coordinator_snapshot = self.coordinator.snapshot()
        ready, reason = self.coordinator.readiness()
        # Station setup outranks a capture reason: it is the earlier step, and fixing it is the operator's move.
        blocked = self.setup_block()
        if blocked is not None:
            ready, reason = False, blocked
        elif ready and self.network_gate is not None and (waiting := self.network_gate()) is not None:
            ready, reason = False, waiting
        decision_state = self._decision_state(coordinator_snapshot, ready, reason)
        if decision_state != self._last_decision_state:
            self._last_decision_state = decision_state
            # No viewer is woken for this: it is found by a viewer's own poll, which pushes it in the same
            # pass, and a reason that reads differently at every look must not keep every sender awake.
            self.revision += 1
        return coordinator_snapshot, decision_state

    def setup_block(self) -> str | None:
        """Why station setup does not allow a take right now, or None; None too when no gate is installed."""
        return self.setup_gate() if self.setup_gate is not None else None

    def refresh(self) -> None:
        """Notices a readiness or in-progress change that no callback announces. Each viewer's sender calls this
        every iteration, before it compares ``revision``, so such a change is pushed without any command."""
        self._observe()

    def snapshot(self) -> dict[str, Any]:
        """The current recording facts, in the wire shape the frontend's RecordingSnapshot parser expects."""
        coordinator_snapshot, decision_state = self._observe()
        status, phase_value, active_operation, ready, reason, _pending, _alignment = decision_state
        service_snapshot = coordinator_snapshot.service
        current_episode_id = None
        if service_snapshot is not None and service_snapshot.episode is not None:
            current_episode_id = service_snapshot.episode.episode_id
        elapsed_ms = self._elapsed_ms_now() if self._episode_started_monotonic is not None else None
        return {
            "batch_id": self.batch_id,
            "episode_phase": phase_value,
            "current_episode_id": current_episode_id,
            "current_episode_elapsed_ms": elapsed_ms,
            # True from the instant the take stopped taking data until its result is known: it is being
            # drained, sealed and checked, and the elapsed time above stands still.
            "current_episode_ending": elapsed_ms is not None and self._episode_ended_monotonic is not None,
            "task_text": coordinator_snapshot.context.task_text,
            "task_details": coordinator_snapshot.context.task_details,
            # The committed context's operator, exposed only as a PREFILL hint for the entry
            # field -- never used to admit a command: start_episode always requires the
            # browser's own operator_token and never reads this value. null when unconfigured
            # (empty string), matching the frontend's nullable-string convention.
            "default_operator": coordinator_snapshot.context.operator or None,
            # Whether the frontend may use default_operator to prefill the entry field's draft
            # text at all -- off by default. Even when true, the frontend must still require an
            # explicit "Set operator" action; this never means auto-commit.
            "auto_fill_operator_name": self.auto_fill_operator_name,
            # Whether this batch is a practice batch: its takes are marked so and never uploaded, and the page
            # says it for as long as the batch lasts.
            "practice": self.coordinator.practice,
            "saved_count": self.saved_count,
            "flagged_count": self.flagged_count,
            "quarantined_count": self.quarantined_count,
            "rejected_count": self.rejected_count,
            # With the take's alignment as it stands now: it goes on changing after the take's outcome is final.
            "last_result": self._published_last_result(),
            # Takes that are safe on disk and still being checked, and the outcomes that came in afterwards and
            # were not simply "kept" (see the fields).
            "checking_takes": list(self.checking_takes),
            "checked_takes": list(self.checked_takes),
            # Every take that waits for the operator: the open session's unresolved one (it blocks Record), takes
            # rejected for integrity whose data is still on disk, and what earlier sessions left behind. The same
            # two commands act on all of them; each row says which of the two it takes.
            "pending_takes": [
                describe_pending(take.episode, current=take.current, cameras_known=take.cameras_known)
                for take in self.coordinator.pending_takes()
            ],
            # Real command-admission readiness: the same phase==IDLE/no-
            # active-operation/not-closing conditions start_episode itself
            # enforces, PLUS the real injected readiness_check result (so
            # "no camera selected"/stale-input cases are reflected here
            # too, not just a loose phase-only proxy).
            "ready_to_record": (
                phase_value == "IDLE"
                and active_operation is None
                and status not in (SessionStatus.CLOSING, SessionStatus.FAILED)
                and ready
                and coordinator_snapshot.context.task_text.strip() != ""
            ),
            # Why a take would be refused right now, when station setup or a capture source is the cause;
            # null when ready, and null when only the task is missing (the page already says so).
            "not_ready_reason": None if ready else reason,
            # Lets a receiver drop a snapshot older than one it already
            # applied; restarts from 0 with the process, so a receiver
            # compares it only within one connection.
            "revision": self.revision,
        }

    def _published_last_result(self) -> dict[str, Any] | None:
        """The last take's result as the page is sent it: what became of the take, with ``alignment`` saying
        whether its time-aligned copy was made (None when the aligner has no word about that take). A station
        that aligns nothing sends the result without the field."""
        if self.last_result is None or self.alignment is None:
            return self.last_result
        return {**self.last_result, "alignment": self._last_alignment()}

    def snapshot_message(self) -> dict[str, Any]:
        """The proactive-push wire message carrying this context's current
        facts -- distinct from a ``recording_reply`` (which also carries a
        ``request_id``/outcome correlated to one command). Sent by each
        viewer's own sender loop on initial connect and whenever
        ``revision`` has advanced since that viewer's own last send,
        including a change made by a DIFFERENT viewer's command."""
        return {"type": "recording_snapshot", "snapshot": self.snapshot()}

    def _elapsed_ms_now(self) -> int:
        """Elapsed ms since the current episode's own monotonic start, as of
        right now, or as of when it stopped taking data -- 0 if none was ever
        started (defensive; both call sites only reach this with an active episode)."""
        if self._episode_started_monotonic is None:
            return 0
        until = time.monotonic() if self._episode_ended_monotonic is None else self._episode_ended_monotonic
        return int((until - self._episode_started_monotonic) * 1000)

    async def apply(self, command: RecordingCommand) -> tuple[str, str | None]:
        """Applies one command's real effect through the coordinator.

        Returns ``(outcome, reason)`` where ``outcome`` is ``"ok"`` or
        ``"rejected"`` and ``reason`` is a short human-readable string
        (always present when rejected, always ``None`` when accepted). A
        real rejection from the coordinator/service is translated into the
        same ordinary "rejected" outcome every other business rejection
        already uses here -- never a protocol error, never an unhandled
        exception.

        Checked first, before any other validation: a missing or wrong
        ``control_token`` is rejected before admission, for every action
        reaching this point (no per-action allowlist to keep in sync --
        every admitted command already mutates).

        This method itself does NOT update any projection state (no
        ``last_result``/``saved_count``/``batch_id``/elapsed-basis writes
        here) -- that happens via the coordinator's own callbacks (see
        ``__post_init__``), invoked from INSIDE the coordinator's own
        retained/shielded operation task. So even if THIS coroutine (the
        one a disconnecting requester's own task is awaiting) never
        resumes past its own ``await``, the projection update still
        happens, because it isn't this coroutine doing it.

        There is no frontend-visible "open session" command, but a
        committed batch/task is NOT the same thing as a live storage
        session: ``set_task`` and ``new_batch`` never require (or open)
        real storage -- only ``start_episode`` (Record) does, as the one
        place that actually needs current accepted sources and a
        committed instruction. See ``RecordingSessionCoordinator``'s own
        ``start_episode``/``set_task``/``new_batch`` docstrings."""
        if not control_token_valid(command.control_token, self.control_token):
            return "rejected", "Enter the current recording control token"
        if command.payload.get("batch_id") != self.batch_id:
            return "rejected", "no matching batch"
        # Attribution, not authentication -- the Origin check in
        # preview_routes.py is what restricts which pages can reach this channel.
        # Every action reaching this point already mutates (see
        # _PAYLOAD_VALIDATORS/parse_recording_command), so this is
        # unconditional, not a per-action list to keep in sync.
        operator = normalize_operator(command.operator_token)
        if operator is None:
            return "rejected", "Enter an operator name before using recording controls"
        try:
            if command.action == "set_task":
                # An ordinary rejected business outcome -- parse_recording_command
                # already confirmed this is a real string; empty content is
                # not a protocol violation.
                task = command.payload["task"]
                # Whitespace-only text is not a real instruction either.
                if task.strip() == "":
                    return "rejected", "task text cannot be empty"
                details = command.payload.get("details", "").strip()
                # Bounded so a stray paste cannot bloat every episode's metadata.
                if len(details) > MAX_TASK_DETAILS_CHARS:
                    return "rejected", f"details are limited to {MAX_TASK_DETAILS_CHARS} characters"
                self.coordinator.set_task(task, task_details=details)
                self._changed()
                return "ok", None
            if command.action == "start_episode":
                # A take freezes the task text it starts under, so a tool's own text must be gone by now: no
                # snapshot may have been read since that tool's take ended.
                self._settle_tools()
                # Said before the recorder is asked: its own refusal names a way out (start a new batch) that
                # a take whose encoder this backend holds does not have.
                held = held_by_encoder(self.coordinator, DISCARD_BEFORE_RECORDING, RESTART_BEFORE_RECORDING)
                if held is not None:
                    return "rejected", held
                if self.coordinator.snapshot().context.task_text.strip() == "":
                    return "rejected", "set a task before starting an episode"
                # Station setup decides admission here; it never stops a take already recording (see setup_gate).
                blocked = self.setup_block()
                if blocked is not None:
                    return "rejected", blocked
                # The coordinator asks readiness itself, once it has told whose take this is: what that changes
                # (capture restarting with the operator's glove calibration) is then the reason given. It
                # refuses in the readiness sentence, the one the snapshot publishes (``TakeHeld``).
                started = await self.coordinator.start_episode(operator)
                self._own_take = started.episode_id
                return "ok", None
            if command.action == "stop_episode":
                # A take started from the page is answered once it is safe on disk: Record is offered again
                # and the checks follow. A take a tool started is the tool's to judge, so its stop waits for
                # the verdict the tool reads.
                episode_id = command.payload["episode_id"]
                await self.coordinator.stop_episode(episode_id, wait_for_verdict=episode_id != self._own_take)
                return "ok", None
            if command.action == "discard_episode":
                await self.coordinator.discard_episode(command.payload["episode_id"])
                return "ok", None
            if command.action == "run_network_check":
                if self.run_network_check is None:
                    return "rejected", "this station has no network check to run"
                # A second decoder during a take or its start would load the host the take is recorded on.
                busy = self.coordinator.snapshot()
                if (
                    busy.active_operation is not None
                    or interrupted_take(busy.service)
                    or (busy.service is not None and busy.service.episode is not None)
                ):
                    return "rejected", "finish or stop the current take before running the network check"
                try:
                    await self.run_network_check()
                except Exception as exc:  # noqa: BLE001 -- no accepted session, a send timeout or a closed connection
                    _logger.warning("network test could not be requested: %s", exc)
                    return "rejected", "the network test could not be requested from CaptureServer"
                return "ok", None
            if command.action == "new_batch":
                # A genuinely active take must be explicitly stopped/
                # discarded first, never implicitly discarded by this
                # command -- but idle, recovery-required and failed are
                # all safe points to rotate from (enforced for real by
                # the coordinator itself).
                held = held_by_encoder(self.coordinator, DISCARD_BEFORE_NEW_BATCH, RESTART_BEFORE_RECORDING)
                if held is not None:
                    # Not tried: the session of such a take cannot be closed, and a new batch that fails to
                    # close it leaves the recording session failed, with nothing but a restart to follow.
                    return "rejected", held
                # The operator's own choice for the batch that starts. A page that does not say keeps the
                # kind: practice ends only by a command that says so outright.
                await self.coordinator.new_batch(practice=command.payload.get("practice"))
                return "ok", None
            if command.action in ("recover_pending", "discard_pending"):
                return await self._resolve_pending(command)
        except (CoordinatorBusyError, StateError, ConfigurationError) as exc:
            _logger.warning("recording command %s was refused: %s", command.action, exc)
            return "rejected", _public_refusal(exc)
        except Exception as exc:  # noqa: BLE001 -- e.g. a full disk or an unwritable output directory
            # Anything else must still reach the viewer as a reply; letting it escape would end the receiver
            # and close the socket with no answer. What was raised can name a directory, so it stays in the log.
            _logger.exception("recording command %s failed", command.action)
            return "rejected", _public_failure(self.coordinator.recordings_disk_problem(exc), _COMMAND_FAILED)
        raise AssertionError(f"unhandled recording action: {command.action}")

    async def _resolve_pending(self, command: RecordingCommand) -> tuple[str, str | None]:
        """Recover or discard one pending take, and answer with a deliberate reason when it is refused.

        "ok" means the recording service ran the step; what became of the take is in ``last_result``, which can
        again be an interrupted take when the step failed part-way.
        """
        episode_id = command.payload["episode_id"]
        listed: PendingTake | None = next(
            (take for take in self.coordinator.pending_takes() if take.episode.episode_id == episode_id), None
        )
        if listed is None:
            return "rejected", _NOT_PENDING
        discarding = command.action == "discard_pending"
        # Read before the step: afterwards the take's notes say the same whether this kill was the first.
        killed_before = needs_restart(listed.episode)
        if killed_before and not discarding:
            # Never recoverable. A discard goes through: the recorder tries again to stop the encoder.
            return "rejected", NOT_RECOVERABLE_ENCODER_RUNNING
        resolve = (
            self.coordinator.recover_episode
            if command.action == "recover_pending"
            else self.coordinator.discard_pending
        )
        try:
            await resolve(episode_id)
        except CoordinatorBusyError as exc:
            _logger.warning("%s of %s was refused: %s", command.action, episode_id, exc)
            # Some of the coordinator's refusals are sentences about this take; the rest are worded like any
            # other refused command.
            own = str(exc) in (MISPLACED_TAKE, REJECTED_TAKE_NOT_RECOVERABLE, SESSION_OPEN_ELSEWHERE, SESSION_GONE)
            return "rejected", str(exc) if own else _public_refusal(exc)
        except (StateError, ConfigurationError) as exc:
            _logger.warning("%s of %s was refused: %s", command.action, episode_id, exc)
            # Why the session could not be reopened is told apart by the error's type: the session is gone,
            # what it froze no longer matches, or the current settings themselves were refused.
            if isinstance(exc, SessionNotFoundError):
                return "rejected", SESSION_GONE
            if isinstance(exc, FrozenSessionError):
                return "rejected", _CANNOT_REOPEN
            if isinstance(exc, ConfigurationError):
                return "rejected", _SETTINGS_NOT_VALID
            if "different configuration" in str(exc) and not listed.cameras_known:
                # With no camera accepted there is nothing to compare the take's setup with.
                return "rejected", SETUP_NOT_KNOWN_YET
            known = next((reason for marker, reason in _PENDING_REFUSALS if marker in str(exc)), None)
            return "rejected", known or _CANNOT_RESOLVE
        except Exception as exc:  # noqa: BLE001 -- e.g. a full disk; the reply must still reach the viewer
            _logger.exception("%s of %s failed", command.action, episode_id)
            return "rejected", _public_failure(self.coordinator.recordings_disk_problem(exc), _CANNOT_RESOLVE)
        if discarding and any(
            take.episode.episode_id == episode_id and needs_restart(take.episode)
            for take in self.coordinator.pending_takes()
        ):
            # The recorder ran the discard and the encoder outlived the kill: the take still waits, which "ok"
            # would not say. Only a second kill that failed leaves the restart as the one thing to do.
            return "rejected", STILL_RUNNING_AFTER_RETRY if killed_before else STILL_RUNNING_AFTER_KILL
        return "ok", None


async def handle_recording_command(command: RecordingCommand, context: RecordingContext) -> dict[str, Any]:
    """Builds the real reply for one parsed command: applies its effect to
    ``context`` (and, through it, the real ``RecordingService``) and
    returns a correlated reply carrying the real outcome, rejection reason
    (if any), and the context's current, honest snapshot."""
    outcome, reason = await context.apply(command)
    return {
        "type": "recording_reply",
        "request_id": command.request_id,
        "outcome": outcome,
        "reason": reason,
        "snapshot": context.snapshot(),
    }
