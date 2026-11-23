# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Capture's robot state, read into Readings on the workstation.

The Teleop Session Server serves the robot state a robot app sends it on its
reader socket, a local socket for programs on its machine. A LibrarySource
asks the server on a thread of its own and keeps the newest Readings of one
robot. Isaac Capture is imported in one place, the function that connects.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

from ..protocol.messages import JointSample
from ..robot_app.robot_state import (
    ARM_SERIES,
    JAWS_SERIES,
    JOINT_READS_FIELDS,
    JOINT_READS_SERIES,
    SERIES_CONTRACT,
)
from ..robot_app.text import MAX_REASON_CHARS, printable
from .cross_check import disagreements
from .model import (
    ArmReading,
    JawReading,
    Readings,
    ReadingsError,
    ReadingsLost,
    ReadingsStale,
    ReadWindow,
)

_log = logging.getLogger("isaaccapture.examples.agentic_remote.readings")

# The variable run_workstation.sh gives every pane, and the socket's file name.
SOCKET_ENV = "AGENTIC_REMOTE_ROBOT_STATE_SOCKET"
SOCKET_NAME = "robot_state.sock"
THREAD_NAME = "agent-robot-state"
# How often a wait looks at the source, in real seconds.
_LOOK_S = 0.1
# Longest close() waits for the thread, in real seconds, on top of one fetch.
_JOIN_S = 2.0
# That Readings are not handed to the listeners is logged when it begins, and
# at most once per this long.
_WITHHELD_LOG_S = 1.0

# Why no readings are handed out; why_down() gives the first that applies.
NOT_IMPORTED = "Isaac Capture's robot state cannot be imported: {error}"
NOTHING_SERVES = (
    "nothing serves robot state at {path}: the Teleop Session Server does not "
    "run, or no robot app has sent it robot state yet (pane server)"
)
NO_ROBOT = (
    "the Teleop Session Server answers, but robot '{robot}' sends it no robot "
    "state: no robot app is connected, or another robot is (Isaac Capture's log "
    "names it)"
)
OTHER_SESSION = (
    "robot state is of session {served}, the robot connection's WELCOME is of "
    "{expected}"
)
TOO_OLD = "the arm reading is {age:.2f} s old, over {limit:g} s"
DISAGREE = "robot state and ROBOT_STATE disagree: {first}"
# Reasons for the cases those do not cover.
NOT_STARTED = "the robot state reader was not started"
CLOSED = "the robot state reader was closed"
ENDED = "the robot state reader ended: {error}"
OTHER_LAYOUT = (
    "robot '{robot}' sends robot state of layout '{served}'; this program reads "
    "layout '{read}'"
)
UNREADABLE = "the robot state of robot '{robot}' cannot be read: {error}"
NO_ARM = "robot '{robot}' has sent no arm reading yet"
NO_AGE = "the arm reading has no age: no clock estimate came with it"
NO_STATE = "no ROBOT_STATE to compare with ({error})"
NOT_VALID = "the arm reading has no valid value of joint(s) {joints}"


class ReadSettings(Protocol):
    """What a LibrarySource takes of the block robot_state of the agent's file."""

    poll_s: float
    answer_timeout_s: float
    max_age_s: float
    cross_check: bool


def default_socket_path(link_socket_path: str = "") -> str:
    """The reader socket's path when the agent's file names none.

    AGENTIC_REMOTE_ROBOT_STATE_SOCKET, else robot_state.sock in the folder of
    the robot link service's socket (link_socket_path; "" is its default path).
    """
    named = os.environ.get(SOCKET_ENV, "")
    if named:
        return named
    if not link_socket_path:
        from ..link_service.local import default_socket_path as link_default

        link_socket_path = link_default()
    return os.path.join(os.path.dirname(os.path.abspath(link_socket_path)), SOCKET_NAME)


def library_reader(socket_path: str, robot: str, timeout_s: float) -> Any:
    """Isaac Capture's reader of the reader socket, for this robot.

    It never raises for a server that does not run. ImportError when the
    package has no robot state.
    """
    from isaaccapture.robot_state import RobotState

    open_reader = RobotState.connect
    return open_reader(
        socket_path, robot=robot, timeout_s=timeout_s, auto_refresh=False
    )


class LibrarySource:
    """The newest Readings of one robot, fetched from the Teleop Session Server.

    One thread fetches every settings.poll_s. Every method may be called from
    any thread. latest() and why_down() never wait for the server.
    """

    def __init__(
        self,
        socket_path: str | os.PathLike[str],
        robot: str,
        session_id: str,
        settings: ReadSettings,
        *,
        state: Callable[[], tuple[Any, float]] | None = None,
        reader_factory: Callable[[str, str, float], Any] | None = None,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        """robot and session_id are those of the robot connection's WELCOME.

        state() gives the newest ROBOT_STATE and its arrival, and raises when
        there is none; None switches the comparison with ROBOT_STATE off.
        reader_factory(socket_path, robot, timeout_s) makes the reader; None
        takes Isaac Capture's.
        """
        self.socket_path = os.fspath(socket_path)
        self.robot = robot
        self._settings = settings
        self._state = state
        self._reader_factory = reader_factory or library_reader
        self._monotonic_ns = monotonic_ns
        self._cond = threading.Condition()
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._reader: Any = None
        self._expected = session_id
        self._closed = False
        self._import_error = ""
        self._ended = ""
        # Of the newest fetch.
        self._reachable = False
        self._served = False
        self._session = ""
        self._problem = ""
        self._readings: Readings | None = None
        self._key: tuple[Any, ...] | None = None  # what makes Readings new
        self._changes = 0  # Readings made so far
        self._withheld = 0  # of those, the ones no listener got
        self._handing_on = True  # False while new Readings are withheld
        self._withheld_logged: float | None = None
        self._listeners: tuple[Callable[[Readings], None], ...] = ()

    def open_reader(self) -> bool:
        """Make the reader of the reader socket; start() calls it.

        False for a package without robot state; why_down() then says so. A
        caller that starts no thread fetches with poll().
        """
        with self._cond:
            if self._closed:
                raise RuntimeError(CLOSED)
            if self._reader is not None or self._import_error:
                raise RuntimeError("the robot state reader was already started")
        try:
            reader = self._reader_factory(
                self.socket_path, self.robot, self._settings.answer_timeout_s
            )
        except ImportError as error:
            with self._cond:
                self._import_error = _reason(error)
                self._cond.notify_all()
            return False
        with self._cond:
            self._reader = reader
        return True

    def start(self) -> None:
        """Connect to the reader socket and start the thread that fetches."""
        if not self.open_reader():
            return
        thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
        with self._cond:
            self._thread = thread
        thread.start()

    def close(self) -> None:
        """End the thread and leave the server; nothing is handed out afterwards."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._readings = self._key = None
            thread, reader = self._thread, self._reader
            self._cond.notify_all()
        self._halt.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(self._settings.answer_timeout_s + _JOIN_S)
        if reader is not None:
            reader.close()

    def expect_session(self, session_id: str) -> None:
        """Take the session id of a newer WELCOME as the one robot state must name."""
        with self._cond:
            self._expected = session_id

    def add_listener(self, fn: Callable[[Readings], None]) -> None:
        """Call fn(readings) for every new Readings from now on.

        Only for Readings of the WELCOME's session that agree with ROBOT_STATE,
        whatever their age. fn runs on the source's thread and must not block.
        """
        with self._cond:
            self._listeners = (*self._listeners, fn)

    @property
    def withheld(self) -> int:
        """How many new Readings no listener got: another session, or no agreement."""
        with self._cond:
            return self._withheld

    def arm_age_s(self) -> float | None:
        """How old the newest arm reading is; None without readings or an age.

        For measuring: the readings are held against nothing, and it never
        waits.
        """
        with self._cond:
            readings = self._readings
        return None if readings is None else readings.arm_age_s(self._monotonic_ns())

    def latest(self, max_age_s: float | None) -> Readings:
        """The newest Readings; never blocks.

        ReadingsLost when nothing serves them. ReadingsStale when they are of
        another session than the WELCOME's, when the arm reading is older than
        max_age_s (None: any age), and when they disagree with ROBOT_STATE. A
        joint without a valid read is no reason to raise.
        """
        kind, why, readings = self._why(max_age_s)
        if kind is not None:
            raise kind(why)
        return readings

    def why_down(self) -> str:
        """Why latest(settings.max_age_s) would raise; "" when it would not."""
        return self._why(self._settings.max_age_s)[1]

    def wait_change(self, timeout_s: float) -> None:
        """Return at the next new Readings, at a close or after timeout_s."""
        end = time.monotonic() + timeout_s
        with self._cond:
            seen = self._changes
            while self._changes == seen and not self._closed:
                left = end - time.monotonic()
                if left <= 0:
                    return
                self._cond.wait(min(left, _LOOK_S))

    def wait_ready(self, timeout_s: float) -> Readings:
        """Wait for Readings that latest(settings.max_age_s) gives, every joint valid.

        After timeout_s real seconds, and at once when no later fetch can
        help, ReadingsLost or ReadingsStale with the reason.
        """
        end = time.monotonic() + timeout_s
        while True:
            with self._cond:
                seen = self._changes
                final = bool(self._closed or self._import_error or self._ended)
            kind, why, readings = self._why(self._settings.max_age_s)
            if kind is None:
                missing = [j for j, ok in enumerate(readings.arm.valid) if not ok]
                if not missing:
                    return readings
                joints = ", ".join(str(joint) for joint in missing)
                kind, why = ReadingsStale, NOT_VALID.format(joints=joints)
            left = end - time.monotonic()
            if final or left <= 0:
                raise kind(why)
            with self._cond:
                if self._changes == seen and not self._closed:
                    self._cond.wait(min(left, _LOOK_S))

    def poll(self) -> None:
        """One fetch from the server; the source's thread calls it every poll_s.

        One fetch is one snapshot of the server: its readings belong together.
        """
        reader = self._reader
        if reader is None:
            return
        answered = bool(reader.refresh())
        description = reader.description() if answered else None
        served = description is not None and bool(reader.connected)
        session, problem, fetched = "", "", None
        if served:
            attributes = dict(description.attributes)
            session = attributes.get("session_id", "")
            layout = attributes.get("contract", "")
            if layout != SERIES_CONTRACT:
                problem = OTHER_LAYOUT.format(
                    robot=self.robot, served=layout, read=SERIES_CONTRACT
                )
            else:
                try:
                    fetched = self._fetch(reader, description.robot, session)
                # A robot that has the series in another shape.
                except (KeyError, ValueError) as error:
                    problem = UNREADABLE.format(robot=self.robot, error=_reason(error))
        new = None
        with self._cond:
            if self._closed:
                return
            self._reachable, self._served = answered, served
            self._session, self._problem = session, problem
            if fetched is None:
                self._readings = self._key = None
            elif fetched[1] != self._key:
                new, self._key = fetched
                self._readings = new
                self._changes += 1
            listeners, expected = self._listeners, self._expected
            self._cond.notify_all()
        if new is None:
            return
        why = _other_session(new.session_id, expected) or self._disagrees(new)
        if self._withhold(why):
            return
        for listener in listeners:
            try:
                listener(new)
            except Exception:
                _log.exception("a readings listener failed")

    def _withhold(self, why: str) -> bool:
        """Whether new Readings stay with the source; logged when that begins."""
        with self._cond:
            began = bool(why) and self._handing_on
            self._handing_on = not why
            if not why:
                return False
            self._withheld += 1
            now = time.monotonic()
            last = self._withheld_logged
            if not began or (last is not None and now - last < _WITHHELD_LOG_S):
                return True
            self._withheld_logged = now
        _log.warning("robot state: readings are not handed on: %s", why)
        return True

    def _disagrees(self, readings: Readings) -> str:
        """Why the Readings are not those of ROBOT_STATE's robot; "" when they are."""
        if self._state is None or not self._settings.cross_check:
            return ""
        try:
            robot_state = self._state()[0]
        # The link raises while it has no ROBOT_STATE or is lost.
        except Exception as error:
            differs = [NO_STATE.format(error=_reason(error))]
        else:
            differs = disagreements(readings, robot_state)
        return DISAGREE.format(first=differs[0]) if differs else ""

    def _fetch(
        self, reader: Any, robot: str, session: str
    ) -> tuple[Readings, tuple[Any, ...]] | None:
        """The Readings of the reader's snapshot and what tells them from others.

        None without an arm reading. Nothing of an earlier snapshot is in them.
        """
        # A record's arrival at the server is counted back from a clock value
        # read before the read: it is then never later than the true arrival.
        taken = self._monotonic_ns()
        arm = reader.joints(ARM_SERIES, allow_stale=True)
        before_jaws = self._monotonic_ns()
        jaws = reader.joints(JAWS_SERIES, allow_stale=True)
        window = reader.record(JOINT_READS_SERIES, allow_stale=True)
        if arm is None:
            return None
        readings = Readings(
            robot=robot,
            session_id=session,
            arm=_arm(arm, taken),
            jaws=None if jaws is None else _jaws(jaws, before_jaws),
            window=None if window is None else _window(window),
            taken_ws_mono_ns=taken,
        )
        key = (session, *(_record_key(part) for part in (arm, jaws, window)))
        return readings, key

    def _why(
        self, max_age_s: float | None
    ) -> tuple[type[ReadingsError] | None, str, Readings | None]:
        """(the error's class, the reason, None), or (None, "", the Readings)."""
        with self._cond:
            started = self._reader is not None
            closed, import_error, ended = self._closed, self._import_error, self._ended
            reachable, served = self._reachable, self._served
            session, expected = self._session, self._expected
            problem, readings = self._problem, self._readings
        if import_error:
            return ReadingsLost, NOT_IMPORTED.format(error=import_error), None
        if closed:
            return ReadingsLost, CLOSED, None
        if ended:
            return ReadingsLost, ENDED.format(error=ended), None
        if not started:
            return ReadingsLost, NOT_STARTED, None
        if not reachable:
            return ReadingsLost, NOTHING_SERVES.format(path=self.socket_path), None
        if not served:
            return ReadingsLost, NO_ROBOT.format(robot=self.robot), None
        if problem:
            return ReadingsLost, problem, None
        why = _other_session(session, expected)
        if why:
            return ReadingsStale, why, None
        if readings is None:
            return ReadingsLost, NO_ARM.format(robot=self.robot), None
        if max_age_s is not None:
            age = readings.arm_age_s(self._monotonic_ns())
            if age is None:
                return ReadingsStale, NO_AGE, None
            if age > max_age_s:
                return ReadingsStale, TOO_OLD.format(age=age, limit=max_age_s), None
        why = self._disagrees(readings)
        if why:
            return ReadingsStale, why, None
        return None, "", readings

    def _run(self) -> None:
        try:
            while not self._halt.is_set():
                self.poll()
                self._halt.wait(self._settings.poll_s)
        except Exception as error:
            _log.exception("robot state: the reader thread ended: %s", _reason(error))
            with self._cond:
                self._ended = _reason(error)
                self._readings = self._key = None
                self._cond.notify_all()


def _reason(error: BaseException) -> str:
    """An error as one printable line."""
    text = error.args[0] if isinstance(error, KeyError) and error.args else error
    return printable(str(text) or type(error).__name__, MAX_REASON_CHARS)


def _other_session(served: str, expected: str) -> str:
    """Why robot state of this session is not the WELCOME's; "" when it is."""
    if served == expected:
        return ""
    return OTHER_SESSION.format(served=_short(served), expected=_short(expected))


def _short(session_id: str) -> str:
    return session_id[:8] or "(none)"


def _record_key(reading: Any) -> tuple[int, int] | None:
    if reading is None:
        return None
    return int(reading.sequence), int(reading.sample_time_ns)


def _received(reading: Any, before_ns: int) -> int:
    """When the record reached the server, on this machine's monotonic clock.

    The reading's own receive time. A reader that gives none: the clock read
    before the read less the receive age, which is never after the arrival.
    """
    received = _whole_ns(getattr(reading, "receive_time_ns", None))
    if received is not None:
        return received
    return before_ns - round(reading.receive_age_s * 1e9)


def _sent(reading: Any) -> int | None:
    """When the robot app handed the record over, on its monotonic clock."""
    return _whole_ns(getattr(reading, "publish_time_ns", None))


def _whole_ns(value: Any) -> int | None:
    """A time in whole ns above 0; None for anything else."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _position(joint: Any) -> float | None:
    """A joint's position; None when it is not valid."""
    position = float(joint.position)
    return position if joint.valid and math.isfinite(position) else None


def _arm(reading: Any, before_ns: int) -> ArmReading:
    q = tuple(_position(joint) for joint in reading.joints)
    return ArmReading(
        q=q,
        valid=tuple(value is not None for value in q),
        sample_robot_mono_ns=int(reading.sample_time_ns),
        age_s=reading.age_s,
        received_ws_mono_ns=_received(reading, before_ns),
        sequence=int(reading.sequence),
        clock_two_way=bool(reading.clock_two_way),
        sent_robot_mono_ns=_sent(reading),
    )


def _jaws(reading: Any, before_ns: int) -> JawReading:
    joints = tuple(reading.joints)
    if not joints:
        raise ValueError(f"a record of the series '{JAWS_SERIES}' holds no joint")
    opening = _position(joints[0])
    return JawReading(
        opening=opening,
        valid=opening is not None,
        sample_robot_mono_ns=int(reading.sample_time_ns),
        age_s=reading.age_s,
        received_ws_mono_ns=_received(reading, before_ns),
        sequence=int(reading.sequence),
        sent_robot_mono_ns=_sent(reading),
    )


def _window(record: Any) -> ReadWindow:
    """The single joint reads of a joint_reads record; ValueError for another shape."""
    values = getattr(record, "values", None)
    names = [name for name, _ in JOINT_READS_FIELDS]
    try:
        columns = [values[name] for name in names]
        reads = tuple(_sample(*row) for row in zip(*columns, strict=True))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"a record of the series '{JOINT_READS_SERIES}' is not one list per "
            f"field, all of one length ({', '.join(names)}): {_reason(error)}"
        ) from None
    return ReadWindow(
        reads=reads,
        sample_robot_mono_ns=int(record.sample_time_ns),
        age_s=record.age_s,
    )


def _sample(
    joint: Any, value: Any, t_start: Any, t_end: Any, valid: Any
) -> JointSample:
    if int(joint) != joint:
        raise ValueError(f"{joint!r} is no joint index")
    return JointSample(
        int(joint), float(value), float(t_start), float(t_end), bool(valid)
    )
