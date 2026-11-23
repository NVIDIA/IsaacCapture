# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot state: what the robot app sends Isaac Capture, and the thread that sends it.

A robot description says which series of records a robot sends. The robot app
sends three: the arm's joints, the jaw opening and the single joint reads. The
description is made from the robot app's own settings, so the joint names and
limits are written in one place.

The session holder is the one thread that calls Isaac Capture for robot state.
It holds a session at the Teleop Session Server, the workstation program that
takes robot state and serves it to programs on that machine.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .config import RobotAppConfig
from .text import MAX_REASON_CHARS, printable

if TYPE_CHECKING:
    from ..protocol.messages import JointSample
    from .clock import Clock
    from .config import RobotStateConfig

_log = logging.getLogger("isaaccapture.examples.agentic_remote.robot_state")

ARM_SERIES = "arm"
JAWS_SERIES = "jaws"
JOINT_READS_SERIES = "joint_reads"
# The one joint of the jaws series: the opening, 0 closed and 1 open.
JAWS_JOINT = "jaws"
# The attribute "contract": the version of the three series' layout.
SERIES_CONTRACT = "1"

# One joint_reads record: per field a list with one entry for each joint read.
# "joint" is the joint's index, "valid" is 1.0 or 0.0.
JOINT_READS_FIELDS = (
    ("joint", ""),
    ("value", "rad"),
    ("t_start_mono_s", "s"),
    ("t_end_mono_s", "s"),
    ("valid", ""),
)

# What an error of Isaac Capture names as the description's source.
_SOURCE = "the robot app's file"

# The session's name at the Teleop Session Server.
APP_NAME = "AgenticRobotApp"
THREAD_NAME = "robot-app-robot-state"
# What RobotStateLink.state() returns.
OFF = "off"  # not started, or closed
ENTERING = "entering"  # an attempt to enter a session is under way
ENTERED = "entered"  # a session is entered: hand-overs are published
WAITING = "waiting"  # until the next attempt to enter a session
ENDED = "ended"  # an unexpected error ended the session holder

# The session is stepped this often; a step is what notices a lost session.
_STEP_PERIOD_S = 0.2
# The longest wait between two attempts to enter a session.
_RETRY_MAX_S = 5.0
# The tick rate asked of the Teleop Session Server; the robot app uses no tick.
_TICK_RATE_HZ = 5.0
# Longest close() waits, in real time, for the session holder's thread to end.
_JOIN_S = 5.0
# How many passes in a row must be refused before the server is said to take
# no robot state: one refused pass can be a session that is about to be lost.
_REFUSED_PASSES = 2
# A record that is not published again and again is counted once per this long.
_REPEATS_LOG_S = 1.0
# How many distinct texts are remembered as logged.
_TEXTS_KEPT = 64
_NUMBER = re.compile(r"\d+")


def _quoted(text: str) -> str:
    """The text as a TOML basic string."""
    out = []
    for char in text:
        if char in '\\"':
            out.append("\\" + char)
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


def description_text(config: RobotAppConfig, *, session_id: str, driver: str) -> str:
    """The robot description of this robot app, as TOML text.

    The arm's joints are the file's joint_names with the joint box of
    limits.recovery, the widest the robot app accepts. session_id is the robot
    app's session id of this run, driver what its WELCOME declares.
    """
    settings = config.robot_state
    rate_hz = 1.0 / settings.publish_period_s
    box = config.limits.recovery
    arm_joints = "\n".join(
        f'  {{ name = {_quoted(name)}, kind = "revolute", min = {low!r}, max = {high!r} }},'
        for name, low, high in zip(
            config.joint_names, box.joint_min, box.joint_max, strict=True
        )
    )
    fields = "\n".join(
        f'  {{ name = "{name}", kind = "numbers"'
        + (f', unit = "{unit}"' if unit else "")
        + " },"
        for name, unit in JOINT_READS_FIELDS
    )
    return f"""\
robot = {_quoted(config.robot_id)}

[attributes]
session_id = {_quoted(session_id)}
driver = {_quoted(driver)}
profile_id = {_quoted(config.profile_id)}
contract = "{SERIES_CONTRACT}"

[shapes.{JOINT_READS_SERIES}]
fields = [
{fields}
]

[series.{ARM_SERIES}]
shape = "joints"
rate_hz = {rate_hz!r}
stale_after_s = {settings.stale_arm_s!r}
joints = [
{arm_joints}
]

[series.{JAWS_SERIES}]
shape = "joints"
rate_hz = {rate_hz!r}
stale_after_s = {settings.stale_jaws_s!r}
joints = [
  {{ name = "{JAWS_JOINT}", kind = "gripper", min = 0.0, max = 1.0 }},
]

[series.{JOINT_READS_SERIES}]
shape = "{JOINT_READS_SERIES}"
rate_hz = {rate_hz!r}
stale_after_s = {settings.stale_joint_reads_s!r}
"""


def build_description(config: RobotAppConfig, *, session_id: str, driver: str) -> Any:
    """The robot description as Isaac Capture's RobotDescription.

    ValueError when Isaac Capture refuses it, for example a joint name it does
    not take. ImportError when the package has no robot state.
    """
    from isaaccapture.robot_state import (
        RobotDescriptionError,
        parse_robot_description,
    )

    text = description_text(config, session_id=session_id, driver=driver)
    try:
        return parse_robot_description(text, source=_SOURCE)
    except RobotDescriptionError as error:
        raise ValueError(f"the robot description cannot be built: {error}") from None


def whole_ns(seconds: float) -> int:
    """A time in seconds as whole nanoseconds, as a hand-over carries it."""
    return round(seconds * 1e9)


@dataclass(frozen=True)
class ArmReadings:
    """One hand-over: the readings the dispatcher gives the session holder.

    Every time is of the robot app's monotonic clock, in whole nanoseconds; a
    time that is None means its series has no reading.
    """

    # Per joint its newest valid read; 0.0 and False for a joint without one.
    arm_q: tuple[float, ...]
    arm_valid: tuple[bool, ...]
    arm_time_ns: int | None  # the read end of the oldest of those reads
    jaw_opening: float  # 0 closed .. 1 open; 0.0 when not valid
    jaw_valid: bool
    jaw_time_ns: int | None  # when the jaws were read
    # The single joint reads of the recent window, valid or not, and each
    # joint's newest valid read; oldest first.
    reads: tuple[JointSample, ...]
    reads_time_ns: int | None  # the newest read end among them
    made_ns: int  # when the dispatcher made the hand-over


class _NoHumanInput:
    """A pipeline without sources: the session reads no headset and no controller."""

    def get_leaf_nodes(self) -> list[Any]:
        return []

    def execute_pipeline(self, inputs: Any, context: Any = None) -> dict[str, Any]:
        return {}


def _reason(error: BaseException) -> str:
    """An error as one printable line."""
    return printable(str(error) or type(error).__name__, MAX_REASON_CHARS)


def _records(
    readings: ArmReadings,
) -> Iterator[tuple[str, Any, dict[str, Any]]]:
    """(series, values, keywords) of a hand-over's publish calls, in their order."""
    if readings.reads_time_ns is not None:
        reads = readings.reads
        values = {
            "joint": [float(read.joint) for read in reads],
            "value": [float(read.value) for read in reads],
            "t_start_mono_s": [float(read.t_start) for read in reads],
            "t_end_mono_s": [float(read.t_end) for read in reads],
            "valid": [1.0 if read.valid else 0.0 for read in reads],
        }
        yield JOINT_READS_SERIES, values, {"time_ns": readings.reads_time_ns}
    if readings.arm_time_ns is not None:
        keywords = {"valid": list(readings.arm_valid), "time_ns": readings.arm_time_ns}
        yield ARM_SERIES, list(readings.arm_q), keywords
    if readings.jaw_time_ns is not None:
        keywords = {"valid": [readings.jaw_valid], "time_ns": readings.jaw_time_ns}
        yield JAWS_SERIES, [readings.jaw_opening], keywords


class RobotStateLink:
    """The session holder: its thread sends the robot app's readings to Isaac Capture.

    The thread alone enters a session at the Teleop Session Server, steps it,
    publishes each hand-over once and enters again after a loss. Another
    thread calls offer() and nothing else while the app runs. The holder has
    no reference to the arm: a session that fails changes nothing there.
    """

    def __init__(
        self,
        endpoint: str,
        description: Any,
        settings: RobotStateConfig,
        clock: Clock,
        *,
        session_factory: Callable[[], Any] | None = None,
        poll_s: float = _STEP_PERIOD_S,
    ) -> None:
        """endpoint is the server's HOST:PORT, description Isaac Capture's
        RobotDescription of this robot app.

        session_factory() gives a session that is not entered; None: Isaac
        Capture's TeleopSession. The waits between attempts and the step
        period are counted on `clock`; poll_s, in real time, is the longest
        the thread waits before it reads the clock again.
        """
        self._endpoint = endpoint
        self._description = description
        self._retry_s = float(settings.retry_s)
        self._connect_timeout_s = float(settings.connect_timeout_s)
        self._clock = clock
        self._new_session = session_factory or self._teleop_session
        self._poll_s = float(poll_s)
        # Guards the four below; never held across a call into Isaac Capture.
        self._cond = threading.Condition()
        self._slot: ArmReadings | None = None  # the hand-over not yet published
        self._closing = False
        self._started = False
        self._state = OFF
        # The rest is the thread's own.
        self._unsent: dict[tuple[str, str], list[Any]] = {}
        self._repeats_told = clock.monotonic()
        self._thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)

    def session_options(self) -> dict[str, Any]:
        """The keywords of the session's TeleopSessionConfig, but for its mode."""
        return {
            "app_name": APP_NAME,
            "pipeline": _NoHumanInput(),
            "remote_endpoint": self._endpoint,
            "remote_tick_rate_hz": _TICK_RATE_HZ,
            "remote_connect_timeout_s": self._connect_timeout_s,
            "robot_description": self._description,
            "wait_for_headset": False,
        }

    def start(self) -> None:
        """Start the thread; it enters a session and publishes what is offered."""
        with self._cond:
            if self._closing:
                raise RuntimeError("the session holder was closed")
            if self._started:
                raise RuntimeError("the session holder was already started")
            self._started = True
        self._thread.start()

    def offer(self, readings: ArmReadings) -> None:
        """Hand the newest readings over; one not yet published is dropped.

        It waits for no call into Isaac Capture and never raises.
        """
        with self._cond:
            self._slot = readings
            if self._state == ENTERED:
                self._cond.notify()

    def state(self) -> str:
        """Where the session holder stands: OFF, ENTERING, ENTERED, WAITING or ENDED."""
        with self._cond:
            return self._state

    def close(self) -> None:
        """End the thread, which leaves the session; idempotent.

        Waits at most _JOIN_S for a call into Isaac Capture that is under way.
        """
        with self._cond:
            self._closing = True
            started = self._started
            self._cond.notify_all()
        if started and self._thread is not threading.current_thread():
            self._thread.join(_JOIN_S)
            if self._thread.is_alive():
                _log.warning(
                    "robot state: the session holder has not ended: a call into "
                    "Isaac Capture is under way"
                )

    # The session holder's thread

    def _teleop_session(self) -> Any:
        from isaaccapture.teleop_session_manager import (
            SessionMode,
            TeleopSession,
            TeleopSessionConfig,
        )

        options = self.session_options()
        return TeleopSession(TeleopSessionConfig(mode=SessionMode.REMOTE, **options))

    def _run(self) -> None:
        try:
            self._hold()
        except Exception as error:
            _log.error(
                "robot state: the session holder ended: %s; the robot app runs on "
                "without robot state",
                _reason(error),
                exc_info=error,
            )
            self._set_state(ENDED)
        else:
            self._set_state(OFF)

    def _set_state(self, state: str) -> None:
        with self._cond:
            self._state = state

    def _hold(self) -> None:
        """Enter a session, serve it, and enter again after a loss, until close()."""
        wait_s = self._retry_s
        told: set[str] = set()  # why no session was entered, since the last one
        while not self._closed():
            self._set_state(ENTERING)
            session = self._new_session()
            try:
                session.__enter__()
            except (OSError, RuntimeError) as error:
                self._no_session(_reason(error), told)
                self._wait(wait_s)
                wait_s = min(2.0 * wait_s, max(self._retry_s, _RETRY_MAX_S))
                continue
            lost: BaseException | None = None
            try:
                if self._closed():
                    return  # closed while the session was entered: left at once
                told.clear()
                wait_s = self._retry_s
                _log.info(
                    "robot state: entered a session at %s as robot '%s'",
                    self._endpoint,
                    getattr(self._description, "robot", ""),
                )
                self._set_state(ENTERED)
                self._serve(session)
            except (OSError, RuntimeError) as error:
                lost = error
            finally:
                self._leave(session)
            if lost is None:
                return  # closed
            _log.warning(
                "robot state: the session at %s was lost: %s; entering again",
                self._endpoint,
                _reason(lost),
            )
            self._wait(wait_s)
            wait_s = min(2.0 * wait_s, max(self._retry_s, _RETRY_MAX_S))

    def _closed(self) -> bool:
        with self._cond:
            return self._closing

    def _no_session(self, reason: str, told: set[str]) -> None:
        """Log why no session was entered; each distinct reason once."""
        kind = _NUMBER.sub("#", reason)
        if kind in told:
            return
        if len(told) >= _TEXTS_KEPT:
            told.clear()
        told.add(kind)
        _log.warning(
            "robot state: no session at %s: %s; trying again", self._endpoint, reason
        )

    def _wait(self, seconds: float) -> None:
        """Wait until `seconds` have passed on the clock, or the holder closes."""
        due = self._clock.monotonic() + seconds
        with self._cond:
            if not self._closing:
                self._state = WAITING
            while not self._closing:
                left = due - self._clock.monotonic()
                if left <= 0.0:
                    return
                self._cond.wait(min(left, self._poll_s))

    def _leave(self, session: Any) -> None:
        try:
            session.__exit__(None, None, None)
        except Exception:
            _log.debug("robot state: leaving the session raised", exc_info=True)

    def _serve(self, session: Any) -> None:
        """Step the session and publish each hand-over once, until close().

        An OSError or a RuntimeError of a session call means the session is lost.
        """
        step_due = self._clock.monotonic()
        refused = 0  # passes in a row in which a publish call returned False
        told = False  # that the server takes no robot state
        while True:
            with self._cond:
                if not self._closing and self._slot is None:
                    left = step_due - self._clock.monotonic()
                    if left > 0.0:
                        self._cond.wait(min(left, self._poll_s))
                if self._closing:
                    return
                readings, self._slot = self._slot, None
            now = self._clock.monotonic()
            if now >= step_due:
                session.step()
                step_due = now + _STEP_PERIOD_S
            if readings is None:
                continue
            if self._publish(session, readings):
                refused = 0
                continue
            if told:
                continue
            # A lost session refuses a record too: the step tells the two apart.
            session.step()
            step_due = self._clock.monotonic() + _STEP_PERIOD_S
            refused += 1
            if refused >= _REFUSED_PASSES:
                told = True
                _log.warning(
                    "robot state: the Teleop Session Server at %s takes no robot "
                    "state; nothing is published",
                    self._endpoint,
                )

    def _publish(self, session: Any, readings: ArmReadings) -> bool:
        """Publish one hand-over; False when a publish call returned False."""
        taken = True
        for series, values, keywords in _records(readings):
            try:
                taken &= bool(session.publish_robot_state(series, values, **keywords))
            except ValueError as error:
                self._not_published(series, _reason(error))
        self._tell_repeats()
        return taken

    def _not_published(self, series: str, text: str) -> None:
        """Log a record Isaac Capture refused: once, then counted."""
        kind = (series, _NUMBER.sub("#", text))
        known = self._unsent.get(kind)
        if known is not None:
            known[0] += 1
            known[1] = text
            return
        if len(self._unsent) >= _TEXTS_KEPT:
            self._unsent.clear()
        self._unsent[kind] = [0, text]
        _log.warning("robot state: series '%s' was not published: %s", series, text)

    def _tell_repeats(self) -> None:
        """Log how often each refused record was refused again; once per window."""
        now = self._clock.monotonic()
        if now - self._repeats_told < _REPEATS_LOG_S:
            return
        self._repeats_told = now
        for (series, _), known in self._unsent.items():
            count, text = known
            if count:
                known[0] = 0
                _log.warning(
                    "robot state: series '%s' was not published %d more times: %s",
                    series,
                    count,
                    text,
                )
