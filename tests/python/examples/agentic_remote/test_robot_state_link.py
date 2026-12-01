# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The session holder: the robot app's thread that sends its readings to Isaac Capture.

A stand-in takes the place of Isaac Capture's session, so no test here needs
the package. The holder counts its waits on a fake clock that moves only when
a test moves it.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from isaaccapture_examples.agentic_remote.protocol.messages import JointSample
from isaaccapture_examples.agentic_remote.robot_app import robot_state
from isaaccapture_examples.agentic_remote.robot_app.clock import FakeClock
from isaaccapture_examples.agentic_remote.robot_app.config import RobotAppConfig
from isaaccapture_examples.agentic_remote.robot_app.robot_state import (
    ARM_SERIES,
    JAWS_SERIES,
    JOINT_READS_SERIES,
    ArmReadings,
    RobotStateLink,
)

LOGGER = "isaaccapture.examples.agentic_remote.robot_state"
ENDPOINT = "192.0.2.7:47999"  # never dialed: a stand-in takes the session's place
ROBOT = "sim-arm"
WAIT_S = 10.0  # real seconds a test gives the holder's thread before it fails
POLL_S = 0.002  # how often, in real time, the holder's thread reads the clock
BUSY = "busy: another robot app is connected to this Teleop Session Server"
NO_ANSWER = f"Teleop Session Server at {ENDPOINT} was not ready after 2 s"
LOST = "Remote session lost: no messages for 3005 ms"
SERIES = [JOINT_READS_SERIES, ARM_SERIES, JAWS_SERIES]


def until(done: Callable[[], Any], what: str) -> None:
    """Wait in real time until done() holds."""
    end = time.monotonic() + WAIT_S
    while not done():
        assert time.monotonic() < end, f"{what} did not come true"
        time.sleep(0.001)


class WatchedClock(FakeClock):
    """A fake clock that counts how often the session holder's thread reads it."""

    def __init__(self) -> None:
        super().__init__()
        self._seen = threading.Condition()
        self._reads = 0

    def monotonic(self) -> float:
        now = super().monotonic()
        if threading.current_thread().name == robot_state.THREAD_NAME:
            with self._seen:
                self._reads += 1
                self._seen.notify_all()
        return now

    def settle(self) -> None:
        """Wait until the holder has read the clock as it stands and acted on it.

        The second read from here on gives the holder the time of this moment;
        what that time makes due is done before the read after it.
        """
        with self._seen:
            target = self._reads + 4
            assert self._seen.wait_for(lambda: self._reads >= target, WAIT_S), (
                "the session holder does not read the clock"
            )

    def move(self, seconds: float) -> None:
        """Advance the clock and let the holder act on the new time."""
        self.advance(seconds)
        self.settle()


class Session:
    """Stands in for Isaac Capture's TeleopSession; it notes every call."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.entered = self.left = False
        self.steps = 0

    def __enter__(self) -> Session:
        world = self.world
        world.entered_at.append(world.clock.monotonic())
        world.hang.wait(WAIT_S)
        if world.enter_errors:
            raise world.enter_errors.pop(0)
        self.entered = True
        return self

    def __exit__(self, *exc: Any) -> None:
        self.left = True
        if self.world.leave_error is not None:
            raise self.world.leave_error

    def step(self) -> None:
        assert self.entered and not self.left, "a step outside the session"
        self.steps += 1
        self.world.calls.append(("step",))
        if self.world.step_error is not None:
            error, self.world.step_error = self.world.step_error, None
            raise error

    def publish_robot_state(self, series: str, values: Any, **keywords: Any) -> bool:
        assert self.entered and not self.left, "a record outside the session"
        self.world.calls.append((series, values, keywords))
        error = self.world.publish_errors.get(series)
        if error is not None:
            raise error
        return self.world.taken


class World:
    """One session holder, its clock and the stand-in sessions it is given."""

    def __init__(self) -> None:
        self.clock = WatchedClock()
        self.settings = RobotAppConfig.default().robot_state
        self.sessions: list[Session] = []
        self.entered_at: list[float] = []  # the clock at each attempt to enter
        self.enter_errors: list[Exception] = []  # raised by the next attempts
        self.hang = threading.Event()  # cleared: an attempt to enter waits
        self.hang.set()
        self.step_error: Exception | None = None  # raised by the next step
        self.publish_errors: dict[str, Exception] = {}  # raised per series
        self.leave_error: Exception | None = None
        self.taken = True  # what a publish call returns
        self.calls: list[tuple[Any, ...]] = []  # steps and records, in order
        description = type("Description", (), {"robot": ROBOT})()
        self.link = RobotStateLink(
            ENDPOINT,
            description,
            self.settings,
            self.clock,
            session_factory=self._session,
            poll_s=POLL_S,
        )

    def _session(self) -> Session:
        self.sessions.append(Session(self))
        return self.sessions[-1]

    def records(self) -> list[tuple[Any, ...]]:
        """The publish calls so far, in order."""
        return [call for call in self.calls if call[0] != "step"]

    def steps(self) -> int:
        return sum(1 for call in self.calls if call[0] == "step")

    def start(self) -> Session:
        """Start the holder; the session it entered."""
        self.link.start()
        return self.wait_entered(1)

    def wait_attempts(self, count: int) -> None:
        """Wait until the holder's attempt number `count` to enter a session is over.

        A failed attempt is over when its pause has begun. The holder reads the
        clock for the pause after it has logged the failure, so a clock moved
        sooner would move the pause's start with it.
        """
        until(
            lambda: (
                len(self.entered_at) >= count
                and self.link.state() != robot_state.ENTERING
            ),
            f"the end of attempt {count}",
        )

    def wait_entered(self, count: int) -> Session:
        """Wait until the holder serves its session number `count`."""
        until(
            lambda: (
                len(self.sessions) >= count
                and self.sessions[count - 1].entered
                and self.link.state() == robot_state.ENTERED
            ),
            f"session {count} entered",
        )
        return self.sessions[count - 1]

    def publish(self, readings: ArmReadings, records: int) -> None:
        """Offer one hand-over and wait until `records` more records were published."""
        target = len(self.records()) + records
        self.link.offer(readings)
        until(lambda: len(self.records()) >= target, f"{records} more records")
        self.clock.settle()

    def close(self) -> None:
        self.hang.set()
        self.link.close()


@pytest.fixture
def world() -> Iterator[World]:
    made = World()
    yield made
    made.close()
    left = [t.name for t in threading.enumerate() if t.name == robot_state.THREAD_NAME]
    assert left == [], "the session holder's thread did not end"


def hand_over(number: int = 0, **changes: Any) -> ArmReadings:
    """A hand-over whose three series were measured at three different times."""
    at = 100.0 + number
    reads = (
        JointSample(0, 0.25 + number, at + 0.010, at + 0.018, True),
        JointSample(1, 0.0, at + 0.020, at + 0.028, False),
        JointSample(1, -0.5, at + 0.030, at + 0.038, True),
    )
    fields = {
        "arm_q": (0.25 + number, -0.5, 0.0),
        "arm_valid": (True, True, False),
        "arm_time_ns": robot_state.whole_ns(at + 0.018),
        "jaw_opening": 0.75,
        "jaw_valid": True,
        "jaw_time_ns": robot_state.whole_ns(at - 0.5),
        "reads": reads,
        "reads_time_ns": robot_state.whole_ns(at + 0.038),
        "made_ns": robot_state.whole_ns(at + 0.04),
    }
    return ArmReadings(**{**fields, **changes})


def warnings(caplog: pytest.LogCaptureFixture, level: int = logging.WARNING) -> list:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOGGER and record.levelno == level
    ]


# A session, and what is published in it


def test_it_enters_a_session_and_publishes_the_three_series_of_a_hand_over(
    world, caplog
):
    assert world.link.state() == robot_state.OFF
    with caplog.at_level("INFO", logger=LOGGER):
        session = world.start()
    assert world.sessions == [session] and not session.left
    assert warnings(caplog, logging.INFO) == [
        f"robot state: entered a session at {ENDPOINT} as robot '{ROBOT}'"
    ]
    readings = hand_over()
    world.publish(readings, 3)
    reads, arm, jaws = world.records()
    assert reads == (
        JOINT_READS_SERIES,
        {
            "joint": [0.0, 1.0, 1.0],
            "value": [0.25, 0.0, -0.5],
            "t_start_mono_s": [read.t_start for read in readings.reads],
            "t_end_mono_s": [read.t_end for read in readings.reads],
            "valid": [1.0, 0.0, 1.0],
        },
        {"time_ns": readings.reads_time_ns},
    )
    assert arm == (
        ARM_SERIES,
        [0.25, -0.5, 0.0],
        {"valid": [True, True, False], "time_ns": readings.arm_time_ns},
    )
    assert jaws == (
        JAWS_SERIES,
        [0.75],
        {"valid": [True], "time_ns": readings.jaw_time_ns},
    )
    # Every number of a joint_reads record is a float, the joint's index too.
    assert all(type(n) is float for field in reads[1].values() for n in field)


def test_joint_reads_is_published_before_arm_and_arm_before_jaws(world):
    world.start()
    for number in range(3):
        world.publish(hand_over(number), 3)
    assert [record[0] for record in world.records()] == SERIES * 3


def test_each_record_carries_the_time_of_its_measurement(world):
    world.start()
    readings = hand_over(4)
    world.clock.advance(7.0)  # the record's time is not the time it is sent
    world.publish(readings, 3)
    times = {record[0]: record[2]["time_ns"] for record in world.records()}
    assert times == {
        JOINT_READS_SERIES: readings.reads_time_ns,
        ARM_SERIES: readings.arm_time_ns,
        JAWS_SERIES: readings.jaw_time_ns,
    }
    assert len(set(times.values())) == 3
    assert readings.made_ns not in times.values()


def test_a_hand_over_is_published_once_and_never_again(world):
    session = world.start()
    world.publish(hand_over(), 3)
    steps = session.steps
    for _ in range(5):
        world.clock.move(robot_state._STEP_PERIOD_S)
    # The session was stepped on, and the hand-over was not sent a second time.
    assert session.steps >= steps + 4
    assert [record[0] for record in world.records()] == SERIES


def test_without_a_new_hand_over_nothing_is_published(world):
    session = world.start()
    for _ in range(5):
        world.clock.move(robot_state._STEP_PERIOD_S)
    assert session.steps >= 5
    assert world.records() == []


def test_the_session_is_stepped_once_per_step_period(world):
    session = world.start()
    world.clock.settle()
    assert session.steps == 1  # at once after the entry
    world.clock.move(0.9 * robot_state._STEP_PERIOD_S)
    assert session.steps == 1
    world.clock.move(0.2 * robot_state._STEP_PERIOD_S)
    assert session.steps == 2
    # A hand-over is published when it comes and makes no step come sooner.
    world.publish(hand_over(), 3)
    assert session.steps == 2


@pytest.mark.parametrize(
    ("missing", "left"),
    [
        ("reads_time_ns", [ARM_SERIES, JAWS_SERIES]),
        ("arm_time_ns", [JOINT_READS_SERIES, JAWS_SERIES]),
        ("jaw_time_ns", [JOINT_READS_SERIES, ARM_SERIES]),
    ],
)
def test_a_series_without_a_reading_is_left_out(world, missing, left):
    world.start()
    world.publish(hand_over(**{missing: None}), 2)
    assert [record[0] for record in world.records()] == left


def test_a_hand_over_without_any_reading_publishes_nothing(world):
    session = world.start()
    empty = hand_over(reads=(), reads_time_ns=None, arm_time_ns=None, jaw_time_ns=None)
    world.link.offer(empty)
    world.clock.settle()
    world.publish(hand_over(1), 3)
    assert [record[0] for record in world.records()] == SERIES
    assert not session.left


def test_of_two_hand_overs_offered_before_a_session_only_the_newer_is_published(
    world,
):
    world.hang.clear()  # the attempt to enter a session waits
    world.link.start()
    until(lambda: world.entered_at, "an attempt to enter")
    world.link.offer(hand_over(1))
    world.link.offer(hand_over(2))
    world.hang.set()
    world.wait_entered(1)
    until(lambda: len(world.records()) >= 3, "the records of the newer hand-over")
    world.clock.settle()
    assert [record[2]["time_ns"] for record in world.records()] == [
        hand_over(2).reads_time_ns,
        hand_over(2).arm_time_ns,
        hand_over(2).jaw_time_ns,
    ]


# No session, and a session that is lost


def test_a_failed_entry_is_tried_again_with_longer_pauses_up_to_the_limit(
    world, caplog
):
    retry_s, longest = world.settings.retry_s, robot_state._RETRY_MAX_S
    assert retry_s < longest, "the test needs a pause that can grow"
    pauses = [retry_s]
    while pauses[-1] < longest:
        pauses.append(min(2.0 * pauses[-1], longest))
    pauses += [longest, longest]
    world.enter_errors = [TimeoutError(NO_ANSWER) for _ in pauses]
    with caplog.at_level("INFO", logger=LOGGER):
        world.link.start()
        for attempt, pause_s in enumerate(pauses, start=1):
            world.wait_attempts(attempt)
            world.clock.settle()
            assert world.link.state() == robot_state.WAITING
            # Not sooner than the pause, and then at once.
            world.clock.move(0.99 * pause_s)
            assert len(world.entered_at) == attempt
            world.clock.move(0.02 * pause_s)
            world.wait_attempts(attempt + 1)
        session = world.wait_entered(len(pauses) + 1)
    gaps = [b - a for a, b in zip(world.entered_at, world.entered_at[1:])]
    assert gaps == pytest.approx([1.01 * pause_s for pause_s in pauses])
    # Each attempt was made on a new session, and none that failed is left.
    assert len(world.sessions) == len(pauses) + 1 and world.sessions[-1] is session
    assert not any(tried.left or tried.entered for tried in world.sessions[:-1])
    assert warnings(caplog) == [
        f"robot state: no session at {ENDPOINT}: {NO_ANSWER}; trying again"
    ]


def test_after_an_entry_that_worked_the_pause_is_the_first_one_again(world):
    retry_s = world.settings.retry_s
    world.enter_errors = [TimeoutError(NO_ANSWER), TimeoutError(NO_ANSWER)]
    world.link.start()
    world.wait_attempts(1)
    world.clock.move(1.01 * retry_s)
    world.wait_attempts(2)
    world.clock.move(2.02 * retry_s)
    first = world.wait_entered(3)
    world.step_error = RuntimeError(LOST)
    world.clock.move(robot_state._STEP_PERIOD_S)
    until(lambda: first.left, "the lost session left")
    world.clock.settle()
    lost_at = world.clock.monotonic()
    world.clock.move(1.01 * retry_s)
    world.wait_entered(4)
    assert world.entered_at[3] - lost_at == pytest.approx(1.01 * retry_s)


def test_busy_is_tried_again_like_any_failure(world, caplog):
    world.enter_errors = [RuntimeError(BUSY)]
    with caplog.at_level("INFO", logger=LOGGER):
        world.link.start()
        world.wait_attempts(1)
        world.clock.settle()
        assert world.link.state() == robot_state.WAITING
        world.clock.move(1.01 * world.settings.retry_s)
        world.wait_entered(2)
    assert warnings(caplog) == [
        f"robot state: no session at {ENDPOINT}: {BUSY}; trying again"
    ]
    world.publish(hand_over(), 3)


def test_a_step_that_raises_leaves_the_session_and_enters_a_new_one(world, caplog):
    first = world.start()
    world.publish(hand_over(1), 3)
    world.step_error = RuntimeError(LOST)
    with caplog.at_level("INFO", logger=LOGGER):
        world.clock.move(robot_state._STEP_PERIOD_S)
        until(lambda: first.left, "the lost session left")
        world.clock.settle()
        assert world.link.state() == robot_state.WAITING
        assert warnings(caplog) == [
            f"robot state: the session at {ENDPOINT} was lost: {LOST}; entering again"
        ]
        # A hand-over that comes while no session is entered waits for the next.
        world.link.offer(hand_over(2))
        world.clock.move(0.99 * world.settings.retry_s)
        assert len(world.sessions) == 1
        world.clock.move(0.02 * world.settings.retry_s)
        second = world.wait_entered(2)
    assert second is not first and not second.left
    until(lambda: len(world.records()) >= 6, "the records of the new session")
    assert [record[2]["time_ns"] for record in world.records()[3:]] == [
        hand_over(2).reads_time_ns,
        hand_over(2).arm_time_ns,
        hand_over(2).jaw_time_ns,
    ]
    assert len(warnings(caplog)) == 1


def test_a_session_that_raises_as_it_is_left_is_followed_by_a_new_one(world):
    first = world.start()
    world.leave_error = RuntimeError("the link was closed twice")
    world.step_error = OSError("connection reset")
    world.clock.move(robot_state._STEP_PERIOD_S)
    until(lambda: first.left, "the lost session left")
    world.leave_error = None
    world.clock.move(1.01 * world.settings.retry_s)
    world.wait_entered(2)


def test_one_warning_per_reason_until_an_entry_works(world, caplog):
    def refused(port: int) -> ConnectionRefusedError:
        return ConnectionRefusedError(f"cannot connect to 192.0.2.7 from port {port}")

    # A number that differs from attempt to attempt makes no new reason.
    world.enter_errors = [
        TimeoutError(NO_ANSWER),
        TimeoutError(NO_ANSWER),
        refused(50001),
        refused(50002),
        TimeoutError(NO_ANSWER),
    ]
    with caplog.at_level("INFO", logger=LOGGER):
        world.link.start()
        for attempt in range(1, 6):
            world.wait_attempts(attempt)
            world.clock.move(1.01 * robot_state._RETRY_MAX_S)
        first = world.wait_entered(6)
        assert warnings(caplog) == [
            f"robot state: no session at {ENDPOINT}: {NO_ANSWER}; trying again",
            f"robot state: no session at {ENDPOINT}: {refused(50001)}; trying again",
        ]
        caplog.clear()
        # After a session every reason is told anew.
        world.step_error = RuntimeError(LOST)
        world.enter_errors = [TimeoutError(NO_ANSWER), TimeoutError(NO_ANSWER)]
        world.clock.move(robot_state._STEP_PERIOD_S)
        until(lambda: first.left, "the lost session left")
        for attempt in range(7, 9):
            world.clock.move(1.01 * robot_state._RETRY_MAX_S)
            world.wait_attempts(attempt)
        world.clock.move(1.01 * robot_state._RETRY_MAX_S)
        world.wait_entered(9)
    assert warnings(caplog) == [
        f"robot state: the session at {ENDPOINT} was lost: {LOST}; entering again",
        f"robot state: no session at {ENDPOINT}: {NO_ANSWER}; trying again",
    ]


# What Isaac Capture does not take


def test_a_publish_that_returns_false_gives_one_warning(world, caplog):
    session = world.start()
    world.clock.settle()
    world.taken = False
    refused = (
        f"robot state: the Teleop Session Server at {ENDPOINT} takes no robot state; "
        "nothing is published"
    )
    with caplog.at_level("INFO", logger=LOGGER):
        steps = session.steps
        world.publish(hand_over(1), 3)
        # One refused pass can be a session that is about to be lost: the
        # session is stepped at once, and nothing is said yet.
        assert session.steps == steps + 1 and warnings(caplog) == []
        world.publish(hand_over(2), 3)
        assert session.steps == steps + 2 and warnings(caplog) == [refused]
        for number in range(3, 8):
            world.publish(hand_over(number), 3)
        # Once it is said, a refused record brings no step of its own.
        assert session.steps == steps + 2 and warnings(caplog) == [refused]
        # Records that are taken again and refused again: still the one line.
        world.taken = True
        world.publish(hand_over(8), 3)
        world.taken = False
        world.publish(hand_over(9), 3)
        world.publish(hand_over(10), 3)
    assert warnings(caplog) == [refused]
    assert not session.left and world.link.state() == robot_state.ENTERED


def test_a_publish_that_returns_false_in_a_lost_session_is_told_as_the_loss(
    world, caplog
):
    session = world.start()
    world.clock.settle()
    world.taken = False
    world.step_error = RuntimeError("The Teleop Session Server is shutting down")
    with caplog.at_level("INFO", logger=LOGGER):
        world.link.offer(hand_over())
        until(lambda: session.left, "the lost session left")
        world.clock.settle()
    assert warnings(caplog) == [
        f"robot state: the session at {ENDPOINT} was lost: The Teleop Session "
        "Server is shutting down; entering again"
    ]


def test_a_publish_that_raises_value_error_ends_nothing_and_is_logged_once(
    world, caplog
):
    session = world.start()
    problem = "series 'arm' takes 3 values (joint1, joint2, joint3), got 2"
    world.publish_errors[ARM_SERIES] = ValueError(problem)
    with caplog.at_level("INFO", logger=LOGGER):
        for number in range(4):
            world.publish(hand_over(number), 3)
        # The other two series of each hand-over were published all the same.
        assert [record[0] for record in world.records()] == SERIES * 4
        first = f"robot state: series '{ARM_SERIES}' was not published: {problem}"
        assert warnings(caplog) == [first]
        world.clock.advance(robot_state._REPEATS_LOG_S)
        world.publish(hand_over(4), 3)
        assert warnings(caplog) == [
            first,
            f"robot state: series '{ARM_SERIES}' was not published 4 more times: "
            f"{problem}",
        ]
        # Nothing more is said while nothing more is refused.
        del world.publish_errors[ARM_SERIES]
        world.clock.advance(robot_state._REPEATS_LOG_S)
        world.publish(hand_over(5), 3)
        assert len(warnings(caplog)) == 2
    assert not session.left and world.link.state() == robot_state.ENTERED


def test_an_unexpected_error_ends_the_holder_and_is_logged_once(world, caplog):
    session = world.start()
    world.step_error = KeyError("frame_count")
    with caplog.at_level("INFO", logger=LOGGER):
        world.clock.advance(robot_state._STEP_PERIOD_S)
        until(lambda: world.link.state() == robot_state.ENDED, "the holder ended")
    assert session.left
    errors = [r for r in caplog.records if r.name == LOGGER and r.levelname == "ERROR"]
    assert [record.getMessage() for record in errors] == [
        "robot state: the session holder ended: 'frame_count'; the robot app runs "
        "on without robot state"
    ]
    assert errors[0].exc_info is not None and errors[0].exc_info[0] is KeyError
    until(lambda: not world.link._thread.is_alive(), "the holder's thread ended")
    # The dispatcher goes on offering, and nothing takes it or raises.
    for number in range(3):
        world.link.offer(hand_over(number))
    assert len(world.sessions) == 1 and world.records() == []
    world.link.close()
    assert world.link.state() == robot_state.ENDED


def test_a_session_that_cannot_be_made_ends_the_holder(world, caplog):
    def no_session() -> Any:
        raise ImportError("No module named 'isaaccapture.teleop_session_manager'")

    world.link._new_session = no_session
    with caplog.at_level("INFO", logger=LOGGER):
        world.link.start()
        until(lambda: world.link.state() == robot_state.ENDED, "the holder ended")
    assert warnings(caplog, logging.ERROR) == [
        "robot state: the session holder ended: No module named "
        "'isaaccapture.teleop_session_manager'; the robot app runs on without "
        "robot state"
    ]


# The dispatcher's side, and the end


def test_offer_returns_at_once_while_an_entry_hangs(world):
    world.hang.clear()
    world.link.start()
    until(lambda: world.entered_at, "an attempt to enter")
    offers = threading.Thread(
        target=lambda: [world.link.offer(hand_over(n)) for n in range(1000)],
        daemon=True,
    )
    offers.start()
    offers.join(WAIT_S)
    assert not offers.is_alive(), "offer() waits for the attempt to enter"
    # The attempt still hangs: no offer waited for it.
    assert not world.hang.is_set()
    assert world.link.state() == robot_state.ENTERING and world.records() == []


def test_offer_returns_at_once_while_a_record_is_published(world):
    session = world.start()
    reached, release = threading.Event(), threading.Event()
    real = session.publish_robot_state

    def held(series: str, values: Any, **keywords: Any) -> bool:
        reached.set()
        release.wait(WAIT_S)
        return real(series, values, **keywords)

    session.publish_robot_state = held
    try:
        world.link.offer(hand_over(1))
        assert reached.wait(WAIT_S)
        offers = threading.Thread(
            target=lambda: [world.link.offer(hand_over(n)) for n in range(2, 1000)],
            daemon=True,
        )
        offers.start()
        offers.join(WAIT_S)
        assert not offers.is_alive(), "offer() waits for the publish call"
        assert not release.is_set()
    finally:
        release.set()
    # The newest of them is the one that is published next.
    until(lambda: len(world.records()) >= 6, "the newest hand-over's records")
    assert world.records()[3][2]["time_ns"] == hand_over(999).reads_time_ns


def test_close_during_an_entry_returns_within_the_join_time(world, caplog, monkeypatch):
    monkeypatch.setattr(robot_state, "_JOIN_S", 0.2)
    world.hang.clear()
    world.link.start()
    until(lambda: world.entered_at, "an attempt to enter")
    began = time.monotonic()
    with caplog.at_level("INFO", logger=LOGGER):
        world.link.close()
    took = time.monotonic() - began
    assert robot_state._JOIN_S <= took < robot_state._JOIN_S + WAIT_S / 2
    assert warnings(caplog) == [
        "robot state: the session holder has not ended: a call into Isaac Capture "
        "is under way"
    ]
    assert world.link._thread.is_alive()
    # The attempt returns later: the session is left at once and the thread ends.
    with caplog.at_level("INFO", logger=LOGGER):
        world.hang.set()
        until(lambda: not world.link._thread.is_alive(), "the thread ended")
    (session,) = world.sessions
    assert session.entered and session.left and session.steps == 0
    assert world.link.state() == robot_state.OFF
    assert warnings(caplog, logging.INFO) == []  # no session is told as entered


def test_close_leaves_the_session_and_ends_the_thread(world):
    session = world.start()
    world.publish(hand_over(), 3)
    world.link.close()
    assert session.left and not world.link._thread.is_alive()
    assert world.link.state() == robot_state.OFF
    world.link.close()  # a second close changes nothing
    world.link.offer(hand_over(1))
    assert len(world.records()) == 3


def test_close_while_the_holder_waits_for_its_next_attempt_ends_it(world):
    world.enter_errors = [TimeoutError(NO_ANSWER)]
    world.link.start()
    until(lambda: world.link.state() == robot_state.WAITING, "the wait")
    world.link.close()
    assert not world.link._thread.is_alive() and len(world.sessions) == 1
    assert world.link.state() == robot_state.OFF


def test_the_holder_starts_once_and_not_after_its_close(world):
    world.link.close()  # before any start: nothing to end
    with pytest.raises(RuntimeError, match="was closed"):
        world.link.start()
    other = World()
    try:
        other.start()
        with pytest.raises(RuntimeError, match="already started"):
            other.link.start()
    finally:
        other.close()
    assert world.sessions == []


# The session the holder asks Isaac Capture for


def test_the_session_asks_for_no_headset_an_empty_pipeline_and_the_slow_tick_rate(
    world,
):
    options = world.link.session_options()
    pipeline = options.pop("pipeline")
    assert pipeline.get_leaf_nodes() == []
    assert pipeline.execute_pipeline({}) == {}
    assert options == {
        "app_name": robot_state.APP_NAME,
        "remote_endpoint": ENDPOINT,
        "remote_tick_rate_hz": robot_state._TICK_RATE_HZ,
        "remote_connect_timeout_s": world.settings.connect_timeout_s,
        "robot_description": world.link._description,
        "wait_for_headset": False,
    }
    # Slower than the hand-overs: the robot app uses no tick of the server.
    assert robot_state._TICK_RATE_HZ < 1.0 / world.settings.publish_period_s


def test_isaac_captures_session_takes_what_the_holder_asks_for():
    manager = pytest.importorskip("isaaccapture.teleop_session_manager")
    config = RobotAppConfig.default()
    description = robot_state.build_description(config, session_id="s", driver="sim")
    link = RobotStateLink(ENDPOINT, description, config.robot_state, FakeClock())
    session = link._new_session()  # made, not entered: nothing is dialed
    assert isinstance(session, manager.TeleopSession)
    asked = session.config
    assert asked.mode is manager.SessionMode.REMOTE
    assert asked.remote_endpoint == ENDPOINT and asked.wait_for_headset is False
    assert asked.robot_description is description
    assert asked.remote_tick_rate_hz == robot_state._TICK_RATE_HZ
    assert asked.remote_connect_timeout_s == config.robot_state.connect_timeout_s
    assert asked.pipeline.get_leaf_nodes() == []
    link.close()


def test_the_module_and_the_apps_threads_import_no_isaac_capture():
    package = Path(robot_state.__file__).resolve().parents[3]
    code = (
        "import sys\n"
        "from isaaccapture_examples.agentic_remote.robot_app import robot_state\n"
        "from isaaccapture_examples.agentic_remote.robot_app import app, state\n"
        "assert not any(n == 'isaaccapture' or n.startswith('isaaccapture.') "
        "for n in sys.modules)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(package), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
