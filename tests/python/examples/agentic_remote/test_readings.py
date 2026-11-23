# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The readings a workstation program takes from Isaac Capture's robot state.

A stand-in takes the place of Isaac Capture's reader, so no test here needs
the package. Ages are counted on a clock that moves only when a test moves it.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import logging
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from isaaccapture_examples.agentic_remote.agent.config import RobotStateSettings
from isaaccapture_examples.agentic_remote.agent.link_client import StaleState
from isaaccapture_examples.agentic_remote.protocol.messages import JointSample
from isaaccapture_examples.agentic_remote.readings import cross_check, library
from isaaccapture_examples.agentic_remote.readings.library import LibrarySource
from isaaccapture_examples.agentic_remote.readings.model import (
    Readings,
    ReadingsLost,
    ReadingsStale,
)
from isaaccapture_examples.agentic_remote.robot_app import robot_state

from test_cross_check import (
    JOINTS,
    ROBOT,
    SESSION,
    T0,
    as_32_bit,
    read,
    reads_of,
    state_of,
    whole_ns,
)

LOGGER = "isaaccapture.examples.agentic_remote.readings"
SOCKET = "/run/agentic-test/robot_state.sock"  # never opened: a stand-in reads
OTHER_SESSION = "0a1b2c3d4e5f60718293a4b5c6d7e8f9"
WAIT_S = 10.0  # real seconds a test gives the source's thread before it fails
POLL_S = 0.002  # the pause between two fetches of a source that runs its thread
LIMIT_S = RobotStateSettings().max_age_s
ARM, JAWS, READS = (
    robot_state.ARM_SERIES,
    robot_state.JAWS_SERIES,
    robot_state.JOINT_READS_SERIES,
)
# The texts of why_down(), as the README and the operator's steps quote them.
NOTHING_SERVES = (
    f"nothing serves robot state at {SOCKET}: the Teleop Session Server does not "
    "run, or no robot app has sent it robot state yet (pane server)"
)
NO_ROBOT = (
    f"the Teleop Session Server answers, but robot '{ROBOT}' sends it no robot "
    "state: no robot app is connected, or another robot is (Isaac Capture's log "
    "names it)"
)
OTHER = (
    "robot state is of session 0a1b2c3d, the robot connection's WELCOME is of 5f3c9a1e"
)
NO_ARM = f"robot '{ROBOT}' has sent no arm reading yet"
NOTHING_IN_COMMON = (
    "robot state and ROBOT_STATE disagree: no joint read in common with ROBOT_STATE"
)


class Clock:
    """This machine's monotonic clock, in whole nanoseconds; a test moves it."""

    def __init__(self) -> None:
        self.ns = 50_000_000_000

    def __call__(self) -> int:
        return self.ns

    def advance(self, seconds: float) -> None:
        self.ns += round(seconds * 1e9)


@dataclasses.dataclass
class Joint:
    name: str
    position: float
    valid: bool = True


@dataclasses.dataclass
class Record:
    """A reading as Isaac Capture's reader gives one: joints, or a record's values."""

    sequence: int
    sample_time_ns: int
    age_s: float | None
    receive_age_s: float
    joints: tuple[Joint, ...] = ()
    values: Any = None
    clock_two_way: bool = True


class Reader:
    """Stands in for Isaac Capture's reader of the Teleop Session Server's socket."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.answers = True  # the server answers a fetch
        self.connected = True  # a robot app that sends robot state is connected
        self.described: Any = None
        self.describe()
        self.series: dict[str, Record] = {}
        self.raises: dict[str, Exception] = {}
        self.read_takes_s = 0.0
        self.calls: list[str] = []
        self.closed = False

    def describe(self, session_id: str = SESSION, layout: str = "1") -> None:
        """The robot description the robot app sent."""
        attributes = {
            "session_id": session_id,
            "driver": "sim",
            "profile_id": "sim-profile",
            "contract": layout,
        }
        self.described = SimpleNamespace(robot=ROBOT, attributes=attributes)

    def hand_over(
        self,
        reads: Sequence[JointSample],
        sequence: int,
        *,
        age_s: float | None = 0.1,
        receive_age_s: float = 0.02,
        jaws: float | None = 0.5,
    ) -> None:
        """The three records of one hand-over of the robot app, as it publishes them."""
        newest: dict[int, JointSample] = {}
        for sample in sorted(reads, key=lambda s: s.t_end):
            if sample.valid:
                newest[sample.joint] = sample
        joints = tuple(
            Joint(f"joint{joint + 1}", as_32_bit(newest[joint].value))
            if joint in newest
            else Joint(f"joint{joint + 1}", math.nan, False)
            for joint in range(JOINTS)
        )
        common = (age_s, receive_age_s)
        oldest = min(sample.t_end for sample in newest.values())
        series = {
            ARM: Record(sequence, whole_ns(oldest), *common, joints=joints),
            READS: Record(
                sequence,
                whole_ns(max(sample.t_end for sample in reads)),
                *common,
                values={
                    "joint": [float(sample.joint) for sample in reads],
                    "value": [sample.value for sample in reads],
                    "t_start_mono_s": [sample.t_start for sample in reads],
                    "t_end_mono_s": [sample.t_end for sample in reads],
                    "valid": [1.0 if sample.valid else 0.0 for sample in reads],
                },
            ),
        }
        if jaws is not None:
            opening = (Joint("jaws", jaws),)
            series[JAWS] = Record(sequence, whole_ns(T0), *common, joints=opening)
        self.series = series  # in one step: a source's thread may be fetching

    def refresh(self) -> bool:
        self.calls.append("refresh")
        return self.answers

    def description(self) -> Any:
        return self.described if self.answers else None

    def joints(self, series: str, *, allow_stale: bool = False) -> Any:
        return self._read(series, allow_stale)

    def record(self, series: str, *, allow_stale: bool = False) -> Any:
        return self._read(series, allow_stale)

    def _read(self, series: str, allow_stale: bool) -> Any:
        assert allow_stale, f"{series} was read without allow_stale"
        self.calls.append(series)
        self.clock.advance(self.read_takes_s)
        if series in self.raises:
            raise self.raises[series]
        return self.series.get(series) if self.answers and self.connected else None

    def close(self) -> None:
        self.closed = True


class World:
    """A clock, a stand-in reader and the sources a test makes on them."""

    def __init__(self) -> None:
        self.clock = Clock()
        self.reader = Reader(self.clock)
        self.asked: list[tuple[str, str, float]] = []
        self.sources: list[LibrarySource] = []

    def source(
        self,
        *,
        state: Callable[[], tuple[Any, float]] | None = None,
        connect: bool = True,
        **changes: Any,
    ) -> LibrarySource:
        """A source on the stand-in; it fetches when the test calls poll()."""

        def factory(path: str, robot: str, timeout_s: float) -> Reader:
            self.asked.append((path, robot, timeout_s))
            return self.reader

        made = LibrarySource(
            SOCKET,
            ROBOT,
            SESSION,
            dataclasses.replace(RobotStateSettings(), **changes),
            state=state,
            reader_factory=factory,
            monotonic_ns=self.clock,
        )
        self.sources.append(made)
        if connect:
            assert made.open_reader() is True
        return made

    def close(self) -> None:
        for source in self.sources:
            source.close()


@pytest.fixture
def world() -> Iterator[World]:
    made = World()
    yield made
    made.close()
    left = [t.name for t in threading.enumerate() if t.name == library.THREAD_NAME]
    assert not left, "a source's thread is still alive"


def until(done: Callable[[], Any], what: str) -> None:
    """Wait in real time until done() holds."""
    end = time.monotonic() + WAIT_S
    while not done():
        assert time.monotonic() < end, f"{what} did not come"
        time.sleep(0.001)


def reason(source: LibrarySource, kind: type, max_age_s: float | None = LIMIT_S) -> str:
    """The text latest() raises with; it must be of this class."""
    with pytest.raises(kind) as raised:
        source.latest(max_age_s)
    assert type(raised.value) is kind
    return str(raised.value)


def test_readings_carry_arm_jaws_and_window_with_their_times(world: World) -> None:
    reads = [
        *reads_of([0.1, -0.2, 0.3]),
        read(1, 0.0, T0 + 0.03, valid=False),
        read(0, 0.12, T0 + 0.04),
    ]
    world.reader.hand_over(reads, 7, age_s=0.11, jaws=0.25)
    source = world.source()
    assert world.asked == [(SOCKET, ROBOT, RobotStateSettings().answer_timeout_s)]
    taken = world.clock()
    source.poll()
    # One fetch, then the three series of that one snapshot.
    assert world.reader.calls == ["refresh", ARM, JAWS, READS]
    got = source.latest(LIMIT_S)
    assert (got.robot, got.session_id, got.taken_ws_mono_ns) == (ROBOT, SESSION, taken)
    arm = got.arm
    assert arm.q == (as_32_bit(0.12), as_32_bit(-0.2), as_32_bit(0.3))
    assert arm.valid == (True, True, True)
    # The arm's time: the read end of the oldest among the joints' newest reads.
    assert arm.sample_robot_mono_ns == whole_ns(T0 + 0.01)
    assert (arm.age_s, arm.sequence, arm.clock_two_way) == (0.11, 7, True)
    jaws = got.jaws
    assert (jaws.opening, jaws.valid, jaws.sequence) == (0.25, True, 7)
    assert (jaws.sample_robot_mono_ns, jaws.age_s) == (whole_ns(T0), 0.11)
    # The single reads, as the robot app's own samples, each with both its times.
    window = got.window
    assert window.reads == tuple(reads)
    assert all(type(sample) is JointSample for sample in window.reads)
    assert window.reads[3] == JointSample(1, 0.0, T0 + 0.03 - 0.008, T0 + 0.03, False)
    assert window.sample_robot_mono_ns == whole_ns(T0 + 0.04)
    assert window.age_s == 0.11
    assert source.why_down() == ""


def test_a_joint_without_a_valid_read_has_no_position(world: World) -> None:
    world.reader.hand_over([read(0, 0.1, T0), read(2, 0.3, T0 + 0.02)], 1, jaws=None)
    world.reader.series[JAWS] = Record(
        1, whole_ns(T0), 0.1, 0.02, joints=(Joint("jaws", math.nan, False),)
    )
    source = world.source()
    source.poll()
    got = source.latest(LIMIT_S)  # no reason to raise: its caller decides
    assert got.arm.q == (as_32_bit(0.1), None, as_32_bit(0.3))
    assert got.arm.valid == (True, False, True)
    assert (got.jaws.opening, got.jaws.valid) == (None, False)
    # A series the robot app left out is not there.
    world.reader.hand_over(reads_of([0.1, 0.2, 0.3]), 2, jaws=None)
    del world.reader.series[READS]
    source.poll()
    got = source.latest(LIMIT_S)
    assert got.jaws is None and got.window is None and got.arm.sequence == 2


def test_t4_is_the_clock_before_the_read_minus_the_receive_age(world: World) -> None:
    reads = reads_of([0.1, -0.2, 0.3])
    world.reader.hand_over(reads, 1, receive_age_s=0.04)
    world.reader.series[JAWS].receive_age_s = 0.5
    world.reader.read_takes_s = 0.003  # each read of the reader takes this long
    source = world.source()
    before = world.clock()
    source.poll()
    got = source.latest(None)
    assert got.taken_ws_mono_ns == before
    assert got.arm.received_ws_mono_ns == before - 40_000_000
    # The jaws are read after the arm: their clock value is the later one.
    assert got.jaws.received_ws_mono_ns == before + 3_000_000 - 500_000_000
    # The receive age was true when the read ended: the arrival is not later
    # than what that gives, and at most one read's time earlier.
    arm_arrived = before + 3_000_000 - 40_000_000
    assert 0 <= arm_arrived - got.arm.received_ws_mono_ns <= 3_000_000
    jaws_arrived = before + 6_000_000 - 500_000_000
    assert 0 <= jaws_arrived - got.jaws.received_ws_mono_ns <= 3_000_000


def test_everything_is_forgotten_when_the_session_id_changes(world: World) -> None:
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 40)
    source = world.source()
    handed: list[Readings] = []
    source.add_listener(handed.append)
    source.poll()
    assert source.latest(LIMIT_S).session_id == SESSION
    # A robot app's new run: another session id, and no record of it so far.
    world.reader.describe(OTHER_SESSION)
    world.reader.series = {}
    source.poll()
    assert reason(source, ReadingsStale) == OTHER
    source.expect_session(OTHER_SESSION)  # the new run's WELCOME arrived
    assert reason(source, ReadingsLost) == NO_ARM
    # Its first arm record: nothing of the run before is in the readings.
    world.reader.series = {ARM: Record(1, whole_ns(T0 + 9.0), 0.1, 0.02)}
    world.reader.series[ARM].joints = (Joint("joint1", 0.5),) * JOINTS
    source.poll()
    got = source.latest(LIMIT_S)
    assert (got.session_id, got.arm.sequence) == (OTHER_SESSION, 1)
    assert got.jaws is None and got.window is None
    assert [readings.session_id for readings in handed] == [SESSION, OTHER_SESSION]


def test_everything_is_forgotten_when_a_sequence_goes_back(world: World) -> None:
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 40)
    source = world.source()
    handed: list[Readings] = []
    source.add_listener(handed.append)
    source.poll()
    assert source.latest(LIMIT_S).jaws.sequence == 40
    # The robot app entered a new session at the server: its records count anew.
    later = reads_of([0.1, -0.2, 0.3], start=T0 + 5.0)
    world.reader.hand_over(later, 2, jaws=None)
    del world.reader.series[READS]
    source.poll()
    got = source.latest(LIMIT_S)
    assert got.arm.sequence == 2 and got.jaws is None and got.window is None
    assert [readings.arm.sequence for readings in handed] == [40, 2]


def test_latest_raises_stale_for_an_arm_reading_over_the_age_limit(
    world: World,
) -> None:
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1, age_s=0.3)
    source = world.source()
    source.poll()
    taken = world.clock()
    assert source.latest(LIMIT_S).arm.age_s == 0.3
    # The age goes on from the fetch, on this machine's clock.
    world.clock.advance(LIMIT_S - 0.31)
    got = source.latest(LIMIT_S)
    assert got.arm_age_s(world.clock()) == pytest.approx(LIMIT_S - 0.01)
    assert got.arm_age_s(taken) == 0.3 and got.jaw_age_s(taken) == 0.3
    world.clock.advance(0.02)
    assert reason(source, ReadingsStale) == (
        f"the arm reading is {LIMIT_S + 0.01:.2f} s old, over {LIMIT_S:g} s"
    )
    assert source.why_down() == reason(source, ReadingsStale)
    # A caller with its own limit, or none.
    assert source.latest(LIMIT_S * 2) is got and source.latest(None) is got
    assert reason(source, ReadingsStale, 0.1).endswith(" s old, over 0.1 s")
    # Without a clock estimate a reading has no age: it is not taken as young.
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 2, age_s=None)
    source.poll()
    assert reason(source, ReadingsStale) == (
        "the arm reading has no age: no clock estimate came with it"
    )
    assert source.latest(None).arm_age_s(world.clock()) is None


def test_latest_raises_lost_when_the_server_does_not_answer(world: World) -> None:
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1)
    source = world.source()
    handed: list[Readings] = []
    source.add_listener(handed.append)
    source.poll()
    assert source.latest(LIMIT_S)
    world.reader.answers = False
    source.poll()
    assert reason(source, ReadingsLost) == NOTHING_SERVES
    assert reason(source, ReadingsLost, None) == NOTHING_SERVES
    # The server is back and the robot app is not: nothing from before is shown.
    world.reader.answers, world.reader.connected = True, False
    source.poll()
    assert reason(source, ReadingsLost) == NO_ROBOT
    # The robot app is back with the records it had: they are new to the source.
    world.reader.connected = True
    source.poll()
    assert source.latest(LIMIT_S).arm.sequence == 1
    assert len(handed) == 2


def test_the_arm_readings_age_is_given_without_a_limit(world: World) -> None:
    source = world.source()
    assert source.arm_age_s() is None  # nothing was fetched yet
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1, age_s=0.3)
    source.poll()
    assert source.arm_age_s() == 0.3
    # The age goes on from the fetch on this machine's clock, past the limit
    # latest() holds it against.
    world.clock.advance(2 * LIMIT_S)
    assert source.arm_age_s() == pytest.approx(0.3 + 2 * LIMIT_S)
    assert reason(source, ReadingsStale).startswith("the arm reading is ")
    # A reading without a clock estimate has no age.
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 2, age_s=None)
    source.poll()
    assert source.arm_age_s() is None
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 3, age_s=0.05)
    source.poll()
    assert source.arm_age_s() == 0.05
    # The server stops answering: the reading from before it has no age to give.
    world.reader.answers = False
    source.poll()
    assert source.arm_age_s() is None


def test_why_down_gives_each_reason_in_order(world: World) -> None:
    state = [state_of(reads_of([0.1, -0.2, 0.3], start=T0 + 0.001))]
    source = world.source(state=lambda: (state[0], 0.0), connect=False)
    assert source.why_down() == "the robot state reader was not started"
    assert source.open_reader() is True
    # Every reason holds at once: the first of them is told.
    world.reader.answers = False
    world.reader.describe(OTHER_SESSION)
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1, age_s=LIMIT_S + 0.25)
    source.poll()
    assert source.why_down() == NOTHING_SERVES
    world.reader.answers, world.reader.connected = True, False
    source.poll()
    assert source.why_down() == NO_ROBOT
    world.reader.connected, world.reader.described = True, None
    source.poll()
    assert source.why_down() == NO_ROBOT
    world.reader.describe(OTHER_SESSION)
    source.poll()
    assert source.why_down() == OTHER
    world.reader.describe(SESSION)
    source.poll()
    assert source.why_down() == (
        f"the arm reading is {LIMIT_S + 0.25:.2f} s old, over {LIMIT_S:g} s"
    )
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 2)
    source.poll()
    assert source.why_down() == NOTHING_IN_COMMON
    state[0] = state_of(reads_of([0.1, -0.2, 0.3]))
    assert source.why_down() == ""
    # latest() raises with the same text, by its kind.
    state[0] = state_of(reads_of([0.1, -0.25, 0.3]))
    assert (
        reason(source, ReadingsStale)
        == source.why_down()
        == (
            "robot state and ROBOT_STATE disagree: joint 1 read at "
            f"{T0 + 0.01!r}: -0.2 here, -0.25 in ROBOT_STATE"
        )
    )


def test_a_package_without_robot_state_is_the_first_reason(world: World) -> None:
    def no_package(path: str, robot: str, timeout_s: float) -> Any:
        raise ModuleNotFoundError("No module named 'isaaccapture'")

    source = LibrarySource(
        SOCKET, ROBOT, SESSION, RobotStateSettings(), reader_factory=no_package
    )
    world.sources.append(source)
    source.start()  # no thread is started
    why = (
        "Isaac Capture's robot state cannot be imported: No module named 'isaaccapture'"
    )
    assert source.why_down() == why
    assert reason(source, ReadingsLost) == why
    # A wait ends at once: no later fetch can help.
    began = time.monotonic()
    with pytest.raises(ReadingsLost, match="cannot be imported"):
        source.wait_ready(WAIT_S)
    assert time.monotonic() - began < WAIT_S / 2
    with pytest.raises(RuntimeError, match="already started"):
        source.start()


def test_listeners_are_called_once_per_new_reading(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    source = world.source()
    first: list[Readings] = []
    source.add_listener(first.append)
    source.poll()  # nothing served so far
    assert first == []
    reads = reads_of([0.1, -0.2, 0.3])
    world.reader.hand_over(reads, 1)
    for _ in range(3):
        source.poll()
    assert [readings.arm.sequence for readings in first] == [1]

    def broken(readings: Readings) -> None:
        raise ZeroDivisionError("a listener's own fault")

    late: list[Readings] = []
    source.add_listener(broken)
    source.add_listener(late.append)
    world.reader.hand_over(reads, 2)
    with caplog.at_level("WARNING", logger=LOGGER):
        source.poll()
        source.poll()
    # A listener that raises is logged and keeps no other from its readings.
    assert [record.getMessage() for record in caplog.records] == [
        "a readings listener failed"
    ]
    assert [readings.arm.sequence for readings in first] == [1, 2]
    assert late == first[1:]
    # One series with a newer record is a new reading; the others are as before.
    world.reader.series[JAWS] = dataclasses.replace(
        world.reader.series[JAWS], sequence=3
    )
    source.poll()
    assert [readings.jaws.sequence for readings in first] == [1, 2, 3]
    assert [readings.arm.sequence for readings in first] == [1, 2, 2]
    # The same record number with another time is another record.
    arm = world.reader.series[ARM]
    world.reader.series[ARM] = dataclasses.replace(
        arm, sample_time_ns=arm.sample_time_ns + 1
    )
    source.poll()
    assert len(first) == 4 and source.withheld == 0


def test_readings_that_disagree_with_robot_state_are_refused_and_not_handed_on(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    reads = reads_of([0.1, -0.2, 0.3])
    state = [state_of(reads)]
    source = world.source(state=lambda: (state[0], 0.0))
    handed: list[Readings] = []
    source.add_listener(handed.append)
    world.reader.hand_over(reads, 1)
    source.poll()
    assert source.latest(LIMIT_S) is handed[0]
    # A robot at the server with the session id and other joints.
    false = reads_of([0.4, 0.4, 0.4], start=T0 + 0.5)
    with caplog.at_level("WARNING", logger=LOGGER):
        for sequence in (2, 3, 4):
            world.reader.hand_over(false, sequence)
            source.poll()
            assert reason(source, ReadingsStale) == NOTHING_IN_COMMON
    assert len(handed) == 1 and source.withheld == 3
    # Said when it begins, not for every reading.
    assert [record.getMessage() for record in caplog.records] == [
        f"robot state: readings are not handed on: {NOTHING_IN_COMMON}"
    ]
    # The caller may try again: readings that agree are handed out and on.
    world.reader.hand_over(reads, 5)
    source.poll()
    assert source.latest(LIMIT_S) is handed[1] and source.withheld == 3
    # Another session's readings stay with the source too.
    world.reader.describe(OTHER_SESSION)
    world.reader.hand_over(reads, 6)
    source.poll()
    assert reason(source, ReadingsStale) == OTHER
    assert len(handed) == 2 and source.withheld == 4


def test_without_a_robot_state_there_is_nothing_to_agree_with(world: World) -> None:
    def no_state() -> tuple[Any, float]:
        raise StaleState("no ROBOT_STATE has arrived yet")

    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1)
    source = world.source(state=no_state)
    handed: list[Readings] = []
    source.add_listener(handed.append)
    source.poll()
    assert reason(source, ReadingsStale) == (
        "robot state and ROBOT_STATE disagree: no ROBOT_STATE to compare with "
        "(no ROBOT_STATE has arrived yet)"
    )
    assert handed == [] and source.withheld == 1


def test_the_comparison_is_made_only_with_cross_check_and_a_robot_state(
    world: World,
) -> None:
    false = state_of(reads_of([0.4, 0.4, 0.4], start=T0 + 0.5))
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1)
    asked: list[int] = []

    def state() -> tuple[Any, float]:
        asked.append(1)
        return false, 0.0

    switched_off = world.source(state=state, cross_check=False)
    without = world.source()
    compared = world.source(state=state)
    for source in (switched_off, without):
        source.poll()
        assert source.latest(LIMIT_S).arm.sequence == 1
    assert asked == []
    compared.poll()
    assert reason(compared, ReadingsStale) == NOTHING_IN_COMMON and asked


def test_robot_state_of_another_layout_is_not_read(world: World) -> None:
    reads = reads_of([0.1, -0.2, 0.3])
    world.reader.hand_over(reads, 1)
    world.reader.describe(layout="2")
    source = world.source()
    source.poll()
    assert reason(source, ReadingsLost) == (
        f"robot '{ROBOT}' sends robot state of layout '2'; this program reads layout '1'"
    )
    assert world.reader.calls == ["refresh"]  # no series was read
    world.reader.describe()
    # A robot of that name without the series, as Isaac Capture's reader says it.
    missing = f"robot '{ROBOT}' has no series 'arm' (it has: status)"
    world.reader.raises[ARM] = KeyError(missing)
    source.poll()
    assert reason(source, ReadingsLost) == (
        f"the robot state of robot '{ROBOT}' cannot be read: {missing}"
    )
    world.reader.raises = {JAWS: ValueError("series 'jaws' has shape 'status'")}
    source.poll()
    assert reason(source, ReadingsLost).endswith(": series 'jaws' has shape 'status'")
    world.reader.raises = {}
    # The joint reads in another shape.
    fields = "joint, value, t_start_mono_s, t_end_mono_s, valid"
    head = (
        f"the robot state of robot '{ROBOT}' cannot be read: a record of the series "
        f"'joint_reads' is not one list per field, all of one length ({fields}): "
    )
    values = world.reader.series[READS].values
    for broken in (
        None,
        {**values, "valid": [1.0]},
        {key: value for key, value in values.items() if key != "t_end_mono_s"},
        {**values, "joint": [0.5, 1.0, 2.0]},
        {**values, "joint": [math.inf, 1.0, 2.0]},
        {**values, "value": ["a", "b", "c"]},
    ):
        world.reader.series[READS].values = broken
        source.poll()
        assert reason(source, ReadingsLost).startswith(head), broken
    world.reader.series[READS].values = values
    source.poll()
    assert source.latest(LIMIT_S).window.reads == tuple(reads)


def test_wait_ready_needs_every_joint_valid_and_the_welcomes_session(
    world: World,
) -> None:
    source = world.source(poll_s=POLL_S)
    # One look, with no time to wait.
    with pytest.raises(ReadingsLost) as lost:
        source.wait_ready(0.0)
    assert str(lost.value) == NOTHING_SERVES  # no fetch was made so far
    world.reader.hand_over([read(0, 0.1, T0), read(2, 0.3, T0 + 0.02)], 1)
    source.poll()
    with pytest.raises(ReadingsStale) as stale:
        source.wait_ready(0.0)
    assert str(stale.value) == "the arm reading has no valid value of joint(s) 1"
    assert source.why_down() == ""  # latest() gives these readings
    world.reader.describe(OTHER_SESSION)
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 2)
    source.poll()
    with pytest.raises(ReadingsStale) as stale:
        source.wait_ready(0.0)
    assert str(stale.value) == OTHER

    # The wait ends when a fetch brings what it needs.
    def becomes_ready() -> None:
        world.reader.describe(SESSION)
        world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 3)
        source.poll()

    timer = threading.Timer(0.05, becomes_ready)
    timer.start()
    try:
        got = source.wait_ready(WAIT_S)
    finally:
        timer.join(WAIT_S)
    assert got.arm.sequence == 3 and got.session_id == SESSION
    assert all(got.arm.valid)


def test_the_thread_fetches_until_the_source_is_closed(world: World) -> None:
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1)
    source = world.source(poll_s=POLL_S, connect=False)
    handed: list[Readings] = []
    source.add_listener(handed.append)
    on: list[str] = []
    source.add_listener(lambda readings: on.append(threading.current_thread().name))
    source.start()
    with pytest.raises(RuntimeError, match="already started"):
        source.start()
    assert source.wait_ready(WAIT_S).arm.sequence == 1
    threads = [t for t in threading.enumerate() if t.name == library.THREAD_NAME]
    assert len(threads) == 1 and threads[0].daemon
    assert library.THREAD_NAME == "agent-robot-state"
    # A wait for a change returns with the next new readings.
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 2)
    end = time.monotonic() + WAIT_S
    while source.latest(None).arm.sequence != 2:
        assert time.monotonic() < end, "the newer readings did not come"
        source.wait_change(WAIT_S)
    assert [readings.arm.sequence for readings in handed] == [1, 2]
    assert set(on) == {library.THREAD_NAME}
    # Without a newer record the wait ends at its limit.
    source.wait_change(0.01)
    assert len(handed) == 2
    source.close()
    assert not threads[0].is_alive() and world.reader.closed
    assert reason(source, ReadingsLost) == "the robot state reader was closed"
    source.close()  # a second close does nothing
    with pytest.raises(RuntimeError, match="was closed"):
        source.start()
    # A fetch that ends after the close hands nothing on.
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 3)
    source.poll()
    assert len(handed) == 2
    source.wait_change(WAIT_S)  # returns at once


def test_an_error_in_a_fetch_ends_the_thread_with_the_reason(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1)
    source = world.source(poll_s=POLL_S, connect=False)
    source.start()
    assert source.wait_ready(WAIT_S)
    with caplog.at_level("WARNING", logger=LOGGER):
        world.reader.raises[ARM] = RuntimeError("the reader broke")
        until(source.why_down, "the end of the source's thread")
        began = time.monotonic()
        with pytest.raises(ReadingsLost) as lost:
            source.wait_ready(WAIT_S)  # ends at once: no later fetch can help
        assert time.monotonic() - began < WAIT_S / 2
    assert str(lost.value) == "the robot state reader ended: the reader broke"
    assert source.why_down() == str(lost.value)
    assert reason(source, ReadingsLost, None) == str(lost.value)
    logged = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [record.getMessage() for record in logged] == [
        "robot state: the reader thread ended: the reader broke"
    ]
    assert logged[0].exc_info is not None


def test_the_reader_socket_is_named_by_the_variable_or_lies_beside_the_services(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from isaaccapture_examples.agentic_remote.link_service import local

    assert library.SOCKET_ENV == "AGENTIC_REMOTE_ROBOT_STATE_SOCKET"
    monkeypatch.setenv(library.SOCKET_ENV, "/somewhere/else.sock")
    assert library.default_socket_path() == "/somewhere/else.sock"
    assert library.default_socket_path("/a/b/robot_link.sock") == "/somewhere/else.sock"
    # Not set, or empty: beside the robot link service's socket.
    for unset in (True, False):
        if unset:
            monkeypatch.delenv(library.SOCKET_ENV)
        else:
            monkeypatch.setenv(library.SOCKET_ENV, "")
        named = library.default_socket_path("/a/b/robot_link.sock")
        assert named == "/a/b/robot_state.sock"
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
        beside = Path(local.default_socket_path()).parent
        assert library.default_socket_path() == str(beside / "robot_state.sock")
        assert beside == tmp_path / "agentic_remote"


def test_isaac_captures_reader_is_asked_for_this_robot_and_fetches_when_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class RobotState:
        @classmethod
        def connect(cls, *args: Any, **options: Any) -> str:
            asked.append((args, options))
            return "the reader"

    package = SimpleNamespace(robot_state=SimpleNamespace(RobotState=RobotState))
    monkeypatch.setitem(sys.modules, "isaaccapture", package)
    monkeypatch.setitem(sys.modules, "isaaccapture.robot_state", package.robot_state)
    assert library.library_reader(SOCKET, ROBOT, 0.2) == "the reader"
    assert asked == [
        ((SOCKET,), {"robot": ROBOT, "timeout_s": 0.2, "auto_refresh": False})
    ]


def test_the_package_imports_no_isaac_capture_until_it_connects(tmp_path: Path) -> None:
    package = Path(library.__file__).resolve().parents[3]
    code = (
        "import sys\n"
        "from isaaccapture_examples.agentic_remote.agent.config import "
        "RobotStateSettings\n"
        "from isaaccapture_examples.agentic_remote.readings import "
        "cross_check, library, model\n"
        "def loaded():\n"
        "    return [n for n in sys.modules "
        "if n == 'isaaccapture' or n.startswith('isaaccapture.')]\n"
        "source = library.LibrarySource('/nowhere/rs.sock', 'sim-arm', 's', "
        "RobotStateSettings())\n"
        "assert source.why_down() == library.NOT_STARTED\n"
        "assert not loaded(), loaded()\n"
        "source.start()\n"
        "why = source.why_down()\n"
        "source.close()\n"
        "assert loaded() or why.startswith(\"Isaac Capture's robot state cannot "
        'be imported: "), why\n'
        "print('imported' if loaded() else 'no package')\n"
    )
    # Once with the example's package alone, once with this test's import path.
    # Isaac Capture's log files and its log socket go into the test's folder.
    runtime = tmp_path / "x"
    runtime.mkdir(mode=0o700)
    alone = {
        **os.environ,
        "PYTHONPATH": str(package),
        "PYTHONDONTWRITEBYTECODE": "1",
        "XDG_RUNTIME_DIR": str(runtime),
        "ISAACCAPTURE_LOG_DIR": str(tmp_path / "logs"),
        "ISAACCAPTURE_NATIVE_CAPTURE": "off",
    }
    alone.pop("ISAACCAPTURE_LOG_SOCKET", None)
    paths = [str(package), *filter(None, os.environ.get("PYTHONPATH", "").split(":"))]
    beside = {**alone, "PYTHONPATH": ":".join(paths)}
    said = []
    for env in (alone, beside):
        done = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        said.append(done.stdout.strip().splitlines()[-1])
    assert set(said) <= {"no package", "imported"}
    # With Isaac Capture on the import path the connect is what loads it.
    if importlib.util.find_spec("isaaccapture") is not None:
        assert said[1] == "imported"


def test_the_readme_quotes_the_reasons_the_rules_and_the_log_lines() -> None:
    readme = Path(library.__file__).resolve().parents[4] / "README.md"
    text = readme.read_text(encoding="utf-8")
    section = text.split("\n#### How the workstation reads it\n")[1]
    told = " ".join(section.split("\n### ")[0].split())
    short = "<its first 8 characters>"
    quoted = [
        library.NOT_IMPORTED.format(error="<error>"),
        library.NOTHING_SERVES.format(path="<path>"),
        library.NO_ROBOT.format(robot="<name>"),
        library.OTHER_LAYOUT.format(
            robot="<name>", served="<layout>", read=robot_state.SERIES_CONTRACT
        ),
        library.UNREADABLE.format(robot="<name>", error="<error>"),
        library.OTHER_SESSION.format(served=short, expected=short),
        library.NO_ARM.format(robot="<name>"),
        library.TOO_OLD.replace("{age:.2f}", "<age>").replace("{limit:g}", "<limit>"),
        library.NO_AGE,
        library.DISAGREE.format(first="<the first rule that is broken>"),
        library.NO_STATE.format(error="<error>"),
        library.ENDED.format(error="<error>"),
        cross_check.ANOTHER_SESSION,
        cross_check.NOTHING_IN_COMMON,
        "joint <j> read at <end of the read>: <value> here, <value> in ROBOT_STATE",
        "arm joint <j> (<position>) is no joint read of the robot",
        "robot state: readings are not handed on: <reason>",
        "robot state: the reader thread ended: <error>",
        LOGGER,
    ]
    for line in quoted:
        assert f"`{line}`" in told, line
    assert f"named `{library.THREAD_NAME}`" in told
    assert "at most once a second" in told and library._WITHHELD_LOG_S == 1.0
    # The reasons stand in the order why_down() looks for them.
    places = [told.index(f"`{line}`") for line in quoted[:11]]
    assert places == sorted(places)
