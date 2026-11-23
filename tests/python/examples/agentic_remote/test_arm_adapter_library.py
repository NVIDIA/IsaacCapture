# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RobotLinkArm on a readings source: the pose and the jaws from robot state.

The source stands in for readings/library.py's LibrarySource and hands out
Readings made by hand. The link is a real AgentLink on the scripted robot
side of test_arm_adapter.py, whose ROBOT_STATE holds another pose than the
readings. With APAI on the import path the adapter takes APAI's own names;
without it a stand-in gives the few it takes, so the tests run either way.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import subprocess
import sys
import threading
import time
import types as module_types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from isaaccapture_examples.agentic_remote.agent import arm_adapter, checkahead
from isaaccapture_examples.agentic_remote.agent import config as agent_config
from isaaccapture_examples.agentic_remote.agent.arm_adapter import (
    STATE_LOST,
    ArmSettings,
    RobotLinkArm,
    RobotLinkError,
)
from isaaccapture_examples.agentic_remote.agent.checkahead import (
    CheckAhead,
    FrameTimes,
)
from isaaccapture_examples.agentic_remote.agent.link_client import AgentLink, Pinned
from isaaccapture_examples.agentic_remote.agent.setpoints import min_jerk
from isaaccapture_examples.agentic_remote.protocol.messages import GripperState
from isaaccapture_examples.agentic_remote.readings import library
from isaaccapture_examples.agentic_remote.readings.model import (
    ArmReading,
    JawReading,
    Readings,
    ReadingsLost,
    ReadingsStale,
)
from link_bench import until
from test_arm_adapter import (
    JAWS,
    N_JOINTS,
    PERIOD_S,
    PROFILE,
    SHORT,
    Checker,
    ScriptedThor,
    in_thread,
)

ROBOT = "sim-arm"
SESSION = "s1"  # the scripted robot side's
# Where the readings say the arm is; the scripted ROBOT_STATE says all zeros.
POSE = [0.01, -0.02, 0.03, -0.04, 0.05, -0.06]
# The jaw travel of the test profile, in its units: half open is half of it.
HALF_OPEN = 0.5 * JAWS["open_pos"]
NOTHING_SERVES = library.NOTHING_SERVES.format(path="/run/agentic-test/rs.sock")
LIMIT_S = agent_config.RobotStateSettings().max_age_s


class RobotState:
    """In place of apai.types.RobotState: what the adapter fills in."""

    def __init__(
        self,
        q: Any,
        gripper_pos: float = 0.0,
        gripper_valid: bool = False,
        t: float = 0.0,
    ) -> None:
        self.q, self.t = q, t
        self.gripper_pos, self.gripper_valid = gripper_pos, gripper_valid


def prepare_stream(
    reader: Any, target: Any, duration_s: float, preflight: Any, before_stream: Any
) -> tuple[np.ndarray, np.ndarray]:
    """In place of APAI's: the start pose is one reading of the arm."""
    return np.asarray(reader.get_state().q, dtype=float), np.asarray(target, float)


def stand_in_modules() -> dict[str, module_types.ModuleType]:
    """The names of APAI that the adapter and the check ahead take, as stand-ins."""

    def module(name: str, **names: Any) -> module_types.ModuleType:
        made = module_types.ModuleType(name)
        vars(made).update(names)
        return made

    class SafetyViolation(RuntimeError):
        pass

    class MotionHalted(RuntimeError):
        pass

    class GripperFault(RuntimeError):
        pass

    kinds = module(
        "apai.types",
        RobotState=RobotState,
        SafetyViolation=SafetyViolation,
        MotionHalted=MotionHalted,
        GripperFault=GripperFault,
    )
    arm_base = module(
        "apai.control.arm_base",
        prepare_stream=prepare_stream,
        PREFLIGHT_MAX_CHECKS=2,
        PREFLIGHT_REBIND_BUDGET_S=1.0,
    )
    profile = module("apai.control.motion_profile", min_jerk=min_jerk)
    control = module("apai.control", arm_base=arm_base, motion_profile=profile)
    return {
        "apai": module("apai", types=kinds, control=control),
        "apai.types": kinds,
        "apai.control": control,
        "apai.control.arm_base": arm_base,
        "apai.control.motion_profile": profile,
    }


@pytest.fixture(autouse=True)
def apai_names(monkeypatch: pytest.MonkeyPatch) -> Any:
    """apai.types: APAI's own when it can be imported, else the stand-in's."""
    try:
        return importlib.import_module("apai.types")
    except ImportError:
        pass
    modules = stand_in_modules()
    for name, made in modules.items():
        monkeypatch.setitem(sys.modules, name, made)
    # The check ahead's refusal is a subclass of SafetyViolation, made once.
    monkeypatch.setattr(checkahead, "_refused_type", None)
    return modules["apai.types"]


class Arm(RobotLinkArm):
    """The adapter without APAI's arm classes under it: these tests call its own."""


class Source:
    """In place of LibrarySource: the newest Readings a test gave it."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readings: Readings | None = None
        self.lost = ""  # latest() raises ReadingsLost with this text
        self.stale = ""  # latest() raises ReadingsStale with this text
        self.asked: list[float | None] = []  # max_age_s of every latest()
        self.waits = 0  # wait_change() calls
        self.ages = 0  # arm_age_s() calls
        # Called at each wait_change(), with the count of waits so far.
        self.on_wait: Callable[[int], None] = lambda count: None

    def give(self, readings: Readings | None) -> None:
        with self._cond:
            self._readings = readings
            self._cond.notify_all()

    def latest(self, max_age_s: float | None) -> Readings:
        with self._cond:
            readings = self._readings
        self.asked.append(max_age_s)
        if self.lost:
            raise ReadingsLost(self.lost)
        if self.stale:
            raise ReadingsStale(self.stale)
        if readings is None:
            raise ReadingsLost(library.NO_ARM.format(robot=ROBOT))
        if max_age_s is not None:
            age = readings.arm_age_s(time.monotonic_ns())
            if age is None:
                raise ReadingsStale(library.NO_AGE)
            if age > max_age_s:
                raise ReadingsStale(library.TOO_OLD.format(age=age, limit=max_age_s))
        return readings

    def arm_age_s(self) -> float | None:
        self.ages += 1
        with self._cond:
            readings = self._readings
        if readings is None or self.lost:
            return None
        return readings.arm_age_s(time.monotonic_ns())

    def wait_change(self, timeout_s: float) -> None:
        self.waits += 1
        self.on_wait(self.waits)
        with self._cond:
            seen = self._readings
            self._cond.wait_for(
                lambda: self._readings is not seen, min(timeout_s, 0.01)
            )


def jaws_of(
    opening: float | None = 0.5,
    *,
    age_s: float | None = 0.05,
    sample_s: float | None = None,
    valid: bool = True,
) -> JawReading:
    """A jaw reading; sample_s is on the robot side's clock, the machine's here."""
    sample = time.monotonic() - (age_s or 0.0) if sample_s is None else sample_s
    return JawReading(opening, valid, round(sample * 1e9), age_s, 0, 1)


def readings_of(
    q: list[float | None] | None = None,
    *,
    age_s: float | None = 0.05,
    sample_s: float | None = None,
    jaws: JawReading | None = None,
) -> Readings:
    """Readings taken at this moment whose arm reading was `age_s` old then.

    sample_s is the read end of the arm reading's oldest joint read, on the
    robot side's monotonic clock, which is this machine's in these tests.
    """
    q = POSE if q is None else q
    sample = time.monotonic() - (age_s or 0.0) if sample_s is None else sample_s
    return Readings(
        robot=ROBOT,
        session_id=SESSION,
        arm=ArmReading(
            q=tuple(q),
            valid=tuple(value is not None for value in q),
            sample_robot_mono_ns=round(sample * 1e9),
            age_s=age_s,
            received_ws_mono_ns=0,
            sequence=1,
            clock_two_way=True,
        ),
        jaws=jaws,
        window=None,
        taken_ws_mono_ns=time.monotonic_ns(),
    )


class LibraryRig:
    """An adapter on a readings source and on the scripted robot side."""

    PIN = Pinned(SESSION, 1, 0)

    def __init__(self, with_source: bool = True, **settings: Any) -> None:
        self.thor = ScriptedThor()
        self.link = AgentLink(self.thor.agent_end)
        self.source = Source()
        self.log: list[tuple] = []
        self.checker = Checker(self.log)
        self.times = FrameTimes()
        self.check = CheckAhead(self.checker, self.times, period_s=PERIOD_S)
        self.settings = ArmSettings(
            **{
                "expected_profile_id": "sim-6dof",
                "allow_unnamed_calibration": True,
                **settings,
            }
        )
        self.adapter = Arm(
            PROFILE,
            link=self.link,
            settings=self.settings,
            readings=self.source if with_source else None,
        )
        self.adapter.connect()
        self.adapter.bind_checker(self.check)
        self.adapter.open_task(self.PIN)

    def new_grid(self) -> None:
        """Install an obstacle grid from a camera frame captured at this moment."""
        grid = self.checker.occupancy
        frame_t = time.monotonic()
        self.times.note(frame_t, time.time())
        with grid._refresh_lock:
            grid._last_refresh = frame_t
            grid.refreshes += 1

    def move(self, goal: list[float], duration_s: float = 0.5) -> bool:
        self.new_grid()
        return self.adapter.stream_to(
            np.asarray(goal, float), duration_s, approve=self.checker.approve
        )

    def shown(self, **fields: Any) -> None:
        """Wait until the link's newest ROBOT_STATE has these values."""
        self.thor.fields.update(fields)

        def has() -> bool:
            state = self.link.state()
            return all(getattr(state, name) == value for name, value in fields.items())

        until(has, f"a ROBOT_STATE with {fields}")

    def close(self) -> None:
        self.link.close()
        self.thor.close()


@pytest.fixture
def make_rig() -> Iterator[Callable[..., LibraryRig]]:
    made: list[LibraryRig] = []

    def make(**settings: Any) -> LibraryRig:
        made.append(LibraryRig(**settings))
        return made[-1]

    yield make
    for rig in made:
        rig.close()


@pytest.fixture
def rig(make_rig: Callable[..., LibraryRig]) -> LibraryRig:
    return make_rig()


# The pose


def test_the_pose_comes_from_the_arm_reading(rig: LibraryRig, apai_names: Any) -> None:
    rig.source.give(readings_of(jaws=jaws_of(0.5)))
    # ROBOT_STATE is fresh and says another pose: the link's own path would give it.
    assert [sample.value for sample in rig.link.state().joints] == [0.0] * N_JOINTS
    state = rig.adapter.get_state()
    assert rig.source.waits == 0  # not waited for
    assert isinstance(state, apai_names.RobotState)
    assert list(state.q) == POSE
    assert (state.gripper_pos, state.gripper_valid) == (pytest.approx(HALF_OPEN), True)
    # The source was asked with the age limit of the adapter's settings.
    assert rig.source.asked == [rig.settings.readings_max_age_s] == [LIMIT_S]
    # The same pose where nothing may wait: the arm mask's read.
    assert list(rig.adapter._state_now().q) == POSE


def test_the_age_limit_is_the_agent_files_robot_state_max_age_s() -> None:
    settings = agent_config.load_settings(
        Path(agent_config.__file__).resolve().parents[4] / "configs" / "agent.yaml"
    )
    changed = dataclasses.replace(
        settings, robot_state=dataclasses.replace(settings.robot_state, max_age_s=0.3)
    )
    assert agent_config.arm_settings(changed).readings_max_age_s == 0.3
    shipped = agent_config.arm_settings(settings).readings_max_age_s
    assert shipped == settings.robot_state.max_age_s == ArmSettings().readings_max_age_s


def test_a_joint_that_is_not_valid_is_not_yet_a_pose(
    make_rig: Callable[..., LibraryRig],
) -> None:
    rig = make_rig(fresh_wait_s=0.2)
    partial = [*POSE[:3], None, *POSE[4:]]
    rig.source.give(readings_of(partial))
    began = time.monotonic()
    with pytest.raises(RuntimeError) as raised:
        rig.adapter.get_state()
    # Waited for, at most fresh_wait_s, and it sent nothing meanwhile.
    assert 0.2 <= time.monotonic() - began < 1.0
    assert str(raised.value) == (
        f"{STATE_LOST}: the arm reading has no valid value of joint(s) 3"
    )
    assert rig.source.waits >= 2
    # Readings with every joint that come during the wait are the pose.
    rig.source.waits = 0
    rig.source.on_wait = lambda count: (
        rig.source.give(readings_of()) if count == 3 else None
    )
    assert list(rig.adapter.get_state().q) == POSE
    assert rig.source.waits == 3
    # An arm reading of another joint count is no pose, and is not waited for.
    rig.source.give(readings_of(POSE[:5]))
    rig.source.waits = 0
    with pytest.raises(RuntimeError, match="has 5 joints, the arm profile 6"):
        rig.adapter.get_state()
    assert rig.source.waits == 0
    assert not rig.thor.moves and not rig.thor.grippers and not rig.thor.others


def test_an_arm_reading_over_the_age_limit_is_refused_with_the_reason(
    make_rig: Callable[..., LibraryRig],
) -> None:
    rig = make_rig(fresh_wait_s=0.1)
    rig.source.give(readings_of(age_s=LIMIT_S + 0.1))
    with pytest.raises(RuntimeError) as raised:
        rig.adapter.get_state()
    text = str(raised.value)
    assert text.startswith(f"{STATE_LOST}: the arm reading is 0.")
    assert text.endswith(f" s old, over {LIMIT_S:g} s")
    # A reading that was young enough grows old while nothing newer comes.
    rig.source.give(readings_of(age_s=LIMIT_S - 0.05))
    assert list(rig.adapter.get_state().q) == POSE
    until(lambda: rig.source.arm_age_s() > LIMIT_S, "the reading to pass the age limit")
    with pytest.raises(RuntimeError, match=f"s old, over {LIMIT_S:g} s"):
        rig.adapter.get_state()
    # A reading without an age is refused too, with the source's own words.
    rig.source.give(readings_of(age_s=None))
    with pytest.raises(RuntimeError) as raised:
        rig.adapter.get_state()
    assert str(raised.value) == f"{STATE_LOST}: {library.NO_AGE}"
    # No reason of the link's own path is given: ROBOT_STATE was fresh all along.
    assert "robot link feedback lost" not in text


def test_the_poses_time_is_now_less_the_readings_age(rig: LibraryRig) -> None:
    before = time.monotonic()
    rig.source.give(readings_of(age_s=0.2))
    after = time.monotonic()
    state = rig.adapter.get_state()
    # The arm was measured 0.2 s before the readings were taken.
    assert before - 0.2 - 1e-6 <= state.t <= after - 0.2 + 1e-6
    # The age goes on from the moment the readings were taken: the pose of a
    # later call has the same time, not a newer one.
    until(lambda: rig.source.arm_age_s() >= 0.3, "the reading to grow older")
    later = rig.adapter.get_state()
    assert later.t == pytest.approx(state.t, abs=1e-6)
    assert later.t <= time.monotonic() - 0.3


# A pose from after a call began


def test_a_fresh_pose_needs_an_arm_reading_from_after_the_mark(
    make_rig: Callable[..., LibraryRig], apai_names: Any
) -> None:
    rig = make_rig(fresh_wait_s=0.3, state_max_age_s=1.0)
    source = rig.source
    # A reading from before the call: young enough for a pose, not fresh.
    source.give(readings_of(age_s=0.1))
    assert list(rig.adapter.get_state().q) == POSE
    began = time.monotonic()
    with pytest.raises(apai_names.SafetyViolation) as raised:
        rig.adapter._fresh_state()
    assert 0.3 <= time.monotonic() - began < 1.0
    assert str(raised.value) == "no fresh joint readings; no motion sent"

    # A reading whose oldest joint read ended after the call began is taken.
    moved = [value + 0.001 for value in POSE]

    def newer(count: int) -> None:
        if count == 2:
            source.give(readings_of(moved, age_s=0.0, sample_s=time.monotonic()))

    source.waits, source.on_wait = 0, newer
    state = rig.adapter._fresh_state()
    assert list(state.q) == moved and source.waits == 2
    assert (state.gripper_pos, state.gripper_valid) == (0.0, False)
    assert state.t == pytest.approx(time.monotonic(), abs=0.05)

    # The mark is the Thor's clock of the newest ROBOT_STATE: a reading that
    # ended at that very time is not from after it.
    rig.thor.publishing = False
    until(
        lambda: time.monotonic() - rig.link.state_arrived_s() > 0.05,
        "the last ROBOT_STATE",
    )
    mark = rig.link.state().clock_mono_s
    source.on_wait = lambda count: None
    source.give(readings_of(sample_s=mark + 1e-6, age_s=0.0))
    assert list(rig.adapter._fresh_state().q) == POSE
    source.give(readings_of(sample_s=mark, age_s=0.0))
    with pytest.raises(apai_names.SafetyViolation, match="no fresh joint readings;"):
        rig.adapter._fresh_state()

    # A fresh reading with a joint missing is no pose, and the reason is told.
    source.give(readings_of([None, *POSE[1:]], sample_s=mark + 1.0, age_s=0.0))
    with pytest.raises(apai_names.SafetyViolation) as raised:
        rig.adapter._fresh_state()
    assert str(raised.value) == (
        f"no fresh joint readings ({STATE_LOST}: the arm reading has no valid "
        "value of joint(s) 0); no motion sent"
    )
    # Without a ROBOT_STATE young enough there is no mark.
    until(lambda: time.monotonic() - rig.link.state_arrived_s() > 1.0, "an old state")
    source.give(readings_of(sample_s=time.monotonic(), age_s=0.0))
    with pytest.raises(apai_names.SafetyViolation, match="ROBOT_STATE is"):
        rig.adapter._fresh_state()
    assert not rig.thor.moves


# The jaws


def test_the_jaw_reading_is_known_only_after_the_last_target_and_within_fresh_s(
    make_rig: Callable[..., LibraryRig],
) -> None:
    rig = make_rig(state_max_age_s=0.3)
    adapter, fresh_s = rig.adapter, rig.settings.fresh_s
    known, unknown = (pytest.approx(HALF_OPEN), True), (0.0, False)

    def read(jaws: JawReading | None) -> tuple[float, bool]:
        return adapter._readings_jaws(readings_of(jaws=jaws), time.monotonic_ns())

    # No arm setpoint was sent yet: ROBOT_STATE names no target time.
    assert rig.link.state().target_t is None
    assert read(jaws_of(0.5)) == known
    assert read(jaws_of(0.5, age_s=fresh_s - 0.1)) == known
    assert read(jaws_of(0.5, age_s=fresh_s + 0.1)) == unknown  # too old
    assert read(jaws_of(0.5, age_s=None)) == unknown  # no age to hold it against
    assert read(jaws_of(0.5, valid=False)) == unknown
    assert read(jaws_of(None, valid=True)) == unknown
    assert read(None) == unknown
    # A jaw reading from before the last arm setpoint is unknown; one from the
    # setpoint's own time, or later, is known.
    target_t = time.monotonic()
    rig.shown(target_t=target_t)
    assert read(jaws_of(0.5, sample_s=target_t - 0.001)) == unknown
    assert read(jaws_of(0.5, sample_s=target_t)) == known
    assert read(jaws_of(0.5, sample_s=target_t + 0.001)) == known
    # Through get_state(): the jaws of the readings, not those of ROBOT_STATE.
    rig.thor.jaws = GripperState(0.9, time.monotonic(), True, True, 0.9, False, "empty")
    until(lambda: rig.link.state().gripper.opening == 0.9, "the link's jaw reading")
    rig.source.give(readings_of(jaws=jaws_of(0.5, sample_s=target_t + 0.001)))
    state = adapter.get_state()
    assert (state.gripper_pos, state.gripper_valid) == known
    rig.source.give(readings_of(jaws=jaws_of(0.5, sample_s=target_t - 0.001)))
    state = adapter.get_state()
    assert (state.gripper_pos, state.gripper_valid) == unknown
    assert list(state.q) == POSE  # the pose stands without the jaws
    # Without a ROBOT_STATE young enough the last setpoint's time is not known.
    rig.thor.publishing = False
    until(lambda: time.monotonic() - rig.link.state_arrived_s() > 0.3, "an old state")
    assert read(jaws_of(0.5, sample_s=time.monotonic())) == unknown


def test_the_jaw_before_falls_back_to_the_last_target_of_robot_state(
    rig: LibraryRig,
) -> None:
    before = rig.adapter._jaw_before
    # ROBOT_STATE: a jaw reading of 0.9 and a last target of 0.25.
    rig.thor.jaws = GripperState(
        0.9, time.monotonic(), True, True, 0.25, False, "empty"
    )
    until(lambda: rig.link.state().gripper.last_target == 0.25, "the last target")
    # The jaw reading of the readings, of any age.
    rig.source.give(readings_of(jaws=jaws_of(0.5), age_s=5.0))
    assert before() == 0.5
    assert rig.source.asked[-1] is None
    # None that is valid: the last target of ROBOT_STATE, never its jaw reading.
    rig.source.give(readings_of(jaws=jaws_of(0.5, valid=False)))
    assert before() == 0.25
    rig.source.give(readings_of(jaws=None))
    assert before() == 0.25
    rig.source.lost = NOTHING_SERVES
    assert before() == 0.25
    rig.source.lost, rig.source.stale = "", "robot state and ROBOT_STATE disagree: x"
    assert before() == 0.25
    # Without a last target the opening before is unknown.
    rig.thor.jaws = GripperState(
        0.9, time.monotonic(), True, True, None, False, "empty"
    )
    until(lambda: rig.link.state().gripper.last_target is None, "no last target")
    assert before() is None


def test_a_jaw_command_waits_for_the_jaw_reading_that_robot_state_shows(
    rig: LibraryRig,
) -> None:
    source, thor = rig.source, rig.thor
    read_at = time.monotonic()
    # The robot side read its jaws at read_at; the readings still hold an
    # older jaw reading.
    thor.jaws = GripperState(0.5, read_at, True, True, 0.5, False, "empty")
    until(lambda: rig.link.state().gripper.t == read_at, "the link's jaw reading")
    source.give(readings_of(jaws=jaws_of(0.9, sample_s=read_at - 0.2)))

    def caught_up(count: int) -> None:
        if count == 3:
            source.give(readings_of(jaws=jaws_of(0.5, sample_s=read_at)))

    source.on_wait = caught_up
    rig.adapter.set_gripper(HALF_OPEN)
    assert len(thor.grippers) == 1 and source.waits == 3
    state = rig.adapter.get_state()
    assert (state.gripper_pos, state.gripper_valid) == (pytest.approx(HALF_OPEN), True)
    # Readings that never show it are waited for 0.3 s at most.
    source.give(readings_of(jaws=jaws_of(0.9, sample_s=read_at - 0.2)))
    source.on_wait = lambda count: None
    began = time.monotonic()
    rig.adapter.set_gripper(HALF_OPEN)
    assert time.monotonic() - began < 0.3 + 0.3 + 0.5  # two waits and their slack
    assert len(thor.grippers) == 2


def test_a_move_waits_for_the_jaw_reading_that_robot_state_shows(
    rig: LibraryRig,
) -> None:
    source, thor = rig.source, rig.thor
    thor.at_first_permit = ("completed", "", {"outcome": "completed", "sent": 25}, [])
    # ROBOT_STATE: the last arm setpoint went out at sent_at and the jaws were
    # read after it, as the robot app reads them at a move's end.
    sent_at = time.monotonic()
    read_at = sent_at + 0.01
    thor.jaws = GripperState(0.5, read_at, True, True, 0.5, False, "empty")
    rig.shown(target_t=sent_at)
    until(lambda: rig.link.state().gripper.t == read_at, "the link's jaw reading")
    after_end: list[float] = []  # each wait for readings behind the move's RESULT
    caught_up_at = [3]  # the wait that brings the jaw reading from read_at

    def readings_come(count: int) -> None:
        move_id = thor.moves[-1].command_id if thor.moves else ""
        if rig.link.final_result(move_id) is not None:
            after_end.append(time.monotonic())
        late = len(after_end) in caught_up_at
        # The arm reading is new each time; the jaw reading is the one from
        # before the move until the wait that catches up.
        jaws = jaws_of(0.5, sample_s=read_at if late else sent_at - 0.2)
        source.give(readings_of(age_s=0.0, sample_s=time.monotonic(), jaws=jaws))

    readings_come(0)
    source.on_wait = readings_come
    goal = [value + 0.05 for value in POSE]
    assert rig.move(goal) is True
    assert len(after_end) == 3
    # The first pose after the move shows the jaws as ROBOT_STATE does.
    state = rig.adapter.get_state()
    assert (state.gripper_pos, state.gripper_valid) == (pytest.approx(HALF_OPEN), True)
    # Readings that never show it end the wait after the time a ROBOT_STATE is
    # waited for, and the jaws then stay unknown.
    after_end.clear()
    caught_up_at.clear()
    readings_come(0)
    assert rig.move(goal) is True
    assert after_end
    assert after_end[-1] - after_end[0] < arm_adapter._REFLECT_S + 0.5  # and slack
    state = rig.adapter.get_state()
    assert (state.gripper_pos, state.gripper_valid) == (0.0, False)
    assert list(state.q) == POSE


# Moves


def test_a_move_starts_at_the_arm_reading_from_after_the_call_began(
    rig: LibraryRig,
) -> None:
    source, thor = rig.source, rig.thor
    thor.at_first_permit = ("completed", "", {"outcome": "completed", "sent": 25}, [])
    source.give(readings_of())
    moved = [value + 0.002 for value in POSE]
    # Each wait for readings brings one whose joints were read at that moment.
    source.on_wait = lambda count: source.give(
        readings_of(moved, age_s=0.0, sample_s=time.monotonic())
    )
    goal = [value + 0.05 for value in moved]
    assert rig.move(goal) is True
    (move,) = thor.moves
    assert list(move.start_q) == moved  # not POSE, and not ROBOT_STATE's zeros
    assert list(move.setpoints[-1]) == pytest.approx(goal)


def test_a_lost_server_sends_no_move(
    make_rig: Callable[..., LibraryRig], apai_names: Any
) -> None:
    rig = make_rig(fresh_wait_s=0.3)
    source, thor = rig.source, rig.thor
    source.give(readings_of())
    source.lost = NOTHING_SERVES
    # A pose: refused at once, a lost server is not waited for.
    with pytest.raises(RuntimeError) as raised:
        rig.adapter.get_state()
    assert str(raised.value) == f"{STATE_LOST}: {NOTHING_SERVES}"
    assert not isinstance(raised.value, apai_names.SafetyViolation)
    # A move: refused before anything is sent, with the same reason.
    with pytest.raises(apai_names.SafetyViolation) as raised:
        rig.move(SHORT)
    assert source.waits == 0
    assert str(raised.value) == (
        f"no fresh joint readings ({STATE_LOST}: {NOTHING_SERVES}); no motion sent"
    )
    assert not thor.moves and not thor.permits and not rig.log
    assert rig.adapter._latched is False and rig.checker.halts == []
    # Readings that disagree with ROBOT_STATE are waited for, then refused.
    source.lost = ""
    source.stale = library.DISAGREE.format(first="no joint read in common with x")
    with pytest.raises(apai_names.SafetyViolation) as raised:
        rig.move(SHORT)
    assert str(raised.value) == (
        f"no fresh joint readings ({STATE_LOST}: {source.stale}); no motion sent"
    )
    assert not thor.moves and not thor.permits
    # The robot connection was up all the while, and the next move goes out.
    assert rig.link.lost_reason() is None
    source.stale = ""
    source.on_wait = lambda count: source.give(
        readings_of(age_s=0.0, sample_s=time.monotonic())
    )
    thor.at_first_permit = ("completed", "", {"outcome": "completed", "sent": 25}, [])
    assert rig.move([value + 0.05 for value in POSE]) is True
    assert len(thor.moves) == 1


def run_move(rig: LibraryRig, during: Callable[[], None]) -> Any:
    """One move of the scripted robot side that runs until `during` has ended.

    during() runs on another thread while the permit loop goes round. The
    move's outcome: True, False or the error it raised.
    """
    source, thor = rig.source, rig.thor
    source.give(readings_of())
    source.on_wait = lambda count: source.give(
        readings_of(age_s=0.0, sample_s=time.monotonic())
    )
    before = len(thor.permits)

    def script() -> None:
        until(lambda: len(thor.permits) >= before + 2, "two permits of the move")
        source.on_wait = lambda count: None
        during()

    thread = in_thread(script)
    try:
        return rig.move([value + 0.05 for value in POSE])
    except Exception as error:
        return error
    finally:
        thread.join(10.0)
        assert not thread.is_alive()


def test_the_permit_loop_is_decided_by_robot_state_alone_and_records_the_arm_age(
    make_rig: Callable[..., LibraryRig],
) -> None:
    rig = make_rig(cancel_wait_s=0.3)
    source, thor = rig.source, rig.thor
    old_s = 4 * LIMIT_S
    seen: dict[str, Any] = {}

    def last_age() -> Any:
        return rig.adapter.last_move.get("arm_age_last_s")

    def readings_go_away() -> None:
        # An arm reading far over the age limit, then no readings at all:
        # the permits go on, because ROBOT_STATE goes on.
        source.give(readings_of(age_s=old_s))
        count = len(thor.permits)
        until(lambda: len(thor.permits) >= count + 3, "permits on an old arm reading")
        seen["old"] = last_age()
        source.lost = NOTHING_SERVES
        count = len(thor.permits)
        until(lambda: len(thor.permits) >= count + 3, "permits without readings")
        seen["lost"] = last_age()
        thor.progress(25)
        thor.end_move("completed", "", {"outcome": "completed", "sent": 25}, [])

    assert run_move(rig, readings_go_away) is True
    stats = rig.adapter.last_move
    # The arm reading's age of each pass was noted, and nothing else came of it.
    assert seen["old"] >= old_s
    assert seen["lost"] is None
    assert stats["arm_age_last_s"] is None
    assert old_s <= stats["arm_age_max_s"] < old_s + 10.0
    assert source.ages >= stats["passes"] >= 6
    assert stats["status"] == "completed" and "cancelled" not in stats
    assert all(permit.through_index >= 0 for permit in thor.permits)
    assert rig.adapter._latched is False

    # The other way round: readings that are young, and a ROBOT_STATE that
    # stops coming. The permits stop, as on the link's own path.
    source.lost = ""
    thor.on_cancel = None  # the robot side has gone quiet
    sent = len(thor.permits)

    def robot_state_goes_away() -> None:
        source.give(readings_of(age_s=0.0, sample_s=time.monotonic()))
        thor.publishing = False
        until(lambda: rig.adapter._latched, "the end of the permits")

    ended = run_move(rig, robot_state_goes_away)
    assert isinstance(ended, RobotLinkError)
    assert "ROBOT_STATE is" in str(ended) and "the permits were stopped" in str(ended)
    assert thor.permits[-1].through_index == -1  # the cancel
    assert len(thor.permits) > sent
    # The arm reading was young in every pass of that move.
    assert rig.adapter.last_move["arm_age_max_s"] < LIMIT_S


def test_without_a_readings_source_a_move_notes_no_arm_age() -> None:
    rig = LibraryRig(with_source=False)
    try:
        assert rig.adapter._readings is None
        # ROBOT_STATE has a jaw reading that readings could be waited for.
        rig.thor.jaws = GripperState(
            0.5, time.monotonic(), True, True, 0.5, False, "empty"
        )
        until(lambda: rig.link.state().gripper.t is not None, "the jaw reading")
        rig.thor.at_first_permit = (
            "completed",
            "",
            {"outcome": "completed", "sent": 25},
            [],
        )
        assert rig.move(SHORT) is True
        # The pose was ROBOT_STATE's, and the source was never asked.
        assert list(rig.thor.moves[0].start_q) == [0.0] * N_JOINTS
        assert not [key for key in rig.adapter.last_move if key.startswith("arm_age")]
        assert rig.source.asked == [] and rig.source.ages == rig.source.waits == 0
    finally:
        rig.close()


# The module


def test_the_module_still_imports_no_isaac_capture() -> None:
    package = Path(arm_adapter.__file__).resolve().parents[3]
    code = (
        "import sys\n"
        "from isaaccapture_examples.agentic_remote.agent import arm_adapter\n"
        "from isaaccapture_examples.agentic_remote.agent import self_mask, launcher\n"
        "arm_adapter.ArmSettings()\n"
        "loaded = [n for n in sys.modules if n.split('.')[0] in ('apai', 'isaaccapture')]\n"
        "assert not loaded, loaded\n"
        # The source of the readings is loaded only when a file asks for it.
        "assert not [n for n in sys.modules if n.endswith('.readings.library')]\n"
        "assert [n for n in sys.modules if n.endswith('.readings.model')]\n"
    )
    env = {**os.environ, "PYTHONPATH": str(package), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    # The adapter names no class of the source: it takes what it is given.
    source = Path(arm_adapter.__file__).read_text(encoding="utf-8")
    assert "LibrarySource(" not in source and "readings.library" not in source
