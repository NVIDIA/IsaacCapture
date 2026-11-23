# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a workstation program gets of the arm: its joints, its jaws, its joint reads.

Every time names its clock. "robot_mono" is the robot app's monotonic clock,
"ws_mono" this machine's; both in whole nanoseconds. An age is in seconds and
was true at `Readings.taken_ws_mono_ns`.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..protocol.input_times import STATE_LIBRARY_ARM, STATE_LIBRARY_JAWS, InputTimes
from ..protocol.messages import JointSample


class ReadingsError(RuntimeError):
    """No readings can be handed out; the text says why."""


class ReadingsLost(ReadingsError):
    """Nothing serves the robot's readings."""


class ReadingsStale(ReadingsError):
    """The readings are too old, of another session, or disagree with ROBOT_STATE."""


@dataclass(frozen=True)
class ArmReading:
    """Per joint its newest valid read, in the order of WELCOME's joint names."""

    q: tuple[float | None, ...]  # None for a joint without a valid read
    valid: tuple[bool, ...]
    sample_robot_mono_ns: int  # the read end of the oldest of those reads
    age_s: float | None  # None without a clock estimate; never too small
    received_ws_mono_ns: int  # when the record reached the server
    sequence: int
    clock_two_way: bool  # False: age_s is too large
    sent_robot_mono_ns: int | None = None  # the robot app's publish call


@dataclass(frozen=True)
class JawReading:
    opening: float | None  # 0 closed .. 1 open; None when not valid
    valid: bool
    sample_robot_mono_ns: int  # when the jaws were read
    age_s: float | None
    received_ws_mono_ns: int
    sequence: int
    sent_robot_mono_ns: int | None = None  # the robot app's publish call


@dataclass(frozen=True)
class ReadWindow:
    """The single joint reads of the robot app's recent window, oldest first.

    Each joint's newest valid read is among them, however old it is.
    """

    reads: tuple[JointSample, ...]
    sample_robot_mono_ns: int  # the newest read end among them
    age_s: float | None


@dataclass(frozen=True)
class Readings:
    """The readings of one fetch from the server: they belong together."""

    robot: str
    session_id: str  # the robot app's session id, as its robot description names it
    arm: ArmReading
    jaws: JawReading | None
    window: ReadWindow | None
    taken_ws_mono_ns: int  # read before the fetch's first read

    def arm_age_s(self, now_ws_mono_ns: int) -> float | None:
        """How old the arm reading is at `now_ws_mono_ns`; None without an age."""
        return _age_at(self.arm.age_s, self.taken_ws_mono_ns, now_ws_mono_ns)

    def jaw_age_s(self, now_ws_mono_ns: int) -> float | None:
        """The same for the jaw reading; None without one or without an age."""
        age = None if self.jaws is None else self.jaws.age_s
        return _age_at(age, self.taken_ws_mono_ns, now_ws_mono_ns)


def state_input(reading: ArmReading | JawReading) -> InputTimes:
    """A reading of Isaac Capture's robot state as the robot state input of an action."""
    sent = reading.sent_robot_mono_ns
    return InputTimes().with_state(
        STATE_LIBRARY_ARM if isinstance(reading, ArmReading) else STATE_LIBRARY_JAWS,
        int(reading.sequence),
        int(reading.sample_robot_mono_ns),
        None if sent is None else sent / 1e9,
        reading.received_ws_mono_ns / 1e9,
    )


def _age_at(age_s: float | None, taken_ns: int, now_ns: int) -> float | None:
    if age_s is None:
        return None
    return age_s + (now_ns - taken_ns) / 1e9
