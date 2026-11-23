# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Readings from Isaac Capture held against a ROBOT_STATE, joint read by joint read.

Every Readings and every ROBOT_STATE here is made by hand: nothing is started
and no package is needed.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence

from isaaccapture_examples.agentic_remote.protocol.messages import (
    GripperState,
    JointSample,
    RobotState,
)
from isaaccapture_examples.agentic_remote.readings.cross_check import (
    ANOTHER_SESSION,
    NOTHING_IN_COMMON,
    disagreements,
)
from isaaccapture_examples.agentic_remote.readings.model import (
    ArmReading,
    JawReading,
    Readings,
    ReadWindow,
)

SESSION = "5f3c9a1e5d7b4c2a9e8f7a6b5c4d3e2f"
ROBOT = "sim-arm"
JOINTS = 3
# A time of the robot app's monotonic clock, in s, and the time one read takes.
T0 = 1000.0
READ_S = 0.008


def read(joint: int, value: float, end: float, valid: bool = True) -> JointSample:
    """One joint read that ended at `end` on the robot app's monotonic clock."""
    return JointSample(joint, value, end - READ_S, end, valid)


def as_32_bit(value: float) -> float:
    """A position as the joints record of Isaac Capture carries it."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def whole_ns(seconds: float) -> int:
    return round(seconds * 1e9)


def reads_of(values: Sequence[float], start: float = T0) -> list[JointSample]:
    """One read per joint, one after the other from `start` on."""
    return [
        read(joint, value, start + 0.01 * joint) for joint, value in enumerate(values)
    ]


def readings_of(
    reads: Sequence[JointSample] | None,
    *,
    q: Sequence[float | None] | None = None,
    session_id: str = SESSION,
    sequence: int = 1,
    age_s: float | None = 0.1,
    taken_ns: int = 0,
    jaws: float | None = 0.5,
) -> Readings:
    """Readings as a robot app's hand-over gives them: the arm is the newest valid
    read of each joint, as a 32-bit number, unless q says otherwise."""
    reads = None if reads is None else tuple(reads)
    if q is None:
        newest: dict[int, JointSample] = {}
        for sample in sorted(reads or (), key=lambda s: s.t_end):
            if sample.valid:
                newest[sample.joint] = sample
        q = [
            as_32_bit(newest[joint].value) if joint in newest else None
            for joint in range(JOINTS)
        ]
        ends = [sample.t_end for sample in newest.values()] or [T0]
    else:
        ends = [sample.t_end for sample in reads or ()] or [T0]
    window = None
    if reads is not None:
        newest_end = max((sample.t_end for sample in reads), default=T0)
        window = ReadWindow(reads, whole_ns(newest_end), age_s)
    return Readings(
        robot=ROBOT,
        session_id=session_id,
        arm=ArmReading(
            q=tuple(q),
            valid=tuple(value is not None for value in q),
            sample_robot_mono_ns=whole_ns(min(ends)),
            age_s=age_s,
            received_ws_mono_ns=taken_ns,
            sequence=sequence,
            clock_two_way=True,
        ),
        jaws=None
        if jaws is None
        else JawReading(jaws, True, whole_ns(T0), age_s, taken_ns, sequence),
        window=window,
        taken_ws_mono_ns=taken_ns,
    )


def state_of(
    reads: Sequence[JointSample],
    *,
    session_id: str = SESSION,
    seq: int = 1,
    now: float = T0 + 0.1,
) -> RobotState:
    """A ROBOT_STATE whose recent window holds `reads`, as the robot app builds one."""
    newest: list[JointSample] = []
    for joint in range(JOINTS):
        mine = [s for s in reads if s.joint == joint and s.valid]
        mine.sort(key=lambda s: s.t_end)
        newest.append(mine[-1] if mine else JointSample(joint, 0.0, 0.0, 0.0, False))
    return RobotState(
        seq=seq,
        session_id=session_id,
        clock_mono_s=now,
        clock_wall_s=now + 1.7e9,
        joints=newest,
        recent=sorted(reads, key=lambda s: s.t_end),
        target_q=None,
        target_t=None,
        gripper=GripperState(0.5, now, True, True, None, False, "empty"),
        owner="nobody",
        owner_number=1,
        stop_number=0,
        stop_level="none",
        fault_reason="",
        limit_set_version="agent-1",
        motion="rest_hold",
        move_id="",
        move_index=0,
        move_total=0,
        last_result=None,
        assistance_wait_s=None,
        torque_on=True,
        view_age_s=None,
        teleop_stage="",
        controller_age_s=None,
        health={},
    )


def test_equal_reads_agree() -> None:
    reads = reads_of([0.1, -0.2, 0.3])
    assert disagreements(readings_of(reads), state_of(reads)) == []
    # The two need not be of one moment: one read in both is enough.
    later = [*reads[1:], read(0, 0.11, T0 + 0.05)]
    assert disagreements(readings_of(reads), state_of(later)) == []
    assert disagreements(readings_of(later), state_of(reads)) == []
    # A read that is not valid agrees with itself.
    failed = [*reads, read(1, 0.0, T0 + 0.06, valid=False)]
    assert disagreements(readings_of(failed), state_of(failed)) == []


def test_a_read_with_another_value_disagrees() -> None:
    reads = reads_of([0.1, -0.2, 0.3])
    moved = [reads[0], read(1, -0.25, reads[1].t_end), reads[2]]
    found = disagreements(readings_of(moved), state_of(reads))
    assert found == [
        f"joint 1 read at {reads[1].t_end!r}: -0.25 here, -0.2 in ROBOT_STATE"
    ]
    # The same read, valid on one side only.
    failed = [reads[0], read(1, -0.2, reads[1].t_end, valid=False), reads[2]]
    found = disagreements(readings_of(reads), state_of(failed))
    assert found == [
        f"joint 1 read at {reads[1].t_end!r}: -0.2 here, -0.2 (not valid) in ROBOT_STATE"
    ]
    # Each read that differs is named, oldest first.
    found = disagreements(readings_of(reads_of([0.2, -0.3, 0.4])), state_of(reads))
    assert [text.split(" read at ")[0] for text in found] == [
        "joint 0",
        "joint 1",
        "joint 2",
    ]


def test_no_read_in_common_disagrees() -> None:
    here = reads_of([0.1, -0.2, 0.3])
    there = reads_of([0.1, -0.2, 0.3], start=T0 + 0.001)
    assert disagreements(readings_of(here), state_of(there)) == [NOTHING_IN_COMMON]
    # A ROBOT_STATE without any read has nothing to be in common with.
    assert disagreements(readings_of(here), state_of([])) == []
    assert disagreements(readings_of(None, q=[None] * JOINTS), state_of([])) == []


def test_readings_without_joint_reads_disagree() -> None:
    reads = reads_of([0.1, -0.2, 0.3])
    state = state_of(reads)
    # No arm joint is valid: only the jaw opening would be handed out.
    for window in (None, []):
        jaws_only = readings_of(window, q=[None] * JOINTS, jaws=0.0)
        assert jaws_only.jaws.opening != state.gripper.opening
        assert disagreements(jaws_only, state) == [NOTHING_IN_COMMON]
    # A pose that ROBOT_STATE holds, sent without the reads it came from.
    pose = [as_32_bit(sample.value) for sample in reads]
    assert disagreements(readings_of(None, q=pose), state) == [NOTHING_IN_COMMON]
    # A read that was never made is no joint read: not valid, both its times 0.
    never = [JointSample(joint, 0.0, 0.0, 0.0, False) for joint in range(JOINTS)]
    assert disagreements(readings_of(never, q=pose), state) == [NOTHING_IN_COMMON]
    # With one of ROBOT_STATE's reads the same readings agree.
    assert disagreements(readings_of(reads[:1], q=pose), state) == []


def test_an_arm_joint_that_matches_no_read_disagrees() -> None:
    reads = reads_of([0.1, -0.2, 0.3])
    q = [as_32_bit(0.1), as_32_bit(-0.2), as_32_bit(0.35)]
    found = disagreements(readings_of(reads, q=q), state_of(reads))
    assert found == [f"arm joint 2 ({q[2]!r}) is no joint read of the robot"]
    # A read of another joint with that value does not count.
    q = [as_32_bit(0.3), as_32_bit(-0.2), as_32_bit(0.3)]
    found = disagreements(readings_of(reads, q=q), state_of(reads))
    assert found == [f"arm joint 0 ({q[0]!r}) is no joint read of the robot"]
    # Neither does a read of that joint that is not valid.
    failed = [*reads[:2], read(2, 0.3, reads[2].t_end, valid=False)]
    q = [as_32_bit(0.1), as_32_bit(-0.2), as_32_bit(0.3)]
    found = disagreements(readings_of(failed, q=q), state_of(failed))
    assert found == [f"arm joint 2 ({q[2]!r}) is no joint read of the robot"]


def test_an_arm_value_is_compared_as_a_32_bit_number() -> None:
    reads = reads_of([0.1, -0.2, 1.0 / 3.0])
    assert as_32_bit(0.1) != 0.1
    # The joints record carries 32-bit numbers, the single reads 64-bit ones.
    assert disagreements(readings_of(reads), state_of(reads)) == []
    exact = [sample.value for sample in reads]
    found = disagreements(readings_of(reads, q=exact), state_of(reads))
    assert found == [
        f"arm joint {joint} ({exact[joint]!r}) is no joint read of the robot"
        for joint in (0, 1, 2)
        if as_32_bit(exact[joint]) != exact[joint]
    ]
    assert len(found) == 3
    # The read may be on either side: this window holds the read of joint 0 only.
    by_state = readings_of(reads[:1], q=[as_32_bit(value) for value in exact])
    assert [sample.joint for sample in by_state.window.reads] == [0]
    assert disagreements(by_state, state_of(reads)) == []
    # A value that no 32-bit number holds matches nothing and raises nothing.
    huge = readings_of([read(0, 1e300, T0)], q=[1e300, None, None])
    assert disagreements(huge, state_of([read(0, 1e300, T0)])) == [
        "arm joint 0 (1e+300) is no joint read of the robot"
    ]


def test_another_session_disagrees() -> None:
    reads = reads_of([0.1, -0.2, 0.3])
    other = state_of(reads, session_id="0" * 32)
    assert disagreements(readings_of(reads), other) == [ANOTHER_SESSION]
    # Nothing else is compared with a robot app's other run.
    wrong = readings_of(reads_of([0.9, 0.9, 0.9]), session_id="1" * 32)
    assert disagreements(wrong, state_of(reads)) == [ANOTHER_SESSION]


def test_a_joint_without_a_valid_reading_is_skipped() -> None:
    reads = [read(0, 0.1, T0), read(2, 0.3, T0 + 0.02)]
    readings = readings_of(reads)
    assert readings.arm.valid == (True, False, True)
    assert readings.arm.q[1] is None
    # ROBOT_STATE's entry for a joint that was never read is no read either.
    state = state_of(reads)
    assert state.joints[1] == JointSample(1, 0.0, 0.0, 0.0, False)
    assert disagreements(readings, state) == []
    # A position that is given for a joint marked not valid is not looked at.
    arm = ArmReading(
        q=(readings.arm.q[0], 7.0, readings.arm.q[2]),
        valid=(True, False, True),
        sample_robot_mono_ns=readings.arm.sample_robot_mono_ns,
        age_s=0.1,
        received_ws_mono_ns=0,
        sequence=1,
        clock_two_way=True,
    )
    odd = Readings(ROBOT, SESSION, arm, None, readings.window, 0)
    assert disagreements(odd, state) == []
