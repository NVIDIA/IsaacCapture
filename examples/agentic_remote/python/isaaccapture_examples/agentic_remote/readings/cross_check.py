# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Readings from Isaac Capture held against a ROBOT_STATE of the robot connection.

The Teleop Session Server takes robot state from any machine that reaches it.
The robot link service takes the robot connection from listed addresses only.
A joint read that both carry must be the same read, so a robot at the server
that is not the robot of the robot connection is found out.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..protocol.messages import JointSample, RobotState
    from .model import Readings

ANOTHER_SESSION = "another session"
NOTHING_IN_COMMON = "no joint read in common with ROBOT_STATE"


def disagreements(readings: Readings, state: RobotState) -> list[str]:
    """Where the readings and the ROBOT_STATE differ; empty when they agree.

    A joint read is known by its joint and the end of its read. The two need
    not be of one moment: each carries the robot app's recent window.
    """
    if readings.session_id != state.session_id:
        return [ANOTHER_SESSION]
    here = _by_read(() if readings.window is None else readings.window.reads)
    there = _by_read((*state.recent, *state.joints))
    found: list[str] = []
    both = sorted(here.keys() & there.keys(), key=lambda key: (key[1], key[0]))
    for key in both:
        mine, theirs = here[key], there[key]
        if (mine.value, mine.valid) != (theirs.value, theirs.valid):
            found.append(
                f"joint {key[0]} read at {key[1]!r}: {_shown(mine)} here, "
                f"{_shown(theirs)} in ROBOT_STATE"
            )
    # Readings that carry no joint read have none in common either.
    if there and not both:
        found.append(NOTHING_IN_COMMON)
    arm = readings.arm
    for joint, (q, valid) in enumerate(zip(arm.q, arm.valid)):
        if not valid or q is None:
            continue
        reads = [
            read
            for read in (*here.values(), *there.values())
            if read.joint == joint and read.valid
        ]
        if not any(_as_32_bit(read.value) == q for read in reads):
            found.append(f"arm joint {joint} ({q!r}) is no joint read of the robot")
    return found


def _by_read(reads: tuple[JointSample, ...]) -> dict[tuple[int, float], JointSample]:
    """The reads by (joint, read end).

    ROBOT_STATE's entry for a joint that was never read is left out: it is not
    valid and both its times are 0.
    """
    return {
        (read.joint, read.t_end): read
        for read in reads
        if read.valid or (read.t_start, read.t_end) != (0.0, 0.0)
    }


def _shown(read: JointSample) -> str:
    return repr(read.value) if read.valid else f"{read.value!r} (not valid)"


def _as_32_bit(value: float) -> float | None:
    """The value as the joints record carries it; None when it does not fit."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error):
        return None
