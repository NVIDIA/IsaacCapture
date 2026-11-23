# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The field `inputs` of a MOVE, a PERMIT and a GRIPPER: what the action was computed on.

It names the robot state reading and the camera frame behind the action and
carries four times of them. Each key names its machine, its clock and its unit:
"robot" is the Thor, "ws" the workstation; "mono" a machine's monotonic clock,
"wall" its wall clock; "_s" seconds, "_ns" whole nanoseconds.

The field is free-form on the wire and is read softly: a key that is missing or
has a value of the wrong kind is left out and the rest is used. Nothing here
raises on what a link carried. Standard library only.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

# state_source: where the robot state reading came from.
STATE_APP = "app:ROBOT_STATE"  # a ROBOT_STATE of the robot connection
STATE_LIBRARY = "library:"  # a series of Isaac Capture's robot state follows
STATE_LIBRARY_ARM = STATE_LIBRARY + "arm"
STATE_LIBRARY_JAWS = STATE_LIBRARY + "jaws"
STATE_SOURCES = (STATE_APP, STATE_LIBRARY_ARM, STATE_LIBRARY_JAWS)
# frame_use: which camera frame is named.
FRAME_GRID = "grid"  # the one of the obstacle grid the setpoints were checked on
FRAME_NEWEST = "newest"  # the newest one with a capture time
FRAME_USES = (FRAME_GRID, FRAME_NEWEST)

# A whole number of the field lies inside 64 bits; a larger one is left out.
_WHOLE_LIMIT = 1 << 63


@dataclass(frozen=True)
class InputTimes:
    """The inputs of one action; None where a value is not known."""

    state_source: str | None = None  # one of STATE_SOURCES
    # The reading's sequence number in its series, or ROBOT_STATE's seq.
    state_sequence: int | None = None
    # The reading's own time: when it was measured.
    state_sample_robot_mono_ns: int | None = None
    # When the robot sent the reading.
    state_sent_robot_mono_s: float | None = None
    # When the workstation received it.
    state_received_ws_mono_s: float | None = None
    frame_use: str | None = None  # one of FRAME_USES
    # The stereo pair: the camera receiver's session and the pair's number in it.
    frame_session_id: int | None = None
    frame_seq: int | None = None
    # When the camera sender sent the camera frame.
    frame_sent_robot_wall_s: float | None = None
    # When the camera receiver received it.
    frame_received_ws_mono_s: float | None = None
    # When the agent program handed the action to the robot link service.
    action_sent_ws_mono_s: float | None = None
    # The workstation's wall clock minus its monotonic clock, read at that moment.
    ws_wall_minus_mono_s: float | None = None

    def to_wire(self) -> dict[str, Any]:
        """The field as it travels: the known values only, each of its kind."""
        out = {}
        for name in _KINDS:
            value = _usable(name, getattr(self, name))
            if value is not None:
                out[name] = value
        return out

    @classmethod
    def from_wire(cls, obj: Any) -> InputTimes:
        """What a received field holds; never raises. Anything but an object is empty."""
        if not isinstance(obj, dict):
            return cls()
        return cls(**{name: _usable(name, obj.get(name)) for name in _KINDS})

    def with_state(
        self,
        source: str,
        sequence: int | None,
        sample_robot_mono_ns: int | None,
        sent_robot_mono_s: float | None,
        received_ws_mono_s: float | None,
    ) -> InputTimes:
        return dataclasses.replace(
            self,
            state_source=source,
            state_sequence=sequence,
            state_sample_robot_mono_ns=sample_robot_mono_ns,
            state_sent_robot_mono_s=sent_robot_mono_s,
            state_received_ws_mono_s=received_ws_mono_s,
        )

    def with_frame(
        self,
        use: str,
        session_id: int | None,
        seq: int | None,
        sent_robot_wall_s: float | None,
        received_ws_mono_s: float | None,
    ) -> InputTimes:
        return dataclasses.replace(
            self,
            frame_use=use,
            frame_session_id=session_id,
            frame_seq=seq,
            frame_sent_robot_wall_s=sent_robot_wall_s,
            frame_received_ws_mono_s=received_ws_mono_s,
        )

    def sent_at(self, ws_mono_s: float, ws_wall_minus_mono_s: float) -> InputTimes:
        return dataclasses.replace(
            self,
            action_sent_ws_mono_s=ws_mono_s,
            ws_wall_minus_mono_s=ws_wall_minus_mono_s,
        )


def _text(allowed: tuple[str, ...]) -> Any:
    def usable(value: Any) -> str | None:
        return value if isinstance(value, str) and value in allowed else None

    return usable


def _whole(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if -_WHOLE_LIMIT <= value < _WHOLE_LIMIT else None


def _seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


# Per key what its value must be; a value that is not is left out.
_KINDS = {
    "state_source": _text(STATE_SOURCES),
    "state_sequence": _whole,
    "state_sample_robot_mono_ns": _whole,
    "state_sent_robot_mono_s": _seconds,
    "state_received_ws_mono_s": _seconds,
    "frame_use": _text(FRAME_USES),
    "frame_session_id": _whole,
    "frame_seq": _whole,
    "frame_sent_robot_wall_s": _seconds,
    "frame_received_ws_mono_s": _seconds,
    "action_sent_ws_mono_s": _seconds,
    "ws_wall_minus_mono_s": _seconds,
}


def _usable(name: str, value: Any) -> Any:
    return None if value is None else _KINDS[name](value)
