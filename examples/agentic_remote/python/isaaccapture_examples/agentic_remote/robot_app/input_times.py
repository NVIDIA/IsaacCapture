# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How old the inputs of an action were when the action reached the robot app.

One pure function over the field `inputs` of a MOVE, a PERMIT or a GRIPPER
(protocol/input_times.py). Its numbers are recorded and nothing else: no rule
of the robot app reads them. All are in s, at the action's arrival:

- state_age_s: since the robot sent the robot state reading.
- state_sample_age_s: since that reading was measured.
- frame_age_s: since the camera sender sent the camera frame.
- state_up_s, frame_up_s: from that send to the workstation's receipt.
- state_ws_s, frame_ws_s: from the receipt to the action's send.
- down_s: from the action's send to its arrival.
- wall_gap_s: the workstation's wall clock minus this machine's.

An age compares two times of this machine and needs no agreement between
the machines. Its three parts (up, workstation, down) add up to it and rest on
the two wall clocks agreeing; wall_gap_s, from the connection's own clock
estimate, says how far they do not.
"""

from __future__ import annotations

import math
from typing import Any

from ..protocol.input_times import InputTimes

# The clock estimate the split was checked against: `estimate` in the result.
ESTIMATE_TWO_WAY = "two_way"
ESTIMATE_ONE_WAY = "one_way"
ESTIMATE_NONE = "none"

# A clock offset is a 64-bit count of ns; anything larger is no estimate.
_OFFSET_LIMIT_NS = 1 << 63
# What the result repeats of the inputs: which reading and which camera frame.
_NAMED = (
    "state_source",
    "state_sequence",
    "frame_use",
    "frame_session_id",
    "frame_seq",
)


def ages(
    inputs: Any,
    *,
    now_mono_s: float,
    now_wall_s: float,
    offset: tuple[int, bool, bool] | None = None,
) -> dict[str, Any]:
    """The numbers of this module for one action; {} for a field that is no object.

    now_mono_s and now_wall_s are this machine's two clocks, read together.
    offset is LinkCarrier.clock_offset() of the connection the action came on;
    None for one without a clock estimate. A number whose values are missing,
    of the wrong kind or not finite is left out. Never raises on `inputs`.
    """
    if not isinstance(inputs, dict):
        return {}
    times = InputTimes.from_wire(inputs)
    wall_minus_mono = now_wall_s - now_mono_s
    sent = times.action_sent_ws_mono_s
    ws_wall_minus_mono = times.ws_wall_minus_mono_s
    state_sent = times.state_sent_robot_mono_s
    state_received = times.state_received_ws_mono_s
    frame_sent = times.frame_sent_robot_wall_s
    frame_received = times.frame_received_ws_mono_s
    sample_ns = times.state_sample_robot_mono_ns

    out: dict[str, Any] = {
        name: getattr(times, name)
        for name in _NAMED
        if getattr(times, name) is not None
    }
    numbers: dict[str, float | None] = {
        "state_age_s": _less(now_mono_s, state_sent),
        "state_sample_age_s": _less(
            now_mono_s, None if sample_ns is None else sample_ns / 1e9
        ),
        "state_up_s": _less(
            _plus(state_received, ws_wall_minus_mono),
            _plus(state_sent, wall_minus_mono),
        ),
        "state_ws_s": _less(sent, state_received),
        "frame_age_s": _less(now_wall_s, frame_sent),
        "frame_up_s": _less(_plus(frame_received, ws_wall_minus_mono), frame_sent),
        "frame_ws_s": _less(sent, frame_received),
        "down_s": _less(now_wall_s, _plus(sent, ws_wall_minus_mono)),
    }
    estimate, offset_s = _estimate(offset)
    numbers["wall_gap_s"] = _less(_less(ws_wall_minus_mono, wall_minus_mono), offset_s)
    out.update({name: value for name, value in numbers.items() if value is not None})
    out["estimate"] = estimate
    if math.isfinite(now_mono_s):
        out["arrived_robot_mono_s"] = now_mono_s
    return out


def _estimate(offset: Any) -> tuple[str, float | None]:
    """(which estimate, this machine's monotonic clock minus the workstation's in s)."""
    try:
        offset_ns, two_way, valid = offset
    except (TypeError, ValueError):
        return ESTIMATE_NONE, None
    if not valid or isinstance(offset_ns, bool) or not isinstance(offset_ns, int):
        return ESTIMATE_NONE, None
    if abs(offset_ns) >= _OFFSET_LIMIT_NS:
        return ESTIMATE_NONE, None
    return (ESTIMATE_TWO_WAY if two_way else ESTIMATE_ONE_WAY), offset_ns / 1e9


def _plus(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    total = a + b
    return total if math.isfinite(total) else None


def _less(a: float | None, b: float | None) -> float | None:
    return None if b is None else _plus(a, -b)
