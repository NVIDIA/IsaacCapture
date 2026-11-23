# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The field `inputs` of MOVE, PERMIT and GRIPPER, and the ages the robot app makes of it.

Two made-up machines stand for the Thor and the workstation. Their clocks are
known at every true moment, so each number the robot app computes can be held
against the true duration it stands for.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest
from isaaccapture_examples.agentic_remote.protocol import input_times as wire_times
from isaaccapture_examples.agentic_remote.protocol import messages
from isaaccapture_examples.agentic_remote.protocol.input_times import (
    FRAME_GRID,
    FRAME_NEWEST,
    STATE_APP,
    STATE_LIBRARY_ARM,
    STATE_LIBRARY_JAWS,
    InputTimes,
)
from isaaccapture_examples.agentic_remote.protocol.messages import (
    Gripper,
    Message,
    Move,
    Permit,
    ProtocolError,
    command_id_at_head,
    decode,
)
from isaaccapture_examples.agentic_remote.robot_app import app as app_module
from isaaccapture_examples.agentic_remote.robot_app.input_times import (
    ESTIMATE_NONE,
    ESTIMATE_ONE_WAY,
    ESTIMATE_TWO_WAY,
    ages,
)

# A wall clock holds a time of this size to about a quarter of a microsecond.
CLOSE = 2e-6


@dataclass(frozen=True)
class Machines:
    """A Thor and a workstation; `t` is the true time in s since the test began.

    wall_gap_s is how far the workstation's wall clock is ahead of the Thor's.
    """

    wall_gap_s: float = 0.0
    ROBOT_MONO_0: ClassVar[float] = 9_000.0
    ROBOT_WALL_0: ClassVar[float] = 1.7e9
    WS_MONO_0: ClassVar[float] = 310_000.0

    def robot_mono(self, t: float) -> float:
        return self.ROBOT_MONO_0 + t

    def robot_wall(self, t: float) -> float:
        return self.ROBOT_WALL_0 + t

    def ws_mono(self, t: float) -> float:
        return self.WS_MONO_0 + t

    def ws_wall(self, t: float) -> float:
        return self.robot_wall(t) + self.wall_gap_s

    def offset(self, two_way: bool = True) -> tuple[int, bool, bool]:
        """What the Thor's end of the robot connection knows of the clocks."""
        return (round((self.ROBOT_MONO_0 - self.WS_MONO_0) * 1e9), two_way, True)


# One action's true moments, in s: the robot measures its joints and sends
# the reading, the workstation receives it; the camera sender sends a camera
# frame, the workstation receives it; the workstation sends the action, the
# robot app gets it.
SAMPLED, STATE_SENT, STATE_RECEIVED = 0.000, 0.010, 0.014
FRAME_SENT, FRAME_RECEIVED = 0.020, 0.045
ACTION_SENT, ARRIVED = 0.100, 0.103


def inputs_of(machines: Machines, **changes: Any) -> dict[str, Any]:
    """What a workstation on these machines writes into the field."""
    field = {
        "state_source": STATE_LIBRARY_ARM,
        "state_sequence": 41,
        "state_sample_robot_mono_ns": round(machines.robot_mono(SAMPLED) * 1e9),
        "state_sent_robot_mono_s": machines.robot_mono(STATE_SENT),
        "state_received_ws_mono_s": machines.ws_mono(STATE_RECEIVED),
        "frame_use": FRAME_GRID,
        "frame_session_id": 3,
        "frame_seq": 77,
        "frame_sent_robot_wall_s": machines.robot_wall(FRAME_SENT),
        "frame_received_ws_mono_s": machines.ws_mono(FRAME_RECEIVED),
        "action_sent_ws_mono_s": machines.ws_mono(ACTION_SENT),
        "ws_wall_minus_mono_s": machines.ws_wall(ACTION_SENT)
        - machines.ws_mono(ACTION_SENT),
    }
    field.update(changes)
    return {name: value for name, value in field.items() if value is not ...}


def ages_on(
    machines: Machines, field: Any, offset: Any = ..., at: float = ARRIVED
) -> dict[str, Any]:
    """The robot app's numbers for an action that arrives at true time `at`."""
    return ages(
        field,
        now_mono_s=machines.robot_mono(at),
        now_wall_s=machines.robot_wall(at),
        offset=machines.offset() if offset is ... else offset,
    )


NUMBERS = (
    "state_age_s",
    "state_sample_age_s",
    "state_up_s",
    "state_ws_s",
    "frame_age_s",
    "frame_up_s",
    "frame_ws_s",
    "down_s",
    "wall_gap_s",
)


# The ages


def test_each_age_is_up_plus_workstation_plus_down() -> None:
    machines = Machines()
    told = ages_on(machines, inputs_of(machines))
    # With wall clocks that agree, each number is the true duration.
    true = {
        "state_age_s": ARRIVED - STATE_SENT,
        "state_sample_age_s": ARRIVED - SAMPLED,
        "state_up_s": STATE_RECEIVED - STATE_SENT,
        "state_ws_s": ACTION_SENT - STATE_RECEIVED,
        "frame_age_s": ARRIVED - FRAME_SENT,
        "frame_up_s": FRAME_RECEIVED - FRAME_SENT,
        "frame_ws_s": ACTION_SENT - FRAME_RECEIVED,
        "down_s": ARRIVED - ACTION_SENT,
        "wall_gap_s": 0.0,
    }
    for name, value in true.items():
        assert told[name] == pytest.approx(value, abs=CLOSE), name
    for kind in ("state", "frame"):
        parts = told[f"{kind}_up_s"] + told[f"{kind}_ws_s"] + told["down_s"]
        assert told[f"{kind}_age_s"] == pytest.approx(parts, abs=CLOSE)
    assert told["estimate"] == ESTIMATE_TWO_WAY
    assert told["arrived_robot_mono_s"] == machines.robot_mono(ARRIVED)

    # Wall clocks that disagree change no age: an age compares two times of
    # the Thor. They move time between the way up and the way down, and the
    # three parts add up as they did.
    apart = Machines(wall_gap_s=0.25)
    shifted = ages_on(apart, inputs_of(apart))
    for name in ("state_age_s", "state_sample_age_s", "frame_age_s"):
        assert shifted[name] == pytest.approx(true[name], abs=CLOSE), name
    for name in ("state_ws_s", "frame_ws_s"):
        assert shifted[name] == pytest.approx(true[name], abs=CLOSE), name
    assert shifted["state_up_s"] == pytest.approx(true["state_up_s"] + 0.25, abs=CLOSE)
    assert shifted["frame_up_s"] == pytest.approx(true["frame_up_s"] + 0.25, abs=CLOSE)
    assert shifted["down_s"] == pytest.approx(true["down_s"] - 0.25, abs=CLOSE)
    for kind in ("state", "frame"):
        parts = shifted[f"{kind}_up_s"] + shifted[f"{kind}_ws_s"] + shifted["down_s"]
        assert shifted[f"{kind}_age_s"] == pytest.approx(parts, abs=CLOSE)


@pytest.mark.parametrize("gap_s", [0.25, -0.25, 0.004, -3600.0])
def test_a_wall_clock_gap_is_found_with_the_right_sign(gap_s: float) -> None:
    machines = Machines(wall_gap_s=gap_s)
    told = ages_on(machines, inputs_of(machines))
    # The workstation's wall clock minus the Thor's.
    assert told["wall_gap_s"] == pytest.approx(gap_s, abs=CLOSE)
    assert told["estimate"] == ESTIMATE_TWO_WAY
    # The estimate of the first moments of a connection is named as such.
    early = ages_on(machines, inputs_of(machines), machines.offset(two_way=False))
    assert early["wall_gap_s"] == pytest.approx(gap_s, abs=CLOSE)
    assert early["estimate"] == ESTIMATE_ONE_WAY


@pytest.mark.parametrize(
    "offset",
    [
        None,
        (0, True, False),  # the connection has no estimate yet
        (0, True),
        "no estimate",
        (1.5, True, True),
        (True, True, True),
        (1 << 80, True, True),
    ],
)
def test_without_an_estimate_the_gap_is_left_out_and_the_ages_stand(
    offset: Any,
) -> None:
    machines = Machines(wall_gap_s=0.25)
    with_estimate = ages_on(machines, inputs_of(machines))
    told = ages_on(machines, inputs_of(machines), offset)
    assert told["estimate"] == ESTIMATE_NONE and "wall_gap_s" not in told
    for name in set(NUMBERS) - {"wall_gap_s"}:
        assert told[name] == with_estimate[name], name


def test_t1_is_the_number_the_workstation_sent_back() -> None:
    machines = Machines()
    told = ages_on(machines, inputs_of(machines))
    # The reading left the robot 10 ms after it was measured.
    assert told["state_sample_age_s"] - told["state_age_s"] == pytest.approx(
        STATE_SENT - SAMPLED, abs=CLOSE
    )
    # A ROBOT_STATE of the robot connection is sent as it is stamped.
    field = inputs_of(
        machines,
        state_source=STATE_APP,
        state_sample_robot_mono_ns=round(machines.robot_mono(STATE_SENT) * 1e9),
    )
    told = ages_on(machines, field)
    assert told["state_source"] == STATE_APP
    assert told["state_age_s"] == pytest.approx(told["state_sample_age_s"], abs=1e-8)


def test_a_reading_without_a_send_time_gives_the_sample_age_only() -> None:
    machines = Machines()
    told = ages_on(machines, inputs_of(machines, state_sent_robot_mono_s=...))
    assert "state_age_s" not in told and "state_up_s" not in told
    assert told["state_sample_age_s"] == pytest.approx(ARRIVED - SAMPLED, abs=CLOSE)
    # What needs no send time of the reading stands.
    assert told["state_ws_s"] == pytest.approx(ACTION_SENT - STATE_RECEIVED, abs=CLOSE)
    assert told["frame_age_s"] == pytest.approx(ARRIVED - FRAME_SENT, abs=CLOSE)
    assert told["down_s"] == pytest.approx(ARRIVED - ACTION_SENT, abs=CLOSE)


# Which numbers need which key of the field.
NEEDS = {
    "state_sample_robot_mono_ns": {"state_sample_age_s"},
    "state_sent_robot_mono_s": {"state_age_s", "state_up_s"},
    "state_received_ws_mono_s": {"state_up_s", "state_ws_s"},
    "frame_sent_robot_wall_s": {"frame_age_s", "frame_up_s"},
    "frame_received_ws_mono_s": {"frame_up_s", "frame_ws_s"},
    "action_sent_ws_mono_s": {"state_ws_s", "frame_ws_s", "down_s"},
    "ws_wall_minus_mono_s": {"state_up_s", "frame_up_s", "down_s", "wall_gap_s"},
}
WRONG = [..., None, "0.5", [0.5], {"s": 0.5}, True]


@pytest.mark.parametrize("key", NEEDS)
@pytest.mark.parametrize("wrong", WRONG, ids=lambda value: type(value).__name__)
def test_a_missing_or_wrong_key_leaves_out_only_its_numbers(
    key: str, wrong: Any
) -> None:
    machines = Machines()
    whole = ages_on(machines, inputs_of(machines))
    told = ages_on(machines, inputs_of(machines, **{key: wrong}))
    assert set(NUMBERS) - set(told) == NEEDS[key]
    for name in set(NUMBERS) & set(told):
        assert told[name] == whole[name], name
    # Which reading and which camera frame it was is named all the same.
    for name in ("state_source", "state_sequence", "frame_use", "frame_seq"):
        assert told[name] == whole[name]


def test_a_number_of_the_wrong_kind_among_the_named_values_is_left_out() -> None:
    machines = Machines()
    told = ages_on(
        machines,
        inputs_of(
            machines,
            state_source="somewhere else",
            state_sequence=4.5,
            frame_use=7,
            frame_session_id="3",
            frame_seq=1 << 70,
        ),
    )
    for name in (
        "state_source",
        "state_sequence",
        "frame_use",
        "frame_session_id",
        "frame_seq",
    ):
        assert name not in told
    assert set(NUMBERS) <= set(told)


def test_a_time_in_the_future_gives_a_negative_number_and_no_error() -> None:
    machines = Machines()
    ahead = 5.0
    told = ages_on(
        machines,
        inputs_of(
            machines,
            state_sent_robot_mono_s=machines.robot_mono(ARRIVED + ahead),
            frame_sent_robot_wall_s=machines.robot_wall(ARRIVED + ahead),
            action_sent_ws_mono_s=machines.ws_mono(ARRIVED + ahead),
        ),
    )
    assert told["state_age_s"] == pytest.approx(-ahead, abs=CLOSE)
    assert told["frame_age_s"] == pytest.approx(-ahead, abs=CLOSE)
    assert told["down_s"] == pytest.approx(-ahead, abs=CLOSE)
    # The parts add up to the age all the same.
    parts = told["state_up_s"] + told["state_ws_s"] + told["down_s"]
    assert told["state_age_s"] == pytest.approx(parts, abs=CLOSE)


GARBAGE: list[Any] = [
    5,
    -1.5,
    "inputs",
    True,
    [],
    [1, 2, 3],
    [{"state_sent_robot_mono_s": 1.0}],
]


@pytest.mark.parametrize("field", [None, *GARBAGE], ids=repr)
def test_a_field_that_is_no_object_gives_nothing(field: Any) -> None:
    assert ages_on(Machines(), field) == {}
    assert InputTimes.from_wire(field) == InputTimes()


def test_nothing_in_the_field_can_raise() -> None:
    machines = Machines()
    deep: Any = 1.0
    for _ in range(50):
        deep = {"state_sent_robot_mono_s": deep, "more": [deep]}
    fields = [
        {},
        {"unknown": 1, "": None, "state_source": {"a": [1]}},
        dict.fromkeys(inputs_of(machines), 10**400),
        dict.fromkeys(inputs_of(machines), -(10**400)),
        dict.fromkeys(inputs_of(machines), 1e308),
        dict.fromkeys(inputs_of(machines), "x" * 5000),
        dict.fromkeys(inputs_of(machines), deep),
        {str(index): index for index in range(5000)},
    ]
    for field in fields:
        told = ages_on(machines, field)
        # Nothing that is not finite, and no text of the sender's, gets out.
        for name, value in told.items():
            if name in ("estimate", "state_source", "frame_use"):
                continue
            assert isinstance(value, (int, float)) and math.isfinite(value), name
        assert told.get("state_source") in (None, *wire_times.STATE_SOURCES)
        assert told.get("frame_use") in (None, *wire_times.FRAME_USES)
    # Clocks of the robot app that are no numbers of use: what is left is what
    # needs none of them.
    told = ages(inputs_of(machines), now_mono_s=math.inf, now_wall_s=math.nan)
    assert set(told) & set(NUMBERS) == {"state_ws_s", "frame_ws_s", "frame_up_s"}
    assert "arrived_robot_mono_s" not in told


def test_the_result_names_the_reading_and_the_camera_frame() -> None:
    machines = Machines()
    told = ages_on(
        machines,
        inputs_of(machines, state_source=STATE_LIBRARY_JAWS, frame_use=FRAME_NEWEST),
    )
    named = {name: told[name] for name in told if name not in NUMBERS}
    assert named == {
        "state_source": STATE_LIBRARY_JAWS,
        "state_sequence": 41,
        "frame_use": FRAME_NEWEST,
        "frame_session_id": 3,
        "frame_seq": 77,
        "estimate": ESTIMATE_TWO_WAY,
        "arrived_robot_mono_s": machines.robot_mono(ARRIVED),
    }
    # An action that names no camera frame: the robot state numbers alone.
    field = {
        name: value
        for name, value in inputs_of(machines).items()
        if not name.startswith("frame_")
    }
    told = ages_on(machines, field)
    assert not [name for name in told if name.startswith("frame_")]
    assert told["state_age_s"] == pytest.approx(ARRIVED - STATE_SENT, abs=CLOSE)


# The field as it travels


def test_the_field_goes_out_and_comes_back_the_same() -> None:
    machines = Machines()
    field = inputs_of(machines)
    times = InputTimes.from_wire(field)
    assert times.to_wire() == field
    assert list(times.to_wire()) == [item.name for item in dataclasses.fields(times)]
    # What is not known is not written.
    assert InputTimes().to_wire() == {}
    assert InputTimes(frame_seq=4).to_wire() == {"frame_seq": 4}
    # A whole number where seconds stand is taken as seconds.
    assert InputTimes.from_wire({"state_sent_robot_mono_s": 12}).to_wire() == {
        "state_sent_robot_mono_s": 12.0
    }
    # A value of the wrong kind never gets onto the link, also not a nan,
    # which no link message may carry.
    made = InputTimes(
        state_source="elsewhere",
        state_sequence=True,
        state_sent_robot_mono_s=math.nan,
        frame_received_ws_mono_s=math.inf,
        frame_seq=5,
    )
    assert made.to_wire() == {"frame_seq": 5}


def test_the_parts_of_the_field_are_set_one_at_a_time() -> None:
    times = InputTimes().with_state(STATE_APP, 9, 1_000, 1e-6, 2.0)
    assert times.to_wire() == {
        "state_source": STATE_APP,
        "state_sequence": 9,
        "state_sample_robot_mono_ns": 1_000,
        "state_sent_robot_mono_s": 1e-6,
        "state_received_ws_mono_s": 2.0,
    }
    framed = times.with_frame(FRAME_GRID, 3, 77, None, 5.0)
    assert framed.to_wire() == {
        **times.to_wire(),
        "frame_use": FRAME_GRID,
        "frame_session_id": 3,
        "frame_seq": 77,
        "frame_received_ws_mono_s": 5.0,
    }
    sent = framed.sent_at(6.0, 1.7e9)
    assert sent.to_wire() == {
        **framed.to_wire(),
        "action_sent_ws_mono_s": 6.0,
        "ws_wall_minus_mono_s": 1.7e9,
    }
    # Each key names its machine, its clock and its unit.
    for name in InputTimes().sent_at(0.0, 0.0).with_state("", 0, 0, 0.0, 0.0).to_wire():
        if name.endswith(("_s", "_ns")):
            assert ("robot_" in name or "ws_" in name) and (
                "_mono_" in name or "_wall_" in name
            ), name


# The three link messages

QUOTED = {"session_id": "s1", "owner_number": 2, "stop_number": 1}
A_MOVE = Move(
    command_id="m-1",
    **QUOTED,
    start_q=[0.0, 0.1],
    start_tol_rad=0.02,
    setpoints=[[0.0, 0.2]],
    period_s=0.02,
    grasp_region=None,
    evidence_wall_s=1.7e9,
    expires_mono_s=1005.0,
)
A_PERMIT = Permit(
    move_id="m-1",
    **QUOTED,
    through_index=24,
    evidence_wall_s=1.7e9,
    expires_mono_s=1003.0,
)
A_GRIPPER = Gripper(
    command_id="g-1", **QUOTED, opening=0.5, max_effort=0.5, mode="plain"
)
THE_THREE = (A_MOVE, A_PERMIT, A_GRIPPER)


# The three link messages without the field: copies of their declarations,
# for a peer that does not know it.
@dataclass(frozen=True)
class MoveWithout(Message):
    TYPE: ClassVar[int] = Move.TYPE

    command_id: str
    session_id: str
    owner_number: int
    stop_number: int
    start_q: list[float]
    start_tol_rad: float
    setpoints: list[list[float]]
    period_s: float
    grasp_region: messages.GraspRegion | None
    evidence_wall_s: float | None
    expires_mono_s: float


@dataclass(frozen=True)
class PermitWithout(Message):
    TYPE: ClassVar[int] = Permit.TYPE

    move_id: str
    session_id: str
    owner_number: int
    stop_number: int
    through_index: int
    evidence_wall_s: float
    expires_mono_s: float


@dataclass(frozen=True)
class GripperWithout(Message):
    TYPE: ClassVar[int] = Gripper.TYPE

    command_id: str
    session_id: str
    owner_number: int
    stop_number: int
    opening: float
    max_effort: float
    mode: str
    expires_mono_s: float | None = None
    scout_opening: float | None = None


WITHOUT = {Move: MoveWithout, Permit: PermitWithout, Gripper: GripperWithout}


def without_the_field(message: Message) -> dict[str, Any]:
    values = dataclasses.asdict(message)
    del values["inputs"]
    return values


@pytest.mark.parametrize("message", THE_THREE, ids=lambda m: type(m).__name__)
def test_a_payload_without_the_field_decodes_as_one_with_none(message: Message) -> None:
    # What a peer that does not know the field sends: the payload without it.
    bare = WITHOUT[type(message)](**without_the_field(message))
    payload = bare.to_payload()
    assert b"inputs" not in payload
    decoded = decode(message.TYPE, payload)
    assert decoded == message and decoded.inputs is None
    # The field is the last one, and a command without inputs writes null.
    names = [item.name for item in dataclasses.fields(message)]
    assert names == [item.name for item in dataclasses.fields(bare)] + ["inputs"]
    assert json.loads(message.to_payload())["inputs"] is None
    assert message.to_payload() == payload[:-1] + b',"inputs":null}'


@pytest.mark.parametrize("message", THE_THREE, ids=lambda m: type(m).__name__)
def test_a_payload_with_inputs_decodes_on_a_class_without_the_field(
    message: Message, monkeypatch: pytest.MonkeyPatch
) -> None:
    field = inputs_of(Machines())
    payload = dataclasses.replace(message, inputs=field).to_payload()
    assert json.loads(payload)["inputs"] == field
    # A peer that knows the field gets it whole.
    assert decode(message.TYPE, payload).inputs == field
    # A peer that does not know the field ignores it and reads the rest.
    monkeypatch.setitem(messages.MESSAGE_TYPES, message.TYPE, WITHOUT[type(message)])
    bare = decode(message.TYPE, payload)
    assert type(bare) is WITHOUT[type(message)]
    assert dataclasses.asdict(bare) == without_the_field(message)


@pytest.mark.parametrize("message", THE_THREE, ids=lambda m: type(m).__name__)
@pytest.mark.parametrize(
    "field",
    [
        *GARBAGE,
        {},
        {"state_sent_robot_mono_s": "soon", "frame_seq": [1], "x": {"y": None}},
        dict.fromkeys(inputs_of(Machines()), None),
        dict.fromkeys(inputs_of(Machines()), 10**30),
    ],
    ids=repr,
)
def test_garbage_in_inputs_refuses_nothing(message: Message, field: Any) -> None:
    # Any JSON value passes the decoder: the field is read later, softly.
    payload = dataclasses.replace(message, inputs=field).to_payload()
    decoded = decode(message.TYPE, payload)
    assert decoded.inputs == field
    assert dataclasses.replace(decoded, inputs=None) == message
    # The robot app's own check of a MOVE's shape passes it too.
    read = InputTimes.from_wire(decoded.inputs)
    assert read == InputTimes() or read.to_wire() == {
        name: float(10**30) for name in read.to_wire()
    }


def test_a_number_json_cannot_carry_is_refused_by_the_sender_not_the_reader() -> None:
    # nan is no JSON: a field built by hand with one cannot be sent, as any
    # other field of a link message. to_wire() never writes one.
    with pytest.raises(ProtocolError, match="cannot encode"):
        dataclasses.replace(A_PERMIT, inputs={"frame_seq": math.nan}).to_payload()
    safe = InputTimes(frame_sent_robot_wall_s=math.nan, frame_seq=2).to_wire()
    assert dataclasses.replace(A_PERMIT, inputs=safe).to_payload()


@pytest.mark.parametrize("message", [A_MOVE, A_GRIPPER], ids=lambda m: type(m).__name__)
def test_the_command_id_stays_the_first_key(message: Message) -> None:
    payload = dataclasses.replace(message, inputs=inputs_of(Machines())).to_payload()
    assert payload.startswith(b'{"command_id":"')
    assert command_id_at_head(payload) == (message.command_id, True)
    assert list(json.loads(payload))[-1] == "inputs"


def test_a_permit_with_every_input_is_far_under_the_robot_apps_limit() -> None:
    plain = len(A_PERMIT.to_payload())
    full = len(dataclasses.replace(A_PERMIT, inputs=inputs_of(Machines())).to_payload())
    assert plain < full < app_module.SMALL_PAYLOAD_BYTES / 8


# The README


def test_the_readme_gives_the_keys_the_numbers_and_the_lines_as_the_programs_have_them():
    readme = Path(wire_times.__file__).resolve().parents[4] / "README.md"
    text = readme.read_text(encoding="utf-8")
    heading = "\n#### What an action was computed on, and how old that was\n"
    assert text.count(heading) == 1
    section = text.split(heading)[1].split("\n### ")[0]
    told = " ".join(section.split())
    # Every key of the field, and every value of its two texts.
    for name in (item.name for item in dataclasses.fields(InputTimes)):
        assert f"`{name}`" in told, name
    for value in (*wire_times.STATE_SOURCES, *wire_times.FRAME_USES):
        assert f"`{value}`" in told, value
    # Every number the robot app makes of a full field, by its name.
    machines = Machines()
    for name in ages_on(machines, inputs_of(machines)):
        assert f"`{name}`" in told, name
    for value in (ESTIMATE_TWO_WAY, ESTIMATE_ONE_WAY, ESTIMATE_NONE):
        assert f"`{value}`" in told, value
    # The robot app's two log lines, as its source writes them.
    source = Path(app_module.__file__).read_text(encoding="utf-8")
    assert '_log.debug("input times of %s %s: %s", what, name, ages)' in source
    assert 'line = f"the input times of a {what} could not be computed"' in source
    assert 'self._note(logging.WARNING, line, f": {error!r}")' in source
    assert "`input times of MOVE <command id>: {...}`" in told
    assert "`the input times of a MOVE could not be computed: <error>`" in told
    # The setting, where it is recorded, and that none of it ran on the rig.
    for said in (
        "`link.send_inputs` of the agent's file is `false`",
        "takes `false`",
        "Set it to `true`",
        '`"inputs": null`',
        "`detail.inputs`",
        "`health.permit.inputs`",
        "**It decides nothing by it.**",
        "**None of this ran on the rig**",
        "**the agent program itself never sent the field**",
        "`sender_tcp_enqueue_wall_ns`",
        "`sent_thor_wall_s`",
        "`publish_time_ns` and `receive_time_ns`",
    ):
        assert said in told, said
    # The two files of a run folder name what they hold of it.
    records = text.split("\n### What a run records and measures\n")[1].split("\n### ")[
        0
    ]
    assert "`inputs`" in records and "`input_ages`" in records
    clocks = text.split("\n### 11. The clocks of the two machines, once per machine\n")[
        1
    ]
    assert "`wall_gap_s`" in clocks.split("\n### ")[0]
