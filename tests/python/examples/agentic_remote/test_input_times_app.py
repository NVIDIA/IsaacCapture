# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The robot app and the field `inputs` of a MOVE, a PERMIT and a GRIPPER.

The app records how old the inputs of an action were on arrival: in the final
RESULT of a MOVE and a GRIPPER, in ROBOT_STATE while the permit is held, and
in its log. It decides nothing by them. The app runs on the simulated arm and
a fake clock; the test's client stands for a workstation whose monotonic
clock is ROBOT_AHEAD_S behind the app's.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from isaaccapture_examples.agentic_remote.protocol.input_times import (
    FRAME_GRID,
    FRAME_NEWEST,
    STATE_APP,
    STATE_LIBRARY_ARM,
    STATE_LIBRARY_JAWS,
)
from isaaccapture_examples.agentic_remote.protocol.messages import Result
from isaaccapture_examples.agentic_remote.robot_app import input_times
from isaaccapture_examples.agentic_remote.robot_app.interfaces import (
    MotionState,
    StopLevel,
)
from test_app import PATH, REST, WAIT_S, final, statuses, with_config

APP_LOGGER = "isaaccapture.examples.agentic_remote.app"
# The app's monotonic clock minus the workstation's, in s.
ROBOT_AHEAD_S = 250.0
# The same as a wall clock holds it: to about a quarter of a microsecond.
CLOSE = 2e-6
# What the app repeats of the field, and what it computes of it.
NAMED = ("state_source", "state_sequence", "frame_use", "frame_session_id", "frame_seq")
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
PLAIN_MOVE = {"outcome": "completed", "sent": 25, "total": 25}
# Fields a workstation could send that are no inputs at all.
GARBAGE: list[Any] = [
    7,
    "inputs",
    [1, 2, 3],
    {},
    {"state_sent_robot_mono_s": "soon", "frame_seq": [4], "x": {"y": None}},
    {"state_source": "x" * 4000, "frame_use": 9, "ws_wall_minus_mono_s": True},
]


def with_estimate(h: Any, two_way: bool = True) -> None:
    """Give the app's end of the robot connection a clock estimate."""
    h.robot_end.clock_offset = lambda: (round(ROBOT_AHEAD_S * 1e9), two_way, True)


def field(h: Any, *, wall_gap_s: float = 0.0, **changes: Any) -> dict[str, Any]:
    """What a workstation sends whose action leaves at this moment of the app's clock.

    Its reading was sent 50 ms ago and its camera frame 90 ms ago; its wall
    clock is wall_gap_s ahead of the app's.
    """
    mono, wall = h.clock.monotonic(), h.clock.wall()
    ws_mono = mono - ROBOT_AHEAD_S
    made = {
        "state_source": STATE_LIBRARY_ARM,
        "state_sequence": 41,
        "state_sample_robot_mono_ns": round((mono - 0.060) * 1e9),
        "state_sent_robot_mono_s": mono - 0.050,
        "state_received_ws_mono_s": ws_mono - 0.045,
        "frame_use": FRAME_GRID,
        "frame_session_id": 3,
        "frame_seq": 77,
        "frame_sent_robot_wall_s": wall - 0.090,
        "frame_received_ws_mono_s": ws_mono - 0.070,
        "action_sent_ws_mono_s": ws_mono - 0.002,
        "ws_wall_minus_mono_s": wall + wall_gap_s - ws_mono,
    }
    made.update(changes)
    return made


def assert_ages_of(told: dict[str, Any], sent: dict[str, Any], h: Any) -> None:
    """`told` is what the app must make of the field `sent`, at its own arrival time."""
    arrived = told["arrived_robot_mono_s"]
    wall = arrived + (h.clock.wall() - h.clock.monotonic())
    ws_wall_minus_mono = sent["ws_wall_minus_mono_s"]
    left = wall - (sent["action_sent_ws_mono_s"] + ws_wall_minus_mono)
    expected = {
        "state_age_s": arrived - sent["state_sent_robot_mono_s"],
        "state_sample_age_s": arrived - sent["state_sample_robot_mono_ns"] / 1e9,
        "state_ws_s": sent["action_sent_ws_mono_s"] - sent["state_received_ws_mono_s"],
        "frame_age_s": wall - sent["frame_sent_robot_wall_s"],
        "frame_ws_s": sent["action_sent_ws_mono_s"] - sent["frame_received_ws_mono_s"],
        "down_s": left,
    }
    for name, value in expected.items():
        assert told[name] == pytest.approx(value, abs=CLOSE), name
    for kind in ("state", "frame"):
        parts = told[f"{kind}_up_s"] + told[f"{kind}_ws_s"] + told["down_s"]
        assert told[f"{kind}_age_s"] == pytest.approx(parts, abs=CLOSE)
    for name in NAMED:
        assert told[name] == sent[name]
    # The action arrived after the workstation sent it, by the app's clock.
    assert arrived >= sent["action_sent_ws_mono_s"] + ROBOT_AHEAD_S


def shown_permit(h: Any, move_id: str) -> dict[str, Any]:
    """The held permit of this move, in a ROBOT_STATE built after this call."""
    seen = h.client.state.seq
    h.advance(2 * h.config.state.publish_period_s)
    state = h.client.wait_state(
        lambda s: (
            s.seq > seen and (s.health.get("permit") or {}).get("move_id") == move_id
        ),
        WAIT_S,
    )
    return state.health["permit"]


def quiet(h: Any) -> None:
    """No stop, no fault: the app is as it would be without the field."""
    assert h.app.snapshot().stop_level is StopLevel.NONE
    assert h.heard("fault") == []


def variants(h: Any) -> list[Any]:
    """No field, a good one and the garbage, for one action each."""
    return [None, field(h), *GARBAGE]


VARIANTS = range(2 + len(GARBAGE))
IDS = ["none", "good", *(f"garbage{index}" for index in range(len(GARBAGE)))]


# Nothing is decided by the field


@pytest.mark.parametrize("which", VARIANTS, ids=IDS)
def test_a_move_is_decided_the_same_with_inputs_without_them_and_with_garbage(
    robot_app, which: int
) -> None:
    h = robot_app
    with_estimate(h)
    h.new_task()
    inputs = variants(h)[which]
    # A move that runs to its end.
    result = h.client.run_move(PATH, start_q=REST, inputs=inputs)
    assert statuses(h, result.command_id) == ["accepted", "completed"]
    assert h.sent() == PATH
    assert result.end_q == pytest.approx(PATH[-1], abs=0.03)
    detail = dict(result.detail)
    told = detail.pop("inputs", None)
    assert detail == PLAIN_MOVE
    # Only a field that is an object leaves a record.
    assert (told is None) == (not isinstance(inputs, dict))
    # A move that has expired, and one that quotes old numbers: refused alike.
    sent = len(h.arm.sent)
    expired = h.client.run_move(
        PATH,
        start_q=PATH[-1],
        expires_mono_s=h.clock.monotonic(),
        inputs=variants(h)[which],
    )
    assert statuses(h, expired.command_id) == ["refused"]
    assert expired.reason.startswith("the move expired 0.0")
    old = h.client.run_move(
        PATH, start_q=PATH[-1], stop_number=7, inputs=variants(h)[which]
    )
    assert (old.status, old.reason) == (
        "refused",
        "stop number 7 does not match the current 0",
    )
    # A refused command's RESULT carries no ages.
    assert expired.detail == {} and old.detail == {}
    assert len(h.arm.sent) == sent
    quiet(h)


@pytest.mark.parametrize("which", VARIANTS, ids=IDS)
def test_a_permit_is_decided_the_same_with_inputs_without_them_and_with_garbage(
    make_robot_app, config, which: int
) -> None:
    h = make_robot_app(config=with_config(config, permits={"first_wait_s": 0.02}))
    with_estimate(h)
    h.new_task()
    # A permit that quotes old numbers moves nothing.
    refused_id = h.client.new_id()
    h.client.permit(refused_id, len(PATH) - 1, stop_number=7, inputs=variants(h)[which])
    h.client.move(PATH, start_q=REST, command_id=refused_id)
    assert final(h, refused_id).status == "refused"
    assert h.arm.sent == []
    # A permit that reaches part of the move lets that part go, and no more.
    move_id = h.client.move(PATH, start_q=REST)
    h.client.permit(move_id, 9, inputs=variants(h)[which])
    result = final(h, move_id)
    assert (result.status, result.reason) == (
        "refused",
        "permit reaches setpoint 9, not 10",
    )
    assert result.detail == {"outcome": "refused", "sent": 10, "total": 25}
    assert h.sent() == PATH[:10]
    assert h.arm.torque_on() and h.arm.holds == []
    assert h.app.motion_state is MotionState.HOLD
    quiet(h)


@pytest.mark.parametrize("which", VARIANTS, ids=IDS)
def test_a_cancel_is_taken_the_same_with_inputs_without_them_and_with_garbage(
    robot_app, which: int
) -> None:
    h = robot_app
    with_estimate(h)
    h.new_task()
    reached, release = h.hold_move_after(6)
    move_id = h.client.move(PATH, start_q=REST)
    permit = h.client.permit(move_id, len(PATH) - 1, inputs=variants(h)[which])
    assert reached.wait(WAIT_S)
    h.client.permit(
        move_id,
        -1,
        evidence_wall_s=permit.evidence_wall_s,
        inputs=variants(h)[which],
    )
    for _ in range(1000):  # until the dispatcher has taken the cancel
        if h.app._gate.covers(move_id, 6) is not None:
            break
        h.step()
    release.set()
    result = final(h, move_id)
    assert (result.status, result.reason) == (
        "refused",
        "permit reaches setpoint -1, not 6",
    )
    assert h.sent() == PATH[:6]
    quiet(h)


@pytest.mark.parametrize("which", VARIANTS, ids=IDS)
def test_a_jaw_command_is_decided_the_same_with_inputs_without_them_and_with_garbage(
    robot_app, which: int
) -> None:
    h = robot_app
    with_estimate(h)
    # Nobody owns the arm: refused, and nothing of the field is in the RESULT.
    early = final(h, h.client.gripper(0.5, inputs=variants(h)[which]))
    assert (early.status, early.reason, early.detail) == (
        "refused",
        "control owner is nobody, not agent",
        {},
    )
    assert h.arm.jaw_commands == []
    h.new_task()
    inputs = variants(h)[which]
    command_id = h.client.gripper(0.5, inputs=inputs)
    result = final(h, command_id)
    assert statuses(h, command_id) == ["accepted", "completed"]
    detail = dict(result.detail)
    told = detail.pop("inputs", None)
    assert detail == {"outcome": "reached", "opening": pytest.approx(0.5)}
    assert (told is None) == (not isinstance(inputs, dict))
    assert [command.opening for command in h.arm.jaw_commands] == [0.5]
    # A mode the app does not know is refused with the field as without it.
    wrong = final(h, h.client.gripper(0.5, mode="squeeze", inputs=variants(h)[which]))
    assert (wrong.status, wrong.reason) == ("refused", "unknown mode 'squeeze'")
    quiet(h)


# What is recorded


@pytest.mark.parametrize("wall_gap_s", [0.0, 0.25, -0.25])
def test_the_moves_result_carries_the_ages(robot_app, wall_gap_s: float) -> None:
    h = robot_app
    with_estimate(h)
    h.new_task()
    sent = field(h, wall_gap_s=wall_gap_s)
    result = h.client.run_move(PATH, start_q=REST, inputs=sent)
    assert result.status == "completed", result.reason
    told = result.detail["inputs"]
    assert set(told) == {*NAMED, *NUMBERS, "estimate", "arrived_robot_mono_s"}
    assert_ages_of(told, sent, h)
    # The ages are those of the MOVE's arrival, not of the move's end: the
    # move then took its setpoints' time on the app's clock.
    took = (len(PATH) - 1) * h.client.wait_welcome().setpoint_period_s
    assert h.clock.monotonic() - told["arrived_robot_mono_s"] >= took
    assert told["down_s"] + wall_gap_s < took
    # How far the two wall clocks are apart, by the connection's own estimate.
    assert told["wall_gap_s"] == pytest.approx(wall_gap_s, abs=CLOSE)
    assert told["estimate"] == input_times.ESTIMATE_TWO_WAY


def test_a_connection_without_a_clock_estimate_gives_the_ages_and_no_gap(
    robot_app,
) -> None:
    h = robot_app  # a loopback carrier has no clock_offset()
    h.new_task()
    sent = field(h, wall_gap_s=0.25)
    result = h.client.run_move(PATH, start_q=REST, inputs=sent)
    told = result.detail["inputs"]
    assert told["estimate"] == input_times.ESTIMATE_NONE and "wall_gap_s" not in told
    assert_ages_of(told, sent, h)
    # An estimate of the connection's first moments is named.
    with_estimate(h, two_way=False)
    again = h.client.run_move(PATH[-2::-1] + [REST], start_q=PATH[-1], inputs=field(h))
    assert again.detail["inputs"]["estimate"] == input_times.ESTIMATE_ONE_WAY
    assert again.detail["inputs"]["wall_gap_s"] == pytest.approx(0.0, abs=CLOSE)


def test_the_jaw_commands_result_carries_the_ages(robot_app) -> None:
    h = robot_app
    with_estimate(h)
    h.new_task()
    sent = field(h, state_source=STATE_LIBRARY_JAWS, frame_use=FRAME_NEWEST)
    result = final(h, h.client.gripper(0.5, inputs=sent))
    assert result.status == "completed"
    told = result.detail["inputs"]
    assert (told["state_source"], told["frame_use"]) == (
        STATE_LIBRARY_JAWS,
        FRAME_NEWEST,
    )
    assert_ages_of(told, sent, h)
    # A jaw command that names no camera frame: the robot state numbers alone.
    bare = {name: value for name, value in sent.items() if not name.startswith("f")}
    told = final(h, h.client.gripper(0.8, inputs=bare)).detail["inputs"]
    assert not [name for name in told if name.startswith("frame_")]
    assert told["state_age_s"] > 0.0


def test_a_command_without_the_field_is_answered_as_ever(robot_app) -> None:
    h = robot_app
    with_estimate(h)
    h.new_task()
    result = h.client.run_move(PATH, start_q=REST)
    assert result.detail == PLAIN_MOVE
    assert set(shown_permit(h, result.command_id)) == {
        "move_id",
        "through_index",
        "evidence_age_s",
        "expires_in_s",
    }
    jaw = final(h, h.client.gripper(0.5))
    assert jaw.detail == {"outcome": "reached", "opening": pytest.approx(0.5)}
    assert h.app._permit_inputs is None


def test_the_held_permits_facts_carry_the_ages(robot_app) -> None:
    h = robot_app
    with_estimate(h)
    h.new_task()
    move_id = h.client.move(PATH, start_q=REST)
    sent = field(h, state_source=STATE_APP, state_sequence=5, frame_seq=78)
    h.client.permit(move_id, len(PATH) - 1, inputs=sent)
    assert final(h, move_id).status == "completed"
    permit = shown_permit(h, move_id)
    assert (permit["move_id"], permit["through_index"]) == (move_id, len(PATH) - 1)
    told = permit["inputs"]
    assert set(told) == {*NAMED, *NUMBERS, "estimate", "arrived_robot_mono_s"}
    assert_ages_of(told, sent, h)
    # They are the ages at the permit's arrival: the gate's own numbers go on.
    seen = h.client.state.seq
    h.advance(2 * h.config.state.publish_period_s)
    later = h.client.wait_state(lambda s: s.seq > seen, WAIT_S).health["permit"]
    assert later["inputs"] == told
    assert later["expires_in_s"] < permit["expires_in_s"]
    assert later["evidence_age_s"] > permit["evidence_age_s"]
    # The move's own RESULT has none: the MOVE named no inputs.
    assert final(h, move_id).detail == PLAIN_MOVE


def test_a_refused_permits_ages_are_not_shown_as_the_held_ones(robot_app) -> None:
    h = robot_app
    with_estimate(h)
    h.new_task()
    move_id = h.client.move(PATH, start_q=REST)
    held = field(h, frame_seq=1)
    h.client.permit(move_id, len(PATH) - 1, inputs=held)
    assert final(h, move_id).status == "completed"
    assert shown_permit(h, move_id)["inputs"]["frame_seq"] == 1

    def shown_after(permit: Any) -> dict[str, Any]:
        """The held permit of a ROBOT_STATE built once the app took `permit`."""
        gate_update = h.app._gate.update
        taken: list[Any] = []

        def noted(given: Any, *args: Any, **kwargs: Any) -> Any:
            reason = gate_update(given, *args, **kwargs)
            taken.append((given, reason))
            return reason

        h.app._gate.update = noted
        try:
            sent = permit()
            for _ in range(1000):
                if any(given == sent for given, _ in taken):
                    break
                h.step()
            else:
                raise AssertionError("the app did not take the permit")
        finally:
            h.app._gate.update = gate_update
        seen = h.client.state.seq
        h.advance(2 * h.config.state.publish_period_s)
        return h.client.wait_state(lambda s: s.seq > seen, WAIT_S).health["permit"]

    # Refused for its numbers: the held permit and its ages stay.
    permit = shown_after(
        lambda: h.client.permit(move_id, 3, stop_number=7, inputs=field(h, frame_seq=2))
    )
    assert h.app._gate.last_refusal(move_id) is not None
    assert (permit["through_index"], permit["inputs"]["frame_seq"]) == (24, 1)
    # Refused for its evidence, which is older than the limit, and reaching
    # further: nothing of it is taken.
    old = h.clock.wall() - 2 * h.config.permits.evidence_age_limit_s
    permit = shown_after(
        lambda: h.client.permit(
            move_id, 30, evidence_wall_s=old, inputs=field(h, frame_seq=3)
        )
    )
    assert (permit["through_index"], permit["inputs"]["frame_seq"]) == (24, 1)
    # The same evidence with a lower reach: the gate takes the reach and
    # nothing else, so the ages shown stay those of the permit it holds.
    permit = shown_after(
        lambda: h.client.permit(
            move_id, 5, evidence_wall_s=old, inputs=field(h, frame_seq=4)
        )
    )
    assert (permit["through_index"], permit["inputs"]["frame_seq"]) == (5, 1)
    # A permit the gate takes whole replaces them.
    permit = shown_after(
        lambda: h.client.permit(move_id, 8, inputs=field(h, frame_seq=5))
    )
    assert (permit["through_index"], permit["inputs"]["frame_seq"]) == (8, 5)
    # One of another move without the field: the ages of the last one go.
    permit = shown_after(lambda: h.client.permit("another-move", 8))
    assert permit["move_id"] == "another-move" and "inputs" not in permit
    assert h.app._permit_inputs is None
    quiet(h)


# Errors and the log


def test_an_error_in_the_arithmetic_is_no_fault_stop(
    robot_app, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    h = robot_app
    with_estimate(h)
    h.new_task()

    def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ZeroDivisionError("no arithmetic")

    monkeypatch.setattr(input_times, "ages", broken)
    with caplog.at_level(logging.WARNING, logger=APP_LOGGER):
        move_id = h.client.move(PATH, start_q=REST, inputs=field(h))
        h.client.permit(move_id, len(PATH) - 1, inputs=field(h))
        result = final(h, move_id)
        jaw = final(h, h.client.gripper(0.5, inputs=field(h)))
    # Each action went on as if it had carried no inputs.
    assert statuses(h, move_id) == ["accepted", "completed"]
    assert result.detail == PLAIN_MOVE and h.sent() == PATH
    assert jaw.detail == {"outcome": "reached", "opening": pytest.approx(0.5)}
    assert "inputs" not in shown_permit(h, move_id)
    quiet(h)
    said = [
        record.getMessage()
        for record in caplog.records
        if "input times" in record.getMessage()
    ]
    error = "ZeroDivisionError('no arithmetic')"
    assert said == [
        f"the input times of a {what} could not be computed: {error}"
        for what in ("MOVE", "PERMIT", "GRIPPER")
    ]
    # A clock estimate that cannot be read is the same kind of error.
    monkeypatch.undo()
    h.robot_end.clock_offset = lambda: 1 / 0
    again = h.client.run_move(PATH[-2::-1] + [REST], start_q=PATH[-1], inputs=field(h))
    assert again.status == "completed" and "inputs" not in again.detail
    quiet(h)


def test_a_repeated_error_is_logged_once_a_second_per_kind_of_action(
    robot_app, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    h = robot_app
    h.new_task()
    monkeypatch.setattr(input_times, "ages", lambda *args, **kwargs: 1 / 0)

    def taken(reach: int) -> bool:
        held = h.app._gate.held_facts(h.clock.monotonic())
        return held is not None and held["through_index"] == reach

    with caplog.at_level(logging.INFO, logger=APP_LOGGER):
        # Five permits, each taken by the app before the next one is sent.
        for reach in range(1, 6):
            h.client.permit("no-move", reach, inputs=field(h))
            for _ in range(1000):
                if taken(reach):
                    break
                h.step()
            assert taken(reach)
        said = [
            record.getMessage()
            for record in caplog.records
            if "input times" in record.getMessage()
        ]
        assert said == [
            "the input times of a PERMIT could not be computed: "
            "ZeroDivisionError('division by zero')"
        ]
        # The window of a second ends: the lines left out are counted once.
        h.advance(1.5)
    counted = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("4 more: ")
    ]
    assert counted == ["4 more: the input times of a PERMIT could not be computed"]


def test_the_ages_of_each_action_are_logged_at_debug_also_when_it_is_refused(
    robot_app, caplog: pytest.LogCaptureFixture
) -> None:
    h = robot_app
    with_estimate(h)
    with caplog.at_level(logging.DEBUG, logger=APP_LOGGER):
        # Refused: nobody owns the arm.
        refused: Result = h.client.run_move(PATH, start_q=REST, inputs=field(h))
        jaw_refused = h.client.gripper(0.5, inputs=field(h))
        assert final(h, jaw_refused).status == "refused"
        h.new_task()
        move_id = h.client.move(PATH, start_q=REST, inputs=field(h))
        h.client.permit(move_id, len(PATH) - 1, inputs=field(h))
        assert final(h, move_id).status == "completed"
        jaw_id = h.client.gripper(0.5, inputs=field(h))
        assert final(h, jaw_id).status == "completed"
        # An action without the field has no line.
        assert h.client.run_move(PATH[-2::-1] + [REST], start_q=PATH[-1]).status == (
            "completed"
        )
    assert refused.status == "refused" and refused.detail == {}
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("input times of ")
    ]
    heads = [line.split(": ", 1)[0] for line in lines]
    assert heads == [
        f"input times of MOVE {refused.command_id}",
        f"input times of GRIPPER {jaw_refused}",
        f"input times of MOVE {move_id}",
        f"input times of PERMIT {move_id}",
        f"input times of GRIPPER {jaw_id}",
    ]
    assert all(
        record.levelno == logging.DEBUG
        for record in caplog.records
        if record.getMessage().startswith("input times of ")
    )
    for line in lines:
        assert "'state_age_s': " in line and "'frame_age_s': " in line
