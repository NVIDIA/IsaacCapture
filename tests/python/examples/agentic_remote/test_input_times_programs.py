# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The field `inputs` between real programs on one machine.

The robot app runs on the simulated arm and sends its robot state to a Teleop
Session Server; a source reads it back through Isaac Capture's own reader. The
test's client stands for the agent program: it sends a MOVE, a PERMIT and a
GRIPPER that name those readings and the ROBOT_STATE of the robot connection.
All programs share one machine, so the robot's clocks and the workstation's
are the same clocks, and every part of an age can be held against zero.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from isaaccapture_examples.agentic_remote.agent.link_client import state_input
from isaaccapture_examples.agentic_remote.protocol.input_times import (
    FRAME_GRID,
    STATE_APP,
    STATE_LIBRARY_ARM,
    STATE_LIBRARY_JAWS,
    InputTimes,
)
from isaaccapture_examples.agentic_remote.readings.model import (
    state_input as reading_input,
)
from test_robot_state_programs import (  # noqa: F401 (the fixtures of its rig)
    PATH,
    REST,
    Rig,
    States,
    folder,
    library_source,
    programs,
    rig,
    wait_for,
)

from link_stack import SERVER_START_S, WAIT_S

pytestmark = [pytest.mark.robot_state, pytest.mark.link]

# One machine, one clock: a part of an age may be this far under zero, and the
# two wall clocks this far apart, by the jitter of the clock reads and of the
# robot connection's clock estimate.
ONE_MACHINE_S = 0.02
# No input of these tests is older than this when its action arrives.
YOUNG_S = 5.0
ESTIMATES = ("two_way", "one_way")


def sent_now(inputs: InputTimes) -> dict[str, Any]:
    """The field as the agent's link writes it for an action that leaves at once."""
    mono = time.monotonic()
    return inputs.sent_at(mono, time.time() - mono).to_wire()


def a_frame(inputs: InputTimes, seq: int) -> InputTimes:
    """A camera frame the camera sender sent 30 ms ago and that took 10 ms."""
    return inputs.with_frame(
        FRAME_GRID, 1, seq, time.time() - 0.030, time.monotonic() - 0.020
    )


def assert_one_machine(told: dict[str, Any], kinds: tuple[str, ...]) -> None:
    """The ages of an action on one machine: each part is a real stretch of time."""
    # Shown with pytest -rP.
    shown = {
        name: round(value * 1e3, 3) if name.endswith("_s") else value
        for name, value in told.items()
        if name != "arrived_robot_mono_s"
    }
    print(f"measured, in ms: {shown}")
    assert told["estimate"] in ESTIMATES
    assert abs(told["wall_gap_s"]) < ONE_MACHINE_S
    assert -ONE_MACHINE_S < told["down_s"] < YOUNG_S
    for kind in kinds:
        age, up, ws = (told[f"{kind}_{part}_s"] for part in ("age", "up", "ws"))
        assert age == pytest.approx(up + ws + told["down_s"], abs=1e-5)
        assert -ONE_MACHINE_S < up < YOUNG_S and -ONE_MACHINE_S < ws < YOUNG_S
        assert 0.0 < age < YOUNG_S


def test_the_ages_of_library_readings_and_of_robot_state_come_back_with_each_action(
    rig: Rig,  # noqa: F811
) -> None:
    app = rig.robot_app()
    client = rig.client()
    welcome = client.wait_welcome(WAIT_S)
    states = States(client)
    wait_for(lambda: states.all()[:1], "a ROBOT_STATE")
    source = library_source(rig, welcome, states.newest)
    source.start()
    source.wait_ready(SERVER_START_S)
    assert client.start_task(timeout_s=WAIT_S).status == "completed"

    # Isaac Capture's reading carries the robot app's publish call (T1) and
    # the server's receipt (T4). On one machine both are one clock: measured,
    # then published, then received, then read here.
    readings = source.latest(None)
    arm = readings.arm
    assert arm.sent_robot_mono_ns is not None
    assert arm.sample_robot_mono_ns <= arm.sent_robot_mono_ns
    assert arm.sent_robot_mono_ns <= arm.received_ws_mono_ns <= time.monotonic_ns()
    assert arm.received_ws_mono_ns - arm.sent_robot_mono_ns < YOUNG_S * 1e9
    print(
        "measured: the arm record was published "
        f"{(arm.sent_robot_mono_ns - arm.sample_robot_mono_ns) / 1e6:.3f} ms after its "
        "oldest joint read and reached the server "
        f"{(arm.received_ws_mono_ns - arm.sent_robot_mono_ns) / 1e6:.3f} ms later"
    )

    # A MOVE that names the arm reading and a camera frame, and its PERMIT,
    # which names the ROBOT_STATE of its pass.
    move_id = client.new_id()
    state, arrived = states.newest()
    permit_inputs = sent_now(a_frame(state_input(state, arrived), 7))
    client.permit(move_id, len(PATH) - 1, inputs=permit_inputs)
    move_inputs = sent_now(a_frame(reading_input(source.latest(None).arm), 6))
    client.move(PATH, start_q=REST, command_id=move_id, inputs=move_inputs)
    result = client.wait_result(move_id, timeout_s=WAIT_S)
    assert result.status == "completed", result.reason
    assert (result.detail["outcome"], result.detail["sent"]) == ("completed", 25)
    told = result.detail["inputs"]
    assert told["state_source"] == STATE_LIBRARY_ARM
    assert told["state_sequence"] == move_inputs["state_sequence"]
    assert (told["frame_use"], told["frame_seq"]) == (FRAME_GRID, 6)
    assert_one_machine(told, ("state", "frame"))
    # The age is counted from the robot app's own publish call.
    assert told["state_age_s"] == pytest.approx(
        told["arrived_robot_mono_s"] - move_inputs["state_sent_robot_mono_s"], abs=1e-6
    )
    assert told["state_sample_age_s"] >= told["state_age_s"]
    assert told["frame_age_s"] == pytest.approx(0.030, abs=ONE_MACHINE_S)

    # The held permit's facts in ROBOT_STATE: the ages of the PERMIT's inputs.
    shown = client.wait_state(
        lambda s: (
            (s.last_result or {}).get("command_id") == move_id
            and "inputs" in (s.health.get("permit") or {})
        ),
        WAIT_S,
    ).health["permit"]
    assert shown["move_id"] == move_id
    held = shown["inputs"]
    assert held["state_source"] == STATE_APP and held["frame_seq"] == 7
    assert held["state_sequence"] == state.seq
    assert_one_machine(held, ("state", "frame"))
    # A ROBOT_STATE is stamped as it is sent: its two ages are one.
    assert held["state_age_s"] == pytest.approx(held["state_sample_age_s"], abs=1e-6)

    # A GRIPPER that names the jaw reading and no camera frame.
    jaws = wait_for(lambda: source.latest(None).jaws, "a jaw reading")
    jaw_inputs = sent_now(reading_input(jaws))
    jaw = client.wait_result(client.gripper(0.5, inputs=jaw_inputs), timeout_s=WAIT_S)
    assert jaw.status == "completed", jaw.reason
    told = jaw.detail["inputs"]
    assert told["state_source"] == STATE_LIBRARY_JAWS
    assert not [name for name in told if name.startswith("frame_")]
    assert_one_machine(told, ("state",))

    # Garbage in the field: the action runs and leaves no record of ages.
    back = client.run_move(
        PATH[-2::-1] + [REST], WAIT_S, inputs={"state_sent_robot_mono_s": "soon"}
    )
    assert back.status == "completed", back.reason
    assert set(back.detail["inputs"]) == {"estimate", "arrived_robot_mono_s"}
    plain = client.wait_result(client.gripper(0.8, inputs=[1, 2]), timeout_s=WAIT_S)
    assert plain.status == "completed" and "inputs" not in plain.detail

    state = client.wait_state(lambda s: s.motion == "hold", WAIT_S)
    assert (state.torque_on, state.stop_level) == (True, "none")
    said = app.end()
    assert not [line for line in said if "input times" in line]
    assert not [line for line in said if "fault" in line.lower()]
