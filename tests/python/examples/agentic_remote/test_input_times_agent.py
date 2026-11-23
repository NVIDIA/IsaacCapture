# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The workstation's side of the field `inputs`: which reading and which camera frame
a MOVE, a PERMIT and a GRIPPER name, and where their times come from.

T1 is the robot's send time of the robot state reading, T2 the camera
sender's send time of the camera frame, T3 the camera receiver's receive time
and T4 the workstation's receive time of the reading. The arm adapter runs on
the scripted robot side of test_arm_adapter.py and, where a test says so, on a
stand-in for the source of Isaac Capture's robot state.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from camera_bench import STREAMS, FakeReceiver
from isaaccapture_examples.agentic_remote.agent import arm_adapter, move_paths
from isaaccapture_examples.agentic_remote.agent import config as agent_config
from isaaccapture_examples.agentic_remote.agent.arm_adapter import ArmSettings
from isaaccapture_examples.agentic_remote.agent.camera import bridge_wire as wire
from isaaccapture_examples.agentic_remote.agent.camera import stereo_camera
from isaaccapture_examples.agentic_remote.agent.camera.frame_source import StereoPair
from isaaccapture_examples.agentic_remote.agent.checkahead import (
    CheckAhead,
    Evidence,
    FrameInput,
    FrameTimes,
    Grant,
)
from isaaccapture_examples.agentic_remote.agent.link_client import (
    AgentLink,
    CommandTimeout,
    state_input,
)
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
    GripperState,
    Move,
    Permit,
    Result,
)
from isaaccapture_examples.agentic_remote.readings import model
from isaaccapture_examples.agentic_remote.readings.model import ArmReading, JawReading
from link_bench import FakeThor, until, welcome
from test_agent_link import PIN, Now, a_state
from test_arm_adapter import PERIOD_S, Checker
from test_arm_adapter_library import (  # noqa: F401 (apai_names: a fixture for every test)
    POSE,
    LibraryRig,
    apai_names,
    jaws_of,
    readings_of,
)
from test_frame_bridge import SMALL, taken_pair
from test_frame_bridge import Rig as BridgeRig
from test_frame_source import Publishing, make_source, receiver  # noqa: F401
from test_readings import ARM, JAWS, World, reads_of, world  # noqa: F401
from test_stereo_camera import (
    FakeDepth,
    FakeSource,
    StubLink,
    a_pair,
    calibration_files,
)
from test_stereo_camera import Now as CameraNow

CONFIGS = Path(agent_config.__file__).resolve().parents[4] / "configs"
# The workstation's wall clock minus its monotonic clock in the link's tests.
WS_WALL_MINUS_MONO = 1.6e9
GOAL = [value + 0.05 for value in POSE]
COMPLETED = ("completed", "", {"outcome": "completed", "sent": 25}, [])
# What the robot app would write into a RESULT's detail for an action's inputs.
AGES = {"state_source": STATE_APP, "state_age_s": 0.03, "estimate": "two_way"}


# The link client: the send time and the clock pair


class LinkRig:
    """An AgentLink whose two clocks the test sets, on a scripted robot side."""

    def __init__(self) -> None:
        self.thor = FakeThor("test")
        self.now = Now()
        self.wall_fails = False
        self.link = AgentLink(self.thor.service_end, monotonic=self.now, wall=self.wall)
        self.thor.send(welcome())
        self.arrive(a_state())
        until(lambda: self.link.welcome is not None, "the WELCOME")
        self.link.pin(PIN)

    def wall(self) -> float:
        if self.wall_fails:
            raise OSError("no wall clock")
        return self.now.t + WS_WALL_MINUS_MONO

    def arrive(self, state: Any, at: float | None = None) -> Any:
        if at is not None:
            self.now.t = at
        before = self.link._states
        self.thor.send(state)
        until(lambda: self.link._states > before, "the ROBOT_STATE")
        return state

    def close(self) -> None:
        self.link.close()
        self.thor.carrier.close()


@pytest.fixture
def link_rig() -> Iterator[LinkRig]:
    made = LinkRig()
    yield made
    made.close()


def sent_three(rig: LinkRig, *inputs: Any) -> tuple[Move, Permit, Gripper]:
    """One MOVE, one PERMIT and one GRIPPER, each sent with `inputs` on top."""
    link = rig.link
    link.send_move("m-1", [0.0], 0.02, [[0.1]], None, None, 5.0, *inputs)
    link.send_permit("m-1", 0, 1.7e9, 1.0, None, *inputs)
    with pytest.raises(CommandTimeout):
        link.gripper(0.5, 0.5, "plain", 0.05, None, *inputs)
    move, permit, gripper = (rig.thor.next_message() for _ in range(3))
    assert isinstance(move, Move) and isinstance(permit, Permit)
    assert isinstance(gripper, Gripper)
    return move, permit, gripper


def test_send_move_stamps_the_send_time_and_the_clock_pair(link_rig: LinkRig) -> None:
    named = InputTimes().with_state(STATE_APP, 4, 1_000_000_000_000, 1000.0, 500.0)
    named = named.with_frame(FRAME_GRID, 3, 77, 1.7e9 + 999.9, 499.95)
    link_rig.now.t = 502.5
    for message in sent_three(link_rig, named):
        assert message.inputs == {
            **named.to_wire(),
            # When the action left, and the workstation's two clocks then.
            "action_sent_ws_mono_s": 502.5,
            "ws_wall_minus_mono_s": WS_WALL_MINUS_MONO,
        }
        # The expiry is made from the estimate of the Thor's clock, with or
        # without inputs.
        assert message.expires_mono_s == pytest.approx(1002.5 + _life(message))
    # An action that names nothing says when it left all the same.
    link_rig.now.t = 503.0
    for message in sent_three(link_rig, InputTimes()):
        assert message.inputs == {
            "action_sent_ws_mono_s": 503.0,
            "ws_wall_minus_mono_s": WS_WALL_MINUS_MONO,
        }


def _life(message: Any) -> float:
    return {Move: 5.0, Permit: 1.0, Gripper: 0.05}[type(message)]


def test_without_inputs_the_three_link_messages_carry_none(link_rig: LinkRig) -> None:
    for message in (*sent_three(link_rig), *sent_three(link_rig, None)):
        assert message.inputs is None


def test_a_clock_that_cannot_be_read_leaves_the_inputs_out_and_the_action_leaves(
    link_rig: LinkRig, caplog: pytest.LogCaptureFixture
) -> None:
    link_rig.wall_fails = True
    with caplog.at_level(logging.WARNING):
        messages = sent_three(link_rig, InputTimes(frame_seq=4))
    assert [message.inputs for message in messages] == [None, None, None]
    said = [r.getMessage() for r in caplog.records if "inputs" in r.getMessage()]
    assert said == ["the inputs of an action were left out"] * 3


def test_a_robot_state_names_its_number_and_its_two_times(link_rig: LinkRig) -> None:
    link = link_rig.link
    state = link_rig.arrive(a_state(seq=9, mono=1000.25), at=500.75)
    took, arrived = link.state_and_arrival()
    assert took == state and arrived == 500.75
    assert state_input(took, arrived).to_wire() == {
        "state_source": STATE_APP,
        "state_sequence": 9,
        # The robot app stamps a ROBOT_STATE with its clock as it sends it:
        # the reading's own time and its send time (T1) are that stamp.
        "state_sample_robot_mono_ns": 1_000_250_000_000,
        "state_sent_robot_mono_s": 1000.25,
        # T4: when the link took it in.
        "state_received_ws_mono_s": 500.75,
    }
    # A state whose arrival is not known names no receive time.
    assert "state_received_ws_mono_s" not in state_input(took, None).to_wire()


# Isaac Capture's readings: T1 and T4 as the library gives them


def test_a_reading_names_its_series_its_send_time_and_its_receipt() -> None:
    arm = ArmReading(
        q=(0.1,),
        valid=(True,),
        sample_robot_mono_ns=7_000_000_000,
        age_s=0.05,
        received_ws_mono_ns=3_020_000_000,
        sequence=12,
        clock_two_way=True,
        sent_robot_mono_ns=7_010_000_000,
    )
    assert model.state_input(arm).to_wire() == {
        "state_source": STATE_LIBRARY_ARM,
        "state_sequence": 12,
        "state_sample_robot_mono_ns": 7_000_000_000,
        "state_sent_robot_mono_s": 7.01,
        "state_received_ws_mono_s": 3.02,
    }
    jaws = JawReading(0.5, True, 7_000_000_000, 0.05, 3_020_000_000, 13)
    told = model.state_input(jaws).to_wire()
    assert told["state_source"] == STATE_LIBRARY_JAWS and told["state_sequence"] == 13
    # A reading without a send time names none.
    assert jaws.sent_robot_mono_ns is None
    assert "state_sent_robot_mono_s" not in told


def test_the_source_takes_the_send_time_and_the_receive_time_of_isaac_captures_reading(
    world: World,  # noqa: F811
) -> None:
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1, receive_age_s=0.04)
    # What Isaac Capture's Reading carries: the publish call on the robot's
    # clock, and the arrival at the server on this machine's.
    arm, jaws = world.reader.series[ARM], world.reader.series[JAWS]
    arm.publish_time_ns, arm.receive_time_ns = 9_001_000_000, 49_950_000_000
    jaws.publish_time_ns, jaws.receive_time_ns = 9_002_000_000, 49_960_000_000
    world.reader.read_takes_s = 0.003
    source = world.source()
    source.poll()
    got = source.latest(None)
    assert got.arm.sent_robot_mono_ns == 9_001_000_000
    assert got.jaws.sent_robot_mono_ns == 9_002_000_000
    # The receive time is the reading's own, whatever the read took.
    assert got.arm.received_ws_mono_ns == 49_950_000_000
    assert got.jaws.received_ws_mono_ns == 49_960_000_000
    assert model.state_input(got.arm).to_wire() == {
        "state_source": STATE_LIBRARY_ARM,
        "state_sequence": 1,
        "state_sample_robot_mono_ns": got.arm.sample_robot_mono_ns,
        "state_sent_robot_mono_s": 9.001,
        "state_received_ws_mono_s": 49.95,
    }


@pytest.mark.parametrize("no_time", [None, 0, -5, 1.5, True, "soon"])
def test_a_reader_without_the_two_times_gives_no_send_time_and_a_receipt_never_too_late(
    world: World,  # noqa: F811
    no_time: Any,
) -> None:
    world.reader.hand_over(reads_of([0.1, -0.2, 0.3]), 1, receive_age_s=0.04)
    if no_time is not None:
        arm = world.reader.series[ARM]
        arm.publish_time_ns = arm.receive_time_ns = no_time
    source = world.source()
    before = world.clock()
    source.poll()
    got = source.latest(None)
    assert got.arm.sent_robot_mono_ns is None
    assert got.arm.received_ws_mono_ns == before - 40_000_000
    assert "state_sent_robot_mono_s" not in model.state_input(got.arm).to_wire()


# The camera: T2 from the camera receiver's notification to the grid


SENT_NS = 1_700_000_000_123_456_789


def test_the_pair_record_carries_the_senders_send_time() -> None:
    rig = BridgeRig()
    rig.ask()
    rig.publish(20, sender_tcp_enqueue_ns=SENT_NS)
    rig.publish(21, sender_tcp_enqueue_ns=SENT_NS + 5)
    record = taken_pair(rig).record
    assert record["seq"] == 20 and record[wire.SENT_WALL_NS] == SENT_NS
    assert wire.SENT_WALL_NS == "sender_tcp_enqueue_wall_ns"
    wire.check(record)
    assert wire.parse(wire.pack(record)[:-1]) == record


@pytest.mark.parametrize("sent", [..., None, 0, -1, 1.5, "soon", True])
def test_a_pair_without_a_send_time_is_handed_out_without_the_key(sent: Any) -> None:
    rig = BridgeRig()
    rig.ask()
    meta = {} if sent is ... else {"sender_tcp_enqueue_ns": sent}
    rig.publish(20, **meta)
    rig.publish(21, **meta)
    outcome = taken_pair(rig)
    record = outcome.record
    # The record has its own keys and no other, and the pair is the same pair.
    assert set(record) == {
        "type",
        "session_id",
        "seq",
        "sof_wall_ns",
        "device_index",
        "rotation",
        "receiver_rx_mono_ns",
        "check",
        "left_bytes",
        "right_bytes",
    }
    assert bytes(outcome.payloads[0]) == bytes([20]) * SMALL.eye_bytes
    assert rig.count("handed_out") == 1 and rig.tracker.refusal is None
    wire.check(record)


@pytest.mark.parametrize("bad", [0, -4, 2.5, "1", None, True, [SENT_NS]])
def test_a_pair_record_with_a_send_time_of_the_wrong_kind_is_no_record(
    bad: Any,
) -> None:
    rig = BridgeRig()
    rig.ask()
    rig.publish(20)
    rig.publish(21)
    record = dict(taken_pair(rig).record)
    wire.check({**record, wire.SENT_WALL_NS: SENT_NS})
    with pytest.raises(wire.WireError, match="bad field sender_tcp_enqueue_wall_ns"):
        wire.check({**record, wire.SENT_WALL_NS: bad})


def test_the_send_time_crosses_the_bridge_to_the_stereo_pair(
    tmp_path: Path,
    make_source: Callable[..., Any],  # noqa: F811
) -> None:
    with_time = FakeReceiver(tmp_path, sender_tcp_enqueue_ns=SENT_NS)
    try:
        source = make_source(with_time)
        source.open()
        with Publishing(with_time):
            pair = source.next_pair(5.0)
        assert isinstance(pair, StereoPair)
        assert pair.sent_robot_wall_ns == SENT_NS
        assert source.hello["streams"] == list(STREAMS)
        frame = stereo_camera.frame_input(pair)
        assert frame == FrameInput(
            session_id=pair.session_id,
            seq=pair.seq,
            sent_robot_wall_s=SENT_NS / 1e9,
            received_ws_mono_s=pair.receiver_rx_mono_s,
        )
        # T3 is this machine's monotonic clock, in the past.
        assert 0.0 <= time.monotonic() - frame.received_ws_mono_s < 5.0
    finally:
        with_time.stop()


def test_a_pair_from_a_receiver_that_names_no_send_time_has_none(
    receiver: FakeReceiver,  # noqa: F811
    make_source: Callable[..., Any],  # noqa: F811
) -> None:
    source = make_source(receiver)
    source.open()
    with Publishing(receiver):
        pair = source.next_pair(5.0)
    assert pair.sent_robot_wall_ns is None
    frame = stereo_camera.frame_input(pair)
    assert frame.sent_robot_wall_s is None
    assert (frame.session_id, frame.seq) == (pair.session_id, pair.seq)
    # A pair built without the field, as every source but the bridge builds
    # one, has none either; a value that is no time counts as none.
    for value in (None, 0, -3, 1.5, True):
        made = dataclasses.replace(pair, sent_robot_wall_ns=value)
        assert stereo_camera.frame_input(made).sent_robot_wall_s is None


class Frame:
    """In place of apai.types.Frame: what the camera fills in."""

    def __init__(self, **fields: Any) -> None:
        vars(self).update(fields)


def test_a_camera_frame_is_noted_with_its_stereo_pair_and_its_send_time(
    tmp_path: Path,
    apai_names: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(apai_names, "Frame"):
        monkeypatch.setattr(apai_names, "Frame", Frame, raising=False)
    now = CameraNow()
    link = StubLink(now)
    directory, hand_eye = calibration_files(tmp_path)
    times, source = FrameTimes(), FakeSource()
    profile = {
        "calibration_dir": str(directory),
        "extrinsics": {"hand_eye_json": str(hand_eye)},
        "depth_backend": "stand_in",
        "frame_timeout_s": 0.15,
    }
    # The camera's own code, without APAI's camera class under it.
    camera = stereo_camera._LinkStereoInput(
        profile,
        link=link,
        frame_times=times,
        source=source,
        depth=FakeDepth,
        monotonic=now,
    )
    camera.open()
    try:
        sent_ns = round((link.thor_now()[1] - 0.05) * 1e9)
        pair = dataclasses.replace(a_pair(link, 41), sent_robot_wall_ns=sent_ns)
        source.items.append(pair)
        frame = camera._grab()
        # The camera frame's record says when the camera sender sent it.
        assert frame.capture["sent_thor_wall_s"] == sent_ns / 1e9
        assert frame.capture["receipt_monotonic_s"] == pair.receiver_rx_mono_s
        # What a permit looks up by the camera frame's time: the evidence
        # time, and which stereo pair it is.
        assert times.lookup(frame.t) == frame.capture["evidence_wall_s"]
        noted = FrameInput(1, 41, sent_ns / 1e9, pair.receiver_rx_mono_s)
        assert times.input(frame.t) == noted == times.newest()
        # A pair whose sender named no send time: the frame is noted without one.
        now.t += 0.1
        source.items.append(a_pair(link, 42))
        frame = camera._grab()
        assert frame.capture["sent_thor_wall_s"] is None
        assert times.input(frame.t).sent_robot_wall_s is None
        assert times.newest().seq == 42
        # A camera frame without an evidence time is not noted at all.
        now.t += 0.1
        link.has_state = False
        source.items.append(a_pair_without_state(link, now, 43, sent_ns))
        frame = camera._grab()
        assert frame.capture["evidence_wall_s"] is None
        assert frame.capture["sent_thor_wall_s"] == sent_ns / 1e9
        assert times.input(frame.t) is None and times.newest().seq == 42
    finally:
        camera.close()


def a_pair_without_state(link: Any, now: Any, seq: int, sent_ns: int) -> StereoPair:
    """A pair that arrives while the link has no ROBOT_STATE to date it with."""
    link.has_state = True
    pair = dataclasses.replace(a_pair(link, seq), sent_robot_wall_ns=sent_ns)
    link.has_state = False
    return pair


def a_frame(seq: int, session_id: int = 3) -> FrameInput:
    return FrameInput(session_id, seq, 1.7e9 + seq, 400.0 + seq)


def test_frame_times_keeps_which_stereo_pair_a_camera_frame_is() -> None:
    times = FrameTimes(keep=3)
    assert times.newest() is None and times.input(10.0) is None
    times.note(10.0, 1000.0, a_frame(1))
    times.note(11.0, 1001.0)  # a camera frame whose pair is not named
    assert times.input(10.0) == a_frame(1) and times.input(11.0) is None
    assert (times.lookup(10.0), times.lookup(11.0)) == (1000.0, 1001.0)
    # The newest named one, whatever was noted after it without a name.
    assert times.newest() == a_frame(1)
    times.note(12.0, 1002.0, a_frame(2))
    assert times.newest() == a_frame(2)
    # Noted again: the newer value, with or without a name.
    times.note(12.0, 1002.5)
    assert times.lookup(12.0) == 1002.5 and times.input(12.0) is None
    # The oldest is forgotten first, its pair with its time.
    times.note(13.0, 1003.0, a_frame(3))
    assert times.lookup(10.0) is None and times.input(10.0) is None
    assert len(times) == 3 and times.input(13.0) == a_frame(3)
    times.clear()
    assert times.newest() is None and times.input(13.0) is None and len(times) == 0


def test_the_grids_camera_frame_is_handed_on_with_its_times() -> None:
    log: list[tuple] = []
    checker = Checker(log)
    times = FrameTimes()
    check = CheckAhead(checker, times, period_s=PERIOD_S)
    assert check.frame_times is times
    grid = checker.occupancy
    start = [0.0] * 6
    setpoints = [[0.001 * (index + 1)] * 6 for index in range(10)]

    def new_grid(frame_t: float, frame: FrameInput | None) -> None:
        times.note(frame_t, 1000.0 + frame_t, frame)
        with grid._refresh_lock:
            grid._last_refresh = frame_t
            grid.refreshes += 1

    new_grid(10.0, a_frame(1))
    # The check before a MOVE: the evidence names the grid's camera frame.
    evidence = check.vet_whole(start, setpoints)
    assert evidence == Evidence(wall_s=1010.0, grid_stamp=(1, 0), frame=a_frame(1))
    # A pass of the permit loop: so does the grant.
    move = check.begin(checker.approve, start, setpoints)
    assert move.step(0, 4) == Grant(
        through_index=3, evidence_wall_s=1010.0, frame=a_frame(1)
    )
    # A newer grid: the next pass names its camera frame.
    new_grid(11.0, a_frame(2))
    assert move.step(2, 4) == Grant(
        through_index=5, evidence_wall_s=1011.0, frame=a_frame(2)
    )
    # A grid whose camera frame was noted without its pair: no frame, and the
    # evidence time all the same.
    new_grid(12.0, None)
    assert move.step(4, 4) == Grant(through_index=7, evidence_wall_s=1012.0)
    assert check.vet(start, setpoints, 0, 3) == Evidence(1012.0, (3, 0))


# The arm adapter: which reading and which camera frame each action names


def new_grid(rig: LibraryRig, seq: int) -> FrameInput:
    """Install an obstacle grid from a camera frame whose stereo pair is `seq`."""
    grid = rig.checker.occupancy
    frame_t, wall = time.monotonic(), time.time()
    frame = FrameInput(7, seq, wall - 0.03, frame_t - 0.01)
    rig.times.note(frame_t, wall, frame)
    with grid._refresh_lock:
        grid._last_refresh = frame_t
        grid.refreshes += 1
    return frame


def frame_part(inputs: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in inputs.items() if name.startswith("frame_")}


def frame_wire(frame: FrameInput, use: str) -> dict[str, Any]:
    return {
        "frame_use": use,
        "frame_session_id": frame.session_id,
        "frame_seq": frame.seq,
        "frame_sent_robot_wall_s": frame.sent_robot_wall_s,
        "frame_received_ws_mono_s": frame.received_ws_mono_s,
    }


def state_of_link(rig: LibraryRig, seq: int) -> Any:
    """The ROBOT_STATE with this number, which the link took in at some point."""
    return next(state for state in rig.seen if state.seq == seq)


@pytest.fixture
def make_rig() -> Iterator[Callable[..., LibraryRig]]:
    made: list[LibraryRig] = []

    def make(with_source: bool = False, **settings: Any) -> LibraryRig:
        rig = LibraryRig(with_source=with_source, **{"send_inputs": True, **settings})
        rig.seen = []  # every ROBOT_STATE the link took in, with its arrival
        rig.arrived = {}
        take = rig.link._take_state

        def noted(state: Any) -> None:
            take(state)
            rig.seen.append(state)
            rig.arrived[state.seq] = rig.link.state_arrived_s()

        rig.link._take_state = noted
        made.append(rig)
        # From here on every state the link hands out is among the noted ones.
        until(
            lambda: rig.seen and rig.link.state().seq == rig.seen[-1].seq,
            "a ROBOT_STATE that was noted",
        )
        return rig

    yield make
    for rig in made:
        rig.close()


def move(rig: LibraryRig, seq: int = 1) -> FrameInput:
    """One move of the scripted robot side on a grid of stereo pair `seq`."""
    frame = new_grid(rig, seq)
    assert rig.adapter.stream_to(GOAL, 0.5, approve=rig.checker.approve) is True
    return frame


def test_a_move_quotes_the_reading_its_start_pose_came_from(
    make_rig: Callable[..., LibraryRig],
) -> None:
    # On Isaac Capture's readings: the arm reading of the start pose.
    rig = make_rig(with_source=True)
    arm_sent = time.monotonic_ns() - 30_000_000
    readings = readings_of(age_s=0.0, sample_s=time.monotonic() + 0.5)
    readings = dataclasses.replace(
        readings,
        arm=dataclasses.replace(
            readings.arm,
            sequence=57,
            sent_robot_mono_ns=arm_sent,
            received_ws_mono_ns=arm_sent + 4_000_000,
        ),
    )
    rig.source.give(readings)
    rig.thor.at_first_permit = COMPLETED
    before = time.monotonic()
    frame = move(rig, seq=11)
    sent = rig.thor.moves[-1].inputs
    assert sent == {
        "state_source": STATE_LIBRARY_ARM,
        "state_sequence": 57,
        "state_sample_robot_mono_ns": readings.arm.sample_robot_mono_ns,
        "state_sent_robot_mono_s": arm_sent / 1e9,  # T1
        "state_received_ws_mono_s": (arm_sent + 4_000_000) / 1e9,  # T4
        # The camera frame of the grid the move was checked on: T2 and T3.
        **frame_wire(frame, FRAME_GRID),
        "action_sent_ws_mono_s": sent["action_sent_ws_mono_s"],
        "ws_wall_minus_mono_s": sent["ws_wall_minus_mono_s"],
    }
    assert before <= sent["action_sent_ws_mono_s"] <= time.monotonic()
    assert sent["ws_wall_minus_mono_s"] == pytest.approx(
        time.time() - time.monotonic(), abs=0.05
    )
    # The start pose is the reading's, and it was sent as it was read.
    assert rig.thor.moves[-1].start_q == pytest.approx(POSE)

    # On ROBOT_STATE: the state the start pose was read from.
    link = make_rig()
    link.thor.at_first_permit = COMPLETED
    frame = move(link, seq=12)
    sent = link.thor.moves[-1].inputs
    assert sent["state_source"] == STATE_APP
    quoted = state_of_link(link, sent["state_sequence"])
    assert sent["state_sent_robot_mono_s"] == quoted.clock_mono_s
    assert sent["state_sample_robot_mono_ns"] == round(quoted.clock_mono_s * 1e9)
    # Its arrival is named while it was the newest one, and only then.
    arrived = sent.get("state_received_ws_mono_s")
    assert arrived in (None, link.arrived[quoted.seq])
    assert frame_part(sent) == frame_wire(frame, FRAME_GRID)
    # Its joint reads ended after the call began, as a fresh start pose's must.
    assert all(read.t_end <= quoted.clock_mono_s for read in quoted.joints)


def test_a_permit_quotes_the_robot_state_of_its_pass_and_the_grids_camera_frame(
    make_rig: Callable[..., LibraryRig],
) -> None:
    for with_source in (False, True):
        rig = make_rig(with_source=with_source)
        if with_source:
            rig.source.give(readings_of(age_s=0.0, sample_s=time.monotonic() + 0.5))
        newer: list[FrameInput] = []

        def script(rig: LibraryRig = rig, newer: list[FrameInput] = newer) -> None:
            until(lambda: len(rig.thor.permits) >= 2, "two permits of the move")
            newer.append(new_grid(rig, 22))
            count = len(rig.thor.permits)
            until(lambda: len(rig.thor.permits) >= count + 2, "permits on the new grid")
            rig.thor.progress(25)
            rig.thor.end_move(*COMPLETED)

        thread = arm_adapter.threading.Thread(target=script, daemon=True)
        thread.start()
        first = move(rig, seq=21)
        thread.join(10.0)
        assert not thread.is_alive()
        permits = rig.thor.permits
        assert len(permits) >= 4
        for permit in permits:
            sent = permit.inputs
            # Always the ROBOT_STATE of the pass, also with a readings source:
            # it is the state whose move progress the pass used.
            assert sent["state_source"] == STATE_APP
            quoted = state_of_link(rig, sent["state_sequence"])
            assert quoted.move_id == permit.move_id
            assert sent["state_sent_robot_mono_s"] == quoted.clock_mono_s
            assert sent["state_received_ws_mono_s"] == rig.arrived[quoted.seq]
            # No PERMIT is sent on a state older than the renew age.
            age = sent["action_sent_ws_mono_s"] - sent["state_received_ws_mono_s"]
            assert 0.0 <= age <= rig.settings.state_renew_age_s + 0.05
            assert sent["frame_use"] == FRAME_GRID
        # Each names the camera frame of the grid its pass ran on.
        seqs = [permit.inputs["frame_seq"] for permit in permits]
        assert seqs == sorted(seqs) and set(seqs) == {21, 22}
        assert frame_part(permits[0].inputs) == frame_wire(first, FRAME_GRID)
        assert frame_part(permits[-1].inputs) == frame_wire(newer[0], FRAME_GRID)
        # The evidence time a permit quotes is that of the same grid.
        walls = {
            permit.inputs["frame_seq"]: permit.evidence_wall_s for permit in permits
        }
        assert walls[21] < walls[22]


def test_the_cancel_quotes_the_last_permits_inputs(
    make_rig: Callable[..., LibraryRig],
) -> None:
    rig = make_rig(cancel_wait_s=0.5)
    rig.thor.on_cancel = (
        "refused",
        "permit reaches setpoint -1, not 3",
        {"outcome": "refused", "sent": 3, "total": 25},
        None,
    )

    # Every PERMIT as the adapter hands it to the link: a PERMIT is
    # newest-wins, so the robot side may never see the one before the cancel.
    handed: list[tuple] = []
    send_permit = rig.link.send_permit

    def noted(*args: Any) -> None:
        handed.append(args)
        send_permit(*args)

    rig.link.send_permit = noted

    def stop() -> None:
        until(lambda: len(rig.thor.permits) >= 3, "three permits of the move")
        rig.checker.halted = "a person stepped in"

    thread = arm_adapter.threading.Thread(target=stop, daemon=True)
    thread.start()
    new_grid(rig, 31)
    with pytest.raises(Exception, match="halted: a person stepped in"):
        rig.adapter.stream_to(GOAL, 0.5, approve=rig.checker.approve)
    thread.join(10.0)
    (*_, last, cancel) = handed
    assert cancel[1] == -1 and last[1] >= 0
    # The same reading and camera frame as the last PERMIT, and its evidence.
    assert isinstance(cancel[5], InputTimes) and cancel[5] is last[5]
    assert cancel[2] == last[2]
    received = rig.thor.permits[-1]
    assert received.through_index == -1
    named = cancel[5].to_wire()
    assert named["state_source"] == STATE_APP and named["frame_seq"] == 31
    assert {name: received.inputs[name] for name in named} == named
    # It left later than the PERMIT it repeats was computed.
    assert received.inputs["action_sent_ws_mono_s"] >= named["state_received_ws_mono_s"]


def test_a_jaw_command_quotes_the_newest_dated_camera_frame(
    make_rig: Callable[..., LibraryRig],
) -> None:
    # On ROBOT_STATE, before any camera frame: the state, and no frame part.
    rig = make_rig()
    rig.adapter.set_gripper(0.0)
    sent = rig.thor.grippers[-1].inputs
    assert sent["state_source"] == STATE_APP and not frame_part(sent)
    quoted = state_of_link(rig, sent["state_sequence"])
    assert sent["state_sent_robot_mono_s"] == quoted.clock_mono_s
    assert sent["state_received_ws_mono_s"] == rig.arrived[quoted.seq]
    # With camera frames: the newest one that has a capture time, named as such.
    new_grid(rig, 41)
    newest = new_grid(rig, 42)
    rig.times.note(time.monotonic(), time.time())  # one whose pair is not named
    rig.adapter.set_gripper(0.0)
    sent = rig.thor.grippers[-1].inputs
    assert frame_part(sent) == frame_wire(newest, FRAME_NEWEST)
    assert rig.adapter.last_jaw["inputs"] == {
        name: value
        for name, value in sent.items()
        if name not in ("action_sent_ws_mono_s", "ws_wall_minus_mono_s")
    }

    # On Isaac Capture's readings: the jaw reading.
    library = make_rig(with_source=True)
    sent_ns = time.monotonic_ns() - 20_000_000
    jaws = dataclasses.replace(
        jaws_of(0.5),
        sequence=8,
        sent_robot_mono_ns=sent_ns,
        received_ws_mono_ns=sent_ns,
    )
    library.source.give(readings_of(jaws=jaws))
    library.adapter.set_gripper(0.0)
    sent = library.thor.grippers[-1].inputs
    assert {name: sent[name] for name in sent if name.startswith("state_")} == {
        "state_source": STATE_LIBRARY_JAWS,
        "state_sequence": 8,
        "state_sample_robot_mono_ns": jaws.sample_robot_mono_ns,
        "state_sent_robot_mono_s": sent_ns / 1e9,
        "state_received_ws_mono_s": sent_ns / 1e9,
    }
    # No jaw reading in the readings: no reading is named; the command leaves.
    library.source.give(readings_of(jaws=None))
    library.adapter.set_gripper(0.0)
    sent = library.thor.grippers[-1].inputs
    assert set(sent) == {"action_sent_ws_mono_s", "ws_wall_minus_mono_s"}
    assert len(library.thor.grippers) == 2


def counted(rig: LibraryRig) -> list[tuple[str, int]]:
    """(name, how many arguments) of every send of the link from here on."""
    calls: list[tuple[str, int]] = []

    def spy(name: str) -> None:
        real = getattr(rig.link, name)

        def spied(*args: Any, **kwargs: Any) -> Any:
            calls.append((name, len(args) + len(kwargs)))
            return real(*args, **kwargs)

        setattr(rig.link, name, spied)

    for name in ("send_move", "send_permit", "gripper"):
        spy(name)
    return calls


def test_with_send_inputs_off_no_link_message_carries_inputs(
    make_rig: Callable[..., LibraryRig],
) -> None:
    for with_source in (False, True):
        rig = make_rig(with_source=with_source, send_inputs=False, cancel_wait_s=0.5)
        if with_source:
            jaws = jaws_of(0.5)
            rig.source.give(
                readings_of(age_s=0.0, sample_s=time.monotonic() + 0.5, jaws=jaws)
            )
        calls = counted(rig)
        rig.thor.at_first_permit = COMPLETED
        move(rig, seq=51)
        rig.adapter.set_gripper(0.0)
        sent = [*rig.thor.moves, *rig.thor.permits, *rig.thor.grippers]
        assert len(rig.thor.moves) == len(rig.thor.grippers) == 1 and rig.thor.permits
        assert all(message.inputs is None for message in sent)
        # Each send is called with its own arguments and no other.
        assert set(calls) == {("send_move", 7), ("send_permit", 5), ("gripper", 5)}
        assert "inputs" not in rig.adapter.last_jaw
        assert rig.adapter._start_input is None
    # With it on, each send has one argument more: the inputs, by position.
    rig = make_rig()
    calls = counted(rig)
    rig.thor.at_first_permit = COMPLETED
    move(rig, seq=52)
    rig.adapter.set_gripper(0.0)
    assert set(calls) == {("send_move", 8), ("send_permit", 6), ("gripper", 6)}


def test_no_shipped_file_sends_the_inputs_and_true_in_the_file_switches_them_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in agent_config.PATH_VARIABLES:
        monkeypatch.setenv(name, "/absolute")
    # agent_mock.yaml does not name the key and takes the default.
    for name in ("agent.yaml", "agent_rebot.yaml", "agent_mock.yaml"):
        settings = agent_config.load_settings(CONFIGS / name)
        assert settings.link.send_inputs is False, name
        assert agent_config.arm_settings(settings).send_inputs is False, name
    assert "send_inputs" not in (CONFIGS / "agent_mock.yaml").read_text("utf-8")
    assert agent_config.LinkSettings().send_inputs is False
    assert ArmSettings().send_inputs is False
    # The key is true or false, and true is taken.
    text = (CONFIGS / "agent.yaml").read_text(encoding="utf-8")
    assert text.count("  send_inputs: false\n") == 1
    for value, problem in (("true", None), ("1", "link.send_inputs must be true or")):
        file = tmp_path / f"agent-{value}.yaml"
        file.write_text(
            text.replace("  send_inputs: false\n", f"  send_inputs: {value}\n"),
            encoding="utf-8",
        )
        if problem is None:
            on = agent_config.load_settings(file)
            assert on.link.send_inputs is True
            assert agent_config.arm_settings(on).send_inputs is True
        else:
            with pytest.raises(agent_config.ConfigError, match=problem):
                agent_config.load_settings(file)


def test_an_error_while_the_inputs_are_made_costs_no_move_and_no_permit(
    make_rig: Callable[..., LibraryRig],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = make_rig()

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise LookupError("no inputs")

    monkeypatch.setattr(arm_adapter, "state_input", broken)
    monkeypatch.setattr(InputTimes, "with_frame", broken)
    rig.thor.at_first_permit = COMPLETED
    with caplog.at_level(logging.WARNING):
        move(rig, seq=61)
        rig.adapter.set_gripper(0.0)
    sent = [*rig.thor.moves, *rig.thor.permits, *rig.thor.grippers]
    assert len(rig.thor.moves) == len(rig.thor.grippers) == 1 and rig.thor.permits
    assert all(message.inputs is None for message in sent)
    assert rig.adapter.last_move["status"] == "completed"
    said = [r.getMessage() for r in caplog.records if "measurement" in r.getMessage()]
    assert said == [
        "a measurement of the arm adapter failed; the run goes on without it"
    ]


# What the adapter records of the inputs


def test_the_adapter_records_what_it_sent_and_the_ages_the_robot_app_answered(
    make_rig: Callable[..., LibraryRig],
) -> None:
    rig = make_rig()
    noted: list[tuple[str, dict[str, Any]]] = []
    rig.adapter._measure = lambda kind, facts: noted.append((kind, facts))
    rig.thor.at_first_permit = (
        "completed",
        "",
        {"outcome": "completed", "sent": 25, "inputs": AGES},
        [],
    )
    rig.thor.jaw_reply = lambda m: Result(
        m.command_id,
        "completed",
        "",
        None,
        {"outcome": "reached", "opening": 0.5, "inputs": AGES},
    )
    frame = move(rig, seq=71)
    rig.adapter.set_gripper(0.0)
    facts = dict(noted)
    sent = rig.thor.moves[-1].inputs
    # The MOVE's path: what it named as its inputs, handed over as it is.
    path = facts[arm_adapter.MEASURED_PATH]
    assert isinstance(path["inputs"], InputTimes)
    named = path["inputs"].to_wire()
    assert named == {
        name: value
        for name, value in sent.items()
        if name not in ("action_sent_ws_mono_s", "ws_wall_minus_mono_s")
    }
    assert frame_part(named) == frame_wire(frame, FRAME_GRID)
    # The line and the event of the run folder name them as they travelled.
    row = move_paths.path_row(path, None)
    assert row["inputs"] == named
    assert move_paths.path_event(path)["inputs"] == named
    # The move's end, and the move's own facts: the ages of the RESULT.
    end = facts[arm_adapter.MEASURED_PATH_END]
    assert end["input_ages"] == AGES
    assert move_paths.end_row(end, "", 0.0)["input_ages"] == AGES
    assert rig.adapter.last_move["input_ages"] == AGES
    # A jaw command: both in its facts.
    jaw = facts[arm_adapter.MEASURED_JAW]
    assert jaw["inputs"]["state_source"] == STATE_APP
    assert jaw["input_ages"] == AGES

    # A RESULT without ages, as an older robot app sends it: no such fact, and
    # a line of the run folder says null.
    noted.clear()
    rig.thor.at_first_permit = COMPLETED
    rig.thor.jaw_reply = lambda m: Result(
        m.command_id, "completed", "", None, {"outcome": "reached", "opening": 0.5}
    )
    move(rig, seq=72)
    rig.adapter.set_gripper(0.0)
    facts = dict(noted)
    assert "input_ages" not in facts[arm_adapter.MEASURED_PATH_END]
    assert "input_ages" not in facts[arm_adapter.MEASURED_JAW]
    assert "input_ages" not in rig.adapter.last_move
    end_row = move_paths.end_row(facts[arm_adapter.MEASURED_PATH_END], "", 0.0)
    assert end_row["input_ages"] is None
    # With send_inputs off, a line names no inputs.
    assert (
        move_paths.path_row({"move_id": "m", "setpoints": []}, None)["inputs"] is None
    )


def test_a_robot_state_is_named_by_its_stamp_whatever_its_jaw_reading_says() -> None:
    # The jaw reading ROBOT_STATE carries has a time of its own; the inputs
    # name the state's stamp, which is when the robot sent it.
    state = dataclasses.replace(
        a_state(seq=3, mono=1000.5),
        gripper=GripperState(0.5, 990.0, True, True, 0.5, False, "empty"),
    )
    told = state_input(state, 500.0).to_wire()
    assert told["state_sent_robot_mono_s"] == 1000.5
    assert told["state_sample_robot_mono_ns"] == 1_000_500_000_000
