# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The template agent's loop over loopback, without camera frames.

A Teleop Session Server subprocess (--no-headset, a port the system picks), the example's
robot app with an arm that writes down its calls, and the example's harness or a raw action
connection. An ACTION is the harness's link message; a reading is one robot state sample.
"""

import inspect
import json
import math
import re
import select
import socket
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from isaaccapture.robot_state import RobotState, load_robot_description
from isaaccapture.robot_state import parse_robot_description as parse
from isaaccapture_examples.template_agent import harness, robot_app
from isaaccapture_examples.template_agent.__main__ import start_server
from isaaccapture_examples.template_agent.action_link import (
    MAX_LINE_BYTES,
    LineLink,
    input_ages,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the Teleop Session Server runs on Linux only"
)

DESCRIPTION = load_robot_description(robot_app.DESCRIPTION)
JOINTS = robot_app.movable_joints(DESCRIPTION)
PERIOD_S = 1.0 / DESCRIPTION.series["arm"].rate_hz
MIDDLE = [0.5 * (joint.min + joint.max) for joint in JOINTS]
# Limits under which only the rule under test can hold the arm within a test's waits.
PATIENT = {"watchdog_s": 2.0, "max_reading_age_s": 2.0}
OLD_S = PATIENT["max_reading_age_s"] + 1.0  # the age of a reading that is too old


def _wait_for(predicate, timeout_s=15.0):
    """The first truthy value of predicate(), or its last value after timeout_s."""
    deadline = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value or time.monotonic() > deadline:
            return value
        time.sleep(0.01)


class _Arm:
    """An arm that writes down when it was told to apply and to hold."""

    def __init__(self, fails=False):
        self.positions, self.fails = list(MIDDLE), fails
        self.calls = []  # (monotonic seconds, "apply" or "hold", measured, commanded)

    def read(self):
        return list(self.positions)

    def apply(self, positions):
        self.calls.append((time.monotonic(), "apply", self.positions, list(positions)))
        if self.fails:
            raise RuntimeError("the driver failed")
        self.positions = list(positions)

    def hold(self):
        self.calls.append((time.monotonic(), "hold", self.positions, self.positions))

    def count(self, name, since=0.0):
        return sum(1 for at, call, *_ in self.calls if call == name and at > since)


@pytest.fixture
def server(tmp_path_factory):
    """(address, reader socket, process) of a Teleop Session Server; a Unix socket path
    holds about a hundred bytes, so its folder has a short name."""
    with ExitStack() as stack:
        yield start_server(stack, tmp_path_factory.mktemp("ta"))


@contextmanager
def _running(loop, end, error=None):
    """`loop()` in a thread until the block ends; `end()` makes it return, or raise an
    `error` when one is named."""
    outcome = {}

    def body():
        try:
            loop()
        # Kept for the assertions.
        except Exception as raised:
            outcome["error"] = raised

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    try:
        yield outcome
    finally:
        end()
        thread.join(timeout=30.0)
    assert not thread.is_alive(), "the loop did not stop"
    assert isinstance(outcome.get("error"), error or type(None)), outcome


def _robot_app(server, address, arm, error=None, **options):
    """The example's robot app, with `arm`, until the block ends."""
    stop = threading.Event()
    options.update(stop=stop, arm=arm)
    loop = partial(robot_app.run, server[0], address, **options)
    return _running(loop, stop.set, error)


def _harness(server, listener, policy=harness.policy):
    """The example's harness. Closing its listener ends it; its action connection closes
    with it, as when a harness goes."""
    loop = partial(harness.run, listener, server[1], policy=policy, duration_s=300.0)
    return _running(loop, listener.close, OSError)


def _ages(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def _newer_reading(reader, number=0):
    """The number of a fresh reading that is newer than reading `number`."""
    newer = _wait_for(lambda: (r := reader.joints("arm")) and r.sequence > number and r)
    assert newer, "the readings stopped coming"
    return newer.sequence


def _action(seq):
    """An ACTION decided on a reading published at this moment; it moves the first joint."""
    now = time.monotonic_ns()
    state = {"sequence": seq, "sent_robot_mono_ns": now, "received_ws_mono_ns": now}
    return {
        "seq": seq,
        "robot": DESCRIPTION.robot,
        "target": [MIDDLE[0] + 0.3, *MIDDLE[1:]],
        "state": state,
        "cameras": {},
        "sent_ws_mono_ns": now,
        "sent_ws_wall_ns": time.time_ns(),
    }


def test_input_ages_formulas():
    s = 1_000_000_000
    action = {
        "state": {"sent_robot_mono_ns": 10 * s, "received_ws_mono_ns": 500 * s},
        "cameras": {
            "cam0": {"sent_camera_wall_ns": 9000 * s, "received_ws_mono_ns": 498 * s},
            "cam1": {"sent_camera_wall_ns": None, "received_ws_mono_ns": 499 * s},
        },
        "sent_ws_mono_ns": 502 * s,
        "sent_ws_wall_ns": 9003 * s,
    }
    ages = input_ages(action, now_mono_ns=13 * s, now_wall_ns=9004 * s)
    assert ages == {
        "state_age_s": 3.0,  # now_mono - T1
        "state_wait_s": 2.0,  # sent_ws_mono - T4
        "cam0_age_s": 4.0,  # now_wall - T2
        "cam0_wait_s": 4.0,  # sent_ws_mono - T3
        "cam1_wait_s": 3.0,  # a camera frame without T2 has a wait and no age
        "down_s": 1.0,  # now_wall - sent_ws_wall
    }
    # The workstation's wall clock is 5 s behind the robot machine's: only down_s changes.
    action["sent_ws_wall_ns"] -= 5 * s
    assert input_ages(action, 13 * s, 9004 * s) == {**ages, "down_s": 6.0}


REVOLUTE = 'kind = "revolute", min = -1.0, max = 1.0'


def _two_joints(first=f"{REVOLUTE}, max_velocity = 2.0", rate="rate_hz = 10.0"):
    second = 'kind = "prismatic", min = 0.0, max = 0.5, max_velocity = 0.1'
    joints = f'joints = [{{ name = "a", {first} }}, {{ name = "b", {second} }}]'
    return parse(f'robot = "t"\n[series.arm]\nshape = "joints"\n{rate}\n{joints}')


def test_next_positions_keeps_limits_and_speed():
    description = _two_joints()
    joints = robot_app.movable_joints(description)
    fraction, period_s = 0.5, 1.0 / description.series["arm"].rate_hz
    steps = [fraction * joint.max_velocity * period_s for joint in joints]
    positions, target = [0.0, 0.25], [50.0, -50.0]
    for _ in range(200):
        moved = robot_app.next_positions(target, positions, joints, fraction, period_s)
        for new, old, joint, step in zip(moved, positions, joints, steps, strict=True):
            assert abs(new - old) <= step + 1e-12
            assert joint.min <= new <= joint.max
        positions = moved
    assert positions == pytest.approx([joints[0].max, joints[1].min])
    # An arm outside its limits walks back in, one step a pass.
    outside = [joints[0].max + 2.5 * steps[0], joints[1].min - 0.5 * steps[1]]
    walk = [outside[0] - steps[0], outside[0] - 2 * steps[0], joints[0].max]
    for expected in walk:
        outside = robot_app.next_positions(target, outside, joints, fraction, period_s)
        assert outside == pytest.approx([expected, joints[1].min])


@pytest.mark.parametrize(
    "first, rate, missing",
    [
        # The library gives only a continuous joint no min and no max.
        ('kind = "continuous", max_velocity = 2.0', "rate_hz = 10.0", "min"),
        (REVOLUTE, "rate_hz = 10.0", "max_velocity"),
        (f"{REVOLUTE}, max_velocity = 2.0", "", "rate_hz"),
    ],
)
def test_description_without_limits_is_refused(
    first, rate, missing, tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match=rf"needs .*\b{missing}$"):
        robot_app.movable_joints(_two_joints(first, rate))
    # The robot app refuses such a description before it opens any session.
    text = Path(robot_app.DESCRIPTION).read_text()
    (tmp_path / "arm.toml").write_text(re.sub(r",\s*max_velocity = 1\.0", "", text))
    monkeypatch.setattr(robot_app, "DESCRIPTION", tmp_path / "arm.toml")
    monkeypatch.setattr(robot_app, "TeleopSession", None)  # opening one would raise
    with pytest.raises(ValueError, match="joint 'gripper' needs max_velocity"):
        robot_app.run("tcp://127.0.0.1:1", ("127.0.0.1", 1))


def test_line_link_newest_wins():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        sender = socket.create_connection(listener.getsockname()[:2], timeout=5.0)
        receiver = listener.accept()[0]
    link = LineLink(receiver)

    def arrived():
        assert select.select([receiver], [], [], 5.0)[0], "nothing arrived"
        return link.newest()

    assert link.newest() is None
    sender.sendall(b'{"seq":1}\n{"seq":2}\n{"se')
    assert arrived() == {"seq": 2}  # two link messages in one read: the newest wins
    assert link.newest() is None  # half a link message is none yet
    sender.sendall(b'q":3}\n')
    assert arrived() == {"seq": 3}
    LineLink(sender).send({"seq": 4})
    assert arrived() == {"seq": 4}
    sender.sendall(b"not JSON\n")
    with pytest.raises(ValueError):
        arrived()
    sender.close()
    with pytest.raises(OSError):
        arrived()
    link.close()


@pytest.mark.parametrize("chunk", [b"a" * 65536, b'{"seq":1}\n' * 6000])
def test_line_link_reads_a_bounded_amount(chunk):
    ready, peer = socket.socketpair()
    peer.send(b"x")  # never read, so select() finds `ready` readable for ever
    handed = []

    def recv(size):
        handed.append(len(chunk))
        assert sum(handed) <= 4 * MAX_LINE_BYTES, "newest() reads without a bound"
        return chunk

    # A socket whose peer sends faster than newest() reads: every recv() is full.
    endless = SimpleNamespace(fileno=ready.fileno, recv=recv)
    endless.setsockopt = endless.settimeout = lambda *_: None
    # newest() must return all the same: it runs inside the robot app's loop.
    with ready, peer, pytest.raises(ValueError, match="too many unread bytes"):
        LineLink(endless).newest()
    assert sum(handed) <= MAX_LINE_BYTES + len(chunk)


def test_harness_reads_the_robot_of_the_description():
    # The harness reads nothing while it asks for another robot than the description's.
    assert harness.ROBOT == DESCRIPTION.robot
    assert inspect.signature(harness.run).parameters["robot"].default == harness.ROBOT


def test_loop_end_to_end(server, tmp_path):
    arm, ages_file = _Arm(), tmp_path / "ages.jsonl"
    options = {"ages_file": ages_file, "speed_fraction": 0.2, **PATIENT}
    listener = harness.listen()
    with _robot_app(server, listener.getsockname()[:2], arm, **options):
        # No harness runs yet: the arm is only held.
        assert _wait_for(lambda: arm.count("hold") >= 5)
        assert arm.count("apply") == 0
        with _harness(server, listener):
            assert _wait_for(lambda: len(_ages(ages_file)) >= 10), "no ACTION was taken"
            assert _wait_for(lambda: abs(arm.positions[0] - MIDDLE[0]) > 0.01)
    assert arm.calls[-1][1] == "hold"  # the last call after stop
    lines = _ages(ages_file)
    for line in lines:
        assert line["applied"] is True and line["reason"] == "", line
        # T1 and T4 are there: the age holds the wait and the way down, all measured.
        assert line["state_age_s"] >= line["state_wait_s"] > 0.0, line
        assert 0.0 <= line["down_s"] <= line["state_age_s"], line
    numbers = [line["state_sequence"] for line in lines]
    assert numbers == sorted(numbers) and numbers[-1] > numbers[0]
    assert [line["seq"] for line in lines] == sorted({line["seq"] for line in lines})
    # The demo policy moves the first joint and keeps the others (32-bit floats travel).
    assert arm.positions[1:] == pytest.approx(MIDDLE[1:], abs=1e-5)
    # No pass sent a joint further than its speed limit allows.
    for _, _, measured, commanded in arm.calls:
        for was, new, joint in zip(measured, commanded, JOINTS, strict=True):
            step = options["speed_fraction"] * joint.max_velocity * PERIOD_S
            assert abs(new - was) <= step + 1e-9


def test_arm_holds_when_harness_goes_and_moves_again(server):
    arm, options = _Arm(), {"watchdog_s": 1.0, "max_reading_age_s": 30.0}
    listener = harness.listen()
    address = listener.getsockname()[:2]
    reader = RobotState.connect(server[1], robot=DESCRIPTION.robot)
    with reader, _robot_app(server, address, arm, **options):
        with _harness(server, listener):
            assert _wait_for(lambda: arm.count("apply") >= 5), "the arm did not move"
            number = _newer_reading(reader)
        # The harness went and its connection closed: only hold() from the next pass.
        gone = time.monotonic()
        assert _wait_for(lambda: arm.count("hold", gone) >= 5)
        assert arm.count("apply", gone) <= 1
        number = _newer_reading(reader, number)

        silent = threading.Event()

        def policy(reading, frames):
            return None if silent.is_set() else harness.policy(reading, frames)

        # A harness on the same address: the robot app dials again and the arm moves.
        with _harness(server, harness.listen(*address), policy):
            back = time.monotonic()
            assert _wait_for(lambda: arm.count("apply", back) >= 5), "no move again"
            number = _newer_reading(reader, number)
            # The harness goes silent with its connection open: the watchdog holds the arm.
            silent.set()
            quiet = time.monotonic()
            assert _wait_for(lambda: arm.count("hold", quiet) >= 5)
            after = [(at, call) for at, call, *_ in arm.calls if at > quiet]
            held = [call for _, call in after].index("hold")
            assert {call for _, call in after[held:]} == {"hold"}
            # One pass to take the last ACTION, one to see it too old, and a loaded machine.
            assert after[held][0] - quiet <= options["watchdog_s"] + 2 * PERIOD_S + 1.0
            _newer_reading(reader, number)


def _shift_reading(action, seconds):
    action["state"]["sent_robot_mono_ns"] += int(seconds * 1e9)


# What makes an ACTION one that must not move the arm, and a part of the reason given.
BAD_ACTIONS = {
    "another robot": (lambda action: action.update(robot="another_arm"), "robot"),
    "a wrong count": (lambda action: action["target"].pop(), "for each joint"),
    "not finite": (lambda action: action["target"].__setitem__(0, math.nan), "finite"),
    "no target": (lambda action: action.pop("target"), "cannot be read"),
    "a missing time": (lambda action: action.pop("sent_ws_mono_ns"), "cannot be read"),
    "an old reading": (lambda action: _shift_reading(action, -OLD_S), "s old"),
    "a future reading": (lambda action: _shift_reading(action, 60.0), "the future"),
}


@pytest.mark.parametrize("case", BAD_ACTIONS)
def test_action_that_must_not_move_the_arm(server, tmp_path, case):
    change, reason = BAD_ACTIONS[case]
    arm, ages_file = _Arm(), tmp_path / "ages.jsonl"

    def line_of(seq):
        return next((line for line in _ages(ages_file) if line["seq"] == seq), None)

    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(30.0)
        address = listener.getsockname()[:2]
        with _robot_app(server, address, arm, ages_file=ages_file, **PATIENT):
            link = LineLink(listener.accept()[0])
            # A usable ACTION moves the arm, so what follows is the bad ACTION's doing.
            link.send(_action(1))
            assert _wait_for(lambda: line_of(1)) and line_of(1)["applied"] is True
            assert _wait_for(lambda: arm.count("apply") >= 2)
            bad = _action(2)
            change(bad)
            sent = time.monotonic()
            link.send(bad)
            line = _wait_for(lambda: line_of(2))
            assert line and line["applied"] is False and reason in line["reason"], line
            assert _wait_for(lambda: arm.count("hold", sent) >= 5)
            assert arm.count("apply", sent) <= 1  # the pass that ran while it was sent
            link.close()


def test_arm_holds_when_the_reading_grows_old(server):
    arm, options = _Arm(), {"watchdog_s": 60.0, "max_reading_age_s": 1.0}
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(30.0)
        with _robot_app(server, listener.getsockname()[:2], arm, **options):
            link = LineLink(listener.accept()[0])
            # One ACTION on a young reading: the arm moves, then holds long before the
            # watchdog would, because the reading's age is measured in every pass.
            link.send(_action(1))
            assert _wait_for(lambda: arm.count("apply") >= 2), "the arm did not move"
            moved = time.monotonic()
            assert _wait_for(lambda: arm.count("hold", moved) >= 5), "the arm went on"
            link.close()


@pytest.mark.parametrize("failure", ["server", "driver"])
def test_arm_holds_when_server_or_driver_fails(server, failure):
    arm = _Arm(fails=failure == "driver")
    listener = harness.listen()
    address = listener.getsockname()[:2]
    with _robot_app(server, address, arm, RuntimeError, **PATIENT) as outcome:
        with _harness(server, listener):
            assert _wait_for(lambda: arm.count("apply") >= 1), "no ACTION was applied"
            if failure == "server":
                server[2].kill()
            assert _wait_for(lambda: "error" in outcome), "the robot app went on"
    assert ("the driver failed" in str(outcome["error"])) == (failure == "driver")
    # hold() is the last call; with a driver that fails it follows the apply() that raised.
    assert arm.calls[-1][1] == "hold"
    assert failure == "server" or arm.calls[-2][1] == "apply"


def test_one_command_runs_without_camera_frames(one_command, tmp_path):
    ages_file = tmp_path / "ages.jsonl"
    code, output = one_command("--duration-s", "5", "--ages-file", str(ages_file))
    assert code == 0, output
    assert "Running without camera frames (no --cameras)" in output, output
    assert any(line["applied"] for line in _ages(ages_file)), output
