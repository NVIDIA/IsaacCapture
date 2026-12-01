# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot state through Isaac Capture's Teleop Session Server, as processes.

The Teleop Session Server is the workstation program that takes robot state
from a robot app and serves it on the reader socket, a local socket for
programs on that machine. Each test starts its own server without a headset,
on 127.0.0.1 and a port the system picks, with its reader socket in pytest's
temporary folder. The robot app runs on the simulated arm; the robot link
service, the workstation program that holds the robot app's own connection,
listens on a port the system picks too.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import re
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from isaaccapture_examples.agentic_remote.agent import config as agent_config
from isaaccapture_examples.agentic_remote.agent.arm_adapter import STATE_LOST
from isaaccapture_examples.agentic_remote.agent.link_client import StaleState
from isaaccapture_examples.agentic_remote.link_service.local import connect_local
from isaaccapture_examples.agentic_remote.protocol import messages
from isaaccapture_examples.agentic_remote.readings.library import LibrarySource
from isaaccapture_examples.agentic_remote.readings.model import (
    Readings,
    ReadingsError,
    ReadingsStale,
)
from isaaccapture_examples.agentic_remote.robot_app import robot_state
from isaaccapture_examples.agentic_remote.robot_app.clock import SystemClock
from isaaccapture_examples.agentic_remote.robot_app.config import load_config
from isaaccapture_examples.agentic_remote.testing.client import WorkstationClient
from repo_paths import repo_root
from test_arm_adapter import JAWS
from test_arm_adapter_library import Arm, stand_in_modules
from test_cross_check import as_32_bit

from link_stack import (
    HOST,
    SERVER_ARGS,
    SERVER_READY,
    SERVER_START_S,
    WAIT_S,
    Program,
    ServiceProcess,
    StartScript,
    TeleopServer,
    end_server,
    program_env,
)

pytestmark = pytest.mark.robot_state
link = pytest.mark.link

CONFIGS = repo_root() / "examples" / "agentic_remote" / "configs"
# What the server says of the mode the tests start it in.
NO_HEADSET = "--no-headset: no headset is served; CloudXR and OpenXR are not used"
SESSION_ID = "5f3c9a1e5d7b4c2a9e8f7a6b5c4d3e2f"


@pytest.fixture
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("rs")  # a short path, mode 0700


@pytest.fixture
def programs() -> Iterator[list[Program]]:
    """Processes a test started; each is ended after the test."""
    started: list[Program] = []
    yield started
    for program in started:
        program.close()


def wait_for(found: Callable[[], Any], what: str, wait_s: float = WAIT_S) -> Any:
    """The first value of found() that holds, within wait_s real seconds."""
    end = time.monotonic() + wait_s
    while True:
        value = found()
        if value:
            return value
        assert time.monotonic() < end, f"{what} did not come true"
        time.sleep(0.01)


def says(program: Program, part: str) -> str:
    """The line with `part` that the program wrote, or writes within WAIT_S.

    The server's log lines and its banner are written by different threads.
    """
    for line in program.lines:
        if part in line:
            return line
    return program.wait_line(part)


def test_the_tests_server_serves_no_headset_on_a_port_the_system_picked(
    folder: Path, programs: list[Program], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert SERVER_ARGS == ("--no-headset",)
    # The server's console is at its own level, whatever this process has.
    monkeypatch.setenv("ISAACCAPTURE_LOG_LEVEL", "warning")
    server = TeleopServer(folder)
    programs.append(server)
    endpoint = server.wait_ready()
    assert endpoint == f"{HOST}:{server.port}"
    assert server.port != 0
    assert says(server, NO_HEADSET)
    # The reader socket is made when the first robot app sends robot state.
    assert server.socket_path == str(folder / "rs.sock")
    assert not os.path.exists(server.socket_path)
    assert server.stop() == 0
    # A server started again listens on the port of the one before it.
    again = TeleopServer(folder, server.port)
    programs.append(again)
    assert again.wait_ready() == endpoint
    assert again.stop() == 0


class ServerScript(StartScript):
    """run_teleop_server.sh as a process: the server, once the script started it."""

    def __init__(self, folder: Path) -> None:
        import isaaccapture

        self.socket_path = str(folder / "rs.sock")
        super().__init__(
            "run_teleop_server.sh",
            env={
                "AGENTIC_REMOTE_AGENT_PYTHON": sys.executable,
                "AGENTIC_REMOTE_ISAAC_CAPTURE_PY": str(
                    Path(isaaccapture.__file__).resolve().parents[1]
                ),
                "AGENTIC_REMOTE_TELEOP_LISTEN": f"{HOST}:0",
                "AGENTIC_REMOTE_ROBOT_STATE_SOCKET": self.socket_path,
                "AGENTIC_REMOTE_TELEOP_SERVER_ARGS": "",
                # The server leads its own logging, as in its pane: its lines
                # come on the pipe and not to this process, with the console
                # at the server's own level and not at one this process has.
                "ISAACCAPTURE_LOG_SOCKET": "",
                "ISAACCAPTURE_LOG_LEVEL": "",
                "ISAACCAPTURE_LOG_DIR": str(folder / "logs"),
                "ISAACCAPTURE_NATIVE_CAPTURE": "off",
            },
        )

    def close(self) -> None:
        end_server(self)


def test_the_server_script_starts_a_server_without_a_headset(
    folder: Path, programs: list[Program], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The server's console is at its own level, whatever this process has.
    monkeypatch.setenv("ISAACCAPTURE_LOG_LEVEL", "warning")
    script = ServerScript(folder)
    programs.append(script)
    said = script.wait_line("run_teleop_server.sh: ")
    assert said == (
        "run_teleop_server.sh: Teleop Session Server for robot state on "
        f"{HOST}:0; reader socket {script.socket_path}"
    )
    listening = script.wait_line(SERVER_READY, SERVER_START_S)
    port = int(listening.rpartition(":")[2])
    assert listening.endswith(f"tcp://{HOST}:{port}") and port != 0
    assert says(script, NO_HEADSET)
    # The script became the server: the signal ends it, with exit code 0.
    script.signal(signal.SIGTERM)
    assert script.wait_exit() == 0


@pytest.mark.parametrize("start", [TeleopServer, ServerScript])
def test_a_server_that_a_test_leaves_running_is_ended_and_leaves_no_socket(
    folder: Path,
    programs: list[Program],
    monkeypatch: pytest.MonkeyPatch,
    start: Callable[[Path], Program],
) -> None:
    # The server's own log socket lies in $XDG_RUNTIME_DIR/isaaccapture.
    runtime = folder / "x"
    runtime.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    server = start(folder)
    programs.append(server)
    server.wait_line(SERVER_READY, SERVER_START_S)
    wait_for(lambda: list(runtime.rglob("*.sock")), "the server's log socket")
    server.signal(signal.SIGSTOP)  # a test may leave its server stopped
    server.close()
    # A server that ends on SIGTERM removes its sockets; SIGKILL would leave them.
    assert server.process.returncode == 0
    assert list(runtime.rglob("*.sock")) == []


class NoHumanInput:
    """A pipeline without sources: the session reads no headset and no controller."""

    def get_leaf_nodes(self) -> list[Any]:
        return []

    def execute_pipeline(self, inputs: Any, context: Any = None) -> dict[str, Any]:
        return {}


@pytest.mark.parametrize("name", ["robot_app.yaml", "robot_app_rebot.yaml"])
def test_a_reader_gets_the_three_series_of_the_description_through_the_server(
    folder: Path, programs: list[Program], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    from isaaccapture.robot_state import RobotState
    from isaaccapture.teleop_session_manager import (
        SessionMode,
        TeleopSession,
        TeleopSessionConfig,
    )

    # The session leaves this process's standard output and error where they are.
    monkeypatch.setenv("ISAACCAPTURE_NATIVE_CAPTURE", "off")
    monkeypatch.setenv("ISAACCAPTURE_LOG_DIR", str(folder / "logs"))
    config = load_config(CONFIGS / name)
    description = robot_state.build_description(
        config, session_id=SESSION_ID, driver="sim"
    )
    server = TeleopServer(folder)
    programs.append(server)
    endpoint = server.wait_ready()
    # One record of each series, as the robot app's readings would fill it:
    # the joints at the middle of their box, the last one not read.
    box = config.limits.recovery
    middle = [(low + high) / 2 for low, high in zip(box.joint_min, box.joint_max)]
    valid = [True] * (config.n_joints - 1) + [False]
    count = config.n_joints
    reads = {
        "joint": [float(joint) for joint in range(count)],
        "value": middle,
        "t_start_mono_s": [100.0 + 0.001 * joint for joint in range(count)],
        "t_end_mono_s": [100.0005 + 0.001 * joint for joint in range(count)],
        "valid": [1.0 if ok else 0.0 for ok in valid],
    }
    stop, failed = threading.Event(), []

    def publish() -> None:
        try:
            session_config = TeleopSessionConfig(
                app_name="AgenticRobotStateTest",
                pipeline=NoHumanInput(),
                mode=SessionMode.REMOTE,
                remote_endpoint=endpoint,
                remote_connect_timeout_s=SERVER_START_S,
                robot_description=description,
                wait_for_headset=False,
            )
            with TeleopSession(session_config) as session:
                while not stop.wait(0.05):
                    session.step()
                    now = time.monotonic_ns()
                    session.publish_robot_state(
                        robot_state.JOINT_READS_SERIES, reads, time_ns=now
                    )
                    session.publish_robot_state(
                        robot_state.ARM_SERIES, middle, valid=valid, time_ns=now
                    )
                    session.publish_robot_state(
                        robot_state.JAWS_SERIES, [0.25], valid=[True], time_ns=now
                    )
        # Kept for the assertion after the reads.
        except Exception as error:
            failed.append(error)

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    reader = RobotState.connect(server.socket_path, robot=config.robot_id)
    try:
        told = wait_for(
            lambda: failed or reader.description(), "the robot's description"
        )
        assert not failed, failed
        assert told.robot == config.robot_id
        assert dict(told.attributes)["session_id"] == SESSION_ID
        assert list(told.series) == list(description.series)
        arm = wait_for(lambda: reader.joints(robot_state.ARM_SERIES), "an arm reading")
        assert list(arm.names) == list(config.joint_names)
        assert [arm[joint].valid for joint in arm.names] == valid
        # Positions travel as 32-bit numbers.
        read = [arm[joint].position for joint in arm.names][:-1]
        assert read == pytest.approx(middle[:-1], rel=1e-6, abs=1e-6)
        jaws = wait_for(lambda: reader.gripper(robot_state.JAWS_JOINT), "a jaw reading")
        assert jaws.valid and jaws.position == pytest.approx(0.25)
        record = wait_for(
            lambda: reader.record(robot_state.JOINT_READS_SERIES),
            "a joint_reads record",
        )
        # The single joint reads arrive as the numbers that were sent.
        assert record.values == reads
        assert all(reading.fresh for reading in (arm, record))
        assert os.path.exists(server.socket_path)
    finally:
        stop.set()
        thread.join(SERVER_START_S)
        reader.close()
    assert not thread.is_alive(), "the session did not end"
    assert not failed, failed
    # Ended as after a test that left it running: the reader socket goes too.
    server.close()
    assert server.process.returncode == 0
    assert not os.path.exists(server.socket_path)


# The robot app holds the session


ROBOT_MODULE = "isaaccapture_examples.agentic_remote.robot_app"
GOES_TO = "robot app: robot state goes to the Teleop Session Server at "
ONE_PLACE = (
    "robot app: robot state holds the Teleop Session Server's one place; a human "
    "program with a headset session there is refused as busy"
)
BUSY = "busy: another robot app is connected to this Teleop Session Server"
# Real seconds the robot app gets to enter a session again: its waits between
# two attempts grow, and one attempt takes up to robot_state.connect_timeout_s.
AGAIN_S = 60.0
REST = [0.0] * 6
# 25 setpoints at 0.2 rad/s on every joint, inside the agent's limits.
PATH = [[0.004 * (index + 1)] * 6 for index in range(25)]


def entered(endpoint: str, robot: str) -> str:
    return f"robot state: entered a session at {endpoint} as robot '{robot}'"


def free_port() -> int:
    """A port of 127.0.0.1 on which nothing listens."""
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


def robot_file(folder: Path, name: str = "robot_app.yaml", **changes: Any) -> str:
    """A shipped robot file with quick attempts to enter a session, then changed.

    changes maps a top-level key to its value; one of a block is merged.
    """
    data = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
    data["robot_state"]["retry_s"] = 0.2
    for key, value in changes.items():
        if isinstance(value, dict):
            data[key].update(value)
        else:
            data[key] = value
    path = folder / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


class RobotProgram(Program):
    """The robot app in its own process, on the simulated arm unless `arm` says more.

    It leads its own logging: its log lines come on the pipe the test reads,
    and its log files and its log socket lie in `folder`.
    """

    def __init__(
        self,
        folder: Path,
        config: str,
        *args: str,
        name: str = "robot",
        arm: tuple[str, ...] = ("--arm", "sim"),
    ):
        env = program_env()
        env.pop("ISAACCAPTURE_LOG_SOCKET", None)
        env["ISAACCAPTURE_LOG_DIR"] = str(folder / f"{name}-logs")
        env["ISAACCAPTURE_NATIVE_CAPTURE"] = "off"
        options = ["--config", config, *arm, "--log-level", "info"]
        super().__init__(ROBOT_MODULE, *options, *args, env=env)

    def end(self) -> list[str]:
        """End the robot app with SIGTERM; every line it wrote."""
        self.signal(signal.SIGTERM)
        assert self.wait_exit() == 0, self.lines
        return self.lines

    def close(self) -> None:
        end_server(self)  # SIGTERM first: its log socket goes with it


class Rig:
    """A Teleop Session Server, a robot link service and a robot app, as processes."""

    def __init__(self, folder: Path, programs: list[Program]) -> None:
        self.folder, self.programs = folder, programs
        self.path = str(folder / "s.sock")
        self.server = self.start(TeleopServer(folder))
        self.endpoint = self.server.wait_ready()
        self.service = self.start(ServiceProcess(folder, self.path))
        self.port = self.service.wait_ready()
        self.config = load_config(CONFIGS / "robot_app.yaml")
        self.robot = self.config.robot_id
        self._ends: list[Any] = []

    def start(self, program: Any) -> Any:
        self.programs.append(program)
        return program

    def robot_app(self, name: str = "robot_app.yaml", **changes: Any) -> RobotProgram:
        """Start the robot app with robot state; wait until it has entered a session."""
        file = robot_file(self.folder, name, **changes)
        connect = ("--connect", f"{HOST}:{self.port}")
        server = ("--robot-state-server", self.endpoint)
        app = self.start(RobotProgram(self.folder, file, *connect, *server))
        app.wait_line(GOES_TO + self.endpoint)
        app.wait_line(entered(self.endpoint, self.robot), SERVER_START_S)
        return app

    def client(self, role: str = "agent") -> WorkstationClient:
        """A local client of the robot link service, once the robot is connected."""
        end = connect_local(self.path, role, "test", WAIT_S)
        client = WorkstationClient(end, SystemClock())
        self._ends += [client, end]
        end.wait_status(lambda s: s.robot_connected, WAIT_S)
        client.wait_welcome(WAIT_S)
        client.wait_state(lambda s: s.torque_on, WAIT_S)
        return client

    def reader(self, robot: str | None = None) -> Any:
        """A reader of the server's reader socket that expects this robot."""
        from isaaccapture.robot_state import RobotState

        reader = RobotState.connect(self.server.socket_path, robot=robot or self.robot)
        self._ends.append(reader)
        return reader

    def close(self) -> None:
        for end in self._ends:
            end.close()


@pytest.fixture
def rig(
    folder: Path, programs: list[Program], monkeypatch: pytest.MonkeyPatch
) -> Iterator[Rig]:
    # Every program's log socket lies in the test's folder.
    runtime = folder / "x"
    runtime.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    made = Rig(folder, programs)
    yield made
    made.close()


def positions(arm: Any) -> list[float]:
    return [arm[joint].position for joint in arm.names]


def fresh_arm(reader: Any, after: int = 0) -> Any:
    """A fresh arm reading with a sequence number above `after`."""

    def newer() -> Any:
        arm = reader.joints(robot_state.ARM_SERIES)
        return arm if arm is not None and arm.sequence > after else None

    return wait_for(newer, "a fresh arm reading")


@link
def test_a_reader_gets_the_three_series_of_the_simulated_arm_with_the_session_id(
    rig: Rig,
) -> None:
    app = rig.robot_app()
    client = rig.client()
    welcome = client.wait_welcome(WAIT_S)
    reader = rig.reader()
    told = wait_for(reader.description, "the robot's description")
    assert told.robot == rig.robot == welcome.robot_id
    assert dict(told.attributes) == {
        "session_id": welcome.session_id,
        "driver": welcome.driver,
        "profile_id": welcome.profile_id,
        "contract": robot_state.SERIES_CONTRACT,
    }
    assert list(told.series) == ["arm", "jaws", "joint_reads"]
    assert reader.connected and reader.server_reachable

    arm = fresh_arm(reader)
    assert list(arm.names) == list(rig.config.joint_names)
    assert all(arm[joint].valid for joint in arm.names)
    assert positions(arm) == pytest.approx(REST, abs=1e-6)
    # Fresh: measured less than robot_state.stale_arm_s ago, on a clock estimate.
    assert arm.fresh and 0.0 <= arm.age_s < rig.config.robot_state.stale_arm_s
    jaws = wait_for(lambda: reader.gripper(robot_state.JAWS_JOINT), "a jaw reading")
    state = client.wait_state(lambda s: s.gripper.valid, WAIT_S)
    assert jaws.valid and jaws.opening == pytest.approx(state.gripper.opening)

    # The single joint reads: one record with a list per field, every joint in it.
    record = wait_for(
        lambda: reader.record(robot_state.JOINT_READS_SERIES), "a joint_reads record"
    )
    reads = record.values
    assert list(reads) == [name for name, _ in robot_state.JOINT_READS_FIELDS]
    assert len({len(field) for field in reads.values()}) == 1
    assert {int(joint) for joint in reads["joint"]} == set(range(rig.config.n_joints))
    assert reads["t_end_mono_s"] == sorted(reads["t_end_mono_s"])
    # A record's time is the time of its measurement on the robot app's clock.
    assert record.sample_time_ns == round(max(reads["t_end_mono_s"]) * 1e9)
    newest = fresh_arm(reader)
    record = reader.record(robot_state.JOINT_READS_SERIES, allow_stale=True)
    ends = {round(t_end * 1e9) for t_end in record.values["t_end_mono_s"]}
    assert newest.sample_time_ns in ends

    # A read that ROBOT_STATE carries too has the same value in both.
    def in_both() -> list[tuple[float, float]]:
        state = client.state
        known = {(s.joint, s.t_end): s.value for s in [*state.recent, *state.joints]}
        values = reader.record(robot_state.JOINT_READS_SERIES, allow_stale=True).values
        return [
            (value, known[int(joint), t_end])
            for joint, value, t_end in zip(
                values["joint"], values["value"], values["t_end_mono_s"]
            )
            if (int(joint), t_end) in known
        ]

    pairs = wait_for(in_both, "a joint read in robot state and in ROBOT_STATE")
    assert all(here == there for here, there in pairs)
    said = app.end()
    assert [line for line in said if "robot state: " in line and "entered" in line] == [
        line for line in said if entered(rig.endpoint, rig.robot) in line
    ]
    assert len([line for line in said if entered(rig.endpoint, rig.robot) in line]) == 1


@link
def test_a_reader_that_expects_another_robot_gets_nothing(rig: Rig) -> None:
    rig.robot_app()
    served = rig.reader()
    fresh_arm(served)
    other = rig.reader("another-arm")
    # The server answers, and this reader is given nothing of the robot it serves.
    for _ in range(20):
        assert other.refresh()
        assert other.server_reachable and not other.connected
        assert other.description() is None
        assert other.joints(robot_state.ARM_SERIES, allow_stale=True) is None
        assert other.record(robot_state.JOINT_READS_SERIES, allow_stale=True) is None
    assert fresh_arm(served).fresh


@link
def test_with_the_motors_off_the_arm_reading_goes_stale_and_stays_readable(
    rig: Rig,
) -> None:
    app = rig.robot_app()
    client = rig.client()
    reader = rig.reader()
    before = fresh_arm(reader)
    client.wait_state(lambda s: s.motion == "rest_hold", WAIT_S)
    # With the motors off the robot app reads no joint: no newer measurement.
    app.type("release")
    client.wait_state(lambda s: not s.torque_on, WAIT_S)
    wait_for(
        lambda: reader.joints(robot_state.ARM_SERIES) is None, "no fresh arm reading"
    )
    assert reader.connected  # the robot app is there; its measurement is old
    old = reader.joints(robot_state.ARM_SERIES, allow_stale=True)
    assert not old.fresh and old.age_s >= rig.config.robot_state.stale_arm_s
    assert all(old[joint].valid for joint in old.names)
    assert positions(old) == pytest.approx(positions(before), abs=1e-6)
    # Records still arrive, each with the time of the same old measurement.
    later = wait_for(
        lambda: (
            (arm := reader.joints(robot_state.ARM_SERIES, allow_stale=True)).sequence
            > old.sequence + 5
            and arm
        ),
        "newer records of the old measurement",
    )
    assert later.sample_time_ns == old.sample_time_ns and later.age_s > old.age_s
    assert not later.fresh
    assert reader.record(robot_state.JOINT_READS_SERIES) is None
    reads = reader.record(robot_state.JOINT_READS_SERIES, allow_stale=True)
    assert {int(joint) for joint in reads.values["joint"]} == set(
        range(rig.config.n_joints)
    )
    assert not [line for line in app.end() if "was lost" in line]


@link
def test_the_server_stopped_and_started_again_the_robot_app_enters_again(
    rig: Rig, folder: Path
) -> None:
    app = rig.robot_app()
    client = rig.client()
    reader = rig.reader()
    session_id = dict(reader.description().attributes)["session_id"]
    before = fresh_arm(reader)
    assert rig.server.stop() == 0
    app.wait_line(f"robot state: the session at {rig.endpoint} was lost: ")
    app.wait_line(f"robot state: no session at {rig.endpoint}: ", AGAIN_S)
    wait_for(lambda: reader.joints(robot_state.ARM_SERIES) is None, "no arm reading")
    assert not reader.connected
    # The robot connection is as it was: the arm holds, its state goes on.
    seen = client.state.seq
    state = client.wait_state(lambda s: s.seq > seen + 5, WAIT_S)
    assert (state.torque_on, state.stop_level, state.motion) == (
        True,
        "none",
        "rest_hold",
    )
    assert app.process.poll() is None
    again = rig.start(TeleopServer(folder, rig.server.port))
    assert again.wait_ready() == rig.endpoint
    app.wait_line(entered(rig.endpoint, rig.robot), AGAIN_S)
    # The reader that was there finds the new server by itself.
    arm = wait_for(lambda: reader.joints(robot_state.ARM_SERIES), "a fresh arm reading")
    assert arm.fresh and positions(arm) == pytest.approx(positions(before), abs=1e-6)
    assert dict(reader.description().attributes)["session_id"] == session_id
    said = app.end()
    lost = [line for line in said if "robot state: the session at" in line]
    assert len(lost) == 1
    # Each reason for no session was told once, however many attempts failed.
    reasons = [line for line in said if "robot state: no session at" in line]
    kinds = {
        "".join("#" if c.isdigit() else c for c in line.partition("no session")[2])
        for line in reasons
    }
    assert len(kinds) == len(reasons) >= 1
    assert not [line for line in said if "session holder ended" in line]


@link
def test_a_second_robot_app_at_the_same_server_is_refused_and_the_first_stays(
    rig: Rig,
) -> None:
    first = rig.robot_app()
    reader = rig.reader()
    session_id = dict(reader.description().attributes)["session_id"]
    before = fresh_arm(reader)
    file = str(rig.folder / "robot_app.yaml")  # the first robot app's file
    second = rig.start(
        RobotProgram(
            rig.folder,
            file,
            *("--connect", f"{HOST}:{free_port()}"),
            *("--robot-state-server", rig.endpoint),
            name="second",
        )
    )
    second.wait_line(GOES_TO + rig.endpoint)
    second.wait_line(
        f"robot state: no session at {rig.endpoint}: {BUSY}; trying again", AGAIN_S
    )
    # The first robot app's session and its readings are untouched.
    arm = fresh_arm(reader, before.sequence + 5)
    assert arm.fresh and reader.connected
    assert dict(reader.description().attributes)["session_id"] == session_id
    second.type("quit")
    assert second.wait_exit() == 0
    assert not [line for line in second.lines if "entered a session" in line]
    assert fresh_arm(reader, arm.sequence + 5).fresh
    said = first.end()
    assert not [line for line in said if "was lost" in line or "no session" in line]


@link
def test_the_robot_link_service_stopped_the_arm_holds_and_robot_state_goes_on(
    rig: Rig, folder: Path
) -> None:
    app = rig.robot_app()
    client = rig.client()
    reader = rig.reader()
    assert client.start_task(timeout_s=WAIT_S).status == "completed"
    moved = client.run_move(PATH, WAIT_S, start_q=REST)
    assert moved.status == "completed", moved.reason
    client.wait_state(lambda s: s.motion == "hold" and s.torque_on, WAIT_S)
    held = wait_for(
        lambda: (
            (arm := reader.joints(robot_state.ARM_SERIES)) is not None
            and positions(arm) == pytest.approx(PATH[-1], abs=1e-6)
            and arm
        ),
        "the arm reading at the move's end",
    )
    rig.service.signal(signal.SIGTERM)
    assert rig.service.wait_exit() == 0
    app.wait_line("[connection] ")  # the robot app has handled the loss
    # The arm holds where it was, and its readings go on through Isaac Capture.
    for _ in range(3):
        held = fresh_arm(reader, held.sequence + 5)
        assert positions(held) == pytest.approx(PATH[-1], abs=1e-6)
        assert all(held[joint].valid for joint in held.names)
    assert app.process.poll() is None
    # A service started again gets the robot app back, holding with the motors on.
    again = rig.start(ServiceProcess(folder, rig.path, rig.port))
    assert again.wait_ready() == rig.port
    back = rig.client("console")
    state = back.wait_state(lambda s: s.torque_on, WAIT_S)
    assert [sample.value for sample in state.joints] == pytest.approx(PATH[-1])
    assert state.motion == "hold"
    said = app.end()
    assert not [line for line in said if "robot state: " in line and "lost" in line]
    assert not [line for line in said if "no session" in line]


@link
def test_a_move_ends_with_its_result_while_the_server_is_frozen(rig: Rig) -> None:
    app = rig.robot_app()
    client = rig.client()
    reader = rig.reader()
    fresh_arm(reader)
    assert client.start_task(timeout_s=WAIT_S).status == "completed"
    # The server sends nothing and takes nothing, as with a pulled cable.
    rig.server.signal(signal.SIGSTOP)
    # When each ROBOT_STATE reached this client from here on, in real seconds.
    arrivals = [time.monotonic()]

    def note(message: Any) -> None:
        if isinstance(message, messages.RobotState):
            arrivals.append(time.monotonic())

    client.add_listener(note)
    moved = client.run_move(PATH, WAIT_S, start_q=REST)
    assert moved.status == "completed", moved.reason
    # The session holder finds the session lost, and tries to enter another.
    app.wait_line(f"robot state: the session at {rig.endpoint} was lost: ", AGAIN_S)
    back = client.run_move(PATH[-2::-1] + [REST], WAIT_S, start_q=PATH[-1])
    assert back.status == "completed", back.reason
    app.wait_line(f"robot state: no session at {rig.endpoint}: ", AGAIN_S)
    again = client.run_move(PATH, WAIT_S, start_q=REST)
    assert again.status == "completed", again.reason
    state = client.wait_state(lambda s: s.motion == "hold", WAIT_S)
    assert (state.torque_on, state.stop_level) == (True, "none")
    # The dispatcher sends ROBOT_STATE, and it waited for no attempt to enter a
    # session: an attempt at a frozen server takes robot_state.connect_timeout_s.
    times = [*arrivals, time.monotonic()]
    longest = max(later - earlier for earlier, later in zip(times, times[1:]))
    limit = rig.config.robot_state.connect_timeout_s / 2
    assert longest < limit, f"{longest:.3f} s between two ROBOT_STATEs"
    # The server runs on: the robot app enters again, and the readings are back.
    rig.server.signal(signal.SIGCONT)
    app.wait_line(entered(rig.endpoint, rig.robot), AGAIN_S)
    arm = wait_for(
        lambda: (
            (arm := reader.joints(robot_state.ARM_SERIES)) is not None
            and positions(arm) == pytest.approx(PATH[-1], abs=1e-6)
            and arm
        ),
        "a fresh arm reading at the last move's end",
    )
    assert arm.fresh
    said = app.end()
    assert not [line for line in said if "session holder ended" in line]
    assert not [line for line in said if "fault" in line.lower()]


@link
def test_a_file_that_lets_a_person_drive_runs_with_robot_state(rig: Rig) -> None:
    file = robot_file(rig.folder, "robot_app_demo2.yaml")
    assert load_config(file).human.enabled
    connect = ("--connect", f"{HOST}:{rig.port}")
    server = ("--robot-state-server", rig.endpoint)
    app = rig.start(RobotProgram(rig.folder, file, *connect, *server))
    app.wait_line(GOES_TO + rig.endpoint)
    assert app.wait_line("robot app: robot state holds") == ONE_PLACE
    app.wait_line(entered(rig.endpoint, rig.robot), SERVER_START_S)
    client = rig.client()
    reader = rig.reader()
    arm = fresh_arm(reader)
    assert positions(arm) == pytest.approx(REST, abs=1e-6)
    welcome = client.wait_welcome(WAIT_S)
    attributes = dict(reader.description().attributes)
    assert attributes["session_id"] == welcome.session_id
    # A person may still take the arm over on the robot connection.
    assert client.state.health["human"]
    assert not [line for line in app.end() if "was lost" in line]


def refused(folder: Path, *args: str, config: str | None = None) -> list[str]:
    """What a robot app wrote that ended at its start with exit code 2."""
    file = config or robot_file(folder)
    app = RobotProgram(folder, file, *args)
    try:
        assert app.wait_exit() == 2, app.lines
    finally:
        app.close()
    return app.lines


@link
def test_each_refusal_ends_with_exit_code_2(
    folder: Path, programs: list[Program], monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = folder / "x"
    runtime.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    server = TeleopServer(folder)
    programs.append(server)
    endpoint = server.wait_ready()
    connect = ("--connect", f"{HOST}:{free_port()}")
    state = ("--robot-state-server", endpoint)
    assert refused(folder, *state) == [
        "robot app: --robot-state-server can be used with --connect only"
    ]
    said = refused(folder, *connect, "--robot-state-server", "workstation")
    assert said[-1].endswith(
        "argument --robot-state-server: 'workstation' is not HOST:PORT"
    )
    human = str(folder / "h.sock")
    beside = (
        f"robot app: --human-socket cannot be used beside a robot state server "
        f"({endpoint}): the robot app holds the Teleop Session Server's one place, "
        "and a human program's headset session there would be refused as busy"
    )
    assert refused(folder, *connect, *state, "--human-socket", human) == [beside]
    # The same with the address in the file, and with one that is no address.
    named = robot_file(folder, robot_state={"server": endpoint})
    assert refused(folder, *connect, "--human-socket", human, config=named) == [beside]
    no_address = robot_file(folder, robot_state={"server": "workstation"})
    assert refused(folder, *connect, config=no_address) == [
        f"robot app: the configuration cannot be used: {no_address}: "
        "robot_state.server 'workstation' is not HOST:PORT"
    ]
    # Joint names that Isaac Capture does not take give no robot description.
    names = [f"joint-{number}" for number in range(1, 7)]
    said = refused(
        folder, *connect, *state, config=robot_file(folder, joint_names=names)
    )
    assert len(said) == 1 and said[0].startswith(
        "robot app: robot state cannot run: the robot description cannot be built: "
    )
    assert "joint-1" in said[0]
    # No robot app got as far as a session: the server made no reader socket.
    assert not os.path.exists(human)
    assert not os.path.exists(server.socket_path)
    assert server.stop() == 0
    assert not [line for line in server.lines if "robot" in line.lower()]


# The workstation reads robot state and holds it against ROBOT_STATE


DISAGREE = "robot state and ROBOT_STATE disagree: "
# How many new readings one part of a comparison waits for.
ENOUGH = 10
# Where a false robot says the joints are, in rad; the arm is at REST.
ELSEWHERE = 0.5


class States:
    """Every ROBOT_STATE a client gets from here on, each with its arrival."""

    def __init__(self, client: WorkstationClient) -> None:
        self._lock = threading.Lock()
        self._kept: list[tuple[messages.RobotState, float]] = []
        client.add_listener(self._take)

    def _take(self, message: Any) -> None:
        if isinstance(message, messages.RobotState):
            with self._lock:
                self._kept.append((message, time.monotonic()))

    def newest(self) -> tuple[messages.RobotState, float]:
        """The newest ROBOT_STATE and its arrival, as the agent's link gives them."""
        with self._lock:
            if not self._kept:
                raise LookupError("no ROBOT_STATE has arrived yet")
            return self._kept[-1]

    def all(self) -> list[messages.RobotState]:
        with self._lock:
            return [state for state, _ in self._kept]


def library_source(
    rig: Rig,
    welcome: messages.Welcome,
    state: Callable[[], tuple[Any, float]] | None = None,
    **changes: Any,
) -> LibrarySource:
    """A source on the rig's reader socket for the WELCOME's robot and session.

    Its settings are the block robot_state of the shipped agent file, with
    `changes` on top. It is closed with the rig.
    """
    shipped = agent_config.load_settings(CONFIGS / "agent.yaml").robot_state
    source = LibrarySource(
        rig.server.socket_path,
        welcome.robot_id,
        welcome.session_id,
        dataclasses.replace(shipped, **changes),
        state=state,
    )
    rig._ends.insert(0, source)
    return source


class Asker:
    """Asks a source for its readings at every change, as a harness would."""

    def __init__(self, source: LibrarySource, max_age_s: float) -> None:
        self.given = 0
        self.refused: list[str] = []
        self._source, self._max_age_s = source, max_age_s
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._done.is_set():
            try:
                self._source.latest(self._max_age_s)
                self.given += 1
            except ReadingsError as error:
                self.refused.append(str(error))
            self._source.wait_change(0.1)

    def stop(self) -> None:
        self._done.set()
        self._thread.join(WAIT_S)
        assert not self._thread.is_alive()


@link
def test_library_readings_and_robot_state_agree_read_by_read_at_idle_and_during_a_move(
    rig: Rig,
) -> None:
    app = rig.robot_app()
    client = rig.client()
    welcome = client.wait_welcome(WAIT_S)
    states = States(client)
    # ROBOT_STATEs are kept from before the oldest joint read a reading can
    # hold: each carries the reads of the last state.recent_window_s.
    first = wait_for(lambda: states.all()[:1], "a ROBOT_STATE")[0]
    covered = first.clock_mono_s + rig.config.state.recent_window_s
    wait_for(
        lambda: states.newest()[0].clock_mono_s >= covered, "a window of ROBOT_STATEs"
    )
    source = library_source(rig, welcome, states.newest)
    limit = agent_config.load_settings(CONFIGS / "agent.yaml").robot_state.max_age_s
    got: list[Readings] = []
    source.add_listener(got.append)
    source.start()
    ready = source.wait_ready(SERVER_START_S)
    assert (ready.robot, ready.session_id) == (welcome.robot_id, welcome.session_id)
    assert ready.arm.q == pytest.approx(REST, abs=1e-6) and ready.arm.clock_two_way
    asker = Asker(source, limit)

    wait_for(lambda: len(got) >= ENOUGH, "readings at idle")
    idle = len(got)
    assert client.start_task(timeout_s=WAIT_S).status == "completed"
    for _ in range(2):
        forth = client.run_move(PATH, WAIT_S, start_q=REST)
        assert forth.status == "completed", forth.reason
        back = client.run_move(PATH[-2::-1] + [REST], WAIT_S, start_q=PATH[-1])
        assert back.status == "completed", back.reason
    moved = len(got)
    wait_for(lambda: len(got) >= moved + ENOUGH, "readings after the moves")
    asker.stop()
    source.close()
    readings = list(got)
    newest_end = max(
        sample.t_end for reading in readings for sample in reading.window.reads
    )
    wait_for(
        lambda: states.newest()[0].clock_mono_s >= newest_end,
        "a ROBOT_STATE from after the newest joint read",
    )

    # Every single joint read that any ROBOT_STATE carried, and the jaw openings.
    known: dict[tuple[int, float], tuple[float, bool]] = {}
    openings: set[float] = set()
    for state in states.all():
        for sample in (*state.recent, *state.joints):
            if sample.valid or sample.t_end:
                known[sample.joint, sample.t_end] = (sample.value, sample.valid)
        if state.gripper.valid:
            openings.add(as_32_bit(state.gripper.opening))
    positions = {
        joint: {as_32_bit(v) for (j, _), (v, ok) in known.items() if j == joint and ok}
        for joint in range(rig.config.n_joints)
    }
    for reading in readings:
        assert reading.session_id == welcome.session_id
        # Each read of the window is a read of ROBOT_STATE, with the same value.
        assert reading.window.reads
        for sample in reading.window.reads:
            key = (sample.joint, sample.t_end)
            assert known.get(key) == (sample.value, sample.valid), sample
        # Each arm position is one of those reads, as a 32-bit number.
        assert all(reading.arm.valid)
        for joint, q in enumerate(reading.arm.q):
            assert q in positions[joint], (joint, q)
        if reading.jaws is not None:
            assert reading.jaws.valid and reading.jaws.opening in openings
        # The record reached the server before it was fetched from there.
        assert reading.arm.received_ws_mono_ns <= reading.taken_ws_mono_ns
    # The comparison was made while the arm moved, not only at its two ends.
    low, high = REST[0], as_32_bit(PATH[-1][0])
    moving = {r.arm.q[0] for r in readings[idle:moved] if low < r.arm.q[0] < high}
    assert len(moving) >= ENOUGH // 2, sorted(moving)
    # What the source did by itself, with each reading as it came: every one
    # agreed with the ROBOT_STATE of its moment and was young enough to use.
    assert source.withheld == 0
    assert asker.refused == [] and asker.given >= len(readings) // 2
    assert not [line for line in app.end() if "was lost" in line]


class FalseRobot:
    """A program that is not the robot app, in a session at the server.

    It sends robot state under the robot's name and session id. `reads` gives
    the single joint reads of its next records.
    """

    def __init__(
        self,
        endpoint: str,
        description: Any,
        period_s: float,
        reads: Callable[[], list[messages.JointSample]],
    ) -> None:
        self.reads = reads
        self.failed: list[BaseException] = []
        self._endpoint, self._description = endpoint, description
        self._period_s = period_s
        self._entered, self._done = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def wait_entered(self) -> None:
        assert self._entered.wait(SERVER_START_S), "the false robot got no session"
        assert not self.failed, self.failed

    def stop(self) -> None:
        self._done.set()
        self._thread.join(SERVER_START_S)
        assert not self._thread.is_alive(), "the false robot's session did not end"
        assert not self.failed, self.failed

    def _run(self) -> None:
        from isaaccapture.teleop_session_manager import (
            SessionMode,
            TeleopSession,
            TeleopSessionConfig,
        )

        try:
            config = TeleopSessionConfig(
                app_name="AgenticFalseRobot",
                pipeline=NoHumanInput(),
                mode=SessionMode.REMOTE,
                remote_endpoint=self._endpoint,
                remote_connect_timeout_s=SERVER_START_S,
                robot_description=self._description,
                wait_for_headset=False,
            )
            with TeleopSession(config) as session:
                self._entered.set()
                while not self._done.wait(self._period_s):
                    session.step()
                    self._publish(session, self.reads())
        # Kept for the test's assertions.
        except Exception as error:
            self.failed.append(error)
            self._entered.set()

    def _publish(self, session: Any, reads: list[messages.JointSample]) -> None:
        """One record of each series, laid out as the robot app's hand-over is."""
        reads = sorted(reads, key=lambda sample: sample.t_end)
        newest = {sample.joint: sample for sample in reads if sample.valid}
        arm = [newest[joint] for joint in sorted(newest)]
        values = {
            "joint": [float(sample.joint) for sample in reads],
            "value": [sample.value for sample in reads],
            "t_start_mono_s": [sample.t_start for sample in reads],
            "t_end_mono_s": [sample.t_end for sample in reads],
            "valid": [1.0 if sample.valid else 0.0 for sample in reads],
        }
        session.publish_robot_state(
            robot_state.JOINT_READS_SERIES,
            values,
            time_ns=robot_state.whole_ns(reads[-1].t_end),
        )
        session.publish_robot_state(
            robot_state.ARM_SERIES,
            [sample.value for sample in arm],
            valid=[True] * len(arm),
            time_ns=robot_state.whole_ns(min(sample.t_end for sample in arm)),
        )
        session.publish_robot_state(
            robot_state.JAWS_SERIES, [0.5], valid=[True], time_ns=time.monotonic_ns()
        )


@link
def test_a_false_robot_at_the_server_is_caught_by_the_comparison(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The false robot's session is in this process: it leaves the standard
    # output and error where they are.
    monkeypatch.setenv("ISAACCAPTURE_NATIVE_CAPTURE", "off")
    monkeypatch.setenv("ISAACCAPTURE_LOG_DIR", str(rig.folder / "logs"))
    # The robot app has no server address: it sends no robot state.
    connect = ("--connect", f"{HOST}:{rig.port}")
    app = rig.start(RobotProgram(rig.folder, robot_file(rig.folder), *connect))
    client = rig.client()
    welcome = client.wait_welcome(WAIT_S)
    states = States(client)
    wait_for(lambda: states.all(), "a ROBOT_STATE")
    count = rig.config.n_joints

    def own_reads() -> list[messages.JointSample]:
        """Reads the false robot makes up: other values, and times of its own."""
        now = time.monotonic()
        return [
            messages.JointSample(joint, ELSEWHERE, now - 0.002, now - 0.001, True)
            for joint in range(count)
        ]

    def copied_reads() -> list[messages.JointSample]:
        """The reads of the newest ROBOT_STATE, each with another value."""
        state = states.newest()[0]
        return [
            dataclasses.replace(sample, value=sample.value + ELSEWHERE)
            for sample in (*state.recent, *state.joints)
            if sample.valid
        ]

    # It knows the robot's name and its session id, and takes the server's
    # one place for a robot app.
    description = robot_state.build_description(
        rig.config, session_id=welcome.session_id, driver=welcome.driver
    )
    period_s = rig.config.robot_state.publish_period_s
    false = FalseRobot(rig.endpoint, description, period_s, own_reads)
    try:
        false.wait_entered()
        compared = library_source(rig, welcome, states.newest)
        trusting = library_source(rig, welcome, states.newest, cross_check=False)
        limit = agent_config.load_settings(CONFIGS / "agent.yaml").robot_state.max_age_s
        handed: list[Readings] = []
        compared.add_listener(handed.append)
        compared.start()
        trusting.start()
        # Without the comparison the false pose is taken: the name and the
        # session id are right, and the reading is young.
        taken_in = trusting.wait_ready(SERVER_START_S)
        assert (taken_in.robot, taken_in.session_id) == (
            welcome.robot_id,
            welcome.session_id,
        )
        assert taken_in.arm.q == (as_32_bit(ELSEWHERE),) * count
        assert trusting.latest(limit).arm.q == taken_in.arm.q
        assert client.measured_pose() == pytest.approx(REST, abs=1e-6)

        # With it no reading is handed out, and none to a listener.
        def why() -> str:
            return compared.why_down()

        wait_for(lambda: why().startswith(DISAGREE), "the comparison's refusal")
        for _ in range(ENOUGH):
            compared.wait_change(WAIT_S)
            assert why() == DISAGREE + "no joint read in common with ROBOT_STATE"
        with pytest.raises(ReadingsStale) as refused:
            compared.latest(limit)
        assert str(refused.value) == why()
        with pytest.raises(ReadingsStale, match=DISAGREE):
            compared.wait_ready(0.0)

        # A false robot that copies the times of the real reads is caught by
        # their values.
        false.reads = copied_reads
        wait_for(lambda: " here, " in why(), "a read with another value")
        named = re.fullmatch(
            re.escape(DISAGREE)
            + r"joint (\d+) read at ([0-9.]+): (\S+) here, (\S+) in ROBOT_STATE",
            why(),
        )
        assert named is not None, why()
        here, there = float(named.group(3)), float(named.group(4))
        assert here == pytest.approx(there + ELSEWHERE)
        with pytest.raises(ReadingsStale, match=DISAGREE):
            compared.latest(limit)
        assert handed == [] and compared.withheld >= ENOUGH
    finally:
        false.stop()
    # The arm was never touched: it rests with its motors on, under no stop.
    state = client.wait_state(lambda s: s.torque_on, WAIT_S)
    assert (state.stop_level, state.motion) == ("none", "rest_hold")
    assert not [line for line in app.end() if "robot state" in line]


class QuietRobot(FalseRobot):
    """A false robot that sends no joint_reads: only the arm and the jaws it claims."""

    def __init__(
        self,
        endpoint: str,
        description: Any,
        period_s: float,
        joints: int,
        opening: float,
    ) -> None:
        # The positions of its arm record, and whether each is valid.
        self.arm: tuple[list[float], list[bool]] = ([0.0] * joints, [False] * joints)
        self.opening = opening
        super().__init__(endpoint, description, period_s, list)

    def _publish(self, session: Any, reads: list[messages.JointSample]) -> None:
        sent = time.monotonic_ns()
        q, valid = self.arm
        session.publish_robot_state(
            robot_state.ARM_SERIES, q, valid=valid, time_ns=sent
        )
        session.publish_robot_state(
            robot_state.JAWS_SERIES, [self.opening], valid=[True], time_ns=sent
        )


@link
def test_a_false_robot_that_sends_no_joint_reads_is_caught_by_the_comparison(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The false robot's session is in this process: it leaves the standard
    # output and error where they are.
    monkeypatch.setenv("ISAACCAPTURE_NATIVE_CAPTURE", "off")
    monkeypatch.setenv("ISAACCAPTURE_LOG_DIR", str(rig.folder / "logs"))
    # The robot app has no server address: it sends no robot state.
    connect = ("--connect", f"{HOST}:{rig.port}")
    app = rig.start(RobotProgram(rig.folder, robot_file(rig.folder), *connect))
    client = rig.client()
    welcome = client.wait_welcome(WAIT_S)
    states = States(client)
    real = client.wait_state(
        lambda s: s.gripper.valid and all(sample.valid for sample in s.joints), WAIT_S
    )
    wait_for(lambda: states.all(), "a ROBOT_STATE")
    count = rig.config.n_joints
    description = robot_state.build_description(
        rig.config, session_id=welcome.session_id, driver=welcome.driver
    )
    period_s = rig.config.robot_state.publish_period_s
    # A jaw opening that is not the real one.
    opening = 0.0 if real.gripper.opening else 1.0
    false = QuietRobot(rig.endpoint, description, period_s, count, opening)
    try:
        false.wait_entered()
        compared = library_source(rig, welcome, states.newest)
        trusting = library_source(rig, welcome, states.newest, cross_check=False)
        limit = agent_config.load_settings(CONFIGS / "agent.yaml").robot_state.max_age_s
        handed: list[Readings] = []
        compared.add_listener(handed.append)
        compared.start()
        trusting.start()

        def with_jaws() -> Readings | None:
            try:
                taken = trusting.latest(limit)
            except ReadingsError:
                return None
            return None if taken.jaws is None else taken

        def why() -> str:
            return compared.why_down()

        def refused() -> None:
            """The comparison hands out none of the next readings."""
            wait_for(lambda: why().startswith(DISAGREE), "the comparison's refusal")
            for _ in range(ENOUGH):
                compared.wait_change(WAIT_S)
                assert why() == DISAGREE + "no joint read in common with ROBOT_STATE"
            with pytest.raises(ReadingsStale, match=DISAGREE):
                compared.latest(limit)

        # No joint of its arm record is valid. Without the comparison its jaw
        # opening is handed out.
        taken_in = wait_for(with_jaws, "readings with a jaw opening")
        assert taken_in.window is None and not any(taken_in.arm.valid)
        assert taken_in.jaws.valid
        assert taken_in.jaws.opening == opening != real.gripper.opening
        refused()

        # The pose ROBOT_STATE holds, dated when it is sent: without the
        # comparison it is taken as the arm's pose.
        pose = [sample.value for sample in states.newest()[0].joints]
        false.arm = (pose, [True] * count)
        taken_in = trusting.wait_ready(SERVER_START_S)
        assert taken_in.window is None
        assert taken_in.arm.q == tuple(as_32_bit(value) for value in pose)
        refused()
        with pytest.raises(ReadingsStale, match=DISAGREE):
            compared.wait_ready(0.0)
        assert handed == [] and compared.withheld >= 2 * ENOUGH
    finally:
        false.stop()
    # The arm was never touched: it rests with its motors on, under no stop.
    state = client.wait_state(lambda s: s.torque_on, WAIT_S)
    assert (state.stop_level, state.motion) == ("none", "rest_hold")
    assert not [line for line in app.end() if "robot state" in line]


# The agent's arm adapter on the readings


class StateLink:
    """What the arm adapter's pose reads take of the agent's link: ROBOT_STATE."""

    def __init__(self, states: States) -> None:
        self._states = states

    def state_and_arrival(self, max_age_s: float | None = None) -> tuple[Any, float]:
        try:
            state, arrived = self._states.newest()
        except LookupError as none:
            raise StaleState(str(none)) from None
        if max_age_s is not None and time.monotonic() - arrived > max_age_s:
            raise StaleState(f"the newest ROBOT_STATE is over {max_age_s:g} s old")
        return state, arrived

    def state(self, max_age_s: float | None = None) -> Any:
        return self.state_and_arrival(max_age_s)[0]


@link
def test_a_move_sent_from_a_library_pose_is_admitted_and_ends(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        kinds = importlib.import_module("apai.types")
    except ImportError:
        # Without APAI: stand-ins for the names of it that the adapter takes.
        stand_ins = stand_in_modules()
        for name, made in stand_ins.items():
            monkeypatch.setitem(sys.modules, name, made)
        kinds = stand_ins["apai.types"]
    app = rig.robot_app()
    client = rig.client()
    welcome = client.wait_welcome(WAIT_S)
    states = States(client)
    wait_for(lambda: states.all()[:1], "a ROBOT_STATE")
    source = library_source(rig, welcome, states.newest)
    source.start()
    source.wait_ready(SERVER_START_S)
    # The adapter as the agent program builds it for the shipped file, on
    # Isaac Capture's own reader; the test client stands where its link is.
    settings = agent_config.arm_settings(
        agent_config.load_settings(CONFIGS / "agent.yaml")
    )
    profile = {"type": "robot_link", "n_joints": rig.config.n_joints, "gripper": JAWS}
    arm = Arm(profile, link=StateLink(states), settings=settings, readings=source)
    assert client.start_task(timeout_s=WAIT_S).status == "completed"
    forth = client.run_move(PATH, WAIT_S, start_q=REST)
    assert forth.status == "completed", forth.reason

    # The simulated arm creeps onto its last setpoint for a moment after the
    # RESULT; a pose read meanwhile is of an arm that still moves.
    wait_for(
        lambda: client.measured_pose() == pytest.approx(PATH[-1], abs=1e-6),
        "the arm at the move's end",
    )
    # The pose a move starts at: an arm reading from after this call began.
    mark = states.newest()[0].clock_mono_s
    start = arm._fresh_state()
    pose = [float(value) for value in start.q]
    assert pose == pytest.approx(PATH[-1], abs=1e-6)
    # It is the arm record's own 32-bit numbers, of joint reads from after the mark.
    arm_reading = source.latest(settings.readings_max_age_s).arm
    assert pose == [as_32_bit(value) for value in pose]
    assert arm_reading.sample_robot_mono_ns > mark * 1e9
    # The robot app takes a MOVE from that pose with the tolerance the adapter
    # quotes, and the move runs to its end.
    tolerance = settings.start_tol(welcome.setpoint_period_s)
    back = client.run_move(
        PATH[-2::-1] + [REST], WAIT_S, start_q=pose, start_tol_rad=tolerance
    )
    assert back.status == "completed", back.reason

    # The pose with its jaws, once the jaws were read after the last setpoint.
    def with_jaws() -> Any:
        try:
            state = arm.get_state()
        except RuntimeError:
            return None
        return state if state.gripper_valid else None

    held = wait_for(with_jaws, "a pose with a known jaw reading")
    # The arm may still creep onto the move's end, inside the settle tolerance.
    assert list(held.q) == pytest.approx(REST, abs=rig.config.executor.settle_tol_rad)
    opening = states.newest()[0].gripper.opening
    assert held.gripper_pos == pytest.approx(arm._position(opening), abs=1e-6)
    assert held.t <= time.monotonic()

    # The server ends: no pose, so no move of the agent; the arm is not touched.
    assert rig.server.stop() == 0
    nothing = f"nothing serves robot state at {rig.server.socket_path}: "
    lost = wait_for(
        lambda: (why := source.why_down()).startswith(nothing) and why,
        "the readings to be lost",
    )
    with pytest.raises(RuntimeError) as raised:
        arm.get_state()
    assert str(raised.value) == f"{STATE_LOST}: {lost}"
    with pytest.raises(kinds.SafetyViolation) as refused:
        arm._fresh_state()
    assert str(refused.value) == (
        f"no fresh joint readings ({STATE_LOST}: {lost}); no motion sent"
    )
    # The robot connection is up, and a MOVE from ROBOT_STATE's pose still runs.
    again = client.run_move(PATH, WAIT_S, start_q=REST)
    assert again.status == "completed", again.reason
    state = client.wait_state(lambda s: s.motion == "hold", WAIT_S)
    assert (state.torque_on, state.stop_level) == (True, "none")
    said = app.end()
    assert not [line for line in said if "session holder ended" in line]
    assert not [line for line in said if "fault" in line.lower()]


@link
@pytest.mark.apai
def test_the_real_harness_moves_the_mock_arm_from_library_readings(
    rig: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent program at a terminal on APAI's mock scene, on library readings.

    The recipe of demo 1 with the mock agent, with a Teleop Session Server
    beside it: the robot app on APAI's mock arm sends robot state there, and
    the agent program's file says robot_state.source library.
    """
    import isaaccapture
    from isaaccapture_examples.agentic_remote.agent import launcher, task_gate
    from isaaccapture_examples.agentic_remote.protocol.confirm import YES
    from test_demo1_recipe import (
        AGENT_MOCK,
        PICK,
        QUICK,
        ROBOT_MOCK,
        RUN_BUDGET_S,
        START_WAIT_S,
        STUCK,
        STUCK_WAIT_S,
        AgentTerminal,
        Watcher,
        fitted,
        off_rest,
    )

    from conftest import apai_runtime_env

    folder = rig.folder
    robot_id = load_config(ROBOT_MOCK).robot_id
    block = (
        f"state_dir: {folder}/state\n"
        f"robot_state:\n  source: library\n  socket_path: {rig.server.socket_path}\n"
    )
    agent_file = fitted(
        AGENT_MOCK,
        folder,
        {"\nlink:\n": f"\nlink:\n  socket_path: {rig.path}\n"},
        block,
    )
    # The agent program's own logging is Isaac Capture's then: into the folder.
    monkeypatch.setenv("ISAACCAPTURE_LOG_DIR", str(folder / "agent-logs"))
    monkeypatch.setenv("ISAACCAPTURE_NATIVE_CAPTURE", "off")
    monkeypatch.delenv("ISAACCAPTURE_LOG_SOCKET", raising=False)
    package = Path(isaaccapture.__file__).resolve().parents[1]
    monkeypatch.setenv(launcher.ISAAC_CAPTURE_PY_ENV, str(package))
    with apai_runtime_env(tmp_path):
        app = rig.start(
            RobotProgram(
                folder,
                robot_file(folder, ROBOT_MOCK.name),
                "--connect",
                f"{HOST}:{rig.port}",
                "--robot-state-server",
                rig.endpoint,
                arm=("--arm", "apai", "--driver", "mock"),
            )
        )
        app.wait_line(entered(rig.endpoint, robot_id), SERVER_START_S)
        watcher = rig.start(Watcher(rig.path))
        rest = watcher.pose()
        agent = rig.start(AgentTerminal(agent_file))
        agent.wait("robot connection up: ", START_WAIT_S)
        agent.wait(f"robot state: reading robot '{robot_id}' of session ")
        agent.wait(f" at {rig.server.socket_path}; the arm reading is ")
        agent.wait(" ms old; it agrees with ROBOT_STATE")
        agent.wait("ready. Ctrl+C at this terminal is STOP", START_WAIT_S)
        # The first task: one jaw command, from the jaw reading of robot state.
        agent.wait("task> ")
        agent.type(QUICK)
        agent.answer("Type yes to proceed", YES, START_WAIT_S)
        agent.wait("task completed: the arm holds where it is", START_WAIT_S)
        # The second: moves under permits, each from an arm reading of robot state.
        agent.wait("task> ")
        agent.type(PICK)
        agent.answer("Type yes to proceed", YES, START_WAIT_S)
        during = watcher.ws.wait_state(
            lambda s: (
                s.owner == "agent" and s.motion == "moving" and off_rest(s, rest) > 0.5
            ),
            RUN_BUDGET_S,
        )
        assert during.torque_on is True
        # The mock arm has nothing between its jaws: the task ends stuck.
        agent.wait(f"HELP NEEDED: {STUCK}", STUCK_WAIT_S)
        agent.wait("task> ")
        agent.end_input()
        # The end of a session asks once about the arm; "no" leaves it holding.
        wait_for(
            lambda: (
                task_gate.END_QUESTION in agent.text or agent.process.poll() is not None
            ),
            "the end of the session",
            START_WAIT_S,
        )
        if agent.process.poll() is None:
            agent.answer(task_gate.END_QUESTION, "no")
        assert agent.wait_exit(START_WAIT_S) == launcher.EXIT_FAILED
    assert STATE_LOST not in agent.text
    # Every move of the run noted the age of the arm reading in its passes.
    (moves,) = (folder / "state" / "runs").glob(f"*/{launcher.MOVES_FILE}")
    rows = [json.loads(line) for line in moves.read_text().splitlines()]
    ran = [row for row in rows if row.get("passes")]
    assert len(ran) >= 3
    limit = agent_config.load_settings(agent_file).robot_state.max_age_s
    for row in ran:
        assert 0.0 <= row["arm_age_max_s"] <= limit + 1.0, row
    said = app.end()
    assert not [line for line in said if "session holder ended" in line]
    assert not [line for line in said if "was lost" in line]
