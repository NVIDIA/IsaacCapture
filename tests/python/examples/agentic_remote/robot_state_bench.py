# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Late setpoints of the same moves with and without robot state; run by hand.

    PYTHONPATH=<Isaac Capture package folder> .venv/bin/python robot_state_bench.py

Not a test: how many setpoints are late depends on what else the machine does.
It starts Isaac Capture's Teleop Session Server without a headset, the robot
link service and the robot app on the simulated arm, each as a process on
127.0.0.1 and a port the system picks, and runs the same moves three times:
with no server address, with one, and with one while the server is frozen. For
each it prints the robot app's count of setpoints it sent late
(health["missed_deadlines"] of ROBOT_STATE).
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
from pathlib import Path

import conftest  # noqa: F401  (puts the example's package and repo_paths on the path)
from link_stack import HOST, SERVER_START_S, WAIT_S, Program
from test_robot_state_programs import (
    PATH,
    REST,
    Rig,
    RobotProgram,
    entered,
    robot_file,
)

CASES = (
    ("no server address", False, False),
    ("a server address", True, False),
    ("a server address, the server frozen", True, True),
)


def late_setpoints(moves: int, with_server: bool, frozen: bool) -> tuple[int, int]:
    """(setpoints sent, setpoints sent late) of `moves` moves there and back."""
    programs: list[Program] = []
    with tempfile.TemporaryDirectory(prefix="rs-") as name:
        folder = Path(name)
        runtime = folder / "x"
        runtime.mkdir(mode=0o700)
        os.environ["XDG_RUNTIME_DIR"] = str(runtime)  # the programs' log sockets
        rig = Rig(folder, programs)
        try:
            options = ["--connect", f"{HOST}:{rig.port}"]
            if with_server:
                options += ["--robot-state-server", rig.endpoint]
            app = rig.start(RobotProgram(folder, robot_file(folder), *options))
            if with_server:
                app.wait_line(entered(rig.endpoint, rig.robot), SERVER_START_S)
            client = rig.client()
            assert client.start_task(timeout_s=WAIT_S).status == "completed"
            if frozen:
                rig.server.signal(signal.SIGSTOP)
            before = client.state.health["missed_deadlines"]
            last = ""
            for _ in range(moves):
                there = client.run_move(PATH, WAIT_S, start_q=REST)
                assert there.status == "completed", there.reason
                back = client.run_move(PATH[-2::-1] + [REST], WAIT_S, start_q=PATH[-1])
                assert back.status == "completed", back.reason
                last = back.command_id
            state = client.wait_state(
                lambda s: (s.last_result or {}).get("command_id") == last, WAIT_S
            )
            return 2 * moves * len(PATH), state.health["missed_deadlines"] - before
        finally:
            rig.close()
            for program in programs:
                program.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--moves",
        type=int,
        default=10,
        help="moves there and back in each case (default: 10)",
    )
    args = parser.parse_args(argv)
    for what, with_server, frozen in CASES:
        sent, late = late_setpoints(args.moves, with_server, frozen)
        print(f"{what}: {late} of {sent} setpoints were sent late", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
