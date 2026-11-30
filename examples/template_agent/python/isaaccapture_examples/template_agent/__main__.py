# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The whole loop on one machine: a Teleop Session Server, the robot app and the harness.

The server runs without a headset (--no-headset: no CloudXR, no OpenXR) on a loopback port
the system picks, with its reader socket in a temporary folder, and the action connection
uses another such port, so the run disturbs nothing else on this machine.
"""

import argparse
import logging
import re
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from . import harness

logger = logging.getLogger("isaaccapture.examples.template_agent.main")

BANNER = re.compile(r"^Teleop Session Server listening on (tcp://\S+)$", re.MULTILINE)
SERVER_START_S = 60.0


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _start(stack: ExitStack, module: str, *options: str, stdout=None):
    """Start `python -m module` as a child that ends with `stack`."""
    command = [sys.executable, "-m", module, *options]
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout)
    stack.callback(_stop, process)
    return process


def start_server(stack: ExitStack, folder: Path) -> tuple[str, Path, subprocess.Popen]:
    """Start the Teleop Session Server with files in `folder`; it ends with `stack`.

    Returns the address it listens on, its reader socket and its process.
    """
    socket_path = folder / "rs.sock"
    output = folder / "server.out"  # the server prints its address to standard output
    with open(output, "wb") as file:
        server = _start(
            stack,
            "isaaccapture.teleop_session_server",  # library
            "--no-headset",
            "--listen",
            "tcp://127.0.0.1:0",
            "--robot-state-socket",
            str(socket_path),
            stdout=file,
        )
    deadline = time.monotonic() + SERVER_START_S
    while time.monotonic() < deadline and server.poll() is None:
        match = BANNER.search(output.read_text(errors="replace"))  # library
        if match:
            return match.group(1), socket_path, server
        time.sleep(0.05)
    raise RuntimeError("the Teleop Session Server did not start")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m isaaccapture_examples.template_agent",
        description=(
            "Start a Teleop Session Server without a headset (--no-headset) and a robot "
            "app with a simulated arm, and run the harness that sends it ACTIONs."
        ),
    )
    text = (
        "'stand-in' starts made-up cameras without a GPU; a path names a camera "
        "receiver's socket (default: no camera frames)."
    )
    parser.add_argument("--cameras", default=None, metavar="stand-in|PATH", help=text)
    text = "Stop after this many seconds (default: run until Ctrl+C)."
    parser.add_argument("--duration-s", type=float, metavar="S", help=text)
    text = "The robot app writes one JSON line per ACTION to it (default: off)."
    parser.add_argument("--ages-file", default=None, metavar="FILE", help=text)
    args = parser.parse_args(argv)

    with ExitStack() as stack:
        prefix = "isaaccapture-template-agent-"
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=prefix)))
        try:
            endpoint, socket_path, _ = start_server(stack, folder)
            listener = harness.listen()
            stack.callback(listener.close)
            address = "127.0.0.1:%d" % listener.getsockname()[1]
            options = ["--endpoint", endpoint, "--harness", address]
            if args.ages_file is not None:
                options += ["--ages-file", args.ages_file]
            camera_socket = args.cameras
            if args.cameras == "stand-in":
                camera_socket = str(folder / "cameras.sock")
                stand_in = f"{__package__}.stand_in_cameras"
                made_up = _start(stack, stand_in, "--socket", camera_socket)
                while made_up.poll() is None and not Path(camera_socket).is_socket():
                    time.sleep(0.05)
            cameras = harness.open_cameras(camera_socket)
            if cameras is not None:
                stack.callback(cameras.close)
            # The robot app starts when the first camera frames are there, or after 10 s
            # without: every ACTION then names a camera frame of each camera that runs.
            deadline = time.monotonic() + 10.0
            while cameras and not cameras.newest() and time.monotonic() < deadline:
                time.sleep(0.05)
            robot_app = _start(stack, f"{__package__}.robot_app", *options)
            sent = harness.run(
                listener, socket_path, cameras, duration_s=args.duration_s
            )
            robot_app_ended = robot_app.poll() is not None
        except KeyboardInterrupt:
            return 0
        except RuntimeError as error:
            logger.error("%s", error)
            return 1
    if robot_app_ended:
        logger.error("The robot app ended by itself")
        return 1
    if not sent:
        logger.error("The harness sent no ACTION")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
