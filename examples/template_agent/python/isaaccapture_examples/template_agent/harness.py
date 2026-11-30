# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The harness: reads robot state and camera frames, calls a policy, sends the next ACTION.

It runs on the workstation, as the user of the Teleop Session Server. A line that ends with
`# library` calls Isaac Capture or reads a field of an object it returned; every other line
is the app's own. A reading is one robot state sample, a camera frame one picture of one
camera, an ACTION the link message with the next target. The README defines T1 to T4.
"""

import argparse
import logging
import math
import os
import socket
import sys
import time
from contextlib import ExitStack, suppress

from isaaccapture.robot_state import RobotState  # library

from .action_link import LineLink

logger = logging.getLogger("isaaccapture.examples.template_agent.harness")

SERIES = "arm"
ROBOT = "template_arm"  # the `robot` name of arm.toml; the harness reads no other robot


def policy(arm, frames) -> list[float] | None:
    """The policy plug point: replace this function with your policy.

    `arm` is the newest reading (`arm.positions`, `arm["joint2"].position`). `frames` maps each
    camera's name to its newest camera frame (cameras.CameraFrame), {} without cameras.
    Returns a position for each joint in the reading's order, or None for no ACTION in this
    pass. Limits and units: run() can read `robot_state.description().series["arm"]`.
    """
    target = list(arm.positions)  # library
    target[0] = 0.5 * math.sin(0.5 * time.monotonic())  # the first joint swings slowly
    return target


def action_message(seq: int, robot: str, target, arm, frames) -> dict:
    """An ACTION: the target and the inputs it was decided on (the README lists the keys)."""
    return {
        "seq": seq,
        "robot": robot,
        "target": [float(position) for position in target],
        # T1 and T4 come from the library's reading, T2 and T3 from each camera frame.
        "state": {
            "sequence": arm.sequence,  # library
            "sent_robot_mono_ns": arm.publish_time_ns,  # library
            "received_ws_mono_ns": arm.receive_time_ns,  # library
        },
        "cameras": {name: frame.times() for name, frame in frames.items()},
        "sent_ws_mono_ns": time.monotonic_ns(),
        "sent_ws_wall_ns": time.time_ns(),
    }


def listen(host: str = "127.0.0.1", port: int = 0) -> socket.socket:
    """The socket the robot app dials for ACTIONs; port 0 lets the system pick one."""
    listener = socket.create_server((host, port))
    listener.setblocking(False)
    logger.info("Listening for the robot app on %s:%d", *listener.getsockname()[:2])
    return listener


def open_cameras(socket_path: str | os.PathLike | None):
    """The camera entry point: the reader of a camera receiver's socket, None without one."""
    if socket_path is None:
        logger.info("Running without camera frames (no --cameras)")
        return None
    from .cameras import Cameras  # the camera part is imported only here

    return Cameras(socket_path)


def _status(sent: bool, seq: int, arm, link, frames) -> str:
    """The status line of one pass; `sent` says whether it sent ACTION number `seq`."""
    if arm is None:
        return "waiting for robot state"
    if link is None:
        return "waiting for the robot app"
    if not sent:
        return "no action in this pass"
    text = f"action {seq} on reading {arm.sequence}"  # library
    for name, frame in frames.items():
        mean = frame.brightness()  # None for a camera frame without a picture
        seen = "no picture" if mean is None else f"brightness {mean:.1f}"
        text += f"; {name} frame {frame.sequence} {seen}"
    return text if frames else f"{text}; no camera frames"


def run(
    listener: socket.socket,
    socket_path: str | os.PathLike | None = None,
    cameras=None,
    *,
    robot: str = ROBOT,
    policy=policy,
    rate_hz: float = 10.0,
    duration_s: float | None = None,
) -> int:
    """Send an ACTION in every pass that has a fresh reading and a robot app; the number sent.

    `listener` is the socket of `listen()`, `socket_path` the server's reader socket (None is
    the library's default), `cameras` what `open_cameras()` returned.
    """
    link, seq, printed_s = None, 0, 0.0
    end_s = None if duration_s is None else time.monotonic() + duration_s
    reader = RobotState.connect(socket_path, robot=robot, auto_refresh=False)  # library
    with reader as robot_state, ExitStack() as leaving:  # library
        leaving.callback(lambda: link and link.close())  # the newest action connection
        while end_s is None or time.monotonic() < end_s:
            # Camera frames first: a wait in the camera part cannot make the reading old.
            frames = cameras.newest() if cameras else {}
            # One snapshot for this pass; `arm` is None without a fresh reading.
            robot_state.refresh()  # library
            arm = robot_state.joints(SERIES)  # library
            with suppress(BlockingIOError):  # a robot app that dials replaces another
                connection = listener.accept()[0]
                if link is not None:
                    link.close()
                link = LineLink(connection)
                logger.info("The robot app connected for ACTIONs")
            ready = arm is not None and link is not None
            target = policy(arm, frames) if ready else None  # the policy plug point
            sent = target is not None
            if sent:
                try:
                    link.send(action_message(seq + 1, robot, target, arm, frames))
                    seq += 1
                except OSError as error:
                    logger.warning("The robot app left: %s", error)
                    link.close()
                    link = None
            if time.monotonic() - printed_s >= 1.0:
                printed_s = time.monotonic()
                print(_status(sent, seq, arm, link, frames), flush=True)
            # Wait, reading the camera socket: unread link messages hold the camera receiver up.
            wake_s = time.monotonic() + 1.0 / rate_hz
            while cameras and time.monotonic() < wake_s - 0.005:
                time.sleep(0.005)
                cameras.newest()
            time.sleep(max(0.0, wake_s - time.monotonic()))
    return seq


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m isaaccapture_examples.template_agent.harness",
        description=(
            "Harness: reads robot state from the Teleop Session Server on this machine, "
            "calls the policy and sends ACTIONs to the robot app until Ctrl+C."
        ),
    )
    add = parser.add_argument
    text = "Where the robot app dials for ACTIONs; port 0 picks one (default: %(default)s)."
    add("--listen", default="127.0.0.1:0", metavar="HOST:PORT", help=text)
    text = "The Teleop Session Server's reader socket (default: the library's)."
    add("--robot-state-socket", default=None, metavar="PATH", help=text)
    text = "The robot to read, by the robot name of its description (default: %(default)s)."
    add("--robot", default=ROBOT, metavar="NAME", help=text)
    text = "The camera receiver's socket, its config's ipc.socket_path (default: off)."
    add("--cameras", default=None, metavar="PATH", help=text)
    args = parser.parse_args(argv)
    host, _, port = args.listen.rpartition(":")
    if not host or not port.isdigit():
        parser.error("--listen takes HOST:PORT")
    listener = listen(host, int(port))
    cameras = open_cameras(args.cameras)
    try:
        with suppress(KeyboardInterrupt):
            run(listener, args.robot_state_socket, cameras, robot=args.robot)
    finally:
        listener.close()
        if cameras is not None:
            cameras.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
