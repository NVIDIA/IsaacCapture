# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The robot app: reads the arm, publishes robot state through Isaac Capture, applies actions.

It runs on the robot machine. A line that ends with `# library` calls Isaac Capture or reads
a field of an object it returned; every other line is the app's own. A reading is one robot
state sample, T1 its publish time, an ACTION the harness's link message with the next target
(action_link.py); S and A mark the state box and the action box of the README's picture.
"""

import argparse
import json
import logging
import math
import signal
import socket
import threading
import time
from contextlib import ExitStack, suppress
from pathlib import Path

from isaaccapture.robot_state import load_robot_description  # library
from isaaccapture.teleop_session_manager import (  # library
    SessionMode,
    TeleopSession,
    TeleopSessionConfig,
)

from .action_link import LineLink, input_ages

logger = logging.getLogger("isaaccapture.examples.template_agent.robot_app")

DESCRIPTION = Path(__file__).resolve().parent / "arm.toml"
SERIES = "arm"
_UNREADABLE = (ArithmeticError, AttributeError, LookupError, TypeError, ValueError)


class SimulatedArm:
    """The arm plug point: replace the body of this class with your arm's driver.
    `read()` returns the joint positions in the description's order, `apply()` commands them,
    `hold()` keeps the arm where it is, under power. The loop calls all three from its one
    thread, and each must return within one pass of the loop."""

    def __init__(self, joints) -> None:
        self._positions = [0.5 * (joint.min + joint.max) for joint in joints]  # library

    def read(self) -> list[float]:
        return list(self._positions)

    def apply(self, positions: list[float]) -> None:
        self._positions = list(positions)

    def hold(self) -> None:
        pass


class _NoHumanInput:
    """A pipeline without sources: this robot app reads no headset or controller data."""

    def get_leaf_nodes(self):
        return []

    def execute_pipeline(self, inputs, context=None):
        return {}


def movable_joints(description) -> tuple:
    """The joints of the series `arm`; ValueError when the robot app must not drive them."""
    series = description.series.get(SERIES)  # library
    if series is None or series.rate_hz is None:  # library
        raise ValueError(f"the description needs a series '{SERIES}' with rate_hz")
    for joint in series.joints:  # library
        for limit in ("min", "max", "max_velocity"):
            if getattr(joint, limit) is None:  # library
                raise ValueError(f"joint '{joint.name}' needs {limit}")  # library
    return series.joints  # library


def next_positions(target, positions, joints, speed_fraction, period_s) -> list[float]:
    """One pass toward `target`: cut to each joint's limits, then at most one step away
    from the measured position. A step is `speed_fraction` of `max_velocity` for `period_s`."""
    step = []
    for wanted, measured, joint in zip(target, positions, joints, strict=True):
        wanted = min(joint.max, max(joint.min, wanted))  # library
        most = speed_fraction * joint.max_velocity * period_s  # library
        step.append(measured + min(most, max(-most, wanted - measured)))
    return step


def check_action(action, description, joints) -> tuple[dict, list[float] | None, str]:
    """An ACTION's ages line, its target, and why it cannot be used ("" when it can)."""
    line, target, refused = {}, None, ""
    try:
        line["seq"] = int(action["seq"])
        line["state_sequence"] = int(action["state"]["sequence"])
        line.update(input_ages(action, time.monotonic_ns(), time.time_ns()))
        target = [float(position) for position in action["target"]]
        if action["robot"] != description.robot:  # library
            refused = f"the ACTION is for the robot '{action['robot']}'"
        elif len(target) != len(joints) or not all(map(math.isfinite, target)):
            refused = "the target is not one finite position for each joint"
        elif not line["state_age_s"] >= 0.0:
            refused = "the reading is from the future"
    except _UNREADABLE as error:
        refused = f"the ACTION cannot be read ({type(error).__name__}: {error})"
    return line, (None if refused else target), refused


def run(
    endpoint: str,
    harness: tuple[str, int],
    *,
    watchdog_s: float = 0.3,
    max_reading_age_s: float = 0.5,
    speed_fraction: float = 0.2,
    ages_file: str | Path | None = None,
    stop: threading.Event | None = None,
    arm=None,
) -> None:
    """Publish the arm's readings and apply the harness's ACTIONs until `stop` is set;
    RuntimeError when the Teleop Session Server is lost."""
    if not 0.0 < speed_fraction <= 1.0:
        raise ValueError("speed_fraction must be above 0 and at most 1")
    stop = stop or threading.Event()
    description = load_robot_description(DESCRIPTION)  # library
    joints = movable_joints(description)
    period_s = 1.0 / description.series[SERIES].rate_hz  # library
    arm = arm or SimulatedArm(joints)  # the arm plug point
    config = TeleopSessionConfig(  # library
        app_name="TemplateAgentRobot",
        pipeline=_NoHumanInput(),
        mode=SessionMode.REMOTE,
        remote_endpoint=endpoint,
        robot_description=description,
        wait_for_headset=False,
    )
    link, next_dial_s, waiting = None, 0.0, "the action connection is down"
    target, arrived_ns, reading_ns = None, 0, 0
    seq, ages, logged_s = 0, {}, 0.0
    with TeleopSession(config) as session, ExitStack() as leaving:  # library
        leaving.callback(arm.hold)  # the arm is told to hold on every way out
        out = ages_file and leaving.enter_context(open(ages_file, "a", buffering=1))
        while not stop.is_set():
            session.step()  # library
            positions = arm.read()  # S; the publish call below stamps T1
            valid = [math.isfinite(position) for position in positions]
            session.publish_robot_state(SERIES, positions, valid=valid)  # library
            # The action connection. It is dialed only while there is no target.
            new = None
            if link is None and time.monotonic() >= next_dial_s:
                next_dial_s = time.monotonic() + 1.0
                with suppress(OSError):
                    link = LineLink(socket.create_connection(harness, timeout=0.2))
                    waiting = "no ACTION yet"
                    logger.info("Connected to the harness at %s:%d", *harness)
            elif link is not None:
                try:
                    new = link.newest()
                except (OSError, ValueError) as error:
                    logger.warning("Lost the action connection: %s", error)
                    link.close()
                    link, target, waiting = None, None, "the action connection is down"

            # A usable ACTION becomes the target; a refused one makes the target forgotten.
            if new is not None:
                line, target, waiting = check_action(new, description, joints)
                seq = line.get("seq", seq)
                ages = {key: age for key, age in line.items() if key.endswith("_s")}
                if target is not None:
                    arrived_ns = time.monotonic_ns()
                    reading_ns = new["state"]["sent_robot_mono_ns"]  # T1

            # Hold or move: the first rule that is true, checked in every pass.
            now_ns = time.monotonic_ns()
            if not all(valid):
                reason = "the arm cannot be read"
            elif target is None:
                reason = waiting
            elif now_ns - arrived_ns > watchdog_s * 1e9:
                reason = f"no ACTION for {watchdog_s:g} s"
            elif now_ns - reading_ns > max_reading_age_s * 1e9:
                reason = f"the reading is {(now_ns - reading_ns) / 1e9:.3f} s old"
            else:
                reason = ""
            if reason:
                arm.hold()
            else:  # A
                to = next_positions(target, positions, joints, speed_fraction, period_s)
                arm.apply(to)
            if new is not None and out:  # the ages line of this ACTION
                head = {"seq": line.pop("seq", None), "applied": not reason}
                out.write(json.dumps({**head, "reason": reason, **line}) + "\n")
            if time.monotonic() - logged_s >= 1.0:
                logged_s = time.monotonic()
                text = " ".join(f"{key}={age:.3f}" for key, age in ages.items())
                done = f"not applied ({reason})" if reason else f"applied; {text}"
                logger.info("action %d %s", seq, done)
            stop.wait(period_s)  # a full period: the step limit is a speed limit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m isaaccapture_examples.template_agent.robot_app",
        description="Robot app: publishes a simulated arm's readings, applies ACTIONs.",
    )
    add = parser.add_argument
    text = "Address of the Teleop Session Server."
    add("--endpoint", required=True, metavar="tcp://HOST:PORT", help=text)
    text = "The harness's action address: where this robot app dials for ACTIONs."
    add("--harness", required=True, metavar="HOST:PORT", help=text)
    text = "Hold the arm after this long with no usable ACTION (default: %(default)s)."
    add("--watchdog-s", type=float, default=0.3, metavar="S", help=text)
    text = "Hold the arm while its target's reading is older (default: %(default)s)."
    add("--max-reading-age-s", type=float, default=0.5, metavar="S", help=text)
    text = "The part of each joint's max_velocity the arm is driven at (default: %(default)s)."
    add("--speed-fraction", type=float, default=0.2, metavar="F", help=text)
    text = "Write one JSON line per ACTION: how old its inputs were (default: off)."
    add("--ages-file", default=None, metavar="FILE", help=text)
    options = vars(parser.parse_args(argv))  # the other options are named as in run()
    endpoint = options.pop("endpoint")
    host, _, port = options.pop("harness").rpartition(":")
    if not host or not port.isdigit():
        parser.error("--harness takes HOST:PORT")
    stop = threading.Event()

    def leave(*_):
        # The first signal ends the session; one that follows must not cut its closing short.
        if not stop.is_set():
            stop.set()
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, leave)
    signal.signal(signal.SIGTERM, leave)
    try:
        with suppress(KeyboardInterrupt):
            run(endpoint, (host, int(port)), stop=stop, **options)
    except (OSError, RuntimeError, ValueError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
