# SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the standard FFG DeviceIO stream separately from Isaac Sim's Python ABI."""

from __future__ import annotations

import argparse
import json
import signal
import socket
import time
from pathlib import Path

import numpy as np
import yaml

from . import realhand_ffg_glove_calibration as calibration_example
from .realhand_ffg_glove_calibration import sample_glove_inputs


class CalibrationCapture:
    def __init__(self, path, example):
        self.path = Path(path)
        self.example = example
        self.poses = example._CAPTURE_POSES
        self.prepare_seconds = example._DEFAULT_PREPARE_SECONDS
        self.hold_seconds = example._DEFAULT_HOLD_SECONDS
        self.sample_count = example._DEFAULT_SAMPLES
        self.state = "idle"
        self.sides = ()
        self.step = 0
        self.deadline = 0.0
        self.samples = {}
        self.captured = {}
        self.output_error = None
        self.repair_sides = ()
        self.message = "Select the connected glove side, then start calibration."

    def active_calibration(self):
        """Validate before starting the plugin; never load an invalid file into it."""
        self.output_error = None
        self.repair_sides = ()
        try:
            if not self.path.exists():
                return None
            saved = self.example._load_output(self.path)
        except (OSError, ValueError, yaml.YAMLError) as error:
            self.output_error = (
                f"Cannot use the existing calibration: {error}. "
                "Choose a new --calibration path and restart the demo."
            )
            self.state = "error"
            self.message = self.output_error
            return None

        errors = {}
        for side in ("left", "right"):
            if side not in saved["hands"]:
                continue
            try:
                self.example._validate_calibration(saved, (side,))
            except (
                AttributeError,
                KeyError,
                TypeError,
                ValueError,
                OverflowError,
            ) as error:
                errors[side] = str(error)
        if errors:
            self.repair_sides = tuple(errors)
            self.state = "error"
            self.message = (
                f"Invalid calibration ({'; '.join(f'{side}: {error}' for side, error in errors.items())}). "
                f"Start calibration for {' and '.join(self.repair_sides)} to replace it."
            )
            return None
        if not any(side in saved["hands"] for side in ("left", "right")):
            self.message = "No saved hand calibration. Select connected gloves and start calibration."
            return None
        return self.path

    def command(self, command, connected, now):
        action = command.get("action")
        if action == "cancel":
            self.state = "idle"
            self.captured.clear()
            self.samples.clear()
            self.message = "Calibration cancelled. Existing calibration is unchanged."
        elif action == "begin":
            if self.output_error:
                self.message = self.output_error
                return
            sides = command.get("sides")
            if (
                not isinstance(sides, list)
                or not sides
                or any(side not in ("left", "right") for side in sides)
            ):
                self.message = "Choose Left, Right, or Both."
                return
            if any(side not in sides for side in self.repair_sides):
                self.message = f"Include {' and '.join(self.repair_sides)} to replace the invalid calibration."
                return
            if not all(connected.get(side, False) for side in sides):
                self.message = "Requested glove is not connected. Check its USB port and permissions."
                return
            self.sides = tuple(dict.fromkeys(sides))
            self.captured = {side: {} for side in self.sides}
            self.step = 0
            self.state = "ready"
            self.message = "Hold the requested pose, then click Capture Pose."
        elif action == "capture" and self.state == "ready":
            if not all(connected.get(side, False) for side in self.sides):
                self.message = (
                    "A requested glove is disconnected. Reconnect it before capturing."
                )
                return
            self.samples = {side: [] for side in self.sides}
            self.deadline = now + self.prepare_seconds
            self.state = "preparing"
            self.message = "Release the mouse and prepare both hands before HOLD."

    def update(self, raw, now):
        if self.state == "preparing":
            if now < self.deadline:
                return False
            self.deadline = now + self.hold_seconds
            self.state = "capturing"
            self.message = "Hold still until the countdown finishes."
        if self.state != "capturing":
            return False
        if any(raw.get(side) is None for side in self.sides):
            self.state = "error"
            self.message = "Glove data was lost during capture. Restart calibration."
            return False
        for side in self.sides:
            values = np.asarray(raw[side], dtype=float)
            if values.shape != (21,) or not np.all(np.isfinite(values)):
                self.state = "error"
                self.message = "Invalid glove data. Restart calibration."
                return False
            self.samples[side].append(values.copy())
        if now < self.deadline:
            return False
        if any(len(samples) < self.sample_count for samples in self.samples.values()):
            self.state = "error"
            self.message = "Too few valid samples. Restart calibration."
            return False
        key = self.poses[self.step][1]
        for side, samples in self.samples.items():
            self.example._store_capture(self.captured[side], key, samples)
        self.step += 1
        if self.step < len(self.poses):
            self.state = "ready"
            self.message = (
                "Pose captured. Prepare the next pose, then click Capture Pose."
            )
            return False
        try:
            self.example._fit_and_save(self.path, self.captured)
        except (OSError, ValueError, yaml.YAMLError) as error:
            self.state = "error"
            self.message = str(error)
            return False
        self.state = "complete"
        self.message = "Calibration saved. Reloading the FFG hand plugin..."
        return True

    def status(self, now):
        step = min(self.step, len(self.poses) - 1)
        return {
            "state": self.state,
            "step": step + 1,
            "total": len(self.poses),
            "instruction": self.poses[step][0]
            if self.state in ("ready", "preparing", "capturing")
            else "",
            "remaining": max(0.0, self.deadline - now)
            if self.state in ("preparing", "capturing")
            else 0.0,
            "message": self.message,
            "file": str(self.path),
        }


def build_pipeline():
    from isaaccapture.retargeting_engine.deviceio_source_nodes import (
        HandsSource,
        JointStateSource,
    )
    from isaaccapture.retargeting_engine.interface import OutputCombiner

    hands = HandsSource(name="ffg_demo_hands")
    outputs = {
        side: hands.output(getattr(HandsSource, side.upper()))
        for side in ("left", "right")
    }
    for side in ("left", "right"):
        raw = JointStateSource(
            name=f"ffg_demo_raw_{side}",
            collection_id=f"realhand_ffg_glove_{side}",
            joint_names=[f"sensor_{sensor}" for sensor in range(21)],
        )
        outputs[f"raw_{side}"] = raw.output(JointStateSource.JOINTS)
    return OutputCombiner(outputs)


def hand_positions(group):
    from isaaccapture.retargeting_engine.tensor_types import HandInputIndex

    if group.is_none:
        return None
    valid = np.from_dlpack(group[HandInputIndex.JOINT_VALID])
    if not np.all(valid):
        return None
    positions = np.from_dlpack(group[HandInputIndex.JOINT_POSITIONS]).copy()
    orientations = np.from_dlpack(group[HandInputIndex.JOINT_ORIENTATIONS])
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(orientations)):
        return None
    q = orientations[1]
    length = np.linalg.norm(q)
    if length < 1e-6:
        return None
    # Fixed wrists in the viewer: remove the OpenXR wrist's global rigid transform.
    xyz, w = -q[:3] / length, q[3] / length
    local = positions - positions[1]
    cross = 2.0 * np.cross(xyz, local)
    local = local + w * cross + np.cross(xyz, cross)
    return local.tolist()


def plugin_arguments(ports, calibration):
    # Fixed-wrist previews accept local, untracked skeletons; CTS still requires a tracked wrist.
    return [
        "--wrist-source=auto",
        f"--ports={ports or ''}",
        f"--calibration={calibration.resolve() if calibration is not None else ''}",
    ]


def main():
    from isaaccapture.cloudxr import CloudXRLauncher
    from isaaccapture.deviceio_trackers import PluginDeviceStatusTracker
    from isaaccapture.teleop_session_manager import (
        PluginConfig,
        TeleopSession,
        TeleopSessionConfig,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ipc-dir", type=Path)
    parser.add_argument("--plugin-path", type=Path)
    parser.add_argument(
        "--ports",
        help="Comma-separated verified glove ports; omit for identified-device discovery",
    )
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    CloudXRLauncher.add_launcher_arguments(parser)
    parser.set_defaults(
        cloudxr_device_profile="quest3",
        cloudxr_env_config=str(Path(__file__).with_name("realhand_ffg_hand_demo.env")),
    )
    args = parser.parse_args()
    if any(
        value is None for value in (args.ipc_dir, args.plugin_path, args.calibration)
    ):
        parser.error("Live mode requires --ipc-dir, --plugin-path, and --calibration")
    capture = CalibrationCapture(args.calibration, calibration_example)
    running = True

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    frame_path = str(args.ipc_dir / "frames.sock")
    command_path = args.ipc_dir / "commands.sock"
    started = time.monotonic()
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
        channel.bind(str(command_path))
        channel.setblocking(False)
        try:
            with CloudXRLauncher.launch_context(args, host_client=False):
                while running:
                    active_calibration = capture.active_calibration()
                    status_tracker = PluginDeviceStatusTracker(
                        "realhand_ffg_glove/device_status"
                    )
                    config = TeleopSessionConfig(
                        app_name="RealHandFFGValidation",
                        trackers=[status_tracker],
                        pipeline=build_pipeline(),
                        plugins=[
                            PluginConfig(
                                plugin_name="realhand_ffg_glove_plugin",
                                plugin_root_id="realhand_ffg_glove",
                                search_paths=[args.plugin_path],
                                plugin_args=plugin_arguments(
                                    args.ports, active_calibration
                                ),
                                required=True,
                            )
                        ],
                    )
                    restart = False
                    with TeleopSession(config) as session:
                        if capture.state == "complete":
                            capture.message = "Calibration active. The standard 26-joint hand stream is now displayed."
                        while running and not restart:
                            now = time.monotonic()
                            if args.max_seconds and now - started > args.max_seconds:
                                running = False
                                break
                            result = session.step()
                            raw, errors = sample_glove_inputs(
                                session, result, status_tracker
                            )
                            connected = {
                                side: values is not None for side, values in raw.items()
                            }
                            hands = {
                                side: hand_positions(result[side])
                                if connected[side]
                                else None
                                for side in ("left", "right")
                            }
                            while True:
                                try:
                                    command = json.loads(channel.recv(4096))
                                except BlockingIOError:
                                    break
                                capture.command(command, connected, now)
                            restart = capture.update(raw, now)
                            packet = {
                                "time": now,
                                "connected": connected,
                                "device_errors": errors,
                                "hands": hands,
                                "calibration": capture.status(now),
                            }
                            try:
                                channel.sendto(
                                    json.dumps(packet, allow_nan=False).encode(),
                                    frame_path,
                                )
                            except (BlockingIOError, FileNotFoundError):
                                pass
                            time.sleep(max(0.0, 1.0 / 90.0 - (time.monotonic() - now)))
        finally:
            command_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
