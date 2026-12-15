# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print the measured UMI gripper gap using the bundled plugin, without a camera or headset."""

import argparse
import math
import time
from pathlib import Path

from isaaccapture.cloudxr import CloudXRLauncher
from isaaccapture.deviceio import JointStateTracker
from isaaccapture.retargeting_engine.deviceio_source_nodes import (
    DeviceIOJointStateOutputTracked,
    IDeviceIOSource,
)
from isaaccapture.retargeting_engine.interface import TensorGroup
from isaaccapture.teleop_session_manager import (
    BUNDLED_PLUGINS_DIR,
    DeviceState,
    PluginConfig,
    TeleopSession,
    TeleopSessionConfig,
)

from ._example_loop import add_duration_argument, run_example_loop

PLUGIN_NAME = "umi_gripper"


class GripperSource(IDeviceIOSource):
    """Keep the device ID and joint validity that JointStateSource discards."""

    def __init__(self, collection_id: str):
        self._tracker = JointStateTracker(collection_id)
        super().__init__(PLUGIN_NAME)

    def get_tracker(self):
        return self._tracker

    def poll_tracker(self, deviceio_session):
        group = TensorGroup(DeviceIOJointStateOutputTracked())
        group[0] = self._tracker.get_data(deviceio_session)
        return {"sample": group}

    def input_spec(self):
        return {"sample": DeviceIOJointStateOutputTracked()}

    def output_spec(self):
        return self.input_spec()

    def _compute_fn(self, inputs, outputs, context):
        outputs["sample"] = inputs["sample"]


def _format_reading(elapsed, sample, device):
    device_id = sample.device_id if sample is not None else "-"
    prefix = f"[{elapsed:5.1f}s] device_id={device_id}"
    invalid = f"{prefix} gap=-- valid=false"
    # The tracker can retain a previously valid frame after signal loss.
    if device is None:
        return f"{invalid} (no device status)"
    if device.status != DeviceState.CONNECTED:
        return f"{invalid} ({device.status.value}: {device.reason.value})"
    if sample is None:
        return f"{invalid} (no sample)"
    joint = next((j for j in sample.joints if j.name == "gripper"), None)
    if joint is None:
        return f"{invalid} (missing gripper joint)"
    if not joint.valid or not math.isfinite(joint.position):
        return f"{invalid} (stale or invalid sample)"
    return f"{prefix} gap={joint.position * 1000:.2f} mm valid=true"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Calibration YAML")
    parser.add_argument("--port", help="Serial device path for the plugin")
    parser.add_argument("--gripper-serial", help="Gripper serial number")
    parser.add_argument("--collection-id", default=PLUGIN_NAME, help="Joint collection")
    add_duration_argument(parser)
    CloudXRLauncher.add_launcher_arguments(parser)
    args = parser.parse_args()

    config = args.config.expanduser().resolve()
    if not config.is_file():
        parser.error(f"Calibration file not found: {config}")
    plugin_args = [f"--config={config}", f"--collection-id={args.collection_id}"]
    if args.port:
        plugin_args.append(f"--port={args.port}")
    if args.gripper_serial:
        plugin_args.append(f"--gripper-serial={args.gripper_serial}")

    plugin = PluginConfig(
        plugin_name=PLUGIN_NAME,
        plugin_root_id=args.collection_id,
        search_paths=[BUNDLED_PLUGINS_DIR],
        plugin_args=plugin_args,
        required=True,
    )
    session_config = TeleopSessionConfig(
        app_name="UmiGripperPrinterExample",
        pipeline=GripperSource(args.collection_id),
        plugins=[plugin],
    )
    with CloudXRLauncher.launch_context(args), TeleopSession(session_config) as session:
        start = time.monotonic()
        next_print = 0.0
        width = 0

        def step():
            nonlocal next_print, width
            sample = session.step()["sample"][0]
            elapsed = time.monotonic() - start
            if elapsed < next_print:
                return
            next_print = elapsed + 0.1
            device = session.get_device_status(f"{plugin.plugin_root_id}/gripper")
            line = _format_reading(elapsed, sample, device)
            print(line.ljust(width), end="\r", flush=True)
            width = len(line)

        run_example_loop(step, args.duration)

    print("Session closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
