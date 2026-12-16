# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print the measured UMI gripper gap using the bundled plugin, without a camera or headset."""

import argparse
from pathlib import Path

from isaaccapture.cloudxr import CloudXRLauncher
from isaaccapture.retargeting_engine.deviceio_source_nodes import JointStateSource
from isaaccapture.teleop_session_manager import (
    BUNDLED_PLUGINS_DIR,
    DeviceState,
    PluginConfig,
    StatusReason,
    TeleopSession,
    TeleopSessionConfig,
)

from ._example_loop import add_duration_argument, run_example_loop

PLUGIN_NAME = "umi_gripper"
ENCODER_WARNING = (DeviceState.DEGRADED, StatusReason.DEVICE_ERROR)


def _format_reading(elapsed, sample, device):
    device_id = sample.device_id if sample is not None else "-"
    prefix = f"[{elapsed:5.1f}s] device_id={device_id}"
    invalid = f"{prefix} gap=-- valid=false"
    # The tracker can retain a previously valid frame after signal loss.
    if device is None:
        return f"{invalid} (no device status)"
    warning = ""
    if device.status != DeviceState.CONNECTED:
        warning = f" ({device.status.value}: {device.reason.value})"
        if (device.status, device.reason) != ENCODER_WARNING:
            return invalid + warning
    if sample is None:
        return f"{invalid} (no sample)"
    for joint in sample.joints:
        if joint.name == "gripper" and joint.valid:
            return f"{prefix} gap={joint.position * 1000:.2f} mm valid=true{warning}"
    return invalid + (warning or " (missing or invalid gripper joint)")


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
        pipeline=JointStateSource(
            name=PLUGIN_NAME,
            collection_id=args.collection_id,
            joint_names=["gripper"],
            include_raw=True,
        ),
        plugins=[plugin],
    )
    with CloudXRLauncher.launch_context(args), TeleopSession(session_config) as session:
        next_print = 0.0
        width = 0

        def step():
            nonlocal next_print, width
            sample = session.step()[JointStateSource.RAW][0]
            elapsed = session.get_elapsed_time()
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
