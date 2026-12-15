# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record a UMI gripper to MCAP or replay its joint states without OpenXR."""

import argparse
import math
import time
from pathlib import Path

from mcap.reader import make_reader

from isaaccapture.cloudxr import CloudXRLauncher
from isaaccapture.deviceio_session import (
    DeviceIOSession,
    McapRecordingConfig,
    McapReplayConfig,
    ReplaySession,
)
from isaaccapture.deviceio_trackers import JointStateTracker
from isaaccapture.schema import JointStateOutput

PLUGIN = "umi_gripper"


def gripper_distance(data: JointStateOutput, device_id: str | None) -> float | None:
    if not data.device_id or (device_id is not None and data.device_id != device_id):
        raise ValueError(f"Unexpected UMI device_id: {data.device_id!r}")
    joints = data.joints
    if len(joints) != 1 or joints[0].name != "gripper":
        raise ValueError("Expected exactly one joint named 'gripper'")
    joint = joints[0]
    if not joint.valid:
        return None
    if not math.isfinite(joint.position):
        raise ValueError("Invalid gripper position")
    return joint.position


def sample_counts(path: Path, collection: str) -> tuple[int, int]:
    # A live poll can retain the last value. Only the MCAP counts fresh samples.
    with path.open("rb") as stream:
        summary = make_reader(stream).get_summary()
    if not summary or not summary.statistics:
        raise ValueError(f"No MCAP statistics in {path}")
    counts = {
        channel.topic: summary.statistics.channel_message_counts.get(key, 0)
        for key, channel in summary.channels.items()
    }
    raw = counts.get(f"{collection}/joint_state", 0)
    tracked = counts.get(f"{collection}/joint_state_tracked", 0)
    if not raw or not tracked:
        raise ValueError(f"No UMI samples for {collection!r} in {path}")
    return raw, tracked


def record(args: argparse.Namespace) -> None:
    if args.mcap.exists() or args.mcap.is_symlink():
        raise FileExistsError(args.mcap)
    config = args.config.resolve(strict=True)
    args.mcap.parent.mkdir(parents=True, exist_ok=True)

    from isaaccapture.oxr import OpenXRSession
    from isaaccapture.plugin_manager import PluginManager
    from isaaccapture.teleop_session_manager import BUNDLED_PLUGINS_DIR

    collection = args.collection_id
    plugin_args = [f"--config={config}", f"--collection-id={collection}"]
    if args.port:
        plugin_args.append(f"--port={args.port}")

    manager = PluginManager([str(BUNDLED_PLUGINS_DIR)])
    tracker = JointStateTracker(collection)
    recording = McapRecordingConfig(
        str(args.mcap), tracker_names=[(tracker, collection)]
    )
    extensions = DeviceIOSession.get_required_extensions([tracker])
    device_id = None
    saw_valid = False
    with (
        CloudXRLauncher.launch_context(args),
        manager.start(PLUGIN, collection, plugin_args) as plugin,
        OpenXRSession("UMIRecord", extensions) as xr,
        DeviceIOSession.run([tracker], xr.get_handles(), recording) as session,
    ):
        deadline = time.monotonic() + args.duration
        while time.monotonic() < deadline:
            plugin.check_health()
            session.update()
            data = tracker.get_data(session)
            if data is not None:
                distance = gripper_distance(data, device_id)
                device_id = data.device_id
                if not saw_valid and distance is not None:
                    print(f"Recording {data.device_id}: gripper={distance:.6f} m")
                    saw_valid = True
            elif device_id is not None:
                raise RuntimeError(f"Lost gripper collection {collection!r}")
            time.sleep(0.005)

    if not saw_valid:
        raise RuntimeError(f"No valid gripper data received for {collection!r}")
    raw, tracked = sample_counts(args.mcap, collection)
    print(f"Recorded {raw} raw and {tracked} tracked samples to {args.mcap}")


def replay(args: argparse.Namespace) -> None:
    collection = args.collection_id
    _, tracked = sample_counts(args.mcap, collection)
    tracker = JointStateTracker(collection)
    config = McapReplayConfig(str(args.mcap), tracker_names=[(tracker, collection)])
    device_id = None
    with ReplaySession.run(config) as session:
        for index in range(tracked):
            session.update()
            data = tracker.get_data(session)
            if data is None:
                raise ValueError(f"Missing UMI data at tracked record {index}")
            distance = gripper_distance(data, device_id)
            device_id = data.device_id
            reading = "invalid" if distance is None else f"{distance:.6f} m"
            print(f"{index}: {device_id} gripper={reading}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    live = commands.add_parser("record")
    offline = commands.add_parser("replay")
    for command in (live, offline):
        command.add_argument("mcap", type=Path)
        command.add_argument("--collection-id", default=PLUGIN)
    live.add_argument("--config", type=Path, required=True, help="Calibration YAML")
    live.add_argument("--port", help="Serial port override for the plugin")
    live.add_argument("--duration", type=float, default=10.0, help="Seconds to record")
    CloudXRLauncher.add_launcher_arguments(live)
    live.set_defaults(run=record)
    offline.set_defaults(run=replay)
    args = parser.parse_args()
    if args.run is record and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    args.run(args)


if __name__ == "__main__":
    main()
