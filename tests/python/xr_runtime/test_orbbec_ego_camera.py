#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record every EGO data class through a CloudXR host session.

Load the plugin from a full build and install with the CloudXR environment set.
Each run defaults to a new ``recordings/ego_<time>/`` directory.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import isaaccapture.deviceio_trackers as deviceio_trackers
from isaaccapture.deviceio_session import (
    DeviceIOSession,
    McapRecordingConfig,
    McapReplayConfig,
    ReplaySession,
)
import isaaccapture.oxr as oxr
import isaaccapture.plugin_manager as plugin_manager
from install_tree import add_plugin_root_argument


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=15.0)
    add_plugin_root_argument(parser)
    parser.add_argument("--format", choices=["mjpg", "h264", "h265"], default="h264")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("recordings") / datetime.now().strftime("ego_%Y%m%d_%H%M%S"),
        help="New directory for every output (default: %(default)s)",
    )
    parser.add_argument(
        "--mcap", type=Path, help="MCAP path (default: OUTPUT_DIR/ego.mcap)"
    )
    args = parser.parse_args()

    # The plugin refuses to overwrite outputs, so each run gets its own directory.
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    mcap = (args.mcap or out / "ego.mcap").resolve()
    print(f"Writing to {out}")

    prefix = "ego"
    # The plugin publishes each stream as "{prefix}/{StreamName}"; one tracker per stream.
    frames = {
        name: deviceio_trackers.OrbbecEgoFrameMetadataTracker(f"{prefix}/{name}")
        for name in ("ColorLeft", "ColorRight")
    }
    imus = {
        name: deviceio_trackers.OrbbecEgoImuTracker(f"{prefix}/{name}")
        for name in ("Accel", "Gyro")
    }
    calibration = deviceio_trackers.OrbbecEgoCalibrationTracker(prefix + "/Calibration")
    calibration_channel = (calibration, "orbbec_ego_calibration")
    state = deviceio_trackers.OrbbecEgoDeviceStateTracker(prefix + "/DeviceState")
    trackers = [*frames.values(), *imus.values(), calibration, state]

    suffix = {"mjpg": "mjpg", "h264": "h264", "h265": "h265"}[args.format]
    plugin_args = [
        f"--collection-prefix={prefix}",
        f"--add-stream=camera=ColorLeft,output={out}/left.{suffix},format={args.format},width=1600,height=1300,fps=30",
        f"--add-stream=camera=ColorRight,output={out}/right.{suffix},format={args.format},width=1600,height=1300,fps=30",
        "--enable-imu",
        "--imu-rate=1000",
    ]
    if args.preview:
        plugin_args.append("--preview")

    manager = plugin_manager.PluginManager([str(args.plugin_root)])
    if "orbbec_ego_camera" not in manager.get_plugin_names():
        raise RuntimeError("orbbec_ego_camera plugin was not discovered")

    with manager.start("orbbec_ego_camera", "ego_camera", plugin_args) as plugin:
        extensions = DeviceIOSession.get_required_extensions(trackers)
        recording = McapRecordingConfig(
            str(mcap),
            [
                *(
                    (tracker, f"orbbec_ego_metadata_{name.lower()}")
                    for name, tracker in frames.items()
                ),
                *(
                    (tracker, f"orbbec_ego_imu_{name.lower()}")
                    for name, tracker in imus.items()
                ),
                calibration_channel,
                (state, "orbbec_ego_device"),
            ],
        )
        with oxr.OpenXRSession("OrbbecEgoCameraTest", extensions) as oxr_session:
            with DeviceIOSession.run(
                trackers, oxr_session.get_handles(), recording
            ) as session:

                def all_data_received() -> bool:
                    return (
                        all(
                            tracker.get_data(session) is not None
                            for tracker in (*frames.values(), *imus.values())
                        )
                        and calibration.get_data(session) is not None
                        and state.get_data(session) is not None
                    )

                startup_deadline = time.monotonic() + 30.0
                while not all_data_received() and time.monotonic() < startup_deadline:
                    plugin.check_health()
                    session.update()
                    time.sleep(0.016)
                if not all_data_received():
                    raise RuntimeError(
                        "did not receive all EGO data classes within 30 seconds"
                    )

                deadline = time.monotonic() + args.duration
                while time.monotonic() < deadline:
                    plugin.check_health()
                    session.update()
                    time.sleep(0.016)

                if not all_data_received():
                    raise RuntimeError("lost an EGO data class during recording")
    for path in (mcap, out / f"left.{suffix}", out / f"right.{suffix}"):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty recording output: {path}")
    with ReplaySession.run(
        McapReplayConfig(str(mcap), [calibration_channel])
    ) as replay:
        replay.update()
        sample = calibration.get_data(replay)
        if sample is None:
            raise RuntimeError("No EGO calibration in the recorded MCAP")
        if sample.raw_alignment_yaml or sample.raw_imu_yaml:
            raise RuntimeError("Recorded EGO calibration contains raw device YAML")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
