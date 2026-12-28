# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record joint-state collections from running publishers on an active OpenXR runtime."""

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

from isaaccapture.deviceio_session import DeviceIOSession, McapRecordingConfig
from isaaccapture.deviceio_trackers import JointStateTracker
from isaaccapture.oxr import OpenXRSession

from .joint_state_common import check_device, collection_ids, sample_counts


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "duration", nargs="?", type=float, default=10.0, help="Seconds to record"
    )
    parser.add_argument("output", nargs="?", type=Path, help="Output .mcap path")
    parser.add_argument(
        "--collections",
        required=True,
        type=collection_ids,
        help="Comma-separated collection IDs",
    )
    args = parser.parse_args(argv[1:])
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    path = (
        args.output
        or Path("recordings") / f"joint_state_{datetime.now():%Y%m%d_%H%M%S}.mcap"
    )
    if path.exists() or path.is_symlink():
        parser.error(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)

    trackers = [(JointStateTracker(cid), cid) for cid in args.collections]
    config = McapRecordingConfig(str(path), tracker_names=trackers)
    inputs = [tracker for tracker, _ in trackers]
    extensions = DeviceIOSession.get_required_extensions(inputs)
    devices = {}
    saw_valid = set()
    print(f"Recording {', '.join(args.collections)} to {path} for {args.duration:g} s")
    with (
        OpenXRSession("McapJointStateRecord", extensions) as xr,
        DeviceIOSession.run(inputs, xr.get_handles(), config) as session,
    ):
        deadline = time.monotonic() + args.duration
        while time.monotonic() < deadline:
            session.update()
            for tracker, cid in trackers:
                data = tracker.get_data(session)
                if data is None:
                    continue
                check_device(devices, cid, data.device_id)
                if cid not in saw_valid and any(joint.valid for joint in data.joints):
                    saw_valid.add(cid)
            time.sleep(0.005)

    for cid, (raw, tracked) in sample_counts(path, args.collections).items():
        if not raw or cid not in saw_valid:
            raise RuntimeError(f"No valid joint states recorded for {cid!r}")
        print(f"{cid} ({devices[cid]}): {raw} raw and {tracked} tracked samples")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
