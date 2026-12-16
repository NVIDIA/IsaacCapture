# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print tracked joint positions from an MCAP once, without hardware or an XR runtime."""

import argparse
import sys

from isaaccapture.deviceio_session import McapReplayConfig, ReplaySession
from isaaccapture.deviceio_trackers import JointStateTracker

from .joint_state_common import check_device, collection_ids, sample_counts
from .recording import resolve_recording


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mcap", nargs="?", help="Input .mcap (default: newest joint_state_*.mcap)"
    )
    parser.add_argument(
        "--collections",
        type=collection_ids,
        help="Comma-separated collection IDs (default: all joint states)",
    )
    args = parser.parse_args(argv[1:])
    path = resolve_recording(args.mcap, "joint_state")
    counts = sample_counts(path, args.collections)
    trackers = [(JointStateTracker(cid), cid) for cid in counts]
    config = McapReplayConfig(str(path), tracker_names=trackers)
    devices = {}
    with ReplaySession.run(config) as session:
        # Each update advances each tracked channel independently, not by timestamp.
        for index in range(max(tracked for _, tracked in counts.values())):
            session.update()
            for tracker, cid in trackers:
                _, tracked = counts[cid]
                if index >= tracked:
                    continue
                data = tracker.get_data(session)
                if data is None:
                    print(f"{index}: {cid} missing")
                    continue
                check_device(devices, cid, data.device_id)
                # JointState has no unit tag: a position may be in radians or metres.
                readings = " ".join(
                    f"{joint.name}={joint.position:.6f}"
                    if joint.valid
                    else f"{joint.name}=invalid"
                    for joint in data.joints
                )
                print(f"{index}: {cid} {data.device_id} {readings}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
