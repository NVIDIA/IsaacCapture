# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish a closing and opening OpenXR hand with four synchronized taxels per fingertip."""

import argparse
import logging
import math
import sys
import time

import numpy as np

from isaaccapture.cloudxr import CloudXRLauncher
from isaaccapture.deviceio_session import DeviceIOSession
from isaaccapture.deviceio_trackers import TensorPushTracker
from isaaccapture.oxr import OpenXRSession
from isaaccapture.schema import (
    TRACKER_METADATA_TENSOR_IDENTIFIER,
    BarycentricBinding,
    HandJoint,
    HandJoints,
    HandSkeletonRef,
    LBS,
    MeshTactileLayout,
    MeshTaxel,
    RectangleFootprint,
    SomaLod,
    TactileDataArray,
    TactileLayoutMetadata,
    TactileMetadata,
    tracker_metadata_collection_id,
)
from isaaccapture.tactile import soma_hand_asset_ref

from . import hand_model
from .common import add_binding_modes, parse_binding_args
from .fingertips import MID_PADS
from .hand_model import hand_poses

logger = logging.getLogger("isaaccapture.examples.tactile.feeder")

TIPS = (
    HandJoint.THUMB_TIP,
    HandJoint.INDEX_TIP,
    HandJoint.MIDDLE_TIP,
    HandJoint.RING_TIP,
    HandJoint.LITTLE_TIP,
)
TAXEL_COUNT = 4 * len(TIPS)


def mock_hand_metadata(side: str) -> TactileMetadata:
    poses = hand_poses(side, 0.0)
    joint_ids = [HandJoint(i) for i in range(len(poses))]
    segments = np.array([(*p, *q) for p, q in poses], np.float32)
    taxels = []
    indices = np.zeros((TAXEL_COUNT, 4), np.uint32)
    weights = np.zeros((TAXEL_COUNT, 4), np.float32)
    weights[:, 0] = 1
    # In the tip frame +Z points toward the wrist and -Y out of the pad.
    pad_rotation = hand_model.quat_axis_angle((1, 0, 0), math.pi / 2)
    for tip in TIPS:
        row = joint_ids.index(tip)
        position, orientation = poses[row]
        rotation = hand_model.quat_mul(orientation, pad_rotation)
        for z in (0.008, 0.012):
            for x in (-0.002, 0.002):
                offset = hand_model.quat_rotate(
                    orientation, (x, -hand_model.radius(row), z)
                )
                indices[len(taxels), 0] = row
                taxels.append((*hand_model.add(position, offset), *rotation))
    return TactileMetadata(
        geometry_mapping=LBS(
            segments, np.asarray(taxels, np.float32), indices, weights
        ),
        segment_source=HandSkeletonRef(joint_ids),
    )


def mock_soma_metadata(side: str) -> TactileLayoutMetadata:
    asset = soma_hand_asset_ref(side, lod=SomaLod.MID)
    if asset.version != "v0.3.1":
        raise ValueError("The fingertip layout requires SOMA-X v0.3.1 MID")
    footprint = RectangleFootprint(0.003, 0.003)
    taxels = [
        MeshTaxel(BarycentricBinding(face, (u, v), (a, b)), footprint)
        for face, u, v, a, b in MID_PADS[side]
    ]
    return TactileLayoutMetadata(MeshTactileLayout(asset, taxels))


def mock_frame(side: str, phase: float) -> tuple[HandJoints, TactileDataArray]:
    """Hold each endpoint for 10% of a cycle so live readers can see 0 and 20 N."""
    ramp = 1 - abs(2 * (phase % 1) - 1)
    progress = min(1.0, max(0.0, (ramp - 0.1) / 0.8))
    closure = 0.5 * (1 - math.cos(math.pi * progress))
    poses = hand_poses(side, closure)
    joints = HandJoints()
    joints.positions[:], joints.orientations[:] = zip(*poses)
    joints.radii[:] = [hand_model.radius(i) for i in range(len(poses))]
    joints.is_valid[:] = True
    forces = np.zeros((TAXEL_COUNT, 3), np.float32)
    forces[:, 2] = 20 * closure
    return joints, TactileDataArray(forces)


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, bytes]:
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--rate", type=float, default=60.0, help="Frames per second")
    shared.add_argument(
        "--metadata-interval",
        type=float,
        default=1.0,
        help="Seconds between pushes of the static metadata",
    )
    shared.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Seconds to run; 0 runs until Ctrl+C",
    )
    shared.add_argument("--side", choices=("left", "right"), default="right")
    shared.add_argument(
        "--period",
        type=float,
        default=4.0,
        help="Seconds per open-close-open cycle (default: 4)",
    )
    add_binding_modes(parser, shared)
    args = parse_binding_args(parser, argv)
    for name in ("rate", "period", "metadata_interval"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if not math.isfinite(args.duration) or args.duration < 0:
        parser.error("--duration must be finite and nonnegative")
    if args.rate * args.period < 4:
        parser.error("--rate and --period must allow at least four frames per cycle")
    metadata = mock_soma_metadata if args.mode == "soma" else mock_hand_metadata
    return args, metadata(args.side).to_bytes()


def main(argv: list[str]) -> int:
    args, metadata_bytes = parse_args(argv[1:])
    logger.info(
        "Publishing %s hand and %d taxels on '%s'",
        args.side,
        TAXEL_COUNT,
        args.collection_id,
    )
    frames = 0
    last_metadata_push = -math.inf
    data_tracker = TensorPushTracker(
        args.collection_id, "tactile", args.tracker_type.DEFAULT_MAX_FLATBUFFER_SIZE
    )
    metadata_tracker = TensorPushTracker(
        tracker_metadata_collection_id(args.collection_id),
        TRACKER_METADATA_TENSOR_IDENTIFIER,
        len(metadata_bytes),
    )
    trackers = [data_tracker, metadata_tracker]
    extensions = set(DeviceIOSession.get_required_extensions(trackers))
    extensions.update(OpenXRSession.get_hand_push_extensions())
    with (
        CloudXRLauncher.launch_context(args),
        OpenXRSession("TactileFeeder", sorted(extensions)) as oxr_session,
        DeviceIOSession.run(trackers, oxr_session.get_handles()) as session,
    ):
        start = time.monotonic()
        try:
            while True:
                remaining = start + frames / args.rate - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                t = time.monotonic() - start
                if args.duration and t >= args.duration:
                    break
                session.update()
                joints, forces = mock_frame(args.side, t / args.period)
                oxr_session.push_hand(args.side, joints)
                if t - last_metadata_push >= args.metadata_interval:
                    metadata_tracker.push(session, metadata_bytes)
                    last_metadata_push = t
                data_tracker.push(session, forces.to_bytes())
                frames += 1
                if frames % max(1, int(args.rate * 5)) == 0:
                    logger.info("Published %d frames", frames)
        except KeyboardInterrupt:
            pass

    logger.info("Published %d frames in total", frames)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
