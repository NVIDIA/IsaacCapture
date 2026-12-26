# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish mock tactile forces and the selected hand-skeleton or SOMA layout."""

import argparse
import logging
import math
import sys
import time
from collections.abc import Sequence
from functools import partial

import numpy as np

from isaaccapture.cloudxr import CloudXRLauncher
from isaaccapture.deviceio_session import DeviceIOSession
from isaaccapture.deviceio_trackers import TensorPushTracker
from isaaccapture.oxr import OpenXRSession
from isaaccapture.schema import (
    TRACKER_METADATA_MAX_SIZE,
    TRACKER_METADATA_TENSOR_IDENTIFIER,
    BarycentricBinding,
    HandJoint,
    HandSkeletonRef,
    LBS,
    MeshTactileLayout,
    MeshTaxel,
    RectangleFootprint,
    TactileDataArray,
    TactileLayoutMetadata,
    TactileMetadata,
    tracker_metadata_collection_id,
)
from isaaccapture.soma import hand_face_count
from isaaccapture.tactile import soma_hand_asset_ref

from .common import add_binding_modes, parse_binding_args

logger = logging.getLogger("isaaccapture.examples.tactile.feeder")

MIN_NUM_JOINTS = 2
MAX_NUM_JOINTS = int(HandJoint.NUM_JOINTS)
DEFAULT_NUM_JOINTS = MAX_NUM_JOINTS
DEFAULT_NUM_TAXELS = 200
# Both MID hands in SOMA-X v0.3.1 have this many faces. The feeder runs without assets.
SOMA_MID_FACE_COUNT = hand_face_count("mid")

WRIST = int(HandJoint.WRIST)
# First and distal joint of each finger, thumb to little, as XrHandJointEXT ordinals.
FINGER_FIRST_JOINTS = (
    int(HandJoint.THUMB_METACARPAL),
    int(HandJoint.INDEX_METACARPAL),
    int(HandJoint.MIDDLE_METACARPAL),
    int(HandJoint.RING_METACARPAL),
    int(HandJoint.LITTLE_METACARPAL),
)
FINGER_DISTAL_JOINTS = (
    int(HandJoint.THUMB_DISTAL),
    int(HandJoint.INDEX_DISTAL),
    int(HandJoint.MIDDLE_DISTAL),
    int(HandJoint.RING_DISTAL),
    int(HandJoint.LITTLE_DISTAL),
)


def mock_hand_metadata(joint_ids: list[HandJoint], num_taxels: int) -> TactileMetadata:
    """Build metadata for a flat hand with taxels on its distal segments."""
    num_segments = len(joint_ids)
    # LBS indices address joint_ids rows, not HandJoint ordinals.
    segment_by_joint = {int(joint): segment for segment, joint in enumerate(joint_ids)}
    positions = np.zeros((num_segments, 3), np.float32)
    positions[segment_by_joint[int(HandJoint.PALM)]] = (0.0, 0.05, 0.0)

    taxel_segments = []
    for finger, first in enumerate(FINGER_FIRST_JOINTS):
        finger_end = (
            FINGER_FIRST_JOINTS[finger + 1]
            if finger < len(FINGER_FIRST_JOINTS) - 1
            else int(HandJoint.NUM_JOINTS)
        )
        finger_joints = [
            joint for joint in range(first, finger_end) if joint in segment_by_joint
        ]
        if not finger_joints:
            continue
        for joint in finger_joints:
            positions[segment_by_joint[joint]] = (
                -0.04 + 0.02 * finger,
                0.02 + 0.025 * (joint - first),
                0.0,
            )
        joint = min(
            finger_joints, key=lambda joint: abs(joint - FINGER_DISTAL_JOINTS[finger])
        )
        taxel_segments.append(segment_by_joint[joint])

    if not taxel_segments:
        taxel_segments.append(segment_by_joint[WRIST])

    taxel_positions = np.zeros((num_taxels, 3), np.float32)
    taxel_segment_indices = np.zeros((num_taxels, 4), np.uint32)
    taxel_segment_weights = np.zeros((num_taxels, 4), np.float32)
    per_segment = math.ceil(num_taxels / len(taxel_segments))
    for taxel in range(num_taxels):
        segment_index = taxel_segments[taxel % len(taxel_segments)]
        slot = taxel // len(taxel_segments)
        taxel_positions[taxel] = positions[segment_index] + (
            0.0,
            0.02 * slot / per_segment,
            -0.005,
        )
        taxel_segment_indices[taxel] = segment_index
        taxel_segment_weights[taxel, 0] = 1.0

    segment_poses = np.column_stack(
        (positions, np.tile([0.0, 0.0, 0.0, 1.0], (num_segments, 1)))
    )
    taxel_poses = np.column_stack(
        (taxel_positions, np.tile([1.0, 0.0, 0.0, 0.0], (num_taxels, 1)))
    )
    return TactileMetadata(
        geometry_mapping=LBS(
            segment_poses, taxel_poses, taxel_segment_indices, taxel_segment_weights
        ),
        segment_source=HandSkeletonRef(joint_ids),
    )


def mock_soma_metadata(
    side: str,
    triangles: Sequence[int],
    barycentric_uv: tuple[float, float],
    tangent_coefficients: tuple[float, float],
    footprint_mm: tuple[float, float],
) -> TactileLayoutMetadata:
    """Place one rectangular taxel per triangle in force-stream order."""
    width_mm, height_mm = footprint_mm
    footprint = RectangleFootprint(width_mm / 1000, height_mm / 1000)
    taxels = []
    for index in triangles:
        if not 0 <= index < SOMA_MID_FACE_COUNT:
            raise ValueError(f"triangle {index} is outside [0, {SOMA_MID_FACE_COUNT})")
        binding = BarycentricBinding(index, barycentric_uv, tangent_coefficients)
        taxels.append(MeshTaxel(binding, footprint))
    return TactileLayoutMetadata(MeshTactileLayout(soma_hand_asset_ref(side), taxels))


def mock_forces(num_taxels: int, t: float) -> np.ndarray:
    """Generate a positive 0.5 Hz Z-force wave, phase-shifted across five taxel groups."""
    group = np.arange(num_taxels) % 5
    phase = 2.0 * math.pi * 0.5 * t - 1.2 * group
    forces = np.zeros((num_taxels, 3), np.float32)
    forces[:, 2] = 1.25 + 0.75 * np.sin(phase)
    return forces


def add_soma_arguments(soma: argparse.ArgumentParser) -> None:
    soma.add_argument(
        "--side",
        choices=("left", "right"),
        default="right",
        help="Hand side (default: right)",
    )
    placement = soma.add_mutually_exclusive_group()
    placement.add_argument(
        "--taxels",
        type=int,
        metavar="N",
        help=f"Use the first N triangles (default: {DEFAULT_NUM_TAXELS})",
    )
    placement.add_argument(
        "--triangles",
        type=int,
        nargs="+",
        metavar="INDEX",
        help="Zero-based MID triangle rows in force order, one taxel per row",
    )
    pair = partial(soma.add_argument, type=float, nargs=2)
    pair(
        "--barycentric-uv",
        metavar=("U", "V"),
        default=(1 / 3, 1 / 3),
        help="Weights of the second and third vertices (default: centroid)",
    )
    pair(
        "--tangent-coefficients",
        metavar=("A", "B"),
        default=(1.0, 0.0),
        help="Unit coefficient pair for taxel +X along AB and AC (default: 1 0)",
    )
    pair(
        "--footprint-mm",
        metavar=("WIDTH", "HEIGHT"),
        default=(4.0, 2.0),
        help="Rectangle dimensions along taxel +X and +Y in mm (default: 4 2)",
    )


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
    hand, soma = add_binding_modes(parser, shared)
    hand.add_argument(
        "--joints",
        type=int,
        default=DEFAULT_NUM_JOINTS,
        help=f"Number of OpenXR hand joints (default: {DEFAULT_NUM_JOINTS})",
    )
    hand.add_argument(
        "--taxels", type=int, help=f"Number of taxels (default: {DEFAULT_NUM_TAXELS})"
    )
    add_soma_arguments(soma)
    args = parse_binding_args(parser, argv)
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("--rate must be finite and positive")
    if not math.isfinite(args.metadata_interval) or args.metadata_interval <= 0:
        parser.error("--metadata-interval must be finite and positive")

    # Apply the default after argparse checks --taxels against --triangles.
    if args.mode == "soma" and args.triangles is not None:
        args.taxels = len(args.triangles)
    elif args.taxels is None:
        args.taxels = DEFAULT_NUM_TAXELS

    # A force frame can exceed its tracker limit even when the layout fits.
    header_size = len(TactileDataArray(np.empty((0, 3), np.float32)).to_bytes())
    capacity = args.tracker_type.DEFAULT_MAX_FLATBUFFER_SIZE - header_size
    max_taxels = capacity // (3 * np.dtype(np.float32).itemsize)
    if not 1 <= args.taxels <= max_taxels:
        parser.error(f"the force frame must contain between 1 and {max_taxels} taxels")

    if args.mode == "hand-skeleton":
        if not MIN_NUM_JOINTS <= args.joints <= MAX_NUM_JOINTS:
            parser.error(
                f"--joints must be between {MIN_NUM_JOINTS} and {MAX_NUM_JOINTS}"
            )
        metadata = mock_hand_metadata(
            [HandJoint(i) for i in range(args.joints)], args.taxels
        )
    else:
        try:
            metadata = mock_soma_metadata(
                args.side,
                args.triangles or range(args.taxels),
                tuple(args.barycentric_uv),
                tuple(args.tangent_coefficients),
                tuple(args.footprint_mm),
            )
        except ValueError as error:
            parser.error(str(error))

    metadata_bytes = metadata.to_bytes()
    if len(metadata_bytes) > TRACKER_METADATA_MAX_SIZE:
        parser.error(
            f"the metadata is {len(metadata_bytes)} B and "
            f"a tracker accepts at most {TRACKER_METADATA_MAX_SIZE} B"
        )
    return args, metadata_bytes


def main(argv: list[str]) -> int:
    args, metadata_bytes = parse_args(argv[1:])
    logger.info(
        "Publishing %d taxels on '%s' with %d B of static metadata",
        args.taxels,
        args.collection_id,
        len(metadata_bytes),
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
    with (
        CloudXRLauncher.launch_context(args),
        OpenXRSession(
            "TactileFeeder", DeviceIOSession.get_required_extensions(trackers)
        ) as oxr_session,
        DeviceIOSession.run(trackers, oxr_session.get_handles()) as session,
    ):
        start = time.monotonic()
        try:
            while args.duration <= 0 or time.monotonic() - start < args.duration:
                remaining = start + frames / args.rate - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                session.update()
                t = time.monotonic() - start
                if t - last_metadata_push >= args.metadata_interval:
                    metadata_tracker.push(session, metadata_bytes)
                    last_metadata_push = t
                data_tracker.push(
                    session, TactileDataArray(mock_forces(args.taxels, t)).to_bytes()
                )
                frames += 1
                if frames % max(1, int(args.rate * 5)) == 0:
                    logger.info("Published %d frames", frames)
        except KeyboardInterrupt:
            pass

    logger.info("Published %d frames in total", frames)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
