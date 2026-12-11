# SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Export an external OmniGlove layout for this plugin's OpenXR joint axes."""

import argparse
import json
from pathlib import Path

import numpy as np
from isaaccapture.schema import (
    TRACKER_METADATA_MAX_SIZE,
    HandJoint,
    HandSkeletonRef,
    LBS,
    TactileMetadata,
)

JOINT_IDS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25]


def matrix(q: np.ndarray) -> np.ndarray:
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-5:
        raise ValueError("Expected unit XYZW quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def quaternion(r: np.ndarray) -> np.ndarray:
    if (
        r.shape != (3, 3)
        or not np.isfinite(r).all()
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(r), 1)
    ):
        raise ValueError("Expected a proper rotation")
    k = (
        np.array(
            [
                [
                    r[0, 0] - r[1, 1] - r[2, 2],
                    r[0, 1] + r[1, 0],
                    r[0, 2] + r[2, 0],
                    r[2, 1] - r[1, 2],
                ],
                [
                    r[0, 1] + r[1, 0],
                    r[1, 1] - r[0, 0] - r[2, 2],
                    r[1, 2] + r[2, 1],
                    r[0, 2] - r[2, 0],
                ],
                [
                    r[0, 2] + r[2, 0],
                    r[1, 2] + r[2, 1],
                    r[2, 2] - r[0, 0] - r[1, 1],
                    r[1, 0] - r[0, 1],
                ],
                [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)],
            ]
        )
        / 3
    )
    q = np.linalg.eigh(k)[1][:, -1]
    return q if q[3] >= 0 else -q


def convert_layout(layout: dict) -> TactileMetadata:
    """Keep taxel poses fixed; change segment axes to match convert_post_data()."""
    if (
        layout.get("version") != 1
        or layout.get("hand") not in ("left", "right")
        or layout.get("root_frame") != "OpenXR wrist"
        or layout.get("joint_ids") != JOINT_IDS
    ):
        raise ValueError("Unsupported external layout")
    segments = np.array(layout["segment_bind_poses"], dtype=float)
    taxels = np.asarray(layout["taxel_bind_poses"], dtype=float)
    corrections = np.asarray(layout["joint_corrections"], dtype=float)
    indices = np.asarray(layout["indices"], dtype=float)
    weights = np.asarray(layout["weights"], dtype=float)
    if (
        segments.shape != (21, 7)
        or taxels.shape != (746, 7)
        or corrections.shape != (21, 3, 3)
        or indices.shape != (746, 4)
        or weights.shape != (746, 4)
    ):
        raise ValueError("Invalid layout dimensions")
    for values in (segments, taxels, corrections, indices, weights):
        if not np.isfinite(values).all():
            raise ValueError("Layout contains non-finite values")
    if (
        (indices < 0).any()
        or (indices >= 21).any()
        or not np.equal(indices, np.floor(indices)).all()
        or (weights < 0).any()
        or not np.allclose(weights.sum(axis=1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("Invalid LBS indices or weights")
    root = np.eye(3) if layout["hand"] == "left" else np.diag([-1.0, -1.0, 1.0])
    for i, (pose, correction) in enumerate(zip(segments, corrections, strict=True)):
        quaternion(correction)
        # Match the HandTracker basis, finger half-turn and handed thumb roll.
        flip = np.eye(3) if i == 0 else np.diag([-1.0, 1.0, -1.0])
        roll = np.eye(3)
        if 1 <= i <= 4:
            angle = -np.pi / 2 if layout["hand"] == "left" else np.pi / 2
            roll = np.array(
                [
                    [np.cos(angle), -np.sin(angle), 0],
                    [np.sin(angle), np.cos(angle), 0],
                    [0, 0, 1],
                ]
            )
        pose[3:] = quaternion(matrix(pose[3:]) @ correction.T @ root.T @ flip @ roll)
    for pose in taxels:
        matrix(pose[3:])
    if not np.allclose(segments[0, :3], 0, atol=1e-6) or not np.allclose(
        matrix(segments[0, 3:]), np.eye(3), atol=1e-6
    ):
        raise ValueError("WRIST bind must be identity")
    metadata = TactileMetadata(
        LBS(
            segments.astype(np.float32),
            taxels.astype(np.float32),
            indices.astype(np.uint32),
            weights.astype(np.float32),
        ),
        HandSkeletonRef([HandJoint(j) for j in JOINT_IDS]),
    )
    if len(metadata.to_bytes()) > TRACKER_METADATA_MAX_SIZE:
        raise ValueError("Metadata exceeds runtime capacity")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "layout",
        type=Path,
        help="External version-1 layout JSON; vendor assets are not bundled",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New local configuration directory"
    )
    parser.add_argument("--device-token", required=True)
    parser.add_argument(
        "--calibration-id", required=True, help="Operator's calibration revision label"
    )
    parser.add_argument(
        "--newtons-per-lsb",
        type=float,
        required=True,
        help="Explicit physical scale; no implicit g/gf assumption",
    )
    parser.add_argument("--normal-sign", type=int, choices=(-1, 1), default=-1)
    parser.add_argument(
        "--bone-file",
        type=Path,
        help="Matching complete raw SDK BONE v4 snapshot (547 bytes)",
    )
    parser.add_argument(
        "--geometry-verified",
        action="store_true",
        help="Operator confirms geometry against the current glove",
    )
    parser.add_argument(
        "--axes-verified",
        action="store_true",
        help="Operator confirms outward normals and tangents",
    )
    parser.add_argument("--allow-estimated-layout", action="store_true")
    parser.add_argument("--allow-unverified-calibration", action="store_true")
    args = parser.parse_args()
    if (
        not args.device_token
        or not args.calibration_id
        or not np.isfinite(args.newtons_per_lsb)
        or args.newtons_per_lsb <= 0
        or args.newtons_per_lsb > float(np.finfo(np.float32).max) / 255
        or np.float32(args.newtons_per_lsb) == 0
    ):
        parser.error(
            "nonempty identity/calibration and finite positive float32 force scale required"
        )
    if (
        not (args.geometry_verified and args.axes_verified)
        and not args.allow_estimated_layout
    ):
        parser.error("unverified geometry/axes requires --allow-estimated-layout")
    if args.bone_file is None and not args.allow_unverified_calibration:
        parser.error("--bone-file or explicit --allow-unverified-calibration required")
    bone = None if args.bone_file is None else args.bone_file.read_bytes()
    if bone is not None and len(bone) != 547:
        parser.error(
            "--bone-file must contain the complete 547-byte raw BONE v4 payload"
        )
    layout = json.loads(args.layout.read_text())
    metadata = convert_layout(layout).to_bytes()
    config = {
        "version": 1,
        "hand": layout["hand"],
        "joint_convention": "omniglove-openxr-v2",
        "device_token": args.device_token,
        "calibration_id": args.calibration_id,
        "metadata_file": "metadata.bin",
        "newtons_per_lsb": args.newtons_per_lsb,
        "normal_sign": args.normal_sign,
        "geometry_verified": args.geometry_verified,
        "axes_verified": args.axes_verified,
        "allow_estimated_layout": args.allow_estimated_layout,
        "allow_unverified_calibration": args.allow_unverified_calibration,
    }
    if bone is not None:
        config["bone_file"] = "bone.bin"
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metadata.bin").write_bytes(metadata)
    if bone is not None:
        (args.output / "bone.bin").write_bytes(bone)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(args.output / "config.json")


if __name__ == "__main__":
    main()
