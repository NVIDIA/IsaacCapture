# SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import subprocess
import sys

import numpy as np
import pytest


def synthetic_layout(hand):
    # Wrist is identity; fingers have a 90-degree legacy local correction.
    c = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    root = np.eye(3) if hand == "left" else np.diag([-1.0, -1.0, 1.0])
    corrections = np.repeat(c[None], 21, axis=0)
    corrections[0] = root.T
    segments = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (21, 1))
    # q(root * c) is +90 degrees for left and -90 degrees for right.
    segments[1:, 5] = (1 if hand == "left" else -1) * np.sqrt(0.5)
    segments[1:, 6] = np.sqrt(0.5)
    taxels = np.tile([0.01, 0.02, 0.03, 0.0, 0.0, 0.0, 1.0], (746, 1))
    return {
        "version": 1,
        "hand": hand,
        "root_frame": "OpenXR wrist",
        "joint_ids": [
            1,
            2,
            3,
            4,
            5,
            7,
            8,
            9,
            10,
            12,
            13,
            14,
            15,
            17,
            18,
            19,
            20,
            22,
            23,
            24,
            25,
        ],
        "segment_bind_poses": segments.tolist(),
        "taxel_bind_poses": taxels.tolist(),
        "joint_corrections": corrections.tolist(),
        "indices": np.zeros((746, 4), dtype=int).tolist(),
        "weights": np.tile([1.0, 0.0, 0.0, 0.0], (746, 1)).tolist(),
    }


@pytest.mark.parametrize("hand", ["left", "right"])
def test_segment_axes_match_handtracker_and_preserve_taxels(exporter, hand):
    layout = synthetic_layout(hand)
    original = copy.deepcopy(layout)
    metadata = exporter.convert_layout(layout)
    poses = np.asarray(metadata.geometry_mapping.segment_bind_poses)
    assert np.allclose(poses[0], [0, 0, 0, 0, 0, 0, 1])
    assert np.allclose(np.abs(poses[5:, 4]), 1)
    assert np.allclose(poses[5:, [3, 5, 6]], 0)
    # At neutral bind, the corrected thumb +X is handed +/-Y; +Z stays proximal.
    for pose in poses[1:5]:
        axes = exporter.matrix(pose[3:])
        assert np.allclose(axes[:, 0], [0, -1 if hand == "left" else 1, 0], atol=1e-6)
        assert np.allclose(axes[:, 2], [0, 0, -1], atol=1e-6)
    assert np.allclose(
        metadata.geometry_mapping.taxel_bind_poses, layout["taxel_bind_poses"]
    )
    assert layout == original


@pytest.mark.parametrize("field", ["weights", "indices", "segment_bind_poses", "hand"])
def test_bad_layout_rejected(exporter, field):
    layout = synthetic_layout("left")
    if field == "hand":
        layout[field] = "unknown"
    elif field == "weights":
        layout[field][0] = [0, 0, 0, 0]
    elif field == "indices":
        layout[field][0][3] = 21
    else:
        layout[field][0][0] = 0.1
    with pytest.raises(ValueError):
        exporter.convert_layout(layout)


def test_export_requires_explicit_units_and_estimate_acceptance(exporter, tmp_path):
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps(synthetic_layout("right")))
    output = tmp_path / "config"
    command = [
        sys.executable,
        exporter.__file__,
        str(layout),
        "--output",
        str(output),
        "--device-token",
        "test-token",
        "--calibration-id",
        "synthetic",
    ]
    assert subprocess.run(command, capture_output=True, check=False).returncode != 0
    scale = ["--newtons-per-lsb", "0.00980665"]
    assert (
        subprocess.run(command + scale, capture_output=True, check=False).returncode
        != 0
    )
    command += ["--allow-estimated-layout", "--allow-unverified-calibration"]
    underflow = subprocess.run(
        command + ["--newtons-per-lsb", "1e-100"], capture_output=True, check=False
    )
    assert underflow.returncode != 0
    assert b"finite positive float32 force scale required" in underflow.stderr
    assert not output.exists()
    command += scale
    subprocess.run(command, check=True, capture_output=True)
    config = json.loads((output / "config.json").read_text())
    assert config["hand"] == "right"
    assert config["joint_convention"] == "omniglove-openxr-v2"
    assert config["newtons_per_lsb"] == 0.00980665
    assert config["allow_unverified_calibration"]
    assert (output / config["metadata_file"]).read_bytes() == exporter.convert_layout(
        synthetic_layout("right")
    ).to_bytes()
    assert subprocess.run(command, capture_output=True, check=False).returncode != 0


@pytest.mark.parametrize("hand", ["left", "right"])
@pytest.mark.parametrize("bend", [0.3, 1.1])
def test_thumb_skinning_preserves_contact_position_and_normal(exporter, hand, bend):
    layout = synthetic_layout(hand)
    neutral = exporter.convert_layout(layout).geometry_mapping
    root = np.eye(3) if hand == "left" else np.diag([-1.0, -1.0, 1.0])
    # SDK thumb flexes around local Y; the contact frame follows that flexion.
    flex = np.array(
        [[np.cos(bend), 0, np.sin(bend)], [0, 1, 0], [-np.sin(bend), 0, np.cos(bend)]]
    )
    for i in range(1, 5):
        correction = np.asarray(layout["joint_corrections"][i])
        layout["segment_bind_poses"][i][3:] = exporter.quaternion(
            root @ flex @ correction
        ).tolist()
    bent = exporter.convert_layout(layout).geometry_mapping
    for i in range(1, 5):
        bind = exporter.matrix(np.asarray(neutral.segment_bind_poses[i])[3:])
        current = exporter.matrix(np.asarray(bent.segment_bind_poses[i])[3:])
        skinning = current @ bind.T
        expected = root @ flex @ root.T
        assert np.allclose(
            skinning @ [0.01, 0.02, 0.03], expected @ [0.01, 0.02, 0.03], atol=1e-6
        )
        assert np.allclose(skinning @ [0, 0, 1], expected @ [0, 0, 1], atol=1e-6)
