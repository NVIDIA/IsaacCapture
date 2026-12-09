# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vendored Unitree H2 Plus URDF is the upstream file and the SDK reader finds both arms and hands."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from data_quality_toolkit.sdk.conversion.kinematics import Urdf

MODEL_DIR = Path(__file__).resolve().parents[3] / "deps" / "third_party" / "unitree_h2_plus"
URDF = MODEL_DIR / "H2_Plus.urdf"


def read_urdf_bytes() -> bytes:
    """The URDF's bytes; an unfetched Git LFS pointer fails the test instead of skipping it."""
    data = URDF.read_bytes()
    assert not data.startswith(b"version https://git-lfs"), (
        "the URDF is an unfetched Git LFS pointer: git lfs pull"
    )
    return data


ARM = "shoulder_pitch shoulder_roll shoulder_yaw elbow wrist_roll wrist_pitch wrist_yaw".split()
HAND = (
    "thumb_CMC_FE thumb_CMC_AA thumb_MCP_FE thumb_MCP_AA thumb_IP index_MCP_FE index_MCP_AA index_PIP index_DIP "
    "middle_MCP_FE middle_MCP_AA middle_PIP middle_DIP ring_MCP_FE ring_MCP_AA ring_PIP ring_DIP "
    "pinky_CMC pinky_MCP_FE pinky_MCP_AA pinky_PIP pinky_DIP"
).split()


def test_urdf_is_the_upstream_file_with_its_license():
    """Size and git blob hash match the pinned upstream revision; the BSD-3-Clause text ships beside it."""
    data = read_urdf_bytes()
    assert len(data) == 103183
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert blob == "ebe912c6605124418c516d8ded40eeeb3e736ea9"
    text = (MODEL_DIR / "LICENSE").read_text()
    assert "BSD 3-Clause License" in text and "Unitree Robotics" in text and "DISCLAIMED" in text


@pytest.mark.parametrize("side", ["left", "right"])
def test_reader_finds_the_torso_to_palm_chain_and_finger_joints(side):
    """Torso to the hand root is seven arm joints plus the fixed mount; 22 limited finger joints hang below it."""
    read_urdf_bytes()
    urdf = Urdf.load(URDF)
    chain = urdf.chain("torso_link", f"{side}_hand_C_MC")
    assert [j.name if hasattr(j, "name") else j for j in chain][:7] == [f"{side}_{n}_joint" for n in ARM]
    assert len(chain) == 8
    fingers = [f"{side}_{n}" for n in HAND]
    assert all(j in urdf.joints and urdf.joints[j].lower is not None for j in fingers)
