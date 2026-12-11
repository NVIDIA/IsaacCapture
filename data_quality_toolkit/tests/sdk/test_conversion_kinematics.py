# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The URDF reader, forward kinematics and robot profile validation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import yaml
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.conversion.kinematics import Urdf, axis_rotation, forward, forward_batch, rpy_matrix
from data_quality_toolkit.sdk.conversion.robot import load_robot_profile
from joint_world import arm_names, hand_names, profile_dict, urdf_text, write_robot

PLANAR = """<robot name="p"><link name="base"/>
<joint name="j1" type="revolute"><parent link="base"/><child link="a"/><axis xyz="0 0 1"/>
  <limit lower="-1.5" upper="2.0"/></joint>
<joint name="j2" type="revolute"><parent link="a"/><child link="b"/>
  <origin xyz="1 0 0"/><axis xyz="0 0 1"/></joint>
<joint name="tip" type="fixed"><parent link="b"/><child link="tool"/><origin xyz="1 0 0"/></joint>
</robot>"""


def planar(tmp_path, text=PLANAR):
    """Load a URDF from text."""
    path = tmp_path / "m.urdf"
    path.write_text(text)
    return Urdf.load(path)


def test_planar_forward_kinematics_matches_hand_computation(tmp_path):
    """Two unit links about Z: (90, 0) reaches (0, 2); (90, -90) reaches (1, 1) with identity rotation."""
    chain = planar(tmp_path).chain("base", "tool")
    pose = forward(chain, {"j1": math.pi / 2, "j2": 0.0})
    assert pose[:3, 3] == pytest.approx([0, 2, 0], abs=1e-12)
    assert pose[:3, :3] == pytest.approx(axis_rotation(np.array([0, 0, 1.0]), math.pi / 2))
    pose = forward(chain, {"j1": math.pi / 2, "j2": -math.pi / 2})
    assert pose[:3, 3] == pytest.approx([1, 1, 0], abs=1e-12)
    assert pose[:3, :3] == pytest.approx(np.eye(3), abs=1e-12)


def test_absent_joint_is_at_zero_and_batch_matches_single(tmp_path):
    """A joint missing from the angles is at 0; forward_batch agrees with forward row by row."""
    chain = planar(tmp_path).chain("base", "tool")
    assert forward(chain, {})[:3, 3] == pytest.approx([2, 0, 0])
    q = np.array([[0.3, -0.2], [1.0, 0.5]])
    batch = forward_batch(chain, ["j1", "j2"], q)
    for row in range(2):
        assert batch[row] == pytest.approx(forward(chain, {"j1": q[row, 0], "j2": q[row, 1]}))


def test_limits_kind_and_movable(tmp_path):
    """Limits are read when given and None otherwise; a fixed joint does not move."""
    urdf = planar(tmp_path)
    assert (urdf.joints["j1"].lower, urdf.joints["j1"].upper) == (-1.5, 2.0)
    assert (urdf.joints["j2"].lower, urdf.joints["j2"].upper) == (None, None)
    assert urdf.joints["j1"].movable and not urdf.joints["tip"].movable


def test_rpy_prismatic_and_continuous_joints(tmp_path):
    """A fixed rpy origin rotates its child; prismatic slides along its axis; continuous rotates."""
    text = """<robot name="r"><link name="base"/>
    <joint name="f" type="fixed"><parent link="base"/><child link="a"/>
    <origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/></joint>
    <joint name="p" type="prismatic"><parent link="a"/><child link="b"/><axis xyz="1 0 0"/></joint>
    <joint name="c" type="continuous"><parent link="b"/><child link="tool"/><axis xyz="0 0 2"/></joint></robot>"""
    chain = planar(tmp_path, text).chain("base", "tool")
    pose = forward(chain, {"p": 0.5, "c": math.pi})
    # The prismatic axis is the child's X, which points along parent +Y after the 90 degree turn.
    assert pose[:3, 3] == pytest.approx([1.0, 0.5, 0.0], abs=1e-12)
    assert pose[:3, :3] == pytest.approx(rpy_matrix(0, 0, math.pi / 2 + math.pi), abs=1e-12)


def test_rpy_matrix_order_is_rz_ry_rx():
    """``Rz @ Ry @ Rx``: roll 90 then yaw 90 sends +Y to +Z and +X to +Y."""
    r = rpy_matrix(math.pi / 2, 0, math.pi / 2)
    assert r @ np.array([0, 1.0, 0]) == pytest.approx([0, 0, 1], abs=1e-12)
    assert r @ np.array([1.0, 0, 0]) == pytest.approx([0, 1, 0], abs=1e-12)


def test_chain_errors_and_bad_files(tmp_path):
    """A tool outside the base, an unreadable file and a malformed joint are validation errors."""
    urdf = planar(tmp_path)
    with pytest.raises(sdk.ValidationError, match="not below"):
        urdf.chain("a", "base")
    with pytest.raises(sdk.ValidationError, match="cannot be read"):
        Urdf.load(tmp_path / "missing.urdf")
    with pytest.raises(sdk.ValidationError, match="cannot be read"):
        planar(tmp_path, "<robot>")
    with pytest.raises(sdk.ValidationError, match="malformed"):
        planar(tmp_path, '<robot><joint name="x" type="fixed"><child link="b"/></joint></robot>')
    with pytest.raises(sdk.ValidationError, match="malformed"):
        planar(
            tmp_path,
            '<robot><joint name="x" type="fixed"><parent link="a"/><child link="b"/>'
            '<origin xyz="1 2"/></joint></robot>',
        )


# ---- robot profile --------------------------------------------------------------------------------


def test_valid_profile_loads(tmp_path):
    """The tiny robot profile loads with its joints, limits and a digest."""
    robot = load_robot_profile(write_robot(tmp_path))
    assert robot.profile_id == "tiny-robot" and len(robot.joint_names()) == 58
    assert robot.joint_names()[:7] == arm_names("left") and robot.joint_names()[29:36] == arm_names("right")
    limits = robot.limits()
    assert limits["left_arm_0"] == (-2.5, 2.5) and limits["right_hand_21"] == (-1.0, 1.0)
    assert robot.neutral["left_arm_1"] == 0.3 and len(robot.digest) == 12


def test_digest_covers_the_urdf(tmp_path):
    """Editing the URDF in place changes the digest."""
    path = write_robot(tmp_path)
    before = load_robot_profile(path).digest
    (tmp_path / "tiny.urdf").write_text(urdf_text(arm_upper=2.0))
    assert load_robot_profile(path).digest != before


def write_yaml(tmp_path, data):
    """Write a robot profile mapping next to a valid URDF."""
    write_robot(tmp_path)
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize(
    "key", ["id", "urdf", "base_link", "tool_frames", "arm_joints", "hand_joints", "base_from_camera"]
)
def test_missing_field_is_malformed(tmp_path, key):
    """Each required field is checked."""
    data = profile_dict()
    del data[key]
    with pytest.raises(sdk.ValidationError, match="malformed"):
        load_robot_profile(write_yaml(tmp_path, data))


def test_wrong_joint_counts(tmp_path):
    """Seven arm and twenty-two hand joints are required on both sides."""
    arm = {"left": arm_names("left")[:6], "right": arm_names("right")}
    with pytest.raises(sdk.ValidationError, match="need 7 arm and 22 hand"):
        load_robot_profile(write_yaml(tmp_path, profile_dict(arm_joints=arm)))
    hand = {"left": hand_names("left"), "right": hand_names("right")[:21]}
    with pytest.raises(sdk.ValidationError, match="right: need 7 arm and 22 hand"):
        load_robot_profile(write_yaml(tmp_path, profile_dict(hand_joints=hand)))


def test_joint_not_in_model_or_not_movable_or_duplicated(tmp_path):
    """A named joint must exist, move, and appear once."""
    arm = {"left": arm_names("left")[:6] + ["nope"], "right": arm_names("right")}
    with pytest.raises(sdk.ValidationError, match="'nope' is not a movable"):
        load_robot_profile(write_yaml(tmp_path, profile_dict(arm_joints=arm)))
    arm = {"left": arm_names("left")[:6] + ["left_tool_fixed"], "right": arm_names("right")}
    with pytest.raises(sdk.ValidationError, match="left_tool_fixed"):
        load_robot_profile(write_yaml(tmp_path, profile_dict(arm_joints=arm)))
    arm = {"left": arm_names("left")[:6] + ["left_arm_0"], "right": arm_names("right")}
    with pytest.raises(sdk.ValidationError, match="unique"):
        load_robot_profile(write_yaml(tmp_path, profile_dict(arm_joints=arm)))


def test_tool_frame_and_matrix_and_file_errors(tmp_path):
    """A tool frame outside the base, a bad extrinsic matrix, a missing URDF and a non-mapping all fail."""
    with pytest.raises(sdk.ValidationError, match="not below"):
        load_robot_profile(
            write_yaml(tmp_path, profile_dict(tool_frames={"left": "nowhere", "right": "right_tool"}))
        )
    with pytest.raises(sdk.ValidationError, match="4x4"):
        load_robot_profile(write_yaml(tmp_path, profile_dict(base_from_camera=[[1, 0], [0, 1]])))
    bad = np.eye(4)
    bad[0, 0] = float("nan")
    with pytest.raises(sdk.ValidationError, match="finite 4x4"):
        load_robot_profile(write_yaml(tmp_path, profile_dict(base_from_camera=bad.tolist())))
    with pytest.raises(sdk.ValidationError, match="cannot be read"):
        load_robot_profile(write_yaml(tmp_path, profile_dict(urdf="gone.urdf")))
    (tmp_path / "list.yaml").write_text("- 1\n- 2\n")
    with pytest.raises(sdk.ValidationError, match="mapping"):
        load_robot_profile(tmp_path / "list.yaml")
    with pytest.raises(sdk.ValidationError, match="cannot be read"):
        load_robot_profile(tmp_path / "absent.yaml")


def test_parent_cycle_is_rejected(tmp_path):
    """Two links naming each other as parents never reach the base, and are refused."""
    cyclic = """<robot name="c"><link name="base"/>
<joint name="a" type="fixed"><parent link="y"/><child link="x"/></joint>
<joint name="b" type="fixed"><parent link="x"/><child link="y"/></joint></robot>"""
    with pytest.raises(sdk.ValidationError, match="cycle"):
        planar(tmp_path, cyclic).chain("base", "x")
