# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import synth
import zarr
from scipy.spatial.transform import Rotation, Slerp

import egocap_to_human1m as converter


def test_camera_pose_is_interpolated_between_bracketing_head_poses(make_take, out_dir, delivery):
    spec = synth.Spec(frames=12, track_phase=1 / 240)  # exposures fall three quarters into a tracking period
    take = make_take(spec)
    assert converter.convert(take, out_dir, metadata=delivery).ok

    group = zarr.open_group(str(take), mode="r")
    t = np.asarray(group["pico_controller"]["capture_time"][...])
    heads = np.asarray(group["pico_controller"]["head_pose"][...])
    exposures = np.asarray(group["head_camera"]["capture_time"][...])
    data = synth.read_data(out_dir / "shard-0000")
    pos = synth.column(data, "observation.state.camera_position")
    quat = synth.column(data, "observation.state.camera_rotation")
    assert pos.shape[0] == 12
    differs = 0
    for k, exposure in enumerate(exposures):
        j = int(np.searchsorted(t, exposure))
        assert t[j - 1] < exposure < t[j]
        w = (exposure - t[j - 1]) / (t[j] - t[j - 1])
        assert w == pytest.approx(0.75, abs=1e-6)
        a, b = heads[j - 1], heads[j]
        trans = (1 - w) * a[:3, 3] + w * b[:3, 3]
        rot = Slerp([0, 1], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))([w]).as_matrix()[0]
        want = np.eye(4)
        want[:3, :3], want[:3, 3] = rot, trans
        want = want @ synth.HEAD_T_CAMERA
        assert pos[k] == pytest.approx(want[:3, 3], abs=1e-5)
        assert Rotation.from_quat(quat[k]).as_matrix() == pytest.approx(want[:3, :3], abs=1e-5)
        nearest = heads[j - 1] @ synth.HEAD_T_CAMERA
        differs += int(np.abs(nearest[:3, 3] - pos[k]).max() > 1e-4)
    assert differs == 12  # not simply the previous sample


def test_hand_joints_follow_interpolated_world_poses(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, track_phase=1 / 240))
    assert converter.convert(take, out_dir, metadata=delivery).ok
    data = synth.read_data(out_dir / "shard-0000")
    stored = synth.column(data, "observation.state.hand_left_cam").reshape(12, 21, 3)
    s = 4 / 30.0
    # translation is linear in the bracketing samples; controllers and head are smooth enough to compare loosely
    slots = [0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24]
    cam = synth.head_pose(s) @ synth.HEAD_T_CAMERA
    joints = np.stack([np.linalg.inv(cam) @ synth.controller_pose(s, 0) @ synth.glove_pose(k, 0) for k in slots])
    assert stored[4] == pytest.approx(joints[:, :3, 3], abs=2e-3)
