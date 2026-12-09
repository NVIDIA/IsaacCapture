# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resampling of raw pose streams on independent clocks."""

from __future__ import annotations

import numpy as np
import pytest
from data_quality_toolkit.sdk.conversion.resample import resample_poses, uniform_grid


def pose(angle: float, x: float) -> np.ndarray:
    """A pose turned ``angle`` about Z and placed at ``x``."""
    p = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    p[:2, :2] = [[c, -s], [s, c]]
    p[0, 3] = x
    return p


def test_interpolates_translation_linearly_and_rotation_by_slerp():
    """Halfway between two samples is the half rotation and the mean position."""
    times = np.array([0.0, 1.0])
    poses = np.stack([pose(0.0, 0.0), pose(np.pi / 2, 2.0)])
    out, ok = resample_poses(times, poses, np.ones(2, bool), np.array([0.5]), 0.5 + 1.0)
    assert ok.all() and out[0] == pytest.approx(pose(np.pi / 4, 1.0))


def test_half_turn_takes_a_valid_rotation():
    """A 180 degree span interpolates without producing a non-rotation."""
    times = np.array([0.0, 1.0])
    poses = np.stack([pose(0.0, 0.0), pose(np.pi, 0.0)])
    out, ok = resample_poses(times, poses, np.ones(2, bool), np.array([0.5]), 2.0)
    rot = out[0, :3, :3]
    assert ok.all() and rot @ rot.T == pytest.approx(np.eye(3)) and np.linalg.det(rot) == pytest.approx(1.0)


def test_gaps_and_invalid_bracketing_samples_make_rows_invalid():
    """A row is invalid beyond the gap limit or when either bracketing sample is invalid."""
    times = np.array([0.0, 0.1, 1.0, 1.1])
    poses = np.stack([pose(0.0, i) for i in range(4)])
    valid = np.array([True, False, True, True])
    out, ok = resample_poses(times, poses, valid, np.array([0.05, 0.5, 1.05]), 0.2)
    assert ok.tolist() == [False, False, True]
    assert out[0] == pytest.approx(np.zeros((4, 4)))


def test_grid_stays_inside_the_overlap():
    """The grid is inclusive of both ends at the requested rate and empty for an empty overlap."""
    assert uniform_grid(1.0, 2.0, 4.0).tolist() == [1.0, 1.25, 1.5, 1.75, 2.0]
    assert uniform_grid(2.0, 1.0, 4.0).size == 0


def test_batched_nodes_are_resampled_independently():
    """A (T, nodes, 4, 4) batch keeps one validity flag per node."""
    times = np.array([0.0, 1.0])
    poses = np.stack([[pose(0.0, 0.0), pose(0.0, 0.0)], [pose(0.0, 1.0), pose(0.0, 1.0)]])
    valid = np.array([[True, True], [True, False]])
    out, ok = resample_poses(times, poses, valid, np.array([0.5]), 2.0)
    assert out.shape == (1, 2, 4, 4) and ok.tolist() == [[True, False]]


def test_read_take_aligns_raw_streams_on_independent_clocks(tmp_path):
    """Raw pico and manus streams at different rates and start times read onto one grid with no ``*_interp``."""
    import zarr
    from data_quality_toolkit.sdk.conversion.episode import read_take
    from joint_world import write_world

    src = write_world(tmp_path, n=90)
    old = zarr.open_group(str(src), mode="r")
    root = zarr.open_group(str(tmp_path / "raw"), mode="w", zarr_format=3)
    pico, manus = root.create_group("pico_controller"), root.create_group("manus_glove")
    t = np.asarray(old["pico_controller/capture_time"][:])
    pico.create_array("capture_time", data=t)
    manus.create_array("capture_time", data=t[::2] + 0.004)
    pico.create_array("head_pose", data=old["pico_controller/head_pose_interp"][:])
    for side in ("left", "right"):
        pico.create_array(f"{side}_pose", data=old[f"pico_controller/{side}_pose_interp"][:])
        manus.create_array(f"{side}_hand_pose", data=old[f"manus_glove/{side}_hand_pose_interp"][::2])
    take = read_take(tmp_path / "raw", fps=30.0)
    assert take.times[0] == pytest.approx(t[0] + 0.004)
    assert take.times.shape[0] == take.head.shape[0] == take.skeleton["left"].shape[0]
    assert take.tracked["left"].all() and take.skeleton_valid["right"].all()
    assert take.controller["left"][0] == pytest.approx(
        np.asarray(old["pico_controller/left_pose_interp"][0]), abs=5e-3
    )
