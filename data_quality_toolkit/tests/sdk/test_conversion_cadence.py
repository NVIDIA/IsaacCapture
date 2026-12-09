# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for the public converter's time grid and observed sample validity."""

import json

import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.conversion.resample import resample_poses
from joint_world import write_world


def test_native_export_uses_requested_fps(tmp_path):
    """One second of raw wrist and glove observations yields 16 rows at 15 Hz, endpoints included."""
    pq = pytest.importorskip("pyarrow.parquet")

    def raw_stream_names(streams):
        for name in tuple(streams):
            streams[name.removesuffix("_interp")] = streams.pop(name)

    episode = write_world(tmp_path, n=31, mutate=raw_stream_names)
    result = sdk.convert_episode_to_lerobot(
        episode, robot_profile=tmp_path / "robot.yaml", output_dir=tmp_path / "export", fps=15
    )
    root = result.dataset_root
    info = json.loads((root / "meta/info.json").read_text())
    path = info["data_path"].format(episode_chunk=0, episode_index=0)
    table = pq.read_table(root / path, columns=["timestamp", "frame_index"])
    assert info["fps"] == 15
    assert info["total_frames"] == result.frames == table.num_rows == 16
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(16))
    np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(16) / 15, atol=1e-6)


def test_valid_observation_survives_long_gap_and_invalid_neighbor():
    """A measured pose stays valid at its timestamp while interpolation across a dropout stays invalid."""
    times = np.array([0.0, 1.0, 1.01])
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = [0, 2, 4]
    output, valid = resample_poses(
        times, poses, np.array([False, True, True]), np.array([0.5, 1.0, 1.005]), max_gap_s=0.05
    )
    assert valid.tolist() == [False, True, True]
    np.testing.assert_allclose(output[1], poses[1])
    assert output[2, 0, 3] == pytest.approx(3.0)
