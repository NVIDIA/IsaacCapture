# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A published two-episode shard, re-read with json, pyarrow and OpenCV only."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from support import (
    EXTR_FRAME,
    FPS,
    HEIGHT,
    SUPPLIED,
    VIEW_IDS,
    WIDTH,
    add_episode,
    assert_view_frames,
    close,
    make_world,
    metadata,
    read_shard,
    timestamps,
    values,
)

N1, N2 = 6, 8
STAMPS2 = timestamps(N2)
DECLARED = {
    EXTR_FRAME: {"per_frame": True, "dtype": "float64", "names": None},
    "camera_intrinsics/main": {"shape": [4], "dtype": "float64", "names": None},
}


@pytest.fixture(scope="module")
def shard(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("published")
    world = make_world(tmp, calibration_features=DECLARED)
    ep1 = add_episode(world, "ep-1", N1, extra=(EXTR_FRAME,))
    ep1.end_episode()
    ep2 = add_episode(
        world,
        "ep-2",
        N2,
        extra=(EXTR_FRAME,),
        meta=metadata("ep-2", task="Load the dishwasher"),
        subtasks=[("reach", 0.0, STAMPS2[4]), ("place", STAMPS2[4], STAMPS2[-1] + 0.01)],
    )
    path = close(world, ep2)
    assert path is not None, world.findings
    return world, path, read_shard(path)


def test_published_layout_and_no_findings(shard):
    world, path, files = shard
    assert path == world.destination
    assert not world.destination.with_name("shard.partial").exists()
    assert world.findings == []
    for view in VIEW_IDS:
        for idx in (0, 1):
            assert files.video(view, idx).is_file()


def test_info_json(shard):
    info = shard[2].info
    assert (info["codebase_version"], info["data_format_version"]) == ("v3.0", "v1.7.1")
    assert info["total_episodes"] == 2
    assert info["total_frames"] == N1 + N2
    assert info["total_tasks"] == 2
    assert info["total_videos"] == 6
    assert info["fps"] == FPS
    assert info["delivery_layout"] == "collection"
    feats = info["features"]
    for view in VIEW_IDS:
        assert feats[view]["dtype"] == "video"
        assert feats[view]["shape"] == [HEIGHT, WIDTH, 3]
        assert feats[view]["info"]["video.fps"] == FPS
        assert feats[view]["info"]["video.codec"] == "h264"
    shapes = {
        "observation.state.camera_position": ("float32", [3]),
        "observation.state.camera_rotation": ("float32", [4]),
        "observation.state.hand_left_cam": ("float32", [63]),
        "observation.state.hand_right_cam_rotation": ("float32", [84]),
        "left_hand_mask": ("int64", [1]),
        "right_hand_confidence": ("float32", [1]),
        "index": ("int64", [1]),
        "timestamp": ("float32", [1]),
        "scene_id": ("string", [1]),
        EXTR_FRAME: ("float64", [16]),
        "camera_intrinsics/main": ("float64", [4]),
    }
    for name, (dtype, shape) in shapes.items():
        assert (feats[name]["dtype"], feats[name]["shape"]) == (dtype, shape), name


def test_data_table_columns(shard):
    data = shard[2].data
    assert data.num_rows == N1 + N2
    assert data.column("index").to_pylist() == list(range(N1 + N2))
    assert data.column("episode_index").to_pylist() == [0] * N1 + [1] * N2
    assert data.column("frame_index").to_pylist() == list(range(N1)) + list(range(N2))
    expected = np.array(timestamps(N1) + STAMPS2, dtype=np.float32)
    assert np.array_equal(np.array(data.column("timestamp").to_pylist(), dtype=np.float32), expected)
    assert data.schema.field("timestamp").type == pa.float32()
    assert data.schema.field("scene_id").type == pa.large_string()
    assert data.schema.field("collector_id").type == pa.large_string()
    assert data.column("task_index").to_pylist() == [0] * N1 + [1] * N2
    assert set(data.column("environment_index").to_pylist()) == {0}
    assert set(data.column("scene_index").to_pylist()) == {0}
    assert set(data.column("scene_id").to_pylist()) == {"scene-1"}
    assert set(data.column("collector_id").to_pylist()) == {"collector-1"}


def test_subtask_index_per_frame(shard):
    sub = shard[2].data.column("subtask_index").to_pylist()
    assert sub[:N1] == [-1] * N1
    assert sub[N1:] == [0, 0, 0, 0, 1, 1, 1, 1]


def test_observation_values_round_trip(shard):
    data = shard[2].data
    for row, (episode_start, i) in enumerate([(0, k) for k in range(N1)] + [(N1, k) for k in range(N2)]):
        expected = values(i, (EXTR_FRAME,))
        for name in SUPPLIED:
            got = np.array(data.column(name)[row].as_py(), dtype=np.float64).reshape(np.shape(expected[name]))
            assert np.allclose(got, expected[name], atol=1e-6), (name, row)
        assert episode_start in (0, N1)


def test_per_frame_extrinsics_row_major(shard):
    column = shard[2].data.column(EXTR_FRAME).to_pylist()
    assert len(column[0]) == 16
    for row, i in enumerate(list(range(N1)) + list(range(N2))):
        flat = column[row]
        assert flat[0:3] == [0.0, -1.0, 0.0] and flat[4:7] == [1.0, 0.0, 0.0]
        assert (flat[3], flat[7], flat[11]) == pytest.approx((0.1 * i, 0.2, 0.3))
        assert flat[12:] == [0.0, 0.0, 0.0, 1.0]


def test_camera_intrinsics_column_and_episode_columns(shard):
    files = shard[2]
    for row in files.data.column("camera_intrinsics/main").to_pylist():
        assert row == [50.0, 51.0, 32.0, 24.0]
    eps = files.episodes
    assert eps.column("camera_intrinsics/main").to_pylist() == [[50.0, 51.0, 32.0, 24.0]] * 2
    assert eps.column("camera_intrinsics/wrist_left").to_pylist()[0] == [60.0, 61.0, 32.0, 24.0]
    assert eps.column("camera_model/wrist_right").to_pylist() == ["pinhole"] * 2
    assert eps.column("camera_intrinsics_parameter_names/main").to_pylist()[0] == ["fx", "fy", "cx", "cy"]


def test_episode_level_extrinsics_row_major(shard):
    flat = shard[2].episodes.column("camera_extrinsics/T_main_wrist_right").to_pylist()[0]
    assert flat == [0.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.0]
    assert (flat[3], flat[7], flat[11]) == (1.0, 2.0, 3.0)


def test_episodes_table(shard):
    eps = shard[2].episodes
    assert eps.num_rows == 2
    assert eps.column("episode_index").to_pylist() == [0, 1]
    assert eps.column("length").to_pylist() == [N1, N2]
    assert eps.column("dataset_from_index").to_pylist() == [0, N1]
    assert eps.column("dataset_to_index").to_pylist() == [N1, N1 + N2]
    assert eps.column("annotation_tier").to_pylist() == ["T1", "T1_T2"]
    assert eps.column("episode_id").to_pylist() == ["ep-1", "ep-2"]
    for name in ("episode_id", "rig_id", "country", "capture_privacy", "annotation_tier", "task_diversity_id"):
        assert eps.schema.field(name).type == pa.large_string(), name
    assert "vendor_id" not in eps.column_names
    assert eps.column("task_diversity_id").to_pylist() == ["td-1"] * 2
    assert eps.column("country").to_pylist() == ["US"] * 2
    assert eps.column("tasks").to_pylist() == [["Wipe the table"], ["Load the dishwasher"]]
    for view in VIEW_IDS:
        assert eps.column(f"videos/{view}/chunk_index").to_pylist() == [0, 0]
        assert eps.column(f"videos/{view}/file_index").to_pylist() == [0, 1]
        assert eps.column(f"videos/{view}/from_timestamp").to_pylist() == [0.0, 0.0]
        to = eps.column(f"videos/{view}/to_timestamp").to_pylist()
        assert to == pytest.approx([N1 / FPS, N2 / FPS], abs=1e-5)


def test_dictionaries(shard):
    files = shard[2]
    assert files.tasks.to_pydict() == {"task_index": [0, 1], "task": ["Wipe the table", "Load the dishwasher"]}
    assert files.environments.to_pydict() == {
        "environment_index": [0],
        "environment": ["Apartment kitchen - Household"],
    }
    assert files.scenes.to_pydict() == {"scene_index": [0], "scene": ["Kitchen A"]}
    sub = files.subtasks.to_pydict()
    assert sub["subtask_index"] == [0, 1]
    assert sub["episode_index"] == [1, 1]
    assert sub["subtask"] == ["reach", "place"]
    assert sub["source_id"] == ["annot-1", "annot-1"]
    assert sub["timestamp_start"] == [0.0, STAMPS2[4]]
    assert sub["timestamp_end"] == [STAMPS2[4], STAMPS2[-1] + 0.01]


def test_decoded_video_frames_match_patterns(shard):
    files = shard[2]
    for view in VIEW_IDS:
        assert_view_frames(files.video(view, 0), view, N1)
        assert_view_frames(files.video(view, 1), view, N2)
