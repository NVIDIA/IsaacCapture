# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Collection vs packaging layouts, optional declarations, and explicit-null metadata."""

from __future__ import annotations

import numpy as np
import pytest
from data_quality_toolkit.human1m.types import ShardConfig
from data_quality_toolkit.human1m.writer import UsageError, begin_shard
from support import (
    EXTR_FRAME,
    FPS,
    VIEW_IDS,
    VIEWS,
    add_episode,
    calibration,
    close,
    make_world,
    metadata,
    read_shard,
    values,
)

N = 4


def test_packaging_uses_vendor_id_not_task_diversity(tmp_path):
    world = make_world(tmp_path, layout="packaging", vendor_id="vendor-7")
    meta = metadata("ep-1")
    del meta["task_diversity_id"]
    ep = add_episode(world, "ep-1", N, meta=meta)
    path = close(world, ep)
    assert path is not None, world.findings
    files = read_shard(path)
    assert files.info["delivery_layout"] == "packaging"
    assert files.episodes.column("vendor_id").to_pylist() == ["vendor-7"]
    assert "task_diversity_id" not in files.episodes.column_names


def test_collection_requires_task_diversity_id(tmp_path):
    world = make_world(tmp_path)
    meta = metadata("ep-1")
    del meta["task_diversity_id"]
    result = world.shard.begin_episode(meta, calibration())
    assert result is None
    assert "episode.metadata" in world.rules()
    assert {f.effect for f in world.of(code="episode.metadata")} == {"input_rejected"}
    meta["task_diversity_id"] = "td-1"
    result = world.shard.begin_episode(meta, calibration())
    assert result is not None  # nothing was consumed


def test_packaging_without_vendor_id_is_rejected(tmp_path):
    findings = []
    config = ShardConfig("packaging", FPS, VIEWS)
    with pytest.raises(UsageError, match="vendor_id"):
        begin_shard(tmp_path / "s", config, on_validation=findings.append)
    assert findings == []
    assert not (tmp_path / "s").exists() and not (tmp_path / "s.partial").exists()


def test_collection_with_vendor_id_is_rejected(tmp_path):
    findings = []
    config = ShardConfig("collection", FPS, VIEWS, vendor_id="v")
    with pytest.raises(UsageError, match="vendor_id"):
        begin_shard(tmp_path / "s", config, on_validation=findings.append)
    assert findings == [] and not (tmp_path / "s").exists()


def test_undeclared_optional_features_are_absent(tmp_path):
    world = make_world(tmp_path)
    files = read_shard(close(world, add_episode(world, "ep-1", N)))
    names = set(files.info["features"])
    assert not [n for n in names if n.startswith("camera_extrinsics/") or n.startswith("camera_intrinsics/")]
    assert not [n for n in files.data.column_names if n.startswith("camera_")]
    assert files.subtasks.column_names == [
        "subtask_index", "episode_index", "timestamp_start", "timestamp_end", "source_id", "subtask"
    ]  # fmt: skip
    assert files.subtasks.num_rows == 0


def test_declared_per_frame_feature_must_be_written(tmp_path):
    world = make_world(tmp_path, calibration_features={EXTR_FRAME: {"per_frame": True, "dtype": "float64"}})
    ep = world.shard.begin_episode(metadata("ep-1"), calibration())
    frame = ep.begin_frame(0, 0.0)
    for name, value in values(0).items():
        frame.write(name, value)
    result = frame.end()
    assert result is False  # refused: the frame stays open
    assert "observation.missing" in world.rules()
    assert [f.effect for f in world.of(code="observation.missing")] == ["input_rejected"]
    accepted = frame.write(EXTR_FRAME, np.eye(4))
    assert accepted is True
    result = frame.end()
    assert result is True


def test_undeclared_per_frame_feature_is_unknown(tmp_path):
    world = make_world(tmp_path)
    ep = world.shard.begin_episode(metadata("ep-1"), calibration())
    frame = ep.begin_frame(0, 0.0)
    with pytest.raises(UsageError):
        frame.write(EXTR_FRAME, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert world.rules(None) == []


def test_explicit_null_metadata_warns_and_is_preserved(tmp_path):
    world = make_world(tmp_path)
    meta = metadata("ep-1", rig_id=None, country=None, task=None, environment=None, scene=None)
    cal = calibration()
    cal["views"][VIEW_IDS[0]] = None
    cal["extrinsics"]["T_main_wrist_right"] = None
    ep = add_episode(world, "ep-1", N, meta=meta, cal=cal)
    path = close(world, ep)
    assert path is not None
    assert {f.effect for f in world.findings} == {"continues"}
    assert {(f.episode_index, f.episode_id) for f in world.findings} == {(0, "ep-1")}
    warnings = {f.code for f in world.findings if f.severity == "warning"}
    assert warnings == {
        "backfill.rig_id", "backfill.country", "backfill.task", "backfill.environment", "backfill.scene",
        "backfill.calibration", "backfill.extrinsics",
    }  # fmt: skip
    assert world.rules() == []
    files = read_shard(path)
    eps = files.episodes
    assert eps.column("rig_id").to_pylist() == [None]
    assert eps.column("country").to_pylist() == [None]
    assert eps.column("tasks").to_pylist() == [[]]
    assert eps.column("camera_model/main").to_pylist() == [None]
    assert eps.column("camera_intrinsics/main").to_pylist() == [None]
    assert eps.column("camera_model/wrist_left").to_pylist() == ["pinhole"]
    assert eps.column("camera_extrinsics/T_main_wrist_right").to_pylist() == [None]
    assert set(files.data.column("task_index").to_pylist()) == {-1}
    assert set(files.data.column("environment_index").to_pylist()) == {-1}
    assert files.tasks.num_rows == 0


def test_missing_key_is_an_error_not_a_backfill(tmp_path):
    world = make_world(tmp_path)
    meta = metadata("ep-1")
    del meta["rig_id"]
    result = world.shard.begin_episode(meta, calibration())
    assert result is None
    assert world.rules() == ["episode.metadata"]
    assert [f.effect for f in world.of(code="episode.metadata")] == ["input_rejected"]


@pytest.mark.parametrize(
    "override",
    [
        {"country": "us"},
        {"country": "USA"},
        {"capture_privacy": "secret"},
        {"environment": "Apartment kitchen"},
        {"scene_id": ""},
    ],
)
def test_malformed_metadata_is_rejected(tmp_path, override):
    world = make_world(tmp_path)
    result = world.shard.begin_episode(metadata("ep-1", **override), calibration())
    assert result is None
    assert world.rules() == ["episode.metadata"]
    assert [f.effect for f in world.of(code="episode.metadata")] == ["input_rejected"]
    result = world.shard.begin_episode(metadata("ep-1"), calibration())
    assert result is not None  # nothing was consumed
