# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An episode may declare the camera pose unavailable: nulls on disk, masked reads, refused writes, and the checks
that need the pose reported once as skipped instead of judged on missing data."""

from __future__ import annotations

import numpy as np
import pytest
from data_quality_toolkit.human1m import reader, schema
from data_quality_toolkit.human1m.writer import UsageError
from support import calibration, metadata, read_shard
from vsupport import CLEAN, LEVELS, begin, finish, only, open_world, pose, put_videos, write_rows

CAMERA = ("observation.state.camera_position", "observation.state.camera_rotation")


def _fields(i):
    return {k: v for k, v in pose(i).items() if k not in CAMERA}


def _episode(world, episode_id="ep-1", unavailable=CAMERA):
    episode = world.shard.begin_episode(metadata(episode_id), calibration(), unavailable_fields=unavailable)
    write_rows(episode, CLEAN, fields=_fields)
    put_videos(episode, CLEAN)
    return episode


@pytest.mark.parametrize("level", [*LEVELS, "none"])
def test_declared_camera_pose_skips_its_checks_once_and_raises_no_false_findings(tmp_path, level):
    world = open_world(tmp_path, level)
    path = finish(world, _episode(world))
    assert path is not None, world.rules(None)
    assert world.blocked() == []
    assert only(world, "tracking.freeze") == [] and only(world, "tracking.flat_pose") == []
    skipped = [(f.expected, f.source_id, f.severity, f.field) for f in only(world, "validation.skipped")]
    camera_skips = sorted(s for s in skipped if s[1] == "camera")
    if level in ("none", "integrity"):
        assert camera_skips == []  # the checks are not enabled at this level, so nothing is skipped
    else:
        assert camera_skips == [
            ("tracking.flat_pose", "camera", "info", CAMERA[0]),
            ("tracking.freeze", "camera", "info", CAMERA[0]),
        ]


@pytest.mark.parametrize("level", LEVELS)
def test_one_declared_camera_field_names_the_first_declared_field(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=[CAMERA[1]])
    write_rows(episode, CLEAN, fields=lambda i: {k: v for k, v in pose(i).items() if k != CAMERA[1]})
    put_videos(episode, CLEAN)
    assert finish(world, episode) is not None
    fields = {f.field for f in only(world, "validation.skipped") if f.source_id == "camera"}
    assert fields == ({CAMERA[1]} if level != "integrity" else set())


def test_writing_a_declared_camera_field_is_refused(tmp_path):
    world = open_world(tmp_path, "capture")
    episode = world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=CAMERA)
    frame = episode.begin_frame(0, 0.0)
    for name in CAMERA:
        with pytest.raises(UsageError, match="declared unavailable"):
            frame.write(name, pose(0)[name])


def test_the_rows_round_trip_with_null_camera_columns_and_masked_reads(tmp_path):
    world = open_world(tmp_path, "capture")
    other = begin(world, "ep-plain")
    write_rows(other, CLEAN)
    put_videos(other, CLEAN)
    other.end_episode()
    path = finish(world, _episode(world, "ep-nocam"))
    assert path is not None, world.rules(None)
    files = read_shard(path)
    assert files.episodes.column(schema.UNAVAILABLE_COLUMN).to_pylist() == [[], sorted(CAMERA)]
    for name in CAMERA:
        column = files.data.column(name)
        assert [column[i].as_py() is None for i in range(CLEAN)] == [False] * CLEAN
        assert [column[i].as_py() is None for i in range(CLEAN, 2 * CLEAN)] == [True] * CLEAN
    with reader.open_shard(path) as shard:
        refs = {r.episode_id: r for r in shard.episodes()}
        with shard.open_episode(refs["ep-nocam"]) as episode:
            assert episode.unavailable == set(CAMERA)
            rows = episode.read()
        for name in CAMERA:
            assert isinstance(rows[name], np.ma.MaskedArray) and np.ma.getmaskarray(rows[name]).all()
        assert not np.ma.getmaskarray(rows["observation.state.hand_left_cam"]).any()
        with shard.open_episode(refs["ep-plain"]) as episode:
            rows = episode.read()
        assert not any(np.ma.getmaskarray(rows[name]).any() for name in CAMERA)
