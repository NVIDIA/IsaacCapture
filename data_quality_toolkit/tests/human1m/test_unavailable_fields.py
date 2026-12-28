# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-episode ``unavailable_fields``: omission stored as nulls, refusals, and the persisted availability."""

from __future__ import annotations

import numpy as np
import pytest
from data_quality_toolkit.human1m import schema
from data_quality_toolkit.human1m.writer import UsageError
from support import (
    calibration,
    close,
    encode_episode_videos,
    make_world,
    metadata,
    read_shard,
    timestamps,
    values,
)

COUNT = 4
LEFT_CONF, RIGHT_CONF = "left_hand_confidence", "right_hand_confidence"
LEFT_MASK, RIGHT_MASK = "left_hand_mask", "right_hand_mask"
ALL_OMITTABLE = (LEFT_MASK, RIGHT_MASK, LEFT_CONF, RIGHT_CONF)


def run_episode(world, episode_id, unavailable=(), overrides=None, count=COUNT):
    """Write ``count`` frames omitting ``unavailable`` (``overrides`` replace values) and add videos."""
    episode = world.shard.begin_episode(metadata(episode_id), calibration(), unavailable_fields=unavailable)
    stamps = timestamps(count)
    for i in range(count):
        with episode.begin_frame(i, stamps[i]) as frame:
            row = {**values(i), **(overrides(i) if overrides else {})}
            for name, value in row.items():
                if name not in unavailable:
                    written = frame.write(name, value)
                    assert written is True
    encode_episode_videos(episode, count)
    return episode


def publish(world, *episodes):
    path = close(world, *episodes)
    assert path is not None, world.rules(None)
    assert [f.code for f in world.findings if f.severity != "info"] == []  # info findings are not problems
    return read_shard(path)


def publish_after_refusal(world, episode):
    """Like ``publish`` but tolerating the input-rejected findings the test provoked."""
    path = close(world, episode)
    assert path is not None and world.blocked() == []
    return read_shard(path)


def nulls(files, name, rows):
    column = files.data.column(name)
    return [column[i].as_py() is None for i in rows]


def test_mixed_availability_in_one_shard_publishes_clean(tmp_path):
    world = make_world(tmp_path)
    partial = run_episode(world, "ep-1", (LEFT_CONF, RIGHT_MASK))
    partial.end_episode()
    files = publish(world, run_episode(world, "ep-2"))
    assert files.info[schema.EXTENSION_KEY] == {schema.UNAVAILABLE_COLUMN: schema.UNAVAILABLE_FIELDS_VERSION}
    assert files.episodes.column(schema.UNAVAILABLE_COLUMN).to_pylist() == [[LEFT_CONF, RIGHT_MASK], []]
    first, second = range(COUNT), range(COUNT, 2 * COUNT)
    assert nulls(files, LEFT_CONF, first) == [True] * COUNT
    assert nulls(files, RIGHT_MASK, first) == [True] * COUNT
    assert nulls(files, LEFT_CONF, second) == [False] * COUNT
    assert nulls(files, RIGHT_MASK, second) == [False] * COUNT
    for kept in (LEFT_MASK, RIGHT_CONF):
        assert files.data.column(kept).null_count == 0
    assert files.data.column(LEFT_CONF)[COUNT].as_py() == pytest.approx(0.9)
    assert world.blocked() == []


@pytest.mark.parametrize("name", ALL_OMITTABLE)
def test_one_sided_absence_publishes_clean(tmp_path, name):
    world = make_world(tmp_path)
    files = publish(world, run_episode(world, "ep-1", (name,)))
    assert files.episodes.column(schema.UNAVAILABLE_COLUMN).to_pylist() == [[name]]
    for column in ALL_OMITTABLE:
        assert files.data.column(column).null_count == (COUNT if column == name else 0)


def test_all_four_fields_unavailable_keeps_real_geometry(tmp_path):
    world = make_world(tmp_path)
    files = publish(world, run_episode(world, "ep-1", ALL_OMITTABLE))
    assert files.episodes.column(schema.UNAVAILABLE_COLUMN).to_pylist() == [sorted(ALL_OMITTABLE)]
    geometry = files.data.column("observation.state.hand_left_cam")
    assert any(any(row) for row in geometry.to_pylist())


def test_known_zero_confidence_still_requires_the_zero_sentinel(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=[RIGHT_MASK])
    frame = episode.begin_frame(0, timestamps(1)[0])
    for name, value in {**values(0), RIGHT_CONF: 0.0}.items():  # zero confidence, geometry left nonzero
        if name != RIGHT_MASK:
            frame.write(name, value)
    assert frame.end() is False
    assert [f.code for f in world.of(effect="input_rejected")] == ["observation.invalid"]


def test_unavailable_confidence_accepts_real_geometry_but_not_a_zero_sentinel(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=[RIGHT_CONF])
    zeros = {
        "observation.state.hand_right_cam": np.zeros((21, 3)),
        "observation.state.hand_right_cam_rotation": np.zeros((21, 4)),
    }
    stamps = timestamps(COUNT)
    for i, override in enumerate([{}, zeros, {}, {}, {}]):
        frame = episode.begin_frame(i - (i > 1), stamps[i - (i > 1)])
        for name, value in {**values(i), **override}.items():
            if name != RIGHT_CONF:
                frame.write(name, value)
        accepted = frame.end()
        assert accepted is (i != 1)  # real geometry passes; a sentinel without a measured zero is refused
        if not accepted:
            frame.discard()
    encode_episode_videos(episode, COUNT)
    files = publish_after_refusal(world, episode)
    assert nulls(files, RIGHT_CONF, range(COUNT)) == [True] * COUNT
    assert [f.code for f in world.of(effect="input_rejected")] == ["observation.invalid"]


def test_measured_zero_confidence_with_zero_geometry_publishes_next_to_an_unavailable_side(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=[LEFT_CONF])
    stamps = timestamps(COUNT)
    for i in range(COUNT):
        with episode.begin_frame(i, stamps[i]) as frame:
            for name, value in values(i, right_tracked=False).items():
                if name != LEFT_CONF:
                    frame.write(name, value)
    encode_episode_videos(episode, COUNT)
    files = publish(world, episode)
    assert files.data.column(RIGHT_CONF).to_pylist() == [0.0] * COUNT
    assert files.data.column(LEFT_CONF).null_count == COUNT


def test_an_undeclared_omission_is_refused(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    frame = episode.begin_frame(0, timestamps(1)[0])
    for name, value in values(0).items():
        if name != LEFT_CONF:
            frame.write(name, value)
    assert frame.end() is False
    assert [(f.code, f.effect) for f in world.settle()] == [("observation.missing", "input_rejected")]


def test_writing_a_declared_field_raises(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=[LEFT_MASK])
    frame = episode.begin_frame(0, timestamps(1)[0])
    with pytest.raises(UsageError, match="declared unavailable"):
        frame.write(LEFT_MASK, 1)
    assert world.rules(None) == ["validation.skipped"]  # only the notice that a check cannot run


@pytest.mark.parametrize(
    "bad",
    [
        ["left_hand_bogus"],
        ["observation.state.camera_position_x"],
        ["observation.state.hand_left_cam_bogus"],
        ["frame_index"],
        [LEFT_MASK, "timestamp"],
        "left_hand_confidence",
        b"left_hand_confidence",
        5,
        None,
    ],
)
def test_invalid_unavailable_fields_raise_usage_error(tmp_path, bad):
    world = make_world(tmp_path)
    with pytest.raises(UsageError):
        world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=bad)
    assert [c for c in world.rules(None) if c != "validation.skipped"] == []  # skips are informational
    # nothing was opened: a valid episode can still begin
    assert world.shard.begin_episode(metadata("ep-2"), calibration()) is not None


def test_a_shard_without_declarations_has_the_standard_schema(tmp_path):
    plain = make_world(tmp_path, name="plain")
    plain_files = publish(plain, run_episode(plain, "ep-1"))
    explicit = make_world(tmp_path, name="explicit")
    explicit_files = publish(explicit, run_episode(explicit, "ep-1", unavailable=()))
    declared = make_world(tmp_path, name="declared")
    declared_files = publish(declared, run_episode(declared, "ep-1", (RIGHT_CONF,)))
    for files in (plain_files, explicit_files):
        assert schema.EXTENSION_KEY not in files.info
        assert schema.UNAVAILABLE_COLUMN not in files.episodes.column_names
        assert files.data.schema == plain_files.data.schema
        assert files.episodes.schema == plain_files.episodes.schema
        assert files.data.column(RIGHT_CONF).null_count == 0
    assert explicit_files.info == plain_files.info
    assert schema.UNAVAILABLE_COLUMN in declared_files.episodes.column_names
    extensions = declared_files.info[schema.EXTENSION_KEY]
    assert extensions == {schema.UNAVAILABLE_COLUMN: schema.UNAVAILABLE_FIELDS_VERSION}
    # the data schema (types, names, order) is the same with or without nulls
    assert declared_files.data.schema == plain_files.data.schema
    assert declared_files.info["features"] == plain_files.info["features"]
    declared_cols = declared_files.episodes.column_names
    assert [c for c in declared_cols if c != schema.UNAVAILABLE_COLUMN] == plain_files.episodes.column_names
