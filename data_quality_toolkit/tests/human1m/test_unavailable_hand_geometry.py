# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An episode may declare a hand's camera-space geometry unavailable: nullable fixed-size-list columns that the
writer stores as nulls and the reader returns masked, with undeclared nulls and declared values refused."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from data_quality_toolkit.human1m import reader, schema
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
GEOMETRY = {
    "left": ("observation.state.hand_left_cam", "observation.state.hand_left_cam_rotation"),
    "right": ("observation.state.hand_right_cam", "observation.state.hand_right_cam_rotation"),
}
BOTH = (*GEOMETRY["left"], *GEOMETRY["right"])
LEFT_ONLY = GEOMETRY["left"]
CONFIDENCE = ("left_hand_confidence", "right_hand_confidence")


def run_episode(world, episode_id, unavailable=()):
    episode = world.shard.begin_episode(metadata(episode_id), calibration(), unavailable_fields=unavailable)
    stamps = timestamps(COUNT)
    for i in range(COUNT):
        with episode.begin_frame(i, stamps[i]) as frame:
            for name, value in values(i).items():
                if name not in unavailable:
                    written = frame.write(name, value)
                    assert written is True
    encode_episode_videos(episode, COUNT)
    return episode


@pytest.fixture
def published(tmp_path):
    """A shard of three episodes: both hands' geometry unavailable, only the left's, and nothing unavailable."""
    world = make_world(tmp_path)
    for episode_id, unavailable in (("ep-both", BOTH), ("ep-left", LEFT_ONLY)):
        run_episode(world, episode_id, unavailable).end_episode()
    path = close(world, run_episode(world, "ep-full"))
    assert path is not None, world.rules(None)
    assert [f.code for f in world.findings if f.severity != "info"] == []
    return path


def nulls(files, name, episode):
    column = files.data.column(name)
    return [column[i].as_py() is None for i in range(episode * COUNT, (episode + 1) * COUNT)]


def test_the_writer_stores_declared_geometry_as_nulls_in_fixed_size_list_columns(published):
    files = read_shard(published)
    assert files.episodes.column(schema.UNAVAILABLE_COLUMN).to_pylist() == [sorted(BOTH), sorted(LEFT_ONLY), []]
    assert files.info[schema.EXTENSION_KEY] == {schema.UNAVAILABLE_COLUMN: schema.UNAVAILABLE_FIELDS_VERSION}
    for name in BOTH:
        field = files.data.schema.field(name)
        assert pa.types.is_fixed_size_list(field.type), name  # the column type does not change when it is null
        assert field.nullable, name
    assert nulls(files, GEOMETRY["left"][0], 0) == [True] * COUNT
    assert nulls(files, GEOMETRY["left"][1], 0) == [True] * COUNT
    assert nulls(files, GEOMETRY["right"][0], 0) == [True] * COUNT
    assert nulls(files, GEOMETRY["right"][1], 0) == [True] * COUNT
    assert nulls(files, GEOMETRY["left"][0], 1) == [True] * COUNT
    assert nulls(files, GEOMETRY["right"][0], 1) == [False] * COUNT  # the other hand of that episode keeps values
    for name in BOTH:
        assert nulls(files, name, 2) == [False] * COUNT


def test_the_shard_with_declared_geometry_has_the_standard_data_schema(published, tmp_path):
    plain = make_world(tmp_path, name="plain")
    plain_path = close(plain, run_episode(plain, "ep-1"))
    assert plain_path is not None
    assert read_shard(published).data.schema == read_shard(plain_path).data.schema


def test_the_reader_masks_every_declared_geometry_field_and_nothing_else(published):
    with reader.open_shard(published) as shard:
        refs = {r.episode_id: r for r in shard.episodes()}
        with shard.open_episode(refs["ep-both"]) as episode:
            rows = episode.read()
            assert episode.unavailable == set(BOTH)
        for name in BOTH:
            column = rows[name]
            assert isinstance(column, np.ma.MaskedArray)
            assert np.ma.getmaskarray(column).all() and column.count() == 0
            assert column.shape[0] == COUNT
        for name in CONFIDENCE:
            assert not np.ma.getmaskarray(rows[name]).any()
        with shard.open_episode(refs["ep-left"]) as episode:
            rows = episode.read()
            assert np.ma.getmaskarray(rows[GEOMETRY["left"][0]]).all()
            assert not np.ma.getmaskarray(rows[GEOMETRY["right"][0]]).any()
            assert np.any(rows[GEOMETRY["right"][0]])
        with shard.open_episode(refs["ep-full"]) as episode:
            rows = episode.read(observations=list(BOTH))
            assert not any(np.ma.getmaskarray(rows[name]).any() for name in BOTH)


def test_masked_reads_agree_between_read_and_scan(published):
    with reader.open_shard(published) as shard:
        ref = next(r for r in shard.episodes() if r.episode_id == "ep-both")
        with shard.open_episode(ref) as episode:
            whole = episode.read(observations=list(BOTH))
            batches = list(episode.scan(batch_size=3, observations=list(BOTH)))
    for name in BOTH:
        merged = np.ma.concatenate([b[name] for b in batches])
        assert merged.shape == whole[name].shape
        assert np.ma.getmaskarray(merged).all()


def _rewrite_data(shard, tmp_path, edit):
    copy = tmp_path / "copy"
    shutil.copytree(shard, copy)
    for path in sorted(Path(copy).rglob("data/chunk-*/file-*.parquet")):
        pq.write_table(edit(pq.read_table(path)), path)
    return copy


def _null_out(table, name, rows):
    column = table.column(name).to_pylist()
    for row in rows:
        column[row] = None
    index = table.schema.get_field_index(name)
    return table.set_column(index, table.schema.field(name), pa.array(column, table.schema.field(name).type))


def test_an_undeclared_null_in_a_geometry_field_is_rejected(published, tmp_path):
    name = GEOMETRY["left"][0]
    copy = _rewrite_data(published, tmp_path, lambda t: _null_out(t, name, [2 * COUNT + 1]))  # ep-full, one frame
    with reader.open_shard(copy) as shard:
        ref = next(r for r in shard.episodes() if r.episode_id == "ep-full")
        with shard.open_episode(ref) as episode, pytest.raises(reader.ShardFormatError, match="hand_left_cam"):
            episode.read(observations=[name])


def test_a_declared_geometry_field_that_stores_values_is_rejected(published, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(published, copy)
    path = next(Path(copy).rglob("episodes/chunk-*/file-*.parquet"))
    table = pq.read_table(path)
    declared = table.column(schema.UNAVAILABLE_COLUMN).to_pylist()
    declared[2] = [GEOMETRY["left"][0]]  # ep-full holds values for it
    table = table.set_column(
        table.schema.get_field_index(schema.UNAVAILABLE_COLUMN),
        table.schema.field(schema.UNAVAILABLE_COLUMN),
        pa.array(declared, table.schema.field(schema.UNAVAILABLE_COLUMN).type),
    )
    pq.write_table(table, path)
    with reader.open_shard(copy) as shard:
        ref = next(r for r in shard.episodes() if r.episode_id == "ep-full")
        with shard.open_episode(ref) as episode, pytest.raises(reader.ShardFormatError, match="stores values"):
            episode.read(observations=[GEOMETRY["left"][0]])


def test_writing_a_declared_geometry_field_raises(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=LEFT_ONLY)
    frame = episode.begin_frame(0, timestamps(1)[0])
    with pytest.raises(UsageError, match="declared unavailable"):
        frame.write(GEOMETRY["left"][0], values(0)[GEOMETRY["left"][0]])


def test_an_undeclared_omission_of_geometry_is_refused(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    frame = episode.begin_frame(0, timestamps(1)[0])
    for name, value in values(0).items():
        if name != GEOMETRY["left"][0]:
            frame.write(name, value)
    assert frame.end() is False
    assert [(f.code, f.effect) for f in world.settle()] == [("observation.missing", "input_rejected")]


def test_the_geometry_checks_are_reported_as_skipped_for_a_declared_hand(tmp_path):
    world = make_world(tmp_path)
    close(world, run_episode(world, "ep-1", LEFT_ONLY))
    skipped = [f for f in world.findings if f.code == "validation.skipped"]
    assert skipped, "a check that cannot run must be reported, not silently dropped"
