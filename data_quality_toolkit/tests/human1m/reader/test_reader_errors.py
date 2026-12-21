# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Episode identities, stale references and the errors a malformed shard raises, with their locations."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import reader_support as rs
from data_quality_toolkit.human1m import reader, schema


def edit_info(path, **changes):
    info_path = Path(path) / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info.update(changes)
    info_path.write_text(json.dumps(info))


def edit_episode_table(path, mutate):
    file = next(Path(path).glob("meta/episodes/chunk-*/file-*.parquet"))
    table = pq.read_table(file)
    pq.write_table(mutate(table), file)


def set_column(table, name, values):
    index = table.schema.get_field_index(name)
    return table.set_column(index, name, pa.array(values, table.schema.field(name).type))


def assert_located(error, shard_path, *, shard=True, **extra):
    """The error says which shard (and whatever else is given) it is about, in ``location`` and in its text."""
    if shard:
        assert error.location["shard"] == Path(shard_path).resolve()
        assert str(Path(shard_path).resolve()) in str(error)
    for key, value in extra.items():
        assert error.location[key] == value and f"{key}={value}" in str(error)


def first_ref(shard):
    return next(shard.episodes())


# -- EpisodeRef -----------------------------------------------------------------------------------------------
def test_episode_ref_round_trips_through_a_dict_and_json(rich):
    with reader.open_shard(rich.path) as shard:
        for ref in shard.episodes():
            data = ref.to_dict()
            assert set(data) == {f for f in reader.EpisodeRef.__dataclass_fields__}
            assert reader.EpisodeRef.from_dict(data) == ref
            assert reader.EpisodeRef.from_dict(json.loads(json.dumps(data))) == ref
            with shard.open_episode(reader.EpisodeRef.from_dict(json.loads(json.dumps(data)))) as episode:
                assert episode.ref == ref


def test_episode_ref_is_frozen_and_hashable(rich):
    with reader.open_shard(rich.path) as shard:
        ref = first_ref(shard)
        with pytest.raises(AttributeError):
            ref.frame_count = 1
        assert len({ref, reader.EpisodeRef.from_dict(ref.to_dict())}) == 1


@pytest.mark.parametrize("key", sorted(reader.EpisodeRef.__dataclass_fields__))
def test_episode_ref_from_dict_without_a_field_is_a_reader_error(rich, key):
    with reader.open_shard(rich.path) as shard:
        data = first_ref(shard).to_dict()
    del data[key]
    with pytest.raises(reader.ReaderError, match=key):
        reader.EpisodeRef.from_dict(data)


# -- stale references -----------------------------------------------------------------------------------------
def test_a_reference_from_another_shard_is_stale(rich, copy_of):
    other = copy_of(rich.path)
    with reader.open_shard(rich.path) as shard, reader.open_shard(other) as other_shard:
        ref = first_ref(shard)
        with pytest.raises(reader.StaleReferenceError) as caught:
            other_shard.open_episode(ref)
        assert_located(caught.value, other)


def test_a_reference_is_stale_after_the_data_file_changes(rich, copy_of):
    copy = copy_of(rich.path)
    with reader.open_shard(copy) as shard:
        ref = first_ref(shard)
    data = copy / schema.DATA_PATH.format(chunk_index=0, file_index=0)
    stat = data.stat()
    os.utime(data, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    with reader.open_shard(copy) as fresh:
        with pytest.raises(reader.StaleReferenceError) as caught:
            fresh.open_episode(ref)
        assert_located(caught.value, copy)


@pytest.mark.parametrize("change", ["info", "episode_table"])
def test_a_reference_is_stale_after_metadata_changes(rich, copy_of, change):
    copy = copy_of(rich.path)
    with reader.open_shard(copy) as shard:
        ref = first_ref(shard)
    if change == "info":
        edit_info(copy, fps=24)
    else:
        edit_episode_table(copy, lambda t: set_column(t, "rig_id", ["changed"] * t.num_rows))
    with reader.open_shard(copy) as fresh:
        with pytest.raises(reader.StaleReferenceError) as caught:
            fresh.open_episode(ref)
        assert_located(caught.value, copy)


def test_a_reference_with_edited_fields_is_stale(rich):
    import dataclasses

    with reader.open_shard(rich.path) as shard:
        ref = first_ref(shard)
        for change in ({"frame_count": 3}, {"dataset_from": 1}, {"episode_index": 99}, {"data_file": 5}):
            with pytest.raises(reader.StaleReferenceError) as caught:
                shard.open_episode(dataclasses.replace(ref, **change))
            assert_located(caught.value, rich.path)


# -- identities -----------------------------------------------------------------------------------------------
def duplicate_shard(tmp_path, *, ids=("a", "b"), indices=(0, 1)):
    files = [rs.PackedFile(0, 0, 0, 6, 3)]
    episodes = [
        rs.PackedEpisode(indices[0], 3, 0, episode_id=ids[0]),
        rs.PackedEpisode(indices[1], 3, 3, episode_id=ids[1]),
    ]
    return rs.make_packed(tmp_path / "dup", files, episodes)


def test_distinct_identities_open(tmp_path):
    with reader.open_shard(duplicate_shard(tmp_path)) as shard:
        assert [r.episode_id for r in shard.episodes()] == ["a", "b"]


def test_a_duplicate_episode_index_is_ambiguous(tmp_path):
    path = duplicate_shard(tmp_path, indices=(4, 4))
    with pytest.raises(reader.AmbiguousIdentityError) as caught:
        reader.open_shard(path)
    assert_located(caught.value, path)
    assert "4" in str(caught.value)


def test_a_duplicate_episode_id_is_ambiguous(tmp_path):
    path = duplicate_shard(tmp_path, ids=("same", "same"))
    with pytest.raises(reader.AmbiguousIdentityError) as caught:
        reader.open_shard(path)
    assert_located(caught.value, path)
    assert "same" in str(caught.value)


def test_missing_episode_ids_are_not_duplicates(tmp_path):
    with reader.open_shard(duplicate_shard(tmp_path, ids=(None, None))) as shard:
        assert [r.episode_id for r in shard.episodes()] == [None, None]


@pytest.mark.parametrize("column", ["episode_index", "length"])
def test_a_negative_episode_index_or_length_is_a_format_error(tmp_path, column):
    path = duplicate_shard(tmp_path)
    edit_episode_table(path, lambda t: set_column(t, column, [-1, 5]))
    with pytest.raises(reader.ShardFormatError) as caught:
        reader.open_shard(path)
    assert_located(caught.value, path)


# -- versions ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "changes",
    [
        {"codebase_version": "v2.1"},
        {"data_format_version": "v1.7.0"},
        {"data_format_version": "v2"},
        {schema.EXTENSION_KEY: {schema.UNAVAILABLE_COLUMN: schema.UNAVAILABLE_FIELDS_VERSION + 1}},
    ],
)
def test_unsupported_versions_are_refused(rich, copy_of, changes):
    copy = copy_of(rich.path)
    edit_info(copy, **changes)
    with pytest.raises(reader.UnsupportedVersionError) as caught:
        reader.open_shard(copy)
    assert_located(caught.value, copy)
    assert isinstance(caught.value, reader.ReaderError)


@pytest.mark.parametrize(
    "changes",
    [
        {"data_format_version": "1.7.1"},
        {"data_format_version": None},
        {"codebase_version": 3},
        {schema.EXTENSION_KEY: {schema.MOCK_DATA_KEY: "true"}},
        {schema.EXTENSION_KEY: {schema.UNAVAILABLE_COLUMN: True}},
    ],
)
def test_malformed_version_or_extension_values_are_format_errors_or_unsupported(rich, copy_of, changes):
    copy = copy_of(rich.path)
    edit_info(copy, **changes)
    with pytest.raises((reader.ShardFormatError, reader.UnsupportedVersionError)):
        reader.open_shard(copy)


def test_an_unknown_extension_with_no_known_version_key_is_ignored(rich, copy_of):
    copy = copy_of(rich.path)
    edit_info(copy, **{schema.EXTENSION_KEY: {"some_other_extension": 9}})
    with reader.open_shard(copy) as shard:
        assert shard.frame_count == 18


@pytest.mark.parametrize("key", ["codebase_version", "data_format_version"])
def test_a_missing_version_is_a_format_error(rich, copy_of, key):
    copy = copy_of(rich.path)
    info = json.loads((copy / "meta" / "info.json").read_text())
    del info[key]
    (copy / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(reader.ShardFormatError, match=key) as caught:
        reader.open_shard(copy)
    assert_located(caught.value, copy)


# -- missing and malformed files ------------------------------------------------------------------------------
def test_a_directory_that_is_not_a_shard(tmp_path):
    with pytest.raises(reader.ShardFormatError) as caught:
        reader.open_shard(tmp_path)
    assert_located(caught.value, tmp_path)


def test_info_that_is_not_json(rich, copy_of):
    copy = copy_of(rich.path)
    (copy / "meta" / "info.json").write_text("{not json")
    with pytest.raises(reader.ShardFormatError) as caught:
        reader.open_shard(copy)
    assert_located(caught.value, copy)


@pytest.mark.parametrize("text", ["[]", "3", "null", '"x"'])
def test_info_that_is_not_a_json_object(rich, copy_of, text):
    copy = copy_of(rich.path)
    (copy / "meta" / "info.json").write_text(text)
    with pytest.raises(reader.ShardFormatError) as caught:
        reader.open_shard(copy)
    assert_located(caught.value, copy)


def test_a_missing_episode_table(rich, copy_of):
    copy = copy_of(rich.path)
    shutil.rmtree(copy / "meta" / "episodes")
    with pytest.raises(reader.ShardFormatError) as caught:
        reader.open_shard(copy)
    assert_located(caught.value, copy)


def test_an_unreadable_episode_table(rich, copy_of):
    copy = copy_of(rich.path)
    next(copy.glob("meta/episodes/chunk-*/file-*.parquet")).write_bytes(b"not parquet")
    with pytest.raises(reader.ShardFormatError) as caught:
        reader.open_shard(copy)
    assert_located(caught.value, copy)


@pytest.mark.parametrize("column", ["length", "dataset_from_index", "data/file_index"])
def test_an_episode_table_without_a_required_column(rich, copy_of, column):
    copy = copy_of(rich.path)
    edit_episode_table(copy, lambda t: t.drop_columns([column]))
    with pytest.raises(reader.ShardFormatError, match="column|lacks") as caught:
        reader.open_shard(copy)
    assert_located(caught.value, copy)


def test_a_missing_data_file(rich, copy_of):
    copy = copy_of(rich.path)
    (copy / schema.DATA_PATH.format(chunk_index=0, file_index=0)).unlink()
    with pytest.raises(reader.ShardFormatError, match="file-000") as caught:
        reader.open_shard(copy)
    assert_located(caught.value, copy)


def test_a_corrupt_data_file_fails_at_read_with_the_episode_located(rich, copy_of):
    copy = copy_of(rich.path)
    (copy / schema.DATA_PATH.format(chunk_index=0, file_index=0)).write_bytes(b"corrupt")
    with reader.open_shard(copy) as shard:
        ref = first_ref(shard)
        with shard.open_episode(ref) as episode, pytest.raises(reader.ShardFormatError) as caught:
            episode.read()
        assert_located(caught.value, copy)


def test_a_missing_dictionary_table(rich, copy_of):
    copy = copy_of(rich.path)
    (copy / schema.DICTIONARY_DIR / "scenes.parquet").unlink()
    with reader.open_shard(copy) as shard, pytest.raises(reader.ShardFormatError, match="scenes") as caught:
        shard.tables  # noqa: B018
    assert_located(caught.value, copy)


def test_a_data_file_missing_an_undeclared_column(tmp_path):
    files = [rs.PackedFile(0, 0, 0, 4, 2)]
    path = rs.make_packed(tmp_path / "s", files, [rs.PackedEpisode(0, 4, 0)], drop_columns=(rs.LEFT_CONF,))
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match=rs.LEFT_CONF) as caught:
            episode.read()
        assert_located(caught.value, path, episode=0)
        assert episode.read(observations=["timestamp"])["timestamp"].shape == (4,)


# -- nulls and bounds -----------------------------------------------------------------------------------------
def test_a_null_in_a_field_not_declared_unavailable_is_a_format_error(tmp_path):
    files = [rs.PackedFile(0, 0, 10, 8, 4)]
    episodes = [rs.PackedEpisode(3, 8, 10, episode_id="n")]
    path = rs.make_packed(tmp_path / "s", files, episodes, nulls={rs.RIGHT_CONF: (13,), rs.POS: (16,)})
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match=rs.RIGHT_CONF) as caught:
            episode.read(observations=[rs.RIGHT_CONF])
        assert_located(caught.value, path, shard=False, episode=3, episode_id="n", field=rs.RIGHT_CONF)
        assert caught.value.location["frames"] == "0..8"
        with pytest.raises(reader.ShardFormatError, match="camera_position"):
            episode.read(observations=[rs.POS])
        assert not np.isnan(episode.read(0, 3, observations=[rs.RIGHT_CONF])[rs.RIGHT_CONF]).any()  # rows 10..12
        with pytest.raises(reader.ShardFormatError):
            list(episode.scan(batch_size=4, observations=[rs.RIGHT_CONF]))


def test_a_null_in_a_required_field_names_the_shard(tmp_path):
    files = [rs.PackedFile(0, 0, 10, 8, 4)]
    path = rs.make_packed(tmp_path / "s", files, [rs.PackedEpisode(3, 8, 10)], nulls={rs.RIGHT_CONF: (13,)})
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError) as caught:
            episode.read(observations=[rs.RIGHT_CONF])
        assert_located(caught.value, path)


def test_row_bounds_that_disagree_with_the_length(tmp_path):
    files = [rs.PackedFile(0, 0, 0, 6, 3)]
    path = rs.make_packed(tmp_path / "s", files, [rs.PackedEpisode(1, 6, 0, episode_id="e")])
    edit_episode_table(path, lambda t: set_column(t, "dataset_to_index", [4]))
    with reader.open_shard(path) as shard, pytest.raises(reader.ShardFormatError) as caught:
        shard.open_episode(first_ref(shard))
    assert_located(caught.value, path, episode=1)


@pytest.mark.parametrize("from_index", [4, 1000])
def test_row_bounds_outside_the_data_file(tmp_path, from_index):
    files = [rs.PackedFile(0, 0, 0, 6, 3)]
    path = rs.make_packed(tmp_path / "s", files, [rs.PackedEpisode(1, 6, 0, episode_id="e")])
    edit_episode_table(
        path,
        lambda t: set_column(
            set_column(t, "dataset_from_index", [from_index]), "dataset_to_index", [from_index + 6]
        ),
    )
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError) as caught:
            episode.read(observations=["timestamp"])
        assert_located(caught.value, path, episode=1, episode_id="e")
        assert caught.value.location["frames"] == "0..6" and "file-000.parquet" in str(caught.value)
        with pytest.raises(reader.ShardFormatError):
            list(episode.scan(batch_size=2, observations=["timestamp"]))
