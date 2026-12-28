# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Row ownership, vector shape and null checks, declared paths, video locators, revision pinning and delivery-wide
identities. Every data error names the shard, episode, frames and field."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import reader_support as rs
from data_quality_toolkit.human1m import reader, schema
from data_quality_toolkit.human1m.reader._columns import Field, to_numpy

MAIN, WRIST = "observation.images.main", "observation.images.wrist_left"
HAND_RIGHT = "observation.state.hand_right_cam"


def first_ref(shard):
    return next(shard.episodes())


def assert_located(error, path, *, episode=None, frames=None, field=None, view=None):
    assert error.location["shard"] == Path(path).resolve()
    assert str(Path(path).resolve()) in str(error)
    for key, value in (("episode", episode), ("frames", frames), ("field", field), ("view", view)):
        if value is not None:
            assert error.location[key] == value, (key, error.location)
            assert f"{key}={value}" in str(error)


def two_episodes(tmp_path, *, split_files=False, **kwargs):
    """Two four-frame episodes; in separate data files when ``split_files``."""
    if split_files:
        files = [rs.PackedFile(0, 0, 0, 4, 2), rs.PackedFile(1, 2, 100, 4, 2)]
        eps = [
            rs.PackedEpisode(0, 4, 0, episode_id="a"),
            rs.PackedEpisode(1, 4, 100, chunk=1, file=2, episode_id="b"),
        ]
    else:
        files = [rs.PackedFile(0, 0, 0, 8, 3)]
        eps = [rs.PackedEpisode(0, 4, 0, episode_id="a"), rs.PackedEpisode(1, 4, 4, episode_id="b")]
    return rs.make_packed(tmp_path / "s", files, eps, **kwargs)


def swap_rows(table, columns):
    """The values of the first two rows exchanged in each of ``columns``."""
    for name in columns:
        values = table.column(name).to_pylist()
        values[0], values[1] = values[1], values[0]
        table = rs.replace_column(table, name, pa.array(values, table.schema.field(name).type))
    return table


# -- (B1) rows that belong to another episode ---------------------------------------------------------------
@pytest.mark.parametrize(
    "split,columns",
    [
        (False, ["dataset_from_index", "dataset_to_index"]),
        (True, ["dataset_from_index", "dataset_to_index", "data/chunk_index", "data/file_index"]),
    ],
)
def test_swapped_equal_length_episodes_are_detected_by_the_row_keys(tmp_path, split, columns):
    path = two_episodes(tmp_path, split_files=split)
    rs.edit_episode_table(path, lambda t: swap_rows(t, columns))
    with reader.open_shard(path) as shard:
        ref = first_ref(shard)
        assert ref.episode_index == 0
        with shard.open_episode(ref) as episode:
            with pytest.raises(reader.ShardFormatError, match="do not belong.*episode_index") as caught:
                episode.read()
            assert_located(caught.value, path, episode=0, frames="0..4")
            with pytest.raises(reader.ShardFormatError, match="do not belong") as caught:
                list(episode.scan(batch_size=2))
            assert_located(caught.value, path, episode=0, frames="0..2")
            with pytest.raises(reader.ShardFormatError, match="do not belong"):
                episode.read(2, 1, observations=["timestamp"])


def test_a_shifted_frame_index_is_detected(tmp_path):
    path = two_episodes(
        tmp_path,
        edit=lambda t: rs.replace_column(t, "frame_index", pa.array([0, 1, 2, 3, 0, 1, 2, 9], pa.int64())),
    )
    with reader.open_shard(path) as shard:
        first, second = shard.episodes()
        with shard.open_episode(first) as episode:
            assert episode.read(observations=["timestamp"])["timestamp"].shape == (4,)
        with shard.open_episode(second) as episode:
            with pytest.raises(reader.ShardFormatError, match="frame_index is 9") as caught:
                episode.read()
            assert_located(caught.value, path, episode=1, frames="0..4")


def test_a_wrong_global_index_or_null_key_is_detected(tmp_path):
    def edit(table):
        values = list(range(8))
        values[2] = 77
        table = rs.replace_column(table, "index", pa.array(values, pa.int64()))
        episode = [0, 0, 0, 0, 1, 1, 1, None]
        return rs.replace_column(table, "episode_index", pa.array(episode, pa.int64()))

    path = two_episodes(tmp_path, edit=edit)
    with reader.open_shard(path) as shard:
        first, second = shard.episodes()
        with shard.open_episode(first) as episode, pytest.raises(reader.ShardFormatError, match="index is 77"):
            episode.read(observations=["timestamp"])
        with shard.open_episode(second) as episode, pytest.raises(reader.ShardFormatError, match="episode_index"):
            episode.read()


def test_a_data_file_without_row_keys_is_a_format_error(tmp_path):
    path = two_episodes(tmp_path, drop_columns=("frame_index",))
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="frame_index") as caught:
            episode.read(observations=["timestamp"])
        assert_located(caught.value, path, episode=0)
        with pytest.raises(reader.ShardFormatError, match="frame_index"):
            list(episode.scan(observations=["timestamp"]))


def test_metadata_alone_returns_each_packed_episodes_own_labels(tmp_path):
    path = two_episodes(tmp_path)
    with reader.open_shard(path) as shard:
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:  # no read() first
                meta = episode.metadata
                assert meta["task"] == "wipe" and meta["collector_id"] == "collector-1"
                assert meta["scene"] == "scene zero" and meta["scene_id"] == f"scene-{ref.episode_index}"


@pytest.mark.parametrize("split", [False, True])
def test_metadata_alone_rejects_swapped_locators(tmp_path, split):
    path = two_episodes(tmp_path, split_files=split)

    names = ["dataset_from_index", "dataset_to_index"]
    if split:
        names += ["data/chunk_index", "data/file_index"]
    rs.edit_episode_table(path, lambda t: swap_rows(t, names))
    with reader.open_shard(path) as shard:
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:
                with pytest.raises(reader.ShardFormatError, match="do not belong") as caught:
                    _ = episode.metadata
                assert_located(caught.value, path, episode=ref.episode_index)


# -- 2. null or negative locators --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "column", ["data/chunk_index", "data/file_index", "dataset_from_index", "dataset_to_index", "length"]
)
@pytest.mark.parametrize("bad", [None, -1])
def test_a_null_or_negative_locator_is_a_located_format_error(tmp_path, column, bad):
    path = two_episodes(tmp_path)

    def mutate(table):
        values = table.column(column).to_pylist()
        values[0] = bad
        return rs.replace_column(table, column, pa.array(values, table.schema.field(column).type))

    rs.edit_episode_table(path, mutate)
    with pytest.raises(reader.ShardFormatError) as caught:
        with reader.open_shard(path) as shard:
            shard.open_episode(first_ref(shard))
    assert_located(caught.value, path)


def test_a_null_first_index_in_a_data_file_is_a_format_error(tmp_path):
    def edit(table):
        values = list(range(8))
        values[0] = None
        return rs.replace_column(table, "index", pa.array(values, pa.int64()))

    path = two_episodes(tmp_path, edit=edit)
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="null first row index") as caught:
            episode.read(observations=["timestamp"])
        assert_located(caught.value, path, episode=0)


# -- (B2) vector shapes and null components -----------------------------------------------------------------
def hand_rows(path_tmp, *, make):
    """A shard whose left-hand column is replaced by ``make(values)`` (the stored rows as a list of lists)."""

    def edit(table):
        values = table.column(rs.HAND_L).to_pylist()
        return rs.replace_column(table, rs.HAND_L, make(values))

    return two_episodes(path_tmp, edit=edit)


def read_hand(path, *, scan=False):
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        if scan:
            return np.concatenate([b[rs.HAND_L] for b in episode.scan(batch_size=3, observations=[rs.HAND_L])])
        return episode.read(observations=[rs.HAND_L])[rs.HAND_L]


def test_a_null_component_inside_a_required_vector_is_an_error(tmp_path):
    def make(values):
        values[1][5] = None
        return pa.array(values, pa.list_(pa.float32(), 63))

    path = hand_rows(tmp_path, make=make)
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="null components") as caught:
            episode.read(observations=[rs.HAND_L])
        assert_located(caught.value, path, episode=0, frames="0..4", field=rs.HAND_L)
        with pytest.raises(reader.ShardFormatError, match="null components"):
            list(episode.scan(batch_size=2, observations=[rs.HAND_L]))
        assert episode.read(2, 2, observations=[rs.HAND_L])[rs.HAND_L].shape == (2, 21, 3)


def test_a_nullable_vector_keeps_null_components_and_null_rows_masked():
    values = [[1.0] * 63, [2.0] * 62 + [None], None]
    for kind in (pa.list_(pa.float32(), 63), pa.list_(pa.float32())):
        field = Field("observation.state.hand_left_cam", np.dtype("float32"), (21, 3), nullable=True)
        out = to_numpy(pa.chunked_array([pa.array(values, kind)]), field, location={})
        mask = np.ma.getmaskarray(out)
        assert out.shape == (3, 21, 3) and out.dtype == np.float32
        assert not mask[0].any() and mask[2].all()
        assert mask[1].reshape(-1)[-1] and mask[1].sum() == 1
        assert out[0].tolist() == [[1.0] * 3] * 21


def test_a_wrong_length_ordinary_list_is_an_error_and_a_correct_one_is_accepted(tmp_path):
    expected = read_hand(hand_rows(tmp_path / "plain", make=lambda v: pa.array(v, pa.list_(pa.float32(), 63))))
    ok = hand_rows(tmp_path / "ok", make=lambda v: pa.array(v, pa.list_(pa.float32())))
    assert np.array_equal(read_hand(ok), expected)
    assert np.array_equal(read_hand(ok, scan=True), expected)

    def short(values):
        values[2] = values[2][:62]
        return pa.array(values, pa.list_(pa.float32()))

    bad = hand_rows(tmp_path / "bad", make=short)
    with reader.open_shard(bad) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="62 values") as caught:
            episode.read(observations=[rs.HAND_L])
        assert_located(caught.value, bad, episode=0, field=rs.HAND_L)


def test_a_fixed_vector_of_the_wrong_width_is_an_error(tmp_path):
    path = hand_rows(tmp_path, make=lambda v: pa.array([r[:62] for r in v], pa.list_(pa.float32(), 62)))
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="62 values per row, expected 63") as caught:
            episode.read(observations=[rs.HAND_L])
        assert_located(caught.value, path, episode=0, field=rs.HAND_L)


def test_a_vector_stored_as_a_scalar_is_an_error(tmp_path):
    path = hand_rows(tmp_path, make=lambda v: pa.array([0.0] * len(v), pa.float32()))
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="declares shape") as caught:
            episode.read(observations=[rs.HAND_L])
        assert_located(caught.value, path, episode=0, field=rs.HAND_L)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("ordinary", [False, True])
def test_a_scalar_stored_as_a_list_is_an_error(tmp_path, width, ordinary):
    kind = pa.list_(pa.float32()) if ordinary else pa.list_(pa.float32(), width)

    def edit(table):
        return rs.replace_column(table, rs.RIGHT_CONF, pa.array([[0.5] * width] * table.num_rows, kind))

    path = two_episodes(tmp_path, edit=edit)
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="declares a scalar") as caught:
            episode.read(observations=[rs.RIGHT_CONF])
        assert_located(caught.value, path, episode=0, field=rs.RIGHT_CONF)
        with pytest.raises(reader.ShardFormatError, match="declares a scalar"):
            list(episode.scan(batch_size=2, observations=[rs.RIGHT_CONF]))


def hand_field(nullable=True):
    return Field("observation.state.hand_left_cam", np.dtype("float32"), (21, 3), nullable=nullable)


def convert(values, kind, **kwargs):
    return to_numpy(pa.chunked_array([pa.array(values, kind)]), hand_field(**kwargs), location={"episode": 3})


@pytest.mark.parametrize("nullable", [True, False])
def test_a_fixed_list_of_the_wrong_width_with_null_children_is_a_located_error(nullable):
    values = [[1.0] * 62, [2.0] * 61 + [None]]
    with pytest.raises(reader.ShardFormatError, match="62 values per row, expected 63") as caught:
        convert(values, pa.list_(pa.float32(), 62), nullable=nullable)
    assert caught.value.location["episode"] == 3


@pytest.mark.parametrize("nullable", [True, False])
def test_a_variable_list_of_the_wrong_length_with_null_children_is_a_located_error(nullable):
    values = [[1.0] * 63, [2.0] * 61 + [None]]
    with pytest.raises(reader.ShardFormatError, match="62 values in row 1, expected 63") as caught:
        convert(values, pa.list_(pa.float32()), nullable=nullable)
    assert caught.value.location["episode"] == 3


@pytest.mark.parametrize("kind", [pa.list_(pa.float32(), 63), pa.list_(pa.float32())])
def test_null_components_in_a_non_nullable_field_are_an_error(kind):
    with pytest.raises(reader.ShardFormatError, match="null components"):
        convert([[1.0] * 63, [2.0] * 62 + [None]], kind, nullable=False)


@pytest.mark.parametrize("kind", [pa.list_(pa.float32(), 63), pa.list_(pa.float32())])
def test_masks_follow_row_nulls_between_valid_rows_and_component_nulls(kind):
    a, b, c = [1.0] * 63, [2.0] * 63, [3.0] * 62 + [None]
    out = convert([None, a, None, b, c, None], kind)
    mask = np.ma.getmaskarray(out)
    assert out.shape == (6, 21, 3) and out.dtype == np.float32
    assert mask[[0, 2, 5]].all()
    assert not mask[1].any() and not mask[3].any()
    assert mask[4].sum() == 1 and mask[4].reshape(-1)[-1]
    assert np.all(out[1].data == 1.0) and np.all(out[3].data == 2.0) and np.all(out[4].data[:20] == 3.0)
    assert out[4].data.reshape(-1)[-1] == 0.0  # the null component is filled, not kept


def test_a_sliced_fixed_list_keeps_values_in_their_rows():
    column = pa.array([[float(i)] * 63 for i in range(6)], pa.list_(pa.float32(), 63)).slice(2, 3)
    out = to_numpy(column, hand_field(nullable=False), location={})
    assert out[:, 0, 0].tolist() == [2.0, 3.0, 4.0]


def test_a_non_nullable_vector_is_a_plain_array():
    out = convert([[1.0] * 63, [2.0] * 63], pa.list_(pa.float32(), 63), nullable=False)
    assert type(out) is np.ndarray and out.shape == (2, 21, 3)


@pytest.mark.parametrize("kind", [pa.list_(pa.float32(), 63), pa.list_(pa.float32())])
def test_a_nullable_vector_without_nulls_has_no_allocated_mask(kind):
    out = convert([[1.0] * 63, [2.0] * 63], kind)
    assert isinstance(out, np.ma.MaskedArray) and out.mask is np.ma.nomask
    mask = np.ma.getmaskarray(out)
    assert mask.shape == out.shape and not mask.any()


def test_a_nullable_scalar_without_nulls_has_no_allocated_mask():
    field = Field("left_hand_confidence", np.dtype("float32"), (), nullable=True)
    out = to_numpy(pa.chunked_array([pa.array([0.5, 0.25], pa.float32())]), field, location={})
    assert out.mask is np.ma.nomask and np.ma.getmaskarray(out).shape == (2,)


# -- (B3) unavailable fields that store values --------------------------------------------------------------
@pytest.mark.parametrize("nulls", [(), (0, 1), (0, 1, 2)])
def test_a_field_declared_unavailable_must_be_null_everywhere(tmp_path, nulls):
    files = [rs.PackedFile(0, 0, 0, 4, 2)]
    path = rs.make_packed(
        tmp_path / "s",
        files,
        [rs.PackedEpisode(0, 4, 0, unavailable=(rs.LEFT_CONF,))],
        nulls={rs.LEFT_CONF: nulls},
    )
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="declared unavailable but stores values") as caught:
            episode.read(observations=[rs.LEFT_CONF])
        assert_located(caught.value, path, episode=0, frames="0..4", field=rs.LEFT_CONF)
        with pytest.raises(reader.ShardFormatError, match="stores values"):
            list(episode.scan(batch_size=2, observations=[rs.LEFT_CONF]))


def test_a_field_declared_unavailable_and_entirely_null_is_masked(tmp_path):
    files = [rs.PackedFile(0, 0, 0, 4, 2)]
    path = rs.make_packed(
        tmp_path / "s",
        files,
        [rs.PackedEpisode(0, 4, 0, unavailable=(rs.LEFT_CONF,))],
        nulls={rs.LEFT_CONF: (0, 1, 2, 3)},
    )
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        out = episode.read(observations=[rs.LEFT_CONF])[rs.LEFT_CONF]
        assert np.ma.getmaskarray(out).all() and out.shape == (4,)
        scanned = list(episode.scan(batch_size=3, observations=[rs.LEFT_CONF]))
        assert [np.ma.getmaskarray(b[rs.LEFT_CONF]).all() for b in scanned] == [True, True]


def test_unavailable_fields_are_fully_masked_with_the_full_shape(tmp_path):
    files = [rs.PackedFile(0, 0, 40, 6, 4)]
    episodes = [rs.PackedEpisode(0, 6, 40, unavailable=(rs.LEFT_CONF, rs.HAND_L))]
    path = rs.make_packed(tmp_path / "s", files, episodes, drop_columns=(rs.LEFT_CONF, rs.HAND_L))
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        rows = episode.read(observations=[rs.LEFT_CONF, rs.HAND_L, rs.POS])
    assert rows[rs.LEFT_CONF].mask.shape == (6,) and rows[rs.LEFT_CONF].mask.all()
    assert rows[rs.HAND_L].mask.shape == (6, 21, 3) and rows[rs.HAND_L].mask.all()
    assert type(rows[rs.POS]) is np.ndarray


# -- (B4) declared paths ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "changes",
    [
        {"data_path": "data/{chunk_index}/{file_index}.parquet"},
        {"video_path": "videos/{video_key}/{file_index}.mp4"},
    ],
)
def test_path_templates_that_differ_from_the_schema_are_unsupported(rich, copy_of, changes):
    copy = copy_of(rich.path)
    info = json.loads((copy / "meta" / "info.json").read_text())
    info.update(changes)
    (copy / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(reader.UnsupportedVersionError, match=next(iter(changes))) as caught:
        reader.open_shard(copy)
    assert_located(caught.value, copy)


def test_the_schemas_own_path_templates_are_accepted(rich):
    info = json.loads((Path(rich.path) / "meta" / "info.json").read_text())
    assert info["data_path"] == schema.DATA_PATH and info["video_path"] == schema.VIDEO_PATH
    with reader.open_shard(rich.path) as shard:
        assert shard.frame_count == 18


# -- (B5) video locators ------------------------------------------------------------------------------------
def video_shard(tmp_path, mutate=None):
    files = [rs.PackedFile(0, 0, 0, 4, 2)]
    eps = [rs.PackedEpisode(0, 4, 0, videos={MAIN: (0, 0, 0.0, 0.1), WRIST: (0, 0, 0.0, 0.1)})]
    path = rs.make_packed(tmp_path / "s", files, eps)
    if mutate is not None:
        rs.edit_episode_table(path, mutate)
    return path


def with_value(name, value):
    def mutate(table):
        return rs.replace_column(table, name, pa.array([value], table.schema.field(name).type))

    return mutate


@pytest.mark.parametrize(
    "part,value",
    [
        ("chunk_index", None),
        ("file_index", None),
        ("chunk_index", -1),
        ("file_index", -4),
        ("from_timestamp", None),
        ("to_timestamp", None),
        ("from_timestamp", float("nan")),
        ("to_timestamp", float("nan")),
        ("to_timestamp", float("inf")),
        ("from_timestamp", float("-inf")),
        ("to_timestamp", 0.0),  # empty interval
        ("to_timestamp", -0.5),  # reversed
    ],
)
def test_an_invalid_video_locator_names_the_view(tmp_path, part, value):
    path = video_shard(tmp_path, with_value(f"videos/{WRIST}/{part}", value))
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="locator") as caught:
            episode.videos  # noqa: B018
        assert_located(caught.value, path, episode=0, view=WRIST)
        assert episode.read(observations=["timestamp"])["timestamp"].shape == (4,)  # numeric rows still read


def test_a_view_whose_locator_columns_are_missing_is_not_silently_dropped(tmp_path):
    drop = [f"videos/{WRIST}/{part}" for part in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    path = video_shard(tmp_path, lambda t: t.drop_columns(drop))
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        with pytest.raises(reader.ShardFormatError, match="lacks") as caught:
            episode.videos  # noqa: B018
        assert_located(caught.value, path, episode=0, view=WRIST)
        with pytest.raises(reader.ShardFormatError):
            episode.reference_view  # noqa: B018
        with pytest.raises(reader.ShardFormatError):
            episode.capabilities  # noqa: B018


def test_valid_locators_with_integer_timestamps_are_accepted(tmp_path):
    files = [rs.PackedFile(0, 0, 0, 4, 2)]
    eps = [rs.PackedEpisode(0, 4, 0, videos={MAIN: (0, 0, 0, 1), WRIST: (0, 0, 2, 3)})]
    path = rs.make_packed(tmp_path / "s", files, eps)
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        assert [(v.start_s, v.end_s) for v in episode.videos.values()] == [(0.0, 1.0), (2.0, 3.0)]


# -- (B6) revision ------------------------------------------------------------------------------------------
def revision(path):
    with reader.open_shard(path) as shard:
        return shard.revision


def grow(path):
    with open(path, "ab") as handle:
        handle.write(b"\0")


@pytest.mark.parametrize(
    "target",
    [
        f"{schema.DICTIONARY_DIR}/tasks.parquet",
        f"{schema.DICTIONARY_DIR}/subtasks.parquet",
        f"{schema.DICTIONARY_DIR}/environments.parquet",
        f"{schema.DICTIONARY_DIR}/scenes.parquet",
        f"videos/{MAIN}/chunk-000/file-001.mp4",
        f"videos/{WRIST.replace('wrist_left', 'wrist_right')}/chunk-000/file-002.mp4",
    ],
)
def test_the_revision_follows_dictionaries_and_referenced_videos(rich, copy_of, target):
    copy = copy_of(rich.path)
    before = revision(copy)
    assert before == revision(copy)
    grow(copy / target)
    assert revision(copy) != before


def test_the_revision_follows_a_video_file_disappearing(rich, copy_of):
    copy = copy_of(rich.path)
    before = revision(copy)
    (copy / "videos" / MAIN / "chunk-000" / "file-000.mp4").unlink()
    assert revision(copy) != before


def test_the_revision_stats_but_never_opens_a_video(rich, copy_of, mp4_opens):
    copy = copy_of(rich.path)
    mp4_opens.clear()  # copying the tree opened them
    with reader.open_shard(copy) as shard:
        list(shard.episodes())
    assert mp4_opens == []


def test_a_reference_is_stale_after_a_dictionary_changes(rich, copy_of):
    copy = copy_of(rich.path)
    with reader.open_shard(copy) as shard:
        ref = first_ref(shard)
    grow(copy / schema.DICTIONARY_DIR / "tasks.parquet")
    with reader.open_shard(copy) as fresh, pytest.raises(reader.StaleReferenceError):
        fresh.open_episode(ref)


def test_a_missing_data_file_still_fails_but_a_missing_video_does_not(rich, copy_of):
    copy = copy_of(rich.path)
    shutil.rmtree(copy / "videos")
    with reader.open_shard(copy) as shard:
        assert shard.frame_count == 18


def test_close_then_reuse_reloads_every_cache_consistently(rich):
    with reader.open_shard(rich.path) as shard:
        ref = next(shard.episodes())
        episode = shard.open_episode(ref)
        before = {
            "tables": {k: v.to_pydict() for k, v in shard.tables.items()},
            "subtasks": shard.subtasks_of(0),
            "read": episode.read(2, 3),
            "scan": list(episode.scan(1, 5, batch_size=2)),
            "annotations": episode.annotations,
        }
        shard.close()
        shard.close()
        assert {k: v.to_pydict() for k, v in shard.tables.items()} == before["tables"]
        assert "episodes" in shard.tables and shard.tables["episodes"].num_rows == 3
        assert shard.subtasks_of(0) == before["subtasks"] and episode.annotations == before["annotations"]
        again = episode.read(2, 3)
        for name, array in before["read"].items():
            assert np.array_equal(np.ma.getdata(again[name]), np.ma.getdata(array)), name
            assert np.array_equal(np.ma.getmaskarray(again[name]), np.ma.getmaskarray(array)), name
        rescanned = list(episode.scan(1, 5, batch_size=2))
        assert len(rescanned) == len(before["scan"])
        for old, new in zip(before["scan"], rescanned, strict=True):
            assert all(np.array_equal(np.ma.getdata(old[n]), np.ma.getdata(new[n])) for n in old)


def test_closing_during_a_scan_does_not_break_it(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        whole = episode.read(observations=["index"])["index"]
        stream = episode.scan(batch_size=2, observations=["index"])
        first = next(stream)
        shard.close()
        rest = [b["index"] for b in stream]
    assert np.concatenate([first["index"], *rest]).tolist() == whole.tolist()


# -- (B7) discover_episodes ---------------------------------------------------------------------------------
def test_discover_episodes_returns_every_reference_of_the_delivery(rich, stereo, tmp_path):
    shutil.copytree(rich.path, tmp_path / "a" / "rich")
    shutil.copytree(stereo.path, tmp_path / "b" / "stereo")
    refs = reader.discover_episodes(tmp_path)
    assert [r.episode_id for r in refs] == ["ep-a", "ep-b", "ep-c", "s-1", "s-2"]
    with reader.open_shard(Path(refs[3].shard)) as shard, shard.open_episode(refs[3]) as episode:
        assert episode.frame_count == 4
    assert [r.episode_id for r in reader.discover_episodes(tmp_path / "a" / "rich")] == ["ep-a", "ep-b", "ep-c"]


def test_the_same_episode_id_in_two_shards_is_ambiguous(rich, tmp_path):
    shutil.copytree(rich.path, tmp_path / "one")
    shutil.copytree(rich.path, tmp_path / "two")
    with pytest.raises(reader.AmbiguousIdentityError, match="ep-a") as caught:
        reader.discover_episodes(tmp_path)
    assert caught.value.location["shard"] == tmp_path / "two"
    assert str(tmp_path / "one") in str(caught.value)


def test_discover_episodes_honours_the_version_and_ignores_unnamed_episodes(tmp_path):
    files = [rs.PackedFile(0, 0, 0, 2, 2)]
    for version in ("v1", "v2"):
        for name in ("x", "y"):
            rs.make_packed(tmp_path / version / name, files, [rs.PackedEpisode(0, 2, 0)])
    assert len(reader.discover_episodes(tmp_path, version="v2")) == 2  # ids absent: not ambiguous
    assert len(reader.discover_episodes(tmp_path, version="latest_complete")) == 2
    assert len(reader.discover_episodes(tmp_path)) == 4


def test_the_same_episode_id_across_versions_of_a_selected_version_only(tmp_path):
    files = [rs.PackedFile(0, 0, 0, 2, 2)]
    for version in ("v1", "v2"):
        rs.make_packed(tmp_path / version / "s", files, [rs.PackedEpisode(0, 2, 0, episode_id="same")])
    assert [r.episode_id for r in reader.discover_episodes(tmp_path, version="v1")] == ["same"]
    with pytest.raises(reader.AmbiguousIdentityError):
        reader.discover_episodes(tmp_path)


def test_a_missing_delivery_raises_at_the_call(tmp_path):
    with pytest.raises(reader.ReaderError):
        reader.discover_episodes(tmp_path / "absent")
