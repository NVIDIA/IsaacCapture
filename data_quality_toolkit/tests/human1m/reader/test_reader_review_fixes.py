# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Metadata row ownership, null or negative locators, vector null handling and the cached video timing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import reader_support as rs
from data_quality_toolkit.human1m import reader
from data_quality_toolkit.human1m.reader import video as video_module
from data_quality_toolkit.human1m.reader._columns import Field, to_numpy


def first_ref(shard):
    return next(shard.episodes())


def assert_located(error, path, **extra):
    assert error.location["shard"] == Path(path).resolve()
    assert str(Path(path).resolve()) in str(error)
    for key, value in extra.items():
        assert error.location[key] == value, (key, error.location)


def two_episodes(tmp_path, *, split_files=False, **kwargs):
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


# -- 1. Episode.metadata verifies row ownership ------------------------------------------------------------------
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

    def swap(table):
        names = ["dataset_from_index", "dataset_to_index"]
        if split:
            names += ["data/chunk_index", "data/file_index"]
        for name in names:
            values = table.column(name).to_pylist()
            values[0], values[1] = values[1], values[0]
            table = rs.replace_column(table, name, pa.array(values, table.schema.field(name).type))
        return table

    rs.edit_episode_table(path, swap)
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


# -- 3. to_numpy: width checks before null handling; masks land in the right rows ----------------------------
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


# -- 4. dense vectors --------------------------------------------------------------------------------------------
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


def test_unavailable_fields_are_fully_masked_with_the_full_shape(tmp_path):
    files = [rs.PackedFile(0, 0, 40, 6, 4)]
    episodes = [rs.PackedEpisode(0, 6, 40, unavailable=(rs.LEFT_CONF, rs.HAND_L))]
    path = rs.make_packed(tmp_path / "s", files, episodes, drop_columns=(rs.LEFT_CONF, rs.HAND_L))
    with reader.open_shard(path) as shard, shard.open_episode(first_ref(shard)) as episode:
        rows = episode.read(observations=[rs.LEFT_CONF, rs.HAND_L, rs.POS])
    assert rows[rs.LEFT_CONF].mask.shape == (6,) and rows[rs.LEFT_CONF].mask.all()
    assert rows[rs.HAND_L].mask.shape == (6, 21, 3) and rows[rs.HAND_L].mask.all()
    assert type(rows[rs.POS]) is np.ndarray


# -- 5. cached presentation times --------------------------------------------------------------------------------
pytest.importorskip("av")
MAIN, WRIST = "observation.images.main", "observation.images.wrist_left"
N = 12
TICKS = [i * rs.STEP for i in range(N)]


def video_shard(tmp_path, lo_tick, hi_tick, frames):
    root = tmp_path / "s"
    rs.encode_pts_mp4(root / "videos" / MAIN / "chunk-000" / "file-000.mp4", TICKS)
    videos = {MAIN: (0, 0, lo_tick / rs.TICKS_PER_S, hi_tick / rs.TICKS_PER_S)}
    rs.make_packed(
        root,
        [rs.PackedFile(0, 0, 0, frames, 8)],
        [rs.PackedEpisode(0, frames, 0, videos=videos)],
        video_names=(MAIN,),
    )
    return root


def test_repeated_frame_reads_open_the_timing_once(tmp_path, monkeypatch):
    root = video_shard(tmp_path, TICKS[2], TICKS[8], 6)
    calls = []
    real = video_module._open
    monkeypatch.setattr(video_module, "_open", lambda ref, **extra: (calls.append(extra), real(ref, **extra))[1])
    with reader.open_shard(root) as shard, shard.open_episode(first_ref(shard)) as episode:
        video = episode.videos[MAIN]
        for k in (0, 3, 5, 1, 0):
            video.read_frame(k)
        video.timestamps()
        video.read()
    timing_opens = [e for e in calls if not e]
    assert len(timing_opens) == 1
    assert len(calls) - 1 == 6  # a decode open per read_frame and for read(); timestamps() decodes nothing
    (ticks, base, seconds) = next(iter(shard._media.values())) if shard._media else (None, None, None)
    assert shard._media == {} or len(ticks) == N  # closed shard may drop the cache


def test_the_cache_holds_ticks_time_base_and_seconds(tmp_path):
    root = video_shard(tmp_path, TICKS[2], TICKS[8], 6)
    with reader.open_shard(root) as shard, shard.open_episode(first_ref(shard)) as episode:
        episode.videos[MAIN].timestamps()
        ((ticks, base, seconds),) = shard._media.values()
        assert ticks.tolist() == TICKS and np.array_equal(seconds, ticks * float(base))


def test_a_picture_exactly_at_the_start_is_included_and_at_the_end_excluded(tmp_path):
    root = video_shard(tmp_path, TICKS[3], TICKS[7], 4)
    with reader.open_shard(root) as shard, shard.open_episode(first_ref(shard)) as episode:
        stamps = episode.videos[MAIN].timestamps()
    assert stamps == pytest.approx([t / rs.TICKS_PER_S for t in TICKS[3:7]], abs=1e-12) and len(stamps) == 4


def test_a_bound_one_microsecond_inside_either_edge_keeps_the_same_pictures(tmp_path):
    # start_s a hair late would drop picture 3; the 1e-6 s tolerance keeps it, and a hair-early end keeps 7 out
    root = video_shard(tmp_path, TICKS[3], TICKS[7], 4)
    for low, high in ((-5e-7, -5e-7), (5e-7, 5e-7)):
        info = root / "meta" / "episodes"
        file = next(info.glob("chunk-*/file-*.parquet"))
        table = pq.read_table(file)
        for name, delta in ((f"videos/{MAIN}/from_timestamp", low), (f"videos/{MAIN}/to_timestamp", high)):
            values = [v + delta for v in table.column(name).to_pylist()]
            table = rs.replace_column(table, name, pa.array(values, pa.float64()))
        pq.write_table(table, file)
        with reader.open_shard(root) as shard, shard.open_episode(first_ref(shard)) as episode:
            assert len(episode.videos[MAIN].timestamps()) == 4
