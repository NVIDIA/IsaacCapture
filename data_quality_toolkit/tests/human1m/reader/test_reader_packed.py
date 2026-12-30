# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Hand-made packed shards (pyarrow and json only): episodes that start partway through shared data files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import reader_support as rs
from data_quality_toolkit.human1m import reader

MAIN, WRIST = "observation.images.main", "observation.images.wrist_left"
ROW_GROUP = 5


def packed(tmp_path):
    """Two data files with nonzero first global indices, three episodes in two episode-table files.

    File (0, 0) holds global rows 1000..1011; rows 1000..1002 belong to no episode, episode 7 starts at 1003 inside
    the first row group and episode 2 follows it. File (1, 2) holds rows 5000..5004, all episode 9."""
    files = [rs.PackedFile(0, 0, 1000, 12, ROW_GROUP), rs.PackedFile(1, 2, 5000, 5, ROW_GROUP)]
    episodes = [
        rs.PackedEpisode(
            7,
            6,
            1003,
            episode_id="e7",
            videos={MAIN: (0, 4, 12.5, 12.7), WRIST: (1, 6, 3.0, 3.2)},
            table_file=(0, 0),
        ),
        rs.PackedEpisode(
            2,
            3,
            1009,
            episode_id="e2",
            videos={MAIN: (0, 4, 12.7, 12.8), WRIST: (1, 7, 0.0, 0.1)},
            table_file=(0, 0),
        ),
        rs.PackedEpisode(
            9,
            5,
            5000,
            chunk=1,
            file=2,
            episode_id="e9",
            videos={MAIN: (2, 11, 0.0, 0.2), WRIST: (3, 12, 9.0, 9.2)},
            table_file=(1, 3),
        ),
    ]
    return rs.make_packed(tmp_path / "shard", files, episodes), episodes


def open_episode(shard, index):
    ref = next(r for r in shard.episodes() if r.episode_index == index)
    return ref, shard.open_episode(ref)


def test_an_episode_starting_partway_into_a_file_reads_its_own_rows(tmp_path):
    path, _ = packed(tmp_path)
    with reader.open_shard(path) as shard:
        for index, first in ((7, 1003), (2, 1009), (9, 5000)):
            _, episode = open_episode(shard, index)
            rows = episode.read()
            n = episode.frame_count
            assert rows["index"].tolist() == list(range(first, first + n))
            assert rows["frame_index"].tolist() == list(range(n))
            assert set(rows["episode_index"].tolist()) == {index}
            expected = np.array([rs.packed_values(g)[rs.POS] for g in range(first, first + n)], np.float32)
            assert np.array_equal(rows[rs.POS], expected)
            hands = np.array([rs.packed_values(g)[rs.HAND_L] for g in range(first, first + n)], np.float32)
            hands = hands.reshape(n, 21, 3)
            assert rows[rs.HAND_L].shape == (n, 21, 3) and np.array_equal(rows[rs.HAND_L], hands)


def test_sub_ranges_cross_row_group_boundaries(tmp_path):
    path, _ = packed(tmp_path)
    with reader.open_shard(path) as shard:
        _, episode = open_episode(shard, 7)  # global 1003..1008: row groups 0 (1000..1004) and 1 (1005..1009)
        for first, count in ((0, 1), (1, 1), (1, 3), (2, 4), (5, 1), (0, 6)):
            rows = episode.read(first, count, observations=["index", rs.LEFT_CONF])
            want = list(range(1003 + first, 1003 + first + count))
            assert rows["index"].tolist() == want
            assert rows[rs.LEFT_CONF].tolist() == [0.125 * (g % 8) for g in want]
        for size in (1, 2, 4, 5):
            got = np.concatenate([b["index"] for b in episode.scan(batch_size=size)])
            assert got.tolist() == list(range(1003, 1009))


def test_the_second_file_has_its_own_first_index(tmp_path):
    path, _ = packed(tmp_path)
    with reader.open_shard(path) as shard:
        _, episode = open_episode(shard, 9)
        assert episode.read(2, 2)["index"].tolist() == [5002, 5003]
        assert episode.ref.data_chunk == 1 and episode.ref.data_file == 2


def test_episode_refs_report_their_stored_locations_in_stored_order(tmp_path):
    path, _ = packed(tmp_path)
    with reader.open_shard(path) as shard:
        refs = list(shard.episodes())
        assert [r.episode_index for r in refs] == [7, 2, 9]  # table order, not sorted by index
        assert [(r.data_chunk, r.data_file, r.dataset_from, r.dataset_to) for r in refs] == [
            (0, 0, 1003, 1009),
            (0, 0, 1009, 1012),
            (1, 2, 5000, 5005),
        ]
        assert [r.frame_count for r in refs] == [6, 3, 5] and shard.frame_count == 14
        assert [r.episode_id for r in refs] == ["e7", "e2", "e9"]
        assert [r.episode_index for r in shard.episodes(lambda r: r.frame_count > 3)] == [7, 9]


def test_video_refs_use_each_views_own_chunk_file_and_timestamps(tmp_path):
    path, _ = packed(tmp_path)
    root = Path(path).resolve()
    with reader.open_shard(path) as shard:
        _, e7 = open_episode(shard, 7)
        main, wrist = e7.videos[MAIN], e7.videos[WRIST]
        assert main.filename == root / "videos" / MAIN / "chunk-000" / "file-004.mp4"
        assert wrist.filename == root / "videos" / WRIST / "chunk-001" / "file-006.mp4"
        assert (main.start_s, main.end_s) == (12.5, 12.7) and (wrist.start_s, wrist.end_s) == (3.0, 3.2)
        assert main.frame_count == wrist.frame_count == 6
        _, e9 = open_episode(shard, 9)
        assert e9.videos[MAIN].filename == root / "videos" / MAIN / "chunk-002" / "file-011.mp4"
        assert e9.videos[WRIST].filename == root / "videos" / WRIST / "chunk-003" / "file-012.mp4"
        assert (e9.videos[WRIST].start_s, e9.videos[WRIST].end_s) == (9.0, 9.2)
        _, e2 = open_episode(shard, 2)
        assert e2.videos[MAIN].filename == main.filename  # two episodes can share one MP4
        assert (e2.videos[MAIN].start_s, e2.videos[MAIN].end_s) == (12.7, 12.8)
        assert e2.reference_view == MAIN


def test_nothing_in_a_hand_made_shard_needs_an_mp4(tmp_path):
    path, _ = packed(tmp_path)
    assert not list(Path(path).rglob("*.mp4"))
    with reader.open_shard(path) as shard:
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:
                assert all(not v.filename.exists() for v in episode.videos.values())


def test_multiple_episode_table_files_are_concatenated_in_path_order(tmp_path):
    path, _ = packed(tmp_path)
    assert len(list((path / "meta" / "episodes").glob("chunk-*/file-*.parquet"))) == 2
    with reader.open_shard(path) as shard:
        assert shard.tables["episodes"].num_rows == 3


def test_a_field_declared_unavailable_and_absent_from_the_file_is_all_masked(tmp_path):
    files = [rs.PackedFile(0, 0, 40, 6, 4)]
    episodes = [rs.PackedEpisode(0, 6, 40, unavailable=(rs.LEFT_CONF, rs.LEFT_MASK))]
    path = rs.make_packed(tmp_path / "s", files, episodes, drop_columns=(rs.LEFT_CONF, rs.LEFT_MASK))
    with reader.open_shard(path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        rows = episode.read(1, 4)
    for name, dtype in ((rs.LEFT_CONF, np.float32), (rs.LEFT_MASK, np.int64)):
        assert isinstance(rows[name], np.ma.MaskedArray) and rows[name].dtype == dtype
        assert rows[name].shape == (4,) and np.ma.getmaskarray(rows[name]).all()
    assert rows["index"].tolist() == [41, 42, 43, 44]


def test_an_all_null_unavailable_field_is_masked_and_nullable_strings_mix_nulls_and_values(tmp_path):
    files = [rs.PackedFile(0, 0, 96, 8, 3)]
    episodes = [rs.PackedEpisode(0, 8, 96, unavailable=(rs.LEFT_CONF,))]
    nulls = {rs.LEFT_CONF: tuple(range(96, 104)), "scene_id": (97, 98, 102)}
    path = rs.make_packed(tmp_path / "s", files, episodes, nulls=nulls)
    with reader.open_shard(path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        rows = episode.read(observations=[rs.LEFT_CONF, "scene_id", rs.LEFT_MASK])
    conf = rows[rs.LEFT_CONF]
    assert isinstance(conf, np.ma.MaskedArray) and conf.dtype == np.float32 and np.ma.getmaskarray(conf).all()
    scene = rows["scene_id"]
    assert np.ma.getmaskarray(scene).tolist() == [False, True, True, False, False, False, True, False]
    assert scene.count() == 5 and scene[0] == "scene-0"
    assert not np.ma.getmaskarray(rows[rs.LEFT_MASK]).any()  # a stored value next to masked ones stays data
