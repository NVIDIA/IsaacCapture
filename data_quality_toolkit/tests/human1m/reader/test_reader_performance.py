# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Work done per read: only the requested columns, only the overlapping row groups, no decoder imported."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import reader_support as rs
from data_quality_toolkit.human1m import reader

REPO_ROOT = Path(__file__).resolve().parents[4]
GROUP = 10
BASE = 500
FIRST = BASE + 25  # episode starts inside the third row group
FRAMES = 25  # rows 525..549: groups 2, 3 and 4


@pytest.fixture
def many_groups(tmp_path):
    files = [rs.PackedFile(0, 0, BASE, 100, GROUP)]
    # Nulls in a required column of a group no episode read touches: a read that stays out of it never notices.
    nulls = {rs.RIGHT_CONF: (BASE + 3, BASE + 95)}
    path = rs.make_packed(tmp_path / "s", files, [rs.PackedEpisode(1, FRAMES, FIRST)], nulls=nulls)
    assert pq.ParquetFile(path / "data/chunk-000/file-000.parquet").num_row_groups == 10
    return path


class Calls:
    def __init__(self, monkeypatch):
        self.groups: list[tuple[list[int], list[str]]] = []
        self.single: list[tuple[int, list[str]]] = []
        calls = self
        real_groups, real_single = pq.ParquetFile.read_row_groups, pq.ParquetFile.read_row_group

        def read_groups(self, row_groups, columns=None, *args, **kwargs):
            calls.groups.append((list(row_groups), list(columns)))
            return real_groups(self, row_groups, columns, *args, **kwargs)

        def read_one(self, i, columns=None, *args, **kwargs):
            calls.single.append((i, list(columns)))
            return real_single(self, i, columns, *args, **kwargs)

        monkeypatch.setattr(pq.ParquetFile, "read_row_groups", read_groups)
        monkeypatch.setattr(pq.ParquetFile, "read_row_group", read_one)


@pytest.fixture
def calls(monkeypatch):
    return Calls(monkeypatch)


def test_only_requested_columns_are_read(many_groups, calls):
    with reader.open_shard(many_groups) as shard, shard.open_episode(next(shard.episodes())) as episode:
        rows = episode.read(observations=["timestamp", rs.POS])
        assert list(rows) == ["timestamp", rs.POS]
    assert calls.groups == [([2, 3, 4], ["timestamp", rs.POS])]
    assert calls.single == [(0, ["index"])]  # the file's first global index, from its first row group


def test_only_overlapping_row_groups_are_read_and_the_base_is_looked_up_once(many_groups, calls):
    with reader.open_shard(many_groups) as shard, shard.open_episode(next(shard.episodes())) as episode:
        for first, count, groups in ((0, 3, [2]), (4, 2, [2, 3]), (20, 5, [4]), (9, 2, [3]), (0, 25, [2, 3, 4])):
            calls.groups.clear()
            rows = episode.read(first, count, observations=["index"])
            assert rows["index"].tolist() == list(range(FIRST + first, FIRST + first + count))
            assert [g for g, _ in calls.groups] == [groups]
    assert calls.single == [(0, ["index"])]


def test_scan_reads_each_batch_from_its_own_groups(many_groups, calls):
    with reader.open_shard(many_groups) as shard, shard.open_episode(next(shard.episodes())) as episode:
        batches = list(episode.scan(batch_size=10, observations=["timestamp"]))
    assert [len(b["timestamp"]) for b in batches] == [10, 10, 5]
    assert [g for g, _ in calls.groups] == [[2, 3], [3, 4], [4]]
    assert all(columns == ["timestamp"] for _, columns in calls.groups)


def test_reading_everything_asks_for_every_stored_column_once(many_groups, calls):
    with reader.open_shard(many_groups) as shard, shard.open_episode(next(shard.episodes())) as episode:
        episode.read()
        assert len(calls.groups) == 1
        assert set(calls.groups[0][1]) == set(episode.observations)


def test_unused_row_groups_are_never_decoded(many_groups):
    """Groups 0 and 9 hold nulls in a required column; reading the episode's groups succeeds."""
    with reader.open_shard(many_groups) as shard, shard.open_episode(next(shard.episodes())) as episode:
        assert episode.read(observations=[rs.RIGHT_CONF])[rs.RIGHT_CONF].shape == (FRAMES,)


def test_metadata_reads_one_row_of_the_few_context_columns(many_groups, calls):
    with reader.open_shard(many_groups) as shard, shard.open_episode(next(shard.episodes())) as episode:
        meta = episode.metadata
    assert meta["task"] == "wipe" and meta["scene_id"] == "scene-1"
    assert [g for g, _ in calls.groups] == [[2]]
    assert set(calls.groups[0][1]) <= {
        "task_index",
        "environment_index",
        "scene_index",
        "scene_id",
        "collector_id",
    }


def test_zero_frame_reads_touch_no_data(many_groups, calls):
    with reader.open_shard(many_groups) as shard, shard.open_episode(next(shard.episodes())) as episode:
        episode.read(FRAMES)
        episode.read(3, 0)
        list(episode.scan(FRAMES))
    assert calls.groups == [] and calls.single == []


def test_a_large_scan_stays_within_its_batches(tmp_path):
    files = [rs.PackedFile(0, 0, 0, 5000, 1000)]
    path = rs.make_packed(tmp_path / "s", files, [rs.PackedEpisode(0, 5000, 0)])
    with reader.open_shard(path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        sizes = [len(b["index"]) for b in episode.scan(batch_size=1024, observations=["index", rs.HAND_L])]
    assert sizes == [1024] * 4 + [904]


def test_importing_the_reader_loads_no_decoder_or_writer():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import data_quality_toolkit.human1m.reader as r;"
        "banned = ('cv2', 'av', 'decord', 'torch', 'torchvision', 'imageio', 'ffmpeg', 'PIL', 'pandas');"
        "bad = [m for m in sys.modules if m.split('.')[0] in banned or "
        "m.startswith(('data_quality_toolkit.human1m.writer', 'data_quality_toolkit.sdk', "
        "'data_quality_toolkit.batch_processing'))];"
        "assert not bad, bad;"
        "assert r.open_shard and r.discover_shards"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(REPO_ROOT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_opening_and_reading_a_shard_still_loads_no_decoder(rich):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from data_quality_toolkit.human1m import reader;"
        "s = reader.open_shard(sys.argv[2]);"
        "e = s.open_episode(next(s.episodes()));"
        "e.read(); e.videos; e.calibration; e.annotations; e.metadata;"
        "bad = [m for m in ('cv2', 'av', 'decord', 'torch', 'torchvision', 'imageio') if m in sys.modules];"
        "assert not bad, bad"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(REPO_ROOT), str(rich.path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
