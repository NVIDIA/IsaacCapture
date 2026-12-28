# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Operation counts per request: row groups selected, tables loaded and demuxes run, never timings."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import reader_support as rs
from data_quality_toolkit.human1m import reader
from data_quality_toolkit.human1m.reader import video as video_module

BASE = 500
ROWS = 60
DATA = Path("data/chunk-000/file-000.parquet")

# (row group size, episode length): one large shared group, one group per episode, episodes crossing groups.
LAYOUTS = {"shared": (ROWS, 10), "per_episode": (10, 10), "crossing": (7, 10)}


def reference_groups(sizes, start, count):
    """The row groups holding ``[start, start + count)``, by scanning every group."""
    groups, before, begin = [], 0, None
    for g, size in enumerate(sizes):
        if before + size > start and before < start + count:
            groups.append(g)
            begin = before if begin is None else begin
        before += size
    return groups, begin


def build(tmp_path, group, length, *, base=BASE, edit=None):
    episodes = [rs.PackedEpisode(i, length, base + i * length) for i in range(ROWS // length)]
    return rs.make_packed(tmp_path / "s", [rs.PackedFile(0, 0, base, ROWS, group)], episodes, edit=edit)


def sizes_of(path):
    meta = pq.ParquetFile(path / DATA).metadata
    return [meta.row_group(g).num_rows for g in range(meta.num_row_groups)]


@pytest.mark.parametrize("base", [0, BASE])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_range_selects_exactly_the_intersecting_groups(tmp_path, layout, base):
    group, length = LAYOUTS[layout]
    path = build(tmp_path, group, length, base=base)
    sizes = sizes_of(path)
    with reader.open_shard(path) as shard:
        for start in range(ROWS + 1):
            for count in range(ROWS - start + 1):
                _, groups, begin, first = shard._select(path / DATA, base + start, count, {})
                expected, expected_begin = reference_groups(sizes, start, count)
                assert (groups, begin, first) == (expected, expected_begin, start), (start, count)


def test_exact_boundaries_and_empty_ranges_select_no_neighbour(tmp_path):
    path = build(tmp_path, 10, 10)
    with reader.open_shard(path) as shard:
        select = lambda first, count: shard._select(path / DATA, BASE + first, count, {})[1]  # noqa: E731
        assert select(10, 10) == [1]  # exactly one group
        assert select(10, 11) == [1, 2]  # one row into the next
        assert select(9, 2) == [0, 1]  # straddles a boundary
        assert select(10, 0) == []  # empty at a boundary
        assert select(0, ROWS) == list(range(6))
        for first, count in ((-1, 1), (ROWS, 1), (0, ROWS + 1)):
            with pytest.raises(reader.ShardFormatError, match="lie outside"):
                select(first, count)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_each_episode_reads_only_its_groups_and_looks_up_the_base_once(tmp_path, monkeypatch, layout):
    group, length = LAYOUTS[layout]
    path = build(tmp_path, group, length)
    sizes = sizes_of(path)
    visited, single = [], []
    real_groups, real_single = pq.ParquetFile.read_row_groups, pq.ParquetFile.read_row_group

    def read_groups(self, row_groups, columns=None, *args, **kwargs):
        visited.append(list(row_groups))
        return real_groups(self, row_groups, columns, *args, **kwargs)

    def read_one(self, i, columns=None, *args, **kwargs):
        single.append(i)
        return real_single(self, i, columns, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", read_groups)
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", read_one)
    with reader.open_shard(path) as shard:
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:
                rows = episode.read(observations=["index"])
            start = ref.dataset_from - BASE
            assert rows["index"].tolist() == list(range(ref.dataset_from, ref.dataset_to))
            assert visited[-1] == reference_groups(sizes, start, ref.frame_count)[0]
    assert single == [0]
    assert len(visited) == ROWS // length
    if layout == "per_episode":
        assert all(len(v) == 1 for v in visited)


def test_a_changed_index_still_fails_validation(tmp_path):
    def edit(table):
        values = table.column("index").to_pylist()
        values[15] = 9999
        return rs.replace_column(table, "index", pa.array(values, pa.int64()))

    path = build(tmp_path, 7, 10, edit=edit)
    with reader.open_shard(path) as shard:
        first, second, *_ = shard.episodes()
        with shard.open_episode(first) as episode:
            assert episode.read(observations=["index"])["index"].shape == (10,)
        with shard.open_episode(second) as episode, pytest.raises(reader.ShardFormatError, match="index"):
            episode.read(observations=["index"])


class TableReads:
    def __init__(self, monkeypatch):
        self.names: list[str] = []
        real = pq.read_table

        def read_table(source, *args, **kwargs):
            self.names.append(Path(str(source)).stem)
            return real(source, *args, **kwargs)

        monkeypatch.setattr(pq, "read_table", read_table)


def test_labels_and_subtasks_load_only_their_own_dictionary(tmp_path, monkeypatch):
    reads = TableReads(monkeypatch)
    with reader.open_shard(build(tmp_path, 10, 10)) as shard:
        reads.names.clear()
        assert shard.labels("tasks", "task") == {0: "wipe"}
        assert reads.names == ["tasks"]
        shard.labels("tasks", "task")
        assert shard.labels("scenes", "scene") == {0: "scene zero"}
        assert reads.names == ["tasks", "scenes"]
        assert shard.subtasks_of(0) == []
        assert reads.names == ["tasks", "scenes", "subtasks"]
        assert "environments" not in reads.names
        assert set(shard.tables) == {"episodes", "tasks", "environments", "scenes", "subtasks"}
        assert sorted(reads.names) == ["environments", "scenes", "subtasks", "tasks"]
        shard.tables  # noqa: B018
        assert len(reads.names) == 4


def test_a_missing_dictionary_fails_only_when_asked_for(tmp_path):
    path = build(tmp_path, 10, 10)
    (path / "meta" / "chunk_000" / "scenes.parquet").write_bytes(b"not parquet")
    with reader.open_shard(path) as shard:
        assert shard.labels("tasks", "task") == {0: "wipe"}
        with pytest.raises(reader.ShardFormatError, match="scenes.parquet"):
            shard.labels("scenes", "scene")


def fake_ref(tmp_path):
    shard = SimpleNamespace(_media={}, _lock=threading.RLock())
    return SimpleNamespace(_shard=shard, filename=tmp_path / "a.mp4")


def test_concurrent_first_timing_loads_demux_once(tmp_path, monkeypatch):
    ref = fake_ref(tmp_path)
    demuxes, started, release = [], threading.Event(), threading.Event()

    def demux(r):
        demuxes.append(r.filename)
        started.set()
        release.wait(5)
        return "timing"

    monkeypatch.setattr(video_module, "_demux_timing", demux)
    results = []
    threads = [threading.Thread(target=lambda: results.append(video_module._file_timing(ref))) for _ in range(4)]
    for t in threads:
        t.start()
    assert started.wait(5)
    release.set()
    for t in threads:
        t.join(5)
    assert results == ["timing"] * 4 and len(demuxes) == 1
    assert video_module._file_timing(ref) == "timing" and len(demuxes) == 1  # cached afterwards


def test_a_failed_demux_is_not_cached(tmp_path, monkeypatch):
    ref = fake_ref(tmp_path)
    attempts = []

    def demux(r):
        attempts.append(1)
        if len(attempts) == 1:
            raise reader.MediaError("boom")
        return "timing"

    monkeypatch.setattr(video_module, "_demux_timing", demux)
    with pytest.raises(reader.MediaError):
        video_module._file_timing(ref)
    assert video_module._file_timing(ref) == "timing" and len(attempts) == 2
