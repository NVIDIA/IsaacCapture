# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Operation counts of the writer over many short episodes (ID-set upkeep, staging schema, row-count reads)."""

from __future__ import annotations

import time

import pyarrow as pa
import pyarrow.parquet as pq
from data_quality_toolkit.human1m.writer import tables
from support import add_episode, calibration, close, make_world, metadata, write_frames

EPISODES = 1000


class CountingSet(set):
    adds = 0

    def add(self, item):
        type(self).adds += 1
        super().add(item)


def test_episode_id_set_is_kept_and_extended_only_by_accepted_ids(tmp_path):
    world = make_world(tmp_path)
    shard = world.shard
    kept = CountingSet()
    CountingSet.adds = 0
    shard._episode_ids = kept
    for i in range(EPISODES):
        shard.begin_episode(metadata(f"ep-{i}"), calibration()).end_episode()
    assert shard._episode_ids is kept
    assert CountingSet.adds == EPISODES
    assert len(shard.episodes) == EPISODES
    assert shard.begin_episode(metadata("ep-7"), calibration()) is None
    assert [f.message for f in world.of(code="episode.duplicate")] == ["episode ep-7 already exists in this shard"]
    assert CountingSet.adds == EPISODES  # a refused ID is not added


def test_staging_schema_built_once_per_shard(tmp_path, monkeypatch):
    builds = []
    real = pa.schema
    monkeypatch.setattr(pa, "schema", lambda *a, **k: builds.append(1) or real(*a, **k))
    world = make_world(tmp_path)
    for i in range(EPISODES):
        episode = world.shard.begin_episode(metadata(f"ep-{i}"), calibration())
        while True:
            try:
                write_frames(episode, 1)
                break
            except BlockingIOError:
                time.sleep(0.001)
        episode.end_episode()
    world.shard._await_deliveries()
    staging_builds = len(builds)
    assert world.shard.staging_schema is not None
    baseline = len(builds)
    tables._staging_schema(world.shard)
    assert len(builds) == baseline  # cached: asking again builds nothing
    assert staging_builds < EPISODES  # not one build per flush


def test_self_check_reads_parquet_metadata_not_the_episode_table(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    reads = []
    real = pq.read_table
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: reads.append(str(a[0])) or real(*a, **k))
    close(world, add_episode(world, "ep-0", 3))
    assert world.published is not None
    assert not [p for p in reads if "meta/episodes" in p]
