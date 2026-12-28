# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Scan throughput and memory on a multi-row-group file. Measurements are printed and recorded only: nothing
here asserts a timing or a memory bound (run with ``-s`` to see them)."""

from __future__ import annotations

import resource
import time
import tracemalloc

import pyarrow as pa
import pytest
import reader_support as rs
from data_quality_toolkit.human1m import reader

ROWS, GROUP = 12000, 2000


@pytest.mark.parametrize("batch_size", [256, 1024, 4096])
def test_scan_throughput_and_memory(tmp_path_factory, record_property, batch_size):
    root = tmp_path_factory.mktemp("measure")
    path = rs.make_packed(root / "s", [rs.PackedFile(0, 0, 0, ROWS, GROUP)], [rs.PackedEpisode(0, ROWS, 0)])
    names = ["index", rs.POS, rs.HAND_L, rs.HAND_L_ROT]
    with reader.open_shard(path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        tracemalloc.start()
        arrow_before = pa.total_allocated_bytes()
        arrow_peak = arrow_before
        rows, started = 0, time.perf_counter()
        for batch in episode.scan(batch_size=batch_size, observations=names):
            rows += len(batch["index"])
            arrow_peak = max(arrow_peak, pa.total_allocated_bytes())
        elapsed = time.perf_counter() - started
        _, python_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert rows == ROWS  # the only assertion: the scan returned every row
    result = {
        "batch_size": batch_size,
        "rows_per_s": round(rows / elapsed),
        "numpy_peak_mib": round(python_peak / 2**20, 2),
        "arrow_peak_mib": round((arrow_peak - arrow_before) / 2**20, 2),
        "max_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    for key, value in result.items():
        record_property(key, value)
    print(f"\nscan measurement: {result}")
