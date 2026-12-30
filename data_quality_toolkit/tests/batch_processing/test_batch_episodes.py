# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The batch app's view of discovery: the SDK scan under batch names, and staleness of frozen references."""

from __future__ import annotations

import os

from data_quality_toolkit.batch_processing import episodes as batch_episodes
from data_quality_toolkit.batch_processing.episodes import Episode, ScanResult, safe_name, scan, stale_reasons
from data_quality_toolkit.batch_processing.summary import scan_record
from data_quality_toolkit.sdk import discovery
from data_quality_toolkit.sdk.refs import EpisodeRef
from sdk_support import Ep, write_delivery, write_shard


def bump_mtime(path):
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))


def test_the_batch_names_are_the_sdk_discovery_objects():
    assert batch_episodes.scan is discovery.scan and scan is discovery.scan
    assert Episode is EpisodeRef and ScanResult is discovery.ScanResult and safe_name is discovery.safe_name


def test_scan_of_a_packed_delivery_keeps_every_episode_with_its_locator(tmp_path):
    write_delivery(tmp_path, {"a": [Ep("a1"), Ep("a2")], "b": [Ep("b1")]})
    result = scan(tmp_path)
    assert [e.episode_id for e in result.episodes] == ["a1", "a2", "b1"]
    assert result.shards == {"a": ["a1", "a2"], "b": ["b1"]} and result.complete
    assert [e.to_json()["locator"]["episode_index"] for e in result.episodes] == [1, 2, 1]


def test_scan_record_keeps_counts_unreadable_and_conflicts_only(tmp_path):
    write_delivery(tmp_path, {"a": [Ep("same")], "b": [Ep("same")], "c": [Ep("x")]})
    (tmp_path / "c" / "meta" / "info.json").write_text("{")
    record = scan_record(scan(tmp_path))
    assert set(record) == {"folders_visited", "episodes", "unreadable", "conflicts"}
    assert record["episodes"] == 2 and record["folders_visited"] == 3
    assert [u["path"] for u in record["unreadable"]] == [str(tmp_path / "c")]
    assert [c["episode_id"] for c in record["conflicts"]] == ["same"]


def test_stale_reasons_is_empty_for_unchanged_shards(tmp_path):
    write_delivery(tmp_path, {"a": [Ep("a1"), Ep("a2")]})
    assert stale_reasons(scan(tmp_path).episodes) == {}


def test_stale_reasons_names_only_the_episodes_of_a_changed_shard(tmp_path):
    write_delivery(tmp_path, {"a": [Ep("a1"), Ep("a2")], "b": [Ep("b1")]})
    refs = scan(tmp_path).episodes
    bump_mtime(next((tmp_path / "a" / "data").rglob("*.parquet")))
    reasons = stale_reasons(refs)
    assert sorted(reasons) == ["a1", "a2"] and all(reasons.values())


def test_stale_reasons_reports_a_shard_that_can_no_longer_be_read(tmp_path):
    shard = write_shard(tmp_path / "gone", [Ep("g1")])
    refs = scan(shard).episodes
    (shard / "meta" / "info.json").unlink()
    assert "cannot be read" in stale_reasons(refs)["g1"]


def test_safe_name_never_collides_for_different_ids():
    assert safe_name("a/b") != safe_name("a_b") and safe_name("///").startswith("episode-")
    assert safe_name(os.fsdecode(b"odd-\xff")).startswith("odd-")
