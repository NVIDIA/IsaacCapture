# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Episode and shard selection, dataset revisions and unreadable episodes on Human-1M deliveries."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.refs import EpisodeRef
from sdk_support import Ep, clean_times, write_delivery, write_shard


def run(runner, **kw):
    """Run a criterion or gate coroutine to completion."""
    return asyncio.run(runner.run(**kw))


@pytest.fixture
def sharded(tmp_path):
    """shard-00 stores [ep_b, ep_a, ep_d] (not sorted), shard-c one episode."""
    write_delivery(
        tmp_path,
        {
            "shard-00": [Ep("ep_b", times=clean_times()), Ep("ep_a", times=clean_times()), Ep("ep_d", frames=4)],
            "shard-c": [Ep("ep_c", times=clean_times())],
        },
    )
    return sdk.open_dataset(tmp_path)


def test_no_id_raises(sharded):
    with pytest.raises(sdk.ValidationError):
        run(sharded.get_criterion("timestamp_integrity"))


def test_unknown_ids(sharded):
    with pytest.raises(sdk.ValidationError, match="unknown episode"):
        run(sharded.get_criterion("timestamp_integrity"), episode_id="nope")
    with pytest.raises(sdk.ValidationError):
        sharded.get_criterion("nope")
    with pytest.raises(sdk.ValidationError):
        sharded.get_gate("nope")


def test_unknown_shard_and_wrong_shard(sharded):
    with pytest.raises(sdk.ValidationError, match="unknown shard"):
        sharded.select(shard_id="zzz")
    with pytest.raises(sdk.ValidationError, match="not in shard"):
        sharded.select("ep_c", shard_id="shard-00")


def test_an_episode_is_found_inside_a_packed_shard_with_or_without_its_shard_id(sharded):
    ref = sharded.select("ep_a")
    assert ref == sharded.select("ep_a", shard_id="shard-00") and ref.shard_id == "shard-00"


def test_ambiguous_episode(sharded):
    twin = dataclasses.replace(sharded.episodes[0], shard_id="other")
    sharded.episodes.append(twin)
    sharded._reindex()
    with pytest.raises(sdk.ValidationError, match="ambiguous"):
        sharded.select(sharded.episodes[0].episode_id)


@pytest.mark.parametrize("runner", ["criterion", "gate"])
def test_shard_run_keeps_stored_order_and_the_dataset_revision(sharded, runner):
    target = sharded.get_criterion("timestamp_integrity") if runner == "criterion" else sharded.get_gate("timing")
    out = run(target, shard_id="shard-00")
    assert [e["episode_id"] for e in out["episodes"]] == ["ep_b", "ep_a", "ep_d"]
    assert out["dataset_revision"] == sharded.revision and out["shard_id"] == "shard-00"


def test_a_shard_run_evaluates_each_packed_episode_on_its_own_rows(sharded):
    out = run(sharded.get_criterion("timestamp_integrity"), shard_id="shard-00")
    rows = {e["episode_id"]: e["result"]["metrics"]["rows"] for e in out["episodes"]}
    assert rows == {"ep_b": 180, "ep_a": 180, "ep_d": 4}


def test_a_shard_run_reports_one_stale_episode_without_hiding_the_others(sharded):
    sharded.episodes[0] = dataclasses.replace(
        sharded.episodes[0], locator=dataclasses.replace(sharded.episodes[0].locator, revision="0" * 64)
    )
    sharded._reindex()
    out = run(sharded.get_criterion("timestamp_integrity"), shard_id="shard-00")
    statuses = {e["episode_id"]: e["result"]["status"] for e in out["episodes"]}
    assert statuses == {"ep_b": "error", "ep_a": "completed", "ep_d": "completed"}


def test_dataset_revision_changes_with_a_changed_shard(tmp_path):
    shard = write_shard(tmp_path / "s", [Ep("a", times=clean_times())])
    before = sdk.open_dataset(shard).revision
    data = next((shard / "data").rglob("*.parquet"))
    stat = data.stat()
    import os

    os.utime(data, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    assert sdk.open_dataset(shard).revision != before


def test_a_stale_reference_yields_an_error_result_not_an_exception(tmp_path):
    shard = write_shard(tmp_path / "s", [Ep("a", times=clean_times())])
    dataset = sdk.open_dataset(shard)
    (shard / "meta" / "info.json").write_text((shard / "meta" / "info.json").read_text() + " ")
    r = run(dataset.get_criterion("timestamp_integrity"), episode_id="a")
    assert r["status"] in ("unavailable", "error") and "different shard or revision" in r["diagnostic"]["reason"]


def test_episode_refs_in_a_dataset_are_human1m_references(sharded):
    assert all(isinstance(r, EpisodeRef) and r.reader == "human1m" for r in sharded.episodes)


def test_selection_on_a_dataset_without_shards_is_refused(sharded):
    sharded.shards.clear()
    with pytest.raises(sdk.ValidationError, match="no shards"):
        sharded.select(shard_id="shard-00")
