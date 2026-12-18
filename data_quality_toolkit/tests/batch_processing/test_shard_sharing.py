# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shards are opened a constant number of times per shard, however many episodes and criteria use them.

Results can be right with thousands of redundant opens, so these tests count opens at the public entry points."""

from __future__ import annotations

import asyncio
import os

import pytest
from batch_support import quiet_progress
from data_quality_toolkit import sdk
from data_quality_toolkit.batch_processing.app import EXIT_OK, start_run
from data_quality_toolkit.batch_processing.processes import default_registry
from data_quality_toolkit.human1m import reader
from data_quality_toolkit.sdk.errors import EvidenceUnavailable, StaleReference
from data_quality_toolkit.sdk.readers import human1m
from sdk_support import Ep, clean_times, profile, write_delivery, write_shard

PROFILE = profile(60.0)


@pytest.fixture
def opens(monkeypatch):
    """The paths opened through ``reader.open_shard``, in order."""
    seen: list[str] = []
    real = reader.open_shard

    def counting(path, *args, **kwargs):
        seen.append(str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(reader, "open_shard", counting)
    return seen


def _episodes(n, prefix="e"):
    return [Ep(f"{prefix}{i}", times=clean_times()) for i in range(n)]


@pytest.mark.parametrize("count", [3, 12])
def test_a_gate_over_a_shard_opens_it_a_constant_number_of_times(tmp_path, opens, count):
    shard = write_shard(tmp_path / "s", _episodes(count))
    dataset = sdk.open_dataset(shard, PROFILE)
    del opens[:]
    asyncio.run(dataset.get_gate("timing").run(shard_id=dataset.episodes[0].shard_id))
    assert len(opens) == 2  # the evaluation, and the check afterwards that the files still match


def test_a_single_episode_gate_opens_its_shard_once_for_every_member(tmp_path, opens):
    shard = write_shard(tmp_path / "s", _episodes(2))
    dataset = sdk.open_dataset(shard, PROFILE)
    del opens[:]
    asyncio.run(dataset.get_gate("timing").run(episode_id="e0"))
    assert len(opens) == 2


def test_a_shard_changed_during_a_run_is_reported_not_accepted(tmp_path, monkeypatch):
    shard = write_shard(tmp_path / "s", _episodes(2))
    dataset = sdk.open_dataset(shard, PROFILE)
    real = human1m.read

    def touching(ref, scope=None, **kwargs):
        data = real(ref, scope, **kwargs)
        target = next((shard / "data").rglob("*.parquet"))
        stat = target.stat()
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
        return data

    monkeypatch.setattr(human1m, "read", touching)
    with pytest.raises(StaleReference, match="changed while"):
        asyncio.run(dataset.get_criterion("timestamp_integrity").run(episode_id="e0"))


@pytest.mark.parametrize("count", [3, 9])
def test_a_batch_run_opens_each_shard_a_constant_number_of_times(tmp_path, opens, count):
    root = write_delivery(tmp_path / "delivery", {"a": _episodes(count, "a"), "b": _episodes(count, "b")})
    registry = default_registry(PROFILE)
    code, _ = start_run(
        root, tmp_path / "work", ["inventory", "timing"], registry, run_id="r", progress=quiet_progress()
    )
    assert code == EXIT_OK
    per_shard = {p: opens.count(p) for p in set(opens)}
    assert len(per_shard) == 2 and max(per_shard.values()) <= 3  # discovery, the run, the check afterwards


@pytest.mark.parametrize("touch", [True, False])
def test_a_product_of_a_shard_changed_during_a_run_is_never_published(tmp_path, monkeypatch, touch):
    root = write_delivery(tmp_path / "delivery", {"a": _episodes(2, "a")})
    shard = next((tmp_path / "delivery").rglob("data")).parent
    real = human1m.read

    def touching(ref, scope=None, **kwargs):
        data = real(ref, scope, **kwargs)
        target = next((shard / "data").rglob("*.parquet"))
        stat = target.stat()
        if touch:
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
        return data

    monkeypatch.setattr(human1m, "read", touching)
    registry = default_registry(PROFILE)
    start_run(root, tmp_path / "work", ["timing"], registry, run_id="r", progress=quiet_progress())
    published = list((tmp_path / "work" / "artifacts").rglob("manifest.json"))
    assert bool(published) is (not touch)


def test_a_prepared_product_is_invisible_until_committed_and_a_rival_survives_a_discard(tmp_path):
    from data_quality_toolkit.batch_processing.artifacts import ArtifactStore
    from data_quality_toolkit.batch_processing.registry import Payload, ProcessResult

    store = ArtifactStore(tmp_path / "work")

    def prepared():
        staged = store.stage()
        (staged / "f.txt").write_text("x")
        return store.prepare(
            staged,
            episode_id="e",
            process="p",
            key="k",
            result=ProcessResult((Payload("f.txt", "text"),)),
            details={},
        )

    first, second = prepared(), prepared()
    assert store.lookup("e", "p", "k") is None
    committed = store.commit(first)
    assert store.lookup("e", "p", "k") is not None
    assert store.commit(second).directory == committed.directory
    store.discard(prepared().directory)
    assert store.lookup("e", "p", "k") is not None


def test_a_stalled_first_job_does_not_hold_the_other_shards_open(tmp_path, monkeypatch):
    import threading

    from data_quality_toolkit.batch_processing.app import RunSettings

    shards = {f"s{i}": _episodes(2, f"s{i}") for i in range(8)}
    root = write_delivery(tmp_path / "delivery", shards)
    live, peak, lock = set(), [0], threading.Lock()
    real_open, real_close = reader.open_shard, reader.Shard.close

    def opening(path, *args, **kwargs):
        shard = real_open(path, *args, **kwargs)
        with lock:
            live.add(id(shard))
            peak[0] = max(peak[0], len(live))
        return shard

    def closing(self):
        with lock:
            live.discard(id(self))
        return real_close(self)

    monkeypatch.setattr(reader, "open_shard", opening)
    monkeypatch.setattr(reader.Shard, "close", closing)
    stalled, release = threading.Event(), threading.Event()
    real_read = human1m.read
    first = []

    def reading(ref, scope=None, **kwargs):
        if not first:
            first.append(ref)
            stalled.set()
            release.wait(10)  # the first job parks until the others have gone by
        return real_read(ref, scope, **kwargs)

    monkeypatch.setattr(human1m, "read", reading)
    timer = threading.Timer(3.0, release.set)
    timer.start()
    code, _ = start_run(
        root,
        tmp_path / "work",
        ["timing"],
        default_registry(PROFILE),
        run_id="r",
        progress=quiet_progress(),
        settings=RunSettings(workers=2),
    )
    timer.cancel()
    assert code == EXIT_OK and stalled.is_set()
    assert peak[0] <= 3  # the parked shard, the one being worked, and one being released


def _touch_a_shard_after_the_scan(monkeypatch, delivery, shard_name):
    """Advance a Parquet file's mtime of ``shard_name`` right after the real scan, as a concurrent writer would."""
    from data_quality_toolkit.batch_processing import app

    real = app.scan

    def scanning(*args, **kwargs):
        found = real(*args, **kwargs)
        for target in (delivery / shard_name).rglob("*.parquet"):
            stat = target.stat()
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
        return found

    monkeypatch.setattr(app, "scan", scanning)


def _summary(tmp_path, run_id):
    import json

    return json.loads((tmp_path / "work" / "runs" / run_id / "summary.json").read_text())


def _run(tmp_path, root, targets, run_id):
    return start_run(
        root, tmp_path / "work", targets, default_registry(PROFILE), run_id=run_id, progress=quiet_progress()
    )


def test_a_cache_only_run_over_unchanged_sources_still_completes_with_every_job_reused(tmp_path):
    root = write_delivery(tmp_path / "delivery", {"a": _episodes(2, "a")})
    assert _run(tmp_path, root, ["timing"], "r1")[0] == EXIT_OK
    code, _ = _run(tmp_path, root, ["timing"], "r2")
    outcomes = _summary(tmp_path, "r2")["outcomes"]
    assert code == EXIT_OK
    assert outcomes["reused"] == sum(outcomes.values()) > 0


def test_a_cache_only_run_fails_the_reused_jobs_of_a_shard_changed_after_the_scan(tmp_path, monkeypatch):
    root = write_delivery(tmp_path / "delivery", {"a": _episodes(2, "a")})
    assert _run(tmp_path, root, ["timing"], "r1")[0] == EXIT_OK
    _touch_a_shard_after_the_scan(monkeypatch, tmp_path / "delivery", "a")
    code, _ = _run(tmp_path, root, ["timing"], "r2")
    summary = _summary(tmp_path, "r2")
    assert code != EXIT_OK and summary["status"] != "complete"
    assert summary["outcomes"]["reused"] == 0 and summary["outcomes"]["failed"] == sum(
        summary["outcomes"].values()
    )
    for episode in ("a0", "a1"):
        for job in summary["episodes"][episode]["jobs"].values():
            assert job["outcome"] == "failed" and "source changed while the run was running" in job["reason"]


def test_a_mixed_run_fails_only_the_jobs_of_the_shard_changed_after_the_scan(tmp_path, monkeypatch):
    root = write_delivery(tmp_path / "delivery", {"a": _episodes(1, "a"), "b": _episodes(1, "b")})
    assert _run(tmp_path, root, ["timing"], "r1")[0] == EXIT_OK
    _touch_a_shard_after_the_scan(monkeypatch, tmp_path / "delivery", "a")
    code, _ = _run(tmp_path, root, ["timing", "inventory"], "r2")
    summary = _summary(tmp_path, "r2")
    jobs = {e: {p: j["outcome"] for p, j in summary["episodes"][e]["jobs"].items()} for e in ("a0", "b0")}
    assert code != EXIT_OK
    assert set(jobs["a0"].values()) == {"failed"}
    inventory = jobs["b0"].pop("inventory")
    assert inventory == "produced"
    assert set(jobs["b0"].values()) == {"reused"}


def _scope_over_one_episode(tmp_path):
    shard = write_shard(tmp_path / "s", _episodes(1))
    return shard, sdk.open_dataset(shard, PROFILE).episodes[0], human1m.ShardScope()


def test_a_shard_that_vanishes_before_a_scoped_open_is_found_stale_at_release(tmp_path):
    shard, ref, scope = _scope_over_one_episode(tmp_path)
    (shard / "meta" / "info.json").unlink()
    with pytest.raises(EvidenceUnavailable), human1m.open_episode(ref, scope):
        pass
    assert "cannot be read" in scope.release(ref.path)[ref.episode_id]


def test_an_unreadable_but_unchanged_episode_stays_unavailable_at_release(tmp_path, monkeypatch):
    _, ref, scope = _scope_over_one_episode(tmp_path)
    real = reader.open_shard
    calls = []

    def failing_once(path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 1:
            raise OSError("transient")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(reader, "open_shard", failing_once)
    with pytest.raises(EvidenceUnavailable, match="transient"), human1m.open_episode(ref, scope):
        pass
    assert scope.release(ref.path) == {}
