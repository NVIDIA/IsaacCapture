# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Gate preparation: built once, reused across scoring changes, invalidated by inputs, safe under failure."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import shutil
import threading

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk import preparation as preparation_module
from data_quality_toolkit.sdk.errors import EvidenceUnavailable, StaleReference
from data_quality_toolkit.sdk.readers import human1m
from gate_config_support import GATE, TOTAL, install, make_episode, write_bundle
from sdk_support import CAM, clean_times

TIMING = {"streams": {CAM: {"expected_hz": 32.0}}, "camera_streams": [CAM], "minimum_rate_threshold": 0.9}
SAMPLES = 96  # 32 Hz for three seconds
UNPREPARED = "criterion failed"


@pytest.fixture
def processor(reserve):
    return install(reserve)


@pytest.fixture
def episode(tmp_path):
    return make_episode(tmp_path / "ep", {CAM: clean_times(32.0)})


def run(dataset, kind, name):
    ref = dataset.episodes[0]
    getter = dataset.get_gate if kind == "gate" else dataset.get_criterion
    return asyncio.run(getter(name).run(episode_id=ref.episode_id))


def open_at(episode, root, work):
    return sdk.open_dataset(episode, root, work)


def published(work):
    """The identity directories published for the test gate."""
    base = work / "preparations" / GATE
    return sorted(p for p in base.glob("*/*") if p.is_dir()) if base.exists() else []


def strip(result):
    return {k: result[k] for k in ("status", "score", "level", "metrics", "diagnostic")}


def test_gate_run_builds_once_and_a_direct_criterion_reuses_it(tmp_path, processor, episode):
    work = tmp_path / "w"
    dataset = open_at(episode, write_bundle(tmp_path / "b"), work)
    gate = run(dataset, "gate", GATE)
    assert gate["status"] == "completed" and len(processor.builds) == 1
    direct = run(dataset, "criterion", TOTAL)
    assert len(processor.builds) == 1
    assert strip(direct) == strip(gate["members"][TOTAL])
    assert direct["metrics"]["value"] == SAMPLES + 3.0


def test_a_direct_criterion_run_prepares_by_itself(tmp_path, processor, episode):
    dataset = open_at(episode, write_bundle(tmp_path / "b"), tmp_path / "w")
    assert run(dataset, "criterion", TOTAL)["status"] == "completed"
    assert len(processor.builds) == 1
    assert run(dataset, "gate", GATE)["status"] == "completed" and len(processor.builds) == 1


def test_a_scoring_only_change_reuses_the_prepared_product(tmp_path, processor, episode):
    work = tmp_path / "w"
    first = run(open_at(episode, write_bundle(tmp_path / "a", budget=200), work), "criterion", TOTAL)
    second = run(open_at(episode, write_bundle(tmp_path / "b", budget=50), work), "criterion", TOTAL)
    assert len(processor.builds) == 1
    assert first["metrics"] == second["metrics"] and first["score"] < second["score"] == 1.0


@pytest.mark.parametrize("change", [{"gain": 2.0}, {"offset": 9.0}])
def test_changed_processor_input_or_nested_table_rebuilds(tmp_path, processor, episode, change):
    work = tmp_path / "w"
    run(open_at(episode, write_bundle(tmp_path / "a"), work), "criterion", TOTAL)
    changed = run(open_at(episode, write_bundle(tmp_path / "b", **change), work), "criterion", TOTAL)
    assert len(processor.builds) == 2 and changed["status"] == "completed"
    assert changed["metrics"]["value"] != SAMPLES + 3.0
    assert len(published(work)) == 2


def test_changed_model_file_rebuilds(tmp_path, processor, episode):
    work = tmp_path / "w"
    run(open_at(episode, write_bundle(tmp_path / "a"), work), "criterion", TOTAL)
    other = write_bundle(tmp_path / "b")
    (other / "models" / "tables" / "other.json").write_text(json.dumps({"offset": 3.0}))
    (other / "models" / "model.json").write_text(json.dumps({"table": "tables/other.json"}))
    run(open_at(episode, other, work), "criterion", TOTAL)
    assert len(processor.builds) == 2


@pytest.mark.parametrize("asset", ["models/tables/offset.json", "models/model.json"])
def test_a_cached_product_with_an_edited_live_asset_is_an_error_naming_it(tmp_path, processor, episode, asset):
    root = write_bundle(tmp_path / "b")
    dataset = open_at(episode, root, tmp_path / "w")
    assert run(dataset, "criterion", TOTAL)["status"] == "completed"
    path = root / asset
    path.write_text(path.read_text() + " ")
    result = run(dataset, "criterion", TOTAL)
    assert result["status"] == "error" and asset in result["diagnostic"]["reason"]
    assert "changed" in result["diagnostic"]["reason"] and len(processor.builds) == 1
    gate = run(dataset, "gate", GATE)
    assert gate["status"] != "completed" and len(processor.builds) == 1


def test_an_edited_asset_before_the_first_build_is_not_built_from_changed_bytes(tmp_path, processor, episode):
    root = write_bundle(tmp_path / "b")
    dataset = open_at(episode, root, tmp_path / "w")
    (root / "models" / "tables" / "offset.json").write_text(json.dumps({"offset": 99}))
    result = run(dataset, "criterion", TOTAL)
    assert result["status"] == "error" and "offset.json" in result["diagnostic"]["reason"]
    assert processor.builds == [] and published(tmp_path / "w") == []


def test_a_sibling_calibration_is_part_of_the_episode_identity(tmp_path, processor, episode):
    work = tmp_path / "w"
    dataset = open_at(episode, write_bundle(tmp_path / "b"), work)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"bias": 5.0}))
    assert run(dataset, "criterion", TOTAL)["metrics"]["value"] == SAMPLES + 3.0 + 5.0
    assert run(dataset, "criterion", TOTAL)["metrics"]["value"] == SAMPLES + 3.0 + 5.0
    assert len(processor.builds) == 1
    calibration.write_text(json.dumps({"bias": 7.0}))
    assert run(dataset, "criterion", TOTAL)["metrics"]["value"] == SAMPLES + 3.0 + 7.0
    assert len(processor.builds) == 2
    calibration.unlink()
    assert run(dataset, "criterion", TOTAL)["metrics"]["value"] == SAMPLES + 3.0
    assert len(processor.builds) == 3


def _manifest(work):
    (directory,) = published(work)
    return directory / "prepared.json"


def _drop_evidence(manifest):
    manifest.pop("evidence")


def _evidence_is_a_list(manifest):
    manifest["evidence"] = ["x"]


def _files_is_a_dict(manifest):
    manifest["files"] = {}


def _file_entry_lacks_a_digest(manifest):
    manifest["files"] = [{"path": "product/prepared.json", "bytes": 1}]


def _identity_differs(manifest):
    manifest["identity"] = "other"


@pytest.mark.parametrize(
    "damage",
    [_drop_evidence, _evidence_is_a_list, _files_is_a_dict, _file_entry_lacks_a_digest, _identity_differs],
)
def test_a_malformed_manifest_is_rebuilt_not_raised(tmp_path, processor, episode, damage):
    work = tmp_path / "w"
    run(open_at(episode, write_bundle(tmp_path / "b"), work), "criterion", TOTAL)
    path = _manifest(work)
    manifest = json.loads(path.read_text())
    damage(manifest)
    path.write_text(json.dumps(manifest))
    result = run(open_at(episode, write_bundle(tmp_path / "c"), work), "criterion", TOTAL)
    assert result["status"] == "completed" and len(processor.builds) == 2


@pytest.mark.parametrize("content", ["", "[1, 2", "[]", "null"])
def test_an_unparseable_manifest_is_rebuilt(tmp_path, processor, episode, content):
    work = tmp_path / "w"
    run(open_at(episode, write_bundle(tmp_path / "b"), work), "criterion", TOTAL)
    _manifest(work).write_text(content)
    assert run(open_at(episode, write_bundle(tmp_path / "c"), work), "criterion", TOTAL)["status"] == "completed"
    assert len(processor.builds) == 2


def test_a_truncated_or_missing_payload_file_is_rebuilt(tmp_path, processor, episode):
    work = tmp_path / "w"
    run(open_at(episode, write_bundle(tmp_path / "b"), work), "criterion", TOTAL)
    product = published(work)[0] / "product" / "prepared.json"
    product.write_text("{")
    assert run(open_at(episode, write_bundle(tmp_path / "c"), work), "criterion", TOTAL)["status"] == "completed"
    assert len(processor.builds) == 2
    product.unlink()
    assert run(open_at(episode, write_bundle(tmp_path / "d"), work), "criterion", TOTAL)["status"] == "completed"
    assert len(processor.builds) == 3


def test_concurrent_threads_build_a_product_once(tmp_path, processor, episode):
    dataset = open_at(episode, write_bundle(tmp_path / "b"), tmp_path / "w")
    ref = dataset.episodes[0]
    gate, criterion = dataset.get_gate(GATE), dataset.get_criterion(TOTAL)
    barrier = threading.Barrier(8)
    results = []

    def go(i):
        barrier.wait()
        results.append((criterion if i % 2 else gate)._one(ref, human1m.ShardScope()))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 8 and len(processor.builds) == 1
    assert all(r["status"] == "completed" for r in results)


def _child(episode, root, work, queue):
    dataset = sdk.open_dataset(episode, root, work)
    result = asyncio.run(dataset.get_criterion(TOTAL).run(episode_id="ep"))
    queue.put((result["status"], len(_PROCESSORS[0].builds)))


_PROCESSORS: list = []


def test_concurrent_processes_build_a_product_once(tmp_path, processor, episode):
    _PROCESSORS[:] = [processor]
    root, work = write_bundle(tmp_path / "b"), tmp_path / "w"
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    children = [context.Process(target=_child, args=(episode, root, work, queue)) for _ in range(3)]
    for c in children:
        c.start()
    outcomes = [queue.get(timeout=60) for _ in children]
    for c in children:
        c.join(timeout=60)
    assert {status for status, _ in outcomes} == {"completed"}
    assert sum(builds for _, builds in outcomes) == 1  # each child counts only its own builds
    assert len(published(work)) == 1


def test_missing_evidence_is_unavailable_and_nothing_is_published(tmp_path, processor, episode):
    work = tmp_path / "w"
    dataset = open_at(episode, write_bundle(tmp_path / "b"), work)
    processor.failures.append(EvidenceUnavailable("no calibration for this episode"))
    member = run(dataset, "criterion", TOTAL)
    assert member["status"] == "unavailable" and "no calibration" in member["diagnostic"]["reason"]
    processor.failures.append(EvidenceUnavailable("no calibration for this episode"))
    gate = run(dataset, "gate", GATE)
    assert gate["status"] == "unavailable" and gate["verdict"] == "Incomplete"
    assert published(work) == []
    assert run(dataset, "gate", GATE)["status"] == "completed" and len(published(work)) == 1


def test_a_failed_build_is_an_error_publishes_nothing_and_a_retry_succeeds(tmp_path, processor, episode):
    work = tmp_path / "w"
    dataset = open_at(episode, write_bundle(tmp_path / "b"), work)
    processor.failures.append(RuntimeError("model exploded"))
    result = run(dataset, "criterion", TOTAL)
    assert result["status"] == "error" and "model exploded" in result["diagnostic"]["reason"]
    assert published(work) == [] and not list((work / "preparations" / "staging").glob("*"))
    retry = run(dataset, "criterion", TOTAL)
    assert retry["status"] == "completed" and len(processor.builds) == 1 and len(published(work)) == 1


def test_a_failed_publication_is_an_error_and_a_retry_succeeds(tmp_path, processor, episode, monkeypatch):
    work = tmp_path / "w"
    dataset = open_at(episode, write_bundle(tmp_path / "b"), work)
    real, calls = preparation_module.os.rename, []

    def flaky(src, dst):
        if not calls:
            calls.append(src)
            raise OSError("disk full")
        return real(src, dst)

    monkeypatch.setattr(preparation_module.os, "rename", flaky)
    result = run(dataset, "criterion", TOTAL)
    assert result["status"] == "error" and "disk full" in result["diagnostic"]["reason"]
    assert published(work) == [] and not list((work / "preparations" / "staging").glob("*"))
    assert run(dataset, "criterion", TOTAL)["status"] == "completed" and len(published(work)) == 1


def test_pass_through_timing_is_unchanged_and_prepares_nothing(tmp_path, processor, episode):
    work = tmp_path / "w"
    root = write_bundle(tmp_path / "b", timing=TIMING)
    split = open_at(episode, root, work)
    plain = sdk.open_dataset(episode, sdk.Profile.from_json(split.configuration.profile_for("timing").to_json()))
    new, old = run(split, "gate", "timing"), run(plain, "gate", "timing")
    keys = ("status", "verdict", "composite_score", "failed_criteria", "must_have_unmet", "coverage")
    assert {k: new[k] for k in keys} == {k: old[k] for k in keys}
    assert processor.builds == [] and not (work / "preparations").exists()


def test_processor_output_cannot_collide_with_framework_files(tmp_path, reserve):
    """The processor writes prepared.json and evidence.json itself; both survive beside the cache manifest."""
    install(reserve)
    root = write_bundle(tmp_path / "b")
    episode = make_episode(tmp_path / "ep", {CAM: clean_times(32.0)})
    work = tmp_path / "w"
    dataset = sdk.open_dataset(episode, root, work)
    out = asyncio.run(dataset.get_gate(GATE).run(episode_id=dataset.episodes[0].episode_id))
    assert out["status"] == "completed"
    (directory,) = published(work)
    assert json.loads((directory / "prepared.json").read_text())["files"]
    assert (directory / "product" / "evidence.json").read_text() == "processor-owned"
    assert json.loads((directory / "product" / "prepared.json").read_text())["total"] > 0


def test_read_only_evaluation_creates_no_temporary_directory(tmp_path, monkeypatch):
    """Pass-through and legacy evaluation never touch the temporary cache location."""
    import tempfile

    def forbidden(*args, **kwargs):
        raise AssertionError("a temporary directory was created")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", forbidden)
    episode = make_episode(tmp_path / "ep", {CAM: clean_times(32.0)})
    for config in (None, sdk.Profile()):
        dataset = sdk.open_dataset(episode, config)
        out = asyncio.run(dataset.get_gate("timing").run(episode_id=dataset.episodes[0].episode_id))
        assert out["status"] in ("completed", "unavailable")


def test_a_reader_revision_bump_changes_the_preparation_identity(tmp_path, processor, episode, monkeypatch):
    dataset = open_at(episode, write_bundle(tmp_path / "b"), tmp_path / "w")
    ref = dataset.episodes[0]
    preparation = dataset.configuration.preparation_for(GATE)
    before = preparation.identity(ref)
    monkeypatch.setattr(human1m, "REVISION", "bumped")
    assert preparation.identity(ref) != before


def test_a_dependency_edited_during_the_build_is_not_published(tmp_path, processor, episode):
    work = tmp_path / "w"
    dataset = open_at(episode, write_bundle(tmp_path / "b"), work)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"bias": 5.0}))
    build = processor.build

    def edit_then_build(request, output_dir):
        evidence = build(request, output_dir)
        calibration.write_text(json.dumps({"bias": 9.0}))
        return evidence

    processor.build = edit_then_build
    result = run(dataset, "criterion", TOTAL)
    assert result["status"] == "error" and "changed while it was being prepared" in result["diagnostic"]["reason"]
    assert published(work) == []
    processor.build = build
    assert run(dataset, "criterion", TOTAL)["metrics"]["value"] == SAMPLES + 3.0 + 9.0


def _replace_shard(shard):
    info = shard / "meta" / "info.json"
    info.write_text(info.read_text() + " ")


def _remove_shard(shard):
    shutil.rmtree(shard)


@pytest.mark.parametrize("change", [_replace_shard, _remove_shard])
def test_a_cached_preparation_does_not_hide_a_changed_or_removed_source(tmp_path, processor, episode, change):
    dataset = open_at(episode, write_bundle(tmp_path / "b"), tmp_path / "w")
    assert run(dataset, "gate", GATE)["status"] == "completed" and len(processor.builds) == 1
    change(episode)
    for kind, name in (("criterion", TOTAL), ("gate", GATE)):
        with pytest.raises(StaleReference):
            run(dataset, kind, name)
    assert len(processor.builds) == 1
