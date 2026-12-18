# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The batch app over Human-1M deliveries with the shipped processes: runs, caching, resume and the manifest."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest
from batch_support import quiet_progress
from data_quality_toolkit import sdk
from data_quality_toolkit.batch_processing.__main__ import main
from data_quality_toolkit.batch_processing.app import (
    EXIT_OK,
    EXIT_PROBLEMS,
    EXIT_USAGE,
    resume_run,
    start_run,
)
from data_quality_toolkit.batch_processing.episodes import scan
from data_quality_toolkit.batch_processing.processes import default_registry
from data_quality_toolkit.batch_processing.processes import sdk as sdk_processes
from data_quality_toolkit.batch_processing.runstate import run_dir
from data_quality_toolkit.sdk.readers import human1m
from sdk_support import Ep, clean_times, profile, write_delivery, write_shard

TARGETS = ["inventory", "timing"]
PROFILE = profile(60.0)


@pytest.fixture
def delivery(tmp_path):
    """Two shards, three episodes in the first (stored out of id order), one with unavailable hand fields."""
    return write_delivery(
        tmp_path / "delivery",
        {
            "shard-a": [
                Ep("ep-2", times=clean_times()),
                Ep("ep-1", times=[0.0, 1.0, 1.0, 0.5, float("nan")], unavailable=("left_hand_mask",)),
                Ep("ep-3", frames=4),
            ],
            "shard-b": [Ep("ep-4", times=clean_times(30.0, 2.0))],
        },
    )


def go(tmp_path, root, targets=TARGETS, run_id="r1", prof=PROFILE, **kwargs):
    kwargs.setdefault("progress", quiet_progress())
    return start_run(
        root, tmp_path / "work", targets, default_registry(prof), run_id=run_id, profile=prof.to_json(), **kwargs
    )


def summary_of(tmp_path, run_id="r1"):
    return json.loads((run_dir(tmp_path / "work", run_id) / "summary.json").read_text())


def jobs(summary, episode):
    return {p: j["outcome"] for p, j in summary["episodes"][episode]["jobs"].items()}


def products(summary, episode, process):
    return json.loads(
        (Path(summary["episodes"][episode]["jobs"][process]["artifact"]) / "result.json").read_text()
    )


# ---- end to end ---------------------------------------------------------------------------------------------


def test_end_to_end_run_on_a_packed_delivery(tmp_path, delivery):
    code, message = go(tmp_path, delivery)
    assert code == EXIT_OK and "complete" in message
    summary = summary_of(tmp_path)
    assert sorted(summary["episodes"]) == ["ep-1", "ep-2", "ep-3", "ep-4"]
    assert summary["scan"] == {"folders_visited": 2, "episodes": 4, "unreadable": [], "conflicts": []}
    assert summary["outcomes"]["failed"] == 0 and summary["outcomes"]["unsettled"] == 0
    ep1 = summary["episodes"]["ep-1"]["jobs"]
    assert ep1["timestamp_integrity"]["result"]["status"] == "completed"
    assert ep1["minimum_camera_rate"]["result"]["status"] == "unavailable"
    assert ep1["timing"]["result"]["verdict"] == "Incomplete"
    assert products(summary, "ep-1", "timestamp_integrity")["metrics"]["defect_rows"] == 3


def test_the_run_manifest_stores_locators_the_delivery_version_and_the_profile(tmp_path, delivery):
    write_delivery(delivery / "v1", {"s": [Ep("only-v1")]})
    shutil.rmtree(delivery / "shard-a"), shutil.rmtree(delivery / "shard-b")
    write_delivery(delivery / "v2", {"s": [Ep("v2-a"), Ep("v2-b")]})
    assert go(tmp_path, delivery, ["inventory"], delivery_version="v2")[0] == EXIT_OK
    manifest = json.loads((run_dir(tmp_path / "work", "r1") / "run.json").read_text())
    assert manifest["delivery_version"] == "v2" and manifest["profile"] == PROFILE.to_json()
    assert [e["episode_id"] for e in manifest["episodes"]] == ["v2-a", "v2-b"]
    for record in manifest["episodes"]:
        assert record["reader"] == "human1m" and record["shard_id"] == "v2/s"
        assert record["locator"]["shard"] == str((delivery / "v2" / "s").resolve())
    assert {e["locator"]["episode_index"] for e in manifest["episodes"]} == {1, 2}
    assert manifest["scan"]["episodes"] == 2


def test_a_run_without_a_delivery_version_records_null(tmp_path, delivery):
    go(tmp_path, delivery, ["inventory"])
    assert json.loads((run_dir(tmp_path / "work", "r1") / "run.json").read_text())["delivery_version"] is None


def test_the_cli_delivery_version_flag_selects_a_version(tmp_path, capsys):
    write_delivery(tmp_path / "d" / "v1", {"s": [Ep("old")]})
    write_delivery(tmp_path / "d" / "v2", {"s": [Ep("new")]})
    base = ["run", str(tmp_path / "d"), "--process", "inventory", "--work-dir", str(tmp_path / "w")]
    assert main([*base, "--run-id", "a", "--delivery-version", "v1"]) == 0
    assert main([*base, "--run-id", "b", "--delivery-version", "latest_complete"]) == 0
    assert main([*base, "--run-id", "c", "--delivery-version", "v9"]) == EXIT_USAGE
    ids = {
        r: sorted(json.loads((tmp_path / "w" / "runs" / r / "summary.json").read_text())["episodes"]) for r in "ab"
    }
    assert ids == {"a": ["old"], "b": ["new"]}
    assert "no episodes found" in capsys.readouterr().out


def test_inventory_products_describe_each_packed_episode(tmp_path, delivery):
    go(tmp_path, delivery, ["inventory"])
    summary = summary_of(tmp_path)
    inv = json.loads(
        (Path(summary["episodes"]["ep-1"]["jobs"]["inventory"]["artifact"]) / "inventory.json").read_text()
    )
    assert (
        inv["episode_id"] == "ep-1" and inv["frame_count"] == 5 and inv["unavailable_fields"] == ["left_hand_mask"]
    )
    assert inv["delivered_time"]["monotonic"] is False
    other = json.loads(
        (Path(summary["episodes"]["ep-3"]["jobs"]["inventory"]["artifact"]) / "inventory.json").read_text()
    )
    assert other["frame_count"] == 4 and other["unavailable_fields"] == []


# ---- caching ------------------------------------------------------------------------------------------------


def test_a_second_run_reuses_every_product(tmp_path, delivery):
    go(tmp_path, delivery)
    assert go(tmp_path, delivery, run_id="r2")[0] == EXIT_OK
    again = summary_of(tmp_path, "r2")
    assert again["outcomes"]["produced"] == 0 and again["outcomes"]["reused"] == sum(again["outcomes"].values())


def test_changed_evidence_invalidates_only_that_shards_episodes(tmp_path, delivery):
    go(tmp_path, delivery)
    data = next((delivery / "shard-b" / "data").rglob("*.parquet"))
    stat = data.stat()
    os.utime(data, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    go(tmp_path, delivery, run_id="r2")
    second = summary_of(tmp_path, "r2")
    assert set(jobs(second, "ep-4").values()) == {"produced"}
    for untouched in ("ep-1", "ep-2", "ep-3"):
        assert set(jobs(second, untouched).values()) == {"reused"}


def test_a_changed_profile_digest_invalidates_the_sdk_products_not_the_inventory(tmp_path, delivery):
    go(tmp_path, delivery)
    go(tmp_path, delivery, run_id="r2", prof=profile(30.0))
    outcomes = jobs(summary_of(tmp_path, "r2"), "ep-2")
    assert outcomes["inventory"] == "reused"
    assert {outcomes[p] for p in ("timestamp_integrity", "minimum_camera_rate", "timing")} == {"produced"}


def test_a_changed_reader_adapter_revision_invalidates_the_sdk_products(tmp_path, delivery, monkeypatch):
    go(tmp_path, delivery)
    monkeypatch.setattr(sdk_processes, "READER_REVISION", "human1m-next")
    monkeypatch.setattr(human1m, "REVISION", "human1m-next")
    go(tmp_path, delivery, run_id="r2")
    outcomes = jobs(summary_of(tmp_path, "r2"), "ep-2")
    assert {outcomes[p] for p in ("timestamp_integrity", "minimum_camera_rate", "timing")} == {"produced"}
    assert default_registry().get("timing").revision.endswith("human1m-next+profile-" + sdk.Profile().digest)
    assert products(summary_of(tmp_path, "r2"), "ep-2", "timestamp_integrity")["source"]["reader"] == {
        "id": "human1m",
        "revision": "human1m-next",
    }


def test_the_process_revisions_name_the_adapter_and_the_profile(tmp_path):
    registry = default_registry(PROFILE)
    for name, version in (("timestamp_integrity", "4.0"), ("minimum_camera_rate", "4.0")):
        assert registry.get(name).revision == f"{name}-{version}+{human1m.REVISION}+profile-{PROFILE.digest[:12]}"
    assert (
        registry.get("inventory").revision == "inventory-3" and registry.get("inventory").schema == "inventory-v3"
    )


def test_a_changed_locator_invalidates_the_episode(tmp_path):
    """Adding an episode before another in the same shard moves its row bounds, so its key changes."""
    root = tmp_path / "delivery"
    write_shard(root / "s", [Ep("target", frames=5)])
    go(tmp_path, root, ["inventory"])
    write_shard(root / "s", [Ep("newcomer", frames=2), Ep("target", frames=5)])
    go(tmp_path, root, ["inventory"], run_id="r2")
    second = summary_of(tmp_path, "r2")
    assert jobs(second, "target") == {"inventory": "produced"} and jobs(second, "newcomer") == {
        "inventory": "produced"
    }


# ---- resume -------------------------------------------------------------------------------------------------


def test_resume_of_a_completed_run_keeps_verified_successes(tmp_path, delivery):
    """The manifest written at start is read back on resume, and no job runs again."""
    go(tmp_path, delivery)
    first = summary_of(tmp_path)
    code, _ = resume_run("r1", tmp_path / "work", default_registry(PROFILE), progress=quiet_progress())
    assert code == EXIT_OK
    again = summary_of(tmp_path)
    assert {e: jobs(again, e) for e in again["episodes"]} == {e: jobs(first, e) for e in first["episodes"]}
    assert again["scan"] == first["scan"]


def test_resume_fails_every_job_of_a_completed_episode_whose_shard_changed(tmp_path, delivery):
    go(tmp_path, delivery)
    before = summary_of(tmp_path)
    artifacts = {e: [j["artifact"] for j in before["episodes"][e]["jobs"].values()] for e in before["episodes"]}
    data = next((delivery / "shard-b" / "data").rglob("*.parquet"))
    stat = data.stat()
    os.utime(data, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    code, _ = resume_run("r1", tmp_path / "work", default_registry(PROFILE), progress=quiet_progress())
    assert code == EXIT_PROBLEMS
    after = summary_of(tmp_path)
    stale = after["episodes"]["ep-4"]["jobs"]
    assert {j["outcome"] for j in stale.values()} == {"failed"}
    assert all(j["reason"].startswith("source changed since the run was planned: ") for j in stale.values())
    assert all(Path(a).is_dir() for a in artifacts["ep-4"])  # the earlier products stay in the store
    for other in ("ep-1", "ep-2", "ep-3"):
        assert {j["outcome"] for j in after["episodes"][other]["jobs"].values()} <= {"produced", "reused"}


def test_resume_of_a_run_planned_from_a_native_manifest_is_refused_with_conversion_guidance(tmp_path, delivery):
    go(tmp_path, delivery, ["inventory"])
    path = run_dir(tmp_path / "work", "r1") / "run.json"
    manifest = json.loads(path.read_text())
    manifest["episodes"] = [
        {"episode_id": "old", "path": "/x/old", "revision": "abc", "reader": "native"} for _ in range(2)
    ]
    path.write_text(json.dumps(manifest))
    code, message = resume_run("r1", tmp_path / "work", default_registry(PROFILE), progress=quiet_progress())
    assert code == EXIT_USAGE and "egocap-to-human1m" in message and "cannot be resumed" in message


def test_resume_refuses_a_run_planned_under_another_adapter_revision(tmp_path, delivery, monkeypatch):
    go(tmp_path, delivery, ["timing"])
    monkeypatch.setattr(sdk_processes, "READER_REVISION", "human1m-next")
    code, message = resume_run("r1", tmp_path / "work", default_registry(PROFILE), progress=quiet_progress())
    assert code == EXIT_USAGE and "other revisions of" in message


def test_the_cli_resume_rebuilds_the_registry_from_the_stored_profile(tmp_path, delivery):
    prof_path = tmp_path / "profile.json"
    prof_path.write_text(json.dumps(PROFILE.to_json()))
    argv = ["run", str(delivery), "--process", "timing", "--work-dir", str(tmp_path / "work")]
    assert main([*argv, "--profile", str(prof_path), "--run-id", "a"]) == 0
    assert main(["resume", "a", "--work-dir", str(tmp_path / "work")]) == 0


# ---- exit codes ---------------------------------------------------------------------------------------------


def test_exit_codes_for_empty_scan_ambiguous_ids_and_overlapping_work_dir(tmp_path, delivery, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    base = ["--process", "inventory"]
    assert main(["run", str(empty), *base, "--work-dir", str(tmp_path / "w1")]) == EXIT_USAGE
    twin = tmp_path / "twin"
    write_delivery(twin, {"x": [Ep("dup")], "y": [Ep("dup")]})
    assert main(["run", str(twin), *base, "--work-dir", str(tmp_path / "w2")]) == EXIT_USAGE
    assert "ambiguous episode ids" in capsys.readouterr().out
    assert main(["run", str(delivery), *base, "--work-dir", str(delivery / "shard-a" / "w")]) == EXIT_USAGE
    assert "overlaps a delivered shard" in capsys.readouterr().out
    assert not (delivery / "shard-a" / "w").exists()


def test_a_work_dir_inside_one_shard_is_refused_even_when_another_shard_is_readable(tmp_path, delivery, capsys):
    work = delivery / "shard-a"
    assert main(["run", str(delivery), "--process", "inventory", "--work-dir", str(work)]) == EXIT_USAGE
    assert "overlaps a delivered shard" in capsys.readouterr().out
    assert not (work / "runs").exists()


def test_a_native_recording_is_refused_with_a_conversion_instruction(tmp_path, capsys):
    native = tmp_path / "native"
    (native / "hand").mkdir(parents=True)
    (native / "zarr.json").write_text("{}")
    argv = ["run", str(native), "--process", "inventory", "--work-dir", str(tmp_path / "w")]
    assert main(argv) == EXIT_USAGE
    assert "egocap-to-human1m" in capsys.readouterr().out
    assert not (tmp_path / "w").exists()


# ---- SDK and batch agree ------------------------------------------------------------------------------------


def normalized(value):
    return json.loads(json.dumps(value))


def sdk_results(root, prof):
    dataset = sdk.open_dataset(root, prof)
    out = {}
    for shard in dataset.shards:
        for name, runner in (
            ("timestamp_integrity", dataset.get_criterion("timestamp_integrity")),
            ("minimum_camera_rate", dataset.get_criterion("minimum_camera_rate")),
            ("timing", dataset.get_gate("timing")),
        ):
            for entry in asyncio.run(runner.run(shard_id=shard))["episodes"]:
                out[(entry["episode_id"], name)] = normalized(entry["result"])
    return dataset, out


def test_sdk_runs_and_batch_products_are_identical_on_packed_episodes(tmp_path, delivery):
    go(tmp_path, delivery)
    summary = summary_of(tmp_path)
    dataset, expected = sdk_results(delivery, PROFILE)
    assert len(expected) == 12
    for (episode_id, name), result in expected.items():
        assert products(summary, episode_id, name) == result, (episode_id, name)
    for episode_id in summary["episodes"]:
        single = asyncio.run(dataset.get_gate("timing").run(episode_id=episode_id))
        assert normalized(single) == expected[(episode_id, "timing")]


def test_a_shard_run_evaluates_episodes_in_stored_order(tmp_path, delivery):
    dataset = sdk.open_dataset(delivery, PROFILE)
    out = asyncio.run(dataset.get_gate("timing").run(shard_id="shard-a"))
    assert [e["episode_id"] for e in out["episodes"]] == ["ep-2", "ep-1", "ep-3"]
    assert [r.episode_id for r in scan(delivery).episodes] == ["ep-2", "ep-1", "ep-3", "ep-4"]


def test_batch_products_with_acquisition_evidence_match_the_sdk(tmp_path, delivery):
    """With acquisition times supplied to the adapter, both entry points produce the same scored results."""
    from sdk_support import acquisition_evidence

    with acquisition_evidence({"cam-a": clean_times(32.0, 3.0)}):
        code, _ = go(tmp_path, delivery, ["timing"], prof=profile(32.0))
        _, expected = sdk_results(delivery, profile(32.0))
    assert code == EXIT_OK
    summary = summary_of(tmp_path)
    for episode_id in ("ep-2", "ep-4"):
        assert products(summary, episode_id, "timing") == expected[(episode_id, "timing")]
        assert products(summary, episode_id, "timing")["verdict"] == "Ready"
    assert products(summary, "ep-1", "timing")["verdict"] == "Ready"
