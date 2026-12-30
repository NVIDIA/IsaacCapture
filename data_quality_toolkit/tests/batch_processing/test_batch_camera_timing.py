# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Camera timing summaries end to end: a real shard, the public SDK entry points and the batch runner."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from batch_support import quiet_progress
from data_quality_toolkit import sdk
from data_quality_toolkit.batch_processing.app import EXIT_OK, EXIT_PROBLEMS, resume_run, start_run
from data_quality_toolkit.batch_processing.processes import default_registry
from data_quality_toolkit.batch_processing.runstate import run_dir
from data_quality_toolkit.human1m.acquisition import CAMERA_TIMING_PATH, CameraTiming, write_camera_timing
from sdk_support import CAM, Ep, clean_times, profile, write_delivery

PROFILE = profile(60.0)
CRITERIA_IDS = ("timestamp_integrity", "minimum_camera_rate")


@pytest.fixture
def root(tmp_path):
    """A delivery of one shard holding two clean episodes, with MP4 placeholders no reader can open."""
    return write_delivery(
        tmp_path / "delivery",
        {"shard": [Ep("ep-1", times=clean_times()), Ep("ep-2", times=clean_times())]},
        mp4_stubs=True,
    )


def timed(root, count=259, source=CAM):
    """Write a summary for both episodes: ``count`` samples over five seconds, qualified."""
    rows = [CameraTiming(e, source, count, 100.0, 105.0, "capture") for e in ("ep-1", "ep-2")]
    return write_camera_timing(root / "shard", rows)


def sdk_results(root, prof=PROFILE):
    dataset = sdk.open_dataset(root, prof)
    out = {}
    for name, runner in [(c, dataset.get_criterion(c)) for c in CRITERIA_IDS] + [
        ("timing", dataset.get_gate("timing"))
    ]:
        for entry in asyncio.run(runner.run(shard_id="shard"))["episodes"]:
            out[(entry["episode_id"], name)] = json.loads(json.dumps(entry["result"]))
    return dataset, out


def batch(tmp_path, root, prof=PROFILE, run_id="r1"):
    code, _ = start_run(
        root,
        tmp_path / "work",
        ["timing"],
        default_registry(prof),
        run_id=run_id,
        profile=prof.to_json(),
        progress=quiet_progress(),
    )
    summary = json.loads((run_dir(tmp_path / "work", run_id) / "summary.json").read_text())
    return code, summary


def product(summary, episode, process):
    path = Path(summary["episodes"][episode]["jobs"][process]["artifact"]) / "result.json"
    return json.loads(path.read_text())


def test_sdk_and_batch_give_identical_results_from_a_real_shard(tmp_path, root):
    """Each episode is judged from its own row: ep-1 is at the threshold, ep-2 one sample below it."""
    write_camera_timing(
        root / "shard",
        [
            CameraTiming("ep-1", CAM, 259, 100.0, 105.0, "capture"),
            CameraTiming("ep-2", CAM, 258, 100.0, 105.0, "capture"),
        ],
    )
    _, expected = sdk_results(root)
    code, summary = batch(tmp_path, root)
    assert code == EXIT_OK
    for episode, count, hz, level in (("ep-1", 259, 51.6, 2), ("ep-2", 258, 51.4, 0)):
        rate = expected[(episode, "minimum_camera_rate")]
        camera = next(c for c in rate["evidence"]["cameras"] if c["stream"] == CAM)
        assert rate["status"] == "completed" and rate["level"] == level
        assert camera["sample_count"] == count and camera["basis"] == "capture"
        assert camera["measured_hz"] == pytest.approx(hz)
        for name in (*CRITERIA_IDS, "timing"):
            assert product(summary, episode, name) == expected[(episode, name)], (episode, name)
    assert expected[("ep-1", "timing")]["verdict"] == "Ready"
    assert expected[("ep-2", "timing")]["verdict"] != "Ready"


def test_a_shard_without_the_file_is_unavailable_and_integrity_is_unaffected(root):
    _, out = sdk_results(root)
    rate, integrity = out[("ep-1", "minimum_camera_rate")], out[("ep-1", "timestamp_integrity")]
    assert rate["status"] == "unavailable" and "no acquisition evidence" in rate["diagnostic"]["reason"]
    assert integrity["status"] == "completed" and integrity["level"] == 2
    assert out[("ep-1", "timing")]["verdict"] == "Incomplete"


def test_a_damaged_file_errors_the_rate_while_integrity_still_completes(tmp_path, root):
    timed(root)
    (root / "shard" / CAMERA_TIMING_PATH).write_bytes(b"garbage")
    _, out = sdk_results(root)
    rate = out[("ep-1", "minimum_camera_rate")]
    assert rate["status"] == "error"
    assert "acquisition evidence" in rate["diagnostic"]["reason"] and "damaged" in rate["diagnostic"]["reason"]
    assert out[("ep-1", "timestamp_integrity")]["status"] == "completed"
    assert out[("ep-2", "timestamp_integrity")]["level"] == 2
    code, summary = batch(tmp_path, root)
    assert product(summary, "ep-1", "timestamp_integrity") == out[("ep-1", "timestamp_integrity")]
    jobs = summary["episodes"]["ep-1"]["jobs"]
    assert code == EXIT_PROBLEMS and jobs["timestamp_integrity"]["outcome"] == "produced"
    assert jobs["minimum_camera_rate"]["outcome"] == "failed"
    assert "acquisition evidence" in jobs["minimum_camera_rate"]["reason"]
    assert jobs["timing"]["outcome"] == "unavailable"


def test_adding_or_removing_the_file_changes_the_dataset_and_episode_revisions(root):
    bare = sdk.open_dataset(root, PROFILE)
    path = timed(root)
    with_file = sdk.open_dataset(root, PROFILE)
    path.unlink()
    removed = sdk.open_dataset(root, PROFILE)
    assert bare.revision != with_file.revision and with_file.revision != removed.revision
    assert [e.revision for e in bare.episodes] != [e.revision for e in with_file.episodes]
    assert bare.revision == removed.revision


def test_resume_rejects_results_made_before_the_file_appeared(tmp_path, root):
    code, _ = batch(tmp_path, root)
    assert code == EXIT_OK
    timed(root)
    code, _ = resume_run("r1", tmp_path / "work", default_registry(PROFILE), progress=quiet_progress())
    after = json.loads((run_dir(tmp_path / "work", "r1") / "summary.json").read_text())
    assert code == EXIT_PROBLEMS
    jobs = after["episodes"]["ep-1"]["jobs"]
    assert {j["outcome"] for j in jobs.values()} == {"failed"}
    assert all(j["reason"].startswith("source changed since the run was planned: ") for j in jobs.values())


def test_resume_rejects_results_made_before_the_file_changed(tmp_path, root):
    timed(root)
    batch(tmp_path, root)
    timed(root, count=300)
    code, _ = resume_run("r1", tmp_path / "work", default_registry(PROFILE), progress=quiet_progress())
    assert code == EXIT_PROBLEMS


def test_no_mp4_is_opened_and_pyav_is_not_imported(tmp_path, root, mp4_spy, monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)  # an import of PyAV would raise
    timed(root)
    _, out = sdk_results(root)
    code, _ = batch(tmp_path, root)
    assert code == EXIT_OK and out[("ep-1", "timing")]["verdict"] == "Ready"
    assert mp4_spy == []


def test_a_different_expected_rate_is_judged_from_the_same_file(root):
    timed(root)
    stored = (root / "shard" / CAMERA_TIMING_PATH).read_bytes()
    low = sdk_results(root, profile(60.0))[1][("ep-1", "minimum_camera_rate")]
    high = sdk_results(root, profile(70.0))[1][("ep-1", "minimum_camera_rate")]
    assert (root / "shard" / CAMERA_TIMING_PATH).read_bytes() == stored
    assert (low["level"], high["level"]) == (2, 0)
    assert high["evidence"]["cameras"][0]["configured_hz"] == 70.0
