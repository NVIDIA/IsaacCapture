# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The batch application as an SDK client: same results, cached members, profile-sensitive cache."""

from __future__ import annotations

import asyncio
import json

from data_quality_toolkit import sdk
from data_quality_toolkit.batch_processing.__main__ import main
from sdk_support import clean_times

STREAMS = ("cam-a", "cam-b")


def _profile(tmp_path, hz):
    """Write a profile giving every camera the same configured rate."""
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "profile_id": "t/v1",
                "camera_streams": list(STREAMS),
                "streams": {s: {"expected_hz": hz} for s in STREAMS},
            }
        )
    )
    return path


def _summary(work):
    """The summary of the only run in ``work``."""
    (path,) = list(work.glob("runs/*/summary.json"))
    return json.loads(path.read_text())


def test_batch_gate_result_equals_sdk_result_and_reuses_members(episode_factory, tmp_path):
    """A gate job scores cached member products and publishes exactly what the SDK returns."""
    episode = episode_factory("ep", {s: clean_times() for s in STREAMS})
    profile, work = _profile(tmp_path, 60.0), tmp_path / "work"
    argv = ["run", str(episode), "--process", "timing", "--profile", str(profile), "--work-dir", str(work)]
    assert main([*argv, "--run-id", "a"]) == 0
    assert main([*argv, "--run-id", "b"]) == 0
    jobs = json.loads((work / "runs/b/summary.json").read_text())["episodes"]["ep"]["jobs"]
    assert {j["outcome"] for j in jobs.values()} == {"reused"}
    assert jobs["timing"]["result"]["verdict"] == "Ready"
    dataset = sdk.open_dataset(episode, profile=profile)
    expected = asyncio.run(dataset.get_gate("timing").run(episode_id="ep"))
    (stored,) = list(work.glob("artifacts/*/timing/*/result.json"))
    assert json.loads(stored.read_text()) == expected


def test_changed_profile_invalidates_cached_products(episode_factory, tmp_path):
    """A different profile digest changes every key, so nothing is reused; a rate the cameras miss now fails."""
    episode = episode_factory("ep", {s: clean_times() for s in STREAMS})
    work = tmp_path / "work"
    base = ["run", str(episode), "--process", "timing", "--work-dir", str(work)]
    assert main([*base, "--profile", str(_profile(tmp_path, 60.0)), "--run-id", "a"]) == 0
    assert main([*base, "--profile", str(_profile(tmp_path, 120.0)), "--run-id", "b"]) == 0
    jobs = json.loads((work / "runs/b/summary.json").read_text())["episodes"]["ep"]["jobs"]
    assert {j["outcome"] for j in jobs.values()} == {"produced"}
    assert jobs["timing"]["result"]["verdict"] == "Not Ready"


def test_resume_rebuilds_the_registry_from_the_stored_profile(episode_factory, tmp_path):
    """Resume needs no profile argument: the run manifest carries it."""
    episode = episode_factory("ep", {s: clean_times() for s in STREAMS})
    work = tmp_path / "work"
    argv = ["run", str(episode), "--process", "minimum_camera_rate", "--work-dir", str(work), "--run-id", "a"]
    assert main([*argv, "--profile", str(_profile(tmp_path, 60.0))]) == 0
    assert main(["resume", "a", "--work-dir", str(work)]) == 0
    assert _summary(work)["status"] == "complete"
