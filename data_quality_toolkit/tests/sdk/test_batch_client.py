# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The batch application as an SDK client: same results, cached members, profile-sensitive cache."""

from __future__ import annotations

import asyncio
import json

from data_quality_toolkit import sdk
from data_quality_toolkit.batch_processing.__main__ import main
from sdk_support import Ep, acquisition_evidence, clean_times, write_delivery

CAMS = ("cam-a", "cam-b")


def _profile(tmp_path, hz):
    """Write a profile giving every camera the same configured rate."""
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "profile_id": "t/v1",
                "camera_streams": list(CAMS),
                "streams": {s: {"expected_hz": hz} for s in CAMS},
            }
        )
    )
    return path


def _summary(work):
    """The summary of the only run in ``work``."""
    (path,) = list(work.glob("runs/*/summary.json"))
    return json.loads(path.read_text())


def _delivery(tmp_path):
    return write_delivery(tmp_path / "d", {"s": [Ep("ep", times=clean_times()), Ep("ep2", times=clean_times())]})


def test_batch_gate_result_equals_sdk_result_and_reuses_members(tmp_path):
    """A gate job scores cached member products and publishes exactly what the SDK returns."""
    root, profile, work = _delivery(tmp_path), _profile(tmp_path, 60.0), tmp_path / "work"
    argv = ["run", str(root), "--process", "timing", "--profile", str(profile), "--work-dir", str(work)]
    with acquisition_evidence({c: clean_times(60.0) for c in CAMS}):
        assert main([*argv, "--run-id", "a"]) == 0
        assert main([*argv, "--run-id", "b"]) == 0
        jobs = json.loads((work / "runs/b/summary.json").read_text())["episodes"]["ep"]["jobs"]
        assert {j["outcome"] for j in jobs.values()} == {"reused"}
        assert jobs["timing"]["result"]["verdict"] == "Ready"
        dataset = sdk.open_dataset(root, profile=profile)
        expected = asyncio.run(dataset.get_gate("timing").run(episode_id="ep"))
    stored = next(
        p for p in work.glob("artifacts/*/timing/*/result.json") if json.loads(p.read_text())["episode_id"] == "ep"
    )
    assert json.loads(stored.read_text()) == json.loads(json.dumps(expected))


def test_changed_profile_invalidates_cached_products(tmp_path):
    """A different profile digest changes every key, so nothing is reused; a rate the cameras miss now fails."""
    root, work = _delivery(tmp_path), tmp_path / "work"
    base = ["run", str(root), "--process", "timing", "--work-dir", str(work)]
    with acquisition_evidence({c: clean_times(60.0) for c in CAMS}):
        assert main([*base, "--profile", str(_profile(tmp_path, 60.0)), "--run-id", "a"]) == 0
        assert main([*base, "--profile", str(_profile(tmp_path, 120.0)), "--run-id", "b"]) == 0
    jobs = json.loads((work / "runs/b/summary.json").read_text())["episodes"]["ep"]["jobs"]
    assert {j["outcome"] for j in jobs.values()} == {"produced"}
    assert jobs["timing"]["result"]["verdict"] == "Not Ready"


def test_resume_rebuilds_the_registry_from_the_stored_profile(tmp_path):
    """Resume needs no profile argument: the run manifest carries it."""
    root, work = _delivery(tmp_path), tmp_path / "work"
    argv = ["run", str(root), "--process", "minimum_camera_rate", "--work-dir", str(work), "--run-id", "a"]
    assert main([*argv, "--profile", str(_profile(tmp_path, 60.0))]) == 0
    assert main(["resume", "a", "--work-dir", str(work)]) == 0
    assert _summary(work)["status"] == "complete"
