# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Each criterion reads only the evidence it declares, so damage to the other kind cannot reach it."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.human1m.acquisition import CAMERA_TIMING_PATH, CameraTiming, write_camera_timing
from data_quality_toolkit.human1m.reader.episode import Episode
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.dataset import evaluate_criterion
from data_quality_toolkit.sdk.errors import AcquisitionEvidenceError
from data_quality_toolkit.sdk.readers import human1m
from data_quality_toolkit.sdk.readers.base import (
    DEFAULT_EVIDENCE,
    EVIDENCE_CAMERA_TIMING,
    EVIDENCE_TIMESTAMPS,
    EpisodeData,
)
from sdk_support import CAM, Ep, clean_times, profile, write_shard

INTEGRITY, RATE = "timestamp_integrity", "minimum_camera_rate"
PROFILE = profile(60.0)


@pytest.fixture
def shard(tmp_path):
    """One clean episode with a qualified 259-sample, five-second summary for the profile's camera."""
    root = write_shard(tmp_path / "ep", [Ep("ep", times=clean_times())])
    write_camera_timing(root, [CameraTiming("ep", CAM, 259, 100.0, 105.0, "capture")])
    return root


@pytest.fixture
def dataset(shard):
    return sdk.open_dataset(shard, PROFILE)


def run(dataset, criterion_id):
    return evaluate_criterion(*CRITERIA[criterion_id], dataset.episodes[0], dataset.profile)


def test_declared_evidence_is_exactly_what_each_criterion_needs():
    assert CRITERIA[INTEGRITY][1].evidence == {EVIDENCE_TIMESTAMPS}
    assert CRITERIA[RATE][1].evidence == {EVIDENCE_CAMERA_TIMING}


def test_a_read_returns_only_the_requested_evidence(dataset):
    ref = dataset.episodes[0]
    only_times = human1m.read(ref, frozenset({EVIDENCE_TIMESTAMPS}))
    only_timing = human1m.read(ref, frozenset({EVIDENCE_CAMERA_TIMING}))
    both = human1m.read(ref)
    assert only_times.timestamps and not only_times.camera_timing
    assert not only_timing.timestamps and CAM in only_timing.camera_timing
    assert both.timestamps and CAM in both.camera_timing


def test_the_rate_is_evaluated_without_touching_the_delivered_timestamp_column(dataset, monkeypatch):
    def refuse(self, *args, **kwargs):
        raise AssertionError("the delivered observation rows were read")

    monkeypatch.setattr(Episode, "read", refuse)
    r = run(dataset, RATE)
    assert r["status"] == "completed" and r["level"] == 2
    assert r["evidence"]["cameras"][0]["measured_hz"] == pytest.approx(51.6)


def test_the_rate_is_evaluated_when_the_data_file_is_damaged(shard):
    for data in (shard / "data").rglob("*.parquet"):
        data.write_bytes(b"garbage")
    r = run(sdk.open_dataset(shard, PROFILE), RATE)
    assert r["status"] == "completed" and r["level"] == 2


def test_integrity_never_touches_camera_timing(dataset, monkeypatch):
    def refuse(self):
        raise AssertionError("the camera timing was read")

    monkeypatch.setattr(Episode, "camera_timing", property(refuse))
    r = run(dataset, INTEGRITY)
    assert r["status"] == "completed" and r["level"] == 2


def test_integrity_completes_beside_a_damaged_summary(shard):
    (shard / CAMERA_TIMING_PATH).write_bytes(b"garbage")
    assert run(sdk.open_dataset(shard, PROFILE), INTEGRITY)["status"] == "completed"


def test_a_damaged_summary_ends_the_rate_in_error_and_the_gate_in_a_non_ready_verdict(shard):
    (shard / CAMERA_TIMING_PATH).write_bytes(b"garbage")
    dataset = sdk.open_dataset(shard, PROFILE)
    rate = run(dataset, RATE)
    assert rate["status"] == "error"
    assert rate["diagnostic"]["reason"].startswith("criterion failed: the acquisition evidence is damaged: ")
    result = asyncio.run(dataset.get_gate("timing").run(episode_id=dataset.episodes[0].episode_id))
    assert result["verdict"] == "Incomplete" and result["status"] != "completed"
    assert result["members"][RATE]["status"] == "error"
    assert result["members"][INTEGRITY]["status"] == "completed"


def test_the_damaged_evidence_error_is_not_an_unavailable_one():
    assert not issubclass(AcquisitionEvidenceError, sdk.errors.EvidenceUnavailable)


def register_probe(monkeypatch, compute):
    descriptor = dataclasses.replace(CRITERIA[INTEGRITY][0], id="probe")
    monkeypatch.setitem(CRITERIA, "probe", (descriptor, compute))


def test_a_criterion_without_declared_evidence_reads_timestamps_only(dataset, monkeypatch):
    seen = []

    def compute(data: EpisodeData, profile):
        seen.append(data)
        return {"status": "unavailable", "evidence": {}, "diagnostic": {"reason": "probe"}}

    register_probe(monkeypatch, compute)
    assert not hasattr(compute, "evidence")
    run(dataset, "probe")
    assert seen[0].timestamps and seen[0].camera_timing == {}
    assert DEFAULT_EVIDENCE == {EVIDENCE_TIMESTAMPS}


def test_an_undeclared_criterion_still_evaluates_beside_a_damaged_summary(shard, monkeypatch):
    (shard / CAMERA_TIMING_PATH).write_bytes(b"garbage")

    def compute(data: EpisodeData, profile):
        return {
            "status": "unavailable",
            "evidence": {},
            "diagnostic": {"reason": f"{len(data.timestamps)} stream"},
        }

    register_probe(monkeypatch, compute)
    r = run(sdk.open_dataset(shard, PROFILE), "probe")
    assert r["status"] == "unavailable" and r["diagnostic"]["reason"] == "1 stream"


def test_a_criterion_declaring_camera_timing_gets_it_and_its_damage(shard, monkeypatch):
    def compute(data: EpisodeData, profile):
        return {"status": "unavailable", "evidence": {}, "diagnostic": {"reason": str(sorted(data.camera_timing))}}

    compute.evidence = frozenset({EVIDENCE_CAMERA_TIMING})
    register_probe(monkeypatch, compute)
    assert run(sdk.open_dataset(shard, PROFILE), "probe")["diagnostic"]["reason"] == str([CAM])
    (shard / CAMERA_TIMING_PATH).write_bytes(b"garbage")
    r = run(sdk.open_dataset(shard, PROFILE), "probe")
    assert r["status"] == "error" and "acquisition evidence is damaged" in r["diagnostic"]["reason"]
