# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Each criterion reads only the evidence its descriptor flags, so damage to the other kind cannot reach it."""

from __future__ import annotations

import asyncio
import json

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.human1m import schema
from data_quality_toolkit.human1m.acquisition import CAMERA_TIMING_PATH, CameraTiming, write_camera_timing
from data_quality_toolkit.human1m.reader.episode import Episode
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.dataset import evaluate_criterion
from data_quality_toolkit.sdk.errors import AcquisitionEvidenceError
from data_quality_toolkit.sdk.readers import human1m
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


def _kwargs_of_read(dataset, monkeypatch, criterion_id):
    """The keyword arguments with which evaluating the criterion calls the reader."""
    seen = []
    real = human1m.read

    def spy(ref, scope=None, **kwargs):
        seen.append(kwargs)
        return real(ref, scope, **kwargs)

    monkeypatch.setattr(human1m, "read", spy)
    run(dataset, criterion_id)
    return seen[0]


def test_descriptors_flag_exactly_what_each_criterion_needs():
    integrity, rate = CRITERIA[INTEGRITY][0], CRITERIA[RATE][0]
    assert (integrity.reads_delivered_times, integrity.reads_camera_timing) == (True, False)
    assert (rate.reads_delivered_times, rate.reads_camera_timing) == (False, True)
    mock = CRITERIA["no_mock_data"][0]
    assert (mock.reads_delivered_times, mock.reads_camera_timing) == (False, False)


@pytest.mark.parametrize(
    ("criterion_id", "expected"),
    [
        (INTEGRITY, {"times": True, "camera_timing": False}),
        (RATE, {"times": False, "camera_timing": True}),
        ("no_mock_data", {"times": False, "camera_timing": False}),
    ],
)
def test_each_criterion_asks_the_reader_for_exactly_its_evidence(dataset, monkeypatch, criterion_id, expected):
    assert _kwargs_of_read(dataset, monkeypatch, criterion_id) == expected


def test_a_read_returns_only_the_requested_evidence(dataset):
    ref = dataset.episodes[0]
    only_times = human1m.read(ref)
    only_timing = human1m.read(ref, times=False, camera_timing=True)
    both = human1m.read(ref, camera_timing=True)
    assert only_times.timestamps and only_times.camera_timing == {}
    assert not only_timing.timestamps and CAM in only_timing.camera_timing
    assert both.timestamps and CAM in both.camera_timing


def _mark_mock(root, flag):
    path = root / "meta" / "info.json"
    info = json.loads(path.read_text())
    info[schema.EXTENSION_KEY] = {**info.get(schema.EXTENSION_KEY, {}), schema.MOCK_DATA_KEY: flag}
    path.write_text(json.dumps(info))


@pytest.mark.parametrize("flag", [True, False])
def test_a_camera_timing_only_read_still_reports_the_shard_mock_flag(shard, flag):
    _mark_mock(shard, flag)
    ref = sdk.open_dataset(shard, PROFILE).episodes[0]
    data = human1m.read(ref, times=False, camera_timing=True)
    assert data.mock_data is flag
    assert CAM in data.camera_timing and not data.timestamps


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


def test_damaged_timing_ends_only_the_criterion_that_reads_it(shard):
    (shard / CAMERA_TIMING_PATH).write_bytes(b"garbage")
    dataset = sdk.open_dataset(shard, PROFILE)
    with pytest.raises(AcquisitionEvidenceError):
        human1m.read(dataset.episodes[0], camera_timing=True)
    assert human1m.read(dataset.episodes[0]).timestamps
    assert run(dataset, "no_mock_data")["status"] == "completed"
