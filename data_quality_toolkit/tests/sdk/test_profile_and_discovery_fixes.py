# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Receive-time discovery, profile JSON validation and score_interpretation descriptors."""

from __future__ import annotations

import pytest
from data_quality_toolkit import sdk
from sdk_support import clean_times, criterion, entry, make_episode


def test_receive_time_only_episode_is_discovered(tmp_path):
    """An episode whose streams carry only receive_time arrays is found by open_dataset."""
    make_episode(tmp_path / "ep", {"hand": clean_times()}, fields={"hand": "receive_time"})
    dataset = sdk.open_dataset(tmp_path / "ep")
    assert len(dataset.episodes) == 1


def test_receive_time_only_integrity_completes_with_field_evidence(tmp_path):
    """timestamp_integrity on a receive_time-only episode completes and names receive_time."""
    r = criterion(tmp_path, "timestamp_integrity", {"hand": clean_times()}, fields={"hand": "receive_time"})
    assert r["status"] == "completed"
    assert entry(r, "streams", "hand")["field"] == "receive_time"


@pytest.mark.parametrize("bad", [5, "head", ["head", 3]])
def test_camera_streams_wrong_type_raises_validation_error(bad):
    """A non-list, string or non-string-element camera_streams raises ValidationError."""
    with pytest.raises(sdk.ValidationError):
        sdk.Profile.from_json({"profile_id": "t/v1", "camera_streams": bad})


def test_camera_streams_valid_list_becomes_tuple():
    """A valid camera_streams list is stored as a tuple."""
    p = sdk.Profile.from_json({"profile_id": "t/v1", "camera_streams": ["a", "b"]})
    assert p.camera_streams == ("a", "b")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_expected_hz_non_finite_raises_validation_error(bad):
    """NaN and infinite expected_hz are rejected with ValidationError."""
    with pytest.raises(sdk.ValidationError):
        sdk.Profile.from_json({"profile_id": "t/v1", "streams": {"cam": {"expected_hz": bad}}})


def test_expected_hz_finite_is_accepted():
    """A finite positive expected_hz of 60 is accepted."""
    p = sdk.Profile.from_json({"profile_id": "t/v1", "streams": {"cam": {"expected_hz": 60}}})
    assert p.streams["cam"].expected_hz == 60


@pytest.mark.parametrize("listing", [sdk.list_criteria, sdk.list_gates])
def test_every_descriptor_has_score_interpretation(listing):
    """Each listed criterion and gate has a non-empty score_interpretation string."""
    entries = listing()
    assert entries
    for e in entries:
        assert isinstance(e["score_interpretation"], str) and e["score_interpretation"].strip()


def test_minimum_camera_rate_interpretation_names_slowest_camera():
    """The minimum_camera_rate interpretation says the score is the slowest assessed camera's."""
    e = next(
        c
        for c in sdk.list_criteria()
        if "minimum_camera_rate" in (c.get("criterion_id"), c.get("id"), c.get("name"))
    )
    assert "slowest assessed camera" in e["score_interpretation"]
