# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The two criteria: timestamp_integrity and minimum_camera_rate, on synthetic episodes."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from data_quality_toolkit import sdk
from sdk_support import CAM, CAM_L, CAM_R, clean_times, criterion, entry, evaluate, open_one, profile

INTEGRITY = "timestamp_integrity"
RATE = "minimum_camera_rate"


def cam32(seconds=3.0, start=0.0):
    """Camera timestamps at exactly 32 Hz (binary-exact spacing)."""
    return start + np.arange(int(32 * seconds)) / 32.0


# ---- timestamp_integrity ---------------------------------------------------------------------------------


def test_integrity_clean_passes_with_full_score(tmp_path):
    """Strictly increasing finite timestamps pass with score 1."""
    r = criterion(tmp_path, INTEGRITY, {"pose": clean_times()})
    assert (r["status"], r["level"], r["score"]) == ("completed", 2, 1.0)
    assert r["metrics"]["defect_rows"] == 0


def test_integrity_repeated_row_warns(tmp_path):
    """A repeated timestamp is counted and warns."""
    r = criterion(tmp_path, INTEGRITY, {"pose": [0.0, 1.0, 1.0, 2.0]})
    assert r["level"] == 2 and r["advisories"] and r["metrics"]["repeated_rows"] == 1
    assert r["score"] == pytest.approx(0.75)


def test_integrity_reversed_row_warns_not_fails(tmp_path):
    """A reversed timestamp is advisory: warn, never fail."""
    r = criterion(tmp_path, INTEGRITY, {"pose": [0.0, 1.0, 3.0, 2.0, 4.0]})
    assert (r["status"], r["level"]) == ("completed", 2) and r["advisories"]
    assert r["metrics"]["reversed_rows"] == 1 and r["score"] == pytest.approx(0.8)


def test_integrity_counts_nan_rows(tmp_path):
    """Non-finite rows are counted and lower the score."""
    r = criterion(tmp_path, INTEGRITY, {"pose": [0.0, 1.0, np.nan, 3.0, np.nan]})
    assert r["metrics"]["nonfinite_rows"] == 2 and r["metrics"]["rows"] == 5
    assert r["level"] == 2 and r["advisories"] and r["score"] == pytest.approx(0.6)


def test_integrity_receive_time_fallback_is_named_in_evidence(tmp_path):
    """A stream with no capture_time falls back to receive_time and the evidence says so."""
    streams = {"pose": clean_times(), "hand": clean_times()}
    r = criterion(tmp_path, INTEGRITY, streams, fields={"hand": "receive_time"})
    assert r["status"] == "completed" and entry(r, "streams", "pose")["field"] == "capture_time"
    assert entry(r, "streams", "hand")["field"] == "receive_time"


def test_integrity_empty_stream_is_unassessed(tmp_path):
    """A stream with no rows is listed as unassessed while others still score."""
    r = criterion(tmp_path, INTEGRITY, {"pose": clean_times(), "empty": []})
    assert r["status"] == "completed"
    assert entry(r, "streams", "empty")["assessed"] is False
    assert entry(r, "streams", "pose")["assessed"] is True


def test_integrity_empty_stream_entry_carries_required(tmp_path):
    """An unassessed empty stream still states whether the profile requires it."""
    prof = sdk.Profile(
        streams={"empty": sdk.StreamProfile(required=False), "pose": sdk.StreamProfile(required=True)}
    )
    r = criterion(tmp_path, INTEGRITY, {"pose": clean_times(), "empty": []}, prof)
    assert entry(r, "streams", "empty")["required"] is False


def test_integrity_required_profile_stream_absent_is_unassessed(tmp_path):
    """A required profile stream missing from the episode is listed as unassessed."""
    prof = sdk.Profile(streams={"gone": sdk.StreamProfile()})
    r = criterion(tmp_path, INTEGRITY, {"pose": clean_times()}, prof)
    gone = entry(r, "streams", "gone")
    assert gone["assessed"] is False and "not present" in gone["reason"]


def test_integrity_only_empty_streams_is_unavailable(tmp_path):
    """When no stream has any rows the criterion is unavailable with a reason."""
    r = criterion(tmp_path, INTEGRITY, {"pose": []})
    assert r["status"] == "unavailable" and r["score"] is None and r["diagnostic"]["reason"]


def test_integrity_no_timestamps_at_all_is_unavailable(tmp_path):
    """An episode whose streams carry no timestamp array is unavailable."""
    dataset, ref = open_one(tmp_path, {"pose": clean_times()})
    shutil.rmtree(ref.path / "pose" / "capture_time")
    r = evaluate(dataset, INTEGRITY, ref)
    assert r["status"] == "unavailable" and "timestamps" in r["diagnostic"]["reason"]


# ---- minimum_camera_rate ---------------------------------------------------------------------------------


def test_rate_camera_exactly_at_floor_passes(tmp_path):
    """A measured rate exactly equal to floor x configured is not below the floor."""
    prof = profile(64.0, minimum_rate_threshold=0.5)
    r = criterion(tmp_path, RATE, {CAM: cam32()}, prof)
    c = entry(r, "cameras", CAM)
    assert c["measured_hz"] == 32.0 and c["below_threshold"] is False
    assert r["level"] == 2 and r["score"] == pytest.approx(0.5)


def test_rate_camera_just_below_threshold_fails(tmp_path):
    """A measured rate strictly below floor x configured fails."""
    prof = profile(64.0, minimum_rate_threshold=0.5)
    times = np.arange(96) / 31.0
    r = criterion(tmp_path, RATE, {CAM: times}, prof)
    assert entry(r, "cameras", CAM)["below_threshold"] is True and r["level"] == 0


def test_rate_delayed_start_at_nominal_cadence_passes(tmp_path):
    """The rate is measured over the camera's own span, so a late start does not count against it."""
    r = criterion(tmp_path, RATE, {CAM: cam32(start=500.0)}, profile(32.0))
    assert r["level"] == 2 and entry(r, "cameras", CAM)["measured_hz"] == pytest.approx(32.0)


def test_rate_mid_take_stall_fails(tmp_path):
    """A camera that stops for most of the take averages far below its configured rate."""
    times = np.concatenate([cam32(1.0), cam32(1.0, start=11.0)])
    r = criterion(tmp_path, RATE, {CAM: times}, profile(32.0))
    assert r["level"] == 0 and r["score"] < 0.3


def test_rate_too_few_timestamps_or_zero_span_measures_zero(tmp_path):
    """One timestamp, or several identical ones, measure 0 Hz and fail."""
    prof = profile(32.0, cameras=(CAM, CAM_L))
    r = criterion(tmp_path, RATE, {CAM: [5.0], CAM_L: [5.0, 5.0, 5.0]}, prof)
    for name in (CAM, CAM_L):
        c = entry(r, "cameras", name)
        assert c["assessed"] and c["measured_hz"] == 0.0 and c["below_threshold"]
    assert r["status"] == "completed" and r["level"] == 0 and r["score"] == 0.0


def test_rate_without_expected_hz_is_unassessed(tmp_path):
    """A camera with no configured rate is unassessed; with no other camera the result is unavailable."""
    r = criterion(tmp_path, RATE, {CAM: cam32()}, profile(None))
    assert r["status"] == "unavailable" and r["diagnostic"]["reason"]
    assert "no configured rate" in entry(r, "cameras", CAM)["reason"]


def test_rate_one_unassessed_camera_does_not_block_the_others(tmp_path):
    """A camera without a rate is listed unassessed while a configured one is scored."""
    prof = sdk.Profile(streams={CAM: sdk.StreamProfile(expected_hz=32.0)}, camera_streams=(CAM, CAM_L))
    r = criterion(tmp_path, RATE, {CAM: cam32(), CAM_L: cam32()}, prof)
    assert r["status"] == "completed" and r["metrics"]["cameras_assessed"] == 1
    assert entry(r, "cameras", CAM_L)["assessed"] is False


def test_rate_all_cameras_unassessed_is_unavailable(tmp_path):
    """Several cameras, none with a configured rate: unavailable, null score."""
    r = criterion(tmp_path, RATE, {CAM: cam32(), CAM_L: cam32(), CAM_R: cam32()})
    assert r["status"] == "unavailable" and r["score"] is None and r["level"] is None


def test_rate_required_camera_absent_is_unassessed(tmp_path):
    """A camera the profile names and requires, but the episode lacks, is listed as unassessed."""
    prof = profile(32.0, cameras=(CAM, CAM_L))
    r = criterion(tmp_path, RATE, {CAM_L: cam32()}, prof)
    absent = entry(r, "cameras", CAM)
    assert absent["assessed"] is False and "not present" in absent["reason"]
    assert r["status"] == "completed" and r["level"] == 2


def test_rate_absent_non_camera_streams_are_ignored_and_absent_optional_camera_is_unassessed(tmp_path):
    """A non-camera stream is never a camera entry; an absent optional profile camera is listed, not required."""
    prof = sdk.Profile(
        streams={
            CAM: sdk.StreamProfile(expected_hz=32.0),
            "pose": sdk.StreamProfile(),
            CAM_L: sdk.StreamProfile(required=False, expected_hz=32.0),
        },
        camera_streams=(CAM, CAM_L),
    )
    r = criterion(tmp_path, RATE, {CAM: cam32()}, prof)
    assert [c["stream"] for c in r["evidence"]["cameras"]] == [CAM, CAM_L]
    assert entry(r, "cameras", CAM_L)["assessed"] is False and entry(r, "cameras", CAM_L)["required"] is False


def test_rate_camera_in_profile_list_but_not_in_streams_and_absent_is_listed_unassessed(tmp_path):
    """A listed camera the episode lacks is reported as unassessed even when the profile has no settings for it."""
    prof = sdk.Profile(streams={CAM: sdk.StreamProfile(expected_hz=32.0)}, camera_streams=(CAM, CAM_L))
    r = criterion(tmp_path, RATE, {CAM: cam32()}, prof)
    assert [c["stream"] for c in r["evidence"]["cameras"]] == [CAM, CAM_L]
    missing = entry(r, "cameras", CAM_L)
    assert missing["assessed"] is False and missing["reason"] == "declared camera not present in the episode"


def test_rate_only_profile_camera_streams_are_measured(tmp_path):
    """Only the profile's camera_streams are measured, even when another stream has a configured rate."""
    prof = sdk.Profile(
        streams={CAM_L: sdk.StreamProfile(expected_hz=32.0), CAM: sdk.StreamProfile(expected_hz=32.0)},
        camera_streams=(CAM_L,),
    )
    slow = np.arange(48) / 16.0
    r = criterion(tmp_path, RATE, {CAM_L: cam32(), CAM: slow}, prof)
    assert [c["stream"] for c in r["evidence"]["cameras"]] == [CAM_L] and r["level"] == 2


def test_rate_custom_floor_is_honored(tmp_path):
    """The same 24 Hz camera passes a 0.7 floor and fails a 0.8 floor against a 32 Hz target."""
    times = np.arange(72) / 24.0
    low = criterion(tmp_path / "a", RATE, {CAM: times}, profile(32.0, minimum_rate_threshold=0.7))
    high = criterion(tmp_path / "b", RATE, {CAM: times}, profile(32.0, minimum_rate_threshold=0.8))
    assert (low["level"], high["level"]) == (2, 0)
    assert high["metrics"]["rate_threshold"] == 0.8


def test_rate_evidence_carries_targets_and_sources(tmp_path):
    """Evidence names the configured rate, where it came from and where the floor came from."""
    r = criterion(tmp_path, RATE, {CAM: cam32()}, profile(32.0))
    c = entry(r, "cameras", CAM)
    assert c["configured_hz"] == 32.0 and c["target_source"] == "profile:t/v1"
    assert r["evidence"]["rate_threshold_source"] == "profile:t/v1"
    assert r["evidence"]["rate_threshold"] == 0.86


def test_rate_ratio_is_capped_at_one(tmp_path):
    """A camera faster than configured scores 1, not above it."""
    r = criterion(tmp_path, RATE, {CAM: np.arange(192) / 64.0}, profile(32.0))
    assert entry(r, "cameras", CAM)["ratio"] == 1.0 and r["score"] == 1.0
