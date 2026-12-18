# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The two criteria on Human-1M shards: delivered-time integrity, and acquisition-only camera rate."""

from __future__ import annotations

import json

import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.readers.base import DELIVERED_TIME_BASIS, EpisodeData
from sdk_support import (
    CAM,
    CAM_L,
    CAM_R,
    Ep,
    clean_times,
    criterion,
    entry,
    evaluate,
    gate,
    open_one,
    profile,
    write_shard,
)

INTEGRITY = "timestamp_integrity"
RATE = "minimum_camera_rate"


def cam32(seconds=3.0, start=0.0):
    """Acquisition times at exactly 32 Hz (binary-exact spacing)."""
    return start + np.arange(int(32 * seconds)) / 32.0


def stamps(n, seconds=5.0):
    """``n`` acquisition times spanning exactly ``seconds`` from 100."""
    return 100 + np.arange(n) * (seconds / (n - 1))


# ---- timestamp_integrity ---------------------------------------------------------------------------------


def test_integrity_clean_delivery_passes_with_full_score(tmp_path):
    r = criterion(tmp_path, INTEGRITY, clean_times())
    assert (r["status"], r["level"], r["score"]) == ("completed", 2, 1.0)
    assert r["metrics"]["defect_rows"] == 0 and r["advisories"] == []


def test_integrity_reports_the_delivered_observation_stream_basis_and_scope(tmp_path):
    r = criterion(tmp_path, INTEGRITY, clean_times())
    assert r["evidence"]["scope"] == "delivered observation time"
    stream = entry(r, "streams", "observation")
    assert stream["basis"] == DELIVERED_TIME_BASIS and stream["assessed"] and stream["rows"] == 180
    assert [s["stream"] for s in r["evidence"]["streams"]] == ["observation"]
    assert r["criterion"] == {"id": INTEGRITY, "version": "4.0"} and r["source"]["reader"]["id"] == "human1m"
    json.dumps(r, allow_nan=False)


def test_integrity_counts_repeated_delivered_times(tmp_path):
    r = criterion(tmp_path, INTEGRITY, [0.0, 1.0, 1.0, 2.0])
    assert r["level"] == 2 and r["advisories"] and r["metrics"]["repeated_rows"] == 1
    assert r["score"] == pytest.approx(0.75)


def test_integrity_counts_reversed_delivered_times_as_advisory_not_failure(tmp_path):
    r = criterion(tmp_path, INTEGRITY, [0.0, 1.0, 3.0, 2.0, 4.0])
    assert (r["status"], r["level"]) == ("completed", 2) and r["advisories"]
    assert r["metrics"]["reversed_rows"] == 1 and r["score"] == pytest.approx(0.8)


def test_integrity_counts_non_finite_delivered_times(tmp_path):
    r = criterion(tmp_path, INTEGRITY, [0.0, 1.0, np.nan, 3.0, np.inf, -np.inf])
    assert r["metrics"]["nonfinite_rows"] == 3 and r["metrics"]["rows"] == 6
    assert r["score"] == pytest.approx(0.5) and r["level"] == 2
    json.dumps(r, allow_nan=False)


def test_integrity_compares_a_row_with_the_previous_finite_row(tmp_path):
    r = criterion(tmp_path, INTEGRITY, [1.0, np.nan, 1.0, np.nan, 0.5])
    assert (r["metrics"]["repeated_rows"], r["metrics"]["reversed_rows"], r["metrics"]["nonfinite_rows"]) == (
        1,
        1,
        2,
    )


def test_integrity_judges_the_float32_values_the_shard_stores(tmp_path):
    """Two doubles that differ only below float32 resolution are stored equal, so they count as a repeat."""
    r = criterion(tmp_path, INTEGRITY, [1000.0, 1000.0 + 1e-6, 1001.0])
    assert r["metrics"]["repeated_rows"] == 1


def test_integrity_of_an_episode_with_no_rows_is_unavailable_with_a_reason(tmp_path):
    r = criterion(tmp_path, INTEGRITY, frames=0, times=[])
    assert r["status"] == "unavailable" and r["score"] is None and r["level"] is None
    assert "no delivered stream has timestamps" in r["diagnostic"]["reason"]
    assert entry(r, "streams", "observation")["assessed"] is False


def test_integrity_with_a_required_profile_camera_stays_completed_without_a_missing_stream_entry(tmp_path):
    """Profile cameras are acquisition sources, not delivered streams, so they are never a gap here."""
    r = criterion(tmp_path, INTEGRITY, clean_times(), profile(32.0, cameras=(CAM, CAM_L), required=True))
    assert r["status"] == "completed" and r["score"] == 1.0
    assert [s["stream"] for s in r["evidence"]["streams"]] == ["observation"]


def test_integrity_lists_a_required_observation_stream_that_is_absent():
    data = EpisodeData(ref=None, timestamps={}, bases={})
    prof = sdk.Profile(streams={"observation": sdk.StreamProfile()})
    out = CRITERIA[INTEGRITY][1](data, prof)
    gone = next(s for s in out["evidence"]["streams"] if s["stream"] == "observation")
    assert (
        gone["assessed"] is False and gone["required"] is True and gone["reason"] == "required stream not present"
    )
    assert out["status"] == "unavailable"


def test_a_required_acquisition_camera_is_unavailable_for_the_rate_and_incomplete_for_the_gate(tmp_path):
    prof = profile(32.0, cameras=(CAM,), required=True)
    dataset, ref = open_one(tmp_path, clean_times(), prof)
    rate_result = evaluate(dataset, RATE, ref)
    assert rate_result["status"] == "unavailable" and rate_result["diagnostic"]["reason"]
    assert rate_result["evidence"]["coverage"] == {
        "cameras_declared": 1,
        "with_acquisition_times": 0,
        "assessed": 0,
    }
    assert evaluate(dataset, INTEGRITY, ref)["status"] == "completed"
    verdict = gate(tmp_path / "g", clean_times(), prof)
    assert verdict["verdict"] == "Incomplete" and verdict["status"] == "unavailable"


def test_integrity_carries_the_required_flag_of_the_observation_stream(tmp_path):
    prof = sdk.Profile(streams={"observation": sdk.StreamProfile(required=False)})
    r = criterion(tmp_path, INTEGRITY, clean_times(), prof)
    assert entry(r, "streams", "observation")["required"] is False


def test_integrity_ignores_unavailable_hand_fields(tmp_path):
    """A field the episode declares unavailable does not touch the timestamp judgement."""
    hands = ("observation.state.hand_left_cam", "left_hand_confidence", "left_hand_mask")
    plain = criterion(tmp_path / "a", INTEGRITY, [0.0, 1.0, 1.0, 2.0])
    declared = criterion(tmp_path / "b", INTEGRITY, [0.0, 1.0, 1.0, 2.0], unavailable=hands)
    assert plain["metrics"] == declared["metrics"] and plain["score"] == declared["score"]
    assert declared["status"] == "completed"


def test_integrity_counts_measured_zeros_as_data(tmp_path):
    """A delivered time of exactly 0 is a stored value, not a missing one."""
    r = criterion(tmp_path, INTEGRITY, [0.0, 0.5, 1.0])
    assert r["metrics"] == {
        "defect_rows": 0,
        "rows": 3,
        "nonfinite_rows": 0,
        "repeated_rows": 0,
        "reversed_rows": 0,
    }


def test_integrity_of_several_packed_episodes_is_per_episode(tmp_path):
    shard = write_shard(
        tmp_path / "s", [Ep("a", times=[0, 1, 2]), Ep("b", times=[0, 0, 0, 1]), Ep("c", times=[2, 1])]
    )
    dataset = sdk.open_dataset(shard)
    got = {r.episode_id: evaluate(dataset, INTEGRITY, r)["metrics"]["defect_rows"] for r in dataset.episodes}
    assert got == {"a": 0, "b": 2, "c": 1}


# ---- minimum_camera_rate: unavailable without acquisition evidence ---------------------------------------


def test_rate_is_unavailable_for_a_vanilla_delivery_with_reason_and_coverage(tmp_path):
    r = criterion(tmp_path, RATE, clean_times(60.0), profile(60.0))
    assert r["status"] == "unavailable" and r["score"] is None and r["level"] is None
    assert "acquisition" in r["diagnostic"]["reason"] and "playback" in r["diagnostic"]["reason"]
    assert r["evidence"]["scope"] == "acquisition"
    assert r["evidence"]["coverage"] == {"cameras_declared": 1, "with_acquisition_times": 0, "assessed": 0}
    assert entry(r, "cameras", CAM)["reason"] == "no acquisition source times for this camera"
    assert r["criterion"]["version"] == "3.0"


def test_rate_is_never_scored_from_delivered_rows_or_nominal_fps(tmp_path):
    """Rows at exactly the configured rate, even with video segments declared, give no rate without acquisition."""
    prof = profile(30.0, cameras=("observation.images.main",))
    r = criterion(tmp_path, RATE, [i / 30 for i in range(90)], prof)
    assert r["status"] == "unavailable" and r["metrics"] == {}


def test_rate_with_no_declared_cameras_is_unavailable(tmp_path):
    r = criterion(tmp_path, RATE, clean_times(), sdk.Profile())
    assert r["status"] == "unavailable" and "no camera streams are declared" in r["diagnostic"]["reason"]
    assert r["evidence"]["coverage"]["cameras_declared"] == 0


def test_rate_with_acquisition_but_no_configured_rate_is_unavailable(tmp_path):
    r = criterion(tmp_path, RATE, prof=profile(None), acquisition={CAM: cam32()})
    assert r["status"] == "unavailable" and "no configured rate" in entry(r, "cameras", CAM)["reason"]
    assert r["evidence"]["coverage"]["with_acquisition_times"] == 1


# ---- minimum_camera_rate: scored from acquisition times --------------------------------------------------


def rate(tmp_path, acquisition, prof):
    return criterion(tmp_path, RATE, acquisition=acquisition, prof=prof)


def test_rate_camera_exactly_at_floor_passes(tmp_path):
    r = rate(tmp_path, {CAM: cam32()}, profile(64.0, minimum_rate_threshold=0.5))
    c = entry(r, "cameras", CAM)
    assert c["measured_hz"] == 32.0 and c["below_threshold"] is False
    assert r["status"] == "completed" and r["level"] == 2 and r["score"] == pytest.approx(0.5)
    assert r["evidence"]["coverage"] == {"cameras_declared": 1, "with_acquisition_times": 1, "assessed": 1}
    assert c["basis"] == {"scope": "acquisition"}


def test_rate_camera_just_below_threshold_is_level_zero(tmp_path):
    r = rate(tmp_path, {CAM: np.arange(96) / 31.0}, profile(64.0, minimum_rate_threshold=0.5))
    assert entry(r, "cameras", CAM)["below_threshold"] is True and r["level"] == 0


def test_rate_delayed_start_at_nominal_cadence_passes(tmp_path):
    r = rate(tmp_path, {CAM: cam32(start=500.0)}, profile(32.0))
    assert r["level"] == 2 and entry(r, "cameras", CAM)["measured_hz"] == pytest.approx(32.0)


def test_rate_mid_take_stall_fails(tmp_path):
    times = np.concatenate([cam32(1.0), cam32(1.0, start=11.0)])
    r = rate(tmp_path, {CAM: times}, profile(32.0))
    assert r["level"] == 0 and r["score"] < 0.3


def test_rate_ratio_is_capped_at_one(tmp_path):
    r = rate(tmp_path, {CAM: np.arange(192) / 64.0}, profile(32.0))
    assert entry(r, "cameras", CAM)["ratio"] == 1.0 and r["score"] == 1.0


def test_rate_custom_floor_is_honored(tmp_path):
    times = np.arange(72) / 24.0
    low = rate(tmp_path / "a", {CAM: times}, profile(32.0, minimum_rate_threshold=0.7))
    high = rate(tmp_path / "b", {CAM: times}, profile(32.0, minimum_rate_threshold=0.8))
    assert (low["level"], high["level"]) == (2, 0) and high["metrics"]["rate_threshold"] == 0.8


def test_rate_evidence_carries_targets_and_profile_sources(tmp_path):
    r = rate(tmp_path, {CAM: cam32()}, profile(32.0))
    c = entry(r, "cameras", CAM)
    assert (
        c["configured_hz"] == 32.0
        and c["target_source"] == "profile:t/v1"
        and c["camera_source"] == "profile:t/v1"
    )
    assert r["evidence"]["rate_threshold_source"] == "profile:t/v1" and r["evidence"]["rate_threshold"] == 0.86


def test_rate_camera_names_and_rates_come_from_the_profile_only(tmp_path):
    """An acquisition source the profile does not declare is never measured, whatever the shard carries."""
    prof = sdk.Profile(
        streams={CAM_L: sdk.StreamProfile(expected_hz=32.0), CAM: sdk.StreamProfile(expected_hz=32.0)},
        camera_streams=(CAM_L,),
    )
    r = rate(tmp_path, {CAM_L: cam32(), CAM: np.arange(48) / 16.0}, prof)
    assert [c["stream"] for c in r["evidence"]["cameras"]] == [CAM_L] and r["level"] == 2


@pytest.mark.parametrize("where", [0, -1])
def test_rate_non_finite_endpoint_leaves_the_camera_unassessed(tmp_path, where):
    times = stamps(301)
    times[where] = np.nan
    r = rate(tmp_path, {CAM: times}, profile(60.0))
    c = entry(r, "cameras", CAM)
    assert c["assessed"] is False and c["reason"] == "first or last timestamp is not finite"
    assert r["status"] == "unavailable"
    json.dumps(r, allow_nan=False)


def test_rate_interior_nan_counts_as_a_row(tmp_path):
    times = stamps(301)
    times[150] = np.nan
    r = rate(tmp_path, {CAM: times}, profile(60.0))
    c = entry(r, "cameras", CAM)
    assert c["assessed"] and c["intervals"] == 300 and c["ratio"] == 1.0 and r["level"] == 2


@pytest.mark.parametrize(
    "times", [[], [100.0], [5.0, 5.0, 5.0], [9.0, 5.0]], ids=["empty", "one", "same", "reversed"]
)
def test_rate_degenerate_cameras_measure_zero_hz(tmp_path, times):
    r = rate(tmp_path, {CAM: times}, profile(60.0))
    c = entry(r, "cameras", CAM)
    assert c["assessed"] and c["measured_hz"] == 0.0 and c["ratio"] == 0.0
    assert r["level"] == 0 and r["score"] == 0.0


@pytest.mark.parametrize(("n", "level"), [(258, 0), (259, 2), (260, 2)], ids=["51.4Hz", "51.6Hz", "51.8Hz"])
def test_rate_exactly_at_the_floor_passes(tmp_path, n, level):
    r = rate(tmp_path, {CAM: stamps(n)}, profile(60.0, minimum_rate_threshold=0.86))
    assert r["level"] == level and entry(r, "cameras", CAM)["measured_hz"] == pytest.approx((n - 1) / 5.0)


def test_rate_one_unassessed_camera_does_not_block_the_others(tmp_path):
    prof = sdk.Profile(streams={CAM: sdk.StreamProfile(expected_hz=32.0)}, camera_streams=(CAM, CAM_L))
    r = rate(tmp_path, {CAM: cam32(), CAM_L: cam32()}, prof)
    assert r["status"] == "completed" and r["metrics"]["cameras_assessed"] == 1
    assert entry(r, "cameras", CAM_L)["assessed"] is False


def test_rate_camera_without_acquisition_beside_one_with_is_listed_unassessed(tmp_path):
    r = rate(tmp_path, {CAM_L: cam32()}, profile(32.0, cameras=(CAM, CAM_L)))
    absent = entry(r, "cameras", CAM)
    assert absent["assessed"] is False and absent["reason"] == "no acquisition source times for this camera"
    assert r["status"] == "completed" and r["evidence"]["coverage"]["with_acquisition_times"] == 1


def test_rate_all_cameras_unassessed_is_unavailable(tmp_path):
    r = rate(tmp_path, {CAM: cam32(), CAM_L: cam32(), CAM_R: cam32()}, profile(None, cameras=(CAM, CAM_L, CAM_R)))
    assert r["status"] == "unavailable" and r["score"] is None and r["level"] is None


def test_rate_unavailable_fields_and_zeros_do_not_matter(tmp_path):
    r = criterion(tmp_path, RATE, prof=profile(32.0), acquisition={CAM: cam32()}, unavailable=("left_hand_mask",))
    assert r["status"] == "completed" and r["level"] == 2
