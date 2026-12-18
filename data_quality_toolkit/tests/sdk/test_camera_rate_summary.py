# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``minimum_camera_rate`` from a camera timing summary: the rate arithmetic, unqualified and absent cameras."""

from __future__ import annotations

import asyncio
import json

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.dataset import evaluate_criterion
from sdk_support import (
    CAM,
    CAM_L,
    CAPTURE,
    acquisition_evidence,
    clean_times,
    criterion,
    entry,
    gate,
    open_one,
    profile,
    summary,
    timing_over,
)

RATE = "minimum_camera_rate"


def rate(tmp_path, evidence, prof=None):
    return criterion(tmp_path, RATE, clean_times(), prof or profile(60.0), acquisition=evidence)


@pytest.mark.parametrize(
    ("count", "hz", "level"), [(258, 51.4, 0), (259, 51.6, 2), (260, 51.8, 2)], ids=["258", "259", "260"]
)
def test_counts_over_five_seconds_at_sixty_hz_against_the_default_threshold(tmp_path, count, hz, level):
    r = rate(tmp_path, {CAM: timing_over(count, 5.0)})
    c = entry(r, "cameras", CAM)
    assert r["evidence"]["rate_threshold"] == 0.86
    assert c["measured_hz"] == pytest.approx(hz) and r["level"] == level
    assert c["below_threshold"] is (level == 0)


def test_the_count_exactly_at_the_threshold_passes_because_below_is_strict(tmp_path):
    r = rate(tmp_path, {CAM: timing_over(259, 5.0)})
    c = entry(r, "cameras", CAM)
    assert c["measured_hz"] == pytest.approx(0.86 * 60.0) and c["below_threshold"] is False


@pytest.mark.parametrize("count", [0, 1])
def test_an_empty_or_single_sample_camera_measures_zero_hz(tmp_path, count):
    first = None if count == 0 else 100.0
    r = rate(tmp_path, {CAM: summary(count, first, first)})
    c = entry(r, "cameras", CAM)
    assert c["assessed"] and c["measured_hz"] == 0.0 and c["intervals"] == max(count - 1, 0)
    assert c["sample_count"] == count and r["level"] == 0 and r["score"] == 0.0


@pytest.mark.parametrize("last", [100.0, 99.0], ids=["repeated", "reversed"])
def test_a_repeated_or_reversed_endpoint_measures_zero_hz(tmp_path, last):
    r = rate(tmp_path, {CAM: summary(300, 100.0, last)})
    c = entry(r, "cameras", CAM)
    assert c["measured_hz"] == 0.0 and c["intervals"] == 299 and c["ratio"] == 0.0 and r["level"] == 0


def test_evidence_carries_the_sample_count_and_the_summary_basis(tmp_path):
    r = rate(tmp_path, {CAM: timing_over(301, 5.0, basis="mapped_capture")})
    c = entry(r, "cameras", CAM)
    assert c["sample_count"] == 301 and c["basis"] == "mapped_capture" and c["intervals"] == 300
    assert r["evidence"]["coverage"] == {"cameras_declared": 1, "with_acquisition_times": 1, "assessed": 1}
    json.dumps(r, allow_nan=False)


def test_an_unqualified_camera_is_unassessed_with_its_reason(tmp_path):
    r = rate(tmp_path, {CAM: summary(300, None, None, "unavailable", "receive_only")})
    c = entry(r, "cameras", CAM)
    assert c["assessed"] is False and c["reason"] == "capture times are not qualified: receive_only"
    assert c["sample_count"] == 300 and c["basis"] == "unavailable"
    assert r["status"] == "unavailable" and r["evidence"]["coverage"]["with_acquisition_times"] == 0
    assert "no declared camera has qualified acquisition times" in r["diagnostic"]["reason"]


def test_an_unqualified_camera_does_not_block_a_qualified_one(tmp_path):
    prof = profile(60.0, cameras=(CAM, CAM_L), required=False)
    r = rate(
        tmp_path,
        {CAM: summary(300, None, None, "unavailable", "unknown_clock"), CAM_L: timing_over(301, 5.0)},
        prof,
    )
    assert r["status"] == "completed" and r["metrics"]["cameras_assessed"] == 1
    assert entry(r, "cameras", CAM)["assessed"] is False and r["level"] == 2


def test_a_required_unqualified_camera_makes_the_timing_gate_incomplete(tmp_path):
    r = gate(
        tmp_path,
        clean_times(),
        profile(60.0, required=True),
        acquisition={CAM: summary(300, None, None, "unavailable", "receive_only")},
    )
    assert r["verdict"] == "Incomplete" and r["status"] == "unavailable"
    assert any("minimum_camera_rate" in gap and "qualified" in gap for gap in r["coverage"]["missing_evidence"])
    assert r["members"]["timestamp_integrity"]["status"] == "completed"


def test_a_required_unqualified_camera_beside_a_qualified_one_is_named_and_incomplete(tmp_path):
    r = gate(
        tmp_path,
        clean_times(),
        profile(60.0, cameras=(CAM, CAM_L), required=True),
        acquisition={CAM: summary(300, None, None, "unavailable", "receive_only"), CAM_L: timing_over(301, 5.0)},
    )
    assert r["verdict"] == "Incomplete"
    assert any(CAM in gap and "receive_only" in gap for gap in r["coverage"]["missing_evidence"])


def test_a_camera_absent_from_the_summary_is_unassessed(tmp_path):
    r = rate(tmp_path, {CAM_L: timing_over(301, 5.0)}, profile(60.0, cameras=(CAM, CAM_L)))
    absent = entry(r, "cameras", CAM)
    assert absent["assessed"] is False and absent["reason"] == "no acquisition timing summary for this camera"
    assert "sample_count" not in absent and "basis" not in absent
    assert r["status"] == "completed" and r["evidence"]["coverage"]["with_acquisition_times"] == 1


def test_a_missing_target_rate_leaves_the_camera_unassessed(tmp_path):
    r = rate(tmp_path, {CAM: timing_over(301, 5.0)}, profile(None))
    c = entry(r, "cameras", CAM)
    assert c["reason"] == "no configured rate" and r["status"] == "unavailable"
    assert c["sample_count"] == 301 and c["basis"] == CAPTURE


def test_with_no_assessable_camera_the_criterion_is_unavailable(tmp_path):
    r = rate(tmp_path, {CAM: timing_over(301, 5.0)}, sdk.Profile())
    assert r["status"] == "unavailable" and r["score"] is None and r["level"] is None
    assert "no camera streams are declared" in r["diagnostic"]["reason"]


def test_no_summary_at_all_gives_the_no_evidence_reason(tmp_path):
    r = rate(tmp_path, {})
    assert r["status"] == "unavailable" and "no acquisition evidence" in r["diagnostic"]["reason"]


def test_damaged_evidence_is_an_error_result(tmp_path):
    dataset, ref = open_one(tmp_path, clean_times(), profile(60.0))
    with acquisition_evidence({}, error="file is not Parquet"):
        r = evaluate_criterion(*CRITERIA[RATE], ref, dataset.profile)
    assert r["status"] == "error"
    assert (
        r["diagnostic"]["reason"] == "criterion failed: the acquisition evidence is damaged: file is not Parquet"
    )


# ---- gate coverage when no camera qualified ----------------------------------------------------------------


def test_a_lone_required_unqualified_camera_is_named_with_its_reason_in_the_gate(tmp_path):
    r = gate(
        tmp_path,
        clean_times(),
        profile(60.0, required=True),
        acquisition={CAM: summary(300, None, None, "unavailable", "unknown_clock")},
    )
    assert r["verdict"] == "Incomplete"
    assert r["members"][RATE]["status"] == "unavailable"
    assert r["coverage"]["missing_evidence"] == [
        f"{RATE} cannot assess required stream {CAM}: capture times are not qualified: unknown_clock"
    ]


def test_a_lone_required_camera_with_no_summary_is_named_in_the_gate(tmp_path):
    r = gate(tmp_path, clean_times(), profile(60.0, required=True), acquisition={CAM_L: timing_over(301, 5.0)})
    assert r["verdict"] == "Incomplete"
    assert r["coverage"]["missing_evidence"] == [
        f"{RATE} cannot assess required stream {CAM}: no acquisition timing summary for this camera"
    ]


def test_a_lone_optional_unqualified_camera_falls_back_to_the_criterion_reason(tmp_path):
    r = gate(
        tmp_path,
        clean_times(),
        profile(60.0, required=False),
        acquisition={CAM: summary(300, None, None, "unavailable", "unknown_clock")},
    )
    gaps = r["coverage"]["missing_evidence"]
    assert r["verdict"] == "Incomplete" and len(gaps) == 1
    assert gaps[0].startswith(f"{RATE}: ") and "no declared camera has qualified acquisition times" in gaps[0]
    assert "cannot assess required stream" not in gaps[0]


def test_only_the_required_camera_is_named_when_another_one_qualified(tmp_path):
    r = gate(
        tmp_path,
        clean_times(),
        profile(60.0, cameras=(CAM, CAM_L), required=True),
        acquisition={CAM: summary(300, None, None, "unavailable", "unknown_clock"), CAM_L: timing_over(301, 5.0)},
    )
    assert r["verdict"] == "Incomplete"
    gaps = r["coverage"]["missing_evidence"]
    assert len(gaps) == 1 and CAM in gaps[0] and "unknown_clock" in gaps[0] and CAM_L not in gaps[0]


def test_an_errored_rate_member_reports_its_diagnostic_not_camera_details(tmp_path):
    dataset, ref = open_one(tmp_path, clean_times(), profile(60.0, required=True))
    with acquisition_evidence({}, error="file is not Parquet"):
        r = asyncio.run(dataset.get_gate("timing").run(episode_id=ref.episode_id))
    reason = f"{RATE}: criterion failed: the acquisition evidence is damaged: file is not Parquet"
    assert r["members"][RATE]["status"] == "error" and r["status"] == "error"
    assert r["diagnostic"]["reason"] == reason and r["explanation"] == reason
    assert "cannot assess required stream" not in json.dumps(r)
