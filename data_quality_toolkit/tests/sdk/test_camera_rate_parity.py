# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Camera-rate parity cases, optional-camera coverage in the timing gate, and the public API surface."""

from __future__ import annotations

import json

import numpy as np
import pytest
from data_quality_toolkit import sdk
from sdk_support import CAM, CAM_L, CAM_R, criterion, entry, gate, make_episode, profile

RATE = "minimum_camera_rate"


def stamps(n, seconds=5.0):
    """``n`` timestamps spanning exactly ``seconds`` from 100."""
    return 100 + np.arange(n) * (seconds / (n - 1))


def prof60(**kwargs):
    """A profile with one camera at 60 Hz."""
    return profile(60.0, **kwargs)


# ---- measured rate on raw rows ---------------------------------------------------------------------------


def test_interior_nan_counts_as_a_row(tmp_path):
    """A NaN between finite endpoints is still a row: a 60 Hz camera with one scores ratio 1."""
    times = stamps(301)
    times[150] = np.nan
    r = criterion(tmp_path, RATE, {CAM: times}, prof60())
    c = entry(r, "cameras", CAM)
    assert c["assessed"] and c["intervals"] == 300 and c["ratio"] == 1.0
    assert r["level"] == 2
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("where", [0, -1])
def test_non_finite_endpoint_leaves_the_camera_unassessed(tmp_path, where):
    """A NaN first or last timestamp makes the rate undefined: unassessed, no NaN anywhere in the result."""
    times = stamps(301)
    times[where] = np.nan
    r = criterion(tmp_path, RATE, {CAM: times}, prof60())
    c = entry(r, "cameras", CAM)
    assert c["assessed"] is False and c["reason"] == "first or last timestamp is not finite"
    assert r["status"] == "unavailable"
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_infinite_endpoint_is_unassessed(tmp_path, bad):
    """An infinite endpoint is treated like NaN."""
    times = stamps(301)
    times[-1] = bad
    r = criterion(tmp_path, RATE, {CAM: times}, prof60())
    assert entry(r, "cameras", CAM)["assessed"] is False
    json.dumps(r, allow_nan=False)


def test_endpoint_nan_makes_the_gate_unavailable_and_names_the_camera(tmp_path):
    """A required camera with a NaN endpoint blocks the composite, which names it, beside an assessable camera."""
    bad = stamps(301)
    bad[0] = np.nan
    prof = profile(60.0, cameras=(CAM, CAM_L))
    r = gate(tmp_path, {CAM: bad, CAM_L: stamps(301)}, prof)
    assert r["status"] == "unavailable" and r["composite_score"] is None
    assert any(CAM in gap and "not finite" in gap for gap in r["coverage"]["missing_evidence"])
    json.dumps(r, allow_nan=False)


def test_endpoint_nan_on_the_only_camera_makes_the_gate_unavailable(tmp_path):
    """With one camera and a NaN endpoint the rate member is unavailable and so is the gate."""
    bad = stamps(301)
    bad[-1] = np.nan
    r = gate(tmp_path, {CAM: bad}, prof60())
    assert r["status"] == "unavailable" and r["composite_score"] is None
    assert r["coverage"]["missing_evidence"]
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize(
    "times", [[], [100.0], [5.0, 5.0, 5.0], [9.0, 5.0], [np.nan]], ids=["empty", "one", "same", "reversed", "nan1"]
)
def test_degenerate_cameras_measure_zero_hz(tmp_path, times):
    """Fewer than two rows or a non-positive span measures 0 Hz, fails, and never yields NaN."""
    r = criterion(tmp_path, RATE, {CAM: times}, prof60())
    c = entry(r, "cameras", CAM)
    assert c["assessed"] and c["measured_hz"] == 0.0 and c["ratio"] == 0.0
    assert r["level"] == 0 and r["score"] == 0.0
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize(("n", "level"), [(258, 0), (259, 2), (260, 2)], ids=["51.4Hz", "51.6Hz", "51.8Hz"])
def test_rate_exactly_at_the_floor_passes(tmp_path, n, level):
    """Against 60 Hz and a 0.86 floor (51.6 Hz): 51.4 Hz fails, exactly 51.6 Hz passes, 51.8 Hz passes."""
    r = criterion(tmp_path, RATE, {CAM: stamps(n)}, prof60(minimum_rate_threshold=0.86))
    assert r["level"] == level
    assert entry(r, "cameras", CAM)["measured_hz"] == pytest.approx((n - 1) / 5.0)


# ---- optional cameras in the timing gate ----------------------------------------------------------------


def optional_profile(rates):
    """Every camera optional; ``rates`` maps camera name to its expected_hz (None for no rate)."""
    streams = {c: sdk.StreamProfile(required=False, expected_hz=hz) for c, hz in rates.items()}
    return sdk.Profile(profile_id="t/v1", streams=streams, camera_streams=tuple(rates))


def test_optional_unassessed_camera_does_not_block_the_gate(tmp_path):
    """With every camera optional and one lacking a rate, the gate completes over the assessed camera."""
    prof = optional_profile({CAM: 60.0, CAM_L: None})
    r = gate(tmp_path, {CAM: stamps(301), CAM_L: stamps(301)}, prof)
    assert r["status"] == "completed" and r["verdict"] == "Ready"
    assert r["coverage"]["missing_evidence"] == []
    unassessed = r["coverage"]["unassessed_optional"]
    assert len(unassessed) == 1 and CAM_L in unassessed[0] and CAM not in unassessed[0].replace(CAM_L, "")


def test_optional_camera_with_endpoint_nan_is_reported_not_blocking(tmp_path):
    """An optional camera whose endpoint is NaN is listed as unassessed while the others score."""
    bad = stamps(301)
    bad[-1] = np.nan
    prof = optional_profile({CAM: 60.0, CAM_L: 60.0})
    r = gate(tmp_path, {CAM: stamps(301), CAM_L: bad}, prof)
    assert r["status"] == "completed"
    assert any(CAM_L in u and "not finite" in u for u in r["coverage"]["unassessed_optional"])


def test_all_optional_cameras_unassessable_is_unavailable(tmp_path):
    """When no camera can be assessed there is no camera evidence, even if all are optional."""
    prof = optional_profile({CAM: None, CAM_L: None, CAM_R: None})
    r = gate(tmp_path, {CAM: stamps(301), CAM_L: stamps(301), CAM_R: stamps(301)}, prof)
    assert r["status"] == "unavailable" and r["composite_score"] is None
    assert r["coverage"]["missing_evidence"]


def test_required_unassessed_camera_still_blocks_and_optional_list_is_empty(tmp_path):
    """A required camera without a rate blocks the composite; unassessed_optional stays an empty list."""
    prof = sdk.Profile(
        profile_id="t/v1",
        streams={CAM: sdk.StreamProfile(expected_hz=60.0), CAM_L: sdk.StreamProfile()},
        camera_streams=(CAM, CAM_L),
    )
    r = gate(tmp_path, {CAM: stamps(301), CAM_L: stamps(301)}, prof)
    assert r["status"] == "unavailable"
    assert any(CAM_L in gap for gap in r["coverage"]["missing_evidence"])
    assert r["coverage"]["unassessed_optional"] == []


def test_complete_gate_reports_an_empty_unassessed_optional_list(tmp_path):
    """A fully assessed gate carries unassessed_optional as an empty list of strings."""
    r = gate(tmp_path, {CAM: stamps(301)}, prof60())
    assert r["coverage"] == {"missing_evidence": [], "unassessed_optional": []}


# ---- public API ------------------------------------------------------------------------------------------


def test_criterion_and_gate_objects_expose_no_evaluate_or_score(tmp_path):
    """Criterion and Gate offer run() only; evaluating a ref and applying a rule to members are not public."""
    path = tmp_path / "ep"
    make_episode(path, {CAM: stamps(301)})
    dataset = sdk.open_dataset(path, prof60())
    for obj in (dataset.get_criterion(RATE), dataset.get_gate("timing")):
        for name in ("evaluate", "score"):
            assert not hasattr(obj, name), name
        assert callable(obj.run)
