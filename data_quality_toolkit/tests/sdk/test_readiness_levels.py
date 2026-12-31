# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Levels on criteria, the shared readiness rule, must-have minimums and the result schema version."""

from __future__ import annotations

import jsonschema
import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.descriptors import RESULT_SCHEMA_VERSION, validate_result
from data_quality_toolkit.sdk.gates import GATES
from data_quality_toolkit.sdk.gates.readiness import readiness
from sdk_support import CAM, CAM_L, clean_times, evaluate, gate, open_one, profile

MAXIMA = {"a": 2, "b": 2}
ACQ = {CAM: np.arange(96) / 32.0}


@pytest.mark.parametrize(
    ("levels", "minimums", "expected"),
    [
        ({"a": 2, "b": 2}, None, ("Ready", [], [])),
        ({"a": 2, "b": 1}, None, ("Partial", [], [])),
        ({"a": 0, "b": 2}, None, ("Not Ready", ["a"], [])),
        ({"a": 1, "b": 2}, {"a": 2}, ("Partial", [], ["a"])),
        ({"a": 0, "b": None}, None, ("Incomplete", ["a"], [])),
        ({"a": None, "b": None}, None, ("Incomplete", [], [])),
        ({}, None, (None, [], [])),
    ],
    ids=["ready", "partial", "level-zero", "must-have-partial", "failure-and-gap", "all-gaps", "no-criteria"],
)
def test_readiness_rule(levels, minimums, expected):
    """Incomplete outranks a known failure, which is still listed; no applicable criteria has no verdict."""
    assert readiness(levels, MAXIMA, minimums) == expected


def test_criteria_report_a_level_and_never_a_verdict(tmp_path):
    """A completed criterion has a level in its rubric; an unavailable one has none."""
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    # The Joint Quality members read a prepared product, so they have their own tests (test_joint_quality_*).
    for criterion_id in (c for g in ("timing", "real_data") for c in GATES[g][0].members):
        result = evaluate(dataset, criterion_id, ref, ACQ)
        assert "verdict" not in result and result["level"] in CRITERIA[criterion_id][0].levels
    empty = evaluate(dataset, "minimum_camera_rate", ref)
    assert empty["status"] == "unavailable" and empty["level"] is None and empty["score"] is None


def test_integrity_defects_do_not_lower_the_level(tmp_path):
    """Defect rows lower the score and add an advisory; the level stays at its top."""
    dataset, ref = open_one(tmp_path, [0.0, 1.0, 1.0, 2.0], profile(32.0))
    result = evaluate(dataset, "timestamp_integrity", ref)
    assert result["level"] == CRITERIA["timestamp_integrity"][0].max_level and result["score"] < 1
    assert len(result["advisories"]) == 1


def test_incomplete_coverage_does_not_hide_an_observed_unmet_minimum(tmp_path):
    """A slow camera plus a missing required camera: Incomplete, with the failure and unmet minimum listed."""
    prof = sdk.Profile.from_json(
        {
            **profile(32.0, cameras=(CAM, CAM_L), required=True).to_json(),
            "minimum_levels": {"minimum_camera_rate": 2},
        }
    )
    r = gate(tmp_path, clean_times(), prof, acquisition={CAM: np.arange(48) / 16.0})
    assert r["verdict"] == "Incomplete"
    assert r["failed_criteria"] == ["minimum_camera_rate"] and r["must_have_unmet"] == ["minimum_camera_rate"]


def test_must_have_minimum_is_reported_alongside_the_verdict(tmp_path):
    """A met minimum is not listed; a camera below the threshold is level 0, so Not Ready and unmet."""
    base = profile(32.0).to_json()
    ok = gate(
        tmp_path / "a",
        clean_times(),
        sdk.Profile.from_json({**base, "minimum_levels": {"minimum_camera_rate": 2}}),
        acquisition={CAM: np.arange(96) / 32.0},
    )
    assert ok["verdict"] == "Ready" and ok["must_have_unmet"] == []
    bad = gate(
        tmp_path / "b",
        clean_times(),
        sdk.Profile.from_json({**base, "minimum_levels": {"minimum_camera_rate": 1}}),
        acquisition={CAM: np.arange(48) / 16.0},
    )
    assert bad["verdict"] == "Not Ready" and bad["must_have_unmet"] == ["minimum_camera_rate"]


@pytest.mark.parametrize("minimums", [{"timestamp_integrity": 3}, {"no_such_criterion": 1}])
def test_must_haves_are_validated_against_the_catalog(tmp_path, minimums):
    """An unknown criterion id or a level above the criterion's top level is refused, not silently ignored."""
    prof = sdk.Profile.from_json({**profile(32.0).to_json(), "minimum_levels": minimums})
    with pytest.raises(sdk.ValidationError):
        open_one(tmp_path, clean_times(), prof)


@pytest.mark.parametrize("bad", [{"a": -1}, {"a": 1.5}, {"a": True}, {1: 1}, [("a", 1)]])
def test_minimum_levels_must_be_non_negative_integers(bad):
    """Malformed must-have levels are refused when the profile is built."""
    with pytest.raises(sdk.ValidationError):
        sdk.Profile.from_json({"minimum_levels": bad})


def test_minimum_levels_change_the_profile_digest():
    """Must-have levels are part of what a result was judged against."""
    assert sdk.Profile().digest != sdk.Profile(minimum_levels={"timestamp_integrity": 2}).digest


def test_old_schema_version_results_are_not_valid_current_results(tmp_path):
    """A result stamped with an earlier schema version fails validation, so it cannot be reused as current."""
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    result = evaluate(dataset, "minimum_camera_rate", ref, ACQ)
    assert result["schema_version"] == RESULT_SCHEMA_VERSION == 4
    with pytest.raises(jsonschema.ValidationError):
        validate_result(CRITERIA["minimum_camera_rate"][0], {**result, "schema_version": 3})


def test_validate_result_refuses_what_json_cannot_carry_unchanged(tmp_path):
    """A non-serializable result, or one whose JSON round trip differs (colliding int/str keys), is invalid."""
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    result = evaluate(dataset, "minimum_camera_rate", ref, ACQ)
    descriptor = CRITERIA["minimum_camera_rate"][0]
    validate_result(descriptor, result)
    for evidence in ({"counts": {1: 4, "1": 5}}, {"bad": object()}):
        with pytest.raises(jsonschema.ValidationError):
            validate_result(descriptor, {**result, "evidence": evidence})
