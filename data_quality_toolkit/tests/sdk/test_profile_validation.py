# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Malformed profiles raise ValidationError, never TypeError or AttributeError."""

from __future__ import annotations

import pytest
from data_quality_toolkit import sdk

NAN, INF = float("nan"), float("inf")


def bad(data):
    """Assert that ``data`` is rejected with ValidationError."""
    with pytest.raises(sdk.ValidationError):
        sdk.Profile.from_json(data)


@pytest.mark.parametrize("data", [[], [{"profile_id": "x"}], "profile", 5, None], ids=repr)
def test_top_level_must_be_an_object(data):
    """A profile that is not a JSON object is rejected."""
    bad(data)


@pytest.mark.parametrize("value", [5, True, None, ["a"], {"a": 1}, ""], ids=repr)
def test_profile_id_must_be_a_non_empty_string(value):
    """A non-string or empty profile_id is rejected."""
    bad({"profile_id": value})


@pytest.mark.parametrize("entry", [5, "fast", ["expected_hz"], None, True], ids=repr)
def test_stream_entry_must_be_an_object(entry):
    """A stream whose settings are not an object is rejected."""
    bad({"streams": {"cam-a": entry}})


@pytest.mark.parametrize("value", ["yes", 1, 0, None, "true", []], ids=repr)
def test_required_must_be_a_bool(value):
    """required accepts only true or false."""
    bad({"streams": {"cam-a": {"required": value}}})


@pytest.mark.parametrize("hz", ["60", True, False, NAN, INF, -INF, 0, -1, -0.5, [60], {}], ids=repr)
def test_expected_hz_must_be_a_positive_finite_number(hz):
    """expected_hz rejects strings, booleans, NaN, infinities, zero and negatives."""
    bad({"streams": {"cam-a": {"expected_hz": hz}}})


def test_unknown_nested_field_is_rejected():
    """An unknown key inside a stream's settings is rejected."""
    bad({"streams": {"cam-a": {"expected_hz": 60, "bogus": 1}}})


def test_unknown_top_level_field_is_rejected():
    """An unknown top-level key is rejected."""
    bad({"profile_id": "x/v1", "bogus": 1})


@pytest.mark.parametrize("names", ["cam-a", 5, True, ["cam-a", 3], [None], [""], {"cam-a": 1}], ids=repr)
def test_camera_streams_must_be_a_list_of_names(names):
    """camera_streams rejects a string, a number, a mapping and lists with non-string or empty names."""
    bad({"camera_streams": names})


def test_camera_streams_null_is_accepted():
    """camera_streams: null means no profile camera list."""
    p = sdk.Profile.from_json({"profile_id": "x/v1", "camera_streams": None})
    assert p.camera_streams is None
    assert sdk.Profile.from_json({"profile_id": "x/v1"}).camera_streams is None


@pytest.mark.parametrize("floor", [0, 1.5, NAN, INF, -0.1, "0.5", True, None, [0.5]], ids=repr)
def test_minimum_rate_threshold_must_be_in_the_unit_interval(floor):
    """minimum_rate_threshold rejects 0, values above 1, NaN, infinity, strings, booleans and null."""
    bad({"minimum_rate_threshold": floor})


def test_minimum_rate_threshold_of_one_is_accepted():
    """1 is the top of the allowed range."""
    assert sdk.Profile.from_json({"minimum_rate_threshold": 1}).minimum_rate_threshold == 1


def test_valid_profile_round_trips_through_json():
    """A well-formed profile survives to_json and from_json unchanged."""
    p = sdk.Profile.from_json(
        {
            "profile_id": "x/v1",
            "camera_streams": ["cam-a"],
            "streams": {"cam-a": {"expected_hz": 60}, "pose": {"required": False}},
            "minimum_rate_threshold": 0.9,
        }
    )
    assert sdk.Profile.from_json(p.to_json()) == p


def test_directly_constructed_profile_fails_validate():
    """validate() rejects a hand-built profile with a bad field."""
    with pytest.raises(sdk.ValidationError):
        sdk.Profile(streams={"cam-a": sdk.StreamProfile(expected_hz=-1)}).validate()
    with pytest.raises(sdk.ValidationError):
        sdk.Profile(minimum_rate_threshold=2).validate()


@pytest.mark.parametrize(
    "budgets",
    [
        {"full_fraction": -1},
        {"minimum_fraction": NAN},
        {"minimum_fraction": 0.9, "full_fraction": 0.5},
        {"full_fraction": 1.5},
    ],
    ids=repr,
)
def test_joint_quality_fractions_must_be_ordered_in_range(budgets):
    """A fraction outside (0, 1] or a minimum above full credit is rejected."""
    bad({"profile_id": "x", "joint_quality": {"budgets": budgets}})
