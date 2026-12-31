# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The public run signature and open_dataset's validation of a directly constructed Profile."""

from __future__ import annotations

import asyncio
import inspect

import pytest
from data_quality_toolkit import sdk
from sdk_support import Ep, clean_times, write_delivery, write_shard


def _runners(dataset):
    """One Criterion and one Gate bound to ``dataset``."""
    return [dataset.get_criterion("timestamp_integrity"), dataset.get_gate("timing")]


@pytest.fixture
def dataset(root):
    """A one-episode dataset."""
    write_delivery(root, {"s": [Ep("ep_a", times=clean_times())]})
    return sdk.open_dataset(root)


def test_run_signature_is_exactly_episode_and_shard(dataset):
    """Criterion.run and Gate.run take only episode_id and shard_id."""
    for runner in _runners(dataset):
        params = list(inspect.signature(runner.run).parameters)
        assert params == ["episode_id", "shard_id"]


def test_run_rejects_concurrency_keyword(dataset):
    """Passing concurrency= to Criterion.run or Gate.run raises TypeError."""
    for runner in _runners(dataset):
        with pytest.raises(TypeError):
            asyncio.run(runner.run(episode_id="ep_a", concurrency=2))


@pytest.mark.parametrize(
    "bad",
    [
        sdk.Profile(minimum_rate_threshold=0),
        sdk.Profile(minimum_rate_threshold=float("nan")),
        sdk.Profile(profile_id=""),
        sdk.Profile(streams={"cam-a": sdk.StreamProfile(expected_hz=-5)}),
        sdk.Profile(streams={"cam-a": sdk.StreamProfile(required="yes")}),
    ],
    ids=["floor-zero", "floor-nan", "empty-id", "negative-hz", "required-string"],
)
def test_open_dataset_rejects_invalid_profile_before_reading(tmp_path, bad):
    """An invalid directly constructed Profile raises ValidationError, even where no episode exists."""
    with pytest.raises(sdk.ValidationError) as caught:
        sdk.open_dataset(tmp_path / "missing", profile=bad)
    assert "no Human-1M episodes found" not in str(caught.value)


def test_open_dataset_accepts_valid_direct_profile(tmp_path):
    """A valid directly constructed Profile is accepted and used as the dataset's profile."""
    path = write_shard(tmp_path / "ep", [Ep("ep_a", times=clean_times())])
    prof = sdk.Profile(
        profile_id="t/v1",
        streams={"cam-a": sdk.StreamProfile(expected_hz=60.0)},
        minimum_rate_threshold=0.9,
    )
    assert sdk.open_dataset(path, profile=prof).profile is prof


def test_native_reader_names_are_gone():
    """The Human-1M adapter is the only reader: no registry, reader protocol or recorded-config types remain."""
    from data_quality_toolkit.sdk import readers
    from data_quality_toolkit.sdk.readers import base

    for name in ("READERS", "Reader", "NativeReader", "RecordedConfig"):
        assert not hasattr(readers, name) and not hasattr(base, name) and not hasattr(sdk, name), name
    with pytest.raises(ImportError):
        from data_quality_toolkit.sdk.readers import native  # noqa: F401


def test_versions_and_descriptors_name_the_current_contract():
    from data_quality_toolkit.sdk.descriptors import RESULT_SCHEMA_VERSION

    assert RESULT_SCHEMA_VERSION == 4
    versions = {d["id"]: d["version"] for d in [*sdk.list_criteria(), *sdk.list_gates()]}
    assert versions == {
        "command_smoothness": "2.0",
        "hand_articulation_fidelity": "2.0",
        "joint_feasibility": "2.0",
        "joint_quality": "2.0",
        "minimum_camera_rate": "4.0",
        "no_mock_data": "1.0",
        "real_data": "1.0",
        "timestamp_integrity": "4.0",
        "timing": "5.0",
        "wrist_pose_fidelity": "2.0",
    }
    gate = next(g for g in sdk.list_gates() if g["id"] == "timing")
    assert gate["gate_rule"] == {"id": "timing_gate_rule", "version": "5.0"} and gate["members"] == {
        "timestamp_integrity": "4.0",
        "minimum_camera_rate": "4.0",
    }


@pytest.mark.parametrize("listing", [sdk.list_criteria, sdk.list_gates])
def test_every_descriptor_has_score_interpretation(listing):
    entries = listing()
    assert entries
    for e in entries:
        assert isinstance(e["score_interpretation"], str) and e["score_interpretation"].strip()


def test_listed_criteria_describe_delivered_and_acquisition_scope():
    listed = {d["id"]: d for d in sdk.list_criteria()}
    assert "delivered observation time" in listed["timestamp_integrity"]["purpose"]
    assert listed["minimum_camera_rate"]["parameters"]["scope"] == "acquisition"
    assert (
        "slowest assessed camera delivered 95% of its configured rate"
        in listed["minimum_camera_rate"]["score_interpretation"]
    )
    assert all("result_schema" in c for c in sdk.list_criteria())


def test_results_validate_against_their_descriptors_and_the_json_schema(tmp_path):
    from data_quality_toolkit.sdk.criteria import CRITERIA
    from data_quality_toolkit.sdk.descriptors import validate_result
    from data_quality_toolkit.sdk.gates import GATES
    from sdk_support import evaluate, members_of, open_one, profile

    dataset, ref = open_one(tmp_path, clean_times(), profile(60.0))
    for acquisition in (None, {"cam-a": clean_times(60.0)}):
        members = members_of(dataset, ref, acquisition=acquisition)
        for cid, result in members.items():
            validate_result(CRITERIA[cid][0], result)
            assert result["schema_version"] == 4
        out = GATES["timing"][1](members, dataset.profile)
        validate_result(GATES["timing"][0], out)
    validate_result(CRITERIA["timestamp_integrity"][0], evaluate(dataset, "timestamp_integrity", ref))
