# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The public run signature and open_dataset's validation of a directly constructed Profile."""

from __future__ import annotations

import asyncio
import inspect

import pytest
from data_quality_toolkit import sdk
from sdk_support import clean_times, make_episode


def _runners(dataset):
    """One Criterion and one Gate bound to ``dataset``."""
    return [dataset.get_criterion("timestamp_integrity"), dataset.get_gate("timing")]


@pytest.fixture
def dataset(root, episode_factory):
    """A one-episode dataset."""
    episode_factory("ep_a", {"cam-a": clean_times()})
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


def test_shard_run_keeps_manifest_order(root, episode_factory, write_manifest):
    """A shard run of a criterion and of a gate returns episodes in manifest order."""
    names = ["ep_c", "ep_a", "ep_d", "ep_b"]
    for n in sorted(names):
        episode_factory(n, {"cam-a": clean_times()})
    write_manifest({"s": names})
    dataset = sdk.open_dataset(root)
    for runner in _runners(dataset):
        out = asyncio.run(runner.run(shard_id="s"))
        assert [e["episode_id"] for e in out["episodes"]] == names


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
    assert "no episodes found" not in str(caught.value)


def test_open_dataset_accepts_valid_direct_profile(tmp_path):
    """A valid directly constructed Profile is accepted and used as the dataset's profile."""
    path = make_episode(tmp_path / "ep", {"cam-a": clean_times()})
    prof = sdk.Profile(
        profile_id="t/v1",
        streams={"cam-a": sdk.StreamProfile(expected_hz=60.0)},
        minimum_rate_threshold=0.9,
    )
    assert sdk.open_dataset(path, profile=prof).profile is prof
