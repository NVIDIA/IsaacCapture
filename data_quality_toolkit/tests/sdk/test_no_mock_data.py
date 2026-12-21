# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The ``no_mock_data`` criterion and ``real_data`` gate: only a shard that says it holds mock data fails."""

from __future__ import annotations

import asyncio
import json

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.human1m import schema
from sdk_support import Ep, clean_times, write_shard


def _shard(tmp_path, entry):
    root = write_shard(tmp_path / "s", [Ep("a", times=clean_times()), Ep("b", times=clean_times())])
    if entry is not None:
        path = root / "meta" / "info.json"
        info = json.loads(path.read_text())
        info[schema.EXTENSION_KEY] = {**info.get(schema.EXTENSION_KEY, {}), **entry}
        path.write_text(json.dumps(info))
    return root


def _gate(root, episode_id):
    dataset = sdk.open_dataset(root)
    return asyncio.run(dataset.get_gate("real_data").run(episode_id=episode_id))


@pytest.mark.parametrize("entry", [None, {}, {schema.MOCK_DATA_KEY: False}, {"future_key": 1}])
def test_a_shard_without_a_true_mock_entry_passes(tmp_path, entry):
    result = _gate(_shard(tmp_path, entry), "a")
    assert (result["status"], result["verdict"], result["composite_score"]) == ("completed", "Ready", 1.0)


def test_a_shard_recorded_with_mock_data_is_rejected_for_every_episode(tmp_path):
    root = _shard(tmp_path, {schema.MOCK_DATA_KEY: True})
    for episode_id in ("a", "b"):
        result = _gate(root, episode_id)
        assert (result["status"], result["verdict"]) == ("completed", "Not Ready")
        assert result["failed_criteria"] == ["no_mock_data"]
        assert result["members"]["no_mock_data"]["metrics"] == {"recorded_with_mock_data": 1}


def test_the_gate_and_criterion_are_listed():
    assert "real_data" in {g["id"] for g in sdk.list_gates()}
    assert "no_mock_data" in {c["id"] for c in sdk.list_criteria()}


@pytest.mark.parametrize(
    ("status", "diagnostic"),
    [("unavailable", {"reason": "no metadata"}), ("error", {"reason": "criterion failed: boom"})],
)
def test_a_member_that_did_not_complete_gives_an_incomplete_gate_with_a_diagnostic(tmp_path, status, diagnostic):
    from data_quality_toolkit.sdk.descriptors import validate_result
    from data_quality_toolkit.sdk.gates import real_data

    done = _gate(_shard(tmp_path, None), "a")
    member = {**done["members"]["no_mock_data"], "status": status, "score": None, "level": None}
    member["diagnostic"] = diagnostic
    result = real_data.score({"no_mock_data": member}, sdk.Profile())
    assert (result["status"], result["verdict"]) == (status, "Incomplete")
    assert result["diagnostic"] == {"reason": f"no_mock_data: {diagnostic['reason']}"}
    assert result["coverage"]["missing_evidence"] == [f"no_mock_data: {diagnostic['reason']}"]
    validate_result(real_data.DESCRIPTOR, result)
