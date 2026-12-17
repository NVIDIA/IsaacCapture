# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A shard recorded with mock data says so once, in ``meta/info.json``."""

import pytest
from data_quality_toolkit.human1m import schema
from data_quality_toolkit.human1m.types import ShardConfig
from data_quality_toolkit.human1m.writer import UsageError, begin_shard
from support import make_world
from test_unavailable_fields import publish, run_episode


def test_a_mock_shard_carries_one_entry_in_the_extensions(tmp_path):
    world = make_world(tmp_path, mock_data=True)
    files = publish(world, run_episode(world, "ep-1"))
    assert files.info[schema.EXTENSION_KEY] == {schema.MOCK_DATA_KEY: True}


def test_a_shard_without_mock_data_says_nothing(tmp_path):
    world = make_world(tmp_path)
    files = publish(world, run_episode(world, "ep-1"))
    assert schema.EXTENSION_KEY not in files.info


def test_it_sits_beside_the_unavailable_fields_marker(tmp_path):
    world = make_world(tmp_path, mock_data=True)
    files = publish(
        world,
        run_episode(
            world, "ep-1", ("left_hand_mask", "right_hand_mask", "left_hand_confidence", "right_hand_confidence")
        ),
    )
    assert files.info[schema.EXTENSION_KEY] == {
        schema.UNAVAILABLE_COLUMN: schema.UNAVAILABLE_FIELDS_VERSION,
        schema.MOCK_DATA_KEY: True,
    }


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_the_declaration_must_be_a_boolean(tmp_path, bad):
    config = ShardConfig(
        layout="collection", fps=30, views=["observation.images.main"], recorded_with_mock_data=bad
    )
    with pytest.raises(UsageError, match="recorded_with_mock_data"):
        begin_shard(tmp_path / "shard", config)
