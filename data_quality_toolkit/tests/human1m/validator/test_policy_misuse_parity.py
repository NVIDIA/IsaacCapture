# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Misuse of the writer API raises ``UsageError`` identically under ``validation_policy="strict"`` and ``"warn"``:
the policy changes what happens to a bad value, never what counts as a wrong call."""

import pytest
from data_quality_toolkit.human1m.writer import UsageError
from support import MAIN, metadata, values
from vsupport import begin, calibration, open_world

CAMERA_POSITION = "observation.state.camera_position"
CONFIDENCE = "left_hand_confidence"
POLICIES = ("strict", "warn")


def _open_frame(world):
    return begin(world).begin_frame(0, 0.0)


def _second_episode(world):
    begin(world)
    world.shard.begin_episode(metadata("ep-2"), calibration())


def _end_shard_with_an_open_episode(world):
    begin(world)
    world.shard.end_shard()


def _episode_after_end_shard(world):
    world.shard.end_shard()
    begin(world)


def _frame_while_a_frame_is_open(world):
    episode = begin(world)
    episode.begin_frame(0, 0.0)
    episode.begin_frame(1, 1 / 30)


def _write_to_a_finished_frame(world):
    frame = _open_frame(world)
    for name, value in values(0).items():
        frame.write(name, value)
    frame.end()
    frame.write(CAMERA_POSITION, [0.0, 0.0, 0.0])


def _end_a_finished_frame_twice(world):
    frame = _open_frame(world)
    for name, value in values(0).items():
        frame.write(name, value)
    frame.end()
    frame.end()


def _closed_episode_reused(world):
    episode = begin(world)
    episode.end_episode()
    episode.begin_frame(0, 0.0)


def _duplicate_field(world):
    frame = _open_frame(world)
    frame.write(CAMERA_POSITION, [0.0, 0.5, 1.5])
    frame.write(CAMERA_POSITION, [9.0, 9.0, 9.0])


def _duplicate_field_with_a_bad_value(world):
    frame = _open_frame(world)
    frame.write(CONFIDENCE, 0.5)
    frame.write(CONFIDENCE, 1.5)


def _frame_index_out_of_order(world):
    begin(world).begin_frame(3, 0.0)


def _unknown_field(world):
    _open_frame(world).write("observation.state.bogus", 1)


def _non_str_field(world):
    _open_frame(world).write(3, 1)


def _undeclared_view(world):
    begin(world).reserve_video_path("no-such-view")


def _reserve_twice(world):
    episode = begin(world)
    episode.reserve_video_path(MAIN)
    episode.reserve_video_path(MAIN)


def _non_bool_wait(world):
    world.shard.end_shard(wait_for_validation="yes")


CASES = [
    _second_episode,
    _end_shard_with_an_open_episode,
    _episode_after_end_shard,
    _frame_while_a_frame_is_open,
    _write_to_a_finished_frame,
    _end_a_finished_frame_twice,
    _closed_episode_reused,
    _duplicate_field,
    _duplicate_field_with_a_bad_value,
    _frame_index_out_of_order,
    _unknown_field,
    _non_str_field,
    _undeclared_view,
    _reserve_twice,
    _non_bool_wait,
]


def _outcome(tmp_path, policy, case):
    world = open_world(tmp_path, name=policy, validation_policy=policy)
    error = None
    try:
        case(world)
    except UsageError as caught:
        error = caught
    if error is None:
        pytest.fail(f"{case.__name__} did not raise UsageError under {policy}")
    return str(error), world.rules(None)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__.strip("_"))
def test_misuse_raises_the_same_usage_error_under_both_policies(tmp_path, case):
    strict = _outcome(tmp_path, "strict", case)
    warn = _outcome(tmp_path, "warn", case)
    assert strict == warn


def _write_bad_confidence(tmp_path, policy):
    world = open_world(tmp_path, name=policy, validation_policy=policy)
    frame = _open_frame(world)
    return world, frame, frame.write(CONFIDENCE, 1.5)


def test_a_validation_only_issue_warns_and_writes_under_warn_but_is_refused_under_strict(tmp_path):
    _world, strict_frame, strict_result = _write_bad_confidence(tmp_path, "strict")
    assert strict_result is False and CONFIDENCE not in strict_frame.fields
    world, warn_frame, warn_result = _write_bad_confidence(tmp_path, "warn")
    assert warn_result is True and warn_frame.fields[CONFIDENCE] == 1.5
    (finding,) = [f for f in world.settle() if f.code == "observation.invalid"]
    assert (finding.severity, finding.effect) == ("warning", "continues")
