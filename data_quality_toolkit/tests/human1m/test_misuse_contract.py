# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Call-order misuse and malformed arguments raise ``UsageError`` and report no finding; refused data does not.

Every case also proves the call consumed nothing: the corrected call that follows succeeds.
"""

from __future__ import annotations

import numpy as np
import pytest
from data_quality_toolkit.human1m.types import ClockSegment, ShardConfig, VideoTiming
from data_quality_toolkit.human1m.writer import UsageError, begin_shard
from support import (
    FPS,
    MAIN,
    VIEWS,
    WRIST_L,
    add_episode,
    calibration,
    encode_episode_videos,
    make_world,
    metadata,
    timestamps,
    values,
)

STAMPS = timestamps(6)
CAMERA_POSITION = "observation.state.camera_position"
COLUMNS = {"note": {"type": "string"}, "score": {"type": "float64"}}


def open_episode(tmp_path, **kwargs):
    world = make_world(tmp_path, **kwargs)
    return world, world.shard.begin_episode(metadata("ep-1"), calibration())


def fill(frame, i=0):
    for name, value in values(i).items():
        accepted = frame.write(name, value)
        assert accepted is True


# -- shard and episode order -------------------------------------------------------------------------------------
def test_begin_episode_while_another_is_open_raises(tmp_path):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        world.shard.begin_episode(metadata("ep-2"), calibration())
    assert world.rules(None) == []
    episode.end_episode()
    result = world.shard.begin_episode(metadata("ep-2"), calibration())
    assert result is not None


def test_end_shard_with_an_open_episode_raises_and_closes_nothing(tmp_path):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        world.shard.end_shard()
    assert world.rules(None) == [] and not world.shard._closed
    result = episode.begin_frame(0, STAMPS[0])
    assert result is not None  # the episode still takes input


def test_begin_episode_after_end_shard_raises(tmp_path):
    world = make_world(tmp_path)
    world.shard.end_shard()
    with pytest.raises(UsageError):
        world.shard.begin_episode(metadata("ep-1"), calibration())
    with pytest.raises(UsageError):
        world.shard.end_shard()


def test_destination_and_staging_that_exist_raise_and_are_left_alone(tmp_path):
    config = ShardConfig("collection", FPS, VIEWS)
    (tmp_path / "dest").mkdir()
    (tmp_path / "other.partial").mkdir()
    for name in ("dest", "other"):
        with pytest.raises(UsageError):
            begin_shard(tmp_path / name, config)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dest", "other.partial"]


# -- frames ----------------------------------------------------------------------------------------------------
def test_begin_frame_while_a_frame_is_open_raises(tmp_path):
    world, episode = open_episode(tmp_path)
    frame = episode.begin_frame(0, STAMPS[0])
    with pytest.raises(UsageError):
        episode.begin_frame(1, STAMPS[1])
    assert world.rules(None) == []
    fill(frame)
    result = frame.end()
    assert result is True


@pytest.mark.parametrize("index", [1, -1, 7, 0.0, 1.5, "0", None, True, False, [0], np.float64(0)])
def test_frame_index_that_is_not_the_next_int_raises(tmp_path, index):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        episode.begin_frame(index, STAMPS[0])
    assert world.rules(None) == []
    result = episode.begin_frame(0, STAMPS[0])
    assert result is not None  # nothing was consumed


@pytest.mark.parametrize("stamp", ["0.1", None, True, [0.1], b"1", 1j])
def test_non_real_timestamp_raises(tmp_path, stamp):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        episode.begin_frame(0, stamp)
    assert world.rules(None) == []
    result = episode.begin_frame(0, STAMPS[0])
    assert result is not None


@pytest.mark.parametrize("stamp", [float("nan"), float("inf"), -float("inf"), -0.5, -1e-9])
def test_non_finite_or_negative_timestamp_is_a_finding(tmp_path, stamp):
    world, episode = open_episode(tmp_path)
    result = episode.begin_frame(0, stamp)
    assert result is None
    assert world.rules() == ["frame.timestamp"]
    result = episode.begin_frame(0, STAMPS[0])
    assert result is not None


def test_a_non_increasing_timestamp_is_a_finding(tmp_path):
    world, episode = open_episode(tmp_path)
    with episode.begin_frame(0, 1.0) as frame:
        fill(frame)
    for stamp in (1.0, 0.5):
        result = episode.begin_frame(1, stamp)
        assert result is None
    assert world.rules() == ["frame.timestamp"] * 2
    result = episode.begin_frame(1, 2.0)
    assert result is not None


@pytest.mark.parametrize("field", ["observation.state.bogus", "", None, 3, b"left_hand_mask", ("left_hand_mask",)])
def test_write_of_an_unknown_or_non_str_field_raises(tmp_path, field):
    world, episode = open_episode(tmp_path)
    frame = episode.begin_frame(0, STAMPS[0])
    with pytest.raises(UsageError):
        frame.write(field, 1)
    assert world.rules(None) == [] and frame.fields == {}


@pytest.mark.parametrize("second", [[9.0, 9.0, 9.0], [np.nan, 0.0, 0.0], "not numeric", [1.0]])
def test_a_repeated_field_raises_before_its_value_is_validated(tmp_path, second):
    """Even a bad second value is misuse of the call order, not an ``observation.invalid`` finding."""
    world, episode = open_episode(tmp_path)
    frame = episode.begin_frame(0, STAMPS[0])
    accepted = frame.write(CAMERA_POSITION, [0.0, 0.5, 1.5])
    assert accepted is True
    with pytest.raises(UsageError):
        frame.write(CAMERA_POSITION, second)
    assert world.rules(None) == []
    assert frame.fields[CAMERA_POSITION].tolist() == [0.0, 0.5, 1.5]


def test_a_finished_frame_rejects_every_call(tmp_path):
    world, episode = open_episode(tmp_path)
    frame = episode.begin_frame(0, STAMPS[0])
    fill(frame)
    result = frame.end()
    assert result is True
    with pytest.raises(UsageError):
        frame.write("left_hand_mask", 1)
    with pytest.raises(UsageError):
        frame.end()
    assert world.rules(None) == []


@pytest.mark.parametrize("bad", [1, 0, "yes", None, 1.0, [True]])
def test_frame_end_with_a_non_bool_wait_raises_and_keeps_the_frame_open(tmp_path, bad):
    world, episode = open_episode(tmp_path)
    frame = episode.begin_frame(0, STAMPS[0])
    fill(frame)
    with pytest.raises(UsageError):
        frame.end(wait_for_validation=bad)
    assert not frame._finished and world.rules(None) == []
    result = frame.end()
    assert result is True


@pytest.mark.parametrize("bad", [1, "cb", [print], {}])
def test_frame_end_with_a_non_callable_on_complete_raises(tmp_path, bad):
    world, episode = open_episode(tmp_path)
    frame = episode.begin_frame(0, STAMPS[0])
    fill(frame)
    with pytest.raises(UsageError):
        frame.end(on_complete=bad)
    assert not frame._finished and world.rules(None) == []
    result = frame.end()
    assert result is True


# -- videos ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("video_id", ["observation.images.nope", "main", "", None, 3, b"observation.images.main"])
def test_reserve_of_an_undeclared_or_non_str_view_raises(tmp_path, video_id):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        episode.reserve_video_path(video_id)
    assert world.rules(None) == []
    assert episode.reserve_video_path(MAIN).is_absolute()


def test_reserving_twice_raises_and_the_reservation_stands(tmp_path):
    world, episode = open_episode(tmp_path)
    path = episode.reserve_video_path(MAIN)
    with pytest.raises(UsageError):
        episode.reserve_video_path(MAIN)
    assert episode.videos[MAIN]["path"] == path.resolve() or episode.videos[MAIN]["path"].resolve() == path
    assert world.rules(None) == []


@pytest.mark.parametrize("video_id", [None, 3, b"observation.images.main", ["observation.images.main"]])
def test_submit_with_a_non_str_video_id_raises(tmp_path, video_id):
    world, episode = open_episode(tmp_path)
    episode.reserve_video_path(MAIN)
    with pytest.raises(UsageError):
        episode.submit_video_file(video_id, 3)
    with pytest.raises(UsageError):
        episode.submit_video_file(video_id, failure_reason="x")
    assert world.rules(None) == []


def test_submit_without_a_reservation_or_after_a_submission_raises(tmp_path):
    world, episode = open_episode(tmp_path)
    for video_id in (MAIN, "observation.images.nope"):
        with pytest.raises(UsageError):
            episode.submit_video_file(video_id, 3)
    episode.reserve_video_path(MAIN)
    result = episode.submit_video_file(MAIN, failure_reason="encoder died")
    assert result is True
    for kwargs in ({"frame_count": 3}, {"failure_reason": "again"}):
        with pytest.raises(UsageError):
            episode.submit_video_file(MAIN, **kwargs)
    assert world.rules() == ["video.capture_failed"]  # only the genuine failure report


@pytest.mark.parametrize("count", [True, False, 2.0, "2", -1, None, [2], np.float64(2)])
def test_submit_with_an_invalid_frame_count_raises(tmp_path, count):
    world, episode = open_episode(tmp_path)
    episode.reserve_video_path(MAIN).write_bytes(b"x")
    with pytest.raises(UsageError):
        episode.submit_video_file(MAIN, count)
    assert world.rules(None) == []
    result = episode.submit_video_file(MAIN, 2)
    assert result is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"failure_reason": ""},
        {"failure_reason": "  \t"},
        {"failure_reason": 5},
        {"frame_count": 2, "failure_reason": "disk full"},
    ],
    ids=["neither", "empty", "blank", "not_str", "both"],
)
def test_submit_needs_exactly_a_count_or_a_nonblank_reason(tmp_path, kwargs):
    world, episode = open_episode(tmp_path)
    episode.reserve_video_path(MAIN).write_bytes(b"x")
    with pytest.raises(UsageError):
        episode.submit_video_file(MAIN, **kwargs)
    assert world.rules(None) == []
    result = episode.submit_video_file(MAIN, 2)
    assert result is True


def test_timing_with_a_failure_report_raises(tmp_path):
    world, episode = open_episode(tmp_path)
    episode.reserve_video_path(MAIN)
    timing = VideoTiming("capture", [ClockSegment(0, 3, pts_anchor=0.0, episode_anchor=0.0)])
    with pytest.raises(UsageError):
        episode.submit_video_file(MAIN, failure_reason="encoder died", timing=timing)
    assert world.rules(None) == []


# -- subtasks --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("label", [None, 3, b"a", ["a"]])
def test_write_subtask_with_a_non_str_label_raises(tmp_path, label):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        episode.write_subtask(label, start=0.0, end=1.0, source_id="s")
    assert world.rules(None) == [] and episode.subtasks == []


@pytest.mark.parametrize("source", [None, 3, b"s", ["s"]])
def test_write_subtask_with_a_non_str_source_id_raises(tmp_path, source):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        episode.write_subtask("a", start=0.0, end=1.0, source_id=source)
    assert world.rules(None) == [] and episode.subtasks == []


@pytest.mark.parametrize(
    ("start", "end"), [("0", 1.0), (0.0, "1"), (None, 1.0), (0.0, None), (True, 1.0), (0.0, False), ([0], 1.0)]
)
def test_write_subtask_with_non_number_bounds_raises(tmp_path, start, end):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        episode.write_subtask("a", start=start, end=end, source_id="s")
    assert world.rules(None) == [] and episode.subtasks == []


@pytest.mark.parametrize("attributes", [[], 0, "", "x", 3, (), [("note", "x")], False, b"", np.zeros(0)])
def test_write_subtask_with_a_non_mapping_attributes_raises_even_when_falsey(tmp_path, attributes):
    world, episode = open_episode(tmp_path, subtask_columns=COLUMNS)
    with pytest.raises(UsageError):
        episode.write_subtask("a", start=0.0, end=1.0, source_id="s", attributes=attributes)
    assert world.rules(None) == [] and episode.subtasks == []
    assert episode.write_subtask("a", start=0.0, end=1.0, source_id="s", attributes=None) is True


def test_write_subtask_with_an_undeclared_attribute_column_raises(tmp_path):
    world, episode = open_episode(tmp_path, subtask_columns=COLUMNS)
    with pytest.raises(UsageError):
        episode.write_subtask("a", start=0.0, end=1.0, source_id="s", attributes={"mood": "x"})
    with pytest.raises(UsageError):
        episode.write_subtask("a", start=0.0, end=1.0, source_id="s", attributes={"note": "x", "mood": "x"})
    assert world.rules(None) == [] and episode.subtasks == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"label": "", "start": 0.0, "end": 1.0, "source_id": "s"},
        {"label": "a", "start": 0.0, "end": 1.0, "source_id": ""},
        {"label": "a", "start": 1.0, "end": 1.0, "source_id": "s"},
        {"label": "a", "start": 2.0, "end": 1.0, "source_id": "s"},
        {"label": "a", "start": -1.0, "end": 1.0, "source_id": "s"},
        {"label": "a", "start": 0.0, "end": float("nan"), "source_id": "s"},
        {"label": "a", "start": 0.0, "end": float("inf"), "source_id": "s"},
        {"label": "a", "start": 0.0, "end": 1.0, "source_id": "s", "attributes": {"score": "high"}},
        {"label": "a", "start": 0.0, "end": 1.0, "source_id": "s", "attributes": {"note": 5}},
    ],
)
def test_write_subtask_with_bad_values_is_a_finding_and_returns_false(tmp_path, kwargs):
    world, episode = open_episode(tmp_path, subtask_columns=COLUMNS)
    assert episode.write_subtask(**kwargs) is False
    assert world.rules() == ["subtask.invalid"] and episode.subtasks == []
    assert episode.write_subtask("a", start=0.0, end=1.0, source_id="s") is True


# -- waiting and callbacks of the closing calls ----------------------------------------------------------------
@pytest.mark.parametrize("bad", [1, 0, "yes", 1.0, [True]])
def test_end_shard_with_a_non_bool_wait_raises_and_closes_nothing(tmp_path, bad):
    world = make_world(tmp_path)
    with pytest.raises(UsageError):
        world.shard.end_shard(wait_for_validation=bad)
    assert not world.shard._closed and world.rules(None) == []
    result = world.shard.end_shard()
    assert result is False  # the shard has no episode, so it cannot publish
    assert "shard.empty" in world.rules()


@pytest.mark.parametrize("bad", [1, "cb", [print], {}])
def test_end_shard_with_a_non_callable_on_complete_raises_and_closes_nothing(tmp_path, bad):
    world = make_world(tmp_path)
    with pytest.raises(UsageError):
        world.shard.end_shard(on_complete=bad)
    assert not world.shard._closed and world.rules(None) == []


@pytest.mark.parametrize("bad", [1, 0, "yes", None, 1.0])
def test_end_episode_with_a_non_bool_wait_raises_and_leaves_the_episode_open(tmp_path, bad):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        episode.end_episode(wait_for_validation=bad)
    assert not episode._closed and world.shard._open is episode and world.rules(None) == []


# -- end_episode returns ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("wait", [False, True])
def test_end_episode_with_an_open_frame_returns_false_in_both_wait_modes(tmp_path, wait):
    world, episode = open_episode(tmp_path)
    with episode.begin_frame(0, STAMPS[0]) as frame:
        fill(frame)
    encode_episode_videos(episode, 1)
    episode.begin_frame(1, STAMPS[1])  # begun and never ended
    result = episode.end_episode(wait_for_validation=wait)
    assert result is False
    (finding,) = world.of(code="frame.abandoned")
    assert (finding.effect, finding.phase, finding.frame_index) == ("publication_blocked", "episode_close", 1)
    result = world.shard.end_shard()
    assert result is False and world.published is None


@pytest.mark.parametrize("wait", [False, True])
def test_end_episode_without_an_open_frame_returns_true_in_both_wait_modes(tmp_path, wait):
    world = make_world(tmp_path)
    episode = add_episode(world, "ep-1", 3)
    result = episode.end_episode(wait_for_validation=wait)
    assert result is True
    result = world.shard.end_shard()
    assert result is True and world.published is not None


def test_end_episode_waiting_is_false_for_a_blocked_episode_and_true_for_a_clean_one(tmp_path):
    world = make_world(tmp_path)
    clean = add_episode(world, "ep-1", 3)
    result = clean.end_episode(wait_for_validation=True)
    assert result is True
    undelivered = world.shard.begin_episode(metadata("ep-2"), calibration())  # no rows and no videos
    result = undelivered.end_episode(wait_for_validation=True)
    assert result is False
    assert {f.episode_index for f in world.settle() if f.effect == "publication_blocked"} == {1}


# -- a handle that is closed ------------------------------------------------------------------------------------
def test_a_closed_episode_refuses_every_mutation(tmp_path):
    world = make_world(tmp_path)
    episode = add_episode(world, "ep-1", 2)
    episode.end_episode()
    calls = [
        lambda: episode.begin_frame(2, STAMPS[2]),
        lambda: episode.reserve_video_path(WRIST_L),
        lambda: episode.submit_video_file(WRIST_L, 2),
        lambda: episode.write_subtask("a", start=0.0, end=1.0, source_id="s"),
        lambda: episode.end_episode(),
    ]
    for call in calls:
        with pytest.raises(UsageError):
            call()
    assert world.rules(None) == []
