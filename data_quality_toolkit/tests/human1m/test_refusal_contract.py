# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A refused call returns ``None``/``False`` with an ``input_rejected`` finding and consumes nothing; a wrong call
raises ``UsageError`` with no finding."""

from __future__ import annotations

import threading

import pytest
from data_quality_toolkit.human1m.types import ShardConfig
from data_quality_toolkit.human1m.writer import UsageError, WriterError, begin_shard, checks
from support import (
    MAIN,
    VIEWS,
    World,
    calibration,
    close,
    encode_episode_videos,
    make_world,
    metadata,
    read_shard,
    timestamps,
    values,
)

TIMEOUT = 10
STAMPS = timestamps(3)


def rejected(world: World, code: str) -> list:
    """The findings of ``code``, each asserted to carry the ``input_rejected`` effect."""
    found = world.of(code=code)
    assert found and {f.effect for f in found} == {"input_rejected"}
    return found


def open_episode(tmp_path, **kwargs):
    world = make_world(tmp_path, **kwargs)
    return world, world.shard.begin_episode(metadata("ep-1"), calibration())


def write_all(frame, i=0, skip=None):
    for name, value in values(i).items():
        if name != skip:
            result = frame.write(name, value)
            assert result is True


# -- one row per return value -----------------------------------------------------------------------------------
def test_begin_shard_existing_destination_raises_usage_error(tmp_path):
    findings = []
    (tmp_path / "taken").mkdir()
    with pytest.raises(UsageError, match="already exists"):
        begin_shard(tmp_path / "taken", ShardConfig("collection", 30, VIEWS), on_validation=findings.append)
    assert findings == []
    assert list(tmp_path.iterdir()) == [tmp_path / "taken"]  # nothing was created
    assert begin_shard(tmp_path / "free", ShardConfig("collection", 30, VIEWS)) is not None  # an open still works


def test_begin_episode_refused_returns_none_and_a_corrected_call_opens(tmp_path):
    world = make_world(tmp_path)
    result = world.shard.begin_episode(metadata("ep-1", country="us"), calibration())
    assert result is None
    (finding,) = rejected(world, "episode.metadata")
    assert "country" in finding.message
    result = world.shard.begin_episode(metadata("ep-1"), calibration())
    assert result is not None


def test_begin_frame_refused_returns_none_and_the_index_stays_next(tmp_path):
    world, episode = open_episode(tmp_path)
    with pytest.raises(UsageError):
        episode.begin_frame(1, STAMPS[0])  # not the next index: misuse, no finding
    assert world.of(effect="input_rejected") == []
    result = episode.begin_frame(0, float("nan"))
    assert result is None  # a bad timestamp is a finding
    rejected(world, "frame.timestamp")
    frame = episode.begin_frame(0, STAMPS[0])
    assert frame is not None
    with pytest.raises(UsageError):
        episode.begin_frame(1, STAMPS[1])  # a frame is already open
    assert [f.code for f in world.of(effect="input_rejected")] == ["frame.timestamp"]  # no frame.open finding
    for name, value in values(0).items():
        frame.write(name, value)
    frame.end()
    result = episode.begin_frame(1, STAMPS[1])
    assert result is not None  # the corrected call works


def test_reserve_video_path_misuse_raises_and_the_view_stays_reservable(tmp_path):
    world, episode = open_episode(tmp_path)
    path = episode.reserve_video_path(MAIN)
    assert path.is_absolute()
    for bad in (MAIN, "observation.images.nope", None):  # reserved twice, undeclared, not a string
        with pytest.raises(UsageError):
            episode.reserve_video_path(bad)
    assert world.of(effect="input_rejected") == []
    assert episode.reserve_video_path("observation.images.wrist_left").is_absolute()  # the others stay reservable


def test_write_refused_returns_false_then_the_corrected_write_is_true(tmp_path):
    world, episode = open_episode(tmp_path)
    frame = episode.begin_frame(0, STAMPS[0])
    result = frame.write("left_hand_mask", 2)
    assert result is False
    result = frame.write("left_hand_mask", 1)
    assert result is True
    rejected(world, "observation.invalid")
    with pytest.raises(UsageError):
        frame.write("left_hand_mask", 0)  # a duplicate keeps the first value
    assert world.of(effect="input_rejected") == [world.of(code="observation.invalid")[0]]
    assert list(frame.fields) == ["left_hand_mask"] and float(frame.fields["left_hand_mask"]) == 1.0


def test_submit_video_file_refused_returns_false_and_keeps_the_reservation(tmp_path):
    world, episode = open_episode(tmp_path)
    path = episode.reserve_video_path(MAIN)
    result = episode.submit_video_file(MAIN, 3)
    assert result is False  # no closed file yet
    rejected(world, "video.missing")
    path.write_bytes(b"x")
    with pytest.raises(UsageError):
        episode.submit_video_file(MAIN, -1)  # an invalid count is misuse
    assert [f.code for f in world.of(effect="input_rejected")] == ["video.missing"]
    result = episode.submit_video_file(MAIN, 3)
    assert result is True


def test_write_subtask_refused_returns_false_and_records_nothing(tmp_path):
    world, episode = open_episode(tmp_path)
    assert episode.write_subtask("a", start=1.0, end=0.5, source_id="s") is False
    rejected(world, "subtask.invalid")
    assert episode.subtasks == []
    assert episode.write_subtask("a", start=0.5, end=1.0, source_id="s") is True
    assert len(episode.subtasks) == 1


def test_frame_end_refused_leaves_the_frame_open_until_completed(tmp_path):
    world, episode = open_episode(tmp_path)
    frame = episode.begin_frame(0, STAMPS[0])
    write_all(frame, skip="left_hand_mask")
    result = frame.end()
    assert result is False
    (finding,) = rejected(world, "observation.missing")
    assert finding.field == "left_hand_mask" and finding.frame_index == 0
    with pytest.raises(UsageError):
        episode.begin_frame(1, STAMPS[1])  # still the open frame
    result = frame.write("left_hand_mask", 1)
    assert result is True
    result = frame.end()
    assert result is True
    result = episode.begin_frame(1, STAMPS[1])
    assert result is not None


def test_end_shard_with_an_open_episode_raises_usage_error_then_succeeds_after_end_episode(tmp_path):
    world, episode = open_episode(tmp_path)
    for i in range(3):
        with episode.begin_frame(i, STAMPS[i]) as frame:
            write_all(frame, i)
    encode_episode_videos(episode, 3)
    with pytest.raises(UsageError):
        world.shard.end_shard()
    assert world.of(effect="input_rejected") == []
    assert world.published is None and not world.destination.exists()
    episode.end_episode()
    result = world.shard.end_shard()
    assert result is True
    assert world.published is not None
    assert read_shard(world.destination).data.num_rows == 3


# -- `with frame:` and waiting -----------------------------------------------------------------------------------
def test_with_frame_discards_a_frame_whose_end_was_refused(tmp_path):
    world, episode = open_episode(tmp_path)
    with episode.begin_frame(0, STAMPS[0]) as frame:
        write_all(frame, skip="right_hand_confidence")  # leaving the block ends it, and that is refused
    assert frame._finished
    rejected(world, "observation.missing")
    assert [f.code for f in world.settle() if f.severity == "error"] == ["observation.missing"]
    with episode.begin_frame(0, STAMPS[0]) as again:  # the discarded frame released index 0
        write_all(again)
    with pytest.raises(UsageError):
        frame.write("left_hand_mask", 1)
    encode_episode_videos(episode, 1)
    closed = close(world, episode)
    assert closed is not None
    assert read_shard(world.destination).data.num_rows == 1


def test_a_refused_end_does_not_wait_for_validation(tmp_path):
    release = threading.Event()

    def blocking(finding):
        assert release.wait(TIMEOUT)

    world, episode = open_episode(tmp_path, handler=blocking)
    frame = episode.begin_frame(0, STAMPS[0])
    result = []
    thread = threading.Thread(target=lambda: result.append(frame.end(wait_for_validation=True)), daemon=True)
    thread.start()
    try:
        thread.join(TIMEOUT)
        assert not thread.is_alive() and result == [False]  # the handler is still blocked: it did not wait
    finally:
        release.set()
    thread.join(TIMEOUT)
    world.shard.discard()


# -- the internal unwinding signal never escapes ------------------------------------------------------------------
def test_refused_is_not_public_and_no_refused_call_leaks_it(tmp_path):
    from data_quality_toolkit.human1m import writer

    assert "Refused" not in writer.__all__ and not hasattr(writer, "Refused")
    assert not issubclass(checks.Refused, WriterError)
    world, episode = open_episode(tmp_path)
    frame = episode.begin_frame(0, STAMPS[0])
    calls = [
        lambda: begin_shard(tmp_path, ShardConfig("collection", 30, VIEWS)),
        lambda: world.shard.begin_episode(metadata("ep-2"), calibration()),
        lambda: episode.begin_frame(5, 0.0),
        lambda: episode.reserve_video_path("observation.images.nope"),
        lambda: episode.submit_video_file(MAIN, 1),
        lambda: episode.write_subtask("a", start=2.0, end=1.0, source_id="s"),
        lambda: frame.write("nope", 1),
        lambda: frame.end(),
        lambda: frame.end(wait_for_validation=True),
        lambda: world.shard.end_shard(),
        lambda: world.shard.end_shard(wait_for_validation=False),
    ]
    results = []
    for call in calls:
        try:
            results.append(call())
        except checks.Refused:  # pragma: no cover - the failure being tested for
            pytest.fail("Refused escaped the public API")
        except UsageError:  # misuse raises its own public error and reports no finding
            results.append("usage")
    assert results == ["usage", "usage", "usage", "usage", "usage", False, "usage", False, False, "usage", "usage"]
    errors = [f for f in world.settle() if f.severity == "error"]
    assert {f.effect for f in errors} == {"input_rejected"}
    assert {f.code for f in errors} == {
        "subtask.invalid",
        "observation.missing",
    }
