# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Back-pressure, completion callbacks, validation handlers and handle-state usage errors."""

from __future__ import annotations

import threading
import time

import pytest
from data_quality_toolkit.human1m.types import ShardConfig
from data_quality_toolkit.human1m.writer import UsageError, WriterError, begin_shard
from support import (
    MAIN,
    VIEWS,
    calibration,
    close,
    encode_episode_videos,
    make_world,
    metadata,
    read_shard,
    timestamps,
    values,
    write_frames,
)

TIMEOUT = 30


def write_one(episode, i, stamps, on_complete=None, overrides=None):
    frame = episode.begin_frame(i, stamps[i])
    for name, value in {**values(i), **(overrides or {})}.items():
        frame.write(name, value)
    frame.end(on_complete=on_complete)


# -- (5) bounded buffer ---------------------------------------------------------------------------------------
def test_blocking_io_error_consumes_nothing(tmp_path):
    n = 8
    stamps = timestamps(n)
    world = make_world(tmp_path, max_open_rows=2)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    gate, entered = threading.Event(), threading.Event()
    completed: list[int] = []

    def first():
        completed.append(0)
        entered.set()
        assert gate.wait(TIMEOUT)

    write_one(episode, 0, stamps, on_complete=first)
    assert entered.wait(TIMEOUT)  # the worker is now parked inside the callback
    for i in (1, 2):
        write_one(episode, i, stamps, on_complete=lambda i=i: completed.append(i))
    refusals = 0
    for _ in range(3):
        with pytest.raises(BlockingIOError):
            episode.begin_frame(3, stamps[3])
        refusals += 1
    assert world.rules(None) == []  # a full buffer is not a finding
    gate.set()
    deadline = time.monotonic() + TIMEOUT
    for i in range(3, n):
        while True:
            try:
                write_one(episode, i, stamps)
                break
            except BlockingIOError:
                assert time.monotonic() < deadline
                time.sleep(0.001)
    encode_episode_videos(episode, n)
    path = close(world, episode)
    assert refusals == 3 and path is not None
    assert completed == [0, 1, 2]
    assert world.rules(None) == []
    data = read_shard(path).data
    assert data.column("frame_index").to_pylist() == list(range(n))
    assert data.column("index").to_pylist() == list(range(n))


def test_discard_releases_the_slot(tmp_path):
    world = make_world(tmp_path, max_open_rows=1)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    for _ in range(5):
        episode.begin_frame(0, 0.0).discard()
    write_frames(episode, 1)
    assert world.rules(None) == []


# -- (6) on_complete ------------------------------------------------------------------------------------------
def test_on_complete_order_thread_and_staging(tmp_path):
    n = 6
    stamps = timestamps(n)
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    seen, threads, staged = [], [], []
    staging_file = world.destination.with_name("shard.partial") / ".rows" / "episode_000.parquet"

    def done():
        seen.append(len(seen))
        threads.append(threading.current_thread())
        staged.append(staging_file.is_file() and staging_file.stat().st_size > 0)

    for i in range(n):
        write_one(episode, i, stamps, on_complete=done)
    encode_episode_videos(episode, n)
    published = close(world, episode)
    assert published is not None
    assert seen == list(range(n))
    assert all(t is not threading.main_thread() and t.name == "human1m-writer" for t in threads)
    assert all(staged)


def test_on_complete_means_row_group_flushed_to_staging(tmp_path):
    """At each callback the staging file exists and its size never shrinks (flushed, not synced; no footer yet)."""
    n = 6
    stamps = timestamps(n)
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    staging_file = world.destination.with_name("shard.partial") / ".rows" / "episode_000.parquet"
    sizes: list[int] = []

    def done():
        sizes.append(staging_file.stat().st_size)

    for i in range(n):
        write_one(episode, i, stamps, on_complete=done)
    encode_episode_videos(episode, n)
    close(world, episode)
    assert len(sizes) == n
    assert sizes[0] > 4  # more than the Parquet magic: the first row group is in the file
    assert sizes == sorted(sizes)
    assert sizes[-1] > sizes[0] or len(set(sizes)) == 1  # later row groups add bytes unless batched together


def test_raising_on_complete_does_not_break_writing(tmp_path):
    n = 5
    stamps = timestamps(n)
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    calls = []

    def boom(i):
        calls.append(i)
        raise RuntimeError("callback bug")

    for i in range(n):
        write_one(episode, i, stamps, on_complete=(lambda i=i: boom(i)) if i in (1, 2) else None)
    encode_episode_videos(episode, n)
    path = close(world, episode)
    assert path is not None and not world.settle()
    assert calls == [1, 2]
    assert read_shard(path).data.column("frame_index").to_pylist() == list(range(n))


# -- (7) validation handlers ----------------------------------------------------------------------------------
def build(tmp_path, name, handler):
    n = 4
    world = make_world(tmp_path, name=name, handler=handler)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    far = values(1)["observation.state.hand_left_cam"].copy()
    far[5] = [6.0, 0.0, 0.0]
    stamps = timestamps(n)
    for i in range(n):
        write_one(episode, i, stamps, overrides={"observation.state.hand_left_cam": far} if i == 1 else None)
    encode_episode_videos(episode, n)
    return world, close(world, episode)


def test_far_joint_is_a_warning_and_does_not_block_publication(tmp_path):
    world, path = build(tmp_path, "a", "record")
    assert path is not None
    assert [(f.code, f.severity, f.effect, f.phase, f.episode_index, f.frame_index) for f in world.settle()] == [
        ("hand.joint_far", "warning", "continues", "observation", 0, 1)
    ]


def test_handler_does_not_change_the_output(tmp_path):
    def raising(finding):
        raise ValueError("handler bug")

    runs = {
        "recorded": build(tmp_path, "recorded", "record"),
        "raising": build(tmp_path, "raising", raising),
        "none": build(tmp_path, "none", None),
    }
    paths = {k: v[1] for k, v in runs.items()}
    assert all(p is not None for p in paths.values())
    files = {k: read_shard(p) for k, p in paths.items()}
    for key in ("raising", "none"):
        assert files[key].data.equals(files["recorded"].data)
        assert files[key].episodes.equals(files["recorded"].episodes)
        assert files[key].subtasks.equals(files["recorded"].subtasks)
        assert files[key].info == files["recorded"].info
        for rel in ("data/chunk-000/file-000.parquet", "meta/info.json"):
            assert (paths[key] / rel).read_bytes() == (paths["recorded"] / rel).read_bytes()


def test_raising_handler_still_raises_writer_error_for_rejections(tmp_path):
    def raising(finding):
        raise ValueError("handler bug")

    seen = []

    def record_then_raise(finding):
        seen.append(finding)
        raising(finding)

    world = make_world(tmp_path, handler=record_then_raise)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    frame = episode.begin_frame(0, 0.0)
    with pytest.raises(WriterError):
        frame.write("left_hand_mask", 2)
    world.shard._await_deliveries()  # delivery is on the findings thread, shortly after the call raised
    assert [f.code for f in seen] == ["observation.invalid"]


# -- (9) usage errors -------------------------------------------------------------------------------------------
def finished_episode(world, episode_id="ep-1", n=3):
    episode = world.shard.begin_episode(metadata(episode_id), calibration())
    write_frames(episode, n)
    encode_episode_videos(episode, n)
    return episode


def test_calls_after_end_episode(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    frame = episode.begin_frame(0, 0.0)
    for name, value in values(0).items():
        frame.write(name, value)
    frame.end()
    encode_episode_videos(episode, 1)
    episode.end_episode()
    with pytest.raises(UsageError):
        frame.write("left_hand_mask", 1)
    with pytest.raises(UsageError):
        frame.end()
    with pytest.raises(UsageError):
        episode.begin_frame(1, 0.1)
    with pytest.raises(UsageError):
        episode.write_subtask("a", start=0.0, end=1.0, source_id="s")
    with pytest.raises(UsageError):
        episode.reserve_video_path(MAIN, (64, 48), "h264")
    with pytest.raises(UsageError):
        episode.end_episode()
    world.shard.end_shard()
    assert world.published is not None


def test_second_begin_episode_while_open(tmp_path):
    world = make_world(tmp_path)
    world.shard.begin_episode(metadata("ep-1"), calibration())
    with pytest.raises(WriterError):
        world.shard.begin_episode(metadata("ep-2"), calibration())
    assert world.rules() == ["episode.open"]


def test_duplicate_episode_id(tmp_path):
    world = make_world(tmp_path)
    episode = finished_episode(world)
    episode.end_episode()
    with pytest.raises(WriterError):
        world.shard.begin_episode(metadata("ep-1"), calibration())
    assert world.rules() == ["episode.duplicate"]


def test_reserve_twice_and_unknown_view(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    episode.reserve_video_path(MAIN, (64, 48), "h264")
    with pytest.raises(WriterError):
        episode.reserve_video_path(MAIN, (64, 48), "h264")
    with pytest.raises(WriterError):
        episode.reserve_video_path("observation.images.nope", (64, 48), "h264")
    with pytest.raises(WriterError):
        episode.reserve_video_path("observation.images.wrist_left", (64, 48), "av1")
    assert world.rules() == ["video.reserved", "video.unknown", "video.codec"]


def test_submit_without_reservation_or_twice(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    with pytest.raises(WriterError):
        episode.submit_video_file(MAIN, 3)
    path = episode.reserve_video_path(MAIN, (64, 48), "h264")
    with pytest.raises(WriterError):  # nothing encoded yet
        episode.submit_video_file(MAIN, 3)
    path.write_bytes(b"x")
    episode.submit_video_file(MAIN, 3)
    with pytest.raises(WriterError):
        episode.submit_video_file(MAIN, 3)
    assert world.rules() == ["video.unreserved", "video.missing", "video.submitted"]


def test_existing_destination_and_staging_are_refused(tmp_path):
    findings = []
    config = ShardConfig("collection", 30, VIEWS)
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "keep.txt").write_text("mine")
    with pytest.raises(WriterError):
        begin_shard(tmp_path / "taken", config, on_validation=findings.append)
    assert (tmp_path / "taken" / "keep.txt").read_text() == "mine"
    (tmp_path / "other.partial").mkdir()
    with pytest.raises(WriterError):
        begin_shard(tmp_path / "other", config, on_validation=findings.append)
    with pytest.raises(WriterError):
        begin_shard(tmp_path / "missing_parent" / "s", config, on_validation=findings.append)
    assert [f.code for f in findings] == ["shard.destination", "shard.staging", "shard.destination"]
    assert not (tmp_path / "other").exists()


def test_end_shard_with_open_episode_and_twice(tmp_path):
    world = make_world(tmp_path)
    episode = finished_episode(world)
    with pytest.raises(WriterError):
        world.shard.end_shard()
    episode.end_episode()
    world.shard.end_shard()
    assert world.published is not None
    with pytest.raises(UsageError):
        world.shard.end_shard()
    with pytest.raises(UsageError):
        world.shard.begin_episode(metadata("ep-2"), calibration())
