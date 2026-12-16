# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Episodes that fail verification: the findings say why and the shard is never published."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from support import (
    FPS,
    MAIN,
    VIEW_IDS,
    WRIST_L,
    add_episode,
    calibration,
    close,
    encode_episode_videos,
    encode_mp4,
    make_world,
    metadata,
    pattern,
    read_shard,
    timestamps,
    write_frames,
)

N = 6
STAMPS = timestamps(N)
END = STAMPS[-1] + 0.01


def assert_not_published(world, path):
    assert path is None and world.published is None
    assert not world.destination.exists()
    assert world.destination.with_name(world.destination.name + ".partial").is_dir()
    assert "shard.incomplete" in world.blocked()


@dataclass
class EpisodeView:
    """The findings of one episode, with ``ok`` meaning no finding blocked publication."""

    findings: list

    @property
    def ok(self):
        return not any(f.effect == "publication_blocked" for f in self.findings)


def run_one(tmp_path, build):
    """Build one episode with ``build(world, episode)`` and close it; return ``(world, episode view, path)``."""
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    build(world, episode)
    path = close(world, episode)
    return world, EpisodeView(world.of(episode_index=0)), path


def ereport_rules(view):
    return {f.code for f in view.findings if f.effect == "publication_blocked"}


def good_videos(episode, count=N, skip=()):
    for video_id in VIEW_IDS:
        if video_id in skip:
            continue
        path = episode.reserve_video_path(video_id)
        encode_mp4(path, [pattern(video_id, i) for i in range(count)])
        episode.submit_video_file(video_id, count)


def test_missing_video(tmp_path):
    def build(world, episode):
        write_frames(episode, N)
        good_videos(episode, skip=(WRIST_L,))

    world, ereport, path = run_one(tmp_path, build)
    assert not ereport.ok and "episode.required_source" in ereport_rules(ereport)
    assert [
        f.video_id
        for f in ereport.findings
        if f.code == "episode.required_source" and f.effect == "publication_blocked"
    ] == [WRIST_L]
    assert_not_published(world, path)


def test_reserved_but_never_encoded_video(tmp_path):
    def build(world, episode):
        write_frames(episode, N)
        good_videos(episode, skip=(WRIST_L,))
        episode.reserve_video_path(WRIST_L)
        result = episode.submit_video_file(WRIST_L, N)
        assert result is False

    world, ereport, path = run_one(tmp_path, build)
    assert "episode.required_source" in ereport_rules(
        ereport
    )  # never submitted; the refused submit: video.missing
    assert "video.missing" in world.rules()
    assert_not_published(world, path)


def test_submitted_count_differs_from_observations(tmp_path):
    def build(world, episode):
        write_frames(episode, N)
        for video_id in VIEW_IDS:
            path = episode.reserve_video_path(video_id)
            encode_mp4(path, [pattern(video_id, i) for i in range(N)])
            episode.submit_video_file(video_id, N - 1 if video_id == MAIN else N)

    world, ereport, path = run_one(tmp_path, build)
    assert [f.video_id for f in ereport.findings if f.code == "video.frame_count_mismatch"] == [MAIN]
    assert not [f for f in ereport.findings if f.code == "video.frame_parity"]  # decoded count equals the rows
    assert not ereport.ok
    assert_not_published(world, path)


def test_encoded_file_shorter_than_reported(tmp_path):
    def build(world, episode):
        write_frames(episode, N)
        for video_id in VIEW_IDS:
            path = episode.reserve_video_path(video_id)
            encode_mp4(path, [pattern(video_id, i) for i in range(N - 2 if video_id == WRIST_L else N)])
            episode.submit_video_file(video_id, N)

    world, ereport, path = run_one(tmp_path, build)
    assert [f.video_id for f in ereport.findings if f.code == "video.frame_count_mismatch"] == [WRIST_L]
    assert [f.video_id for f in ereport.findings if f.code == "video.frame_parity"] == [WRIST_L]
    assert_not_published(world, path)


@pytest.mark.parametrize("damage", ["garbage", "truncated", "empty"])
def test_corrupt_or_truncated_mp4(tmp_path, damage):
    def build(world, episode):
        write_frames(episode, N)
        good_videos(episode, skip=(MAIN,))
        path = episode.reserve_video_path(MAIN)
        encode_mp4(path, [pattern(MAIN, i) for i in range(N)])
        raw = path.read_bytes()
        path.write_bytes(
            {"garbage": b"not an mp4 at all" * 50, "truncated": raw[: len(raw) // 3], "empty": b""}[damage]
        )
        episode.submit_video_file(MAIN, N)

    world, ereport, path = run_one(tmp_path, build)
    assert not ereport.ok
    assert ereport_rules(ereport) & {"video.unreadable", "video.frame_count_mismatch", "video.frame_parity"}
    assert_not_published(world, path)


def test_wrong_resolution(tmp_path):
    """The camera's first usable file sets its size; a later episode at another size is blocked."""
    world = make_world(tmp_path)
    first = add_episode(world, "ep-1", N)
    first.end_episode()
    episode = world.shard.begin_episode(metadata("ep-2"), calibration())
    write_frames(episode, N)
    good_videos(episode, skip=(MAIN,))
    path = episode.reserve_video_path(MAIN)
    encode_mp4(path, [pattern(MAIN, i, 32, 24) for i in range(N)])
    episode.submit_video_file(MAIN, N)
    published = close(world, episode)
    resolution = [f for f in world.of(code="video.resolution")]
    assert [(f.episode_index, f.video_id, f.observed, f.expected) for f in resolution] == [
        (1, MAIN, [32, 24], [64, 48])
    ]
    assert_not_published(world, published)


def test_a_single_episode_may_use_any_size_per_camera(tmp_path):
    def build(world, episode):
        write_frames(episode, N)
        good_videos(episode, skip=(MAIN,))
        path = episode.reserve_video_path(MAIN)
        encode_mp4(path, [pattern(MAIN, i, 32, 24) for i in range(N)])
        episode.submit_video_file(MAIN, N)

    world, ereport, path = run_one(tmp_path, build)
    assert path is not None and ereport.ok and "video.resolution" not in world.rules(None)
    assert world.shard.geometry[MAIN][:2] == (32, 24)


def test_fps_mismatch_fails_and_does_not_publish(tmp_path):
    def build(world, episode):
        write_frames(episode, N)
        good_videos(episode, skip=(MAIN,))
        path = episode.reserve_video_path(MAIN)
        encode_mp4(path, [pattern(MAIN, i) for i in range(N)], fps=FPS // 2)
        episode.submit_video_file(MAIN, N)

    world, ereport, path = run_one(tmp_path, build)
    assert not ereport.ok
    assert [f.video_id for f in ereport.findings if f.code == "video.fps"] == [MAIN]
    assert_not_published(world, path)


def test_small_fps_deviation_is_accepted(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_frames(episode, N)
    for video_id in VIEW_IDS:
        path = episode.reserve_video_path(video_id)
        encode_mp4(path, [pattern(video_id, i) for i in range(N)], fps=29.9 if video_id == MAIN else FPS)
        episode.submit_video_file(video_id, N)
    path = close(world, episode)
    assert path is not None and not world.blocked(), world.findings
    eps = read_shard(path).episodes
    # the recorded interval is the file's actual presentation span at 29.9 fps, not the nominal one
    assert eps.column(f"videos/{MAIN}/to_timestamp").to_pylist() == pytest.approx([N / 29.9], abs=1e-5)
    assert eps.column(f"videos/{MAIN}/from_timestamp").to_pylist() == [0.0]
    assert eps.column(f"videos/{WRIST_L}/to_timestamp").to_pylist() == pytest.approx([N / FPS], abs=1e-5)


def test_gop_and_crf_violations(tmp_path):
    def build(world, episode):
        write_frames(episode, 20, timestamps(20))
        for video_id in VIEW_IDS:
            path = episode.reserve_video_path(video_id)
            frames = [pattern(video_id, 3)] * 20  # static, so no scene-cut keyframes
            if video_id == MAIN:
                encode_mp4(path, frames, gop=40)
            elif video_id == WRIST_L:
                encode_mp4(path, frames, crf=30)
            else:
                encode_mp4(path, frames)
            episode.submit_video_file(video_id, 20)

    world, ereport, path = run_one(tmp_path, build)
    by_view = {(f.code, f.video_id) for f in ereport.findings if f.severity == "error"}
    assert ("video.gop", MAIN) in by_view
    assert ("video.crf", WRIST_L) in by_view
    assert_not_published(world, path)


def test_abandoned_frame_at_end_episode(tmp_path):
    def build(world, episode):
        write_frames(episode, N - 1)
        good_videos(episode, count=N - 1)
        episode.begin_frame(N - 1, STAMPS[-1])

    world, ereport, path = run_one(tmp_path, build)
    assert not ereport.ok
    assert {"frame.abandoned"} <= ereport_rules(ereport)
    assert_not_published(world, path)


@pytest.mark.parametrize(
    "intervals",
    [
        pytest.param([("a", 0.0, STAMPS[2]), ("b", STAMPS[3], END)], id="gap"),
        pytest.param([("a", 0.0, STAMPS[3]), ("b", STAMPS[2], END)], id="overlap"),
        pytest.param([("a", STAMPS[1], END)], id="late_start"),
        pytest.param([("a", 0.0, STAMPS[-1])], id="ends_at_last_observation"),
        pytest.param([("a", 0.0, STAMPS[3])], id="stops_early"),
    ],
)
def test_subtask_coverage(tmp_path, intervals):
    def build(world, episode):
        write_frames(episode, N)
        good_videos(episode)
        for label, start, end in intervals:
            episode.write_subtask(label, start=start, end=end, source_id="s")

    world, ereport, path = run_one(tmp_path, build)
    assert not ereport.ok
    assert "subtask.coverage" in ereport_rules(ereport)
    assert_not_published(world, path)


def test_zero_frame_episode(tmp_path):
    world, ereport, path = run_one(tmp_path, lambda world, episode: None)
    assert not ereport.ok
    assert "episode.required_source" in ereport_rules(ereport)
    assert_not_published(world, path)


def test_empty_shard_is_not_published(tmp_path):
    world = make_world(tmp_path)
    world.shard.end_shard()
    assert world.published is None
    assert world.blocked() == ["shard.empty"]
    assert not world.destination.exists()


def test_one_failed_episode_blocks_the_whole_shard(tmp_path):
    world = make_world(tmp_path)
    good = add_episode(world, "ep-1", N)
    good.end_episode()
    bad = world.shard.begin_episode(metadata("ep-2"), calibration())
    write_frames(bad, N)
    encode_episode_videos(bad, N - 1, submit=False)
    for video_id in VIEW_IDS:
        bad.submit_video_file(video_id, N - 1)
    path = close(world, bad)
    assert world.blocked(episode_index=0) == [] and world.blocked(episode_index=1)
    assert_not_published(world, path)
    assert (world.destination.with_name("shard.partial")).is_dir()


def test_frames_of_failed_episode_never_reach_published_data(tmp_path):
    """After a failed episode the destination stays absent even if later episodes are fine."""
    world = make_world(tmp_path)
    bad = world.shard.begin_episode(metadata("ep-1"), calibration())
    bad.end_episode()
    good = add_episode(world, "ep-2", N)
    path = close(world, good)
    assert world.blocked(episode_index=0) and not world.blocked(episode_index=1)
    assert_not_published(world, path)
