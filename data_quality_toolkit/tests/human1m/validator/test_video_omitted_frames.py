# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``VideoTiming.omitted_frames`` lets ``video.fps`` restore declared gaps and nothing else."""

import pytest
from data_quality_toolkit.human1m.types import VideoTiming
from support import MAIN
from vsupport import VIEW_IDS, begin, finish, mp4_bytes, open_world, pts_of, put_videos, write_rows

N, GAP = 60, ((30, 5),)


def _run(tmp_path, *, omitted, gaps=GAP, rows_gaps=GAP, rate=30.0, count=N):
    stamps = list(pts_of(mp4_bytes(MAIN, count, rate, rows_gaps)))
    world = open_world(tmp_path, "integrity")
    episode = begin(world)
    write_rows(episode, count, stamps=stamps)
    put_videos(episode, count, timing=dict.fromkeys(VIEW_IDS, VideoTiming("capture", omitted_frames=omitted)),
               gaps=gaps, rate=rate)  # fmt: skip
    return world, finish(world, episode)


def test_declared_omissions_restore_the_nominal_rate(tmp_path):
    world, published = _run(tmp_path, omitted=5)
    assert published is not None and "video.fps" not in world.blocked()


def test_an_undeclared_gap_still_blocks(tmp_path):
    world, published = _run(tmp_path, omitted=0)
    assert published is None and "video.fps" in world.blocked()


def test_a_wrong_count_blocks(tmp_path):
    world, published = _run(tmp_path, omitted=2)
    assert published is None and "video.fps" in world.blocked()


def test_a_gap_in_the_wrong_place_blocks(tmp_path):
    world, published = _run(tmp_path, omitted=5, rows_gaps=((10, 5),))
    assert published is None and "video.fps" in world.blocked()


def test_an_ordinary_slow_video_still_blocks(tmp_path):
    world, published = _run(tmp_path, omitted=5, gaps=(), rows_gaps=(), rate=24.0)
    assert published is None and "video.fps" in world.blocked()


def test_a_clip_too_short_to_show_a_gap_blocks(tmp_path):
    world, published = _run(tmp_path, omitted=3, gaps=(), rows_gaps=(), count=1)
    assert published is None


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_an_invalid_count_is_refused(tmp_path, bad):
    world = open_world(tmp_path, "integrity")
    episode = begin(world)
    write_rows(episode, N)
    path = episode.reserve_video_path(MAIN)
    path.write_bytes(mp4_bytes(MAIN, N))
    assert episode.submit_video_file(MAIN, N, timing=VideoTiming("capture", omitted_frames=bad)) is False


def test_a_uniform_slow_video_cannot_buy_credit_with_a_declared_count(tmp_path):
    # 25 pictures evenly spaced at 24 fps span one second: six "omissions" would make that 30 fps.
    world, published = _run(tmp_path, omitted=6, gaps=(), rows_gaps=(), rate=24.0, count=25)
    assert published is None and "video.fps" in world.blocked()
