# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Camera size and codec: the first usable verified file of a camera sets them and later files must match.

A calibration feature may also declare the camera's frame size, which every file of that camera must decode at.
"""

from __future__ import annotations

import pytest
from data_quality_toolkit.human1m.types import ShardConfig
from data_quality_toolkit.human1m.writer import UsageError, begin_shard
from support import (
    FPS,
    HEIGHT,
    MAIN,
    VIEWS,
    WIDTH,
    WRIST_L,
    WRIST_R,
    calibration,
    encode_mp4,
    make_world,
    metadata,
    pattern,
    read_shard,
    write_frames,
)

N = 4
INTRINSICS = "camera_intrinsics/main"
SAME = {MAIN: (WIDTH, HEIGHT), WRIST_L: (WIDTH, HEIGHT), WRIST_R: (WIDTH, HEIGHT)}


def episode_with(world, episode_id, sizes=None, *, codec="libx264", fail=(), garbage=(), reported=None):
    """An ended episode: ``sizes`` gives each camera's encoded size; ``fail`` views are reported failed,
    ``garbage`` views hold unreadable bytes, and ``reported`` maps a view to the frame count it reports."""
    episode = world.shard.begin_episode(metadata(episode_id), calibration())
    write_frames(episode, N)
    for video_id, (width, height) in {**SAME, **(sizes or {})}.items():
        path = episode.reserve_video_path(video_id)
        if video_id in fail:
            episode.submit_video_file(video_id, failure_reason="encoder died")
            continue
        if video_id in garbage:
            path.write_bytes(b"not an mp4" * 20)
        else:
            frames = [pattern(video_id, i, width, height) for i in range(N)]
            encode_mp4(path, frames, codec=codec)
        episode.submit_video_file(video_id, (reported or {}).get(video_id, N))
    episode.end_episode(wait_for_validation=True)  # the geometry is set once the episode was verified
    return episode


# -- each camera has its own size and codec --------------------------------------------------------------------
def test_cameras_of_different_sizes_publish_and_info_json_carries_each_shape(tmp_path):
    world = make_world(tmp_path)
    sizes = {MAIN: (64, 48), WRIST_L: (32, 24), WRIST_R: (48, 36)}
    episode_with(world, "ep-1", sizes)
    episode_with(world, "ep-2", sizes)
    result = world.shard.end_shard()
    assert result is True and world.blocked() == []
    assert {v: g[:2] for v, g in world.shard.geometry.items()} == sizes
    features = read_shard(world.destination).info["features"]
    for video_id, (width, height) in sizes.items():
        assert features[video_id]["shape"] == [height, width, 3]
        assert features[video_id]["info"]["video.codec"] == "h264"


def test_a_later_episode_at_another_size_is_blocked_and_the_shard_is_not_published(tmp_path):
    world = make_world(tmp_path)
    episode_with(world, "ep-1")
    episode_with(world, "ep-2", {WRIST_R: (32, 24)})
    result = world.shard.end_shard()
    assert result is False
    (finding,) = world.of(code="video.resolution")
    assert (finding.video_id, finding.episode_index, finding.effect, finding.phase) == (
        WRIST_R,
        1,
        "publication_blocked",
        "video",
    )
    assert (finding.observed, finding.expected, finding.unit) == ([32, 24], [WIDTH, HEIGHT], "pixels")
    assert world.published is None and world.destination.with_name("shard.partial").is_dir()
    assert world.shard.geometry[WRIST_R][:2] == (WIDTH, HEIGHT)


def test_a_codec_change_between_episodes_is_blocked(tmp_path):
    world = make_world(tmp_path)
    episode_with(world, "ep-1")
    episode_with(world, "ep-2", codec="libx265")
    result = world.shard.end_shard()
    assert result is False
    changed = world.of(code="video.codec")
    assert {f.video_id for f in changed} == set(VIEWS) and {f.episode_index for f in changed} == {1}
    assert {(f.observed, f.expected, f.effect) for f in changed} == {("h265", "h264", "publication_blocked")}
    assert world.published is None


@pytest.mark.parametrize("how", ["reported_failed", "zero_frames", "unreadable"])
def test_a_file_that_is_not_usable_never_sets_the_cameras_size_and_a_later_one_does(tmp_path, how):
    world = make_world(tmp_path)
    odd = (32, 24)
    first = {
        "reported_failed": {"fail": (MAIN,)},
        "zero_frames": {"reported": {MAIN: 0}},
        "unreadable": {"garbage": (MAIN,)},
    }[how]
    episode_with(world, "ep-1", {MAIN: odd}, **first)
    assert MAIN not in world.shard.geometry and WRIST_L in world.shard.geometry
    episode_with(world, "ep-2")
    assert world.shard.geometry[MAIN][:2] == (WIDTH, HEIGHT)  # seeded by the valid file only
    result = world.shard.end_shard()
    assert result is False  # the earlier failure still blocks the shard
    assert world.published is None
    assert not {"video.inconsistent", "video.resolution", "video.codec"} & set(world.rules(None))
    assert any(f.episode_index == 0 and f.effect == "publication_blocked" for f in world.settle())
    assert not any(f.episode_index == 1 and f.effect == "publication_blocked" for f in world.settle())


def test_a_valid_later_file_never_clears_an_earlier_failure(tmp_path):
    world = make_world(tmp_path)
    episode_with(world, "ep-1", fail=(MAIN,))
    episode_with(world, "ep-2")
    result = world.shard.end_shard()
    assert result is False
    assert world.blocked(0) == ["video.capture_failed"] and world.blocked(1) == []
    assert world.published is None


def test_the_first_usable_file_wins_even_when_later_files_differ_from_each_other(tmp_path):
    world = make_world(tmp_path)
    episode_with(world, "ep-1", {MAIN: (48, 36)})
    episode_with(world, "ep-2", {MAIN: (32, 24)})
    episode_with(world, "ep-3", {MAIN: (48, 36)})
    result = world.shard.end_shard()
    assert result is False
    assert [(f.episode_index, f.expected) for f in world.of(code="video.resolution")] == [(1, [48, 36])]
    assert world.shard.geometry[MAIN][:2] == (48, 36)


# -- views are unique full video ids ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "views",
    [{MAIN: (64, 48)}, MAIN, [MAIN, MAIN], ["main"], [MAIN, 3], [], None, 7, (MAIN, "observation.images.a-b")],
)
def test_views_that_are_not_a_sequence_of_unique_full_ids_raise(tmp_path, views):
    with pytest.raises(UsageError):
        begin_shard(tmp_path / "s", ShardConfig("collection", FPS, views))
    with pytest.raises(UsageError):
        begin_shard(tmp_path / "m", {"layout": "collection", "fps": FPS, "views": views})
    assert list(tmp_path.iterdir()) == []


def test_views_may_be_a_tuple_or_a_list(tmp_path):
    for name, views in (("a", tuple(VIEWS)), ("b", list(VIEWS))):
        shard = begin_shard(tmp_path / name, ShardConfig("collection", FPS, views))
        assert shard is not None
        shard.discard()


def test_the_view_geometry_type_is_gone():
    from data_quality_toolkit.human1m import types, writer

    assert not hasattr(types, "ViewGeometry") and not hasattr(writer, "ViewGeometry")


# -- an optional declared frame size ---------------------------------------------------------------------------
def declared(**frame):
    return {INTRINSICS: {"shape": [4], "frame": frame}}


def test_a_matching_calibration_frame_publishes_and_info_json_keeps_it(tmp_path):
    world = make_world(tmp_path, calibration_features=declared(width=WIDTH, height=HEIGHT))
    episode_with(world, "ep-1")
    episode_with(world, "ep-2")
    result = world.shard.end_shard()
    assert result is True and world.blocked() == []
    info = read_shard(world.destination).info
    assert info["features"][INTRINSICS]["frame"] == {"width": WIDTH, "height": HEIGHT}


def test_a_calibration_frame_that_differs_from_the_decoded_size_blocks_every_episode(tmp_path):
    world = make_world(tmp_path, calibration_features=declared(width=100, height=HEIGHT))
    episode_with(world, "ep-1")
    episode_with(world, "ep-2")
    result = world.shard.end_shard()
    assert result is False
    found = world.of(code="video.resolution")
    assert [(f.episode_index, f.video_id) for f in found] == [(0, MAIN), (1, MAIN)]
    for f in found:
        assert (f.observed, f.expected, f.unit) == ([WIDTH, HEIGHT], [100, HEIGHT], "pixels")
        assert (f.phase, f.effect) == ("video", "publication_blocked") and "calibration frame" in f.message
    assert world.published is None


@pytest.mark.parametrize(
    ("frame", "blocked"),
    [({"width": WIDTH}, False), ({"height": HEIGHT}, False), ({"width": WIDTH - 1}, True), ({"height": 1}, True)],
    ids=["width_only", "height_only", "width_only_mismatch", "height_only_mismatch"],
)
def test_a_calibration_frame_may_carry_one_dimension(tmp_path, frame, blocked):
    world = make_world(tmp_path, calibration_features={INTRINSICS: {"shape": [4], "frame": frame}})
    episode_with(world, "ep-1")
    result = world.shard.end_shard()
    assert result is (not blocked)
    assert (world.published is None) is blocked
    found = world.of(code="video.resolution")
    if blocked:
        (f,) = found
        assert f.observed == [WIDTH, HEIGHT] and "calibration frame" in f.message
        assert f.expected == [frame.get("width", WIDTH), frame.get("height", HEIGHT)]
    else:
        assert found == []


def test_a_calibration_frame_applies_to_its_own_camera_only(tmp_path):
    world = make_world(tmp_path, calibration_features=declared(width=32, height=24))
    episode_with(world, "ep-1", {MAIN: (32, 24)})
    result = world.shard.end_shard()
    assert result is True and world.blocked() == []


@pytest.mark.parametrize(
    "frame",
    ["64x48", [64, 48], 64, {"width": 0}, {"height": -1}, {"width": 64.0}, {"width": True}, {"width": "64"}],
    ids=["str", "list", "int", "zero", "negative", "float", "bool", "str_width"],
)
def test_a_malformed_calibration_frame_raises_at_begin_shard(tmp_path, frame):
    config = ShardConfig(
        "collection", FPS, VIEWS, calibration_features={INTRINSICS: {"shape": [4], "frame": frame}}
    )
    with pytest.raises(UsageError):
        begin_shard(tmp_path / "s", config)
    assert list(tmp_path.iterdir()) == []
