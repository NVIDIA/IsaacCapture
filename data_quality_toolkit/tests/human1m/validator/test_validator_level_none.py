# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Level ``none`` runs no optional check and delivers no validation finding; it still stores, refuses what
cannot be stored and blocks publication on a failed write. ``integrity`` still blocks the same input."""

import glob

import pyarrow.parquet as pq
import pytest
from data_quality_toolkit.human1m.types import Measured, VideoTiming
from data_quality_toolkit.human1m.writer import UsageError, begin_shard, checks, core, tables
from data_quality_toolkit.human1m.writer.validator import level_rank
from data_quality_toolkit.human1m.writer.validator.rules import NONE_LEVEL, OPERATIONAL_CODES
from support import MAIN, values
from vsupport import (
    VIEW_IDS,
    begin,
    clean_episode,
    finish,
    make_config,
    mp4_bytes,
    open_world,
    pts_of,
    put_videos,
    write_rows,
)

CAMERA_POSITION = "observation.state.camera_position"
N, GAP = 60, ((30, 5),)


def _gapped_video(tmp_path, level):
    """A video with an undeclared gap in its presentation times: ``video.fps`` blocks it at integrity."""
    stamps = list(pts_of(mp4_bytes(MAIN, N, 30.0, GAP)))
    world = open_world(tmp_path, level, name=level)
    episode = begin(world)
    write_rows(episode, N, stamps=stamps)
    put_videos(
        episode, N, timing=dict.fromkeys(VIEW_IDS, VideoTiming("capture", omitted_frames=0)), gaps=GAP, rate=30.0
    )
    return world, finish(world, episode), stamps


def _stored_timestamps(world):
    files = sorted(glob.glob(str(world.destination / "data" / "chunk-*" / "file-*.parquet")))
    return pq.read_table(files[0]).column("timestamp").to_pylist()


def test_none_publishes_what_integrity_blocks_and_delivers_no_finding(tmp_path):
    blocked, refused, _ = _gapped_video(tmp_path, "integrity")
    assert refused is None and "video.fps" in blocked.blocked()
    world, published, stamps = _gapped_video(tmp_path, "none")
    assert published is not None
    assert world.findings == []
    assert world.shard.level == "none"
    assert _stored_timestamps(world) == pytest.approx(stamps, abs=1e-5)  # stored unchanged, irregular as given


@pytest.mark.parametrize("level", ["audit", "capture"])
def test_higher_levels_block_the_same_bad_rate(tmp_path, level):
    world, published, _ = _gapped_video(tmp_path, level)
    assert published is None and "video.fps" in world.blocked()


def test_level_none_has_the_lowest_rank_and_is_not_a_rule_level():
    assert NONE_LEVEL == "none"
    assert level_rank("none") == -1 < level_rank("integrity") < level_rank("capture") < level_rank("audit")


@pytest.mark.parametrize("bad", ["None", "NONE", "off", "full", "", None, 0])
def test_an_unknown_level_raises_naming_the_allowed_levels(tmp_path, bad):
    with pytest.raises(UsageError, match="validation_level") as info:
        begin_shard(tmp_path / "shard", make_config(), validation_level=bad)
    assert isinstance(info.value, ValueError)
    assert all(name in str(info.value) for name in ("none", "integrity", "capture", "audit"))
    assert list(tmp_path.iterdir()) == []


# -- the optional checks are not even called ----------------------------------------------------------------------
def _spy(monkeypatch, owner, name):
    calls = []
    original = getattr(owner, name)

    def spy(*args, **kwargs):
        calls.append(name)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, spy)
    return calls


def _watched_run(tmp_path, monkeypatch, level):
    calls = []
    for owner, name in (
        (core, "check_timing"),
        (core, "check_source_timing"),
        (checks, "check_hand"),
        (tables, "_rate"),
    ):
        calls += [_spy(monkeypatch, owner, name)]
    world = open_world(tmp_path, level, name=level)
    episode = clean_episode(world, source=lambda i, t: {"observation.state.camera_position": Measured(t)},
                            timing=dict.fromkeys(VIEW_IDS, VideoTiming("capture")))  # fmt: skip
    assert finish(world, episode) is not None, world.blocked()
    return world, sorted({name for call in calls for name in call})


def test_integrity_calls_every_optional_check(tmp_path, monkeypatch):
    _, called = _watched_run(tmp_path, monkeypatch, "integrity")
    assert called == ["_rate", "check_hand", "check_source_timing", "check_timing"]


def test_none_never_calls_a_timing_hand_or_rate_check(tmp_path, monkeypatch):
    world, called = _watched_run(tmp_path, monkeypatch, "none")
    assert called == []
    assert world.findings == []


# -- failures to store or publish still count ---------------------------------------------------------------------
def _break_appends(monkeypatch):
    def broken(episode, rows):
        raise OSError("disk full")

    monkeypatch.setattr(tables, "append_rows", broken)


def _write_two_frames(episode):
    for i in range(2):
        frame = episode.begin_frame(i, i / 30.0)
        for field, value in values(i).items():
            frame.write(field, value)
        frame.end()


def test_a_failed_write_at_none_blocks_publication_with_no_callback(tmp_path, monkeypatch):
    _break_appends(monkeypatch)
    world = open_world(tmp_path, "none", handler=None)
    episode = begin(world)
    _write_two_frames(episode)
    episode.end_episode()
    assert world.shard.end_shard() is False
    assert world.published is None and not world.destination.exists()


def test_a_failed_write_at_none_reaches_a_callback_that_is_registered(tmp_path, monkeypatch):
    _break_appends(monkeypatch)
    world = open_world(tmp_path, "none")
    episode = begin(world)
    _write_two_frames(episode)
    episode.end_episode()
    assert world.shard.end_shard() is False
    assert "writer.io_failed" in {f.code for f in world.findings if f.effect == "publication_blocked"}
    assert {f.code for f in world.findings} <= OPERATIONAL_CODES


def test_a_failed_write_at_integrity_blocks_too(tmp_path, monkeypatch):
    _break_appends(monkeypatch)
    world = open_world(tmp_path, "integrity", handler=None)
    episode = begin(world)
    _write_two_frames(episode)
    episode.end_episode()
    assert world.shard.end_shard() is False
    assert world.published is None


# -- what cannot be stored is refused at every level --------------------------------------------------------------
@pytest.mark.parametrize("level", ["none", "integrity"])
def test_a_wrong_shape_is_refused_at_every_level(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    frame = episode.begin_frame(0, 0.0)
    try:
        written = frame.write(CAMERA_POSITION, [1.0, 2.0])
    except Exception as error:  # a refusal that raises still refuses
        written = error
    assert written is not True
    assert CAMERA_POSITION not in frame.fields
