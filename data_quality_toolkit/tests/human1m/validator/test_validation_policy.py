# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``validation_policy="warn"`` runs every check and reports a failed one as a warning, keeps the value and
publishes; strict (the default) refuses or blocks. What cannot be stored or published fails under both."""

import glob

import pyarrow.parquet as pq
import pytest
from data_quality_toolkit.human1m.types import VideoTiming
from data_quality_toolkit.human1m.writer import UsageError, begin_shard, tables
from support import MAIN, metadata, values
from vsupport import (
    CLEAN,
    VIEW_IDS,
    begin,
    calibration,
    clean_episode,
    finish,
    make_config,
    mp4_bytes,
    open_world,
    pts_of,
    put_video,
    put_videos,
    write_rows,
)

CAMERA_POSITION = "observation.state.camera_position"
CONFIDENCE = "left_hand_confidence"
N, GAP = 60, ((30, 5),)


def _gapped_video(tmp_path, policy):
    """A video with an undeclared gap in its presentation times: ``video.fps`` blocks it when strict."""
    stamps = list(pts_of(mp4_bytes(MAIN, N, 30.0, GAP)))
    world = open_world(tmp_path, name=policy, validation_policy=policy)
    episode = begin(world)
    write_rows(episode, N, stamps=stamps)
    put_videos(
        episode, N, timing=dict.fromkeys(VIEW_IDS, VideoTiming("capture", omitted_frames=0)), gaps=GAP, rate=30.0
    )
    return world, finish(world, episode), stamps


def _stored(world, column):
    files = sorted(glob.glob(str(world.destination / "data" / "chunk-*" / "file-*.parquet")))
    return pq.read_table(files[0]).column(column).to_pylist()


def test_warn_publishes_the_bad_rate_strict_blocks_and_the_timestamps_are_kept(tmp_path):
    blocked, refused, _ = _gapped_video(tmp_path, "strict")
    assert refused is None and "video.fps" in blocked.blocked()
    world, published, stamps = _gapped_video(tmp_path, "warn")
    assert published is not None and world.blocked() == []
    found = [f for f in world.findings if f.code == "video.fps"]
    assert found and {(f.severity, f.effect) for f in found} == {("warning", "continues")}
    assert _stored(world, "timestamp") == pytest.approx(stamps, abs=1e-5)


def _bad_confidence_episode(world, episode_id, bad):
    episode = begin(world, episode_id)
    for i in range(2):
        frame = episode.begin_frame(i, i / 30.0)
        for field, value in values(i).items():
            written = frame.write(field, 1.5 if bad and i == 1 and field == CONFIDENCE else value)
            assert written is True or (bad and not warn_policy(world))
        ended = frame.end()
        assert ended is True or not warn_policy(world)
    put_videos(episode, 2)
    return episode


def warn_policy(world):
    return world.shard.warn


def test_a_bad_value_is_refused_when_strict(tmp_path):
    world = open_world(tmp_path)
    frame = begin(world).begin_frame(0, 0.0)
    written = frame.write(CONFIDENCE, 1.5)
    assert written is False
    assert CONFIDENCE not in frame.fields


def test_one_bad_episode_among_good_ones_is_written_once_with_its_values_and_warnings(tmp_path):
    world = open_world(tmp_path, validation_policy="warn")
    for n in range(3):
        _bad_confidence_episode(world, f"ep-{n}", bad=n == 1).end_episode()
    published = finish(world)
    assert published is not None
    assert world.blocked() == []
    assert sorted(_stored(world, "episode_index")) == [0, 0, 1, 1, 2, 2]
    assert 1.5 in _stored(world, CONFIDENCE)
    (finding,) = [f for f in world.findings if f.code == "observation.invalid"]
    assert (finding.severity, finding.effect, finding.episode_index) == ("warning", "continues", 1)


def test_a_value_that_cannot_be_stored_is_refused_under_warn(tmp_path):
    world = open_world(tmp_path, validation_policy="warn")
    frame = begin(world).begin_frame(0, 0.0)
    written = frame.write(CAMERA_POSITION, [1.0, 2.0])
    assert written is False
    assert CAMERA_POSITION not in frame.fields


def test_a_failed_write_still_blocks_publication_under_warn(tmp_path, monkeypatch):
    def broken(episode, rows):
        raise OSError("disk full")

    monkeypatch.setattr(tables, "append_rows", broken)
    world = open_world(tmp_path, validation_policy="warn")
    episode = clean_episode(world, 2)
    episode.end_episode()
    ended = world.shard.end_shard()
    assert ended is False
    assert world.published is None
    assert "writer.io_failed" in {f.code for f in world.findings if f.effect == "publication_blocked"}


def test_declared_unavailable_fields_are_reported_once_per_episode(tmp_path):
    names = ["left_hand_confidence", "right_hand_confidence"]
    world = open_world(tmp_path, validation_policy="warn")
    for n in range(2):
        world.shard.begin_episode(metadata(f"ep-{n}"), calibration(), unavailable_fields=names).end_episode()
    world.shard.end_shard()
    found = [f for f in world.settle() if f.code == "episode.unavailable_fields"]
    assert [(f.episode_index, f.severity) for f in found] == [(0, "warning"), (1, "warning")]
    assert all(f.observed == sorted(names) for f in found)


@pytest.mark.parametrize("bad", ["none", "Warn", "", None, 0])
def test_an_unknown_policy_raises_naming_the_allowed_values(tmp_path, bad):
    with pytest.raises(UsageError, match="validation_policy") as info:
        begin_shard(tmp_path / "shard", make_config(), validation_policy=bad)
    assert "strict" in str(info.value) and "warn" in str(info.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", ["none", "None", "off", ""])
def test_level_none_no_longer_exists(tmp_path, bad):
    with pytest.raises(UsageError, match="validation_level"):
        begin_shard(tmp_path / "shard", make_config(), validation_level=bad)


def test_warn_keeps_the_valid_timing_entries_and_drops_each_invalid_one(tmp_path):
    from data_quality_toolkit.human1m.types import Measured

    world = open_world(tmp_path, validation_policy="warn")
    frame = begin(world).begin_frame(0, 1.0, source_timing={"bad": object(), "camera": Measured(0.0), "nan": 0.5})
    assert frame.source_timing == {"camera": Measured(0.0)}
    found = [f for f in world.settle() if f.code == "timing.invalid"]
    assert len(found) == 2 and {f.severity for f in found} == {"warning"}


# A media-correspondence gate is not a quality opinion: it blocks publication under both policies.
POLICIES = ("strict", "warn")


def _correspondence_world(tmp_path, policy, case):
    world = open_world(tmp_path, name=policy, validation_policy=policy)
    episode = begin(world)
    if case == "parity":
        write_rows(episode, 30)
        put_videos(episode, 20)  # 30 observation rows, 20 pictures in every view
    elif case == "required_source":
        write_rows(episode)
        put_videos(episode, skip=(VIEW_IDS[1],))  # a declared view is never submitted
    else:
        write_rows(episode)
        put_videos(episode, skip=(MAIN,))
        put_video(episode, MAIN, CLEAN, reported=CLEAN + 1)  # the caller reports more pictures than the file holds
    return world, finish(world, episode)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("parity", "video.frame_parity"),
        ("required_source", "episode.required_source"),
        ("count", "video.frame_count_mismatch"),
    ],
)
def test_a_media_correspondence_failure_blocks_publication_under_both_policies(tmp_path, policy, case, code):
    world, published = _correspondence_world(tmp_path, policy, case)
    assert published is None
    assert not world.destination.exists()
    found = [f for f in world.settle() if f.code == code]
    assert found and {(f.severity, f.effect) for f in found} == {("error", "publication_blocked")}
    assert code in world.blocked()


def test_a_quality_finding_is_still_downgraded_while_a_correspondence_failure_blocks(tmp_path):
    world, published, _ = _gapped_video(tmp_path, "warn")
    assert published is not None and world.blocked() == []
    assert {(f.severity, f.effect) for f in world.of(code="video.fps")} == {("warning", "continues")}
