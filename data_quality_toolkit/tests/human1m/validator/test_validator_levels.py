# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Level selection: the default, validation of the argument, policy validation, and a missing callback."""

from __future__ import annotations

import inspect
import threading

import pytest
import support
from data_quality_toolkit.human1m.writer import EpisodeWriter, FrameWriter, ShardWriter, WriterError, begin_shard
from support import metadata
from vsupport import (
    LEVELS,
    UNSET,
    begin,
    clean_episode,
    covers,
    finish,
    make_config,
    open_world,
    put_videos,
    try_open,
    validator_threads,
    write_rows,
)


def names(root):
    return sorted(p.name for p in root.iterdir())


def test_omitting_the_level_is_integrity(tmp_path):
    world = open_world(tmp_path)
    assert world.shard.level == "integrity" and world.shard.validator.level == "integrity"
    assert validator_threads() == []
    assert "validation_level" in inspect.signature(begin_shard).parameters
    assert inspect.signature(begin_shard).parameters["validation_level"].default == "integrity"
    finish(world, clean_episode(world))
    assert world.published is not None


def test_omitting_the_level_behaves_exactly_as_integrity(tmp_path):
    """A capture-only condition does not fire and the findings of one scenario are identical."""
    outcomes = []
    for index, level in enumerate((UNSET, "integrity")):
        world = open_world(tmp_path, level, name=f"s{index}", policy={"min_free_gib": 1e12})
        episode = begin(world)
        write_rows(episode, 3, fields=lambda i: support.values(i))
        with pytest.raises(WriterError):
            episode.begin_frame(7, 5.0)
        outcomes.append((world.shard.level, [(f.code, f.phase, f.effect) for f in world.settle()]))
        world.shard.discard()
    assert outcomes[0] == outcomes[1] == ("integrity", [("frame.index", "observation", "input_rejected")])


@pytest.mark.parametrize("level", LEVELS)
def test_each_level_is_accepted_and_fixed_for_the_shard_life(tmp_path, level):
    world = open_world(tmp_path, level)
    shard = world.shard
    assert shard.level == level
    episode = clean_episode(world)
    assert shard.level == level
    assert bool(validator_threads()) == (level != "integrity")  # monitoring exists only at capture and above
    assert finish(world, episode) is not None
    assert shard.level == level and validator_threads() == []


def test_the_level_cannot_be_changed_after_begin_shard():
    for cls in (ShardWriter.begin_episode, EpisodeWriter.begin_frame, EpisodeWriter.reserve_video_path):
        assert "validation_level" not in inspect.signature(cls).parameters
    assert "validation_level" not in inspect.signature(FrameWriter.end).parameters
    assert inspect.signature(begin_shard).parameters["validation_level"].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("bad", ["full", "CAPTURE", "", " capture", None, 1, 0, True, ["capture"], b"capture"])
@pytest.mark.parametrize("config", ["valid", "mapping"])
def test_invalid_level_raises_value_error_and_creates_nothing(tmp_path, bad, config):
    before = {t for t in threading.enumerate()}
    cfg = make_config() if config == "valid" else {"layout": "collection", "fps": 30, "views": {}}
    destination = tmp_path / "shard"
    findings = []
    with pytest.raises(ValueError, match="validation_level") as info:
        begin_shard(destination, cfg, validation_level=bad, on_validation=findings.append)
    assert not isinstance(info.value, WriterError)  # an argument error, not a finding
    assert names(tmp_path) == [] and not destination.exists()
    assert not destination.with_name("shard.partial").exists()
    assert findings == []  # no finding either: nothing was opened
    assert {t for t in threading.enumerate()} <= before


def test_invalid_level_leaves_a_later_valid_open_possible(tmp_path):
    with pytest.raises(ValueError):
        begin_shard(tmp_path / "shard", make_config(), validation_level="nope")
    world = open_world(tmp_path, "capture")
    finish(world, clean_episode(world))
    assert world.published is not None


# -- capture_policy ---------------------------------------------------------------------------------------------
BAD_POLICIES = [
    {"unknown_threshold": 1.0},
    {"stall_s": 0},
    {"stall_s": -1.0},
    {"min_free_gib": float("nan")},
    {"min_free_gib": float("inf")},
    {"freeze_s": "1"},
    {"freeze_s": True},
    {"stall_s": None},
    ["stall_s"],
]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("policy", BAD_POLICIES, ids=repr)
@covers("config.capture_policy")
def test_bad_capture_policy_is_refused_with_a_finding_and_nothing_is_created(tmp_path, level, policy):
    world, findings, error = try_open(tmp_path, level, policy=policy)
    assert world is None and isinstance(error, WriterError)
    (finding,) = findings
    assert (finding.code, finding.phase, finding.severity, finding.effect) == (
        "config.capture_policy",
        "declaration",
        "error",
        "input_rejected",
    )
    assert finding.episode_index is None and finding.frame_index is None
    assert names(tmp_path) == []


@pytest.mark.parametrize("level", LEVELS)
def test_bad_capture_policy_in_a_mapping_config(tmp_path, level):
    config = {
        "layout": "collection",
        "fps": 30,
        "views": {v: {"width": 64, "height": 48} for v in support.VIEW_IDS},
        "capture_policy": {"stall_s": -2},
    }
    world, findings, error = try_open(tmp_path, level, config=config)
    assert world is None and [f.code for f in findings] == ["config.capture_policy"]
    assert names(tmp_path) == []


@pytest.mark.parametrize("level", LEVELS)
def test_capture_policy_given_in_a_mapping_config_takes_effect(tmp_path, level):
    config = {
        "layout": "collection",
        "fps": 30,
        "views": {v: {"width": 64, "height": 48} for v in support.VIEW_IDS},
        "capture_policy": {"min_free_gib": 1e12},
    }
    world, findings, error = try_open(tmp_path, level, config=config)
    if level == "integrity":  # a threshold of a higher level is inert, yet still validated
        assert error is None and findings == []
        world.shard.discard()
    else:
        assert world is None and [f.code for f in findings] == ["storage.free_space"]
        assert names(tmp_path) == []


@pytest.mark.parametrize("level", LEVELS)
def test_valid_policy_overrides_are_accepted_at_every_level(tmp_path, level):
    world = open_world(tmp_path, level, policy={"stall_s": 5, "freeze_s": 0.5, "min_free_gib": 0.001})
    assert world.shard.validator.policy.stall_s == 5.0 and world.shard.validator.policy.freeze_s == 0.5
    assert world.shard.validator.policy.stall_s != type(world.shard.validator.policy)().stall_s
    world.shard.discard()


# -- no callback -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_omitting_the_callback_keeps_rejections(tmp_path, level):
    kwargs = {"validation_level": level}
    shard = begin_shard(tmp_path / "shard", make_config(), **kwargs)
    episode = shard.begin_episode(metadata("ep-1"), support.calibration())
    with pytest.raises(WriterError):  # a rejection still raises
        episode.begin_frame(3, 1.0)
    with pytest.raises(WriterError):
        shard.begin_episode(metadata("ep-2"), support.calibration())  # an episode is already open
    assert shard.level == level
    shard.discard()
    assert names(tmp_path) == []


@pytest.mark.parametrize("level", LEVELS)
def test_omitting_the_callback_keeps_publication_decisions(tmp_path, level):
    good = begin_shard(tmp_path / "good", make_config(), validation_level=level)
    episode = good.begin_episode(metadata("ep-1"), support.calibration())
    write_rows(episode, 33)
    put_videos(episode)
    episode.end_episode()
    good.end_shard()
    assert (tmp_path / "good" / "meta" / "info.json").is_file()

    bad = begin_shard(tmp_path / "bad", make_config(), validation_level=level)
    episode = bad.begin_episode(metadata("ep-1"), support.calibration())
    write_rows(episode, 33)
    put_videos(episode, skip=(support.WRIST_L,))  # a required source that was never delivered
    episode.end_episode()
    bad.end_shard()
    assert not (tmp_path / "bad").exists() and (tmp_path / "bad.partial").is_dir()
    bad.discard()
    assert not (tmp_path / "bad.partial").exists()


def test_a_rejected_open_without_a_callback_still_raises(tmp_path):
    (tmp_path / "shard").mkdir()
    with pytest.raises(WriterError):
        begin_shard(tmp_path / "shard", make_config(), validation_level="audit")
