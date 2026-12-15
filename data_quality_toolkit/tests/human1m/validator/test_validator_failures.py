# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A rule that cannot run blocks publication; it is never only logged."""

from __future__ import annotations

import pytest
from data_quality_toolkit.human1m.writer import validator
from data_quality_toolkit.human1m.writer.validator import video
from data_quality_toolkit.human1m.writer.validator.backlog import Backlog, BacklogLost
from support import MAIN
from vsupport import capture, clean_episode, finish, open_world

TRACKED = ("capture", "audit")


@pytest.mark.parametrize("level", TRACKED)
def test_rows_the_tracking_rules_could_not_take_block_publication(tmp_path, level, monkeypatch):
    def refuse(self, episode, rows):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(validator.Validator, "rows_written", refuse)
    world = open_world(tmp_path, level)
    episode = clean_episode(world)
    result = episode.end_episode(wait_for_validation=True)
    assert result is False
    found = world.of(code="writer.io_failed")  # one per batch of rows
    assert found and all(f.effect == "publication_blocked" for f in found)
    assert all("tracking rules could not take the rows" in f.message for f in found)
    result = world.shard.end_shard()
    assert result is False and world.published is None
    world.shard.discard()


@pytest.mark.parametrize("level", TRACKED)
def test_a_failed_video_analysis_blocks_publication(tmp_path, level, monkeypatch):
    def broken(self, episode, video_id, entry):
        raise RuntimeError("ffprobe crashed")

    monkeypatch.setattr(video.VideoWorker, "_analyse", broken)
    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing={MAIN: capture()})
    assert finish(world, episode) is None
    (f,) = world.of(code="writer.io_failed")
    assert f.effect == "publication_blocked" and f.video_id == MAIN and "ffprobe crashed" in f.message
    world.shard.discard()


@pytest.mark.parametrize("level", TRACKED)
def test_a_timing_list_the_caller_reuses_does_not_change_the_accepted_mapping(tmp_path, level):
    world = open_world(tmp_path, level)
    timing = capture()
    segments = timing.segments
    episode = clean_episode(world, timing={MAIN: timing})
    segments.clear()
    stored = episode.videos[MAIN]["timing"].segments
    assert isinstance(stored, tuple) and len(stored) == 1
    assert finish(world, episode) is not None


def test_an_unreadable_spill_reports_what_it_lost_and_the_backlog_keeps_working(tmp_path):
    log = Backlog(tmp_path, memory_rows=1)
    for item in ("a", "b", "c", "d"):
        log.put(item)  # "a" stays in memory; "b", "c" and "d" spill
    assert log.get() == "a"
    log._spill.seek(0)
    log._spill.write(b"\x00garbage")  # the spill file can no longer be unpickled
    with pytest.raises(BacklogLost) as lost:
        log.get()
    assert lost.value.items == 3 and len(log) == 0
    log.put("e")
    assert log.get() == "e"
    log.release()
