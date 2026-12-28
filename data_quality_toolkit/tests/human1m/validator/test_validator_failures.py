# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A rule that cannot run blocks publication; it is never only logged."""

from __future__ import annotations

import threading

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


class _FailingSpill:
    """A spill file on which every operation after the first ``ok`` ones raises an I/O error."""

    def __init__(self, real, fail_on: set[str]):
        self._real, self._fail_on = real, fail_on

    def __getattr__(self, name):
        if name in self._fail_on:

            def broken(*args, **kwargs):
                raise OSError(5, "Input/output error")

            return broken
        return getattr(self._real, name)


@pytest.mark.parametrize("operation", ["seek", "tell", "truncate"])
def test_a_spill_that_fails_every_operation_is_detached_and_accounted(tmp_path, operation):
    log = Backlog(tmp_path, memory_rows=1)
    for item in ("a", "b", "c"):
        log.put(item)  # "a" stays in memory; "b" and "c" spill
    assert log.get() == "a"
    log._spill = _FailingSpill(log._spill, {operation})
    try:
        got = log.get()
    except BacklogLost as lost:
        assert lost.items == 2 and len(log) == 0
    else:
        assert got == "b"  # truncate is only reached after the last item, which is still delivered
        assert log.get() == "c"
    log.put("d")  # a later spill starts a new file
    log.put("e")
    first = log.get()
    second = log.get()
    assert [first, second] == ["d", "e"]
    log.release()


def test_the_stop_marker_never_goes_through_a_failed_spill(tmp_path):
    from data_quality_toolkit.human1m.writer.delivery import Dispatcher

    handled, gate = [], threading.Event()

    def handler(finding):
        gate.wait(30)
        handled.append(finding)

    d = Dispatcher(handler, memory=1)
    d.spill_to(tmp_path)
    for n in range(3):
        d.post(n)  # one stays in memory, the rest spill
    d._backlog._spill = _FailingSpill(d._backlog._spill, {"seek"})
    gate.set()
    d.idle_stop()  # must return: the marker cannot be queued, so the backlog is closed instead
    assert d.thread is None
    d.post("later")  # delivery restarts afterwards
    d.drain()
    assert "later" in handled
    d.stop()


@pytest.mark.parametrize("level", TRACKED)
def test_a_discard_whose_cleanup_raises_returns_false_and_reports(tmp_path, level, monkeypatch):
    from data_quality_toolkit.human1m.writer import core

    real = core.ShardWriter._remove_staging_tree

    def broken(self):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(core.ShardWriter, "_remove_staging_tree", broken)
    world = open_world(tmp_path, level)
    clean_episode(world)
    result = world.shard.discard()
    assert result is False
    (f,) = world.of(code="shard.discard")
    assert f.effect == "publication_blocked" and "Input/output error" in f.message
    monkeypatch.setattr(core.ShardWriter, "_remove_staging_tree", real)
    assert world.shard.discard() is True


def test_a_shard_is_not_published_while_its_findings_are_still_being_delivered(tmp_path):
    entered, release, seen = threading.Event(), threading.Event(), []

    def handler(finding):
        seen.append(finding)
        entered.set()
        release.wait(30)  # a handler that is slow with the first finding

    world = open_world(tmp_path, "capture", handler=handler)
    episode = clean_episode(world)
    episode.end_episode()
    world.shard._findings.post(object())  # a finding still queued behind the slow handler at close
    closed = threading.Event()

    def close():
        world.shard.end_shard()
        closed.set()

    closer = threading.Thread(target=close, daemon=True)
    closer.start()
    assert entered.wait(30)
    assert not closed.wait(0.5) and world.published is None  # nothing is renamed into place yet
    release.set()
    assert closed.wait(30)
    closer.join()
    assert world.published is not None
