# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The row thread and the verification thread: rows flow while an episode verifies, and both threads end."""

from __future__ import annotations

import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from data_quality_toolkit.human1m.writer import media, tables
from support import (
    HEIGHT,
    VIEW_IDS,
    WIDTH,
    calibration,
    encode_episode_videos,
    encode_mp4,
    make_world,
    metadata,
    pattern,
    read_shard,
    timestamps,
    values,
)

TIMEOUT = 30
LONG = 600  # more rows than the default 256-row buffer


def write_rows(episode, count, stamps=None, on_complete_last=None, retry_blocked=False):
    stamps = stamps or timestamps(count)
    blocked = 0
    for i in range(count):
        while True:
            try:
                frame = episode.begin_frame(i, stamps[i])
                break
            except BlockingIOError:
                blocked += 1
                assert retry_blocked
                time.sleep(0.0005)
        for name, value in values(i).items():
            frame.write(name, value)
        frame.end(on_complete=on_complete_last if i == count - 1 else None)
    return blocked


def encode_static_videos(episode, count):
    for video_id in VIEW_IDS:
        path = episode.reserve_video_path(video_id, (WIDTH, HEIGHT), "h264")
        encode_mp4(path, [pattern(video_id, 3)] * count)
        episode.submit_video_file(video_id, count)


def park_finalize(monkeypatch, episode_index=0):
    """Make the verification of one episode block until ``gate`` is set."""
    entered, gate = threading.Event(), threading.Event()
    real = tables.finalize_episode

    def parked(episode):
        if episode.index == episode_index:
            entered.set()
            assert gate.wait(TIMEOUT)
        return real(episode)

    monkeypatch.setattr(tables, "finalize_episode", parked)
    return entered, gate


def thread_names():
    return {t.name for t in threading.enumerate()}


def test_rows_keep_flowing_while_the_previous_episode_verifies(tmp_path, monkeypatch):
    entered, gate = park_finalize(monkeypatch, 0)
    world = make_world(tmp_path)
    first = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows(first, 4)
    encode_episode_videos(first, 4)
    first.end_episode()
    assert entered.wait(TIMEOUT)  # episode 0 verification is now parked on the verifier thread

    second = world.shard.begin_episode(metadata("ep-2"), calibration())
    last_flushed = threading.Event()
    write_rows(second, LONG, on_complete_last=last_flushed.set, retry_blocked=True)
    assert last_flushed.wait(TIMEOUT)  # every row reached the staging file with verification still parked
    assert not gate.is_set()
    assert world.shard._verifier.is_alive()
    encode_static_videos(second, LONG)
    second.end_episode()
    gate.set()
    world.shard.end_shard()

    assert world.blocked() == [], world.findings
    files = read_shard(world.destination)
    assert files.data.num_rows == 4 + LONG
    assert files.data.column("episode_index").to_pylist() == [0] * 4 + [1] * LONG
    assert files.data.column("index").to_pylist() == list(range(4 + LONG))
    assert files.data.column("frame_index").to_pylist() == list(range(4)) + list(range(LONG))
    assert files.episodes.column("episode_id").to_pylist() == ["ep-1", "ep-2"]
    got = np.array(files.data.column("observation.state.camera_position").to_pylist())
    expected = np.array([values(i)["observation.state.camera_position"] for i in range(LONG)])
    assert np.allclose(got[4:], expected, atol=1e-6)


def test_discard_blocks_until_a_parked_verification_returns(tmp_path, monkeypatch):
    entered, gate = park_finalize(monkeypatch, 0)
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows(episode, 4)
    encode_episode_videos(episode, 4)
    episode.end_episode()
    assert entered.wait(TIMEOUT)
    outcome = SimpleNamespace(done=threading.Event(), error=None)

    def run():
        try:
            world.shard.discard()
        except BaseException as error:  # noqa: BLE001
            outcome.error = error
        finally:
            outcome.done.set()

    thread = threading.Thread(target=run)
    thread.start()
    assert not outcome.done.wait(0.4)  # bounded wait: discard cannot return while verification runs
    assert world.destination.with_name("shard.partial").exists()
    gate.set()
    thread.join(TIMEOUT)
    assert outcome.done.is_set() and outcome.error is None
    assert not world.destination.exists() and not world.destination.with_name("shard.partial").exists()
    assert world.shard._thread not in threading.enumerate()
    assert world.shard._verifier not in threading.enumerate()


def test_failing_verification_blocks_publication_and_end_shard_returns(tmp_path, monkeypatch):
    def broken(episode):
        raise RuntimeError("verifier crashed")

    monkeypatch.setattr(tables, "finalize_episode", broken)
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows(episode, 4)
    encode_episode_videos(episode, 4)
    episode.end_episode()
    world.shard.end_shard()  # returns instead of hanging
    (finding,) = world.of(code="writer.io_failed")
    assert (finding.severity, finding.effect, finding.episode_index) == ("error", "publication_blocked", 0)
    assert "verifier crashed" in finding.message
    assert not world.destination.exists() and world.destination.with_name("shard.partial").is_dir()
    assert world.shard._thread not in threading.enumerate()
    assert world.shard._verifier not in threading.enumerate()


@pytest.mark.parametrize("closer", ["end_shard", "discard"])
def test_both_threads_are_named_and_gone_after_close(tmp_path, closer):
    world = make_world(tmp_path)
    shard = world.shard
    assert (shard._thread.name, shard._verifier.name) == ("human1m-writer", "human1m-verify")
    assert {"human1m-writer", "human1m-verify"} <= thread_names()
    episode = shard.begin_episode(metadata("ep-1"), calibration())
    write_rows(episode, 4)
    if closer == "end_shard":
        encode_episode_videos(episode, 4)
        episode.end_episode()
        shard.end_shard()
        assert world.published is not None
    else:
        shard.discard()
        assert world.published is None
    assert not shard._thread.is_alive() and not shard._verifier.is_alive()
    assert shard._thread not in threading.enumerate() and shard._verifier not in threading.enumerate()


def test_ffprobe_runs_once_per_video(tmp_path, monkeypatch):
    real_run = subprocess.run
    calls = []

    def run(command, *args, **kwargs):
        if command and command[0] == "ffprobe":
            calls.append(command[-1])
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(media, "subprocess", SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired))
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows(episode, 4)
    encode_episode_videos(episode, 4)
    episode.end_episode()
    world.shard.end_shard()
    assert world.published is not None
    assert len(calls) == len(VIEW_IDS) and len(set(calls)) == len(VIEW_IDS)


@pytest.mark.parametrize("failure", [SystemExit, KeyboardInterrupt])
def test_completion_callback_cannot_terminate_the_row_worker(tmp_path, failure):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    resumed = threading.Event()

    def fail():
        raise failure("application callback stopped")

    write_rows(episode, 1, on_complete_last=fail)
    frame = episode.begin_frame(1, timestamps(2)[1])
    for name, value in values(1).items():
        frame.write(name, value)
    frame.end(on_complete=resumed.set)
    assert resumed.wait(5), "the callback terminated the row writer"
    encode_episode_videos(episode, 2)
    episode.end_episode()
    world.shard.end_shard()
    assert read_shard(world.destination).data.num_rows == 2


@pytest.mark.parametrize("failure", [SystemExit, KeyboardInterrupt])
def test_validation_callback_cannot_strand_deferred_findings_or_verification(tmp_path, failure):
    seen = []

    def fail(finding):
        seen.append(finding)
        raise failure("application handler stopped")

    world = make_world(tmp_path, handler=fail)
    episode = world.shard.begin_episode(metadata("ep-1", country=None, task=None), calibration())
    assert len(seen) == 2
    assert world.shard._inflight == 0
    write_rows(episode, 1)
    episode.end_episode()  # Unsubmitted videos also exercise the handler on the verification worker.
    done = threading.Event()
    closer = threading.Thread(target=lambda: (world.shard.end_shard(), done.set()), daemon=True)
    closer.start()
    assert done.wait(5), "the callback stranded close or killed verification"
    closer.join()
    assert {finding.code for finding in seen} >= {"backfill.country", "backfill.task", "episode.required_source"}
    world.shard.discard()


def test_an_interrupt_during_deferred_delivery_settles_the_whole_batch(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    real = world.shard._call_handler
    calls = []

    def interrupted(finding):
        calls.append(finding)
        if len(calls) == 1:
            raise KeyboardInterrupt  # an asynchronous signal lands between handler calls
        real(finding)

    monkeypatch.setattr(world.shard, "_call_handler", interrupted)
    with pytest.raises(KeyboardInterrupt):
        world.shard.begin_episode(
            metadata("ep-1", country=None, task=None), calibration()
        )  # two backfill findings
    assert len(calls) == 1 and world.shard._inflight == 0
    done = threading.Event()
    threading.Thread(target=lambda: (world.shard.discard(), done.set()), daemon=True).start()
    assert done.wait(5), "discard waited forever for a finding that was never delivered"
