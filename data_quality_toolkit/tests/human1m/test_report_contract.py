# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Findings contract: what each finding carries, what blocks publication, and how ``end_shard`` waits."""

from __future__ import annotations

import threading
import time
from dataclasses import replace

import pytest
from data_quality_toolkit.human1m.writer import WriterError, begin_shard, media, tables
from support import (
    FPS,
    HEIGHT,
    MAIN,
    VIEW_IDS,
    WIDTH,
    WRIST_L,
    calibration,
    close,
    encode_episode_videos,
    encode_mp4,
    make_world,
    metadata,
    pattern,
    read_shard,
    timestamps,
    values,
)

N = 4
STAMPS = timestamps(N)


def write_rows_for(episode, count=N, on_complete=None):
    for i in range(count):
        with episode.begin_frame(i, STAMPS[i]) as f:
            for field, value in values(i).items():
                f.write(field, value)


def run(tmp_path, name, *, reject: bool):
    """One episode; with ``reject`` a series of refused calls is interleaved before the corrected retries."""
    world = make_world(tmp_path, name=name)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    if reject:
        with pytest.raises(WriterError):
            episode.reserve_video_path("observation.images.nope", (WIDTH, HEIGHT), "h264")
        with pytest.raises(WriterError):
            episode.write_subtask("a", start="x", end=1.0, source_id="s")
        with pytest.raises(WriterError):
            episode.begin_frame(3, 0.0)
    for i in range(N):
        frame = episode.begin_frame(i, STAMPS[i])
        for field, value in values(i).items():
            if reject and i == 1 and field == "left_hand_mask":
                with pytest.raises(WriterError):
                    frame.write(field, 2)
            frame.write(field, value)
        if reject and i == 2:
            with pytest.raises(WriterError):
                episode.begin_frame(2, STAMPS[2])  # a frame is already open
        frame.end()
    encode_episode_videos(episode, N)
    return world, close(world, episode)


def test_corrected_retry_publishes_and_lists_refusals(tmp_path):
    world, path = run(tmp_path, "rejected", reject=True)
    assert path is not None and world.blocked() == []
    assert [(f.code, f.effect, f.severity) for f in world.findings] == [
        ("video.unknown", "input_rejected", "error"),
        ("subtask.invalid", "input_rejected", "error"),
        ("frame.index", "input_rejected", "error"),
        ("observation.invalid", "input_rejected", "error"),
        ("frame.open", "input_rejected", "error"),
    ]
    by_code = {f.code: f for f in world.findings}
    assert (by_code["observation.invalid"].frame_index, by_code["observation.invalid"].field) == (
        1,
        "left_hand_mask",
    )
    assert by_code["video.unknown"].video_id == "observation.images.nope"
    assert {f.phase for f in world.findings} == {"video", "episode_close", "observation"}


def test_refused_calls_leave_no_trace_in_published_files(tmp_path):
    _, with_rejects = run(tmp_path, "rejected", reject=True)
    clean_world, clean = run(tmp_path, "clean", reject=False)
    assert clean_world.findings == []
    a, b = read_shard(with_rejects), read_shard(clean)
    assert a.data.equals(b.data) and a.episodes.equals(b.episodes) and a.subtasks.equals(b.subtasks)
    assert a.info == b.info
    for rel in ("data/chunk-000/file-000.parquet", "meta/info.json"):
        assert (with_rejects / rel).read_bytes() == (clean / rel).read_bytes()


def test_findings_carry_destination_and_zero_based_locations(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    frame = episode.begin_frame(0, STAMPS[0])
    with pytest.raises(WriterError):
        frame.write("right_hand_confidence", 1.4)
    (finding,) = world.findings
    assert finding.destination == world.destination
    assert (finding.episode_index, finding.frame_index) == (0, 0)  # zero is a location, not "unknown"
    assert finding.episode_index is not None and finding.frame_index is not None
    assert (finding.episode_id, finding.field, finding.phase) == ("ep-1", "right_hand_confidence", "observation")
    assert finding.rule_version == 1


def test_episode_index_follows_shard_order_and_shard_findings_have_none(tmp_path):
    world = make_world(tmp_path)
    for index, eid in enumerate(("ep-a", "ep-b")):
        episode = world.shard.begin_episode(metadata(eid, country=None), calibration())
        write_rows_for(episode)
        encode_episode_videos(episode, N)
        episode.end_episode()
        assert [f.episode_index for f in world.findings][-1] == index
    world.shard.end_shard()
    assert [(f.code, f.episode_index, f.episode_id) for f in world.findings] == [
        ("backfill.country", 0, "ep-a"),
        ("backfill.country", 1, "ep-b"),
    ]
    empty = make_world(tmp_path, name="empty")
    empty.shard.end_shard()
    (finding,) = [f for f in empty.findings if f.code == "shard.empty"]
    assert (finding.episode_index, finding.frame_index, finding.phase) == (None, None, "shard_close")


def test_abandoned_frame_blocks_publication(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows_for(episode, N - 1)
    encode_episode_videos(episode, N - 1)
    episode.begin_frame(N - 1, STAMPS[-1])
    path = close(world, episode)
    assert path is None
    (finding,) = world.of(code="frame.abandoned")
    assert (finding.severity, finding.effect, finding.phase) == ("error", "publication_blocked", "episode_close")
    assert (finding.episode_index, finding.frame_index) == (0, N - 1)
    assert world.published is None


def test_close_failure_blocks_publication(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows_for(episode)
    for video_id in VIEW_IDS:
        path = episode.reserve_video_path(video_id, (WIDTH, HEIGHT), "h264")
        encode_mp4(path, [pattern(video_id, i) for i in range(N - 1 if video_id == MAIN else N)])
        episode.submit_video_file(video_id, N)
    published = close(world, episode)
    assert published is None
    (finding,) = world.of(code="video.frame_count_mismatch")
    assert (finding.video_id, finding.effect, finding.severity) == (MAIN, "publication_blocked", "error")
    assert finding.observed == N - 1 and finding.expected == N and finding.unit == "frames"
    (parity,) = world.of(code="video.frame_parity")
    assert (parity.video_id, parity.effect) == (MAIN, "publication_blocked")
    assert (parity.observed, parity.expected) == (N - 1, N)
    assert "shard.incomplete" in world.blocked()
    assert not world.destination.exists()
    assert world.destination.with_name("shard.partial").is_dir()


def test_backfill_warning_continues(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1", country=None), calibration())
    write_rows_for(episode)
    encode_episode_videos(episode, N)
    published = close(world, episode)
    assert published is not None
    (finding,) = world.findings
    assert (finding.code, finding.severity, finding.effect) == ("backfill.country", "warning", "continues")
    assert (finding.episode_index, finding.episode_id) == (0, "ep-1")


@pytest.mark.parametrize("fps", [0.0, float("nan")], ids=["zero", "nan"])
def test_unreadable_container_fps_is_a_warning_not_a_failure(tmp_path, monkeypatch, fps):
    real = media.probe
    monkeypatch.setattr(media, "probe", lambda path: replace(real(path), fps=fps))
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows_for(episode)
    encode_episode_videos(episode, N)
    path = close(world, episode)
    assert path is not None
    unverified = world.of(code="video.fps.unverified")
    assert {f.video_id for f in unverified} == set(VIEW_IDS)
    assert all((f.severity, f.effect) == ("warning", "continues") for f in unverified)
    eps = read_shard(path).episodes
    assert eps.column(f"videos/{MAIN}/to_timestamp").to_pylist() == pytest.approx([N / FPS], abs=1e-5)


# -- failure_reason -------------------------------------------------------------------------------------------
def test_failure_reason_blocks_publication_with_the_exact_message(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows_for(episode)
    for video_id in VIEW_IDS:
        if video_id == WRIST_L:
            episode.reserve_video_path(video_id, (WIDTH, HEIGHT), "h264")
            episode.submit_video_file(video_id, failure_reason="Encoder stopped: disk full")  # no raise
        else:
            path = episode.reserve_video_path(video_id, (WIDTH, HEIGHT), "h264")
            encode_mp4(path, [pattern(video_id, i) for i in range(N)])
            episode.submit_video_file(video_id, N)
    assert world.published is None
    (failed,) = world.of(code="video.capture_failed")
    assert failed.message == "Encoder stopped: disk full"
    assert (failed.video_id, failed.severity, failed.effect, failed.phase) == (
        WRIST_L,
        "error",
        "publication_blocked",
        "video",
    )
    assert (failed.episode_index, failed.frame_index, failed.episode_id) == (0, None, "ep-1")
    published = close(world, episode)
    assert published is None
    assert len(world.of(code="video.capture_failed")) == 1  # reported once
    assert world.destination.with_name("shard.partial").is_dir()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"failure_reason": ""},
        {"failure_reason": "   "},
        {"failure_reason": 5},
        {"frame_count": N, "failure_reason": "disk full"},
    ],
    ids=["neither", "empty", "whitespace", "not_str", "both"],
)
def test_submit_needs_a_count_or_a_nonblank_reason(tmp_path, kwargs):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    path = episode.reserve_video_path(MAIN, (WIDTH, HEIGHT), "h264")
    path.write_bytes(b"x")
    with pytest.raises(WriterError):
        episode.submit_video_file(MAIN, **kwargs)
    assert world.of(code="video.capture_failed") == []  # a refused report blocks nothing
    (finding,) = world.findings
    assert (finding.severity, finding.effect, finding.video_id) == ("error", "input_rejected", MAIN)
    assert finding.code in ("video.frame_count", "video.failure_reason")


# -- mapping config -------------------------------------------------------------------------------------------
def test_mapping_config_is_accepted(tmp_path):
    config = {
        "layout": "collection",
        "fps": FPS,
        "views": {MAIN: {"width": WIDTH, "height": HEIGHT}},
    }
    findings = []
    shard = begin_shard(tmp_path / "s", config, on_validation=findings.append)
    cal = calibration()
    cal["views"] = {MAIN: cal["views"][MAIN]}
    episode = shard.begin_episode(metadata("ep-1"), cal)
    write_rows_for(episode)
    path = episode.reserve_video_path(MAIN, (WIDTH, HEIGHT), "h264")
    encode_mp4(path, [pattern(MAIN, i) for i in range(N)])
    episode.submit_video_file(MAIN, N)
    episode.end_episode()
    shard.end_shard()
    assert findings == []
    assert read_shard(tmp_path / "s").info["features"][MAIN]["shape"] == [HEIGHT, WIDTH, 3]


@pytest.mark.parametrize(
    "config",
    [
        ["layout"],
        "collection",
        {"layout": "collection", "fps": FPS},
        {"layout": "collection", "fps": FPS, "views": [MAIN]},
        {"layout": "collection", "fps": FPS, "views": {MAIN: {"width": WIDTH}}},
        {"layout": "collection", "fps": FPS, "views": {MAIN: "64x48"}},
    ],
    ids=["list", "string", "no_views", "views_list", "no_height", "view_string"],
)
def test_bad_mapping_config_is_config_invalid(tmp_path, config):
    parent = tmp_path / "parent"
    parent.mkdir()
    findings = []
    with pytest.raises(WriterError):
        begin_shard(parent / "s", config, on_validation=findings.append)
    assert [(f.code, f.severity, f.effect, f.phase) for f in findings] == [
        ("config.invalid", "error", "input_rejected", "declaration")
    ]
    assert findings[0].destination == parent / "s"
    assert list(parent.iterdir()) == []


# -- end_shard and callbacks ----------------------------------------------------------------------------------
def test_end_shard_blocks_until_every_callback_returned(tmp_path):
    started, finished = [], []

    def slow(finding):
        started.append(finding.code)
        time.sleep(0.2)
        finished.append(finding.code)

    world = make_world(tmp_path, handler=slow)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows_for(episode)
    for video_id in VIEW_IDS:
        path = episode.reserve_video_path(video_id, (WIDTH, HEIGHT), "h264")
        encode_mp4(path, [pattern(video_id, i) for i in range(N - 1)])
        episode.submit_video_file(video_id, N - 1)
    n_before = len(finished)
    episode.end_episode()  # returns at once; verification findings arrive later on the writer thread
    begin = time.monotonic()
    world.shard.end_shard()
    waited = time.monotonic() - begin
    assert world.published is None
    assert len(started) == len(finished) > n_before
    assert "video.frame_parity" in finished
    assert waited >= 0.2
    assert not world.shard._thread.is_alive()


def test_end_episode_returns_before_verification_finishes(tmp_path):
    release = threading.Event()

    def gate(finding):
        release.wait(30)

    world = make_world(tmp_path, handler=gate)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows_for(episode)
    for video_id in VIEW_IDS:
        path = episode.reserve_video_path(video_id, (WIDTH, HEIGHT), "h264")
        encode_mp4(path, [pattern(video_id, i) for i in range(N - 1)])
        episode.submit_video_file(video_id, N - 1)
    begin = time.monotonic()
    episode.end_episode()
    assert time.monotonic() - begin < 5  # the worker is parked in the handler; end_episode did not wait for it
    release.set()
    world.shard.end_shard()
    assert world.published is None


def test_end_shard_with_a_noop_handler_and_no_handler(tmp_path):
    seen = []
    for name, handler in (("noop", lambda finding: seen.append(finding)), ("none", None)):
        world = make_world(tmp_path, name=name, handler=handler)
        episode = world.shard.begin_episode(metadata("ep-1"), calibration())
        write_rows_for(episode)
        encode_episode_videos(episode, N)
        assert world.published is None  # not published before end_shard
        published = close(world, episode)
        assert published == world.destination
        assert not world.shard._thread.is_alive()
    assert seen == []


def test_nothing_is_published_before_end_shard_or_after_a_block(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows_for(episode)
    assert world.published is None
    episode.end_episode()
    world.shard.end_shard()
    assert world.published is None  # no videos were submitted
    assert world.blocked()


def test_storage_failure_skips_on_complete_and_blocks_publication(tmp_path, monkeypatch):
    def broken(episode, rows):
        raise OSError("disk full")

    monkeypatch.setattr(tables, "append_rows", broken)
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    called = []
    for i in range(2):
        frame = episode.begin_frame(i, STAMPS[i])
        for field, value in values(i).items():
            frame.write(field, value)
        frame.end(on_complete=lambda i=i: called.append(i))
    path = close(world, episode)
    assert path is None and called == []
    storage = world.of(code="writer.io_failed")
    assert storage and all(f.effect == "publication_blocked" and f.episode_index == 0 for f in storage)
    assert all(f.path is not None for f in storage)
    assert "disk full" in storage[0].message
