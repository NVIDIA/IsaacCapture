# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Video output liveness: a reserved file counts as output only once it holds a readable first sample."""

from __future__ import annotations

import threading

import pytest
from data_quality_toolkit.human1m.writer import media
from data_quality_toolkit.human1m.writer.validator.video import has_image_data
from support import HEIGHT, MAIN, WIDTH, WRIST_L, WRIST_R
from vsupport import (
    CLEAN,
    FIRST_SAMPLE,
    LEVELS,
    begin,
    box,
    capture,
    covers,
    finish,
    header_only,
    mdat_payload_offset,
    mp4_bytes,
    only,
    open_world,
    put_video,
    validator_threads,
    wait_for,
    with_first_sample,
    write_rows,
)

FAST = {"monitor_interval_s": 0.02}
MOOF = box(b"moof", box(b"mfhd", b"\0" * 8) + box(b"traf", b"\0" * 16))
SAMPLE = FIRST_SAMPLE + b"\0" * 32

#: ``(id, bytes)`` of files that hold no readable first sample.
NOT_OUTPUT = {
    "empty": b"",
    "ftyp only": box(b"ftyp", b"isom\0\0\2\0isom"),
    "header only": header_only(),
    "moof only": header_only() + MOOF,
    "moof without payload": header_only() + MOOF + box(b"mdat"),
    "moof cut short": header_only() + MOOF[:-6],
    "mdat header only": header_only() + box(b"mdat")[:8],
    "mdat of 0xFF bytes": header_only() + box(b"mdat", b"\xff" * 64),
    "zero NAL length": header_only() + box(b"mdat", b"\0\0\0\0\x65" + b"\0" * 32),
    "NAL forbidden bit set": header_only() + box(b"mdat", b"\0\0\0\5\x80" + b"\0" * 32),
    "payload shorter than a sample head": header_only() + box(b"mdat", b"\0\0\0\5"),
    "fragmented, payload not a sample": header_only() + MOOF + box(b"mdat", b"\xff" * 64),
}
#: Files that do.
OUTPUT = {
    "progressive": with_first_sample(),
    "AV1 temporal delimiter": header_only() + box(b"mdat", b"\x12\x00\x0a\x0b" + b"\0" * 32),
    "fragmented": header_only() + MOOF + box(b"mdat", SAMPLE),
    "moov after mdat": box(b"ftyp", b"isom\0\0\2\0isom") + box(b"mdat", SAMPLE) + box(b"moov", b"\0" * 24),
    "large-size mdat box": header_only()
    + (1).to_bytes(4, "big")
    + b"mdat"
    + (16 + len(SAMPLE)).to_bytes(8, "big")
    + SAMPLE,
}


@pytest.mark.parametrize("name", NOT_OUTPUT)
def test_a_file_without_a_readable_first_sample_is_not_output(tmp_path, name):
    path = tmp_path / "v.mp4"
    path.write_bytes(NOT_OUTPUT[name])
    assert has_image_data(path) is False


@pytest.mark.parametrize("name", OUTPUT)
def test_a_file_with_a_readable_first_sample_is_output(tmp_path, name):
    path = tmp_path / "v.mp4"
    path.write_bytes(OUTPUT[name])
    assert has_image_data(path) is True


def test_a_missing_file_is_not_output(tmp_path):
    assert has_image_data(tmp_path / "absent.mp4") is False


def test_a_real_mp4_is_output_only_from_its_first_sample_on(tmp_path):
    data = mp4_bytes(MAIN, CLEAN)
    start = mdat_payload_offset(data)
    path = tmp_path / "v.mp4"
    path.write_bytes(data[: start - 8])  # everything before the mdat box
    assert has_image_data(path) is False
    path.write_bytes(data[: start + 64])
    assert has_image_data(path) is True
    path.write_bytes(data)
    assert has_image_data(path) is True


def _reserved(tmp_path, level, content, **policy):
    """An open episode with MAIN reserved and ``content`` written at its path."""
    world = open_world(tmp_path, level, policy={**FAST, **policy})
    episode = begin(world)
    write_rows(episode)
    path = episode.reserve_video_path(MAIN, (WIDTH, HEIGHT), "h264")
    path.write_bytes(content)
    return world, episode, path


def _complete(world, episode, path):
    path.write_bytes(mp4_bytes(MAIN, CLEAN))
    episode.submit_video_file(MAIN, CLEAN)
    for video_id in (WRIST_L, WRIST_R):
        put_video(episode, video_id)
    assert finish(world, episode) is not None  # a warning never blocks publication


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", ["header only", "moof only", "moof without payload", "mdat of 0xFF bytes"])
@covers("video.first_output_late@video/continues")
def test_a_file_without_readable_output_is_late_and_never_stalled(tmp_path, level, name):
    world, episode, path = _reserved(tmp_path, level, NOT_OUTPUT[name], first_output_deadline_s=0.2, stall_s=0.1)
    if level == "integrity":
        assert validator_threads() == []
    else:
        assert wait_for(lambda: only(world, "video.first_output_late"))
        late = only(world, "video.first_output_late")[0]
        assert (late.video_id, late.severity, late.effect) == (MAIN, "warning", "continues")
        assert "no readable image data" in late.message and "file-content" in late.message
        assert late.observed >= 0.2 and late.expected == 0.2
        assert wait_for(lambda: False, timeout=0.4) is False  # time for a stall to show, were one possible
        assert only(world, "video.output_stalled") == []
    _complete(world, episode, path)
    assert len(only(world, "video.first_output_late")) == (0 if level == "integrity" else 1)  # once


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", ["progressive", "fragmented", "AV1 temporal delimiter"])
def test_readable_output_beats_the_deadline(tmp_path, level, name):
    world, episode, path = _reserved(tmp_path, level, OUTPUT[name], first_output_deadline_s=0.2, stall_s=30)
    wait_for(lambda: False, timeout=0.6)
    assert only(world, "video.first_output_late") == []
    _complete(world, episode, path)
    assert only(world, "video.first_output_late") == [] and only(world, "video.output_stalled") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("video.output_stalled@video/continues")
def test_output_stalls_only_after_readable_output(tmp_path, level):
    world, episode, path = _reserved(tmp_path, level, with_first_sample(), first_output_deadline_s=30, stall_s=0.2)
    if level != "integrity":
        assert wait_for(lambda: only(world, "video.output_stalled"))
        stalled = only(world, "video.output_stalled")[0]
        assert stalled.observed >= 0.2 and stalled.expected == 0.2 and "file-content" not in stalled.message
    _complete(world, episode, path)
    assert only(world, "video.first_output_late") == []
    assert len(only(world, "video.output_stalled")) == (0 if level == "integrity" else 1)


@pytest.mark.parametrize("level", LEVELS)
def test_a_file_that_becomes_readable_is_never_late_afterwards(tmp_path, level):
    world, episode, path = _reserved(tmp_path, level, header_only(), first_output_deadline_s=0.5, stall_s=30)
    wait_for(lambda: False, timeout=0.2)
    path.write_bytes(with_first_sample())  # the first sample lands inside the deadline
    wait_for(lambda: False, timeout=0.7)
    assert only(world, "video.first_output_late") == []
    _complete(world, episode, path)


@pytest.mark.parametrize("level", ["capture", "audit"])
@covers("video.first_output_late@video/continues", "video.output_stalled@video/continues")
def test_file_deadlines_fire_while_another_videos_analysis_is_slow(tmp_path, level, monkeypatch):
    """The monitor thread, not the analysis queue, applies the live-file deadlines."""
    release, entered = threading.Event(), threading.Event()
    real = media.presentation_times

    def blocked(path):
        entered.set()
        assert release.wait(30)
        return real(path)

    monkeypatch.setattr(media, "presentation_times", blocked)
    world = open_world(
        tmp_path, level, policy={"first_output_deadline_s": 0.2, "stall_s": 0.3, "monitor_interval_s": 0.02}
    )
    episode = begin(world)
    write_rows(episode)
    put_video(episode, MAIN, timing=capture())  # queues an analysis that now blocks the analysis thread
    never = episode.reserve_video_path(WRIST_L, (WIDTH, HEIGHT), "h264")
    stuck = episode.reserve_video_path(WRIST_R, (WIDTH, HEIGHT), "h264")
    stuck.write_bytes(with_first_sample())
    try:
        assert entered.wait(10)
        assert wait_for(
            lambda: (
                only(world, "video.first_output_late", video_id=WRIST_L)
                and only(world, "video.output_stalled", video_id=WRIST_R)
            )
        )
        assert not release.is_set()  # both fired with the analysis still stuck in ffprobe
        assert only(world, "video.first_output_late", video_id=WRIST_R) == []
        assert only(world, "video.output_stalled", video_id=WRIST_L) == []
    finally:
        release.set()
    for video_id, path in ((WRIST_L, never), (WRIST_R, stuck)):
        path.write_bytes(mp4_bytes(video_id, CLEAN))
        episode.submit_video_file(video_id, CLEAN)
    assert finish(world, episode) is not None
    assert validator_threads() == []
