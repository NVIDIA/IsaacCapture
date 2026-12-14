# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The code of USER_GUIDE.md ("Write an observation" and "A complete caller") runs against the real writer."""

from __future__ import annotations

import logging
import threading
from queue import SimpleQueue

import pytest
import support
from data_quality_toolkit.human1m.writer import begin_shard
from support import MAIN, encode_mp4, hand, pattern, read_shard, timestamps, values

N = 5
CAMERA = MAIN


# -- the guide's code, verbatim apart from the names the guide leaves to the application -------------------------
def write_frame(episode, frame_index, timestamp_s, fields) -> bool:
    """Write one observation row; False means it was refused and nothing was kept."""
    frame = episode.begin_frame(frame_index, timestamp_s)
    if frame is None:
        return False
    for name, value in fields.items():
        if not frame.write(name, value):
            frame.discard()
            return False
    if not frame.end():
        frame.discard()
        return False
    return True


def record_shard(destination, camera, episodes, findings) -> bool:
    shard = begin_shard(
        destination, {"layout": "collection", "fps": 30, "views": [camera]}, on_validation=findings.put
    )
    if shard is None:
        return False
    try:
        for metadata, calibration, frames, encode in episodes:
            episode = shard.begin_episode(metadata, calibration)
            if episode is None:
                return False
            path = episode.reserve_video_path(camera)
            for index, (timestamp_s, fields) in enumerate(frames):
                if not write_frame(episode, index, timestamp_s, fields):
                    return False
            frame_count = encode(path)  # your encoder writes and closes the MP4 at `path`
            if not episode.submit_video_file(camera, frame_count):
                return False
            if not episode.end_episode(wait_for_validation=True):
                return False
        return shard.end_shard()
    finally:
        if not shard.published and not shard.discard():
            logging.error("could not remove %s.partial; discard again once the cause is fixed", destination)


# -- synthetic inputs ------------------------------------------------------------------------------------------
def one_camera_calibration():
    cal = support.calibration()
    return {"views": {CAMERA: cal["views"][CAMERA]}, "extrinsics": {}}


def encode(path):
    encode_mp4(path, [pattern(CAMERA, i) for i in range(N)])
    return N


def frames(fields=values):
    return [(stamp, fields(i)) for i, stamp in enumerate(timestamps(N))]


def inconsistent_hand(i):
    """Zero confidence with nonzero joints, which ``frame.end`` refuses."""
    fields = values(i)
    fields.update(hand(i, "right"))
    fields["right_hand_confidence"] = 0.0
    return fields


def episode_args(fields=values):
    return (support.metadata("take-1"), one_camera_calibration(), frames(fields), encode)


def test_the_guides_complete_caller_returns_true_and_publishes(tmp_path):
    findings = SimpleQueue()
    destination = tmp_path / "shard-001"
    assert record_shard(destination, CAMERA, [episode_args()], findings) is True
    assert (destination / "meta" / "info.json").is_file()
    assert not destination.with_name("shard-001.partial").exists()
    assert read_shard(destination).data.num_rows == N
    codes = []
    while not findings.empty():
        codes.append(findings.get().code)
    assert not [c for c in codes if not c.startswith("backfill.")]


def test_the_complete_caller_discards_an_unpublished_shard_and_the_destination_can_be_reused(tmp_path):
    findings = SimpleQueue()
    destination = tmp_path / "shard-001"
    assert record_shard(destination, CAMERA, [episode_args(inconsistent_hand)], findings) is False
    assert not destination.exists() and not destination.with_name("shard-001.partial").exists()
    codes = []
    while not findings.empty():
        codes.append(findings.get().code)
    assert codes == ["observation.invalid"]
    assert record_shard(destination, CAMERA, [episode_args()], SimpleQueue()) is True


def test_write_frame_refuses_a_zero_confidence_hand_with_joints_and_the_rebuilt_frame_publishes(tmp_path):
    findings = SimpleQueue()
    shard = begin_shard(
        tmp_path / "shard-001",
        {"layout": "collection", "fps": 30, "views": [CAMERA]},
        on_validation=findings.put,
    )
    episode = shard.begin_episode(support.metadata("take-1"), one_camera_calibration())
    path = episode.reserve_video_path(CAMERA)
    for index, (timestamp_s, fields) in enumerate(frames()):
        if index == 2:
            assert write_frame(episode, index, timestamp_s, inconsistent_hand(index)) is False
            assert write_frame(episode, index, timestamp_s, fields) is True  # the same index, consistent values
        else:
            assert write_frame(episode, index, timestamp_s, fields) is True
    assert episode.submit_video_file(CAMERA, encode(path)) is True
    assert episode.end_episode(wait_for_validation=True) is True
    assert shard.end_shard() is True and shard.published is True
    refused = []
    while not findings.empty():
        refused.append(findings.get())
    assert [(f.code, f.effect, f.frame_index) for f in refused if not f.code.startswith("backfill.")] == [
        ("observation.invalid", "input_rejected", 2)
    ]
    table = read_shard(tmp_path / "shard-001").data
    assert table.column("frame_index").to_pylist() == list(range(N))
    assert table.column("right_hand_confidence").to_pylist() == pytest.approx([0.9] * N)


@pytest.mark.parametrize("blocked", [False, True])
def test_on_complete_reads_shard_published(tmp_path, blocked):
    shard = begin_shard(tmp_path / "shard-001", {"layout": "collection", "fps": 30, "views": [CAMERA]})
    episode = shard.begin_episode(support.metadata("take-1"), one_camera_calibration())
    path = episode.reserve_video_path(CAMERA)
    for index, (timestamp_s, fields) in enumerate(frames()):
        assert write_frame(episode, index, timestamp_s, fields) is True
    if blocked:
        assert episode.submit_video_file(CAMERA, failure_reason="encoder died") is True
    else:
        assert episode.submit_video_file(CAMERA, encode(path)) is True
    episode.end_episode()
    seen, done = [], threading.Event()

    def on_complete():
        seen.append(shard.published)
        done.set()

    assert shard.end_shard(on_complete=on_complete) is True  # not waiting: True says nothing about the outcome
    assert done.wait(30)
    assert seen == [not blocked]
    if blocked:
        assert shard.discard() is True
