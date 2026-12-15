# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The code of USER_GUIDE.md ("Write an observation" and "A complete caller") runs against the real writer."""

from __future__ import annotations

import ast
import re
import threading
import time
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import pytest
import support
from data_quality_toolkit.human1m.writer import begin_shard, core
from support import MAIN, encode_mp4, hand, pattern, read_shard, timestamps, values

N = 5
CAMERA = MAIN


# -- the guide's code, executed from the guide itself ----------------------------------------------------------
def _guide_functions(*names):
    """The named top-level functions of the guide's Python blocks, compiled as written."""
    guide = Path(__file__).parents[2] / "human1m" / "USER_GUIDE.md"
    namespace = {"time": time, "begin_shard": begin_shard}
    wanted = set(names)
    for block in re.findall(r"```python\n(.*?)```", guide.read_text(), re.S):
        for node in ast.parse(block).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                exec(ast.get_source_segment(block, node), namespace)  # noqa: S102 - our own documentation
                wanted.discard(node.name)
    assert not wanted, f"the guide no longer defines {sorted(wanted)}"
    return [namespace[name] for name in names]


write_frame, record_shard = _guide_functions("write_frame", "record_shard")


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


def test_write_frame_retries_the_same_index_while_the_writer_buffer_is_full(tmp_path):
    shard = begin_shard(tmp_path / "shard-001", {"layout": "collection", "fps": 30, "views": [CAMERA]})
    episode = shard.begin_episode(support.metadata("take-1"), one_camera_calibration())
    real, refused = episode.begin_frame, []

    def begin_frame(index, timestamp_s):
        if len(refused) < 3:
            refused.append(index)
            raise BlockingIOError("the writer buffer is full")
        return real(index, timestamp_s)

    episode.begin_frame = begin_frame
    timestamp_s, fields = frames()[0]
    assert write_frame(episode, 0, timestamp_s, fields) is True
    assert refused == [0, 0, 0]  # the same index each time, so nothing was skipped
    shard.discard()


def test_write_frame_gives_up_with_the_error_once_its_wait_is_spent(tmp_path):
    shard = begin_shard(tmp_path / "shard-001", {"layout": "collection", "fps": 30, "views": [CAMERA]})
    episode = shard.begin_episode(support.metadata("take-1"), one_camera_calibration())

    def full(index, timestamp_s):
        raise BlockingIOError("the writer buffer is full")

    episode.begin_frame = full
    timestamp_s, fields = frames()[0]
    with pytest.raises(BlockingIOError):
        write_frame(episode, 0, timestamp_s, fields, timeout_s=0.05)
    shard.discard()


def test_the_complete_caller_raises_when_the_cleanup_keeps_failing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        core,
        "shutil",
        SimpleNamespace(rmtree=lambda path, onexc=None, **_: onexc(None, str(path), OSError("busy"))),
    )
    with pytest.raises(OSError, match="could not remove"):
        record_shard(tmp_path / "shard-001", CAMERA, [episode_args(inconsistent_hand)], SimpleQueue())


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
    result = episode.submit_video_file(CAMERA, encode(path))
    assert result is True
    result = episode.end_episode(wait_for_validation=True)
    assert result is True
    result = shard.end_shard()
    assert result is True and shard.published is True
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
        result = episode.submit_video_file(CAMERA, failure_reason="encoder died")
        assert result is True
    else:
        result = episode.submit_video_file(CAMERA, encode(path))
        assert result is True
    episode.end_episode()
    seen, done = [], threading.Event()

    def on_complete():
        seen.append(shard.published)
        done.set()

    result = shard.end_shard(on_complete=on_complete)
    assert result is True  # not waiting: True says nothing about the outcome
    assert done.wait(30)
    assert seen == [not blocked]
    if blocked:
        result = shard.discard()
        assert result is True
