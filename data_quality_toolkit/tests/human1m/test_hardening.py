# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Declaration/value validation, dependency checks, ffprobe timeouts and info.json feature descriptors."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest
from data_quality_toolkit.human1m.writer import WriterError, begin_shard, media
from support import (
    EXTR_FRAME,
    FPS,
    HEIGHT,
    MAIN,
    VIEW_IDS,
    WIDTH,
    calibration,
    close,
    encode_episode_videos,
    make_world,
    metadata,
    read_shard,
    timestamps,
    values,
)

N = 4
STAMPS = timestamps(N)


def full_episode(world, eid="ep-1", cal=None):
    episode = world.shard.begin_episode(metadata(eid), cal or calibration())
    for i in range(N):
        with episode.begin_frame(i, STAMPS[i]) as f:
            for name, value in values(i).items():
                f.write(name, value)
    encode_episode_videos(episode, N)
    return episode


# -- calibration declarations against views and episodes --------------------------------------------------------
def test_intrinsics_feature_for_an_undeclared_view_is_refused(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    findings = []
    config = {
        "layout": "collection",
        "fps": FPS,
        "views": {MAIN: {"width": WIDTH, "height": HEIGHT}},
        "calibration_features": {"camera_intrinsics/wrist_left": {"shape": [4]}},
    }
    with pytest.raises(WriterError):
        begin_shard(parent / "s", config, on_validation=findings.append)
    assert [(f.code, f.effect) for f in findings] == [("config.calibration_features", "input_rejected")]
    assert "wrist_left" in findings[0].message
    assert list(parent.iterdir()) == []


def test_intrinsics_length_must_match_the_declared_shape(tmp_path):
    world = make_world(tmp_path, calibration_features={"camera_intrinsics/main": {"shape": [6]}})
    with pytest.raises(WriterError):
        world.shard.begin_episode(metadata("ep-1"), calibration())  # four values for a declared six
    (finding,) = world.findings
    assert (finding.severity, finding.effect, finding.phase) == ("error", "input_rejected", "declaration")
    assert "declared shape" in finding.message and "6" in finding.message
    cal = calibration()
    cal["views"][MAIN].update(parameter_names=list("abcdef"), intrinsics=[1, 2, 3, 4, 5, 6])
    world.shard.begin_episode(metadata("ep-1"), cal)  # the matching length is accepted


# -- subtask attribute values ----------------------------------------------------------------------------------
SUBTASK_COLUMNS = {
    "text": {"type": "string"},
    "count": {"type": "int64"},
    "score": {"type": "float64"},
    "flag": {"type": "bool"},
    "tags": {"type": "list<string>"},
}
BAD_ATTRIBUTES = {
    "string_gets_int": {"text": 5},
    "int_gets_float": {"count": 1.5},
    "int_gets_bool": {"count": True},
    "int_overflow": {"count": 2**63},
    "float_gets_string": {"score": "0.5"},
    "float_nan": {"score": float("nan")},
    "float_inf": {"score": float("inf")},
    "float_gets_bool": {"score": True},
    "bool_gets_int": {"flag": 1},
    "list_gets_string": {"tags": "ab"},
    "list_with_int": {"tags": ["a", 1]},
    "list_gets_none_member": {"tags": [None]},
}


@pytest.mark.parametrize("attributes", BAD_ATTRIBUTES.values(), ids=BAD_ATTRIBUTES.keys())
def test_subtask_attribute_value_of_the_wrong_type_is_refused(tmp_path, attributes):
    world = make_world(tmp_path, subtask_columns=SUBTASK_COLUMNS)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    with pytest.raises(WriterError):
        episode.write_subtask("a", start=0.0, end=1.0, source_id="s", attributes=attributes)
    (finding,) = world.findings
    assert (finding.code, finding.effect) == ("subtask.invalid", "input_rejected")
    assert episode.subtasks == []  # nothing was recorded


def test_refused_subtask_value_never_reaches_the_published_table(tmp_path):
    world = make_world(tmp_path, subtask_columns=SUBTASK_COLUMNS)
    episode = full_episode(world)
    with pytest.raises(WriterError):
        episode.write_subtask("a", start=0.0, end=1.0, source_id="s", attributes={"score": "0.5"})
    good = {"text": "t", "count": 3, "score": 0.5, "flag": True, "tags": ["p", "q"]}
    episode.write_subtask("a", start=0.0, end=1.0, source_id="s", attributes=good)
    path = close(world, episode)
    assert path is not None and world.blocked() == []
    table = read_shard(path).subtasks
    assert table.num_rows == 1
    assert [table.column(name).to_pylist() for name in good] == [[v] for v in good.values()]


# -- dependencies are checked before anything is created --------------------------------------------------------
def test_missing_dependency_leaves_no_partial_directory_and_a_retry_works(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    config = {"layout": "collection", "fps": FPS, "views": {MAIN: {"width": WIDTH, "height": HEIGHT}}}
    monkeypatch.setitem(sys.modules, "pyarrow", None)  # `import pyarrow` now raises ModuleNotFoundError
    with pytest.raises(ImportError):
        begin_shard(parent / "s", config)
    assert list(parent.iterdir()) == []
    monkeypatch.undo()
    shard = begin_shard(parent / "s", config)
    assert (parent / "s.partial").is_dir()
    shard.discard()
    assert list(parent.iterdir()) == []


# -- info.json feature descriptors ------------------------------------------------------------------------------
def test_declared_descriptor_keys_do_not_override_the_real_dtype_or_leak(tmp_path):
    declared = {
        EXTR_FRAME: {"per_frame": True, "dtype": "int8", "shape": [3], "units": "m"},
        "camera_intrinsics/main": {"shape": [4], "dtype": "bogus", "per_frame": False, "units": "px"},
    }
    world = make_world(tmp_path, calibration_features=declared)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    for i in range(N):
        with episode.begin_frame(i, STAMPS[i]) as f:
            for name, value in values(i, (EXTR_FRAME,)).items():
                f.write(name, value)
    encode_episode_videos(episode, N)
    path = close(world, episode)
    assert path is not None, world.findings
    features = read_shard(path).info["features"]
    assert (features[EXTR_FRAME]["dtype"], features[EXTR_FRAME]["shape"]) == ("float64", [16])
    assert (features["camera_intrinsics/main"]["dtype"], features["camera_intrinsics/main"]["shape"]) == (
        "float64",
        [4],
    )
    for name in (EXTR_FRAME, "camera_intrinsics/main"):
        assert "per_frame" not in features[name]
    assert features[EXTR_FRAME]["units"] == "m" and features["camera_intrinsics/main"]["units"] == "px"


# -- ffprobe timeouts -------------------------------------------------------------------------------------------
def test_ffprobe_timeout_blocks_the_interval_and_leaves_gop_unverified(tmp_path, monkeypatch):
    real_run = subprocess.run
    seen = []

    def run(command, *args, **kwargs):
        if command and command[0] == "ffprobe":
            seen.append(kwargs.get("timeout"))
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(media, "subprocess", SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired))
    world = make_world(tmp_path)
    episode = full_episode(world)
    published = close(world, episode)
    assert published is None
    intervals = world.of(code="video.interval")
    assert {f.video_id for f in intervals} == set(VIEW_IDS)
    assert all((f.severity, f.effect) == ("error", "publication_blocked") for f in intervals)
    gop = world.of(code="video.gop.unverified")
    assert {f.video_id for f in gop} == set(VIEW_IDS)
    assert all((f.severity, f.effect) == ("warning", "continues") for f in gop)
    assert seen and all(timeout == media.FFPROBE_TIMEOUT_S for timeout in seen)  # every call is bounded


@pytest.mark.parametrize("timestamp,boundary", [(0.099999999, 0.1), (0.100000002, 0.100000002)])
def test_subtask_membership_matches_delivered_float32_timestamps(tmp_path, timestamp, boundary):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    with episode.begin_frame(0, timestamp) as frame:
        for name, value in values(0).items():
            frame.write(name, value)
    episode.write_subtask("before", start=0.0, end=boundary, source_id="s0")
    episode.write_subtask("after", start=boundary, end=1.0, source_id="s1")
    encode_episode_videos(episode, 1)
    path = close(world, episode)
    assert path is not None, world.findings
    files = read_shard(path)
    stored = files.data.column("timestamp")[0].as_py()
    label_id = files.data.column("subtask_index")[0].as_py()
    occurrences = files.subtasks.to_pylist()
    matching = [row for row in occurrences if row["timestamp_start"] <= stored < row["timestamp_end"]]
    assert len(matching) == 1
    assert label_id == matching[0]["subtask_index"]


@pytest.mark.parametrize("timestamp,start,end", [(0.099999999, 0.0, 0.1), (0.100000002, 0.100000002, 1.0)])
def test_subtask_coverage_also_includes_the_delivered_timestamp(tmp_path, timestamp, start, end):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    with episode.begin_frame(0, timestamp) as frame:
        for name, value in values(0).items():
            frame.write(name, value)
    episode.write_subtask("only", start=start, end=end, source_id="s")
    encode_episode_videos(episode, 1)
    path = close(world, episode)
    assert path is None
    assert "subtask.coverage" in world.blocked()
    world.shard.discard()
