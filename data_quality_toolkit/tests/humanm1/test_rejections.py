# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Rejected values: an error finding, a WriterError, no trace in the shard, and a corrected retry that succeeds."""

from __future__ import annotations

import numpy as np
import pytest
from data_quality_toolkit.humanm1.types import ShardConfig, ViewGeometry
from data_quality_toolkit.humanm1.writer import WriterError, begin_shard
from support import (
    EXTR_FRAME,
    FPS,
    MAIN,
    SUPPLIED,
    VIEWS,
    World,
    calibration,
    close,
    encode_episode_videos,
    make_world,
    metadata,
    read_shard,
    timestamps,
    values,
)

N = 3
STAMPS = timestamps(N)
CAMERA_POSITION = "observation.state.camera_position"

BAD_WRITES = [
    ("bad_shape", CAMERA_POSITION, [1.0, 2.0], "observation.invalid"),
    ("nan", CAMERA_POSITION, [np.nan, 0.0, 0.0], "observation.invalid"),
    ("inf", CAMERA_POSITION, [np.inf, 0.0, 0.0], "observation.invalid"),
    ("non_numeric", CAMERA_POSITION, ["a", "b", "c"], "observation.invalid"),
    ("non_unit_quaternion", "observation.state.camera_rotation", [0.0, 0.0, 0.0, 2.0], "observation.invalid"),
    ("mask_2", "left_hand_mask", 2, "observation.invalid"),
    ("confidence_1_5", "right_hand_confidence", 1.5, "observation.invalid"),
    ("confidence_negative", "left_hand_confidence", -0.1, "observation.invalid"),
    ("hand_shape", "observation.state.hand_left_cam", np.zeros((20, 3)), "observation.invalid"),
]


def finish_episode(world: World, episode) -> None:
    encode_episode_videos(episode, N)
    path = close(world, episode)
    assert path is not None and not world.blocked(), world.findings
    files = read_shard(path)
    assert files.data.num_rows == N
    assert files.data.column("frame_index").to_pylist() == list(range(N))
    for row in range(N):
        expected = values(row)
        for name in SUPPLIED:
            got = np.array(files.data.column(name)[row].as_py(), dtype=np.float64).reshape(
                np.shape(expected[name])
            )
            assert np.allclose(got, expected[name], atol=1e-6), (name, row)


def new_episode(tmp_path, **kwargs):
    world = make_world(tmp_path, **kwargs)
    return world, world.shard.begin_episode(metadata("ep-1"), calibration())


def write_all(frame, skip: str | None = None, i: int = 0) -> None:
    for name, value in values(i).items():
        if name != skip:
            frame.write(name, value)


def publish_and_compare(world, episode, count, right_untracked=()):
    """Encode, publish, and check every row equals the clean values (no trace of any refused input)."""
    encode_episode_videos(episode, count)
    path = close(world, episode)
    assert path is not None and not world.blocked(), world.findings
    files = read_shard(path)
    assert files.data.column("frame_index").to_pylist() == list(range(count))
    for row in range(count):
        expected = values(row, right_tracked=row not in right_untracked)
        for name in SUPPLIED:
            got = np.array(files.data.column(name)[row].as_py(), dtype=np.float64).reshape(
                np.shape(expected[name])
            )
            assert np.allclose(got, expected[name], atol=1e-6), (name, row)
    return files


def test_each_bad_write_is_refused_then_corrected(tmp_path):
    """Frame ``i`` carries the ``i``-th bad write; the corrected retry leaves no trace in the shard."""
    count = len(BAD_WRITES)
    stamps = timestamps(count)
    world, episode = new_episode(tmp_path)
    for i, (_case, field, bad, _rule) in enumerate(BAD_WRITES):
        frame = episode.begin_frame(i, stamps[i])
        for name, value in values(i).items():
            if name == field:
                with pytest.raises(WriterError):
                    frame.write(name, bad)
            frame.write(name, value)
        frame.end()
    refusals = [(f.code, f.effect, f.frame_index, f.field) for f in world.findings]
    assert refusals == [(rule, "input_rejected", i, field) for i, (_c, field, _b, rule) in enumerate(BAD_WRITES)]
    publish_and_compare(world, episode, count)


def test_frame_structure_refusals_are_corrected_in_one_episode(tmp_path):
    """Unknown/duplicate/missing fields, hand sentinel and quaternion checks, index/timestamp and open-frame
    refusals, an exception inside ``with``, and an accepted untracked hand: one shard, no trace of any refusal."""
    stamps = timestamps(9)
    world, episode = new_episode(tmp_path)
    expected: list[tuple[str, int | None]] = []

    def complete(i, frame=None, **overrides):
        frame = frame or episode.begin_frame(i, stamps[i])
        for name, value in {**values(i), **overrides}.items():
            frame.write(name, value)
        frame.end()

    def refused(call, code, frame_index):
        with pytest.raises(WriterError):
            call()
        expected.append((code, frame_index))

    # frame 0: unknown field, duplicate field (first value kept), missing field at end, then completed
    frame = episode.begin_frame(0, stamps[0])
    refused(lambda: frame.write("observation.state.bogus", [1, 2, 3]), "observation.invalid", 0)
    for name, value in values(0).items():
        if name != "left_hand_mask":
            frame.write(name, value)
    refused(lambda: frame.write(CAMERA_POSITION, [9.0, 9.0, 9.0]), "observation.duplicate", 0)
    refused(frame.end, "observation.missing", 0)
    frame.write("left_hand_mask", 1)
    frame.end()

    # frames 1-3: hand checks at end(); the frame is discarded and begun again
    zero_rot = {"right_hand_confidence": 0.0, "right_hand_mask": 0}
    zero_rot["observation.state.hand_right_cam"] = np.zeros((21, 3))  # rotations stay nonzero
    zero_pos = {"right_hand_confidence": 0.0, "right_hand_mask": 0}
    zero_pos["observation.state.hand_right_cam_rotation"] = np.zeros((21, 4))  # positions stay nonzero
    non_unit = {"observation.state.hand_left_cam_rotation": np.full((21, 4), 0.1)}
    for i, bad in ((1, zero_rot), (2, zero_pos), (3, non_unit)):
        frame = episode.begin_frame(i, stamps[i])
        for name, value in {**values(i), **bad}.items():
            frame.write(name, value)
        refused(frame.end, "observation.invalid", i)
        frame.discard()
        complete(i)

    # frame 4: index and timestamp refusals consume nothing
    for bad_index in (5, 0, -1):
        refused(lambda b=bad_index: episode.begin_frame(b, stamps[4]), "frame.index", bad_index)
    for bad_stamp in (0.0, stamps[3], -1.0, float("nan"), float("inf")):
        refused(lambda b=bad_stamp: episode.begin_frame(4, b), "frame.timestamp", 4)
    complete(4)
    # frame 5: a second begin_frame while one is open
    frame = episode.begin_frame(5, stamps[5])
    refused(lambda: episode.begin_frame(6, stamps[6]), "frame.open", 6)
    complete(5, frame=frame)
    assert [(f.code, f.frame_index) for f in world.findings] == expected

    # frame 6: an exception inside `with` discards the row; the same index begins again
    with pytest.raises(RuntimeError), episode.begin_frame(6, stamps[6]) as doomed:
        doomed.write(CAMERA_POSITION, [7.0, 7.0, 7.0])
        raise RuntimeError("camera dropped")
    complete(6)
    # frame 7: an untracked hand (confidence 0, zero geometry) is accepted
    with episode.begin_frame(7, stamps[7]) as f:
        for name, value in values(7, right_tracked=False).items():
            f.write(name, value)
    assert [(f.code, f.frame_index) for f in world.findings] == expected  # nothing else was reported
    files = publish_and_compare(world, episode, 8, right_untracked=(7,))
    assert files.data.column("right_hand_mask").to_pylist()[7] == 0
    assert not any(files.data.column("observation.state.hand_right_cam")[7].as_py())


# -- types that must not leak a TypeError -------------------------------------------------------------------
def _episode_with_video(world):
    return world.shard.begin_episode(metadata("ep-1"), calibration())


def test_subtask_start_wrong_type(tmp_path):
    world, episode = new_episode(tmp_path)
    for start, end in (("bad", 1.0), (True, 1.0), (0.0, "x"), (0.0, True), (None, 1.0)):
        with pytest.raises(WriterError):
            episode.write_subtask("a", start=start, end=end, source_id="s")
    assert world.rules() == ["subtask.invalid"] * 5


def test_frame_index_wrong_type(tmp_path):
    world, episode = new_episode(tmp_path)
    for bad in (0.0, True, "0", None):
        with pytest.raises(WriterError):
            episode.begin_frame(bad, 0.0)
    assert world.rules() == ["frame.index"] * 4
    with episode.begin_frame(0, STAMPS[0]) as f:  # nothing was consumed
        write_all(f)


def test_timestamp_wrong_type(tmp_path):
    world, episode = new_episode(tmp_path)
    for bad in (True, "0.1", None):
        with pytest.raises(WriterError):
            episode.begin_frame(0, bad)
    assert world.rules() == ["frame.timestamp"] * 3
    with episode.begin_frame(0, STAMPS[0]) as f:
        write_all(f)


def test_view_geometry_float(tmp_path):
    findings = []
    config = ShardConfig("collection", FPS, {MAIN: ViewGeometry(64.0, 48)})
    with pytest.raises(WriterError):
        begin_shard(tmp_path / "s", config, on_validation=findings.append)
    assert [(f.severity, f.code) for f in findings] == [("error", "config.views")]


@pytest.mark.parametrize("fps", [True, 30.0, "30", 0, -5])
def test_fps_wrong_type(tmp_path, fps):
    findings = []
    config = ShardConfig("collection", fps, VIEWS)
    with pytest.raises(WriterError):
        begin_shard(tmp_path / "s", config, on_validation=findings.append)
    assert [(f.severity, f.code) for f in findings] == [("error", "config.fps")]


def test_resolution_with_floats(tmp_path):
    world, episode = new_episode(tmp_path)
    with pytest.raises(WriterError):
        episode.reserve_video_path(MAIN, (64.0, 48.0), "h264")
    assert world.rules() == ["video.resolution"]
    assert episode.reserve_video_path(MAIN, (64, 48), "h264").parent.is_dir()  # still reservable


@pytest.mark.parametrize("count", [True, 2.0, "2", -1, None])
def test_frame_count_wrong_type(tmp_path, count):
    world, episode = new_episode(tmp_path)
    path = episode.reserve_video_path(MAIN, (64, 48), "h264")
    path.write_bytes(b"x")
    with pytest.raises(WriterError):
        episode.submit_video_file(MAIN, count)
    assert world.rules() == ["video.frame_count"]
    episode.submit_video_file(MAIN, 2)  # a correct retry is still accepted


# -- malformed calibration and metadata containers ---------------------------------------------------------
def _cal(**changes):
    cal = calibration()
    cal.update(changes)
    return cal


def _with_view(entry):
    cal = calibration()
    cal["views"][MAIN] = entry
    return cal


def _view(**changes):
    entry = dict(calibration()["views"][MAIN])
    entry.update(changes)
    return entry


MALFORMED_CALIBRATION = {
    "not_a_mapping": [1, 2, 3],
    "none": None,
    "string": "calibration",
    "views_string": _cal(views="views"),
    "views_list": _cal(views=[1]),
    "view_entry_string": _with_view("pinhole"),
    "view_entry_list": _with_view([1, 2]),
    "mismatched_lengths_numpy": _with_view(_view(parameter_names=np.array(["fx", "fy"]), intrinsics=np.ones(4))),
    "mismatched_lengths": _with_view(_view(intrinsics=[1.0, 2.0])),
    "bool_intrinsics": _with_view(_view(intrinsics=[True, False, True, False])),
    "numpy_bool_intrinsics": _with_view(_view(intrinsics=np.array([True, False, True, False]))),
    "string_intrinsics": _with_view(_view(intrinsics="abcd")),
    "nan_intrinsics": _with_view(_view(intrinsics=[1.0, np.nan, 3.0, 4.0])),
    "scalar_intrinsics": _with_view(_view(intrinsics=5.0)),
    "model_not_string": _with_view(_view(model=3)),
    "extrinsics_not_mapping": _cal(extrinsics=[1, 2]),
    "extrinsics_string": _cal(extrinsics="T"),
    "extrinsic_str_matrix": _cal(extrinsics={"T_a_b": "identity"}),
    "extrinsic_non_numeric": _cal(extrinsics={"T_a_b": [["a"] * 4] * 4}),
    "extrinsic_ragged": _cal(extrinsics={"T_a_b": [[1, 0, 0, 0], [0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}),
    "extrinsic_wrong_shape": _cal(extrinsics={"T_a_b": np.eye(3)}),
    "extrinsic_not_rigid": _cal(extrinsics={"T_a_b": np.diag([2.0, 1.0, 1.0, 1.0])}),
    "extrinsic_scalar": _cal(extrinsics={"T_a_b": 1.0}),
}


@pytest.mark.parametrize("cal", MALFORMED_CALIBRATION.values(), ids=MALFORMED_CALIBRATION.keys())
def test_malformed_calibration_is_an_error_finding(tmp_path, cal):
    world = make_world(tmp_path)
    with pytest.raises(WriterError):
        world.shard.begin_episode(metadata("ep-1"), cal)
    assert world.rules() == ["episode.metadata"]
    # the failed call opened nothing: a valid episode can begin
    world.shard.begin_episode(metadata("ep-1"), calibration())


@pytest.mark.parametrize("bad", [None, "ep-1", ["episode_id", "ep-1"], 5])
def test_metadata_not_a_mapping(tmp_path, bad):
    world = make_world(tmp_path)
    with pytest.raises(WriterError):
        world.shard.begin_episode(bad, calibration())
    assert world.rules() == ["episode.metadata"]


def test_numpy_calibration_is_accepted(tmp_path):
    world = make_world(tmp_path)
    cal = calibration()
    cal["views"][MAIN] = {
        "model": "pinhole",
        "parameter_names": np.array(["fx", "fy", "cx", "cy"]),
        "intrinsics": np.array([50.0, 51.0, 32.0, 24.0]),
    }
    cal["extrinsics"] = {"T_main_wrist_right": np.array(calibration()["extrinsics"]["T_main_wrist_right"])}
    episode = world.shard.begin_episode(metadata("ep-1"), cal)
    write_frames_for(episode)
    encode_episode_videos(episode, N)
    path = close(world, episode)
    assert path is not None, world.findings
    eps = read_shard(path).episodes
    assert eps.column("camera_intrinsics/main").to_pylist() == [[50.0, 51.0, 32.0, 24.0]]
    assert eps.column("camera_intrinsics_parameter_names/main").to_pylist() == [["fx", "fy", "cx", "cy"]]
    assert eps.column("camera_extrinsics/T_main_wrist_right").to_pylist()[0][3::4][:3] == [1.0, 2.0, 3.0]


def write_frames_for(episode):
    for i in range(N):
        with episode.begin_frame(i, STAMPS[i]) as f:
            write_all(f, i=i)


# -- malformed shard-level declarations ---------------------------------------------------------------------
BAD_DECLARATIONS = {
    "features_not_mapping": (
        {"calibration_features": ["camera_intrinsics/main"]},
        {},
        "config.calibration_features",
    ),
    "features_unsupported_name": ({"calibration_features": {"bogus": {}}}, {}, "config.calibration_features"),
    "intrinsics_missing_shape": (
        {"calibration_features": {"camera_intrinsics/main": {"dtype": "float64"}}},
        {},
        "config.calibration_features",
    ),
    "intrinsics_str_shape": (
        {"calibration_features": {"camera_intrinsics/main": {"shape": "4"}}},
        {},
        "config.calibration_features",
    ),
    "intrinsics_2d_shape": (
        {"calibration_features": {"camera_intrinsics/main": {"shape": [2, 2]}}},
        {},
        "config.calibration_features",
    ),
    "intrinsics_zero_shape": (
        {"calibration_features": {"camera_intrinsics/main": {"shape": [0]}}},
        {},
        "config.calibration_features",
    ),
    "intrinsics_bool_shape": (
        {"calibration_features": {"camera_intrinsics/main": {"shape": [True]}}},
        {},
        "config.calibration_features",
    ),
    "extrinsics_without_per_frame": (
        {"calibration_features": {"camera_extrinsics/T_a_b": {"dtype": "float64"}}},
        {},
        "config.calibration_features",
    ),
    "extrinsics_per_frame_false": (
        {"calibration_features": {"camera_extrinsics/T_a_b": {"per_frame": False}}},
        {},
        "config.calibration_features",
    ),
    "descriptor_not_mapping": (
        {"calibration_features": {"camera_intrinsics/main": [4]}},
        {},
        "config.calibration_features",
    ),
    "intrinsics_no_camera": (
        {"calibration_features": {"camera_intrinsics/": {"shape": [4]}}},
        {},
        "config.calibration_features",
    ),
    "subtask_columns_not_mapping": ({"subtask_columns": ["confidence"]}, {}, "config.subtask_columns"),
    "subtask_standard_name": (
        {"subtask_columns": {"source_id": {"type": "string"}}},
        {},
        "config.subtask_columns",
    ),
    "subtask_missing_type": ({"subtask_columns": {"confidence": {}}}, {}, "config.subtask_columns"),
    "subtask_unknown_type": (
        {"subtask_columns": {"confidence": {"type": "float16"}}},
        {},
        "config.subtask_columns",
    ),
    "subtask_descriptor_not_mapping": (
        {"subtask_columns": {"confidence": "string"}},
        {},
        "config.subtask_columns",
    ),
}


@pytest.mark.parametrize(
    ("config_kwargs", "begin_kwargs", "rule"), BAD_DECLARATIONS.values(), ids=BAD_DECLARATIONS.keys()
)
def test_malformed_shard_declarations_are_refused_cleanly(tmp_path, config_kwargs, begin_kwargs, rule):
    parent = tmp_path / "parent"
    parent.mkdir()
    findings = []
    config = ShardConfig("collection", FPS, VIEWS, **config_kwargs)
    with pytest.raises(WriterError):
        begin_shard(parent / "s", config, on_validation=findings.append, **begin_kwargs)
    assert [(f.severity, f.effect, f.phase, f.code) for f in findings] == [
        ("error", "input_rejected", "declaration", rule)
    ]
    assert list(parent.iterdir()) == []


def test_valid_declarations_work_end_to_end(tmp_path):
    declared = {
        "camera_intrinsics/main": {"shape": [6], "dtype": "float64"},
        "camera_intrinsics/wrist_left": {"shape": [4], "dtype": "float64"},
        EXTR_FRAME: {"per_frame": True, "dtype": "float64"},
    }
    world = make_world(
        tmp_path,
        calibration_features=declared,
        subtask_columns={
            "note": {"type": "string"},
            "tags": {"type": "list<string>"},
            "confidence": {"type": "float64"},
        },
        max_open_rows=4,
    )
    cal = calibration()
    cal["views"][MAIN]["parameter_names"] = ["a", "b", "c", "d", "e", "f"]
    cal["views"][MAIN]["intrinsics"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    episode = world.shard.begin_episode(metadata("ep-1"), cal)
    for i in range(N):
        while True:
            try:
                frame = episode.begin_frame(i, STAMPS[i])
                break
            except BlockingIOError:
                continue
        with frame:
            for name, value in values(i, (EXTR_FRAME,)).items():
                frame.write(name, value)
    episode.write_subtask(
        "only", start=0.0, end=1.0, source_id="a", attributes={"note": "x", "tags": ["p", "q"], "confidence": 0.75}
    )
    encode_episode_videos(episode, N)
    path = close(world, episode)
    assert path is not None, world.findings
    files = read_shard(path)
    assert files.info["features"]["camera_intrinsics/main"]["shape"] == [6]
    assert files.data.column("camera_intrinsics/main").to_pylist() == [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]] * N
    assert files.data.column("camera_intrinsics/wrist_left").to_pylist() == [[60.0, 61.0, 32.0, 24.0]] * N
    assert {EXTR_FRAME, "camera_intrinsics/wrist_left"} <= set(files.info["features"])
    assert files.subtasks.column("confidence").to_pylist() == [0.75]
    assert files.subtasks.column("note").to_pylist() == ["x"]
    assert files.subtasks.column("tags").to_pylist() == [["p", "q"]]
