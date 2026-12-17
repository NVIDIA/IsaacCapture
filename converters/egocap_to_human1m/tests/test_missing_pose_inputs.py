# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A take with no head extrinsics, no pico stream or no glove stream converts with the affected fields unavailable."""

import json
import shutil

import numpy as np
import pyarrow.parquet as pq
import pytest
import synth
import zarr
from data_quality_toolkit.human1m import reader

import egocap_to_human1m as converter

CAMERA = ("observation.state.camera_position", "observation.state.camera_rotation")
HANDS = (
    "observation.state.hand_left_cam",
    "observation.state.hand_left_cam_rotation",
    "observation.state.hand_right_cam",
    "observation.state.hand_right_cam_rotation",
)
EXTENSION = "extensions/native_glove/v1/samples.parquet"
NO_POSE = sorted((*CAMERA, *HANDS))
NO_GLOVE = sorted(HANDS)

CASES = {
    "no_extrinsics": (synth.Spec(extrinsics=False), NO_POSE, True),
    "no_pico": (synth.Spec(streams=("manus_glove",)), NO_POSE, True),
    "no_glove": (synth.Spec(streams=("pico_controller",)), NO_GLOVE, False),
    "all_three": (synth.Spec(streams=(), extrinsics=False), NO_POSE, False),
}


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def _add_other_glove(take, name="other_glove"):
    synth.set_writable(take.parent)
    group = zarr.open_group(str(take), mode="a")
    sub = group.create_group(name)
    source = np.asarray(group["head_camera"]["capture_time"][:])
    sub.create_array("capture_time", data=source)
    sub.create_array("receive_time", data=source + 0.001)


def _findings(report, code):
    return [f for t in report.takes for f in t.findings if f.code == code]


@pytest.fixture(params=sorted(CASES))
def case(request, make_take, delivery, out_dir):
    spec, declared, has_glove = CASES[request.param]
    take = make_take(spec)
    if request.param in ("no_glove", "all_three"):
        _add_other_glove(take)
    report = _convert(take, out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    return request.param, take, declared, has_glove, report


def test_the_take_converts_and_declares_exactly_the_unavailable_fields(case, out_dir):
    _, _, declared, _, _ = case
    shard = out_dir / "shard-0000"
    assert synth.read_episodes(shard).column("unavailable_fields").to_pylist() == [declared]
    data = synth.read_data(shard)
    for name in declared:
        assert data.column(name).null_count == data.num_rows, name
    for name in {*CAMERA, *HANDS} - set(declared):
        assert data.column(name).null_count == 0, name


def test_missing_inputs_are_warnings_not_errors(case):
    name, _, _, _, report = case
    assert not synth.blocking_codes(report)
    unavailable = {f.detail["evidence"]: f.severity for f in _findings(report, "evidence.unavailable")}
    if name in ("no_extrinsics", "all_three"):
        assert unavailable["head_camera_extrinsics"] == "warning"
    if name in ("no_pico", "all_three"):
        assert unavailable["pico_controller"] == "warning"
    assert set(unavailable.values()) <= {"warning"}
    assert "source.missing" not in synth.codes(report)


def test_an_undelivered_recorded_stream_is_a_warning_and_the_shard_is_still_delivered(case):
    name, _, _, _, report = case
    found = _findings(report, "source.not_delivered")
    if name in ("no_glove", "all_three"):
        assert [f.severity for f in found] == ["warning"]
        assert "other_glove" in found[0].message
    else:
        assert found == []


def test_the_reader_returns_masked_arrays_for_the_declared_fields(case, out_dir):
    _, _, declared, _, _ = case
    with reader.open_shard(out_dir / "shard-0000") as shard:
        (ref,) = list(shard.episodes())
        with shard.open_episode(ref) as episode:
            assert episode.unavailable == set(declared)
            rows = episode.read()
    for name in declared:
        assert isinstance(rows[name], np.ma.MaskedArray) and np.ma.getmaskarray(rows[name]).all(), name
    assert not np.ma.getmaskarray(rows["left_hand_mask"]).any()


def test_the_native_glove_extension_exists_only_with_a_glove_stream(case, out_dir):
    _name, take, _, has_glove, _ = case
    shard = out_dir / "shard-0000"
    info = json.loads((shard / "meta" / "info.json").read_text())
    if has_glove:
        table = pq.read_table(shard / EXTENSION)
        assert table.num_rows == zarr.open_group(str(take), mode="r")["manus_glove"]["capture_time"].shape[0]
        assert info["isaac_capture_extensions"]["native_glove"] == 1
    else:
        assert not (shard / EXTENSION).exists()
        assert "native_glove" not in info.get("isaac_capture_extensions", {})


def test_validate_passes_with_and_without_the_source(case, out_dir):
    _, take, _, _, _ = case
    assert converter.validate(out_dir).ok
    report = converter.validate(out_dir, source=take)
    assert report.ok, synth.codes(report)


# --- the evidence that still blocks ---------------------------------------------------------------------------------


def test_a_session_extrinsics_file_that_is_not_rigid_still_blocks(make_take, delivery, out_dir):
    take = make_take()
    path = take.parent / "head_camera_extrinsics.json"
    path.write_text(json.dumps({"T_headset_camera_openxr": (np.eye(4) * 2).tolist()}))
    report = _convert(take, out_dir, delivery)
    assert not report.ok
    assert "evidence.missing" in synth.blocking_codes(report)
    assert not out_dir.exists()


def _strip_streams(take):
    synth.set_writable(take.parent)
    for child in list(take.iterdir()):
        if child.is_dir():
            shutil.rmtree(child)  # only the videos and zarr.json stay


def test_a_take_with_no_stream_arrays_fails_and_publishes_nothing(make_take, delivery, out_dir):
    take = make_take()
    _strip_streams(take)
    before = synth.sha_tree(make_take.archive)
    report = _convert(take, out_dir, delivery)
    assert not report.ok
    assert "source.no_streams" in synth.blocking_codes(report), synth.codes(report)
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []
    assert synth.sha_tree(make_take.archive) == before


# --- takes publish independently ------------------------------------------------------------------------------------


def test_a_take_without_pose_inputs_beside_a_normal_take_publishes_separately(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="normal"), session="s1")
    make_take(synth.Spec(episode_id="bare", extrinsics=False, streams=("manus_glove",)), session="s2")
    make_take(synth.Spec(episode_id="broken", video_extra_frames=2), session="s3")
    report = _convert(make_take.archive, out_dir, delivery)
    by_id = {t.episode_id: t for t in report.takes}
    assert by_id["normal"].ok and by_id["bare"].ok and not by_id["broken"].ok
    assert not [f for f in by_id["normal"].findings if f.code == "evidence.unavailable"]
    declared = {}
    for shard in sorted(out_dir.glob("shard-*")):
        table = synth.read_episodes(shard)
        ids = table.column("episode_id").to_pylist()
        lists = (
            table.column("unavailable_fields").to_pylist()
            if "unavailable_fields" in table.column_names
            else [[]] * len(ids)
        )
        declared.update(dict(zip(ids, lists)))
    assert declared == {"normal": [], "bare": NO_POSE}
    shards = {
        i: s.name for s in out_dir.glob("shard-*") for i in synth.read_episodes(s).column("episode_id").to_pylist()
    }
    assert shards["normal"] != shards["bare"]
    good = [make_take.archive / "s1" / "episode_0", make_take.archive / "s2" / "episode_0"]
    assert converter.validate(out_dir, source=good).ok
