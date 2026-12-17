# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A take whose glove stream is ``avatar_glove`` converts: samples preserved, hand geometry declared unavailable."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import synth
import zarr
from data_quality_toolkit.human1m import reader

import egocap_to_human1m as converter

V2 = "extensions/native_glove/v2/samples.parquet"
V1 = "extensions/native_glove/v1/samples.parquet"
HANDS = (
    "observation.state.hand_left_cam",
    "observation.state.hand_left_cam_rotation",
    "observation.state.hand_right_cam",
    "observation.state.hand_right_cam_rotation",
)
CAMERA = ("observation.state.camera_position", "observation.state.camera_rotation")


def _add_avatar(take, *, channels=True, receive=True):
    """Add an ``avatar_glove`` stream as recorded: keypoints, no validity, no source_sequence."""
    synth.set_writable(take.parent)
    group = zarr.open_group(str(take), mode="a")
    sub = group.create_group("avatar_glove")
    t = np.asarray(group["pico_controller"]["capture_time"][:]) if "pico_controller" in group else None
    if t is None:
        t = synth.tracking_times(synth.Spec())
    sub.create_array("capture_time", data=t)
    if receive:
        sub.create_array("receive_time", data=t + 0.002)
    rng = np.random.default_rng(3)
    for side in ("left", "right"):
        sub.create_array(f"{side}_hand_keypoints", data=rng.normal(size=(t.size, 25, 4, 4)))
        if channels:
            sub.create_array(f"{side}_hand_joints_raw", data=rng.normal(size=(t.size, 22)))
            sub.create_array(f"{side}_hand_joints_robot", data=rng.normal(size=(t.size, 22)))
    group.attrs["timing"] = {
        "event_time": {**dict(group.attrs["timing"]["event_time"]), "avatar_glove": {"qualified": True}}
    }
    return group


def _delivery(delivery, **tracking):
    delivery["tracking"] = {"pico": "pico_controller", **tracking}
    delivery["hands"] = {"evidence": "unavailable"}
    return delivery


def _findings(report, code):
    return [f for t in report.takes for f in t.findings if f.code == code]


@pytest.fixture
def avatar_take(make_take):
    take = make_take(synth.Spec(streams=("pico_controller",), extrinsics=False))
    _add_avatar(take)
    return take


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def test_avatar_is_selected_automatically_with_an_info_finding(avatar_take, delivery, out_dir):
    report = _convert(avatar_take, out_dir, _delivery(delivery))
    assert report.ok, synth.blocking_codes(report)
    (found,) = _findings(report, "glove.source_selected")
    assert found.severity == "info" and "avatar_glove" in found.message


def test_an_explicit_choice_is_honoured(make_take, delivery, out_dir):
    take = make_take(synth.Spec(streams=("pico_controller", "manus_glove"), extrinsics=False))
    _add_avatar(take)
    report = _convert(take, out_dir, _delivery(delivery, glove="avatar_glove"))
    assert report.ok, synth.blocking_codes(report)
    assert not _findings(report, "glove.source_selected")
    table = pq.read_table(out_dir / "shard-0000" / V2)
    assert set(table["source"].to_pylist()) == {"avatar_glove"}


def test_an_explicit_default_that_is_absent_is_not_replaced(avatar_take, delivery, out_dir):
    report = _convert(avatar_take, out_dir, _delivery(delivery, glove="manus_glove"))
    assert not _findings(report, "glove.source_selected")
    assert not (out_dir / "shard-0000" / V2).exists()


def test_samples_and_timing_are_preserved_row_for_row(avatar_take, delivery, out_dir):
    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    shard = out_dir / "shard-0000"
    table = pq.read_table(shard / V2)
    source = zarr.open_group(str(avatar_take), mode="r")["avatar_glove"]
    assert table["sample_index"].to_pylist() == list(range(source["capture_time"].shape[0]))
    assert np.array_equal(table["capture_time"].to_numpy(), source["capture_time"][:])
    assert np.array_equal(table["receive_time"].to_numpy(), source["receive_time"][:])
    for side in ("left", "right"):
        stored = np.asarray(table[f"{side}_hand_pose"].to_pylist())
        assert np.array_equal(stored.reshape(-1, 25, 4, 4), source[f"{side}_hand_keypoints"][:])
        assert table[f"{side}_hand_joint_valid"].null_count == table.num_rows
    info = json.loads((shard / "meta" / "info.json").read_text())
    assert info["isaac_capture_extensions"]["native_glove"] == 2
    assert not (shard / V1).exists()


def test_the_raw_and_robot_channels_are_preserved(avatar_take, delivery, out_dir):
    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    table = pq.read_table(out_dir / "shard-0000" / V2)
    source = zarr.open_group(str(avatar_take), mode="r")["avatar_glove"]
    for side in ("left", "right"):
        for channel in ("raw", "robot"):
            stored = np.asarray(table[f"{side}_hand_joints_{channel}"].to_pylist())
            assert np.array_equal(stored, source[f"{side}_hand_joints_{channel}"][:])


def test_absent_channels_are_stored_as_null(make_take, delivery, out_dir):
    take = make_take(synth.Spec(streams=("pico_controller",), extrinsics=False))
    _add_avatar(take, channels=False, receive=False)
    report = _convert(take, out_dir, _delivery(delivery))
    assert report.ok, synth.blocking_codes(report)
    table = pq.read_table(out_dir / "shard-0000" / V2)
    assert table["left_hand_joints_raw"].null_count == table.num_rows
    assert table["receive_time"].null_count == table.num_rows


def test_no_head_extrinsics_leaves_pose_and_hands_unavailable(avatar_take, delivery, out_dir):
    report = _convert(avatar_take, out_dir, _delivery(delivery))
    assert report.ok
    shard = out_dir / "shard-0000"
    declared = synth.read_episodes(shard).column("unavailable_fields").to_pylist()[0]
    assert {*CAMERA, *HANDS} <= set(declared)
    evidence = {f.detail["evidence"] for f in _findings(report, "evidence.unavailable")}
    assert "head_camera_extrinsics" in evidence and "avatar_glove_keypoint_layout" in evidence


def test_hands_stay_unavailable_even_with_extrinsics(make_take, delivery, out_dir):
    take = make_take(synth.Spec(streams=("pico_controller",)))
    _add_avatar(take)
    report = _convert(take, out_dir, _delivery(delivery))
    assert report.ok, synth.blocking_codes(report)
    declared = synth.read_episodes(out_dir / "shard-0000").column("unavailable_fields").to_pylist()[0]
    assert set(HANDS) <= set(declared) and not set(CAMERA) & set(declared)
    (layout,) = [
        f for f in _findings(report, "evidence.unavailable") if f.detail["evidence"] == "avatar_glove_keypoint_layout"
    ]
    assert layout.severity == "warning" and "not verified" in layout.message


def test_the_glove_stream_needs_no_continuity_or_qualified_timing(make_take, delivery, out_dir):
    take = make_take(synth.Spec(streams=("pico_controller",), continuity="missing"))
    group = _add_avatar(take)
    qualified = {name: {"qualified": True} for name in ("pico_controller", "head_camera", "left_cam")}
    group.attrs["timing"] = {"event_time": qualified}
    spec = _delivery(delivery)
    spec["clock"]["accept_missing_continuity"] = ["pico_controller"]
    report = _convert(take, out_dir, spec)
    assert report.ok, synth.blocking_codes(report)


def test_validate_with_and_without_source_and_reader(avatar_take, delivery, out_dir):
    spec = _delivery(delivery)
    assert _convert(avatar_take, out_dir, spec).ok
    assert converter.validate(out_dir, source=avatar_take).ok
    assert converter.validate(out_dir).ok
    with reader.open_shard(out_dir / "shard-0000") as shard:
        (ref,) = list(shard.episodes())
        with shard.open_episode(ref) as episode:
            rows = episode.read()
    assert np.ma.getmaskarray(rows["observation.state.hand_left_cam"]).all()


def test_validate_catches_a_changed_sample(avatar_take, delivery, out_dir):
    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    path = out_dir / "shard-0000" / V2
    table = pq.read_table(path)
    columns = {name: table[name] for name in table.column_names}
    columns["capture_time"] = pa.array(table["capture_time"].to_numpy() + 1.0)
    pq.write_table(pa.table(columns, schema=table.schema), path)
    report = converter.validate(out_dir, source=avatar_take)
    assert "verify.native_glove" in synth.codes(report)


def test_manus_takes_still_write_the_version_one_extension(make_take, delivery, out_dir):
    take = make_take(synth.Spec(streams=("manus_glove",)))
    assert _convert(take, out_dir, delivery).ok
    shard = out_dir / "shard-0000"
    assert (shard / V1).is_file() and not (shard / V2).exists()
    info = json.loads((shard / "meta" / "info.json").read_text())
    assert info["isaac_capture_extensions"]["native_glove"] == 1


def test_the_usual_delivery_settings_convert_an_avatar_take(make_take, delivery, out_dir):
    latency = {name: 0.05 for name in ("head_camera", "left_cam", "pico_controller", "avatar_glove")}
    take = make_take(synth.Spec(streams=("pico_controller",), continuity="missing", attrs={"latency": latency}))
    _add_avatar(take)
    spec = _delivery(delivery)
    spec["clock"] = {"latency": "click_reference", "accept_missing_continuity": ["pico_controller"]}
    spec["alignment"] = {"missing_view": "omit"}
    spec["shard"] = {"validation": "none"}
    report = _convert(take, out_dir, spec)
    assert report.ok, synth.blocking_codes(report)
    assert (out_dir / "shard-0000" / V2).is_file()
