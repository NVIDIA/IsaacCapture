# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A take whose glove stream is ``avatar_glove`` converts: samples preserved, hand geometry declared unavailable."""

import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import synth
import zarr
from data_quality_toolkit.human1m import reader

import egocap_to_human1m as converter

PATH = "extensions/native_glove/v1/samples.parquet"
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
    table = pq.read_table(out_dir / "shard-0000" / PATH)
    assert set(table["source"].to_pylist()) == {"avatar_glove"}


def test_an_explicit_default_that_is_absent_is_not_replaced(avatar_take, delivery, out_dir):
    report = _convert(avatar_take, out_dir, _delivery(delivery, glove="manus_glove"))
    assert not _findings(report, "glove.source_selected")
    assert not (out_dir / "shard-0000" / PATH).exists()


def test_samples_and_timing_are_preserved_row_for_row(avatar_take, delivery, out_dir):
    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    shard = out_dir / "shard-0000"
    table = pq.read_table(shard / PATH)
    source = zarr.open_group(str(avatar_take), mode="r")["avatar_glove"]
    assert table["sample_index"].to_pylist() == list(range(source["capture_time"].shape[0]))
    assert np.array_equal(table["capture_time"].to_numpy(), source["capture_time"][:])
    assert np.array_equal(table["receive_time"].to_numpy(), source["receive_time"][:])
    for side in ("left", "right"):
        stored = np.asarray(table[f"{side}_hand_pose"].to_pylist())
        assert np.array_equal(stored.reshape(-1, 25, 4, 4), source[f"{side}_hand_keypoints"][:])
        assert table[f"{side}_hand_joint_valid"].null_count == table.num_rows
    info = json.loads((shard / "meta" / "info.json").read_text())
    assert info["isaac_capture_extensions"]["native_glove"] == 1
    assert set(table["source"].to_pylist()) == {"avatar_glove"}
    assert table.schema.field("left_hand_joints_raw").type == pa.list_(pa.float64(), 22)


def test_the_raw_and_robot_channels_are_preserved(avatar_take, delivery, out_dir):
    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    table = pq.read_table(out_dir / "shard-0000" / PATH)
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
    table = pq.read_table(out_dir / "shard-0000" / PATH)
    assert table["left_hand_joints_raw"].null_count == table.num_rows
    assert table["right_hand_joints_robot"].null_count == table.num_rows
    assert set(table["source"].to_pylist()) == {"avatar_glove"}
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
    path = out_dir / "shard-0000" / PATH
    table = pq.read_table(path)
    columns = {name: table[name] for name in table.column_names}
    columns["capture_time"] = pa.array(table["capture_time"].to_numpy() + 1.0)
    pq.write_table(pa.table(columns, schema=table.schema), path)
    report = converter.validate(out_dir, source=avatar_take)
    assert "verify.native_glove" in synth.codes(report)


def test_manus_takes_write_the_same_schema_with_null_channels(make_take, delivery, out_dir):
    take = make_take(synth.Spec(streams=("manus_glove",)))
    report = _convert(take, out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    shard = out_dir / "shard-0000"
    info = json.loads((shard / "meta" / "info.json").read_text())
    assert info["isaac_capture_extensions"]["native_glove"] == 1
    table = pq.read_table(shard / PATH)
    assert set(table["source"].to_pylist()) == {"manus_glove"}
    for side in ("left", "right"):
        for channel in ("raw", "robot"):
            assert table[f"{side}_hand_joints_{channel}"].null_count == table.num_rows
    assert converter.validate(out_dir, source=take).ok and converter.validate(out_dir).ok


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
    assert (out_dir / "shard-0000" / PATH).is_file()


def _mixed(make_take, delivery, out_dir):
    """One shard holding a Manus take and an Avatar take, hand geometry unavailable for both."""
    spec = _delivery(delivery)
    spec["shard"] = {"max_episodes": 2}
    manus = make_take(synth.Spec(streams=("pico_controller", "manus_glove"), episode_id="a", extrinsics=False))
    avatar = make_take(
        synth.Spec(streams=("pico_controller",), episode_id="b", extrinsics=False),
        session="session",
        episode="episode_1",
    )
    _add_avatar(avatar)
    report = converter.convert(manus.parent, out_dir, metadata=spec)
    return manus, avatar, report


def test_a_shard_may_mix_manus_and_avatar_episodes(make_take, delivery, out_dir):
    manus, _avatar, report = _mixed(make_take, delivery, out_dir)
    assert report.ok, synth.blocking_codes(report)
    assert [p.name for p in out_dir.glob("shard-*")] == ["shard-0000"]
    shard = out_dir / "shard-0000"
    assert len(list(shard.glob("extensions/native_glove/*/samples.parquet"))) == 1
    table = pq.read_table(shard / PATH)
    episodes = table["episode_index"].to_pylist()
    sources = table["source"].to_pylist()
    by_episode = {e: {s for e2, s in zip(episodes, sources, strict=True) if e2 == e} for e in set(episodes)}
    assert by_episode == {0: {"manus_glove"}, 1: {"avatar_glove"}}
    rows = {e: episodes.count(e) for e in (0, 1)}
    keys = list(zip(episodes, table["sample_index"].to_pylist(), strict=True))
    assert keys == [(e, n) for e in (0, 1) for n in range(rows[e])]
    for side in ("left", "right"):
        for channel in ("raw", "robot"):
            column = table[f"{side}_hand_joints_{channel}"].to_pylist()
            for e, value in zip(episodes, column, strict=True):
                assert (value is None) == (e == 0)
                assert e == 0 or len(value) == 22
    assert converter.validate(out_dir, source=manus.parent).ok
    assert converter.validate(out_dir).ok


def _corrupt(out_dir, tmp_path, name):
    copy = tmp_path / name
    shutil.copytree(out_dir, copy)
    return copy, copy / "shard-0000"


def _rewrite(path, **replace):
    table = pq.read_table(path)
    for name, array in replace.items():
        index = table.schema.get_field_index(name)
        table = table.set_column(index, table.schema.field(index), array)
    return table


def _codes(path):
    return synth.blocking_codes(converter.validate(path))


@pytest.fixture
def written(avatar_take, delivery, out_dir):
    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    return out_dir


def test_standalone_verify_rejects_a_null_source(written, tmp_path):
    copy, shard = _corrupt(written, tmp_path, "nullsrc")
    table = pq.read_table(shard / PATH)
    values = table["source"].to_pylist()
    values[0] = None
    schema = table.schema.set(table.schema.get_field_index("source"), pa.field("source", pa.string(), nullable=True))
    columns = {n: table[n] for n in table.column_names}
    columns["source"] = pa.array(values, pa.string())
    pq.write_table(pa.table(columns, schema=schema), shard / PATH)
    assert "verify.native_glove" in _codes(copy)


def test_standalone_verify_rejects_an_empty_source(written, tmp_path):
    copy, shard = _corrupt(written, tmp_path, "emptysrc")
    table = pq.read_table(shard / PATH)
    columns = {n: table[n] for n in table.column_names}
    columns["source"] = pa.array([""] * table.num_rows, pa.string())
    pq.write_table(pa.table(columns, schema=table.schema), shard / PATH)
    assert "verify.native_glove" in _codes(copy)


def test_standalone_verify_rejects_a_wrong_list_width(written, tmp_path):
    copy, shard = _corrupt(written, tmp_path, "width")
    table = pq.read_table(shard / PATH)
    rows = table.num_rows
    columns = {n: table[n] for n in table.column_names}
    columns["left_hand_joints_raw"] = pa.FixedSizeListArray.from_arrays(pa.array(np.zeros(rows * 21)), 21)
    schema = table.schema.set(
        table.schema.get_field_index("left_hand_joints_raw"),
        pa.field("left_hand_joints_raw", pa.list_(pa.float64(), 21)),
    )
    pq.write_table(pa.table(columns, schema=schema), shard / PATH)
    assert "verify.native_glove" in _codes(copy)


def test_standalone_verify_rejects_unsorted_keys(written, tmp_path):
    copy, shard = _corrupt(written, tmp_path, "unsorted")
    table = pq.read_table(shard / PATH)
    pq.write_table(table.take(list(range(table.num_rows))[::-1]), shard / PATH)
    assert "verify.native_glove" in _codes(copy)


def test_standalone_verify_rejects_a_missing_file_while_declared(written, tmp_path):
    copy, shard = _corrupt(written, tmp_path, "missing")
    (shard / PATH).unlink()
    assert "verify.native_glove" in _codes(copy)


def test_standalone_verify_rejects_a_file_that_is_not_declared(written, tmp_path):
    copy, shard = _corrupt(written, tmp_path, "undeclared")
    info_path = shard / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["isaac_capture_extensions"].pop("native_glove")
    info_path.write_text(json.dumps(info))
    assert "verify.native_glove" in _codes(copy)


def _put_nan(take, stream, name, index):
    synth.set_writable(take.parent)
    array = zarr.open_group(str(take), mode="a")[stream][name]
    data = np.asarray(array[:])
    data.reshape(data.shape[0], -1)[index, 0] = np.nan
    array[:] = data


def test_nan_in_the_preserved_avatar_channels_still_verifies(avatar_take, delivery, out_dir):
    _put_nan(avatar_take, "avatar_glove", "left_hand_keypoints", 1)
    _put_nan(avatar_take, "avatar_glove", "right_hand_joints_raw", 2)
    _put_nan(avatar_take, "avatar_glove", "left_hand_joints_robot", 0)
    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    report = converter.validate(out_dir, source=avatar_take)
    assert report.ok, synth.codes(report)
    assert "verify.native_glove" not in synth.codes(report)


def test_nan_in_a_manus_glove_pose_still_verifies(make_take, delivery, out_dir):
    take = make_take(synth.Spec())
    _put_nan(take, "manus_glove", "left_hand_pose", 1)
    assert _convert(take, out_dir, delivery).ok
    report = converter.validate(out_dir, source=take)
    assert report.ok, synth.codes(report)
    assert "verify.native_glove" not in synth.codes(report)


def test_a_real_difference_next_to_nan_is_still_reported(avatar_take, delivery, out_dir, tmp_path):
    _put_nan(avatar_take, "avatar_glove", "right_hand_joints_raw", 2)
    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    path = out_dir / "shard-0000" / PATH
    table = pq.read_table(path)
    rows = np.asarray(table["right_hand_joints_raw"].to_pylist())
    rows[0, 3] += 1.0
    columns = {n: table[n] for n in table.column_names}
    columns["right_hand_joints_raw"] = pa.FixedSizeListArray.from_arrays(pa.array(rows.reshape(-1)), 22)
    synth.set_writable(out_dir)
    pq.write_table(pa.table(columns, schema=table.schema), path)
    assert "verify.native_glove" in synth.codes(converter.validate(out_dir, source=avatar_take))


def _stored_rows(written):
    return pq.read_table(written / "shard-0000" / PATH)


def test_a_difference_in_a_later_batch_is_reported(avatar_take, delivery, out_dir, monkeypatch):
    from egocap_to_human1m import extension

    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    path = out_dir / "shard-0000" / PATH
    table = _stored_rows(out_dir)
    assert table.num_rows > 4
    columns = {n: table[n] for n in table.column_names}
    times = table["capture_time"].to_numpy().copy()
    times[-1] += 1.0
    columns["capture_time"] = pa.array(times)
    synth.set_writable(out_dir)
    pq.write_table(pa.table(columns, schema=table.schema), path)
    monkeypatch.setattr(extension, "_BATCH", 2)
    assert "verify.native_glove" in synth.codes(converter.validate(out_dir, source=avatar_take))
    monkeypatch.undo()
    assert "verify.native_glove" in synth.codes(converter.validate(out_dir, source=avatar_take))


def test_matching_rows_verify_with_a_small_batch(avatar_take, delivery, out_dir, monkeypatch):
    from egocap_to_human1m import extension

    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    monkeypatch.setattr(extension, "_BATCH", 3)
    assert "verify.native_glove" not in synth.codes(converter.validate(out_dir, source=avatar_take))


def test_a_key_order_problem_across_a_batch_boundary_is_reported(avatar_take, delivery, out_dir, monkeypatch):
    from egocap_to_human1m import extension

    assert _convert(avatar_take, out_dir, _delivery(delivery)).ok
    path = out_dir / "shard-0000" / PATH
    table = _stored_rows(out_dir)
    order = list(range(table.num_rows))
    order[1], order[2] = order[2], order[1]
    synth.set_writable(out_dir)
    pq.write_table(table.take(order), path)
    monkeypatch.setattr(extension, "_BATCH", 2)
    assert "verify.native_glove" in synth.codes(converter.validate(out_dir))
