# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import synth

import egocap_to_human1m as converter
import egocap_to_human1m.verify as verify  # noqa: PLR0402 -- `from egocap_to_human1m import verify` mixes import styles


@pytest.fixture
def delivered(take, out_dir, delivery):
    assert converter.convert(take, out_dir, metadata=delivery).ok
    return out_dir


@pytest.fixture
def copy_of(delivered, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(delivered, copy)
    return copy


def test_validate_without_source_notes_comparison_not_performed(delivered):
    report = converter.validate(delivered)
    assert report.ok
    infos = [f for f in report.findings if f.severity == "info"]
    assert infos and "not performed" in infos[0].message


def test_validate_with_source_ok(delivered, take):
    report = converter.validate(delivered, source=take)
    assert report.ok, synth.codes(report)
    assert not any(f.severity == "info" and "not performed" in f.message for f in report.findings)


def test_validate_writes_nothing(delivered, take):
    before = synth.sha_tree(delivered)
    converter.validate(delivered, source=take)
    assert synth.sha_tree(delivered) == before


def test_validate_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        converter.validate(tmp_path / "nope")


def test_validate_corrupt_video_blocks(copy_of):
    video = next(iter(synth.videos(copy_of / "shard-0000").values()))[0]
    video.write_bytes(video.read_bytes()[:50])
    report = converter.validate(copy_of)
    assert not report.ok
    assert synth.blocking_codes(report) & {"verify.video", "verify.video_frames", "verify.video_span"}


def test_validate_missing_video_blocks(copy_of):
    video = next(iter(synth.videos(copy_of / "shard-0000").values()))[0]
    video.unlink()
    assert "verify.video_missing" in synth.blocking_codes(converter.validate(copy_of))


def test_validate_corrupt_parquet_blocks(copy_of):
    path = min((copy_of / "shard-0000" / "data").glob("chunk-*/file-*.parquet"))
    path.write_bytes(b"not parquet")
    try:
        report = converter.validate(copy_of)
    except Exception as error:  # noqa: BLE001 - recorded: an unreadable table should be a finding, not a traceback
        pytest.fail(f"validate raised {type(error).__name__}: {error}")
    assert not report.ok


def test_validate_detects_altered_values_against_source(copy_of, take):
    path = min((copy_of / "shard-0000" / "data").glob("chunk-*/file-*.parquet"))
    table = pq.read_table(path)
    index = table.column_names.index("observation.state.camera_position")
    rows = table.column(index).to_pylist()
    rows[3] = [v + 1.0 for v in rows[3]]
    table = table.set_column(index, table.schema.field(index), pa.array(rows, type=table.schema.field(index).type))
    pq.write_table(table, path)
    report = converter.validate(copy_of, source=take)
    assert "verify.values" in synth.blocking_codes(report)


def test_validate_with_wrong_source_blocks(delivered, make_take):
    other = make_take(synth.Spec(episode_id="other"), session="elsewhere")
    report = converter.validate(delivered, source=other)
    assert not report.ok


def test_validate_without_delivery_record_warns(copy_of):
    (copy_of / "delivery.json").unlink()
    report = converter.validate(copy_of)
    assert report.ok
    assert any(f.code == "verify.record" and f.severity == "warning" for f in report.findings)


# --- inventory, digests, all-field comparison and content ------------------------------------------------------------


def _data_file(root):
    return min((root / "shard-0000" / "data").glob("chunk-*/file-*.parquet"))


def _alter(root, name, change):
    """Rewrite one stored column of the copied data table with ``change(rows)`` applied to its Python values."""
    path = _data_file(root)
    table = pq.read_table(path)
    index = table.column_names.index(name)
    field = table.schema.field(index)
    rows = change(table.column(index).to_pylist())
    pq.write_table(table.set_column(index, field, pa.array(rows, type=field.type)), path)


def _video(root, key="observation.images.main"):
    return synth.videos(root / "shard-0000")[key][0]


def test_validate_removed_shard_directory(copy_of, take):
    shutil.rmtree(copy_of / "shard-0000")
    report = converter.validate(copy_of, source=take)
    assert not report.ok
    assert {"verify.shard_missing", "verify.file_missing", "verify.shards"} <= synth.blocking_codes(report)


def test_validate_altered_file_digest(copy_of):
    video = _video(copy_of)
    video.write_bytes(video.read_bytes() + b"\0")
    report = converter.validate(copy_of)
    assert "verify.digest" in synth.blocking_codes(report)


def test_validate_missing_and_extra_files(copy_of):
    (copy_of / "shard-0000" / "extra.txt").write_text("x")
    _video(copy_of, "observation.images.wrist_left").unlink()
    report = converter.validate(copy_of)
    assert {"verify.file_extra", "verify.file_missing"} <= synth.blocking_codes(report)


def test_validate_changed_external_input_warns(copy_of, labels_path):
    labels_path.write_bytes(labels_path.read_bytes() + b"\0")
    report = converter.validate(copy_of)
    assert any(f.code == "verify.input_changed" and f.severity == "warning" for f in report.findings)


@pytest.mark.parametrize(
    ("column", "change"),
    [
        ("left_hand_mask", lambda rows: [0 if i == 2 else v for i, v in enumerate(rows)]),
        ("right_hand_confidence", lambda rows: [0.1 if i == 4 else v for i, v in enumerate(rows)]),
        (
            "observation.state.hand_left_cam_rotation",
            lambda rows: [[v + 0.2 for v in r] if i == 5 else r for i, r in enumerate(rows)],
        ),
        (
            "observation.state.hand_right_cam",
            lambda rows: [[v + 0.01 for v in r] if i == 11 else r for i, r in enumerate(rows)],
        ),
        (
            "observation.state.camera_rotation",
            lambda rows: [[v + 0.1 for v in r] if i == 0 else r for i, r in enumerate(rows)],
        ),
    ],
    ids=["mask", "confidence", "hand_rotation", "hand_position_last_row", "camera_rotation"],
)
def test_validate_compares_every_field_with_the_source(copy_of, take, column, change):
    _alter(copy_of, column, change)
    report = converter.validate(copy_of, source=take)
    findings = [f for f in report.findings if f.code == "verify.values"]
    assert findings and any(column in f.message for f in findings), synth.codes(report)


def _shift_one_frame(path):
    """Repeat the first picture and drop the last one: same size, frame count and frame rate."""
    out = path.with_name("shifted.mp4")
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(path),
            "-vf", "tpad=start=1:start_mode=clone,trim=end_frame=12,setpts=PTS-STARTPTS",
            "-c:v", "libx264", "-g", "12", str(out),
        ],
        check=True,
    )  # fmt: skip
    out.replace(path)


def test_validate_flags_a_one_frame_shifted_video(copy_of, take):
    _shift_one_frame(_video(copy_of))
    report = converter.validate(copy_of, source=take)
    assert "verify.content" in synth.blocking_codes(report)


def test_validate_flags_swapped_equal_size_videos(tmp_path, make_take, out_dir, delivery):
    take = make_take(synth.Spec(wrist_size=(64, 48)))
    assert converter.convert(take, out_dir, metadata=delivery).ok
    copy = tmp_path / "swapped"
    shutil.copytree(out_dir, copy)
    a, b = _video(copy), _video(copy, "observation.images.wrist_left")
    tmp = a.with_name("tmp.mp4")
    a.rename(tmp)
    b.rename(a)
    tmp.rename(b)
    report = converter.validate(copy, source=take)
    assert "verify.content" in synth.blocking_codes(report)
    assert converter.validate(out_dir, source=take).ok  # the unswapped delivery passes the same check


def test_good_conversion_is_verified_by_content(take, out_dir, delivery):
    report = converter.convert(take, out_dir, metadata=delivery)
    assert report.ok
    corr = report.takes[0].streams["correspondence"]
    assert set(corr) == {"head_camera", "left_cam"}
    assert all(c["verified_by_content"] is True for c in corr.values())
    assert corr["head_camera"]["native_rows"] == [0, 11]
    record = json.loads((out_dir / "delivery.json").read_text())
    assert record["takes"][0]["streams"]["correspondence"]["head_camera"]["verified_by_content"] is True


def test_delivery_record_inventory_matches_the_files(delivered):
    record = json.loads((delivered / "delivery.json").read_text())
    files = {p.relative_to(delivered).as_posix() for p in delivered.rglob("*") if p.is_file()}
    assert set(record["outputs"]) == files - {"delivery.json"}
    assert record["shards"] == ["shard-0000"]
    assert all(len(v) == 64 for v in record["outputs"].values())
    assert list(record["external_inputs"])


def test_validate_with_source_lists_each_take_once(delivered, take):
    report = converter.validate(delivered, source=take)
    assert len(report.takes) == 1
    assert report.takes[0].streams["correspondence"]["head_camera"]["verified_by_content"] is True


def test_validate_without_source_lists_recorded_takes_once(delivered):
    assert len(converter.validate(delivered).takes) == 1


def test_validate_changed_source_is_reported(delivered, make_take, take):
    video = take / "head_camera.mp4"
    import os
    import stat

    os.chmod(take, stat.S_IMODE(take.stat().st_mode) | stat.S_IWUSR)
    os.chmod(video, stat.S_IMODE(video.stat().st_mode) | stat.S_IWUSR)
    video.write_bytes(video.read_bytes() + b"\0")
    report = converter.validate(delivered, source=take)
    assert any(f.code == "verify.source_changed" for t in report.takes for f in t.findings)


@pytest.mark.parametrize("damage", ["garbage", "truncated", "wrong_type", "no_fields"])
def test_corrupt_info_json_is_a_finding(copy_of, damage):
    path = copy_of / "shard-0000" / "meta" / "info.json"
    path.write_text(
        {"garbage": "not json", "truncated": path.read_text()[:40], "wrong_type": "[1, 2]", "no_fields": "{}"}[damage]
    )
    report = converter.validate(copy_of)
    assert "verify.info" in synth.blocking_codes(report)


def test_data_table_without_a_compared_column_is_a_finding(copy_of, take):
    path = _data_file(copy_of)
    pq.write_table(pq.read_table(path).drop_columns(["left_hand_mask"]), path)
    report = converter.validate(copy_of, source=take)
    assert "verify.schema" in synth.blocking_codes(report)


def test_missing_subtask_dictionary_is_a_finding(copy_of, take):
    (copy_of / "shard-0000" / "meta" / "chunk_000" / "subtasks.parquet").unlink()
    assert "verify.subtasks" in synth.blocking_codes(converter.validate(copy_of, source=take))


def test_stored_subtasks_must_match_the_supplied_ones(make_take, out_dir, delivery, tmp_path):
    take = make_take()
    delivery["subtasks"] = {"ep-0001": [{"label": "a", "start": synth.T0, "end": synth.T0 + 100}]}
    assert converter.convert(take, out_dir, metadata=delivery).ok
    copy = tmp_path / "subcopy"
    shutil.copytree(out_dir, copy)
    path = copy / "shard-0000" / "meta" / "chunk_000" / "subtasks.parquet"
    table = pq.read_table(path)
    index = table.column_names.index("timestamp_end")
    table = table.set_column(index, table.schema.field(index), pa.array([0.1], type=table.schema.field(index).type))
    pq.write_table(table, path)
    report = converter.validate(copy, source=take)
    assert "verify.subtasks" in synth.blocking_codes(report)


# --- annotations, content coverage and logical input identity --------------------------------------------------------


@pytest.fixture
def delivered_t2(make_take, out_dir, delivery, tmp_path):
    take = make_take()
    t0 = synth.T0
    delivery["subtasks"] = {
        "ep-0001": [
            {"label": "wipe", "source_id": "annotator-1", "start": t0, "end": t0 + 0.2, "attributes": {"n": 3}},
            {"label": "rest", "source_id": "annotator-2", "start": t0 + 0.2, "end": t0 + 100, "attributes": {"n": 5}},
        ]
    }
    assert converter.convert(take, out_dir, metadata=delivery).ok
    copy = tmp_path / "t2copy"
    shutil.copytree(out_dir, copy)
    assert converter.validate(copy, source=take).ok
    return copy, take


def _rewrite(path, name, change):
    table = pq.read_table(path)
    index = table.column_names.index(name)
    field = table.schema.field(index)
    values = change(table.column(index).to_pylist())
    pq.write_table(table.set_column(index, field, pa.array(values, type=field.type)), path)


def _subtasks_path(root):
    return root / "shard-0000" / "meta" / "chunk_000" / "subtasks.parquet"


def _verify_subtasks_finding(report):
    return [f.message for t in report.takes for f in t.findings if f.code == "verify.subtasks"]


def test_validate_flags_altered_per_frame_subtask_index(delivered_t2):
    copy, take = delivered_t2
    other = sorted(set(pq.read_table(_data_file(copy)).column("subtask_index").to_pylist()))
    assert len(other) == 2
    _rewrite(
        _data_file(copy),
        "subtask_index",
        lambda rows: [other[1 - other.index(v)] if i == 2 else v for i, v in enumerate(rows)],
    )
    messages = _verify_subtasks_finding(converter.validate(copy, source=take))
    assert any("per-frame" in m for m in messages), messages


def test_validate_flags_a_frame_left_unassigned(delivered_t2):
    copy, take = delivered_t2
    _rewrite(_data_file(copy), "subtask_index", lambda rows: [-1 if i == 0 else v for i, v in enumerate(rows)])
    assert any("per-frame" in m for m in _verify_subtasks_finding(converter.validate(copy, source=take)))


def test_validate_flags_altered_source_id(delivered_t2):
    copy, take = delivered_t2
    _rewrite(_subtasks_path(copy), "source_id", lambda rows: ["someone-else"] + rows[1:])
    assert _verify_subtasks_finding(converter.validate(copy, source=take))


def test_validate_flags_altered_attribute_value(delivered_t2):
    copy, take = delivered_t2
    _rewrite(_subtasks_path(copy), "n", lambda rows: [v + 1 for v in rows])
    assert _verify_subtasks_finding(converter.validate(copy, source=take))


def test_validate_flags_altered_label(delivered_t2):
    copy, take = delivered_t2
    _rewrite(_subtasks_path(copy), "subtask", lambda rows: ["renamed"] + rows[1:])
    assert _verify_subtasks_finding(converter.validate(copy, source=take))


def test_validate_flags_altered_tier(delivered_t2):
    copy, take = delivered_t2
    episodes = min((copy / "shard-0000" / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    _rewrite(episodes, "annotation_tier", lambda rows: ["T1" for _ in rows])
    assert any("tier" in m for m in _verify_subtasks_finding(converter.validate(copy, source=take)))


def test_validate_flags_a_missing_subtask_row(delivered_t2):
    copy, take = delivered_t2
    path = _subtasks_path(copy)
    pq.write_table(pq.read_table(path).slice(0, 1), path)
    assert _verify_subtasks_finding(converter.validate(copy, source=take))


def test_content_coverage_is_reported_per_camera(take, out_dir, delivery):
    report = converter.convert(take, out_dir, metadata=delivery)
    for camera in ("head_camera", "left_cam"):
        entry = report.takes[0].streams["correspondence"][camera]
        assert entry["rows"] == 12
        assert entry["content_samples"] >= 3
        assert 1 <= entry["content_distinguishing"] <= entry["content_samples"]
        assert entry["verified_by_content"] is True
    assert "verify.content_unverified" not in synth.codes(report)


def test_static_scene_is_unverified_by_content(make_take, out_dir, delivery):
    take = make_take(synth.Spec(static_cameras=("head_camera", "left_cam")))
    report = converter.convert(take, out_dir, metadata=delivery)
    assert report.ok  # a warning, not a block
    corr = report.takes[0].streams["correspondence"]
    for camera in ("head_camera", "left_cam"):
        assert corr[camera]["verified_by_content"] is False
        assert corr[camera]["content_distinguishing"] == 0 and corr[camera]["content_samples"] >= 1
    warned = [f for f in report.takes[0].findings if f.code == "verify.content_unverified"]
    assert sorted(f.detail["camera"] for f in warned) == ["head_camera", "left_cam"]
    assert all(f.severity == "warning" for f in warned)


def test_only_the_static_camera_is_unverified(make_take, out_dir, delivery):
    take = make_take(synth.Spec(static_cameras=("left_cam",)))
    report = converter.convert(take, out_dir, metadata=delivery)
    corr = report.takes[0].streams["correspondence"]
    assert corr["head_camera"]["verified_by_content"] is True
    assert corr["left_cam"]["verified_by_content"] is False


def test_validate_with_source_reports_static_scene_as_unverified(make_take, out_dir, delivery):
    take = make_take(synth.Spec(static_cameras=("head_camera",)))
    assert converter.convert(take, out_dir, metadata=delivery).ok
    report = converter.validate(out_dir, source=take)
    assert report.ok
    assert report.takes[0].streams["correspondence"]["head_camera"]["verified_by_content"] is False
    assert "verify.content_unverified" in synth.codes(report)


def test_a_shifted_video_of_a_static_scene_cannot_be_distinguished_and_is_not_verified(
    make_take, out_dir, delivery, tmp_path
):
    take = make_take(synth.Spec(static_cameras=("head_camera",)))
    assert converter.convert(take, out_dir, metadata=delivery).ok
    copy = tmp_path / "static-shift"
    shutil.copytree(out_dir, copy)
    _shift_one_frame(_video(copy))
    report = converter.validate(copy, source=take)
    assert report.takes[0].streams["correspondence"]["head_camera"]["verified_by_content"] is False


def test_recorded_session_inputs_use_logical_names(take, out_dir, delivery):
    report = converter.convert(take, out_dir, metadata=delivery)
    hashes = report.takes[0].source_hashes
    assert {"session:camera_roles.json", "session:head_camera_extrinsics.json", "session:episode_0.json"} <= set(hashes)
    assert not [k for k in hashes if k.startswith("session:") and "/" in k]
    record = json.loads((out_dir / "delivery.json").read_text())
    assert set(record["takes"][0]["source_hashes"]) == set(hashes)


def test_validate_accepts_the_same_source_at_another_path(delivered, take, tmp_path):
    moved = tmp_path / "moved"
    shutil.copytree(take.parent, moved / "session")
    report = converter.validate(delivered, source=moved / "session" / "episode_0")
    assert report.ok, synth.codes(report)
    assert not [f for t in report.takes for f in t.findings if f.code.startswith("verify.source")]


def test_validate_reports_a_missing_recorded_input_as_an_error(delivered, take):
    (take.parent / "head_camera_extrinsics.json").unlink()
    report = converter.validate(delivered, source=take)
    missing = [f for t in report.takes for f in t.findings if f.code == "verify.input_missing"]
    assert missing and all(f.severity == "error" for f in missing)
    assert any("session:head_camera_extrinsics.json" in f.message for f in missing)
    assert not report.ok


def test_validate_reports_a_changed_recorded_input_as_an_error(delivered, take):
    path = take.parent / "camera_roles.json"
    path.write_text(path.read_text() + "\n")
    report = converter.validate(delivered, source=take)
    changed = [f for t in report.takes for f in t.findings if f.code == "verify.source_changed"]
    assert any("session:camera_roles.json" in f.message and f.severity == "error" for f in changed)
    assert not report.ok


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, -1.0])
def test_validate_reports_malformed_video_bounds_without_raising(copy_of, bad):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = next((copy_of / "shard-0000" / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    table = pq.read_table(path)
    name = next(n for n in table.column_names if n.endswith("/to_timestamp"))
    column = table.column(name)
    table = table.set_column(table.column_names.index(name), name, pa.array([bad] * len(column), type=column.type))
    pq.write_table(table, path)
    report = converter.validate(copy_of)
    assert "verify.video_span" in synth.codes(report)


def test_timestamp_check_flags_a_frame_error_late_in_an_episode():
    want = np.array([0.0, 1.0 / 30.0, 3600.0], dtype=np.float64)
    stored = want.astype(np.float32).astype(np.float64)
    assert verify._timestamps_match(want, stored)
    late = stored.copy()
    late[2] += 1.0 / 30.0
    assert not verify._timestamps_match(want, late)
