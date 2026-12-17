# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The opt-in historical options: each has a passing case and a blocking case."""

import json
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import synth

import egocap_to_human1m as converter

HAND_FIELDS = ("left_hand_mask", "right_hand_mask", "left_hand_confidence", "right_hand_confidence")


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def _why(report):
    return [(f.code, f.message) for t in report.takes for f in t.findings] + [
        (f.code, f.message) for f in report.findings
    ]


def _unavailable(delivery):
    delivery["hands"] = {"evidence": "unavailable"}
    return delivery


# --- hands.evidence: unavailable -------------------------------------------------------------------------------------
def test_unavailable_hand_evidence_delivers_nulls_and_says_so(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12))
    report = _convert(take, out_dir, _unavailable(delivery))
    assert report.ok, _why(report)
    assert "hand.tracking_quality_unknown" in synth.codes(report)
    shard = out_dir / "shard-0000"
    data = synth.read_data(shard)
    for name in HAND_FIELDS:
        assert data.column(name).null_count == data.num_rows
    declared = synth.read_episodes(shard).column("unavailable_fields").to_pylist()
    assert sorted(declared[0]) == sorted(HAND_FIELDS)
    assert converter.validate(out_dir).ok


def test_unavailable_hand_evidence_still_blocks_a_failed_hand_joint(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, partial_hand_row=5))
    report = _convert(take, out_dir, _unavailable(delivery))
    assert not report.ok and not out_dir.exists()  # no confidence exists to carry the failed joint
    assert synth.blocking_codes(report)


def test_a_tampered_null_pattern_is_found_by_validate(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12))
    assert _convert(take, out_dir, _unavailable(delivery)).ok
    path = next((out_dir / "shard-0000" / "data").glob("chunk-*/file-*.parquet"))
    table = pq.read_table(path)
    index = table.schema.get_field_index("left_hand_mask")
    filled = pa.array([1] * table.num_rows, type=table.schema.field(index).type)
    pq.write_table(table.set_column(index, table.schema.field(index), filled), path)
    report = converter.validate(out_dir)
    assert not report.ok and synth.blocking_codes(report)


# --- alignment.missing_view: omit ------------------------------------------------------------------------------------
def test_omit_mode_keeps_matched_exposures_with_their_gap_in_every_view(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, drop_wrist_frame=5))
    delivery["alignment"] = {"missing_view": "omit"}
    report = _convert(take, out_dir, delivery)
    assert report.ok, _why(report)
    assert "align.view_omitted" in synth.codes(report)
    shard = out_dir / "shard-0000"
    data = synth.read_data(shard)
    rows = data.num_rows
    assert 0 < rows < 12
    stamps = synth.column(data, "timestamp")
    steps = np.diff(stamps)
    assert steps.max() > 1.5 * np.median(steps)  # the omitted exposure leaves a gap in the timestamps
    for files in synth.videos(shard).values():
        assert int(synth.ffprobe(files[0])["nb_read_frames"]) == rows  # the same rows in every view
    assert converter.validate(out_dir).ok


def _packet_ticks(path):
    """Integer packet times in the video's own time base, in decode order."""
    run = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=time_base:packet=pts,dts",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    out = json.loads(run.stdout)
    den = int(out["streams"][0]["time_base"].split("/")[1])
    return den, [(int(p["pts"]), int(p["dts"])) for p in out["packets"]]


def _omit_delivery(delivery):
    delivery["alignment"] = {"missing_view": "omit"}
    delivery["overrides"] = {"fps": 30}
    return delivery


def test_omit_mode_presents_every_frame_at_its_row_timestamp_with_gaps_and_jitter(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=30, drop_wrist_frame=(5, 6, 15), ref_jitter_s=0.002))
    report = _convert(take, out_dir, _omit_delivery(delivery))
    assert report.ok, _why(report)
    shard = out_dir / "shard-0000"
    stamps = synth.column(synth.read_data(shard), "timestamp")
    expected = np.rint((stamps - stamps[0]).astype(np.float64) * 90000).astype(np.int64)
    for files in synth.videos(shard).values():
        den, packets = _packet_ticks(files[0])
        assert den == 90000
        ticks = np.array([pts for pts, _ in packets])
        assert np.abs(ticks - ticks[0] - expected).max() <= 2  # float32 row storage, one tick of rounding
        assert all(pts == dts for pts, dts in packets)
    assert converter.validate(out_dir).ok


def test_omit_mode_without_omissions_keeps_measured_jittered_times(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=20, ref_jitter_s=0.002))
    report = _convert(take, out_dir, _omit_delivery(delivery))
    assert report.ok, _why(report)
    assert converter.validate(out_dir).ok


def test_validate_finds_a_video_that_kept_the_constant_rate_timeline(make_take, out_dir, delivery, tmp_path):
    take = make_take(synth.Spec(frames=30, drop_wrist_frame=(5, 15)))
    assert _convert(take, out_dir, _omit_delivery(delivery)).ok
    shard = out_dir / "shard-0000"
    for files in synth.videos(shard).values():
        flat = tmp_path / "flat.mp4"
        subprocess.run(  # same pictures at a constant rate: the old, wrong timeline
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(files[0]), "-vf", "setpts=N/(30*TB)", "-c:v", "libx264",
             "-g", "15", "-bf", "0", "-fps_mode", "passthrough", str(flat)],
            check=True,
        )  # fmt: skip
        flat.replace(files[0])
    assert any(f.code == "verify.video_timing" for f in converter.validate(out_dir).findings)


def test_without_omit_mode_a_missing_view_match_blocks(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, drop_wrist_frame=5))
    report = _convert(take, out_dir, delivery)
    assert not report.ok and "align.view" in synth.blocking_codes(report)
    assert not out_dir.exists()


HAND_GEOMETRY = (
    "observation.state.hand_left_cam",
    "observation.state.hand_left_cam_rotation",
    "observation.state.hand_right_cam",
    "observation.state.hand_right_cam_rotation",
)


def _unavailable_evidence(report):
    return {f.detail["evidence"] for f in report.takes[0].findings if f.code == "evidence.unavailable"}


# --- tracking.validity: legacy_zero_matrix ---------------------------------------------------------------------------
def test_legacy_zero_matrix_validity_converts_a_take_without_recorded_validity(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, legacy_glove=True))
    delivery["tracking"] = {**delivery["tracking"], "validity": "legacy_zero_matrix"}
    report = _convert(take, out_dir, delivery)
    assert report.ok, _why(report)
    assert synth.read_data(out_dir / "shard-0000").num_rows == 12


def test_a_legacy_take_without_the_option_delivers_its_hand_geometry_as_unavailable(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, legacy_glove=True))
    report = _convert(take, out_dir, delivery)
    assert report.ok, _why(report)
    assert "source.legacy_glove" not in synth.codes(report)
    unavailable = {f.detail["evidence"] for f in report.takes[0].findings if f.code == "evidence.unavailable"}
    assert unavailable == {"left_hand_joint_valid", "right_hand_joint_valid"}
    declared = synth.read_episodes(out_dir / "shard-0000").column("unavailable_fields").to_pylist()
    assert declared == [sorted(HAND_GEOMETRY)]


# --- transforms.convention: legacy_umi --------------------------------------------------------------------------------
def test_the_legacy_chain_always_carries_a_geometry_warning(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, legacy_extrinsics=True))
    delivery["transforms"] = {**delivery["transforms"], "convention": "legacy_umi"}
    report = _convert(take, out_dir, delivery)
    assert report.ok, _why(report)
    warned = [f for t in report.takes for f in t.findings if f.code == "hand.geometry_unverified"]
    assert warned and not any(f.blocking for f in warned)


# --- transforms.controller_T_glove: from_session ---------------------------------------------------------------------
LEGACY_FRAME = {"z_deg": {"left": 90, "right": -90}, "flip_deg": [0, 180, 0]}


def _from_session(delivery, frame=LEGACY_FRAME):
    transforms = {**delivery["transforms"], "convention": "legacy_umi", "controller_T_glove": "from_session"}
    if frame is not None:
        transforms["legacy_joint_frame"] = frame
    delivery["transforms"] = transforms
    return delivery


def test_controller_T_glove_from_session_reads_the_recorded_wrist_offsets(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, legacy_extrinsics=True, legacy_wrist_offsets=True))
    report = _convert(take, out_dir, _from_session(delivery))
    assert report.ok, _why(report)
    assert "hand.geometry_unverified" in synth.codes(report)


def test_controller_T_glove_from_session_without_the_stated_joint_frame_is_unavailable(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, legacy_extrinsics=True, legacy_wrist_offsets=True))
    report = _convert(take, out_dir, _from_session(delivery, frame=None))
    assert report.ok, _why(report)
    assert _unavailable_evidence(report) == {"controller_to_glove_offsets"}


def test_controller_T_glove_from_session_without_the_offsets_file_is_unavailable(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, legacy_extrinsics=True))
    report = _convert(take, out_dir, _from_session(delivery))
    assert report.ok, _why(report)
    assert _unavailable_evidence(report) == {"controller_to_glove_offsets"}


# --- clock.latency: click_reference ----------------------------------------------------------------------------------
RECORDED = {"head_camera": 0.0, "left_cam": 0.0, "pico_controller": 0.0, "manus_glove": 0.0}


def test_click_reference_timebase_converts_with_recorded_latencies(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, attrs={"latency": RECORDED}))
    delivery["clock"] = {**delivery["clock"], "latency": "click_reference"}
    report = _convert(take, out_dir, delivery)
    assert report.ok, _why(report)
    record = json.loads((out_dir / "delivery.json").read_text())
    assert record["delivery_metadata"]["delivery"]  # the delivery is recorded with its policy
    assert synth.read_data(out_dir / "shard-0000").num_rows == 12


def test_click_reference_timebase_blocks_when_no_latency_was_recorded(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12))
    delivery["clock"] = {**delivery["clock"], "latency": "click_reference"}
    report = _convert(take, out_dir, delivery)
    assert not report.ok and synth.blocking_codes(report)
    assert not out_dir.exists()


# --- mock data ---------------------------------------------------------------------------------------------------
def test_a_take_recorded_with_mock_data_marks_its_shard_and_warns(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, synthetic_capture=True))
    report = _convert(take, out_dir, delivery)
    assert report.ok, _why(report)
    assert "source.mock_data" in synth.codes(report)
    info = json.loads((out_dir / "shard-0000" / "meta" / "info.json").read_text())
    assert info["isaac_capture_extensions"]["recorded_with_mock_data"] is True


def test_a_take_without_mock_data_leaves_no_mark(make_take, out_dir, delivery):
    assert _convert(make_take(synth.Spec(frames=12)), out_dir, delivery).ok
    info = json.loads((out_dir / "shard-0000" / "meta" / "info.json").read_text())
    assert "isaac_capture_extensions" not in info


# --- version and extension entries of info.json --------------------------------------------------------------
def _edit_info(out_dir, mutate):
    path = out_dir / "shard-0000" / "meta" / "info.json"
    info = json.loads(path.read_text())
    mutate(info)
    path.write_text(json.dumps(info))


def _codes_after_edit(make_take, out_dir, delivery, mutate):
    assert _convert(make_take(synth.Spec(frames=12)), out_dir, delivery).ok
    _edit_info(out_dir, mutate)
    return {f.code for f in converter.validate(out_dir).findings}


def test_validate_accepts_an_explicit_false_mock_entry_and_unknown_extension_keys(make_take, out_dir, delivery):
    def mutate(info):
        info["isaac_capture_extensions"] = {"recorded_with_mock_data": False, "future_key": {"a": 1}}

    codes = _codes_after_edit(make_take, out_dir, delivery, mutate)
    assert not {"verify.availability", "verify.version"} & codes


def test_validate_refuses_a_non_boolean_mock_entry(make_take, out_dir, delivery):
    def mutate(info):
        info["isaac_capture_extensions"] = {"recorded_with_mock_data": "true"}

    assert "verify.availability" in _codes_after_edit(make_take, out_dir, delivery, mutate)


def test_validate_refuses_a_data_format_outside_the_supported_range(make_take, out_dir, delivery):
    codes = _codes_after_edit(make_take, out_dir, delivery, lambda info: info.update(data_format_version="v1.8.0"))
    assert "verify.version" in codes


def _edit_record(out_dir, mutate):
    path = out_dir / "delivery.json"
    record = json.loads(path.read_text())
    mutate(record)
    path.write_text(json.dumps(record))


def test_the_delivery_record_carries_a_kind_and_version_and_validates(make_take, out_dir, delivery):
    assert _convert(make_take(synth.Spec(frames=12)), out_dir, delivery).ok
    record = json.loads((out_dir / "delivery.json").read_text())
    assert (record["record_kind"], record["schema_version"]) == ("converter_delivery", 1)
    assert converter.validate(out_dir).ok


def test_a_legacy_unversioned_record_is_still_read(make_take, out_dir, delivery):
    assert _convert(make_take(synth.Spec(frames=12)), out_dir, delivery).ok
    _edit_record(out_dir, lambda r: (r.pop("record_kind"), r.pop("schema_version")))
    assert converter.validate(out_dir).ok


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("schema_version"),
        lambda r: r.pop("record_kind"),
        lambda r: r.update(record_kind="take_ledger"),
        lambda r: r.update(schema_version=2),
        lambda r: r.update(schema_version=True),
    ],
)
def test_a_partial_wrong_kind_or_unsupported_record_is_refused(make_take, out_dir, delivery, mutate):
    assert _convert(make_take(synth.Spec(frames=12)), out_dir, delivery).ok
    _edit_record(out_dir, mutate)
    assert "verify.record" in {f.code for f in converter.validate(out_dir).findings}


@pytest.mark.parametrize("shift", [0.0, 100.0])
def test_validate_rejects_an_omit_video_whose_episode_end_is_not_its_last_frames_end(
    make_take, out_dir, delivery, shift
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    take = make_take(synth.Spec(frames=20, drop_wrist_frame=(5,)))
    assert _convert(take, out_dir, _omit_delivery(delivery)).ok
    assert converter.validate(out_dir).ok
    path = next((out_dir / "shard-0000" / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    table = pq.read_table(path)
    name = next(n for n in table.column_names if n.endswith("/to_timestamp"))
    column = table.column(name).to_pylist()
    # An end at the last frame's own time (one frame short), or far past it, is not the exclusive end.
    moved = [value - 1 / 30 if shift == 0.0 else value + shift for value in column]
    table = table.set_column(table.column_names.index(name), name, pa.array(moved, type=table.column(name).type))
    pq.write_table(table, path)
    assert any(f.code == "verify.video_timing" for f in converter.validate(out_dir).findings)


def test_the_delivery_record_summarizes_validation_by_code(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, synthetic_capture=True))
    assert _convert(take, out_dir, delivery).ok
    summary = json.loads((out_dir / "delivery.json").read_text())["validation"]
    assert summary["blocking"] == 0
    assert summary["codes"]["source.mock_data"]["count"] == 1
    assert summary["codes"]["source.mock_data"]["severities"] == ["warning"]
