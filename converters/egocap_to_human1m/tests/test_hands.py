# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent hand visibility and confidence: geometry follows the glove and the label, never one alone."""

import numpy as np
import pytest
import synth
import yaml

from egocap_to_human1m import convert, video


@pytest.fixture
def no_encoding(monkeypatch):
    """Fail the test if any video is encoded: blocking evidence must be found before the first frame."""

    def refuse(*args, **kwargs):
        raise AssertionError("a video was encoded for a take that should have been blocked")

    monkeypatch.setattr(video, "Encoder", refuse)


def _columns(out_dir):
    data = synth.read_data(out_dir / "shard-0000")
    return {name: synth.column(data, name) for name in data.column_names if "hand" in name}


def test_visible_hand_with_failed_glove_is_zero_geometry_confidence_zero_and_warned(make_take, out_dir, delivery):
    take = make_take(synth.Spec(invalid_hand_side="left", left_mask=1, left_confidence=0.8))
    report = convert(take, out_dir, metadata=delivery)
    assert report.ok
    cols = _columns(out_dir)
    assert not np.any(cols["observation.state.hand_left_cam"])
    assert not np.any(cols["observation.state.hand_left_cam_rotation"])
    assert np.all(cols["left_hand_mask"] == 1)
    assert np.all(cols["left_hand_confidence"] == 0)
    assert np.all(cols["right_hand_confidence"] == pytest.approx(0.9))
    warn = [f for f in report.takes[0].findings if f.code == "hand.tracking_failed"]
    assert [(f.severity, f.detail["side"]) for f in warn] == [("warning", "left_tracking_failed")]
    assert report.takes[0].streams["row_stats"] == {"left_tracking_failed": 12}


def test_offscreen_hand_with_tracked_glove_keeps_geometry_with_mask_zero(make_take, out_dir, delivery):
    take = make_take(synth.Spec(right_mask=0, right_confidence=0.6))
    report = convert(take, out_dir, metadata=delivery)
    assert report.ok
    cols = _columns(out_dir)
    assert np.all(cols["right_hand_mask"] == 0)
    assert np.all(cols["right_hand_confidence"] == pytest.approx(0.6))
    assert np.abs(cols["observation.state.hand_right_cam"]).sum() > 0
    assert not [f for f in report.takes[0].findings if f.code == "hand.tracking_failed"]


@pytest.mark.parametrize("mask", [0, 1])
def test_zero_label_confidence_is_zero_sentinel_with_mask_preserved(make_take, out_dir, delivery, mask):
    take = make_take(synth.Spec(left_mask=mask, left_confidence=0.0))
    report = convert(take, out_dir, metadata=delivery)
    assert report.ok
    cols = _columns(out_dir)
    assert not np.any(cols["observation.state.hand_left_cam"])
    assert not np.any(cols["observation.state.hand_left_cam_rotation"])
    assert np.all(cols["left_hand_mask"] == mask)
    assert np.all(cols["left_hand_confidence"] == 0)
    assert np.abs(cols["observation.state.hand_right_cam"]).sum() > 0
    assert not [f for f in report.takes[0].findings if f.code == "hand.tracking_failed"]


def test_zero_confidence_label_hides_a_partly_valid_glove(make_take, out_dir, delivery):
    take = make_take(synth.Spec(partial_hand_row=5, left_confidence=0.0))
    assert convert(take, out_dir, metadata=delivery).ok


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(synth.Spec(label_skip_rows=(3,)), id="missing_label"),
        pytest.param(synth.Spec(label_time_shift_row=2), id="wrong_capture_time"),
        pytest.param(synth.Spec(label_bad_value=float("nan")), id="confidence_nan"),
    ],
)
def test_bad_labels_block_before_any_video_is_encoded(make_take, out_dir, delivery, no_encoding, spec):
    take = make_take(spec)
    report = convert(take, out_dir, metadata=delivery)
    assert not report.ok
    findings = [f for f in report.takes[0].findings if f.code == "evidence.missing"]
    assert findings and all(f.detail["evidence"] == "hand_visibility_and_confidence" for f in findings)
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []


def test_label_for_a_trimmed_row_is_not_needed(make_take, out_dir, delivery):
    take = make_take(
        synth.Spec(frames=14, track_start_frame=2, track_stop_frames=3, margin_s=0.0, label_skip_rows=(0, 1))
    )
    assert convert(take, out_dir, metadata=delivery).ok


def test_missing_label_file_blocks(make_take, out_dir, delivery, tmp_path, no_encoding):
    take = make_take()
    delivery["hands"]["evidence"] = str(tmp_path / "nope.parquet")
    report = convert(take, out_dir, metadata=delivery)
    assert not report.ok and "evidence.hand_labels" in synth.blocking_codes(report)
    assert not out_dir.exists()


def test_label_file_without_a_column_blocks(make_take, out_dir, delivery, labels_path, no_encoding):
    import pyarrow as pa
    import pyarrow.parquet as pq

    take = make_take()
    table = pq.read_table(labels_path).drop_columns(["right_mask"])
    pq.write_table(pa.Table.from_pylist(table.to_pylist()), labels_path)
    report = convert(take, out_dir, metadata=delivery)
    assert "evidence.hand_labels" in synth.blocking_codes(report)


def test_labels_for_another_episode_block(make_take, out_dir, delivery, no_encoding):
    make_take(synth.Spec(episode_id="other"), session="elsewhere")
    take = make_take(synth.Spec(episode_id="ep-0001", label_skip_rows=tuple(range(12))))
    report = convert(take, out_dir, metadata=delivery)
    assert "evidence.missing" in synth.blocking_codes(report)


def test_jsonl_labels_and_relative_path_resolve_against_the_delivery_file(make_take, out_dir, delivery, tmp_path):
    spec = synth.Spec()
    take = make_take(spec)
    base = tmp_path / "files"
    base.mkdir()
    synth.write_labels(base / "labels.jsonl", synth.label_records(spec), "jsonl")
    delivery["hands"]["evidence"] = "labels.jsonl"
    path = base / "delivery.yaml"
    path.write_text(yaml.safe_dump(delivery))
    report = convert(take, out_dir, metadata=path)
    assert report.ok
    assert report.policy["hand_evidence"] == "labels.jsonl"
    import json

    record = json.loads((out_dir / "delivery.json").read_text())
    assert list(record["external_inputs"]) == [str(base / "labels.jsonl")]


def test_no_confidence_constant_is_accepted_any_more(make_take, out_dir, delivery):
    delivery["hands"]["confidence_when_tracked"] = 1.0
    delivery["hands"].pop("evidence")
    report = convert(make_take(), out_dir, metadata=delivery)
    assert not report.ok and not out_dir.exists()


def _two_takes_one_label_edit(make_take, delivery, labels_path, edit):
    """Two takes of one shard group; ``edit`` changes the label record of row 3 of take "b"."""
    import pyarrow.parquet as pq

    make_take(synth.Spec(episode_id="a"), session="s1")
    make_take(synth.Spec(episode_id="b"), session="s2")
    records = pq.read_table(labels_path).to_pylist()
    (target,) = [r for r in records if r["episode_id"] == "b" and r["frame"] == 3]
    target.update(edit)
    synth.write_labels(labels_path, records)
    delivery["shard"] = {"max_episodes": 2}


def test_one_out_of_range_confidence_publishes_both_takes_once_with_a_writer_warning(
    make_take, out_dir, delivery, labels_path, monkeypatch
):
    from data_quality_toolkit.human1m import writer

    _two_takes_one_label_edit(make_take, delivery, labels_path, {"left_confidence": 1.2})
    opened = []
    real = writer.begin_shard
    monkeypatch.setattr(writer, "begin_shard", lambda *a, **k: opened.append(a[0]) or real(*a, **k))
    report = convert(make_take.archive, out_dir, metadata=delivery)
    assert report.ok and len(opened) == 1
    assert sorted(t.episode_id for t in report.takes if t.output) == ["a", "b"]
    assert any(f.code.startswith("writer.") and f.severity == "warning" for t in report.takes for f in t.findings)
    assert not any(f.blocking for t in report.takes for f in t.findings)


@pytest.mark.parametrize("edit", [{"left_mask": 0.5}, {"left_confidence": float("inf")}])
def test_a_fractional_mask_or_non_finite_confidence_blocks_only_its_own_take(
    make_take, out_dir, delivery, labels_path, edit
):
    _two_takes_one_label_edit(make_take, delivery, labels_path, edit)
    report = convert(make_take.archive, out_dir, metadata=delivery)
    (a,) = [t for t in report.takes if t.episode_id == "a"]
    (b,) = [t for t in report.takes if t.episode_id == "b"]
    assert a.output and not b.output
    assert any(f.code == "evidence.missing" and f.blocking for f in b.findings)
    assert not any(f.blocking for f in a.findings)
    assert "evidence.hand_labels" not in synth.blocking_codes(report)
    ids = [i for s in sorted(out_dir.glob("shard-*")) for i in synth.read_episodes(s).column("episode_id").to_pylist()]
    assert ids == ["a"]


def test_a_label_with_a_bad_key_makes_the_whole_file_unusable_for_every_take(make_take, out_dir, delivery, labels_path):
    _two_takes_one_label_edit(make_take, delivery, labels_path, {"frame": 3.5})
    report = convert(make_take.archive, out_dir, metadata=delivery)
    assert not any(t.output for t in report.takes)
    assert "evidence.hand_labels" in synth.blocking_codes(report)
