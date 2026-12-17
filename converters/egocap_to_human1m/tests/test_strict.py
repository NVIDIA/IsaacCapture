# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unsupported or malformed inputs are findings, never exceptions: legacy gloves, missing arrays, labels, bindings."""

import json
import shutil
import stat

import pytest
import synth
import yaml

import egocap_to_human1m as converter


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def _blocked(report, out_dir, *codes):
    assert not report.ok
    assert set(codes) <= synth.blocking_codes(report), synth.codes(report)
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []


_GEOMETRY = (
    "observation.state.hand_left_cam",
    "observation.state.hand_left_cam_rotation",
    "observation.state.hand_right_cam",
    "observation.state.hand_right_cam_rotation",
)


def _writable(path):
    synth.set_writable(path)


# --- legacy gloves and missing arrays --------------------------------------------------------------------------------


def test_legacy_glove_is_reported_by_inspect_as_unavailable_evidence(make_take, delivery):
    take = make_take(synth.Spec(legacy_glove=True))
    report = converter.inspect(take, metadata=delivery)
    found = [f for f in report.takes[0].findings if f.code == "evidence.unavailable"]
    assert {f.detail["evidence"] for f in found} == {"left_hand_joint_valid", "right_hand_joint_valid"}
    assert {f.severity for f in found} == {"warning"}
    assert "source.legacy_glove" not in synth.codes(report)
    assert report.ok, synth.blocking_codes(report)


def test_legacy_glove_converts_with_the_hand_geometry_unavailable(make_take, out_dir, delivery):
    take = make_take(synth.Spec(legacy_glove=True))
    report = _convert(take, out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    declared = synth.read_episodes(out_dir / "shard-0000").column("unavailable_fields").to_pylist()
    assert declared == [sorted(_GEOMETRY)]


def test_legacy_glove_converts_even_when_every_hand_label_is_zero(make_take, out_dir, delivery):
    take = make_take(synth.Spec(legacy_glove=True, left_confidence=0.0, right_confidence=0.0))
    assert _convert(take, out_dir, delivery).ok


def test_validate_with_a_legacy_source_reports_the_unavailable_inputs(delivered, take):
    _writable(take.parent)
    for side in ("left", "right"):
        shutil.rmtree(take / "manus_glove" / f"{side}_hand_joint_valid")
    report = converter.validate(delivered, source=take)
    assert not report.ok  # the delivery holds geometry the source can no longer deliver
    assert "verify.availability" in synth.blocking_codes(report)


@pytest.fixture
def delivered(take, out_dir, delivery):
    assert converter.convert(take, out_dir, metadata=delivery).ok
    return out_dir


ARRAYS = [
    ("pico_controller", "capture_time"),
    ("pico_controller", "head_pose"),
    ("pico_controller", "left_pose"),
    ("pico_controller", "right_pose"),
    ("manus_glove", "capture_time"),
    ("manus_glove", "left_hand_pose"),
    ("manus_glove", "right_hand_pose"),
    ("head_camera", "capture_time"),
    ("left_cam", "capture_time"),
]


@pytest.mark.parametrize(("source", "array"), ARRAYS)
def test_missing_native_array_is_a_finding_for_inspect_and_convert(make_take, out_dir, delivery, source, array):
    take = make_take(synth.Spec(drop_arrays=((source, array),)))
    inspected = converter.inspect(take, metadata=delivery)
    assert "source.array_missing" in synth.blocking_codes(inspected)
    finding = next(f for f in inspected.takes[0].findings if f.code == "source.array_missing")
    assert finding.detail == {"source": source, "array": array}
    _blocked(_convert(take, out_dir, delivery), out_dir, "source.array_missing")


@pytest.mark.parametrize(("source", "array"), [ARRAYS[1], ARRAYS[5], ARRAYS[8]])
def test_validate_with_a_source_missing_an_array_returns_findings(delivered, take, source, array):
    _writable(take.parent)
    shutil.rmtree(take / source / array)
    report = converter.validate(delivered, source=take)
    assert not report.ok
    assert "source.array_missing" in synth.blocking_codes(report)


# --- hand label files ------------------------------------------------------------------------------------------------


def _jsonl(path, records, raw=None):
    path.write_text(raw if raw is not None else "".join(json.dumps(r) + "\n" for r in records))
    return path


def _bad(**change):
    return change


MALFORMED = {
    "nan_time": _bad(capture_time=float("nan")),
    "inf_time": _bad(capture_time=float("inf")),
    "string_time": _bad(capture_time="1000.0"),
    "fractional_frame": _bad(frame=3.5),
    "boolean_frame": _bad(frame=True),
    "string_frame": _bad(frame="3"),
    "mask_two": _bad(left_mask=2),
    "boolean_mask": _bad(left_mask=True),
    "null_mask": _bad(right_mask=None),
    "string_confidence": _bad(left_confidence="0.5"),
    "boolean_confidence": _bad(right_confidence=True),
    "inf_confidence": _bad(left_confidence=float("inf")),
    "empty_episode": _bad(episode_id=""),
    "numeric_episode": _bad(episode_id=7),
}


@pytest.mark.parametrize("kind", MALFORMED)
@pytest.mark.parametrize("operation", ["inspect", "convert"])
def test_malformed_label_record_is_a_finding(make_take, out_dir, delivery, tmp_path, kind, operation):
    spec = synth.Spec()
    take = make_take(spec)
    records = synth.label_records(spec)
    records[4] = {**records[4], **MALFORMED[kind]}
    delivery["hands"]["evidence"] = str(_jsonl(tmp_path / "bad.jsonl", records))
    if operation == "inspect":
        report = converter.inspect(take, metadata=delivery)
        assert "evidence.hand_labels" in synth.blocking_codes(report)
    else:
        _blocked(_convert(take, out_dir, delivery), out_dir, "evidence.hand_labels")


@pytest.mark.parametrize("raw", ["5\n", "[1, 2]\n", '"text"\n', "null\n", "{not json}\n"])
def test_labels_that_are_not_objects_are_a_finding(make_take, out_dir, delivery, tmp_path, raw):
    take = make_take()
    delivery["hands"]["evidence"] = str(_jsonl(tmp_path / "rows.jsonl", [], raw))
    _blocked(_convert(take, out_dir, delivery), out_dir, "evidence.hand_labels")


def test_a_non_object_row_after_valid_rows_is_a_finding(make_take, out_dir, delivery, tmp_path):
    spec = synth.Spec()
    take = make_take(spec)
    lines = [json.dumps(r) for r in synth.label_records(spec)] + ["7"]
    delivery["hands"]["evidence"] = str(_jsonl(tmp_path / "rows.jsonl", [], "\n".join(lines) + "\n"))
    _blocked(_convert(take, out_dir, delivery), out_dir, "evidence.hand_labels")


def test_parquet_labels_with_nan_time_or_bad_mask_are_findings(make_take, out_dir, delivery, labels_path):
    spec = synth.Spec()
    take = make_take(spec)
    records = synth.label_records(spec)
    records[2]["capture_time"] = float("nan")
    synth.write_labels(labels_path, records)
    _blocked(_convert(take, out_dir, delivery), out_dir, "evidence.hand_labels")
    records = synth.label_records(spec)
    records[2]["right_mask"] = 2
    synth.write_labels(labels_path, records)
    _blocked(_convert(take, out_dir, delivery), out_dir, "evidence.hand_labels")


def test_integral_float_frame_keys_are_accepted(make_take, out_dir, delivery, tmp_path):
    spec = synth.Spec()
    take = make_take(spec)
    records = [{**r, "frame": float(r["frame"])} for r in synth.label_records(spec)]
    delivery["hands"]["evidence"] = str(_jsonl(tmp_path / "ok.jsonl", records))
    assert _convert(take, out_dir, delivery).ok


def test_validate_with_source_reports_unreadable_labels_as_findings(delivered, take, labels_path):
    labels_path.write_text("not parquet")
    report = converter.validate(delivered, source=take)
    assert not report.ok
    assert {"evidence.hand_labels"} & synth.blocking_codes(report)


# --- camera bindings, reference and view IDs -------------------------------------------------------------------------


def test_swapped_prefixed_views_are_a_binding_problem(make_take, out_dir, delivery):
    delivery["cameras"]["views"] = {
        "head_camera": "observation.images.wrist_left",
        "left_cam": "observation.images.main",
    }
    report = _convert(make_take(), out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert [f for f in report.takes[0].findings if "binding" in f.message]


@pytest.mark.parametrize(
    "views",
    [
        {"head_camera": "main", "left_cam": "left_wrist"},
        {"head_camera": "observation.images.ego", "left_cam": "wrist_left"},
    ],
)
def test_a_role_must_use_its_required_view_id(make_take, out_dir, delivery, views):
    delivery["cameras"]["views"] = views
    _blocked(_convert(make_take(), out_dir, delivery), out_dir, "evidence.missing")


def test_prefixed_and_bare_view_ids_are_the_same_view(make_take, out_dir, delivery):
    delivery["cameras"]["views"] = {"head_camera": "observation.images.main", "left_cam": "wrist_left"}
    assert _convert(make_take(), out_dir, delivery).ok
    assert set(synth.videos(out_dir / "shard-0000")) == {"observation.images.main", "observation.images.wrist_left"}


def test_reference_must_be_the_sessions_ego_camera(make_take, out_dir, delivery):
    delivery["cameras"]["reference"] = "left_cam"
    report = _convert(make_take(), out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert any("ego camera" in f.message for f in report.takes[0].findings)


def test_reference_may_be_chosen_when_the_session_names_no_roles(make_take, out_dir, delivery):
    take = make_take(synth.Spec(roles=False))
    delivery["cameras"]["reference"] = "head_camera"
    assert _convert(take, out_dir, delivery).ok


# --- distortion lengths ----------------------------------------------------------------------------------------------

NAMES = ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4", "tau_x", "tau_y"]


@pytest.mark.parametrize(("model", "count"), [("pinhole", 8), ("pinhole", 12), ("pinhole", 14), ("fisheye", 4)])
def test_supported_distortion_lengths_are_kept(make_take, out_dir, delivery, model, count):
    coeffs = tuple(0.001 * (n + 1) for n in range(count))
    assert _convert(make_take(synth.Spec(model=model, dist_coeffs=coeffs)), out_dir, delivery).ok
    row = synth.read_episodes(out_dir / "shard-0000").to_pylist()[0]
    names = NAMES[:count] if model == "pinhole" else ["k1", "k2", "k3", "k4"]
    assert row["camera_intrinsics_parameter_names/main"] == ["fx", "fy", "cx", "cy", *names]
    assert row["camera_intrinsics/main"][4:] == pytest.approx(coeffs)


@pytest.mark.parametrize(
    ("model", "count"),
    [("pinhole", 1), ("pinhole", 3), ("pinhole", 6), ("pinhole", 13), ("pinhole", 15), ("fisheye", 5)],
)
def test_unsupported_distortion_length_is_invalid(make_take, out_dir, delivery, model, count):
    take = make_take(synth.Spec(model=model, dist_coeffs=(0.01,) * count))
    report = _convert(take, out_dir, delivery)
    _blocked(report, out_dir, "calibration.invalid")
    assert f"{count} coefficients" in next(
        f.message for f in report.takes[0].findings if f.code == "calibration.invalid"
    )


def test_non_finite_distortion_is_invalid(make_take, out_dir, delivery):
    take = make_take(synth.Spec(dist_coeffs=(0.1, 0.0, 0.0, 0.0, float("nan"))))
    _blocked(_convert(take, out_dir, delivery), out_dir, "calibration.invalid")


def test_takes_with_different_distortion_lengths_use_separate_shards(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="five", dist_coeffs=(0.0,) * 5), session="s1")
    make_take(synth.Spec(episode_id="eight", dist_coeffs=(0.0,) * 8), session="s2")
    make_take(synth.Spec(episode_id="eight-b", dist_coeffs=(0.0,) * 8), session="s3")
    report = _convert(make_take.archive, out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    assert sorted(p.name for p in out_dir.glob("shard-*")) == ["shard-0000", "shard-0001"]
    totals = [synth.read_info(out_dir / n)["total_episodes"] for n in ("shard-0000", "shard-0001")]
    assert sorted(totals) == [1, 2]


def test_declared_calibration_shape_difference_splits_shards(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="a"), session="s1")
    make_take(synth.Spec(episode_id="b", intrinsics=False), session="s2")  # null calibration is another declaration
    report = _convert(make_take.archive, out_dir, delivery)
    assert report.ok
    assert len(list(out_dir.glob("shard-*"))) == 2


# --- packaging metadata the tests rely on ---------------------------------------------------------------------------


def test_readme_documents_only_codes_the_package_emits():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    source = "".join(p.read_text() for p in (root / "egocap_to_human1m").glob("*.py"))
    prefixes = ("source", "hand", "verify", "timing", "continuity", "align", "evidence", "calibration", "subtask")
    documented = {token for token in re.findall(r"`([a-z_]+\.[a-z_]+)`", readme) if token.split(".")[0] in prefixes}
    assert {"source.unsupported_format", "verify.content_unverified"} <= documented
    assert [c for c in sorted(documented) if f'"{c}"' not in source] == []


def test_labels_yaml_round_trip_is_not_needed_for_inline_mappings(make_take, out_dir, delivery):
    path = out_dir.parent / "delivery.yaml"
    path.write_text(yaml.safe_dump(delivery))
    assert stat.S_ISREG(path.stat().st_mode)
    assert _convert(make_take(), out_dir, path).ok
