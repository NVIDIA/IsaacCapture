# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source drift under validate, array shapes, malformed session intrinsics, partial hands, delivery camera roles."""

import shutil

import numpy as np
import pytest
import synth
import zarr

import egocap_to_human1m as converter


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def _blocked(report, out_dir, *codes):
    assert not report.ok
    assert set(codes) <= synth.blocking_codes(report), synth.codes(report)
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []


@pytest.fixture
def delivered(take, out_dir, delivery):
    assert converter.convert(take, out_dir, metadata=delivery).ok
    return out_dir


# --- source changed after the delivery was prepared ---------------------------------------------------------------


def _edit(take, source, name, change):
    synth.set_writable(take.parent)
    array = zarr.open_group(str(take), mode="r+")[source][name]
    values = array[...]
    change(values)
    array[...] = values


def test_validate_reports_a_source_whose_glove_became_partly_valid(delivered, take):
    _edit(take, "manus_glove", "left_hand_joint_valid", lambda v: v.__setitem__((slice(None), 8), False))
    report = converter.validate(delivered, source=take)
    assert "verify.source_evidence" in synth.blocking_codes(report)


def test_validate_reports_a_source_whose_head_pose_became_identity(delivered, take):
    _edit(take, "pico_controller", "head_pose", lambda v: v.__setitem__(slice(None), np.eye(4)))
    report = converter.validate(delivered, source=take)
    assert "verify.source_evidence" in synth.blocking_codes(report)
    finding = next(f for f in report.findings if f.code == "verify.source_evidence")
    assert "head_pose" in finding.message and finding.detail["shard"] == "shard-0000"


def test_validate_with_a_changed_source_does_not_raise_for_either_edit(delivered, take):
    _edit(take, "manus_glove", "right_hand_joint_valid", lambda v: v.__setitem__((slice(None), 3), False))
    _edit(take, "pico_controller", "left_pose", lambda v: v.__setitem__(slice(None), np.eye(4)))
    assert not converter.validate(delivered, source=take).ok


# --- array shapes ---------------------------------------------------------------------------------------------------

SHAPES = {
    "pose_3x4": ("pico_controller", "head_pose", lambda m: (m, 3, 4)),
    "pose_flat": ("pico_controller", "left_pose", lambda m: (m, 16)),
    "pose_rows": ("pico_controller", "right_pose", lambda m: (m - 1, 4, 4)),
    "hand_21_joints": ("manus_glove", "left_hand_pose", lambda m: (m, 21, 4, 4)),
    "hand_pose_3d": ("manus_glove", "right_hand_pose", lambda m: (m, 25, 4)),
    "valid_24": ("manus_glove", "left_hand_joint_valid", lambda m: (m, 24)),
    "valid_rows": ("manus_glove", "right_hand_joint_valid", lambda m: (m + 2, 25)),
}


def _reshape(take, source, name, shape_of):
    synth.set_writable(take.parent)
    group = zarr.open_group(str(take), mode="r+")[source]
    rows = group["capture_time"].shape[0]
    old = group[name]
    shape = shape_of(rows)
    group.create_array(name, data=np.ones(shape, dtype=old.dtype), overwrite=True)
    return shape


@pytest.mark.parametrize("case", SHAPES)
def test_malformed_array_shape_is_a_finding(make_take, out_dir, delivery, case):
    source, array, shape_of = SHAPES[case]
    take = make_take()
    shape = _reshape(take, source, array, shape_of)
    inspected = converter.inspect(take, metadata=delivery)
    found = [f for f in inspected.takes[0].findings if f.code == "source.array_shape"]
    assert [f.detail for f in found] == [{"source": source, "array": array}]
    assert str(shape) in found[0].message
    _blocked(_convert(take, out_dir, delivery), out_dir, "source.array_shape")


def test_validate_with_a_malformed_source_shape_returns_findings(delivered, take):
    _reshape(take, *SHAPES["pose_3x4"][:2], SHAPES["pose_3x4"][2])
    report = converter.validate(delivered, source=take)
    assert not report.ok and "source.array_shape" in synth.blocking_codes(report)


def test_correct_shapes_have_no_shape_finding(take, delivery):
    assert "source.array_shape" not in synth.codes(converter.inspect(take, metadata=delivery))


# --- malformed session intrinsics -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(synth.Spec(dist_coeffs=["a", "b", "c", "d", "e"]), id="non_numeric_coefficients"),
        pytest.param(synth.Spec(dist_coeffs=[[1, 2], [3]]), id="ragged_coefficients"),
        pytest.param(synth.Spec(dist_coeffs="0.1,0.2"), id="string_coefficients"),
        pytest.param(synth.Spec(model=["pinhole"]), id="list_model"),
        pytest.param(synth.Spec(model={"name": "pinhole"}), id="object_model"),
        pytest.param(synth.Spec(model=5), id="numeric_model"),
        pytest.param(synth.Spec(model=None), id="null_model"),
        pytest.param(synth.Spec(intrinsics_size=["64", "48"]), id="size_strings"),
        pytest.param(synth.Spec(intrinsics_size=[0, 48]), id="size_zero"),
        pytest.param(synth.Spec(intrinsics_size=[-64, 48]), id="size_negative"),
        pytest.param(synth.Spec(intrinsics_size=[True, 48]), id="size_boolean"),
        pytest.param(synth.Spec(intrinsics_size=[64.5, 48]), id="size_fractional"),
        pytest.param(synth.Spec(intrinsics_size=[64]), id="size_one_value"),
        pytest.param(synth.Spec(intrinsics_size="64x48"), id="size_string"),
        pytest.param(synth.Spec(intrinsics_size={"w": 64}), id="size_object"),
    ],
)
def test_malformed_session_intrinsics_are_findings_not_exceptions(make_take, out_dir, delivery, spec):
    take = make_take(spec)
    inspected = converter.inspect(take, metadata=delivery)
    assert "calibration.invalid" in synth.blocking_codes(inspected)
    _blocked(_convert(take, out_dir, delivery), out_dir, "calibration.invalid")


def test_integer_valued_float_size_is_not_a_positive_integer_size(make_take, delivery):
    take = make_take(synth.Spec(intrinsics_size=[64.0, 48.0]))
    assert "calibration.invalid" in synth.blocking_codes(converter.inspect(take, metadata=delivery))


# --- hands at interpolation endpoints -------------------------------------------------------------------------------
# With a quarter-period phase every exposure k sits between samples 2k+11 and 2k+12.

PHASE = 1 / 240


def test_valid_joints_at_one_endpoint_only_is_a_partial_hand_and_blocks(make_take, out_dir, delivery):
    take = make_take(synth.Spec(track_phase=PHASE, invalid_samples=(("left", 20, 20, None),)))
    report = _convert(take, out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    finding = next(f for f in report.takes[0].findings if f.code == "evidence.missing")
    assert finding.detail["evidence"] == "left_hand_joints" and "row 4" in finding.message


def test_one_joint_lost_at_one_endpoint_is_partial(make_take, out_dir, delivery):
    take = make_take(synth.Spec(track_phase=PHASE, invalid_samples=(("right", 19, 19, (8,)),)))
    _blocked(_convert(take, out_dir, delivery), out_dir, "evidence.missing")


def test_no_valid_joint_at_either_endpoint_is_total_loss_for_that_row_only(make_take, out_dir, delivery):
    take = make_take(synth.Spec(track_phase=PHASE, invalid_samples=(("left", 19, 20, None),)))
    report = _convert(take, out_dir, delivery)
    assert report.ok
    assert report.takes[0].streams["row_stats"] == {"left_tracking_failed": 1}
    data = synth.read_data(out_dir / "shard-0000")
    confidence = synth.column(data, "left_hand_confidence")
    assert confidence[4] == 0 and np.all(np.delete(confidence, 4) == pytest.approx(0.9))
    geometry = synth.column(data, "observation.state.hand_left_cam").reshape(12, -1)
    assert not geometry[4].any() and geometry[3].any()
    assert synth.column(data, "left_hand_mask")[4] == 1


def test_zero_label_confidence_hides_a_partial_endpoint(make_take, out_dir, delivery):
    spec = synth.Spec(track_phase=PHASE, invalid_samples=(("left", 20, 20, None),), left_confidence=0.0)
    report = _convert(make_take(spec), out_dir, delivery)
    assert report.ok


def test_both_endpoints_fully_valid_still_deliver_geometry(make_take, out_dir, delivery):
    report = _convert(make_take(synth.Spec(track_phase=PHASE)), out_dir, delivery)
    assert report.ok and "row_stats" in report.takes[0].streams
    assert report.takes[0].streams["row_stats"] == {}


# --- delivery camera roles ------------------------------------------------------------------------------------------

ROLES = {"head_camera": "ego", "left_cam": "wrist_left"}


def test_delivery_roles_stand_in_for_a_session_without_roles(make_take, out_dir, delivery):
    take = make_take(synth.Spec(roles=False))
    delivery["cameras"]["roles"] = dict(ROLES)
    report = _convert(take, out_dir, delivery)
    assert report.ok
    assert "backfill.calibration" not in synth.codes(report)  # intrinsics files were found through the roles
    row = synth.read_episodes(out_dir / "shard-0000").to_pylist()[0]
    assert row["camera_intrinsics/main"][:4] == [50.0, 51.0, 32.0, 24.0]
    assert row["camera_intrinsics/wrist_left"][:4] == [50.0, 51.0, 40.0, 30.0]


def test_without_any_roles_the_intrinsics_are_not_found(make_take, out_dir, delivery):
    take = make_take(synth.Spec(roles=False))
    report = _convert(take, out_dir, delivery)
    assert report.ok
    warned = [f for f in report.takes[0].findings if f.code == "backfill.calibration"]
    assert len(warned) == 2


def test_delivery_roles_enforce_the_view_binding(make_take, out_dir, delivery):
    delivery["cameras"]["roles"] = dict(ROLES)
    delivery["cameras"]["views"] = {"head_camera": "wrist_left", "left_cam": "main"}
    report = _convert(make_take(synth.Spec(roles=False)), out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert any("binding" in f.message for f in report.takes[0].findings)


def _messages(report):
    return " ".join(f.message for f in report.takes[0].findings)


def test_recorded_roles_are_authoritative_over_a_conflicting_delivery_mapping(make_take, out_dir, delivery):
    # Views and reference are swapped consistently with the delivery mapping, yet the session records the opposite.
    delivery["cameras"]["roles"] = {"head_camera": "wrist_left", "left_cam": "ego"}
    delivery["cameras"]["views"] = {"head_camera": "wrist_left", "left_cam": "main"}
    delivery["cameras"]["reference"] = "left_cam"
    report = _convert(make_take(), out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert "cameras.roles" in _messages(report) and "recorded" in _messages(report)


def test_a_partial_delivery_mapping_keeps_recorded_bindings_and_calibration(make_take, out_dir, delivery):
    take = make_take(synth.Spec(role_map={"ego": "head_camera"}))  # the wrist camera's role is not recorded
    delivery["cameras"]["roles"] = {"left_cam": "wrist_left"}
    report = _convert(take, out_dir, delivery)
    assert report.ok, _messages(report)
    assert "backfill.calibration" not in synth.codes(report)
    row = synth.read_episodes(out_dir / "shard-0000").to_pylist()[0]
    assert row["camera_intrinsics/main"][:4] == [50.0, 51.0, 32.0, 24.0]
    assert row["camera_intrinsics/wrist_left"][:4] == [50.0, 51.0, 40.0, 30.0]


def test_a_delivery_mapping_repeating_the_record_is_accepted(make_take, out_dir, delivery):
    delivery["cameras"]["roles"] = dict(ROLES)
    assert _convert(make_take(), out_dir, delivery).ok


def test_a_delivery_role_for_a_recorded_role_on_another_camera_is_a_problem(make_take, out_dir, delivery):
    delivery["cameras"]["roles"] = {"left_cam": "ego"}  # the session records ego on head_camera
    report = _convert(make_take(), out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert "cameras.roles" in _messages(report)


@pytest.mark.parametrize("roles", [False, True])
def test_an_unsupported_role_name_is_a_problem_not_an_exception(make_take, out_dir, delivery, roles):
    take = make_take(synth.Spec(roles=roles))
    delivery["cameras"]["roles"] = {"left_cam": "wrist_middle"}
    report = _convert(take, out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert "unsupported role" in _messages(report)
    assert "unsupported role" in " ".join(
        f.message for f in converter.inspect(take, metadata=delivery).takes[0].findings
    )


def test_one_camera_bound_to_two_roles_is_a_problem(make_take, out_dir, delivery):
    take = make_take(synth.Spec(role_map={"ego": "head_camera", "wrist_left": "head_camera"}))
    report = _convert(take, out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert "two roles" in _messages(report)


def test_a_delivery_mapping_cannot_move_a_recorded_camera_to_another_role(make_take, out_dir, delivery):
    delivery["cameras"]["roles"] = {"head_camera": "wrist_right"}
    report = _convert(make_take(), out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert "recorded as another role" in _messages(report)


def test_session_roles_are_the_fallback_without_delivery_roles(make_take, out_dir, delivery):
    assert "roles" not in delivery["cameras"]
    assert _convert(make_take(), out_dir, delivery).ok


def test_delivery_roles_may_name_a_role_without_a_view_rule(make_take, out_dir, delivery):
    delivery["cameras"]["roles"] = {"left_cam": "wrist_left"}  # the reference still comes from the delivery file
    take = make_take(synth.Spec(roles=False))
    report = _convert(take, out_dir, delivery)
    assert report.ok, [(f.code, f.message) for f in report.takes[0].findings]
    shutil.rmtree(out_dir)


# --- capture_time shape, per-episode source drift --------------------------------------------------------------------


@pytest.mark.parametrize("source", ["head_camera", "left_cam", "pico_controller", "manus_glove"])
@pytest.mark.parametrize("shape", [(12, 1), (2, 6), ()])
def test_capture_time_that_is_not_one_dimensional_is_a_shape_finding(make_take, out_dir, delivery, source, shape):
    take = make_take()
    synth.set_writable(take.parent)
    group = zarr.open_group(str(take), mode="r+")[source]
    rows = group["capture_time"].shape[0]
    data = np.arange(max(1, int(np.prod(shape)) if shape else 1), dtype=np.float64)
    data = data.reshape(shape) if shape else data[0]
    del rows
    group.create_array("capture_time", data=data, overwrite=True)
    inspected = converter.inspect(take, metadata=delivery)
    found = [f for f in inspected.takes[0].findings if f.code == "source.array_shape"]
    assert any(f.detail == {"source": source, "array": "capture_time"} for f in found), synth.codes(inspected)
    _blocked(_convert(take, out_dir, delivery), out_dir, "source.array_shape")


def test_validate_with_a_two_dimensional_capture_time_returns_findings(delivered, take):
    synth.set_writable(take.parent)
    group = zarr.open_group(str(take), mode="r+")["pico_controller"]
    group.create_array("capture_time", data=np.zeros((5, 2)), overwrite=True)
    assert "source.array_shape" in synth.blocking_codes(converter.validate(delivered, source=take))


def test_source_change_in_the_second_episode_names_that_episode(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="first"), session="s1")
    second = make_take(synth.Spec(episode_id="second"), session="s2")
    assert _convert(make_take.archive, out_dir, delivery).ok
    assert len(list(out_dir.glob("shard-*"))) == 1
    _edit(second, "manus_glove", "left_hand_joint_valid", lambda v: v.__setitem__((slice(None), 8), False))
    report = converter.validate(out_dir, source=make_take.archive)
    found = [f for f in report.findings if f.code == "verify.source_evidence"]
    assert found and all(f.detail["episode"] == 1 for f in found), [f.detail for f in found]
    assert "second" in found[0].message or found[0].detail["episode"] == 1


def test_source_change_in_the_first_episode_names_the_first(make_take, out_dir, delivery):
    first = make_take(synth.Spec(episode_id="first"), session="s1")
    make_take(synth.Spec(episode_id="second"), session="s2")
    assert _convert(make_take.archive, out_dir, delivery).ok
    _edit(first, "pico_controller", "head_pose", lambda v: v.__setitem__(slice(None), np.eye(4)))
    report = converter.validate(out_dir, source=make_take.archive)
    found = [f for f in report.findings if f.code == "verify.source_evidence"]
    assert found and found[0].detail["episode"] == 0
