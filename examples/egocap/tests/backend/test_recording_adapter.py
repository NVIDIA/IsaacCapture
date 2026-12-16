# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for recording_adapter.py: the pure native-tracking-callback ->
RecordingService-sample conversion math (head/controller/hand/button), and
the bounded ingress queue/consumer -- see the module's own docstring for
the pinned data contract each test is checking against.

Explicit-validity regression focus: every conversion path must trace
validity back to a real wire bit, never infer it from pose content (an
identity/zero transform that is actually marked VALID is real data; an
INVALID joint's quaternion must never even be converted, let alone
fabricate a usable pose).
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from capture_server import protocol as capture_protocol
from capture_server.client import CaptureFrame
from egocap_web.recording_adapter import (
    MANUS_GLOVE_EARLIER_SPECS,
    MANUS_GLOVE_SENSORS_SPEC,
    MANUS_GLOVE_SPEC,
    PICO_CONTROLLER_SPEC,
    RecordingAdapterError,
    RecordingIngress,
    TrackingSkipLog,
    _raw_item_bytes,
    build_manus_glove_fields,
    build_pico_controller_fields,
    button_pressed,
    convert_capture_frame,
    convert_controller_aim_pose,
    convert_hand_pose,
    convert_head_pose,
    convert_raw_item,
    convert_sensor_pose,
    oxr_fingertips_to_manus_skeleton,
    pose7d_to_matrix,
    usable_sensors,
    validate_tracking_descriptor,
)
from recording_service import NumericSample, PixelFormat, SubmissionResult, SubmissionStatus, VideoSample

IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)


def _controller_defaults(prefix: str) -> dict[str, object]:
    return {
        f"{prefix}.present": 1,
        f"{prefix}.grip_position": (0.0, 0.0, 0.0),
        f"{prefix}.grip_orientation": IDENTITY_QUAT,
        f"{prefix}.grip_is_valid": 1,
        f"{prefix}.aim_position": (0.0, 0.0, 0.0),
        f"{prefix}.aim_orientation": IDENTITY_QUAT,
        f"{prefix}.aim_is_valid": 1,
        f"{prefix}.primary_click": 0.0,
        f"{prefix}.secondary_click": 0.0,
        f"{prefix}.thumbstick_x": 0.0,
        f"{prefix}.thumbstick_y": 0.0,
        f"{prefix}.thumbstick_click": 0.0,
        f"{prefix}.menu_click": 0.0,
        f"{prefix}.squeeze_value": 0.0,
        f"{prefix}.trigger_value": 0.0,
    }


def _hand_defaults(prefix: str) -> dict[str, object]:
    # Distinct, nonzero per-joint positions -- real recorded data never
    # happens to land exactly on identity, and this module must not treat
    # identity as a special "missing" sentinel at all (validity is the
    # ONLY thing that decides that).
    positions = (np.arange(26 * 3, dtype=np.float32).reshape(26, 3) + 1.0) * 0.01
    return {
        f"{prefix}.present": 1,
        f"{prefix}.joint_positions": positions,
        f"{prefix}.joint_orientations": np.tile(np.array(IDENTITY_QUAT, dtype=np.float32), (26, 1)),
        f"{prefix}.joint_radii": np.zeros(26, dtype=np.float32),
        f"{prefix}.joint_valid": np.ones(26, dtype=np.uint8),
    }


def default_tracking_values() -> dict[str, object]:
    """One full, structurally-valid ic_tracking_v1 value dict -- every
    field present with everything tracked/valid, so a test only needs to
    override the handful of fields it cares about."""
    values: dict[str, object] = {
        "head.present": 1,
        "head.position": (0.0, 0.0, 0.0),
        "head.orientation": IDENTITY_QUAT,
        "head.is_valid": 1,
        "head.is_tracked": 1,
    }
    values.update(_controller_defaults("controller_left"))
    values.update(_controller_defaults("controller_right"))
    values.update(_hand_defaults("hand_left"))
    values.update(_hand_defaults("hand_right"))
    for prefix in ("manus_left", "manus_right"):
        values[f"{prefix}.sensor_present"] = 1
        values[f"{prefix}.sensor_positions"] = (np.arange(15, dtype=np.float32).reshape(5, 3) + 1.0) * 0.01
        values[f"{prefix}.sensor_orientations"] = np.tile(np.array(IDENTITY_QUAT, dtype=np.float32), (5, 1))
    return values


def tracking_dict(**overrides: object) -> dict[str, np.ndarray]:
    """Encodes+decodes through the real wire codec (not hand-assembled) so
    these tests exercise the exact same field dtypes/shapes the real
    decode path produces."""
    values = default_tracking_values()
    values.update(overrides)
    payload = capture_protocol.encode_tracking_frame(values)
    return capture_protocol.decode_tracking_frame(payload)


# --- pose7d_to_matrix / head / controller -----------------------------------


def test_pose7d_to_matrix_identity():
    m = pose7d_to_matrix((1.0, 2.0, 3.0), IDENTITY_QUAT)
    assert np.allclose(m[:3, :3], np.eye(3))
    assert np.allclose(m[:3, 3], [1.0, 2.0, 3.0])
    assert m[3, 3] == 1.0


def test_head_pose_valid():
    t = tracking_dict(**{"head.position": (1.0, 0.0, 0.0), "head.is_valid": 1})
    pose = convert_head_pose(t)
    assert pose is not None
    assert np.allclose(pose[:3, 3], [1.0, 0.0, 0.0], atol=1e-6)


def test_a_valid_identity_head_pose_is_kept_and_an_invalid_nonidentity_one_is_dropped():
    assert np.array_equal(convert_head_pose(tracking_dict()), np.eye(4))
    moved = tracking_dict(**{"head.position": (1.0, 2.0, 3.0), "head.is_valid": 0})
    assert convert_head_pose(moved) is None and build_pico_controller_fields(moved) is None


def test_head_pose_invalid_is_none_not_identity():
    t = tracking_dict(**{"head.is_valid": 0})
    assert convert_head_pose(t) is None


def test_controller_uses_aim_not_grip():
    t = tracking_dict(
        **{
            "controller_left.aim_position": (5.0, 0.0, 0.0),
            "controller_left.grip_position": (99.0, 0.0, 0.0),
        }
    )
    pose = convert_controller_aim_pose(t, "left")
    assert pose is not None
    assert np.allclose(pose[:3, 3], [5.0, 0.0, 0.0], atol=1e-6)


def test_controller_invalid_aim_is_none():
    t = tracking_dict(**{"controller_right.aim_is_valid": 0})
    assert convert_controller_aim_pose(t, "right") is None


# --- buttons/triggers --------------------------------------------------------


@pytest.mark.parametrize("value,expected", [(0.0, False), (0.5, False), (0.50001, True), (1.0, True)])
def test_button_pressed_strict_threshold(value, expected):
    assert button_pressed(value) is expected


def test_pico_controller_fields_button_mapping_and_triggers():
    t = tracking_dict(
        **{
            "controller_right.primary_click": 1.0,  # -> A
            "controller_right.secondary_click": 0.0,  # -> B
            "controller_left.primary_click": 1.0,  # -> X
            "controller_left.secondary_click": 0.0,  # -> Y
            "controller_left.trigger_value": 0.25,
            "controller_right.trigger_value": 0.75,
        }
    )
    fields = build_pico_controller_fields(t)
    assert fields is not None
    assert bool(fields["a_button"]) is True
    assert bool(fields["b_button"]) is False
    assert bool(fields["x_button"]) is True
    assert bool(fields["y_button"]) is False
    assert float(fields["left_trigger"]) == pytest.approx(0.25)
    assert float(fields["right_trigger"]) == pytest.approx(0.75)
    assert fields["head_pose"].dtype == np.float64
    assert fields["left_pose"].shape == (4, 4)


def test_pico_controller_fields_none_when_any_of_head_or_controllers_invalid():
    assert build_pico_controller_fields(tracking_dict(**{"head.is_valid": 0})) is None
    assert build_pico_controller_fields(tracking_dict(**{"controller_left.aim_is_valid": 0})) is None
    assert build_pico_controller_fields(tracking_dict(**{"controller_right.aim_is_valid": 0})) is None


# --- hand/glove conversion: explicit validity, never inferred ----------------


def test_convert_hand_pose_all_valid_produces_25x4x4_float64():
    t = tracking_dict()  # every joint valid
    pose = convert_hand_pose(t, "left")
    assert pose is not None
    assert pose.shape == (25, 4, 4)
    assert pose.dtype == np.float64


def test_valid_identity_wrist_is_not_treated_as_missing():
    # A wrist that is EXPLICITLY valid, even though its pose happens to be
    # exactly identity, must be preserved as real data -- never
    # reclassified as "missing" just because it looks like a sentinel.
    valid = np.ones(26, dtype=np.uint8)
    positions = np.zeros((26, 3), dtype=np.float32)  # identity positions
    t = tracking_dict(
        **{
            "hand_left.joint_positions": positions,
            "hand_left.joint_orientations": np.tile(np.array(IDENTITY_QUAT, dtype=np.float32), (26, 1)),
            "hand_left.joint_valid": valid,
        }
    )
    pose = convert_hand_pose(t, "left")
    assert pose is not None
    # The wrist row itself is real (non-zeroed) data, not blanked out.
    assert not np.allclose(pose[0], 0.0)


def test_invalid_wrist_is_none_not_fabricated_or_preserved():
    # An explicitly INVALID wrist must never be filled with identity and
    # treated as a usable root -- regression for the bug where an invalid
    # wrist got identity-filled then its "missing" flag was cleared,
    # fabricating a root transform from invalid data.
    valid = np.ones(26, dtype=np.uint8)
    valid[1] = 0  # native WRIST index
    t = tracking_dict(**{"hand_left.joint_valid": valid})
    assert convert_hand_pose(t, "left") is None


def test_invalid_joint_quaternion_never_raises_even_if_zero():
    # An invalid joint's quaternion is unconstrained wire data and must
    # never even be passed through Rotation.from_quat, let alone raise.
    valid = np.ones(26, dtype=np.uint8)
    valid[6] = 0  # one INDEX joint
    orientations = np.tile(np.array(IDENTITY_QUAT, dtype=np.float32), (26, 1))
    orientations[6] = (0.0, 0.0, 0.0, 0.0)  # a genuinely invalid, non-normalized quaternion
    t = tracking_dict(**{"hand_left.joint_valid": valid, "hand_left.joint_orientations": orientations})
    pose = convert_hand_pose(t, "left")  # must not raise
    assert pose is not None
    # Fingertip slot 5 (native oxr index 6 -> slot 6-1=5) is zeroed, not
    # fabricated from the garbage quaternion.
    assert np.allclose(pose[5], 0.0)


def test_thumb_tip_rotation_sign_flips_by_hand():
    matrices_25 = np.tile(np.eye(4, dtype=np.float64), (25, 1, 1))
    matrices_25[:, :3, 3] = (np.arange(25 * 3, dtype=np.float64).reshape(25, 3) + 1.0) * 0.01
    valid_25 = np.ones(25, dtype=bool)
    left = oxr_fingertips_to_manus_skeleton(matrices_25, valid_25, "left")
    right = oxr_fingertips_to_manus_skeleton(matrices_25, valid_25, "right")
    assert left is not None and right is not None
    assert not np.allclose(left[4, :3, :3], right[4, :3, :3])
    # A non-thumb-tip joint is untouched by the twist, so left/right agree
    # there (neutral-tilt correction is 0deg today).
    assert np.allclose(left[5, :3, :3], right[5, :3, :3])


def test_build_manus_glove_fields_whole_row_omitted_when_one_hand_untracked():
    # Whole-row validity policy: if either hand's wrist is invalid this
    # tick, the ENTIRE manus_glove row is omitted -- never a stale-held or
    # fabricated pose for the missing hand.
    valid = np.ones(26, dtype=np.uint8)
    valid[1] = 0  # right wrist untracked
    t = tracking_dict(**{"hand_right.joint_valid": valid})
    assert build_manus_glove_fields(t) is None


def test_build_manus_glove_fields_present_when_both_hands_valid():
    t = tracking_dict()
    fields = build_manus_glove_fields(t)
    assert fields is not None
    assert fields["left_hand_pose"].shape == (25, 4, 4)
    assert fields["right_hand_pose"].shape == (25, 4, 4)
    assert set(fields) == {spec.name for spec in MANUS_GLOVE_SPEC.fields}, "no sensors unless requested"


def test_convert_sensor_pose_is_all_zero_when_the_glove_reported_none():
    t = tracking_dict(**{"manus_left.sensor_present": 0})
    assert not convert_sensor_pose(t, "left").any()
    assert convert_sensor_pose(t, "right")[:, 3, 3].tolist() == [1.0] * 5


def test_convert_sensor_pose_is_the_same_for_either_sign_of_a_quaternion():
    quats = np.tile(np.array([0.0, 0.6, 0.0, 0.8], dtype=np.float32), (5, 1))
    pose = convert_sensor_pose(tracking_dict(**{"manus_left.sensor_orientations": quats}), "left")
    flipped = convert_sensor_pose(tracking_dict(**{"manus_left.sensor_orientations": -quats}), "left")

    np.testing.assert_allclose(flipped, pose, atol=1e-7)
    np.testing.assert_allclose(
        pose[0, :3, :3], [[0.28, 0.0, 0.96], [0.0, 1.0, 0.0], [-0.96, 0.0, 0.28]], atol=1e-6
    )
    np.testing.assert_allclose(pose[2, :3, 3], [0.07, 0.08, 0.09], atol=1e-7)


def test_requested_sensors_are_recorded_with_how_many_each_glove_reported():
    fields = build_manus_glove_fields(tracking_dict(**{"manus_right.sensor_present": 0}), sensors=True)

    assert set(fields) == {spec.name for spec in MANUS_GLOVE_SENSORS_SPEC.fields}
    assert (fields["left_sensor_count"], fields["right_sensor_count"]) == (5, 0)
    assert fields["left_sensor_pose"].shape == (5, 4, 4)
    assert not fields["right_sensor_pose"].any()


def test_the_sensor_layout_adds_the_split_fields_after_the_ones_earlier_takes_were_written_with():
    without, transforms_only = MANUS_GLOVE_EARLIER_SPECS
    names = [field.name for field in MANUS_GLOVE_SENSORS_SPEC.fields]

    # The earlier layouts are written out, not built from the live specs: what is on disk does not follow them.
    assert without is not MANUS_GLOVE_SPEC and without == MANUS_GLOVE_SPEC
    assert transforms_only.fields[: len(without.fields)] == without.fields
    assert [field.name for field in transforms_only.fields][len(MANUS_GLOVE_SPEC.fields) :] == [
        "left_sensor_pose",
        "right_sensor_pose",
        "left_sensor_count",
        "right_sensor_count",
    ]
    assert MANUS_GLOVE_SENSORS_SPEC.fields[: len(transforms_only.fields)] == transforms_only.fields
    assert names[len(transforms_only.fields) :] == [
        "left_sensor_position",
        "right_sensor_position",
        "left_sensor_orientation",
        "right_sensor_orientation",
    ]
    declared = {field.name: (field.dtype, field.shape) for field in MANUS_GLOVE_SENSORS_SPEC.fields}
    assert declared["left_sensor_position"] == declared["right_sensor_position"] == ("float64", (15,))
    assert declared["left_sensor_orientation"] == declared["right_sensor_orientation"] == ("float64", (20,))
    assert declared["left_sensor_count"] == ("int64", ())
    assert {spec.frame_type for spec in (MANUS_GLOVE_SENSORS_SPEC, *MANUS_GLOVE_EARLIER_SPECS)} == {"ManusFrame"}


def test_split_sensor_fields_are_the_values_as_sent_flat_with_w_first_quaternions():
    positions = (np.arange(15, dtype=np.float32).reshape(5, 3) - 7.0) * 0.01
    xyzw = np.tile(np.array([0.0, 0.6, 0.0, 0.8], dtype=np.float32), (5, 1))
    xyzw[1] = [0.5, -0.5, 0.5, -0.5]  # a negative w is kept: the row is what the glove sent
    sent = {"manus_left.sensor_positions": positions, "manus_left.sensor_orientations": xyzw}
    fields = build_manus_glove_fields(tracking_dict(**sent), sensors=True)

    position, orientation = fields["left_sensor_position"], fields["left_sensor_orientation"]
    assert (position.shape, position.dtype) == ((15,), np.float64)
    assert (orientation.shape, orientation.dtype) == ((20,), np.float64)
    np.testing.assert_array_equal(position, positions.astype(np.float64).reshape(15))
    np.testing.assert_array_equal(
        orientation.reshape(5, 4)[0], np.float32([0.8, 0.0, 0.6, 0.0]).astype(np.float64)
    )
    np.testing.assert_array_equal(orientation.reshape(5, 4)[1], [-0.5, 0.5, -0.5, 0.5])


def test_split_sensor_fields_agree_with_the_sensor_transforms_of_the_same_row():
    xyzw = Rotation.from_euler("xyz", np.linspace(-1.0, 1.0, 15).reshape(5, 3)).as_quat().astype(np.float32)
    fields = build_manus_glove_fields(tracking_dict(**{"manus_right.sensor_orientations": xyzw}), sensors=True)

    wxyz = fields["right_sensor_orientation"].reshape(5, 4)
    composed = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
    np.testing.assert_allclose(composed, fields["right_sensor_pose"][:, :3, :3], atol=1e-12)
    np.testing.assert_array_equal(
        fields["right_sensor_position"].reshape(5, 3), fields["right_sensor_pose"][:, :3, 3]
    )


def test_split_sensor_fields_of_a_glove_that_reported_none_are_zero():
    # The wire's placeholder for an unreported glove is an identity quaternion: it is not recorded as a value.
    fields = build_manus_glove_fields(tracking_dict(**{"manus_right.sensor_present": 0}), sensors=True)

    assert fields["right_sensor_count"] == 0
    assert not fields["right_sensor_position"].any() and not fields["right_sensor_orientation"].any()
    assert fields["right_sensor_position"].shape == (15,) and fields["right_sensor_orientation"].shape == (20,)
    assert fields["left_sensor_count"] == 5 and fields["left_sensor_orientation"].any()


def test_a_quaternion_too_large_to_have_a_length_is_no_rotation():
    quats = np.tile([1.0, 0.0, 0.0, 0.0], (5, 1))
    quats[3] = [1e200, 1e200, 0.0, 0.0]  # finite, with a norm that is not
    tracking = {
        "manus_left.sensor_present": 1,
        "manus_left.sensor_positions": np.full((5, 3), 0.1),
        "manus_left.sensor_orientations": quats,
    }
    with np.errstate(over="ignore"):
        assert usable_sensors(tracking, "left").tolist() == [True, True, True, False, True]


@pytest.mark.parametrize(
    "bad",
    [
        {"manus_left.sensor_orientations": [0.0, 0.0, 0.0, 0.0]},
        {"manus_left.sensor_orientations": [np.nan, 0.0, 0.0, 1.0]},
        {"manus_left.sensor_orientations": [np.inf, 0.0, 0.0, 1.0]},
        {"manus_left.sensor_positions": [0.1, np.nan, 0.3]},
        {"manus_left.sensor_positions": [np.inf, 0.2, 0.3]},
    ],
    ids=["zero-quaternion", "nan-quaternion", "inf-quaternion", "nan-position", "inf-position"],
)
def test_a_sensor_whose_value_cannot_be_used_is_a_zero_slot_and_the_row_is_still_recorded(bad):
    values = default_tracking_values()
    for name, value in bad.items():
        sent = np.array(values[name], dtype=np.float32)
        sent[2] = value  # the middle finger's sensor
        values[name] = sent
    frame = dataclasses.replace(
        _tracking_frame(1_000_000_000, 1_000_100_000), payload=capture_protocol.encode_tracking_frame(values)
    )
    (glove,) = [s for s in convert_raw_item(frame, manus_sensors=True) if s.source == "manus_glove"]
    fields = glove.fields

    assert all(np.isfinite(value).all() for value in fields.values())
    assert not fields["left_sensor_pose"][2].any()
    assert not fields["left_sensor_position"].reshape(5, 3)[2].any()
    assert not fields["left_sensor_orientation"].reshape(5, 4)[2].any()
    others = [0, 1, 3, 4]
    assert fields["left_sensor_pose"][others, 3, 3].tolist() == [1.0] * 4
    assert np.linalg.norm(fields["left_sensor_orientation"].reshape(5, 4)[others], axis=1).tolist() == [1.0] * 4
    assert fields["left_sensor_position"].reshape(5, 3)[others].all()
    # The count stays what the glove reported; the slot's zeros are what says this sensor had no value.
    assert (fields["left_sensor_count"], fields["right_sensor_count"]) == (5, 5)
    assert fields["right_sensor_pose"][:, 3, 3].tolist() == [1.0] * 5


def test_requested_sensors_are_kept_when_a_hand_skeleton_is_untracked():
    valid = np.ones(26, dtype=np.uint8)
    valid[1] = 0  # right wrist untracked
    fields = build_manus_glove_fields(tracking_dict(**{"hand_right.joint_valid": valid}), sensors=True)

    assert fields["right_sensor_count"] == 5
    assert not fields["right_hand_pose"].any(), "an untracked hand is all zero, never fabricated"
    assert not fields["right_hand_joint_valid"].any()
    assert fields["left_hand_pose"].any()
    assert fields["left_hand_joint_valid"].all()


def test_requested_sensors_row_is_omitted_when_neither_skeleton_nor_sensors_are_there():
    valid = np.ones(26, dtype=np.uint8)
    valid[1] = 0
    absent = {"hand_right.joint_valid": valid, "manus_left.sensor_present": 0, "manus_right.sensor_present": 0}
    assert build_manus_glove_fields(tracking_dict(**absent), sensors=True) is None


@pytest.mark.parametrize("sensors,present", [(False, True), (True, True), (True, False)])
def test_sensor_rows_preserve_joint_validity_and_only_omitted_rows_count_as_skips(sensors, present):
    values = default_tracking_values()
    values["hand_left.joint_valid"][6] = 0
    values["hand_right.joint_valid"][1] = 0
    values["manus_left.sensor_present"] = int(present)
    values["manus_right.sensor_present"] = int(present)
    frame = dataclasses.replace(
        _tracking_frame(1_000_000_000, 1_000_100_000),
        sequence=7,
        payload=capture_protocol.encode_tracking_frame(values),
    )
    skips = TrackingSkipLog()
    samples = convert_raw_item(frame, skips=skips, manus_sensors=sensors)
    glove = [sample for sample in samples if sample.source == "manus_glove"]

    assert bool(glove) is (sensors and present)
    assert skips.summary()["ticks"] == int(not glove)
    if glove:
        fields = glove[0].fields
        assert not fields["right_hand_joint_valid"].any()
        assert not fields["left_hand_joint_valid"][5]
        assert fields["left_hand_joint_valid"].sum() == 24
        assert fields["right_sensor_count"] == 5
    else:
        assert skips.summary()["by_side_and_reason"]["right"] == {"wrist_invalid": 1}


# --- descriptor validation ----------------------------------------------------


def _descriptor(**overrides) -> capture_protocol.TrackingStream:
    p = capture_protocol
    kwargs = dict(
        stream_id=0,
        kind=p.StreamKind.TRACKING,
        name="ic_tracking_v1",
        schema=p.TrackingSchema.IC_TRACKING_V1,
        sources=(),
        rate_hz=90.0,
        pose_representation=p.PoseRepresentation.POSITION_QUATERNION,
        quaternion_order=p.QuaternionOrder.XYZW,
        position_unit=p.PositionUnit.METERS,
        axes=p.Axes.RIGHT_HANDED_Y_UP_MINUS_Z_FORWARD,
        reference_space="",
        hand_joint_order=p.HandJointOrder.OPENXR_26,
        payload_size=p.IC_TRACKING_V1_PAYLOAD_SIZE,
        # The real wire type (FieldDescriptor, via ic_tracking_v1_layout()),
        # not the internal Field type (IC_TRACKING_V1_FIELDS) -- a real
        # TrackingStream, reconstructed off the network, never carries the
        # latter; see validate_tracking_descriptor's own docstring.
        fields=p.ic_tracking_v1_layout().fields,
    )
    kwargs.update(overrides)
    return p.TrackingStream(**kwargs)


def test_validate_tracking_descriptor_accepts_the_real_contract():
    validate_tracking_descriptor(_descriptor())  # must not raise


def test_validate_tracking_descriptor_rejects_wrong_payload_size():
    with pytest.raises(RecordingAdapterError):
        validate_tracking_descriptor(_descriptor(payload_size=1))


def test_validate_tracking_descriptor_rejects_mismatched_fields():
    bad_fields = tuple(capture_protocol.ic_tracking_v1_layout().fields[:-1])  # drop the last field
    with pytest.raises(RecordingAdapterError):
        validate_tracking_descriptor(_descriptor(fields=bad_fields))


# --- bounded ingress -----------------------------------------------------------


def _numeric_sample(n: int = 0) -> NumericSample:
    return NumericSample("pico_controller", float(n), float(n), {})


def _identity_convert(raw_item):
    return [raw_item]


async def _started_ingress(
    submit,
    *,
    queue_capacity=4,
    full_retry_deadline_seconds=0.2,
    in_flight_timeout_seconds=0.2,
    convert=_identity_convert,
):
    ingress = RecordingIngress(
        queue_capacity=queue_capacity,
        submit=submit,
        convert=convert,
        full_retry_deadline_seconds=full_retry_deadline_seconds,
        in_flight_timeout_seconds=in_flight_timeout_seconds,
    )
    await ingress.start()
    return ingress


def test_queue_capacity_must_be_positive():
    with pytest.raises(ValueError):
        RecordingIngress(queue_capacity=0, submit=lambda s: None)


def test_offer_rejected_after_close():
    async def run():
        ingress = await _started_ingress(lambda s: SubmissionResult(SubmissionStatus.ACCEPTED, s.source, 0))
        ingress.close()
        assert ingress.offer(_numeric_sample()) is False
        await ingress.stop()

    asyncio.run(run())


def test_offer_accepted_and_submitted_once_active():
    submitted = []

    def submit(sample):
        submitted.append(sample)
        return SubmissionResult(SubmissionStatus.ACCEPTED, sample.source, 0)

    async def run():
        ingress = await _started_ingress(submit)
        assert ingress.offer(_numeric_sample()) is True
        settled = await ingress.stop()
        assert settled is True
        assert len(submitted) == 1
        assert ingress.failure is None

    asyncio.run(run())


def test_full_result_is_retried_with_the_same_sample_until_accepted():
    attempts = []

    def submit(sample):
        attempts.append(sample)
        if len(attempts) < 3:
            return SubmissionResult(SubmissionStatus.FULL, sample.source, None)
        return SubmissionResult(SubmissionStatus.ACCEPTED, sample.source, 0)

    async def run():
        ingress = await _started_ingress(submit, full_retry_deadline_seconds=5.0)
        target = _numeric_sample()
        ingress.offer(target)
        settled = await ingress.stop()
        assert settled is True
        assert len(attempts) == 3
        assert all(a is target for a in attempts)  # the exact same sample object every retry, never replaced

    asyncio.run(run())


def test_full_retry_deadline_elapses_is_a_real_recorded_failure_but_still_settles_cleanly():
    # A FULL-retry exhaustion is a fast, definitive outcome recorded via
    # _fail() -- the item still completes (task_done() fires), so the
    # queue genuinely drains and stop() settles normally; it's the
    # ingress's own `.failure`, not an unsettled/hung consumer, that
    # reports this was not a clean success.
    def always_full(sample):
        return SubmissionResult(SubmissionStatus.FULL, sample.source, None)

    async def run():
        ingress = await _started_ingress(always_full, full_retry_deadline_seconds=0.05)
        ingress.offer(_numeric_sample())
        settled = await ingress.stop()
        assert settled is True
        assert ingress.failure is not None

    asyncio.run(run())


def test_submit_exception_does_not_kill_the_consumer_and_stop_reports_it():
    def explode(sample):
        raise RuntimeError("boom")

    async def run():
        ingress = await _started_ingress(explode)
        ingress.offer(_numeric_sample(1))
        # The consumer loop stays alive (task_done() was still called for
        # the failed item) -- a second offer after a failure is rejected
        # because the ingress closed admission on first failure, not
        # because the loop died.
        settled = await ingress.stop()
        assert settled is True  # the queue itself did drain -- just with a recorded failure
        assert ingress.failure is not None
        assert ingress.offer(_numeric_sample(2)) is False

    asyncio.run(run())


def test_queue_overflow_closes_admission_and_is_a_real_failure():
    def never_finishes(sample):
        return SubmissionResult(SubmissionStatus.FULL, sample.source, None)

    async def run():
        ingress = await _started_ingress(never_finishes, queue_capacity=1, full_retry_deadline_seconds=10.0)
        assert ingress.offer(_numeric_sample(1)) is True  # taken by the consumer's in-flight retry loop
        await asyncio.sleep(0)  # let the consumer actually pick up item 1
        assert ingress.offer(_numeric_sample(2)) is True  # fills the 1-slot queue
        assert ingress.offer(_numeric_sample(3)) is False  # queue genuinely full -- real failure
        assert ingress.failure is not None
        await ingress.stop()

    asyncio.run(run())


def test_stop_reports_unsettled_while_converter_is_genuinely_blocked_then_settles_once_it_finishes():
    # A real genuinely-blocked background conversion thread (not a
    # simulated timeout) -- stop() must report False (unsettled) while it
    # is still actually running, never silently proceed as if cancelling
    # the asyncio wrapper released it. Once the real work finishes, a
    # LATER stop() call retries the SAME still-retained ingress and
    # genuinely settles.
    release = threading.Event()
    started = threading.Event()

    def slow_convert(raw_item):
        started.set()
        release.wait(timeout=5.0)
        return [_numeric_sample()]

    def submit(sample):
        return SubmissionResult(SubmissionStatus.ACCEPTED, sample.source, 0)

    async def run():
        ingress = RecordingIngress(
            queue_capacity=4,
            submit=submit,
            convert=slow_convert,
            full_retry_deadline_seconds=0.05,
            in_flight_timeout_seconds=0.05,
        )
        await ingress.start()
        ingress.offer(_numeric_sample())
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, started.wait, 5.0)  # the real thread has genuinely begun

        settled = await ingress.stop()
        assert settled is False
        assert ingress.failure is not None  # the timeout is a real recorded failure, not silent

        release.set()  # let the real background work actually finish
        settled_again = await ingress.stop()
        assert settled_again is True

    asyncio.run(run())


def test_conversion_runs_in_consumer_not_in_offer():
    # offer() must never invoke `convert` itself -- conversion only ever
    # happens inside the bounded consumer.
    converted = []

    def convert(raw_item):
        converted.append(raw_item)
        return [_numeric_sample()]

    def submit(sample):
        return SubmissionResult(SubmissionStatus.ACCEPTED, sample.source, 0)

    async def run():
        ingress = await _started_ingress(submit, convert=convert)
        ingress.offer("raw-item")
        assert converted == []  # not yet converted synchronously by offer()
        settled = await ingress.stop()
        assert settled is True
        assert converted == ["raw-item"]

    asyncio.run(run())


def test_queue_bytes_bounds_the_queue_by_size_not_count():
    def never_finishes(sample):
        return SubmissionResult(SubmissionStatus.FULL, sample.source, None)

    async def run():
        ingress = RecordingIngress(
            queue_capacity=100,
            queue_bytes=1000,
            submit=never_finishes,
            convert=lambda raw: [_numeric_sample(1)],
            # Short, not the real default: stop() below waits out this
            # deadline once per already-accepted item whose submission
            # never resolves (never_finishes always replies FULL) -- a
            # realistic ~10s deadline would make this one test take
            # ~30s (three accepted frames) for no benefit to what it
            # actually asserts (the byte-budget overflow itself).
            full_retry_deadline_seconds=0.05,
        )
        await ingress.start()
        frame = lambda n: CaptureFrame(  # noqa: E731
            session_id="s",
            description=None,
            stream_id=0,
            sequence=n,
            capture_time_ns=0,
            receive_time_ns=0,
            payload=b"x" * 400,
        )
        assert ingress.offer(frame(1)) is True  # taken by the consumer, no longer counted as queued
        await asyncio.sleep(0)
        assert ingress.offer(frame(2)) is True
        assert ingress.offer(frame(3)) is True  # 800 queued bytes, well under the 100-item cap
        assert ingress.offer(frame(4)) is False  # 1200 > 1000: the byte budget, not the item count
        assert "byte budget" in ingress.failure
        await ingress.stop()

    asyncio.run(run())


def test_queue_bytes_must_be_positive():
    with pytest.raises(ValueError):
        RecordingIngress(queue_capacity=1, queue_bytes=0, submit=lambda s: None)


# --- raw item sizing -----------------------------------------------------------


class _DecodedFrame:
    """Anything with an ``image`` ndarray, to size by pixels without being a VideoSample."""

    def __init__(self, image: np.ndarray) -> None:
        self.image = image


def test_raw_item_bytes_sizes_a_decoded_frame_by_its_pixels():
    assert _raw_item_bytes(_DecodedFrame(np.zeros((10, 20, 3), dtype=np.uint8))) == 600  # type: ignore[arg-type]
    assert _raw_item_bytes(_DecodedFrame(np.zeros((2, 2), dtype=np.uint16))) == 8  # type: ignore[arg-type]


def test_raw_item_bytes_keeps_sizing_the_existing_types():
    frame = CaptureFrame(
        session_id="s",
        description=None,
        stream_id=0,
        sequence=0,
        capture_time_ns=0,
        receive_time_ns=0,
        payload=b"x" * 77,
    )
    assert _raw_item_bytes(frame) == 77


def test_decoded_frame_larger_than_the_byte_budget_overflows_the_ingress():
    async def run():
        ingress = RecordingIngress(
            queue_capacity=100,
            queue_bytes=1000,
            submit=lambda s: SubmissionResult(SubmissionStatus.ACCEPTED, s.source, None),
            convert=lambda raw: [_numeric_sample(1)],
        )
        small = _DecodedFrame(np.zeros((10, 10, 3), dtype=np.uint8))  # 300 bytes
        big = _DecodedFrame(np.zeros((20, 20, 3), dtype=np.uint8))  # 1200 bytes, over the budget on its own
        assert ingress.offer(big) is False  # type: ignore[arg-type]
        assert "byte budget" in ingress.failure
        # A failed ingress admits nothing more, even a frame that would have fit.
        assert ingress.offer(small) is False  # type: ignore[arg-type]

    asyncio.run(run())


def test_decoded_frames_within_the_budget_are_queued():
    async def run():
        ingress = RecordingIngress(
            queue_capacity=100,
            queue_bytes=1000,
            submit=lambda s: SubmissionResult(SubmissionStatus.ACCEPTED, s.source, None),
            convert=lambda raw: [_numeric_sample(1)],
        )
        frame = _DecodedFrame(np.zeros((10, 10, 3), dtype=np.uint8))
        assert [ingress.offer(frame) for _ in range(3)] == [True, True, True]  # type: ignore[arg-type]
        assert ingress.offer(frame) is False  # type: ignore[arg-type]  # 1200 > 1000
        assert ingress.failure is not None

    asyncio.run(run())


def _video_sample(shape=(10, 10, 3), source="head_left") -> VideoSample:
    return VideoSample(
        source=source,
        image=np.zeros(shape, dtype=np.uint8),
        pixel_format=PixelFormat.RGB8,
        capture_time=1.0,
        receive_time=2.0,
    )


def testconvert_raw_item_passes_a_video_sample_through_unchanged():
    sample = _video_sample()
    converted = convert_raw_item(sample)
    assert len(converted) == 1
    assert converted[0] is sample


def test_raw_item_bytes_sizes_a_video_sample_by_its_pixels():
    assert _raw_item_bytes(_video_sample((10, 20, 3))) == 600


def test_real_ingress_with_the_default_converter_submits_a_video_sample():
    async def run():
        submitted: list[VideoSample] = []

        def submit(sample):
            submitted.append(sample)
            return SubmissionResult(SubmissionStatus.ACCEPTED, sample.source, None)

        ingress = RecordingIngress(queue_capacity=4, submit=submit)  # no convert: the default converter
        await ingress.start()
        sample = _video_sample()
        assert ingress.offer(sample) is True
        for _ in range(50):
            if submitted:
                break
            await asyncio.sleep(0.01)
        await ingress.stop()
        assert ingress.failure is None
        assert len(submitted) == 1
        assert submitted[0] is sample

    asyncio.run(run())


def test_real_ingress_enforces_the_byte_budget_on_video_samples():
    async def run():
        ingress = RecordingIngress(
            queue_capacity=100,
            queue_bytes=1000,
            submit=lambda s: SubmissionResult(SubmissionStatus.ACCEPTED, s.source, None),
        )
        assert ingress.offer(_video_sample((20, 20, 3))) is False  # 1200 bytes, over the budget on its own
        assert "byte budget" in ingress.failure

    asyncio.run(run())


# --- tracking time is the host poll time, on the same timeline as LiveKit video -------


def _tracking_frame(capture_time_ns: int, receive_time_ns: int) -> CaptureFrame:
    return CaptureFrame(
        session_id="s",
        description=None,  # type: ignore[arg-type]
        stream_id=1,
        sequence=0,
        capture_time_ns=capture_time_ns,
        receive_time_ns=receive_time_ns,
        payload=capture_protocol.encode_tracking_frame(default_tracking_values()),
    )


def test_tracking_samples_carry_the_frame_sequence():
    frame = _tracking_frame(capture_time_ns=5_000_000_000, receive_time_ns=5_000_100_000)
    frame = dataclasses.replace(frame, sequence=9)
    samples = convert_capture_frame(frame, None)
    assert len(samples) == 2 and {s.source_sequence for s in samples} == {9}


def test_pico_and_manus_samples_are_both_stamped_with_the_one_host_poll_frame_time():
    # The recorded tracking time is when the host polled the devices (HOST_POLL), not a device measurement time:
    # every sample from one frame carries that frame's single timestamp, whichever source it is.
    frame = _tracking_frame(capture_time_ns=5_000_123_456_789, receive_time_ns=5_000_130_000_000)
    samples = convert_raw_item(frame)

    assert sorted(s.source for s in samples) == ["manus_glove", "pico_controller"]
    for sample in samples:
        assert isinstance(sample, NumericSample)
        assert sample.capture_time == frame.capture_time_ns / 1e9
        assert sample.receive_time == frame.receive_time_ns / 1e9


async def test_livekit_video_and_tracking_from_one_frame_share_the_pc_monotonic_timeline():
    from collections import defaultdict

    from capture_server.clock_exchange import ClockEstimator, Exchange
    from capture_server.livekit_receiver import ReceivedFrame, StreamCounters
    from egocap_web.livekit_recording import LiveKitRecordingFeed

    S = 1_000_000_000
    event_ns = 5_000 * S  # truth: the PC-monotonic time of one event seen by both sources
    camera_offset_ns = 3_200_000_000_000  # the camera's clock runs this far ahead of the PC's

    # One exchange, symmetric 2 ms each way, so the mapping is exact and its uncertainty is 2 ms.
    t1 = event_ns - 2 * S
    estimator = ClockEstimator()
    estimator.add(
        Exchange(
            t1=t1,
            t2=t1 + 2_000_000 + camera_offset_ns,
            t3=t1 + 2_000_000 + camera_offset_ns,
            t4=t1 + 4_000_000,
        )
    )
    now_ns = event_ns + 50_000_000
    mapping = estimator.mapping(now_ns)
    assert mapping is not None

    class Clock:
        discontinuity = False

        def mapping(self):
            return estimator.mapping(now_ns)

    class Receiver:
        clock_sync = Clock()

        def __init__(self, frames):
            self.frames = list(frames)
            self.counters = defaultdict(StreamCounters)

        async def next_frame_or_lost(self, stream_id, timeout=None):
            return self.frames.pop(0) if self.frames else None

    class Ingress:
        def __init__(self):
            self.offered = []

        def offer(self, item):
            self.offered.append(item)
            return True

    stream = capture_protocol.LiveKitCameraStream(
        stream_id=16,
        name="cam",
        url="wss://lk",
        room="r",
        publisher="o",
        track="t",
        timestamp_basis=capture_protocol.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US,
    )
    received = ReceivedFrame(
        stream_id=16,
        image=np.zeros((2, 2, 3), dtype=np.uint8),
        receive_time_ns=now_ns,
        transport_timestamp_us=0,
        user_timestamp_us=(event_ns + camera_offset_ns) // 1000,
        frame_id=None,
        user_data=None,
    )
    ingress = Ingress()
    feed = LiveKitRecordingFeed(Receiver([received]), [stream], ingress, {16: "cam"})  # type: ignore[arg-type]
    feed.start()
    for _ in range(20):
        await asyncio.sleep(0)
    await feed.stop()

    (video,) = ingress.offered
    assert isinstance(video, VideoSample)
    tracking = convert_raw_item(_tracking_frame(capture_time_ns=event_ns + 1_500_000, receive_time_ns=now_ns))
    assert tracking

    # Both are seconds on the PC's monotonic clock; their gap is the synthetic 1.5 ms (the host poll lags the
    # event), and the video time is within the mapping's uncertainty of the truth.
    truth_gap_s = 1.5e-3
    tolerance_s = mapping.uncertainty_ns / 1e9
    assert abs(video.capture_time - event_ns / S) <= tolerance_s
    for sample in tracking:
        assert abs((sample.capture_time - video.capture_time) - truth_gap_s) <= tolerance_s


def test_tracking_specs_name_the_frame_types_that_select_their_alignment_rules():
    from egocap.recording.alignment import FRAME_FIELD_RULES

    assert PICO_CONTROLLER_SPEC.frame_type == "PicoTrackingFrame"
    assert MANUS_GLOVE_SPEC.frame_type == "ManusFrame"
    assert {PICO_CONTROLLER_SPEC.frame_type, MANUS_GLOVE_SPEC.frame_type} <= set(FRAME_FIELD_RULES)


def test_every_tracking_sample_of_a_frame_carries_the_host_clock_connection_as_its_continuity():
    frame = _tracking_frame(capture_time_ns=5_000_000_000, receive_time_ns=5_000_100_000)
    samples = convert_raw_item(frame)
    assert sorted(s.source for s in samples) == ["manus_glove", "pico_controller"]
    assert [s.continuity for s in samples] == [("host_clock", "s")] * 2


def _capture_times(samples):
    return {s.source: s.capture_time for s in samples}


def test_no_latency_leaves_the_poll_time_as_the_capture_time():
    frame = _tracking_frame(capture_time_ns=5_000_000_000, receive_time_ns=5_040_000_000)
    for samples in (convert_raw_item(frame), convert_raw_item(frame, {}), convert_capture_frame(frame, None)):
        assert set(_capture_times(samples).values()) == {5.0}


def test_a_latency_is_taken_off_the_poll_time_per_source_and_receive_time_is_unchanged():
    frame = _tracking_frame(capture_time_ns=5_000_000_000, receive_time_ns=5_040_000_000)
    samples = convert_raw_item(frame, {"pico_controller": 0.02, "manus_glove": 0.0})
    assert _capture_times(samples) == pytest.approx({"pico_controller": 4.98, "manus_glove": 5.0})
    assert {s.receive_time for s in samples} == {5.04}


def test_a_later_receive_time_does_not_move_the_adjusted_capture_times():
    latency = {"pico_controller": 0.02, "manus_glove": 0.03}
    prompt = _tracking_frame(capture_time_ns=5_000_000_000, receive_time_ns=5_001_000_000)
    delayed = _tracking_frame(capture_time_ns=5_000_000_000, receive_time_ns=5_250_000_000)
    assert _capture_times(convert_raw_item(prompt, latency)) == _capture_times(convert_raw_item(delayed, latency))


def test_the_latency_is_applied_once_to_each_frame():
    latency = {"pico_controller": 0.02, "manus_glove": 0.02}
    times = [
        _capture_times(convert_raw_item(_tracking_frame(t, t + 1_000_000), latency))["pico_controller"]
        for t in (1_000_000_000, 2_000_000_000)
    ]
    assert times == pytest.approx([0.98, 1.98])


def test_a_latency_does_not_change_the_tracking_continuity():
    samples = convert_raw_item(_tracking_frame(5_000_000_000, 5_000_100_000), {"pico_controller": 0.02})
    assert {s.continuity for s in samples} == {("host_clock", "s")}


def test_a_new_capture_connection_changes_the_tracking_continuity_identity():
    first = convert_raw_item(_tracking_frame(1_000_000_000, 1_000_100_000))
    other = dataclasses.replace(_tracking_frame(2_000_000_000, 2_000_100_000), session_id="t")
    assert {s.continuity for s in convert_raw_item(other)} == {("host_clock", "t")}
    assert {s.continuity for s in first} == {("host_clock", "s")}
