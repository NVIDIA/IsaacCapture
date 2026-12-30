# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Converts the native CaptureServer tracking/camera callbacks into
``RecordingService``-ready samples, and owns the bounded ingress
queue/consumer that converts and submits them -- see
``recording/recording_service/README.md`` for the recording service's own
contract.

Data contract (verified against actual source -- see each function's
docstring for citations): quaternions are XYZW
(``capture_server.protocol.QuaternionOrder.XYZW``); hand joints are
OpenXR's 26-joint layout (``HandJointOrder.OPENXR_26``: PALM=0, WRIST=1,
4 thumb joints, then 5 joints each for index/middle/ring/little); head and
controller validity are explicit wire bits
(``head.is_valid``/``{side}.aim_is_valid``), never inferred from pose
content; controller pose is AIM, never GRIP; face buttons are
``{side}.primary_click``/``secondary_click`` thresholded ``> 0.5``; hand
conversion reproduces the wrist-relative Manus skeleton convention from the
OpenXR hand-joint layout. No native device/SDK module is imported
at runtime -- the math is a narrow, pure-function port.

This module never infers validity from pose VALUES (an identity or
all-zero transform that is explicitly marked valid is real data, not a
sentinel) -- every validity decision here traces back to an actual wire
bit, threaded through explicitly as a boolean mask, never reconstructed
after the fact from what a converted pose happens to look like.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from capture_server import protocol as capture_protocol
from capture_server.client import CaptureFrame, FrameDescription
from recording_service import (
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    SubmissionStatus,
    VideoSample,
)

Side = Literal["left", "right"]

PICO_CONTROLLER_SOURCE = "pico_controller"
MANUS_GLOVE_SOURCE = "manus_glove"

#: Why a hand produced no ``manus_glove`` row on a tick. Stored as the code, so the numbers are part of the format.
SKIP_NONE = 0
SKIP_WRIST_INVALID = 1
SKIP_NON_FINITE = 2
SKIP_MALFORMED = 3
SKIP_REASONS = {
    SKIP_WRIST_INVALID: "wrist_invalid",
    SKIP_NON_FINITE: "non_finite_pose",
    SKIP_MALFORMED: "malformed_hand_fields",
}

# The source schemas the conversion functions below produce, defined beside
# them so the schema and the code that fills it cannot drift apart. Fixed
# regardless of which cameras are configured: head/controller/hand tracking
# is always recordable once a capture attempt is accepted.
PICO_CONTROLLER_SPEC = NumericSourceSpec(
    PICO_CONTROLLER_SOURCE,
    (
        FieldSpec("head_pose", "float64", (4, 4)),
        FieldSpec("left_pose", "float64", (4, 4)),
        FieldSpec("right_pose", "float64", (4, 4)),
        FieldSpec("left_trigger", "float64"),
        FieldSpec("right_trigger", "float64"),
        FieldSpec("a_button", "bool"),
        FieldSpec("b_button", "bool"),
        FieldSpec("x_button", "bool"),
        FieldSpec("y_button", "bool"),
    ),
    "PicoTrackingFrame",
)
MANUS_GLOVE_SPEC = NumericSourceSpec(
    MANUS_GLOVE_SOURCE,
    (
        FieldSpec("left_hand_pose", "float64", (25, 4, 4)),
        FieldSpec("right_hand_pose", "float64", (25, 4, 4)),
        # The native per-joint validity behind each pose: an invalid joint's slot is zeroed, and only this mask
        # tells that apart from a genuinely valid pose that is zero. Slots follow the pose's joint order.
        FieldSpec("left_hand_joint_valid", "bool", (25,)),
        FieldSpec("right_hand_joint_valid", "bool", (25,)),
    ),
    "ManusFrame",
)
#: Glove layouts that takes on disk can have besides the one above: the hands alone, and the hands with the
#: raw fingertip sensors as transforms only. A take waiting with one of them is finished by it
#: (``ServiceConfig.earlier_layouts``). Each is written out in full and shares nothing with the specs above,
#: so that a field added to those cannot change a layout already on disk.
MANUS_GLOVE_EARLIER_SPECS = (
    NumericSourceSpec(
        MANUS_GLOVE_SOURCE,
        (
            FieldSpec("left_hand_pose", "float64", (25, 4, 4)),
            FieldSpec("right_hand_pose", "float64", (25, 4, 4)),
            FieldSpec("left_hand_joint_valid", "bool", (25,)),
            FieldSpec("right_hand_joint_valid", "bool", (25,)),
        ),
        "ManusFrame",
    ),
    NumericSourceSpec(
        MANUS_GLOVE_SOURCE,
        (
            FieldSpec("left_hand_pose", "float64", (25, 4, 4)),
            FieldSpec("right_hand_pose", "float64", (25, 4, 4)),
            FieldSpec("left_hand_joint_valid", "bool", (25,)),
            FieldSpec("right_hand_joint_valid", "bool", (25,)),
            FieldSpec("left_sensor_pose", "float64", (5, 4, 4)),
            FieldSpec("right_sensor_pose", "float64", (5, 4, 4)),
            FieldSpec("left_sensor_count", "int64"),
            FieldSpec("right_sensor_count", "int64"),
        ),
        "ManusFrame",
    ),
)
#: The glove source of a session that runs the Manus plugin: per hand, the raw fingertip sensors as transforms,
#: how many of them the glove reported, and the same sensors as sent (flat positions, flat ``[w, x, y, z]``
#: quaternions). Fields are only ever added at the end: a layout a take was written with is never reordered.
MANUS_GLOVE_SENSORS_SPEC = NumericSourceSpec(
    MANUS_GLOVE_SOURCE,
    (
        *MANUS_GLOVE_SPEC.fields,
        FieldSpec("left_sensor_pose", "float64", (5, 4, 4)),
        FieldSpec("right_sensor_pose", "float64", (5, 4, 4)),
        FieldSpec("left_sensor_count", "int64"),
        FieldSpec("right_sensor_count", "int64"),
        FieldSpec("left_sensor_position", "float64", (15,)),
        FieldSpec("right_sensor_position", "float64", (15,)),
        FieldSpec("left_sensor_orientation", "float64", (20,)),
        FieldSpec("right_sensor_orientation", "float64", (20,)),
    ),
    "ManusFrame",
)


def _pose_streams(spec: NumericSourceSpec) -> tuple[tuple[str, str], ...]:
    """The (source, field) of every field of ``spec`` that holds 4x4 transforms, alone or as an array of them."""
    return tuple((spec.name, f.name) for f in spec.fields if tuple(f.shape[-2:]) == (4, 4))


#: The pose fields the capture checks judge, read off the schemas above so the two cannot drift apart. A trigger
#: is a float too, but it rests at one value for a whole take, so only transforms are poses.
PICO_POSE_STREAMS = _pose_streams(PICO_CONTROLLER_SPEC)
MANUS_POSE_STREAMS = _pose_streams(MANUS_GLOVE_SPEC)
#: The fields a glove row holds both hands in. A row kept for the sensors while a wrist is untracked holds no
#: pose in one of them, and is not a row of the hands: a take needs a row with a pose in both.
MANUS_HAND_FIELDS = tuple(field for _source, field in MANUS_POSE_STREAMS)


class RecordingAdapterError(ValueError):
    """Raised when the actually-offered tracking descriptor doesn't match
    the fixed contract this adapter was written against -- a real
    incompatibility, not a business rejection; the caller should disable
    the profile rather than silently convert mismatched data."""


def validate_tracking_descriptor(descriptor: FrameDescription) -> None:
    """Confirms the native descriptor matches every assumption this
    module's conversion math depends on, once per capture attempt.
    ``descriptor.fields`` (wire ``FieldDescriptor`` instances, once
    reconstructed off the network) is compared against
    ``ic_tracking_v1_layout().fields`` -- the SAME ``FieldDescriptor``
    conversion of the authoritative ``IC_TRACKING_V1_FIELDS`` tuple that
    CaptureServer's own protocol module already defines for this exact
    purpose, not ``IC_TRACKING_V1_FIELDS`` directly (a tuple of the
    internal ``Field`` type, a different dataclass that can never compare
    equal to a wire ``FieldDescriptor``). ``FieldDescriptor`` is a frozen
    dataclass, so this single equality check still proves every field's
    name, dtype, shape AND offset match exactly."""
    p = capture_protocol
    problems: list[str] = []
    if descriptor.schema != p.TrackingSchema.IC_TRACKING_V1:
        problems.append(f"schema {descriptor.schema!r} != IC_TRACKING_V1")
    if descriptor.fields != p.ic_tracking_v1_layout().fields:
        problems.append("fields do not match the fixed ic_tracking_v1 layout this decoder assumes")
    if descriptor.payload_size != p.IC_TRACKING_V1_PAYLOAD_SIZE:
        problems.append(f"payload_size {descriptor.payload_size} != {p.IC_TRACKING_V1_PAYLOAD_SIZE}")
    if descriptor.quaternion_order != p.QuaternionOrder.XYZW:
        problems.append(f"quaternion_order {descriptor.quaternion_order!r} != XYZW")
    if descriptor.hand_joint_order != p.HandJointOrder.OPENXR_26:
        problems.append(f"hand_joint_order {descriptor.hand_joint_order!r} != OPENXR_26")
    if descriptor.position_unit != p.PositionUnit.METERS:
        problems.append(f"position_unit {descriptor.position_unit!r} != METERS")
    if descriptor.pose_representation != p.PoseRepresentation.POSITION_QUATERNION:
        problems.append(f"pose_representation {descriptor.pose_representation!r} != POSITION_QUATERNION")
    if descriptor.axes != p.Axes.RIGHT_HANDED_Y_UP_MINUS_Z_FORWARD:
        problems.append(f"axes {descriptor.axes!r} != RIGHT_HANDED_Y_UP_MINUS_Z_FORWARD")
    if problems:
        raise RecordingAdapterError(
            "tracking descriptor incompatible with recording conversion: " + "; ".join(problems)
        )


# --- pose/button/trigger conversion -----------------------------------------


def pose7d_to_matrix(position: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """Builds a float64 4x4 homogeneous transform from a position (3,) and
    an XYZW quaternion (4,) -- rotation in the top-left 3x3 block,
    translation as the last column. Caller must
    only call this for an already-validated (valid-bit-gated) pose --
    this never checks validity itself."""
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = Rotation.from_quat(np.asarray(quat_xyzw, dtype=np.float64)).as_matrix()
    t[:3, 3] = np.asarray(position, dtype=np.float64)
    return t


def convert_head_pose(tracking: dict[str, np.ndarray]) -> np.ndarray | None:
    """4x4 head pose, or ``None`` if ``head.is_valid`` is false this tick --
    the explicit validity bit is checked before reading position/orientation,
    never inferred from the resulting pose."""
    if not bool(tracking["head.is_valid"]):
        return None
    return pose7d_to_matrix(tracking["head.position"], tracking["head.orientation"])


def convert_controller_aim_pose(tracking: dict[str, np.ndarray], side: Side) -> np.ndarray | None:
    """4x4 controller AIM pose, or ``None`` if ``{side}.aim_is_valid`` is
    false this tick -- always AIM, never GRIP; the validity bit is checked
    first."""
    prefix = f"controller_{side}"
    if not bool(tracking[f"{prefix}.aim_is_valid"]):
        return None
    return pose7d_to_matrix(tracking[f"{prefix}.aim_position"], tracking[f"{prefix}.aim_orientation"])


def button_pressed(value: float) -> bool:
    """A strict ``> 0.5`` threshold on the wire's raw float click value."""
    return float(value) > 0.5


def build_pico_controller_fields(tracking: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    """One ``pico_controller`` row, or ``None`` if head or either
    controller is invalid this tick -- whole-source gating on the combined
    ``head_valid and left_valid and right_valid``; an omitted
    tick is a real, countable gap, never a fabricated/backfilled row."""
    head_pose = convert_head_pose(tracking)
    left_pose = convert_controller_aim_pose(tracking, "left")
    right_pose = convert_controller_aim_pose(tracking, "right")
    if head_pose is None or left_pose is None or right_pose is None:
        return None
    return {
        "head_pose": head_pose,
        "left_pose": left_pose,
        "right_pose": right_pose,
        "left_trigger": np.asarray(tracking["controller_left.trigger_value"], dtype=np.float64),
        "right_trigger": np.asarray(tracking["controller_right.trigger_value"], dtype=np.float64),
        "a_button": np.asarray(button_pressed(tracking["controller_right.primary_click"]), dtype=np.bool_),
        "b_button": np.asarray(button_pressed(tracking["controller_right.secondary_click"]), dtype=np.bool_),
        "x_button": np.asarray(button_pressed(tracking["controller_left.primary_click"]), dtype=np.bool_),
        "y_button": np.asarray(button_pressed(tracking["controller_left.secondary_click"]), dtype=np.bool_),
    }


# --- hand/glove conversion ---------------------------------------------------

#: The thumb-tip's slot in the 25-entry fingertip array -- the one joint
#: that gets its own extra Z rotation below.
_THUMB_TIP_SLOT = 4

#: OXR_TO_CASADI_R = Rz(90deg) . Ry(180deg): the fixed rotation from OpenXR's
#: hand-joint frame convention to the skeleton frame this module's outputs use.
_OXR_TO_CASADI_R = (
    Rotation.from_rotvec(np.pi / 2.0 * np.array([0.0, 0.0, 1.0]))
    * Rotation.from_rotvec(np.pi * np.array([0.0, 1.0, 0.0]))
).as_matrix()
_OXR_TO_CASADI_R_INV = np.linalg.inv(_OXR_TO_CASADI_R)

#: The neutral-tilt correction this conversion applies, in degrees, about the local
#: X axis after alignment -- a plain float constant, hardcoded rather than
#: imported per this module's no-native-runtime-import rule. Update this value by
#: hand if the correction this conversion needs ever changes.
_MANUS_NEUTRAL_TILT_CORRECTION_DEG = 0.0


def _joint_matrices_26(positions: np.ndarray, orientations: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(26,3) position + (26,4) XYZW quaternion + (26,) validity -> (26,4,4)
    float64 homogeneous transforms. Only VALID joints are ever passed
    through ``Rotation.from_quat`` -- an invalid joint's quaternion is
    unconstrained wire data (may be zero/non-normalized) and must never be
    converted at all, let alone raise. Invalid slots are filled with
    identity as a geometric placeholder only; validity itself is tracked
    separately by the caller and must never be re-derived from this
    array's content."""
    valid = np.asarray(valid, dtype=bool)
    out = np.tile(np.eye(4, dtype=np.float64), (26, 1, 1))
    if valid.any():
        quats = np.asarray(orientations, dtype=np.float64)[valid]
        out[valid, :3, :3] = Rotation.from_quat(quats).as_matrix()
        out[valid, :3, 3] = np.asarray(positions, dtype=np.float64)[valid]
    return out


def _hand_skip_reason(matrices_25: np.ndarray, valid_25: np.ndarray) -> int:
    """Why a hand cannot produce a row (a ``SKIP_*`` code), or ``SKIP_NONE`` when it can."""
    if matrices_25.shape != (25, 4, 4) or valid_25.shape != (25,):
        return SKIP_MALFORMED
    if not np.all(np.isfinite(matrices_25)):
        return SKIP_NON_FINITE
    if not valid_25[0]:
        return SKIP_WRIST_INVALID
    return SKIP_NONE


def oxr_fingertips_to_manus_skeleton(
    matrices_25: np.ndarray, valid_25: np.ndarray, hand: Side
) -> np.ndarray | None:
    """Wrist-relative Manus-skeleton conversion of a (25,4,4) fingertip
    array. ``valid_25`` is the
    explicit, already-known per-joint validity mask -- never inferred from
    whether a transform happens to look like zero/identity (a REAL,
    explicitly-valid identity or zero pose must be preserved as data, and
    an explicitly INVALID non-identity pose must never be treated as
    real). Returns ``None`` only when the wrist itself (``valid_25[0]``)
    is invalid -- without a real wrist there is no root frame to compute
    anything relative to; every other invalid joint is zeroed in the
    output rather than fabricated or held over from a previous tick."""
    pose = np.asarray(matrices_25, dtype=np.float64)
    valid = np.asarray(valid_25, dtype=bool)
    if _hand_skip_reason(pose, valid) != SKIP_NONE:
        return None

    root_pos = pose[0, :3, 3].copy()
    root_rot = pose[0, :3, :3].copy()
    align = _OXR_TO_CASADI_R

    relative_pos = (pose[:, :3, 3] - root_pos) @ root_rot
    relative_rot = root_rot.T @ pose[:, :3, :3]
    rotated_pos = relative_pos @ align.T
    rotated_rot = align @ relative_rot @ _OXR_TO_CASADI_R_INV

    rot_angle = 45.0 if hand == "left" else -45.0
    z_rot_mat = Rotation.from_rotvec(rot_angle / 180.0 * np.pi * np.array([0, 0, 1])).as_matrix()
    rotated_rot[_THUMB_TIP_SLOT] = rotated_rot[_THUMB_TIP_SLOT] @ z_rot_mat

    out = np.zeros((25, 4, 4), dtype=np.float64)
    out[:, 3, 3] = 1.0
    out[:, :3, :3] = rotated_rot
    out[:, :3, 3] = rotated_pos
    # Explicit invalid rows are zeroed using the REAL validity mask, never
    # a post-hoc "this looks like identity/zero" guess.
    out[~valid] = 0.0

    correction_sign = 1.0 if hand == "left" else -1.0
    t_correction = np.eye(4)
    t_correction[:3, :3] = Rotation.from_rotvec(
        correction_sign * np.radians(_MANUS_NEUTRAL_TILT_CORRECTION_DEG) * np.array([1, 0, 0])
    ).as_matrix()
    return np.matmul(t_correction[None], out)


def convert_hand_pose(tracking: dict[str, np.ndarray], side: Side) -> np.ndarray | None:
    """One hand's (25,4,4) Manus-skeleton pose from this tick's native
    ``hand_{side}.*`` fields, or ``None`` if the wrist is untracked this
    tick. Native OXR joints 1-25 (WRIST + 24 finger joints) map to
    fingertip slots 0-24 by a plain contiguous offset (every key maps to
    ``key - 1`` with no reordering) -- joint 0 (PALM) is dropped by a
    direct slice, not a permutation table."""
    return convert_hand(tracking, side)[0]


def convert_hand(tracking: dict[str, np.ndarray], side: Side) -> tuple[np.ndarray | None, np.ndarray, int]:
    """One hand as ``(pose, joint_valid, skip_reason)``.

    ``pose`` is as :func:`convert_hand_pose`; ``joint_valid`` is the native (25,) validity of the pose's joint
    slots; ``skip_reason`` is ``SKIP_NONE`` when there is a pose and otherwise why there is not.
    """
    prefix = f"hand_{side}"
    valid_26 = np.asarray(tracking[f"{prefix}.joint_valid"], dtype=bool)
    matrices_26 = _joint_matrices_26(
        tracking[f"{prefix}.joint_positions"], tracking[f"{prefix}.joint_orientations"], valid_26
    )
    pose = oxr_fingertips_to_manus_skeleton(matrices_26[1:], valid_26[1:], side)
    reason = SKIP_NONE if pose is not None else _hand_skip_reason(matrices_26[1:], valid_26[1:])
    return pose, valid_26[1:].copy(), reason


def build_manus_glove_row(
    tracking: dict[str, np.ndarray],
    sensors: bool = False,
) -> tuple[dict[str, np.ndarray] | None, tuple[int, int]]:
    """One glove row and per-hand reasons when the row is omitted.

    Without sensors both wrist frames are required. With them (a session that runs the Manus plugin) a row is
    kept when a glove reports them; a hand without its wrist frame then has zero pose and no valid output joint
    slots.
    """
    hands = {side: convert_hand(tracking, side) for side in ("left", "right")}
    counts = {side: 5 * int(tracking[f"manus_{side}.sensor_present"]) for side in hands} if sensors else {}
    # Raw sensors remain useful without a hand skeleton; otherwise the existing whole-row gate still holds.
    if any(hand[0] is None for hand in hands.values()) and not any(counts.values()):
        return None, (hands["left"][2], hands["right"][2])
    # Keep the existing field order as well as the default recording layout.
    row = {
        f"{side}_hand_pose": pose if pose is not None else np.zeros((25, 4, 4), dtype=np.float64)
        for side, (pose, _, _) in hands.items()
    }
    # Without a wrist frame no relative joint pose is valid, even when a native finger is tracked.
    row.update(
        {
            f"{side}_hand_joint_valid": valid if pose is not None else np.zeros(25, dtype=bool)
            for side, (pose, valid, _) in hands.items()
        }
    )
    if sensors:
        for side in hands:
            row[f"{side}_sensor_pose"] = convert_sensor_pose(tracking, side)
            row[f"{side}_sensor_count"] = np.int64(counts[side])
            row[f"{side}_sensor_position"], row[f"{side}_sensor_orientation"] = convert_sensor_values(
                tracking, side
            )
    return row, (SKIP_NONE, SKIP_NONE)


#: A sensor quaternion shorter than this is no rotation: it is recorded as a sensor without a value.
_NO_ROTATION = 1e-6


def usable_sensors(tracking: dict[str, np.ndarray], side: Side) -> np.ndarray:
    """Which of one glove's five sensors hold a value this tick, as a (5,) mask: none unless the glove reported
    them, and of a reported set those whose position and quaternion are finite and whose quaternion is a
    rotation. The rest are recorded as zero slots, so one bad sensor never fails the row or the take.

    ``{side}_sensor_count`` is not reduced for them: it stays what the glove reported, 5 or 0."""
    prefix = f"manus_{side}"
    # Placeholder values of an unreported set are not data.
    if not bool(tracking[f"{prefix}.sensor_present"]):
        return np.zeros(5, dtype=bool)
    positions = np.asarray(tracking[f"{prefix}.sensor_positions"], dtype=np.float64)
    quats = np.asarray(tracking[f"{prefix}.sensor_orientations"], dtype=np.float64)
    finite = np.isfinite(positions).all(axis=1) & np.isfinite(quats).all(axis=1)
    # Finite values can still be too large to have a length, and a quaternion without one cannot be made a
    # rotation. The norm is taken of finite rows only, so that it never meets a NaN.
    with np.errstate(over="ignore"):
        length = np.linalg.norm(np.where(finite[:, None], quats, 0.0), axis=1)
    return finite & np.isfinite(length) & (length > _NO_ROTATION)


def convert_sensor_pose(tracking: dict[str, np.ndarray], side: Side) -> np.ndarray:
    """One hand's (5,4,4) raw fingertip-sensor transforms in the Manus SDK frame, thumb to little finger. A
    sensor without a value (:func:`usable_sensors`) is all zero, like an invalid hand joint.

    The row carries the same sensors as sent too (:func:`convert_sensor_values`). These transforms are the
    form whose element-wise interpolation is sound: a rotation matrix has no second form, where the SDK flips
    a quaternion's sign between samples."""
    prefix = f"manus_{side}"
    pose = np.zeros((5, 4, 4), dtype=np.float64)
    usable = usable_sensors(tracking, side)
    # Only usable sensors are converted: a quaternion that is no rotation cannot be.
    if usable.any():
        quats = np.asarray(tracking[f"{prefix}.sensor_orientations"], dtype=np.float64)[usable]
        pose[usable, :3, :3] = Rotation.from_quat(quats).as_matrix()
        pose[usable, :3, 3] = np.asarray(tracking[f"{prefix}.sensor_positions"], dtype=np.float64)[usable]
        pose[usable, 3, 3] = 1.0
    return pose


def convert_sensor_values(tracking: dict[str, np.ndarray], side: Side) -> tuple[np.ndarray, np.ndarray]:
    """One hand's raw fingertip sensors as the glove sent them, thumb to little finger, in the Manus SDK frame:
    flat (15,) positions in metres and flat (20,) ``[w, x, y, z]`` quaternions.

    A sensor without a value (:func:`usable_sensors`) is zero in both: a zero quaternion is no rotation, so
    a reader cannot take the wire's placeholder, or a value that could not be used, for one."""
    prefix = f"manus_{side}"
    positions, quaternions = np.zeros((5, 3), dtype=np.float64), np.zeros((5, 4), dtype=np.float64)
    usable = usable_sensors(tracking, side)
    positions[usable] = np.asarray(tracking[f"{prefix}.sensor_positions"], dtype=np.float64)[usable]
    # The wire's quaternions are x, y, z, w.
    xyzw = np.asarray(tracking[f"{prefix}.sensor_orientations"], dtype=np.float64)
    quaternions[usable] = xyzw[usable][:, [3, 0, 1, 2]]
    return positions.reshape(15), quaternions.reshape(20)


def build_manus_glove_fields(
    tracking: dict[str, np.ndarray], sensors: bool = False
) -> dict[str, np.ndarray] | None:
    """The ``manus_glove`` row alone, or ``None`` when a hand is omitted; see :func:`build_manus_glove_row`."""
    return build_manus_glove_row(tracking, sensors)[0]


class TrackingSkipLog:
    """Ticks on which a hand produced no ``manus_glove`` row, as runs of consecutive tracking sequences.

    Written from the conversion thread and read after it has drained, so it takes its own lock. A run is
    ``[first_sequence, last_sequence, left_reason, right_reason, ticks]`` with ``SKIP_*`` reason codes; a tick
    whose sequence is unknown starts no run and is only counted in ``ticks_without_sequence``. Runs are capped so a
    tracker that never recovers cannot grow the take's metadata without bound; the per-side and reason totals
    count every skipped tick regardless.
    """

    MAX_RUNS = 10_000

    def __init__(self) -> None:
        """Start empty."""
        self._lock = threading.Lock()
        self._runs: list[list[int]] = []
        self._ticks = 0
        self._unsequenced = 0
        self._dropped_runs = 0
        self._totals: dict[str, dict[str, int]] = {"left": {}, "right": {}}

    def record(self, sequence: int | None, left_reason: int, right_reason: int) -> None:
        """Note one skipped tick, extending the last run when it continues it with the same reasons."""
        with self._lock:
            self._ticks += 1
            for side, reason in (("left", left_reason), ("right", right_reason)):
                if reason != SKIP_NONE:
                    name = SKIP_REASONS[reason]
                    self._totals[side][name] = self._totals[side].get(name, 0) + 1
            if sequence is None:
                self._unsequenced += 1
                return
            last = self._runs[-1] if self._runs else None
            if last is not None and last[1] + 1 == sequence and last[2:4] == [left_reason, right_reason]:
                last[1] = sequence
                last[4] += 1
            elif len(self._runs) < self.MAX_RUNS:
                self._runs.append([sequence, sequence, left_reason, right_reason, 1])
            else:
                self._dropped_runs += 1

    def summary(self) -> dict[str, Any]:
        """JSON-serializable evidence: the runs, totals per side and reason, and what was not itemised."""
        with self._lock:
            return {
                "unit": "tracking_frames",
                "run_fields": ["first_sequence", "last_sequence", "left_reason", "right_reason", "ticks"],
                "reasons": {str(code): name for code, name in SKIP_REASONS.items()},
                "ticks": self._ticks,
                "runs": [list(r) for r in self._runs],
                "itemised_runs_dropped": self._dropped_runs,
                "ticks_without_sequence": self._unsequenced,
                "by_side_and_reason": {side: dict(counts) for side, counts in self._totals.items()},
            }


def mock_tracking_sources(description: FrameDescription) -> frozenset[str]:
    """The recording sources fed by tracking groups the producer declared generated."""
    p = capture_protocol
    mock = set(description.mock_sources)
    names = set()
    if mock & {p.SourceType.HEAD, p.SourceType.CONTROLLERS}:
        names.add(PICO_CONTROLLER_SOURCE)
    if p.SourceType.HANDS in mock:
        names.add(MANUS_GLOVE_SOURCE)
    return frozenset(names)


def convert_capture_frame(
    frame: CaptureFrame,
    latency: Mapping[str, float] | None = None,
    skips: TrackingSkipLog | None = None,
    manus_plugin: bool = False,
) -> list[NumericSample]:
    """Decodes one raw tracking payload and converts it into zero, one or
    two ``NumericSample``s (``pico_controller``/``manus_glove``), each
    omitted entirely (not fabricated) when its own whole-row validity
    gate fails this tick. Caller is expected to have already validated
    the descriptor once per attempt (``validate_tracking_descriptor``) --
    this does not re-validate it per frame."""
    tracking = capture_protocol.decode_tracking_frame(frame.payload)
    poll_time = frame.capture_time_ns / 1e9
    receive_time = frame.receive_time_ns / 1e9
    latency = latency or {}
    # Host poll and connection continuity only: a device restart behind a live connection is not visible here.
    continuity = ("host_clock", frame.session_id)
    samples: list[NumericSample] = []
    pico_fields = build_pico_controller_fields(tracking)
    if pico_fields is not None:
        # A configured latency is taken off the poll time once, here: the saved time is the estimated event time.
        capture_time = poll_time - latency.get(PICO_CONTROLLER_SOURCE, 0.0)
        samples.append(
            NumericSample(
                PICO_CONTROLLER_SOURCE, capture_time, receive_time, pico_fields, continuity, frame.sequence
            )
        )
    manus_fields, skip_reasons = build_manus_glove_row(tracking, manus_plugin)
    if manus_fields is None and skips is not None:
        # Deliberate gating, kept with its sequence so it is not mistaken for a gap of unknown cause.
        skips.record(frame.sequence, *skip_reasons)
    if manus_fields is not None:
        capture_time = poll_time - latency.get(MANUS_GLOVE_SOURCE, 0.0)
        samples.append(
            NumericSample(MANUS_GLOVE_SOURCE, capture_time, receive_time, manus_fields, continuity, frame.sequence)
        )
    return samples


# --- bounded ingress queue/consumer -------------------------------------------

RawItem = CaptureFrame | VideoSample


def _raw_item_bytes(raw_item: RawItem) -> int:
    """The memory one queued raw item pins: the raw tracking blob or a decoded frame."""
    image = getattr(raw_item, "image", None)
    if image is not None:
        # A decoded frame (a VideoSample from LiveKit) pins its pixels, not a compressed payload.
        return image.nbytes
    return len(raw_item.payload)


def _raw_item_stage(raw_item: RawItem) -> tuple[str, str]:
    """``(source label, unit)`` an offered item is counted under: one tracking stream, each camera on its own."""
    if isinstance(raw_item, CaptureFrame):
        return "tracking", "tracking_frames"
    # Anything else is a decoded frame; ``offer`` must never raise, so an unknown shape is named by its type.
    return getattr(raw_item, "source", type(raw_item).__name__), "camera_frames"


def convert_raw_item(
    raw_item: RawItem,
    latency: Mapping[str, float] | None = None,
    skips: TrackingSkipLog | None = None,
    manus_plugin: bool = False,
) -> list[NumericSample | VideoSample]:
    """The default, real conversion dispatch -- CPU-bound (pose math), so ``RecordingIngress`` always runs this
    inside its bounded consumer (off the synchronous capture-callback path that
    calls ``offer()``), via a worker executor, never before the queue."""
    if isinstance(raw_item, CaptureFrame):
        return list(convert_capture_frame(raw_item, latency, skips, manus_plugin))
    if isinstance(raw_item, VideoSample):
        # Already a decoded frame with its capture time (LiveKit video): nothing to convert.
        return [raw_item]
    raise TypeError(f"unsupported raw item type: {type(raw_item).__name__}")


class RecordingIngress:
    """One bounded queue plus one owned consumer task, scoped to exactly
    ONE take: ``offer()`` queues a raw capture callback value (a
    ``CaptureFrame`` or decoded video frame) without blocking or doing any
    conversion itself; the consumer decodes/converts off the event loop
    thread (via an executor) and submits the result to the real service,
    retrying a FULL result within a bounded deadline (the same sample
    object every retry, never dropped/replaced silently). Any real
    failure anywhere in this pipeline (queue overflow, a FULL-retry
    timeout, a conversion/submission exception) is retained as this
    ingress's own owned ``failure`` fact, inspectable via the ``failure``
    property once ``stop()`` reports settlement -- there is no optional/
    best-effort failure channel.

    Scoped to one take deliberately: binding ``submit`` to one specific
    episode id (e.g.
    ``functools.partial(service.submit_sample, episode_id)``), once, is what
    pins every sample this ingress ever handles to the correct episode --
    a NEW take gets a NEW ``RecordingIngress`` instance, never a reused
    one, so delayed conversion work from an old take can never reach a
    replacement episode's gate.

    An ingress may be built before its take has an episode, to hold what
    capture delivers from the moment the take was asked for: it is then
    given its ``submit`` with ``bind()``, once, before ``start()``. Until
    it is started nothing consumes the queue, so what it holds is bounded
    by the queue's own limits and an overflow fails it like any other."""

    def __init__(
        self,
        *,
        submit: Callable[[NumericSample | VideoSample], object] | None = None,
        queue_capacity: int,
        queue_bytes: int | None = None,
        convert: Callable[[RawItem], list[NumericSample | VideoSample]] = convert_raw_item,
        full_retry_deadline_seconds: float = 2.0,
        full_retry_backoff_seconds: float = 0.01,
        in_flight_timeout_seconds: float = 30.0,
        on_failure: Callable[[str], None] | None = None,
    ) -> None:
        if queue_capacity <= 0:
            raise ValueError(f"queue_capacity must be positive, got {queue_capacity}")
        if queue_bytes is not None and queue_bytes <= 0:
            raise ValueError(f"queue_bytes must be positive, got {queue_bytes}")
        self._queue: asyncio.Queue[tuple[RawItem, int]] = asyncio.Queue(maxsize=queue_capacity)
        # Optional second bound, on the bytes the queued items pin. Camera frames vary by orders of magnitude
        # from tracking blobs, so a count alone either wastes memory or overflows on a short stall.
        self._queue_bytes = queue_bytes
        self._queued_bytes = 0
        self._submit = submit
        self._convert = convert
        self._full_retry_deadline_seconds = full_retry_deadline_seconds
        self._full_retry_backoff_seconds = full_retry_backoff_seconds
        # How long stop() waits, on top of its own queue-join deadline, for
        # one specific genuinely-stuck in-flight executor conversion to
        # finish before reporting itself as still unsettled (see stop()'s
        # own docstring) -- configurable so tests can exercise the
        # still-stuck path without a real 30s wait.
        self._in_flight_timeout_seconds = in_flight_timeout_seconds
        # Called synchronously, on the event loop thread, the first time
        # this ingress actually fails -- so a caller can settle a take
        # immediately on a mid-recording failure instead of waiting
        # indefinitely for an operator to eventually press Stop. Must
        # never block or raise.
        self._on_failure = on_failure
        self._active = True
        #: Items offered, and items refused because the queue or its byte budget was full.
        self.offered = 0
        self.rejected = 0
        # Per source label: [offered, rejected] and its unit, so a take's loss can be placed on one stream.
        self._by_source: dict[str, list[int]] = {}
        self._units: dict[str, str] = {}
        # Per recording source: rows the service accepted, and rows dropped after its FULL-retry deadline.
        self._rows_accepted: dict[str, int] = {}
        self._rows_dropped: dict[str, int] = {}
        self._failed_items = 0
        self._failure: str | None = None
        self._consumer_task: asyncio.Task[None] | None = None
        self._stopped = False

    @property
    def failure(self) -> str | None:
        """The first real failure this ingress ever hit, or ``None``."""
        return self._failure

    @property
    def bound(self) -> bool:
        """Whether this ingress has the take it feeds: its ``submit`` was given at construction or by ``bind``."""
        return self._submit is not None

    @property
    def accepting(self) -> bool:
        """Whether ``offer`` still queues what it is given: False once the ingress was closed or has failed."""
        return self._active

    def bind(
        self,
        submit: Callable[[NumericSample | VideoSample], object],
        on_failure: Callable[[str], None] | None = None,
    ) -> None:
        """Give an ingress built ahead of its take the episode it feeds, once and before ``start()``.

        ``on_failure`` is told of a failure from now on; one that happened while the ingress only held items
        is in ``failure``, for the caller to read before it binds.
        """
        if self._submit is not None:
            raise RuntimeError("this ingress already feeds a take")
        self._submit = submit
        self._on_failure = on_failure

    def _fail(self, message: str) -> None:
        # First diagnostic wins -- a cascade of follow-on errors after the
        # real cause must never overwrite it.
        first = self._failure is None
        if first:
            self._failure = message
        # A real failure closes admission immediately: continuing to
        # accept samples into a take already known to be broken would
        # just grow a queue nothing can make trustworthy again.
        self._active = False
        if first and self._on_failure is not None:
            self._on_failure(message)

    def offer(self, raw_item: RawItem) -> bool:
        """Non-blocking; called directly from a synchronous capture
        callback -- queues the RAW item only, no conversion here. Returns
        whether it was actually queued."""
        if not self._active:
            return False
        self.offered += 1
        label, unit = _raw_item_stage(raw_item)
        counts = self._by_source.setdefault(label, [0, 0])
        self._units[label] = unit
        counts[0] += 1
        size = _raw_item_bytes(raw_item) if self._queue_bytes is not None else 0
        if self._queue_bytes is not None and self._queued_bytes + size > self._queue_bytes:
            self.rejected += 1
            counts[1] += 1
            self._fail("ingress queue overflow (byte budget)")
            return False
        try:
            self._queue.put_nowait((raw_item, size))
        except asyncio.QueueFull:
            self.rejected += 1
            counts[1] += 1
            self._fail("ingress queue overflow")
            return False
        self._queued_bytes += size
        return True

    def counters(self) -> dict[str, Any]:
        """What this take's ingress counted, by stage, source and unit.

        ``offered`` and ``rejected`` count raw items per source (a tracking frame is one item and yields zero to
        two rows); ``rows`` counts the rows each recording source was handed to the service and the rows dropped
        after its retry deadline; ``failed_items`` counts items whose conversion or submission raised.
        """
        return {
            "offered": self.offered,
            "rejected": self.rejected,
            "by_source": {
                label: {"unit": self._units[label], "offered": offered, "rejected": rejected}
                for label, (offered, rejected) in self._by_source.items()
            },
            "rows": {
                source: {"accepted": accepted, "dropped": self._rows_dropped.get(source, 0)}
                for source, accepted in {**dict.fromkeys(self._rows_dropped, 0), **self._rows_accepted}.items()
            },
            "failed_items": self._failed_items,
        }

    async def start(self) -> None:
        """Begin consuming the queue, what was held before this included, in the order it was offered."""
        if self._submit is None:
            raise RuntimeError("an ingress is started once it has the take it feeds: call bind() first")
        if self._consumer_task is None:
            self._consumer_task = asyncio.create_task(self._run())

    def close(self) -> None:
        """Stops admitting further items -- idempotent. Already-queued/
        in-flight items are unaffected; see ``stop()``."""
        self._active = False

    async def stop(self) -> bool:
        """The ONE retirement call -- closes admission, then waits once,
        under a single overall budget, for the whole queue to genuinely
        finish, then cancels/joins the now-idle consumer task. Returns
        ``True`` only once this ingress is ACTUALLY confirmed settled --
        ``False`` if real work is still unresolved when the budget
        elapses, in which case the consumer task and queue are left
        exactly as they are (nothing cancelled/cleared) so a later
        ``stop()`` call can retry/rejoin the same still-unresolved work.
        Never marks itself settled on a mere timeout."""
        self.close()
        if self._stopped:
            return True
        if self._consumer_task is None:
            self._stopped = True
            return True
        budget = self._full_retry_deadline_seconds + self._in_flight_timeout_seconds
        try:
            await asyncio.wait_for(self._queue.join(), timeout=budget)
        except TimeoutError:
            self._fail(
                f"ingress did not settle before the stop deadline ({self._queue.qsize()} item(s) still queued)"
            )
            return False
        self._consumer_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._consumer_task
        self._consumer_task = None
        self._stopped = True
        return True

    async def _run(self) -> None:
        while True:
            raw_item, size = await self._queue.get()
            self._queued_bytes -= size
            try:
                loop = asyncio.get_event_loop()
                samples = await loop.run_in_executor(None, self._convert, raw_item)
                for sample in samples:
                    await self._submit_with_full_retry(sample)
            except Exception as exc:  # noqa: BLE001 -- must never kill this loop; see _fail's own doc
                self._failed_items += 1
                self._fail(str(exc))
            finally:
                self._queue.task_done()

    async def _submit_with_full_retry(self, sample: NumericSample | VideoSample) -> None:
        """Retries the exact same sample on FULL (never dropping/replacing
        it) until either it's accepted or a bounded deadline elapses, at
        which point this ingress records itself as failed -- a dropped
        sample is never silent, see ``_fail``."""
        loop = asyncio.get_event_loop()
        deadline = loop.time() + self._full_retry_deadline_seconds
        while True:
            result = self._submit(sample)
            if result.status is not SubmissionStatus.FULL:
                self._rows_accepted[sample.source] = self._rows_accepted.get(sample.source, 0) + 1
                return
            if loop.time() >= deadline:
                self._rows_dropped[sample.source] = self._rows_dropped.get(sample.source, 0) + 1
                self._fail(f"{sample.source}: FULL-retry deadline exceeded, sample dropped")
                return
            await asyncio.sleep(self._full_retry_backoff_seconds)
