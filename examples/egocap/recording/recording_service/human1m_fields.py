# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The ten observation fields of a Human-1M row, computed from an aligned row and the take's private inputs.

``T_A_B`` is the transform from frame B to frame A. With the camera pose ``W = T_world_head x T_head_camera``,
each hand joint is ``J = inverse(W) x T_world_controller x T_controller_glove x T_glove_joint x T_joint_basis``.
Everything that cannot be established is reported as :class:`MissingEvidence` naming it; no value is guessed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .human1m_align import Bracket, Row
from .models import NumericSample

#: Source slots of the 25-entry glove array that make the 21 delivered joints: wrist, then thumb to little finger.
JOINT_SLOTS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)
SIDES = ("left", "right")
PICO, MANUS = "pico_controller", "manus_glove"


class MissingEvidence(RuntimeError):
    """An input the delivery needs is absent or unqualified. ``what`` names it."""

    def __init__(self, what: str, detail: str = "") -> None:
        """Name the missing input ``what``, with an optional ``detail``."""
        super().__init__(what + (f": {detail}" if detail else ""))
        self.what = what


@dataclass(frozen=True)
class HandEvidence:
    """Independently prepared labels for one reference exposure: per side visibility (0 or 1) and confidence."""

    mask: Mapping[str, int]
    confidence: Mapping[str, float]


@dataclass
class Human1MInputs:
    """Everything a take needs beyond its samples. Supplied privately; nothing here is operator input.

    Unavailable metadata is left out or None and becomes an explicit null in the shard. A missing transform or
    label makes row delivery impossible and is reported by :meth:`missing`. Supplied transforms are the
    qualified ones: nothing here defaults an unknown transform to identity.
    """

    metadata: Mapping[str, object] = field(default_factory=dict)
    calibration: Mapping[str, object] | None = None
    reference_view: str = "head"
    head_T_camera: np.ndarray | None = None
    controller_T_glove: Mapping[str, np.ndarray] | None = None
    joint_basis: np.ndarray | None = None
    #: Labels keyed by reference view, the exposure's continuity ``(scope, identity)`` and source sequence, so a
    #: restarted producer that reuses a sequence number is never matched to another segment's label; None means no
    #: label source exists.
    hand_evidence: Callable[[str, tuple[str, str | int] | None, int | None], HandEvidence | None] | None = None
    #: Video ID per camera name; a camera not listed is ``observation.images.<name>``, the reference ``main``.
    view_ids: Mapping[str, str] = field(default_factory=dict)
    offsets: Mapping[str, float] = field(default_factory=dict)

    def missing(self) -> list[str]:
        """What is absent, in a stable order; empty when rows can be delivered."""
        out = []
        if self.head_T_camera is None:
            out.append("head_camera_extrinsics")
        if self.controller_T_glove is None or any(s not in self.controller_T_glove for s in SIDES):
            out.append("controller_to_glove_offsets")
        if self.joint_basis is None:
            out.append("joint_basis")
        if self.hand_evidence is None:
            out.append("hand_visibility_and_confidence")
        return out


def _quat(matrix: np.ndarray) -> np.ndarray:
    """Normalized XYZW quaternion of the rotation part of a rigid 4x4."""
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return quat / np.linalg.norm(quat)


def interpolate(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    """The rigid transform ``weight`` of the way from ``a`` to ``b``: linear translation, shortest-arc SLERP."""
    out = np.eye(4)
    out[:3, 3] = (1.0 - weight) * a[:3, 3] + weight * b[:3, 3]
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])))
    out[:3, :3] = slerp([weight]).as_matrix()[0]
    return out


def _recorded_pose(sample: NumericSample, name: str) -> np.ndarray:
    """One recorded 4x4 pose, refusing the identity that the recorder writes for an untracked pose."""
    matrix = np.asarray(sample.fields[name], dtype=np.float64)
    if np.array_equal(matrix, np.eye(4)):
        # A refused row ends the take: nothing may stand in for a pose the device did not report.
        raise MissingEvidence(name, "untracked (identity placeholder)")
    return matrix


def _pose(bracket: Bracket, name: str) -> np.ndarray:
    """The pose ``name`` at the row time; either bracket endpoint being a placeholder refuses the row."""
    first = _recorded_pose(bracket.before, name)
    if bracket.after is None:
        return first
    return interpolate(first, _recorded_pose(bracket.after, name), bracket.weight)


_SLOTS = list(JOINT_SLOTS)


def _hand_joints(bracket: Bracket, side: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """The 21 delivered joint transforms of ``side``, their validity at the row time, and whether any is valid.

    A joint is valid only if it is valid at both bracketing samples. Its transform interpolates linearly in
    translation and along the shortest arc in rotation, in one batch for all joints.
    """
    pose, valid = f"{side}_hand_pose", f"{side}_hand_joint_valid"
    valid_a = np.asarray(bracket.before.fields[valid], dtype=bool)
    poses_a = np.asarray(bracket.before.fields[pose], dtype=np.float64)[_SLOTS]
    if bracket.after is None:
        return poses_a, valid_a[_SLOTS], bool(valid_a.any())
    valid_b = np.asarray(bracket.after.fields[valid], dtype=bool)
    both = valid_a & valid_b
    poses_b = np.asarray(bracket.after.fields[pose], dtype=np.float64)[_SLOTS]
    out = np.zeros_like(poses_a)
    out[:, 3, 3] = 1.0
    w = bracket.weight
    out[:, :3, 3] = (1.0 - w) * poses_a[:, :3, 3] + w * poses_b[:, :3, 3]
    # Rotations of invalid (zeroed) joints are not rotations; they are replaced before the batch conversion.
    ok = both[_SLOTS]
    rot_a = np.broadcast_to(np.eye(3), (21, 3, 3)).copy()
    rot_b = rot_a.copy()
    rot_a[ok], rot_b[ok] = poses_a[ok, :3, :3], poses_b[ok, :3, :3]
    ra, rb = Rotation.from_matrix(rot_a), Rotation.from_matrix(rot_b)
    out[:, :3, :3] = (Rotation.from_rotvec((rb * ra.inv()).as_rotvec() * w) * ra).as_matrix()
    return out, ok, bool(both.any())


def observation_fields(row: Row, inputs: Human1MInputs) -> dict[str, np.ndarray]:
    """The ten supplied fields of one row, as float32 arrays, or raise :class:`MissingEvidence`."""
    missing = inputs.missing()
    if missing:
        raise MissingEvidence(", ".join(missing))
    assert inputs.head_T_camera is not None and inputs.controller_T_glove is not None
    assert inputs.joint_basis is not None and inputs.hand_evidence is not None
    for source in (PICO, MANUS):
        if source not in row.numeric:
            raise MissingEvidence(f"{source} stream")
    exposure = row.reference
    label = inputs.hand_evidence(inputs.reference_view, exposure.continuity, exposure.source_sequence)
    if label is None or any(s not in label.mask or s not in label.confidence for s in SIDES):
        raise MissingEvidence(
            "hand_visibility_and_confidence",
            f"no label for exposure {exposure.continuity}/{exposure.source_sequence}",
        )
    pico, glove = row.numeric[PICO], row.numeric[MANUS]
    world_head = _pose(pico, "head_pose")
    camera = world_head @ np.asarray(inputs.head_T_camera, dtype=np.float64)
    camera_inverse = np.linalg.inv(camera)
    out: dict[str, np.ndarray] = {
        "observation.state.camera_position": camera[:3, 3].astype(np.float32),
        "observation.state.camera_rotation": _quat(camera).astype(np.float32),
    }
    basis = np.asarray(inputs.joint_basis, dtype=np.float64)
    for side in SIDES:
        mask, confidence = label.mask[side], float(label.confidence[side])
        if mask not in (0, 1) or not (math.isfinite(confidence) and 0.0 <= confidence <= 1.0):
            raise MissingEvidence("hand_visibility_and_confidence", f"{side}: label out of range")
        positions = np.zeros((21, 3), np.float32)
        rotations = np.zeros((21, 4), np.float32)
        # A zero-confidence hand carries no geometry whatever the glove reported (the format's zero sentinel).
        hand = _hand_joints(glove, side) if confidence != 0.0 else None
        if hand is not None and not hand[1].all():
            if hand[2]:
                raise MissingEvidence(f"{side}_hand_joints", "some selected joints are not valid")
            confidence, hand = 0.0, None  # a known whole-hand failure is the same sentinel
        if hand is not None:
            world_controller = _pose(pico, f"{side}_pose")
            chain = camera_inverse @ world_controller @ np.asarray(inputs.controller_T_glove[side])
            transforms = chain @ hand[0] @ basis
            positions[:] = transforms[:, :3, 3]
            quats = Rotation.from_matrix(transforms[:, :3, :3]).as_quat()
            rotations[:] = quats / np.linalg.norm(quats, axis=1, keepdims=True)
        out[f"observation.state.hand_{side}_cam"] = positions
        out[f"observation.state.hand_{side}_cam_rotation"] = rotations
        out[f"{side}_hand_mask"] = np.float32(mask)
        out[f"{side}_hand_confidence"] = np.float32(confidence)
    return out
