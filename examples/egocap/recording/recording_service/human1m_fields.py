# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The take's private inputs and the pose and hand-joint math of a Human-1M row.

``T_A_B`` is the transform from frame B to frame A. With the camera pose ``W = T_world_head x T_head_camera``,
each hand joint is ``J = inverse(W) x T_world_controller x T_controller_glove x T_glove_joint x T_joint_basis``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .human1m_align import Bracket

#: Source slots of the 25-entry glove array that make the 21 delivered joints: wrist, then thumb to little finger.
JOINT_SLOTS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)
SIDES = ("left", "right")
PICO, MANUS = "pico_controller", "manus_glove"
#: The four label fields a take may declare unavailable.
HAND_LABEL_FIELDS = frozenset(f"{side}_hand_{kind}" for side in SIDES for kind in ("mask", "confidence"))


class Human1MError(RuntimeError):
    """The take cannot be delivered as a Human-1M shard."""


@dataclass(frozen=True)
class HandEvidence:
    """Independently prepared labels for one reference exposure: per side visibility (0 or 1) and confidence."""

    mask: Mapping[str, int]
    confidence: Mapping[str, float]


@dataclass(frozen=True)
class ViewIntrinsics:
    """One camera's intrinsics as the writer takes them, and the pixel size they describe."""

    model: str
    parameter_names: tuple[str, ...]
    values: tuple[float, ...]
    width: int
    height: int


@dataclass
class Human1MInputs:
    """Everything a take needs beyond its samples. Supplied privately; nothing here is operator input.

    Unavailable metadata is left out or None and becomes an explicit null in the shard. A missing transform or
    label that is neither supplied nor declared unavailable is reported by :meth:`missing`, and the take is
    refused before anything is written. Supplied transforms are the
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
    #: Where the take's calibration came from (file hashes, camera lag taken off); kept in its manifest evidence.
    provenance: Mapping[str, object] = field(default_factory=dict)
    #: Intrinsics by camera name; a camera not listed is delivered with an explicit null.
    intrinsics: Mapping[str, ViewIntrinsics] = field(default_factory=dict)
    #: Output fields this take has no source for, declared to the writer and left out of every row.
    unavailable_fields: frozenset[str] = frozenset()
    #: Asks for the shard's camera timing summary: camera source name -> (basis, reason). The basis is
    #: ``mapped_capture`` or ``capture`` for a documented capture clock, else ``unavailable`` with a reason.
    #: A camera not listed is ``unavailable`` for ``unknown_clock``. None means the summary is not requested.
    camera_time_basis: Mapping[str, tuple[str, str | None]] | None = None

    @property
    def labels_unavailable(self) -> bool:
        """Whether the take declares every hand label field unavailable, so no label source is needed."""
        return HAND_LABEL_FIELDS <= self.unavailable_fields

    def missing(self) -> list[str]:
        """What is absent, in a stable order; empty when rows can be delivered."""
        out = []
        if self.head_T_camera is None:
            out.append("head_camera_extrinsics")
        if self.controller_T_glove is None or any(s not in self.controller_T_glove for s in SIDES):
            out.append("controller_to_glove_offsets")
        if self.joint_basis is None:
            out.append("joint_basis")
        if self.unavailable_fields & HAND_LABEL_FIELDS and not self.labels_unavailable:
            # The four labels are one source: a take declares all of them unavailable or none.
            out.append("hand_label_fields (declare all four unavailable or none)")
        elif self.hand_evidence is None and not self.labels_unavailable:
            out.append("hand_visibility_and_confidence")
        return out


def source_gaps(numeric: Iterable[str], video: Iterable[str], reference: str) -> list[str]:
    """The recorded sources a take needs and lacks: the tracking sources and the reference camera. The one rule
    for admission (from the manifest) and for the recorder (from its context)."""
    have = set(numeric)
    gaps = [f"{name} source" for name in (PICO, MANUS) if name not in have]
    if reference not in set(video):
        gaps.append(f"reference camera {reference!r}")
    return gaps


def interpolate(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    """Rigid transforms ``weight`` of the way from ``a`` to ``b`` (one 4x4 or a stack): linear translation and
    shortest-arc rotation."""
    out = np.array(a)
    out[..., :3, 3] = (1.0 - weight) * a[..., :3, 3] + weight * b[..., :3, 3]
    ra, rb = Rotation.from_matrix(a[..., :3, :3]), Rotation.from_matrix(b[..., :3, :3])
    out[..., :3, :3] = (Rotation.from_rotvec((rb * ra.inv()).as_rotvec() * weight) * ra).as_matrix()
    return out


def pose_at(bracket: Bracket, name: str) -> np.ndarray:
    """The recorded 4x4 pose ``name`` at the row time."""
    first = np.asarray(bracket.before.fields[name], dtype=np.float64)
    if bracket.after is None:
        return first
    return interpolate(first, np.asarray(bracket.after.fields[name], dtype=np.float64), bracket.weight)


_SLOTS = list(JOINT_SLOTS)


def hand_joints(bracket: Bracket, side: str) -> np.ndarray | None:
    """The 21 delivered joint transforms of ``side`` at the row time, or None when the glove lost the whole hand.

    Raises ``ValueError`` when only some of the selected joints are valid, at either bracketing sample.
    """
    pose, valid = f"{side}_hand_pose", f"{side}_hand_joint_valid"
    ends = [bracket.before] if bracket.after is None else [bracket.before, bracket.after]
    checks = [np.asarray(e.fields[valid], dtype=bool)[_SLOTS] for e in ends]
    if not all(c.any() for c in checks):
        return None
    if not all(c.all() for c in checks):
        raise ValueError(f"{side}_hand_joints: some selected joints are not valid")
    poses = [np.asarray(e.fields[pose], dtype=np.float64)[_SLOTS] for e in ends]
    return poses[0] if bracket.after is None else interpolate(poses[0], poses[1], bracket.weight)


def in_camera(chain: np.ndarray, joints: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Joint positions and unit XYZW quaternions in the camera frame, through the 4x4 ``chain``."""
    transforms = chain @ joints @ basis
    return transforms[:, :3, 3], Rotation.from_matrix(transforms[:, :3, :3]).as_quat()
