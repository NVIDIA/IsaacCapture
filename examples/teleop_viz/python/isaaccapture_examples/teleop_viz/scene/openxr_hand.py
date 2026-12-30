# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bone table of the OpenXR hand skeleton (``XR_HAND_JOINT_*_EXT`` order)."""

from isaaccapture.retargeting_engine.tensor_types.indices import HandJointIndex as J


def _chain(*joints: J) -> tuple[tuple[int, int], ...]:
    return tuple((int(a), int(b)) for a, b in zip(joints, joints[1:]))


# Every finger hangs off the wrist; the palm joint has no bone.
OPENXR_HAND_BONES: tuple[tuple[int, int], ...] = (
    _chain(J.WRIST, J.THUMB_METACARPAL, J.THUMB_PROXIMAL, J.THUMB_DISTAL, J.THUMB_TIP)
    + _chain(
        J.WRIST,
        J.INDEX_METACARPAL,
        J.INDEX_PROXIMAL,
        J.INDEX_INTERMEDIATE,
        J.INDEX_DISTAL,
        J.INDEX_TIP,
    )
    + _chain(
        J.WRIST,
        J.MIDDLE_METACARPAL,
        J.MIDDLE_PROXIMAL,
        J.MIDDLE_INTERMEDIATE,
        J.MIDDLE_DISTAL,
        J.MIDDLE_TIP,
    )
    + _chain(
        J.WRIST,
        J.RING_METACARPAL,
        J.RING_PROXIMAL,
        J.RING_INTERMEDIATE,
        J.RING_DISTAL,
        J.RING_TIP,
    )
    + _chain(
        J.WRIST,
        J.LITTLE_METACARPAL,
        J.LITTLE_PROXIMAL,
        J.LITTLE_INTERMEDIATE,
        J.LITTLE_DISTAL,
        J.LITTLE_TIP,
    )
)
