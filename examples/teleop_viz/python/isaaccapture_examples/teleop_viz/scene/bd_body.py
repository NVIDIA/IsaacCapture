# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bone table of the ``XR_BD_body_tracking`` skeleton (``BodyJointIndex`` order).

Every full-body vendor reports this layout, so one table draws them all.
"""

from isaaccapture.retargeting_engine.tensor_types.indices import BodyJointIndex as J

# Child joint -> parent joint, as listed in docs/source/device/body_tracking.
_PARENT: dict[J, J] = {
    J.LEFT_HIP: J.PELVIS,
    J.RIGHT_HIP: J.PELVIS,
    J.SPINE1: J.PELVIS,
    J.LEFT_KNEE: J.LEFT_HIP,
    J.RIGHT_KNEE: J.RIGHT_HIP,
    J.SPINE2: J.SPINE1,
    J.LEFT_ANKLE: J.LEFT_KNEE,
    J.RIGHT_ANKLE: J.RIGHT_KNEE,
    J.SPINE3: J.SPINE2,
    J.LEFT_FOOT: J.LEFT_ANKLE,
    J.RIGHT_FOOT: J.RIGHT_ANKLE,
    J.NECK: J.SPINE3,
    J.LEFT_COLLAR: J.SPINE3,
    J.RIGHT_COLLAR: J.SPINE3,
    J.HEAD: J.NECK,
    J.LEFT_SHOULDER: J.LEFT_COLLAR,
    J.RIGHT_SHOULDER: J.RIGHT_COLLAR,
    J.LEFT_ELBOW: J.LEFT_SHOULDER,
    J.RIGHT_ELBOW: J.RIGHT_SHOULDER,
    J.LEFT_WRIST: J.LEFT_ELBOW,
    J.RIGHT_WRIST: J.RIGHT_ELBOW,
    J.LEFT_HAND: J.LEFT_WRIST,
    J.RIGHT_HAND: J.RIGHT_WRIST,
}

# One (parent, child) bone per joint below the pelvis.
BD_BODY_BONES: tuple[tuple[int, int], ...] = tuple(
    (int(parent), int(child)) for child, parent in _PARENT.items()
)
