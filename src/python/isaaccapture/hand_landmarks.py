# SPDX-FileCopyrightText: Copyright (c) 2026 Wuji Technology. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenXR joints in the 21-landmark order used by MediaPipe and MANO."""

from .schema import HandJoint

# OpenXR already follows MediaPipe order after dropping the palm and the
# four non-thumb metacarpals. Wuji's kMpToXr scatters these same rows.
_OMITTED = {
    HandJoint.PALM,
    HandJoint.INDEX_METACARPAL,
    HandJoint.MIDDLE_METACARPAL,
    HandJoint.RING_METACARPAL,
    HandJoint.LITTLE_METACARPAL,
}
OPENXR_LANDMARK_INDICES = tuple(
    i for i in range(int(HandJoint.NUM_JOINTS)) if HandJoint(i) not in _OMITTED
)
