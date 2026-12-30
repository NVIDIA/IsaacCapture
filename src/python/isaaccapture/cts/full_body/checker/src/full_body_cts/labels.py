# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The full-body script's step labels, read through ``cts_common.labels``."""

from __future__ import annotations

from cts_common.labels import SIDECAR_SUFFIX, Defect, Step
from cts_common.labels import StepTimeline as _StepTimeline

__all__ = [
    "SCRIPT",
    "SIDECAR_SUFFIX",
    "STILL_LABELS",
    "Defect",
    "Step",
    "StepTimeline",
]

# The steps of a recorded take, in performed order; ../../../capture/session.py cues them.
SCRIPT: tuple[str, ...] = (
    "a_pose_still",
    "t_pose_hold_open",
    "neutral_stance",
    "left_arm_raise",
    "right_arm_raise",
    "left_leg_raise",
    "right_leg_raise",
    "squat_x2",
    "march_in_place",
    "t_pose_hold_close",
)

STILL_LABELS = frozenset(
    {"a_pose_still", "t_pose_hold_open", "neutral_stance", "t_pose_hold_close"}
)


class StepTimeline(_StepTimeline):
    still_labels = STILL_LABELS
