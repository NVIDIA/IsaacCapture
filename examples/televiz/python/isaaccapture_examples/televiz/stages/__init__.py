# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Processing stages: the tracker and the corrections applied to its pose.

The tracker's dependency is imported inside its stage, so the rest of the
pipeline stays importable without it.
"""

from __future__ import annotations

from ..pipeline.config import CorrectionsConfig, PoseConfig
from ..pipeline.mailbox import Mailbox
from ..pipeline.stage import Stage


def build_pose_stage(
    config: PoseConfig,
    frames_in: Mailbox,
    pose_out: Mailbox,
    *,
    corrections: CorrectionsConfig,
) -> Stage:
    """``config`` is the tracker; ``corrections`` is what is done to its
    pose before publishing. Required, so no caller drops it by omission."""
    if config.type == "cuvslam":
        from .pose_cuvslam import CuvslamPoseStage

        return CuvslamPoseStage(config, frames_in, pose_out, corrections=corrections)
    raise ValueError(f"unknown pose stage type: {config.type}")
