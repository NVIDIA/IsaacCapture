# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The camera: one stage that publishes StereoFrame and reads no mailbox.

The camera itself is opened by the camera_viz example's code; see
``stereo_camera``.
"""

from __future__ import annotations

from ..pipeline.config import SourceConfig
from ..pipeline.mailbox import Mailbox
from ..pipeline.stage import Stage


def build_source(
    config: SourceConfig, frames_out: Mailbox, *, imu: bool = False
) -> Stage:
    """The camera stage. ``imu`` asks a camera that has an IMU to read it."""
    from .stereo_camera import StereoCameraStage

    return StereoCameraStage(config, frames_out, imu=imu)
