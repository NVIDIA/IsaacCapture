# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline core: data contracts, latest-wins mailboxes between stage
threads, stage lifecycle and statistics. It is not a general dataflow
framework."""

from .mailbox import Mailbox
from .messages import CameraModel, PoseFlags, PoseSample, StereoFrame, TrackedFrame
from .pipeline import Pipeline
from .stage import Stage

__all__ = [
    "CameraModel",
    "Mailbox",
    "Pipeline",
    "PoseFlags",
    "PoseSample",
    "Stage",
    "StereoFrame",
    "TrackedFrame",
]
