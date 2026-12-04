# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight source → display orchestration for camera_viz.

Not a DAG framework — cameras feed the compositor directly. The renderer is the
only sink; sources are pull-based via ``latest()`` returning the freshest
GPU-resident frame (mailbox semantics matching QuadLayer's own 3-slot
internal mailbox).
"""

from .interface import (
    DISTORTION_MODELS,
    Frame,
    FrameSource,
    ImuSamples,
    PictureCalibration,
    SourceSpec,
    StereoCalibration,
)

# VizRunner and SourcesStuckError are exposed via a lazy attribute so importing ``pipeline``
# doesn't drag in ``isaaccapture.viz`` for sender-side code paths.
__all__ = [
    "DISTORTION_MODELS",
    "Frame",
    "FrameSource",
    "ImuSamples",
    "PictureCalibration",
    "SourceSpec",
    "SourcesStuckError",
    "StereoCalibration",
    "VizRunner",
]


def __getattr__(name: str):
    if name in ("SourcesStuckError", "VizRunner"):
        from . import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
