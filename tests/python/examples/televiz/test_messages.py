# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The records the stages hand each other (pipeline/messages.py)."""

from __future__ import annotations

import dataclasses

from isaaccapture_examples.televiz.pipeline.messages import CameraModel, StereoFrame

MODEL = CameraModel(width=640, height=400, fx=300.0, fy=300.0, cx=320.0, cy=200.0)


def test_a_frame_counts_how_often_its_stream_started_over():
    frame = StereoFrame(
        left=None, right=None, timestamp_ns=1, seq=0, left_model=MODEL, baseline_m=0.07
    )
    assert frame.restarts == 0  # a camera's stream goes on
    # A stage's own view of a frame, as the tracker's downsampled one, keeps it.
    after = dataclasses.replace(frame, restarts=2)
    assert dataclasses.replace(after, left="smaller").restarts == 2
