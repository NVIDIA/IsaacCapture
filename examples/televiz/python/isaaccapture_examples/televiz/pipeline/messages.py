# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data contracts flowing between pipeline stages.

- Image tensors are device tensors exposing ``__cuda_array_interface__``.
  Tests may substitute NumPy arrays; the render stage needs device memory.
- Timestamps are int64 nanoseconds in the sensor's clock. ``timestamp_ns``
  equality is the join key between an image and its pose, so no stage may
  rewrite it.
- Transforms are 4x4 float64 NumPy arrays named ``T_a_from_b``: they map
  points in frame ``b`` to frame ``a``.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """Pinhole intrinsics of a rectified camera image."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def as_matrix(self) -> np.ndarray:
        """3x3 intrinsics matrix K."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


class PoseFlags(enum.Flag):
    """Quality and provenance flags on a PoseSample."""

    NONE = 0
    #: The pose is the tracker's for this frame. Without it the sample
    #: repeats the pose last published: tracking is lost, unless UP_PENDING
    #: says otherwise.
    TRACKING_OK = enum.auto()
    VO_FALLBACK = enum.auto()  # SLAM degraded; odometry emitted instead
    SLAM_CORRECTED = enum.auto()  # the pose reflects a loop-closure correction
    #: The map frame's vertical is certified true: the IMU gravity aligner
    #: completed. A consumer may then constrain a map-to-XR alignment to
    #: heading and position (viewpoint.latch gravity).
    GRAVITY_ALIGNED = enum.auto()
    #: The map gauge changed on this frame: a correction passed through, or
    #: the tracker re-originated. Unlike SLAM_CORRECTED this is a one-frame
    #: edge; a consumer holding history in the old gauge must reset it.
    DISCONTINUITY = enum.auto()
    #: The tracker has a pose for this frame, but the up direction is still
    #: being measured, so the sample repeats the pose last published.
    UP_PENDING = enum.auto()
    #: The map this pose is in began at the operator's recenter, which
    #: starts the tracker over. A map without it began by itself: the first
    #: one, or that of a recording that started over.
    RECENTERED = enum.auto()


@dataclass(frozen=True)
class StereoFrame:
    """Camera source -> pose stage, render stage.

    ``left``/``right`` are rectified (H, W) uint8 images in the left and
    right rectified camera frames. ``color``/``color_right`` are the
    textures, (H, W, 4) RGBA8, of the same two cameras.

    The arrays are this frame's alone and complete when it is published.
    Their memory is handed out again once nothing holds the frame, so a
    reader finishes its GPU work on them before it lets the frame go.
    """

    left: Any
    right: Any
    timestamp_ns: int
    seq: int
    left_model: CameraModel
    baseline_m: float
    color: Optional[Any] = None
    color_right: Optional[Any] = None
    #: Intrinsics of ``color`` when it comes from a camera of its own, one
    #: that is not the left camera. Its image is oriented like the left
    #: rectified camera's. None means ``color`` is the left camera's image.
    color_model: Optional[CameraModel] = None
    #: The CUDA stream a reader waits on before it reads: 0, none, as the
    #: producer has finished writing.
    stream: int = 0
    #: Accelerometer samples since the previous frame, (N, 3) float64 m/s^2
    #: in the IMU frame. Specific force: at rest it reads +9.81 upward.
    #: None when the source has no IMU.
    imu_accel: Optional[Any] = None
    #: 3x3 rotation, left rectified camera <- IMU. None without an IMU.
    R_cam_from_imu: Optional[Any] = None
    #: time.monotonic_ns() on this machine when the grab arrived. For the
    #: latency statistics only, never a join key.
    host_recv_ns: Optional[int] = None
    #: How often the stream started over before this frame, as a recording
    #: that loops does: nothing before a restart continues into the frames
    #: after it. A count, because a mark on the first frame after a restart
    #: is lost to a consumer that skips that frame.
    restarts: int = 0


@dataclass(frozen=True)
class TrackedFrame:
    """Tracker -> pose corrections: what the tracker made of one frame.

    The poses are the tracker's own, 4x4 camera poses in its map frame,
    before any alignment. ``odometry`` is None when tracking is lost.
    ``slam`` is the map-corrected pose when the tracker has one. The IMU
    fields are copied from the StereoFrame for the corrections to read.
    """

    timestamp_ns: int  # the frame's own: becomes the PoseSample join key
    odometry: Optional[np.ndarray]
    slam: Optional[np.ndarray] = None
    imu_accel: Optional[Any] = None
    R_cam_from_imu: Optional[Any] = None


@dataclass(frozen=True)
class PoseSample:
    """Pose stage -> render stage.

    ``T_map_from_cam`` is the left rectified camera's pose in the map
    frame. ``timestamp_ns`` is the StereoFrame's, unchanged.
    """

    timestamp_ns: int
    seq: int
    T_map_from_cam: np.ndarray
    flags: PoseFlags = PoseFlags.NONE
    #: How many maps the tracker began before the one this pose is in. A
    #: count, like ``StereoFrame.restarts``: the DISCONTINUITY mark on a new
    #: map's first pose is lost to a consumer that skips that sample.
    restarts: int = 0
