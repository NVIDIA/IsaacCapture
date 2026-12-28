# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup gravity alignment from an accelerometer average.

For a short window after the first frame the pose stage holds publication
and accumulates the accelerometer samples riding on the camera frames. The
average, negated, is gravity. It is carried into the tracker's world
through the camera-IMU rotation and the current odometry rotation, and the
smallest rotation that puts it on map +Y (down) is composed onto the base
world alignment. The map is then level whatever the camera's starting tilt.

The camera must be nearly still during the window: the average is taken in
the IMU frame, so sustained acceleration or fast rotation biases it. The log
says so when the window opens, and warns when gravity turned in the IMU's
frame between the window's two halves. A source without an IMU disables the
aligner instead of blocking the pipeline.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger("isaaccapture.televiz.stages.gravity")

_GRAVITY_M_S2 = 9.80665
_MIN_SAMPLES = 10  # fewer than this is noise: disable instead of aligning
#: How far gravity may turn in the IMU's frame between the two halves of
#: the window before the camera counts as having moved.
_STILL_DEG = 3.0


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation R with R @ a/|a| = b/|b|."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        # Antiparallel: rotate 180 degrees about any axis orthogonal to a.
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    K = np.array(
        [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]],
        dtype=np.float64,
    )
    return np.eye(3) + K + K @ K / (1.0 + c)


class GravityAligner:
    """Accumulates ``frame.imu_accel`` for ``window_s`` after the first sample.

    ``update(frame)`` returns the state each frame:
      - ``"wait"``: measuring; the caller holds pose publication
      - ``"ready"``: the window is done with enough samples; call ``compose()``
      - ``"off"``: no or too few IMU samples; keep the base alignment
    """

    # How long to wait for the first sample beyond the window: an IMU
    # stream with its own connection may deliver nothing for the first
    # seconds although the camera has one.
    _GRACE_S = 5.0

    def __init__(self, window_s: float, base_align: np.ndarray) -> None:
        self._window_s = float(window_s)
        self._base = np.asarray(base_align, dtype=np.float64)
        self._R_cam_from_imu = None
        self._t0 = None  # first frame (grace anchor)
        self._n = 0
        self.restart()

    def restart(self, window_s: Optional[float] = None) -> None:
        """Measure anew, from the next frame, over ``window_s`` when one is
        given. The wait for an IMU that has delivered nothing goes on; it
        does not begin again."""
        window_s = self._window_s if window_s is None else float(window_s)
        self._window_ns = int(window_s * 1e9)
        self._grace_ns = self._window_ns + int(self._GRACE_S * 1e9)
        if self._n:
            self._t0 = None
        self._t_first = None  # first frame with samples (window anchor)
        self._sum = np.zeros(3, dtype=np.float64)
        self._n = 0
        # The same sum, split at the middle of the window.
        self._halves = np.zeros((2, 3), dtype=np.float64)
        self.state = "wait"

    def update(self, frame) -> str:
        if self.state != "wait":
            return self.state
        if self._t0 is None:
            self._t0 = frame.timestamp_ns
        accel = getattr(frame, "imu_accel", None)
        if accel is not None and len(accel):
            if self._t_first is None:
                self._t_first = frame.timestamp_ns
                log.info(
                    "gravity alignment: hold the camera still for %.1f s",
                    self._window_ns / 1e9,
                )
                # This batch holds what the IMU queued before the window
                # opened, from before the camera was held still: left out.
            else:
                a = np.asarray(accel, dtype=np.float64).reshape(-1, 3)
                self._sum += a.sum(axis=0)
                self._n += a.shape[0]
                late = frame.timestamp_ns - self._t_first >= self._window_ns // 2
                self._halves[int(late)] += a.sum(axis=0)
            if frame.R_cam_from_imu is not None:
                self._R_cam_from_imu = np.asarray(
                    frame.R_cam_from_imu, dtype=np.float64
                )
        elif self._t_first is None and frame.R_cam_from_imu is None:
            # The sources read an IMU only when they know its rotation, so a
            # frame without one says that no sample will come.
            self.state = "off"
            log.info(
                "gravity alignment: the camera has no IMU, disabled; the world "
                "stays level with the camera's first pose"
            )
            return self.state
        if self._t_first is not None:
            # The window runs from the first sample, so a slow IMU
            # connection delays the alignment instead of starving it.
            if frame.timestamp_ns - self._t_first >= self._window_ns:
                if self._n >= _MIN_SAMPLES:
                    self.state = "ready"
                else:
                    self.state = "off"
                    log.warning(
                        "gravity alignment: only %d IMU sample(s) in the %.1f s "
                        "window, disabled; the world stays level with the "
                        "camera's first pose",
                        self._n,
                        self._window_ns / 1e9,
                    )
        elif frame.timestamp_ns - self._t0 >= self._grace_ns:
            self.state = "off"
            log.warning(
                "gravity alignment: no IMU samples within %.1f s (the camera "
                "has no IMU, or its stream is down), disabled; the world "
                "stays level with the camera's first pose",
                self._grace_ns / 1e9,
            )
        return self.state

    def _moved_deg(self) -> float:
        """The angle between the accelerometer averages of the window's two
        halves: about zero for a camera that kept still."""
        first, second = self._halves
        lengths = np.linalg.norm(first) * np.linalg.norm(second)
        if lengths == 0.0:
            return 0.0
        return float(
            np.degrees(np.arccos(np.clip(first @ second / lengths, -1.0, 1.0)))
        )

    def compose(self, R_world_from_cam: np.ndarray) -> np.ndarray:
        """G @ base, where G maps measured gravity onto map +Y (down).

        ``R_world_from_cam`` is the tracker's current odometry rotation,
        before the base alignment. Returns None when the measurement is
        rejected; the caller must then not certify the vertical.
        """
        avg = self._sum / self._n
        mag = float(np.linalg.norm(avg))
        if not (0.7 * _GRAVITY_M_S2 <= mag <= 1.3 * _GRAVITY_M_S2):
            log.warning(
                "gravity alignment: |accel average| = %.2f m/s^2, expected "
                "about %.2f (was the camera moving?), rejected",
                mag,
                _GRAVITY_M_S2,
            )
            return None
        moved = self._moved_deg()
        if moved > _STILL_DEG:
            log.warning(
                "gravity alignment: the camera turned about %.0f deg while it was "
                "measured, so the world's vertical may be off by as much. Restart "
                "with the camera still for a level world",
                moved,
            )
        # The accelerometer measures specific force, the upward reaction.
        g_imu = -avg
        R_ci = self._R_cam_from_imu if self._R_cam_from_imu is not None else np.eye(3)
        g_cam = R_ci @ g_imu
        g_world = np.asarray(R_world_from_cam, dtype=np.float64) @ g_cam
        g_aligned = self._base[:3, :3] @ g_world
        G = np.eye(4)
        G[:3, :3] = rotation_between(g_aligned, np.array([0.0, 1.0, 0.0]))
        tilt = np.degrees(
            np.arccos(np.clip(g_aligned[1] / np.linalg.norm(g_aligned), -1.0, 1.0))
        )
        log.info(
            "gravity aligned from %d accel samples: |g| = %.2f m/s^2, "
            "start tilt of %.1f deg corrected",
            self._n,
            mag,
            tilt,
        )
        return G @ self._base
