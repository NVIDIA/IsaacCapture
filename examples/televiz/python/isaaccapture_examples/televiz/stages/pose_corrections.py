# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What is done to a tracker's pose before it is published.

A tracker only tracks: per camera frame it hands over its own pose, or
none. Everything between that and the published ``PoseSample`` happens
here, in one order:

1. Up direction, at startup. The tracker's map inherits the camera's
   attitude on the first frame. An ordered list of candidates may say
   which way is really up; the first that can, wins. Nothing is published
   while a candidate is deciding. With no candidate the camera is taken to
   be level on the first frame.
2. Tracking lost: no pose in, no pose out. The log says when it is lost
   and when it is back. The pose stage publishes such a frame under the
   pose last published.
3. Which pose: the tracker's map-corrected pose when it has one for this
   frame, else its odometry.

A tracker that starts a new map, as on a recording that started over or on
the operator's recenter, says so with :meth:`PoseCorrections.restart`: the
first pose published in the new map is marked as a discontinuity, and an up
direction that was measured is measured again.

The input is one plain record per frame (``TrackedFrame``), so a test or a
replay of recorded tracker output can call :meth:`PoseCorrections.apply`
without a tracker, a camera or a thread. A rig-specific correction, such
as one read from a robot's neck, is a further candidate or a further step.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ..pipeline.config import CorrectionsConfig
from ..pipeline.messages import PoseFlags, TrackedFrame

log = logging.getLogger("isaaccapture.televiz.stages.pose_corrections")

#: How many frames in a row must have a pose before tracking counts as
#: back. One is not enough: cuVSLAM given black images has no pose for
#: every second frame and repeats the pose it held for the others.
_BACK_FRAMES = 10

#: The window the up direction is measured over when the operator's recenter
#: starts the tracker over. Shorter than at start: the picture waits for it.
RECENTER_GRAVITY_S = 0.5


class PoseCorrections:
    """One instance per pose stage, used on that stage's thread only."""

    def __init__(
        self,
        corrections: CorrectionsConfig,
        base_align: np.ndarray,
    ) -> None:
        """``base_align`` turns the tracker's map frame into this app's map
        convention. It is also the world a rig gets when nothing can say
        which way is up."""
        self._base_align = np.asarray(base_align, dtype=np.float64)
        self._world_align = self._base_align
        self._up_certified = False  # a candidate measured which way is up
        self._up_rejected = False  # a candidate's measurement was refused
        self._new_map = False  # the next pose published is a new map's first

        # Who may say which way is up, in order: (name, aligner). An
        # aligner answers update(frame) -> "wait" | "ready" | "off" and,
        # once ready, compose(tracker rotation) -> the world alignment;
        # restart() makes it measure anew.
        self._up_candidates: list = []
        self._up_announced = False
        self._gravity_align_s = float(corrections.gravity_align_s)
        if corrections.gravity_align_s > 0:
            from .gravity import GravityAligner

            self._up_candidates.append(
                (
                    "the camera IMU",
                    GravityAligner(corrections.gravity_align_s, base_align),
                )
            )
        self._all_candidates = list(self._up_candidates)

        # One loss of tracking: when it began (None while tracking), its
        # frames without a pose, and the run of frames with one since.
        self._lost_since_ns: Optional[int] = None
        self._lost_frames = 0
        self._back_frames = 0
        self._back_since_ns = 0

    def apply(self, frame: TrackedFrame) -> Optional[tuple]:
        """Correct one tracked frame. Returns ``(T_map_from_cam, flags)``
        to publish, or None when nothing is to be published for it."""
        if self._up_candidates and not self._settle_up(frame):
            return None  # still deciding which way is up: hold
        if not self._up_announced:
            self._up_announced = True
            if not self._up_certified:
                log.info(
                    "up direction: assumed. The camera is taken to be level "
                    "on the first frame (no IMU alignment ran)"
                )
        self._report_tracking(frame)
        if frame.odometry is None:
            return None  # tracking lost: consumers keep their latest pose
        flags = PoseFlags.TRACKING_OK
        if self._new_map:
            self._new_map = False
            flags |= PoseFlags.DISCONTINUITY
        if self._up_certified:
            flags |= PoseFlags.GRAVITY_ALIGNED
        pose = frame.odometry
        if frame.slam is not None:
            pose = frame.slam
            flags |= PoseFlags.SLAM_CORRECTED
        return self._world_align @ pose, flags

    def restart(self, window_s: Optional[float] = None) -> None:
        """The tracker starts a new map with the next frame. ``window_s``
        shortens the window an up direction is measured over, to no more
        than the config's."""
        if window_s is not None:
            window_s = min(float(window_s), self._gravity_align_s)
        self._new_map = True
        if self._up_certified or self._up_rejected:
            # The old tracker's rotation carried the measurement into the
            # old map. It says nothing of this one: measure anew. So does a
            # candidate whose measurement was refused, as with the camera
            # moved: the new map is its next chance.
            self._up_certified = self._up_rejected = False
            self._world_align = self._base_align
            self._up_candidates = list(self._all_candidates)
        for _name, aligner in self._up_candidates:
            # A measurement under way must not span the two maps.
            aligner.restart(window_s)

    def _report_tracking(self, frame: TrackedFrame) -> None:
        """Log a loss of tracking when it begins and when it is over."""
        if frame.odometry is None:
            if self._lost_since_ns is None:
                self._lost_since_ns = frame.timestamp_ns
                self._lost_frames = 0
                log.warning(
                    "tracking lost: the picture holds its last pose until "
                    "tracking is back"
                )
            self._lost_frames += 1
            self._back_frames = 0
        elif self._lost_since_ns is not None:
            if self._back_frames == 0:
                self._back_since_ns = frame.timestamp_ns
            self._back_frames += 1
            if self._back_frames >= _BACK_FRAMES:
                log.info(
                    "tracking is back after %.1f s (%d frame%s without a pose)",
                    (self._back_since_ns - self._lost_since_ns) / 1e9,
                    self._lost_frames,
                    "" if self._lost_frames == 1 else "s",
                )
                self._lost_since_ns = None

    def _settle_up(self, frame: TrackedFrame) -> bool:
        """Advance the first candidate by one frame. True once the up
        direction is settled and this frame may be published."""
        name, aligner = self._up_candidates[0]
        state = aligner.update(frame)
        if state == "wait":
            return False  # measuring: the tracker keeps running, unpublished
        if state == "ready":
            if frame.odometry is None:
                # The measurement is in the camera's frame, and only the
                # tracker's rotation of that moment carries it to the
                # world. A later one would not match: measure anew.
                log.info(
                    "up direction: tracking was lost when %s finished "
                    "measuring; measuring again",
                    name,
                )
                aligner.restart()
                return False
            aligned = aligner.compose(frame.odometry[:3, :3])
            if aligned is not None:
                self._world_align = aligned
                self._up_certified = True
                self._up_candidates = []
                log.info("up direction: from %s", name)
                return True
            # Measurement rejected (the rig moved during the window): the
            # next candidate, if any, takes over.
            self._up_rejected = True
        self._up_candidates.pop(0)
        if self._up_candidates:
            log.info(
                "up direction: %s cannot say, trying %s",
                name,
                self._up_candidates[0][0],
            )
            return False  # the next candidate starts on the next frame
        return True
