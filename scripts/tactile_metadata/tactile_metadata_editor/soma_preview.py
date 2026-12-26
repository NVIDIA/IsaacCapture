# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit static controls and live OpenXR samples with independent optimizer state."""

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from isaaccapture.soma.fitting import FrameFitter, to_landmarks

from . import geometry as geo, hand_model
from .mesh_editing import Surface
from .sdk import MAX_AGE_S

FIT_STEPS = 10


def _inputs(hand):
    points, weights, _ = to_landmarks(
        hand["positions"], hand["orientations"], hand["is_valid"]
    )
    return (points, weights), geo.hand_segments(
        hand, geo.VISUALIZATION_FROM_HAND, skip_invalid_poses=True
    )


def _surface(model, fit, landmarks, joints):
    return Surface(
        model,
        fit.vertices_m @ geo.VISUALIZATION_FROM_HAND[:3, :3].T,
        joints,
        landmarks=landmarks,
    )


class StaticHand:
    """One slider pose shared by editing and preview."""

    def __init__(self, model, closure=0.0):
        self.model = model
        self._fitter = FrameFitter.from_model(model, steps=FIT_STEPS)
        self.closure = None
        self.set_closure(closure)

    def set_closure(self, closure):
        if not 0 <= closure <= 1:
            raise ValueError("Hand closure must be between 0 and 1")
        if closure == self.closure:
            return
        poses = hand_model.hand_poses(self.model.hand_side, closure)
        positions, orientations = zip(*poses)
        landmarks, joints = _inputs(
            dict(
                positions=positions,
                orientations=orientations,
                is_valid=np.ones(len(poses), bool),
            )
        )
        self.surface = self.fit_surface(landmarks, joints)
        self.closure = closure

    def fit_surface(self, landmarks, joints):
        # Slider poses and LOD changes must not depend on a previous fit.
        self._fitter.reset()
        fit = self._fitter.fit(*landmarks, self.model.hand_side, 0)
        if fit.error:
            raise ValueError(fit.error)
        return _surface(self.model, fit, landmarks, joints)


class SomaPreview:
    def __init__(self, model):
        self._model = model
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="soma-fit"
        )
        self._fitter = self._running = self._last_poll = None
        self._timestamp = 0.0
        self.reset()

    def reset(self, message="Waiting for hand tracking"):
        self._restart = True
        self._pending = self.fit = self.forces = self._pose = None
        self.status = message

    def close(self):
        self.reset()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _solve(self, frame, pose, restart):
        if self._fitter is None:
            self._fitter = FrameFitter.from_model(self._model, steps=FIT_STEPS)
        elif restart:
            self._fitter.reset()
        landmarks, _ = pose
        return (
            frame,
            pose,
            self._fitter.fit(*landmarks, self._model.hand_side, frame["poll_id"]),
        )

    def _publish(self, source, pose, result, key, count):
        self._pose = pose
        self.fit = None if result.error else result
        self._timestamp = source["read_time"]
        self.forces = None
        self.status = result.error or "Tracking hand"
        if self.fit is not None and key:
            if source["metadata"] != key:
                self.status = "Tracking hand. Waiting for matching tactile metadata."
                return
            forces = np.asarray(source["forces"], dtype=float)
            if forces.shape == (count, 3) and np.isfinite(forces).all():
                self.forces = forces
                self._force_time = source["force_time"]
                self.status = "Tracking hand and tactile forces"

    def surface(self, previous):
        # Only display the joints that produced this fit. Hold missing joint
        # markers at their last valid poses without feeding them to the solver.
        landmarks, segments = self._pose
        tracked = {segment.joint: segment for segment in segments}
        joints = [tracked.get(old.joint, old) for old in previous.joints]
        return _surface(self._model, self.fit, landmarks, joints)

    def update(self, frame, key, count):
        now = time.monotonic()
        if not frame or now - frame["read_time"] > MAX_AGE_S:
            self.reset("Waiting for fresh tracking")
            return
        if frame["poll_id"] != self._last_poll:
            self._last_poll = frame["poll_id"]
            hand = frame["hand"]
            if not hand:
                self.reset("Hand tracking lost")
                return
            try:
                self._pending = frame, _inputs(hand)
            except (ValueError, TypeError, KeyError) as exc:
                self.reset(str(exc))
                return

        if self.fit is not None and now - self._timestamp > MAX_AGE_S:
            self.fit = self.forces = None
            self.status = "Fit expired"
        if self._running is not None and self._running.done():
            future, self._running = self._running, None
            # A reset invalidates the sole outstanding job, including its errors.
            if not self._restart:
                try:
                    source, pose, result = future.result()
                except Exception as exc:
                    self.reset(f"Fit failed: {exc}")
                    return
                if now - source["read_time"] <= MAX_AGE_S:
                    self._publish(source, pose, result, key, count)
        if self.forces is not None and now - self._force_time >= MAX_AGE_S:
            self.forces = None
            self.status = "Tracking hand"
        if self._running is None and self._pending is not None:
            self._running = self._executor.submit(
                self._solve, *self._pending, self._restart
            )
            self._restart = False
            self._pending = None
