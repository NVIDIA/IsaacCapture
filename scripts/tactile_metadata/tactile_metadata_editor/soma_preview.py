# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only the UI thread publishes completed fits. The worker owns the warm start."""

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from isaaccapture.soma.fitting import FrameFitter
from .sdk import MAX_AGE_S, to_landmarks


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
        self._pending = self.fit = self.forces = None
        self.status = message

    def close(self):
        self.reset()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _solve(self, frame, points, weights, restart):
        if self._fitter is None:
            self._fitter = FrameFitter.from_model(self._model)
        elif restart:
            self._fitter.reset()
        return frame, self._fitter.fit(
            points, weights, self._model.hand_side, frame["poll_id"]
        )

    def _publish(self, source, result, key, count):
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
                points, weights, _ = to_landmarks(
                    hand["positions"], hand["orientations"], hand["is_valid"]
                )
            except (ValueError, TypeError, KeyError) as exc:
                self.reset(str(exc))
                return
            if weights.sum() < 6:
                self.reset("Insufficient hand tracking")
                return
            self._pending = frame, points, weights

        if self.fit is not None and now - self._timestamp > MAX_AGE_S:
            self.fit = self.forces = None
            self.status = "Fit expired"
        if self._running is not None and self._running.done():
            future, self._running = self._running, None
            # A reset invalidates the sole outstanding job, including its errors.
            if not self._restart:
                try:
                    source, result = future.result()
                except Exception as exc:
                    self.reset(f"Fit failed: {exc}")
                    return
                if now - source["read_time"] <= MAX_AGE_S:
                    self._publish(source, result, key, count)
        if self.forces is not None and now - self._force_time >= MAX_AGE_S:
            self.forces = None
            self.status = "Tracking hand"
        if self._running is None and self._pending is not None:
            self._running = self._executor.submit(
                self._solve, *self._pending, self._restart
            )
            self._restart = False
            self._pending = None
