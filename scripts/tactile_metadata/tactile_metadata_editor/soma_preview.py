# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import html
import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import geometry

if TYPE_CHECKING:
    from soma_sequence_fit.live import FrameFit, FrameFitter

LOG = logging.getLogger("isaaccapture.tactile_metadata.soma")
MAX_FRAME_AGE = 0.5


@dataclass(frozen=True)
class _FitRequest:
    generation: int
    frame_id: float
    side: str
    points: np.ndarray
    confidence: np.ndarray
    live: bool

    def matches(self, points: np.ndarray, confidence: np.ndarray) -> bool:
        return np.array_equal(self.confidence, confidence) and np.allclose(
            self.points, points, atol=1e-6, rtol=0
        )


@dataclass(frozen=True)
class _Completion:
    request: _FitRequest
    fit: FrameFit | None
    error: str = ""


class _FitWorker:
    def __init__(self, fitters: dict[str, FrameFitter]):
        self._condition = threading.Condition()
        self._pending: _FitRequest | None = None
        self._result: _Completion | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, args=(fitters,), name="SOMA hand fit"
        )
        self._thread.start()

    def submit(self, frame: _FitRequest | None):
        with self._condition:
            self._pending = frame
            self._condition.notify()

    def take(self) -> _Completion | None:
        with self._condition:
            result, self._result = self._result, None
            return result

    def close(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._result = None
            self._condition.notify()
        self._thread.join()

    def _run(self, fitters: dict[str, FrameFitter]):
        generation = None
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed or self._pending is not None
                )
                if self._closed:
                    return
                request, self._pending = self._pending, None
            fitter = fitters[request.side]
            try:
                if request.generation != generation:
                    fitter.reset()
                    generation = request.generation
                fit = fitter.fit(
                    request.points, request.confidence, request.side, request.frame_id
                )
                result = _Completion(request, fit)
            except Exception as exc:
                LOG.exception("SOMA hand fit failed for frame %s", request.frame_id)
                result = _Completion(request, None, str(exc))
            with self._condition:
                if not self._closed:
                    self._result = result


class SomaPreview:
    def __init__(self, assets, device: str, side: str):
        try:
            from soma_sequence_fit.live import FrameFitter, usable_keypoints
        except ImportError as exc:
            raise ImportError(
                "The editor requires the SOMA converter. Install the local "
                f"keypoint_2_soma_converter package as described in the editor README. ({exc})"
            ) from exc

        self._usable_keypoints = usable_keypoints
        self._fitters = {}
        self._references = {}
        for hand_side in (side, "right" if side == "left" else "left"):
            fitter = FrameFitter(assets, hand_side, device)
            reference = fitter.reference(*geometry.reference_keypoints(hand_side))
            if not reference.valid:
                raise RuntimeError(
                    f"Could not evaluate the {hand_side} SOMA reference mesh"
                )
            self._fitters[hand_side] = fitter
            self._references[hand_side] = reference
        self._generation = 0
        self._worker: _FitWorker | None = None
        self._source = None
        self._request: _FitRequest | None = None
        self._failed = False
        self._fitted: dict[tuple[str, str], _Completion] = {}
        self._mesh = self._references[side]
        self._handle = None
        self._drawn = None
        self._alignment = None
        self.status = "Reference mesh"

    def close(self):
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def _inactive_status(self, message: str):
        suffix = "reference mesh" if self._mesh.frame_id is None else "last fitted mesh"
        self.status = f"{message} ({suffix})"

    def update(self, source, segments, alignment, live_time, live_problem):
        mode, side, _ = source
        view = (mode, side)
        cached = self._fitted.get(view)
        if source != self._source:
            self._cancel_pending()
            self._source = source
            self._mesh = self._references[side] if cached is None else cached.fit
        if live_problem is not None:
            self._invalidate(live_problem)
            return
        try:
            points, confidence = geometry.segment_keypoints(segments, alignment)
        except (TypeError, ValueError) as exc:
            self._invalidate(html.escape(str(exc)))
            return
        if not self._usable_keypoints(points, confidence):
            self._invalidate(
                "Insufficient hand landmarks" if segments else "No hand segments"
            )
            return

        label = "Live" if live_time is not None else mode
        if live_time is not None and self._worker is not None:
            # Present completed live work before considering the newest input.
            self._accept(self._worker.take(), view, label)
            cached = self._fitted.get(view)
        if cached is not None and cached.request.matches(points, confidence):
            if self._request is not None and self._request is not cached.request:
                self._cancel_pending()
            self.status = f"{label} fit"
            return

        request = self._request
        retry = self._failed and live_time is not None and live_time != request.frame_id
        if request is None or not request.matches(points, confidence) or retry:
            self._request = _FitRequest(
                self._generation,
                time.monotonic() if live_time is None else live_time,
                side,
                points,
                confidence,
                live_time is not None,
            )
            if self._worker is None:
                self._worker = _FitWorker(self._fitters)
            self._worker.submit(self._request)
            self._failed = False
            if (
                live_time is None
                or self._mesh.frame_id is None
                or self.status != "Live fit"
            ):
                self._inactive_status(f"Fitting {label.lower()} hand")
        if live_time is None:
            self._accept(self._worker.take(), view, label)

    def _cancel_pending(self):
        self._generation += 1
        self._request = None
        self._failed = False
        if self._worker is not None:
            self._worker.submit(None)

    def _invalidate(self, reason: str):
        if self._request is not None:
            self._cancel_pending()
        self._inactive_status(reason)

    def _accept(self, result: _Completion | None, view: tuple[str, str], label: str):
        if result is None or result.request.generation != self._generation:
            return
        request = result.request
        if request.live:
            if time.monotonic() - request.frame_id > MAX_FRAME_AGE:
                if self._request is request:
                    self._failed = True
                    self._inactive_status("Waiting for fresh fit")
                return
        elif self._request is not request:
            return
        fit = result.fit
        if fit is None or not fit.valid:
            if self._request is request:
                self._failed = True
                message = (
                    f"Fit failed: {html.escape(result.error)}"
                    if result.error
                    else "Fit invalid"
                )
                self._inactive_status(message)
        elif fit.side == view[1] and fit.frame_id == request.frame_id:
            self._fitted[view] = result
            self._mesh = fit
            self.status = f"{label} fit"

    def draw(self, scene, alignment):
        if self._drawn is self._mesh and np.array_equal(alignment, self._alignment):
            return
        alignment = np.asarray(alignment, dtype=float)
        vertices = np.asarray(
            self._mesh.vertices @ alignment[:3, :3].T + alignment[:3, 3],
            dtype=np.float32,
        )
        if self._handle is None:
            self._handle = scene.add_mesh_simple(
                "/soma/hand",
                vertices,
                self._mesh.faces,
                color=(110, 175, 225),
                opacity=0.25,
                cast_shadow=False,
                receive_shadow=False,
            )
        else:
            if self._drawn.side != self._mesh.side:
                self._handle.faces = self._mesh.faces.astype(np.uint32)
            self._handle.vertices = vertices
        self._drawn, self._alignment = self._mesh, alignment.copy()
