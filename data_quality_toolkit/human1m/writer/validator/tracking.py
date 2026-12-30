# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pose, hand and source-timing rules, evaluated per stored row on the writer thread.

Each rule reports its first occurrence per episode, so a long fault is one finding, not one per frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ...types import Interpolated, Measured
from .policy import CapturePolicy

CAMERA = ("observation.state.camera_position", "observation.state.camera_rotation")
#: Source keys of ``source_timing`` that carry a hand's measurement time.
HAND_SOURCES = {"left": "left_hand", "right": "right_hand"}
Emit = Callable[..., None]
#: Most ``timing.observation_gap`` findings reported for one episode.
MAX_GAP_REPORTS = 5


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_source_timing(source_timing: Any, timestamp: float) -> str | None:
    """A message for the first malformed entry of ``source_timing``, or None. Runs at every level."""
    if not isinstance(source_timing, Mapping):
        return "source_timing must be a mapping"
    for key, entry in source_timing.items():
        if not isinstance(key, str) or not key:
            return "source_timing keys must be nonempty strings"
        if entry is None:
            continue
        if isinstance(entry, Measured):
            if not _finite(entry.at):
                return f"{key}: Measured.at must be a finite number of seconds"
        elif isinstance(entry, Interpolated):
            if not (_finite(entry.before) and _finite(entry.after)):
                return f"{key}: Interpolated times must be finite numbers of seconds"
            if not entry.before < entry.after or not entry.before <= timestamp <= entry.after:
                return f"{key}: Interpolated needs before < after and before <= the frame timestamp <= after"
        else:
            return f"{key}: use Measured, Interpolated or None"
    return None


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    """The part of a stored row the tracking rules read, without the writer's callback."""
    fields = row["fields"]
    keep = list(CAMERA)
    for side in ("left", "right"):
        keep += [*_hand_fields(side), f"{side}_hand_confidence"]
    return {
        "fields": {name: fields[name] for name in keep if name in fields},
        "timestamp": row["timestamp"],
        "frame_index": row["frame_index"],
        "source_timing": row.get("source_timing") or {},
    }


def _hand_fields(side: str) -> tuple[str, str]:
    return f"observation.state.hand_{side}_cam", f"observation.state.hand_{side}_cam_rotation"


def _unit(quaternion: np.ndarray) -> np.ndarray:
    """``quaternion`` scaled to unit length; a zero quaternion stays zero."""
    norm = float(np.linalg.norm(quaternion))
    return quaternion / norm if norm > 0.0 else quaternion


class _Run:
    """A stretch of values that stay within a tolerance of its first value."""

    __slots__ = ("anchor", "start", "low", "high", "first", "last", "source")

    def __init__(self) -> None:
        self.anchor: np.ndarray | None = None
        self.start = 0.0
        self.low: np.ndarray | None = None
        self.high: np.ndarray | None = None
        self.first = 0.0
        self.last = 0.0
        self.source = ""

    def push(self, value: np.ndarray, ts: float, tolerance: float) -> float:
        """Add ``value`` at ``ts`` and return how long the current run has lasted."""
        if self.low is None:
            self.low, self.high, self.first = value.copy(), value.copy(), ts
        else:
            np.minimum(self.low, value, out=self.low)
            np.maximum(self.high, value, out=self.high)
        self.last = ts
        if self.anchor is None or np.max(np.abs(value - self.anchor)) > tolerance:
            self.anchor, self.start = value.copy(), ts
        return ts - self.start

    def reset(self) -> None:
        self.anchor = None

    def constant_span(self, tolerance: float) -> float:
        """Seconds covered by the values seen so far when their whole range is within ``tolerance``, else 0."""
        if self.low is None or float(np.max(self.high - self.low)) > tolerance:
            return 0.0
        return self.last - self.first


class EpisodeTracking:
    """Per-episode state of the tracking rules."""

    def __init__(self, policy: CapturePolicy, emit: Emit) -> None:
        self.policy = policy
        self._emit = emit
        self._reported: set[tuple[str, str]] = set()
        self._freeze_ref: tuple[np.ndarray, np.ndarray] | None = None
        self._freeze_since = 0.0
        self._runs: dict[str, _Run] = {}
        self._previous: tuple[int, float] | None = None
        self._gaps = 0
        self._live: dict[str, dict[str, Any]] = {}
        #: Per source key, ``(frame_index, earliest, latest)`` measurement time of the samples that built
        #: each frame. A measured sample has ``earliest == latest``; an interpolated one keeps its bracket.
        self.source_times: dict[str, list[tuple[int, float, float]]] = {}

    def _once(self, code: str, key: str) -> bool:
        if (code, key) in self._reported:
            return False
        self._reported.add((code, key))
        return True

    def observe(self, row: dict[str, Any]) -> None:
        fields, ts, index = row["fields"], row["timestamp"], row["frame_index"]
        timing = row.get("source_timing") or {}
        self._gap(ts, index)
        self._freeze(fields, ts, index)
        self._timing(timing, ts, index)
        for side in ("left", "right"):
            self._geometry(side, fields, index)
            self._hand(side, fields, timing, ts, index)
        self._flat(fields, ts, index)

    # -- observation cadence -----------------------------------------------------------------------------------
    def _gap(self, ts: float, index: int) -> None:
        previous, self._previous = self._previous, (index, ts)
        if previous is None:
            return
        interval = ts - previous[1]
        if interval > self.policy.observation_gap_s and self._gaps < MAX_GAP_REPORTS:
            self._gaps += 1
            self._emit(
                "timing.observation_gap",
                f"{interval:.3g} s passed between stored rows {previous[0]} and {index}",
                phase="observation", frame_index=index,
                observed=interval, expected=self.policy.observation_gap_s, unit="s",
            )  # fmt: skip

    # -- hand geometry -----------------------------------------------------------------------------------------
    def _geometry(self, side: str, fields: dict, index: int) -> None:
        """A measured positive confidence with every joint position exactly zero: geometry never filled."""
        confidence = fields.get(f"{side}_hand_confidence")
        if confidence is None or not float(confidence) > 0.0:
            return
        name = _hand_fields(side)[0]
        if name not in fields:
            return  # the episode declares the hand geometry unavailable
        if not np.any(fields[name]) and self._once("hand.geometry_missing", side):
            self._emit(
                "hand.geometry_missing",
                f"the {side} hand has confidence {float(confidence):.3g} but every joint position is zero",
                phase="observation", frame_index=index, source_id=HAND_SOURCES[side], field=name,
                observed="all zero", expected="measured joint positions",
            )  # fmt: skip

    # -- freeze ------------------------------------------------------------------------------------------------
    def _freeze(self, fields: dict, ts: float, index: int) -> None:
        if any(name not in fields for name in CAMERA):
            return  # the episode declares the camera pose unavailable
        if self._moved(fields):
            self._freeze_since = ts
            return
        held = ts - self._freeze_since
        if held > self.policy.freeze_s and self._once("tracking.freeze", "camera"):
            self._emit(
                "tracking.freeze",
                f"the camera pose has not changed for {held:.3g} s (comparison version "
                f"{int(self.policy.freeze_version)})",
                phase="observation", frame_index=index, source_id="camera", field=CAMERA[0],
                observed=held, expected=self.policy.freeze_s, unit="s",
                rule_version=int(self.policy.freeze_version),
            )  # fmt: skip

    def _moved(self, fields: dict) -> bool:
        """True when the camera pose left the run's first pose (which it then becomes) or no run exists yet.

        Version 2 compares position in metres and orientation as the rotation angle between unit quaternions,
        so ``q`` and ``-q`` are the same orientation. ``freeze_version`` 1 keeps the largest absolute component
        difference of position and quaternion together."""
        position, rotation = (fields[name].reshape(-1).astype(np.float64) for name in CAMERA)
        ref = self._freeze_ref
        if ref is None:
            self._freeze_ref = (position, rotation)
            return True
        if self.policy.freeze_version < 2:
            moved = max(np.max(np.abs(position - ref[0])), np.max(np.abs(rotation - ref[1]))) > (
                self.policy.freeze_tolerance
            )
        else:
            a, b = (_unit(q) for q in (rotation, ref[1]))
            sign = 1.0 if float(a @ b) >= 0.0 else -1.0
            angle = 4.0 * math.asin(min(1.0, float(np.linalg.norm(a - sign * b)) / 2.0))
            moved = (
                float(np.linalg.norm(position - ref[0])) > self.policy.freeze_tolerance
                or angle > self.policy.freeze_angle_rad
            )
        if moved:
            self._freeze_ref = (position, rotation)
        return moved

    # -- source timing -----------------------------------------------------------------------------------------
    def _timing(self, timing: dict, ts: float, index: int) -> None:
        for key, entry in timing.items():
            if isinstance(entry, Measured):
                self.source_times.setdefault(key, []).append((index, entry.at, entry.at))
                age = ts - entry.at
                if age > self.policy.stale_age_s and self._once("tracking.stale", key):
                    self._emit(
                        "tracking.stale",
                        f"{key} was measured {age:.3g} s before this frame",
                        phase="observation", frame_index=index, source_id=key,
                        observed=age, expected=self.policy.stale_age_s, unit="s",
                    )  # fmt: skip
            elif isinstance(entry, Interpolated):
                self.source_times.setdefault(key, []).append((index, entry.before, entry.after))
                span = entry.after - entry.before
                if span > self.policy.interpolation_gap_s and self._once("tracking.interpolation_gap", key):
                    self._emit(
                        "tracking.interpolation_gap",
                        f"{key} is interpolated across {span:.3g} s",
                        phase="observation", frame_index=index, source_id=key,
                        observed=span, expected=self.policy.interpolation_gap_s, unit="s",
                    )  # fmt: skip

    # -- hand liveness -----------------------------------------------------------------------------------------
    def _hand(self, side: str, fields: dict, timing: dict, ts: float, index: int) -> None:
        state = self._live.setdefault(side, {"start": ts, "varying": 0, "last": None})
        source = HAND_SOURCES[side]
        confidence = fields.get(f"{side}_hand_confidence")  # absent when the episode declares it unavailable
        valid = (confidence is None or float(confidence) > 0.0) and not (
            source in timing and timing[source] is None
        )
        if _hand_fields(side)[0] not in fields:
            return  # the episode declares the hand geometry unavailable
        if valid:
            joints = fields[_hand_fields(side)[0]].reshape(-1)
            last = state["last"]
            if last is not None and float(np.max(np.abs(joints - last))) > self.policy.hand_motion_tolerance:
                state["varying"] += 1
            state["last"] = joints.copy()
        if ts - state["start"] >= self.policy.hand_liveness_s:
            if state["varying"] == 0 and self._once("tracking.hand_liveness", source):
                self._emit(
                    "tracking.hand_liveness",
                    f"the {side} hand had no valid, varying state for {ts - state['start']:.3g} s",
                    phase="observation", frame_index=index, source_id=source,
                    field=_hand_fields(side)[0], observed=0, expected=1, unit="varying valid samples",
                )  # fmt: skip
            state["start"], state["varying"] = ts, 0

    def _flat(self, fields: dict, ts: float, index: int) -> None:
        blocks = [(name, "camera", fields[name].reshape(-1)) for name in CAMERA if name in fields]
        for side in ("left", "right"):
            confidence = fields.get(f"{side}_hand_confidence")
            if confidence is None or float(confidence) != 0.0:
                blocks += [
                    (name, HAND_SOURCES[side], fields[name].reshape(-1))
                    for name in _hand_fields(side)
                    if name in fields
                ]
            else:
                for name in _hand_fields(side):
                    if name in self._runs:
                        self._runs[name].reset()
        for name, source, value in blocks:
            run = self._runs.setdefault(name, _Run())
            run.source = source
            span = run.push(value, ts, self.policy.flat_tolerance)
            if span > self.policy.flat_s and self._once("tracking.flat_pose", name):
                self._emit(
                    "tracking.flat_pose",
                    f"{name} stayed within {self.policy.flat_tolerance:g} for {span:.3g} s",
                    phase="observation", frame_index=index, source_id=source, field=name,
                    observed=span, expected=self.policy.flat_s, unit="s",
                )  # fmt: skip

    def close(self, last_index: int) -> None:
        """Whole-take constancy, at episode close."""
        for name, run in self._runs.items():
            span = run.constant_span(self.policy.flat_tolerance)
            if span >= self.policy.flat_s and self._once("tracking.flat_pose", name):
                self._emit(
                    "tracking.flat_pose",
                    f"{name} is constant within {self.policy.flat_tolerance:g} over the whole take ({span:.3g} s)",
                    phase="episode_close", frame_index=last_index, source_id=run.source, field=name,
                    observed=span, expected=self.policy.flat_s, unit="s",
                )  # fmt: skip
