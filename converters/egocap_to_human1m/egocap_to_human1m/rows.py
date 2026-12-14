# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Alignment of a native take to one row per reference exposure, and the ten Human-1M observation fields.

``T_A_B`` is the transform from frame B to frame A. With the camera pose ``W = T_world_head x T_head_camera``,
each hand joint is ``J = inverse(W) x T_world_controller x T_controller_glove x T_glove_joint x T_joint_basis``.
Nothing is extrapolated, reused or guessed: what cannot be established is reported by name."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .metadata import SIDES, Delivery
from .native import Take

#: Glove slots that make the 21 delivered joints: wrist, then thumb to little finger.
JOINT_SLOTS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)
EXACT_S = 1e-9


class MissingEvidence(RuntimeError):
    """An input the delivery needs is absent or unqualified; ``what`` names it."""

    def __init__(self, what: str, detail: str = "") -> None:
        super().__init__(what + (f": {detail}" if detail else ""))
        self.what = what


@dataclass
class Plan:
    """Which native samples make each row; computed once and used for both preflight and writing."""

    reference: str
    index: dict[str, np.ndarray]
    times: np.ndarray
    fps: int
    brackets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    omissions: list[dict[str, Any]] = field(default_factory=list)
    ledger: dict[str, dict[str, int]] = field(default_factory=dict)
    problems: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return int(self.times.shape[0])


def _clock(take: Take, source: str, offsets: Mapping[str, float]) -> np.ndarray:
    return take.array(source, "capture_time").astype(np.float64) + float(offsets.get(source, 0.0))


def plan_take(take: Take, delivery: Delivery, reference: str) -> Plan:
    """Align the take; ``Plan.problems`` lists blocking reasons as ``(code, message, detail)``."""
    problems: list[tuple[str, str, dict[str, Any]]] = []
    omissions: list[dict[str, Any]] = []
    empty = Plan(reference, {}, np.zeros(0), 0, {}, omissions, {}, problems)
    ref_t = _clock(take, reference, delivery.offsets)
    if ref_t.size < 2 or not np.isfinite(ref_t).all():
        problems.append(("align.reference", "the reference camera needs at least two finite exposures", {}))
        return empty
    steps = np.diff(ref_t)
    if (steps == 0).any():
        problems.append(("align.duplicate", "two reference exposures share one corrected time", {}))
    if (steps < 0).any():
        problems.append(("align.order", "reference exposure times step backward", {}))
    if problems:
        return empty
    rate = 1.0 / float(np.median(steps))
    tracking = {name: _clock(take, name, delivery.offsets) for name in (delivery.pico, delivery.glove)}
    for name, t in tracking.items():
        if t.size == 0:
            problems.append(("source.missing", f"the take has no {name} samples", {"source": name}))
        elif not np.isfinite(t).all() or (np.diff(t) < 0).any():
            problems.append(("align.order", f"{name} sample times are not finite and ordered", {"source": name}))
    if problems:
        return empty
    lo, hi = max(t[0] for t in tracking.values()), min(t[-1] for t in tracking.values())
    keep = (ref_t >= lo - EXACT_S) & (ref_t <= hi + EXACT_S)
    chosen: dict[str, np.ndarray] = {reference: np.flatnonzero(keep)}
    tolerance = 0.5 / rate
    for camera in take.cameras:
        if camera == reference:
            continue
        cam_t, matched, last = _clock(take, camera, delivery.offsets), [], -1
        for k in chosen[reference]:
            j = int(np.searchsorted(cam_t, ref_t[k]))
            options = [i for i in (j - 1, j) if 0 <= i < cam_t.size and i > last]
            best = min(options, key=lambda i: (abs(cam_t[i] - ref_t[k]), i), default=None)
            if best is not None and abs(cam_t[best] - ref_t[k]) <= tolerance:
                matched.append(best)
                last = best
            else:
                matched.append(-1)
        chosen[camera] = np.asarray(matched)
    ok = np.ones(chosen[reference].shape, bool)
    for camera, picked in chosen.items():
        ok &= picked >= 0
    if not ok.any():
        problems.append(("align.coverage", "no reference exposure has a match in every stream", {}))
        return empty
    first, last_ok = int(np.argmax(ok)), int(ok.size - 1 - np.argmax(ok[::-1]))
    if not ok[first : last_ok + 1].all():
        problems.append(
            ("align.view", "an exposure inside the recording has no one-to-one match in another camera", {})
        )
        return empty
    window = slice(first, last_ok + 1)
    for camera in chosen:
        chosen[camera] = chosen[camera][window]
    sel_t = ref_t[chosen[reference]]
    trimmed = int(ref_t.size - sel_t.size)
    if trimmed:
        omissions.append(
            {"stream": reference, "frames": trimmed, "reason": "outside tracking or one-to-one view coverage"}
        )
    brackets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, t in tracking.items():
        j = np.clip(np.searchsorted(t, sel_t, side="left"), 0, t.size - 1)
        exact = np.abs(t[j] - sel_t) <= EXACT_S
        i0 = np.where(exact, j, np.maximum(j - 1, 0))
        i1 = j
        gap = t[i1] - t[i0]
        bad = ~exact & (gap > delivery.max_bracket_s)
        if bad.any():
            problems.append(
                (
                    "align.tracking",
                    f"{name} has a gap above {delivery.max_bracket_s:g} s around {int(bad.sum())} exposures",
                    {"source": name, "max_gap_s": float(gap.max())},
                )
            )
        with np.errstate(invalid="ignore", divide="ignore"):
            weight = np.where(exact, 0.0, (sel_t - t[i0]) / np.where(gap > 0, gap, 1.0))
        brackets[name] = (i0, i1, weight)
    fps = delivery.fps or max(1, round(rate))
    ledger = {
        camera: {"recorded": int(_clock(take, camera, {}).size), "selected": int(picked.size)}
        for camera, picked in chosen.items()
    }
    for name, (i0, i1, _) in brackets.items():
        used = np.union1d(i0, i1).size
        ledger[name] = {"recorded": int(tracking[name].size), "selected": int(used)}
    return Plan(reference, chosen, sel_t - sel_t[0], fps, brackets, omissions, ledger, problems)


def _interp(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    out = np.eye(4)
    out[:3, 3] = (1.0 - w) * a[:3, 3] + w * b[:3, 3]
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])))
    out[:3, :3] = slerp([w]).as_matrix()[0]
    return out


class _Tracking:
    """The recorded tracking arrays of one take, read once."""

    def __init__(self, take: Take, delivery: Delivery) -> None:
        self.pico = {n: take.array(delivery.pico, n) for n in ("head_pose", "left_pose", "right_pose")}
        self.glove: dict[str, np.ndarray] = {}
        for side in SIDES:
            self.glove[f"{side}_hand_pose"] = take.array(delivery.glove, f"{side}_hand_pose")
            name = f"{side}_hand_joint_valid"
            if take.has(delivery.glove, name):
                self.glove[name] = take.array(delivery.glove, name).astype(bool)
            else:
                raise MissingEvidence(name, "legacy take without per-joint validity")


def _pose(arrays: np.ndarray, plan_b: tuple[np.ndarray, np.ndarray, np.ndarray], k: int, name: str) -> np.ndarray:
    i0, i1, w = plan_b[0][k], plan_b[1][k], float(plan_b[2][k])
    a = np.asarray(arrays[i0], np.float64)
    b = a if i0 == i1 else np.asarray(arrays[i1], np.float64)
    for matrix in (a, b):
        if np.array_equal(matrix, np.eye(4)):
            raise MissingEvidence(name, "untracked (identity placeholder)")
    return a if i0 == i1 else _interp(a, b, w)


def _hand(tracking: _Tracking, bracket: tuple[np.ndarray, np.ndarray, np.ndarray], k: int, side: str):
    slots = list(JOINT_SLOTS)
    i0, i1, w = int(bracket[0][k]), int(bracket[1][k]), float(bracket[2][k])
    poses, valid = tracking.glove[f"{side}_hand_pose"], tracking.glove[f"{side}_hand_joint_valid"]
    a, va = np.asarray(poses[i0], np.float64)[slots], valid[i0][slots]
    if i0 == i1:
        return a, va, bool(va.any())
    b, vb = np.asarray(poses[i1], np.float64)[slots], valid[i1][slots]
    ok = va & vb
    out = np.zeros_like(a)
    out[:, 3, 3] = 1.0
    out[:, :3, 3] = (1.0 - w) * a[:, :3, 3] + w * b[:, :3, 3]
    ra_m = np.broadcast_to(np.eye(3), (21, 3, 3)).copy()
    rb_m = ra_m.copy()
    ra_m[ok], rb_m[ok] = a[ok, :3, :3], b[ok, :3, :3]
    ra, rb = Rotation.from_matrix(ra_m), Rotation.from_matrix(rb_m)
    out[:, :3, :3] = (Rotation.from_rotvec((rb * ra.inv()).as_rotvec() * w) * ra).as_matrix()
    return out, ok, bool((va & vb).any())


def _quat(matrix: np.ndarray) -> np.ndarray:
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return quat / np.linalg.norm(quat)


def iter_fields(
    take: Take,
    delivery: Delivery,
    plan: Plan,
    head_T_camera: np.ndarray,
    controller_T_glove: Mapping[str, np.ndarray],
    joint_basis: np.ndarray,
    *,
    batch: int = 256,
) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
    """Yield ``(first_row, fields)`` batches; each field has one leading entry per row of the batch.

    Raises :class:`MissingEvidence` naming the row when the evidence for a row is absent or unqualified."""
    confidence = delivery.confidence_when_tracked
    if confidence is None or not (math.isfinite(confidence) and 0.0 < confidence <= 1.0):
        raise MissingEvidence("hand_visibility_and_confidence", "hands.confidence_when_tracked is not set in (0, 1]")
    tracking = _Tracking(take, delivery)
    pico_b, glove_b = plan.brackets[delivery.pico], plan.brackets[delivery.glove]
    for start in range(0, plan.frames, batch):
        count = min(batch, plan.frames - start)
        out = {
            "observation.state.camera_position": np.zeros((count, 3), np.float32),
            "observation.state.camera_rotation": np.zeros((count, 4), np.float32),
        }
        for side in SIDES:
            out[f"observation.state.hand_{side}_cam"] = np.zeros((count, 21, 3), np.float32)
            out[f"observation.state.hand_{side}_cam_rotation"] = np.zeros((count, 21, 4), np.float32)
            out[f"{side}_hand_mask"] = np.zeros(count, np.float32)
            out[f"{side}_hand_confidence"] = np.zeros(count, np.float32)
        for n in range(count):
            k = start + n
            try:
                camera = _pose(tracking.pico["head_pose"], pico_b, k, "head_pose") @ head_T_camera
                inverse = np.linalg.inv(camera)
                out["observation.state.camera_position"][n] = camera[:3, 3]
                out["observation.state.camera_rotation"][n] = _quat(camera)
                for side in SIDES:
                    joints, ok, any_valid = _hand(tracking, glove_b, k, side)
                    if not ok.all():
                        if any_valid:
                            raise MissingEvidence(f"{side}_hand_joints", "some selected joints are not valid")
                        continue  # a known whole-hand failure: the zero sentinel with zero confidence
                    world = _pose(tracking.pico[f"{side}_pose"], pico_b, k, f"{side}_pose")
                    moved = inverse @ world @ controller_T_glove[side] @ joints @ joint_basis
                    quats = Rotation.from_matrix(moved[:, :3, :3]).as_quat()
                    out[f"observation.state.hand_{side}_cam"][n] = moved[:, :3, 3]
                    out[f"observation.state.hand_{side}_cam_rotation"][n] = quats / np.linalg.norm(
                        quats, axis=1, keepdims=True
                    )
                    out[f"{side}_hand_mask"][n] = 1.0
                    out[f"{side}_hand_confidence"][n] = confidence
            except MissingEvidence as error:
                raise MissingEvidence(error.what, f"row {k}: {error}") from error
        yield start, out
