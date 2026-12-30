# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Alignment of a native take to one row per reference exposure, and the ten Human-1M observation fields.

``T_A_B`` is the transform from frame B to frame A. With the camera pose ``W = T_world_head x T_head_camera``,
each hand joint is ``J = inverse(W) x T_world_controller x T_controller_glove x T_glove_joint x T_joint_basis``.
Nothing is extrapolated, reused or guessed: what cannot be established is reported by name."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .metadata import (
    LATENCY_CLICK_REFERENCE,
    LEGACY_CONVENTION,
    LEGACY_VALIDITY,
    R_HEADSET_TO_WORLD,
    SIDES,
    Delivery,
    source_latency,
    timing_qualified,
)
from .native import Take

#: Glove slots that make the 21 delivered joints: wrist, then thumb to little finger.
JOINT_SLOTS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)
EXACT_S = 1e-9


class MissingEvidence(RuntimeError):
    """An input the delivery needs is absent or unqualified; ``what`` names it."""

    def __init__(self, what: str, detail: str = "") -> None:
        super().__init__(what + (f": {detail}" if detail else ""))
        self.what = what


ACCEPTED_SCOPES = ("clock_mapping", "host_clock")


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
    warnings: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)
    origin: float = 0.0
    #: Reference exposures inside the recording that were omitted; every delivered video keeps their gaps.
    omitted: int = 0

    @property
    def frames(self) -> int:
        return int(self.times.shape[0])


@dataclass
class Inputs:
    """What the row math needs beyond the samples: qualified transforms and independent hand labels."""

    head_T_camera: np.ndarray | None
    controller_T_glove: Mapping[str, np.ndarray] | None
    joint_basis: np.ndarray | None
    labels: Mapping[str, np.ndarray] | None  # None when the delivery declares the hand labels unavailable
    #: Hands whose geometry is delivered; the others are declared unavailable and their sources are not read.
    sides: tuple[str, ...] = SIDES
    #: False when the camera pose is unavailable; the pico stream is then not read and no hand is delivered.
    pose: bool = True


def _clock(take: Take, source: str, delivery: Delivery) -> np.ndarray:
    """The corrected sample times of ``source``: ``capture_time`` plus the delivery's offset, or under the
    historical timebase ``receive_time - latency``.

    The historical timebase uses ``receive_time`` for every source and ignores ``capture_time``, because the
    recorders applied different corrections to it (none, a constant, or a per-sample arrival estimate), so the
    latency is applied exactly once by construction."""
    extra = float(delivery.offsets.get(source, 0.0))
    if delivery.latency != LATENCY_CLICK_REFERENCE:
        return take.array(source, "capture_time").astype(np.float64) + extra
    latency, origin = source_latency(take, source, delivery)
    if latency is None:
        raise MissingEvidence("clock_latency", origin)
    if not take.has(source, "receive_time"):
        raise MissingEvidence("clock_latency", f"{source} has no receive_time")
    return take.array(source, "receive_time").astype(np.float64) - latency + extra


def _check_continuity(take: Take, delivery: Delivery, sources: list[str], plan: Plan) -> dict[str, list[int]]:
    """Break rows per tracking source from the stored manifest; missing evidence is reported and no restart is assumed."""
    evidence = take.continuity()
    breaks: dict[str, list[int]] = {}
    for name in sources:
        entry = (evidence or {}).get(name)
        good = (
            isinstance(entry, dict)
            and entry.get("known") is True
            and entry.get("scope") in ACCEPTED_SCOPES
            and isinstance(entry.get("identity"), (str, int))
            and isinstance(entry.get("breaks"), list)
            and all(isinstance(b, int) and 0 <= b < take.rows(name) for b in entry["breaks"])
        )
        if good:
            breaks[name] = sorted(entry["breaks"])
        elif name in delivery.accept_missing_continuity:
            breaks[name] = []
            plan.warnings.append(
                (
                    "continuity.accepted",
                    f"{name} has no usable continuity evidence; accepted by the delivery file",
                    {"source": name},
                )
            )
        else:
            breaks[name] = []
            plan.warnings.append(
                (
                    "continuity.missing",
                    f"{name} has no qualified continuity evidence in the session manifest; no restart is assumed",
                    {"source": name},
                )
            )
    return breaks


def plan_take(
    take: Take,
    delivery: Delivery,
    reference: str,
    cameras: list[str],
    sides: tuple[str, ...] = SIDES,
    pose: bool = True,
) -> Plan:
    """Align the take; ``Plan.problems`` lists blocking reasons as ``(code, message, detail)``.

    The tracking streams that are aligned are the pico stream when the camera ``pose`` is delivered and the glove
    stream when some hand is; with neither, only the cameras are aligned."""
    omissions: list[dict[str, Any]] = []
    empty = Plan(reference, {}, np.zeros(0), 0, {}, omissions)
    problems = empty.problems
    tracking_names = [*([delivery.pico] if pose else []), *([delivery.glove] if sides else [])]
    for name in [*cameras, *tracking_names]:
        if not timing_qualified(take, name, delivery) and name not in delivery.accept_unqualified:
            problems.append(
                ("timing.unqualified", f"{name} has no qualified event time in the take's timing", {"source": name})
            )
    try:
        ref_t = _clock(take, reference, delivery)
        clocks = {name: _clock(take, name, delivery) for name in [*cameras, *tracking_names]}
    except MissingEvidence as error:
        problems.append(("evidence.missing", str(error), {"evidence": error.what}))
        return empty
    for name, t in clocks.items():
        if t.size == 0:
            problems.append(("source.missing", f"the take has no {name} samples", {"source": name}))
        elif not np.isfinite(t).all():
            problems.append(("align.order", f"{name} has a non-finite time", {"source": name}))
        elif (np.diff(t) == 0).any():
            problems.append(("align.duplicate", f"{name} has two samples at one corrected time", {"source": name}))
        elif (np.diff(t) < 0).any():
            problems.append(("align.order", f"{name} sample times step backward", {"source": name}))
    if ref_t.size < 2 and not problems:
        problems.append(("align.reference", "the reference camera needs at least two exposures", {}))
    breaks = _check_continuity(take, delivery, tracking_names, empty)
    for name in tracking_names:
        if take.has(name, "source_sequence"):
            seq = take.array(name, "source_sequence")
            step = np.diff(seq)
            known = (seq[1:] >= 0) & (seq[:-1] >= 0)
            at_break = np.isin(np.arange(1, seq.size), breaks.get(name, []))
            if (known & (step <= 0) & ~at_break).any():
                problems.append(
                    ("align.sequence", f"{name} source sequence is not increasing outside a restart", {"source": name})
                )
    if problems:
        return empty
    rate = 1.0 / float(np.median(np.diff(ref_t)))
    tracking = {name: clocks[name] for name in tracking_names}
    keep = np.ones(ref_t.shape, bool)
    if tracking:
        lo, hi = max(t[0] for t in tracking.values()), min(t[-1] for t in tracking.values())
        keep = (ref_t >= lo - EXACT_S) & (ref_t <= hi + EXACT_S)
    chosen: dict[str, np.ndarray] = {reference: np.flatnonzero(keep)}
    tolerance = 0.5 / rate
    for camera in cameras:
        if camera == reference:
            continue
        chosen[camera] = _match_nearest(ref_t[chosen[reference]], clocks[camera], tolerance)
    ok = np.ones(chosen[reference].shape, bool)
    for picked in chosen.values():
        ok &= picked >= 0
    if not ok.any():
        problems.append(("align.coverage", "no reference exposure has a match in every stream", {}))
        return empty
    first, last_ok = int(np.argmax(ok)), int(ok.size - 1 - np.argmax(ok[::-1]))
    inner = ok[first : last_ok + 1]
    if not inner.all() and delivery.missing_view != "omit":
        problems.append(
            ("align.view", "an exposure inside the recording has no one-to-one match in another camera", {})
        )
        return empty
    dropped = np.flatnonzero(~inner) + first
    gaps = _ranges(chosen, reference, dropped, ref_t)
    for camera in chosen:
        chosen[camera] = chosen[camera][first : last_ok + 1][inner]
    sel_t = ref_t[chosen[reference]]
    trimmed = int(ref_t.size - sel_t.size - dropped.size)
    if gaps:
        warnings = empty.warnings
        warnings.append(
            (
                "align.view_omitted",
                (
                    f"{dropped.size} reference exposures inside the recording have no one-to-one match in every "
                    "view and are omitted; delivered timestamps keep their gaps and no picture was reused or filled"
                ),
                {"omitted": int(dropped.size), "retained": int(sel_t.size), "gaps": gaps},
            )
        )
    if trimmed:
        omissions.append(
            {"stream": reference, "frames": trimmed, "reason": "outside tracking or one-to-one view coverage"}
        )
    brackets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, t in tracking.items():
        j = np.clip(np.searchsorted(t, sel_t, side="left"), 0, t.size - 1)
        before = np.maximum(j - 1, 0)
        at_j, at_before = np.abs(t[j] - sel_t) <= EXACT_S, np.abs(t[before] - sel_t) <= EXACT_S
        exact = at_j | at_before
        coincident = np.where(at_j, j, before)  # float noise can put the coincident sample on either side
        i0 = np.where(exact, coincident, before)
        i1 = np.where(exact, coincident, j)
        gap = t[i1] - t[i0]
        if (~exact & (gap > delivery.max_bracket_s)).any():
            problems.append(
                (
                    "align.tracking",
                    f"{name} has a gap above {delivery.max_bracket_s:g} s around {int((~exact & (gap > delivery.max_bracket_s)).sum())} exposures",
                    {"source": name, "max_gap_s": float(gap.max())},
                )
            )
        low, high = i0[~exact], i1[~exact]
        for b in breaks.get(name, []):
            crossings = _crossings(low, high, b)
            if crossings:
                problems.append(
                    (
                        "align.reset",
                        f"{name} restarts at row {b}; {crossings} exposures would interpolate across it",
                        {"source": name, "row": b},
                    )
                )
        with np.errstate(invalid="ignore", divide="ignore"):
            weight = np.where(exact, 0.0, (sel_t - t[i0]) / np.where(gap > 0, gap, 1.0))
        brackets[name] = (i0, i1, weight)
    fps = delivery.fps or max(1, round(rate))
    ledger = {c: {"recorded": int(clocks[c].size), "selected": int(p.size)} for c, p in chosen.items()}
    for name, (i0, i1, _) in brackets.items():
        ledger[name] = {"recorded": int(tracking[name].size), "selected": int(np.union1d(i0, i1).size)}
    plan = Plan(
        reference,
        chosen,
        sel_t - sel_t[0],
        fps,
        brackets,
        omissions,
        ledger,
        problems,
        empty.warnings,
        float(sel_t[0]),
        int(dropped.size),
    )
    return plan


def _match_nearest(wanted: np.ndarray, cam_t: np.ndarray, tolerance: float) -> np.ndarray:
    """Per wanted time the nearest unused camera sample after the last match, within ``tolerance`` (ties to the earlier), else -1.

    Matches are one-use and in order, so each sample is taken at most once and rows never cross."""
    inserts = np.searchsorted(cam_t, wanted).tolist()
    matched, last = [], -1
    for t, j in zip(wanted, inserts, strict=True):
        options = [i for i in (j - 1, max(j, last + 1)) if 0 <= i < cam_t.size and i > last]
        best = min(options, key=lambda i: (abs(cam_t[i] - t), i), default=None)
        if best is not None and abs(cam_t[best] - t) <= tolerance:
            matched.append(best)
            last = best
        else:
            matched.append(-1)
    return np.asarray(matched)


def _crossings(low: np.ndarray, high: np.ndarray, row: int) -> int:
    """Brackets ``[low, high]`` with ``low < row <= high``; both ends are non-decreasing, so a prefix/suffix overlap."""
    return max(0, int(np.searchsorted(low, row, side="left")) - int(np.searchsorted(high, row, side="left")))


def _ranges(chosen: dict[str, np.ndarray], reference: str, dropped: np.ndarray, ref_t: np.ndarray) -> list[dict]:
    """Contiguous runs of omitted reference exposures: native reference rows, times and the views lacking a match."""
    if not dropped.size:
        return []
    keep_rows = chosen[reference]  # reference native rows of the exposures inside the kept span
    runs, start = [], 0
    for i in range(1, dropped.size + 1):
        if i == dropped.size or dropped[i] != dropped[i - 1] + 1:
            first, last = dropped[start], dropped[i - 1]
            views = sorted(c for c, picked in chosen.items() if (picked[dropped[start:i]] < 0).any())
            runs.append(
                {
                    "reference_rows": [int(keep_rows[first]), int(keep_rows[last])],
                    "reference_times_s": [float(ref_t[keep_rows[first]]), float(ref_t[keep_rows[last]])],
                    "views_without_match": views,
                }
            )
            start = i
    return runs


def _interp(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    out = np.eye(4)
    out[:3, 3] = (1.0 - w) * a[:3, 3] + w * b[:3, 3]
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])))
    out[:3, :3] = slerp([w]).as_matrix()[0]
    return out


class _Tracking:
    """The recorded tracking arrays of one take, read once."""

    def __init__(self, take: Take, delivery: Delivery, sides: tuple[str, ...] = SIDES) -> None:
        names = ["head_pose", *(f"{side}_pose" for side in sides)]
        self.pico = {n: take.array(delivery.pico, n) for n in names}
        self.glove: dict[str, np.ndarray] = {}
        for side in sides:
            self.glove[f"{side}_hand_pose"] = take.array(delivery.glove, f"{side}_hand_pose")
            name = f"{side}_hand_joint_valid"
            if take.has(delivery.glove, name):
                self.glove[name] = take.array(delivery.glove, name).astype(bool)
            elif delivery.validity == LEGACY_VALIDITY:
                self.glove[name] = _legacy_valid(self.glove[f"{side}_hand_pose"])
            else:
                raise MissingEvidence(name, "legacy take without per-joint validity")
        self.legacy = delivery.convention == LEGACY_CONVENTION


def _is_rigid(mats: np.ndarray) -> np.ndarray:
    """Per matrix: finite, orthonormal right-handed rotation block and a ``[0, 0, 0, 1]`` last row."""
    finite = np.isfinite(mats).all(axis=(-2, -1))
    clean = np.where(finite[..., None, None], mats, 0.0)
    rot = clean[..., :3, :3]
    ortho = np.abs(rot @ np.swapaxes(rot, -1, -2) - np.eye(3)).max(axis=(-2, -1)) < 1e-3
    right = np.abs(np.linalg.det(rot) - 1.0) < 1e-3
    last = np.abs(clean[..., 3, :] - [0.0, 0.0, 0.0, 1.0]).max(axis=-1) < 1e-6
    return finite & ortho & right & last


def _legacy_valid(poses: np.ndarray) -> np.ndarray:
    """Per-joint ``(rows, 25)`` validity from the native matrices, as known failure only.

    The recorder wrote an all-zero matrix for a sensor that was not tracking: that is the known failure. A proper
    rigid pose is not known to have failed (its quality is unknown, not proven). Any other matrix is malformed and
    blocks rather than being taken for either."""
    mats = np.asarray(poses, dtype=np.float64).reshape(len(poses), -1, 4, 4)
    zero = ~mats.any(axis=(-2, -1))
    rigid = _is_rigid(mats)
    if (~(zero | rigid)).any():
        raise MissingEvidence(
            "glove_pose", "a native matrix is neither a rigid pose nor the all-zero not-tracking marker"
        )
    return rigid


def _to_world_axes(matrix: np.ndarray) -> np.ndarray:
    """A raw OpenXR pose in the legacy X-forward, Y-left, Z-up axes."""
    out = matrix.copy()
    out[:3, 3] = R_HEADSET_TO_WORLD @ matrix[:3, 3]
    out[:3, :3] = R_HEADSET_TO_WORLD @ matrix[:3, :3] @ R_HEADSET_TO_WORLD.T
    return out


def _pose(arrays: np.ndarray, plan_b: tuple[np.ndarray, np.ndarray, np.ndarray], k: int, name: str) -> np.ndarray:
    i0, i1, w = plan_b[0][k], plan_b[1][k], float(plan_b[2][k])
    a = np.asarray(arrays[i0], np.float64)
    b = a if i0 == i1 else np.asarray(arrays[i1], np.float64)
    for matrix in (a, b):
        if np.array_equal(matrix, np.eye(4)):
            raise MissingEvidence(name, "untracked (identity placeholder)")
        if not matrix.any():
            raise MissingEvidence(name, "unusable: the all-zero not-tracking marker")
        if not _is_rigid(matrix):
            raise MissingEvidence(name, "unusable: the native matrix is not a rigid pose")
    return a if i0 == i1 else _interp(a, b, w)


def _claimed(poses: np.ndarray, valid: np.ndarray, i: int, slots: list[int], side: str):
    """One sample's joint matrices and validity; a joint claimed valid must be a rigid pose."""
    mats, ok = np.asarray(poses[i], np.float64)[slots], valid[i][slots]
    if ok.any() and not _is_rigid(mats[ok]).all():
        raise MissingEvidence(f"{side}_hand_pose", "a joint claimed valid is not a rigid pose")
    return mats, ok


def _hand(tracking: _Tracking, bracket: tuple[np.ndarray, np.ndarray, np.ndarray], k: int, side: str):
    slots = list(JOINT_SLOTS)
    i0, i1, w = int(bracket[0][k]), int(bracket[1][k]), float(bracket[2][k])
    poses, valid = tracking.glove[f"{side}_hand_pose"], tracking.glove[f"{side}_hand_joint_valid"]
    a, va = _claimed(poses, valid, i0, slots, side)
    if i0 == i1:
        return a, va, bool(va.any())  # (poses, valid, any joint tracked at either bracket end)
    b, vb = _claimed(poses, valid, i1, slots, side)
    ok = va & vb
    out = np.zeros_like(a)
    out[:, 3, 3] = 1.0
    out[:, :3, 3] = (1.0 - w) * a[:, :3, 3] + w * b[:, :3, 3]
    ra_m = np.broadcast_to(np.eye(3), (21, 3, 3)).copy()
    rb_m = ra_m.copy()
    ra_m[ok], rb_m[ok] = a[ok, :3, :3], b[ok, :3, :3]
    ra, rb = Rotation.from_matrix(ra_m), Rotation.from_matrix(rb_m)
    out[:, :3, :3] = (Rotation.from_rotvec((rb * ra.inv()).as_rotvec() * w) * ra).as_matrix()
    return out, ok, bool((va | vb).any())


def _quat(matrix: np.ndarray) -> np.ndarray:
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return quat / np.linalg.norm(quat)


def iter_fields(
    take: Take,
    delivery: Delivery,
    plan: Plan,
    inputs: Inputs,
    *,
    batch: int = 256,
    stats: dict[str, int] | None = None,
) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
    """Yield ``(first_row, fields)`` batches; each field has one leading entry per row of the batch.

    Geometry is delivered only for a hand that is fully tracked and has a label confidence above zero. A hand whose
    tracking failed entirely, or whose labelled confidence is zero, is delivered as the format's zero sentinel with
    its mask preserved; a tracking failure also forces the delivered confidence to zero (``stats`` counts it).
    Raises :class:`MissingEvidence` naming the row when the evidence for a row is absent or unqualified."""
    stats = stats if stats is not None else {}
    sides = inputs.sides if inputs.pose else ()
    tracking = _Tracking(take, delivery, sides) if inputs.pose else None
    pico_b = plan.brackets[delivery.pico] if inputs.pose else None
    glove_b = plan.brackets.get(delivery.glove)
    for start in range(0, plan.frames, batch):
        count = min(batch, plan.frames - start)
        out: dict[str, np.ndarray] = {}
        if inputs.pose:
            out["observation.state.camera_position"] = np.zeros((count, 3), np.float32)
            out["observation.state.camera_rotation"] = np.zeros((count, 4), np.float32)
        for side in SIDES:
            if side in sides:
                out[f"observation.state.hand_{side}_cam"] = np.zeros((count, 21, 3), np.float32)
                out[f"observation.state.hand_{side}_cam_rotation"] = np.zeros((count, 21, 4), np.float32)
            if inputs.labels is not None:
                out[f"{side}_hand_mask"] = inputs.labels[f"{side}_mask"][start : start + count].astype(np.float32)
                out[f"{side}_hand_confidence"] = inputs.labels[f"{side}_confidence"][start : start + count].astype(
                    np.float32
                )
        for n in range(count if inputs.pose else 0):
            k = start + n
            try:
                head = _pose(tracking.pico["head_pose"], pico_b, k, "head_pose")
                camera = (_to_world_axes(head) if tracking.legacy else head) @ inputs.head_T_camera
                inverse = np.linalg.inv(camera)
                out["observation.state.camera_position"][n] = camera[:3, 3]
                out["observation.state.camera_rotation"][n] = _quat(camera)
                for side in sides:
                    joints, ok, any_valid = _hand(tracking, glove_b, k, side)
                    if inputs.labels is None:
                        if not ok.all():  # no confidence exists to carry a failed hand as the zero sentinel
                            raise MissingEvidence(
                                f"{side}_hand_joints", "tracking failed and no confidence is recorded to carry it"
                            )
                        confidence = None
                    else:
                        confidence = float(out[f"{side}_hand_confidence"][n])
                    if confidence == 0.0:
                        continue  # the format's zero sentinel: a hand with no measured confidence carries no geometry
                    if not ok.all():
                        if any_valid:
                            raise MissingEvidence(f"{side}_hand_joints", "some selected joints are not valid")
                        out[f"{side}_hand_confidence"][n] = 0.0
                        stats[f"{side}_tracking_failed"] = stats.get(f"{side}_tracking_failed", 0) + 1
                        continue
                    world = _pose(tracking.pico[f"{side}_pose"], pico_b, k, f"{side}_pose")
                    world = _to_world_axes(world) if tracking.legacy else world
                    moved = inverse @ world @ inputs.controller_T_glove[side] @ joints @ inputs.joint_basis
                    quats = Rotation.from_matrix(moved[:, :3, :3]).as_quat()
                    out[f"observation.state.hand_{side}_cam"][n] = moved[:, :3, 3]
                    out[f"observation.state.hand_{side}_cam_rotation"][n] = quats / np.linalg.norm(
                        quats, axis=1, keepdims=True
                    )
            except MissingEvidence as error:
                raise MissingEvidence(error.what, f"row {k}: {error}") from error
        yield start, out
