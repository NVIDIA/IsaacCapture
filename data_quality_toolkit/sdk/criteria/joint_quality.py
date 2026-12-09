# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The six ``joint_quality`` member criteria: does the converted robot trajectory follow the recorded movement?

Each duration criterion scores assessed eligible time within its budget, per required side, taking the lower
side. Level 0 is below the minimum fraction, 1 meets the minimum, 2 meets the full-credit fraction. A criterion
with no evidence to measure is ``unavailable``, never a pass.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..conversion.artifact import JointArtifacts, artifacts_for, targets_for
from ..conversion.kinematics import forward_batch
from ..conversion.robot import SIDES
from ..descriptors import CriterionDescriptor, MetricSpec
from ..errors import EvidenceUnavailable
from ..profile import Profile
from ..readers.base import EpisodeData

#: Budgets and rubric thresholds; a profile's ``joint_quality.budgets`` overrides any of them.
DEFAULT_BUDGETS: dict[str, float] = {
    "wrist_position_mm": 20.0,
    "wrist_rotation_deg": 10.0,
    "landmark_mm": 15.0,
    "bimanual_mm": 25.0,
    "max_invalid_gap_s": 0.5,
    "minimum_fraction": 0.85,
    "full_fraction": 0.95,
}
_LEVELS = {0: "below the minimum fraction", 1: "meets the minimum, short of full credit", 2: "meets full credit"}


def _budgets(profile: Profile) -> dict[str, float]:
    """The profile's budgets over the defaults."""
    return {**DEFAULT_BUDGETS, **((profile.joint_quality or {}).get("budgets") or {})}


def _level(score: float, budgets: dict[str, float]) -> int:
    """The rubric level of a duration fraction."""
    if score >= budgets["full_fraction"]:
        return 2
    return 1 if score >= budgets["minimum_fraction"] else 0


def _durations(times: np.ndarray) -> np.ndarray:
    """The time each row stands for: the gap to the next row; the last row repeats the one before."""
    dt = np.diff(times)
    if dt.size == 0:
        raise EvidenceUnavailable("fewer than two kept rows")
    return np.append(dt, dt[-1])


def _fractions(ok: dict[str, np.ndarray], eligible: dict[str, np.ndarray], weights: np.ndarray):
    """Per side: passing duration over eligible duration; a side with no eligible time makes it unavailable."""
    out = {}
    for side, flags in ok.items():
        total = float(weights[eligible[side]].sum())
        if total <= 0:
            raise EvidenceUnavailable(f"no eligible time on the {side} side")
        out[side] = float(weights[eligible[side] & flags].sum()) / total
    return out


def _duration_result(
    fractions: dict[str, float],
    assessed_s: float,
    budgets: dict[str, float],
    metrics: dict[str, Any],
    evidence: dict[str, Any],
    advisories: list[str],
) -> dict[str, Any]:
    """The completed outcome for a duration criterion, or unavailable when nothing was assessable."""
    if not fractions:
        raise EvidenceUnavailable("no eligible time to assess")
    limiting = min(fractions, key=fractions.get)
    score = fractions[limiting]
    return {
        "status": "completed",
        "score": score,
        "level": _level(score, budgets),
        "advisories": advisories,
        "metrics": {"assessed_seconds": assessed_s, **metrics},
        "evidence": {"limiting_side": limiting, "side_fractions": fractions, **evidence},
    }


def _art(data: EpisodeData, profile: Profile) -> JointArtifacts:
    """The converted artifacts of this episode under the profile."""
    return artifacts_for(data.ref.path, data.ref.revision, profile.joint_quality)


def _fk(art: JointArtifacts, side: str) -> np.ndarray:
    """Forward kinematics of the commanded arm, from the model, in the base frame: (N, 4, 4)."""
    names = art.robot.joint_names()
    cols = [names.index(j) for j in art.robot.arm_joints[side]]
    chain = art.robot.urdf.chain(art.robot.base_link, art.robot.tool_frames[side])
    return forward_batch(chain, art.robot.arm_joints[side], art.angles[:, cols])


def _wrist_errors(art: JointArtifacts):
    """Per side: position error (mm) and rotation error (deg) of the commanded wrist against its target."""
    out = {}
    for side in SIDES:
        fk, target = _fk(art, side), art.targets.wrist[side]
        pos = np.linalg.norm(fk[:, :3, 3] - target[:, :3, 3], axis=1) * 1000.0
        rel = np.einsum("nji,njk->nik", fk[:, :3, :3], target[:, :3, :3])
        angle = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        out[side] = (pos, angle)
    return out


# --- conversion_data_quality ------------------------------------------------------------------------------------

CONVERSION_DATA_QUALITY = CriterionDescriptor(
    id="conversion_data_quality",
    version="1.0",
    purpose="Did conversion find a defect in the recorded data that makes the joint trajectory unreliable?",
    requires=("aligned head, controller and Manus streams", "session calibration files"),
    optional=(),
    metrics={
        "defect_rows": MetricSpec(
            "integer", "Rows with a non-finite or untracked source pose", "rows", "always present", 0
        ),
        "longest_gap_s": MetricSpec("number", "Longest run of invalid rows on one side", "s", "always present", 0),
    },
    score_formula="score = 0 when a side has an invalid run longer than max_invalid_gap_s, else 1.",
    score_interpretation="1 means every required source check passed; 0 means a recorded-data defect was found.",
    levels={0: "a recorded-data defect violates the profile", 2: "all required data checks pass"},
    parameters={"max_invalid_gap_s": DEFAULT_BUDGETS["max_invalid_gap_s"]},
)


def _longest_run_s(invalid: np.ndarray, weights: np.ndarray) -> tuple[float, int, int]:
    """Duration, first and last row of the longest invalid run."""
    best, cur, cur_start = (0.0, 0, 0), 0.0, 0
    for i, bad in enumerate(invalid):
        if bad:
            if cur == 0.0:
                cur_start = i
            cur += float(weights[i])
            if cur > best[0]:
                best = (cur, cur_start, i)
        else:
            cur = 0.0
    return best


def compute_conversion_data_quality(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """Score 0 when a side's source is invalid for longer than the profile allows."""
    targets = targets_for(data.ref.path, profile.joint_quality)
    budgets = _budgets(profile)
    weights = _durations(targets.times)
    worst, defects, findings = 0.0, 0, []
    for side in SIDES:
        invalid = ~targets.valid[side]
        gap, first, last = _longest_run_s(invalid, weights)
        defects += int(invalid.sum())
        if gap > budgets["max_invalid_gap_s"]:
            findings.append({"side": side, "frames": [first, last], "seconds": gap, "rule": "max_invalid_gap_s"})
        worst = max(worst, gap)
    return {
        "status": "completed",
        "score": 0.0 if findings else 1.0,
        "level": 0 if findings else 2,
        "advisories": [
            f"{f['side']}: invalid source for {f['seconds']:.2f} s (frames {f['frames']})" for f in findings
        ],
        "metrics": {"defect_rows": defects, "longest_gap_s": worst},
        "evidence": {"findings": findings},
    }


# --- wrist_pose_fidelity ----------------------------------------------------------------------------------------

WRIST_POSE_FIDELITY = CriterionDescriptor(
    id="wrist_pose_fidelity",
    version="1.0",
    purpose="How far does the commanded wrist land from its target, in position and rotation?",
    requires=("joint commands", "wrist targets", "robot model"),
    optional=(),
    metrics={
        "assessed_seconds": MetricSpec("number", "Eligible duration assessed", "s", "always present", 0),
        "peak_position_mm": MetricSpec("number", "Largest position error on any side", "mm", "always present", 0),
        "peak_rotation_deg": MetricSpec(
            "number", "Largest rotation error on any side", "deg", "always present", 0
        ),
    },
    score_formula="per side: eligible time within both budgets / eligible time; the lower side.",
    score_interpretation="0.90 means the wrist was within budget for 90% of the assessed time.",
    levels=_LEVELS,
    parameters={
        k: DEFAULT_BUDGETS[k]
        for k in ("wrist_position_mm", "wrist_rotation_deg", "minimum_fraction", "full_fraction")
    },
)


def compute_wrist_pose_fidelity(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """Time within the position and rotation budgets, per required side."""
    art, budgets = _art(data, profile), _budgets(profile)
    weights, errors = _durations(art.times), _wrist_errors(art)
    ok = {
        s: (e[0] <= budgets["wrist_position_mm"]) & (e[1] <= budgets["wrist_rotation_deg"])
        for s, e in errors.items()
    }
    eligible = {s: art.targets.valid[s] for s in SIDES}
    fractions = _fractions(ok, eligible, weights)
    peak_p = max(float(errors[s][0][eligible[s]].max()) for s in SIDES if eligible[s].any())
    peak_r = max(float(errors[s][1][eligible[s]].max()) for s in SIDES if eligible[s].any())
    assessed = float(weights[np.any([eligible[s] for s in SIDES], axis=0)].sum())
    return _duration_result(
        fractions, assessed, budgets, {"peak_position_mm": peak_p, "peak_rotation_deg": peak_r}, {}, []
    )


# --- hand_articulation_fidelity ---------------------------------------------------------------------------------

HAND_ARTICULATION_FIDELITY = CriterionDescriptor(
    id="hand_articulation_fidelity",
    version="1.0",
    purpose="How far do the solved fingertips land from the mapped landmark targets in the palm frame?",
    requires=("solved landmarks", "landmark targets"),
    optional=(),
    metrics={
        "assessed_seconds": MetricSpec("number", "Eligible duration assessed", "s", "always present", 0),
        "peak_landmark_mm": MetricSpec("number", "Largest landmark residual", "mm", "always present", 0),
    },
    score_formula="per side: eligible time with every landmark within budget / eligible time; the lower side.",
    score_interpretation="0.90 means every landmark was within budget for 90% of the assessed time.",
    levels=_LEVELS,
    parameters={k: DEFAULT_BUDGETS[k] for k in ("landmark_mm", "minimum_fraction", "full_fraction")},
)


def compute_hand_articulation_fidelity(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """Landmark residuals; unavailable when the converter has no hand model to compute solved landmarks."""
    art, budgets = _art(data, profile), _budgets(profile)
    if art.solved_landmarks is None:
        raise EvidenceUnavailable(
            "no solved landmark trace: the solver has no hand model forward kinematics (target fidelity needs it)"
        )
    weights = _durations(art.times)
    ok, peaks = {}, []
    for side in SIDES:
        resid = np.linalg.norm(art.solved_landmarks[side] - art.targets.landmarks[side], axis=2) * 1000.0
        ok[side] = np.all(resid <= budgets["landmark_mm"], axis=1)
        peaks.append(
            float(resid[art.targets.hand_valid[side]].max()) if art.targets.hand_valid[side].any() else 0.0
        )
    eligible = {s: art.targets.hand_valid[s] for s in SIDES}
    assessed = float(weights[np.any([eligible[s] for s in SIDES], axis=0)].sum())
    return _duration_result(
        _fractions(ok, eligible, weights), assessed, budgets, {"peak_landmark_mm": max(peaks)}, {}, []
    )


# --- bimanual_placement_fidelity --------------------------------------------------------------------------------

BIMANUAL_PLACEMENT_FIDELITY = CriterionDescriptor(
    id="bimanual_placement_fidelity",
    version="1.0",
    purpose="Is the right-minus-left wrist vector the robot reaches the one the targets ask for?",
    requires=("joint commands", "wrist targets", "robot model"),
    optional=(),
    metrics={
        "assessed_seconds": MetricSpec("number", "Eligible duration assessed", "s", "always present", 0),
        "peak_bimanual_mm": MetricSpec("number", "Largest norm of the vector residual", "mm", "always present", 0),
    },
    score_formula="time with ||(FK_R - FK_L) - (target_R - target_L)|| in budget / time both wrists valid.",
    score_interpretation="0.90 means the relative placement of the hands was within budget for 90% of the time.",
    levels=_LEVELS,
    parameters={k: DEFAULT_BUDGETS[k] for k in ("bimanual_mm", "minimum_fraction", "full_fraction")},
)


def compute_bimanual_placement_fidelity(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """Norm of the right-minus-left residual, signed XYZ kept for the strongest excursion."""
    art, budgets = _art(data, profile), _budgets(profile)
    weights = _durations(art.times)
    fk_vec = _fk(art, "right")[:, :3, 3] - _fk(art, "left")[:, :3, 3]
    tgt_vec = art.targets.wrist["right"][:, :3, 3] - art.targets.wrist["left"][:, :3, 3]
    resid = (fk_vec - tgt_vec) * 1000.0
    norm = np.linalg.norm(resid, axis=1)
    eligible = art.targets.valid["left"] & art.targets.valid["right"]
    if not eligible.any():
        raise EvidenceUnavailable("no row has both wrists valid")
    flags = norm <= budgets["bimanual_mm"]
    score = float(weights[eligible & flags].sum() / weights[eligible].sum())
    worst = int(np.argmax(np.where(eligible, norm, -1)))
    return {
        "status": "completed",
        "score": score,
        "level": _level(score, budgets),
        "advisories": [],
        "metrics": {"assessed_seconds": float(weights[eligible].sum()), "peak_bimanual_mm": float(norm[worst])},
        "evidence": {"worst_frame": worst, "worst_residual_mm_xyz": resid[worst].tolist()},
    }


# --- command_smoothness -----------------------------------------------------------------------------------------

COMMAND_SMOOTHNESS = CriterionDescriptor(
    id="command_smoothness",
    version="1.0",
    purpose="Are the exported joint velocities and accelerations within the robot's motion limits?",
    requires=("joint commands", "timestamps"),
    optional=("wrist targets",),
    metrics={
        "assessed_seconds": MetricSpec("number", "Duration assessed", "s", "always present", 0),
        "peak_velocity_rad_s": MetricSpec("number", "Largest joint speed", "rad/s", "always present", 0),
        "peak_acceleration_rad_s2": MetricSpec(
            "number", "Largest joint acceleration", "rad/s^2", "always present", 0
        ),
    },
    score_formula="time with every joint within the velocity and acceleration limits / assessed time; lower side.",
    score_interpretation="0.90 means the commands were within the motion limits for 90% of the time.",
    levels=_LEVELS,
    parameters={k: DEFAULT_BUDGETS[k] for k in ("minimum_fraction", "full_fraction")},
)


def compute_command_smoothness(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """Per-joint velocity and acceleration over the actual sample intervals against the robot's limits."""
    art, budgets = _art(data, profile), _budgets(profile)
    t = art.times
    if t.size < 3 or np.any(np.diff(t) <= 0):
        raise EvidenceUnavailable("timestamps do not advance, so velocities cannot be formed")
    weights = _durations(t)
    vel = np.gradient(art.angles, t, axis=0)
    acc = np.gradient(vel, t, axis=0)
    names = art.robot.joint_names()
    ok, worst_joint, advisories = {}, {}, []
    for side in SIDES:
        cols = [names.index(j) for j in (*art.robot.arm_joints[side], *art.robot.hand_joints[side])]
        over = (np.abs(vel[:, cols]) > art.robot.velocity_limit_rad_s) | (
            np.abs(acc[:, cols]) > art.robot.acceleration_limit_rad_s2
        )
        ok[side] = ~np.any(over, axis=1)
        if over.any():
            joint = names[cols[int(np.argmax(np.abs(vel[:, cols]).max(axis=0)))]]
            advisories.append(f"{side}: limit exceeded, fastest joint {joint}")
            worst_joint[side] = joint
    eligible = {s: np.ones(t.shape, dtype=bool) for s in SIDES}
    return _duration_result(
        _fractions(ok, eligible, weights),
        float(weights.sum()),
        budgets,
        {"peak_velocity_rad_s": float(np.abs(vel).max()), "peak_acceleration_rad_s2": float(np.abs(acc).max())},
        {"fastest_joint": worst_joint},
        advisories,
    )


# --- joint_feasibility ------------------------------------------------------------------------------------------

JOINT_FEASIBILITY = CriterionDescriptor(
    id="joint_feasibility",
    version="1.0",
    purpose="Are the exported joint angles within the model's limits, with no invalid solver rows?",
    requires=("joint commands", "robot model limits"),
    optional=(),
    metrics={
        "assessed_seconds": MetricSpec("number", "Duration assessed", "s", "always present", 0),
        "out_of_range_rows": MetricSpec(
            "integer", "Rows with a command outside its limits", "rows", "always present", 0
        ),
        "held_rows": MetricSpec(
            "integer", "Rows where the previous solution was kept", "rows", "always present", 0
        ),
    },
    score_formula="time with every joint within limits and a solved row / assessed time; the lower side.",
    score_interpretation="0.90 means the commands were feasible for 90% of the time.",
    levels=_LEVELS,
    parameters={k: DEFAULT_BUDGETS[k] for k in ("minimum_fraction", "full_fraction")},
)


def compute_joint_feasibility(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """Angles against named model limits; held or invalid solver rows are infeasible."""
    art, budgets = _art(data, profile), _budgets(profile)
    weights = _durations(art.times)
    limits = art.robot.limits()
    names = art.robot.joint_names()
    ok, out_rows, held_rows, advisories = {}, 0, 0, []
    for side in SIDES:
        cols = [names.index(j) for j in (*art.robot.arm_joints[side], *art.robot.hand_joints[side])]
        within = np.ones(art.angles.shape[0], dtype=bool)
        for c in cols:
            lo, hi = limits[names[c]]
            if lo is not None:
                within &= art.angles[:, c] >= lo - 1e-6
            if hi is not None:
                within &= art.angles[:, c] <= hi + 1e-6
        solved = np.asarray(art.status[side] == "solved")
        out_rows += int((~within).sum())
        held_rows += int((~solved).sum())
        ok[side] = within & solved
        if (~within).any():
            advisories.append(f"{side}: {int((~within).sum())} rows outside joint limits")
    eligible = {s: np.ones(art.times.shape, dtype=bool) for s in SIDES}
    return _duration_result(
        _fractions(ok, eligible, weights),
        float(weights.sum()),
        budgets,
        {"out_of_range_rows": out_rows, "held_rows": held_rows},
        {},
        advisories,
    )


#: Every member criterion: id -> (descriptor, compute).
MEMBERS: dict[str, tuple[CriterionDescriptor, Callable[[EpisodeData, Profile], dict[str, Any]]]] = {
    d.id: (d, c)
    for d, c in (
        (CONVERSION_DATA_QUALITY, compute_conversion_data_quality),
        (WRIST_POSE_FIDELITY, compute_wrist_pose_fidelity),
        (HAND_ARTICULATION_FIDELITY, compute_hand_articulation_fidelity),
        (BIMANUAL_PLACEMENT_FIDELITY, compute_bimanual_placement_fidelity),
        (COMMAND_SMOOTHNESS, compute_command_smoothness),
        (JOINT_FEASIBILITY, compute_joint_feasibility),
    )
}
