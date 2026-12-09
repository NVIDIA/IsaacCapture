# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``joint_quality`` member criteria: does the converted robot trajectory follow the recorded movement?

Each duration criterion scores assessed eligible time within its budget, per required side, taking the lower
side. Level 0 is below the minimum fraction, 1 meets the minimum, 2 meets the full-credit fraction. A criterion
with no evidence to measure is ``unavailable``, never a pass. Source defects (dropouts, freezes, clock gaps)
are graded by their owning checks; here they only appear as diagnostics naming the stream and interval.

All criteria of one episode share a single ``Evaluation``: forward kinematics and residuals are computed once,
from the in-memory commands (``joint_quality.commands = "mapping"``) or from the reopened published rows
(``"published"``, the default, which also exposes writer defects).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..conversion.artifact import JointArtifacts, artifacts_for
from ..conversion.evaluation import Evaluation, evaluation_of, source_findings
from ..conversion.robot import SIDES
from ..conversion.writer import published_evaluation
from ..descriptors import CriterionDescriptor, MetricSpec
from ..errors import EvidenceUnavailable
from ..profile import Profile
from ..readers.base import EpisodeData

#: Budgets and rubric thresholds; a profile's ``joint_quality.budgets`` overrides any of them.
DEFAULT_BUDGETS: dict[str, float] = {
    "wrist_position_mm": 20.0,
    "wrist_rotation_deg": 10.0,
    "landmark_mm": 15.0,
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


def commands_source(profile: Profile) -> str:
    """``"published"`` (reopened rows, the default) or ``"mapping"`` (the in-memory commands)."""
    return str((profile.joint_quality or {}).get("commands", "published"))


def _evaluation(data: EpisodeData, profile: Profile) -> tuple[Evaluation, JointArtifacts]:
    """The shared evaluation of this episode's commands, and the artifacts it belongs to."""
    art = _art(data, profile)
    if commands_source(profile) == "mapping":
        return evaluation_of(art), art
    return published_evaluation(art, profile.joint_quality or {})[0], art


def _findings(art: JointArtifacts, kind: str) -> list[dict[str, Any]]:
    """Source intervals conversion saw invalid for the given stream kind, as diagnostics (never graded here)."""
    stream = "pico_controller" if kind == "wrist" else "manus_glove"
    return [f for f in source_findings(art) if f["stream"] == stream]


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
    """Time within the position and rotation budgets, per required side.

    The right-minus-left residual, from the same per-wrist residuals, is reported as a diagnostic.
    """
    ev, art = _evaluation(data, profile)
    budgets, weights = _budgets(profile), _durations(ev.commands.times)
    errors = {s: ev.wrist_error(s) for s in SIDES}
    ok = {
        s: (e[0] <= budgets["wrist_position_mm"]) & (e[1] <= budgets["wrist_rotation_deg"])
        for s, e in errors.items()
    }
    eligible = {s: art.targets.valid[s] for s in SIDES}
    fractions = _fractions(ok, eligible, weights)
    peak_p = max(float(errors[s][0][eligible[s]].max()) for s in SIDES if eligible[s].any())
    peak_r = max(float(errors[s][1][eligible[s]].max()) for s in SIDES if eligible[s].any())
    assessed = float(weights[np.any([eligible[s] for s in SIDES], axis=0)].sum())
    both = eligible["left"] & eligible["right"]
    relative: dict[str, Any] = {}
    if both.any():
        norm = np.linalg.norm(ev.relative_residual_mm, axis=1)
        worst = int(np.argmax(np.where(both, norm, -1)))
        relative = {
            "peak_mm": float(norm[worst]),
            "worst_frame": worst,
            "worst_residual_mm_xyz": ev.relative_residual_mm[worst].tolist(),
        }
    return _duration_result(
        fractions,
        assessed,
        budgets,
        {"peak_position_mm": peak_p, "peak_rotation_deg": peak_r},
        {"relative_placement": relative, "source_findings": _findings(art, "wrist")},
        [],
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
        _fractions(ok, eligible, weights),
        assessed,
        budgets,
        {"peak_landmark_mm": max(peaks)},
        {"source_findings": _findings(art, "hand")},
        [],
    )


# --- command_smoothness -----------------------------------------------------------------------------------------

COMMAND_SMOOTHNESS = CriterionDescriptor(
    id="command_smoothness",
    version="1.0",
    purpose="Are the exported joint velocities and accelerations within the robot's motion limits?",
    requires=("joint commands", "timestamps"),
    optional=(),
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
    """Interval velocity and acceleration of the exported commands against the robot's limits.

    Derivatives are taken over the actual sample intervals (not centred), so a command alternating every row
    is not smoothed away. An acceleration at a row spoils the two intervals that meet there.
    """
    ev, _ = _evaluation(data, profile)
    budgets, weights = _budgets(profile), ev.intervals
    vel, acc, names = ev.velocity, ev.acceleration, ev.commands.names
    robot = ev.robot
    ok, worst_joint, advisories = {}, {}, []
    for side in SIDES:
        cols = ev.columns(side)
        bad = np.abs(vel[:, cols]) > robot.velocity_limit_rad_s
        spike = np.abs(acc[:, cols]) > robot.acceleration_limit_rad_s2
        bad[:-1] |= spike.any(axis=1)[:, None]
        bad[1:] |= spike.any(axis=1)[:, None]
        ok[side] = ~np.any(bad, axis=1)
        if bad.any():
            peak = np.abs(vel[:, cols]).max(axis=0)
            worst_joint[side] = names[cols[int(np.argmax(peak))]]
            advisories.append(f"{side}: limit exceeded, fastest joint {worst_joint[side]}")
    eligible = {s: np.ones(weights.shape, dtype=bool) for s in SIDES}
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
    purpose="Are the exported joint angles within the model's position limits?",
    requires=("joint commands", "robot model limits"),
    optional=(),
    metrics={
        "assessed_seconds": MetricSpec("number", "Duration assessed", "s", "always present", 0),
        "out_of_range_rows": MetricSpec(
            "integer", "Rows with a command outside its limits", "rows", "always present", 0
        ),
        "held_rows": MetricSpec(
            "integer",
            "Rows where the previous solution was kept (reported, not scored)",
            "rows",
            "always present",
            0,
        ),
    },
    score_formula="time with every joint within its limits / assessed time; the lower side.",
    score_interpretation="0.90 means the commands stayed inside the model's limits for 90% of the time.",
    levels=_LEVELS,
    parameters={k: DEFAULT_BUDGETS[k] for k in ("minimum_fraction", "full_fraction")},
)


def compute_joint_feasibility(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """Angles against named model limits. A held row is not a violation: it is classified, not scored.

    A hold during a source dropout belongs to the owning source checks; a hold on a valid target is a solver
    diagnostic (its cost already shows in wrist or hand fidelity).
    """
    ev, art = _evaluation(data, profile)
    budgets, weights = _budgets(profile), _durations(ev.commands.times)
    ok, out_rows, held_rows, advisories, holds = {}, 0, 0, [], {}
    for side in SIDES:
        outside = ev.out_of_range(side)
        ok[side] = ~outside
        out_rows += int(outside.sum())
        held = np.asarray(art.status[side] != "solved")
        held_rows += int(held.sum())
        holds[side] = {
            "source_dropout_rows": int((held & ~art.targets.valid[side]).sum()),
            "solver_holds_on_valid_targets": [int(i) for i in np.flatnonzero(held & art.targets.valid[side])],
        }
        if outside.any():
            advisories.append(f"{side}: {int(outside.sum())} rows outside joint limits")
    eligible = {s: np.ones(weights.shape, dtype=bool) for s in SIDES}
    return _duration_result(
        _fractions(ok, eligible, weights),
        float(weights.sum()),
        budgets,
        {"out_of_range_rows": out_rows, "held_rows": held_rows},
        {"holds": holds},
        advisories,
    )


# --- label_integrity --------------------------------------------------------------------------------------------

LABEL_INTEGRITY = CriterionDescriptor(
    id="label_integrity",
    version="1.0",
    purpose="Do the published LeRobot rows carry the intended named commands at the declared rate and alignment?",
    requires=("published dataset rows",),
    optional=(),
    metrics={
        "checks_run": MetricSpec("integer", "Integrity checks run", "checks", "always present", 0),
        "checks_failed": MetricSpec("integer", "Integrity checks that failed", "checks", "always present", 0),
    },
    score_formula="share of integrity checks that pass; any failure puts the criterion at level 0.",
    score_interpretation="1 means the delivered rows match the declared layout, units, rate and commands.",
    levels={0: "a delivered-label defect", 2: "all label checks pass"},
)


def compute_label_integrity(data: EpisodeData, profile: Profile) -> dict[str, Any]:
    """Names and order, units, timestamps and cadence, state/action alignment, and agreement with intent."""
    if commands_source(profile) != "published":
        raise EvidenceUnavailable("published rows are not evaluated (joint_quality.commands is 'mapping')")
    art = _art(data, profile)
    checks = published_evaluation(art, profile.joint_quality or {})[1]
    failed = [c for c in checks if not c["ok"]]
    return {
        "status": "completed",
        "score": 1.0 - len(failed) / len(checks),
        "level": 0 if failed else 2,
        "advisories": [f"{c['check']}: {c['detail']}" for c in failed],
        "metrics": {"checks_run": len(checks), "checks_failed": len(failed)},
        "evidence": {"checks": checks, "failed": [c["check"] for c in failed]},
    }


#: Every member criterion: id -> (descriptor, compute).
MEMBERS: dict[str, tuple[CriterionDescriptor, Callable[[EpisodeData, Profile], dict[str, Any]]]] = {
    d.id: (d, c)
    for d, c in (
        (WRIST_POSE_FIDELITY, compute_wrist_pose_fidelity),
        (HAND_ARTICULATION_FIDELITY, compute_hand_articulation_fidelity),
        (COMMAND_SMOOTHNESS, compute_command_smoothness),
        (JOINT_FEASIBILITY, compute_joint_feasibility),
        (LABEL_INTEGRITY, compute_label_integrity),
    )
}
