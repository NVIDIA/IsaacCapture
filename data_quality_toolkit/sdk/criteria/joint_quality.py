# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``joint_quality`` member criteria: does the converted robot trajectory follow the recorded movement?

Each duration criterion scores assessed eligible time within its budget, per required side, taking the lower
side. Level 0 is below the minimum fraction, 1 meets the minimum, 2 meets the full-credit fraction. A criterion
with no evidence to measure is ``unavailable``, never a pass. Source defects (dropouts, freezes, clock gaps)
are graded by their owning checks; here they only appear as diagnostics naming the stream and interval.

All criteria of one episode share a single ``Evaluation``: forward kinematics and residuals are computed once,
from the in-memory commands (``joint_quality.commands = "mapping"``) or from the reopened published rows
(``"published"``, the default, so a writer defect shows in the same checks).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..conversion.artifact import JointArtifacts, artifacts_for
from ..conversion.diagnostics import ExportRecipe, diagnose_alignment
from ..conversion.evaluation import Evaluation, evaluation_of, source_findings
from ..conversion.lerobot import EMBODIMENTS, Delivered, Embodiment, read_delivered, video_identities
from ..conversion.matched import ClockAlignment, matched_evaluation
from ..conversion.robot import SIDES, load_robot_profile
from ..conversion.writer import published_evaluation
from ..descriptors import CriterionDescriptor, MetricSpec
from ..errors import EvidenceUnavailable, ValidationError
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


@lru_cache(maxsize=8)
def _read_delivered(path: str, revision: str) -> Delivered:
    """A delivered dataset, read once per revision."""
    return read_delivered(path)


@lru_cache(maxsize=8)
def _videos(path: str, revision: str) -> dict[str, dict[str, Any]]:
    """The delivered videos' identities, hashed once per revision."""
    return video_identities(Path(path))


def _embodiment(settings: dict[str, Any]) -> Embodiment:
    """The embodiment named by the profile, with its declared motion budget and matching model, if any."""
    ident = settings.get("embodiment", "dual_arm_hand_neck/v1")
    if ident not in EMBODIMENTS:
        raise ValidationError(f"unknown embodiment {ident!r}; known: {', '.join(sorted(EMBODIMENTS))}")
    budget = settings.get("motion_budget") or {}
    model = load_robot_profile(settings["robot_profile"]) if settings.get("robot_profile") else None
    return dataclasses.replace(
        EMBODIMENTS[ident],
        velocity_limit_rad_s=budget.get("velocity_rad_s"),
        acceleration_limit_rad_s2=budget.get("acceleration_rad_s2"),
        model=model,
    )


def _delivered_evaluation(data: EpisodeData, profile: Profile) -> tuple[Evaluation, Delivered]:
    """Commands of a delivered export by feature name, with no targets: the export carries none."""
    delivered = _read_delivered(str(data.ref.path), data.ref.revision)
    embodiment = _embodiment(profile.joint_quality or {})
    return Evaluation(embodiment, delivered.commands(embodiment), None, None, None), delivered


def _reference(settings: dict[str, Any]) -> tuple[str | None, ClockAlignment | None]:
    """The native episode and clock alignment a profile declares for matching a delivered export to targets."""
    ref = settings.get("reference") or {}
    offset = ref.get("time_offset_s")
    alignment = None if offset is None else ClockAlignment(float(offset), ref.get("tolerance_s"))
    return ref.get("native_episode"), alignment


def _fidelity_evaluation(data: EpisodeData, profile: Profile) -> tuple[Evaluation, dict[str, Any] | None]:
    """The evaluation fidelity is graded on, and the target-matching coverage when commands were delivered.

    A delivered export is matched to targets of its native recording at each command's target instant; converted
    episodes already carry theirs.
    """
    if getattr(data.ref, "reader", "native") != "lerobot":
        ev, art = _evaluation(data, profile)
        _require_targets(art, "wrist")
        return ev, None
    settings = profile.joint_quality or {}
    delivered = _read_delivered(str(data.ref.path), data.ref.revision)
    embodiment = _embodiment(settings)
    native, alignment = _reference(settings)
    recipe = settings.get("export_recipe")
    model = embodiment.model
    hand = _hand_model(model)
    return matched_evaluation(
        delivered, embodiment, model, native, alignment, ExportRecipe(**recipe) if recipe else None, hand
    )


def _hand_model(model: Any) -> Any:
    """The Sharpa hand model bound to ``model``, or ``None`` when its hand joints do not match."""
    if model is None:
        return None
    try:
        from ..conversion.sharpa import SharpaHandModel

        return SharpaHandModel(model)
    except (EvidenceUnavailable, ImportError, OSError):
        return None


def _evaluation(data: EpisodeData, profile: Profile) -> tuple[Evaluation, JointArtifacts | None]:
    """The shared evaluation of this episode's commands, and the artifacts it belongs to (none if delivered)."""
    if getattr(data.ref, "reader", "native") == "lerobot":
        return _delivered_evaluation(data, profile)[0], None
    art = _art(data, profile)
    if commands_source(profile) == "mapping":
        return evaluation_of(art), art
    return published_evaluation(art, profile.joint_quality or {}), art


def _findings(art: JointArtifacts, kind: str) -> list[dict[str, Any]]:
    """Source intervals conversion saw invalid for the given stream kind, as diagnostics (never graded here)."""
    stream = "pico_controller" if kind == "wrist" else "manus_glove"
    return [f for f in source_findings(art) if f["stream"] == stream]


def _require_targets(art: JointArtifacts | None, kind: str) -> None:
    """Fidelity needs targets that exist independently of the commands; a delivered export has none."""
    if art is None:
        raise EvidenceUnavailable(
            f"no {kind} targets accompany the delivered commands; they are not reconstructed from the commands"
        )


def _excursions(ev: Evaluation, limit: int = 10) -> list[dict[str, Any]]:
    """The intervals furthest beyond the declared velocity or acceleration limits, by joint and side."""
    robot, names = ev.robot, ev.commands.names
    if robot.velocity_limit_rad_s is None or robot.acceleration_limit_rad_s2 is None:
        return []
    found = []
    for side in SIDES:
        for c in ev.columns(side):
            for kind, series, limit_value in (
                ("velocity", np.abs(ev.velocity[:, c]), robot.velocity_limit_rad_s),
                ("acceleration", np.abs(ev.acceleration[:, c]), robot.acceleration_limit_rad_s2),
            ):
                for i in np.flatnonzero(series > limit_value):
                    found.append(
                        {
                            "side": side,
                            "joint": names[c],
                            "kind": kind,
                            "interval": [int(i), int(i) + (1 if kind == "velocity" else 2)],
                            "time_s": float(ev.commands.times[i]),
                            "value": float(series[i]),
                            "limit": float(limit_value),
                        }
                    )
    found.sort(key=lambda e: -e["value"] / e["limit"])
    return found[:limit]


def _delivery(data: EpisodeData, profile: Profile, art: JointArtifacts | None, ev: Evaluation) -> dict[str, Any]:
    """Provenance, coverage and conversion diagnostics of a delivered export; nothing for a converted episode.

    The alignment finding is reported beside the scores and never changes them.
    """
    if art is not None:
        return {}
    settings = profile.joint_quality or {}
    delivered = _read_delivered(str(data.ref.path), data.ref.revision)
    recipe = settings.get("export_recipe")
    dt = np.diff(delivered.times)
    return {
        "delivery": {
            "channels": delivered.channel_report(_embodiment(settings)),
            "timing": {
                "rows": int(delivered.times.size),
                "interval_s": {"min": float(dt.min()), "median": float(np.median(dt)), "max": float(dt.max())},
            },
            "alignment": diagnose_alignment(delivered, ExportRecipe(**recipe) if recipe else None),
            "videos": _videos(str(data.ref.path), data.ref.revision),
            "task": delivered.task,
        }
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
    """Time within the position and rotation budgets, per required side.

    The right-minus-left residual, from the same per-wrist residuals, is reported as a diagnostic.
    """
    ev, coverage = _fidelity_evaluation(data, profile)
    art = None if coverage is not None else _evaluation(data, profile)[1]
    budgets, weights = _budgets(profile), _durations(ev.commands.times)
    errors = {s: ev.wrist_error(s) for s in SIDES}
    ok = {
        s: (e[0] <= budgets["wrist_position_mm"]) & (e[1] <= budgets["wrist_rotation_deg"])
        for s, e in errors.items()
    }
    eligible = {s: ev.targets.valid[s] for s in SIDES}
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
        {
            "relative_placement": relative,
            "source_findings": _findings(art, "wrist") if art is not None else [],
            **({"target_matching": coverage} if coverage is not None else {}),
        },
        [],
    )


# --- hand_articulation_fidelity ---------------------------------------------------------------------------------

HAND_ARTICULATION_FIDELITY = CriterionDescriptor(
    id="hand_articulation_fidelity",
    version="1.0",
    purpose="How far do the emitted finger commands, through the hand model, land from the landmark targets?",
    requires=("joint commands", "landmark targets", "hand model"),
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
    """Residuals of the forward kinematics of the emitted finger angles against the target landmarks."""
    ev, coverage = _fidelity_evaluation(data, profile)
    art = None if coverage is not None else _evaluation(data, profile)[1]
    budgets = _budgets(profile)
    weights = _durations(ev.commands.times)
    ok, peaks, compared = {}, [], {}
    for side in SIDES:
        resid, indices = ev.hand_residuals_mm(side)
        compared[side] = [ev.targets.landmark_names[i] for i in indices]
        ok[side] = np.all(resid <= budgets["landmark_mm"], axis=1)
        valid = ev.targets.hand_valid[side]
        peaks.append(float(resid[valid].max()) if valid.any() else 0.0)
    eligible = {s: ev.targets.hand_valid[s] for s in SIDES}
    assessed = float(weights[np.any([eligible[s] for s in SIDES], axis=0)].sum())
    return _duration_result(
        _fractions(ok, eligible, weights),
        assessed,
        budgets,
        {"peak_landmark_mm": max(peaks)},
        {
            "compared_landmarks": compared,
            "source_findings": _findings(art, "hand") if art is not None else [],
            **({"target_matching": coverage} if coverage is not None else {}),
        },
        [],
    )


# --- command_smoothness -----------------------------------------------------------------------------------------

COMMAND_SMOOTHNESS = CriterionDescriptor(
    id="command_smoothness",
    version="1.1",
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
    ev, art = _evaluation(data, profile)
    budgets, weights = _budgets(profile), ev.intervals
    vel, acc, names = ev.velocity, ev.acceleration, ev.commands.names
    robot = ev.robot
    if robot.velocity_limit_rad_s is None or robot.acceleration_limit_rad_s2 is None:
        raise EvidenceUnavailable(
            "no motion budget is declared for these commands (joint_quality.motion_budget velocity_rad_s and "
            "acceleration_rad_s2), so smoothness cannot be graded"
        )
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
        {"fastest_joint": worst_joint, "excursions": _excursions(ev), **_delivery(data, profile, art, ev)},
        advisories,
    )


# --- joint_feasibility ------------------------------------------------------------------------------------------

JOINT_FEASIBILITY = CriterionDescriptor(
    id="joint_feasibility",
    version="1.1",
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
        if art is not None:
            held = np.asarray(art.status[side] != "solved")
            held_rows += int(held.sum())
            holds[side] = {
                "source_dropout_rows": int((held & ~ev.targets.valid[side]).sum()),
                "solver_holds_on_valid_targets": [int(i) for i in np.flatnonzero(held & ev.targets.valid[side])],
            }
        if outside.any():
            advisories.append(f"{side}: {int(outside.sum())} rows outside joint limits")
    eligible = {s: np.ones(weights.shape, dtype=bool) for s in SIDES}
    return _duration_result(
        _fractions(ok, eligible, weights),
        float(weights.sum()),
        budgets,
        {"out_of_range_rows": out_rows, "held_rows": held_rows},
        {"holds": holds or "not reported: a delivered export carries no solver status"},
        advisories,
    )


#: Every member criterion: id -> (descriptor, compute).
MEMBERS: dict[str, tuple[CriterionDescriptor, Callable[[EpisodeData, Profile], dict[str, Any]]]] = {
    d.id: (d, c)
    for d, c in (
        (WRIST_POSE_FIDELITY, compute_wrist_pose_fidelity),
        (HAND_ARTICULATION_FIDELITY, compute_hand_articulation_fidelity),
        (COMMAND_SMOOTHNESS, compute_command_smoothness),
        (JOINT_FEASIBILITY, compute_joint_feasibility),
    )
}
