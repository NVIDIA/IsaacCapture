# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The four ``joint_quality`` member criteria: can the benchmark robot follow the recorded human motion?

Each scores a duration fraction per side, takes the weaker side, and maps it to a level through the gate's
configured fractions. They describe how well the configured robot fits the supplied motion, not how accurate
the human tracking is. All four read one prepared episode (see ``sdk/retarget``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..descriptors import CriterionDescriptor, MetricSpec
from ..errors import EvidenceUnavailable
from ..profile import Profile
from ..retarget.processor import Retargeted
from ..retarget.robot import SIDES
from ..retarget.scoring import GATE_KEYS, Episode
from ..retarget.solve import FAILED, SOLVED

_LEVELS = {0: "below the minimum fraction", 1: "meets the minimum, short of full credit", 2: "meets full credit"}
_COMMON = {
    "eligible_seconds": MetricSpec(
        "number", "Duration with usable observations on the weaker side", "s", "always present", 0
    ),
    "invalid_seconds": MetricSpec(
        "number", "Duration with no usable observation on either side", "s", "always present", 0
    ),
    "failed_seconds": MetricSpec(
        "number", "Eligible duration whose solve failed (arm: best attempt emitted)", "s", "always present", 0
    ),
    "held_seconds": MetricSpec(
        "number", "Eligible duration whose emitted command is the previous one kept", "s", "always present", 0
    ),
}
_FRACTIONS = "minimum_fraction and full_fraction"


def _episode(data: Any, profile: Profile) -> Episode:
    """The scoring view of a prepared episode under the gate's configured settings."""
    if not isinstance(data, Retargeted):
        raise EvidenceUnavailable(
            "joint_quality needs the retarget preprocessing; the gate is not configured with it"
        )
    missing = [k for k in GATE_KEYS if k not in profile.config]
    if missing:
        raise EvidenceUnavailable(f"joint_quality settings are missing: {missing}")
    return Episode(data, profile.config)


def _peak(values: np.ndarray, mask: np.ndarray) -> float:
    return float(np.nanmax(values[mask])) if mask.any() else 0.0


# --- wrist_pose_fidelity ---------------------------------------------------------------------------------------

WRIST_POSE_FIDELITY = CriterionDescriptor(
    id="wrist_pose_fidelity",
    version="2.0",
    purpose="How far does the commanded robot wrist land from the wrist pose recorded in the episode?",
    requires=("Human-1M camera pose and wrist joint pose", "robot model and placement"),
    optional=(),
    metrics={
        **_COMMON,
        "peak_position_mm": MetricSpec("number", "Largest position error on any side", "mm", "always present", 0),
        "peak_rotation_deg": MetricSpec(
            "number", "Largest rotation error on any side", "deg", "always present", 0
        ),
    },
    score_formula=(
        "per side: eligible time whose position and rotation errors are within the configured limits and whose "
        "arm solve succeeded / eligible time; the lower side."
    ),
    score_interpretation="0.90 means the wrist was within both limits for 90% of the eligible time.",
    levels=_LEVELS,
    parameters={"settings": "wrist_position_mm, wrist_rotation_deg, " + _FRACTIONS},
    reads_delivered_times=False,
)


def compute_wrist_pose_fidelity(data: Any, profile: Profile) -> dict[str, Any]:
    """Time within the position and rotation limits, per side; a failed arm solve earns nothing."""
    ep = _episode(data, profile)
    ep.require(placement=True)
    s = ep.settings
    eligible, failing, states, pos_peak, rot_peak = {}, {}, {}, 0.0, 0.0
    for side in SIDES:
        pos, rot = ep.wrist_errors(side)
        state = ep.a(f"{side}_arm_state")
        eligible[side] = ep.a(f"{side}_wrist_valid")
        failing[side] = (state != SOLVED) | (pos > s["wrist_position_mm"]) | (rot > s["wrist_rotation_deg"])
        states[side] = state
        solved = eligible[side] & (state == SOLVED)
        pos_peak, rot_peak = max(pos_peak, _peak(pos, solved)), max(rot_peak, _peak(rot, solved))
    return ep.result(
        eligible,
        failing,
        ep.weights,
        states,
        {"peak_position_mm": pos_peak, "peak_rotation_deg": rot_peak},
        {},
        "arm solve failed or wrist error over its limit",
    )


# --- hand_articulation_fidelity --------------------------------------------------------------------------------

HAND_ARTICULATION_FIDELITY = CriterionDescriptor(
    id="hand_articulation_fidelity",
    version="2.0",
    purpose="How far do the emitted finger commands, through the hand model, land from the recorded fingers?",
    requires=("Human-1M hand joint positions", "Sharpa hand model"),
    optional=(),
    metrics={
        **_COMMON,
        "peak_landmark_mm": MetricSpec("number", "Largest landmark residual", "mm", "always present", 0),
    },
    score_formula=(
        "per side: eligible time whose finger solve succeeded and whose every compared landmark is within the "
        "configured limit / eligible time; the lower side."
    ),
    score_interpretation="0.90 means every compared landmark was within its limit for 90% of the eligible time.",
    levels=_LEVELS,
    parameters={"settings": "landmark_mm, " + _FRACTIONS},
    reads_delivered_times=False,
)


def compute_hand_articulation_fidelity(data: Any, profile: Profile) -> dict[str, Any]:
    """Residuals of the forward kinematics of the emitted finger angles against the palm-local landmarks."""
    ep = _episode(data, profile)
    ep.require(hand=True)
    limit = ep.settings["landmark_mm"]
    eligible, failing, states, peak = {}, {}, {}, 0.0
    for side in SIDES:
        residual = ep.a(f"{side}_hand_residual_mm")
        state = ep.a(f"{side}_hand_state")
        eligible[side] = ep.a(f"{side}_hand_valid")
        failing[side] = (state != SOLVED) | np.any(~(residual <= limit), axis=1)
        states[side] = state
        peak = max(
            peak,
            _peak(
                np.max(residual, axis=1) if residual.size else np.zeros(state.size),
                eligible[side] & (state == SOLVED),
            ),
        )
    return ep.result(
        eligible,
        failing,
        ep.weights,
        states,
        {"peak_landmark_mm": peak},
        {"compared_landmarks": ep.data.evidence["compared_landmarks"]},
        "finger solve failed or a landmark over its limit",
        held={side: ep.a(f"{side}_hand_state") == FAILED for side in SIDES},
    )


# --- command_smoothness ----------------------------------------------------------------------------------------

COMMAND_SMOOTHNESS = CriterionDescriptor(
    id="command_smoothness",
    version="2.0",
    purpose="Are the emitted joint velocities and accelerations within the configured motion budgets?",
    requires=("joint commands", "delivered row times"),
    optional=(),
    metrics={
        **_COMMON,
        "peak_velocity_rad_s": MetricSpec("number", "Largest joint speed", "rad/s", "always present", 0),
        "peak_acceleration_rad_s2": MetricSpec(
            "number", "Largest joint acceleration", "rad/s^2", "always present", 0
        ),
    },
    score_formula=(
        "per side: assessable interval time with every joint within the velocity and acceleration budgets and no "
        "failed solve at either end / assessable interval time; the lower side. Intervals that do not advance, "
        "exceed the maximum gap or touch a row with no observation are excluded, not bridged."
    ),
    score_interpretation="0.90 means the commands stayed within the budgets for 90% of the assessable time.",
    levels=_LEVELS,
    parameters={"settings": "velocity_limit_rad_s, acceleration_limit_rad_s2, maximum_gap_s, " + _FRACTIONS},
    reads_delivered_times=False,
)


def compute_command_smoothness(data: Any, profile: Profile) -> dict[str, Any]:
    """Interval velocity and acceleration of the commands over the actual delivered intervals."""
    ep = _episode(data, profile)
    ep.require(placement=True, hand=True)
    eligible, failing, states = {}, {}, {}
    peak_v = peak_a = 0.0
    for side in SIDES:
        e, f, v, a = ep.interval_masks(side)
        eligible[side], failing[side] = np.append(e, False), np.append(f, False)
        peak_v, peak_a = max(peak_v, v), max(peak_a, a)
        arm, hand = ep.a(f"{side}_arm_state"), ep.a(f"{side}_hand_state")
        states[side] = np.where((arm == SOLVED) & (hand == SOLVED), SOLVED, FAILED)
    return ep.result(
        eligible,
        failing,
        np.append(ep.dt, 0.0),
        states,
        {"peak_velocity_rad_s": peak_v, "peak_acceleration_rad_s2": peak_a},
        {},
        "joint speed or acceleration over its budget, or a failed solve",
        held={side: np.append(ep.a(f"{side}_hand_state")[:-1] == FAILED, False) for side in SIDES},
    )


# --- joint_feasibility -----------------------------------------------------------------------------------------

JOINT_FEASIBILITY = CriterionDescriptor(
    id="joint_feasibility",
    version="2.0",
    purpose="Are the emitted named joint positions within the robot model's position bounds?",
    requires=("joint commands", "robot model bounds"),
    optional=(),
    metrics={
        **_COMMON,
        "out_of_range_rows": MetricSpec(
            "integer", "Rows with a command outside its bounds", "rows", "always present", 0
        ),
        "at_limit_rows": MetricSpec(
            "integer",
            "Solved arm rows that sit on a joint bound (reported, not scored)",
            "rows",
            "always present",
            0,
        ),
    },
    score_formula=(
        "per side: weighted rows with a usable observation whose every emitted joint is inside its model bound / "
        "those rows; the lower side."
    ),
    score_interpretation="0.90 means the emitted commands stayed inside the model's bounds for 90% of the time.",
    levels=_LEVELS,
    parameters={"settings": "maximum_gap_s, " + _FRACTIONS},
    reads_delivered_times=False,
)


def compute_joint_feasibility(data: Any, profile: Profile) -> dict[str, Any]:
    """Emitted commands against the model's bounds; every row with a time weight is assessed."""
    ep = _episode(data, profile)
    ep.require(placement=True, hand=True)
    lower, upper = ep.a("lower"), ep.a("upper")
    angles = ep.a("angles")
    outside = np.zeros(angles.shape, bool)
    outside |= angles < np.where(np.isnan(lower), -np.inf, lower) - 1e-6
    outside |= angles > np.where(np.isnan(upper), np.inf, upper) + 1e-6
    eligible, failing, states, out_rows, limit_rows = {}, {}, {}, 0, 0
    weighted = ep.weights > 0
    for side in SIDES:
        cols = ep.joint_columns(side, "arm") + ep.joint_columns(side, "hand")
        bad = outside[:, cols].any(axis=1)
        eligible[side] = weighted & (ep.a(f"{side}_wrist_valid") | ep.a(f"{side}_hand_valid"))
        failing[side] = bad
        arm, hand = ep.a(f"{side}_arm_state"), ep.a(f"{side}_hand_state")
        states[side] = np.where((arm == SOLVED) & (hand == SOLVED), SOLVED, FAILED)
        out_rows += int((bad & eligible[side]).sum())
        limit_rows += int(ep.a(f"{side}_at_limit").sum())
    return ep.result(
        eligible,
        failing,
        ep.weights,
        states,
        {"out_of_range_rows": out_rows, "at_limit_rows": limit_rows},
        {},
        "an emitted joint is outside its bound",
        [f"{out_rows} rows have a command outside its bounds"] if out_rows else None,
        held={side: ep.a(f"{side}_hand_state") == FAILED for side in SIDES},
    )


MEMBERS = {
    d.id: (d, c)
    for d, c in (
        (WRIST_POSE_FIDELITY, compute_wrist_pose_fidelity),
        (HAND_ARTICULATION_FIDELITY, compute_hand_articulation_fidelity),
        (COMMAND_SMOOTHNESS, compute_command_smoothness),
        (JOINT_FEASIBILITY, compute_joint_feasibility),
    )
}
