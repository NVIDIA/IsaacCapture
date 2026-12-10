# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward kinematics of delivered commands against targets from the matching native recording.

A delivered export carries no targets. They come from the native episode of the same take through the converter's
target computation, and are paired with each command at the command's target instant: the delivered time of the
state row the command aims at (``ExportRecipe.action_offset_rows`` later), placed on the native clock by a declared
offset. Every input that history may not hold (model, native reference, clock offset, export recipe) is declared
by the caller; a missing one makes fidelity unavailable and names it. Nothing is guessed or fitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable
from .diagnostics import ExportRecipe
from .episode import camera_provenance, read_take
from .evaluation import Commands, Evaluation
from .lerobot import Delivered, Embodiment
from .robot import SIDES, RobotProfile
from .targets import Targets, compute_targets


@dataclass(frozen=True)
class ClockAlignment:
    """Native-clock time (s) of delivered time zero, and how close a target row must be to count as matched."""

    offset_s: float
    tolerance_s: float | None = None  # default: half a delivered row


def match_targets(
    delivered: Delivered, targets: Targets, alignment: ClockAlignment, recipe: ExportRecipe
) -> tuple[Targets, dict[str, Any]]:
    """Targets re-indexed to the delivered rows at each command's target instant, and the coverage achieved.

    A command with no native row within tolerance of its instant is marked invalid with its own reason, so partial
    coverage shrinks the assessed time instead of grading against a wrong row.
    """
    n = delivered.times.size
    instants = alignment.offset_s + delivered.times[np.clip(np.arange(n) + recipe.action_offset_rows, 0, n - 1)]
    tolerance = alignment.tolerance_s if alignment.tolerance_s is not None else 0.5 / delivered.fps
    grid = targets.times
    order = np.searchsorted(grid, instants)
    lo, hi = np.clip(order - 1, 0, grid.size - 1), np.clip(order, 0, grid.size - 1)
    nearest = np.where(np.abs(grid[lo] - instants) <= np.abs(grid[hi] - instants), lo, hi)
    gap = np.abs(grid[nearest] - instants)
    covered = gap <= tolerance
    no_target = "no native target at the command's instant"
    matched = Targets(
        delivered.times,
        targets.head_relative[nearest],
        {s: targets.wrist[s][nearest] for s in SIDES},
        {s: targets.landmarks[s][nearest] for s in SIDES},
        targets.landmark_names,
        {s: targets.valid[s][nearest] & covered for s in SIDES},
        {s: targets.hand_valid[s][nearest] & covered for s in SIDES},
        {
            s: [targets.reasons[s][j] if ok else no_target for j, ok in zip(nearest, covered, strict=True)]
            for s in SIDES
        },
    )
    coverage = {
        "rows": int(n),
        "rows_with_target": int(covered.sum()),
        "max_gap_s": float(gap.max()) if n else 0.0,
        "tolerance_s": float(tolerance),
        "offset_s": float(alignment.offset_s),
        "action_offset_rows": recipe.action_offset_rows,
    }
    return matched, coverage


def matched_evaluation(
    delivered: Delivered,
    embodiment: Embodiment,
    model: RobotProfile | None,
    native_episode: str | None,
    alignment: ClockAlignment | None,
    recipe: ExportRecipe | None,
    hand_model: Any = None,
) -> tuple[Evaluation, dict[str, Any]]:
    """Delivered commands against native-episode targets; ``EvidenceUnavailable`` names what is missing."""
    missing = [
        label
        for label, value in (
            ("a robot model (joint_quality.robot_profile) whose joint names match the export", model),
            ("the native episode of the same take (joint_quality.reference.native_episode)", native_episode),
            ("the clock offset between the export and the native episode (reference.time_offset_s)", alignment),
            ("the export recipe that relates actions to states (joint_quality.export_recipe)", recipe),
        )
        if value is None
    ]
    if missing:
        raise EvidenceUnavailable(
            "fidelity needs " + "; ".join(missing) + " (targets are not reconstructed from the commands)"
        )
    embodiment_with_model = embodiment if embodiment.model is model else _with_model(embodiment, model)
    embodiment_with_model.limits()  # raises when the model's joints do not match the export's
    commands = delivered.commands(embodiment)
    take = read_take(native_episode)
    targets = compute_targets(take, model)
    matched, coverage = match_targets(delivered, targets, alignment, recipe)
    if not coverage["rows_with_target"]:
        raise EvidenceUnavailable("no delivered command falls within tolerance of a native target row")
    evaluation = Evaluation(
        model, Commands(commands.names, commands.times, commands.angles), matched, None, hand_model
    )
    coverage["camera"] = camera_provenance(take)
    coverage["wrist_method"] = take.wrist_method
    coverage["calibration"] = take.calibration_ids
    return evaluation, coverage


def _with_model(embodiment: Embodiment, model: RobotProfile) -> Embodiment:
    import dataclasses

    return dataclasses.replace(embodiment, model=model)
