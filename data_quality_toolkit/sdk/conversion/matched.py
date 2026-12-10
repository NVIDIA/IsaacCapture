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

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable
from .artifact import CONVERTER_VERSION
from .diagnostics import ExportRecipe
from .episode import camera_provenance, read_take
from .evaluation import Commands, Evaluation
from .lerobot import Delivered, Embodiment
from .robot import SIDES, RobotProfile
from .targets import Targets, compute_targets
from .writer import MANIFEST_PATH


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
    coverage["camera"] = camera_provenance(take, model)
    coverage["target_source"] = {
        "kind": "reconstructed_from_native",
        "detail": "targets were recomputed now from the native episode by the SDK, not read from a stored run",
        "converter_version": CONVERTER_VERSION,
        "model_digest": model.digest,
    }
    coverage["historical_fidelity"] = _historical(delivered, model, take, recipe)
    coverage["wrist_method"] = take.wrist_method
    coverage["calibration"] = take.calibration_ids
    return evaluation, coverage


def _historical(delivered: Delivered, model: RobotProfile, take: Any, recipe: ExportRecipe) -> dict[str, Any]:
    """What the export's conversion record agrees with, without claiming the targets are the historical ones.

    Fidelity here is graded against targets recomputed now, so it is a reconstruction. ``established`` stays False
    unless the targets and their provenance are independently verified as the same take and run, which a metadata
    match cannot show: the record holds no identity of the source episode.
    """
    result: dict[str, Any] = {
        "established": False,
        "reason": "recomputed reconstruction; the targets are not verified as those of the export's own run",
        "metadata_agreement": {},
    }
    try:
        recorded = json.loads((delivered.root / MANIFEST_PATH).read_text())
    except (OSError, ValueError):
        result["metadata_agreement"] = "no conversion record in the export"
        return result

    def section(owner: Any, key: str) -> dict[str, Any]:
        """A JSON object member, or empty when the record is missing or malformed there."""
        value = owner.get(key) if isinstance(owner, dict) else None
        return value if isinstance(value, dict) else {}

    provenance, declared = section(recorded, "provenance"), section(recorded, "export_recipe")
    recorded_id = section(provenance, "recipe").get("id")
    result["metadata_agreement"] = {
        "robot_model": provenance.get("robot_digest") == model.digest,
        "wrist_calibration": provenance.get("calibration") == take.calibration_ids,
        "export_recipe_offset_rows": declared.get("action_offset_rows") == recipe.action_offset_rows,
        "export_recipe_id": declared.get("id") == recipe.id,
        "converter_version": provenance.get("converter_version") == CONVERTER_VERSION,
        "source_episode_identity": "not recorded in the export",
    }
    # No independent expectation exists for the conversion recipe, so its recorded value is provenance only.
    result["recorded_provenance"] = {"conversion_recipe_id": recorded_id, "agreement": "unknown"}
    return result


def _with_model(embodiment: Embodiment, model: RobotProfile) -> Embodiment:
    import dataclasses

    return dataclasses.replace(embodiment, model=model)
