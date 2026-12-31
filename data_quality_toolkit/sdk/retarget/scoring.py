# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Duration scores of one retargeted episode, shared by the four Joint Quality members.

Time is weighted by the delivered row intervals. An interval that does not advance, is not finite or exceeds
``maximum_gap_s`` carries no weight: it is never bridged for a derivative and never earns passing credit.
A row without a usable observation is *not eligible* (missing evidence); a row with a usable target the solver
could not reach is eligible and *fails* (a failed solve earns no fidelity).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable
from .processor import Retargeted
from .robot import ARM_DOF, HAND_DOF, SIDES
from .solve import NO_TARGET, SOLVED

GATE_KEYS = (
    "wrist_position_mm",
    "wrist_rotation_deg",
    "landmark_mm",
    "minimum_fraction",
    "full_fraction",
    "velocity_limit_rad_s",
    "acceleration_limit_rad_s2",
    "maximum_gap_s",
    "minimum_coverage",
)
_RUNS_REPORTED = 5
_BOUND_TOLERANCE = 1e-6


def level_of(score: float, settings: Mapping[str, Any]) -> int:
    """The rubric level of a duration fraction."""
    if score >= settings["full_fraction"]:
        return 2
    return 1 if score >= settings["minimum_fraction"] else 0


def runs(mask: np.ndarray, times: np.ndarray, side: str, reason: str) -> list[dict[str, Any]]:
    """Contiguous true runs of ``mask`` over rows, as intervals in delivered time."""
    out, start = [], None
    for i in range(mask.size + 1):
        flagged = i < mask.size and bool(mask[i])
        if flagged and start is None:
            start = i
        if not flagged and start is not None:
            last = min(i, times.size - 1)
            out.append(
                {
                    "side": side,
                    "reason": reason,
                    "rows": [start, i - 1],
                    "start_s": float(times[start]),
                    "end_s": float(times[last]),
                }
            )
            start = None
    return out


@dataclass
class Episode:
    """The prepared arrays with row weights, built once per criterion call."""

    data: Retargeted
    settings: Mapping[str, Any]

    def __post_init__(self) -> None:
        times = np.asarray(self.data.times, dtype=np.float64)
        n = times.size
        if n < 2:
            raise EvidenceUnavailable("fewer than two rows")
        dt = np.diff(times)
        self.times = times
        self.interval_ok = np.isfinite(dt) & (dt > 0) & (dt <= self.settings["maximum_gap_s"])
        self.dt = np.where(self.interval_ok, dt, 0.0)
        weights = np.append(self.dt, 0.0)  # a row stands for the interval after it; the last has none
        self.weights = weights
        self.total_s = float(weights.sum())
        if self.total_s <= 0:
            raise EvidenceUnavailable("no interval advances within the maximum gap, so no time can be weighted")
        self.gap_s = float(np.sum(np.where(np.isfinite(dt) & (dt > self.settings["maximum_gap_s"]), dt, 0.0)))

    def a(self, key: str) -> np.ndarray:
        return self.data.arrays[key]

    def require(self, *, placement: bool = False, hand: bool = False) -> None:
        """Raise ``EvidenceUnavailable`` naming what the product lacks."""
        evidence = self.data.evidence
        if placement and not evidence["placement_available"]:
            raise EvidenceUnavailable(f"no robot-base wrist targets: {evidence['placement_reason']}")
        if hand and not evidence["hand_available"]:
            raise EvidenceUnavailable(f"the hand model is not available: {evidence['hand_reason']}")

    def result(
        self,
        eligible: dict[str, np.ndarray],
        failing: dict[str, np.ndarray],
        weights: np.ndarray,
        states: dict[str, np.ndarray],
        metrics: dict[str, Any],
        evidence: dict[str, Any],
        failure_reason: str,
        advisories: list[str] | None = None,
        held: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """The completed outcome: per-side passing share of eligible time, the lower side, and its coverage.

        ``eligible``/``failing``/``states`` are per side over the rows ``weights`` is defined on. ``held`` marks
        rows whose emitted command is the previous one kept (a finger solve that failed); a failed arm solve emits
        its best attempt instead and counts as failed, not held. A side with no
        eligible time, or coverage below ``minimum_coverage``, makes the whole criterion unavailable.
        """
        fractions, eligible_s, held_s, failed_s = {}, {}, {}, {}
        held = held or {}
        for side in SIDES:
            total = float(weights[eligible[side]].sum())
            if total <= 0:
                raise EvidenceUnavailable(f"no eligible time on the {side} side")
            eligible_s[side] = total
            failed_s[side] = float(weights[eligible[side] & (states[side] != SOLVED)].sum())
            held_s[side] = float(weights[eligible[side] & held[side]].sum()) if side in held else 0.0
            fractions[side] = float(weights[eligible[side] & ~failing[side]].sum()) / total
        any_eligible = np.any([eligible[s] for s in SIDES], axis=0)
        coverage = float(weights[any_eligible].sum()) / float(weights.sum())
        worst_coverage = min(eligible_s[s] / float(weights.sum()) for s in SIDES)
        if worst_coverage < self.settings["minimum_coverage"]:
            raise EvidenceUnavailable(
                f"eligible time is {worst_coverage:.2f} of the episode on the weaker side, below the "
                f"required {self.settings['minimum_coverage']}"
            )
        limiting = min(fractions, key=fractions.get)
        score = fractions[limiting]
        failures = [
            r
            for side in SIDES
            for r in runs(eligible[side] & failing[side], self.times[: eligible[side].size], side, failure_reason)
        ]
        failures.sort(key=lambda r: r["start_s"] - r["end_s"])
        return {
            "status": "completed",
            "score": score,
            "level": level_of(score, self.settings),
            "advisories": advisories or [],
            "metrics": {
                "eligible_seconds": max(eligible_s.values()),
                "invalid_seconds": float(weights.sum()) - float(weights[any_eligible].sum()),
                "failed_seconds": max(failed_s.values()),
                "held_seconds": max(held_s.values()),
                **metrics,
            },
            "evidence": {
                "limiting_side": limiting,
                "side_fractions": fractions,
                "eligible_seconds": eligible_s,
                "failed_seconds": failed_s,
                "held_seconds": held_s,
                "coverage": coverage,
                "gap_seconds": self.gap_s,
                "excluded_intervals": int(np.count_nonzero(~self.interval_ok)),
                "failing_intervals": failures[:_RUNS_REPORTED],
                "time_basis": self.data.evidence["time_basis"],
                "solver": self.data.evidence["solver"],
                **evidence,
            },
        }

    # --- per-member measurements --------------------------------------------------------------------------

    def wrist_errors(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """Position error (mm) and rotation error (deg) of the commanded wrist against its target, per row."""
        fk, target = self.a(f"{side}_wrist_fk"), self.a(f"{side}_wrist_target")
        pos = np.linalg.norm(fk[:, :3, 3] - target[:, :3, 3], axis=1) * 1000.0
        rel = np.einsum("nji,njk->nik", fk[:, :3, :3], target[:, :3, :3])
        cos = np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)
        return pos, np.degrees(np.arccos(cos))

    def interval_masks(self, side: str) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Per interval: whether the side's commands are assessable across it, and whether they fail there; then
        the peak joint speed and acceleration over assessable intervals, from the same calculation.

        A group (arm or hand) is assessable across an interval when the interval advances within the gap and
        neither end lacks an observation. It fails when either end is a failed solve, a joint speed exceeds the
        limit, or an acceleration at either end of it does. The side is assessable where a group is.
        """
        angles = self.a("angles")
        vlim, alim = self.settings["velocity_limit_rad_s"], self.settings["acceleration_limit_rad_s2"]
        n = angles.shape[0]
        eligible = np.zeros(n - 1, bool)
        failing = np.zeros(n - 1, bool)
        peak_v = peak_a = 0.0
        dt = np.where(self.interval_ok, np.diff(self.times), np.nan)
        for group, state in (("arm", self.a(f"{side}_arm_state")), ("hand", self.a(f"{side}_hand_state"))):
            q = angles[:, self.joint_columns(side, group)]
            usable = self.interval_ok & (state[:-1] != NO_TARGET) & (state[1:] != NO_TARGET)
            vel = np.diff(q, axis=0) / np.where(self.interval_ok, dt, 1.0)[:, None]
            bad = np.any(np.abs(vel) > vlim, axis=1) | (state[:-1] != SOLVED) | (state[1:] != SOLVED)
            span = (dt[:-1] + dt[1:]) / 2
            ok_acc = usable[:-1] & usable[1:]
            acc = np.diff(vel, axis=0) / np.where(ok_acc, span, 1.0)[:, None]
            spike = ok_acc & np.any(np.abs(acc) > alim, axis=1)
            bad[:-1] |= spike
            bad[1:] |= spike
            eligible |= usable
            failing |= usable & bad
            if usable.any():
                peak_v = max(peak_v, float(np.abs(vel[usable]).max()))
            if ok_acc.any():
                peak_a = max(peak_a, float(np.abs(acc[ok_acc]).max()))
        return eligible, failing, peak_v, peak_a

    @staticmethod
    def joint_columns(side: str, group: str) -> list[int]:
        """Command columns of a side's arm or hand joints (order: left arm, left hand, right arm, right hand)."""
        start = SIDES.index(side) * (ARM_DOF + HAND_DOF)
        return list(
            range(start, start + ARM_DOF) if group == "arm" else range(start + ARM_DOF, start + ARM_DOF + HAND_DOF)
        )
