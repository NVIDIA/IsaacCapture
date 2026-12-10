# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One evaluator for named, timestamped joint commands and the optional targets aligned to them.

Forward kinematics and the residuals built on it are computed once per ``Evaluation`` and shared by every
criterion. Commands come either from the in-memory conversion or from the joint rows reopened from the published
dataset, so a writer defect shows up in the same motion checks.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable
from .kinematics import forward_batch
from .robot import ACTION_SLICES, ACTION_WIDTH, SIDES, RobotProfile
from .targets import Targets


@dataclass
class Commands:
    """Joint commands by name: ``angles`` is (N, J) in ``names`` order at ``times`` (s)."""

    names: tuple[str, ...]
    times: np.ndarray
    angles: np.ndarray

    @classmethod
    def from_artifacts(cls, art: Any) -> Commands:
        """The in-memory commands of a conversion."""
        return cls(tuple(art.robot.joint_names()), np.asarray(art.times), np.asarray(art.angles))


@dataclass
class Evaluation:
    """Residuals and derivatives of a set of commands against their targets, computed lazily and once."""

    robot: RobotProfile
    commands: Commands
    targets: Targets | None = None
    status: dict[str, np.ndarray] | None = None
    hand_model: Any = None
    _fk: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def columns(self, side: str) -> list[int]:
        """Indices of a side's arm then hand joints in the command order."""
        index = {name: i for i, name in enumerate(self.commands.names)}
        return [index[j] for j in (*self.robot.arm_joints[side], *self.robot.hand_joints[side])]

    def fk(self, side: str) -> np.ndarray:
        """The commanded tool frame in the base frame, (N, 4, 4), from the model."""
        if side not in self._fk:
            index = {name: i for i, name in enumerate(self.commands.names)}
            cols = [index[j] for j in self.robot.arm_joints[side]]
            chain = self.robot.urdf.chain(self.robot.base_link, self.robot.tool_frames[side])
            self._fk[side] = forward_batch(chain, self.robot.arm_joints[side], self.commands.angles[:, cols])
        return self._fk[side]

    def wrist_error(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """Per row: position error (mm) and rotation error (deg) of the commanded wrist against its target."""
        if self.targets is None:
            raise EvidenceUnavailable("no wrist targets accompany these commands")
        fk, target = self.fk(side), self.targets.wrist[side]
        pos = np.linalg.norm(fk[:, :3, 3] - target[:, :3, 3], axis=1) * 1000.0
        rel = np.einsum("nji,njk->nik", fk[:, :3, :3], target[:, :3, :3])
        angle = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        return pos, angle

    def hand_residuals_mm(self, side: str) -> tuple[np.ndarray, list[int]]:
        """Distance (mm, (N, K)) from the forward kinematics of the emitted finger angles to the target landmarks.

        Also returns the indices of the K compared landmarks among the targets' landmarks.
        """
        if self.targets is None or self.hand_model is None:
            raise EvidenceUnavailable("the converter has no hand model, so emitted finger angles cannot be scored")
        cols = [self.commands.names.index(j) for j in self.robot.hand_joints[side]]
        resid = self.hand_model.residuals_mm(self.commands.angles[:, cols], self.targets.landmarks[side], side)
        return resid, self.hand_model.compared_landmarks(side)

    @cached_property
    def relative_residual_mm(self) -> np.ndarray:
        """Right minus left wrist position residual vector, (N, 3) mm, from the same residuals as each wrist."""
        if self.targets is None:
            raise EvidenceUnavailable("no wrist targets accompany these commands")
        resid = {s: (self.fk(s)[:, :3, 3] - self.targets.wrist[s][:, :3, 3]) * 1000.0 for s in SIDES}
        return resid["right"] - resid["left"]

    @cached_property
    def intervals(self) -> np.ndarray:
        """Durations (s) between consecutive rows; raises when time does not advance."""
        dt = np.diff(self.commands.times)
        if dt.size < 1:
            raise EvidenceUnavailable("fewer than two rows")
        if np.any(dt <= 0) or not np.all(np.isfinite(dt)):
            raise EvidenceUnavailable("timestamps do not advance, so velocities cannot be formed")
        return dt

    @cached_property
    def velocity(self) -> np.ndarray:
        """Joint velocity of each interval (N-1, J): the change over the interval, not a centred estimate."""
        return np.diff(self.commands.angles, axis=0) / self.intervals[:, None]

    @cached_property
    def acceleration(self) -> np.ndarray:
        """Joint acceleration at each interior row (N-2, J): change of interval velocities over their mean span."""
        span = (self.intervals[:-1] + self.intervals[1:]) / 2
        return np.diff(self.velocity, axis=0) / span[:, None]

    def out_of_range(self, side: str) -> np.ndarray:
        """Rows where any of a side's joints is outside its model limit."""
        within = np.ones(self.commands.angles.shape[0], dtype=bool)
        limits = self.robot.limits()
        for c in self.columns(side):
            lo, hi = limits[self.commands.names[c]]
            if lo is not None:
                within &= self.commands.angles[:, c] >= lo - 1e-6
            if hi is not None:
                within &= self.commands.angles[:, c] <= hi + 1e-6
        return ~within


def joined_targets(art: Any) -> Targets:
    """The artifact's targets aligned to its commands by the recipe it was converted under."""
    return art.targets.joined(
        int(art.provenance.get("target_offset_rows", 0)), str(art.provenance.get("target_terminal", "hold"))
    )


def evaluation_of(art: Any) -> Evaluation:
    """The shared evaluation of an artifacts object's in-memory commands, built once per artifacts instance."""
    if getattr(art, "_evaluation", None) is None:
        art._evaluation = Evaluation(
            art.robot, Commands.from_artifacts(art), joined_targets(art), art.status, art.hand_model
        )
    return art._evaluation


def source_findings(art: Any) -> list[dict[str, Any]]:
    """Contiguous source-invalid intervals the conversion exposed, with the stream and reason.

    Diagnostics only: Tracking and Timing own the grade for a source defect; this names where conversion saw it.
    """
    times, out = art.times, []
    for side in SIDES:
        for kind, valid in (("wrist", art.targets.valid[side]), ("hand", art.targets.hand_valid[side])):
            bad = ~valid
            start = None
            for i in range(len(bad) + 1):
                flagged = i < len(bad) and bad[i]
                if flagged and start is None:
                    start = i
                if not flagged and start is not None:
                    reason = art.targets.reasons[side][start] if kind == "wrist" else "hand skeleton invalid"
                    out.append(
                        {
                            "side": side,
                            "stream": "pico_controller" if kind == "wrist" else "manus_glove",
                            "frames": [start, i - 1],
                            "seconds": float(times[min(i, len(times) - 1)] - times[start]),
                            "reason": reason,
                        }
                    )
                    start = None
    return out


# --- published rows ----------------------------------------------------------------------------------------------


def _pyarrow_parquet():
    """The parquet module, or missing evidence naming the extra."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise EvidenceUnavailable("reading published LeRobot rows needs pyarrow (the conversion extra)") from exc
    return pq


#: Where the single episode's rows live in a published dataset.
DATA_PATH = "data/chunk-000/episode_000000.parquet"


@dataclass
class Published:
    """The joint rows of a published dataset: row timestamps (s) and the (N, 76) action vectors."""

    timestamp: np.ndarray
    action: np.ndarray


def read_published(dataset_root: str | Path) -> Published:
    """Reopen a published dataset's timestamp and action columns; ``EvidenceUnavailable`` when unreadable."""
    pq = _pyarrow_parquet()
    try:
        table = pq.read_table(Path(dataset_root) / DATA_PATH, columns=["timestamp", "action"])
        timestamp = table.column("timestamp").to_numpy().astype(np.float64)
        action = np.stack(table.column("action").to_numpy(zero_copy_only=False)).astype(np.float64)
    except (OSError, ValueError, KeyError) as exc:
        raise EvidenceUnavailable(f"published dataset cannot be read: {exc}") from exc
    return Published(timestamp, action)


def commands_from_rows(pub: Published, robot: RobotProfile) -> Commands:
    """The joint commands in the published action rows, by the declared slices and the robot's joint order."""
    names = tuple(robot.joint_names())
    index = {name: i for i, name in enumerate(names)}
    action = pub.action
    if action.ndim != 2 or action.shape[1] != ACTION_WIDTH:
        raise EvidenceUnavailable(f"published action rows have shape {action.shape}, expected (N, {ACTION_WIDTH})")
    angles = np.zeros((action.shape[0], len(names)))
    for side in SIDES:
        for part, joints in (("arm", robot.arm_joints[side]), ("hand", robot.hand_joints[side])):
            lo, hi = ACTION_SLICES[f"{side}_{part}"]
            angles[:, [index[j] for j in joints]] = action[:, lo:hi]
    return Commands(names, pub.timestamp, angles)


def artifact_identity(art: Any) -> str:
    """The identity a published dataset is stored under: the conversion inputs the artifacts were built from.

    ``artifacts_for`` sets it from the episode revision, settings, robot and calibration digests and converter
    version. Artifacts built directly are identified by their robot digest, provenance and every result array.
    """
    if getattr(art, "identity", ""):
        return art.identity
    h = hashlib.sha256(art.robot.digest.encode())
    h.update(json.dumps(art.provenance, sort_keys=True, default=str).encode())
    arrays = [art.angles, art.times, art.targets.head_relative]
    for side in SIDES:
        arrays += [art.targets.wrist[side], art.targets.landmarks[side], art.targets.valid[side]]
        arrays += [art.targets.hand_valid[side], np.array([str(x) for x in art.status[side]])]
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()[:24]
