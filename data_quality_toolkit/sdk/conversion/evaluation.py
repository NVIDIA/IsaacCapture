# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One evaluator for named, timestamped joint commands and the optional targets aligned to them.

Forward kinematics and the residuals built on it are computed once per ``Evaluation`` and shared by every
criterion. Commands come either from the in-memory conversion (a mapping assessment) or from the rows reopened
from the published dataset (a training-label assessment), so writer defects are visible to the same checks.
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
from .robot import ACTION_SLICES, ACTION_WIDTH, SIDES, STATE_SLICES, STATE_WIDTH, RobotProfile
from .targets import Targets

#: Float32 storage and the unit round trip allow this much disagreement between a command and its stored row.
LABEL_TOLERANCE_RAD = 1e-4
CADENCE_TOLERANCE = 0.01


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
    solved_landmarks: dict[str, np.ndarray] | None = None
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


def evaluation_of(art: Any) -> Evaluation:
    """The shared evaluation of an artifacts object's in-memory commands, built once per artifacts instance."""
    if getattr(art, "_evaluation", None) is None:
        art._evaluation = Evaluation(
            art.robot, Commands.from_artifacts(art), art.targets, art.status, art.solved_landmarks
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


@dataclass
class Published:
    """A reopened published dataset."""

    info: dict[str, Any]
    modality: dict[str, Any]
    manifest: dict[str, Any]
    timestamp: np.ndarray
    frame_index: np.ndarray
    state: np.ndarray
    action: np.ndarray


def read_published(dataset_root: str | Path) -> Published:
    """Reopen a published dataset's metadata and rows; raises ``EvidenceUnavailable`` when unreadable."""
    root, pq = Path(dataset_root), _pyarrow_parquet()
    try:
        info = json.loads((root / "meta/info.json").read_text())
        modality = json.loads((root / "meta/modality.json").read_text())
        manifest = json.loads((root / "meta/conversion_manifest.json").read_text())
        path = root / info["data_path"].format(episode_chunk=0, episode_index=0)
        table = pq.read_table(path)
        column = {
            name: np.asarray(table.column(name).to_pylist(), dtype=np.float64) for name in table.column_names
        }
    except (OSError, ValueError, KeyError) as exc:
        raise EvidenceUnavailable(f"published dataset cannot be read: {exc}") from exc
    return Published(
        info,
        modality,
        manifest,
        column["timestamp"],
        column["frame_index"],
        column["observation.state"],
        column["action"],
    )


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


def check_published(
    pub: Published, robot: RobotProfile, expected: np.ndarray | None = None
) -> list[dict[str, Any]]:
    """Label-integrity checks on reopened rows: layout, units, cadence, alignment and agreement with intent.

    Each check is ``{"check", "ok", "detail"}``. ``expected`` is the in-memory (N, J) command array in robot joint
    order the rows were meant to carry.
    """
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    n = pub.action.shape[0]
    features = pub.info.get("features", {})
    widths = [features.get("observation.state", {}).get("shape"), features.get("action", {}).get("shape")]
    add(
        "layout.widths",
        widths == [[STATE_WIDTH], [ACTION_WIDTH]]
        and pub.state.shape[1:] == (STATE_WIDTH,)
        and pub.action.shape[1:] == (ACTION_WIDTH,),
        f"declared {widths}, rows {pub.state.shape[1:]}/{pub.action.shape[1:]}",
    )
    declared = pub.modality.get("action", {})
    add(
        "layout.slices",
        all(declared.get(k) == {"start": a, "end": b} for k, (a, b) in ACTION_SLICES.items()),
        "action slice table",
    )
    add("layout.joint_names", list(pub.modality.get("joint_names", [])) == robot.joint_names(), "named order")
    add(
        "units",
        pub.manifest.get("units") == {"position": "m", "angle": "rad", "time": "s"},
        f"declared {pub.manifest.get('units')}",
    )
    dt = np.diff(pub.timestamp)
    increasing = bool(np.all(dt > 0)) and np.all(np.isfinite(pub.timestamp))
    add("timestamps.increasing", increasing, "strictly increasing and finite")
    add("frames.index", np.array_equal(pub.frame_index, np.arange(n)), "frame_index is 0..N-1")
    add("frames.count", pub.info.get("total_frames") == n, f"declared {pub.info.get('total_frames')}, rows {n}")
    if increasing and dt.size:
        measured, declared_fps = 1.0 / float(np.median(dt)), float(pub.info.get("fps", 0))
        add(
            "cadence",
            declared_fps > 0 and abs(measured - declared_fps) <= CADENCE_TOLERANCE * declared_fps,
            f"declared {declared_fps:g} Hz, median row rate {measured:.3f} Hz",
        )
    convention = pub.manifest.get("conventions", {}).get("action_alignment", "same_instant")
    if convention in ("same_instant", "next_state"):
        ok = True
        for side in SIDES:
            for part in ("arm", "hand"):
                a, b = ACTION_SLICES[f"{side}_{part}"], STATE_SLICES[f"{side}_{part}"]
                state, action = pub.state[:, slice(*b)], pub.action[:, slice(*a)]
                if convention == "same_instant":
                    ok &= bool(np.allclose(state, action, atol=LABEL_TOLERANCE_RAD))
                else:
                    ok &= bool(np.allclose(state[1:], action[:-1], atol=LABEL_TOLERANCE_RAD))
        add("alignment", ok, f"action vs state under the declared {convention} convention")
    else:
        add("alignment", False, f"unknown action alignment convention {convention!r}")
    add("values.finite", bool(np.all(np.isfinite(pub.action)) and np.all(np.isfinite(pub.state))), "no NaN or inf")
    if expected is not None:
        stored = commands_from_rows(pub, robot).angles
        same_shape = stored.shape == expected.shape
        gap = float(np.max(np.abs(stored - expected))) if same_shape else float("inf")
        add(
            "correspondence",
            same_shape and gap <= LABEL_TOLERANCE_RAD,
            f"largest stored-vs-intended gap {gap:.3g} rad",
        )
    return checks


def artifact_identity(art: Any) -> str:
    """A stable identity of the converted result, shared by every consumer of the same artifacts."""
    h = hashlib.sha256()
    for part in (
        art.robot.digest,
        np.ascontiguousarray(art.angles).tobytes(),
        np.ascontiguousarray(art.times).tobytes(),
    ):
        h.update(part if isinstance(part, bytes) else part.encode())
    return h.hexdigest()[:24]
