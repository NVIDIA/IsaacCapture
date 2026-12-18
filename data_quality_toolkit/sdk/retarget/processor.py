# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``retarget`` preparation: Human-1M tracking in, robot joint commands and what scoring needs out.

One build per episode serves all four Joint Quality members. The product holds targets, commands, per-row solve
states, the forward kinematics of the commanded wrists and the finger-site residuals; scoring thresholds are not
part of it, so changing one reuses the product.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable, ValidationError
from ..preparation import PrepareRequest, Processor
from ..readers import human1m
from .kinematics import forward_batch
from .robot import SIDES, RobotModel, parse_robot
from .solve import FAILED, NO_TARGET, SOLVED, ArmSolverSettings, load_hand, solve
from .solve import VERSION as SOLVER_VERSION
from .tracking import LANDMARK_NAMES, compute_targets, read_tracking

PROCESSOR_VERSION = "2"
ARRAYS = "arrays.npz"
_SOLVER_KEYS = ("damping", "iterations", "tolerance_m", "tolerance_rad")
_TOP_KEYS = ("robot_urdf", "robot", "placement", "wrist_convention", "solver", "finger_scales")
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_DEPENDENCY_PACKAGES = ("pin", "pin-pink", "daqp", "scipy", "numpy")


def _positive(value: Any, where: str, integer: bool = False) -> float:
    ok = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value > 0
    if not ok or (integer and int(value) != value):
        raise ValidationError(f"{where} must be a finite positive {'integer' if integer else 'number'}")
    return value


def _grounding_identity() -> str:
    """A digest of the hand model's files and the solver stack versions, without importing the stack."""
    parts: dict[str, str] = {}
    for package in _DEPENDENCY_PACKAGES:
        try:
            parts[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            parts[package] = "absent"
    try:
        spec = importlib.util.find_spec("robotic_grounding")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.submodule_search_locations:
        parts["robotic_grounding"] = "absent"
    else:
        root = Path(next(iter(spec.submodule_search_locations)))
        for side in SIDES:
            xml = root / "assets" / "xmls" / "sharpawave" / f"{side}_sharpawave_nomesh.xml"
            parts[f"hand_xml_{side}"] = hashlib.sha256(xml.read_bytes()).hexdigest() if xml.is_file() else "absent"
        retarget = root / "retarget" / "hand_kinematics.py"
        parts["hand_kinematics"] = (
            hashlib.sha256(retarget.read_bytes()).hexdigest() if retarget.is_file() else "absent"
        )
    return hashlib.sha256(repr(sorted(parts.items())).encode()).hexdigest()


class RetargetProcessor(Processor):
    """Retargets the episode's tracked hands onto the configured robot."""

    id = "retarget"
    version = PROCESSOR_VERSION
    path_settings = ("robot_urdf",)

    def parse(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        """The effective settings; every key is required and the model itself is checked at build time."""
        missing = [k for k in _TOP_KEYS if settings.get(k) is None]
        unknown = sorted(set(settings) - set(_TOP_KEYS))
        if missing or unknown:
            raise ValidationError(f"retarget needs {list(_TOP_KEYS)}; missing {missing}, unknown {unknown}")
        solver = settings["solver"]
        if not isinstance(solver, Mapping) or set(solver) != set(_SOLVER_KEYS):
            raise ValidationError(f"solver must have exactly the keys {list(_SOLVER_KEYS)}")
        for key in _SOLVER_KEYS:
            _positive(solver[key], f"solver.{key}", integer=key == "iterations")
        placement = settings["placement"]
        convention = settings["wrist_convention"]
        if not isinstance(placement, Mapping) or set(placement) != {"base_from_camera0"}:
            raise ValidationError("placement must have exactly the key base_from_camera0")
        if not isinstance(convention, Mapping) or set(convention) != {"wrist_from_tool"}:
            raise ValidationError("wrist_convention must have exactly the key wrist_from_tool")
        scales = settings["finger_scales"]
        if not isinstance(scales, Mapping) or set(scales) != set(_FINGERS):
            raise ValidationError(f"finger_scales must have exactly the keys {list(_FINGERS)}")
        for name in _FINGERS:
            _positive(scales[name], f"finger_scales.{name}")
        if not isinstance(settings["robot"], Mapping):
            raise ValidationError("robot must be an object")
        return {
            "robot_urdf": settings["robot_urdf"],
            "robot": dict(settings["robot"]),
            "placement": dict(placement),
            "wrist_convention": dict(convention),
            "solver": {k: (int(solver[k]) if k == "iterations" else solver[k]) for k in _SOLVER_KEYS},
            "finger_scales": {k: scales[k] for k in _FINGERS},
        }

    def episode_dependencies(self, request: PrepareRequest) -> Mapping[str, str]:
        """The hand model and solver stack are inputs of the product even though no setting names them."""
        return {"hand_stack": _grounding_identity()}

    def build(self, request: PrepareRequest, output_dir: Path) -> Mapping[str, Any]:
        """Read, target, solve and score-prepare one episode into ``output_dir``."""
        s = request.settings
        robot = parse_robot(
            s["robot"],
            Path(s["robot_urdf"]),
            s["placement"]["base_from_camera0"],
            s["wrist_convention"]["wrist_from_tool"],
        )
        with human1m.open_episode(request.episode) as episode:
            tracking = read_tracking(episode)
        if tracking.times.size == 0:
            raise EvidenceUnavailable("the episode has no rows")
        targets = compute_targets(tracking, robot)
        hand, ordered, hand_reason = None, None, None
        try:
            hand, ordered = load_hand(robot, s["finger_scales"])
        except EvidenceUnavailable as exc:
            hand_reason = str(exc)
        solution = solve(targets, robot, ArmSolverSettings(**s["solver"]), ordered)
        arrays: dict[str, np.ndarray] = {
            "times": tracking.times,
            "angles": solution.angles,
            "joint_names": np.array(robot.joint_names()),
        }
        lower, upper = (
            np.array(
                [
                    (robot.limits()[n][i] if robot.limits()[n][i] is not None else np.nan)
                    for n in robot.joint_names()
                ]
            )
            for i in (0, 1)
        )
        arrays["lower"], arrays["upper"] = lower, upper
        index = {n: i for i, n in enumerate(robot.joint_names())}
        compared: list[str] = []
        for side in SIDES:
            cols = [index[j] for j in robot.arm_joints[side]]
            arrays[f"{side}_wrist_fk"] = forward_batch(
                robot.urdf.chain(robot.base_link, robot.tool_frames[side]),
                robot.arm_joints[side],
                solution.angles[:, cols],
            )
            arrays[f"{side}_wrist_target"] = targets.wrist[side]
            arrays[f"{side}_wrist_valid"] = targets.wrist_valid[side]
            arrays[f"{side}_hand_valid"] = targets.hand_valid[side]
            arrays[f"{side}_arm_state"] = solution.arm_state[side]
            arrays[f"{side}_hand_state"] = solution.hand_state[side]
            arrays[f"{side}_at_limit"] = solution.at_limit[side]
            residual = np.full((tracking.times.size, 0), np.nan)
            if hand is not None:
                residual, compared = _hand_residuals(hand, robot, solution.angles, targets, side, index)
            arrays[f"{side}_hand_residual_mm"] = residual
        np.savez(output_dir / ARRAYS, **arrays)
        return {
            "rows": int(tracking.times.size),
            "solver": {
                "arm": "damped_least_squares",
                "hand": "sharpa_ik",
                "version": SOLVER_VERSION,
                **s["solver"],
            },
            "finger_scales": dict(s["finger_scales"]),
            "placement_available": targets.placement_available,
            "placement_reason": targets.placement_reason,
            "hand_available": hand is not None,
            "hand_reason": hand_reason,
            "compared_landmarks": compared,
            "time_basis": {"field": "timestamp", "clock": "delivered", "unit": "s"},
            "model": {
                "urdf_sha256": hashlib.sha256(Path(s["robot_urdf"]).read_bytes()).hexdigest(),
                "base_link": robot.base_link,
                "tool_frames": dict(robot.tool_frames),
                "base_from_camera0": robot.base_from_camera0.tolist(),
                "wrist_from_tool": {k: v.tolist() for k, v in robot.wrist_from_tool.items()},
            },
            "hand_stack": _grounding_identity(),
            "notes": targets.notes,
        }

    def load(self, request: PrepareRequest, directory: Path, evidence: Mapping[str, Any]) -> Retargeted:
        """The prepared product as the criteria read it."""
        with np.load(directory / ARRAYS, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        return Retargeted(arrays, dict(evidence), request.episode)


def _hand_residuals(hand, robot: RobotModel, angles, targets, side: str, index) -> tuple[np.ndarray, list[str]]:
    """Distance (mm) from the hand model's forward kinematics of the emitted angles to each compared landmark."""
    from .sharpa import bind_names

    order = bind_names(hand, robot)[side]
    cols = [index[j] for j in robot.hand_joints[side]]
    model_angles = angles[:, cols][:, order]
    sites = hand.compared(side)
    valid = targets.hand_valid[side]
    out = np.full((angles.shape[0], len(sites)), np.nan)
    if valid.any():
        model_points = hand.site_points(model_angles[valid], side)
        target = hand.target_points(targets.landmarks[side][valid], side)[:, [j for _, j in sites], :]
        out[valid] = np.linalg.norm(model_points - target, axis=2) * 1000.0
    return out, [LANDMARK_NAMES[j - 1] for _, j in sites]


@dataclass
class Retargeted:
    """What the four criteria read: one prepared episode."""

    arrays: dict[str, np.ndarray]
    evidence: dict[str, Any]
    ref: Any

    @property
    def times(self) -> np.ndarray:
        return self.arrays["times"]


__all__ = ["FAILED", "NO_TARGET", "SOLVED", "RetargetProcessor", "Retargeted"]
