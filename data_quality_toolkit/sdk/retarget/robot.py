# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The robot a Human-1M episode is retargeted onto: model, named joints, tool frames and placement.

Every field is required. Nothing is inferred from joint counts or link names, and the placement and wrist
conventions are stated by the benchmark rather than guessed from the data.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ValidationError
from .kinematics import Urdf

SIDES = ("left", "right")
ARM_DOF = 7
HAND_DOF = 22


def rigid_matrix(value: Any, where: str) -> np.ndarray:
    """A finite 4x4 rigid transform from nested lists; a scaled or sheared matrix is refused."""
    try:
        m = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{where} must be a 4x4 matrix") from exc
    if m.shape != (4, 4) or not np.all(np.isfinite(m)):
        raise ValidationError(f"{where} must be a finite 4x4 matrix")
    rotation = m[:3, :3]
    if not (
        np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
        and abs(np.linalg.det(rotation) - 1.0) < 1e-6
        and np.allclose(m[3], [0, 0, 0, 1])
    ):
        raise ValidationError(f"{where} must be a rigid transform (rotation, translation in metres)")
    return m


def _names(value: Any, count: int, where: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple) or len(value) != count or not all(isinstance(n, str) for n in value):
        raise ValidationError(f"{where} must list {count} joint names")
    if len(set(value)) != count:
        raise ValidationError(f"{where} repeats a joint name")
    return tuple(value)


def _per_side(raw: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != set(SIDES):
        raise ValidationError(f"{where} must have exactly the keys {list(SIDES)}")
    return raw


@dataclass(frozen=True)
class RobotModel:
    """The kinematic model and named joints of the benchmark robot."""

    urdf_path: Path
    base_link: str
    tool_frames: Mapping[str, str]
    arm_joints: Mapping[str, tuple[str, ...]]
    hand_joints: Mapping[str, tuple[str, ...]]
    #: Initial arm pose of each solve, by joint name; joints it omits start at 0.
    neutral: Mapping[str, float]
    #: Rigid transform from the first camera frame into the robot base, metres. It also fixes how the camera
    #: axes map onto the robot's, so the benchmark states it once and nothing here guesses a world-up.
    base_from_camera0: np.ndarray
    #: Pose of each side's robot tool frame in the human wrist frame, so that ``base_from_tool = base_from_wrist
    #: @ wrist_from_tool``. Applied exactly once.
    wrist_from_tool: Mapping[str, np.ndarray]
    #: The model, parsed once at construction.
    urdf: Urdf

    def joint_names(self) -> list[str]:
        """Command channel names: left arm, left hand, right arm, right hand."""
        return [n for s in SIDES for n in (*self.arm_joints[s], *self.hand_joints[s])]

    def limits(self) -> dict[str, tuple[float | None, float | None]]:
        """Each named joint's (lower, upper) from the model; ``None`` for an unbounded joint."""
        joints = self.urdf.joints
        return {n: (joints[n].lower, joints[n].upper) for n in self.joint_names()}


def parse_robot(raw: Any, urdf_path: Path, base_from_camera0: Any, wrist_from_tool: Any) -> RobotModel:
    """A checked ``RobotModel``; every named joint must be a movable joint of the model and every tool frame must
    be below the base link. Raises ``ValidationError`` otherwise."""
    if not isinstance(raw, Mapping):
        raise ValidationError("robot must be an object")
    unknown = sorted(set(raw) - {"base_link", "tool_frames", "arm_joints", "hand_joints", "neutral"})
    if unknown:
        raise ValidationError(f"robot: unknown keys {unknown}")
    try:
        tools = _per_side(raw["tool_frames"], "robot.tool_frames")
        arm = _per_side(raw["arm_joints"], "robot.arm_joints")
        hand = _per_side(raw["hand_joints"], "robot.hand_joints")
        base_link = raw["base_link"]
    except KeyError as exc:
        raise ValidationError(f"robot: missing {exc.args[0]!r}") from exc
    if not isinstance(base_link, str) or not all(isinstance(tools[s], str) for s in SIDES):
        raise ValidationError("robot: base_link and tool_frames must be link names")
    neutral = raw.get("neutral", {})
    if not isinstance(neutral, Mapping) or not all(
        isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in neutral.values()
    ):
        raise ValidationError("robot.neutral must map joint names to finite angles")
    wrists = _per_side(wrist_from_tool, "wrist_convention.wrist_from_tool")
    urdf = Urdf.load(urdf_path)
    model = RobotModel(
        urdf_path=urdf_path,
        base_link=base_link,
        tool_frames={s: tools[s] for s in SIDES},
        arm_joints={s: _names(arm[s], ARM_DOF, f"robot.arm_joints.{s}") for s in SIDES},
        hand_joints={s: _names(hand[s], HAND_DOF, f"robot.hand_joints.{s}") for s in SIDES},
        neutral={str(k): float(v) for k, v in neutral.items()},
        base_from_camera0=rigid_matrix(base_from_camera0, "placement.base_from_camera0"),
        wrist_from_tool={s: rigid_matrix(wrists[s], f"wrist_convention.wrist_from_tool.{s}") for s in SIDES},
        urdf=urdf,
    )
    names = model.joint_names()
    if len(set(names)) != len(names):
        raise ValidationError("robot: joint names must be unique across both sides")
    for name in names:
        joint = urdf.joints.get(name)
        if joint is None or not joint.movable:
            raise ValidationError(f"robot: {name!r} is not a movable joint of the model")
        if joint.kind == "revolute" and not (
            joint.lower is not None
            and joint.upper is not None
            and math.isfinite(joint.lower)
            and math.isfinite(joint.upper)
            and joint.lower < joint.upper
        ):
            raise ValidationError(f"robot: revolute joint {name!r} needs finite bounds with lower < upper")
    stray = sorted(set(neutral) - set(names))
    if stray:
        raise ValidationError(f"robot.neutral names joints that are not commanded: {stray}")
    for s in SIDES:
        chain = urdf.chain(model.base_link, model.tool_frames[s])
        moving = tuple(j.name for j in chain if j.movable)
        if moving != model.arm_joints[s]:
            raise ValidationError(
                f"robot: the {s} arm joints must be exactly the movable joints from {model.base_link!r} to "
                f"{model.tool_frames[s]!r} in order {list(moving)}"
            )
        for name in model.hand_joints[s]:
            path = urdf.chain(model.base_link, urdf.joints[name].child)
            if not any(j.child == model.tool_frames[s] for j in path):
                raise ValidationError(f"robot: {s} hand joint {name!r} is not below the {s} tool frame")
    return model
