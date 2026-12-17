# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The robot profile: the kinematic model, the named joints and frames, and the replay limits."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..errors import ValidationError
from .kinematics import Joint, Urdf

SIDES = ("left", "right")
ARM_DOF = 7
HAND_DOF = 22

#: State and action layouts, as half-open slices. State is 85 wide, action 76; widths are fixed by the format.
STATE_SLICES = {
    "head_pose": (0, 9),
    "left_arm": (9, 16),
    "left_hand": (16, 38),
    "left_wrist": (38, 47),
    "right_arm": (47, 54),
    "right_hand": (54, 76),
    "right_wrist": (76, 85),
}
ACTION_SLICES = {
    "left_arm": (0, 7),
    "left_hand": (7, 29),
    "left_wrist": (29, 38),
    "right_arm": (38, 45),
    "right_hand": (45, 67),
    "right_wrist": (67, 76),
}
STATE_WIDTH = 85
ACTION_WIDTH = 76


@dataclass(frozen=True)
class RobotProfile:
    """What the converter and the evaluator need to know about one benchmark robot."""

    profile_id: str
    urdf_path: Path
    base_link: str
    tool_frames: dict[str, str]
    arm_joints: dict[str, tuple[str, ...]]
    hand_joints: dict[str, tuple[str, ...]]
    #: Robot base from the first headset camera frame, 4x4, metres.
    base_from_camera: np.ndarray
    neutral: dict[str, float] = field(default_factory=dict)
    #: Fixed translation (m) added to every wrist target in the base frame.
    base_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Turn measured gravity onto base +Z, about the two-wrist centroid.
    align_gravity: bool = True
    velocity_limit_rad_s: float = 6.0
    acceleration_limit_rad_s2: float = 60.0
    digest: str = ""

    @property
    def urdf(self) -> Urdf:
        """The loaded model."""
        return Urdf.load(self.urdf_path)

    def joint_names(self) -> list[str]:
        """The 58 channel names in action order: left arm, hand, right arm, hand."""
        return [
            *self.arm_joints["left"],
            *self.hand_joints["left"],
            *self.arm_joints["right"],
            *self.hand_joints["right"],
        ]

    def limits(self) -> dict[str, tuple[float | None, float | None]]:
        """Each named joint's (lower, upper) from the model; ``None`` for a continuous joint."""
        joints: dict[str, Joint] = self.urdf.joints
        return {n: (joints[n].lower, joints[n].upper) for n in self.joint_names()}


def _matrix(value: Any, name: str) -> np.ndarray:
    """A 4x4 matrix from nested lists."""
    try:
        m = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a 4x4 matrix") from exc
    if m.shape != (4, 4) or not np.all(np.isfinite(m)):
        raise ValidationError(f"{name} must be a finite 4x4 matrix")
    return m


def load_robot_profile(path: str | Path) -> RobotProfile:
    """Read and check a robot profile; relative asset paths resolve against the profile file.

    Raises ``ValidationError`` when the file is unreadable, a field is missing or malformed, or a named joint or
    frame is not in the model.
    """
    path = Path(path)
    try:
        raw_bytes = path.read_bytes()
        data = yaml.safe_load(raw_bytes)
    except (OSError, yaml.YAMLError) as exc:
        raise ValidationError(f"robot profile {path} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError("a robot profile must be a mapping")
    try:
        urdf_path = (path.parent / data["urdf"]).resolve()
        arm = {s: tuple(data["arm_joints"][s]) for s in SIDES}
        hand = {s: tuple(data["hand_joints"][s]) for s in SIDES}
        tools = {s: str(data["tool_frames"][s]) for s in SIDES}
        profile = RobotProfile(
            profile_id=str(data["id"]),
            urdf_path=urdf_path,
            base_link=str(data["base_link"]),
            tool_frames=tools,
            arm_joints=arm,
            hand_joints=hand,
            base_from_camera=_matrix(data["base_from_camera"], "base_from_camera"),
            neutral={str(k): float(v) for k, v in (data.get("neutral") or {}).items()},
            base_offset_m=tuple(float(v) for v in data.get("base_offset_m", (0.0, 0.0, 0.0))),
            align_gravity=bool(data.get("align_gravity", True)),
            velocity_limit_rad_s=float(data.get("velocity_limit_rad_s", 6.0)),
            acceleration_limit_rad_s2=float(data.get("acceleration_limit_rad_s2", 60.0)),
            digest=hashlib.sha256(
                raw_bytes + (urdf_path.read_bytes() if urdf_path.is_file() else b"")
            ).hexdigest()[:12],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError(f"robot profile {path} is malformed: {exc!r}") from exc
    for limit_name in ("velocity_limit_rad_s", "acceleration_limit_rad_s2"):
        limit = getattr(profile, limit_name)
        if not (np.isfinite(limit) and limit > 0):  # NaN would pass every limit comparison
            raise ValidationError(f"{limit_name} must be a finite positive number")
    for side in SIDES:
        if len(profile.arm_joints[side]) != ARM_DOF or len(profile.hand_joints[side]) != HAND_DOF:
            raise ValidationError(f"{side}: need {ARM_DOF} arm and {HAND_DOF} hand joints")
    urdf = profile.urdf
    names = profile.joint_names()
    if len(set(names)) != len(names):
        raise ValidationError("joint names must be unique")
    for name in names:
        if name not in urdf.joints or not urdf.joints[name].movable:
            raise ValidationError(f"joint {name!r} is not a movable joint of the model")
    for side in SIDES:
        urdf.chain(profile.base_link, profile.tool_frames[side])
    return profile
