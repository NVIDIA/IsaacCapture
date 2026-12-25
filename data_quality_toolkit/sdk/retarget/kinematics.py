# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A small URDF reader and forward kinematics in NumPy.

It reads revolute, continuous, prismatic and fixed joints with their ``origin``, ``axis`` and ``limit``, and
nothing else of a URDF. Evaluation uses it, not the IK backend, so a solver is never graded by its own model.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors import ValidationError


@dataclass(frozen=True)
class Joint:
    """One joint: where its child sits in its parent, what it moves about and how far."""

    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float | None
    upper: float | None

    @property
    def movable(self) -> bool:
        """Whether the joint takes an angle."""
        return self.kind in ("revolute", "continuous", "prismatic")


def _floats(text: str | None, n: int, default: float) -> list[float]:
    """``n`` numbers from a space-separated attribute, or ``default`` repeated."""
    if text is None:
        return [default] * n
    values = [float(v) for v in text.split()]
    if len(values) != n:
        raise ValidationError(f"expected {n} numbers, got {text!r}")
    return values


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """The URDF rotation for fixed-axis roll, pitch, yaw: ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll),
        math.sin(roll),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(yaw),
        math.sin(yaw),
    )
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation about a unit ``axis``."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


class Urdf:
    """The joint tree of one URDF."""

    def __init__(self, joints: Sequence[Joint]) -> None:
        """Index the joints by name and by child link."""
        self.joints = {j.name: j for j in joints}
        self._by_child = {j.child: j for j in joints}

    @classmethod
    def load(cls, path: Path) -> Urdf:
        """Read a URDF file; raises ``ValidationError`` when it cannot be used."""
        try:
            root = ET.parse(path).getroot()
        except (OSError, ET.ParseError) as exc:
            raise ValidationError(f"URDF {path} cannot be read: {exc}") from exc
        joints = []
        try:
            for element in root.iter("joint"):
                origin = element.find("origin")
                xyz = _floats(origin.get("xyz") if origin is not None else None, 3, 0.0)
                rpy = _floats(origin.get("rpy") if origin is not None else None, 3, 0.0)
                transform = np.eye(4)
                transform[:3, :3] = rpy_matrix(*rpy)
                transform[:3, 3] = xyz
                axis_element = element.find("axis")
                axis = np.array(_floats(axis_element.get("xyz") if axis_element is not None else "1 0 0", 3, 0.0))
                norm = np.linalg.norm(axis)
                if element.get("type") in ("revolute", "continuous", "prismatic") and not (
                    np.isfinite(norm) and norm > 0
                ):
                    raise ValidationError(f"joint {element.get('name')!r} has a zero or non-finite axis")
                limit = element.find("limit")
                joints.append(
                    Joint(
                        name=element.get("name", ""),
                        kind=element.get("type", "fixed"),
                        parent=element.find("parent").get("link"),
                        child=element.find("child").get("link"),
                        origin=transform,
                        axis=axis / norm if norm > 0 else axis,
                        lower=float(limit.get("lower")) if limit is not None and limit.get("lower") else None,
                        upper=float(limit.get("upper")) if limit is not None and limit.get("upper") else None,
                    )
                )
        except (AttributeError, ValueError) as exc:
            raise ValidationError(f"URDF {path} is malformed: {exc}") from exc
        return cls(joints)

    def chain(self, base: str, tool: str) -> list[Joint]:
        """The joints from ``base`` down to ``tool``; ``ValidationError`` if ``tool`` is not below ``base``."""
        path: list[Joint] = []
        link = tool
        seen = {link}
        while link != base:
            joint = self._by_child.get(link)
            if joint is None:
                raise ValidationError(f"link {tool!r} is not below {base!r}")
            path.append(joint)
            if joint.parent in seen:  # a parent cycle never reaches ``base``
                raise ValidationError(f"the links above {tool!r} form a cycle")
            seen.add(joint.parent)
            link = joint.parent
        return path[::-1]


def forward(chain: Sequence[Joint], angles: Mapping[str, float]) -> np.ndarray:
    """The tool pose in the base frame for named joint ``angles`` (radians); an absent joint is at 0."""
    pose = np.eye(4)
    for joint in chain:
        pose = pose @ joint.origin
        if joint.movable:
            q = float(angles.get(joint.name, 0.0))
            move = np.eye(4)
            if joint.kind == "prismatic":
                move[:3, 3] = joint.axis * q
            else:
                move[:3, :3] = axis_rotation(joint.axis, q)
            pose = pose @ move
    return pose


def forward_batch(chain: Sequence[Joint], names: Sequence[str], angles: np.ndarray) -> np.ndarray:
    """Poses (N, 4, 4) for ``angles`` (N, len(names)) whose columns are the joints ``names``."""
    index = {n: i for i, n in enumerate(names)}
    out = np.empty((angles.shape[0], 4, 4))
    for row in range(angles.shape[0]):
        out[row] = forward(chain, {n: angles[row, i] for n, i in index.items()})
    return out
