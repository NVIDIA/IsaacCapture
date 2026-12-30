# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a view wants drawn this frame, with no renderer in it.

A ``Scene`` holds only data that is valid this frame: an inactive tracker, an
invalid joint or a bone with an invalid endpoint is simply absent, so no
renderer handles a validity flag. Names are stable across frames, and a
renderer hides whatever it drew under a name the current ``Scene`` lacks.
Coordinates are OpenXR: right-handed, Y up, metres, -Z forward.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

Color = tuple[float, float, float]  # RGB, each 0..1


@dataclass(frozen=True)
class PointSet:
    name: str
    positions: np.ndarray  # (N, 3) float32, N >= 1
    color: Color
    size: float  # metres


@dataclass(frozen=True)
class SegmentSet:
    name: str
    segments: np.ndarray  # (M, 2, 3) float32, M >= 1
    color: Color
    width: float  # pixels


@dataclass(frozen=True)
class Frame:
    name: str
    position: np.ndarray  # (3,) float32
    orientation_xyzw: np.ndarray  # (4,) float32
    axes_length: float  # metres


@dataclass(frozen=True)
class Scene:
    points: tuple[PointSet, ...] = ()
    segments: tuple[SegmentSet, ...] = ()
    frames: tuple[Frame, ...] = ()
    labels: tuple[str, ...] = ()
    # Height of the floor when the view can tell (the lowest foot joint, say).
    # None leaves a renderer's ground where it is.
    floor_y: float | None = None
    # True: a renderer that knows where the operator's head is looks from
    # there. False: the operator is the subject, so it looks at them from
    # outside.
    from_head: bool = True


def merge(*scenes: Scene) -> Scene:
    """One scene holding everything in ``scenes``; the first known floor wins."""
    return Scene(
        points=tuple(item for scene in scenes for item in scene.points),
        segments=tuple(item for scene in scenes for item in scene.segments),
        frames=tuple(item for scene in scenes for item in scene.frames),
        labels=tuple(item for scene in scenes for item in scene.labels),
        floor_y=next(
            (scene.floor_y for scene in scenes if scene.floor_y is not None), None
        ),
        from_head=all(scene.from_head for scene in scenes),
    )


def skeleton(
    name: str,
    positions: np.ndarray,
    valid: np.ndarray,
    bones: Sequence[tuple[int, int]],
    *,
    color: Color,
    point_size: float,
    line_width: float,
) -> Scene:
    """Valid joints as ``<name>/joints``, bones joining two of them as ``<name>/bones``."""
    positions = np.asarray(positions, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        return Scene()
    joints = PointSet(f"{name}/joints", positions[valid], color, point_size)
    ends = np.asarray(bones, dtype=np.intp).reshape(-1, 2)
    drawn = ends[valid[ends[:, 0]] & valid[ends[:, 1]]]
    if len(drawn) == 0:
        return Scene(points=(joints,))
    return Scene(
        points=(joints,),
        segments=(SegmentSet(f"{name}/bones", positions[drawn], color, line_width),),
    )
