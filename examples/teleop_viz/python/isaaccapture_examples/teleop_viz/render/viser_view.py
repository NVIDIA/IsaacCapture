# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Draws a ``Scene`` in a viser server.

Only calls that viser 0.2 and viser 1.1 both accept are used here: which of the
two is installed depends on how the environment was resolved (see the viser
note in this example's pyproject.toml).
"""

import math
from typing import Any

import numpy as np

from ..scene import Frame, PointSet, Scene, SegmentSet


Aim = tuple[tuple[float, float, float], tuple[float, float, float]]

# Before anything is drawn: behind a standing user, at eye height.
_IDLE_AIM: Aim = ((0.0, 1.5, 2.5), (0.0, 0.9, 0.0))
_MIN_RADIUS = 0.3  # metres; a single hand still leaves room for the other
_DISTANCE_PER_RADIUS = 2.5


def subject_aim(scene: Scene) -> Aim | None:
    """Camera position and look-at that show every point and segment of ``scene``.

    The camera stands behind the subject (+Z) and a little above, so the user's
    left is on the left. None: the scene has nothing to frame.
    """
    parts = [item.positions for item in scene.points]
    parts += [item.segments.reshape(-1, 3) for item in scene.segments]
    if not parts:
        return None
    vertices = np.concatenate(parts).astype(np.float64)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    centre = (low + high) / 2
    radius = max(float(np.linalg.norm(high - low)) / 2, _MIN_RADIUS)
    distance = _DISTANCE_PER_RADIUS * radius
    position = centre + (0.0, 0.3 * distance, distance)
    return tuple(position.tolist()), tuple(centre.tolist())


class StartCamera:
    """Where a browser looks: at the subject when it is first drawn, and again
    when the subject has gone further from that spot than the camera stands.

    A glove is drawn at the origin until a wrist pose places it, which can be
    more than a metre from the hand. Aiming every frame would fight the mouse.
    """

    def __init__(self, server: Any) -> None:
        self._server = server
        self._aim = _IDLE_AIM
        self._framed = False
        # viser 1.x: the server's initial camera. A camera set on a client as it
        # connects is lost when it reaches the browser before the page is ready.
        self._initial_camera = getattr(server, "initial_camera", None)
        if self._initial_camera is not None:
            self._apply(self._initial_camera)
        else:

            @server.on_client_connect
            def _(client: Any) -> None:
                self._apply(client.camera)

    def _apply(self, camera: Any) -> None:
        camera.position, camera.look_at = self._aim

    def _shows(self, centre: tuple[float, float, float]) -> bool:
        return self._framed and math.dist(centre, self._aim[1]) <= math.dist(*self._aim)

    def frame(self, scene: Scene) -> None:
        aim = subject_aim(scene)
        if aim is None or self._shows(aim[1]):
            return
        self._aim, self._framed = aim, True
        if self._initial_camera is not None:
            self._apply(self._initial_camera)
        for client in self._server.get_clients().values():
            self._apply(client.camera)


class GroundGrid:
    """The ground grid, kept on the tracked floor.

    A runtime with no stage space reports a head-relative origin: y=0 is then
    at eye height, and a grid fixed there floats above the skeleton.
    """

    def __init__(self, handle: Any, smoothing: float = 0.05) -> None:
        self._handle = handle
        self._smoothing = smoothing
        self._y: float | None = None

    def follow(self, floor_y: float) -> None:
        # Ease toward it: one mistracked frame should not drop the floor.
        first = self._y is None
        self._y = floor_y if first else self._y + self._smoothing * (floor_y - self._y)
        self._handle.position = (0.0, self._y, 0.0)


def setup_scene(server: Any) -> GroundGrid:
    """Y-up axes and a ground grid. viser's grid defaults to the XY plane, a wall here."""
    server.scene.set_up_direction("+y")
    grid = server.scene.add_grid(
        name="/grid",
        width=6.0,
        height=6.0,
        plane="xz",
        cell_size=0.25,
        section_size=1.0,
    )
    return GroundGrid(grid)


def _wxyz(xyzw: np.ndarray) -> tuple[float, float, float, float]:
    x, y, z, w = (float(value) for value in xyzw)
    return (w, x, y, z)


def _add_points(server: Any, item: PointSet) -> Any:
    return server.scene.add_point_cloud(
        _path(item),
        points=item.positions,
        colors=item.color,
        point_size=item.size,
    )


def _move_points(handle: Any, item: PointSet) -> None:
    handle.points = item.positions


def _add_segments(server: Any, item: SegmentSet) -> Any:
    return server.scene.add_line_segments(
        _path(item),
        points=item.segments,
        colors=item.color,
        # Pixels in both viser lines; 1.1 spells it thickness_units="screen".
        line_width=item.width,
    )


def _move_segments(handle: Any, item: SegmentSet) -> None:
    handle.points = item.segments


def _path(item: PointSet | SegmentSet | Frame) -> str:
    """The viser node of a scene item.

    A viser node moves and hides every node below it in the path, and a frame
    is named like the group it belongs to ("gripper" beside "gripper/wire"),
    so its axes are a leaf inside that group.
    """
    return f"/{item.name}/axes" if isinstance(item, Frame) else f"/{item.name}"


def _add_frame(server: Any, item: Frame) -> Any:
    return server.scene.add_frame(
        _path(item),
        axes_length=item.axes_length,
        axes_radius=item.axes_length / 30,
        position=item.position,
        wxyz=_wxyz(item.orientation_xyzw),
    )


def _move_frame(handle: Any, item: Frame) -> None:
    handle.position = item.position
    handle.wxyz = _wxyz(item.orientation_xyzw)


# Per kind of scene item: how it is first drawn, how its node is then moved,
# and what a node is built for. A node cannot change the last in place across
# viser versions (0.2 fixes a per-point colour array at creation), so an item
# whose layout changed is drawn again under the same name, which replaces it.
_KINDS = {
    PointSet: (
        _add_points,
        _move_points,
        lambda item: (item.positions.shape, item.color, item.size),
    ),
    SegmentSet: (
        _add_segments,
        _move_segments,
        lambda item: (item.segments.shape, item.color, item.width),
    ),
    Frame: (_add_frame, _move_frame, lambda item: item.axes_length),
}


class ViserView:
    """Keeps one viser node per scene item name, hidden while the name is absent."""

    def __init__(self, server: Any) -> None:
        self._server = server
        self._ground = setup_scene(server)
        self._camera = StartCamera(server)
        self._drawn: dict[str, tuple[Any, Any]] = {}  # name -> (handle, layout)
        self._visible: set[str] = set()
        self._paths: set[str] = set()
        self._labels: tuple[str, ...] = ()
        self._label_text = server.gui.add_markdown("")

    def _check_not_nested(self, path: str) -> None:
        """Refuse a node that sits above or below a drawn one in the path."""
        for drawn in self._paths:
            if path.startswith(f"{drawn}/") or drawn.startswith(f"{path}/"):
                raise ValueError(
                    f"scene items {path!r} and {drawn!r} nest in viser; "
                    "give them a common prefix instead"
                )
        self._paths.add(path)

    def update(self, scene: Scene) -> None:
        present: set[str] = set()
        for item in (*scene.points, *scene.segments, *scene.frames):
            add, move, layout_of = _KINDS[type(item)]
            layout = layout_of(item)
            handle, drawn_layout = self._drawn.get(item.name, (None, None))
            if layout == drawn_layout:
                move(handle, item)
                handle.visible = True
            else:
                if handle is None:
                    self._check_not_nested(_path(item))
                self._drawn[item.name] = (add(self._server, item), layout)
            present.add(item.name)
        for name in self._visible - present:
            self._drawn[name][0].visible = False
        self._visible = present

        if scene.labels != self._labels:
            self._labels = scene.labels
            self._label_text.content = "  \n".join(scene.labels)
        if scene.floor_y is not None:
            self._ground.follow(scene.floor_y)
        self._camera.frame(scene)
