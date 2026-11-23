# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Draws a ``Scene`` in a viser server.

Only calls that viser 0.2 and viser 1.1 both accept are used here: which of the
two is installed depends on how the environment was resolved (see the viser
note in this example's pyproject.toml).
"""

from typing import Any

import numpy as np

from ..scene import Frame, PointSet, Scene, SegmentSet


def _aim(camera: Any, floor: float) -> None:
    """Stand back from the floor at eye height, looking at torso height."""
    camera.position = (0.0, floor + 1.5, 2.5)
    camera.look_at = (0.0, floor + 0.9, 0.0)


class GroundGrid:
    """The ground grid and the default camera, kept on the tracked floor.

    A runtime with no stage space reports a head-relative origin: y=0 is then
    at eye height, and a grid fixed there floats above the skeleton.
    """

    def __init__(self, server: Any, handle: Any, smoothing: float = 0.05) -> None:
        self._server = server
        self._handle = handle
        self._smoothing = smoothing
        self._y: float | None = None
        # viser 1.x: the server's initial camera. A camera set on a client as it
        # connects is lost when it reaches the browser before the page is ready.
        self._initial_camera = getattr(server, "initial_camera", None)
        if self._initial_camera is not None:
            _aim(self._initial_camera, floor=0.0)
        else:

            @server.on_client_connect
            def _(client: Any) -> None:
                _aim(client.camera, 0.0 if self._y is None else self._y)

    def follow(self, floor_y: float) -> None:
        # Ease toward it: one mistracked frame should not drop the floor.
        first = self._y is None
        self._y = floor_y if first else self._y + self._smoothing * (floor_y - self._y)
        self._handle.position = (0.0, self._y, 0.0)
        # Re-aim once, when the floor is first known; every frame would fight
        # the mouse.
        if first:
            if self._initial_camera is not None:
                _aim(self._initial_camera, self._y)
            for client in self._server.get_clients().values():
                _aim(client.camera, self._y)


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
    return GroundGrid(server, grid)


def _wxyz(xyzw: np.ndarray) -> tuple[float, float, float, float]:
    x, y, z, w = (float(value) for value in xyzw)
    return (w, x, y, z)


def _add_points(server: Any, item: PointSet) -> Any:
    return server.scene.add_point_cloud(
        f"/{item.name}",
        points=item.positions,
        colors=item.color,
        point_size=item.size,
    )


def _move_points(handle: Any, item: PointSet) -> None:
    handle.points = item.positions


def _add_segments(server: Any, item: SegmentSet) -> Any:
    return server.scene.add_line_segments(
        f"/{item.name}",
        points=item.segments,
        colors=item.color,
        # Pixels in both viser lines; 1.1 spells it thickness_units="screen".
        line_width=item.width,
    )


def _move_segments(handle: Any, item: SegmentSet) -> None:
    handle.points = item.segments


def _add_frame(server: Any, item: Frame) -> Any:
    return server.scene.add_frame(
        f"/{item.name}",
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
        self._drawn: dict[str, tuple[Any, Any]] = {}  # name -> (handle, layout)
        self._visible: set[str] = set()
        self._labels: tuple[str, ...] = ()
        self._label_text = server.gui.add_markdown("")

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
