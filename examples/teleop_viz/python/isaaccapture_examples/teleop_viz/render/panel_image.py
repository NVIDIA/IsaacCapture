# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A ``Scene`` drawn as a flat picture on the CPU, for the headset panel.

The picture is an orthographic view. Its upper part shows the scene and a band
along the bottom holds ``Scene.labels``; the band has a fixed height, so the
scene does not move when a label comes or goes.
"""

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..scene import Color, Frame, Scene

Box = tuple[int, int, int, int]  # left, top, right, bottom in pixels

PANEL_SIZE = (1024, 768)  # width, height in pixels
BACKGROUND = (16, 18, 24)

_TEXT = (236, 238, 242)
_AXES = ((235, 75, 75), (90, 205, 95), (85, 140, 250))  # X, Y, Z

# Sizes below are for a picture this tall and scale with the height.
_REFERENCE_HEIGHT = 768
_FONT_SIZE = 26
_LINE_HEIGHT = 34
_LABEL_LINES = 4
_LABEL_PAD = 12
_MIN_LINE = 4.0  # thinnest line that reads on the panel from arm's length
_MIN_DOT = 4.0  # radius
_AXIS_LINE = 5.0

_FILL = 0.75  # share of the scene area a fitted scene spans
_MIN_HEIGHT = 0.15  # metres; a single point does not fill the picture


@dataclass(frozen=True)
class Camera:
    """An orthographic view of the scene.

    The default direction is from behind, above and to the right of an operator
    who faces -Z, so their left is on the left of the picture.
    """

    target: tuple[float, float, float]  # drawn at the centre of the scene area
    height: float  # metres of the world the scene area shows top to bottom
    yaw: float = 30.0  # degrees about +Y, from behind the operator toward +X
    elevation: float = 30.0  # degrees above the horizon

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit world vectors that run right and up on the picture."""
        yaw, elevation = math.radians(self.yaw), math.radians(self.elevation)
        right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
        up = np.array(
            [
                -math.sin(yaw) * math.sin(elevation),
                math.cos(elevation),
                -math.cos(yaw) * math.sin(elevation),
            ]
        )
        return right, up


_IDLE_CAMERA = Camera(target=(0.0, 0.0, 0.0), height=1.0)
_MIN_GAZE = 0.05  # metres from the head to the subject; less has no direction
_MIN_LEVEL = 0.1  # of a unit gaze vector; less is looking straight up or down


def _unit(size: tuple[int, int]) -> float:
    return size[1] / _REFERENCE_HEIGHT


def label_box(size: tuple[int, int]) -> Box:
    """Where the labels go: a band along the bottom."""
    width, height = size
    band = round((_LABEL_LINES * _LINE_HEIGHT + 2 * _LABEL_PAD) * _unit(size))
    return (0, height - band, width, height)


def scene_box(size: tuple[int, int]) -> Box:
    """Where the scene goes: everything above the labels."""
    return (0, 0, size[0], label_box(size)[1])


def _subject(scene: Scene) -> np.ndarray:
    """The positions a camera frames, as (N, 3).

    Points and segments are the subject. A frame marks a pose that may sit far
    from them (the head, over a pair of hands), so frames count only when the
    scene has nothing else.
    """
    parts = [item.positions for item in scene.points]
    parts += [item.segments.reshape(-1, 3) for item in scene.segments]
    if not parts:
        parts = [_axis_ends(item).reshape(-1, 3) for item in scene.frames]
    if not parts:
        return np.empty((0, 3))
    return np.concatenate(parts).astype(np.float64)


def _axis_ends(frame: Frame) -> np.ndarray:
    """The frame's axes as (3, 2, 3) segments from its origin."""
    x, y, z, w = (float(value) for value in frame.orientation_xyzw)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    origin = np.asarray(frame.position, dtype=np.float64)
    tips = origin + frame.axes_length * rotation.T
    return np.stack((np.broadcast_to(origin, (3, 3)), tips), axis=1)


def fit(
    scene: Scene,
    size: tuple[int, int] = PANEL_SIZE,
    yaw: float = _IDLE_CAMERA.yaw,
    elevation: float = _IDLE_CAMERA.elevation,
) -> Camera | None:
    """The camera in that direction that frames the subject of ``scene``.

    None: the scene has nothing to frame.
    """
    vertices = _subject(scene)
    if len(vertices) == 0:
        return None
    right, up = replace(_IDLE_CAMERA, yaw=yaw, elevation=elevation).axes()
    across, along = vertices @ right, vertices @ up
    # The middle in depth too: a target inside the subject stays on it while
    # the camera turns.
    toward = np.cross(right, up)
    depth = vertices @ toward
    centre = (
        (across.min() + across.max()) / 2 * right
        + (along.min() + along.max()) / 2 * up
        + (depth.min() + depth.max()) / 2 * toward
    )
    left, top, box_right, bottom = scene_box(size)
    aspect = (bottom - top) / (box_right - left)
    height = max(np.ptp(along), np.ptp(across) * aspect, _MIN_HEIGHT) / _FILL
    return Camera(
        target=tuple(float(value) for value in centre),
        height=float(height),
        yaw=yaw,
        elevation=elevation,
    )


@dataclass(frozen=True)
class Eye:
    """Where the operator's head is, in the scene's coordinates."""

    position: tuple[float, float, float]
    heading: float | None  # degrees about +Y the gaze is turned from -Z; None: unknown


def _direction(scene: Scene, eye: Eye) -> tuple[float, float] | None:
    """Yaw and elevation that look at ``scene`` for this operator. None: no telling."""
    vertices = _subject(scene)
    if len(vertices) == 0:
        return None
    if not scene.from_head:
        if eye.heading is None:
            return None
        return eye.heading + _IDLE_CAMERA.yaw, _IDLE_CAMERA.elevation
    # The mean, not the middle of a box: it turns with the subject.
    gaze = vertices.mean(axis=0) - np.asarray(eye.position)
    distance = float(np.linalg.norm(gaze))
    if distance < _MIN_GAZE:
        return None
    gaze /= distance
    elevation = math.degrees(math.asin(min(max(-gaze[1], -1.0), 1.0)))
    if math.hypot(gaze[0], gaze[2]) >= _MIN_LEVEL:
        return math.degrees(math.atan2(-gaze[0], -gaze[2])), elevation
    # Straight down or up: the way the head faces is the top of the picture.
    return None if eye.heading is None else (eye.heading, elevation)


def _ease(now: float, goal: float, step: float) -> float:
    """``now`` moved toward the angle ``goal``, the short way round."""
    return now + step * ((goal - now + 180.0) % 360.0 - 180.0)


class FollowCamera:
    """Eases toward the camera that fits each scene, so the picture never jumps.

    Given the operator's ``Eye`` it looks at the scene from their head, or,
    for a scene that shows the operator, from behind them to their right.
    Either way the picture stays the same when they turn around.
    """

    def __init__(
        self, size: tuple[int, int] = PANEL_SIZE, smoothing: float = 0.1
    ) -> None:
        self._size = size
        self._smoothing = smoothing
        self._camera: Camera | None = None
        # Yaw and elevation in degrees. None: no eye has given a direction yet.
        self._aim: tuple[float, float] | None = None

    def follow(self, scene: Scene, eye: Eye | None = None) -> Camera:
        """The camera for this frame. An empty scene leaves it where it was.

        With no ``eye``, or one that gives no direction, the camera keeps the
        direction it has.
        """
        goal_aim = None if eye is None else _direction(scene, eye)
        # The first direction an eye gives is taken at once.
        jump = goal_aim is not None and self._aim is None
        if goal_aim is not None:
            if self._aim is None:
                self._aim = goal_aim
            else:
                self._aim = (
                    _ease(self._aim[0], goal_aim[0], self._smoothing),
                    _ease(self._aim[1], goal_aim[1], self._smoothing),
                )
        yaw, elevation = self._aim or (_IDLE_CAMERA.yaw, _IDLE_CAMERA.elevation)
        goal = fit(scene, self._size, yaw, elevation)
        if goal is None:
            return self._camera or _IDLE_CAMERA
        if self._camera is None or jump:
            self._camera = goal
        else:
            now, step = self._camera, self._smoothing
            self._camera = replace(
                goal,
                target=tuple(
                    a + step * (b - a) for a, b in zip(now.target, goal.target)
                ),
                height=now.height + step * (goal.height - now.height),
            )
        return self._camera


@lru_cache(maxsize=None)
def _font(size: int) -> ImageFont.FreeTypeFont:
    # Pillow's own scalable face: the same glyphs on every machine.
    return ImageFont.load_default(size)


def _rgb(color: Color) -> tuple[int, int, int]:
    return tuple(round(255 * min(max(channel, 0.0), 1.0)) for channel in color)


def render_scene(
    scene: Scene, camera: Camera, size: tuple[int, int] = PANEL_SIZE
) -> np.ndarray:
    """``scene`` seen by ``camera`` as an opaque (height, width, 4) uint8 RGBA picture."""
    image = Image.new("RGBA", size, (*BACKGROUND, 255))
    draw = ImageDraw.Draw(image)
    unit = _unit(size)
    left, top, box_right, bottom = scene_box(size)
    scale = (bottom - top) / camera.height  # pixels per metre
    right, up = camera.axes()
    centre = np.array([(left + box_right) / 2, (top + bottom) / 2])
    to_picture = np.stack((right, -up), axis=1) * scale

    def project(positions: np.ndarray) -> np.ndarray:
        return (positions - camera.target) @ to_picture + centre

    def lines(segments: np.ndarray, fill: tuple[int, int, int], width: float) -> None:
        for ends in project(segments.reshape(-1, 3)).reshape(-1, 4):
            draw.line(ends.tolist(), fill=fill, width=round(width))

    for item in scene.segments:
        lines(item.segments, _rgb(item.color), max(2 * item.width, _MIN_LINE) * unit)
    for item in scene.points:
        radius = max(item.size / 2 * scale, _MIN_DOT * unit)
        fill = _rgb(item.color)
        for x, y in project(item.positions).tolist():
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
    for item in scene.frames:
        for axis, fill in zip(_axis_ends(item), _AXES):
            lines(axis, fill, _AXIS_LINE * unit)

    # Wipe the band first: a scene the camera has not caught up with can reach it.
    band = label_box(size)
    draw.rectangle(band, fill=BACKGROUND)
    shown = list(scene.labels[:_LABEL_LINES])
    if len(scene.labels) > _LABEL_LINES:
        shown[-1] = f"+{len(scene.labels) - _LABEL_LINES + 1} more"
    font = _font(round(_FONT_SIZE * unit))
    for row, text in enumerate(shown):
        origin = (
            band[0] + 2 * _LABEL_PAD * unit,
            band[1] + (_LABEL_PAD + row * _LINE_HEIGHT) * unit,
        )
        draw.text(origin, text, font=font, fill=_TEXT)
    return np.array(image)
