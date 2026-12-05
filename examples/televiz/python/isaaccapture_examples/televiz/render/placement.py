# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the picture sits: the camera package's placement of a plane, in a frame
that turns with the camera.

The camera package seats a plane from the operator's head alone, by one of four
rules, its ``lock_mode``. Here the same rules run in a frame that carries
the camera's orientation and pivots on where the operator's eye was when
the picture was last seated:

- ``gimbal``: the picture follows the operator's position and turns with
  the camera.
- ``world``: its home stays where it was seated, and it swings about that
  place with the camera.
- ``lazy``: as ``world``, and it is seated anew in front of the operator
  once it is no longer there: after a look away, a walk, or a turn of the
  camera that the head did not follow.
- ``head``: it stays in front of the eyes. The camera's turn cancels out,
  so nothing is stabilized.

The lazy rule is a placement's because it moves a plane. A rule that
re-seats every kind of view would belong in the Viewpoint
(render/viewpoint.py).

With the stabilization off, the frame is left out: the plane is seated by
the camera package's own rule, from the head alone, and no longer turns with the
camera.

Pure NumPy over the camera package's strategies: no session and no layer.
"""

from __future__ import annotations

import math
import time
from typing import Callable, NamedTuple, Optional, Tuple

import numpy as np

from .. import cameras
from ..pipeline.config import CAMERA_PACKAGE_INSTALL, LOCK_MODES, ConfigError
from .viewpoint import quat_wxyz


def camera_package_placements():
    """The camera package's placement strategies, which this example does
    not copy."""
    try:
        placements = cameras.placements()
    except ImportError as exc:
        raise ConfigError(
            "the picture is placed by the camera package, which cannot be "
            f"imported here: run `{CAMERA_PACKAGE_INSTALL}` (the guide's 'Setup'): "
            f"{exc}"
        ) from exc
    return placements


def true_size(model, distance: float) -> Tuple[float, float]:
    """Width and height in metres of a plane ``distance`` away that covers
    the field of view of the camera ``model`` describes."""
    return (model.width * distance / model.fx, model.height * distance / model.fy)


def placement_config(settings, model):
    """The camera package's ``PlacementConfig`` for the config's ``placement``
    section. A picture whose size is left out covers the field of view of
    the camera ``model`` describes."""
    size = settings.size
    return camera_package_placements().PlacementConfig(
        size_meters=(
            true_size(model, settings.distance)
            if size is None
            else (float(size[0]), float(size[1]))
        ),
        distance=settings.distance,
        offset_x=settings.offset_x,
        offset_y=settings.offset_y,
        look_away_angle_deg=settings.look_away_angle_deg,
        reposition_distance=settings.reposition_distance,
        reposition_delay_s=settings.reposition_delay_s,
        transition_duration_s=settings.transition_duration_s,
    )


class Plane(NamedTuple):
    """A placed picture, in the XR world."""

    centre: np.ndarray
    rotation: np.ndarray  # its axes: x right, y up, +z toward the viewer
    size_meters: Tuple[float, float]


def _rotation(quat) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> rotation matrix."""
    w, x, y, z = (float(c) for c in quat)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


#: A head that looks along its frame's -z, as the camera package takes one.
_AHEAD = (1.0, 0.0, 0.0, 0.0)


def _turn(angle: float) -> np.ndarray:
    """A turn to the left by ``angle`` radians about the vertical."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _heading(rotation) -> Optional[float]:
    """Which way ``rotation`` looks over the ground, as a turn about the
    vertical; None when it looks straight up or down."""
    x, z = -rotation[0, 2], -rotation[2, 2]
    if math.hypot(x, z) < 1e-6:
        return None
    return math.atan2(-x, -z)


def _wrap(angle: float) -> float:
    """``angle`` in radians, as the short way round."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class CameraPlacement:
    """One picture's placement. Used on the frame loop's thread only."""

    def __init__(
        self, lock_mode: str, config, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if lock_mode not in LOCK_MODES:
            raise ConfigError(
                f"placement.lock_mode must be {'|'.join(LOCK_MODES)}, got {lock_mode!r}"
            )
        self._placements = camera_package_placements()
        self._lock_mode = lock_mode
        self._config = config  # the camera package's PlacementConfig
        self._clock = clock  # what the lazy rule's delay and glide go by
        self._stabilized = True  # the picture turns with the camera
        self._strategy = None
        self._origin: Optional[np.ndarray] = None  # where the strategy was seated
        self._pivot: Optional[np.ndarray] = None  # what the picture swings about
        # lazy: the seat's turn about the vertical, off the camera's heading.
        self._turned = 0.0
        self._away_since: Optional[float] = None
        self._glide = None  # (began, pivot, turned, to pivot, to turned)

    @property
    def lock_mode(self) -> str:
        return self._lock_mode

    @property
    def config(self):
        return self._config

    @property
    def stabilized(self) -> bool:
        return self._stabilized

    def seat(self) -> None:
        """Seat the picture anew with the next update: on the camera's
        axis, about where the eye then is. With the stabilization off, in
        front of the head."""
        self._strategy = None

    def set_stabilized(self, stabilized: bool) -> None:
        """Let the picture turn with the camera, or place it from the head
        alone, as the camera package does. Either way it is seated anew."""
        self._stabilized = bool(stabilized)
        self.seat()

    def set_lock_mode(self, lock_mode: str) -> None:
        if lock_mode not in LOCK_MODES:
            raise ValueError(f"no lock mode {lock_mode!r}")
        self._lock_mode = lock_mode
        self.seat()

    def retune(self, config) -> None:
        """Take another size, distance or offset without seating anew."""
        self._config = config
        if self._strategy is not None:
            self._strategy.retune(config)

    def update(self, eye, head_rotation, camera_rotation) -> Plane:
        """This frame's plane. ``eye`` is where the picture is seen from,
        ``head_rotation`` the head's axes and ``camera_rotation`` the
        camera's (both x right, y up, +z back), all in the XR world."""
        eye = np.asarray(eye, dtype=np.float64)
        head = np.asarray(head_rotation, dtype=np.float64)
        if not self._stabilized:
            return self._by_the_head(eye, head)
        camera = np.asarray(camera_rotation, dtype=np.float64)
        if self._strategy is None:
            # lazy is world, seated anew by _come_back.
            rule = "world" if self._lock_mode == "lazy" else self._lock_mode
            self._strategy = self._placements.build(rule, self._config)
            self._origin = self._pivot = eye.copy()
            self._turned, self._away_since, self._glide = 0.0, None, None
            # Seated by a head that looks along the camera's axis, which is
            # where a recenter has put the operator's heading.
            self._strategy.update(tuple(eye), _AHEAD)
        if self._lock_mode == "lazy":
            self._come_back(eye, head, camera)
        frame = _turn(self._turned) @ camera  # the axes the picture is seated in
        # The head as that frame sees it.
        seen_from = self._origin + frame.T @ (eye - self._pivot)
        placed = self._strategy.update(
            tuple(float(c) for c in seen_from),
            tuple(float(q) for q in quat_wxyz(frame.T @ head)),
        )
        centre = self._pivot + frame @ (np.asarray(placed.position) - self._origin)
        if self._lock_mode == "head":
            rotation = frame @ _rotation(placed.orientation)
        else:
            # These rules turn the plane about the vertical to face the
            # operator. The world's vertical: a turn about a tilted camera's
            # would roll the picture.
            w, _, y, _ = placed.orientation
            rotation = _turn(2.0 * math.atan2(y, w)) @ frame
        return Plane(centre, rotation, tuple(placed.size_meters))

    def _by_the_head(self, eye, head) -> Plane:
        """The plane as the camera package places it: its strategy for the lock
        mode, in the XR world, seated by the head at its first update."""
        if self._strategy is None:
            self._strategy = self._placements.build(self._lock_mode, self._config)
        placed = self._strategy.update(
            tuple(float(c) for c in eye),
            tuple(float(q) for q in quat_wxyz(head)),
        )
        return Plane(
            np.asarray(placed.position, dtype=np.float64),
            _rotation(placed.orientation),
            tuple(placed.size_meters),
        )

    def _come_back(self, eye, head, camera) -> None:
        """The lazy rule: once the picture has not been in front of the
        operator for the delay, glide its seat to where it would be seated
        as the glide ends, about the eye and at the camera's tilt.

        Judged here and not by the camera package's lazy lock, which goes by the
        head alone in a level world: this picture also leaves with a turn
        of the camera, and the camera's frame can be tilted."""
        now, config = self._clock(), self._config
        ahead, along = _heading(head), _heading(camera)
        if ahead is not None and along is not None:
            # Where a world-locked picture sits about its seat does not
            # depend on the head.
            seat = (
                np.asarray(self._strategy.update(tuple(self._origin), _AHEAD).position)
                - self._origin
            )
            centre = self._pivot + _turn(self._turned) @ camera @ seat
            wanted = ahead - along
            there = eye + _turn(wanted) @ camera @ seat
            to = centre - eye
            off = (
                0.0
                if math.hypot(to[0], to[2]) < 1e-6
                else abs(math.degrees(_wrap(math.atan2(-to[0], -to[2]) - ahead)))
            )
            away = off > config.look_away_angle_deg or (
                config.reposition_distance > 0.0
                and float(np.linalg.norm(centre - there)) > config.reposition_distance
            )
            if not away:
                self._away_since = None
            elif self._away_since is None:
                self._away_since = now
            elif (
                self._glide is None
                and now - self._away_since >= config.reposition_delay_s
            ):
                self._glide = (
                    now,
                    self._pivot,
                    self._turned,
                    eye.copy(),
                    self._turned + _wrap(wanted - self._turned),  # the short way
                )
            if self._glide is not None:
                # It ends where the picture would be seated when it ends:
                # the camera and the operator move on while it runs. The
                # end is followed from where it last was, so that it keeps
                # its way round when it passes behind the operator.
                began, pivot, turned, _, to_turned = self._glide
                self._glide = (
                    began,
                    pivot,
                    turned,
                    eye.copy(),
                    to_turned + _wrap(wanted - to_turned),
                )
        if self._glide is not None:
            began, pivot, turned, to_pivot, to_turned = self._glide
            over = config.transition_duration_s
            t = min((now - began) / over, 1.0) if over > 0.0 else 1.0
            s = t * t * (3.0 - 2.0 * t)
            self._pivot = pivot + (to_pivot - pivot) * s
            self._turned = turned + (to_turned - turned) * s
            if t >= 1.0:
                self._glide = self._away_since = None
