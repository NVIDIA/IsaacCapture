# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scene's picture on a panel in the XR headset.

The panel owns the XR session and lends it to ``TeleopSession`` through
``session_factory``, so tracking and the panel run in one session.
``isaaccapture.viz`` loads Vulkan and cupy loads CUDA, so the caller passes
both in (``load_viz``, ``cupy_upload``) and nothing here imports them.
"""

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..scene import Scene
from ..session import APP_NAME
from .panel_image import Eye, FollowCamera, render_scene

logger = logging.getLogger("isaaccapture.examples.teleop_viz.headset_panel")

_IDENTITY_WXYZ = (1.0, 0.0, 0.0, 0.0)
_IDLE_SLEEP = 0.01  # seconds between frames while the headset shows nothing
_MIN_LEVEL = 0.1  # of a unit gaze vector; less is looking straight up or down

Pose = tuple[tuple[float, float, float], tuple[float, float, float, float]]


class HeadsetUnavailable(ValueError):
    """This machine cannot show a headset panel. The message names the fix."""


class PanelError(RuntimeError):
    """The headset panel could not start, or stopped working."""


@dataclass(frozen=True)
class PanelConfig:
    head_locked: bool  # False: stays where it was first placed in the room
    distance: float  # metres from the head to the panel
    width: float  # metres
    xr_wait: int  # seconds to wait for the headset; negative waits without limit
    size: tuple[int, int]  # pixels, width then height


def load_viz() -> Any:
    """The ``isaaccapture.viz`` module."""
    try:
        import isaaccapture.viz as viz
    except ImportError as error:
        raise HeadsetUnavailable(
            f"--headset needs isaaccapture.viz, which did not load ({error}). "
            "Install an Isaac Capture wheel built with -DBUILD_VIZ=ON."
        ) from error
    return viz


def cupy_upload() -> Callable[[np.ndarray], Any]:
    """cupy's copy of a host array to the GPU, after checking that it works."""
    try:
        import cupy

        cupy.asarray(np.zeros((1, 1, 4), dtype=np.uint8))
    except Exception as error:
        raise HeadsetUnavailable(
            f"--headset needs a working cupy to put the panel on the GPU ({error}). "
            "Install the build that matches your CUDA version, for example "
            "`pip install cupy-cuda12x` for CUDA 12."
        ) from error
    return cupy.asarray


def _rotate(wxyz: Sequence[float], vector: Sequence[float]) -> np.ndarray:
    w, axis = wxyz[0], np.asarray(wxyz[1:], dtype=float)
    vector = np.asarray(vector, dtype=float)
    twice = 2.0 * np.cross(axis, vector)
    return vector + w * twice + np.cross(axis, twice)


def head_locked_pose(
    position: Sequence[float], wxyz: Sequence[float], distance: float
) -> Pose:
    """Straight ahead of the head and turned with it."""
    centre = np.asarray(position, dtype=float) + _rotate(wxyz, (0.0, 0.0, -distance))
    return tuple(centre.tolist()), tuple(float(value) for value in wxyz)


def heading(wxyz: Sequence[float]) -> float | None:
    """Radians about +Y that the gaze is turned from -Z. None: it has no heading."""
    ahead = _rotate(wxyz, (0.0, 0.0, -1.0))
    if math.hypot(ahead[0], ahead[2]) < _MIN_LEVEL:
        return None
    return math.atan2(-ahead[0], -ahead[2])


def level_pose(
    position: Sequence[float], wxyz: Sequence[float], distance: float
) -> Pose | None:
    """Ahead of the head at its height, upright. None: the gaze has no heading."""
    yaw = heading(wxyz)
    if yaw is None:
        return None
    ahead = np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])
    centre = np.asarray(position, dtype=float) + distance * ahead
    return tuple(centre.tolist()), (math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0)


class HeadsetPanel:
    """One quad layer in a display session that this object owns.

    ``mode`` defaults to the XR headset. ``DisplayMode.kOffscreen`` draws the
    same panel into a host-readable target, for a machine with no headset.
    """

    def __init__(
        self,
        config: PanelConfig,
        *,
        viz: Any,
        upload: Callable[[np.ndarray], Any],
        sleep: Callable[[float], None] = time.sleep,
        mode: Any = None,
    ) -> None:
        self._config = config
        self._viz = viz
        self._upload = upload
        self._sleep = sleep
        self._mode = viz.DisplayMode.kXr if mode is None else mode
        self._camera = FollowCamera(config.size)
        self._layer: Any = None
        self._placed = False
        self._first_head: Any = None
        self._eye: Eye | None = None  # the head, for the camera
        self.session: Any = None

    def start(self, required_extensions: Sequence[str] = ()) -> None:
        """Open the display session and add the panel to it.

        In XR this blocks until a headset attaches or ``xr_wait`` runs out.
        """
        viz = self._viz
        width, height = self._config.size
        session = viz.VizSessionConfig()
        session.mode = self._mode
        session.app_name = APP_NAME
        session.window_width, session.window_height = width, height
        session.xr_system_wait_seconds = self._config.xr_wait
        session.required_extensions = list(required_extensions)
        try:
            self.session = viz.VizSession.create(session)
        except RuntimeError as error:
            raise PanelError(
                f"the headset panel could not open its display session: {error}"
            ) from error
        layer = viz.QuadLayerConfig()
        layer.name = "teleop_viz_panel"
        layer.resolution = viz.Resolution(width, height)
        layer.format = viz.PixelFormat.kRGBA8
        # Opaque: an alpha-blended layer takes the frame off CloudXR's
        # colour-only streaming path.
        layer.alpha_blend = False
        # The XR runtime samples the texture itself and never reads a mip chain.
        layer.generate_mipmaps = False
        # XR refuses to draw a frame with no placement, and the head pose comes
        # later: start straight ahead of the origin.
        layer.placement = self._placement(
            ((0.0, 0.0, -self._config.distance), _IDENTITY_WXYZ)
        )
        self._layer = self.session.add_quad_layer(layer)

    def session_factory(self, required_extensions: list[str]) -> Any:
        """``TeleopSessionConfig.oxr_session_factory``: the XR session to track in."""
        from isaaccapture.oxr import OpenXRSessionHandles

        self.start(required_extensions)
        return OpenXRSessionHandles(*self.session.get_oxr_handles())

    def show(self, scene: Scene) -> None:
        """Draw ``scene`` and present the picture."""
        camera = self._camera.follow(scene, self._eye)
        self.present(render_scene(scene, camera, self._config.size))

    def present(self, image: np.ndarray) -> None:
        """Put ``image`` on the panel and render one frame, at the headset's pace.

        Raises:
            PanelError: the panel stopped working; it is not usable afterwards.
        """
        try:
            if self._mode == self._viz.DisplayMode.kXr:
                self._follow_head()
            self._layer.submit(self._upload(image))
            frame = self.session.render()
        except Exception as error:
            logger.warning("the headset panel failed, stopping the run: %s", error)
            raise PanelError(f"the headset panel failed: {error}") from error
        if not frame.should_render:
            # A session that is not running yet returns at once, with no frame
            # to wait for.
            self._sleep(_IDLE_SLEEP)

    def should_close(self) -> bool:
        return self.session.should_close()

    def destroy(self) -> None:
        """Close the display session. Safe to call twice, or before ``start``."""
        session, self.session, self._layer = self.session, None, None
        if session is not None:
            session.destroy()

    def _follow_head(self) -> None:
        head = self.session.head_pose_now()
        if head is None:
            return
        yaw = heading(head.orientation)
        self._eye = Eye(
            tuple(float(value) for value in head.position),
            None if yaw is None else math.degrees(yaw),
        )
        if self._placed and not self._config.head_locked:
            return
        place = head_locked_pose if self._config.head_locked else level_pose
        pose = place(head.position, head.orientation, self._config.distance)
        if pose is None:
            return
        self._layer.set_placement(self._placement(pose))
        # With no headset connected the runtime reports one fixed pose. A panel
        # that stays in the room waits for a pose that moved, so it ends up in
        # front of the person and not in front of that placeholder.
        seen = (tuple(head.position), tuple(head.orientation))
        if self._first_head is None:
            self._first_head = seen
        self._placed = self._config.head_locked or seen != self._first_head

    def _placement(self, pose: Pose) -> Any:
        width, height = self._config.size
        position, wxyz = pose
        return self._viz.QuadLayerPlacement(
            pose=self._viz.Pose3D(position=position, orientation=wxyz),
            size_meters=(self._config.width, self._config.width * height / width),
        )
