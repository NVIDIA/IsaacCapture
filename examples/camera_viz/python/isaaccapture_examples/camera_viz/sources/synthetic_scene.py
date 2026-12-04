# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A stereo camera that is drawn instead of captured.

A pair of pinhole eyes turns slowly inside a scene: an MJCF file that
MuJoCo's renderer, the one in ``isaaccapture``, draws for both eyes at one
instant. The calibration is exact and the camera's pose is known, so code
that computes on the pair has something to work on with no hardware.

The camera rests at the scene's site named ``camera``, looking along the
site's -z axis with +y up. ``scene_rotation`` and the calibration use a
camera's own axes at rest: x right, y down, z forward.
"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..pipeline import Frame, FrameSource, SourceSpec, StereoCalibration
from ._egl import choose_egl_device, egl_device_addresses
from ._helpers import CaptureMailbox

#: The distance between the two eyes.
BASELINE_M = 0.063
#: The focal length in pixels, as a fraction of the image width: a
#: horizontal field of view of 77 degrees.
FOCAL_PER_WIDTH = 0.625
#: The camera holds still this long before it starts to turn.
STILL_S = 2.0
#: It then swings left and right and nods, each as a sine.
YAW_DEG, YAW_PERIOD_S = 35.0, 10.0
PITCH_DEG, PITCH_PERIOD_S = 8.0, 7.0
#: The scenes that ship with the example: ``scenes/<name>.xml``, beside
#: this file.
SCENES = ("room",)
#: The site of a scene where the camera rests.
CAMERA_SITE = "camera"

# How long stop() waits for the drawing thread.
_STOP_S = 5.0
# The nearest and the farthest surface that is drawn.
_NEAR_M, _FAR_M = 0.05, 100.0
# Between a camera's axes, y down and z forward, and those of the site and
# of OpenXR, y up and z back.
_FLIP = np.diag([1.0, -1.0, -1.0])


def scene_rotation(seconds: float, still_s: float = STILL_S) -> np.ndarray:
    """The camera's orientation ``seconds`` after it started: the 3x3
    rotation that takes a vector from the camera's frame to the world's.
    Positive yaw turns it to the right, positive pitch tilts it up."""
    moving = max(0.0, seconds - still_s)
    yaw = math.radians(YAW_DEG) * math.sin(2.0 * math.pi * moving / YAW_PERIOD_S)
    pitch = math.radians(PITCH_DEG) * math.sin(2.0 * math.pi * moving / PITCH_PERIOD_S)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    about_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    return about_y @ about_x


def is_scene_file(scene) -> bool:
    """Whether ``scene`` is the path of an MJCF file, not a scene's name."""
    return isinstance(scene, (str, os.PathLike)) and str(scene).lower().endswith(".xml")


def scene_file(scene) -> Path:
    """The MJCF file ``scene`` stands for: a shipped scene by its name, or
    the path of a file. Raises ValueError for anything else."""
    if isinstance(scene, str) and scene in SCENES:
        return Path(__file__).parent / "scenes" / f"{scene}.xml"
    if is_scene_file(scene):
        return Path(scene).expanduser()
    raise ValueError(
        f"unknown scene {scene!r} (scenes: {', '.join(SCENES)}, or the path of "
        "an MJCF file, .xml)"
    )


def scene_calibration(width: int, height: int) -> StereoCalibration:
    """The calibration of the drawn pair at ``width`` x ``height``: square
    pixels, the optical axis through the middle of the image, the right eye
    ``BASELINE_M`` to the right of the left."""
    focal = FOCAL_PER_WIDTH * width
    K = np.array(
        [
            [focal, 0.0, (width - 1) / 2.0],
            [0.0, focal, (height - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return StereoCalibration(
        width=width,
        height=height,
        left_K=K,
        left_D=np.zeros(5),
        right_K=K.copy(),
        right_D=np.zeros(5),
        R=np.eye(3),
        T=np.array([-BASELINE_M, 0.0, 0.0]),
        rectified=True,
    )


class _SceneRenderer:
    """Both eyes of a scene file, drawn by MuJoCo's renderer.

    Made, used and closed on one thread: its OpenGL context belongs to the
    thread that makes it. The only code here that reaches into
    ``isaaccapture``.
    """

    @staticmethod
    def backend():
        """The renderer's module. Imported when a camera starts, so that
        ``sources`` loads where ``isaaccapture`` is not installed."""
        try:
            from isaaccapture.viz.robot import _robot_twin
        except ImportError as exc:
            raise RuntimeError(
                "a drawn scene needs the MuJoCo renderer of `isaaccapture`, in "
                f"its viz module on Linux, which could not be loaded here ({exc}). "
                "`camera_viz.sh setup` installs `isaaccapture` with the viewer."
            ) from exc
        return _robot_twin

    def __init__(
        self, scene_path: Path, calibration: StereoCalibration, gpu: Optional[str]
    ) -> None:
        """Draws the rectified pair ``calibration`` describes. ``gpu`` is the
        PCI address of the card the frames are on, and so the one to draw
        on."""
        from scipy.spatial.transform import Rotation

        twin = self.backend()
        self._rotation = Rotation
        self._baseline = -float(calibration.T[0])
        width, height = calibration.width, calibration.height
        # The edges of the image as angles from the optical axis: a pixel's
        # centre is a whole number, so the image starts half a pixel before 0.
        K = calibration.left_K
        left, right = (-0.5 - K[0, 2]) / K[0, 0], (width - 0.5 - K[0, 2]) / K[0, 0]
        up, down = (K[1, 2] + 0.5) / K[1, 1], (K[1, 2] + 0.5 - height) / K[1, 1]
        self._fovs = [math.atan(edge) for edge in (left, right, up, down)] * 2

        self._renderer = self._context = None
        try:
            self._context = twin.GlContext(
                width, height, choose_egl_device(gpu, egl_device_addresses())
            )
            self._context.make_current()
            scene = twin.Scene(str(scene_path))
            # The image is read back without resolving samples.
            scene.disable_multisampling()
            scene.forward()
            site = scene.id(twin.ObjType.SITE, CAMERA_SITE)
            if site < 0:
                raise RuntimeError(
                    f"{scene_path} has no site named {CAMERA_SITE!r}: the camera "
                    "rests at that site, looking along its -z axis with +y up"
                )
            # The renderer takes each eye's pose in OpenXR's axes and carries
            # it into the scene with a transform of its own, undone here.
            origin = np.array(twin.mj_from_xr_pos((0.0, 0.0, 0.0)))
            scene_from_xr = np.column_stack(
                [
                    np.array(twin.mj_from_xr_pos(tuple(axis))) - origin
                    for axis in np.eye(3)
                ]
            )
            rest = np.array(scene.site_xmat[site]).reshape(3, 3)
            self._xr_from_rest = scene_from_xr.T @ rest
            self._position = scene_from_xr.T @ (
                np.array(scene.site_xpos[site]) - origin
            )

            self._renderer = twin.Renderer(scene, width, height, 2, _NEAR_M, _FAR_M)
            # Nothing in the scene moves, so once is enough.
            self._renderer.update_scene()
        except BaseException:
            self.close()
            raise

    def draw(self, rotation: np.ndarray) -> tuple:
        """Draw both eyes of a camera turned by ``rotation``, which is
        ``scene_rotation``'s. Returns the left and the right image, RGBA8 on
        the GPU, valid until the next call."""
        turned = self._xr_from_rest @ _FLIP @ rotation @ _FLIP
        x, y, z, w = self._rotation.from_matrix(turned).as_quat()
        poses = []
        for side in (-0.5, 0.5):
            eye = self._position + turned[:, 0] * (side * self._baseline)
            poses += [*eye, w, x, y, z]
        self._renderer.render(poses, self._fovs)
        return self._renderer.color(0), self._renderer.color(1)

    def close(self) -> None:
        """Free the renderer and then its context, on their own thread."""
        if self._renderer is not None:
            self._renderer.close()
        self._renderer = self._context = None


class SyntheticSceneSource(FrameSource):
    """Both eyes of each drawing of a scene, in one frame.

    ``scene`` is a shipped scene's name or the path of an MJCF file. A frame
    is stamped when it is drawn, and ``rotation_at`` gives the camera's true
    orientation for that stamp.
    """

    def __init__(
        self,
        name: str,
        width: int,
        height: int,
        fps: float = 30.0,
        still_s: float = STILL_S,
        scene: str | os.PathLike = "room",
    ) -> None:
        try:
            import cupy as cp
        except ImportError as e:
            raise RuntimeError(
                "SyntheticSceneSource requires CuPy. Run `camera_viz.sh setup` "
                "to install the package matching your CUDA toolkit."
            ) from e
        if width <= 0 or height <= 0:
            raise ValueError(f"SyntheticSceneSource: bad size {width}x{height}")
        self._scene_path = scene_file(scene)
        if not self._scene_path.is_file():
            raise FileNotFoundError(
                f"SyntheticSceneSource: no scene file at {self._scene_path}"
            )
        self._cp = cp
        self._spec = SourceSpec(
            name=name, width=width, height=height, pixel_format="rgba8"
        )
        self._interval_s = 1.0 / fps if fps > 0.0 else 0.0
        self._still_s = float(still_s)
        self._calibration = scene_calibration(width, height)

        # Not zeroed: a slot is drawn in full before it is published.
        self._left = [cp.empty((height, width, 4), dtype=cp.uint8) for _ in range(3)]
        self._right = [cp.empty((height, width, 4), dtype=cp.uint8) for _ in range(3)]
        self._device = int(cp.cuda.Device().id)
        self._captures = CaptureMailbox(len(self._left))
        self._lock = threading.Lock()
        self._error: Optional[BaseException] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0_ns = 0

    @property
    def spec(self) -> SourceSpec:
        return self._spec

    @property
    def dropped_captures(self) -> int:
        """Drawings that were replaced before they were read."""
        return self._captures.dropped

    def calibration(self) -> StereoCalibration:
        return self._calibration

    def rotation_at(self, timestamp_ns: int) -> np.ndarray:
        """The camera's true orientation at the timestamp of a frame of
        the current session, as ``scene_rotation`` gives it."""
        return scene_rotation((timestamp_ns - self._t0_ns) * 1e-9, self._still_s)

    def start(self) -> None:
        if self._thread is not None:
            if self._thread.is_alive():
                if self._stop.is_set():
                    raise RuntimeError(f"Source {self._spec.name!r} is still stopping")
                return
            # stop() gave up waiting for this thread; it has ended since.
            self._thread = None
        _SceneRenderer.backend()  # says what is missing before a thread is made
        self._stop.clear()
        with self._lock:
            self._error = None
        # Nothing drawn for the last session is handed out in this one.
        self._captures.reset()
        self._t0_ns = time.monotonic_ns()
        self._thread = threading.Thread(
            target=self._produce_loop, name=f"scene_{self._spec.name}", daemon=False
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=_STOP_S)
            if self._thread.is_alive():
                return  # still loading or drawing; it ends on its own
            self._thread = None

    def latest(self) -> Optional[Frame]:
        with self._lock:
            if self._error is not None:
                raise RuntimeError(
                    f"Source {self._spec.name!r} failed: {self._error}"
                ) from self._error
        taken = self._captures.take()
        if taken is None:
            return None
        index, timestamp_ns = taken
        return Frame(
            image=self._left[index],
            image_right=self._right[index],
            timestamp_ns=timestamp_ns,
            source_id=self._spec.name,
            stream=0,
        )

    def _produce_loop(self) -> None:
        try:
            self._draw_frames()
        except BaseException as exc:
            # latest() forwards the failure to the reader.
            with self._lock:
                self._error = exc

    def _draw_frames(self) -> None:
        cp = self._cp
        # On the GPU the buffers are on, which need not be this thread's
        # default: the renderer draws on the thread's current one.
        with cp.cuda.Device(self._device) as device:
            renderer = _SceneRenderer(
                self._scene_path, self._calibration, device.pci_bus_id
            )
            try:
                due = time.monotonic()
                while not self._stop.is_set():
                    timestamp_ns = time.monotonic_ns()
                    index = self._captures.write_index()
                    left, right = renderer.draw(self.rotation_at(timestamp_ns))
                    # On the default stream: the renderer orders its images
                    # after the drawing for work on that stream only.
                    for buffers, drawn in ((self._left, left), (self._right, right)):
                        cp.copyto(buffers[index], cp.asarray(drawn))
                        # Opaque also where the scene is empty.
                        buffers[index][..., 3] = 255
                    # The reader may be on another stream.
                    cp.cuda.Stream.null.synchronize()
                    self._captures.publish(index, timestamp_ns)
                    if self._interval_s > 0.0:
                        # Against when each drawing is due, so that a late
                        # wake-up does not add up to a lower rate.
                        due += self._interval_s
                        remaining = due - time.monotonic()
                        if remaining > 0.0:
                            self._stop.wait(min(remaining, threading.TIMEOUT_MAX))
                        else:
                            due -= remaining  # behind: start again from this moment
            finally:
                renderer.close()
