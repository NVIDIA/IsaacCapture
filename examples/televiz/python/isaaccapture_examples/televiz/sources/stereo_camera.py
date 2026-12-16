# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The camera stage: stereo pairs from a camera of the camera package.

The entry in ``source.camera`` is handed to the camera package, which opens the
camera or says why it is not a stereo camera. This stage turns each pair
into the frame the tracker and the view take.

- A camera that reports its calibration needs no calibration file.
- A camera that hands out rectified images is only converted to gray;
  the others are rectified here.
- A camera with a picture of its own, a colour sensor beside a mono pair,
  is tracked on the pair and shown as that picture, turned into the left
  rectified eye's orientation. The few centimetres between the lenses do
  not matter to a view that is stabilized in orientation only.
- The images stay on the camera's GPU, and each published frame is this
  stage's own copy: the camera reuses its buffers. A frame's arrays are
  its alone, so a reader may hold it while later ones are published. Their
  memory goes back to CuPy's pool when the last reader lets go of it.
- A camera that stops delivering ends the run. Some of the camera package's
  sources reconnect on their own, which this stage does not wait for.
- A recording plays on while the stages set up, so the stage begins it
  again with its first step. One that loops starts over without saying so,
  and tracked across the jump it reads as camera motion: the stage knows
  the recording's first frames by sight and counts its restarts in the
  frames it publishes.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from typing import Optional

import numpy as np

from .. import cameras
from ..pipeline.config import CAMERA_PACKAGE_INSTALL, ConfigError, SourceConfig
from ..pipeline.mailbox import Mailbox
from ..pipeline.messages import CameraModel, StereoFrame
from ..pipeline.stage import Stage
from ._kernels import RGBA_GRAY_KERNEL_SRC, RGBA_RECTIFY_KERNEL_SRC
from ._rectify import (
    build_rectification,
    check_calibration_file,
    picture_undistortion,
)

log = logging.getLogger("isaaccapture.televiz.sources.stereo_camera")

#: How long the camera may take to deliver its first capture.
START_ALLOWANCE_S = 15.0
# A run that ends sooner than that with no frame says so, when the camera
# had at least this long.
NO_FRAME_WORD_S = 2.0
#: How long it may then go without delivering one.
GAP_ALLOWANCE_S = 3.0
#: How long a recording that does not loop may go without a frame before it
#: is taken to have played out. A slow recording gets twice the longest wait
#: between two of its frames, up to what a camera may go without one.
RECORDING_END_S = 1.0
#: How long to wait before asking the camera again when it had nothing new.
POLL_S = 0.001
#: How many captures in a row may carry a timestamp that does not increase.
#: A camera can repeat one at start or after a hiccup; a longer run means
#: its clock went back, and the tracker would drop every frame from then on.
REPEATS_ALLOWED = 30

#: How much of a looping recording's beginning is known by sight. A reader
#: that misses this much after a rewind does not see the recording start over.
RECORDING_START_S = 0.25
#: A beginning that shows nothing to know it by, such as a fade from black,
#: is read on until it holds this many frames that do, for this long at most.
_KNOWN_FRAMES = 3
_LEARN_AT_MOST_S = 2.0
#: A frame that equals a first frame counts as a restart only this far into
#: a play, as a part of the recording's length.
_RESTART_AFTER = 0.8
#: A frame's signature is its pixels at this many places along each side.
_SIGNATURE_GRID = 16

#: The lens model this example rectifies: OpenCV's standard one.
_LENS_MODEL = "brown_conrady"

_INSTALL = CAMERA_PACKAGE_INSTALL


def _camera_package():
    """The camera package's sources, the module its viewer and its sender
    share."""
    try:
        sources = cameras.sources()
    except ImportError as exc:
        raise ConfigError(
            "the camera is opened by the camera package, which is not in "
            f"this environment: run `{_INSTALL}` (the guide's 'Setup'): {exc}"
        ) from exc
    return sources


def resolve_camera(entry, base_dir) -> dict:
    """A copy of the camera entry with its file paths made absolute against
    ``base_dir``, the config file's directory."""
    if not isinstance(entry, dict):
        raise ConfigError(
            f"source.camera: expected a mapping, got {type(entry).__name__}"
        )
    entry = copy.deepcopy(entry)
    sources, listed = _camera_package(), {"cameras": [entry]}
    sources.resolve_video_paths(listed, base_dir)
    sources.resolve_scene_paths(listed, base_dir)
    return entry


def check_camera(entry, calibration: str = "", rectify_alpha: float = 0.0) -> bool:
    """Raise ConfigError unless the camera package can open ``entry`` as a stereo
    camera that the ``source`` section's other two settings suit: its
    calibration is known, its own or the file ``calibration`` names, and
    ``rectify_alpha`` asks for nothing its calibration lacks. Returns
    whether the camera delivers a picture of its own, which is then what is
    shown. Opens no camera."""
    if entry is None:
        raise ConfigError(
            "source.camera is missing: it describes the camera, in the "
            "camera package's format (see configs/fixed/zed.yaml)"
        )
    sources = _camera_package()
    try:
        traits = sources.describe_stereo_camera(entry)
    except (ValueError, TypeError, KeyError) as exc:
        raise ConfigError(f"source.camera: {exc}") from exc
    if not traits.calibrated:
        if not calibration:
            raise ConfigError(
                "source.camera: this camera stores no calibration: name its "
                "stereo calibration file in source.calibration"
            )
        check_calibration_file(calibration, rectify_alpha)
        if _is_recording(entry):
            _check_recording_size(entry, calibration)
    if traits.calibrated and not traits.rectified and rectify_alpha < 0.0:
        raise ConfigError(
            "source.rectify_alpha must be in [0, 1] for this camera: the "
            "calibration it stores holds no rectification to use"
        )
    return traits.picture


def _check_recording_size(entry, calibration: str) -> None:
    """Raise ConfigError when the recording's eyes are not of the size its
    calibration file is for, as the run would on the first frame. A file
    that cannot be read is left to the camera package, which names it."""
    import cv2

    from ._rectify import load_calib

    capture = cv2.VideoCapture(str(entry.get("path", "")))
    try:
        native = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        capture.release()
    if not (native[0] > 0 and native[1] > 0):
        return
    # The camera package's rule, in its sources/video_file.py: the entry's size,
    # per eye, or the file's own, whose width holds both eyes.
    eyes = 2 if entry.get("stereo") else 1
    try:
        size = (
            int(entry.get("width") or native[0] // eyes),
            int(entry.get("height") or native[1]),
        )
        calib = load_calib(calibration)
        calibrated = (int(calib["image_width"]), int(calib["image_height"]))
    except (TypeError, ValueError, KeyError):
        return  # refused elsewhere, by what reads the value
    if size != calibrated:
        raise ConfigError(
            f"source.camera: the recording is {size[0]}x{size[1]} per eye but "
            f"the calibration {calibration} is for {calibrated[0]}x{calibrated[1]}"
        )


def _is_recording(entry) -> bool:
    # the camera package's name for a recording, from its sources/__init__.py.
    return entry.get("type") == "video"


def _loops(entry) -> bool:
    """Whether the camera is a recording that plays in a loop, as
    the camera package plays one unless its entry says ``loop: false``: the default
    is in its sources/__init__.py."""
    return _is_recording(entry) and bool(entry.get("loop", True))


def _signature(image) -> bytes:
    """The image's pixels at a coarse grid of places, read back from its
    GPU: the same bytes for every decode of one frame of a file."""
    import cupy as cp

    with cp.cuda.Device(int(image.device.id)):
        pixels = cp.asarray(image)
        rows = max(1, pixels.shape[0] // _SIGNATURE_GRID)
        columns = max(1, pixels.shape[1] // _SIGNATURE_GRID)
        grid = pixels[rows // 2 :: rows, columns // 2 :: columns, :3]
        return cp.ascontiguousarray(grid).get().tobytes()


def _recording_length_s(entry) -> Optional[float]:
    """How long one play of the recording takes, at the rate the camera package
    plays it, or None when the file does not say."""
    import cv2

    capture = cv2.VideoCapture(str(entry.get("path", "")))
    try:
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        native_fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    try:
        # the camera package's rule, in its sources/video_file.py: the entry's fps,
        # or the file's own rate when the entry gives none.
        fps = float(entry.get("fps") or 0.0) or native_fps
    except (TypeError, ValueError):
        return None
    if not (frames > 0.0 and math.isfinite(fps) and fps > 0.0):
        return None
    return frames / fps


def _one_colour(signature: bytes) -> bool:
    """Whether the frame shows nothing to know it by: black, or burnt out."""
    return len(signature) > 1 and signature.count(signature[0]) == len(signature)


class _RecordingStart:
    """Sees a looping recording start over, by its first frames.

    Decoding a file gives the same pixels at every play, so a frame after
    a rewind equals one of the first frames bit for bit. Two things keep
    another frame from passing for one. A frame of one colour is not
    learned: a black frame equals every other. And with the recording's
    length known, a first frame counts only where a play is about to end.
    """

    def __init__(self, length_s: Optional[float] = None) -> None:
        self._first: set = set()  # the first frames' signatures
        self._began_ns: Optional[int] = None  # the play's start, in frame time
        self._beginning = True  # no frame since then was past the first ones
        # The stretch that is learned: a quarter of a short recording at most.
        self._span_ns = int(min(RECORDING_START_S, (length_s or math.inf) / 4) * 1e9)
        self._learn_until_ns = int(
            min(_LEARN_AT_MOST_S, (length_s or math.inf) / 2) * 1e9
        )
        self._play_ns = int(_RESTART_AFTER * length_s * 1e9) if length_s else 0

    def learn(self, signature: bytes, timestamp_ns: int) -> bool:
        """Take one of the frames the recording begins with. False, and
        the frame is not taken, once ``timestamp_ns`` is past them."""
        if self._began_ns is None:
            self._began_ns = timestamp_ns
        since = timestamp_ns - self._began_ns
        known = len(self._first) >= _KNOWN_FRAMES
        if since >= self._span_ns and (known or since >= self._learn_until_ns):
            return False
        if not _one_colour(signature):
            self._first.add(signature)
        # What was read past the first quarter second is the beginning too.
        self._span_ns = max(self._span_ns, since + 1)
        return True

    def play_begins(self) -> None:
        """The recording is played from its start again, by the stage."""
        self._beginning = True
        self._began_ns = None

    def starts_over(self, signature: bytes, timestamp_ns: int) -> bool:
        """Whether the recording started over with this frame: it is one
        of the first frames, and the play before it was at its end."""
        if self._began_ns is None:
            self._began_ns = timestamp_ns
        since = timestamp_ns - self._began_ns
        if signature in self._first:
            if self._beginning or since < self._play_ns:
                # The frames that follow the first, a still start, or a
                # frame in mid-recording that equals a first one.
                return False
            self._beginning = True
            self._began_ns = timestamp_ns
            return True
        if since >= self._span_ns:
            # Sooner, a frame that is not known is one of the first frames
            # that the reader missed while it learned them.
            self._beginning = False
        return False


class StereoCameraStage(Stage):
    """Publishes the stereo pairs of the camera in ``source.camera``."""

    def __init__(
        self, config: SourceConfig, frames_out: Mailbox, *, imu: bool = False
    ) -> None:
        entry = config.camera if isinstance(config.camera, dict) else {}
        super().__init__(f"camera:{entry.get('name', 'camera')}", own_cuda_stream=True)
        self._config = config
        self._frames_out = frames_out
        self._imu = imu
        self._camera = None
        self._clock = time.monotonic  # times the wait for a capture
        self._waiting_since = 0.0
        self._delivered = False
        self._prepared = False  # with the first capture
        self._seq = 0
        self._last_timestamp_ns: Optional[int] = None
        self._repeats = 0
        # Set for a recording that loops; a camera's stream goes on.
        self._recording_start: Optional[_RecordingStart] = None
        self._restarts = 0
        # A recording has played on since setup(): begin it again.
        self._rewind = False
        self._plays_once = False  # a recording that does not loop
        # The longest wait between two frames, for a recording's end. None
        # until there have been two.
        self._longest_gap_s: Optional[float] = None

    def stats_extra(self):
        dropped = getattr(self._camera, "dropped_captures", 0)
        if not dropped:
            return None
        captures = "capture was" if dropped == 1 else "captures were"
        return f"  └ camera: {dropped} {captures} replaced before being read"

    def setup(self) -> None:
        check_camera(
            self._config.camera, self._config.calibration, self._config.rectify_alpha
        )
        camera = _camera_package().build_stereo_camera(
            dict(self._config.camera), imu=self._imu
        )
        pixels = getattr(camera.spec, "pixel_format", "rgba8")
        if pixels != "rgba8":
            raise ConfigError(
                f"camera {camera.spec.name!r} delivers {pixels} images; this "
                "stage reads rgba8"
            )
        camera.start()
        self._camera = camera
        self._waiting_since = self._clock()
        self._rewind = _is_recording(self._config.camera)
        self._plays_once = self._rewind and not _loops(self._config.camera)
        if _loops(self._config.camera):
            self._recording_start = self._learn_start()

    def _learn_start(self) -> Optional[_RecordingStart]:
        """Read the frames the recording begins with, here where it starts
        to play. They are not published. None when stopped meanwhile."""
        start = _RecordingStart(_recording_length_s(self._config.camera))
        while not self._stop_event.is_set():
            frame = self._camera.latest()
            if frame is None:
                self._check_delivery()
                self._stop_event.wait(POLL_S)
                continue
            self._waiting_since = self._clock()
            if not start.learn(_signature(frame.image), frame.timestamp_ns):
                return start
        return None

    def teardown(self) -> None:
        if self._camera is not None:
            waited = self._clock() - self._waiting_since
            if not self._delivered and waited > NO_FRAME_WORD_S:
                # A run that ends before the start allowance would end
                # without a word on why nothing was shown.
                log.warning(
                    "camera %r delivered no frame in the %.0f s it was open: is "
                    "it connected, and may this user read it? Its own messages "
                    "are above",
                    self._camera.spec.name,
                    waited,
                )
            self._camera.stop()
            self._camera = None

    def step(self) -> bool:
        frame = self._camera.latest()
        if frame is None:
            self._check_delivery()
            self._stop_event.wait(POLL_S)
            return False
        host_recv_ns = time.monotonic_ns()
        now = self._clock()
        if self._delivered:
            gap = now - self._waiting_since
            self._longest_gap_s = max(self._longest_gap_s or 0.0, gap)
        self._waiting_since = now
        self._delivered = True
        name = self._camera.spec.name
        if frame.image_right is None:
            raise RuntimeError(f"camera {name!r} gave a frame with one eye")
        if frame.stream:
            # the camera package's sources finish their writes before publishing.
            raise RuntimeError(f"camera {name!r}: a frame on a CUDA stream of its own")
        last = self._last_timestamp_ns
        if last is not None and frame.timestamp_ns <= last:
            # The tracker cannot take a timestamp that does not increase.
            self._repeats += 1
            if self._repeats > REPEATS_ALLOWED:
                raise RuntimeError(
                    f"camera {name!r}: {self._repeats} captures in a row carry a "
                    f"timestamp that does not increase ({frame.timestamp_ns} after "
                    f"{last}): its clock went back"
                )
            return False
        self._repeats = 0
        if not self._prepared:
            # Preparing takes longer than a camera keeps a frame intact, so
            # this capture only says what the camera delivers. The next one
            # is the first to be published.
            self._begin(frame)
            if self._rewind:
                self._play_from_the_start()
            return False
        if self._picture_maps is not None and frame.picture is None:
            raise RuntimeError(f"camera {name!r} gave a frame without its picture")
        self.mark_work_start()
        if self._recording_start is not None and self._recording_start.starts_over(
            _signature(frame.image), frame.timestamp_ns
        ):
            self._restarts += 1
        images = self._convert(frame)
        samples = self._camera.imu() if self._imu else None
        self._last_timestamp_ns = frame.timestamp_ns
        self.last_timestamp_ns = frame.timestamp_ns
        self.last_host_recv_ns = host_recv_ns
        picture = images.get("picture")
        self._frames_out.publish(
            StereoFrame(
                left=images["left"],
                right=images["right"],
                color=images["color"] if picture is None else picture,
                color_right=images["color_right"] if picture is None else None,
                color_model=None if picture is None else self._picture_model,
                timestamp_ns=frame.timestamp_ns,
                seq=self._seq,
                left_model=self._model,
                baseline_m=self._baseline_m,
                imu_accel=None if samples is None else samples.accel,
                R_cam_from_imu=self._R_cam_from_imu,
                host_recv_ns=host_recv_ns,
                restarts=self._restarts,
            )
        )
        self._seq += 1
        return True

    def _play_from_the_start(self) -> None:
        """Begin the recording again, now that every stage steps and this
        one is prepared, so that a replay's first frames are not missed."""
        self._rewind = False
        self._camera.stop()
        self._camera.start()
        self._waiting_since = self._clock()
        self._delivered = False
        if self._recording_start is not None:
            self._recording_start.play_begins()

    def _check_delivery(self) -> None:
        """Fail when the camera has gone too long without a capture. A
        recording that does not loop has played out: that ends the run."""
        waited = self._clock() - self._waiting_since
        name = self._camera.spec.name
        if self._delivered and self._plays_once and waited > self._end_wait_s():
            log.info("camera %r: the recording has played out, stopping", name)
            self._stop_event.set()
            return
        if self._delivered and waited > GAP_ALLOWANCE_S:
            raise RuntimeError(
                f"camera {name!r} delivered nothing for {GAP_ALLOWANCE_S:.0f} s"
            )
        if not self._delivered and waited > START_ALLOWANCE_S:
            raise RuntimeError(
                f"camera {name!r} delivered nothing within "
                f"{START_ALLOWANCE_S:.0f} s of starting: is it connected? Its "
                "own messages are above"
            )

    def _end_wait_s(self) -> float:
        """How long a recording that does not loop may go without a frame
        before it has played out."""
        if self._longest_gap_s is None:
            return GAP_ALLOWANCE_S  # one frame so far says nothing of its rate
        return min(GAP_ALLOWANCE_S, max(RECORDING_END_S, 2.0 * self._longest_gap_s))

    def _begin(self, frame) -> None:
        """With the first capture: the calibration, then the kernels and
        the maps on the camera's GPU."""
        import cupy as cp

        self._cp = cp
        image = frame.image
        spec = self._camera.spec
        size = (spec.width, spec.height)
        calibration = self._camera.calibration()
        if calibration is not None and self._config.calibration:
            log.warning(
                "%s: the camera reports its own calibration; source.calibration "
                "is not used",
                self.name,
            )
        if calibration is not None and calibration.rectified:
            if size != (calibration.width, calibration.height):
                raise ConfigError(
                    f"{self.name}: the camera is {size[0]}x{size[1]} but reports a "
                    f"calibration for {calibration.width}x{calibration.height}"
                )
            K = np.asarray(calibration.left_K, dtype=np.float64)
            self._model = CameraModel(
                width=size[0],
                height=size[1],
                fx=float(K[0, 0]),
                fy=float(K[1, 1]),
                cx=float(K[0, 2]),
                cy=float(K[1, 2]),
            )
            self._baseline_m = float(np.linalg.norm(calibration.T))
            self._maps = None
            out_wh, R_rectified_from_left = size, np.eye(3)
        else:
            rect = build_rectification(
                self._config, self.name, calib=self._own_calibration(calibration)
            )
            if size != tuple(rect.src_wh):
                raise ConfigError(
                    f"{self.name}: the camera is {size[0]}x{size[1]} but the "
                    f"calibration is for {rect.src_wh[0]}x{rect.src_wh[1]}"
                )
            self._model, self._baseline_m = rect.model, rect.baseline_m
            self._maps = ((rect.mapLx, rect.mapLy), (rect.mapRx, rect.mapRy))
            out_wh, R_rectified_from_left = rect.out_wh, np.asarray(rect.R1)
        self._R_cam_from_imu = None
        if calibration is not None and calibration.R_left_from_imu is not None:
            self._R_cam_from_imu = R_rectified_from_left @ np.asarray(
                calibration.R_left_from_imu, dtype=np.float64
            )
        self._src_wh, self._out_wh = size, out_wh
        self._picture_maps = self._picture_model = None
        if frame.picture is not None:
            self._picture_maps = self._undistort_picture(
                cp.asarray(frame.picture).shape, calibration, R_rectified_from_left
            )

        w, h = out_wh
        self._device = int(image.device.id)
        if self._device != cp.cuda.Device().id:
            # This stage's stream belongs to its own GPU.
            raise RuntimeError(
                f"{self.name}: the camera's images are on GPU {self._device} "
                f"but this stage runs on GPU {cp.cuda.Device().id}"
            )
        with cp.cuda.Device(self._device):
            self._copy = cp.RawKernel(RGBA_GRAY_KERNEL_SRC, "copy_rgba_gray")
            self._remap = cp.RawKernel(RGBA_RECTIFY_KERNEL_SRC, "rectify_rgba")
            if self._maps is not None:
                self._maps = tuple(
                    (cp.asarray(mx), cp.asarray(my)) for mx, my in self._maps
                )
            if self._picture_maps is not None:
                pw, ph = self._picture_model.width, self._picture_model.height
                self._picture_maps = tuple(cp.asarray(m) for m in self._picture_maps)
                # A kernel writes a gray and a colour image. Nothing reads
                # the picture's gray or, beside a picture, the eyes' colour.
                self._picture_gray = cp.empty((ph, pw), dtype=cp.uint8)
                self._eye_colour = cp.empty((h, w, 4), dtype=cp.uint8)
        self._prepared = True
        log.info(
            "%s: %dx%d %s, %dx%d out, fx=%.1f baseline=%.4f m%s%s",
            self.name,
            *size,
            "rectified by the camera" if self._maps is None else "rectified here",
            *out_wh,
            self._model.fx,
            self._baseline_m,
            ""
            if self._picture_model is None
            else f", shown as its {self._picture_model.width}x"
            f"{self._picture_model.height} picture",
            "" if self._R_cam_from_imu is None else ", with an IMU",
        )

    def _undistort_picture(self, shape, calibration, R_rectified_from_left):
        """The maps that turn the camera's separate picture into a pinhole
        image in the left rectified eye's orientation. Sets its model."""
        picture = None if calibration is None else calibration.picture
        if picture is None:
            raise ConfigError(
                f"{self.name}: the camera delivers a picture of its own but "
                "reports no calibration for it"
            )
        if picture.distortion_model != _LENS_MODEL:
            raise ConfigError(
                f"{self.name}: the picture's lens is calibrated as "
                f"{picture.distortion_model}; this example undistorts "
                f"{_LENS_MODEL} only"
            )
        if (shape[1], shape[0]) != (picture.width, picture.height):
            raise ConfigError(
                f"{self.name}: the picture is {shape[1]}x{shape[0]} but its "
                f"calibration is for {picture.width}x{picture.height}"
            )
        map_x, map_y, self._picture_model = picture_undistortion(
            picture.K,
            picture.D,
            R_rectified_from_left @ np.asarray(picture.R_left_from_picture),
            (picture.width, picture.height),
            max(self._config.rectify_alpha, 0.0),
        )
        return map_x, map_y

    def _own_calibration(self, calibration) -> Optional[dict]:
        """A camera's calibration of unrectified images, as _rectify takes
        it; None sends _rectify to the file in ``source.calibration``."""
        if calibration is None:
            if not self._config.calibration:
                raise ConfigError(
                    f"{self.name}: the camera reports no calibration: name its "
                    "stereo calibration file in source.calibration"
                )
            return None
        if self._config.rectify_alpha < 0.0:
            raise ConfigError(
                f"{self.name}: the camera's calibration stores no rectification: "
                "source.rectify_alpha must be in [0, 1]"
            )
        if calibration.distortion_model != _LENS_MODEL:
            raise ConfigError(
                f"{self.name}: the camera's lenses are calibrated as "
                f"{calibration.distortion_model}; this example rectifies "
                f"{_LENS_MODEL} only"
            )
        return {
            "image_width": calibration.width,
            "image_height": calibration.height,
            "K1": calibration.left_K,
            "D1": calibration.left_D,
            "K2": calibration.right_K,
            "D2": calibration.right_D,
            "R": calibration.R,
            "T": calibration.T,
        }

    def _convert(self, frame) -> dict:
        """Gray images of both eyes for the tracker and what is shown, the
        eyes' colour images or the camera's own picture, on the camera's
        GPU, in arrays that are this frame's alone."""
        cp = self._cp
        (sw, sh), (w, h) = self._src_wh, self._out_wh
        device = int(frame.image.device.id)
        if device != self._device:
            raise RuntimeError(
                f"{self.name}: the camera moved from GPU {self._device} to {device}"
            )
        block = (16, 16, 1)

        def grid(width: int, height: int) -> tuple:
            return ((width + 15) // 16, (height + 15) // 16, 1)

        with cp.cuda.Device(device):
            # From CuPy's pool, which hands out again only the memory of
            # frames that no reader holds any more.
            images = {
                "left": cp.empty((h, w), dtype=cp.uint8),
                "right": cp.empty((h, w), dtype=cp.uint8),
            }
            if self._picture_maps is None:
                images["color"] = cp.empty((h, w, 4), dtype=cp.uint8)
                images["color_right"] = cp.empty((h, w, 4), dtype=cp.uint8)
                colours = (images["color"], images["color_right"])
            else:
                pw, ph = self._picture_model.width, self._picture_model.height
                images["picture"] = cp.empty((ph, pw, 4), dtype=cp.uint8)
                colours = (self._eye_colour, self._eye_colour)
            for index, (eye, gray, rgba) in enumerate(
                (
                    (frame.image, images["left"], colours[0]),
                    (frame.image_right, images["right"], colours[1]),
                )
            ):
                # Some of the camera package's sources hand out a bare view of device
                # memory: as a CuPy array it has strides and suits a kernel.
                src = cp.asarray(eye)
                if src.shape[0] < sh or src.shape[1] < sw:
                    # The kernels read the size the stage was set up for.
                    raise RuntimeError(
                        f"{self.name}: the camera delivered a {src.shape[1]}x"
                        f"{src.shape[0]} image, smaller than the {sw}x{sh} it "
                        "began with"
                    )
                stride = np.int64(src.strides[0])
                if self._maps is None:
                    self._copy(
                        grid(w, h),
                        block,
                        (src, stride, np.int32(w), np.int32(h), gray, rgba),
                    )
                else:
                    self._remap(
                        grid(w, h),
                        block,
                        (
                            src,
                            stride,
                            *self._maps[index],
                            *_sizes(sw, sh, w, h),
                            gray,
                            rgba,
                        ),
                    )
            if self._picture_maps is not None:
                src = cp.asarray(frame.picture)
                self._remap(
                    grid(pw, ph),
                    block,
                    (
                        src,
                        np.int64(src.strides[0]),
                        *self._picture_maps,
                        *_sizes(src.shape[1], src.shape[0], pw, ph),
                        self._picture_gray,
                        images["picture"],
                    ),
                )
            # Consumers run on other streams.
            self.sync_stream()
            if self.cuda_stream is None:
                cp.cuda.Stream.null.synchronize()
        return images


def _sizes(*values: int) -> tuple:
    """Kernel arguments: source width and height, then the output's."""
    return tuple(np.int32(value) for value in values)
