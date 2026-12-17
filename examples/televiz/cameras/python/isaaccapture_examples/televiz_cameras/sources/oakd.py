# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OAK-D source for televiz_cameras (mono / stereo / stereo_rgb).

DepthAI hands one ``dai.Device`` per physical OAK-D, so its streams can't
be independent ``FrameSource``s. The pattern here:

  * ``_OakdDevice`` owns the ``dai.Device`` + ``dai.Pipeline`` + one
    producer thread, and publishes what the device sends.
  * ``OakdSource`` is a reference-counted handle over one stream (``mono``
    / ``left`` / ``right`` / ``rgb``), for the viewer and the sender.
  * ``OakdStereoSource`` is the device as a stereo camera, for code that
    computes on the pair: both eyes of each capture in one frame,
    unrectified, with the calibration stored on the device.

In ``stereo`` and ``stereo_rgb`` the frames of the mono pair (CAM_B left,
CAM_C right) are matched by device timestamp, and each matched capture is
published to both eyes at once. Sequence numbers would not do: the colour
camera's count starts at a different frame.

Stereo travels as GRAY8 over USB (the stereo sensors are monochrome) and is
broadcast to RGBA on the GPU. Colour frames are packed into HxWx3 BGR on
the host by depthai's ``getCvFrame()`` before the upload.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import ClassVar, List, Optional

import numpy as np

from ..pipeline import (
    Frame,
    FrameSource,
    ImuSamples,
    PictureCalibration,
    SourceSpec,
    StereoCalibration,
)
from ._helpers import CaptureMailbox, alloc_pinned_host, notify, notify_verbose

logger = logging.getLogger("isaaccapture.televiz_cameras.sources.oakd")

#: Colour sensors that share the stereo pair's frame sync.
SYNCED_COLOR_SENSORS = ("OV9782",)

#: Frames exposed together are stamped within microseconds of each other.
MATCH_TOLERANCE_NS = 2_000_000

#: How long frames may arrive without one matching set before a stereo
#: camera gives the device up, and a viewer says that it is waiting.
NO_MATCH_TIMEOUT_S = 3.0

RECONNECT_DELAY_S = 5.0

# How long stop() waits for the producer.
# Below the 5 s a stage of the stabilized view is given to stop, which
# includes this wait.
_STOP_S = 3.0

# A stamp this far behind the newest is of a clock that started again.
_CLOCK_RESTART_NS = 1_000_000_000

# Period of the actual-vs-requested fps breadcrumb (verbose mode).
_FPS_REPORT_S = 5.0

_ACCEL_RATE_HZ = 200
# Unread IMU samples kept for a reader that fell behind.
_IMU_BACKLOG = 4096

# The lens models depthai names, as StereoCalibration names them.
_LENS_MODELS = {"Perspective": "brown_conrady", "Fisheye": "fisheye"}


class Refused(RuntimeError):
    """This device cannot be, or can no longer be, the camera that was
    asked for. Reopening it would not help a stereo camera, so its reader
    is told instead."""


def _notify(msg: str, level: int = logging.INFO) -> None:
    notify("oakd", msg, level)


def check_sensors(sensors: dict, picture: bool) -> None:
    """Refuse a device that cannot deliver what a stereo camera was asked
    for.

    ``sensors`` maps a socket name (CAM_A, CAM_B, CAM_C) to its sensor's
    name.
    """
    wanted = ("CAM_B", "CAM_C") + (("CAM_A",) if picture else ())
    missing = [socket for socket in wanted if socket not in sensors]
    if missing:
        raise Refused(f"the device has no camera on {', '.join(missing)}")
    if picture and sensors["CAM_A"] not in SYNCED_COLOR_SENSORS:
        raise Refused(
            f"the colour camera is a {sensors['CAM_A']}, which is not "
            "frame-synced with the stereo pair. Supported colour sensors: "
            f"{', '.join(SYNCED_COLOR_SENSORS)} (the OAK-D models ending in 97). "
            "`mode: stereo` gives the pair alone"
        )


def _lens_model(calib, socket) -> str:
    name = calib.getDistortionModel(socket).name
    if name not in _LENS_MODELS:
        raise Refused(f"the device calibrates a lens as {name}, which is not handled")
    return _LENS_MODELS[name]


def _coefficients(calib, socket, model: str) -> np.ndarray:
    """A lens's distortion coefficients. The device pads every model to
    one length; OpenCV's fisheye model takes the first four."""
    values = np.asarray(calib.getDistortionCoefficients(socket), dtype=np.float64)
    return values[:4] if model == "fisheye" else values


def imu_rotation(calib, left):
    """The rotation that takes a vector from the IMU's frame into the left
    eye's, from the device's calibration."""
    left_from_imu = np.asarray(calib.getImuToCameraExtrinsics(left), dtype=np.float64)
    return left_from_imu[:3, :3]


def output_intrinsics(calib, socket, size) -> np.ndarray:
    """The intrinsics of ``socket``'s image at ``size``.

    The camera scales its calibrated image until it covers ``size`` and
    crops what is left over evenly from both sides (``ImgResizeMode.CROP``).
    The handler's own resize scales by width, which is another image when
    ``size`` is narrower than the sensor.
    """
    matrix, native_width, native_height = calib.getDefaultIntrinsics(socket)
    K = np.array(matrix, dtype=np.float64)
    width, height = size
    scale = max(width / native_width, height / native_height)
    K[:2] *= scale
    K[0, 2] -= (native_width * scale - width) / 2.0
    K[1, 2] -= (native_height * scale - height) / 2.0
    return K


def stereo_calibration(calib, sockets, size, picture_size=None) -> StereoCalibration:
    """The device's calibration of its stereo pair, and of its colour
    camera when ``picture_size`` is given.

    ``calib`` is the device's calibration handler and ``sockets`` its
    ``(left, right, colour)`` socket identifiers. The device stores lengths
    in centimetres.
    """
    left, right, color = sockets
    width, height = size
    right_from_left = np.asarray(
        calib.getCameraExtrinsics(left, right), dtype=np.float64
    )
    model = _lens_model(calib, left)
    if _lens_model(calib, right) != model:
        raise Refused("the device calibrates its two eyes with different lens models")
    picture = None
    if picture_size is not None:
        left_from_color = np.asarray(
            calib.getCameraExtrinsics(color, left), dtype=np.float64
        )
        picture_model = _lens_model(calib, color)
        picture = PictureCalibration(
            width=picture_size[0],
            height=picture_size[1],
            K=output_intrinsics(calib, color, picture_size),
            D=_coefficients(calib, color, picture_model),
            R_left_from_picture=left_from_color[:3, :3],
            distortion_model=picture_model,
        )
    return StereoCalibration(
        width=width,
        height=height,
        left_K=output_intrinsics(calib, left, size),
        left_D=_coefficients(calib, left, model),
        right_K=output_intrinsics(calib, right, size),
        right_D=_coefficients(calib, right, model),
        R=right_from_left[:3, :3],
        T=right_from_left[:3, 3] / 100.0,
        rectified=False,
        distortion_model=model,
        picture=picture,
    )


class FrameMatcher:
    """Groups the frames the sensors exposed together.

    ``names`` are the sensors, the first being the one the others are
    matched to.
    """

    def __init__(
        self, names, tolerance_ns: int = MATCH_TOLERANCE_NS, keep: int = 8
    ) -> None:
        self._names = tuple(names)
        self._tolerance_ns = tolerance_ns
        self._keep = keep
        self._frames: dict = {name: {} for name in self._names}

    def add(self, name: str, timestamp_ns: int, frame) -> None:
        frames = self._frames[name]
        if frames and timestamp_ns < max(frames) - _CLOCK_RESTART_NS:
            # The device's clock started again, as after depthai's own
            # reconnect. What is held is of the last clock, and its later
            # stamps would keep the new frames out.
            for held in self._frames.values():
                held.clear()
        frames[timestamp_ns] = frame
        while len(frames) > self._keep:
            del frames[min(frames)]

    def take_next(self) -> Optional[tuple]:
        """The oldest complete set as ``(timestamp of the first sensor,
        {name: frame})``, or None. Frames arrive in bursts, so sets are
        handed out in order instead of skipping to the newest. Taking a set
        drops it and everything older."""
        first, others = self._names[0], self._names[1:]
        for stamp in sorted(self._frames[first]):
            partners = {name: self._nearest(name, stamp) for name in others}
            if None in partners.values():
                continue
            found = {first: self._frames[first][stamp]}
            found.update(
                {name: self._frames[name][at] for name, at in partners.items()}
            )
            for frames in self._frames.values():
                for old in [t for t in frames if t <= stamp + self._tolerance_ns]:
                    del frames[old]
            return stamp, found
        return None

    def _nearest(self, name: str, stamp: int) -> Optional[int]:
        frames = self._frames[name]
        if not frames:
            return None
        best = min(frames, key=lambda t: abs(t - stamp))
        return best if abs(best - stamp) <= self._tolerance_ns else None


def _device_ns(stamp: timedelta) -> int:
    """A device timestamp as integer nanoseconds, without a float round trip."""
    return (stamp // timedelta(microseconds=1)) * 1000


@dataclass
class _StreamSpec:
    """Static config for one OAK-D stream."""

    name: str  # "mono" | "left" | "right" | "rgb"
    socket: str  # "LEFT" | "RIGHT" | "RGB"
    width: int
    height: int
    fps: int
    frame_type: str  # depthai's name for what is sent: GRAY8 | BGR888p | NV12
    # Part of each capture: published with the other matched streams' frames
    # of the same exposure. Otherwise its frames go out as they come.
    matched: bool = False


@dataclass
class _StreamSlot:
    """One stream's images and which of them is the newest.

    ``gpu_buffers`` are the RGBA images a reader is handed, ``host_staging``
    is a pinned copy of the frame as it arrived and ``gpu_landing`` that
    copy on the GPU. ``published`` counts the frames put out, ``taken`` is
    that count when the stream's reader last took one.
    """

    spec: _StreamSpec
    gpu_buffers: list  # cupy ndarrays, HxWx4 RGBA8
    host_staging: np.ndarray  # HxW (gray) or HxWx3 (colour)
    gpu_landing: object  # cupy ndarray matching host_staging shape
    publish_idx: int = -1
    published: int = 0
    taken: int = 0
    queue: object = None  # depthai output queue of the open device

    def upload(self, frame, index: int) -> None:
        """One depthai frame into buffer ``index`` as RGBA, on the current
        CUDA stream."""
        gray = self.spec.frame_type == "GRAY8"
        # Colour becomes packed BGR on the host; gray stays as it is.
        pixels = frame.getFrame() if gray else frame.getCvFrame()
        staging = self.host_staging
        if pixels.shape != staging.shape:
            raise Refused(
                f"the device sent {self.spec.name} frames of {pixels.shape[1]}x"
                f"{pixels.shape[0]}, not the {staging.shape[1]}x"
                f"{staging.shape[0]} that was asked for"
            )
        np.copyto(staging, pixels)
        self.gpu_landing.set(staging)
        buffer = self.gpu_buffers[index]
        if gray:
            buffer[..., :3] = self.gpu_landing[..., None]
        else:
            buffer[..., :3] = self.gpu_landing[..., ::-1]  # BGR to RGB


class _OakdDevice:
    """Owns one dai.Device + dai.Pipeline + one producer thread.

    Reference-counted by its sources: the first ``acquire`` starts the
    producer, which opens the device, and the last ``release`` stops it.

    ``pairs`` is set for a stereo camera, whose reader takes whole captures
    with ``latest_pair``. The device then also reads its calibration and,
    with ``imu``, its accelerometer, and tells the reader of an error where
    a viewer's device is opened again (``_failed`` has the rule).
    """

    _SOCKET_MAP: ClassVar[dict[str, str]] = {
        "RGB": "CAM_A",
        "CAM_A": "CAM_A",
        "LEFT": "CAM_B",
        "CAM_B": "CAM_B",
        "RIGHT": "CAM_C",
        "CAM_C": "CAM_C",
    }

    def __init__(
        self,
        name: str,
        device_id: str,
        streams: List[_StreamSpec],
        pairs: bool = False,
        exposure_limit_ms: float = 0.0,
        imu: bool = False,
    ) -> None:
        try:
            import cupy as cp
            import depthai  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "The OAK-D source requires CuPy + depthai. Install televiz_cameras "
                "with its `oakd` extra, or run `televiz.sh setup`, which "
                "also installs the CuPy matching your CUDA toolkit."
            ) from e

        self._name = name
        self._device_id = device_id
        self._pairs = pairs
        self._exposure_limit_us = int(exposure_limit_ms * 1000)
        self._read_imu = imu

        # Allocated up front, so a source's ``spec`` and buffers exist
        # before the device opens.
        self._cu_stream = cp.cuda.Stream(non_blocking=True)
        self._slots = {s.name: self._build_slot(cp, s) for s in streams}
        self._gpu_id = int(self._slots[streams[0].name].gpu_buffers[0].device.id)
        self._matched = [s.name for s in streams if s.matched]
        # A stereo camera's capture is the frames exposed together. A
        # viewer's eyes are the two nearest in time: the same frames on a
        # frame-synced pair, and still an image on a pair that is not.
        self._tolerance_ns = (
            MATCH_TOLERANCE_NS if pairs else int(0.5e9 / max(streams[0].fps, 1))
        )
        self._captures = CaptureMailbox(len(self._slots[streams[0].name].gpu_buffers))

        self._lock = threading.Lock()  # protects refcount + lifecycle
        self._refcount = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        # What the producer shares with the readers: the slots' publish
        # state and the three fields below.
        self._data_lock = threading.Lock()
        self._error: Optional[BaseException] = None
        self._imu_samples: deque = deque(maxlen=_IMU_BACKLOG)
        # A capture was put out or IMU samples were handed over since the
        # producer started.
        self._delivered = False

        self._calibration: Optional[StereoCalibration] = None
        self._device = None
        self._pipeline = None
        self._imu_queue = None
        self._matcher: Optional[FrameMatcher] = None
        self._connected = False
        self._last_attempt_s = 0.0
        self._last_match_s = 0.0
        self._reconnect_count = 0
        # Which notices are out since the device was last connected.
        self._waiting = self._opening = self._streaming = self._unpaired = False
        self._fps_report_at = 0.0
        self._fps_counts: dict[str, int] = {}

    def _build_slot(self, cp, spec: _StreamSpec) -> _StreamSlot:
        gray = spec.frame_type == "GRAY8"
        shape = (spec.height, spec.width) if gray else (spec.height, spec.width, 3)
        buffers = [
            cp.empty((spec.height, spec.width, 4), dtype=cp.uint8) for _ in range(3)
        ]
        # On the producer's stream, so its uploads come after.
        with self._cu_stream:
            for buffer in buffers:
                buffer[..., 3] = 255
        return _StreamSlot(
            spec=spec,
            gpu_buffers=buffers,
            host_staging=alloc_pinned_host(shape, np.uint8),
            gpu_landing=cp.empty(shape, dtype=cp.uint8),
        )

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the producer unless it runs. One that ended by itself,
        after an error, starts again."""
        with self._lock:
            self._start()

    def _start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            if self._stop.is_set():
                # The last stop() gave up waiting for this producer.
                raise RuntimeError(f"OAK-D {self._name!r} is still stopping")
            with self._data_lock:
                gave_up = self._error is not None
            if not gave_up:
                return
            # It closed the device, told the reader, and is ending.
            self._thread.join()
        # Nothing of the last session is handed out in this one.
        self._captures.reset()
        with self._data_lock:
            self._error = None
            self._imu_samples.clear()
            self._delivered = False
            for slot in self._slots.values():
                slot.taken = slot.published
        self._calibration = None
        self._stop.clear()
        # The device opens inside the loop, so a missing camera doesn't
        # crash the runner's start().
        self._thread = threading.Thread(
            target=self._produce_loop,
            name=f"oakd_{self._device_id or 'auto'}",
            daemon=False,
        )
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop_producer()

    def _stop_producer(self) -> None:
        """Under the lock, so that a start waits for the producer to end
        and then makes a new one."""
        self._stop.set()
        thread = self._thread
        if thread is None:
            return
        thread.join(timeout=_STOP_S)
        if thread.is_alive():
            # The producer is inside a depthai call, such as the search for
            # a device. Closing the device under it could crash, so the
            # producer closes it when the call returns.
            _notify(
                f"the producer did not stop within {_STOP_S:.0f} s; it closes "
                "the device when it ends",
                logging.WARNING,
            )

    def acquire(self) -> None:
        """``start`` for sources that share the device: the first starts
        it."""
        with self._lock:
            if self._refcount == 0:
                self._start()
            self._refcount += 1

    def release(self) -> None:
        """``stop`` for sources that share the device: the last stops it."""
        with self._lock:
            # A runner stops its sources more than once per start.
            if self._refcount <= 0:
                return
            self._refcount -= 1
            if self._refcount == 0:
                self._stop_producer()

    def latest(self, stream_name: str) -> Optional[Frame]:
        """The newest image of one stream, once."""
        slot = self._slots.get(stream_name)
        if slot is None:
            return None
        with self._data_lock:
            if slot.taken == slot.published:
                return None
            slot.taken = slot.published
            index = slot.publish_idx
        return Frame(
            image=slot.gpu_buffers[index],
            timestamp_ns=time.monotonic_ns(),
            source_id=stream_name,
            stream=0,
        )

    def latest_pair(self, source_id: str) -> Optional[Frame]:
        """Both eyes, and the picture, of the newest capture not handed out
        yet, stamped with the left sensor's device time. The frame stays
        intact until the next call. Raises once the device has given up."""
        with self._data_lock:
            error = self._error
        if error is not None:
            raise RuntimeError(f"OAK-D {source_id!r}: {error}") from error
        taken = self._captures.take()
        if taken is None:
            return None
        index, timestamp_ns = taken
        picture = self._slots.get("rgb")
        return Frame(
            image=self._slots["left"].gpu_buffers[index],
            image_right=self._slots["right"].gpu_buffers[index],
            picture=None if picture is None else picture.gpu_buffers[index],
            timestamp_ns=timestamp_ns,
            source_id=source_id,
            stream=0,
        )

    @property
    def calibration(self) -> Optional[StereoCalibration]:
        return self._calibration

    @property
    def pairs_dropped(self) -> int:
        return self._captures.dropped

    def drain_imu(self) -> Optional[ImuSamples]:
        with self._data_lock:
            samples = list(self._imu_samples)
            self._imu_samples.clear()
            if samples:
                # Stamped with this device's clock, as a capture is.
                self._delivered = True
        if not samples:
            return None
        return ImuSamples(
            timestamps_ns=np.array([s[0] for s in samples], dtype=np.int64),
            accel=np.array([s[1:] for s in samples], dtype=np.float64),
        )

    # ── Device open / close (producer thread) ─────────────────────────

    def _find(self, dai):
        """The device on USB, or None. Opening one that is not there blocks
        for about ten seconds; the search takes half a second, so it is
        made once for each try."""
        try:
            available = dai.Device.getAllAvailableDevices()
        except Exception:
            return None
        for device in available:
            if not self._device_id or self._device_id in str(device):
                return device
        return None

    def _open_device(self, dai, found) -> None:
        """Open the device ``_find`` gave and start its streams. Raises
        Refused for a device that is there but cannot be set up as asked."""
        info = dai.DeviceInfo(self._device_id) if self._device_id else found
        device = dai.Device(info)
        self._device = device
        try:
            self._set_up(dai, device)
        except Refused:
            raise
        except Exception as e:
            # Its calibration lacks something, or it will not stream this
            # size or rate: the next try would fail the same way.
            raise Refused(f"the device could not be set up: {e}") from e

    def _set_up(self, dai, device) -> None:
        if self._pairs:
            # depthai would reopen a device it lost by itself, and the
            # clock its frames are stamped with would start again.
            device.setMaxReconnectionAttempts(0)
            features = device.getConnectedCameraFeatures()
            check_sensors(
                {f.socket.name: f.sensorName for f in features},
                picture="rgb" in self._slots,
            )

        # SUPER = USB 3.0+; HIGH / FULL / LOW = USB 2, silently caps fps
        # under stereo / BGR / 720p+ workloads.
        try:
            speed_name = getattr(device.getUsbSpeed(), "name", "?")
        except Exception:
            speed_name = "?"
        if speed_name in ("HIGH", "FULL", "LOW"):
            _notify(
                f"USB {speed_name} (NOT USB 3) — high fps / stereo / BGR will drop frames."
            )
        else:
            _notify(f"USB {speed_name}")

        read_imu = self._pairs and self._read_calibration(dai, device)

        pipeline = dai.Pipeline(device)
        if self._pairs:
            pipeline.setXLinkChunkSize(0)  # send each frame as one transfer
        # With the colour camera in the capture, the left sensor drives the
        # sync line and the others follow: left to itself, the colour
        # camera trails the pair by several milliseconds. The pair alone
        # keeps the device's own sync.
        drive_sync = len(self._matched) > 2
        for slot in self._slots.values():
            spec = slot.spec
            socket = getattr(
                dai.CameraBoardSocket, self._SOCKET_MAP[spec.socket.upper()]
            )
            camera = pipeline.create(dai.node.Camera).build(socket)
            if self._exposure_limit_us > 0:
                camera.initialControl.setAutoExposureLimit(self._exposure_limit_us)
            if drive_sync:
                sync = dai.CameraControl.FrameSyncMode
                camera.initialControl.setFrameSyncMode(
                    sync.OUTPUT if spec.name == "left" else sync.INPUT
                )
            # CROP is the geometry output_intrinsics describes.
            out = camera.requestOutput(
                (spec.width, spec.height),
                type=getattr(dai.ImgFrame.Type, spec.frame_type),
                resizeMode=dai.ImgResizeMode.CROP,
                fps=spec.fps,
            )
            # A reader of pairs gets every capture of a burst; a viewer
            # wants the newest.
            slot.queue = out.createOutputQueue(
                maxSize=8 if self._pairs else 4, blocking=False
            )

        if read_imu:
            imu = pipeline.create(dai.node.IMU)
            imu.enableIMUSensor(dai.IMUSensor.ACCELEROMETER_RAW, _ACCEL_RATE_HZ)
            # Batched: one message per sample crowds the frames off the link.
            imu.setBatchReportThreshold(10)
            imu.setMaxBatchReports(20)
            self._imu_queue = imu.out.createOutputQueue(maxSize=50, blocking=False)

        pipeline.start()
        self._pipeline = pipeline
        if self._matched:
            self._matcher = FrameMatcher(self._matched, self._tolerance_ns)
        self._last_match_s = time.monotonic()

    def _read_calibration(self, dai, device) -> bool:
        """Read the device's calibration, for a stereo camera. True when
        its IMU is to be read as well."""
        sockets = dai.CameraBoardSocket
        left, right, color = sockets.CAM_B, sockets.CAM_C, sockets.CAM_A
        pair, picture = self._slots["left"].spec, self._slots.get("rgb")
        calib = device.readCalibration()
        calibration = stereo_calibration(
            calib,
            (left, right, color),
            (pair.width, pair.height),
            None if picture is None else (picture.spec.width, picture.spec.height),
        )
        read_imu = self._read_imu
        if read_imu and device.getConnectedIMU() in ("", "NONE"):
            _notify("this device has no IMU")
            read_imu = False
        if read_imu:
            try:
                calibration = dataclasses.replace(
                    calibration, R_left_from_imu=imu_rotation(calib, left)
                )
            except Exception as e:
                _notify(f"the device's IMU is not calibrated ({e}); it is not read")
                read_imu = False
        self._calibration = calibration
        return read_imu

    def _close_device(self) -> None:
        for handle, close in ((self._pipeline, "stop"), (self._device, "close")):
            if handle is not None:
                try:
                    getattr(handle, close)()
                except Exception:
                    pass  # an unplugged device cannot be stopped; drop it
        self._pipeline = self._device = self._imu_queue = self._matcher = None
        for slot in self._slots.values():
            slot.queue = None
        self._connected = False

    def _failed(self, error: Exception, notice: str) -> None:
        """Close the device after an error and say what follows.

        A viewer's device is opened again: it shows whatever comes next. A
        stereo camera's frames carry the device's clock, which a reopened
        device restarts, so once it has delivered, its error is final; so
        is one that the next try would meet again. Those go to the reader.
        """
        self._close_device()
        if self._pairs:
            if isinstance(error, Refused):
                raise error
            with self._data_lock:
                final = self._delivered
                if not final:
                    # The reopened device's clock starts again.
                    self._imu_samples.clear()
            if final:
                raise Refused(
                    f"the device stopped ({error}). Reopening it would restart "
                    "the clock its frames are stamped with"
                ) from error
        _notify(notice, logging.ERROR)
        self._reconnect_count += 1

    # ── Producer loop ─────────────────────────────────────────────────

    def _produce_loop(self) -> None:
        import cupy as cp
        import depthai as dai  # local import keeps OAK-D-less envs runnable

        self._waiting = self._opening = self._streaming = self._unpaired = False
        self._fps_report_at = time.monotonic()
        self._fps_counts = {name: slot.published for name, slot in self._slots.items()}
        try:
            # Pinned to the GPU the buffers are on, which need not be this
            # thread's default.
            with cp.cuda.Device(self._gpu_id):
                while not self._stop.is_set():
                    self._produce_once(dai)
        except Refused as exc:
            # latest_pair() tells the reader: this device will not do.
            with self._data_lock:
                self._error = exc
        finally:
            # By the thread that used it, also after stop() gave up waiting.
            self._close_device()

    def _produce_once(self, dai) -> None:
        if not self._connected:
            self._connect(dai)
            return
        try:
            self._pipeline.processTasks()
        except Exception as e:
            self._failed(e, f"pipeline error ({e}); reconnecting")
            return
        try:
            emitted = self._collect()
        except Exception as e:
            self._failed(e, f"frame error ({e}); reconnecting")
            return
        if emitted:
            if not self._streaming:
                self._streaming = True
                _notify("streaming")
        elif (
            self._matcher is not None
            and time.monotonic() - self._last_match_s > NO_MATCH_TIMEOUT_S
        ):
            self._no_match()
        else:
            # Nothing came this tick: a brief yield instead of burning CPU.
            self._stop.wait(timeout=0.001)
        self._report_fps()

    def _no_match(self) -> None:
        """No set of frames matched for ``NO_MATCH_TIMEOUT_S``. A stereo
        camera gives the device up. A viewer says so and keeps waiting, as
        it does for frames."""
        if self._pairs:
            self._close_device()
            raise Refused(
                "its sensors delivered no set of frames exposed together for "
                f"{NO_MATCH_TIMEOUT_S:.0f} s: it stopped, or its frames are not "
                "synchronised"
            )
        if not self._unpaired:
            _notify(
                f"no matching pair of frames for {NO_MATCH_TIMEOUT_S:.0f} s; waiting",
                logging.WARNING,
            )
            self._unpaired = True
        self._stop.wait(timeout=0.001)

    def _connect(self, dai) -> None:
        now = time.monotonic()
        if now - self._last_attempt_s < RECONNECT_DELAY_S:
            self._stop.wait(timeout=0.1)
            return
        self._last_attempt_s = now
        found = self._find(dai)
        if found is None:
            if not self._waiting:
                _notify("device not visible on USB; waiting")
                self._waiting = True
            return
        if not self._opening:
            _notify("opening...")
            self._opening = True
        try:
            self._open_device(dai, found)
        except Exception as e:
            # Not there yet, or busy: worth another try, unless it was
            # refused.
            self._failed(e, f"open failed ({e})")
            return
        self._connected = True
        _notify("connected")
        self._waiting = self._opening = self._streaming = self._unpaired = False

    def _collect(self) -> bool:
        """Publish what the device has sent. True when a frame went out."""
        emitted = False
        for slot in self._slots.values():
            spec, queue = slot.spec, slot.queue
            if spec.matched:
                while queue.has():
                    frame = queue.get()
                    stamp = _device_ns(frame.getTimestampDevice())
                    self._matcher.add(spec.name, stamp, frame)
            elif queue.has():
                self._publish({spec.name: queue.get()})
                emitted = True
        if self._imu_queue is not None:
            while self._imu_queue.has():
                for packet in self._imu_queue.get().packets:
                    a = packet.acceleroMeter
                    sample = (_device_ns(a.getTimestampDevice()), a.x, a.y, a.z)
                    with self._data_lock:
                        self._imu_samples.append(sample)
        matched = self._matcher.take_next() if self._matcher is not None else None
        if matched is not None:
            timestamp_ns, frames = matched
            self._publish(frames, timestamp_ns)
            self._last_match_s = time.monotonic()
            self._unpaired = False
            emitted = True
        return emitted

    def _publish(self, frames: dict, timestamp_ns: int = 0) -> None:
        """Frames of one exposure onto the GPU and out to their readers
        together."""
        slots = [self._slots[name] for name in frames]
        if self._pairs:
            # Not the buffers the reader of pairs holds.
            index = self._captures.write_index()
        else:
            # The buffers a stream's reader was handed longest ago.
            index = (slots[0].publish_idx + 1) % len(slots[0].gpu_buffers)
        try:
            with self._cu_stream:
                for slot, frame in zip(slots, frames.values()):
                    slot.upload(frame, index)
        finally:
            # Also after a failed upload: the next one reuses the staging
            # buffers. And the reader's copy runs on another stream.
            self._cu_stream.synchronize()
        with self._data_lock:
            for slot in slots:
                slot.publish_idx = index
                slot.published += 1
            self._delivered = True
        if self._pairs:
            self._captures.publish(index, timestamp_ns)

    def _report_fps(self) -> None:
        """Actual against requested fps (verbose); under 80% is flagged as
        throttled by USB or the VPU."""
        now = time.monotonic()
        elapsed = now - self._fps_report_at
        if elapsed < _FPS_REPORT_S or not self._streaming:
            return
        parts = []
        throttled = False
        for name, slot in self._slots.items():
            actual = (slot.published - self._fps_counts[name]) / elapsed
            parts.append(f"{name}={actual:.1f}/{slot.spec.fps}")
            if actual < 0.8 * slot.spec.fps:
                throttled = True
            self._fps_counts[name] = slot.published
        tag = " ⚠ throttled" if throttled else ""
        notify_verbose("oakd", f"fps {' '.join(parts)}{tag}")
        self._fps_report_at = now


# ── Mode → streams config ──────────────────────────────────────────────


def _streams_for_mode(
    mode: str,
    width: int,
    height: int,
    fps: int,
    camera_socket: str = "RGB",
    rgb_width: int = 0,
    rgb_height: int = 0,
    rgb_fps: int = 0,
    pairs: bool = False,
) -> List[_StreamSpec]:
    """Build the OAK-D stream layout for the requested mode. ``pairs`` is
    the layout of a stereo camera."""
    mode = mode.lower()
    if mode == "mono":
        return [_StreamSpec("mono", camera_socket, width, height, fps, "BGR888p")]
    # Mono sensors → GRAY8 over USB; halves bandwidth vs BGR.
    eyes = [
        _StreamSpec("left", "LEFT", width, height, fps, "GRAY8", matched=True),
        _StreamSpec("right", "RIGHT", width, height, fps, "GRAY8", matched=True),
    ]
    if mode == "stereo":
        return eyes
    if mode == "stereo_rgb":
        size = (rgb_width or width, rgb_height or height)
        if pairs:
            # The picture of each capture: exposed with the pair, at its rate.
            return [*eyes, _StreamSpec("rgb", "RGB", *size, fps, "NV12", matched=True)]
        # A viewer shows the pair. Its colour stream runs by itself, so a
        # colour sensor that is not on the pair's sync line will do.
        return [*eyes, _StreamSpec("rgb", "RGB", *size, rgb_fps or fps, "BGR888p")]
    raise ValueError(
        f"OakdSource: unknown mode {mode!r} (expected mono | stereo | stereo_rgb)"
    )


class OakdSource(FrameSource):
    """Per-stream handle over a shared :class:`_OakdDevice`.

    Instantiate via :meth:`OakdSource.build`, which configures the device
    for all streams the requested mode needs and returns a list of handles
    (1 for mono, 2 for stereo, 3 for stereo_rgb).
    """

    def __init__(self, device: _OakdDevice, stream_name: str, spec: SourceSpec) -> None:
        self._device = device
        self._stream_name = stream_name
        self._spec = spec

    @property
    def spec(self) -> SourceSpec:
        return self._spec

    @property
    def stream_name(self) -> str:
        return self._stream_name

    def start(self) -> None:
        self._device.acquire()

    def stop(self) -> None:
        self._device.release()

    def latest(self) -> Optional[Frame]:
        return self._device.latest(self._stream_name)

    @classmethod
    def build(
        cls,
        base_name: str,
        mode: str = "mono",
        device_id: str = "",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        camera_socket: str = "RGB",
        rgb_width: int = 0,
        rgb_height: int = 0,
        rgb_fps: int = 0,
    ) -> List["OakdSource"]:
        streams = _streams_for_mode(
            mode, width, height, fps, camera_socket, rgb_width, rgb_height, rgb_fps
        )
        device = _OakdDevice(base_name, device_id, streams)
        return [
            cls(
                device,
                s.name,
                SourceSpec(f"{base_name}_{s.name}", s.width, s.height, "rgba8"),
            )
            for s in streams
        ]


class OakdStereoSource(FrameSource):
    """Both eyes of each capture of an OAK-D and, with ``picture``, its
    colour camera's image of the same instant.

    A frame carries the left sensor's device timestamp. The eyes are the
    mono sensors' images as gray RGBA. Once the device has delivered, an
    error is final and ``latest()`` raises it.
    """

    def __init__(
        self,
        name: str,
        width: int,
        height: int,
        fps: int = 30,
        device_id: str = "",
        picture: bool = False,
        picture_width: int = 0,
        picture_height: int = 0,
        exposure_limit_ms: float = 0.0,
        imu: bool = False,
    ) -> None:
        streams = _streams_for_mode(
            "stereo_rgb" if picture else "stereo",
            width,
            height,
            int(fps),
            rgb_width=picture_width,
            rgb_height=picture_height,
            pairs=True,
        )
        self._device = _OakdDevice(
            name,
            device_id,
            streams,
            pairs=True,
            exposure_limit_ms=exposure_limit_ms,
            imu=imu,
        )
        self._spec = SourceSpec(name, width, height, "rgba8")

    @property
    def spec(self) -> SourceSpec:
        return self._spec

    @property
    def dropped_captures(self) -> int:
        """Captures that were replaced before they were read."""
        return self._device.pairs_dropped

    def start(self) -> None:
        self._device.start()

    def stop(self) -> None:
        self._device.stop()

    def latest(self) -> Optional[Frame]:
        return self._device.latest_pair(self._spec.name)

    def calibration(self) -> Optional[StereoCalibration]:
        return self._device.calibration

    def imu(self) -> Optional[ImuSamples]:
        return self._device.drain_imu()
