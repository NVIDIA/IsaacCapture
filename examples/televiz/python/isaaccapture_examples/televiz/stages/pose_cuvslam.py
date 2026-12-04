# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuVSLAM pose stage: stereo odometry or SLAM on the rectified gray pair.

- The rig is two rectified pinhole cameras. The rig frame is the left
  camera; the right camera sits at +baseline on x.
- ``tracker.track(timestamp_ns, [left, right])`` returns the odometry
  estimate and, in SLAM mode, the latest loop-closure-corrected pose.
- cuVSLAM reads GPU arrays through the CUDA array interface. Its poses are
  (rotation xyzw, translation), converted here to 4x4 ``T_map_from_cam``.
- A stream that started over, as a looping recording does, is tracked by a
  new tracker from that frame on: the map begins there again. The
  operator's recenter does the same, so that a map that drifted or a
  vertical that is off does not outlast it.
- Every frame gets a pose sample. A frame without a pose of its own
  repeats the pose last published, without ``TRACKING_OK``: tracking is
  lost, or the up direction is still being measured (``UP_PENDING``). The
  picture stays live meanwhile. Before the first tracked pose the view
  shows no picture.

cuVSLAM is the release that ``fetch_cuvslam`` installs (the guide, "cuVSLAM").
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Optional

import numpy as np

from ..fetch_cuvslam import CUVSLAM_VERSION
from ..pipeline.actions import ACTIONS, Action, ActionStream
from ..pipeline.config import CorrectionsConfig, PoseConfig
from ..pipeline.mailbox import Mailbox
from ..pipeline.messages import (
    CameraModel,
    PoseFlags,
    PoseSample,
    StereoFrame,
    TrackedFrame,
)
from ..pipeline.stage import Stage
from .pose_corrections import RECENTER_GRAVITY_S, PoseCorrections

log = logging.getLogger("isaaccapture.televiz.stages.pose_cuvslam")

# 180 degrees about Y: turns cuVSLAM's world into this app's map frame
# (x-left, y-down, z-back). The gravity alignment composes onto it.
WORLD_ALIGN = np.diag([-1.0, 1.0, -1.0, 1.0])

_FETCH_COMMAND = (
    "python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license"
)

_cublas_preloaded = False


def _import_cuvslam():
    """Import cuvslam after claiming the cuBLAS sonames for the venv's copy.

    libcuvslam.so takes cuBLAS from the loader's search path, the system
    CUDA Toolkit's. If that copy loads first and CuPy then loads the venv's
    by absolute path, the process holds two builds and every later cuBLAS
    handle fails with CUBLAS_STATUS_NOT_INITIALIZED. Preloading the venv's
    pair registers the soname, so cuvslam reuses it. No-op without
    pip-installed CUDA libraries.
    """
    global _cublas_preloaded
    if not _cublas_preloaded:
        _cublas_preloaded = True
        import ctypes
        import glob
        import os
        import site

        for sp in site.getsitepackages():
            root = os.path.join(sp, "nvidia")
            # Lt first: it is libcublas's own dependency.
            for pat in ("*/lib/libcublasLt.so.*", "*/lib/libcublas.so.*"):
                for lib in sorted(glob.glob(os.path.join(root, pat))):
                    try:
                        ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                    except OSError:  # pragma: no cover
                        log.warning("cuBLAS preload failed for %s", lib)
    try:
        import cuvslam
    except ImportError as exc:
        raise RuntimeError(
            "pose.type cuvslam needs the cuvslam Python package; install it "
            f"with `{_FETCH_COMMAND}`"
        ) from exc
    if not hasattr(getattr(cuvslam, "Tracker", None), "OdometryConfig"):
        raise RuntimeError(
            f"the installed cuvslam {getattr(cuvslam, '__version__', '?')} "
            f"has a different Python API; this example uses {CUVSLAM_VERSION}, "
            f"which `{_FETCH_COMMAND}` installs"
        )
    return cuvslam


# --- input downsampling ----------------------------------------------------
#
# High-resolution input tracked natively shows intermittent optical-flow
# jumps; near-VGA input tracks stably. The downsample lives inside this
# stage: it substitutes its own view of the frame (images and rescaled
# intrinsics) before the tracker sees anything, while the render stage
# keeps the full-resolution frame. The pose stays metric.

# One thread per output pixel: sum the F x F source block, rounded average.
# Reads honor the source row stride so non-contiguous views work.
_BOX_DOWNSAMPLE_KERNEL_SRC = r"""
extern "C" __global__ void box_downsample_u8(
        const unsigned char* __restrict__ src,
        const long long src_stride0,          // row stride in bytes
        const int F,                          // integer factor (2 or 4)
        unsigned char* __restrict__ dst,
        const int DW, const int DH) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= DW || y >= DH) return;
    const unsigned char* base =
        src + (long long)y * F * src_stride0 + (long long)x * F;
    unsigned int acc = 0;
    for (int r = 0; r < F; ++r) {
        const unsigned char* row = base + (long long)r * src_stride0;
        for (int c = 0; c < F; ++c) acc += row[c];
    }
    const unsigned int n = (unsigned int)(F * F);
    dst[y * DW + x] = (unsigned char)((acc + n / 2) / n);
}
"""

#: Auto mode keeps the tracked width at this or above.
_DOWNSAMPLE_TARGET_WIDTH = 640


def auto_downsample_factor(width: int) -> int:
    """Largest factor in {4, 2, 1} that keeps the width at 640 or more:
    2560 -> 4, 1920 -> 2, 1280 -> 2, 848 -> 1."""
    for f in (4, 2):
        if width // f >= _DOWNSAMPLE_TARGET_WIDTH:
            return f
    return 1


def downsampled_model(model: CameraModel, factor: int) -> CameraModel:
    """Exact intrinsics of a ``factor``x box-downsampled image.

    Pixel-centre convention: output pixel i's centre sits at input
    coordinate ``factor * (i + 0.5) - 0.5``, so ``fx' = fx / F`` and
    ``cx' = (cx + 0.5) / F - 0.5``. The naive ``cx / F`` is off by half an
    output pixel. Width and height floor-divide.
    """
    f = float(factor)
    return CameraModel(
        width=model.width // factor,
        height=model.height // factor,
        fx=model.fx / f,
        fy=model.fy / f,
        cx=(model.cx + 0.5) / f - 0.5,
        cy=(model.cy + 0.5) / f - 0.5,
    )


class _GpuBoxDownsampler:
    """Box downsampler for the stereo gray pair (uint8).

    One CUDA kernel per eye writes into a small ring this object owns.
    CPU arrays take a NumPy block mean instead, for tests without a GPU.
    """

    _RING = 3  # cuvslam copies at track() time; 3 covers its async readers

    def __init__(self, factor: int) -> None:
        self.factor = int(factor)
        self._cp = None
        self._kernel = None
        self._ring = []
        self._ring_next = 0
        self._dw = self._dh = 0

    def _numpy_down(self, img):
        f = self.factor
        h, w = img.shape[0] // f * f, img.shape[1] // f * f
        blocks = img[:h, :w].reshape(h // f, f, w // f, f).astype(np.uint32)
        return ((blocks.sum(axis=(1, 3)) + (f * f) // 2) // (f * f)).astype(np.uint8)

    def __call__(self, left, right):
        """Return the downsampled (left, right) pair."""
        if isinstance(left, np.ndarray):
            return self._numpy_down(left), self._numpy_down(right)

        import cupy as cp

        if self._cp is None:
            self._cp = cp
            self._kernel = cp.RawKernel(_BOX_DOWNSAMPLE_KERNEL_SRC, "box_downsample_u8")
        f = self.factor
        dh, dw = left.shape[0] // f, left.shape[1] // f
        if (dw, dh) != (self._dw, self._dh):
            self._ring = []
            self._ring_next = 0
            self._dw, self._dh = dw, dh
        if len(self._ring) < self._RING:
            self._ring.append(
                (
                    cp.empty((dh, dw), dtype=cp.uint8),
                    cp.empty((dh, dw), dtype=cp.uint8),
                )
            )
        slot = self._ring[self._ring_next]
        self._ring_next = (self._ring_next + 1) % self._RING
        grid = ((dw + 15) // 16, (dh + 15) // 16, 1)
        block = (16, 16, 1)
        for src, dst in zip((left, right), slot):
            self._kernel(
                grid,
                block,
                (
                    src,
                    np.int64(src.strides[0]),
                    np.int32(f),
                    dst,
                    np.int32(dw),
                    np.int32(dh),
                ),
            )
        # Commit before handing the buffers to cuvslam, which reads them
        # on its own streams.
        cp.cuda.get_current_stream().synchronize()
        return slot


def pose_to_matrix(rotation_xyzw, translation) -> np.ndarray:
    """cuvslam Pose (quaternion xyzw + translation) -> 4x4 float64."""
    x, y, z, w = (float(v) for v in rotation_xyzw)
    tx, ty, tz = (float(v) for v in translation)
    n = x * x + y * y + z * z + w * w
    s = 0.0 if n == 0.0 else 2.0 / n
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = 1.0 - s * (y * y + z * z)
    T[0, 1] = s * (x * y - w * z)
    T[0, 2] = s * (x * z + w * y)
    T[1, 0] = s * (x * y + w * z)
    T[1, 1] = 1.0 - s * (x * x + z * z)
    T[1, 2] = s * (y * z - w * x)
    T[2, 0] = s * (x * z - w * y)
    T[2, 1] = s * (y * z + w * x)
    T[2, 2] = 1.0 - s * (x * x + y * y)
    T[:3, 3] = (tx, ty, tz)
    return T


#: Keyframes cuVSLAM keeps in its map; its own limit is 300. cuVSLAM 17.0.1
#: holds track() while it optimizes the pose graph after a loop closure,
#: longer with every keyframe: under 0.03 s at this limit, over a second at
#: 250 keyframes (2026-12-03). At 20 or fewer its pruning never returns.
SLAM_MAX_KEYFRAMES = 40
#: The least time between two loop closures. Unthrottled, every keyframe
#: closes a loop and optimizes the graph.
SLAM_LOOP_CLOSURE_INTERVAL_MS = 2000


def make_tracker(frame: StereoFrame, mode: str, sync: bool = False):
    """Build a cuvslam Tracker from a frame's calibration."""
    cuvslam = _import_cuvslam()

    def camera(model, rig_from_camera=None):
        cam = cuvslam.Camera(
            size=[model.width, model.height],
            principal=[model.cx, model.cy],
            focal=[model.fx, model.fy],
        )  # default distortion is pinhole: the frames are rectified
        if rig_from_camera is not None:
            cam.rig_from_camera = rig_from_camera
        return cam

    left = camera(frame.left_model)
    right = camera(
        frame.left_model,  # a rectified pair shares its intrinsics
        cuvslam.Pose([0.0, 0.0, 0.0, 1.0], [frame.baseline_m, 0.0, 0.0]),
    )
    rig = cuvslam.Rig(cameras=[left, right])

    tracker = cuvslam.Tracker
    odom_config = tracker.OdometryConfig()
    odom_config.odometry_mode = tracker.OdometryMode.Multicamera
    if mode != "slam":
        return tracker(rig, odom_config)

    # Sync runs bundle adjustment and loop closure inside track(); otherwise
    # both run on cuVSLAM's worker threads.
    slam_config = tracker.SlamConfig()
    slam_config.sync_mode = sync
    odom_config.async_sba = not sync
    slam_config.max_map_size = SLAM_MAX_KEYFRAMES
    slam_config.throttling_time_ms = SLAM_LOOP_CLOSURE_INTERVAL_MS
    return tracker(rig, odom_config, slam_config)


class CuvslamPoseStage(Stage):
    def __init__(
        self,
        config: PoseConfig,
        frames_in: Mailbox,
        pose_out: Mailbox,
        *,
        corrections: CorrectionsConfig,
        actions: Optional[ActionStream] = None,  # None: the process-wide stream
    ) -> None:
        """``config`` is the tracker. This stage only tracks; what is done
        to its pose before publishing is stages/pose_corrections.py."""
        super().__init__("pose:cuvslam")
        self._config = config
        # Taken now, so a recenter posted before this stage existed does
        # not start it over.
        self._action_events = (ACTIONS if actions is None else actions).reader()
        # What a frame without a pose is published under: the pose last
        # published, and before any, a camera at the map's origin.
        self._held = WORLD_ALIGN.copy()
        self._maps = 0  # maps begun before the one being published
        # Whether the operator's recenter asked for the map being published,
        # and for the one that begins next.
        self._map_asked = False
        self._next_map_asked = False
        self._first_pose_due = True  # the tracker has published no pose yet
        self._frames_in = frames_in
        self._pose_out = pose_out
        self._seen = 0
        self._tracker = None
        self._seq = 0
        self._nonmono = 0  # frames dropped for a non-increasing timestamp
        self._no_pose = 0  # frames the tracker had no pose for
        self._restarts = 0  # the stream's, as of the last frame tracked
        self._ds_config = int(config.downsample)  # 0 = pick from the width
        self._ds: Optional[_GpuBoxDownsampler] = None
        self._ds_model_src = None  # the input model the cached one maps
        self._ds_model = None
        self._corrections = PoseCorrections(corrections, WORLD_ALIGN)

    def stats_extra(self):
        if not self._no_pose:
            return None
        frames = "frame" if self._no_pose == 1 else "frames"
        # A total: it says nothing of whether the tracker has a pose now.
        return f"  └ tracker: {self._no_pose} {frames} without a pose since the start"

    def setup(self) -> None:
        # Before any stage steps, so that a missing or wrong package is
        # reported at start and not with the first frame.
        _import_cuvslam()

    def teardown(self) -> None:
        # Release the tracker on the thread that owns it, while CUDA is up.
        self._tracker = None

    def step(self) -> bool:
        got = self._frames_in.wait_newer(self._seen, timeout=self.STEP_WAIT_S)
        if got is None:
            return False
        frame, self._seen = got
        self.mark_work_start()
        self.last_host_recv_ns = frame.host_recv_ns
        # cuVSLAM raises on a timestamp that does not increase. A camera
        # can repeat one at startup or after a USB hiccup, so drop those.
        if (
            self.last_timestamp_ns is not None
            and frame.timestamp_ns <= self.last_timestamp_ns
        ):
            self._nonmono += 1
            if self._nonmono == 1 or self._nonmono % 100 == 0:
                log.warning(
                    "pose:cuvslam dropped a frame whose timestamp did not "
                    "increase (%d <= %d; %d dropped so far)",
                    frame.timestamp_ns,
                    self.last_timestamp_ns,
                    self._nonmono,
                )
            return False
        if frame.restarts != self._restarts:
            self._restarts = frame.restarts
            self._start_over()
        if any(e.action is Action.RECENTER for e in self._action_events.poll()):
            self._start_over(recentered=True)
        frame = self._maybe_downsample(frame)
        if self._tracker is None:
            # The rig needs the first frame's calibration.
            self._tracker = make_tracker(
                frame, self._config.mode, sync=self._config.sync
            )
            self._first_pose_due = True

        pose_estimate, slam_pose = self._tracker.track(
            frame.timestamp_ns, [frame.left, frame.right]
        )
        self.last_timestamp_ns = frame.timestamp_ns
        # world_from_rig is None when tracking is lost.
        odom = pose_estimate.world_from_rig
        if odom is None:
            self._no_pose += 1
        tracked = TrackedFrame(
            timestamp_ns=frame.timestamp_ns,
            odometry=(
                None
                if odom is None
                else pose_to_matrix(odom.pose.rotation, odom.pose.translation)
            ),
            slam=(
                None
                if slam_pose is None
                else pose_to_matrix(slam_pose.rotation, slam_pose.translation)
            ),
            imu_accel=frame.imu_accel,
            R_cam_from_imu=frame.R_cam_from_imu,
        )
        corrected = self._corrections.apply(tracked)
        if corrected is None:
            # The frame is published under the pose that was last published,
            # and says which it is: tracking lost, or the up direction
            # still being measured.
            c2w = self._held
            lost = tracked.odometry is None
            flags = PoseFlags.NONE if lost else PoseFlags.UP_PENDING
        else:
            c2w, flags = corrected
            self._held = c2w
            if flags & PoseFlags.DISCONTINUITY:
                self._maps += 1
            if self._first_pose_due:
                # A map's first pose settles whether a recenter asked for it.
                self._first_pose_due = False
                self._map_asked, self._next_map_asked = self._next_map_asked, False
            if self._map_asked:
                flags |= PoseFlags.RECENTERED
        self._pose_out.publish(
            PoseSample(
                timestamp_ns=frame.timestamp_ns,  # the join key, unchanged
                seq=self._seq,
                T_map_from_cam=c2w,
                flags=flags,
                restarts=self._maps,
            )
        )
        self._seq += 1
        return True

    def _start_over(self, recentered: bool = False) -> None:
        """Drop the tracker, and a new one is built on this frame: the
        stream started over, so nothing the tracker holds continues into
        the frame, or the operator recentered."""
        if recentered:
            # Also when a new map is on its way already: it is then the one
            # the operator asked for.
            self._next_map_asked = True
        if self._tracker is None:
            return  # tracking has not begun, or is starting over already
        if recentered:
            log.info(
                "pose:cuvslam: recenter, so tracking starts again with a new "
                "map; keep the camera still for a moment, and level if it "
                "has no IMU"
            )
        else:
            log.info(
                "pose:cuvslam: the recording started over, so tracking starts "
                "again and the pose returns to where it began"
            )
        self._tracker = None
        self._corrections.restart(RECENTER_GRAVITY_S if recentered else None)

    def _maybe_downsample(self, frame: StereoFrame) -> StereoFrame:
        """This stage's own downsampled view of the frame: images and
        rescaled intrinsics. The frame in the mailbox is not modified."""
        if self._ds is None:
            factor = (
                auto_downsample_factor(frame.left_model.width)
                if self._ds_config == 0
                else self._ds_config
            )
            if factor <= 1:
                self._ds_config = 1  # resolved to off
                return frame
            self._ds = _GpuBoxDownsampler(factor)
        if self._ds_model_src is not frame.left_model:
            self._ds_model_src = frame.left_model
            self._ds_model = downsampled_model(frame.left_model, self._ds.factor)
            m, d = frame.left_model, self._ds_model
            log.info(
                "pose:cuvslam tracks a %dx downsampled pair: %dx%d -> %dx%d",
                self._ds.factor,
                m.width,
                m.height,
                d.width,
                d.height,
            )
        left, right = self._ds(frame.left, frame.right)
        return dataclasses.replace(
            frame, left=left, right=right, left_model=self._ds_model
        )
