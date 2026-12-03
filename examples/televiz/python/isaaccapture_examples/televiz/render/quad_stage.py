# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QuadRenderStage: the camera image on one flat stereo plane.

The plane's orientation follows the capture camera and its position
follows the head, so the view is stabilized in orientation only. With M
the map-to-view transform (Viewpoint) and K the capture pose with its
translation replaced by the head's::

    T_xrworld_from_plane = inv(M) @ K @ _C

The plane is a native OpenXR quad layer by default, which the runtime
places and samples itself; no depth is submitted.

A desktop window draws the same plane itself (render/window_view.py).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque
from typing import Optional

import numpy as np

from ..pipeline.mailbox import Mailbox
from ..pipeline.messages import PoseFlags
from ..pipeline.stage import Stage

# _C is imported, not re-declared: the optical-to-XR swap folded into the
# plane's pose must be the one compose() folds in.
from .viewpoint import (
    _C,
    ResolvedView,
    Viewpoint,
    pose_to_matrix,
    quat_wxyz,
    select_anchor_eye,
)

log = logging.getLogger("isaaccapture.televiz.render.quad_stage")

#: How many frames wait for their pose. A pose always lands after its
#: frame: with too few, the view stops joining as soon as tracking takes
#: longer than they cover, and it freezes, then snaps. Each waiting frame
#: holds its images on the GPU.
MAX_PENDING_FRAMES = 16

#: Wake interval of the join loop. The image mailbox holds one frame, so an
#: image that lands between two samples is lost; sampling at the display
#: rate loses a quarter of the joins at 60 Hz, and at 30 Hz against 60 Hz
#: the two can lock in phase and never meet. Hence a thread of its own.
JOIN_WAIT_S = 0.004

#: The frame loop's pause after a frame the session did not ask to render.
#: The runtime paces a running session; one that is not running, as while
#: the headset is away, returns at once.
IDLE_WAIT_S = 0.005


def _texture_model(frame):
    """Intrinsics of the image being shown: the colour camera's own when the
    frame carries them, else the left camera's."""
    return frame.color_model if frame.color_model is not None else frame.left_model


class QuadRenderStage(Stage):
    """Joins frames with their poses and drives one quad layer."""

    def __init__(
        self,
        session,  # viz.VizSession, owned by the app
        frames_in: Mailbox,  # StereoFrame: the texture
        pose_in: Mailbox,  # PoseSample: the plane's orientation
        viewpoint: Viewpoint,
        *,
        distance_m: float = 2.0,
        stereo: bool = False,  # texture the right eye from the right camera
        composition: str = "openxr",  # openxr: the runtime composites the quad
        anchor_eye: str = "left",  # must match viewpoint.anchor_eye
    ) -> None:
        super().__init__("render:quad")
        self._session = session
        self._frames_in = frames_in
        self._pose_in = pose_in
        self._viewpoint = viewpoint
        self._distance_m = float(distance_m)
        self._stereo = bool(stereo)
        self._composition = composition
        self._anchor_eye = anchor_eye
        self._xr = session.is_xr_mode()
        self._viz = None  # isaaccapture.viz, imported in _ensure_layer
        self._layer = None
        self._layer_size = (0, 0)  # the camera resolution the layer was built for
        self._layer_shown = False  # the layer has had an image and is visible
        # No picture before the first tracked pose: nothing says yet which
        # way the camera looks, and the picture would jump when it does.
        self._started = False
        self._frames_version = 0
        self._pose_version = 0
        self._pending_frames: OrderedDict[int, object] = OrderedDict()
        # The join thread publishes (StereoFrame, T_map_from_cam,
        # baseline_m) here and the frame loop takes the newest. One slot is
        # right for this handoff: a superseded join is a skipped texture.
        self._joined = Mailbox("quad_join")
        self._joined_version = 0
        self._join_stop = threading.Event()
        self._join_thread = None
        self._join_error = None  # what ended the join thread, if it failed
        # (StereoFrame, T_map_from_cam, baseline_m, PoseFlags, the pose's
        # count of maps begun before its own)
        self._pending = None
        self._unsubmitted = False  # _pending holds a texture not yet sent
        self._right_missing_warned = False
        # Times of the runtime's frame grants: how often it asks for a frame.
        self._grant_times = deque(maxlen=256)
        # A stalled join is invisible from outside, because the plane just
        # holds its last texture, so it gets a statistics line.
        self._joins = 0
        self._evicted = 0
        self._orphan_poses = 0
        self._pose_seen = False  # gates the counters until the tracker is up

    # -- Stage ---------------------------------------------------------------

    def setup(self) -> None:
        """Start the join thread. The layer is built later: its resolution
        is the camera's, known once a frame has joined."""
        self._join_stop.clear()
        self._join_thread = threading.Thread(
            target=self._join_loop, name="quad-join", daemon=True
        )
        self._join_thread.start()

    def teardown(self) -> None:
        self._join_stop.set()
        if self._join_thread is not None:
            self._join_thread.join(timeout=2.0)
            self._join_thread = None
        self.release_inputs()

    def release_inputs(self) -> None:
        """Release the controller input. It rides on the display session
        and must go before it, also when this stage's thread never ran."""
        self._viewpoint.close()

    def step(self) -> bool:
        self._check_join()  # also while the session renders nothing
        # Peeked only to size the layer, which must be built outside a
        # frame grant. The join itself is adopted in _frame, after the grant.
        peek = self._joined.latest()
        if peek is not None:
            self._ensure_layer(_texture_model(peek[0][0]))
        info = self._session.begin_frame()  # blocks on the runtime's pacing
        self._grant_times.append(time.monotonic())
        self.mark_work_start()  # the pacing block is not this stage's work
        productive = False
        try:
            productive = self._frame(info)
        finally:
            self._session.end_frame()
        # Checked every tick, also while the session renders nothing.
        if self._session.should_close():
            log.info("the headset session ended, stopping")
            self._stop_event.set()
        elif not info.should_render:
            # A session that is not running grants its frames at once.
            self._stop_event.wait(IDLE_WAIT_S)
        return productive

    def _frame(self, info) -> bool:
        """One granted XR frame, between begin_frame and end_frame."""
        if not info.should_render:
            return False
        self._take_join()
        views = self._resolve_views(list(info.views))
        if self._pending is None or not self._started:
            return False  # nothing joined yet, or no tracked pose
        frame, T_map_from_cam, *_ = self._pending
        model = _texture_model(frame)
        if self._layer_size != (int(model.width), int(model.height)):
            # Joined during this grant, so step() never saw it and the
            # layer is missing or of another size. The next tick builds it.
            return False
        # The placement is set every frame because the head moves; the
        # texture only when new, because a quad layer keeps its last image.
        self._layer.set_placement(self._placement(views, model, T_map_from_cam))
        if self._unsubmitted:
            self._submit(frame)
            self._unsubmitted = False
            self.last_timestamp_ns = frame.timestamp_ns
            self.last_host_recv_ns = frame.host_recv_ns
        if not self._layer_shown:
            self._layer.set_visible(True)
            self._layer_shown = True
        return True

    def stats_extra(self):
        if not self._xr or len(self._grant_times) < 2:
            return None
        t = self._grant_times
        rate = (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else 0.0
        return f"  └ runtime frame-request rate: {rate:6.2f} Hz\n" + self._join_stats()

    def _join_stats(self) -> str:
        return (
            f"  └ join: {self._joins} paired, {self._orphan_poses} poses "
            f"without a frame, {self._evicted} frames evicted (both climbing "
            f"means tracking lags the frame buffer: freeze, then snap)"
        )

    # -- join ----------------------------------------------------------------

    def _join_loop(self) -> None:
        while not self._join_stop.is_set():
            try:
                self._pull()
            except Exception as exc:
                # A dead join freezes the plane while the stage still looks
                # healthy, so the frame loop fails the stage with it.
                log.exception("render:quad: join loop failed")
                self._join_error = exc
                return

    def _check_join(self) -> None:
        """Raise, on the frame loop, the failure that ended the join thread."""
        if self._join_error is not None:
            raise RuntimeError(
                f"the join thread failed: {self._join_error!r}"
            ) from self._join_error

    def _take_join(self) -> None:
        """Frame-loop side of the handoff: adopt the newest joined pair."""
        self._check_join()
        got = self._joined.latest()
        if got is None or got[1] == self._joined_version:
            return
        self._pending, self._joined_version = got
        self._unsubmitted = True
        if not self._started and self._pending[3] & PoseFlags.TRACKING_OK:
            self._started = True
        # Set here and not on the join thread: Viewpoint is used on the
        # frame loop only.
        self._viewpoint.set_baseline_m(self._pending[2])

    def _drop_older(self, ts: int) -> None:
        """Evict frames that can no longer find a pose: poses arrive in
        timestamp order, so a frame older than the newest pose has none."""
        for stale in [k for k in self._pending_frames if k < ts]:
            del self._pending_frames[stale]
            self._evicted += 1

    def _pull(self) -> None:
        """Join StereoFrame and PoseSample on exact timestamp_ns.

        A pose inherits its frame's timestamp unchanged, so the match is
        exact. It matters because the plane's orientation is the capture
        pose: a fresh image under a stale pose swings the whole picture. A
        missed join costs one skipped update, never a black frame.
        """
        got = self._frames_in.wait_newer(self._frames_version, timeout=JOIN_WAIT_S)
        if got is not None:
            frame, self._frames_version = got
            self._pending_frames[frame.timestamp_ns] = frame
            while len(self._pending_frames) > MAX_PENDING_FRAMES:
                self._pending_frames.popitem(last=False)  # the oldest
                # Counted only once a pose has been seen: before that every
                # frame evicts, which would bury the signal.
                if self._pose_seen:
                    self._evicted += 1
        # Every pose since the last pass, oldest first; the pose mailbox
        # keeps a short history for this.
        for sample, version in self._pose_in.newer_than(self._pose_version):
            self._pose_version = version
            self._pose_seen = True
            self._drop_older(sample.timestamp_ns)
            frame = self._pending_frames.pop(sample.timestamp_ns, None)
            if frame is None:
                self._orphan_poses += 1  # its frame was evicted or never seen
                continue
            self._joins += 1
            # Copied: the frame loop holds it across frames, and the pose
            # stage keeps using its own array.
            self._joined.publish(
                (
                    frame,
                    np.array(sample.T_map_from_cam, dtype=np.float64, copy=True),
                    float(frame.baseline_m),
                    sample.flags,
                    int(sample.restarts),
                )
            )

    # -- pose ----------------------------------------------------------------

    def _resolve_views(self, views):
        """Compose the runtime's views through the Viewpoint."""
        eye_mats = [pose_to_matrix(v.pose) for v in views]
        if self._pending is None:
            self._viewpoint.update(eye_mats)
        else:
            # The pose of the image on display: the newest one in the
            # mailbox can be of an image that is not joined yet, and a
            # recenter onto it would leave this image off to the side.
            _, T_map_from_cam, _, flags, restarts = self._pending
            self._viewpoint.update(eye_mats, T_map_from_cam, flags, restarts)
        return [
            ResolvedView(
                tuple(v.pose.position),
                tuple(v.pose.orientation),
                self._viewpoint.compose(m),
            )
            for v, m in zip(views, eye_mats)
        ]

    def _anchor(self, views) -> Optional[int]:
        """Index of the eye the plane is seated on; None is the midpoint."""
        return select_anchor_eye(
            [np.asarray(v.position) for v in views],
            pose_to_matrix(views[0])[:3, :3] @ np.array([1.0, 0.0, 0.0]),
            self._anchor_eye,
        )

    def _placement(self, views, model, T_map_from_cam):
        """This frame's placement, as the layer takes it."""
        viz = self._viz
        centre, R, size_meters = self._plane(views, model, T_map_from_cam)
        pose = viz.Pose3D(
            tuple(float(c) for c in centre),
            tuple(float(q) for q in quat_wxyz(R)),
        )
        return viz.QuadLayerPlacement(pose, size_meters)

    def _plane(self, views, model, T_map_from_cam):
        """Where the plane is this frame, in the XR world: its centre, its
        axes as a rotation (x right, y up, +z toward the viewer) and its
        size in metres. Capture orientation, head position."""
        anchor = self._anchor(views)
        if anchor is not None:
            head = np.asarray(views[anchor].T_map_from_cam)[:3, 3]
        else:
            # Midpoint mode, eyes with no separation, or a single view.
            head = np.mean([np.asarray(v.T_map_from_cam)[:3, 3] for v in views], axis=0)

        T = np.asarray(T_map_from_cam, dtype=np.float64).copy()
        T[:3, 3] = head
        # Map to XR, then optical axes to quad axes. A quad is x-right,
        # y-up, +z toward the viewer and centred on its pose; the optical
        # camera is y-down, z-forward.
        Txr = self._viewpoint.content_pose_xr(T) @ _C

        d = self._distance_m
        # Rectification does not centre the principal point, and a quad is
        # centred on its pose, so without this offset the image sits off
        # axis. (W - 1) / 2 and not W / 2: cx and cy are pixel-centre
        # coordinates.
        cx_o = ((model.width - 1) * 0.5 - model.cx) * d / model.fx
        cy_o = ((model.height - 1) * 0.5 - model.cy) * d / model.fy
        R = Txr[:3, :3]
        # Optical (cx_o, cy_o, d) in quad axes: y flips, and the plane in
        # front of the camera sits at quad-local -z.
        centre = Txr[:3, 3] + R @ np.array([cx_o, -cy_o, -d])
        # The camera's full field of view at distance d.
        size_meters = (model.width * d / model.fx, model.height * d / model.fy)
        return centre, R, size_meters

    # -- layer ---------------------------------------------------------------
    # Layers are added and removed on the frame-loop thread, which is this
    # stage's, so the stage owns the layer: it builds it on the first
    # joined frame and rebuilds it if the camera resolution changes.

    def _ensure_layer(self, model) -> None:
        size = (int(model.width), int(model.height))
        if self._layer is not None and size == self._layer_size:
            return
        import isaaccapture.viz as viz

        self._viz = viz
        if self._layer is not None:
            log.info(
                "render:quad: camera resolution %dx%d -> %dx%d, recreating the layer",
                self._layer_size[0],
                self._layer_size[1],
                size[0],
                size[1],
            )
            self._session.remove_layer(self._layer)
            self._layer = None
        cfg = viz.QuadLayerConfig()
        cfg.name = "televiz_quad"
        cfg.resolution = viz.Resolution(*size)
        cfg.format = viz.PixelFormat.kRGBA8
        # The camera image is opaque, and source alpha takes the frame off
        # CloudXR's reconstructed streaming path.
        cfg.alpha_blend = False
        cfg.openxr_composition = self._composition == "openxr"
        # Mipmaps only where they are sampled: the runtime samples a native
        # quad itself.
        cfg.generate_mipmaps = not cfg.openxr_composition
        # One shared plane with a texture per eye. The stereo baseline
        # stays 0: the disparity is in the image pair, and offsetting the
        # planes would add to it.
        cfg.stereo = self._stereo
        # No placement yet: _frame sets it before the first submit, from a
        # pose that does not exist at construction.
        self._layer = self._session.add_quad_layer(cfg)
        # Off display until its first image is in it.
        self._layer.set_visible(False)
        self._layer_shown = False
        self._layer_size = size
        log.info(
            "render:quad: %dx%d %s plane at %.2f m (%s composition)",
            size[0],
            size[1],
            "stereo" if self._stereo else "mono",
            self._distance_m,
            "native OpenXR" if cfg.openxr_composition else "built-in",
        )

    def _submit(self, frame) -> None:
        # The producer's stream is also the producer's device, and the
        # submit must use it: a stream created on this thread can sit on
        # another GPU than the one the session's context is bound to.
        stream = frame.stream
        if not self._stereo:
            self._layer.submit(frame.color, stream=stream)
            return
        right = frame.color_right
        if right is None:
            # A stereo layer needs both buffers, so fall back to the left
            # image instead of losing the frame.
            if not self._right_missing_warned:
                self._right_missing_warned = True
                log.warning(
                    "render:quad: the frame has no right image; the right "
                    "eye shows the left one"
                )
            right = frame.color
        self._layer.submit(frame.color, right, stream=stream)
