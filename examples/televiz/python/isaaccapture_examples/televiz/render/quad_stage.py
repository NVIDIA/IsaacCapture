# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QuadRenderStage: the camera image on one flat stereo plane.

The plane turns with the capture camera, so the view is stabilized in
orientation only. With M the map-to-view transform (Viewpoint) and K the
capture pose, the camera's axes in the XR world are those of
``inv(M) @ K @ _C``; where the plane sits about them is the config's
``placement`` section (render/placement.py). The operator can switch the
stabilization off, and the plane is then placed from the head alone.

The plane is a native OpenXR quad layer by default, which the runtime
places and samples itself; no depth is submitted.

A desktop window draws the same plane itself (render/window_view.py).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque, namedtuple
from typing import Optional

import numpy as np

from ..pipeline.config import ControlsConfig, PlacementConfig
from ..pipeline.mailbox import Mailbox
from ..pipeline.messages import PoseFlags
from ..pipeline.stage import Stage
from .placement import CameraPlacement, placement_config
from .view_controls import ViewControls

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


#: Said in the headset from the first image until a tracked pose places
#: the picture: the tracker measures the up direction with the camera still.
STARTING = "starting: keep the camera still"
#: Said in the headset while the tracker has no pose for the camera's
#: frames: the picture is live, and does not turn with the camera.
LOST = "tracking lost"
#: How long tracking is lost before the headset says so. A frame or two
#: without a pose is not worth a message.
LOST_SAID_AFTER_S = 0.5

#: The head as the camera package's panel takes it: a position and an orientation
#: (w, x, y, z) in the XR world.
_HeadPose = namedtuple("_HeadPose", "position orientation")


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
        placement: Optional[PlacementConfig] = None,  # the config's section
        controls: Optional[ControlsConfig] = None,  # the config's section
        stereo: bool = False,  # texture the right eye from the right camera
        composition: str = "openxr",  # openxr: the runtime composites the quad
        anchor_eye: str = "left",  # must match viewpoint.anchor_eye
    ) -> None:
        super().__init__("render:quad")
        self._session = session
        self._frames_in = frames_in
        self._pose_in = pose_in
        self._viewpoint = viewpoint
        self._settings = PlacementConfig() if placement is None else placement
        self._camera_placement: Optional[CameraPlacement] = None
        self._placed_model = None  # the camera the placement is sized for
        self._seated_epoch = None  # the view's re-seat the picture is seated for
        self._stereo = bool(stereo)
        # The operator's live changes to the view (render/view_controls.py).
        self._controls = ViewControls(self._settings, controls, stereo=self._stereo)
        self._head_pose = None  # the last frame's, for the panel in the headset
        self._ipd_mm: Optional[float] = None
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
        self._lost_since: Optional[float] = None  # when tracking was lost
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
        self._submitted_mono = False  # what the last submit showed the eyes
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
        self._controls.keep_saying(self._standing_message())
        # Before the frame, so that a change shows in it.
        self._controls.step(
            self._camera_placement,
            self._layer,
            ipd_mm=self._ipd_mm,
            head_pose=self._head_now(),
        )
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
        self._note_head(list(info.views))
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
        # Sent again when the operator switches between mono and stereo:
        # the next image may be a while, with a recording that has ended.
        mono = self._controls.mono
        if self._unsubmitted or mono != self._submitted_mono:
            self._submit(frame)
            self._submitted_mono = mono
        if not self._layer_shown:
            self._layer.set_visible(True)
            self._layer_shown = True
        if self._unsubmitted:
            self._unsubmitted = False
            self.last_timestamp_ns = frame.timestamp_ns
            self.last_host_recv_ns = frame.host_recv_ns
        return True

    def _standing_message(self) -> Optional[str]:
        """What the headset says for as long as it holds: that the tracker
        is starting, or that it has lost the camera's motion. Read from the
        pose of the image on display."""
        if self._pending is None or self._pending[3] & PoseFlags.TRACKING_OK:
            return None
        if not self._started:
            return STARTING
        if self._lost_since is None:
            return None  # the up direction is being measured again
        lost_for = time.monotonic() - self._lost_since
        return LOST if lost_for >= LOST_SAID_AFTER_S else None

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
        flags = self._pending[3]
        if flags & PoseFlags.TRACKING_OK:
            self._started = True
            self._lost_since = None
        elif flags & PoseFlags.UP_PENDING:
            self._lost_since = None  # the tracker has a pose
        elif self._lost_since is None:
            self._lost_since = time.monotonic()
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

    def _head_now(self):
        """Where the head is, for the panel in the headset: the session's
        newest pose, or else the last frame's."""
        now = getattr(self._session, "head_pose_now", None)
        head = now() if now is not None else None
        return self._head_pose if head is None else head

    def _note_head(self, views) -> None:
        """Keep where the head is and how far apart its eyes are, for the
        controls' next step."""
        if not views:
            return
        eyes = [np.asarray(v.pose.position, dtype=np.float64) for v in views]
        self._head_pose = _HeadPose(
            tuple(float(c) for c in np.mean(eyes, axis=0)),
            tuple(float(q) for q in views[0].pose.orientation),
        )
        if len(eyes) == 2:
            apart_mm = 1000.0 * float(np.linalg.norm(eyes[0] - eyes[1]))
            if apart_mm > 1.0:  # an untracked head has both eyes in one place
                self._ipd_mm = apart_mm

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
        size in metres."""
        anchor = self._anchor(views)
        eyes = [np.asarray(v.position, dtype=np.float64) for v in views]
        eye = eyes[anchor] if anchor is not None else np.mean(eyes, axis=0)
        # The capture orientation in the XR world, optical axes turned to a
        # quad's: x right, y up, +z toward the viewer.
        camera = (self._viewpoint.content_pose_xr(T_map_from_cam) @ _C)[:3, :3]
        placed = self._seated(model).update(
            eye, pose_to_matrix(views[0])[:3, :3], camera
        )
        width_m, height_m = placed.size_meters
        # Rectification does not centre the principal point, and a quad is
        # centred on its pose, so without this shift the image sits off
        # axis. (W - 1) / 2 and not W / 2: cx and cy are pixel-centre
        # coordinates. A quad's y points up.
        shift = np.array(
            [
                ((model.width - 1) * 0.5 - model.cx) * width_m / model.width,
                -((model.height - 1) * 0.5 - model.cy) * height_m / model.height,
                0.0,
            ]
        )
        centre = placed.centre + placed.rotation @ shift
        return centre, placed.rotation, placed.size_meters

    def _seated(self, model) -> CameraPlacement:
        """The picture's placement, sized for ``model`` and seated anew
        after every re-seat of the view: a recenter turns the camera's
        frame under a picture that keeps its seat. Another camera model
        starts from the config's size again."""
        if self._camera_placement is None or model != self._placed_model:
            config = placement_config(self._settings, model)
            if self._camera_placement is None:
                self._camera_placement = CameraPlacement(
                    self._settings.lock_mode, config
                )
            else:
                self._camera_placement.retune(config)
            self._placed_model = model
            self._controls.placed_for(config)
        epoch = self._viewpoint.anchor_epoch
        if epoch != self._seated_epoch:
            self._seated_epoch = epoch
            self._camera_placement.seat()
        return self._camera_placement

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
        # One shared plane with a texture per eye. The disparity is in the
        # image pair; the gap between the eyes' planes, 0 unless the config
        # or the operator sets one, moves the whole scene back.
        cfg.stereo = self._stereo
        # No placement yet: _frame sets it before the first submit, from a
        # pose that does not exist at construction.
        self._layer = self._session.add_quad_layer(cfg)
        # Off display until its first image is in it.
        self._layer.set_visible(False)
        self._layer_shown = False
        self._layer_size = size
        self._controls.new_layer()
        if self._xr and self._controls.wants_hud:
            if cfg.openxr_composition:
                # After the picture's layer, which it is then drawn over.
                self._controls.attach_hud(self._session)
            else:
                # The panel is a quad the runtime composites, which is what
                # builtin composition is chosen to avoid.
                log.info(
                    "render:quad: no readout in the headset with "
                    "render.composition builtin; changes show in the log"
                )
        log.info(
            "render:quad: %dx%d %s plane at %.2f m, %s-locked (%s composition)",
            size[0],
            size[1],
            "stereo" if self._stereo else "mono",
            self._settings.distance,
            self._settings.lock_mode,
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
        right = frame.color if self._controls.mono else frame.color_right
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
