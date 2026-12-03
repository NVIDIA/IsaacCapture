# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Viewpoint: the one place where headset poses meet the tracker's map.

Owns ``T_view_from_map``, the single transform between the map frame
(x-left, y-down, z-back) and the XR view frame (x-right, y-up, z-back), and
every policy that changes it: recenter and lazy-lock.

The XR world and the map are taken to start at the same place. The initial
transform is the axis bridge captured at the first XR frame, so the first
XR view is the first camera view. A recenter re-seats it per
``viewpoint.latch``: ``gravity`` uses the operator's heading and position
only, so nothing can tilt the map's vertical; ``6dof`` matches the full
head and camera rotations. Lazy-lock watches heading and position in both
modes, and re-seats the view as the latch does.

Pure NumPy with an injectable clock and action stream, so it is testable
without a display session or a headset.
"""

from __future__ import annotations

import logging
import math
import time
from collections import namedtuple
from typing import Callable, Optional, Sequence

import numpy as np

from ..pipeline.actions import ACTIONS, Action, ActionStream
from ..pipeline.config import ViewpointConfig
from ..pipeline.heading import heading_rad, rot_y
from ..pipeline.messages import PoseFlags
from .recenter import COORDINATOR, RecenterSource

log = logging.getLogger("isaaccapture.televiz.render.viewpoint")

# One eye's view for the view stage: the raw XR pose (position and
# orientation, like viz.Pose3D) and its optical pose in the map.
ResolvedView = namedtuple("ResolvedView", "position orientation T_map_from_cam")


def pose_to_matrix(pose) -> np.ndarray:
    """viz.Pose3D-like (position, orientation wxyz) -> T_world_from_view."""
    w, x, y, z = pose.orientation
    n = w * w + x * x + y * y + z * z
    s = 0.0 if n == 0.0 else 2.0 / n
    T = np.eye(4)
    T[0, 0] = 1.0 - s * (y * y + z * z)
    T[0, 1] = s * (x * y - w * z)
    T[0, 2] = s * (x * z + w * y)
    T[1, 0] = s * (x * y + w * z)
    T[1, 1] = 1.0 - s * (x * x + z * z)
    T[1, 2] = s * (y * z - w * x)
    T[2, 0] = s * (x * z - w * y)
    T[2, 1] = s * (y * z + w * x)
    T[2, 2] = 1.0 - s * (x * x + y * y)
    T[:3, 3] = pose.position
    return T


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), the inverse of
    :func:`pose_to_matrix`.

    Branches on the largest diagonal term. The naive w = sqrt(1 + trace) / 2
    loses all precision as w approaches 0, which is a half turn, and a
    camera on a robot's head reaches one routinely.
    """
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array(
            [
                0.25 * s,
                (R[2, 1] - R[1, 2]) / s,
                (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s,
            ]
        )
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.empty(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


# Map frame (x-left, y-down, z-back) <-> XR view frame (x-right, y-up,
# z-back). Its own inverse.
FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])

# XR view axes (x-right, y-up, z-back) -> optical camera axes (x-right,
# y-down, z-forward). ``view_pose @ _C`` is the optical pose.
_C = np.diag([1.0, -1.0, -1.0, 1.0])


def request_recenter(
    source: RecenterSource = RecenterSource.EXTERNAL, reason: str = ""
) -> None:
    """Ask every Viewpoint to recenter, from any thread. The automatic
    triggers come this way; the operator's arrive as RECENTER actions."""
    COORDINATOR.request(source, reason)


# A recenter on the headset itself shows up here as a jump of the head
# pose. The rule is a velocity no human head reaches, so it holds at any
# frame rate. A recenter hidden inside a long gap falls below it and is
# left to the manual inputs. A pose stream that stalls and catches up
# while the head moves trips it too (0.03 to 0.12 m between frames 5 to
# 7 ms apart over CloudXR, 2026-12), so viewpoint.auto_relatch is off
# unless a config asks for it.
RECENTER_MIN_ROT_VEL_DPS = 1500.0
RECENTER_MIN_TRANS_VEL_MPS = 5.0
# Floor of the time divisor: over a tiny interval, pose noise alone looks
# like a huge velocity.
RECENTER_MIN_DT_S = 0.005
# Consecutive frames over the threshold before a drift recenter fires.
AUTO_RECENTER_DEBOUNCE_FRAMES = 10
#: How long after the operator's recenter a new map counts as the one it
#: asked for. The tracker needs a frame, and with an IMU the window its up
#: direction is measured over.
NEW_MAP_WAIT_S = 5.0


def is_recenter_jump(dpos_m: float, dyaw_deg: float, dt_s: float) -> bool:
    """True when a head-pose change is too fast to be a head moving."""
    if dt_s <= 0.0:
        return False  # the first sample, or time that did not advance
    dt = max(dt_s, RECENTER_MIN_DT_S)
    return (
        dyaw_deg / dt >= RECENTER_MIN_ROT_VEL_DPS
        or dpos_m / dt >= RECENTER_MIN_TRANS_VEL_MPS
    )


def select_anchor_eye(positions, axis, mode: str) -> Optional[int]:
    """Index of the anchor eye: project the eye positions onto the
    interpupillary axis; left is the smallest, right the largest. None
    means the midpoint: asked for, fewer than two eyes, or no separation.

    The index comes from geometry because a runtime may hand out its views
    in either order. ``axis`` is the head's local +X in the eyes' frame.
    """
    if mode == "midpoint" or len(positions) < 2:
        return None
    proj = [float(np.dot(axis, p)) for p in positions]
    if max(proj) - min(proj) < 1e-4:
        return None
    return int(np.argmin(proj)) if mode == "left" else int(np.argmax(proj))


def yaw_only(T: np.ndarray) -> np.ndarray:
    """Replace T's rotation with its heading about the vertical (Y).

    The heading is the direction of the pose's right axis
    (pipeline/heading.py); pitch and roll are discarded. A pose rolled onto
    its side has no heading and gives NaN, which callers check for.
    """
    out = np.eye(4)
    out[:3, :3] = rot_y(heading_rad(T))
    out[:3, 3] = T[:3, 3]
    return out


def _yaw_angle(T: np.ndarray) -> float:
    """Heading (rad) of a matrix produced by :func:`yaw_only`."""
    return math.atan2(T[0, 2], T[0, 0])


def _yaw_delta(a: np.ndarray, b: np.ndarray) -> float:
    """|heading(a) - heading(b)| wrapped to [0, pi]."""
    d = abs(_yaw_angle(a) - _yaw_angle(b)) % (2.0 * math.pi)
    return min(d, 2.0 * math.pi - d)


def _translation_delta(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]))


def _rotation_fraction(R: np.ndarray, t: float) -> np.ndarray:
    """The part ``t`` of rotation ``R``, about R's own axis."""
    angle = math.acos(min(1.0, max(-1.0, (float(np.trace(R)) - 1.0) / 2.0)))
    if angle < 1e-12:
        return np.eye(3)
    turn = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle > math.pi - 1e-6:
        # Near half a turn the antisymmetric part vanishes. The axis is
        # then the symmetric part's eigenvector of eigenvalue 1, on the
        # side the turn goes.
        values, vectors = np.linalg.eigh((R + R.T) / 2.0)
        axis = vectors[:, int(np.argmax(values))]
        if axis @ turn < 0.0:
            axis = -axis
    else:
        axis = turn / (2.0 * math.sin(angle))
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    part = t * angle
    return np.eye(3) + math.sin(part) * K + (1.0 - math.cos(part)) * (K @ K)


def _interpolate_pose(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Shortest-path rotation and linear translation blend of two poses."""
    out = np.eye(4)
    out[:3, :3] = a[:3, :3] @ _rotation_fraction(a[:3, :3].T @ b[:3, :3], t)
    out[:3, 3] = (1.0 - t) * a[:3, 3] + t * b[:3, 3]
    return out


def _smoothstep01(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class _RecenterTarget:
    """Where a recenter taken now would seat the view: the heading-only
    head pose (XR frame) and the heading-only camera pose (map frame).

    Kept as the pair so the lazy-lock compares each component. With
    ``latch: 6dof`` the full poses ride along and ``anchor()`` uses them,
    so the latched head sits exactly at the camera for any attitude.
    """

    __slots__ = ("cam_full", "cam_yaw", "head_full", "head_yaw")

    def __init__(
        self,
        head_yaw: np.ndarray,
        cam_yaw: np.ndarray,
        head_full: Optional[np.ndarray] = None,
        cam_full: Optional[np.ndarray] = None,
    ) -> None:
        self.head_yaw = head_yaw
        self.cam_yaw = cam_yaw
        self.head_full = head_full
        self.cam_full = cam_full

    def anchor(self) -> np.ndarray:
        """T_map_from_view seating the head's pose at the camera's."""
        if self.head_full is not None and self.cam_full is not None:
            return self.cam_full @ _C @ np.linalg.inv(self.head_full)
        return self.cam_yaw @ _C @ np.linalg.inv(self.head_yaw)


class Viewpoint:
    """Owns T_view_from_map and the recenter and lazy-lock policies.

    Single-threaded: every method runs on the view stage's frame loop.
    """

    def __init__(
        self,
        config: Optional[ViewpointConfig] = None,
        controller=None,  # ControllerActions, read once per XR frame
        clock: Callable[[], float] = time.monotonic,
        pose_in=None,  # the pose mailbox: the newest camera sample
        actions: Optional[ActionStream] = None,  # None: the process-wide stream
    ) -> None:
        self._config = config or ViewpointConfig()
        # The stereo baseline, for seating an anchor eye other than the
        # left. It comes from the frames' calibration (set_baseline_m).
        self._baseline_m = 0.0
        self._baseline_known = False
        self._controller = controller
        # Taken now, so this Viewpoint never acts on an action posted
        # before it existed.
        self._action_events = (ACTIONS if actions is None else actions).reader()
        self._clock = clock
        self._pose_in = pose_in

        # The inverse of the public T_view_from_map. Seeded with the frame
        # bridge at the first XR frame.
        self._T_map_from_view = FLIP.copy()
        self._anchored = False
        #: Counts every discrete re-seat of the view: the bridge, a
        #: recenter, a completed lazy re-anchor.
        self.anchor_epoch = 0

        # The newest camera sample (optical T_map_from_cam).
        self._T_map_from_cam: Optional[np.ndarray] = None

        # A recenter reaches every Viewpoint once, by two routes: the
        # operator's as RECENTER actions, the automatic ones through the
        # coordinator's shared generation. Seeded at its current value, so
        # a request raised before this instance existed is not acted on.
        self._recenter_requested = False
        self._seen_gen = COORDINATOR.generation
        self._warned_not_ready = None  # the reason last warned about
        self._no_heading = False  # this frame's head or camera has none
        # State of the headset-jump and drift detectors.
        self._prev_head_pos: Optional[np.ndarray] = None
        self._prev_head_yaw = 0.0
        self._prev_head_time: Optional[float] = None
        self._latched_head_pos: Optional[np.ndarray] = None
        self._drift_over_frames = 0
        # Whether the newest pose certifies the map's vertical
        # (PoseFlags.GRAVITY_ALIGNED).
        self._map_vertical_certified = False
        self._warned_uncertified = False
        # Pending until it applies, so a request made before the head and
        # the camera are ready is retried. An anchor eye other than the
        # left also waits for the baseline that seats it.
        self._first_pose_recenter_pending = bool(self._config.recenter_on_first_pose)
        # The map of the tracked pose last seen, as its count of the maps
        # before it. A pose of another map is seated like the first one.
        self._map_seen: Optional[int] = None
        self._tracked_seen = False
        # When the operator last recentered, which starts the tracker over
        # with a new map (stages/pose_cuvslam.py).
        self._operator_recenter_at: Optional[float] = None

        # Lazy-lock state.
        self._lazy_enabled = bool(self._config.lazy_enabled)
        self._lazy_reference: Optional[_RecenterTarget] = None
        self._lazy_reset_pending = self._lazy_enabled
        self._lazy_armed_since: Optional[float] = None
        self._transitioning = False
        self._transition_start_time = 0.0
        self._transition_to: Optional[_RecenterTarget] = None
        # The view's own seat when the transition started.
        self._transition_from_anchor: Optional[np.ndarray] = None

    # -- public state --------------------------------------------------------

    @property
    def T_view_from_map(self) -> np.ndarray:
        return np.linalg.inv(self._T_map_from_view)

    @property
    def lazy_enabled(self) -> bool:
        return self._lazy_enabled

    def _gravity_latch(self) -> bool:
        return self._config.latch == "gravity"

    def request_recenter(self) -> None:
        """Ask every Viewpoint to recenter, this one included."""
        request_recenter()

    def set_baseline_m(self, baseline_m: float) -> None:
        """The calibrated stereo baseline of the frames being shown."""
        self._baseline_m = float(baseline_m)
        self._baseline_known = True

    def set_lazy(self, enabled: bool) -> None:
        """Switching on re-baselines to the current pose, so it never jumps.
        Switching off mid-transition freezes the view where it is."""
        if enabled == self._lazy_enabled:
            return
        self._lazy_enabled = enabled
        self._lazy_reference = None
        self._lazy_reset_pending = enabled
        self._lazy_armed_since = None
        self._transitioning = False
        log.info("viewpoint: lazy-lock %s", "enabled" if enabled else "disabled")

    # -- per-frame -----------------------------------------------------------

    def update(
        self,
        eye_poses: Sequence[np.ndarray],  # T_xrworld_from_eye per located eye
        T_map_from_cam: Optional[np.ndarray] = None,  # the newest camera sample
        pose_flags=None,  # that sample's PoseFlags, when passed explicitly
        pose_restarts: Optional[int] = None,  # that sample's count of maps
    ) -> None:
        """Run once per XR frame, before compose(): captures the frame
        bridge, handles the operator's actions, applies a recenter and
        steps the lazy-lock. Without ``T_map_from_cam`` the camera sample
        is read from the pose mailbox."""
        # The pose of the image on display, when the caller hands one in.
        of_the_image = T_map_from_cam is not None
        if T_map_from_cam is None and self._pose_in is not None:
            got = self._pose_in.latest()
            if got is not None:
                T_map_from_cam = got[0].T_map_from_cam
                pose_flags = getattr(got[0], "flags", None)
        # A sample without TRACKING_OK repeats an earlier pose: it places
        # the image and says nothing of the map.
        tracked = pose_flags is None or bool(pose_flags & PoseFlags.TRACKING_OK)
        if tracked and T_map_from_cam is not None:
            self._tracked_seen = True
            if pose_flags is not None:
                self._map_vertical_certified = bool(
                    pose_flags & PoseFlags.GRAVITY_ALIGNED
                )
        if tracked and of_the_image and pose_restarts is not None:
            if self._map_seen is not None and pose_restarts != self._map_seen:
                self._seat_in_the_new_map()
            self._map_seen = pose_restarts
        if (
            self._gravity_latch()
            and self._tracked_seen
            and not self._map_vertical_certified
            and not self._warned_uncertified
        ):
            self._warned_uncertified = True
            log.warning(
                "viewpoint: latch gravity, but the tracker does not certify "
                "the map's vertical (no IMU gravity alignment ran). The camera "
                "is assumed level at start; if it was tilted, the world is "
                "tilted by that much and no recenter corrects it"
            )
        if T_map_from_cam is not None:
            self._T_map_from_cam = np.asarray(T_map_from_cam, dtype=np.float64)
        # Not onto the mailbox's newest sample: that can be of an image
        # that is not shown yet, and the first one shown would sit off to
        # the side by what the camera moved in between.
        first_pose_ready = (
            self._first_pose_recenter_pending
            and tracked
            and of_the_image
            and (self._baseline_known or self._config.anchor_eye == "left")
        )
        if first_pose_ready:
            self._recenter_requested = True

        # A head rolled onto its side has no heading (pipeline/heading.py).
        # It is treated like an untracked head in both latch modes, because
        # the lazy-lock needs a heading even when the 6dof anchor does not.
        eyes_valid = self._eyes_valid(eye_poses)
        self._no_heading = eyes_valid and not math.isfinite(heading_rad(eye_poses[0]))
        eyes_valid = eyes_valid and not self._no_heading
        if not self._anchored and eyes_valid:
            # Frame bridge, taken from a tracked head only: latching the
            # runtime's default pose would offset the view by its height.
            head = self._head_from_eyes(eye_poses)
            if self._gravity_latch():
                # Only the head's heading and position seat the map, so
                # its pitch and roll at connect cannot tilt the world.
                head = yaw_only(head)
            self._T_map_from_view = FLIP @ np.linalg.inv(head)
            self._anchored = True
            self.anchor_epoch += 1
            # The drift rule measures from this seat until a recenter.
            self._latched_head_pos = head[:3, 3].copy()
            self._drift_over_frames = 0

        self._process_actions()

        # These raise the shared generation, consumed below this frame.
        if eyes_valid:
            self._detect_jump_and_drift(eye_poses)
        else:
            self._prev_head_time = None  # never compare across an untracked gap
            self._drift_over_frames = 0

        target = self._compute_target(eye_poses) if eyes_valid else None

        if COORDINATOR.generation != self._seen_gen:
            self._seen_gen = COORDINATOR.generation
            self._recenter_requested = True

        if self._recenter_requested:
            self._recenter_requested = False
            if target is not None:
                self._apply_target(target)
                if first_pose_ready:
                    self._first_pose_recenter_pending = False
                    COORDINATOR.note(RecenterSource.FIRST_POSE)
                    log.info("viewpoint: recentered onto the first tracked pose")
                else:
                    log.info(
                        "viewpoint: recentered (%s latch)",
                        "gravity" if self._gravity_latch() else "6dof",
                    )
            else:
                # Dropped, never applied from a stale or missing pose: the
                # retry is the operator's next press. Warned once per
                # reason, until the next latch.
                why = (
                    "while the head or the camera is rolled onto its side (it "
                    "has no heading)"
                    if self._no_heading
                    else "before the head and the camera are both tracked"
                )
                if why != self._warned_not_ready:
                    self._warned_not_ready = why
                    log.warning("viewpoint: recenter requested %s, ignored", why)

        if self._lazy_enabled and target is not None:
            self._update_lazy(target)
        else:
            # The lazy delay runs only while there is a target to compare.
            self._lazy_armed_since = None
            if self._transitioning:
                self._step_transition(self._clock())

    def compose(self, T_view_from_eye: np.ndarray) -> np.ndarray:
        """XR eye pose -> its optical pose in the map."""
        return self._T_map_from_view @ T_view_from_eye @ _C

    def content_pose_xr(self, T_map_from_content: np.ndarray) -> np.ndarray:
        """Map-frame content -> the XR frame the runtime composites in.
        The result is in optical axes; the caller applies ``_C`` to reach
        view axes."""
        return self.T_view_from_map @ T_map_from_content

    def close(self) -> None:
        """Release the controller input (it owns a DeviceIOSession)."""
        if self._controller is not None:
            self._controller.close()
            self._controller = None

    # -- internals -----------------------------------------------------------

    def _process_actions(self) -> None:
        """Handle the actions posted since the last frame. The controllers
        are read first: their presses become events on the same stream the
        space key posts to."""
        if self._controller is not None:
            self._controller.update()
        for event in self._action_events.poll():
            if event.action is Action.RECENTER:
                try:
                    source = RecenterSource(event.source)
                except ValueError:
                    source = RecenterSource.EXTERNAL
                COORDINATOR.note(source)
                self._recenter_requested = True
                self._operator_recenter_at = self._clock()
            elif event.action is Action.LAZY_TOGGLE:
                self.set_lazy(not self._lazy_enabled)

    def _seat_in_the_new_map(self) -> None:
        """The tracker began a new map, whose origin is where the camera
        was then: seat its first pose as the first tracked pose is seated.
        Always after the operator's recenter, which asked for the new map;
        a recording that started over follows the config."""
        asked = (
            self._operator_recenter_at is not None
            and self._clock() - self._operator_recenter_at <= NEW_MAP_WAIT_S
        )
        self._operator_recenter_at = None
        if asked or self._config.recenter_on_first_pose:
            self._first_pose_recenter_pending = True

    # The head pose a runtime reports before a headset connects. The viz
    # session exposes no tracking flags, so an untracked head is recognized
    # by what it looks like.
    _DEFAULT_HEAD_POS = np.array([0.0, 1.6, 0.0])
    _MIN_EYE_SEPARATION_M = 1e-4

    def _eyes_valid(self, eye_poses: Sequence[np.ndarray]) -> bool:
        """True for a plausibly tracked stereo head: two located eyes that
        are apart, and not the default pose."""
        if len(eye_poses) < 2:
            return False
        sep = float(np.linalg.norm(eye_poses[0][:3, 3] - eye_poses[1][:3, 3]))
        if sep < self._MIN_EYE_SEPARATION_M:
            return False
        mid = 0.5 * (eye_poses[0][:3, 3] + eye_poses[1][:3, 3])
        if (
            np.linalg.norm(mid - self._DEFAULT_HEAD_POS) < 1e-6
            and np.linalg.norm(eye_poses[0][:3, :3] - np.eye(3)) < 1e-6
        ):
            return False
        return True

    def _head_from_eyes(self, eye_poses: Sequence[np.ndarray]) -> np.ndarray:
        """The head anchor: the position of viewpoint.anchor_eye, chosen by
        geometry, or the midpoint; the rotation of the first eye."""
        head = eye_poses[0].copy()
        idx = select_anchor_eye(
            [T[:3, 3] for T in eye_poses],
            eye_poses[0][:3, :3] @ np.array([1.0, 0.0, 0.0]),
            self._config.anchor_eye,
        )
        if idx is None:
            head[:3, 3] = 0.5 * (eye_poses[0][:3, 3] + eye_poses[1][:3, 3])
        else:
            head[:3, 3] = eye_poses[idx][:3, 3]
        return head

    def _detect_jump_and_drift(self, eye_poses: Sequence[np.ndarray]) -> None:
        """Raise a recenter for a headset-side recenter (the jump rule) or
        for a head that stays far from its anchor (the drift rule)."""
        now = self._clock()
        head = self._head_from_eyes(eye_poses)
        pos = head[:3, 3].copy()
        yaw = _yaw_angle(yaw_only(head))
        jump_fired = False
        if self._prev_head_time is not None and self._config.auto_relatch:
            dpos = float(np.linalg.norm(pos - self._prev_head_pos))
            dyaw = abs(math.degrees(yaw - self._prev_head_yaw)) % 360.0
            if dyaw > 180.0:
                dyaw = 360.0 - dyaw
            dt = now - self._prev_head_time
            if is_recenter_jump(dpos, dyaw, dt):
                jump_fired = True
                COORDINATOR.request(
                    RecenterSource.CLIENT_JUMP,
                    "head-pose jump of %.2f m and %.1f deg in %.0f ms: the "
                    "headset recentered" % (dpos, dyaw, dt * 1e3),
                )
        self._prev_head_pos = pos
        self._prev_head_yaw = yaw
        self._prev_head_time = now
        thresh = self._config.auto_recenter_threshold_m
        if thresh > 0.0 and not jump_fired and self._latched_head_pos is not None:
            drift = float(np.linalg.norm(pos - self._latched_head_pos))
            if drift > thresh:
                self._drift_over_frames += 1
                if (
                    self._drift_over_frames >= AUTO_RECENTER_DEBOUNCE_FRAMES
                    and COORDINATOR.generation == self._seen_gen
                    # Not on top of the operator's own recenter this frame,
                    # which arrives as an action: one latch, one source.
                    and not self._recenter_requested
                ):
                    self._drift_over_frames = 0
                    COORDINATOR.request(
                        RecenterSource.DRIFT,
                        "head drifted %.2f m, past the %.2f m threshold"
                        % (drift, thresh),
                    )
            else:
                self._drift_over_frames = 0

    def _compute_target(
        self, eye_poses: Sequence[np.ndarray]
    ) -> Optional[_RecenterTarget]:
        """The recenter target for this frame, or None until the view is
        anchored, two eyes are located and a camera sample exists."""
        if not self._anchored or len(eye_poses) < 2 or self._T_map_from_cam is None:
            return None
        head = self._head_from_eyes(eye_poses)
        head_yaw = yaw_only(head)
        # Seat the anchor eye where its own camera sits. Poses are the left
        # camera's, so the right eye shifts by the baseline along optical
        # +x and the midpoint by half of it.
        cam = self._T_map_from_cam.copy()
        shift_x = {
            "left": 0.0,
            "right": self._baseline_m,
            "midpoint": 0.5 * self._baseline_m,
        }[self._config.anchor_eye]
        if shift_x > 0.0 and self._baseline_m > 0.0:
            shift = np.eye(4)
            shift[0, 3] = shift_x
            cam = cam @ shift
        cam_yaw = yaw_only(cam)
        if not np.isfinite(cam_yaw).all():
            self._no_heading = True  # a camera rolled onto its side
            return None
        head_full = cam_full = None
        if not self._gravity_latch():
            head_full = head.copy()
            cam_full = cam.copy()
        return _RecenterTarget(head_yaw, cam_yaw, head_full, cam_full)

    def _apply_target(self, target: _RecenterTarget) -> None:
        self._T_map_from_view = target.anchor()
        self.anchor_epoch += 1
        # The drift rule measures from the head position at this latch.
        self._latched_head_pos = target.head_yaw[:3, 3].copy()
        self._drift_over_frames = 0
        self._lazy_reference = target
        self._lazy_reset_pending = False
        self._lazy_armed_since = None
        self._transitioning = False
        # A later dropped request must be warned about again.
        self._warned_not_ready = None

    # -- lazy-lock -----------------------------------------------------------

    def _update_lazy(self, target: _RecenterTarget) -> None:
        now = self._clock()
        if self._lazy_reset_pending or self._lazy_reference is None:
            self._lazy_reference = target
            self._lazy_reset_pending = False
            self._lazy_armed_since = None
            return
        if self._transitioning:
            self._step_transition(now)
            return

        ref = self._lazy_reference
        angle_delta = max(
            _yaw_delta(ref.head_yaw, target.head_yaw),
            _yaw_delta(ref.cam_yaw, target.cam_yaw),
        )
        translation_delta = max(
            _translation_delta(ref.head_yaw, target.head_yaw),
            _translation_delta(ref.cam_yaw, target.cam_yaw),
        )
        angle_hit = angle_delta > math.radians(max(0.0, self._config.lazy_angle_deg))
        trans_thresh = self._config.lazy_translation_m
        trans_hit = trans_thresh > 0.0 and translation_delta > trans_thresh

        if angle_hit or trans_hit:
            if self._lazy_armed_since is None:
                self._lazy_armed_since = now
            elif now - self._lazy_armed_since >= self._config.lazy_delay_s:
                self._start_transition(target, now)
        else:
            self._lazy_armed_since = None

    def _start_transition(self, target: _RecenterTarget, now: float) -> None:
        if not (self._config.lazy_transition_s > 0.0):
            self._apply_target(target)
            return
        # Blend from the seat on display, so the first step moves nothing.
        self._transition_from_anchor = self._T_map_from_view.copy()
        self._transition_to = target
        self._transition_start_time = now
        self._transitioning = True
        self._lazy_armed_since = None
        self._step_transition(now)
        log.info("viewpoint: lazy re-anchor transition started")

    def _step_transition(self, now: float) -> None:
        duration = self._config.lazy_transition_s
        linear = (
            (now - self._transition_start_time) / duration if duration > 0.0 else 1.0
        )
        b = self._transition_to
        if linear < 1.0:
            # One turn from where the view sits to the target's seat. Two
            # gravity seats differ by a turn about the map's vertical, so
            # that latch stays upright; the 6dof latch keeps its tilt.
            self._T_map_from_view = _interpolate_pose(
                self._transition_from_anchor, b.anchor(), _smoothstep01(linear)
            )
        else:
            # A completed re-anchor is one re-seat like a recenter's, so
            # the drift rule measures from it too.
            self._apply_target(b)
