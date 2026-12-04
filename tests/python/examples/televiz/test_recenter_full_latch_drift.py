# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Manual recenter vs accumulated vision-pose drift, full-rotation latch.

A synthetic rig: a camera on a yaw/roll/pitch neck, an odometry pose with
no gravity reference, and drift that accumulates on every rotation axis.
The operator flow is the real one: drift builds up, the operator
hits recenter (the module-level request_recenter()), the view must
re-align.

With ``viewpoint.latch: 6dof`` one recenter drives the error to zero on
every axis, roll included. The metric is the full relative transform
``inv(capture camera) @ composed(anchor eye)``: its rotation angle and its
translation, not only the angle between the two forward vectors. The
default gravity latch heals the heading and leaves pitch and roll as they
are, by design: they are the camera's physical attitude.
"""

import math

import numpy as np
import pytest

from isaaccapture_examples.televiz.pipeline.config import ViewpointConfig
from isaaccapture_examples.televiz.render.viewpoint import Viewpoint, request_recenter

_FWD_OPTICAL = np.array([0.0, 0.0, 1.0])  # an optical camera looks along +Z

IPD_HALF_M = 0.032
BASELINE_M = 0.06


def _rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _eyes(yaw=0.0, pitch=0.0, y=1.5):
    """Tracked stereo head (XR world frame, x-right y-up z-back). y=1.5,
    NOT 1.6 — the {0,1.6,0} identity default is refused by the validity
    guard (same convention as test_viewpoint)."""
    R = _roty(yaw) @ _rotx(pitch)
    out = []
    for dx in (-IPD_HALF_M, +IPD_HALF_M):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.array([0.0, y, 0.0]) + R @ np.array([dx, 0.0, 0.0])
        out.append(T)
    return out


def _cam(yaw=0.0, pitch=0.0, roll=0.0, pos=(0.0, 0.0, 0.0)):
    """Left-camera optical T_map_from_cam, rotated about the map axes in
    the neck's joint order (yaw about vertical, then roll, then pitch)."""
    T = np.eye(4)
    T[:3, :3] = _roty(yaw) @ _rotz(roll) @ _rotx(pitch)
    T[:3, 3] = pos
    return T


def _rel(vp, head_eye_T, cam_T):
    """inv(capture camera) @ composed(anchor eye). Identity means the
    anchor eye sees exactly the camera's image."""
    return np.linalg.inv(cam_T) @ vp.compose(head_eye_T)


def _rot_err_deg(rel):
    tr = float(np.trace(rel[:3, :3]))
    return math.degrees(math.acos(min(1.0, max(-1.0, (tr - 1.0) / 2.0))))


def _fwd_err_deg(vp, head_eye_T, cam_T):
    """The angle between the two optical forward vectors. It cannot see
    roll, so only the gravity-latch pitch test uses it."""
    composed = vp.compose(head_eye_T)
    v = composed[:3, :3] @ _FWD_OPTICAL
    c = cam_T[:3, :3] @ _FWD_OPTICAL
    return math.degrees(math.acos(float(np.clip(v @ c, -1.0, 1.0))))


def _drifted_rig(config=None, drift_yaw=0.0, drift_pitch=0.0, drift_roll=0.0):
    """Bridge a Viewpoint on an aligned rig, then accumulate vision-pose
    drift (the camera's SLAM pose walks away while the head is at rest).
    The injected clock advances 0.5 s per frame so ordinary test motion
    never trips the native client-recenter jump detector. Returns
    (vp, eyes, cam, clock)."""
    t = [0.0]

    def clock():
        return t[0]

    def tick():
        t[0] += 0.5

    clock.tick = tick
    vp = Viewpoint(config or ViewpointConfig(), clock=clock)
    eyes = _eyes()
    vp.update(eyes, T_map_from_cam=_cam())
    vp.set_baseline_m(BASELINE_M)
    steps = 5
    for i in range(1, steps + 1):
        f = i / steps
        cam = _cam(yaw=f * drift_yaw, pitch=f * drift_pitch, roll=f * drift_roll)
        tick()
        vp.update(eyes, T_map_from_cam=cam)
    return vp, eyes, cam, clock


def _recenter(vp, eyes, cam, clock):
    request_recenter()  # the shared raiser (an operator's recenter latches the same way)
    clock.tick()
    vp.update(eyes, T_map_from_cam=cam)


DRIFTS = [
    dict(drift_yaw=math.radians(20.0)),
    dict(drift_pitch=math.radians(15.0)),
    dict(drift_roll=math.radians(10.0)),  # new capability: roll heals too
    dict(drift_yaw=math.radians(20.0), drift_pitch=math.radians(15.0)),
    dict(
        drift_yaw=math.radians(-35.0),
        drift_pitch=math.radians(12.0),
        drift_roll=math.radians(5.0),
    ),
]


@pytest.mark.parametrize("kw", DRIFTS)
def test_full_latch_recenter_drives_alignment_error_to_zero(kw):
    """latch: 6dof — one manual recenter drives the composed-vs-capture
    error to ~0 for drift on every neck axis, including pure roll."""
    vp, eyes, cam, clock = _drifted_rig(config=ViewpointConfig(latch="6dof"), **kw)
    assert _rot_err_deg(_rel(vp, eyes[0], cam)) > 1.0  # visibly misaligned
    _recenter(vp, eyes, cam, clock)
    rel = _rel(vp, eyes[0], cam)
    # Element-wise, as below: an angle through acos turns one unit in the
    # last place into a microdegree.
    assert np.abs(rel[:3, :3] - np.eye(3)).max() < 1e-9, kw
    np.testing.assert_allclose(rel[:3, 3], 0.0, atol=1e-9)


def test_full_latch_anchor_eye_sits_at_the_capture_pose_at_latch():
    """Right after the recenter the composed anchor (left) eye equals the
    capture camera's pose as a full matrix, rotation and position, so the
    anchor eye sees exactly the camera's image."""
    vp, eyes, cam, clock = _drifted_rig(
        config=ViewpointConfig(latch="6dof"),
        drift_yaw=math.radians(20.0),
        drift_pitch=math.radians(15.0),
        drift_roll=math.radians(7.0),
    )
    _recenter(vp, eyes, cam, clock)
    np.testing.assert_allclose(vp.compose(eyes[0]), cam, atol=1e-9)


def test_gravity_latch_keeps_pitch_residual():
    """Default gravity latch: after combined yaw+pitch attitude drift one
    manual recenter removes the yaw error but the full pitch error
    survives (the latch has no pitch DOF) — measured with the old suite's
    forward-angle metric. On a healthy rig this residual is the camera's
    true attitude, not an error."""
    dp = math.radians(15.0)
    vp, eyes, cam, clock = _drifted_rig(drift_yaw=math.radians(20.0), drift_pitch=dp)
    _recenter(vp, eyes, cam, clock)
    residual = _fwd_err_deg(vp, eyes[0], cam)
    np.testing.assert_allclose(residual, math.degrees(dp), atol=1e-9)


def test_gravity_latch_leaves_roll_residual():
    """The gravity latch is roll-blind too (no roll DOF in the marriage):
    after pure roll attitude drift, recenter leaves the full roll in the
    composed rotation — physically honest rendering of a rolled camera."""
    dr = math.radians(10.0)
    vp, eyes, cam, clock = _drifted_rig(drift_roll=dr)
    _recenter(vp, eyes, cam, clock)
    assert _rot_err_deg(_rel(vp, eyes[0], cam)) > math.degrees(dr) - 1.0


def test_full_latch_alignment_consistent_through_mirrored_motion():
    """'Stays consistent': after the latch, the operator keeps teleoping —
    the head-slaved neck reproduces every head yaw/pitch about the
    CAMERA's own axes (well-calibrated serial neck; no NEW drift). The
    composed view must keep tracking the camera exactly, on the original
    latch (the anchor_epoch pin proves no auto re-latch hid an error)."""
    vp, eyes, cam, clock = _drifted_rig(
        config=ViewpointConfig(latch="6dof"),
        drift_yaw=math.radians(20.0),
        drift_pitch=math.radians(15.0),
        drift_roll=math.radians(5.0),
    )
    _recenter(vp, eyes, cam, clock)
    epoch_after_latch = vp.anchor_epoch
    # XR view axes -> optical axes (the code's _C, rotation block): a
    # head-local rotation mirrors onto the camera as its conjugation.
    C3 = np.diag([1.0, -1.0, -1.0])
    for hy_deg, hp_deg in [(10, 0), (30, -5), (-20, 10), (0, 20), (-45, -10), (0, 0)]:
        hy, hp = math.radians(hy_deg), math.radians(hp_deg)
        eyes_t = _eyes(yaw=hy, pitch=hp)
        R_head = _roty(hy) @ _rotx(hp)
        cam_t = cam.copy()
        cam_t[:3, :3] = cam[:3, :3] @ (C3 @ R_head @ C3)
        clock.tick()
        vp.update(eyes_t, T_map_from_cam=cam_t)
        # Element-wise on the rotation block: the geodesic-angle metric
        # amplifies ~1e-15 element noise to microdegrees through acos.
        err = np.abs(_rel(vp, eyes_t[0], cam_t)[:3, :3] - np.eye(3)).max()
        assert err < 1e-9, (hy_deg, hp_deg, err)
    # The whole sequence rode ONE latch — no auto re-latch masked an error.
    assert vp.anchor_epoch == epoch_after_latch


# -- lazy-lock re-anchors as the latch does -------------------------------------

LAZY = dict(
    lazy_enabled=True, lazy_angle_deg=5.0, lazy_delay_s=0.3, lazy_transition_s=2.0
)


def _seat(vp):
    """T_map_from_view: where the view sits in the map."""
    return np.linalg.inv(vp.T_view_from_map)


def _turn_the_head_and_wait(vp, cam, clock, eyes):
    """The head turns past the lazy angle and stays. Returns the view's seat
    on each frame of the re-anchor: its first step, three more, the last."""
    clock.tick()
    vp.update(eyes, T_map_from_cam=cam)  # past the angle: the delay starts
    seats = []
    for _ in range(5):  # 0.5 s a frame: the transition's steps 0, 1/4 ... 1
        clock.tick()
        vp.update(eyes, T_map_from_cam=cam)
        seats.append(_seat(vp))
    return seats


def test_a_lazy_reanchor_under_the_full_latch_keeps_the_latched_tilt():
    """The camera sits pitched against the head, and the 6dof latch holds
    that. A lazy re-anchor starts where the view is, turns straight to the
    new seat, and ends with the anchor eye on the camera again."""
    vp, eyes, cam, clock = _drifted_rig(
        config=ViewpointConfig(latch="6dof", **LAZY), drift_pitch=math.radians(15.0)
    )
    _recenter(vp, eyes, cam, clock)
    before, epoch = _seat(vp), vp.anchor_epoch
    turned = _eyes(yaw=math.radians(30.0))
    first, _, middle, _, last = _turn_the_head_and_wait(vp, cam, clock, turned)

    np.testing.assert_allclose(first, before, atol=1e-12)  # no jump at the start
    # Halfway along the one rotation from the old seat to the new.
    whole = _rot_err_deg(np.linalg.inv(before) @ last)
    assert whole > 20.0
    assert _rot_err_deg(np.linalg.inv(before) @ middle) == pytest.approx(whole / 2.0)
    assert _rot_err_deg(np.linalg.inv(middle) @ last) == pytest.approx(whole / 2.0)
    np.testing.assert_allclose(middle[:3, 3], (before[:3, 3] + last[:3, 3]) / 2.0)
    # The new seat is the full latch's: the anchor eye sees the camera's image.
    rel = _rel(vp, turned[0], cam)
    assert np.abs(rel[:3, :3] - np.eye(3)).max() < 1e-9
    np.testing.assert_allclose(rel[:3, 3], 0.0, atol=1e-9)
    assert vp.anchor_epoch == epoch + 1


def test_a_lazy_reanchor_under_the_gravity_latch_follows_the_heading_only():
    dp = math.radians(15.0)
    vp, eyes, cam, clock = _drifted_rig(config=ViewpointConfig(**LAZY), drift_pitch=dp)
    _recenter(vp, eyes, cam, clock)
    turned = _eyes(yaw=math.radians(30.0))
    _turn_the_head_and_wait(vp, cam, clock, turned)
    # The camera's pitch against the head stays in the view, as after a recenter.
    np.testing.assert_allclose(
        _fwd_err_deg(vp, turned[0], cam), math.degrees(dp), atol=1e-9
    )


def _tilt(seat):
    """How far a seat is from carrying the headset's up onto the map's up
    (-Y), element-wise: zero for a view that is not tilted."""
    up = np.array([0.0, -1.0, 0.0])
    return max(np.abs(seat[:3, 1] - up).max(), np.abs(seat[1, :3] - up).max())


def _check_gravity_reanchor(before, seats, turned, cam):
    """A re-anchor under the gravity latch starts where the view is, turns
    about the vertical only, is halfway at half time, and ends on the seat
    a recenter gives. Returns the whole turn in degrees."""
    first, _, middle, _, last = seats
    np.testing.assert_allclose(first, before, atol=1e-12)  # no jump at the start
    whole = _rot_err_deg(np.linalg.inv(before) @ last)
    assert _rot_err_deg(np.linalg.inv(before) @ middle) == pytest.approx(whole / 2.0)
    assert _rot_err_deg(np.linalg.inv(middle) @ last) == pytest.approx(whole / 2.0)
    np.testing.assert_allclose(
        middle[:3, 3], (before[:3, 3] + last[:3, 3]) / 2.0, atol=1e-12
    )
    assert max(_tilt(seat) for seat in seats) < 1e-12
    recentered = Viewpoint()  # its first frame recenters onto this head and camera
    recentered.update(turned, T_map_from_cam=cam)
    np.testing.assert_array_equal(last, _seat(recentered))
    return whole


def test_a_gravity_lazy_reanchor_starts_at_the_seat_and_not_at_the_lazy_reference():
    """Lazy-lock is switched on with the head turned away from its latch,
    so the pair it compares against is not the seat on display."""
    vp, eyes, cam, clock = _drifted_rig(
        config=ViewpointConfig(**{**LAZY, "lazy_enabled": False})
    )
    _recenter(vp, eyes, cam, clock)
    aside = _eyes(yaw=math.radians(40.0))
    clock.tick()
    vp.update(aside, T_map_from_cam=cam)
    vp.set_lazy(True)
    clock.tick()
    vp.update(aside, T_map_from_cam=cam)  # lazy-lock's reference is this pose
    before = _seat(vp)
    turned = _eyes(yaw=math.radians(70.0))
    seats = _turn_the_head_and_wait(vp, cam, clock, turned)
    assert _check_gravity_reanchor(before, seats, turned, cam) == pytest.approx(70.0)


def test_a_gravity_lazy_reanchor_from_the_frame_bridge_does_not_jump():
    """Without the recenter onto the first pose the view sits on the frame
    bridge, half a turn from where a recenter seats it for a camera at the
    map's origin."""
    vp, _, cam, clock = _drifted_rig(
        config=ViewpointConfig(recenter_on_first_pose=False, **LAZY)
    )
    before = _seat(vp)
    turned = _eyes(yaw=math.radians(30.0))
    seats = _turn_the_head_and_wait(vp, cam, clock, turned)
    assert _check_gravity_reanchor(before, seats, turned, cam) == pytest.approx(150.0)


def _on_its_side(pose):
    """The pose rolled a quarter turn about its own forward axis: it has
    no heading."""
    out = pose.copy()
    out[:3, :3] = pose[:3, :3] @ _rotz(math.pi / 2.0)
    return out


@pytest.mark.parametrize("lost", ["no eyes", "head on its side", "camera on its side"])
def test_the_lazy_delay_starts_over_after_a_frame_without_a_target(lost):
    """The head turns past the lazy angle and is then lost for longer than
    the delay. Back in view, it waits out the delay again."""
    snap = {**LAZY, "lazy_transition_s": 0.0}  # a re-anchor is one re-seat
    vp, eyes, cam, clock = _drifted_rig(config=ViewpointConfig(**snap))
    _recenter(vp, eyes, cam, clock)
    epoch = vp.anchor_epoch
    turned = _eyes(yaw=math.radians(30.0))
    lost_eyes, lost_cam = {
        "no eyes": ([], cam),
        "head on its side": ([_on_its_side(eye) for eye in turned], cam),
        "camera on its side": (turned, _on_its_side(cam)),
    }[lost]
    clock.tick()
    vp.update(turned, T_map_from_cam=cam)  # past the angle: the delay starts
    clock.tick()
    vp.update(lost_eyes, T_map_from_cam=lost_cam)
    clock.tick()
    vp.update(turned, T_map_from_cam=cam)  # back: the delay starts over
    assert vp.anchor_epoch == epoch
    clock.tick()
    vp.update(turned, T_map_from_cam=cam)
    assert vp.anchor_epoch == epoch + 1


def test_a_lazy_reanchor_under_way_goes_on_without_a_target():
    vp, eyes, cam, clock = _drifted_rig(config=ViewpointConfig(**LAZY))
    _recenter(vp, eyes, cam, clock)
    turned = _eyes(yaw=math.radians(30.0))
    for _ in range(2):  # past the angle, then the re-anchor's first step
        clock.tick()
        vp.update(turned, T_map_from_cam=cam)
    before, epoch = _seat(vp), vp.anchor_epoch
    for _ in range(4):  # the head is lost for the rest of it
        clock.tick()
        vp.update([], T_map_from_cam=cam)
        assert not np.allclose(_seat(vp), before)
    assert vp.anchor_epoch == epoch + 1
    recentered = Viewpoint()  # its first frame recenters onto this head and camera
    recentered.update(turned, T_map_from_cam=cam)
    np.testing.assert_array_equal(_seat(vp), _seat(recentered))
