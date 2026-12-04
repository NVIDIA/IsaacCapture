# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Viewpoint policies, tested without a display session or a headset."""

import math

import numpy as np
import pytest

from isaaccapture_examples.televiz.pipeline.config import ViewpointConfig
from isaaccapture_examples.televiz.pipeline.mailbox import Mailbox
from isaaccapture_examples.televiz.pipeline.messages import PoseSample
from isaaccapture_examples.televiz.render.recenter import COORDINATOR, RecenterSource
from isaaccapture_examples.televiz.render.viewpoint import (
    AUTO_RECENTER_DEBOUNCE_FRAMES,
    FLIP,
    Viewpoint,
    _interpolate_pose,
    is_recenter_jump,
    request_recenter,
)


def _eye(x=0.0, y=1.5, z=0.0):
    # y=1.5, NOT 1.6: a {0,1.6,0} identity head is the runtime's pre-connect
    # default pose, which the validity guard deliberately refuses to latch.
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def _eyes(x0=0.0, y=1.5, z=0.0, yaw_deg=0.0):
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    out = []
    for dx in (-0.032, +0.032):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.array([x0, y, z]) + R @ np.array([dx, 0.0, 0.0])
        out.append(T)
    return out


def _recentered_anchor(baseline_m, config=None):
    """Anchor T_map_from_view after a recenter with the given live-frame
    baseline (camera at map origin, identity orientation)."""
    vp = Viewpoint(config)
    vp.update(_eyes(), T_map_from_cam=np.eye(4))
    vp.set_baseline_m(baseline_m)
    vp.request_recenter()
    vp.update(_eyes(), T_map_from_cam=np.eye(4))
    return np.linalg.inv(vp.T_view_from_map)


def test_recenter_rig_shift_uses_live_frame_baseline():
    """The camera-side shift comes from the frames' calibrated baseline
    (set_baseline_m): half of it along the camera's optical +x for
    anchor_eye="midpoint"."""
    b = 0.0693108
    cfg = ViewpointConfig(anchor_eye="midpoint")
    delta = _recentered_anchor(b, cfg)[:3, 3] - _recentered_anchor(0.0, cfg)[:3, 3]
    np.testing.assert_allclose(delta, [0.5 * b, 0.0, 0.0], atol=1e-12)


def test_default_left_anchor_recenter_applies_zero_shift():
    """Default config (anchor_eye="left"): the pose sources publish the left
    camera, so the anchor eye seats exactly AT the capture camera — the
    baseline must contribute zero camera-side shift."""
    b = 0.0693108
    delta = _recentered_anchor(b)[:3, 3] - _recentered_anchor(0.0)[:3, 3]
    np.testing.assert_allclose(delta, [0.0, 0.0, 0.0], atol=1e-12)


def test_baseline_updates_take_effect_on_next_recenter():
    vp = Viewpoint(ViewpointConfig(anchor_eye="midpoint"))
    vp.update(_eyes(), T_map_from_cam=np.eye(4))
    vp.set_baseline_m(0.06)
    vp.request_recenter()
    vp.update(_eyes(), T_map_from_cam=np.eye(4))
    first = np.linalg.inv(vp.T_view_from_map)[:3, 3].copy()
    vp.set_baseline_m(0.08)  # e.g. a different rig after a source restart
    vp.request_recenter()
    vp.update(_eyes(), T_map_from_cam=np.eye(4))
    second = np.linalg.inv(vp.T_view_from_map)[:3, 3]
    np.testing.assert_allclose(second - first, [0.01, 0.0, 0.0], atol=1e-12)


def test_left_eye_rest_after_recenter_sits_at_capture_camera():
    """Right after a recenter, with the default anchor_eye="left", the
    composed left eye sits exactly at the capture camera: that eye sees
    the camera's image with no parallax."""
    cam = np.eye(4)
    cam[:3, 3] = (1.0, 0.2, -3.0)
    b = 0.0693108
    for yaw in (0.0, 30.0):
        eyes = _eyes(x0=0.4, y=1.6, z=0.5, yaw_deg=yaw)
        vp = Viewpoint()
        vp.update(eyes, T_map_from_cam=cam)
        vp.set_baseline_m(b)
        vp.request_recenter()
        vp.update(eyes, T_map_from_cam=cam)
        composed = vp.compose(eyes[0])  # LEFT eye, navigator at rest
        np.testing.assert_allclose(composed[:3, 3], cam[:3, 3], atol=1e-12)


def _camera_and_anchor_eye(share):
    """A camera pose away from the map's origin, and the head's anchor eye:
    ``share`` of the way from the left eye to the right."""
    cam = np.eye(4)
    cam[:3, 3] = (1.0, 0.2, -3.0)
    left, right = _eyes()
    return cam, (1.0 - share) * left + share * right


@pytest.mark.parametrize("anchor_eye, share", [("midpoint", 0.5), ("right", 1.0)])
def test_first_pose_recenter_waits_for_the_baseline_of_a_shifted_anchor_eye(
    anchor_eye, share
):
    """The pose mailbox can hold a pose before the view stage has adopted
    a frame, which is what sets the baseline. The recenter onto the first
    pose then waits, so the anchor eye is seated at its own camera."""
    b = 0.075
    cam, anchor = _camera_and_anchor_eye(share)
    poses = Mailbox("pose")
    poses.publish(PoseSample(timestamp_ns=1, seq=0, T_map_from_cam=cam))
    vp = Viewpoint(ViewpointConfig(anchor_eye=anchor_eye), pose_in=poses)
    vp.update(_eyes())
    assert vp.anchor_epoch == 1  # the frame bridge only
    vp.set_baseline_m(b)
    vp.update(_eyes(), T_map_from_cam=cam)  # as the stage does with its frame
    assert vp.anchor_epoch == 2
    np.testing.assert_allclose(
        vp.compose(anchor)[:3, 3], cam[:3, 3] + [share * b, 0.0, 0.0], atol=1e-12
    )


def test_the_first_pose_recenter_is_onto_the_pose_of_the_image_on_display():
    """Until a frame is adopted the camera's pose is the mailbox's newest,
    which can be of an image that is not shown yet."""
    early, left = _camera_and_anchor_eye(0.0)
    shown = early.copy()
    shown[:3, 3] += [0.3, 0.0, 0.0]  # the camera moved on in between
    poses = Mailbox("pose")
    poses.publish(PoseSample(timestamp_ns=1, seq=0, T_map_from_cam=early))
    vp = Viewpoint(pose_in=poses)
    vp.update(_eyes())
    assert vp.anchor_epoch == 1  # the frame bridge only
    vp.update(_eyes(), T_map_from_cam=shown)
    assert vp.anchor_epoch == 2
    np.testing.assert_allclose(vp.compose(left)[:3, 3], shown[:3, 3], atol=1e-12)


def test_first_pose_recenter_of_the_left_anchor_eye_needs_no_baseline():
    cam, left = _camera_and_anchor_eye(0.0)
    vp = Viewpoint()
    vp.update(_eyes(), T_map_from_cam=cam)
    assert vp.anchor_epoch == 2  # the frame bridge, then the recenter
    np.testing.assert_allclose(vp.compose(left)[:3, 3], cam[:3, 3], atol=1e-12)


def test_a_baseline_of_zero_is_a_baseline():
    vp = Viewpoint(ViewpointConfig(anchor_eye="midpoint"))
    vp.set_baseline_m(0.0)
    vp.update(_eyes(), T_map_from_cam=np.eye(4))
    assert vp.anchor_epoch == 2


def test_a_recenter_before_the_baseline_does_not_use_up_the_first_pose_recenter():
    """Another recenter while the baseline is unknown seats the view
    without the shift. The recenter onto the first pose still follows."""
    b = 0.075
    cam, midpoint = _camera_and_anchor_eye(0.5)
    vp = Viewpoint(ViewpointConfig(anchor_eye="midpoint"))
    vp.update(_eyes(), T_map_from_cam=cam)
    vp.request_recenter()
    vp.update(_eyes(), T_map_from_cam=cam)
    assert vp.anchor_epoch == 2  # the frame bridge and that recenter
    np.testing.assert_allclose(vp.compose(midpoint)[:3, 3], cam[:3, 3], atol=1e-12)
    vp.set_baseline_m(b)
    vp.update(_eyes(), T_map_from_cam=cam)
    assert vp.anchor_epoch == 3
    np.testing.assert_allclose(
        vp.compose(midpoint)[:3, 3], cam[:3, 3] + [0.5 * b, 0.0, 0.0], atol=1e-12
    )


def test_bridge_seats_geometric_anchor_eye_not_view_order():
    """Startup bridge (cc_c_main_audit follow-up): with the runtime's view
    order SWAPPED (eye 0 = geometric RIGHT), the bridge must still seat
    the geometric LEFT eye (default anchor_eye) at the capture camera —
    view order is never trusted (select_anchor_eye contract)."""
    left, right = _eyes()
    vp = Viewpoint()
    vp.update([right, left], T_map_from_cam=np.eye(4))
    composed = vp.compose(left)
    np.testing.assert_allclose(composed[:3, 3], [0.0, 0.0, 0.0], atol=1e-12)


# -- item 5: recenter latch completion ---------------------------------------


def test_preconnect_default_pose_is_never_latched():
    """{0,1.6,0} identity (the runtime's pre-connect default) and
    zero-separation eyes must defer the first-frame bridge."""
    # first-pose auto-recenter off: this test observes the bridge value.
    vp = Viewpoint(ViewpointConfig(recenter_on_first_pose=False))
    default_eyes = _eyes(y=1.6)  # midpoint exactly {0,1.6,0}, identity
    vp.update(default_eyes, T_map_from_cam=np.eye(4))
    np.testing.assert_array_equal(np.linalg.inv(vp.T_view_from_map), FLIP)

    coincident = [_eye(x=0.01, y=1.5), _eye(x=0.01, y=1.5)]
    vp.update(coincident, T_map_from_cam=np.eye(4))
    np.testing.assert_array_equal(np.linalg.inv(vp.T_view_from_map), FLIP)

    # A genuinely tracked head then latches normally.
    vp.update(_eyes(), T_map_from_cam=np.eye(4))
    expected = FLIP @ np.linalg.inv(_eyes()[0])
    np.testing.assert_allclose(np.linalg.inv(vp.T_view_from_map), expected)


def test_shared_trigger_reaches_every_viewpoint_once():
    """One shared raise (a headset jump, say) re-latches every consumer
    exactly once — and is NOT consumed twice by either."""
    a, b = Viewpoint(), Viewpoint()
    for vp in (a, b):
        vp.update(_eyes(), T_map_from_cam=np.eye(4))
    cam2 = np.eye(4)
    cam2[:3, 3] = (0.5, 0.0, 0.0)
    request_recenter()  # the shared raiser (what the automatic recenters call)
    for vp in (a, b):
        vp.update(_eyes(), T_map_from_cam=cam2)
    anchors = [np.linalg.inv(vp.T_view_from_map).copy() for vp in (a, b)]
    # Both re-latched onto cam2: anchor translation = cam_x - head_x, where
    # the head anchor is the left eye (default anchor_eye) at x = -0.032.
    for T in anchors:
        assert abs(T[0, 3] - (0.5 + 0.032)) < 1e-9
    # No further raise: a later camera move must NOT re-latch.
    cam3 = np.eye(4)
    cam3[:3, 3] = (2.0, 0.0, 0.0)
    for vp, before in zip((a, b), anchors):
        vp.update(_eyes(), T_map_from_cam=cam3)
        np.testing.assert_array_equal(np.linalg.inv(vp.T_view_from_map), before)


def test_new_viewpoint_ignores_past_raises():
    request_recenter()
    # first-pose auto-recenter off: this test observes the bridge value.
    vp = Viewpoint(ViewpointConfig(recenter_on_first_pose=False))
    vp.update(_eyes(), T_map_from_cam=np.eye(4))
    bridge = FLIP @ np.linalg.inv(_eyes()[0])
    np.testing.assert_allclose(np.linalg.inv(vp.T_view_from_map), bridge)


def test_native_jump_rule_velocity_normalized():
    # Vigorous human head snap: 33 deg in 46 ms (~700 dps) must pass.
    assert not is_recenter_jump(0.05, 33.0, 0.046)
    # Genuine client recenter: 90 deg in one 46 ms sample (~1950 dps) fires.
    assert is_recenter_jump(0.0, 90.0, 0.046)
    # 0.3 m in 33 ms (9 m/s) fires on translation.
    assert is_recenter_jump(0.3, 0.0, 0.033)
    # A jump hidden in a long gap dilutes (90 deg over 200 ms = 450 dps).
    assert not is_recenter_jump(0.0, 90.0, 0.2)
    # dt floor: 1 mm noise over 1 us is NOT 1000 m/s.
    assert not is_recenter_jump(0.001, 0.0, 1e-6)
    assert not is_recenter_jump(1.0, 90.0, 0.0)  # non-monotonic time


def test_native_jump_auto_relatches():
    t = [0.0]
    vp = Viewpoint(ViewpointConfig(auto_relatch=True), clock=lambda: t[0])
    cam = np.eye(4)
    cam[:3, 3] = (0.7, 0.0, 0.0)
    vp.update(_eyes(), T_map_from_cam=cam)
    t[0] += 0.033
    vp.update(_eyes(), T_map_from_cam=cam)
    before = np.linalg.inv(vp.T_view_from_map).copy()
    # Client recenter: the head teleports 1.0 m in one 33 ms sample.
    t[0] += 0.033
    vp.update(_eyes(x0=1.0), T_map_from_cam=cam)
    after = np.linalg.inv(vp.T_view_from_map)
    assert not np.allclose(after, before)  # re-latched onto the new origin
    # anchor translation = cam_x - head_x (head anchor = left eye).
    assert abs(after[0, 3] - (0.7 - (1.0 - 0.032))) < 1e-9


def test_a_jump_of_the_headset_s_origin_is_left_alone_unless_asked_for():
    """A pose stream that catches up after a stall looks the same."""
    t = [0.0]
    vp = Viewpoint(clock=lambda: t[0])
    cam = np.eye(4)
    vp.update(_eyes(), T_map_from_cam=cam)
    t[0] += 0.033
    vp.update(_eyes(), T_map_from_cam=cam)
    before = np.linalg.inv(vp.T_view_from_map).copy()
    jumps = COORDINATOR._counts[RecenterSource.CLIENT_JUMP]
    t[0] += 0.033
    vp.update(_eyes(x0=1.0), T_map_from_cam=cam)
    np.testing.assert_array_equal(np.linalg.inv(vp.T_view_from_map), before)
    assert COORDINATOR._counts[RecenterSource.CLIENT_JUMP] == jumps


def test_ordinary_head_motion_does_not_relatch():
    t = [0.0]
    vp = Viewpoint(ViewpointConfig(auto_relatch=True), clock=lambda: t[0])
    cam = np.eye(4)
    vp.update(_eyes(), T_map_from_cam=cam)
    bridge = np.linalg.inv(vp.T_view_from_map).copy()
    for i in range(1, 30):
        t[0] += 0.033
        vp.update(_eyes(x0=0.02 * i, yaw_deg=1.0 * i), T_map_from_cam=cam)
    np.testing.assert_array_equal(np.linalg.inv(vp.T_view_from_map), bridge)


def test_drift_auto_recenter_debounced():
    t = [0.0]
    vp = Viewpoint(ViewpointConfig(auto_recenter_threshold_m=0.5), clock=lambda: t[0])
    cam = np.eye(4)
    vp.update(_eyes(), T_map_from_cam=cam)
    vp.request_recenter()
    vp.update(_eyes(), T_map_from_cam=cam)  # latch: head anchor recorded
    latched = np.linalg.inv(vp.T_view_from_map).copy()
    # Slow drift past the threshold: no re-latch until 10 consecutive frames.
    for i in range(9):
        t[0] += 0.5  # slow (1.2 m/s < jump rule) — not a native jump
        vp.update(_eyes(x0=0.6 + 0.01 * i), T_map_from_cam=cam)
        np.testing.assert_array_equal(np.linalg.inv(vp.T_view_from_map), latched)
    t[0] += 0.5
    vp.update(_eyes(x0=0.7), T_map_from_cam=cam)  # 10th frame: re-latch
    assert not np.allclose(np.linalg.inv(vp.T_view_from_map), latched)


def test_drift_is_measured_from_the_first_seat_when_no_pose_recenters():
    """Without the recenter onto the first pose, the frame bridge is the
    seat the head walks away from."""
    t = [0.0]
    config = ViewpointConfig(
        recenter_on_first_pose=False, auto_recenter_threshold_m=0.5
    )
    vp = Viewpoint(config, clock=lambda: t[0])
    cam = np.eye(4)
    vp.update(_eyes(), T_map_from_cam=cam)
    epoch = vp.anchor_epoch
    drift_recenters = COORDINATOR._counts[RecenterSource.DRIFT]
    for _ in range(2 * AUTO_RECENTER_DEBOUNCE_FRAMES):
        t[0] += 0.5  # a walk, not a jump of the headset's own origin
        vp.update(_eyes(x0=0.7), T_map_from_cam=cam)
    assert COORDINATOR._counts[RecenterSource.DRIFT] == drift_recenters + 1
    assert vp.anchor_epoch == epoch + 1


def test_drift_is_measured_from_a_completed_lazy_reanchor():
    """The head walks off in two steps, each under the drift threshold and
    past the lazy one, and the lazy-lock re-anchors after each. It then
    sits at its anchor, so the drift rule has nothing to recenter."""
    t = [0.0]
    config = ViewpointConfig(
        auto_recenter_threshold_m=0.5,
        lazy_enabled=True,
        lazy_translation_m=0.1,
        lazy_delay_s=0.3,
        lazy_transition_s=0.5,
    )
    vp = Viewpoint(config, clock=lambda: t[0])
    cam = np.eye(4)
    vp.update(_eyes(), T_map_from_cam=cam)  # latched: drift is measured from here
    epoch = vp.anchor_epoch
    drift_recenters = COORDINATOR._counts[RecenterSource.DRIFT]
    for x0 in (0.3, 0.6):
        for _ in range(3):  # past the lazy threshold, the re-anchor's start, its end
            t[0] += 0.5
            vp.update(_eyes(x0=x0), T_map_from_cam=cam)
    assert vp.anchor_epoch == epoch + 2
    for _ in range(2 * AUTO_RECENTER_DEBOUNCE_FRAMES):
        t[0] += 0.5
        vp.update(_eyes(x0=0.6), T_map_from_cam=cam)
    assert COORDINATOR._counts[RecenterSource.DRIFT] == drift_recenters
    assert vp.anchor_epoch == epoch + 2


def test_a_pose_blend_turns_about_one_axis_also_through_half_a_turn():
    """Twice the halfway rotation is the whole one, and the position goes
    straight."""
    axis = np.array([1.0, 2.0, -2.0]) / 3.0
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    start = np.eye(4)
    start[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    start[:3, 3] = (1.0, 0.0, -1.0)
    for angle in (0.0, 1e-13, 0.7, 3.0, math.pi - 1e-8, math.pi):
        end = np.eye(4)
        turn = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
        end[:3, :3] = start[:3, :3] @ turn
        end[:3, 3] = (3.0, 2.0, 1.0)
        np.testing.assert_allclose(
            _interpolate_pose(start, end, 0.0), start, atol=1e-12
        )
        np.testing.assert_allclose(_interpolate_pose(start, end, 1.0), end, atol=1e-7)
        half = _interpolate_pose(start, end, 0.5)
        part = start[:3, :3].T @ half[:3, :3]
        np.testing.assert_allclose(part @ part, turn, atol=1e-7, err_msg=str(angle))
        np.testing.assert_allclose(half[:3, 3], (2.0, 1.0, 0.0))


def test_a_pose_blend_of_two_gravity_seats_keeps_the_vertical():
    """The seats the gravity latch gives, the frame bridge and a recenter,
    differ by a turn about the map's vertical, so a blend of two carries
    the headset's up onto the map's up all the way. Also near half a turn,
    where the blend finds its axis another way."""
    rng = np.random.default_rng(5)
    up = np.array([0.0, -1.0, 0.0])

    def seat(recentered):
        vp = Viewpoint(ViewpointConfig(recenter_on_first_pose=recentered))
        cam = np.eye(4)
        cam[:3, :3] = _eyes(yaw_deg=rng.uniform(-180.0, 180.0))[0][:3, :3]
        cam[:3, 3] = rng.uniform(-2.0, 2.0, 3)
        vp.update(_eyes(*rng.uniform(-2.0, 2.0, 3), rng.uniform(-180.0, 180.0)), cam)
        return np.linalg.inv(vp.T_view_from_map)

    def turned(seat, angle):
        out = seat.copy()
        out[:3, :3] = seat[:3, :3] @ _eyes(yaw_deg=math.degrees(angle))[0][:3, :3]
        return out

    pairs = [
        (seat(a), seat(b))
        for _ in range(25)
        for a in (False, True)
        for b in (False, True)
    ]
    near_half_a_turn = [math.pi - d for d in (0.0, 1e-9, 9e-7, 1.1e-6, 1e-4)]
    pairs += [(a, turned(a, angle)) for a, _ in pairs[:4] for angle in near_half_a_turn]
    for a, b in pairs:
        for t in (0.0, 0.1, 0.5, 0.9, 1.0):
            R = _interpolate_pose(a, b, t)[:3, :3]
            assert np.abs(R[:, 1] - up).max() < 1e-12
            assert np.abs(R[1, :] - up).max() < 1e-12
