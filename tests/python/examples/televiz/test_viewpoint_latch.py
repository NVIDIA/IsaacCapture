# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""viewpoint.latch gravity|6dof — the gravity-subgroup marriage.

Invariant under test: in gravity mode (the default) every bridge and
latch keeps T_map_from_view inside FLIP @ RotY @ Trans — XR up maps
EXACTLY onto map up (map -Y), whatever the head/camera attitudes.
6dof restores the pixel-exact full-attitude latch."""

import logging
import math

import numpy as np
import pytest

from isaaccapture_examples.televiz.pipeline.actions import Action, ActionStream
from isaaccapture_examples.televiz.pipeline.config import (
    ConfigError,
    ViewpointConfig,
)
from isaaccapture_examples.televiz.pipeline.messages import PoseFlags
from isaaccapture_examples.televiz.render.viewpoint import Viewpoint, request_recenter

IPD_HALF_M = 0.032
_XR_UP = np.array([0.0, 1.0, 0.0])
_MAP_UP = np.array([0.0, -1.0, 0.0])  # shared map convention: y-down


def _rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _eyes(yaw=0.0, pitch=0.0, y=1.5):
    R = _roty(yaw) @ _rotx(pitch)
    out = []
    for dx in (-IPD_HALF_M, +IPD_HALF_M):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.array([0.3, y, -0.2]) + R @ np.array([dx, 0.0, 0.0])
        out.append(T)
    return out


def _cam(yaw=0.0, pitch=0.0):
    T = np.eye(4)
    T[:3, :3] = _roty(yaw) @ _rotx(pitch)
    T[:3, 3] = (0.1, 0.05, 0.4)
    return T


def _vertical_err_deg(vp):
    """Angle between (marriage-mapped XR up) and map up."""
    R = vp._T_map_from_view[:3, :3]
    v = R @ _XR_UP
    cos = float(np.clip(v @ _MAP_UP / np.linalg.norm(v), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def _latch(vp, eyes, cam, flags=PoseFlags.TRACKING_OK):
    request_recenter()
    vp.update(eyes, T_map_from_cam=cam, pose_flags=flags)


TILTED = dict(yaw=math.radians(25.0), pitch=math.radians(18.0))
CERT = PoseFlags.TRACKING_OK | PoseFlags.GRAVITY_ALIGNED


def test_default_gravity_latch_preserves_vertical_exactly():
    vp = Viewpoint(ViewpointConfig())
    eyes = _eyes(**TILTED)
    _latch(vp, eyes, _cam(yaw=0.4, pitch=-0.2), CERT)
    assert _vertical_err_deg(vp) < 1e-9, "gravity latch tilted the world"


def test_6dof_latch_is_pixel_exact_and_tilts():
    """latch: 6dof — compose(head)==cam exactly; the attitude difference
    goes into the world's vertical (by design)."""
    vp = Viewpoint(ViewpointConfig(latch="6dof"))
    eyes = _eyes(**TILTED)
    cam = _cam(yaw=0.4, pitch=-0.2)
    _latch(vp, eyes, cam, CERT)
    assert np.allclose(vp.compose(eyes[0]), cam, atol=1e-9)
    assert _vertical_err_deg(vp) > 1.0


def test_gravity_bridge_ignores_head_tilt():
    """The initial frame bridge also stays in the subgroup."""
    vp = Viewpoint(ViewpointConfig(recenter_on_first_pose=False))
    vp.update(_eyes(**TILTED))  # bridge fires (no camera yet)
    assert _vertical_err_deg(vp) < 1e-9, "bridge tilted the world by head attitude"


def test_gravity_latch_keeps_heading_and_position():
    """Gravity mode still seats yaw+position: the composed anchor-eye pose
    matches the camera in heading and position (only attitude decoupled)."""
    vp = Viewpoint(ViewpointConfig())
    eyes = _eyes(**TILTED)
    cam = _cam(yaw=0.9, pitch=-0.25)
    _latch(vp, eyes, cam, CERT)
    composed = vp.compose(eyes[0])
    assert np.allclose(composed[:3, 3], cam[:3, 3], atol=1e-9), "position lost"
    fwd_c = composed[:3, :3] @ np.array([0.0, 0.0, 1.0])
    fwd_t = cam[:3, :3] @ np.array([0.0, 0.0, 1.0])
    for f in (fwd_c, fwd_t):
        f[1] = 0.0
    cos = float(
        np.clip(fwd_c @ fwd_t / (np.linalg.norm(fwd_c) * np.linalg.norm(fwd_t)), -1, 1)
    )
    assert math.degrees(math.acos(cos)) < 1e-6, "heading lost"


def test_uncertified_gravity_warns_once(caplog):
    """Gravity latch on an uncertified map (no IMU alignment): a single
    warn-once names the level-start assumption; the latch still runs."""
    vp = Viewpoint(ViewpointConfig())
    eyes = _eyes()
    with caplog.at_level(
        logging.WARNING, logger="isaaccapture.televiz.render.viewpoint"
    ):
        _latch(vp, eyes, _cam(), PoseFlags.TRACKING_OK)  # uncertified
        _latch(vp, eyes, _cam(), PoseFlags.TRACKING_OK)  # no second warn
    warns = [r for r in caplog.records if "does not certify" in r.getMessage()]
    assert len(warns) == 1
    with caplog.at_level(
        logging.WARNING, logger="isaaccapture.televiz.render.viewpoint"
    ):
        caplog.clear()
        vp2 = Viewpoint(ViewpointConfig())
        _latch(vp2, _eyes(), _cam(), CERT)  # certified: silent
    assert not [r for r in caplog.records if "certify" in r.getMessage()]


def test_latch_value_validation():
    import pytest

    with pytest.raises(ConfigError):
        ViewpointConfig(latch="full")  # retired value must fail loudly


# -- samples without a tracked pose, and a tracker that starts over -------------


def _looks_deg(direction) -> float:
    """Which way a direction in the XR world points over the ground."""
    return math.degrees(math.atan2(direction[0], -direction[2]))


def _camera_looks_deg(vp, cam) -> float:
    return _looks_deg(vp.content_pose_xr(cam)[:3, :3] @ np.array([0.0, 0.0, 1.0]))


def _head_looks_deg(eyes) -> float:
    return _looks_deg(eyes[0][:3, :3] @ np.array([0.0, 0.0, -1.0]))


def test_a_sample_without_a_tracked_pose_does_not_seat_the_picture(caplog):
    """A sample without TRACKING_OK repeats an earlier pose. Before the
    first tracked one that is no pose of the camera's at all."""
    vp = Viewpoint(ViewpointConfig(), actions=ActionStream())
    eyes, start = _eyes(yaw=0.5), _cam()
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz"):
        vp.update(eyes, start, PoseFlags.NONE, 0)
        bridged = vp.anchor_epoch
        vp.update(eyes, start, PoseFlags.NONE, 0)
        assert vp.anchor_epoch == bridged
        assert "first tracked pose" not in caplog.text
        tracked = _cam(yaw=-0.3)
        vp.update(eyes, tracked, CERT, 0)
    assert vp.anchor_epoch == bridged + 1
    assert _camera_looks_deg(vp, tracked) == pytest.approx(_head_looks_deg(eyes))
    assert "first tracked pose" in caplog.text


def test_a_sample_without_a_tracked_pose_says_nothing_of_the_vertical(caplog):
    vp = Viewpoint(ViewpointConfig(), actions=ActionStream())
    with caplog.at_level(logging.WARNING, logger="isaaccapture.televiz"):
        vp.update(_eyes(), _cam(), PoseFlags.NONE, 0)
        assert "does not certify" not in caplog.text
        vp.update(_eyes(), _cam(), PoseFlags.TRACKING_OK, 0)
    assert "does not certify" in caplog.text


ASKED = CERT | PoseFlags.RECENTERED  # a pose of a map the recenter asked for


def test_the_new_map_the_operator_s_recenter_asked_for_is_seated_again():
    """The recenter starts the tracker over, and the new map's origin is
    where the camera was then: its first pose is seated like the first.
    The tracker can take long over it, with a covered lens or a camera that
    moves while the up direction is measured."""
    actions, now = ActionStream(), [0.0]
    vp = Viewpoint(
        ViewpointConfig(recenter_on_first_pose=False),
        actions=actions,
        clock=lambda: now[0],
    )
    eyes, old = _eyes(yaw=0.4), _cam(yaw=0.7)
    vp.update(eyes, old, CERT, 0)
    actions.post(Action.RECENTER, "controller")
    vp.update(eyes, old, CERT, 0)  # at once, in the old map
    assert _camera_looks_deg(vp, old) == pytest.approx(_head_looks_deg(eyes))
    for _ in range(3):
        now[0] += 60.0
        vp.update(eyes, old, PoseFlags.NONE, 0)  # held while it starts over
    seated = vp.anchor_epoch
    new = _cam()
    vp.update(eyes, new, ASKED, 1)
    assert vp.anchor_epoch == seated + 1
    assert _camera_looks_deg(vp, new) == pytest.approx(_head_looks_deg(eyes))
    vp.update(eyes, new, ASKED, 1)
    assert vp.anchor_epoch == seated + 1  # once


def test_a_recenter_read_after_its_new_map_is_shown_asks_for_no_other_map():
    """The tracker reads the recenter on its own thread and can have the
    new map on display before the view reads the same press."""
    actions = ActionStream()
    vp = Viewpoint(ViewpointConfig(recenter_on_first_pose=False), actions=actions)
    eyes = _eyes()
    vp.update(eyes, _cam(yaw=0.7), CERT, 0)
    actions.post(Action.RECENTER, "controller")
    # Not read yet: update() takes the image's pose before the actions.
    new = _cam()
    vp.update(eyes, new, ASKED, 1)
    vp.update(eyes, new, ASKED, 1)
    seated = vp.anchor_epoch
    vp.update(eyes, _cam(yaw=0.3), CERT, 2)  # a recording that started over
    assert vp.anchor_epoch == seated


@pytest.mark.parametrize("on_first_pose, seats", [(True, 0), (False, 0)])
def test_a_new_map_nobody_asked_for_leaves_the_picture_where_it_is(
    on_first_pose, seats
):
    """A recording that started over."""
    vp = Viewpoint(
        ViewpointConfig(recenter_on_first_pose=on_first_pose), actions=ActionStream()
    )
    eyes = _eyes()
    vp.update(eyes, _cam(yaw=0.7), CERT, 0)
    seated = vp.anchor_epoch
    vp.update(eyes, _cam(), CERT, 1)
    assert vp.anchor_epoch == seated + seats
