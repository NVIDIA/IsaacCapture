# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recenter-latch rotation contract (viewpoint.latch gravity|6dof).

An eye sees exactly the camera's image when its composed pose equals the
capture ``T_map_from_cam``. These tests assert on that relative transform.

The scenario is a rig without an IMU, so the map frame is the first camera
pose, tilted by the camera's mount pitch. The robot's head mirrors the
operator's, nod for nod, and the tracker follows the camera. Under that
mirroring, whatever error the latch bakes in persists. The 6dof latch
bakes in none; the gravity latch on a tilted map does, which is why
gravity mode warns when the map's vertical is not certified.
"""

import math

import numpy as np
import pytest

from isaaccapture_examples.televiz.pipeline.config import ViewpointConfig
from isaaccapture_examples.televiz.render.viewpoint import Viewpoint

EPS = 1e-12


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:3, :3] = [[1, 0, 0], [0, c, -s], [0, s, c]]
    return T


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return T


def _eyes(head):
    out = []
    for dx in (-0.032, +0.032):
        T = head.copy()
        T[:3, 3] = head[:3, 3] + head[:3, :3] @ np.array([dx, 0.0, 0.0])
        out.append(T)
    return out


def _latched(head, cam, config=None):
    vp = Viewpoint(config)
    vp.update(_eyes(head), T_map_from_cam=cam)
    vp.request_recenter()
    vp.update(_eyes(head), T_map_from_cam=cam)
    return vp


def _rel(vp, head, cam):
    """inv(capture) @ composed(left eye). Identity means the left eye
    sees exactly the camera's image."""
    return np.linalg.inv(cam) @ vp.compose(_eyes(head)[0])


def _rot_err_deg(rel):
    tr = float(np.trace(rel[:3, :3]))
    return math.degrees(math.acos(min(1.0, max(-1.0, (tr - 1.0) / 2.0))))


def _head_level():
    H = np.eye(4)
    H[:3, 3] = (0.0, 1.5, 0.0)
    return H


def test_latch_identity_any_attitude_6dof_mode():
    """(a) Head at the latch pose -> the left-eye warp is exactly identity
    in 6dof mode, for arbitrary head AND camera attitudes (pitch, yaw,
    roll, translation)."""
    rng = np.random.default_rng(11)
    for _ in range(5):
        H = _ry(rng.uniform(-2, 2)) @ _rx(rng.uniform(-1, 1)) @ _head_level()
        C = _ry(rng.uniform(-2, 2)) @ _rx(rng.uniform(-1, 1))
        C[:3, 3] = rng.uniform(-2, 2, 3)
        cfg = ViewpointConfig(latch="6dof")
        rel = _rel(_latched(H, C, cfg), H, C)
        assert np.abs(rel - np.eye(4)).max() < EPS


def test_latch_identity_holds_in_gravity_mode_on_mirrored_rig():
    """(a) The same identity in gravity mode (default) for the pose family
    it is designed for: gravity-upright map, head pitch mirrored by the
    camera (the residuals cancel through _C)."""
    p = math.radians(20.0)
    H = _head_level() @ _rx(-p)  # XR: pitch down
    C = _rx(-p)  # optical: pitch down (y-down, z-forward)
    rel = _rel(_latched(H, C), H, C)
    assert np.abs(rel - np.eye(4)).max() < EPS


@pytest.mark.parametrize("nod_deg", [+10.0, -10.0])
def test_pure_pitch_world_stable_6dof_headlocked_gravity_on_tilted_map(
    nod_deg,
):
    """(b) Tilted map (mount pitch 30 deg, no IMU) + rig yawed 40 deg at
    the latch, then a pure-pitch nod mirrored by the robot. 6dof latch:
    warp identity at the latch AND through the nod (world-stable
    counter-rotation). Gravity latch with its PRECONDITION VIOLATED (map
    vertical not true): a large baked-in error whose axis rides the head —
    the scene moves with the head. This is the case the uncertified
    warn-once exists for."""
    tilt = _rx(math.radians(30.0))  # map frame = first (mount-pitched) cam
    yaw40 = math.radians(40.0)
    C0 = np.linalg.inv(tilt) @ _ry(yaw40) @ tilt  # robot yawed about gravity
    H0 = _ry(yaw40) @ _head_level()
    H0[:3, 3] = _head_level()[:3, 3]
    nod = math.radians(nod_deg)
    H1 = H0 @ _rx(-nod)  # operator nods (local axes)
    C1 = C0 @ _rx(-nod)  # robot mirrors, SLAM tracks

    vp = _latched(H0, C0, ViewpointConfig(latch="6dof"))
    assert np.abs(_rel(vp, H0, C0) - np.eye(4)).max() < EPS  # at latch
    # Element-wise: an angle through acos turns one unit in the last place
    # into a microdegree.
    assert np.abs(_rel(vp, H1, C1)[:3, :3] - np.eye(3)).max() < 1e-9  # the nod

    vp = _latched(H0, C0)  # default: gravity latch, tilted map
    err_latch = _rel(vp, H0, C0)
    err_nod = _rel(vp, H1, C1)
    assert _rot_err_deg(err_latch) > 15.0  # misalignment baked at the latch
    assert _rot_err_deg(err_nod) > 15.0
    # The error's axis follows the head through the nod (conjugation) —
    # the on-screen signature of head-locked content.
    assert np.abs(err_nod[:3, :3] - err_latch[:3, :3]).max() > 1e-3


def test_pure_yaw_identical_across_latch_modes():
    """(c) Pure-yaw motion after a level latch: the 6dof latch and the
    gravity latch produce the same composed pose."""
    H0, C0 = _head_level(), np.eye(4)
    yaw = math.radians(25.0)
    H1 = _ry(yaw) @ H0
    H1[:3, 3] = H0[:3, 3]
    # XR yaw+ (about y-up) lands as map yaw- through the axis bridge
    # (map frame is x-left/y-down/z-back): the mirrored camera yaws -yaw.
    C1 = _ry(-yaw) @ C0

    vp_full = _latched(H0, C0, ViewpointConfig(latch="6dof"))
    composed_full = vp_full.compose(_eyes(H1)[0])
    vp_gravity = _latched(H0, C0)  # default gravity
    composed_gravity = vp_gravity.compose(_eyes(H1)[0])
    np.testing.assert_allclose(composed_full, composed_gravity, atol=EPS)
    # And both are world-stable in rotation: the composed view tracks the
    # mirrored camera's orientation. (Translation differs by the eye's
    # 32 mm arc about the head centre — the synthetic camera pivots in
    # place — so only the rotation is compared.)
    np.testing.assert_allclose(composed_full[:3, :3], C1[:3, :3], atol=EPS)
