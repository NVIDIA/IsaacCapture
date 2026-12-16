# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the view stage places its plane (QuadRenderStage._placement).

The plane takes its orientation from the capture pose and its position
from the head. These tests pin that rule, the principal-point offset, the
and the plane's size, without a session or a GPU.
"""

from __future__ import annotations

import math
from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest
from _app import ZED_SOURCE

from isaaccapture_examples.televiz.pipeline.config import (
    AppConfig,
    ConfigError,
    PlacementConfig,
    RenderConfig,
    ViewpointConfig,
)
from isaaccapture_examples.televiz.pipeline.messages import CameraModel
from isaaccapture_examples.televiz.render.quad_stage import QuadRenderStage

# _C is imported, not re-declared: a private copy that drifted from the
# real axis swap would make these tests agree with themselves only.
from isaaccapture_examples.televiz.render.viewpoint import (
    _C,
    ResolvedView,
    Viewpoint,
    pose_to_matrix,
    quat_wxyz,
    select_anchor_eye,
)

# Textbook intrinsics: centred principal point, square pixels. The only
# model for which a missing cx/cy offset is invisible — kept as the baseline
# precisely so the other two carry that check. Truly centred is (W - 1) / 2,
# NOT W / 2: cx/cy are OpenCV pixel-centre coordinates (cv2 seeds its own
# initial guess with (size - 1) * 0.5), so 640.0 would name a principal
# point half a pixel right of the image centre — a real, if small, offset
# that both backends must reproduce identically.
#: The configs' default plane distance.
PLANE_DISTANCE_M = 2.0

MODEL_CENTRED = CameraModel(1280, 720, 700.0, 700.0, 639.5, 359.5)
# What cv2.stereoRectify + the ROI crop actually hand the renderer: the
# principal point is off centre in both axes, by different amounts and
# opposite signs, and fx != fy.
MODEL_RECTIFIED = CameraModel(1280, 720, 703.1, 688.4, 611.7, 402.9)
# Non-square image (portrait), so a w/h transposition cannot hide.
MODEL_PORTRAIT = CameraModel(960, 1200, 812.5, 640.25, 471.25, 583.75)

# (yaw, pitch, roll, translation) rigid-pose recipes.
# y = 1.5, NOT 1.6: a {0, 1.6, 0} identity head is the runtime's pre-connect
# default, which Viewpoint's validity guard refuses to latch.
HEAD_REST = (0.0, 0.0, 0.0, (0.0, 1.5, 0.0))
HEAD_TURNED = (31.0, -17.0, 9.0, (0.7, 1.62, -0.45))
CAPTURE_REST = (0.0, 0.0, 0.0, (0.0, 0.0, 0.0))
CAPTURE_MOVED = (-22.0, 8.0, -5.0, (1.1, 0.3, -2.2))

# viz.Pose3D / viz.QuadLayerPlacement stand-ins. Both are plain value types
# on the C++ side; _placement only ever constructs them positionally.
_Pose3D = namedtuple("Pose3D", "position orientation")
_QuadLayerPlacement = namedtuple("QuadLayerPlacement", "pose size_meters")
VIZ_STUB = SimpleNamespace(Pose3D=_Pose3D, QuadLayerPlacement=_QuadLayerPlacement)


# -- world construction ---------------------------------------------------


def _rotation(yaw_deg, pitch_deg, roll_deg):
    y, p, r = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    cy, sy, cp, sp, cr, sr = (
        math.cos(y),
        math.sin(y),
        math.cos(p),
        math.sin(p),
        math.cos(r),
        math.sin(r),
    )
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    rot_z = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    return rot_y @ rot_x @ rot_z


def _rigid(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, t=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    T[:3, :3] = _rotation(yaw_deg, pitch_deg, roll_deg)
    T[:3, 3] = t
    return T


# T_map_from_view values swept directly (see _world): the marriage is an
# opaque input to the placement, and pinning it here — rather than steering
# the latch policies, which test_viewpoint*.py already own — keeps the
# agreement check a statement about the placement math alone. "latched"
# leaves the real recenter latch's marriage in place, so at least one row
# proves the sweep is not cheating.
MARRIAGE = {
    "identity": np.eye(4),
    "rigid": _rigid(37.0, -12.0, 8.0, (0.4, -0.9, 1.3)),
}


def _eyes(recipe=HEAD_REST, ipd=0.064):
    """Stereo rig: eyes +-ipd/2 about the head centre, in view order
    [left, right]."""
    T = _rigid(*recipe)
    out = []
    for dx in (-0.5 * ipd, +0.5 * ipd):
        E = T.copy()
        E[:3, 3] = T[:3, 3] + T[:3, :3] @ np.array([dx, 0.0, 0.0])
        out.append(E)
    return out


def _views(vp, eyes):
    """The ResolvedViews the stage builds (quad_stage._resolve_views), by
    compose() alone: a second update() could re-latch on a scripted head
    jump in the middle of a comparison."""
    return [
        ResolvedView(tuple(E[:3, 3]), quat_wxyz(E[:3, :3]), vp.compose(E)) for E in eyes
    ]


def _stub_stage(vp, distance_m, anchor_eye):
    """_placement's slice of QuadRenderStage state (no session, no layer)."""
    stage = SimpleNamespace(
        _viz=VIZ_STUB,
        _viewpoint=vp,
        _settings=PlacementConfig(distance=distance_m),
        _camera_placement=None,
        _placed_model=None,
        _seated_epoch=None,
        _controls=SimpleNamespace(placed_for=lambda tuning: None),
        _anchor_eye=anchor_eye,
    )
    stage._plane = lambda *args: QuadRenderStage._plane(stage, *args)
    stage._anchor = lambda views: QuadRenderStage._anchor(stage, views)
    stage._seated = lambda model: QuadRenderStage._seated(stage, model)
    return stage


def _world(
    marriage="latched",
    head=HEAD_REST,
    capture=CAPTURE_REST,
    model=MODEL_CENTRED,
    anchor_eye="left",
    swap_views=False,
    distance_m=2.0,
):
    """One frame, built in the stage's own order: update, compose, place."""
    K = _rigid(*capture)
    eyes = _eyes(head)
    if swap_views:
        eyes.reverse()  # runtimes may hand out views in either order
    vp = Viewpoint(config=ViewpointConfig(anchor_eye=anchor_eye))
    vp.set_baseline_m(0.0)  # the stage sets it with its first frame
    vp.update(eyes, T_map_from_cam=K)  # bridge + recenter_on_first_pose latch
    if marriage != "latched":
        vp._T_map_from_view = MARRIAGE[marriage].copy()
    views = _views(vp, eyes)
    placement = QuadRenderStage._placement(
        _stub_stage(vp, distance_m, anchor_eye), views, model, K
    )
    return SimpleNamespace(
        vp=vp,
        eyes=eyes,
        views=views,
        K=K,
        model=model,
        placement=placement,
        d=distance_m,
    )


# -- the two sides ---------------------------------------------------------


def _quad_xr(w, u, v):
    """Where the quad puts pixel (u, v) in the XR reference frame.

    Quad-local frame: x-right, y-up, origin at the rectangle's centre,
    size_meters its full extent, texture row 0 at local +y (hence the v
    flip). ``u`` is a pixel-centre coordinate, as cx and cy are, so it maps
    to UV (u + 0.5) / W. Dropping the half texel would hide the half pixel
    the placement's (W - 1) / 2 centring term exists to cancel.
    """
    m = w.model
    width_m, height_m = w.placement.size_meters
    local = np.array(
        [
            ((u + 0.5) / m.width - 0.5) * width_m,
            (0.5 - (v + 0.5) / m.height) * height_m,
            0.0,
        ]
    )
    return np.asarray(w.placement.pose.position) + _quad_basis(w) @ local


def _quad_basis(w):
    """The placement's rotation, recovered through the quaternion — so a
    quat_wxyz bug shows up as a misplaced image, not just a failed unit
    test. pose_to_matrix duck-types on the Pose3D stub."""
    return pose_to_matrix(w.placement.pose)[:3, :3]


def _capture_axes(w):
    """Quad axes -> optical axes: the capture camera's basis in the XR
    reference frame. Column 2 is its forward, i.e. the quad's outward
    normal (a quad faces its own +Z, so the plane is at local -Z)."""
    return _quad_basis(w) @ _C[:3, :3]


def _sample_grid(model):
    """Corners + interior, at fractions that land on no symmetry. The last
    sample is pixel W-1 / H-1: pixel-CENTRE coordinates, so that (not W) is
    the far corner texel."""
    us = (
        0.0,
        model.width * 0.25,
        model.width * 0.5,
        model.width * 0.73,
        model.width - 1,
    )
    vs = (0.0, model.height * 0.31, model.height * 0.5, model.height - 1)
    return [(u, v) for u in us for v in vs]


def _anchor_pos(w):
    """The anchor eye's raw XR position, where the plane's pose sits before
    the distance is applied. Selected by the geometric rule the placement
    uses, never by view order."""
    idx = select_anchor_eye(
        [np.asarray(E[:3, 3]) for E in w.eyes],
        w.eyes[0][:3, :3] @ np.array([1.0, 0.0, 0.0]),
        w.vp._config.anchor_eye,
    )
    if idx is None:
        return np.mean([np.asarray(E[:3, 3]) for E in w.eyes], axis=0)
    return np.asarray(w.eyes[idx][:3, 3])


def _plane_distance(w):
    """Distance from the anchor eye to the plane along its normal."""
    axes = _capture_axes(w)
    return float(
        np.dot(np.asarray(w.placement.pose.position) - _anchor_pos(w), axes[:, 2])
    )


# -- the centrepiece: every pixel sits on its camera ray ----------------------

SCENES = {
    "identity marriage": dict(marriage="identity"),
    "rigid marriage": dict(marriage="rigid"),
    "real recenter latch": dict(marriage="latched"),
    "head turned + walked": dict(head=HEAD_TURNED),
    "capture pose moved": dict(capture=CAPTURE_MOVED),
    # The case a missing cx/cy offset fails and nothing else does.
    "off-centre principal point": dict(model=MODEL_RECTIFIED),
    "non-square image + pixels": dict(model=MODEL_PORTRAIT),
    "anchor eye left": dict(anchor_eye="left"),
    # The cases a view-order (rather than geometric) anchor fails.
    "anchor eye right": dict(anchor_eye="right"),
    "anchor eye midpoint": dict(anchor_eye="midpoint"),
    "reversed view order": dict(swap_views=True),
    "everything at once": dict(
        marriage="latched",
        head=HEAD_TURNED,
        capture=CAPTURE_MOVED,
        model=MODEL_RECTIFIED,
        anchor_eye="right",
        swap_views=True,
    ),
}


@pytest.mark.parametrize("scene", SCENES.values(), ids=SCENES.keys())
def test_every_sampled_pixel_sits_on_its_camera_ray(scene):
    """The contract of the view: seen from the anchor eye, pixel (u, v) lies
    along the ray the capture camera saw it on, at the plane's distance.
    Built from first principles: the capture pose's rotation carried into
    XR, the anchor eye's raw position, and the pinhole model."""
    w = _world(**scene)
    m = w.model
    R_xr_from_optical = (w.vp.T_view_from_map @ w.K)[:3, :3]
    for u, v in _sample_grid(m):
        ray = np.array([(u - m.cx) / m.fx, (v - m.cy) / m.fy, 1.0])
        np.testing.assert_allclose(
            _quad_xr(w, u, v),
            _anchor_pos(w) + R_xr_from_optical @ (w.d * ray),
            atol=1e-9,
        )


@pytest.mark.parametrize("model", [MODEL_CENTRED, MODEL_RECTIFIED, MODEL_PORTRAIT])
def test_size_meters_is_the_camera_fov_at_the_plane(model):
    """The full width and height of the pinhole footprint at d."""
    w = _world(model=model)
    width_m, height_m = w.placement.size_meters
    assert width_m == pytest.approx(model.width * w.d / model.fx)
    assert height_m == pytest.approx(model.height * w.d / model.fy)
    # ... which is the camera's own FOV subtended at the plane.
    assert 2.0 * math.atan(0.5 * width_m / w.d) == pytest.approx(
        2.0 * math.atan(0.5 * model.width / model.fx)
    )


# -- rest geometry: a single-sided plane d in front of the head --------------


def test_at_rest_the_quad_sits_d_in_front_of_the_capture_pose():
    w = _world(marriage="latched", model=MODEL_CENTRED)
    offset = np.asarray(w.placement.pose.position) - _anchor_pos(w)
    forward = _capture_axes(w)[:, 2]
    np.testing.assert_allclose(offset, w.d * forward, atol=1e-12)
    assert np.linalg.norm(offset) == pytest.approx(w.d)


def test_the_quad_faces_the_head():
    """A native quad is single-sided: its local +z must point back at the
    viewer, or the runtime culls it."""
    w = _world(marriage="latched", head=HEAD_TURNED, model=MODEL_RECTIFIED)
    to_head = _anchor_pos(w) - np.asarray(w.placement.pose.position)
    assert float(np.dot(_quad_basis(w)[:, 2], to_head)) > 0.0


def test_off_centre_principal_point_slides_the_quad_off_axis():
    """The cx/cy offset is mandatory and must be exactly the image-centre
    ray: QuadLayerPlacement centres the quad ON its pose, so without it a
    rectified frame (cx != W/2) sits off-axis by a fixed angle. Pinned as
    the decomposition of the centre into (plane distance, lateral slide)."""
    w = _world(marriage="latched", model=MODEL_RECTIFIED)
    m = w.model
    offset = np.asarray(w.placement.pose.position) - _anchor_pos(w)
    axes = _capture_axes(w)
    # (W - 1) / 2, not W / 2: cx/cy are pixel-centre intrinsics, so the ray
    # through the image centre is the one through texel (W - 1) / 2.
    cx_o = ((m.width - 1) * 0.5 - m.cx) * w.d / m.fx
    cy_o = ((m.height - 1) * 0.5 - m.cy) * w.d / m.fy
    assert abs(cx_o) > 1e-3 and abs(cy_o) > 1e-3  # the model must be asymmetric
    np.testing.assert_allclose(offset, axes @ np.array([cx_o, cy_o, w.d]), atol=1e-12)
    assert _plane_distance(w) == pytest.approx(w.d)  # still exactly d away
    # ... and a centred model must NOT be slid: no lateral term at all.
    centred = _world(marriage="latched", model=MODEL_CENTRED)
    slide = np.asarray(centred.placement.pose.position) - _anchor_pos(centred)
    np.testing.assert_allclose(
        _capture_axes(centred).T @ slide, [0.0, 0.0, centred.d], atol=1e-12
    )


# -- orientation only: head translation carries the plane along -------------


def test_head_translation_carries_the_quad_along():
    """A head translation moves the plane by exactly the head's delta and
    leaves its orientation untouched."""
    w = _world(marriage="latched", head=HEAD_TURNED, model=MODEL_RECTIFIED)
    delta = np.array([0.31, -0.22, 0.47])
    moved = [E.copy() for E in w.eyes]
    for E in moved:
        E[:3, 3] += delta
    views = _views(w.vp, moved)
    after = QuadRenderStage._placement(
        _stub_stage(w.vp, w.d, "left"), views, w.model, w.K
    )
    np.testing.assert_allclose(
        np.asarray(after.pose.position) - np.asarray(w.placement.pose.position),
        delta,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        after.pose.orientation, w.placement.pose.orientation, atol=0.0
    )


# -- config ------------------------------------------------------------------


def _config(tmp_path, body):
    path = tmp_path / "quad.yaml"
    path.write_text(body)
    return path


# -- the quaternion helper --------------------------------------------------

HALF_TURNS = {
    "half turn about x": _rigid(pitch_deg=180.0)[:3, :3],
    "half turn about y": _rigid(yaw_deg=180.0)[:3, :3],
    "half turn about z": _rigid(roll_deg=180.0)[:3, :3],
}
ROTATIONS = dict(
    HALF_TURNS,
    identity=np.eye(3),
    quarter_x=_rigid(pitch_deg=90.0)[:3, :3],
    quarter_y=_rigid(yaw_deg=90.0)[:3, :3],
    quarter_z=_rigid(roll_deg=90.0)[:3, :3],
    generic=_rigid(37.0, -12.0, 8.0)[:3, :3],
    near_half_turn=_rigid(179.4, 0.7, -0.5)[:3, :3],
    capture_upside_down=_rigid(12.0, 173.0, -166.0)[:3, :3],
)


@pytest.mark.parametrize("name", list(ROTATIONS), ids=list(ROTATIONS))
def test_quat_wxyz_round_trips(name):
    R = ROTATIONS[name]
    q = quat_wxyz(R)
    assert np.linalg.norm(q) == pytest.approx(1.0)
    back = pose_to_matrix(_Pose3D((0.0, 0.0, 0.0), q))[:3, :3]
    np.testing.assert_allclose(back, R, atol=1e-12)


@pytest.mark.parametrize("name", list(HALF_TURNS), ids=list(HALF_TURNS))
def test_half_turns_are_where_the_naive_quaternion_form_dies(name):
    """The three half-turns have trace = -1 exactly, so the textbook
    w = sqrt(1 + trace) / 2 is 0 and every component divides by it. A
    head-mounted capture rig reaches them routinely, which is why
    quat_wxyz branches on the largest diagonal element instead."""
    R = HALF_TURNS[name]
    assert 1.0 + float(np.trace(R)) == pytest.approx(0.0, abs=1e-12)
    assert quat_wxyz(R)[0] == pytest.approx(0.0, abs=1e-12)  # w == 0
    back = pose_to_matrix(_Pose3D((0.0, 0.0, 0.0), quat_wxyz(R)))[:3, :3]
    np.testing.assert_allclose(back, R, atol=1e-12)


# -- the config's side of the plane -----------------------------------------


def _config(tmp_path, body):
    path = tmp_path / "view.yaml"
    path.write_text(body)
    return path


def test_the_render_defaults(tmp_path):
    cfg = AppConfig.load(_config(tmp_path, ZED_SOURCE))
    assert cfg.placement.distance == PLANE_DISTANCE_M
    assert cfg.placement.lock_mode == "gimbal" and cfg.placement.size is None
    assert cfg.render.composition == "openxr"  # the runtime composites it
    assert cfg.render.stereo is True


@pytest.mark.parametrize("distance_m", [0.0, -2.0])
def test_the_plane_distance_must_be_positive(distance_m):
    with pytest.raises(ConfigError, match=r"placement\.distance must be > 0"):
        PlacementConfig(distance=distance_m)


def test_an_unknown_composition_is_rejected():
    with pytest.raises(ConfigError, match="composition"):
        RenderConfig(composition="native")


def test_the_view_needs_a_tracker(tmp_path):
    """The plane's orientation is the capture pose: without a tracker there
    is nothing to aim it with."""
    with pytest.raises(ConfigError, match=r"pose\.type"):
        AppConfig.load(
            _config(
                tmp_path,
                "display: {mode: xr}\n" + ZED_SOURCE + "pose: {type: none}\n",
            )
        )
