# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""display.mode window: the plane and a marker for the headset in a desktop
window, seen by an orbit camera that the mouse moves."""

from __future__ import annotations

import math
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from _app import EXAMPLE_DIR

from isaaccapture_examples.televiz import app as televiz
from isaaccapture_examples.televiz.pipeline.actions import (
    SOURCE_WINDOW_KEY,
    Action,
    ActionStream,
)
from isaaccapture_examples.televiz.pipeline.config import (
    AppConfig,
    ConfigError,
    DisplayConfig,
    PoseConfig,
    validate_cross_section,
)
from isaaccapture_examples.televiz.pipeline.mailbox import Mailbox
from isaaccapture_examples.televiz.pipeline.messages import (
    CameraModel,
    PoseFlags,
    PoseSample,
    StereoFrame,
)
from isaaccapture_examples.televiz.pipeline.pipeline import Pipeline
from isaaccapture_examples.televiz.pipeline.stage import Stage
from isaaccapture_examples.televiz.render import controller_actions
from isaaccapture_examples.televiz.render import window_view as wv
from isaaccapture_examples.televiz.render.viewpoint import Viewpoint
from isaaccapture_examples.televiz.stages.pose_cuvslam import WORLD_ALIGN

try:
    import cupy as cp

    _HAS_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # noqa: BLE001 - no CuPy, or no driver
    cp = None
    _HAS_GPU = False

ZED = EXAMPLE_DIR / "configs" / "zed.yaml"
MODEL = CameraModel(1280, 720, 700.0, 700.0, 639.5, 359.5)


HEAD = np.asarray(wv.HEAD_POSITION)
LEFT_EYE = HEAD + (-0.5 * wv.EYE_SEPARATION_M, 0.0, 0.0)


def _camera(width=640, height=360, fov_deg=70.0, **home):
    return wv.OrbitCamera(width, height, fov_deg, **home)


def _at_the_head(**kwargs):
    """A camera where the headset stands, looking level along -z."""
    return _camera(target=HEAD + (0.0, 0.0, -2.0), distance=2.0, pitch=0.0, **kwargs)


# What one pixel spans 2 m away, in a 360-pixel-high window 70 degrees tall.
_M_PER_PIXEL_AT_2M = 2.0 * math.tan(math.radians(35.0)) * 2.0 / 360


def _pose(camera):
    """(eye position, forward, right, up) of the camera."""
    T, _, _ = camera.snapshot()
    return T[:3, 3], -T[:3, 2], T[:3, 0], T[:3, 1]


# -- config and wiring --------------------------------------------------------


def test_the_config_accepts_a_window_and_refuses_other_names():
    assert DisplayConfig(mode="window").window_width == 1280
    with pytest.raises(ConfigError, match=r"xr\|window\|none"):
        DisplayConfig(mode="desktop")
    with pytest.raises(ConfigError, match="must be positive"):
        DisplayConfig(mode="window", window_height=0)
    with pytest.raises(ConfigError, match=r"within 20\.\.120"):
        DisplayConfig(mode="window", window_fov_deg=170.0)


def test_a_window_needs_the_tracker_as_the_headset_does():
    config = AppConfig.load(ZED)
    config = replace(
        config,
        display=replace(config.display, mode="window"),
        pose=PoseConfig(type="none"),
    )
    with pytest.raises(ConfigError, match=r"display\.mode window needs a tracker"):
        validate_cross_section(config, "zed.yaml")


def test_the_mode_flag_selects_the_window(capsys):
    pytest.importorskip("isaaccapture", reason="needs isaaccapture")
    assert televiz.main([str(ZED), "--mode", "window", "--check"]) == 0
    assert "display.mode window" in capsys.readouterr().out


def test_a_window_gets_its_own_view_stage_and_no_controller(monkeypatch):
    monkeypatch.setattr(
        controller_actions,
        "ControllerActions",
        lambda *a, **k: pytest.fail("a window has no OpenXR session"),
    )
    window = SimpleNamespace(camera=_camera(), images=Mailbox("images"))
    pipeline = televiz.build_pipeline(AppConfig.load(ZED), window=window)
    assert isinstance(pipeline.stages[-1], wv.WindowQuadStage)


# -- the orbit camera -----------------------------------------------------------


def test_the_camera_starts_behind_and_above_the_headset_looking_past_it():
    camera = _camera()
    eye, forward, right, _ = _pose(camera)
    T, tan_half_fov, size = camera.snapshot()
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3))
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    assert eye[2] > HEAD[2] + 1.0 and eye[1] > HEAD[1] + 0.5  # behind, above
    assert abs(eye[0]) < 1e-9 and abs(right[1]) < 1e-9  # centred, no roll
    assert np.allclose(eye + forward * wv.HOME_DISTANCE_M, wv.HOME_TARGET)
    assert forward[2] < 0 and forward[1] < 0  # toward the picture, tilted down
    assert tan_half_fov == pytest.approx(math.tan(math.radians(35.0)))
    assert size == (640, 360)


def test_orbiting_keeps_the_target_and_the_distance():
    camera = _camera()
    camera.orbit(120.0, -40.0)
    eye, forward, right, _ = _pose(camera)
    assert np.allclose(eye + forward * wv.HOME_DISTANCE_M, wv.HOME_TARGET)
    assert abs(right[1]) < 1e-9  # the horizon stays level


def test_the_scene_turns_with_the_pointer():
    camera = _at_the_head()
    camera.orbit(100.0, 0.0)  # drag right: the camera goes round to the left
    eye, forward, _, _ = _pose(camera)
    assert eye[0] < HEAD[0] - 0.5 and forward[0] > 0.3
    camera.reset()
    camera.orbit(0.0, 100.0)  # drag down: the camera rises and looks down
    eye, forward, _, _ = _pose(camera)
    assert eye[1] > HEAD[1] + 0.5 and forward[1] < -0.3


def test_the_camera_cannot_flip_over_the_top():
    camera = _camera()
    camera.orbit(0.0, 9000.0)
    _, forward, _, up = _pose(camera)
    assert math.asin(-forward[1]) == pytest.approx(wv.MAX_PITCH_RAD)
    assert up[1] > 0.0
    camera.orbit(0.0, -90000.0)
    assert math.asin(_pose(camera)[1][1]) == pytest.approx(wv.MAX_PITCH_RAD)


def test_panning_moves_the_scene_with_the_pointer():
    camera = _at_the_head()
    eye0, forward0, _, _ = _pose(camera)
    camera.pan(50.0, 0.0)  # drag right: the camera slides left
    eye, forward, _, _ = _pose(camera)
    step = 50.0 * _M_PER_PIXEL_AT_2M
    assert np.allclose(eye, eye0 + (-step, 0.0, 0.0)) and np.allclose(forward, forward0)
    camera.pan(0.0, 50.0)  # drag down: the camera slides up
    assert np.allclose(_pose(camera)[0], eye0 + (-step, step, 0.0))


def test_a_pan_moves_along_the_cameras_own_axes_and_tracks_the_pointer():
    camera = _camera(fov_deg=40.0)
    camera.orbit(90.0, 35.0)  # the camera's axes are no longer the world's
    eye0, _, right, up = _pose(camera)
    target = np.asarray(wv.HOME_TARGET)
    before = _pixel_of(camera, target)
    camera.pan(30.0, -20.0)
    eye, _, _, _ = _pose(camera)
    step = 2.0 * math.tan(math.radians(20.0)) * wv.HOME_DISTANCE_M / 360
    assert np.allclose(eye - eye0, (up * -20.0 - right * 30.0) * step)
    # What was under the pointer stays under it: 30 px right, 20 px up.
    after = _pixel_of(camera, target)
    assert np.subtract(after, before) == pytest.approx((30.0, -20.0), abs=0.5)


def test_zoom_changes_the_distance_within_its_range_and_reset_restores_the_view():
    camera = _at_the_head()
    camera.zoom(1)  # scroll up: closer
    eye = _pose(camera)[0]
    assert np.allclose(eye, HEAD + (0.0, 0.0, -2.0 + 2.0 * wv.ZOOM_PER_TICK))
    camera.zoom(1000)
    assert np.linalg.norm(
        _pose(camera)[0] - (HEAD + (0.0, 0.0, -2.0))
    ) == pytest.approx(wv.MIN_DISTANCE_M)
    camera.zoom(-1000)
    assert np.linalg.norm(
        _pose(camera)[0] - (HEAD + (0.0, 0.0, -2.0))
    ) == pytest.approx(wv.MAX_DISTANCE_M)
    camera.orbit(40.0, 40.0)
    camera.pan(10.0, 10.0)
    camera.reset()
    assert np.allclose(_pose(camera)[0], HEAD)


def test_a_minimized_window_does_not_change_the_image_size():
    camera = _camera()
    camera.resize(0, 0)
    assert camera.snapshot()[2] == (640, 360)
    camera.resize(800, 600)
    assert camera.snapshot()[2] == (800, 600)


# -- the view stage -------------------------------------------------------------


class Raycaster:
    def __init__(self):
        self.calls = []
        self.cameras = []
        self.owned = []

    def own(self, color, stream):
        self.owned.append((color, stream))
        return f"copy of {color}"

    def draw(self, texture, plane, camera, tan_half_fov, size, head=None):
        self.calls.append((texture, plane, size))
        self.cameras.append((camera, head))
        return np.zeros((size[1], size[0], 4), dtype=np.uint8)


def _stage(actions=None):
    images = Mailbox("images")
    # As the app builds it: the tracker's poses arrive in a mailbox.
    pose = Mailbox("pose")
    pose.publish(PoseSample(timestamp_ns=7, seq=0, T_map_from_cam=WORLD_ALIGN.copy()))
    viewpoint = Viewpoint(pose_in=pose, actions=actions)
    stage = wv.WindowQuadStage(None, None, viewpoint, _camera(), images)
    stage._raycaster = Raycaster()
    return stage, images, pose


def _joined(timestamp_ns=7, T_map_from_cam=None):
    frame = StereoFrame(
        left=None,
        right=None,
        timestamp_ns=timestamp_ns,
        seq=0,
        left_model=MODEL,
        baseline_m=0.06,
        color="left image",
        stream=5,
    )
    # The tracker's first pose: the camera at the map's origin, level.
    pose = WORLD_ALIGN.copy() if T_map_from_cam is None else T_map_from_cam
    return frame, pose, 0.06, PoseFlags.TRACKING_OK


def test_before_the_first_image_the_window_shows_the_scene_without_the_plane():
    stage, images, _ = _stage()
    assert stage.step() is False
    assert stage._raycaster.calls == [(None, None, (640, 360))]
    assert images.latest()[0].shape == (360, 640, 4)


def test_an_image_is_drawn_on_the_plane_in_front_of_the_headset():
    stage, _, _ = _stage()
    stage._joined.publish(_joined())
    assert stage.step() is True
    texture, (centre, rotation, size_meters), _ = stage._raycaster.calls[-1]
    # The stage draws its own copy, taken on the producer's stream: the
    # camera reuses the buffer while the window keeps redrawing.
    assert texture == "copy of left image"
    assert stage._raycaster.owned == [("left image", 5)]
    # 2 m ahead of the headset's left eye, which the plane is seated on;
    # facing it; the camera's field of view wide.
    assert np.allclose(centre, LEFT_EYE + (0.0, 0.0, -2.0))
    assert np.allclose(rotation, np.eye(3))
    assert size_meters == pytest.approx((1280 * 2.0 / 700.0, 720 * 2.0 / 700.0))
    assert stage.last_timestamp_ns == 7
    # Drawn for the orbit camera, with the headset's marker where it stands.
    camera, head = stage._raycaster.cameras[-1]
    assert np.allclose(camera, stage._camera.snapshot()[0])
    assert np.allclose(head[:3, 3], HEAD) and np.allclose(head[:3, :3], np.eye(3))


def test_the_view_is_redrawn_only_when_something_moved():
    stage, images, _ = _stage()
    stage._joined.publish(_joined())
    stage.step()
    before = images.version
    assert stage.step() is False  # no new camera image, nothing moved
    assert images.version == before
    stage._camera.orbit(10.0, 0.0)
    assert stage.step() is False
    assert images.version == before + 1
    assert stage._raycaster.calls[-1][0] == "copy of left image"
    assert len(stage._raycaster.owned) == 1  # copied once per camera image


def test_a_resized_window_is_redrawn_at_its_new_size():
    stage, images, _ = _stage()
    stage.step()
    before = images.version
    stage._camera.resize(800, 600)
    stage.step()
    assert images.version == before + 1
    assert images.latest()[0].shape == (600, 800, 4)


def test_moving_the_camera_moves_neither_the_headset_nor_the_plane():
    stage, images, _ = _stage()
    stage._joined.publish(_joined())
    stage.step()
    before, drawn = stage._raycaster.calls[-1][1], images.version
    stage._camera.orbit(200.0, -50.0)
    stage._camera.pan(30.0, 30.0)
    stage._camera.zoom(3)
    stage.step()
    assert images.version == drawn + 1  # drawn again, from where it moved to
    after = stage._raycaster.calls[-1][1]
    assert all(np.allclose(a, b) for a, b in zip(after, before))
    assert np.allclose(stage._raycaster.cameras[-1][1][:3, 3], HEAD)


def test_the_picture_swings_with_the_camera_and_recenter_brings_it_back():
    actions = ActionStream()
    stage, _, pose = _stage(actions)
    stage._joined.publish(_joined())
    stage.step()
    epoch = stage._viewpoint.anchor_epoch
    assert epoch > 0  # a two-eyed headset anchors the view

    # The camera turns 60 degrees about the vertical.
    turn = math.radians(60.0)
    yaw = np.eye(4)
    yaw[0, 0] = yaw[2, 2] = math.cos(turn)
    yaw[0, 2], yaw[2, 0] = math.sin(turn), -math.sin(turn)
    turned = WORLD_ALIGN @ yaw
    pose.publish(PoseSample(timestamp_ns=8, seq=1, T_map_from_cam=turned))
    stage._joined.publish(_joined(8, turned))
    stage.step()
    centre, _, _ = stage._raycaster.calls[-1][1]
    ahead = LEFT_EYE + (0.0, 0.0, -2.0)
    assert np.linalg.norm(centre - ahead) > 1.5  # the picture swung aside
    assert np.linalg.norm(centre - LEFT_EYE) == pytest.approx(2.0, abs=0.01)

    actions.post(Action.RECENTER, SOURCE_WINDOW_KEY)
    stage.step()
    assert stage._viewpoint.anchor_epoch == epoch + 1
    centre, _, _ = stage._raycaster.calls[-1][1]
    assert np.allclose(centre, ahead, atol=0.02)  # back in front of the headset


def test_a_recenter_is_onto_the_pose_of_the_image_on_display():
    """The tracker is one pose ahead: its image has not been joined yet."""
    actions = ActionStream()
    stage, _, pose = _stage(actions)
    stage._joined.publish(_joined())
    stage.step()
    turn = math.radians(60.0)
    yaw = np.eye(4)
    yaw[0, 0] = yaw[2, 2] = math.cos(turn)
    yaw[0, 2], yaw[2, 0] = math.sin(turn), -math.sin(turn)
    pose.publish(PoseSample(timestamp_ns=8, seq=1, T_map_from_cam=WORLD_ALIGN @ yaw))
    actions.post(Action.RECENTER, SOURCE_WINDOW_KEY)
    stage.step()
    centre, _, _ = stage._raycaster.calls[-1][1]
    ahead = LEFT_EYE + (0.0, 0.0, -2.0)
    assert np.allclose(centre, ahead, atol=0.02)  # the image shown is in front


class Unreadable:
    """A frame mailbox the join cannot read."""

    def wait_newer(self, version, timeout=None):
        raise ValueError("unreadable frame")


def test_a_failed_join_is_a_failure_of_the_window_view_stage(monkeypatch):
    monkeypatch.setattr(wv, "SceneRaycaster", Raycaster)  # setup() makes one
    stage, _, _ = _stage()
    stage._frames_in = Unreadable()
    pipeline = Pipeline([stage])
    assert pipeline.run_until_interrupt(stop_event=threading.Event(), max_runtime_s=5.0)
    assert pipeline.failed_stage is stage
    assert isinstance(stage.error.__cause__, ValueError)


# -- the ray cast (GPU) -----------------------------------------------------------


def _draw(camera, texture=None, plane=None, head=None):
    pose, tan_half_fov, size = camera.snapshot()
    tex = None if texture is None else cp.asarray(texture)
    return wv.SceneRaycaster().draw(tex, plane, pose, tan_half_fov, size, head)


def _plane_ahead(width_m=2.0, height_m=1.0):
    return HEAD + (0.0, 0.0, -2.0), np.eye(3), (width_m, height_m)


def _texture():
    """Red grows to the right, green grows downward."""
    tex = np.zeros((100, 200, 4), dtype=np.uint8)
    tex[..., 0] = np.linspace(0, 255, 200).astype(np.uint8)[None, :]
    tex[..., 1] = np.linspace(0, 255, 100).astype(np.uint8)[:, None]
    tex[..., 3] = 255
    return tex


def _pixel_of(camera, point):
    """Where the camera's pinhole puts a world point, in pixels (x, y)."""
    T, tan_half_fov, (W, H) = camera.snapshot()
    p = T[:3, :3].T @ (np.asarray(point) - T[:3, 3])  # camera axes: right, up, back
    x = (p[0] / -p[2] / (tan_half_fov * W / H) + 1.0) * W / 2
    y = (1.0 - p[1] / -p[2] / tan_half_fov) * H / 2
    return x, y


def _coloured(image):
    """Mean (x, y) of the pixels showing the picture: floor and marker are
    grey, and the sky is grey with a fixed touch of blue."""
    r, g, b = (image[..., k].astype(int) for k in range(3))
    ys, xs = np.nonzero((r != g) | ((b != g) & (b != g + 10)))
    return xs.mean(), ys.mean()


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_without_an_image_the_floor_and_the_sky_are_drawn():
    image = _draw(_at_the_head()).astype(int)
    assert image.shape == (360, 640, 4) and (image[..., 3] == 255).all()
    sky, floor = image[:170], image[190:]
    assert (sky[..., 2] == sky[..., 0] + 10).all()  # one flat bluish shade
    assert (floor[..., 0] == floor[..., 2]).all() and floor[..., 0].max() < 80
    assert len(np.unique(floor[..., 0])) > 2  # the grid's lines, fading out


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_the_plane_is_drawn_where_its_rays_land():
    camera, tex = _at_the_head(), _texture()
    image = _draw(camera, tex, _plane_ahead())
    _, tan_half_fov, (W, H) = camera.snapshot()
    # A plane 2 m wide at 2 m spans tan = 0.5 either side of the centre.
    half_w_px = 0.5 / (tan_half_fov * W / H) * W / 2
    half_h_px = 0.25 / tan_half_fov * H / 2
    cx, cy = W // 2, H // 2
    inside = image[cy, cx]
    assert abs(int(inside[0]) - 127) <= 3 and abs(int(inside[1]) - 127) <= 3
    # Left of centre is less red, below centre is more green.
    assert image[cy, int(cx - 0.8 * half_w_px), 0] < 40
    assert image[int(cy + 0.8 * half_h_px), cx, 1] > 215
    # Just outside each edge is sky or floor: grey, so red equals green.
    for y, x in (
        (cy, int(cx - half_w_px) - 3),
        (cy, int(cx + half_w_px) + 3),
        (int(cy - half_h_px) - 3, cx + 5),
        (int(cy + half_h_px) + 3, cx + 5),
    ):
        assert image[y, x, 0] == image[y, x, 1], (y, x)
    for y, x in ((cy, int(cx - half_w_px) + 3), (int(cy + half_h_px) - 3, cx + 5)):
        assert image[y, x, 0] != image[y, x, 1], (y, x)


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_an_orbited_camera_sees_the_plane_where_a_pinhole_puts_it():
    # Neither symmetric nor centred, so a transposed or mirrored camera
    # matrix lands somewhere else.
    camera = _camera()
    camera.orbit(70.0, 25.0)
    camera.pan(-40.0, 15.0)
    plane = _plane_ahead(1.0, 0.5)
    red = np.full((8, 8, 4), (255, 0, 0, 255), np.uint8)
    x, y = _coloured(_draw(camera, red, plane))
    expected = _pixel_of(camera, plane[0])
    assert (x, y) == pytest.approx(expected, abs=4.0)
    assert abs(expected[0] - 320) > 30  # the case is not a centred one


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_the_back_of_the_picture_is_dimmed():
    red = np.full((8, 8, 4), (200, 0, 0, 255), np.uint8)
    front = _draw(_at_the_head(), red, _plane_ahead())
    behind = _at_the_head()
    behind.orbit(math.pi / wv.ORBIT_RAD_PER_PIXEL, 0.0)  # round to the far side
    back = _draw(behind, red, _plane_ahead())
    assert front[180, 320, 0] == 200 and back[180, 320, 0] == 90


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_the_headset_marker_is_drawn_and_can_hide_behind_the_picture():
    camera = _camera()
    head = np.eye(4)
    head[:3, 3] = HEAD
    x, y = (round(v) for v in _pixel_of(camera, HEAD))
    without = _draw(camera)
    marked = _draw(camera, head=head)
    assert marked[y, x, 0] > 150 and without[y, x, 0] < 80  # a lit grey ball
    assert (marked[..., 0] == marked[..., 1]).all()
    # A picture between the camera and the headset covers the marker.
    pose = camera.snapshot()[0]
    blue = np.full((8, 8, 4), (0, 0, 255, 255), np.uint8)
    screen = (0.5 * (pose[:3, 3] + HEAD), pose[:3, :3], (1.0, 1.0))
    assert tuple(_draw(camera, blue, screen, head=head)[y, x, :3]) == (0, 0, 255)
    # From inside the marker it is left out, not smeared over the view.
    inside = _at_the_head()
    assert np.array_equal(_draw(inside, head=head), _draw(inside))


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_the_marker_points_the_way_the_headset_faces():
    # Seen from the side: the small balls are on the -z side of the big one.
    side = _camera(target=HEAD, distance=3.0, pitch=0.0)
    side.orbit(-math.pi / 2 / wv.ORBIT_RAD_PER_PIXEL, 0.0)  # round to +x
    head = np.eye(4)
    head[:3, 3] = HEAD
    image = _draw(side, head=head)
    ahead = tuple(round(v) for v in _pixel_of(side, HEAD + (0.0, 0.0, -0.25)))
    behind = tuple(round(v) for v in _pixel_of(side, HEAD + (0.0, 0.0, 0.25)))
    assert image[ahead[1], ahead[0], 0] > 150 > 80 > image[behind[1], behind[0], 0]


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_a_picture_under_the_floor_shows_through_it_and_the_floor_is_seen_from_below():
    red = np.full((8, 8, 4), (255, 0, 0, 255), np.uint8)
    # A picture standing half in the floor, seen from above.
    plane = ((0.0, 0.0, -2.0), np.eye(3), (1.0, 1.0))
    above = _camera(target=(0.0, 0.0, -2.0), distance=3.0, pitch=0.5)
    image = _draw(above, red, plane)
    top = tuple(round(v) for v in _pixel_of(above, (0.0, 0.3, -2.0)))
    sunk = tuple(round(v) for v in _pixel_of(above, (0.0, -0.3, -2.0)))
    assert tuple(image[top[1], top[0], :3]) == (255, 0, 0)
    # Under the floor it is still red, dimmer, with the floor over it.
    r, g, _ = (int(v) for v in image[sunk[1], sunk[0], :3])
    assert 255 > r > 120 and 0 < g < 40
    # From under the floor the grid is still there, dimmer, not sky.
    below = _camera(target=(0.0, 1.5, -1.0), distance=3.5, pitch=-1.0)
    assert below.snapshot()[0][1, 3] < 0.0
    under = _draw(below).astype(int)
    looking_up = under[:60]
    assert (looking_up[..., 0] == looking_up[..., 2]).all()
    assert len(np.unique(looking_up[..., 0])) > 1 and looking_up[..., 0].max() < 50


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_the_stage_keeps_its_own_copy_of_the_image():
    source = cp.asarray(_texture())
    owned = wv.SceneRaycaster().own(source[:, :100], 0)
    source[...] = 0  # the camera reuses its buffer
    assert owned.device == source.device and owned.flags.c_contiguous
    assert np.array_equal(cp.asnumpy(owned), _texture()[:, :100])


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_a_texture_with_padded_rows_is_read_by_its_stride():
    padded = np.zeros((100, 260, 4), dtype=np.uint8)
    padded[:, :200] = _texture()
    view = cp.asarray(padded)[:, :200]  # rows 1040 bytes apart, 800 used
    camera = _at_the_head()
    pose, tan_half_fov, size = camera.snapshot()
    plane = _plane_ahead()
    got = wv.SceneRaycaster().draw(view, plane, pose, tan_half_fov, size)
    assert np.array_equal(got, _draw(camera, _texture(), plane))


# -- the window -----------------------------------------------------------------


class Glfw:
    """The part of the glfw module DesktopWindow uses, without a display."""

    PRESS, RELEASE = 1, 0
    MOUSE_BUTTON_LEFT, MOUSE_BUTTON_RIGHT, MOUSE_BUTTON_MIDDLE = 0, 1, 2
    KEY_SPACE, KEY_0, KEY_KP_0, KEY_R, KEY_A = 32, 48, 320, 82, 65

    CONTEXT_VERSION_MAJOR, CONTEXT_VERSION_MINOR = 1, 2
    CONTEXT_CREATION_API, NATIVE_CONTEXT_API, EGL_CONTEXT_API = 3, 4, 5

    def __init__(self, can_init=True, can_create=True, has_egl=True):
        self.can_init = can_init
        self.can_create = can_create
        self.has_egl = has_egl
        self.hints = {}
        self.context_api = None  # of the window that was created
        self.closing = False
        self.terminated = False
        self.destroyed = []
        self.held = set()  # mouse buttons the window system reports down
        self.callbacks = {}  # event -> what the window registered for it
        self.framebuffer = (640, 360)
        self.window_size = (640, 360)  # in screen coordinates
        self.swaps = 0

    def init(self):
        return self.can_init

    def window_hint(self, hint, value):
        self.hints[hint] = value

    def create_window(self, width, height, title, monitor, share):
        api = self.hints.get(self.CONTEXT_CREATION_API)
        if not self.can_create or (api == self.EGL_CONTEXT_API and not self.has_egl):
            return None
        self.context_api = api
        return "window"

    def make_context_current(self, window):
        pass

    def swap_interval(self, interval):
        pass

    def wait_events_timeout(self, timeout):
        pass

    def window_should_close(self, window):
        return self.closing

    def get_mouse_button(self, window, button):
        return self.PRESS if button in self.held else self.RELEASE

    def get_framebuffer_size(self, window):
        return self.framebuffer

    def get_window_size(self, window):
        return self.window_size

    def swap_buffers(self, window):
        self.swaps += 1

    def __getattr__(self, name):
        """``set_<event>_callback(window, callback)`` keeps the callback."""
        if name.startswith("set_") and name.endswith("_callback"):
            event = name[len("set_") : -len("_callback")]
            return lambda window, callback: self.callbacks.update({event: callback})
        raise AttributeError(name)

    def destroy_window(self, window):
        self.destroyed.append(window)

    def terminate(self):
        self.terminated = True


def _window(monkeypatch):
    posted = []
    monkeypatch.setattr(
        wv, "ACTIONS", SimpleNamespace(post=lambda *event: posted.append(event))
    )
    window = wv.DesktopWindow(_at_the_head(), Mailbox("images"))
    window._glfw, window._window = Glfw(), object()
    shown = []
    window._show = lambda: shown.append(window._image)
    return window, posted, shown


def test_each_button_makes_its_own_camera_move_only_while_it_is_held(monkeypatch):
    window, _, _ = _window(monkeypatch)
    glfw, camera = window._glfw, window.camera
    home = _pose(camera)
    window._on_cursor(None, 10.0, 10.0)
    window._on_cursor(None, 90.0, 10.0)  # no button: nothing moves
    assert np.allclose(_pose(camera)[0], home[0])

    window._on_button(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    window._on_cursor(None, 100.0, 10.0)  # where the drag starts
    window._on_cursor(None, 180.0, 10.0)
    window._on_button(None, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
    orbited = _pose(camera)
    assert orbited[1][0] == pytest.approx(math.sin(80 * wv.ORBIT_RAD_PER_PIXEL))
    window._on_cursor(None, 400.0, 300.0)
    assert np.allclose(_pose(camera)[0], orbited[0])

    window._on_button(None, glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, 0)
    window._on_cursor(None, 0.0, 0.0)
    window._on_cursor(None, 0.0, 25.0)
    window._on_button(None, glfw.MOUSE_BUTTON_RIGHT, glfw.RELEASE, 0)
    panned = _pose(camera)
    assert np.allclose(panned[1], orbited[1])  # a pan does not turn the camera
    assert panned[0][1] - orbited[0][1] == pytest.approx(25 * _M_PER_PIXEL_AT_2M)

    window._on_button(None, glfw.MOUSE_BUTTON_MIDDLE, glfw.PRESS, 0)
    assert np.allclose(_pose(camera)[0], home[0])


def test_a_pan_tracks_the_pointer_on_a_scaled_display(monkeypatch):
    """The pointer moves in screen coordinates, of which a scaled display
    has fewer than pixels."""
    window, _, _ = _window(monkeypatch)
    glfw, camera = window._glfw, window.camera
    glfw.framebuffer = (1280, 720)
    camera.resize(*glfw.framebuffer)
    eye = _pose(camera)[0].copy()
    window._on_button(None, glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, 0)
    window._on_cursor(None, 0.0, 0.0)
    window._on_cursor(None, 0.0, 25.0)
    # As far as on a display that is not scaled: 25 of the window's 360.
    assert _pose(camera)[0][1] - eye[1] == pytest.approx(25 * _M_PER_PIXEL_AT_2M)


def test_releasing_one_of_two_held_buttons_leaves_the_others_move_going(monkeypatch):
    window, _, _ = _window(monkeypatch)
    glfw, camera = window._glfw, window.camera
    window._on_button(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    window._on_button(None, glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, 0)
    glfw.held = {glfw.MOUSE_BUTTON_LEFT}  # the right button comes up
    window._on_button(None, glfw.MOUSE_BUTTON_RIGHT, glfw.RELEASE, 0)
    forward = _pose(camera)[1]
    window._on_cursor(None, 0.0, 0.0)
    window._on_cursor(None, 40.0, 0.0)
    assert not np.allclose(_pose(camera)[1], forward)  # still orbiting
    # A release outside the window is never seen: losing focus ends the move.
    window._on_focus(None, False)
    turned = _pose(camera)[1]
    window._on_cursor(None, 200.0, 0.0)
    assert np.allclose(_pose(camera)[1], turned)


def test_an_uncovered_window_is_repainted_with_the_last_image(monkeypatch):
    glfw = Glfw()
    monkeypatch.setitem(sys.modules, "glfw", glfw)
    drawing = (
        "glViewport",
        "glClear",
        "glPixelStorei",
        "glRasterPos2f",
        "glPixelZoom",
        "glDrawPixels",
        "glGetError",
    )
    gl = SimpleNamespace(**{name: lambda *a: 0 for name in drawing})
    monkeypatch.setattr(wv, "_load_gl", lambda: gl)
    window = wv.DesktopWindow(_camera(), Mailbox("images"))
    window.open()
    repaint = glfw.callbacks["window_refresh"]  # what the window system calls
    repaint("window")  # nothing to show yet
    window._image = np.zeros((360, 640, 4), np.uint8)
    glfw.framebuffer = (0, 0)
    repaint("window")  # minimized: not drawn, but not forgotten
    assert glfw.swaps == 0
    glfw.framebuffer = (640, 360)
    repaint("window")  # restored
    assert glfw.swaps == 1


def test_window_keys_recenter_and_reset_the_view(monkeypatch):
    window, posted, _ = _window(monkeypatch)
    glfw, camera = window._glfw, window.camera
    home = _pose(camera)[0]
    camera.orbit(50.0, 0.0)
    window._on_key(None, glfw.KEY_SPACE, 0, glfw.PRESS, 0)
    window._on_key(None, glfw.KEY_SPACE, 0, glfw.RELEASE, 0)
    for key in (glfw.KEY_0, glfw.KEY_KP_0, glfw.KEY_A):
        window._on_key(None, key, 0, glfw.PRESS, 0)
    assert posted == [(Action.RECENTER, SOURCE_WINDOW_KEY)]
    assert not np.allclose(_pose(camera)[0], home)  # recenter is not reset
    window._on_key(None, glfw.KEY_R, 0, glfw.PRESS, 0)
    assert np.allclose(_pose(camera)[0], home)


def test_each_image_is_shown_once_and_closing_the_window_ends_the_app(monkeypatch):
    window, _, shown = _window(monkeypatch)
    assert window.tick() is True and shown == []
    window.images.publish("first")
    assert window.tick() is True and window.tick() is True
    assert shown == ["first"]
    window._glfw.closing = True
    assert window.tick() is False
    glfw = window._glfw
    window.close()
    window.close()  # a second close is harmless
    assert glfw.terminated


def test_without_a_desktop_session_the_window_says_so(monkeypatch):
    monkeypatch.setitem(sys.modules, "glfw", Glfw(can_init=False))
    window = wv.DesktopWindow(_camera(), Mailbox("images"))
    with pytest.raises(RuntimeError, match="needs a desktop session"):
        window.open()


def test_a_window_that_cannot_be_created_leaves_nothing_open(monkeypatch):
    glfw = Glfw(can_create=False)
    monkeypatch.setitem(sys.modules, "glfw", glfw)
    window = wv.DesktopWindow(_camera(), Mailbox("images"))
    with pytest.raises(RuntimeError, match="could not create a window"):
        window.open()
    assert glfw.terminated and glfw.destroyed == []


@pytest.mark.parametrize("has_egl", [True, False])
def test_the_window_takes_its_context_from_egl_where_it_can(monkeypatch, has_egl):
    # A drawn camera's renderer has an EGL context of its own in this process.
    glfw = Glfw(has_egl=has_egl)
    monkeypatch.setitem(sys.modules, "glfw", glfw)
    monkeypatch.setattr(wv, "_load_gl", SimpleNamespace)
    window = wv.DesktopWindow(_camera(), Mailbox("images"))
    window.open()
    wanted = glfw.EGL_CONTEXT_API if has_egl else glfw.NATIVE_CONTEXT_API
    assert glfw.context_api == wanted


def test_a_drawn_camera_gets_no_window_from_another_api_than_egl(monkeypatch):
    """Its renderer's EGL context cannot be made beside a GLX one."""
    glfw = Glfw(has_egl=False)
    monkeypatch.setitem(sys.modules, "glfw", glfw)
    window = wv.DesktopWindow(_camera(), Mailbox("images"), egl_only=True)
    with pytest.raises(RuntimeError, match="a window with an EGL context"):
        window.open()
    assert glfw.context_api is None and glfw.terminated


@pytest.mark.parametrize(
    "config, egl_only",
    [("synthetic.yaml", True), ("zed.yaml", False)],
    ids=["drawn", "real"],
)
def test_only_a_drawn_camera_holds_the_window_to_egl(config, egl_only):
    config = AppConfig.load(EXAMPLE_DIR / "configs" / config, display_mode="window")
    assert televiz._make_window(config)._egl_only is egl_only


def test_a_missing_opengl_library_closes_the_window_and_says_so(monkeypatch):
    glfw = Glfw()
    monkeypatch.setitem(sys.modules, "glfw", glfw)

    def no_gl():
        raise OSError("libGL.so.1: cannot open shared object file")

    monkeypatch.setattr(wv, "_load_gl", no_gl)
    window = wv.DesktopWindow(_camera(), Mailbox("images"))
    with pytest.raises(RuntimeError, match="needs the system OpenGL library"):
        window.open()
    assert glfw.terminated and glfw.destroyed == ["window"]


class Idle(Stage):
    def step(self) -> bool:
        self._stop_event.wait(0.002)
        return False


def test_main_thread_work_runs_on_the_calling_thread_and_can_stop_the_run():
    threads = []

    def work():
        threads.append(threading.current_thread())
        return len(threads) < 5

    # With its own stop event the run leaves the process's signals alone.
    # The run time bounds the test should the work never be called.
    assert Pipeline([Idle("idle")]).run_until_interrupt(
        stop_event=threading.Event(), main_thread_work=work, max_runtime_s=5.0
    )
    assert threads == [threading.current_thread()] * 5


def test_failing_main_thread_work_stops_the_stages_before_it_propagates():
    stage = Idle("idle")
    shutdown = []

    def work():
        raise ValueError("the window broke")

    with pytest.raises(ValueError, match="the window broke"):
        Pipeline([stage]).run_until_interrupt(
            stop_event=threading.Event(),
            on_shutdown=lambda: shutdown.append(True),
            main_thread_work=work,
            max_runtime_s=5.0,
        )
    # Left running, the stage's thread would keep the interpreter alive.
    assert shutdown == [True]
    assert not any(t.name == "idle" and t.is_alive() for t in threading.enumerate())


# -- the headset session's GPU ----------------------------------------------------


class _Session:
    def __init__(self, cuda_device_id):
        self.cuda_device_id = cuda_device_id
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


@pytest.fixture
def stages_on_device_0(monkeypatch):
    cupy = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)))
    monkeypatch.setitem(sys.modules, "cupy", cupy)


def test_a_display_on_the_stages_gpu_is_accepted(stages_on_device_0):
    session = _Session(cuda_device_id=0)
    televiz._require_same_gpu(session)
    assert not session.destroyed


def test_a_display_on_another_gpu_stops_the_app(stages_on_device_0):
    session = _Session(cuda_device_id=1)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        televiz._require_same_gpu(session)
    assert session.destroyed
