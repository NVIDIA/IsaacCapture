# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the picture sits: camera_viz's lock modes, in a frame that turns
with the camera."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from _app import ZED_SOURCE
from scipy.spatial.transform import Rotation

from isaaccapture_examples.camera_viz import placements as camera_viz_placements
from isaaccapture_examples.camera_viz.placements import (
    PlacementConfig as CameraVizPlacement,
)
from isaaccapture_examples.televiz.pipeline.config import (
    LOCK_MODES,
    AppConfig,
    ConfigError,
    PlacementConfig,
)
from isaaccapture_examples.televiz.pipeline.messages import CameraModel
from isaaccapture_examples.televiz.render.placement import (
    CameraPlacement,
    placement_config,
    true_size,
)
from isaaccapture_examples.televiz.render.viewpoint import quat_wxyz

MODEL = CameraModel(1280, 720, 800.0, 800.0, 639.5, 359.5)
EYE = np.array([0.2, 1.6, -0.3])
LEVEL = np.eye(3)
AHEAD = np.array([0.0, 0.0, -1.0])  # a level head or camera looks along -z


def yaw(deg: float) -> np.ndarray:
    """A turn to the left by ``deg`` about the vertical."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def pitch(deg: float) -> np.ndarray:
    """A tilt upward by ``deg``."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def placement(lock_mode: str, clock=None, **settings) -> CameraPlacement:
    """``clock``: a one-element list, the time the lazy rule goes by."""
    section = PlacementConfig(lock_mode=lock_mode, **settings)
    config = placement_config(section, MODEL)
    if clock is None:
        return CameraPlacement(lock_mode, config)
    return CameraPlacement(lock_mode, config, clock=lambda: clock[0])


@pytest.mark.parametrize("lock_mode", LOCK_MODES)
def test_a_seated_picture_is_straight_ahead_of_a_level_camera(lock_mode):
    plane = placement(lock_mode).update(EYE, LEVEL, LEVEL)
    np.testing.assert_allclose(plane.centre, EYE + 2.0 * AHEAD, atol=1e-9)
    np.testing.assert_allclose(plane.rotation, LEVEL, atol=1e-9)
    assert plane.size_meters == pytest.approx(true_size(MODEL, 2.0))


@pytest.mark.parametrize("lock_mode", ["world", "gimbal", "lazy"])
def test_the_picture_turns_with_the_camera_and_not_with_the_head(lock_mode):
    placed = placement(lock_mode)
    placed.update(EYE, LEVEL, LEVEL)
    camera = yaw(30.0) @ pitch(-10.0)
    for head in (LEVEL, yaw(20.0), yaw(-25.0) @ pitch(15.0)):
        plane = placed.update(EYE, head, camera)
        np.testing.assert_allclose(
            plane.centre, EYE + camera @ (2.0 * AHEAD), atol=1e-9
        )
        np.testing.assert_allclose(plane.rotation, camera, atol=1e-9)


def test_head_locked_the_picture_stays_before_the_eyes_whatever_the_camera_does():
    placed = placement("head")
    placed.update(EYE, LEVEL, LEVEL)
    head = yaw(40.0) @ pitch(-15.0)
    plane = placed.update(EYE, head, yaw(-70.0) @ pitch(20.0))
    np.testing.assert_allclose(plane.centre, EYE + head @ (2.0 * AHEAD), atol=1e-9)
    np.testing.assert_allclose(plane.rotation, head, atol=1e-9)


def test_gimbal_follows_the_eye_and_world_stays_where_it_was_seated():
    step = np.array([0.4, -0.1, 0.3])
    camera = yaw(25.0)
    follows, stays = placement("gimbal"), placement("world")
    for placed in (follows, stays):
        placed.update(EYE, LEVEL, LEVEL)
    moved = follows.update(EYE + step, LEVEL, camera)
    np.testing.assert_allclose(
        moved.centre, EYE + step + camera @ (2.0 * AHEAD), atol=1e-9
    )
    # Seated about where the eye was: the operator walks up to it.
    still = stays.update(EYE + step, LEVEL, camera)
    np.testing.assert_allclose(still.centre, EYE + camera @ (2.0 * AHEAD), atol=1e-9)


def test_a_seat_puts_the_picture_back_on_the_cameras_axis_about_the_eye():
    placed = placement("world")
    placed.update(EYE, LEVEL, LEVEL)
    there = EYE + np.array([1.0, 0.0, 2.0])
    camera = yaw(-50.0)
    placed.seat()
    plane = placed.update(there, yaw(35.0), camera)  # wherever the head looks
    np.testing.assert_allclose(plane.centre, there + camera @ (2.0 * AHEAD), atol=1e-9)


@pytest.fixture
def clock():
    """The time the lazy rule goes by, for a test to turn."""
    return [100.0]


def came_back(placed, clock, eye, head, camera):
    """Step through the lazy rule's delay and glide; the plane after them."""
    placed.update(eye, head, camera)  # no longer in front: the delay starts
    clock[0] += 0.6
    placed.update(eye, head, camera)  # past the delay: the glide begins
    clock[0] += 0.4
    return placed.update(eye, head, camera)


def test_lazy_brings_back_a_picture_the_operator_has_looked_away_from(clock):
    placed = placement("lazy", clock, reposition_delay_s=0.5, transition_duration_s=0.2)
    placed.update(EYE, LEVEL, LEVEL)
    away = yaw(60.0)
    placed.update(EYE, away, LEVEL)  # looks away: the delay starts
    clock[0] += 0.4
    held = placed.update(EYE, away, LEVEL)
    np.testing.assert_allclose(held.centre, EYE + 2.0 * AHEAD, atol=1e-9)
    clock[0] += 0.2
    placed.update(EYE, away, LEVEL)  # past the delay: the glide begins
    clock[0] += 0.1
    halfway = placed.update(EYE, away, LEVEL)
    np.testing.assert_allclose(
        halfway.centre, EYE + yaw(30.0) @ (2.0 * AHEAD), atol=1e-9
    )
    clock[0] += 0.2
    back = placed.update(EYE, away, LEVEL)
    np.testing.assert_allclose(back.centre, EYE + away @ (2.0 * AHEAD), atol=1e-9)
    np.testing.assert_allclose(back.rotation, away, atol=1e-9)


def test_lazy_leaves_a_picture_the_operator_follows_with_the_camera(clock):
    """It is the picture on display that is looked at, not its seat."""
    placed = placement("lazy", clock)
    placed.update(EYE, LEVEL, LEVEL)
    turned = yaw(80.0)  # the camera turns, and the operator's head with it
    for _ in range(5):
        clock[0] += 0.5
        plane = placed.update(EYE, turned, turned)
        np.testing.assert_allclose(
            plane.centre, EYE + turned @ (2.0 * AHEAD), atol=1e-9
        )


def test_lazy_brings_back_a_picture_the_camera_has_turned_away(clock):
    """The head did not follow the camera, so the picture left it."""
    placed = placement("lazy", clock)
    placed.update(EYE, LEVEL, LEVEL)
    back = came_back(placed, clock, EYE, LEVEL, yaw(20.0))
    np.testing.assert_allclose(back.centre, EYE + 2.0 * AHEAD, atol=1e-9)
    np.testing.assert_allclose(back.rotation, LEVEL, atol=1e-9)
    # From there it turns with the camera again.
    on = placed.update(EYE, LEVEL, yaw(25.0))
    np.testing.assert_allclose(on.centre, EYE + yaw(5.0) @ (2.0 * AHEAD), atol=1e-9)


def test_a_lazy_glide_ends_in_front_though_the_camera_moved_on(clock):
    """The camera turns away, and back while the picture glides: where the
    glide set out for is then no longer in front of the operator."""
    placed = placement("lazy", clock, reposition_delay_s=0.5, transition_duration_s=0.2)
    placed.update(EYE, LEVEL, LEVEL)
    placed.update(EYE, LEVEL, yaw(30.0))  # the camera turns away: the delay starts
    clock[0] += 0.6
    placed.update(EYE, LEVEL, yaw(30.0))  # past the delay: the glide begins
    clock[0] += 0.1
    placed.update(EYE, LEVEL, LEVEL)  # the camera is back, halfway through
    clock[0] += 0.2
    back = placed.update(EYE, LEVEL, LEVEL)
    np.testing.assert_allclose(back.centre, EYE + 2.0 * AHEAD, atol=1e-9)
    np.testing.assert_allclose(back.rotation, LEVEL, atol=1e-9)


def test_a_lazy_glide_ends_about_where_the_operator_then_is(clock):
    placed = placement("lazy", clock, reposition_delay_s=0.5, transition_duration_s=0.2)
    placed.update(EYE, LEVEL, LEVEL)
    away = yaw(60.0)
    placed.update(EYE, away, LEVEL)  # looks away: the delay starts
    clock[0] += 0.6
    placed.update(EYE, away, LEVEL)  # past the delay: the glide begins
    there = EYE + np.array([0.3, 0.0, 0.1])  # a step while it glides
    clock[0] += 0.3
    back = placed.update(there, away, LEVEL)
    np.testing.assert_allclose(back.centre, there + away @ (2.0 * AHEAD), atol=1e-9)


def test_a_lazy_glide_keeps_its_way_round_as_its_end_passes_behind(clock):
    placed = placement("lazy", clock, reposition_delay_s=0.5, transition_duration_s=0.2)
    placed.update(EYE, LEVEL, LEVEL)
    placed.update(EYE, yaw(179.0), LEVEL)  # looks almost straight behind
    clock[0] += 0.6
    placed.update(EYE, yaw(179.0), LEVEL)  # the glide begins, round to the left
    clock[0] += 0.1
    halfway = placed.update(EYE, yaw(181.0), LEVEL)  # the head turns on, past behind
    np.testing.assert_allclose(
        halfway.centre, EYE + yaw(90.5) @ (2.0 * AHEAD), atol=1e-9
    )


def test_lazy_leaves_a_picture_that_is_still_near_enough(clock):
    """Half a metre from where it would be seated now is the default."""
    placed = placement("lazy", clock)
    placed.update(EYE, LEVEL, LEVEL)
    near = came_back(placed, clock, EYE, LEVEL, yaw(14.0))
    np.testing.assert_allclose(near.centre, EYE + yaw(14.0) @ (2.0 * AHEAD), atol=1e-9)


def test_lazy_goes_by_the_look_away_angle_alone_without_a_distance(clock):
    placed = placement("lazy", clock, reposition_distance=0.0)
    placed.update(EYE, LEVEL, LEVEL)
    stays = came_back(placed, clock, EYE, LEVEL, yaw(40.0))
    np.testing.assert_allclose(stays.centre, EYE + yaw(40.0) @ (2.0 * AHEAD), atol=1e-9)
    back = came_back(placed, clock, EYE, LEVEL, yaw(50.0))
    np.testing.assert_allclose(back.centre, EYE + 2.0 * AHEAD, atol=1e-9)


def test_lazy_brings_the_picture_back_level_under_a_tilted_camera(clock):
    """In front of the operator at the camera's tilt, and not rolled."""
    placed = placement("lazy", clock)
    down = pitch(-30.0)
    placed.update(EYE, LEVEL, down)
    left = yaw(60.0)
    back = came_back(placed, clock, EYE, left, down)
    np.testing.assert_allclose(
        back.centre, EYE + left @ down @ (2.0 * AHEAD), atol=1e-9
    )
    np.testing.assert_allclose(back.rotation, left @ down, atol=1e-9)
    assert back.rotation[1, 0] == pytest.approx(0.0, abs=1e-12)  # its x is level


def test_lazy_swings_about_the_operator_after_a_walk(clock):
    """It comes back about where the eye then is, and turns about there."""
    placed = placement("lazy", clock)
    placed.update(EYE, LEVEL, LEVEL)
    there = EYE + np.array([3.0, 0.0, 0.0])
    back = came_back(placed, clock, there, LEVEL, LEVEL)
    np.testing.assert_allclose(back.centre, there + 2.0 * AHEAD, atol=1e-9)
    turned = yaw(20.0)  # the camera, and the head with it
    on = placed.update(there, turned, turned)
    np.testing.assert_allclose(on.centre, there + turned @ (2.0 * AHEAD), atol=1e-9)


@pytest.mark.parametrize("lock_mode", ["world", "gimbal", "lazy"])
def test_a_picture_set_to_the_side_stays_level_under_a_tilted_camera(lock_mode):
    """It is turned to face the operator about the vertical."""
    down = pitch(-30.0)
    plane = placement(lock_mode, offset_x=0.5).update(EYE, LEVEL, down)
    np.testing.assert_allclose(
        plane.centre, EYE + down @ np.array([0.5, 0.0, -2.0]), atol=1e-9
    )
    assert plane.rotation[1, 0] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(
        plane.rotation, yaw(-math.degrees(math.atan2(0.5, 2.0))) @ down, atol=1e-9
    )


@pytest.mark.parametrize("lock_mode", LOCK_MODES)
def test_without_stabilization_the_picture_is_where_camera_viz_puts_it(lock_mode):
    placed = placement(lock_mode)
    placed.set_stabilized(False)
    theirs = camera_viz_placements.build(lock_mode, placed.config)
    walk = [  # the eye, the head, and a camera that turns as it likes
        (EYE, yaw(30.0) @ pitch(-10.0), yaw(-80.0)),
        (EYE + [0.3, 0.0, -0.2], yaw(45.0), yaw(120.0) @ pitch(40.0)),
        (EYE + [1.0, 0.1, 0.5], yaw(-20.0) @ pitch(15.0), LEVEL),
    ]
    for eye, head, camera in walk:
        plane = placed.update(eye, head, camera)
        want = theirs.update(tuple(eye), tuple(quat_wxyz(head)))
        w, x, y, z = want.orientation
        np.testing.assert_allclose(plane.centre, want.position, atol=1e-9)
        np.testing.assert_allclose(
            plane.rotation, Rotation.from_quat([x, y, z, w]).as_matrix(), atol=1e-9
        )
        assert plane.size_meters == want.size_meters


def test_switching_the_stabilization_seats_the_picture_anew():
    placed = placement("world")
    placed.update(EYE, LEVEL, LEVEL)
    there, head, camera = EYE + np.array([1.0, 0.0, 2.0]), yaw(35.0), yaw(-50.0)
    placed.set_stabilized(False)
    off = placed.update(there, head, camera)  # in front of the head
    np.testing.assert_allclose(off.centre, there + head @ (2.0 * AHEAD), atol=1e-9)
    placed.set_stabilized(True)
    on = placed.update(there, head, camera)  # on the camera's axis
    np.testing.assert_allclose(on.centre, there + camera @ (2.0 * AHEAD), atol=1e-9)


def test_a_lock_mode_and_a_size_set_without_stabilization_leave_it_off():
    placed = placement("gimbal")
    placed.set_stabilized(False)
    placed.set_lock_mode("lazy")
    placed.retune(dataclasses.replace(placed.config, size_meters=(1.0, 0.5)))
    head = yaw(20.0)
    plane = placed.update(EYE, head, yaw(-90.0))
    assert not placed.stabilized and plane.size_meters == (1.0, 0.5)
    np.testing.assert_allclose(plane.centre, EYE + head @ (2.0 * AHEAD), atol=1e-9)


def test_a_picture_of_a_given_size_looks_smaller_from_farther_away():
    near = placement("gimbal", size=[1.6, 0.9], distance=2.0).update(EYE, LEVEL, LEVEL)
    far = placement("gimbal", size=[1.6, 0.9], distance=4.0).update(EYE, LEVEL, LEVEL)
    assert near.size_meters == far.size_meters == (1.6, 0.9)
    np.testing.assert_allclose(far.centre, EYE + 4.0 * AHEAD, atol=1e-9)


def test_a_picture_whose_size_is_left_out_covers_the_cameras_field_of_view():
    for distance in (1.0, 2.0, 5.0):
        width, height = placement("gimbal", distance=distance).config.size_meters
        assert 2.0 * math.atan(width / 2.0 / distance) == pytest.approx(
            2.0 * math.atan(MODEL.width / 2.0 / MODEL.fx)
        )
        assert height / width == pytest.approx(MODEL.height / MODEL.width)


def test_offsets_shift_the_picture_in_the_cameras_frame():
    placed = placement("gimbal", offset_x=0.5, offset_y=-0.25)
    camera = yaw(90.0)
    plane = placed.update(EYE, LEVEL, camera)
    np.testing.assert_allclose(
        plane.centre, EYE + camera @ np.array([0.5, -0.25, -2.0]), atol=1e-9
    )


def test_a_retune_resizes_the_picture_where_it_sits():
    placed = placement("world")
    placed.update(EYE, LEVEL, LEVEL)
    placed.retune(dataclasses.replace(placed.config, size_meters=(1.0, 0.5)))
    plane = placed.update(EYE + 0.3, LEVEL, LEVEL)
    assert plane.size_meters == (1.0, 0.5)
    np.testing.assert_allclose(plane.centre, EYE + 2.0 * AHEAD, atol=1e-9)


def test_the_placement_keys_are_camera_viz_s():
    """The section is passed on to camera_viz's placement by name."""
    ours = {f.name for f in dataclasses.fields(PlacementConfig)}
    theirs = {f.name for f in dataclasses.fields(CameraVizPlacement)}
    assert ours - {"lock_mode", "size", "stereo_plane_distance_cm"} == theirs - {
        "size_meters"
    }


@pytest.mark.parametrize(
    "section, complaint",
    [
        (
            "{lock_mode: sticky}",
            r"placement\.lock_mode must be world\|head\|gimbal\|lazy",
        ),
        ("{size: 2.0}", r"placement\.size takes \[width, height\]"),
        ("{size: [1.6, 0]}", r"placement\.size takes \[width, height\]"),
        ("{size: [1.6, 0.9, 1]}", r"placement\.size takes \[width, height\]"),
        ("{distance: '2'}", r"placement\.distance takes a number, got '2'"),
        (
            "{look_away_angle_deg: 200}",
            r"placement\.look_away_angle_deg must be within 0\.\.180",
        ),
        (
            "{reposition_delay_s: -1}",
            r"placement\.reposition_delay_s must be 0 or above",
        ),
        (
            "{stereo_plane_distance_cm: 20}",
            r"placement\.stereo_plane_distance_cm must be within -10\.\.10",
        ),
    ],
)
def test_a_placement_the_picture_cannot_take_is_refused(tmp_path, section, complaint):
    path = tmp_path / "televiz.yaml"
    path.write_text(ZED_SOURCE + f"placement: {section}\n")
    with pytest.raises(ConfigError, match=complaint):
        AppConfig.load(path)


def test_a_placement_that_cannot_be_imported_says_what_installs_it(monkeypatch):
    """camera_viz itself, or a package its placements import."""
    import builtins

    from isaaccapture_examples.televiz.pipeline.config import CAMERA_VIZ_INSTALL
    from isaaccapture_examples.televiz.render import placement as module

    real = builtins.__import__

    def no_camera_viz(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "isaaccapture_examples.camera_viz" and "placements" in fromlist:
            raise ImportError("No module named 'scipy'")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", no_camera_viz)
    with pytest.raises(ConfigError) as refused:
        module.camera_viz_placements()
    assert "cannot be imported here" in str(refused.value)
    assert CAMERA_VIZ_INSTALL in str(refused.value)
    assert "No module named 'scipy'" in str(refused.value)


def test_an_unknown_lock_mode_is_refused_by_the_placement_too():
    with pytest.raises(ConfigError, match=r"placement\.lock_mode"):
        CameraPlacement("sticky", placement_config(PlacementConfig(), MODEL))
