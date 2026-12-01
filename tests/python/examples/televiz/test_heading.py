# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Heading (pipeline/heading.py): one definition for heads and cameras, taken
from the pose's right axis, and what the Viewpoint does when it is undefined.

``forward_axis_yaw`` below is the other obvious rule, the heading taken
from the forward axis, which the right-axis rule is compared against.
"""

import logging
import math

import numpy as np
import pytest

from isaaccapture_examples.televiz.pipeline.actions import (
    SOURCE_CONTROLLER,
    Action,
    ActionStream,
)
from isaaccapture_examples.televiz.pipeline.config import ViewpointConfig
from isaaccapture_examples.televiz.pipeline.heading import heading_rad, rot_y
from isaaccapture_examples.televiz.render.viewpoint import Viewpoint, yaw_only

XR_FORWARD = np.array([0.0, 0.0, -1.0])  # an XR head looks along -Z
OPTICAL_FORWARD = np.array([0.0, 0.0, 1.0])  # an optical camera looks along +Z


def rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, at=(0.0, 0.0, 0.0)):
    """Turned by yaw about the vertical, then pitched about its own right
    axis, then rolled about its own forward axis."""
    T = np.eye(4)
    T[:3, :3] = (
        rot_y(math.radians(yaw_deg))
        @ rot_x(math.radians(pitch_deg))
        @ rot_z(math.radians(roll_deg))
    )
    T[:3, 3] = at
    return T


def forward_axis_yaw(T, forward):
    """The forward axis, projected onto the horizontal."""
    f = T[:3, :3] @ forward
    fh = np.array([f[0], 0.0, f[2]])
    fh /= np.linalg.norm(fh)
    return math.atan2(
        forward[2] * fh[0] - forward[0] * fh[2], forward[0] * fh[0] + forward[2] * fh[2]
    )


def angle_between(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


# -- the definition -------------------------------------------------------------


@pytest.mark.parametrize("yaw", [-179.0, -90.0, -30.0, 0.0, 12.5, 90.0, 180.0])
def test_a_turn_about_the_vertical_is_the_heading(yaw):
    assert angle_between(heading_rad(pose(yaw_deg=yaw)), math.radians(yaw)) < 1e-12


@pytest.mark.parametrize("pitch", [-90.0, -89.0, -60.0, -1.0, 0.0, 30.0, 75.0, 90.0])
def test_looking_up_or_down_does_not_change_the_heading(pitch):
    """All the way to straight down, where the forward axis has no
    horizontal direction left."""
    assert (
        angle_between(
            heading_rad(pose(yaw_deg=40.0, pitch_deg=pitch)), math.radians(40.0)
        )
        < 1e-12
    )


@pytest.mark.parametrize(
    "forward", [XR_FORWARD, OPTICAL_FORWARD], ids=["xr head", "optical camera"]
)
def test_without_roll_it_is_mains_heading(forward):
    """Heads and cameras that are not rolled keep the heading they had:
    the two rules agree to rounding."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        T = pose(yaw_deg=rng.uniform(-180, 180), pitch_deg=rng.uniform(-80, 80))
        assert angle_between(heading_rad(T), forward_axis_yaw(T, forward)) < 1e-12


def neck_pose(yaw_deg, roll_deg, pitch_deg):
    """A camera on a neck whose joints are yaw, then roll, then pitch (the
    order of pipeline/neck_fk.py): pitch turns about the camera's own right
    axis, last."""
    return (
        rot_y(math.radians(yaw_deg))
        @ rot_z(math.radians(roll_deg))
        @ rot_x(math.radians(pitch_deg))
    )


@pytest.mark.parametrize(
    "roll, pitch", [(5, 10), (10, 30), (10, 60), (20, 45), (30, 60), (-25, 80)]
)
def test_on_a_neck_that_pitches_last_the_heading_is_the_yaw_joint(roll, pitch):
    """Whatever the roll and pitch. The forward-axis heading is off here,
    by 5.7 degrees at 10 of roll and 30 of pitch, 16.7 at 10 and 60."""
    T = neck_pose(35.0, roll, -pitch)
    assert angle_between(heading_rad(T), math.radians(35.0)) < 1e-12
    assert (
        math.degrees(angle_between(forward_axis_yaw(T, XR_FORWARD), math.radians(35.0)))
        > 0.5
    )


@pytest.mark.parametrize(
    "roll, pitch, differs_by_deg",
    [(5, 10, 0.9), (10, 30, 5.0), (10, 60, 8.7), (20, 45, 14.4), (30, 60, 26.6)],
)
def test_pitched_and_then_rolled_about_the_gaze_it_differs_from_mains(
    roll, pitch, differs_by_deg
):
    """The other way to be tilted both ways (``pose``: pitched first, then
    rolled about the direction of gaze). There the forward-axis heading is
    the gaze's and this one moves away from it, by
    atan(tan(roll) * sin(pitch))."""
    T = pose(yaw_deg=20.0, pitch_deg=-pitch, roll_deg=roll)
    assert angle_between(forward_axis_yaw(T, XR_FORWARD), math.radians(20.0)) < 1e-12
    difference = math.degrees(angle_between(heading_rad(T), math.radians(20.0)))
    assert difference == pytest.approx(differs_by_deg, abs=0.05)
    expected = math.degrees(
        math.atan(math.tan(math.radians(roll)) * math.sin(math.radians(pitch)))
    )
    assert difference == pytest.approx(expected, abs=1e-9)


def test_roll_alone_or_pitch_alone_changes_nothing_between_the_two_rules():
    for T in (pose(yaw_deg=20.0, roll_deg=10.0), pose(yaw_deg=20.0, pitch_deg=-30.0)):
        assert angle_between(heading_rad(T), forward_axis_yaw(T, XR_FORWARD)) < 1e-12


def test_the_forward_axis_loses_the_heading_looking_straight_down():
    """A hair either side of straight down, the forward-axis heading flips
    by half a turn; this one does not move."""
    before, after = (
        pose(yaw_deg=40.0, pitch_deg=-89.9),
        pose(yaw_deg=40.0, pitch_deg=-90.1),
    )
    assert math.degrees(angle_between(forward_axis_yaw(before, XR_FORWARD),
                                      forward_axis_yaw(after, XR_FORWARD))) > 179.0  # fmt: skip
    assert angle_between(heading_rad(before), heading_rad(after)) < 1e-12


@pytest.mark.parametrize("roll, defined", [(0.0, True), (80.0, True), (84.0, True), (85.0, False), (90.0, False), (95.0, False), (96.0, True)])  # fmt: skip
def test_rolled_onto_its_side_there_is_no_heading(roll, defined):
    assert math.isfinite(heading_rad(pose(yaw_deg=40.0, roll_deg=roll))) is defined


def test_rolled_past_a_quarter_turn_the_heading_is_half_a_turn_away():
    """The rule takes the pose to be upright within a quarter turn. Past
    it (a pose hanging upside down) the heading is defined again, but
    points the other way."""
    upright, upside_down = pose(yaw_deg=30.0), pose(yaw_deg=30.0, roll_deg=180.0)
    assert math.degrees(
        angle_between(heading_rad(upright), heading_rad(upside_down))
    ) == pytest.approx(180.0)


def test_a_pose_with_bad_numbers_has_no_heading():
    T = np.eye(4)
    T[0, 0] = np.nan
    assert math.isnan(heading_rad(T))


def test_it_takes_a_bare_rotation_too():
    assert heading_rad(rot_y(0.3)) == pytest.approx(0.3)


def test_yaw_only_keeps_the_heading_and_the_position_and_drops_the_tilt():
    T = pose(yaw_deg=33.0, pitch_deg=-50.0, roll_deg=8.0, at=(1.0, 2.0, 3.0))
    flat = yaw_only(T)
    np.testing.assert_allclose(flat[:3, :3], rot_y(heading_rad(T)), atol=1e-15)
    np.testing.assert_array_equal(flat[:3, 3], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(flat[1, :3], [0.0, 1.0, 0.0])  # upright
    assert not np.isfinite(
        yaw_only(pose(roll_deg=90.0))
    ).all()  # no heading: callers check


# -- the Viewpoint when a heading is missing -------------------------------------


def eyes(head):
    """Both eyes of a head pose, 64 mm apart along its right axis."""
    out = []
    for dx in (-0.032, +0.032):
        T = head.copy()
        T[:3, 3] = head[:3, 3] + head[:3, :3] @ np.array([dx, 0.0, 0.0])
        out.append(T)
    return out


def viewpoint(stream):
    quiet = ViewpointConfig(recenter_on_first_pose=False, auto_relatch=False)
    return Viewpoint(quiet, actions=stream)


UPRIGHT = pose(at=(0.0, 1.5, 0.0))
ON_ITS_SIDE = pose(roll_deg=90.0, at=(0.0, 1.5, 0.0))
CAMERA = np.eye(4)


def test_the_first_anchor_waits_for_a_head_that_has_a_heading():
    vp = viewpoint(ActionStream())
    vp.update(eyes(ON_ITS_SIDE), T_map_from_cam=CAMERA)
    assert vp.anchor_epoch == 0
    assert np.isfinite(vp.T_view_from_map).all()
    vp.update(eyes(UPRIGHT), T_map_from_cam=CAMERA)
    assert vp.anchor_epoch == 1


def test_a_recenter_with_the_head_on_its_side_is_dropped_and_the_next_one_works():
    stream = ActionStream()
    vp = viewpoint(stream)
    vp.update(eyes(UPRIGHT), T_map_from_cam=CAMERA)
    anchor = vp.T_view_from_map.copy()

    stream.post(Action.RECENTER, SOURCE_CONTROLLER)
    vp.update(eyes(ON_ITS_SIDE), T_map_from_cam=CAMERA)
    np.testing.assert_array_equal(
        vp.T_view_from_map, anchor
    )  # nothing moved, nothing NaN

    stream.post(Action.RECENTER, SOURCE_CONTROLLER)
    vp.update(eyes(pose(yaw_deg=30.0, at=(0.2, 1.5, 0.0))), T_map_from_cam=CAMERA)
    assert not np.allclose(vp.T_view_from_map, anchor)
    assert np.isfinite(vp.T_view_from_map).all()


def test_a_dropped_recenter_says_why_once_per_reason(caplog):
    stream = ActionStream()
    vp = viewpoint(stream)
    vp.update(eyes(UPRIGHT))  # no camera pose yet
    with caplog.at_level(
        logging.WARNING, logger="isaaccapture.televiz.render.viewpoint"
    ):
        for head, camera in (
            (UPRIGHT, None),
            (UPRIGHT, None),
            (ON_ITS_SIDE, CAMERA),
            (ON_ITS_SIDE, CAMERA),
        ):
            stream.post(Action.RECENTER, SOURCE_CONTROLLER)
            vp.update(eyes(head), T_map_from_cam=camera)
    assert [r.message for r in caplog.records if "recenter requested" in r.message] == [
        (
            "viewpoint: recenter requested before the head and the camera are both "
            "tracked, ignored"
        ),
        (
            "viewpoint: recenter requested while the head or the camera is rolled onto "
            "its side (it has no heading), ignored"
        ),
    ]


def test_a_recenter_dropped_for_the_cameras_roll_says_so(caplog):
    stream = ActionStream()
    vp = viewpoint(stream)
    vp.update(eyes(UPRIGHT), T_map_from_cam=CAMERA)
    with caplog.at_level(
        logging.WARNING, logger="isaaccapture.televiz.render.viewpoint"
    ):
        stream.post(Action.RECENTER, SOURCE_CONTROLLER)
        vp.update(eyes(UPRIGHT), T_map_from_cam=pose(roll_deg=90.0))
    assert "rolled onto its side" in caplog.text
    assert "baseline is ready" not in caplog.text


def test_the_6dof_latch_does_not_latch_onto_a_pose_on_its_side_either():
    """Its anchor needs no heading, but the lazy pair and the navigator
    that go with every latch do."""
    stream = ActionStream()
    quiet = ViewpointConfig(
        recenter_on_first_pose=False, auto_relatch=False, latch="6dof"
    )
    vp = Viewpoint(quiet, actions=stream)
    vp.update(eyes(ON_ITS_SIDE), T_map_from_cam=CAMERA)
    assert vp.anchor_epoch == 0
    vp.update(eyes(UPRIGHT), T_map_from_cam=CAMERA)
    anchor = vp.T_view_from_map.copy()
    stream.post(Action.RECENTER, SOURCE_CONTROLLER)
    vp.update(
        eyes(pose(yaw_deg=30.0, at=(0.0, 1.5, 0.0))), T_map_from_cam=pose(roll_deg=90.0)
    )
    np.testing.assert_array_equal(vp.T_view_from_map, anchor)


def test_a_recenter_with_the_camera_on_its_side_is_dropped():
    stream = ActionStream()
    vp = viewpoint(stream)
    vp.update(eyes(UPRIGHT), T_map_from_cam=CAMERA)
    anchor = vp.T_view_from_map.copy()
    stream.post(Action.RECENTER, SOURCE_CONTROLLER)
    vp.update(
        eyes(pose(yaw_deg=30.0, at=(0.0, 1.5, 0.0))), T_map_from_cam=pose(roll_deg=90.0)
    )
    np.testing.assert_array_equal(vp.T_view_from_map, anchor)


def test_a_recenter_looking_straight_down_keeps_the_heading():
    """The operator looks down at their hands, the robot's camera down at
    the table, and recenters: the scene must be seated by where each
    faces, as if both were looking level."""

    def recentered(pitch_deg):
        stream = ActionStream()
        vp = viewpoint(stream)
        vp.update(eyes(UPRIGHT), T_map_from_cam=CAMERA)
        stream.post(Action.RECENTER, SOURCE_CONTROLLER)
        head = pose(yaw_deg=25.0, pitch_deg=pitch_deg, at=(0.1, 1.5, 0.2))
        camera = pose(yaw_deg=-40.0, pitch_deg=pitch_deg, at=(1.0, 0.0, 2.0))
        vp.update(eyes(head), T_map_from_cam=camera)
        return vp.T_view_from_map

    level = recentered(0.0)
    for pitch in (-45.0, -80.0, -89.9, -90.0):
        np.testing.assert_allclose(recentered(pitch), level, atol=1e-9)
