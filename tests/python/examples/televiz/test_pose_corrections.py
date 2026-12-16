# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What is done to a tracker's pose before it is published
(stages/pose_corrections.py), run frame by frame without a tracker."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from isaaccapture_examples.televiz.pipeline.config import CorrectionsConfig
from isaaccapture_examples.televiz.pipeline.messages import PoseFlags, TrackedFrame
from isaaccapture_examples.televiz.stages.pose_corrections import (
    RECENTER_GRAVITY_S,
    PoseCorrections,
)
from isaaccapture_examples.televiz.stages.pose_cuvslam import WORLD_ALIGN

FRAME_NS = 33_333_333
LOGGER = "isaaccapture.televiz.stages.pose_corrections"


def pose(x=0.0, tilt_deg=0.0):
    """A camera pose at ``x``, pitched ``tilt_deg`` about its x axis."""
    a = np.radians(tilt_deg)
    T = np.eye(4)
    T[:3, :3] = [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    T[0, 3] = x
    return T


def frame(n, odometry=None, slam=None, accel=None, imu=None):
    """``imu`` says whether the camera has one; by default, when the frame
    carries samples."""
    has_imu = accel is not None if imu is None else imu
    return TrackedFrame(
        timestamp_ns=n * FRAME_NS,
        odometry=odometry,
        slam=slam,
        imu_accel=accel,
        R_cam_from_imu=np.eye(3) if has_imu else None,
    )


def no_imu():
    return PoseCorrections(CorrectionsConfig(gravity_align_s=0.0), WORLD_ALIGN)


def test_without_an_imu_the_first_pose_is_published_at_once():
    out = no_imu().apply(frame(0, odometry=pose(x=0.5)))
    c2w, flags = out
    np.testing.assert_allclose(c2w, WORLD_ALIGN @ pose(x=0.5))
    assert flags == PoseFlags.TRACKING_OK  # the vertical is assumed, not certified


def test_a_lost_frame_publishes_nothing():
    corrections = no_imu()
    assert corrections.apply(frame(0, odometry=None)) is None
    assert corrections.apply(frame(1, odometry=pose())) is not None  # and recovers


def _logged(caplog, text):
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


def test_a_loss_of_tracking_is_reported_when_it_begins_and_when_it_is_over(caplog):
    """Four seconds without a pose: one warning, then one line that says
    how long it lasted."""
    corrections = no_imu()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for n in range(140):
            lost = 5 <= n < 125
            out = corrections.apply(frame(n, odometry=None if lost else pose()))
            assert (out is None) == lost
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "tracking lost: the picture holds its last pose" in warnings[0]
    assert _logged(caplog, "tracking is back after") == [
        "tracking is back after 4.0 s (120 frames without a pose)"
    ]


def test_poses_that_come_by_turns_with_none_are_one_loss(caplog):
    """cuVSLAM on black images gives no pose and the pose it held by turns:
    that is one loss, not one for every second frame."""
    corrections = no_imu()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for n in range(120):
            lost = 5 <= n < 95 and n % 2 == 1
            corrections.apply(frame(n, odometry=None if lost else pose()))
    assert len(_logged(caplog, "tracking lost")) == 1
    assert _logged(caplog, "tracking is back after") == [
        "tracking is back after 3.0 s (45 frames without a pose)"
    ]


def test_a_second_loss_is_reported_again(caplog):
    corrections = no_imu()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for n in range(80):
            lost = n == 5 or 40 <= n < 43
            corrections.apply(frame(n, odometry=None if lost else pose()))
    assert len(_logged(caplog, "tracking lost")) == 2
    assert _logged(caplog, "tracking is back after") == [
        "tracking is back after 0.0 s (1 frame without a pose)",
        "tracking is back after 0.1 s (3 frames without a pose)",
    ]


def test_the_map_corrected_pose_wins_over_odometry():
    c2w, flags = no_imu().apply(frame(0, odometry=pose(x=0.5), slam=pose(x=0.7)))
    np.testing.assert_allclose(c2w, WORLD_ALIGN @ pose(x=0.7))
    assert flags == PoseFlags.TRACKING_OK | PoseFlags.SLAM_CORRECTED


def test_gravity_alignment_holds_then_levels_the_world():
    """A camera pitched 20 degrees at start: nothing is published during the
    window, then the published pose shows that pitch against a level world."""
    tilt = 20.0
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=1.0), WORLD_ALIGN)
    # At rest the accelerometer reads the upward reaction. The camera's
    # y axis is down, so a level camera reads -9.81 on y; pitched, the
    # reading turns with it.
    a = np.radians(tilt)
    up_in_cam = np.array([0.0, -np.cos(a), -np.sin(a)]) * 9.80665
    accel = np.tile(up_in_cam, (4, 1))
    out = None
    for n in range(40):
        out = corrections.apply(frame(n, odometry=pose(), accel=accel))
        if n * FRAME_NS < 1e9:
            assert out is None  # held while measuring
    c2w, flags = out
    assert flags & PoseFlags.GRAVITY_ALIGNED
    # Measured gravity, carried through the published rotation, is map +y.
    gravity_in_cam = -up_in_cam / np.linalg.norm(up_in_cam)
    np.testing.assert_allclose(c2w[:3, :3] @ gravity_in_cam, [0.0, 1.0, 0.0], atol=1e-9)
    # ... so the camera's pitch against the level world is the tilt it had.
    forward = c2w[:3, :3] @ np.array([0.0, 0.0, 1.0])
    assert abs(np.degrees(np.arcsin(forward[1]))) == pytest.approx(tilt, abs=1e-6)


def test_a_camera_without_an_imu_is_published_from_its_first_frame():
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=1.0), WORLD_ALIGN)
    c2w, flags = corrections.apply(frame(0, odometry=pose()))
    assert not flags & PoseFlags.GRAVITY_ALIGNED
    np.testing.assert_allclose(c2w, WORLD_ALIGN @ pose())


def test_an_imu_that_delivers_nothing_is_given_up_and_the_pose_published():
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=1.0), WORLD_ALIGN)
    outs = [corrections.apply(frame(n, odometry=pose(), imu=True)) for n in range(200)]
    assert outs[0] is None  # waits for a first sample
    c2w, flags = outs[-1]  # 6.6 s in: past the window and the grace period
    assert not flags & PoseFlags.GRAVITY_ALIGNED
    np.testing.assert_allclose(c2w, WORLD_ALIGN @ pose())


def test_a_moving_camera_is_not_certified():
    """An average far from 1 g is rejected: the world stays as assumed."""
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=1.0), WORLD_ALIGN)
    accel = np.tile([0.0, -30.0, 0.0], (4, 1))
    outs = [
        corrections.apply(frame(n, odometry=pose(), accel=accel)) for n in range(40)
    ]
    c2w, flags = outs[-1]
    assert not flags & PoseFlags.GRAVITY_ALIGNED
    np.testing.assert_allclose(c2w, WORLD_ALIGN @ pose())


def test_gravity_measured_as_tracking_was_lost_is_measured_again(caplog):
    """The measurement ends on a frame without a pose, and the camera has
    pitched by the time tracking is back. The old measurement no longer
    fits the tracker's rotation, so the vertical comes from a new one."""
    caplog.set_level(logging.INFO, logger=LOGGER)
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=1.0), WORLD_ALIGN)
    g = 9.80665
    a = np.radians(20.0)
    level = np.tile([0.0, -g, 0.0], (4, 1))
    # What the accelerometer reads once the camera has pitched as pose(tilt_deg=20).
    pitched = np.tile([0.0, -g * np.cos(a), g * np.sin(a)], (4, 1))
    outs = {}
    for n in range(80):
        lost = 25 <= n < 46  # the first window closes at frame 31
        turned = n >= 32
        outs[n] = corrections.apply(
            frame(
                n,
                odometry=None if lost else pose(tilt_deg=20.0 if turned else 0.0),
                accel=pitched if turned else level,
            )
        )
    # Nothing until the second window, begun at frame 32, has closed.
    assert all(outs[n] is None for n in range(63))
    # Nothing was shown yet, so the loss is not reported as a picture that holds.
    assert not _logged(caplog, "tracking lost:")
    assert not _logged(caplog, "tracking is back after")
    c2w, flags = outs[79]
    assert flags & PoseFlags.GRAVITY_ALIGNED
    gravity_in_cam = np.array([0.0, np.cos(a), -np.sin(a)])
    np.testing.assert_allclose(c2w[:3, :3] @ gravity_in_cam, [0.0, 1.0, 0.0], atol=1e-9)


# -- a tracker that starts a new map ------------------------------------------

G = 9.80665


def pitched_reading(tilt_deg):
    """What the accelerometer of a camera at rest reads, four samples a
    frame, when the camera is pitched ``tilt_deg`` about its x axis."""
    a = np.radians(tilt_deg)
    return np.tile([0.0, -G * np.cos(a), -G * np.sin(a)], (4, 1))


def gravity_of(c2w, tilt_deg):
    """Where a published pose puts the gravity that reading measures."""
    a = np.radians(tilt_deg)
    return c2w[:3, :3] @ np.array([0.0, np.cos(a), np.sin(a)])


def test_the_first_pose_of_a_new_map_says_so():
    corrections = no_imu()
    corrections.apply(frame(0, odometry=pose(x=0.5)))
    corrections.restart()
    assert corrections.apply(frame(1, odometry=None)) is None
    c2w, flags = corrections.apply(frame(2, odometry=pose()))
    np.testing.assert_allclose(c2w, WORLD_ALIGN @ pose())
    assert flags == PoseFlags.TRACKING_OK | PoseFlags.DISCONTINUITY
    _, flags = corrections.apply(frame(3, odometry=pose(x=0.1)))
    assert flags == PoseFlags.TRACKING_OK


def test_a_measured_up_direction_is_measured_again_in_a_new_map():
    """The first map begins with the camera level and the second with it
    pitched by 20 degrees. The tracker's rotation carried the measured
    gravity into the first map, and it says nothing of the second."""
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=1.0), WORLD_ALIGN)
    for n in range(40):
        first = corrections.apply(frame(n, odometry=pose(), accel=pitched_reading(0)))
    assert first[1] & PoseFlags.GRAVITY_ALIGNED
    corrections.restart()
    outs = [
        corrections.apply(frame(n, odometry=pose(), accel=pitched_reading(20)))
        for n in range(40, 80)
    ]
    assert all(out is None for out in outs[:31])  # held while it is measured again
    c2w, flags = outs[31]
    assert flags & PoseFlags.GRAVITY_ALIGNED and flags & PoseFlags.DISCONTINUITY
    np.testing.assert_allclose(gravity_of(c2w, 20), [0.0, 1.0, 0.0], atol=1e-9)
    assert not outs[32][1] & PoseFlags.DISCONTINUITY


def test_a_refused_measurement_is_made_again_in_a_new_map():
    """The camera moved while gravity was measured, so nothing was
    certified. A recenter is the next chance to measure it."""
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=1.0), WORLD_ALIGN)
    moving = 3.0 * pitched_reading(0)  # not gravity: three times its size
    outs = [
        corrections.apply(frame(n, odometry=pose(), accel=moving)) for n in range(40)
    ]
    published = [out for out in outs if out is not None]
    assert published and not published[-1][1] & PoseFlags.GRAVITY_ALIGNED
    corrections.restart()
    outs = [
        corrections.apply(frame(n, odometry=pose(), accel=pitched_reading(0)))
        for n in range(40, 80)
    ]
    published = [out for out in outs if out is not None]
    assert published[0][1] & PoseFlags.GRAVITY_ALIGNED


def held_frames(corrections, numbers, tilt_deg):
    """How many of the frames ``numbers`` are held before one is published,
    and what that one publishes."""
    held = 0
    for n in numbers:
        out = corrections.apply(
            frame(n, odometry=pose(), accel=pitched_reading(tilt_deg))
        )
        if out is not None:
            return held, out
        held += 1
    raise AssertionError("nothing was published")


def test_a_restart_may_measure_the_up_direction_over_a_shorter_window():
    """As the operator's recenter asks for. The camera is level in the first
    map and pitched by 20 degrees when the second begins."""
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=2.0), WORLD_ALIGN)
    held, _ = held_frames(corrections, range(100), 0)
    assert 2.0 <= held * FRAME_NS / 1e9 < 2.1
    corrections.restart(RECENTER_GRAVITY_S)
    held, (c2w, flags) = held_frames(corrections, range(100, 200), 20)
    assert RECENTER_GRAVITY_S <= held * FRAME_NS / 1e9 < RECENTER_GRAVITY_S + 0.1
    assert flags & PoseFlags.GRAVITY_ALIGNED and flags & PoseFlags.DISCONTINUITY
    np.testing.assert_allclose(gravity_of(c2w, 20), [0.0, 1.0, 0.0], atol=1e-9)
    # A restart that names no window measures over the config's again.
    corrections.restart()
    held, _ = held_frames(corrections, range(200, 300), 0)
    assert 2.0 <= held * FRAME_NS / 1e9 < 2.1


def test_a_restart_never_measures_for_longer_than_the_config_says():
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=0.2), WORLD_ALIGN)
    held_frames(corrections, range(50), 0)
    corrections.restart(RECENTER_GRAVITY_S)
    held, _ = held_frames(corrections, range(50, 100), 0)
    assert 0.2 <= held * FRAME_NS / 1e9 < 0.3


def test_a_measurement_under_way_when_a_new_map_begins_is_begun_again():
    """Half a second level, then the stream starts over with the camera
    pitched: one window must not average the two."""
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=1.0), WORLD_ALIGN)
    outs = {}
    for n in range(60):
        if n == 15:
            corrections.restart()
        tilt = 0 if n < 15 else 20
        outs[n] = corrections.apply(
            frame(n, odometry=pose(), accel=pitched_reading(tilt))
        )
    assert all(outs[n] is None for n in range(46))  # a full window after frame 15
    np.testing.assert_allclose(gravity_of(outs[46][0], 20), [0.0, 1.0, 0.0], atol=1e-9)


def test_a_looping_recording_whose_imu_is_silent_is_not_kept_waiting_by_its_restarts():
    """Gravity alignment is on and no sample ever comes. The wait for the
    IMU ends as it does without restarts, and later restarts hold nothing."""
    corrections = PoseCorrections(CorrectionsConfig(gravity_align_s=1.0), WORLD_ALIGN)
    outs = {}
    for n in range(300):
        if n and n % 90 == 0:
            corrections.restart()  # every three seconds
        outs[n] = corrections.apply(frame(n, odometry=pose(), imu=True))
    first = min(n for n, out in outs.items() if out is not None)
    assert 6.0 <= first * FRAME_NS / 1e9 < 6.1  # the window and the grace period
    assert all(outs[n] is not None for n in range(first, 300))
    assert not outs[299][1] & PoseFlags.GRAVITY_ALIGNED
