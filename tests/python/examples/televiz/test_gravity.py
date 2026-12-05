# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup gravity alignment: what it asks of whoever holds the camera,
and what it says when the camera did not keep still."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from isaaccapture_examples.televiz.stages.gravity import GravityAligner

WINDOW_S = 2.0
FRAME_NS = 20_000_000
G = 9.80665


def _frames(direction_at, count=120, per_frame=4):
    """Frames of a camera whose accelerometer reads ``direction_at(k)``,
    a unit vector, times g at frame ``k``."""
    for k in range(count):
        accel = np.tile(G * np.asarray(direction_at(k), dtype=float), (per_frame, 1))
        yield SimpleNamespace(
            timestamp_ns=k * FRAME_NS, imu_accel=accel, R_cam_from_imu=np.eye(3)
        )


def _measure(direction_at, caplog):
    aligner = GravityAligner(WINDOW_S, np.eye(4))
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz.stages.gravity"):
        for frame in _frames(direction_at):
            if aligner.update(frame) == "ready":
                return aligner.compose(np.eye(3)), caplog.text
    raise AssertionError("the window never closed")


def _tilted(degrees):
    """The reading of a level camera, y down, tilted about its x axis."""
    angle = np.radians(degrees)
    return np.array([0.0, -np.cos(angle), np.sin(angle)])


def test_the_log_asks_for_a_still_camera_when_the_measurement_starts(caplog):
    aligner = GravityAligner(WINDOW_S, np.eye(4))
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz.stages.gravity"):
        frame = next(_frames(lambda k: _tilted(0.0)))
        assert aligner.update(frame) == "wait"
        aligner.update(frame)
    assert caplog.text.count("hold the camera still for 2.0 s") == 1


def test_a_still_camera_is_levelled_without_a_warning(caplog):
    aligned, text = _measure(lambda k: _tilted(20.0), caplog)
    assert "start tilt of 20.0 deg corrected" in text
    assert "the camera turned" not in text
    # The measured down direction ends on the world's +y.
    down_in_camera = -_tilted(20.0)
    np.testing.assert_allclose(
        aligned[:3, :3] @ down_in_camera, [0.0, 1.0, 0.0], atol=1e-9
    )


def test_a_camera_that_turned_while_measured_is_levelled_with_a_warning(caplog):
    # It tips over by 30 degrees during the two seconds.
    aligned, text = _measure(lambda k: _tilted(30.0 * min(k / 100.0, 1.0)), caplog)
    assert aligned is not None
    assert "the camera turned about 15 deg while it was measured" in text
    assert "Restart with the camera still" in text


def test_a_tremor_of_the_hand_is_not_a_warning(caplog):
    _, text = _measure(lambda k: _tilted(1.0 * np.sin(k)), caplog)
    assert "the camera turned" not in text


def test_a_reading_that_is_not_gravity_is_rejected(caplog):
    aligner = GravityAligner(WINDOW_S, np.eye(4))
    with caplog.at_level(logging.WARNING, logger="isaaccapture.televiz.stages.gravity"):
        for frame in _frames(lambda k: 2.0 * _tilted(0.0)):
            if aligner.update(frame) == "ready":
                assert aligner.compose(np.eye(3)) is None
                break
    assert "was the camera moving?" in caplog.text


def test_what_the_imu_queued_before_the_window_is_left_out(caplog):
    """The first batch holds every sample since the camera opened."""

    def frames():
        opening = np.tile(G * _tilted(20.0), (1600, 1))
        yield SimpleNamespace(
            timestamp_ns=0, imu_accel=opening, R_cam_from_imu=np.eye(3)
        )
        for frame in _frames(lambda k: _tilted(0.0)):
            frame.timestamp_ns += FRAME_NS
            yield frame

    aligner = GravityAligner(WINDOW_S, np.eye(4))
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz.stages.gravity"):
        for frame in frames():
            if aligner.update(frame) == "ready":
                aligned = aligner.compose(np.eye(3))
                break
    assert "start tilt of 0.0 deg corrected" in caplog.text
    np.testing.assert_allclose(aligned[:3, :3], np.eye(3), atol=1e-9)


def test_a_camera_without_an_imu_turns_the_alignment_off_at_once(caplog):
    aligner = GravityAligner(WINDOW_S, np.eye(4))
    frame = SimpleNamespace(timestamp_ns=0, imu_accel=None, R_cam_from_imu=None)
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz.stages.gravity"):
        assert aligner.update(frame) == "off"
    assert "the camera has no IMU" in caplog.text


def test_an_imu_that_delivers_nothing_is_waited_for_and_then_given_up(caplog):
    aligner = GravityAligner(WINDOW_S, np.eye(4))
    states = []
    with caplog.at_level(logging.WARNING, logger="isaaccapture.televiz.stages.gravity"):
        for k in range(400):
            frame = SimpleNamespace(
                timestamp_ns=k * FRAME_NS, imu_accel=None, R_cam_from_imu=np.eye(3)
            )
            states.append(aligner.update(frame))
    assert states[0] == "wait" and states[-1] == "off"
    assert "no IMU samples" in caplog.text


def test_a_restarted_measurement_holds_nothing_of_the_one_before(caplog):
    aligner = GravityAligner(WINDOW_S, np.eye(4))
    for frame in _frames(lambda k: _tilted(40.0)):
        if aligner.update(frame) == "ready":
            break
    aligner.restart()
    assert aligner.state == "wait"
    later = 500  # the next frames carry on from where the camera's clock is
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz.stages.gravity"):
        for frame in _frames(lambda k: _tilted(10.0)):
            frame.timestamp_ns += later * FRAME_NS
            if aligner.update(frame) == "ready":
                aligned = aligner.compose(np.eye(3))
                break
    assert "start tilt of 10.0 deg corrected" in caplog.text
    assert "the camera turned" not in caplog.text
    np.testing.assert_allclose(
        aligned[:3, :3] @ -_tilted(10.0), [0.0, 1.0, 0.0], atol=1e-9
    )


def test_a_restart_does_not_begin_the_wait_for_an_imu_again():
    aligner = GravityAligner(WINDOW_S, np.eye(4))
    states = []
    for k in range(400):
        if k in (100, 200, 300):
            aligner.restart()
        frame = SimpleNamespace(
            timestamp_ns=k * FRAME_NS, imu_accel=None, R_cam_from_imu=np.eye(3)
        )
        states.append(aligner.update(frame))
    # Seven seconds from the first frame: the window and the grace period.
    assert states[349] == "wait" and states[350] == "off"


@pytest.mark.parametrize("window_s", [0.5, 2.0])
def test_the_halves_split_at_the_middle_of_the_window(window_s):
    aligner = GravityAligner(window_s, np.eye(4))
    for frame in _frames(lambda k: _tilted(0.0), count=int(window_s * 50)):
        aligner.update(frame)
    first, second = np.linalg.norm(aligner._halves, axis=1)
    assert first > 0 and second > 0 and first == pytest.approx(second, rel=0.1)
