# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tracker stage (stages/pose_cuvslam.py), stepped frame by frame with
a stand-in for cuVSLAM."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from isaaccapture_examples.televiz.pipeline.actions import Action, ActionStream
from isaaccapture_examples.televiz.pipeline.config import CorrectionsConfig, PoseConfig
from isaaccapture_examples.televiz.pipeline.mailbox import Mailbox
from isaaccapture_examples.televiz.pipeline.messages import (
    CameraModel,
    PoseFlags,
    StereoFrame,
)
from isaaccapture_examples.televiz.stages import pose_cuvslam

FRAME_NS = 33_333_333
STEP_M = 0.1
# Narrow enough that the stage tracks the pair as it is.
MODEL = CameraModel(width=640, height=400, fx=300.0, fy=300.0, cx=320.0, cy=200.0)


class Tracker:
    """Stands in for cuVSLAM. It moves ``STEP_M`` along x with every frame
    it tracks, from where it was built, and has no pose for the frames
    whose number is in ``lost``."""

    def __init__(self, first: StereoFrame, lost) -> None:
        self.first = first
        self._lost = lost
        self._tracked = 0

    def track(self, timestamp_ns, images):
        x = STEP_M * self._tracked
        self._tracked += 1
        if timestamp_ns // FRAME_NS in self._lost:
            return SimpleNamespace(world_from_rig=None), None
        pose = SimpleNamespace(rotation=(0.0, 0.0, 0.0, 1.0), translation=(x, 0.0, 0.0))
        return SimpleNamespace(world_from_rig=SimpleNamespace(pose=pose)), None


class Rig:
    """The stage between a frames mailbox and a pose mailbox, with every
    tracker it builds in ``trackers``."""

    def __init__(self, monkeypatch, lost=(), gravity_align_s=0.0):
        self.trackers = []

        def make_tracker(frame, mode, sync=False):
            self.trackers.append(Tracker(frame, lost))
            return self.trackers[-1]

        monkeypatch.setattr(pose_cuvslam, "make_tracker", make_tracker)
        monkeypatch.setattr(pose_cuvslam.CuvslamPoseStage, "STEP_WAIT_S", 0.0)
        self.frames = Mailbox("frames")
        self.poses = Mailbox("poses", history_size=64)
        self.actions = ActionStream()  # its own: no other test's presses
        self.stage = pose_cuvslam.CuvslamPoseStage(
            PoseConfig(mode="vo"),
            self.frames,
            self.poses,
            corrections=CorrectionsConfig(gravity_align_s=gravity_align_s),
            actions=self.actions,
        )

    def publish(self, n, **fields):
        self.frames.publish(
            StereoFrame(
                left=None,
                right=None,
                timestamp_ns=n * FRAME_NS,
                seq=n,
                left_model=MODEL,
                baseline_m=0.07,
                **fields,
            )
        )

    def track(self, n, **fields):
        """Frame ``n`` through the stage. Returns the pose published for
        it, or None."""
        self.publish(n, **fields)
        assert self.stage.step() is True
        return self.pose_of(n)

    def pose_of(self, n):
        for sample, _ in self.poses.newer_than(0):
            if sample.timestamp_ns == n * FRAME_NS:
                return sample
        return None


def x_of(sample) -> float:
    """How far along the tracker's x axis a published pose is."""
    return float(
        (np.linalg.inv(pose_cuvslam.WORLD_ALIGN) @ sample.T_map_from_cam)[0, 3]
    )


def tracked(sample) -> bool:
    """Whether a published pose is the tracker's for its frame."""
    return bool(sample.flags & PoseFlags.TRACKING_OK)


def test_a_frame_without_a_pose_repeats_the_last_one_and_shows_in_the_statistics(
    monkeypatch,
):
    rig = Rig(monkeypatch, lost={2, 3})
    assert tracked(rig.track(0)) and tracked(rig.track(1))
    assert rig.stage.stats_extra() is None
    # Published all the same, so that its image is shown: under the pose of
    # the frame before, and marked as not the tracker's.
    held = rig.track(2)
    assert not tracked(held) and x_of(held) == pytest.approx(STEP_M)
    assert "1 frame without a pose since the start" in rig.stage.stats_extra()
    assert x_of(rig.track(3)) == pytest.approx(STEP_M)
    back = rig.track(4)
    assert tracked(back) and x_of(back) == pytest.approx(4 * STEP_M)
    # Tracking is back, and the line still gives the total.
    assert "2 frames without a pose since the start" in rig.stage.stats_extra()


def test_a_frame_before_the_first_pose_is_published_at_the_maps_origin(monkeypatch):
    rig = Rig(monkeypatch, lost={0})
    first = rig.track(0)
    assert not tracked(first)
    np.testing.assert_array_equal(first.T_map_from_cam, pose_cuvslam.WORLD_ALIGN)


def test_a_held_pose_says_whether_tracking_is_lost_or_the_up_direction_pending(
    monkeypatch,
):
    rig = Rig(monkeypatch, lost={1, 8}, gravity_align_s=5 * FRAME_NS / 1e9)
    imu = dict(imu_accel=np.tile([0.0, 9.81, 0.0], (4, 1)), R_cam_from_imu=np.eye(3))
    flags = [rig.track(n, **imu).flags for n in range(10)]
    # While the up direction is measured the tracker has a pose, except
    # for frame 1, which it lost.
    assert flags[0] == PoseFlags.UP_PENDING and flags[2] == PoseFlags.UP_PENDING
    assert flags[1] == PoseFlags.NONE
    # Measured: the poses are the tracker's, and frame 8 is lost.
    assert flags[7] & PoseFlags.TRACKING_OK and flags[9] & PoseFlags.TRACKING_OK
    assert flags[8] == PoseFlags.NONE


def new_map(*samples) -> list:
    """Which of the published poses say that the map is a new one."""
    return [bool(sample.flags & PoseFlags.DISCONTINUITY) for sample in samples]


def test_a_stream_that_starts_over_is_tracked_by_a_new_tracker(monkeypatch, caplog):
    rig = Rig(monkeypatch)
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz.stages"):
        before = [rig.track(n) for n in range(3)]
        over = rig.track(3, restarts=1)
        after = rig.track(4, restarts=1)
    assert [x_of(sample) for sample in before] == pytest.approx([0.0, 0.1, 0.2])
    # Built on the frame the stream started over with: the pose is back
    # where tracking starts.
    assert [tracker.first.timestamp_ns for tracker in rig.trackers] == [0, 3 * FRAME_NS]
    assert x_of(over) == 0.0 and x_of(after) == pytest.approx(STEP_M)
    assert new_map(*before, over, after) == [False, False, False, True, False]
    said = [r.getMessage() for r in caplog.records if "started over" in r.getMessage()]
    assert len(said) == 1 and "tracking starts again" in said[0]


def test_a_restart_is_seen_by_a_tracker_that_skipped_its_first_frame(monkeypatch):
    rig = Rig(monkeypatch)
    rig.track(0), rig.track(1)
    rig.publish(2, restarts=1)  # replaced in the mailbox before the stage reads it
    after = rig.track(3, restarts=1)
    assert rig.pose_of(2) is None and len(rig.trackers) == 2
    assert x_of(after) == 0.0 and new_map(after) == [True]


def test_a_restart_on_a_frame_without_a_pose_marks_the_next_pose(monkeypatch):
    rig = Rig(monkeypatch, lost={2})
    rig.track(0), rig.track(1)
    assert not tracked(rig.track(2, restarts=1))
    assert new_map(rig.track(3, restarts=1), rig.track(4, restarts=1)) == [True, False]


def test_a_recenter_starts_the_tracker_over_with_a_new_map(monkeypatch, caplog):
    rig = Rig(monkeypatch)
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz.stages"):
        before = [rig.track(n) for n in range(3)]
        rig.actions.post(Action.RECENTER, "controller")
        over = rig.track(3)
        after = rig.track(4)
    assert [tracker.first.timestamp_ns for tracker in rig.trackers] == [0, 3 * FRAME_NS]
    assert x_of(over) == 0.0 and x_of(after) == pytest.approx(STEP_M)
    assert new_map(*before, over, after) == [False, False, False, True, False]
    # The count a consumer that skipped the marked pose still sees.
    assert [s.restarts for s in (*before, over, after)] == [0, 0, 0, 1, 1]
    # And every pose of the new map says that a recenter asked for it.
    assert asked(*before, over, after) == [False, False, False, True, True]
    said = [r.getMessage() for r in caplog.records if "recenter" in r.getMessage()]
    assert len(said) == 1 and "keep the camera still" in said[0]


def asked(*samples) -> list:
    """Which of the published poses are of a map a recenter asked for."""
    return [bool(sample.flags & PoseFlags.RECENTERED) for sample in samples]


def test_a_map_that_began_by_itself_is_not_one_a_recenter_asked_for(monkeypatch):
    rig = Rig(monkeypatch)
    rig.actions.post(Action.RECENTER, "controller")  # before tracking began
    first = [rig.track(n) for n in range(2)]
    # A recording that started over, long after that press.
    later = [rig.track(n, restarts=1) for n in (2, 3)]
    assert new_map(*first, *later) == [False, False, True, False]
    assert asked(*later) == [False, False]


def test_a_recenter_asks_for_the_map_that_is_already_on_its_way(monkeypatch):
    """The recording starts over while the tracker the recenter asked for
    has no pose yet: the map that follows is still the operator's."""
    rig = Rig(monkeypatch, lost={3})
    for n in range(3):
        rig.track(n)
    rig.actions.post(Action.RECENTER, "controller")
    assert not tracked(rig.track(3))  # the new tracker's first frame, lost
    over = rig.track(4, restarts=1)
    assert new_map(over) == [True] and asked(over) == [True]
    assert asked(rig.track(5, restarts=2)) == [False]  # and only that one


def test_a_new_map_is_counted_with_its_first_pose_not_before(monkeypatch):
    rig = Rig(monkeypatch, lost={2})
    rig.track(0), rig.track(1)
    rig.actions.post(Action.RECENTER, "controller")
    # Frame 2 has no pose: it repeats the old map's last one, and counts
    # as of that map.
    held = rig.track(2)
    assert not tracked(held) and held.restarts == 0
    assert x_of(held) == pytest.approx(STEP_M)
    assert rig.track(3).restarts == 1


def test_only_a_recenter_starts_the_tracker_over(monkeypatch):
    rig = Rig(monkeypatch)
    rig.track(0)
    for action in Action:
        if action is not Action.RECENTER:
            rig.actions.post(action, "controller")
    rig.track(1)
    assert len(rig.trackers) == 1


def test_a_recenter_before_tracking_began_builds_one_tracker(monkeypatch):
    rig = Rig(monkeypatch)
    rig.actions.post(Action.RECENTER, "controller")
    samples = [rig.track(n) for n in range(2)]
    assert len(rig.trackers) == 1 and new_map(*samples) == [False, False]


def test_a_stream_that_started_over_before_tracking_began_is_one_map(
    monkeypatch, caplog
):
    rig = Rig(monkeypatch)
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz.stages"):
        samples = [rig.track(n, restarts=2) for n in range(2)]
    assert len(rig.trackers) == 1 and new_map(*samples) == [False, False]
    assert "started over" not in caplog.text


def test_a_missing_cuvslam_is_reported_before_the_first_frame(monkeypatch):
    monkeypatch.setitem(sys.modules, "cuvslam", None)  # importing it fails
    monkeypatch.setattr(pose_cuvslam, "_cublas_preloaded", True)
    stage = Rig(monkeypatch).stage
    with pytest.raises(RuntimeError, match="needs the cuvslam Python package"):
        stage.setup()
