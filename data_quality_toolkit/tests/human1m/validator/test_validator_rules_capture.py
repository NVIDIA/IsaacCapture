# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Outcome of each capture-level inventory rule at every level: none below capture, exactly one at and above."""

from __future__ import annotations

import math
import time

import pytest
import support
from data_quality_toolkit.human1m.types import ClockSegment, Interpolated, Measured
from data_quality_toolkit.human1m.writer import WriterError
from data_quality_toolkit.human1m.writer.validator import CapturePolicy
from support import HEIGHT, MAIN, WIDTH, WRIST_L, timestamps
from vsupport import (
    CLEAN,
    LEVELS,
    approx,
    begin,
    capture,
    clean_episode,
    covers,
    expect,
    finish,
    mdat_payload_offset,
    mp4_bytes,
    only,
    open_world,
    pose,
    pts_of,
    put_videos,
    try_open,
    validator_threads,
    wait_for,
    write_rows,
)

WARN = {"severity": "warning", "effect": "continues"}
REJECT = {"severity": "error", "effect": "input_rejected"}
VIDEO_PATH = "videos/observation.images.main/chunk-000/file-000.mp4"
FAST = {"monitor_interval_s": 0.02}


def first_index(stamps, predicate):
    return next(i for i, t in enumerate(stamps) if predicate(t))


# -- storage headroom and open-file progress ---------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
@covers("storage.free_space@declaration/input_rejected")
def test_storage_free_space_below_the_floor(tmp_path, level):
    world, findings, error = try_open(tmp_path, level, policy={"min_free_gib": 1e12})
    active = level != "integrity"
    assert (error is not None) == active
    f = expect(
        findings,
        "storage.free_space",
        level,
        phase="declaration",
        episode_index=None,
        frame_index=None,
        unit="GiB",
        expected=1e12,
        observed=lambda v: isinstance(v, float) and 0 < v < 1e12,
        **REJECT,
    )
    if active:
        assert isinstance(error, WriterError) and f.destination == tmp_path / "shard"
        assert list(tmp_path.iterdir()) == []  # no staging directory
    else:
        world.shard.discard()  # a capture-only rule: the open succeeded


@pytest.mark.parametrize("level", LEVELS)
def test_storage_free_space_default_floor_is_ten_gib(tmp_path, level):
    from data_quality_toolkit.human1m.writer.validator import CapturePolicy

    assert CapturePolicy().min_free_gib == 10.0
    world = open_world(tmp_path, level)
    assert world.shard.validator.policy.min_free_gib == 10.0
    world.shard.discard()


def _file_progress(tmp_path, level, *, partial: bytes | None, wait_s: float = 0.6, **policy):
    """Reserve MAIN and leave its file empty (``partial is None``) or holding ``partial``; wait; then finish
    the video properly and the episode. Returns the world."""
    world = open_world(tmp_path, level, policy={**FAST, **policy})
    episode = begin(world)
    write_rows(episode)
    path = episode.reserve_video_path(MAIN, (WIDTH, HEIGHT), "h264")
    if partial is not None:
        path.write_bytes(partial)
    if level == "integrity":
        time.sleep(wait_s)
        assert validator_threads() == []  # no monitoring below capture
    else:
        assert wait_for(lambda: world.findings), "no file-progress finding arrived"
        assert validator_threads()
        time.sleep(0.1)
    path.write_bytes(mp4_bytes(MAIN, CLEAN))
    episode.submit_video_file(MAIN, CLEAN)
    put_videos(episode, skip=(MAIN,))
    assert finish(world, episode) is not None  # a warning never blocks publication
    return world


@pytest.mark.parametrize("level", LEVELS)
@covers("video.first_output_late@video/continues")
def test_video_first_output_late(tmp_path, level):
    world = _file_progress(tmp_path, level, partial=None, first_output_deadline_s=0.2)
    f = expect(
        world,
        "video.first_output_late",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        episode_id="ep-1",
        frame_index=None,
        expected=0.2,
        unit="s",
        path=VIDEO_PATH,
        observed=lambda v: 0.2 <= v < 5,
        **WARN,
    )
    assert f is None or "no readable image data" in f.message
    assert only(world, "video.output_stalled") == []  # a file that never started cannot stall


@pytest.mark.parametrize("level", LEVELS)
@covers("video.output_stalled@video/continues")
def test_video_output_stalled(tmp_path, level):
    data = mp4_bytes(MAIN, CLEAN)
    partial = data[: mdat_payload_offset(data) + 64]  # the first sample is on disk, then growth stops
    world = _file_progress(tmp_path, level, partial=partial, stall_s=0.2, first_output_deadline_s=30)
    f = expect(
        world,
        "video.output_stalled",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        frame_index=None,
        expected=0.2,
        unit="s",
        path=VIDEO_PATH,
        observed=lambda v: 0.2 <= v < 5,
        **WARN,
    )
    assert f is None or "file-size" in f.message and "growing" in f.message
    assert only(world, "video.first_output_late") == []  # a readable sample did arrive


@pytest.mark.parametrize("level", LEVELS)
@covers("video.first_output_late@video/continues")
def test_buffered_mp4_that_appears_only_late_is_advisory(tmp_path, level):
    """An encoder that buffers everything and writes at close: one advisory at capture, recording unharmed."""
    world = _file_progress(tmp_path, level, partial=None, first_output_deadline_s=0.2)
    assert [f.code for f in world.findings if f.severity == "error"] == []
    assert world.published is not None
    late = only(world, "video.first_output_late")
    assert len(late) == (0 if level == "integrity" else 1)
    assert len(world.findings) == len(late)  # nothing else reported


@pytest.mark.parametrize("level", LEVELS)
@covers("video.output_stalled@video/continues")
def test_buffered_mp4_that_grows_only_late_is_advisory(tmp_path, level):
    data = mp4_bytes(MAIN, CLEAN)
    world = _file_progress(tmp_path, level, partial=data[: mdat_payload_offset(data) + 64], stall_s=0.2)
    assert world.published is not None and [f.code for f in world.findings if f.severity == "error"] == []
    assert len(only(world, "video.output_stalled")) == (0 if level == "integrity" else 1)


# -- pose and hand quality ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.freeze@observation/continues")
def test_tracking_freeze(tmp_path, level):
    stamps = timestamps(CLEAN)
    world = open_world(tmp_path, level, policy={"freeze_s": 0.2})
    episode = clean_episode(world, fields=lambda i: pose(i, camera="const"))
    assert finish(world, episode) is not None
    ending = first_index(stamps, lambda t: t - stamps[0] > 0.2)
    expect(
        world,
        "tracking.freeze",
        level,
        phase="observation",
        episode_index=0,
        episode_id="ep-1",
        frame_index=ending,
        source_id="camera",
        field="observation.state.camera_position",
        observed=approx(stamps[ending] - stamps[0]),
        expected=0.2,
        unit="s",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_freeze_default_is_one_second_and_moving_pose_is_quiet(tmp_path, level):
    world = open_world(tmp_path, level)
    assert world.shard.validator.policy.freeze_s == 1.0
    assert finish(world, clean_episode(world)) is not None
    assert only(world, "tracking.freeze") == []


def _jittered_camera(amplitude, step=0.0):
    """Camera position held at a constant with an alternating ``amplitude`` and a ``step`` per frame drift."""

    def fields(i):
        out = pose(i, camera="const")
        out["observation.state.camera_position"] = [0.0 + amplitude * (i % 2) + step * i, 0.5, 1.5]
        return out

    return fields


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.freeze@observation/continues")
def test_tracking_freeze_tolerates_jitter_within_the_policy_tolerance(tmp_path, level):
    assert CapturePolicy().freeze_tolerance == 1e-6
    world = open_world(tmp_path, level, policy={"freeze_s": 0.2})
    assert finish(world, clean_episode(world, fields=_jittered_camera(5e-7))) is not None
    expect(
        world,
        "tracking.freeze",
        level,
        phase="observation",
        source_id="camera",
        field="observation.state.camera_position",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_freeze_is_not_reported_for_motion_above_the_tolerance(tmp_path, level):
    world = open_world(tmp_path, level, policy={"freeze_s": 0.2})
    assert finish(world, clean_episode(world, fields=_jittered_camera(5e-6))) is not None
    assert only(world, "tracking.freeze") == []


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_freeze_measures_from_the_first_pose_of_the_run(tmp_path, level):
    """A creep of 3e-7 per frame stays below the tolerance frame to frame but leaves it within five frames."""
    world = open_world(tmp_path, level, policy={"freeze_s": 0.2})
    assert finish(world, clean_episode(world, fields=_jittered_camera(0.0, step=3e-7))) is not None
    assert only(world, "tracking.freeze") == []


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_freeze_tolerance_is_a_policy_override(tmp_path, level):
    world = open_world(tmp_path, level, policy={"freeze_s": 0.2, "freeze_tolerance": 1e-3})
    assert world.shard.validator.policy.freeze_tolerance == 1e-3
    assert finish(world, clean_episode(world, fields=_jittered_camera(5e-5))) is not None
    assert len(only(world, "tracking.freeze")) == (0 if level == "integrity" else 1)


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.stale@observation/continues")
def test_tracking_stale(tmp_path, level):
    def timing(i, ts):
        return {"right_hand": Measured(at=ts - (0.09 if i >= 10 else 0.01)), "left_hand": Measured(at=ts)}

    world = open_world(tmp_path, level)
    episode = clean_episode(world, source=timing)
    assert finish(world, episode) is not None
    expect(
        world,
        "tracking.stale",
        level,
        phase="observation",
        episode_index=0,
        frame_index=10,
        source_id="right_hand",
        observed=approx(0.09, abs=1e-6),
        expected=0.05,
        unit="s",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.interpolation_gap@observation/continues")
def test_tracking_interpolation_gap(tmp_path, level):
    def timing(i, ts):
        if i == 12:  # a bracket 90 ms wide around the frame
            return {"left_hand": Interpolated(before=ts - 0.07, after=ts + 0.02)}
        return {"left_hand": Interpolated(before=ts - 0.01, after=ts + 0.01)}  # narrow: fine

    world = open_world(tmp_path, level)
    episode = clean_episode(world, source=timing)
    assert finish(world, episode) is not None
    expect(
        world,
        "tracking.interpolation_gap",
        level,
        phase="observation",
        episode_index=0,
        frame_index=12,
        source_id="left_hand",
        observed=approx(0.09, abs=1e-6),
        expected=0.05,
        unit="s",
        **WARN,
    )
    assert only(world, "tracking.stale") == []  # an interpolation is not a stale measurement


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.hand_liveness@observation/continues")
def test_tracking_hand_liveness_frozen_hand(tmp_path, level):
    stamps = timestamps(CLEAN)
    world = open_world(tmp_path, level, policy={"hand_liveness_s": 0.3})
    episode = clean_episode(world, fields=lambda i: pose(i, right="const"))
    assert finish(world, episode) is not None
    end_first = first_index(stamps, lambda t: t - stamps[0] >= 0.3)
    end_second = next(j for j in range(end_first + 1, CLEAN) if stamps[j] - stamps[end_first] >= 0.3)
    f = expect(
        world,
        "tracking.hand_liveness",
        level,
        phase="observation",
        episode_index=0,
        source_id="right_hand",
        field="observation.state.hand_right_cam",
        observed=0,
        expected=1,
        unit="varying valid samples",
        frame_index=lambda v: end_first <= v <= end_second,
        **WARN,
    )
    assert only(world, "tracking.hand_liveness", source_id="left_hand") == []  # a moving hand is live
    assert f is None or "right" in f.message


def _jittered_hand(amplitude):
    def fields(i):
        out = pose(i, right="const")
        out["observation.state.hand_right_cam"] = out["observation.state.hand_right_cam"] + amplitude * (i % 2)
        return out

    return fields


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.hand_liveness@observation/continues")
def test_tracking_hand_liveness_a_hand_frozen_from_frame_zero_is_reported_at_the_first_window(tmp_path, level):
    """The first valid sample is not motion: a hand that never changes fails the very first window."""
    stamps = timestamps(CLEAN)
    world = open_world(tmp_path, level, policy={"hand_liveness_s": 0.3})
    assert finish(world, clean_episode(world, fields=lambda i: pose(i, right="const"))) is not None
    expect(
        world,
        "tracking.hand_liveness",
        level,
        phase="observation",
        source_id="right_hand",
        frame_index=first_index(stamps, lambda t: t - stamps[0] >= 0.3),
        observed=0,
        expected=1,
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.hand_liveness@observation/continues")
def test_tracking_hand_liveness_jitter_within_the_motion_tolerance_is_not_motion(tmp_path, level):
    world = open_world(tmp_path, level, policy={"hand_liveness_s": 0.3})
    assert finish(world, clean_episode(world, fields=_jittered_hand(5e-7))) is not None
    expect(
        world,
        "tracking.hand_liveness",
        level,
        phase="observation",
        source_id="right_hand",
        observed=0,
        expected=1,
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_hand_liveness_jitter_above_the_motion_tolerance_is_motion(tmp_path, level):
    world = open_world(tmp_path, level, policy={"hand_liveness_s": 0.3})
    assert finish(world, clean_episode(world, fields=_jittered_hand(5e-6))) is not None
    assert only(world, "tracking.hand_liveness") == []


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_hand_liveness_first_valid_sample_after_dropout_is_not_motion(tmp_path, level):
    """Untracked for the first frames, then one constant pose: still no varying valid sample in the window."""

    def fields(i):
        return pose(i, right="sentinel" if i < 4 else "const")

    world = open_world(tmp_path, level, policy={"hand_liveness_s": 0.3})
    assert finish(world, clean_episode(world, fields=fields)) is not None
    assert len(only(world, "tracking.hand_liveness", source_id="right_hand")) == (0 if level == "integrity" else 1)


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.hand_liveness@observation/continues")
def test_tracking_hand_liveness_hand_never_valid_for_the_interval(tmp_path, level):
    stamps = timestamps(CLEAN)
    world = open_world(tmp_path, level, policy={"hand_liveness_s": 0.3})
    episode = clean_episode(world, fields=lambda i: pose(i, right="sentinel"))
    assert finish(world, episode) is not None
    end_first = first_index(stamps, lambda t: t - stamps[0] >= 0.3)
    expect(
        world,
        "tracking.hand_liveness",
        level,
        phase="observation",
        episode_index=0,
        frame_index=end_first,
        source_id="right_hand",
        observed=0,
        expected=1,
        unit="varying valid samples",
        **WARN,
    )
    assert only(world, "tracking.flat_pose", source_id="right_hand") == []  # a sentinel is not a flat pose


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.hand_liveness@observation/continues")
def test_tracking_hand_reported_unavailable_counts_as_invalid(tmp_path, level):
    """A hand the recorder says it could not observe (``None`` timing) is not live even with stale values."""
    stamps = timestamps(CLEAN)
    world = open_world(tmp_path, level, policy={"hand_liveness_s": 0.3})
    episode = clean_episode(world, source=lambda i, ts: {"left_hand": None})
    assert finish(world, episode) is not None
    end_first = first_index(stamps, lambda t: t - stamps[0] >= 0.3)
    expect(
        world,
        "tracking.hand_liveness",
        level,
        phase="observation",
        frame_index=end_first,
        source_id="left_hand",
        where={"source_id": "left_hand"},
        observed=0,
        expected=1,
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.flat_pose@observation/continues")
def test_tracking_flat_pose_low_motion(tmp_path, level):
    stamps = timestamps(CLEAN)
    world = open_world(tmp_path, level, policy={"flat_s": 0.3})
    episode = clean_episode(world, fields=lambda i: pose(i, right="const"))
    assert finish(world, episode) is not None
    ending = first_index(stamps, lambda t: t - stamps[0] > 0.3)
    for field in ("observation.state.hand_right_cam", "observation.state.hand_right_cam_rotation"):
        expect(
            world,
            "tracking.flat_pose",
            level,
            phase="observation",
            episode_index=0,
            frame_index=ending,
            source_id="right_hand",
            field=field,
            observed=approx(stamps[ending] - stamps[0]),
            expected=0.3,
            unit="s",
            where={"field": field},
            **WARN,
        )
    assert only(world, "tracking.flat_pose", source_id="camera") == []  # the moving camera is quiet


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.flat_pose@episode_close/continues")
def test_tracking_flat_pose_whole_take(tmp_path, level):
    """A tracked hand that never moves, interrupted often enough that no single stretch is long, is reported at
    episode close."""
    stamps = timestamps(CLEAN)
    world = open_world(tmp_path, level, policy={"flat_s": 0.5})
    episode = clean_episode(world, fields=lambda i: pose(i, right="mixed"))
    assert finish(world, episode) is not None
    for field in ("observation.state.hand_right_cam", "observation.state.hand_right_cam_rotation"):
        expect(
            world,
            "tracking.flat_pose",
            level,
            phase="episode_close",
            episode_index=0,
            frame_index=CLEAN - 1,
            source_id="right_hand",
            field=field,
            observed=approx(stamps[CLEAN - 1] - stamps[0]),
            expected=0.5,
            unit="s",
            where={"field": field},
            **WARN,
        )
    assert only(world, "tracking.flat_pose", phase="observation") == []


# -- clock mapping and alignment ---------------------------------------------------------------------------------
PTS = pts_of(mp4_bytes(MAIN, CLEAN))


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.mapping_uncertainty@video/continues")
def test_timing_mapping_uncertainty(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing={MAIN: capture(uncertainty=0.012)})
    assert finish(world, episode) is not None
    expect(
        world,
        "timing.mapping_uncertainty",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        frame_index=0,
        observed=0.012,
        expected=0.005,
        unit="s",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.mapping_age@video/continues")
def test_timing_mapping_age(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing={MAIN: capture(synced_at=10.0)})
    assert finish(world, episode) is not None
    expect(
        world,
        "timing.mapping_age",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        frame_index=0,
        observed=approx(10.0 - PTS[0]),
        expected=5.0,
        unit="s",
        **WARN,
    )


def two_segments(first_end, second_start, second_end=CLEAN, *, second_anchor=0.0):
    return capture(
        [
            ClockSegment(0, first_end, pts_anchor=0.0, episode_anchor=0.0),
            ClockSegment(second_start, second_end, pts_anchor=0.0, episode_anchor=second_anchor),
        ]
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.segment_boundary@video/continues")
def test_timing_segment_boundary_gap(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing={MAIN: two_segments(16, 17)})
    assert finish(world, episode) is not None
    expect(  # one image index is covered by no segment: ends at 16, the next starts at 17
        world,
        "timing.segment_boundary",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        frame_index=16,
        observed=17,
        expected=16,
        unit="image index",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.segment_boundary@video/continues")
def test_timing_segment_boundary_overlap(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing={MAIN: two_segments(17, 16)})
    assert finish(world, episode) is not None
    expect(
        world,
        "timing.segment_boundary",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        frame_index=16,
        observed=16,
        expected=17,
        unit="image index",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.segment_boundary@video/continues")
def test_timing_segment_boundary_time_reversal(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing={MAIN: two_segments(16, 16, second_anchor=-1.0)})
    assert finish(world, episode) is not None
    expect(  # mapped capture time on each side of image 16, in seconds
        world,
        "timing.segment_boundary",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        frame_index=16,
        observed=lambda v: v == approx([PTS[15], PTS[16] - 1.0], abs=1e-9),
        expected="increasing",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.alignment@episode_close/continues")
def test_timing_alignment_inter_camera_skew(tmp_path, level):
    rate = 1 + 0.018 / PTS[-1]  # the second camera's clock drifts to 18 ms apart at the last image
    world = open_world(tmp_path, level)
    episode = clean_episode(
        world,
        timing={
            MAIN: capture(uncertainty=0.0),
            WRIST_L: capture([ClockSegment(0, CLEAN, 0.0, 0.0, rate=rate, uncertainty=0.0)]),
        },
    )
    assert finish(world, episode) is not None
    f = expect(
        world,
        "timing.alignment",
        level,
        phase="episode_close",
        video_id=WRIST_L,
        source_id=MAIN,
        episode_index=0,
        frame_index=CLEAN - 1,
        observed=approx(0.018, abs=1e-6),
        expected=approx(0.010, abs=1e-9),
        unit="s",
        **WARN,
    )
    assert f is None or "uncertainty" in f.message  # comparison view and mapping uncertainty are in the evidence


@pytest.mark.parametrize("level", LEVELS)
def test_timing_alignment_allows_the_mapping_uncertainty(tmp_path, level):
    rate = 1 + 0.018 / PTS[-1]
    world = open_world(tmp_path, level)
    episode = clean_episode(
        world,
        timing={
            MAIN: capture(uncertainty=0.005),
            WRIST_L: capture([ClockSegment(0, CLEAN, 0.0, 0.0, rate=rate, uncertainty=0.005)]),
        },
    )
    assert finish(world, episode) is not None
    assert only(world, "timing.alignment") == [] and only(world, "timing.mapping_uncertainty") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.alignment@episode_close/continues")
def test_timing_alignment_tracking_time(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = clean_episode(
        world, timing={MAIN: capture(uncertainty=0.0)}, source=lambda i, ts: {"left_hand": Measured(at=ts - 0.07)}
    )
    assert finish(world, episode) is not None
    expect(
        world,
        "timing.alignment",
        level,
        phase="episode_close",
        video_id=MAIN,
        source_id="left_hand",
        episode_index=0,
        frame_index=lambda v: v % 3 == 0,
        observed=approx(0.07, abs=3e-3),
        expected=0.05,
        unit="s",
        **WARN,
    )


def _drifting_pair(rate, first_u, second_u, *, split=None):
    """Timings for MAIN and WRIST_L whose second clock drifts by 18 ms at the last image."""
    second = [ClockSegment(0, CLEAN, 0.0, 0.0, rate=rate, uncertainty=second_u)]
    if split is not None:
        second = [
            ClockSegment(0, split, 0.0, 0.0, rate=rate, uncertainty=second_u),
            ClockSegment(split, CLEAN, 0.0, 0.0, rate=rate, uncertainty=None),
        ]
    return {MAIN: capture(uncertainty=first_u), WRIST_L: capture(second)}


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    ("first_u", "second_u", "split"),
    [(None, 0.0, None), (0.0, None, None), (None, None, None), (0.0, 0.0, 16)],
    ids=["reference unknown", "other unknown", "both unknown", "one segment of the other unknown"],
)
def test_timing_alignment_with_unknown_uncertainty_emits_nothing(tmp_path, level, first_u, second_u, split):
    rate = 1 + 0.018 / PTS[-1]
    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing=_drifting_pair(rate, first_u, second_u, split=split))
    assert finish(world, episode) is not None
    assert only(world, "timing.alignment") == []  # 18 ms apart, but the bound on the mappings is unknown


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.alignment@episode_close/continues")
def test_timing_alignment_allowance_adds_both_stated_uncertainties(tmp_path, level):
    rate = 1 + 0.018 / PTS[-1]
    world = open_world(tmp_path, level)
    # tolerance 10 ms + 0 + 4 ms = 14 ms allowed against 18 ms of skew: asymmetric uncertainties still add
    episode = clean_episode(world, timing=_drifting_pair(rate, 0.0, 0.004))
    assert finish(world, episode) is not None
    f = expect(
        world,
        "timing.alignment",
        level,
        phase="episode_close",
        video_id=WRIST_L,
        source_id=MAIN,
        frame_index=CLEAN - 1,
        observed=approx(0.018, abs=1e-6),
        expected=approx(0.014, abs=1e-9),
        unit="s",
        **WARN,
    )
    assert f is None or "uncertainty 0.004" in f.message
    quiet = open_world(tmp_path, level, name="quiet")
    done = clean_episode(quiet, timing=_drifting_pair(rate, 0.0, 0.009))  # 10 + 9 = 19 ms allowed
    assert finish(quiet, done) is not None
    assert only(quiet, "timing.alignment") == []


def _shifted(shift, uncertainty=0.0):
    """MAIN whose image times run ``shift`` seconds after the episode clock."""
    return {MAIN: capture([ClockSegment(0, CLEAN, 0.0, shift, uncertainty=uncertainty)])}


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_alignment_with_unknown_uncertainty_emits_nothing(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = clean_episode(
        world, timing=_shifted(0.25, None), source=lambda i, ts: {"left_hand": Measured(at=ts - 0.07)}
    )
    assert finish(world, episode) is not None
    assert only(world, "timing.alignment") == []


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_alignment_ignores_unknown_uncertainty_of_a_later_camera(tmp_path, level):
    """Only the first view's uncertainty bounds tracking skew; a later camera's unknown bound is irrelevant."""
    world = open_world(tmp_path, level)
    timing = {**_shifted(0.0), WRIST_L: capture()}
    episode = clean_episode(world, timing=timing, source=lambda i, ts: {"left_hand": Measured(at=ts - 0.07)})
    assert finish(world, episode) is not None
    found = only(world, "timing.alignment", source_id="left_hand")
    assert len(found) == (0 if level == "integrity" else 1)
    assert only(world, "timing.alignment", video_id=WRIST_L) == []


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.alignment@episode_close/continues")
def test_tracking_alignment_interpolated_skew_is_the_distance_to_the_bracket(tmp_path, level):
    def source(i, ts):
        return {"right_hand": Interpolated(before=ts - 0.01, after=ts + 0.15)}

    world = open_world(tmp_path, level)
    # images run 250 ms late: 100 ms beyond the bracket's end, 180 ms from its midpoint
    episode = clean_episode(world, timing=_shifted(0.25), source=source)
    assert finish(world, episode) is not None
    expect(
        world,
        "timing.alignment",
        level,
        phase="episode_close",
        video_id=MAIN,
        source_id="right_hand",
        episode_index=0,
        observed=approx(0.10, abs=3e-3),
        expected=0.05,
        unit="s",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_alignment_image_inside_an_asymmetric_bracket_is_not_skewed(tmp_path, level):
    def source(i, ts):  # the midpoint is 55 ms from the frame, past the 50 ms tolerance; the image lies inside
        return {"right_hand": Interpolated(before=ts - 0.01, after=ts + 0.12)}

    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing=_shifted(0.0), source=source)
    assert finish(world, episode) is not None
    assert only(world, "timing.alignment") == []


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_alignment_allowance_adds_the_first_views_uncertainty(tmp_path, level):
    def source(i, ts):
        return {"left_hand": Measured(at=ts - 0.07)}

    world = open_world(tmp_path, level)  # 70 ms skew; 50 ms tolerance + 30 ms uncertainty allows it
    assert finish(world, clean_episode(world, timing=_shifted(0.0, 0.03), source=source)) is not None
    assert only(world, "timing.alignment") == []
    tight = open_world(tmp_path, level, name="tight")  # 50 + 10 = 60 ms allowed against 70 ms
    done = clean_episode(tight, timing=_shifted(0.0, 0.01), source=source)
    assert finish(tight, done) is not None
    found = only(tight, "timing.alignment", source_id="left_hand")
    assert len(found) == (0 if level == "integrity" else 1)
    if found:
        assert found[0].expected == approx(0.06, abs=1e-9) and found[0].observed == approx(0.07, abs=3e-3)


# -- capture cadence, coverage and take duration -----------------------------------------------------------------
def fps_blocks(world):
    """The integrity-level ``video.fps`` rule blocks publication of any video that decodes off nominal."""
    assert world.published is None
    assert "video.fps" in world.blocked()


@pytest.mark.parametrize("level", LEVELS)
@covers("video.rate_span@video/continues")
def test_video_rate_span(tmp_path, level):
    count = 20
    world = open_world(tmp_path, level)
    episode = clean_episode(world, count, timing={MAIN: capture(count=count)})
    assert finish(world, episode) is not None
    expect(
        world,
        "video.rate_span",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        frame_index=None,
        observed=approx((count - 1) / 30, abs=2e-3),
        expected=1.0,
        unit="s",
        **WARN,
    )
    for code in ("video.capture_rate", "video.rate_deviation", "video.capture_gap"):
        assert only(world, code) == []  # too short to judge the rate at all


@pytest.mark.parametrize("level", LEVELS)
@covers("video.capture_rate@video/continues")
def test_video_capture_rate_below_policy_minimum(tmp_path, level):
    n = 60
    world = open_world(tmp_path, level)
    episode = clean_episode(world, n, timing={MAIN: capture(count=n)}, per_view={MAIN: {"rate": 25}})
    finish(world, episode)
    expect(  # 25 fps against 30 fps nominal and the 86 % floor of 25.8
        world,
        "video.capture_rate",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        frame_index=None,
        observed=approx(25.0, abs=0.05),
        expected=approx(25.8),
        unit="fps",
        **WARN,
    )
    fps_blocks(world)


@pytest.mark.parametrize("level", LEVELS)
@covers("video.rate_deviation@video/continues")
def test_video_rate_deviation(tmp_path, level):
    n = 60
    world = open_world(tmp_path, level)
    episode = clean_episode(world, n, timing={MAIN: capture(count=n)}, per_view={MAIN: {"rate": 26}})
    finish(world, episode)
    f = expect(  # 26 fps is above the 25.8 floor but 13 % below nominal
        world,
        "video.rate_deviation",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        observed=approx(26.0, abs=0.05),
        expected=30.0,
        unit="fps",
        **WARN,
    )
    assert only(world, "video.capture_rate") == []
    assert f is None or "13" in f.message
    fps_blocks(world)


@pytest.mark.parametrize("level", LEVELS)
@covers("video.capture_gap@video/continues")
def test_video_capture_gap_burst_of_drops(tmp_path, level):
    n, drops = 90, 7
    data = mp4_bytes(MAIN, n, gaps=((45, drops),))
    pts = pts_of(data)
    world = open_world(tmp_path, level)
    episode = clean_episode(world, n, timing={MAIN: capture(count=n)}, per_view={MAIN: {"gaps": ((45, drops),)}})
    finish(world, episode)
    f = expect(
        world,
        "video.capture_gap",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        observed=7.0,
        expected=6.0,
        unit="estimated drops",
        **WARN,
    )
    if f is not None:  # the window opens no more than two seconds before the gap ends and is as early as it can be
        assert 0 <= f.frame_index <= 44 and pts[45] - pts[f.frame_index + 1] < 2.0
        assert f.frame_index == 0 or pts[45] - pts[f.frame_index] >= 2.0
    for code in ("video.capture_rate", "video.rate_deviation"):
        assert only(world, code) == []  # 7 drops in 3 s is a burst, not a slow camera
    fps_blocks(world)


@pytest.mark.parametrize("level", ["capture", "audit"])
def test_video_capture_gap_needs_more_than_six_drops(tmp_path, level):
    n = 90
    world = open_world(tmp_path, level)
    episode = clean_episode(world, n, timing={MAIN: capture(count=n)}, per_view={MAIN: {"gaps": ((45, 6),)}})
    finish(world, episode)
    assert only(world, "video.capture_gap") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("video.capture_coverage@episode_close/continues")
def test_video_capture_coverage(tmp_path, level):
    n, gaps = 60, ((30, 30),)  # 60 images delivered over a 2.97 s capture span: 30 were lost
    pts = pts_of(mp4_bytes(MAIN, n, gaps=gaps))
    minimum = math.ceil(0.86 * ((pts[-1] - pts[0]) * 30 - 3))
    world = open_world(tmp_path, level)
    episode = clean_episode(world, n, timing={MAIN: capture(count=n)}, per_view={MAIN: {"gaps": gaps}})
    finish(world, episode)
    expect(
        world,
        "video.capture_coverage",
        level,
        phase="episode_close",
        video_id=MAIN,
        episode_index=0,
        frame_index=None,
        observed=n,
        expected=approx(minimum, abs=1),
        unit="images",
        **WARN,
    )
    fps_blocks(world)


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.duration@episode_close/continues")
def test_episode_duration_too_short(tmp_path, level):
    count = 20
    stamps = timestamps(count)
    world = open_world(tmp_path, level)
    assert finish(world, clean_episode(world, count)) is not None
    expect(
        world,
        "episode.duration",
        level,
        phase="episode_close",
        episode_index=0,
        frame_index=None,
        video_id=None,
        observed=approx(stamps[-1] - stamps[0]),
        expected=[1.0, 600.0],
        unit="s",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.duration@episode_close/continues")
def test_episode_duration_too_long(tmp_path, level):
    stamps = timestamps(CLEAN)
    world = open_world(tmp_path, level, policy={"max_duration_s": 0.5})
    assert finish(world, clean_episode(world)) is not None
    expect(
        world,
        "episode.duration",
        level,
        phase="episode_close",
        episode_index=0,
        observed=approx(stamps[-1] - stamps[0]),
        expected=[1.0, 0.5],
        unit="s",
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
def test_a_clean_take_raises_no_capture_finding(tmp_path, level):
    """With full timing on every camera and well-behaved tracking, nothing is reported at any level."""
    segment = capture()
    world = open_world(tmp_path, level)
    episode = clean_episode(
        world,
        timing={v: segment for v in support.VIEW_IDS},
        source=lambda i, ts: {"left_hand": Measured(at=ts - 0.01), "right_hand": Measured(at=ts - 0.01)},
    )
    assert finish(world, episode) is not None
    assert world.findings == []
