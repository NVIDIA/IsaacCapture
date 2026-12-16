# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Camera freeze comparison versions, capture-to-row reference offsets and subtasks that hold no observation."""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import numpy as np
import pytest
import support
from data_quality_toolkit.human1m.types import ClockSegment
from data_quality_toolkit.human1m.writer.validator import CapturePolicy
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
    only,
    open_world,
    pose,
    pts_of,
    put_video,
    put_videos,
    write_rows,
)

WARN = {"severity": "warning", "effect": "continues"}
POSITION, ROTATION = "observation.state.camera_position", "observation.state.camera_rotation"
STAMPS = support.timestamps(CLEAN)
FREEZE = {"freeze_s": 0.3}
LEGACY_FIELDS = (
    "min_free_gib first_output_deadline_s stall_s monitor_interval_s freeze_s freeze_tolerance stale_age_s "
    "interpolation_gap_s hand_liveness_s hand_motion_tolerance flat_s flat_tolerance mapping_age_s "
    "mapping_uncertainty_s alignment_tolerance_s tracking_alignment_tolerance_s rate_span_s rate_ratio "
    "coverage_ratio gap_window_s gap_drops rate_deviation min_duration_s max_duration_s"
).split()


def quaternion(angle: float, sign: float = 1.0, scale: float = 1.0) -> list[float]:
    """Rotation of ``angle`` about z, optionally negated (the same orientation) or scaled off unit length."""
    return [0.0, 0.0, sign * scale * float(np.sin(angle / 2)), sign * scale * float(np.cos(angle / 2))]


def camera(position, rotation):
    """Fields with the hands moving and the camera given by ``position(i)`` and ``rotation(i)``."""

    def fields(i):
        return {**pose(i), POSITION: position(i), ROTATION: rotation(i)}

    return fields


STILL = [0.0, 0.5, 1.5]


def _freeze(tmp_path, level, fields, policy=None, name="shard"):
    world = open_world(tmp_path, level, policy={**FREEZE, **(policy or {})}, name=name)
    assert finish(world, clean_episode(world, fields=fields)) is not None
    return world


def frozen_at():
    return next(i for i, t in enumerate(STAMPS) if t - STAMPS[0] > 0.3)


# -- tracking.freeze, rule version 2 ----------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    "rotation",
    [
        pytest.param(lambda i: quaternion(0.0, 1.0 if i % 2 == 0 else -1.0), id="alternating_sign"),
        pytest.param(lambda i: [0.0, 0.0, 0.0, 1.0 if i % 2 == 0 else 0.9999], id="changing_norm"),
        pytest.param(lambda i: quaternion(0.0, (-1.0) ** i, 1.0 - 1e-4 * (i % 3)), id="sign_and_norm"),
    ],
)
@covers("tracking.freeze@observation/continues")
def test_tracking_freeze_v2_static_pose_with_a_different_encoding_is_frozen(tmp_path, level, rotation):
    world = _freeze(tmp_path, level, camera(lambda i: STILL, rotation))
    f = expect(
        world, "tracking.freeze", level, phase="observation", frame_index=frozen_at(), source_id="camera", **WARN
    )
    assert f is None or ("comparison version 2" in f.message and f.rule_version == 2)


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.freeze@observation/continues")
def test_tracking_freeze_v1_compares_components_so_an_alternating_sign_is_movement(tmp_path, level):
    rotation = lambda i: quaternion(0.0, (-1.0) ** i)  # noqa: E731
    world = _freeze(tmp_path, level, camera(lambda i: STILL, rotation), policy={"freeze_version": 1})
    assert only(world, "tracking.freeze") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.freeze@observation/continues")
def test_tracking_freeze_v1_still_reports_a_constant_pose_and_names_version_1(tmp_path, level):
    world = _freeze(
        tmp_path, level, camera(lambda i: STILL, lambda i: quaternion(0.0)), policy={"freeze_version": 1}
    )
    f = expect(world, "tracking.freeze", level, phase="observation", frame_index=frozen_at(), **WARN)
    assert f is None or ("comparison version 1" in f.message and f.rule_version == 1)


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_freeze_v2_true_movement_is_quiet(tmp_path, level):
    position = lambda i: [1e-3 * i, 0.5, 1.5]  # noqa: E731
    world = _freeze(tmp_path, level, camera(position, lambda i: quaternion(0.0)))
    assert only(world, "tracking.freeze") == []
    world = _freeze(tmp_path, level, camera(lambda i: STILL, lambda i: quaternion(0.01 * i)), name="turning")
    assert only(world, "tracking.freeze") == []


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    ("jitter", "frozen"), [(0.9e-3, True), (1.1e-3, False)], ids=["inside_tolerance", "outside_tolerance"]
)
@covers("tracking.freeze@observation/continues")
def test_tracking_freeze_v2_position_is_compared_in_metres_against_the_tolerance(tmp_path, level, jitter, frozen):
    position = lambda i: [jitter * (i % 2), 0.5, 1.5]  # noqa: E731
    world = _freeze(
        tmp_path, level, camera(position, lambda i: quaternion(0.0)), policy={"freeze_tolerance": 1e-3}
    )
    expected = 1 if frozen and level != "integrity" else 0
    assert len(only(world, "tracking.freeze")) == expected


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    ("jitter", "frozen"), [(0.9e-3, True), (1.1e-3, False)], ids=["inside_tolerance", "outside_tolerance"]
)
@covers("tracking.freeze@observation/continues")
def test_tracking_freeze_v2_orientation_is_an_angle_against_freeze_angle_rad(tmp_path, level, jitter, frozen):
    rotation = lambda i: quaternion(jitter * (i % 2), (-1.0) ** i)  # noqa: E731
    world = _freeze(tmp_path, level, camera(lambda i: STILL, rotation), policy={"freeze_angle_rad": 1e-3})
    expected = 1 if frozen and level != "integrity" else 0
    assert len(only(world, "tracking.freeze")) == expected


@pytest.mark.parametrize("level", LEVELS)
@covers("tracking.freeze@observation/continues")
def test_tracking_freeze_startup_hold_is_reported_from_the_first_row(tmp_path, level):
    rotation = lambda i: quaternion(0.0 if i < 20 else 0.05 * (i - 19))  # noqa: E731
    world = _freeze(tmp_path, level, camera(lambda i: STILL, rotation))
    expect(world, "tracking.freeze", level, phase="observation", frame_index=frozen_at(), **WARN)


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_freeze_discontinuities_restart_the_hold(tmp_path, level):
    """A jump in position or orientation every few rows leaves no still stretch longer than the limit."""
    position = lambda i: [1.0 * (i // 5), 0.5, 1.5]  # noqa: E731
    rotation = lambda i: quaternion(1.2 * (i // 7))  # noqa: E731
    world = _freeze(tmp_path, level, camera(position, rotation))
    assert only(world, "tracking.freeze") == []


@pytest.mark.parametrize("level", LEVELS)
def test_tracking_freeze_default_angle_tolerance_is_one_microradian(tmp_path, level):
    assert CapturePolicy().freeze_angle_rad == 1e-6 and CapturePolicy().freeze_tolerance == 1e-6
    assert CapturePolicy().freeze_version == 2
    world = _freeze(tmp_path, level, camera(lambda i: STILL, lambda i: quaternion(1e-3 * (i % 2))))
    assert only(world, "tracking.freeze") == []  # 1e-3 rad of orientation change is movement


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("version", [0, 3, 1.5, -1])
def test_capture_policy_freeze_version_other_than_one_or_two_is_refused(tmp_path, level, version):
    with pytest.raises(ValueError, match="freeze_version"):
        open_world(tmp_path, level, policy={"freeze_version": version})


@pytest.mark.parametrize("fraction", [1.5, 2])
def test_capture_policy_fraction_above_one_is_refused(tmp_path, fraction):
    with pytest.raises(ValueError, match="at most 1"):
        open_world(tmp_path, "capture", policy={"reference_offset_fraction": fraction})


def test_capture_policy_keeps_the_old_field_order_and_appends_the_new_ones():
    names = [f.name for f in dataclasses.fields(CapturePolicy)]
    assert names[: len(LEGACY_FIELDS)] == LEGACY_FIELDS
    assert {"freeze_angle_rad", "freeze_version", "reference_offset_s", "reference_offset_fraction"} <= set(
        names[len(LEGACY_FIELDS) :]
    )
    assert CapturePolicy(*range(1, len(LEGACY_FIELDS) + 1)).max_duration_s == len(LEGACY_FIELDS)


# -- timing.reference_offset ------------------------------------------------------------------------------------
def shifted(shift: float, first: int = 0, last: int = CLEAN, *, uncertainty: float | None = 0.0):
    """A capture timing whose images ``first <= i < last`` are mapped ``shift`` seconds late."""
    segments = []
    for start, end, extra in ((0, first, 0.0), (first, last, shift), (last, CLEAN, 0.0)):
        if start < end:
            segments.append(ClockSegment(start, end, 0.0, extra, uncertainty=uncertainty))
    return capture(segments)


def _offset(tmp_path, level, timing, policy=None, name="shard", **kw):
    world = open_world(tmp_path, level, policy=policy, name=name)
    assert finish(world, clean_episode(world, timing=timing, **kw)) is not None
    return world


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.reference_offset@episode_close/continues")
def test_reference_offset_single_shifted_camera_warns_with_worst_row_and_fraction(tmp_path, level):
    world = _offset(tmp_path, level, {support.MAIN: shifted(0.2)})
    f = expect(
        world,
        "timing.reference_offset",
        level,
        phase="episode_close",
        video_id=support.MAIN,
        episode_index=0,
        observed=approx(0.2, abs=0.005),
        expected=approx(0.1),
        unit="s",
        **WARN,
    )
    if f is not None:
        assert f"row {f.frame_index}" in f.message and f"{CLEAN} of {CLEAN} rows (100%)" in f.message


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.reference_offset@episode_close/continues")
def test_reference_offset_every_camera_shifted_equally_still_warns_though_they_agree(tmp_path, level):
    world = _offset(tmp_path, level, {v: shifted(0.2) for v in support.VIEW_IDS})
    assert only(world, "timing.alignment") == []
    found = only(world, "timing.reference_offset")
    assert sorted(f.video_id for f in found) == ([] if level == "integrity" else sorted(support.VIEW_IDS))


@pytest.mark.parametrize("level", LEVELS)
def test_reference_offset_aligned_camera_is_quiet(tmp_path, level):
    world = _offset(tmp_path, level, {support.MAIN: shifted(0.0)})
    assert only(world, "timing.reference_offset") == []
    assert only(world, "validation.skipped") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.reference_offset@episode_close/continues")
def test_reference_offset_nonzero_mp4_origin(tmp_path, level):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "v.mp4"
        frames = [support.pattern(support.MAIN, i % 15) for i in range(CLEAN)]
        support.encode_mp4(path, frames, pts_offset=5.0)
        data = path.read_bytes()
    origin = pts_of(data)[0]
    assert origin > 1.0

    def run(anchor, name):
        world = open_world(tmp_path, level, name=name)
        episode = begin(world)
        write_rows(episode)
        put_video(
            episode,
            support.MAIN,
            data=data,
            timing=capture([ClockSegment(0, CLEAN, anchor, 0.0, uncertainty=0.0)]),
        )
        put_videos(episode, skip=(support.MAIN,))
        assert finish(world, episode) is not None
        return world

    assert only(run(origin, "aligned"), "timing.reference_offset") == []
    wrong = run(0.0, "unanchored")  # the origin is read as a 5 s offset
    expect(wrong, "timing.reference_offset", level, phase="episode_close", video_id=support.MAIN, **WARN)


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.reference_offset@episode_close/continues")
def test_reference_offset_drift_warns_at_the_end_and_small_drift_does_not(tmp_path, level):
    drifting = capture([ClockSegment(0, CLEAN, 0.0, 0.0, rate=1.5, uncertainty=0.0)])
    world = _offset(tmp_path, level, {support.MAIN: drifting})
    expect(
        world,
        "timing.reference_offset",
        level,
        phase="episode_close",
        video_id=support.MAIN,
        frame_index=CLEAN - 1,
        **WARN,
    )


@pytest.mark.parametrize("level", LEVELS)
def test_reference_offset_small_drift_is_quiet(tmp_path, level):
    slight = capture([ClockSegment(0, CLEAN, 0.0, 0.0, rate=1.01, uncertainty=0.0)])
    assert only(_offset(tmp_path, level, {support.MAIN: slight}), "timing.reference_offset") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.reference_offset@episode_close/continues")
def test_reference_offset_middle_third_shift_warns_with_count_and_fraction(tmp_path, level):
    world = _offset(tmp_path, level, {support.MAIN: shifted(0.2, 11, 22)})
    f = expect(
        world,
        "timing.reference_offset",
        level,
        phase="episode_close",
        video_id=support.MAIN,
        observed=approx(0.2, abs=0.005),
        **WARN,
    )
    if f is not None:
        assert "11 of 33 rows (33%)" in f.message and 11 <= f.frame_index < 22


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(("rows", "warns"), [(3, False), (4, True)])
def test_reference_offset_fraction_threshold_is_exclusive_above_ten_percent(tmp_path, level, rows, warns):
    world = _offset(tmp_path, level, {support.MAIN: shifted(0.2, 10, 10 + rows)})  # 3 of 33 is 9%, 4 of 33 is 12%
    assert len(only(world, "timing.reference_offset")) == (1 if warns and level != "integrity" else 0)


@pytest.mark.parametrize("level", LEVELS)
def test_reference_offset_policy_overrides(tmp_path, level):
    quiet = _offset(
        tmp_path, level, {support.MAIN: shifted(0.2, 11, 22)}, policy={"reference_offset_fraction": 0.5}
    )
    assert only(quiet, "timing.reference_offset") == []
    wide = _offset(tmp_path, level, {support.MAIN: shifted(0.2)}, policy={"reference_offset_s": 0.3}, name="wide")
    assert only(wide, "timing.reference_offset") == []


@pytest.mark.parametrize("level", LEVELS)
def test_reference_offset_allowance_grows_with_the_stated_uncertainty(tmp_path, level):
    world = _offset(tmp_path, level, {support.MAIN: shifted(0.2, uncertainty=0.15)})
    assert only(world, "timing.reference_offset") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("validation.skipped@episode_close/continues")
def test_reference_offset_unknown_uncertainty_is_reported_as_skipped(tmp_path, level):
    world = _offset(tmp_path, level, {support.MAIN: shifted(0.2, uncertainty=None)})
    assert only(world, "timing.reference_offset") == []
    skipped = only(world, "validation.skipped", expected="timing.reference_offset")
    if level == "integrity":
        assert skipped == []
        return
    assert len(skipped) == 1
    f = skipped[0]
    assert (f.severity, f.effect, f.phase, f.video_id, f.episode_index) == (
        "info",
        "continues",
        "episode_close",
        support.MAIN,
        0,
    )
    assert "uncertainty" in f.message


@pytest.mark.parametrize("level", LEVELS)
@covers("validation.skipped@episode_close/continues")
def test_reference_offset_image_count_unlike_row_count_is_reported_as_skipped(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    put_video(episode, support.MAIN, CLEAN - 3, timing=capture(count=CLEAN - 3, uncertainty=0.0))
    put_videos(episode, skip=(support.MAIN,))
    episode.end_episode()
    world.shard.end_shard()
    assert only(world, "timing.reference_offset") == []
    skipped = only(world, "validation.skipped", expected="timing.reference_offset")
    assert len(skipped) == (0 if level == "integrity" else 1)
    if skipped:
        assert skipped[0].video_id == support.MAIN and "rows cannot be matched" in skipped[0].message


@pytest.mark.parametrize("level", LEVELS)
def test_reference_offset_generated_playback_clock_is_not_judged(tmp_path, level):
    world = _offset(tmp_path, level, None)
    assert only(world, "timing.reference_offset") == []
    assert only(world, "validation.skipped", expected="timing.reference_offset") == []


@pytest.mark.parametrize("level", LEVELS)
def test_reference_offset_only_the_shifted_camera_is_named(tmp_path, level):
    world = _offset(tmp_path, level, {support.MAIN: shifted(0.0), support.WRIST_L: shifted(0.2)})
    assert {f.video_id for f in only(world, "timing.reference_offset")} == (
        set() if level == "integrity" else {support.WRIST_L}
    )


# -- subtask.no_observations ------------------------------------------------------------------------------------
SOURCE = "annot-1"


def _episode(world, cuts, labels=None):
    """An episode whose subtask occurrences are the consecutive intervals between ``cuts``."""
    episode = clean_episode(world)
    for n, (start, end) in enumerate(zip(cuts, cuts[1:], strict=False)):
        label = labels[n] if labels else f"s{n}"
        assert episode.write_subtask(label, start=start, end=end, source_id=SOURCE) is True
    return episode


def _sub(tmp_path, level, cuts, labels=None, name="shard"):
    world = open_world(tmp_path, level, name=name)
    assert finish(world, _episode(world, cuts, labels)) is not None
    return world


END = 5.0
BETWEEN = (STAMPS[15] + 0.01, STAMPS[15] + 0.02)  # holds no row: neighbours are about 0.03 s away


@pytest.mark.parametrize("level", LEVELS)
@covers("subtask.no_observations@episode_close/continues")
def test_subtask_no_observations_warns_for_an_interval_shorter_than_a_frame(tmp_path, level):
    world = _sub(tmp_path, level, [0.0, BETWEEN[0], BETWEEN[1], END], ["a", "gap", "c"])
    f = expect(
        world,
        "subtask.no_observations",
        level,
        phase="episode_close",
        episode_index=0,
        source_id=SOURCE,
        observed=0,
        expected=1,
        unit="observations",
        **WARN,
    )
    if f is not None:
        assert (
            "occurrence 1" in f.message and "'gap'" in f.message and f"{BETWEEN[0]:g}-{BETWEEN[1]:g}" in f.message
        )


@pytest.mark.parametrize("level", LEVELS)
@covers("subtask.no_observations@episode_close/continues")
def test_subtask_no_observations_repeated_labels_are_judged_by_occurrence(tmp_path, level):
    cuts = [0.0, BETWEEN[0], BETWEEN[1], 0.8, END]
    world = _sub(tmp_path, level, cuts, ["a", "b", "a", "b"])  # occurrence 1 is empty, occurrence 3 is not
    found = only(world, "subtask.no_observations")
    assert [("occurrence 1" in f.message and "'b'" in f.message) for f in found] == (
        [] if level == "integrity" else [True]
    )


@pytest.mark.parametrize("level", LEVELS)
def test_subtask_no_observations_a_short_interval_holding_a_row_is_quiet(tmp_path, level):
    world = _sub(tmp_path, level, [0.0, STAMPS[15], STAMPS[15] + 1e-4, END])
    assert only(world, "subtask.no_observations") == []


@pytest.mark.parametrize("level", LEVELS)
def test_subtask_no_observations_start_is_inclusive_end_is_exclusive(tmp_path, level):
    start_row = _sub(tmp_path, level, [0.0, STAMPS[15], STAMPS[15] + 0.01, END], name="start")
    assert only(start_row, "subtask.no_observations") == []  # the row at ``start`` belongs to the interval
    stored = float(np.float32(STAMPS[16]))  # rows are compared at their delivered float32 value
    end_row = _sub(tmp_path, level, [0.0, stored - 0.01, stored, END], name="end")
    assert len(only(end_row, "subtask.no_observations")) == (
        0 if level == "integrity" else 1
    )  # row 16 is not held


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("row", [k for k in range(1, CLEAN - 1) if float(np.float32(STAMPS[k])) != STAMPS[k]][:3])
def test_subtask_no_observations_uses_the_float32_stored_timestamp(tmp_path, level, row):
    stored = float(np.float32(STAMPS[row]))
    holds = _sub(tmp_path, level, [0.0, stored, stored + 0.01, END], name="stored")
    assert only(holds, "subtask.no_observations") == []
    cuts = [0.0, STAMPS[row], STAMPS[row] + 0.01, END]
    rounded_down = stored < STAMPS[row]  # a start above the stored value leaves the row to the previous occurrence
    world = _sub(tmp_path, level, cuts, name="supplied")
    assert len(only(world, "subtask.no_observations")) == (1 if rounded_down and level != "integrity" else 0)


@pytest.mark.parametrize("level", LEVELS)
def test_subtask_no_observations_t1_episode_without_subtasks_is_quiet(tmp_path, level):
    world = open_world(tmp_path, level)
    assert finish(world, clean_episode(world)) is not None
    assert only(world, "subtask.no_observations") == []


@pytest.mark.parametrize("level", LEVELS)
def test_subtask_no_observations_covering_intervals_are_quiet(tmp_path, level):
    world = _sub(tmp_path, level, [0.0, STAMPS[10], STAMPS[20], END])
    assert only(world, "subtask.no_observations") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("subtask.no_observations@episode_close/continues")
def test_subtask_no_observations_reports_at_most_five_per_episode(tmp_path, level):
    cuts = [0.0]
    for row in range(2, 10):  # a filler holding row ``row`` then an empty interval after it
        cuts += [STAMPS[row] + 0.005, STAMPS[row] + 0.006]
    cuts.append(END)
    world = _sub(tmp_path, level, cuts)
    found = only(world, "subtask.no_observations")
    assert [f.message.split()[2] for f in found] == ([] if level == "integrity" else ["1", "3", "5", "7", "9"])
