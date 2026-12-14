# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Inconsistent intrinsics, hand geometry that was never filled in, and pauses between stored rows."""

from __future__ import annotations

import numpy as np
import pytest
from support import MAIN, WRIST_L, calibration, metadata, read_shard
from vsupport import (
    CLEAN,
    LEVELS,
    approx,
    begin,
    clean_episode,
    covers,
    expect,
    finish,
    only,
    open_world,
    pose,
    put_videos,
    write_rows,
)

REJECT = {"severity": "error", "effect": "input_rejected"}
WARN = {"severity": "warning", "effect": "continues"}
LEFT_CONF, RIGHT_CONF = "left_hand_confidence", "right_hand_confidence"
IDENTITY = np.tile([0.0, 0.0, 0.0, 1.0], (21, 1))


# -- calibration.inconsistent -------------------------------------------------------------------------------------
def _cal(model="pinhole", names=("fx", "fy", "cx", "cy"), values=(50.0, 51.0, 32.0, 24.0), view=MAIN):
    cal = calibration()
    cal["views"][view] = {"model": model, "parameter_names": list(names), "intrinsics": list(values)}
    return cal


def _refused(tmp_path, level, cal):
    world = open_world(tmp_path, level)
    assert world.shard.begin_episode(metadata("ep-1"), cal) is None
    return world


def _retry_publishes(world):
    """A corrected declaration on the same shard opens, stores the episode and publishes."""
    assert world.shard.episodes == [] or len(world.shard.episodes) == 0
    episode = begin(world)
    write_rows(episode)
    put_videos(episode)
    path = finish(world, episode)
    assert path is not None
    assert read_shard(path).episodes.num_rows == 1


BAD_DECLARATIONS = {
    "repeated_name": (_cal(names=("fx", "fx", "cx", "cy")), "fx", "fx", "each name once"),
    "zero_fx": (_cal(values=(0.0, 51.0, 32.0, 24.0)), "fx", 0.0, "> 0"),
    "negative_fx": (_cal(values=(-5.0, 51.0, 32.0, 24.0)), "fx", -5.0, "> 0"),
    "zero_fy": (_cal(values=(50.0, 0.0, 32.0, 24.0)), "fy", 0.0, "> 0"),
    "negative_fy": (_cal(values=(50.0, -1.0, 32.0, 24.0)), "fy", -1.0, "> 0"),
    "repeated_in_custom": (
        _cal("custom", ("a", "a", "b", "c"), (1.0, 2.0, 3.0, 4.0)),
        "repeats",
        "a",
        "each name once",
    ),
}


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("case", sorted(BAD_DECLARATIONS))
@covers("calibration.inconsistent@declaration/input_rejected")
def test_calibration_inconsistent_refuses_the_declaration(tmp_path, level, case):
    cal, word, observed, expected = BAD_DECLARATIONS[case]
    world = _refused(tmp_path, level, cal)
    f = expect(
        world,
        "calibration.inconsistent",
        level,
        phase="declaration",
        video_id=MAIN,
        episode_index=None,
        frame_index=None,
        observed=observed,
        expected=expected,
        **REJECT,
    )
    assert f.field == f"calibration.views.{MAIN}.intrinsics"
    assert MAIN in f.message
    assert word in f.message or "repeats" in f.message
    assert world.shard.episodes == []  # nothing was opened
    _retry_publishes(world)


@pytest.mark.parametrize("level", LEVELS)
@covers("calibration.inconsistent@declaration/input_rejected")
def test_calibration_inconsistent_names_the_view_that_is_wrong(tmp_path, level):
    world = _refused(tmp_path, level, _cal(values=(0.0, 51.0, 32.0, 24.0), view=WRIST_L))
    expect(
        world,
        "calibration.inconsistent",
        level,
        phase="declaration",
        video_id=WRIST_L,
        field=f"calibration.views.{WRIST_L}.intrinsics",
        **REJECT,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("calibration.inconsistent@declaration/input_rejected")
def test_calibration_inconsistent_refusal_writes_nothing(tmp_path, level):
    world = _refused(tmp_path, level, _cal(values=(0.0, 51.0, 32.0, 24.0)))
    staged = sorted(p.name for p in world.shard.staging.rglob("*") if p.is_file())
    assert not [n for n in staged if n.endswith((".mp4", ".parquet"))], staged
    world.shard.discard()


@pytest.mark.parametrize("level", LEVELS)
def test_calibration_null_view_still_backfills(tmp_path, level):
    world = open_world(tmp_path, level)
    cal = calibration()
    cal["views"][MAIN] = None
    episode = world.shard.begin_episode(metadata("ep-1"), cal)
    assert episode is not None
    write_rows(episode)
    put_videos(episode)
    assert finish(world, episode) is not None
    assert only(world, "calibration.inconsistent") == []


@pytest.mark.parametrize("level", LEVELS)
def test_calibration_unfamiliar_model_with_sane_values_is_accepted(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = world.shard.begin_episode(
        metadata("ep-1"), _cal("custom", ("k1", "k2", "k3", "k4"), (0.0, -1.0, 0.0, 2.0))
    )
    assert episode is not None  # focal names are not interpreted outside the pinhole model
    write_rows(episode)
    put_videos(episode)
    assert finish(world, episode) is not None
    assert only(world, "calibration.inconsistent") == []


@pytest.mark.parametrize("level", LEVELS)
def test_calibration_numpy_parameter_names_are_accepted(tmp_path, level):
    world = open_world(tmp_path, level)
    cal = _cal(names=np.array(["fx", "fy", "cx", "cy"]), values=np.array([50.0, 51.0, 32.0, 24.0]))
    episode = world.shard.begin_episode(metadata("ep-1"), cal)
    assert episode is not None
    write_rows(episode)
    put_videos(episode)
    assert finish(world, episode) is not None
    assert only(world, "calibration.inconsistent") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("calibration.inconsistent@declaration/input_rejected")
def test_calibration_numpy_repeated_parameter_name_is_refused(tmp_path, level):
    cal = _cal(names=np.array(["fx", "fx", "cx", "cy"]))
    world = _refused(tmp_path, level, cal)
    expect(world, "calibration.inconsistent", level, phase="declaration", video_id=MAIN, observed="fx", **REJECT)
    _retry_publishes(world)


@pytest.mark.parametrize("level", LEVELS)
def test_calibration_names_are_not_matched_against_a_canonical_order(tmp_path, level):
    """``cx`` first with a pinhole model: only the listed order of names and values is read, no reordering."""
    world = open_world(tmp_path, level)
    cal = _cal(names=("cx", "cy", "fy", "fx"), values=(32.0, 24.0, 51.0, 50.0))
    assert world.shard.begin_episode(metadata("ep-1"), cal) is not None
    assert only(world, "calibration.inconsistent") == []
    world.shard.discard()


# -- hand.geometry_missing --------------------------------------------------------------------------------------
def _geometry(side, *, confidence=0.9, mask=1, zero_joints=None, rotations=IDENTITY):
    """A hand with unit rotations and positions that are all zero (or only ``zero_joints`` zero)."""
    rng = np.random.default_rng(7)
    pos = rng.uniform(-0.5, 0.5, (21, 3))
    if zero_joints is None:
        pos[:] = 0.0
    else:
        pos[zero_joints] = 0.0
    return {
        f"observation.state.hand_{side}_cam": pos,
        f"observation.state.hand_{side}_cam_rotation": rotations,
        f"{side}_hand_mask": mask,
        f"{side}_hand_confidence": confidence,
    }


def _fields(**hands):
    return lambda i: {**pose(i), **{k: v for side, kw in hands.items() for k, v in _geometry(side, **kw).items()}}


def _geo_run(tmp_path, level, fields, **kw):
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world, fields=fields, **kw))
    return world


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("level", LEVELS)
@covers("hand.geometry_missing@observation/continues")
def test_hand_geometry_missing_warns_once_per_episode_and_side(tmp_path, level, side):
    world = _geo_run(tmp_path, level, _fields(**{side: {}}))
    name = f"observation.state.hand_{side}_cam"
    f = expect(
        world,
        "hand.geometry_missing",
        level,
        phase="observation",
        frame_index=0,
        source_id=f"{side}_hand",
        field=name,
        observed="all zero",
        expected="measured joint positions",
        **WARN,
    )
    if f is not None:
        assert side in f.message
    other = "right" if side == "left" else "left"
    assert only(world, "hand.geometry_missing", source_id=f"{other}_hand") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("hand.geometry_missing@observation/continues")
def test_hand_geometry_missing_reports_each_side_once(tmp_path, level):
    world = _geo_run(tmp_path, level, _fields(left={}, right={}))
    assert len(only(world, "hand.geometry_missing")) == (0 if level == "integrity" else 2)
    assert world.shard._findings is not None


@pytest.mark.parametrize("level", LEVELS)
@covers("hand.geometry_missing@observation/continues")
def test_hand_geometry_missing_is_reported_again_in_the_next_episode(tmp_path, level):
    world = open_world(tmp_path, level)
    for n in (1, 2):
        episode = clean_episode(world, fields=_fields(right={}), episode_id=f"ep-{n}")
        episode.end_episode()
    world.shard.end_shard()
    assert len(only(world, "hand.geometry_missing")) == (0 if level == "integrity" else 2)


@pytest.mark.parametrize("level", LEVELS)
@covers("hand.geometry_missing@observation/continues")
def test_hand_geometry_missing_mask_false_with_zero_positions_still_warns(tmp_path, level):
    world = _geo_run(tmp_path, level, _fields(right={"mask": 0}))
    expect(world, "hand.geometry_missing", level, phase="observation", source_id="right_hand", **WARN)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    "hand",
    [
        pytest.param(
            {"confidence": 0.0, "mask": 0, "rotations": np.zeros((21, 4))}, id="measured_zero_confidence_sentinel"
        ),
        pytest.param({"zero_joints": [3]}, id="single_zero_joint"),
        pytest.param(
            {"zero_joints": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]}, id="20_zero"
        ),
        pytest.param({"zero_joints": [], "mask": 0}, id="mask_zero_real_positions"),
    ],
)
def test_hand_geometry_missing_is_silent_for_these_hands(tmp_path, level, hand):
    world = _geo_run(tmp_path, level, _fields(right=hand))
    assert only(world, "hand.geometry_missing") == []


@pytest.mark.parametrize("level", LEVELS)
def test_hand_geometry_missing_is_silent_when_confidence_is_unknown(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=[RIGHT_CONF])
    zero = _geometry("right")

    def fields(i):
        row = {**pose(i), **zero}
        row.pop(RIGHT_CONF)
        return row

    write_rows(episode, fields=fields)
    put_videos(episode)
    finish(world, episode)
    assert only(world, "hand.geometry_missing") == []
    skipped = {(f.expected, f.source_id, f.severity) for f in only(world, "validation.skipped")}
    sentinel = ("hand.zero_confidence_sentinel", "right_hand", "info")
    geometry = ("hand.geometry_missing", "right_hand", "info")
    assert skipped == ({sentinel} if level == "integrity" else {sentinel, geometry})


@pytest.mark.parametrize("level", LEVELS)
def test_hand_geometry_missing_is_silent_for_ordinary_tracking(tmp_path, level):
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    assert only(world, "hand.geometry_missing") == []


# -- timing.observation_gap -------------------------------------------------------------------------------------
STEP = 0.0625  # binary fractions, so a gap compares exactly against a threshold


def _stamps(count=CLEAN, gaps=None):
    """Rows ``STEP`` apart; ``gaps`` maps a row index to the extra seconds before it."""
    out, now = [], 0.0
    for i in range(count):
        now += (gaps or {}).get(i, 0.0) + (STEP if i else 0.0)
        out.append(now)
    return out


def _gap_run(tmp_path, level, stamps, *, policy=None, wait=False, handler="record", name="shard"):
    world = open_world(tmp_path, level, policy=policy, handler=handler, name=name)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows(episode, len(stamps), stamps=stamps)
    put_videos(episode, len(stamps))
    episode.end_episode(wait_for_validation=wait)
    world.shard.end_shard()
    return world


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("level", LEVELS)
@covers("timing.observation_gap@observation/continues")
def test_timing_observation_gap_warns_with_both_rows_and_the_interval(tmp_path, level, wait):
    world = _gap_run(tmp_path, level, _stamps(gaps={10: 0.4375}), wait=wait)  # 0.0625 + 0.4375 = 0.5 s
    f = expect(
        world,
        "timing.observation_gap",
        level,
        phase="observation",
        frame_index=10,
        episode_index=0,
        observed=approx(0.5),
        expected=0.25,
        unit="s",
        **WARN,
    )
    if f is not None:
        assert "9" in f.message and "10" in f.message and "0.5" in f.message


@pytest.mark.parametrize("level", LEVELS)
def test_timing_observation_gap_is_silent_for_a_regular_stream_and_the_first_frame(tmp_path, level):
    world = _gap_run(tmp_path, level, _stamps())
    assert only(world, "timing.observation_gap") == []
    world = _gap_run(tmp_path, level, _stamps(gaps={0: 5.0}), name="second")  # the first row has no predecessor
    assert only(world, "timing.observation_gap") == []


@pytest.mark.parametrize("level", LEVELS)
def test_timing_observation_gap_equal_to_the_threshold_is_silent(tmp_path, level):
    world = _gap_run(tmp_path, level, _stamps(gaps={10: 0.25 - STEP}))  # exactly observation_gap_s
    assert only(world, "timing.observation_gap") == []


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.observation_gap@observation/continues")
def test_timing_observation_gap_just_above_the_threshold_warns(tmp_path, level):
    world = _gap_run(tmp_path, level, _stamps(gaps={10: 0.25 - STEP + STEP / 4}))
    expect(world, "timing.observation_gap", level, phase="observation", frame_index=10, **WARN)


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.observation_gap@observation/continues")
def test_timing_observation_gap_threshold_is_a_policy_override(tmp_path, level):
    policy = {"observation_gap_s": 0.5}
    silent = _gap_run(tmp_path, level, _stamps(gaps={10: 0.5 - STEP}), policy=policy)  # exactly 0.5
    assert only(silent, "timing.observation_gap") == []
    loud = _gap_run(tmp_path, level, _stamps(gaps={10: 0.5}), policy=policy, name="loud")  # 0.5625 s
    expect(
        loud,
        "timing.observation_gap",
        level,
        phase="observation",
        frame_index=10,
        observed=approx(0.5625),
        expected=0.5,
        **WARN,
    )


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("level", LEVELS)
@covers("timing.observation_gap@observation/continues")
def test_timing_observation_gap_reports_at_most_five_per_episode(tmp_path, level, wait):
    gaps = {i: 0.5 for i in range(2, 30, 3)}  # ten gaps
    world = _gap_run(tmp_path, level, _stamps(gaps=gaps), wait=wait)
    found = only(world, "timing.observation_gap")
    assert [f.frame_index for f in found] == ([] if level == "integrity" else [2, 5, 8, 11, 14])


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.observation_gap@observation/continues")
def test_timing_observation_gap_budget_is_per_episode(tmp_path, level):
    world = open_world(tmp_path, level)
    for n in range(2):
        episode = world.shard.begin_episode(metadata(f"ep-{n}"), calibration())
        stamps = _stamps(gaps={i: 0.5 for i in range(2, 30, 3)})
        write_rows(episode, len(stamps), stamps=stamps)
        put_videos(episode, len(stamps))
        episode.end_episode()
    world.shard.end_shard()
    found = only(world, "timing.observation_gap")
    assert len(found) == (0 if level == "integrity" else 10)


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("level", LEVELS)
def test_timing_observation_gap_without_a_handler_does_not_disturb_the_shard(tmp_path, level, wait):
    world = _gap_run(tmp_path, level, _stamps(gaps={10: 0.5}), wait=wait, handler=None)
    assert world.published is not None
