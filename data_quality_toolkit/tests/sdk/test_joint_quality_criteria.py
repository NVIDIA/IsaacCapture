# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The four Joint Quality members: each must detect its own failure, not only pass.

The first half drives the compute functions with a hand-built prepared episode so every error is exact. The second
half runs the public gate on synthetic Human-1M shards whose hands follow the H2 arms exactly, with a stand-in for
the hand IK so no grounding stack is needed.
"""

from __future__ import annotations

import joint_quality_support as S
import numpy as np
import pytest
from data_quality_toolkit.sdk.criteria import joint_quality as jq
from data_quality_toolkit.sdk.errors import EvidenceUnavailable

DT = S.DT
N = 20
#: Weighted time of an N-row episode: every row stands for the interval after it, and the last row has none.
TOTAL = (N - 1) * DT
PROFILE = S.settings()
LEFT_HAND = slice(7, 29)  # a left hand joint's command columns: left arm 0-6, left hand 7-28


def wrist(**kwargs):
    return jq.compute_wrist_pose_fidelity(S.retargeted(**kwargs), PROFILE)


def hands(**kwargs):
    return jq.compute_hand_articulation_fidelity(S.retargeted(**kwargs), PROFILE)


def smooth(**kwargs):
    return jq.compute_command_smoothness(S.retargeted(**kwargs), PROFILE)


def feasible(**kwargs):
    return jq.compute_joint_feasibility(S.retargeted(**kwargs), PROFILE)


def with_rows(base, rows, value):
    """A copy of ``base`` with ``base[rows] = value``."""
    out = base.copy()
    out[rows] = value
    return out


def pose_error(rows, translation=(0, 0, 0), about_z=0.0, side="left"):
    """The ``left_wrist_fk`` array whose rows ``rows`` miss the identity target by the given amounts."""
    fk = np.tile(np.eye(4), (N, 1, 1))
    for row in range(N):
        if row in rows:
            fk[row] = S.trans(*translation) @ S.rot("z", about_z)
    return {f"{side}_wrist_fk": fk}


# --- wrist_pose_fidelity --------------------------------------------------------------------------


def test_a_perfect_wrist_scores_full_credit():
    out = wrist()
    assert (out["score"], out["level"]) == (1.0, 2)
    assert out["metrics"]["peak_position_mm"] == 0 and out["evidence"]["failing_intervals"] == []


@pytest.mark.parametrize(
    ("kwargs", "level"),
    [
        ({"translation": (0.015, 0, 0)}, 2),  # 15 mm is under the 20 mm limit
        ({"translation": (0.025, 0, 0)}, 0),
        ({"about_z": np.radians(5)}, 2),  # 5 degrees is under the 10 degree limit
        ({"about_z": np.radians(15)}, 0),
        ({"about_z": np.pi / 2}, 0),  # a constant quarter turn about a tool axis
    ],
)
def test_a_wrist_that_misses_its_target_in_position_or_orientation_fails(kwargs, level):
    out = wrist(**pose_error(range(N), **kwargs))
    assert out["level"] == level
    if level == 0:
        assert out["score"] == 0.0
        assert out["evidence"]["failing_intervals"][0]["rows"] == [0, N - 1]


def test_the_peak_errors_are_reported_in_their_units():
    out = wrist(**pose_error(range(N), translation=(0.015, 0, 0), about_z=np.radians(5)))
    assert out["metrics"]["peak_position_mm"] == pytest.approx(15.0)
    assert out["metrics"]["peak_rotation_deg"] == pytest.approx(5.0)


def test_the_score_is_the_failing_share_of_weighted_time_and_the_interval_is_reported():
    out = wrist(**pose_error({5, 6}, translation=(0.05, 0, 0)))
    assert out["score"] == pytest.approx(1 - 2 / (N - 1))
    assert out["level"] == 1  # under full credit, over the minimum
    interval = out["evidence"]["failing_intervals"][0]
    assert interval["rows"] == [5, 6] and interval["start_s"] == pytest.approx(1 + 5 * DT)
    assert interval["end_s"] == pytest.approx(1 + 7 * DT)


def test_a_failed_arm_solve_earns_nothing_even_if_its_pose_happens_to_match():
    states = {"left_arm_state": np.array([1 if 4 <= i <= 9 else 0 for i in range(N)], np.int8)}
    out = wrist(**states)
    assert out["score"] == pytest.approx(1 - 6 / (N - 1)) and out["level"] == 0
    assert out["evidence"]["failing_intervals"][0]["rows"] == [4, 9]
    assert out["evidence"]["limiting_side"] == "left"


def test_rows_without_an_observation_are_missing_evidence_not_a_failure():
    both = {f"{s}_wrist_valid": with_rows(np.ones(N, bool), slice(0, 5), False) for s in S.SIDES}
    states = {f"{s}_arm_state": with_rows(np.zeros(N, np.int8), slice(0, 5), 2) for s in S.SIDES}
    out = wrist(**both, **states)
    assert out["score"] == 1.0
    assert out["metrics"]["invalid_seconds"] == pytest.approx(5 * DT)
    assert out["evidence"]["coverage"] == pytest.approx(1 - 5 / (N - 1))


def test_a_side_with_no_eligible_time_makes_the_member_unavailable_not_a_pass():
    with pytest.raises(EvidenceUnavailable, match="no eligible time on the right side"):
        wrist(right_wrist_valid=np.zeros(N, bool), right_arm_state=np.full(N, 2, np.int8))


def test_eligible_time_below_the_minimum_coverage_is_unavailable():
    valid = with_rows(np.zeros(N, bool), slice(0, 6), True)  # 5 of 19 intervals on the right
    with pytest.raises(EvidenceUnavailable, match="below the required"):
        wrist(right_wrist_valid=valid)


def test_the_weaker_side_sets_the_score():
    out = wrist(**pose_error({3}, translation=(0.05, 0, 0), side="right"))
    assert out["evidence"]["limiting_side"] == "right"
    assert out["evidence"]["side_fractions"]["left"] == 1.0
    assert out["score"] == pytest.approx(1 - 1 / (N - 1))


def test_no_wrist_targets_without_a_camera_reference():
    kwargs = {"placement_available": False, "placement_reason": "the first camera pose is missing or unusable"}
    for compute in (jq.compute_wrist_pose_fidelity, jq.compute_command_smoothness, jq.compute_joint_feasibility):
        with pytest.raises(EvidenceUnavailable, match="first camera pose"):
            compute(S.retargeted(**kwargs), PROFILE)
    assert hands(**kwargs)["level"] == 2, "fingers need no placement"


def test_no_hand_model_leaves_the_wrist_measurable():
    kwargs = {"hand_available": False, "hand_reason": "grounding stack not installed"}
    for compute in (
        jq.compute_hand_articulation_fidelity,
        jq.compute_command_smoothness,
        jq.compute_joint_feasibility,
    ):
        with pytest.raises(EvidenceUnavailable, match="grounding stack not installed"):
            compute(S.retargeted(**kwargs), PROFILE)
    assert wrist(**kwargs)["level"] == 2


# --- hand_articulation_fidelity -------------------------------------------------------------------


@pytest.mark.parametrize(("residual", "level"), [(10.0, 2), (20.0, 0)])
def test_finger_residuals_are_held_to_the_landmark_limit(residual, level):
    out = hands(**{"left_hand_residual_mm": np.full((N, 1), residual)})
    assert out["level"] == level
    assert out["metrics"]["peak_landmark_mm"] == pytest.approx(residual)


def test_a_landmark_without_a_residual_or_a_failed_finger_solve_fails():
    residual = np.full((N, 1), 1.0)
    residual[3:5] = np.nan  # a row that was eligible but never measured
    out = hands(left_hand_residual_mm=residual)
    assert out["score"] == pytest.approx(1 - 2 / (N - 1))
    state = with_rows(np.zeros(N, np.int8), slice(10, 14), 1)
    out = hands(left_hand_state=state)
    assert out["score"] == pytest.approx(1 - 4 / (N - 1)) and out["evidence"]["failing_intervals"][0]["rows"] == [
        10,
        13,
    ]


def test_the_compared_landmarks_are_named_in_the_evidence():
    assert hands()["evidence"]["compared_landmarks"] == ["index_tip"]


# --- command_smoothness ---------------------------------------------------------------------------


def sinusoid(amplitude=0.1, columns=(0, 36)):
    t = np.arange(N) * DT
    angles = np.zeros((N, 58))
    for c in columns:
        angles[:, c] = amplitude * np.sin(2 * np.pi * 0.5 * t)
    return angles


def test_slow_commands_are_smooth():
    out = smooth(angles=sinusoid())
    assert out["level"] == 2
    assert 0 < out["metrics"]["peak_velocity_rad_s"] < 1 and out["metrics"]["peak_acceleration_rad_s2"] < 5


def test_a_jerky_command_fails_on_speed():
    angles = sinusoid()
    angles[1::2, 0] += 0.3  # 0.3 rad in one row interval is about 9.6 rad/s against a 6 rad/s budget
    out = smooth(angles=angles)
    assert out["level"] == 0 and out["metrics"]["peak_velocity_rad_s"] == pytest.approx(0.3 / DT, rel=0.1)
    assert out["evidence"]["failing_intervals"], "the failing interval is reported"


def test_a_speed_over_the_budget_fails_and_one_under_it_passes():
    ramp = lambda rate: np.outer(np.arange(N) * DT * rate, np.eye(58)[0])  # noqa: E731 -- one joint at ``rate`` rad/s
    assert smooth(angles=ramp(5.0))["level"] == 2
    fast = smooth(angles=ramp(7.0))
    assert fast["level"] == 0 and fast["metrics"]["peak_velocity_rad_s"] == pytest.approx(7.0)


def test_an_acceleration_over_budget_fails_even_when_every_speed_is_within_budget():
    velocity = np.where(np.arange(N) >= 10, 5.0, 0.0)  # stand still, then 5 rad/s at once
    angles = np.zeros((N, 58))
    angles[:, 0] = np.cumsum(velocity) * DT
    out = smooth(angles=angles)
    assert out["metrics"]["peak_velocity_rad_s"] <= 6.0 and out["metrics"]["peak_acceleration_rad_s2"] > 60.0
    assert out["level"] < 2 and out["evidence"]["failing_intervals"]


def test_a_failed_solve_at_either_end_of_an_interval_fails_it():
    state = with_rows(np.zeros(N, np.int8), 8, 1)
    out = smooth(left_arm_state=state)
    assert out["evidence"]["failing_intervals"][0]["rows"] == [7, 8]


def test_intervals_touching_rows_with_no_observation_are_excluded_not_bridged():
    angles = np.zeros((N, 58))
    angles[8:, 0] += 2.0  # a 2 rad jump between rows 7 and 8
    states = {
        f"{s}_{g}_state": with_rows(np.zeros(N, np.int8), slice(7, 9), 2) for s in S.SIDES for g in ("arm", "hand")
    }
    out = smooth(angles=angles, **states)
    assert out["level"] == 2, "the jump sits in an interval that has no observation at its ends"
    assert out["evidence"]["coverage"] < 1


# --- joint_feasibility ----------------------------------------------------------------------------


def test_commands_inside_the_bounds_are_feasible():
    out = feasible(angles=np.full((N, 58), 0.9))
    assert (out["level"], out["metrics"]["out_of_range_rows"]) == (2, 0) and out["advisories"] == []


def test_a_command_outside_a_bound_fails_those_rows_and_is_reported():
    angles = np.zeros((N, 58))
    angles[3:5, 10] = 1.5  # a left hand joint with a model bound of 1
    out = feasible(angles=angles)
    assert out["score"] == pytest.approx(1 - 2 / (N - 1))
    assert out["metrics"]["out_of_range_rows"] == 2 and out["advisories"] == [
        "2 rows have a command outside its bounds"
    ]
    assert out["evidence"]["failing_intervals"][0]["rows"] == [3, 4]
    assert out["evidence"]["limiting_side"] == "left"


def test_the_bound_itself_is_inside_and_just_beyond_it_is_not():
    on_bound, beyond = np.zeros((N, 58)), np.zeros((N, 58))
    on_bound[:, 0] = 1.0
    beyond[:, 0] = 1.0 + 1e-4
    assert feasible(angles=on_bound)["level"] == 2
    assert feasible(angles=beyond)["level"] == 0


def test_an_unbounded_joint_has_no_bound_to_leave():
    lower, upper = np.full(58, -1.0), np.full(58, 1.0)
    lower[0] = upper[0] = np.nan
    angles = np.zeros((N, 58))
    angles[:, 0] = 100.0
    assert feasible(angles=angles, lower=lower, upper=upper)["level"] == 2


def test_arm_rows_on_a_limit_are_reported_but_not_scored():
    out = feasible(left_at_limit=np.ones(N, bool))
    assert out["level"] == 2 and out["metrics"]["at_limit_rows"] == N


# --- time handling --------------------------------------------------------------------------------


def odd_times():
    times = 1.0 + np.arange(N) * DT
    times[7] = times[6]  # does not advance
    times[12] = np.nan  # not finite: the intervals into and out of it
    times[15:] += 0.5  # a gap larger than maximum_gap_s
    return times


def test_intervals_that_do_not_advance_are_not_finite_or_are_too_long_carry_no_weight():
    times = odd_times()
    out = wrist(times=times)
    assert out["evidence"]["excluded_intervals"] == 4  # 6->7 (equal), 11->12 and 12->13 (NaN), 14->15 (gap)
    assert out["evidence"]["gap_seconds"] == pytest.approx(0.5 + DT)
    # Row 7 repeats row 6, so the 7->8 interval spans two steps; 15 intervals remain, one of them double.
    assert out["metrics"]["eligible_seconds"] == pytest.approx((N - 1 - 4 + 1) * DT)


def test_commands_are_not_bridged_across_an_excluded_interval():
    times = odd_times()
    angles = np.zeros((N, 58))
    for row in (7, 12, 15):
        angles[row:, 0] += 3.0  # a jump at every excluded interval; bridged, each would be a huge speed
    assert smooth(times=times, angles=angles)["level"] == 2


def test_excluded_time_earns_no_passing_credit():
    # Intervals alternate between a normal step and a long gap. Every row that carries weight fails; the rows
    # that would pass carry none. A score above zero would mean the gaps were credited.
    times = np.concatenate([[1.0], 1.0 + np.cumsum([DT, S.GAP] * 9 + [DT])])[:N]
    heavy = np.array([i % 2 == 0 for i in range(N)])
    fk = np.tile(np.eye(4), (N, 1, 1))
    fk[heavy, 0, 3] = 0.1  # 100 mm off, on the weighted rows only
    out = wrist(times=times, left_wrist_fk=fk, right_wrist_fk=fk)
    assert out["score"] == 0.0 and out["level"] == 0


def test_an_episode_whose_every_interval_is_excluded_is_unavailable():
    with pytest.raises(EvidenceUnavailable, match="no interval advances"):
        wrist(times=1.0 + np.arange(N) * 1.0)
    with pytest.raises(EvidenceUnavailable, match="fewer than two rows"):
        wrist(times=np.array([1.0]), angles=np.zeros((1, 58)))


def test_the_gate_settings_are_required_and_a_raw_episode_is_refused():
    missing = S.settings()
    missing = type(missing)(
        profile_id="t/v1", config={k: v for k, v in missing.config.items() if k != "landmark_mm"}
    )
    with pytest.raises(EvidenceUnavailable, match=r"settings are missing: \['landmark_mm'\]"):
        jq.compute_hand_articulation_fidelity(S.retargeted(), missing)
    with pytest.raises(EvidenceUnavailable, match="needs the retarget preprocessing"):
        jq.compute_wrist_pose_fidelity({"not": "a product"}, PROFILE)


# --- through the public gate ----------------------------------------------------------------------


@pytest.fixture
def rig(tmp_path, monkeypatch):
    S.install_fake_hand(monkeypatch)
    return S.Rig(tmp_path)


def levels(result):
    return {k: v["level"] for k, v in result["members"].items()}


def test_reachable_stationary_motion_passes_every_member(rig):
    result = rig.gate(rig.recording())
    assert result["verdict"] == "Ready" and result["composite_score"] == 1.0
    assert levels(result) == dict.fromkeys(result["members"], 2)
    wrist_metrics = result["members"]["wrist_pose_fidelity"]["metrics"]
    assert wrist_metrics["peak_position_mm"] < 1.0 and wrist_metrics["peak_rotation_deg"] < 0.1


def test_a_constant_wrong_wrist_orientation_fails_the_wrist_member_despite_correct_motion(rig):
    # The recorded wrist is the arm's tool frame turned a quarter turn about its x axis, which this arm's wrist
    # joints cannot absorb; the benchmark's convention is the identity.
    result = rig.gate(rig.recording(data_from_tool=S.rot("x", np.pi / 2)))
    wrist_result = result["members"]["wrist_pose_fidelity"]
    assert wrist_result["level"] == 0 and wrist_result["evidence"]["failing_intervals"]
    assert (
        wrist_result["evidence"]["failing_intervals"][0]["reason"]
        == "arm solve failed or wrist error over its limit"
    )
    assert result["verdict"] == "Not Ready" and "wrist_pose_fidelity" in result["failed_criteria"]
    assert result["members"]["hand_articulation_fidelity"]["level"] == 2, "the fingers were untouched"
    assert result["members"]["joint_feasibility"]["level"] == 2, "the commands stay inside the model bounds"


def test_a_rotation_the_arm_can_absorb_is_followed_not_flagged(rig):
    # What the wrist member measures is the robot's fit to the data: a turn about the tool's z that the wrist
    # roll can take up is reached, so it scores full.
    result = rig.gate(rig.recording(data_from_tool=S.rot("z", np.pi / 2)))
    assert result["members"]["wrist_pose_fidelity"]["level"] == 2


def test_an_unreachable_target_fails_the_wrist_member_with_its_interval(rig):
    result = rig.gate(rig.recording(data_from_tool=S.trans(0, 0, 3.0)))
    wrist_result = result["members"]["wrist_pose_fidelity"]
    assert wrist_result["level"] == 0 and wrist_result["score"] == 0.0
    interval = wrist_result["evidence"]["failing_intervals"][0]
    assert interval["rows"] == [0, 23] and interval["start_s"] == pytest.approx(1.0)
    assert result["members"]["joint_feasibility"]["level"] == 2, "a failed solve still emits in-bound angles"


def test_a_fast_trajectory_fails_smoothness_and_the_identical_slow_one_passes(rig):
    slow = rig.gate(rig.recording(episode_id="slow"))
    fast = rig.gate(rig.recording(times=1.0 + np.arange(24) / 1024, episode_id="fast"))
    assert slow["members"]["command_smoothness"]["level"] == 2
    assert fast["members"]["command_smoothness"]["level"] == 0
    assert fast["members"]["command_smoothness"]["metrics"]["peak_velocity_rad_s"] > 6.0
    assert fast["members"]["wrist_pose_fidelity"]["level"] == 2, "only the time base differs"


def test_a_jerky_trajectory_fails_smoothness(rig):
    arms = {s: S.arm_path(s, 24, step=0.3) for s in S.SIDES}
    result = rig.gate(rig.recording(arms=arms))
    assert result["members"]["command_smoothness"]["level"] == 0
    assert result["members"]["wrist_pose_fidelity"]["level"] == 2


def test_a_commanded_joint_outside_its_bound_fails_feasibility(rig, monkeypatch):
    S.install_fake_hand(monkeypatch, S.FakeHand(angle=99.0))
    result = rig.gate(rig.recording())
    feasibility = result["members"]["joint_feasibility"]
    assert feasibility["level"] == 0 and feasibility["metrics"]["out_of_range_rows"] > 0
    assert feasibility["advisories"]
    assert result["members"]["wrist_pose_fidelity"]["level"] == 2


def test_a_time_gap_is_reported_and_not_bridged_for_derivatives(tmp_path, monkeypatch):
    S.install_fake_hand(monkeypatch)
    rig = S.Rig(tmp_path, edit=lambda gate: gate.update(velocity_limit_rad_s=3.0))
    arms = {s: S.arm_path(s, 24) for s in S.SIDES}
    for side in S.SIDES:
        arms[side][12:, 0] -= (
            0.5  # 0.5 rad in joint 0 between rows 11 and 12: 4 rad/s over the gap, over a 3 rad/s budget
        )
    jumped = rig.gate(rig.recording(arms=arms, episode_id="jump"))
    gapped = rig.gate(rig.recording(arms=arms, times=S.times_at(24, gap_at=11, gap=0.125), episode_id="gap"))
    assert jumped["members"]["command_smoothness"]["level"] < 2, "an ordinary interval must flag the jump"
    smooth_result = gapped["members"]["command_smoothness"]
    assert smooth_result["level"] == 2 and smooth_result["evidence"]["excluded_intervals"] == 1
    assert smooth_result["evidence"]["gap_seconds"] == pytest.approx(0.125)


def test_geometry_missing_on_one_side_is_unavailable_with_a_reason_never_a_pass(rig):
    rec = rig.recording()
    rec.hand_pos["right"] = rec.hand_rot["right"] = None
    result = rig.gate(rec, unavailable=(S.HAND["right"], S.HAND_ROT["right"]))
    assert result["verdict"] == "Incomplete" and result["composite_score"] is None
    for name in ("wrist_pose_fidelity", "hand_articulation_fidelity", "command_smoothness"):
        member = result["members"][name]
        assert member["status"] == "unavailable" and "right side" in member["diagnostic"]["reason"], name
        assert member["score"] is None


def test_feasibility_is_unavailable_when_one_side_has_no_observation_at_all(rig):
    rec = rig.recording()
    rec.hand_pos["right"] = rec.hand_rot["right"] = None
    result = rig.gate(rec, unavailable=(S.HAND["right"], S.HAND_ROT["right"]))
    assert result["members"]["joint_feasibility"]["status"] == "unavailable"


def test_a_missing_hand_backend_leaves_the_wrist_measured_and_the_verdict_incomplete(rig, monkeypatch):
    S.no_hand_backend(monkeypatch, "no hand stack here")
    result = rig.gate(rig.recording())
    assert result["members"]["wrist_pose_fidelity"]["status"] == "completed"
    assert result["members"]["wrist_pose_fidelity"]["level"] == 2
    for name in ("hand_articulation_fidelity", "command_smoothness", "joint_feasibility"):
        member = result["members"][name]
        assert member["status"] == "unavailable" and "no hand stack here" in member["diagnostic"]["reason"], name
    assert result["verdict"] == "Incomplete" and result["composite_score"] is None


def test_two_episodes_of_one_shard_are_scored_independently(rig):
    good, bad = (
        rig.recording(episode_id="good"),
        rig.recording(episode_id="bad", data_from_tool=S.rot("x", np.pi / 2)),
    )
    shard = rig.shard([good, bad])
    first = S.run_gate(shard, rig.bench, rig.work, "bad")
    second = S.run_gate(shard, rig.bench, rig.work, "good")
    assert (first["verdict"], second["verdict"]) == ("Not Ready", "Ready")
    assert second["members"]["wrist_pose_fidelity"]["metrics"]["peak_position_mm"] < 1.0
    assert first["members"]["wrist_pose_fidelity"]["level"] == 0
