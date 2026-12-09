# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The six joint quality criteria on clean converted data and on injected faults."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.criteria import joint_quality as jq
from data_quality_toolkit.sdk.descriptors import validate_result
from joint_world import SIDES, joint_settings, write_world

DATA = SimpleNamespace(ref=SimpleNamespace(path="ep", revision="r"))
PROFILE = sdk.Profile(profile_id="t/v1", joint_quality={"robot_profile": "unused"})


@pytest.fixture
def run(monkeypatch, clean_art):
    """``run(compute, art=None, profile=None)``: a criterion's outcome on the given (default clean) artifacts."""

    def go(compute, art=None, profile=PROFILE):
        """Compute with the artifacts patched in."""
        monkeypatch.setattr(jq, "artifacts_for", lambda *_: art or clean_art)
        monkeypatch.setattr(jq, "targets_for", lambda *_: (art or clean_art).targets)
        return compute(DATA, profile)

    return go


def col(art, joint):
    """The column of a named joint."""
    return art.robot.joint_names().index(joint)


def rot_z(deg):
    """A rotation about Z."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# ---- clean data -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "compute",
    [
        jq.compute_conversion_data_quality,
        jq.compute_wrist_pose_fidelity,
        jq.compute_bimanual_placement_fidelity,
        jq.compute_command_smoothness,
        jq.compute_joint_feasibility,
    ],
)
def test_clean_data_scores_one_at_level_two(run, compute):
    """Every measurable criterion passes clean data with full credit."""
    out = run(compute)
    assert out["status"] == "completed" and out["score"] == pytest.approx(1.0) and out["level"] == 2


def test_clean_metrics(run):
    """Clean data measures sub-millimetre wrist error, no defects and no held rows."""
    wrist = run(jq.compute_wrist_pose_fidelity)
    assert wrist["metrics"]["peak_position_mm"] < 1.0 and wrist["metrics"]["peak_rotation_deg"] < 0.5
    assert wrist["metrics"]["assessed_seconds"] == pytest.approx(3.0)
    conv = run(jq.compute_conversion_data_quality)
    assert conv["metrics"] == {"defect_rows": 0, "longest_gap_s": 0.0} and conv["evidence"]["findings"] == []
    feas = run(jq.compute_joint_feasibility)
    assert (feas["metrics"]["out_of_range_rows"], feas["metrics"]["held_rows"]) == (0, 0)
    assert run(jq.compute_bimanual_placement_fidelity)["metrics"]["peak_bimanual_mm"] < 1.0


# ---- conversion_data_quality ----------------------------------------------------------------------


def test_long_invalid_gap_is_a_defect(run, clean_art):
    """An invalid source run longer than max_invalid_gap_s scores 0 and names the side and frames."""
    clean_art.targets.valid["right"][20:50] = False
    out = run(jq.compute_conversion_data_quality)
    assert (out["score"], out["level"]) == (0.0, 0)
    (finding,) = out["evidence"]["findings"]
    assert finding["side"] == "right" and finding["frames"] == [20, 49]
    assert finding["seconds"] == pytest.approx(1.0) and finding["rule"] == "max_invalid_gap_s"
    assert out["metrics"] == {"defect_rows": 30, "longest_gap_s": pytest.approx(1.0)}
    assert "right" in out["advisories"][0]


def test_short_invalid_gap_passes_but_a_tighter_budget_fails_it(run, clean_art):
    """A gap within budget still counts as defect rows; the profile's budget decides when it is a defect."""
    clean_art.targets.valid["left"][10:20] = False
    out = run(jq.compute_conversion_data_quality)
    assert out["score"] == 1.0 and out["metrics"]["defect_rows"] == 10
    assert out["metrics"]["longest_gap_s"] == pytest.approx(10 / 30)
    tight = sdk.Profile(profile_id="t/v1", joint_quality={"budgets": {"max_invalid_gap_s": 0.2}})
    assert run(jq.compute_conversion_data_quality, profile=tight)["level"] == 0


def test_two_short_gaps_are_not_summed(run, clean_art):
    """Runs are measured separately: two 10-row gaps never add into a defect."""
    clean_art.targets.valid["left"][10:20] = False
    clean_art.targets.valid["left"][40:50] = False
    out = run(jq.compute_conversion_data_quality)
    assert out["score"] == 1.0 and out["metrics"]["defect_rows"] == 20


# ---- wrist_pose_fidelity --------------------------------------------------------------------------


def test_wrist_position_offset(run, clean_art):
    """A 50 mm target offset on every row of the left wrist scores 0 and limits on the left side."""
    clean_art.targets.wrist["left"][:, 0, 3] += 0.05
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] == 0.0 and out["level"] == 0
    assert out["evidence"]["limiting_side"] == "left"
    assert out["evidence"]["side_fractions"] == {"left": 0.0, "right": pytest.approx(1.0)}
    assert out["metrics"]["peak_position_mm"] == pytest.approx(50.0, abs=0.5)


def test_wrist_offset_on_a_third_of_the_rows(run, clean_art):
    """Duration weighting: 30 of 90 equal rows off budget is 2/3 and level 0; 9 of 90 is level 1."""
    clean_art.targets.wrist["right"][:30, 0, 3] += 0.05
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] == pytest.approx(60 / 90) and out["level"] == 0
    assert out["evidence"]["limiting_side"] == "right"


@pytest.mark.parametrize(("bad_rows", "level"), [(0, 2), (4, 2), (9, 1), (13, 1), (14, 0), (30, 0)])
def test_level_thresholds(run, clean_art, bad_rows, level):
    """The rubric: at least 0.95 is level 2, at least 0.85 is level 1, below is 0."""
    clean_art.targets.wrist["left"][:bad_rows, 0, 3] += 0.05
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] == pytest.approx((90 - bad_rows) / 90) and out["level"] == level


def test_wrist_rotation_offset(run, clean_art):
    """A 20 degree rotation error alone fails the rotation budget and is reported in degrees."""
    wrist = clean_art.targets.wrist["right"]
    wrist[:, :3, :3] = rot_z(20) @ wrist[:, :3, :3]
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["evidence"]["limiting_side"] == "right" and out["score"] == 0.0
    assert out["metrics"]["peak_rotation_deg"] == pytest.approx(20.0, abs=0.5)
    assert out["metrics"]["peak_position_mm"] < 1.0


def test_budget_override_changes_the_outcome(run, clean_art):
    """A 12 mm error passes a 20 mm budget and fails a 10 mm one."""
    clean_art.targets.wrist["left"][:, 0, 3] += 0.012
    assert run(jq.compute_wrist_pose_fidelity)["level"] == 2
    prof = sdk.Profile(profile_id="t/v1", joint_quality={"budgets": {"wrist_position_mm": 10.0}})
    assert run(jq.compute_wrist_pose_fidelity, profile=prof)["level"] == 0


def test_invalid_rows_are_not_assessed(run, clean_art):
    """Rows whose source is invalid are excluded, not counted as failures."""
    clean_art.targets.wrist["left"][10:20, 0, 3] += 0.5
    clean_art.targets.valid["left"][10:20] = False
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] == pytest.approx(1.0) and out["level"] == 2


def test_frozen_solver_fails_wrist_and_feasibility(run, clean_art):
    """A solver frozen from row 40 on is held there; the wrist drifts from its target and feasibility drops."""
    frozen = clean_art.angles[40].copy()
    clean_art.angles[40:] = frozen
    for side in SIDES:
        clean_art.status[side][40:] = "held"
    wrist = run(jq.compute_wrist_pose_fidelity)
    assert wrist["score"] < 0.85 and wrist["level"] == 0
    feas = run(jq.compute_joint_feasibility)
    assert feas["score"] == pytest.approx(40 / 90) and feas["level"] == 0
    assert feas["metrics"]["held_rows"] == 100 and feas["metrics"]["out_of_range_rows"] == 0


# ---- hand_articulation_fidelity -------------------------------------------------------------------


def test_hand_fidelity_unavailable_without_solved_landmarks(run):
    """The no-hand-model DLS artifacts have no solved landmarks, so the criterion cannot measure."""
    with pytest.raises(sdk.EvidenceUnavailable, match="no solved landmark trace"):
        run(jq.compute_hand_articulation_fidelity)


def test_hand_fidelity_with_solved_landmarks(run, clean_art):
    """Landmarks reaching their targets score 1; a 30 mm miss on the left hand scores 0 on that side."""
    clean_art.solved_landmarks = {s: clean_art.targets.landmarks[s].copy() for s in SIDES}
    out = run(jq.compute_hand_articulation_fidelity)
    assert out["score"] == pytest.approx(1.0) and out["level"] == 2 and out["metrics"]["peak_landmark_mm"] == 0
    clean_art.solved_landmarks["left"][:, :, 0] += 0.03
    out = run(jq.compute_hand_articulation_fidelity)
    assert out["score"] == 0.0 and out["level"] == 0 and out["evidence"]["limiting_side"] == "left"
    assert out["metrics"]["peak_landmark_mm"] == pytest.approx(30.0)
    assert out["evidence"]["side_fractions"]["right"] == pytest.approx(1.0)


def test_hand_fidelity_one_bad_landmark_fails_the_row(run, clean_art):
    """Every landmark must be within budget for a row to pass."""
    clean_art.solved_landmarks = {s: clean_art.targets.landmarks[s].copy() for s in SIDES}
    clean_art.solved_landmarks["right"][:45, 2, 1] += 0.02
    out = run(jq.compute_hand_articulation_fidelity)
    assert out["score"] == pytest.approx(0.5) and out["evidence"]["limiting_side"] == "right"


# ---- bimanual_placement_fidelity ------------------------------------------------------------------


def test_bimanual_offset_between_the_hands(run, clean_art):
    """Shifting one target 40 mm changes the relative vector; the signed residual is kept."""
    clean_art.targets.wrist["right"][:, 0, 3] += 0.04
    out = run(jq.compute_bimanual_placement_fidelity)
    assert out["score"] == 0.0 and out["level"] == 0
    assert out["metrics"]["peak_bimanual_mm"] == pytest.approx(40.0, abs=0.5)
    assert out["evidence"]["worst_residual_mm_xyz"][0] == pytest.approx(-40.0, abs=0.5)


def test_common_shift_is_not_a_bimanual_error(run, clean_art):
    """Moving both targets together fails the wrist criterion but leaves the relative placement intact."""
    for side in SIDES:
        clean_art.targets.wrist[side][:, 0, 3] += 0.05
    assert run(jq.compute_bimanual_placement_fidelity)["score"] == pytest.approx(1.0)
    assert run(jq.compute_wrist_pose_fidelity)["score"] == 0.0


def test_bimanual_needs_both_wrists_valid(run, clean_art):
    """Only rows with both wrists valid are assessed; none at all is unavailable."""
    clean_art.targets.valid["left"][:30] = False
    out = run(jq.compute_bimanual_placement_fidelity)
    assert out["metrics"]["assessed_seconds"] == pytest.approx(2.0)
    clean_art.targets.valid["left"][:] = False
    with pytest.raises(sdk.EvidenceUnavailable, match="both wrists"):
        run(jq.compute_bimanual_placement_fidelity)


# ---- command_smoothness ---------------------------------------------------------------------------


def test_velocity_spike(run, clean_art):
    """A one-sample jump on a left arm joint exceeds the velocity limit and names the joint."""
    clean_art.angles[45, col(clean_art, "left_arm_3")] += 1.0
    out = run(jq.compute_command_smoothness)
    assert out["evidence"]["limiting_side"] == "left"
    assert out["evidence"]["side_fractions"]["right"] == pytest.approx(1.0)
    assert out["evidence"]["fastest_joint"] == {"left": "left_arm_3"}
    assert out["score"] < 1.0 and out["level"] in (0, 1)
    assert out["metrics"]["peak_velocity_rad_s"] > 6.0
    assert out["metrics"]["peak_acceleration_rad_s2"] > 60.0 and "left_arm_3" in out["advisories"][0]


def test_spike_length_sets_the_score(run, clean_art):
    """The spike disturbs five rows (the jump and its neighbours in the acceleration), so the score is 85/90."""
    clean_art.angles[45, col(clean_art, "right_arm_0")] += 3.0
    out = run(jq.compute_command_smoothness)
    assert out["score"] == pytest.approx(85 / 90) and out["level"] == 1
    assert out["evidence"]["limiting_side"] == "right"


def test_hand_joint_jump_counts_for_its_side(run, clean_art):
    """Hand joints are covered by the same limits."""
    clean_art.angles[30:, col(clean_art, "right_hand_5")] += 0.9
    out = run(jq.compute_command_smoothness)
    assert out["evidence"]["fastest_joint"] == {"right": "right_hand_5"}


def test_non_advancing_time_is_unavailable(run, clean_art):
    """Repeated timestamps cannot give velocities."""
    clean_art.targets.times[10] = clean_art.targets.times[9]
    with pytest.raises(sdk.EvidenceUnavailable, match="timestamps do not advance"):
        run(jq.compute_command_smoothness)


# ---- joint_feasibility ----------------------------------------------------------------------------


def test_limit_violation(run, clean_art):
    """Ten rows beyond the upper limit of one left joint are counted and cost the left side 10/90."""
    clean_art.angles[10:20, col(clean_art, "left_arm_0")] = 2.9
    out = run(jq.compute_joint_feasibility)
    assert out["metrics"]["out_of_range_rows"] == 10 and out["metrics"]["held_rows"] == 0
    assert out["score"] == pytest.approx(80 / 90) and out["level"] == 1
    assert out["evidence"]["limiting_side"] == "left" and "10 rows outside" in out["advisories"][0]


def test_lower_limit_and_hand_limits(run, clean_art):
    """Lower limits and hand joint limits are checked too."""
    clean_art.angles[:5, col(clean_art, "right_arm_2")] = -3.0
    clean_art.angles[5:9, col(clean_art, "right_hand_0")] = 1.5
    out = run(jq.compute_joint_feasibility)
    assert out["metrics"]["out_of_range_rows"] == 9 and out["evidence"]["limiting_side"] == "right"


def test_held_and_invalid_rows_are_infeasible(run, clean_art):
    """Rows the solver held or left invalid are not feasible."""
    clean_art.status["right"][0:5] = "invalid"
    clean_art.status["right"][5:9] = "held"
    out = run(jq.compute_joint_feasibility)
    assert out["metrics"]["held_rows"] == 9 and out["score"] == pytest.approx(81 / 90)


# ---- joint-only data ------------------------------------------------------------------------------


def test_joint_only_data_still_scores_smoothness_and_feasibility(run, clean_art):
    """With no solved landmarks the joint criteria still complete and the hand criterion alone is unavailable."""
    assert clean_art.solved_landmarks is None
    assert run(jq.compute_command_smoothness)["status"] == "completed"
    assert run(jq.compute_joint_feasibility)["status"] == "completed"


# ---- through the single evaluation path -----------------------------------------------------------


def test_results_validate_against_their_descriptors(tmp_path):
    """The real pipeline: every member validates; hand fidelity is unavailable and the rest complete."""
    session = tmp_path / "s"
    ep = write_world(session)
    prof = sdk.Profile(profile_id="t/v1", joint_quality=joint_settings(session))
    dataset = sdk.open_dataset(ep, prof)
    ref = dataset.episodes[0]
    from data_quality_toolkit.sdk.criteria import CRITERIA
    from data_quality_toolkit.sdk.dataset import evaluate_criterion

    seen = {}
    for cid, (descriptor, compute) in jq.MEMBERS.items():
        result = evaluate_criterion(descriptor, compute, ref, prof)
        validate_result(CRITERIA[cid][0], result)
        seen[cid] = result["status"]
    assert seen.pop("hand_articulation_fidelity") == "unavailable"
    assert set(seen.values()) == {"completed"}


def test_no_joint_quality_settings_is_unavailable(tmp_path):
    """A profile that does not set the gate up leaves every member unavailable, never passing."""
    ep = write_world(tmp_path / "s")
    dataset = sdk.open_dataset(ep, sdk.Profile(profile_id="t/v1"))
    from data_quality_toolkit.sdk.dataset import evaluate_criterion

    for descriptor, compute in jq.MEMBERS.values():
        out = evaluate_criterion(descriptor, compute, dataset.episodes[0], dataset.profile)
        assert out["status"] == "unavailable" and "robot_profile" in out["diagnostic"]["reason"]


def test_missing_stream_makes_members_unavailable(tmp_path):
    """A missing recorded stream is unavailable evidence for each member."""
    session = tmp_path / "s"
    ep = write_world(session, drop=("manus_glove/left_hand_pose_interp",))
    prof = sdk.Profile(profile_id="t/v1", joint_quality=joint_settings(session))
    dataset = sdk.open_dataset(ep, prof)
    from data_quality_toolkit.sdk.dataset import evaluate_criterion

    out = evaluate_criterion(*jq.MEMBERS["command_smoothness"], dataset.episodes[0], prof)
    assert out["status"] == "unavailable" and "left_hand_pose_interp" in out["diagnostic"]["reason"]
