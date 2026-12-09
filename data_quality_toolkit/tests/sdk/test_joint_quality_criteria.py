# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The five joint quality criteria on clean converted data and on injected faults."""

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
PROFILE = sdk.Profile(profile_id="t/v1", joint_quality={"robot_profile": "unused", "commands": "mapping"})


@pytest.fixture
def run(monkeypatch, clean_art):
    """``run(compute, art=None, profile=None)``: a criterion's outcome on the given (default clean) artifacts."""

    def go(compute, art=None, profile=PROFILE):
        """Compute with the artifacts patched in."""
        monkeypatch.setattr(jq, "artifacts_for", lambda *_: art or clean_art)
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
        jq.compute_wrist_pose_fidelity,
        jq.compute_command_smoothness,
        jq.compute_joint_feasibility,
    ],
)
def test_clean_data_scores_one_at_level_two(run, compute):
    """Every mapping-measurable criterion passes clean data with full credit."""
    out = run(compute)
    assert out["status"] == "completed" and out["score"] == pytest.approx(1.0) and out["level"] == 2


def test_clean_metrics(run):
    """Clean data measures sub-millimetre wrist error, no defects and no held rows."""
    wrist = run(jq.compute_wrist_pose_fidelity)
    assert wrist["metrics"]["peak_position_mm"] < 1.0 and wrist["metrics"]["peak_rotation_deg"] < 0.5
    assert wrist["metrics"]["assessed_seconds"] == pytest.approx(3.0)
    feas = run(jq.compute_joint_feasibility)
    assert (feas["metrics"]["out_of_range_rows"], feas["metrics"]["held_rows"]) == (0, 0)
    assert wrist["evidence"]["relative_placement"]["peak_mm"] < 1.0


# ---- source findings and relative placement (diagnostics only) -----------------------------------


def test_long_invalid_gap_is_diagnostic_only(run, clean_art):
    """A one-second invalid right run is named by side and frames, and does not change the score."""
    before = run(jq.compute_wrist_pose_fidelity)["score"]
    clean_art.targets.valid["right"][20:50] = False
    out = run(jq.compute_wrist_pose_fidelity)
    (finding,) = out["evidence"]["source_findings"]
    assert finding["side"] == "right" and finding["frames"] == [20, 49] and finding["stream"] == "pico_controller"
    assert finding["seconds"] == pytest.approx(1.0)
    assert out["score"] == pytest.approx(before) and out["level"] == 2 and out["advisories"] == []


def test_hand_invalid_run_is_reported_on_the_hand_criterion(run, clean_art):
    """A hand skeleton invalid run is a manus_glove finding on hand fidelity, not on the wrist."""
    clean_art.solved_landmarks = {s: clean_art.targets.landmarks[s].copy() for s in SIDES}
    clean_art.targets.hand_valid["left"][10:20] = False
    hand = run(jq.compute_hand_articulation_fidelity)
    (finding,) = hand["evidence"]["source_findings"]
    assert finding["side"] == "left" and finding["stream"] == "manus_glove" and finding["frames"] == [10, 19]
    assert hand["score"] == pytest.approx(1.0)
    assert run(jq.compute_wrist_pose_fidelity)["evidence"]["source_findings"] == []


def test_clean_data_has_no_source_findings(run):
    """Valid sources produce no findings."""
    assert run(jq.compute_wrist_pose_fidelity)["evidence"]["source_findings"] == []


def test_two_short_gaps_are_separate_findings(run, clean_art):
    """Runs are reported separately and never summed."""
    clean_art.targets.valid["left"][10:20] = False
    clean_art.targets.valid["left"][40:50] = False
    out = run(jq.compute_wrist_pose_fidelity)
    assert [f["frames"] for f in out["evidence"]["source_findings"]] == [[10, 19], [40, 49]]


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
    prof = sdk.Profile(
        profile_id="t/v1", joint_quality={"commands": "mapping", "budgets": {"wrist_position_mm": 10.0}}
    )
    assert run(jq.compute_wrist_pose_fidelity, profile=prof)["level"] == 0


def test_invalid_rows_are_not_assessed(run, clean_art):
    """Rows whose source is invalid are excluded, not counted as failures."""
    clean_art.targets.wrist["left"][10:20, 0, 3] += 0.5
    clean_art.targets.valid["left"][10:20] = False
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] == pytest.approx(1.0) and out["level"] == 2


def test_frozen_solver_fails_wrist_and_feasibility(run, clean_art):
    """A solver frozen from row 40 on drifts from its target: wrist fidelity fails, the holds are reported."""
    frozen = clean_art.angles[40].copy()
    clean_art.angles[40:] = frozen
    for side in SIDES:
        clean_art.status[side][40:] = "held"
    wrist = run(jq.compute_wrist_pose_fidelity)
    assert wrist["score"] < 0.85 and wrist["level"] == 0
    feas = run(jq.compute_joint_feasibility)
    assert feas["score"] == pytest.approx(1.0) and feas["metrics"]["out_of_range_rows"] == 0
    assert feas["metrics"]["held_rows"] == 100
    assert len(feas["evidence"]["holds"]["left"]["solver_holds_on_valid_targets"]) == 50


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


# ---- relative placement diagnostic ----------------------------------------------------------------


def test_relative_placement_offset_between_the_hands(run, clean_art):
    """Shifting one target 40 mm shows in the relative vector; the signed residual is kept as a diagnostic."""
    clean_art.targets.wrist["right"][:, 0, 3] += 0.04
    out = run(jq.compute_wrist_pose_fidelity)
    rel = out["evidence"]["relative_placement"]
    assert rel["peak_mm"] == pytest.approx(40.0, abs=0.5)
    assert rel["worst_residual_mm_xyz"][0] == pytest.approx(-40.0, abs=0.5)
    assert "peak_bimanual_mm" not in out["metrics"]


def test_common_shift_has_no_relative_residual(run, clean_art):
    """Moving both targets together fails the wrist criterion but leaves the relative placement intact."""
    for side in SIDES:
        clean_art.targets.wrist[side][:, 0, 3] += 0.05
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] == 0.0 and out["evidence"]["relative_placement"]["peak_mm"] < 1.0


def test_relative_placement_needs_both_wrists_valid(run, clean_art):
    """With no row valid on both wrists the diagnostic is empty and the criterion still scores."""
    clean_art.targets.valid["left"][45:] = False
    clean_art.targets.valid["right"][:45] = False
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["evidence"]["relative_placement"] == {} and out["status"] == "completed"


# ---- command_smoothness ---------------------------------------------------------------------------


def test_velocity_spike(run, clean_art):
    """A one-sample jump on a left arm joint exceeds the velocity limit and names the joint."""
    clean_art.angles[45, col(clean_art, "left_arm_3")] += 1.0
    out = run(jq.compute_command_smoothness)
    assert out["evidence"]["limiting_side"] == "left"
    assert out["evidence"]["side_fractions"]["right"] == pytest.approx(1.0)
    assert out["evidence"]["fastest_joint"] == {"left": "left_arm_3"}
    assert out["score"] < 1.0
    assert out["metrics"]["peak_velocity_rad_s"] > 6.0
    assert out["metrics"]["peak_acceleration_rad_s2"] > 60.0 and "left_arm_3" in out["advisories"][0]


def test_spike_spoils_both_adjacent_intervals_of_each_acceleration(run, clean_art):
    """A one-row jump gives three accelerations, each spoiling its two intervals: four of 89 intervals."""
    clean_art.angles[45, col(clean_art, "right_arm_0")] += 3.0
    out = run(jq.compute_command_smoothness)
    assert out["score"] == pytest.approx(85 / 89)
    assert out["evidence"]["limiting_side"] == "right"


def test_alternating_command_is_flagged(run, clean_art):
    """A command alternating 0.2 rad every row at 30 Hz is 6 rad/s: an interval derivative sees it."""
    column = col(clean_art, "left_arm_6")
    clean_art.angles[:, column] = 0.2 * (np.arange(clean_art.angles.shape[0]) % 2)
    out = run(jq.compute_command_smoothness)
    assert out["score"] == pytest.approx(0.0) and out["level"] == 0
    assert out["evidence"]["limiting_side"] == "left" and out["evidence"]["fastest_joint"] == {
        "left": "left_arm_6"
    }
    assert out["metrics"]["peak_velocity_rad_s"] == pytest.approx(6.0, rel=0.01)
    assert out["metrics"]["peak_acceleration_rad_s2"] > 100.0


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


def test_in_range_hold_is_not_a_violation(run, clean_art):
    """Held rows are counted and classified, never scored: an in-range held command keeps the score at 1."""
    clean_art.status["right"][0:5] = "invalid"
    clean_art.status["right"][5:9] = "held"
    out = run(jq.compute_joint_feasibility)
    assert out["metrics"]["held_rows"] == 9 and out["metrics"]["out_of_range_rows"] == 0
    assert out["score"] == pytest.approx(1.0) and out["level"] == 2 and out["advisories"] == []


def test_holds_are_classified_by_source_validity(run, clean_art):
    """A hold while the target is invalid is a source dropout; a hold on a valid target is a solver hold."""
    clean_art.targets.valid["left"][10:20] = False
    clean_art.status["left"][10:20] = "held"
    clean_art.status["right"][30:33] = "held"
    out = run(jq.compute_joint_feasibility)
    holds = out["evidence"]["holds"]
    assert holds["left"] == {"source_dropout_rows": 10, "solver_holds_on_valid_targets": []}
    assert holds["right"] == {"source_dropout_rows": 0, "solver_holds_on_valid_targets": [30, 31, 32]}
    assert out["metrics"]["held_rows"] == 13 and out["score"] == pytest.approx(1.0)


def test_hold_with_out_of_range_command_is_still_a_violation(run, clean_art):
    """Only the position limit scores: an out-of-range row is a violation whether or not it was held."""
    clean_art.angles[10:15, col(clean_art, "left_arm_0")] = 2.9
    clean_art.status["left"][10:15] = "held"
    out = run(jq.compute_joint_feasibility)
    assert out["metrics"]["out_of_range_rows"] == 5 and out["score"] == pytest.approx(85 / 90)


# ---- joint-only data ------------------------------------------------------------------------------


def test_joint_only_data_still_scores_smoothness_and_feasibility(run, clean_art):
    """With no solved landmarks the joint criteria still complete and the hand criterion alone is unavailable."""
    assert clean_art.solved_landmarks is None
    assert run(jq.compute_command_smoothness)["status"] == "completed"
    assert run(jq.compute_joint_feasibility)["status"] == "completed"


# ---- through the single evaluation path -----------------------------------------------------------


def test_results_validate_against_their_descriptors(tmp_path):
    """The real pipeline: every member validates; hand fidelity and label integrity (mapping) are unavailable."""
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
    assert seen.pop("label_integrity") == "unavailable"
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


# ---- label_integrity ------------------------------------------------------------------------------


def test_label_integrity_is_unavailable_when_rows_are_not_evaluated(run):
    """Under commands='mapping' no published rows are read, so the criterion is unavailable, never a pass."""
    with pytest.raises(sdk.EvidenceUnavailable, match="mapping"):
        run(jq.compute_label_integrity)


@pytest.fixture
def published(run, clean_art, tmp_path):
    """``(profile, root)``: a published-commands profile exporting clean_art under tmp_path."""
    pytest.importorskip("pyarrow")
    from data_quality_toolkit.sdk.conversion.writer import _export_root

    settings = {"commands": "published", "export_dir": str(tmp_path)}
    profile = sdk.Profile(profile_id="t/v1", joint_quality=settings)
    return profile, _export_root(clean_art, settings)


def test_label_integrity_passes_clean_rows(run, published):
    """Clean exported rows pass every named check at level 2, and the published-command criteria still pass."""
    profile, _ = published
    out = run(jq.compute_label_integrity, profile=profile)
    assert (out["score"], out["level"], out["metrics"]["checks_failed"]) == (1.0, 2, 0)
    names = {c["check"] for c in out["evidence"]["checks"]}
    assert {"layout.widths", "layout.slices", "layout.joint_names", "units", "timestamps.increasing"} <= names
    assert {"frames.index", "frames.count", "cadence", "alignment", "values.finite", "correspondence"} <= names
    assert out["evidence"]["failed"] == [] and out["advisories"] == []
    for compute in (jq.compute_wrist_pose_fidelity, jq.compute_command_smoothness, jq.compute_joint_feasibility):
        assert run(compute, profile=profile)["level"] == 2


def test_label_integrity_names_a_corrupt_manifest(run, clean_art, published):
    """A writer defect in the published manifest fails exactly its named check and drops the level to 0."""
    import json

    profile, root = published
    run(jq.compute_label_integrity, profile=profile)
    manifest = root / "meta/conversion_manifest.json"
    data = json.loads(manifest.read_text())
    data["units"]["angle"] = "deg"
    manifest.write_text(json.dumps(data))
    clean_art._published = None
    out = run(jq.compute_label_integrity, profile=profile)
    assert out["level"] == 0 and out["evidence"]["failed"] == ["units"]
    assert out["score"] < 1.0 and out["advisories"][0].startswith("units:")


def test_label_integrity_names_a_corrupt_row(run, clean_art, published):
    """A stored action that no longer matches the intended command fails correspondence (and alignment)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    profile, root = published
    run(jq.compute_label_integrity, profile=profile)
    path = next(root.glob("data/chunk-*/*.parquet"))
    table = pq.read_table(path)
    action = np.array(table.column("action").to_pylist())
    action[10, 0] += 0.5
    table = table.set_column(
        table.schema.get_field_index("action"),
        "action",
        pa.array(action.tolist(), type=table.schema.field("action").type),
    )
    pq.write_table(table, path)
    clean_art._published = None
    out = run(jq.compute_label_integrity, profile=profile)
    assert out["level"] == 0 and "correspondence" in out["evidence"]["failed"]
    assert "layout.widths" not in out["evidence"]["failed"]


def test_check_published_flags_each_named_defect(published, clean_art):
    """Each corrupted aspect of the reopened rows fails its own check and nothing else of the layout."""
    import copy

    from data_quality_toolkit.sdk.conversion.evaluation import check_published, read_published
    from data_quality_toolkit.sdk.conversion.writer import published_evaluation

    profile, root = published
    published_evaluation(clean_art, profile.joint_quality)
    pub = read_published(root)
    robot, expected = clean_art.robot, clean_art.angles

    def failed(mutate):
        """Names of the checks that fail after ``mutate`` edits a copy of the rows."""
        bad = copy.deepcopy(pub)
        mutate(bad)
        return {c["check"] for c in check_published(bad, robot, expected) if not c["ok"]}

    assert failed(lambda p: None) == set()
    assert failed(lambda p: p.timestamp.__setitem__(slice(None), p.timestamp[::-1])) >= {"timestamps.increasing"}
    assert failed(lambda p: p.frame_index.__setitem__(5, 99)) == {"frames.index"}
    assert failed(lambda p: p.info.__setitem__("total_frames", 3)) == {"frames.count"}
    assert failed(lambda p: p.info.__setitem__("fps", 60)) == {"cadence"}
    assert failed(lambda p: p.action.__setitem__((3, 0), np.nan)) >= {"values.finite"}
    assert failed(lambda p: p.modality.__setitem__("joint_names", p.modality["joint_names"][::-1])) == {
        "layout.joint_names"
    }
    assert failed(lambda p: p.manifest.__setitem__("units", {"position": "mm"})) == {"units"}
