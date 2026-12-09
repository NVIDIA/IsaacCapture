# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The joint_quality gate: composite, verdict rules, optional members, profile settings and the SDK path."""

from __future__ import annotations

import asyncio
import copy

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.dataset import apply_gate_rule, evaluate_criterion
from data_quality_toolkit.sdk.descriptors import validate_result
from data_quality_toolkit.sdk.gates import GATES
from joint_world import joint_settings, write_world

GATE_ID = "joint_quality"
HAND = "hand_articulation_fidelity"
ALL = (
    "wrist_pose_fidelity",
    HAND,
    "command_smoothness",
    "joint_feasibility",
    "label_integrity",
)


def make_profile(session, optional=(HAND,), **kwargs):
    """A profile grading joint quality for a world in ``session``."""
    return sdk.Profile(
        profile_id="t/v1", joint_quality=joint_settings(session, optional_members=list(optional)), **kwargs
    )


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    """``(dataset, ref, members)`` of a clean world whose hand member is advisory."""
    session = tmp_path_factory.mktemp("gate_world")
    ep = write_world(session)
    dataset = sdk.open_dataset(ep, make_profile(session))
    ref = dataset.episodes[0]
    members = {c: evaluate_criterion(*CRITERIA[c], ref, dataset.profile) for c in GATES[GATE_ID][0].members}
    return dataset, ref, members


def score(dataset, members, profile=None):
    """The gate result for member results."""
    descriptor, rule = GATES[GATE_ID]
    return apply_gate_rule(descriptor, rule, members, profile or dataset.profile)


def completed(member, score_value, level):
    """A copy of a completed member with another score and level."""
    return {**copy.deepcopy(member), "score": score_value, "level": level}


def unavailable(member, reason="no data"):
    """A copy of a member turned unavailable."""
    return {
        **copy.deepcopy(member),
        "status": "unavailable",
        "score": None,
        "level": None,
        "metrics": {},
        "evidence": {},
        "diagnostic": {"reason": reason},
    }


def test_descriptor_pins_the_six_members():
    """The gate names exactly the five member criteria at their registered versions."""
    descriptor = GATES[GATE_ID][0]
    assert set(descriptor.members) == set(ALL)
    assert all(CRITERIA[c][0].version == v for c, v in descriptor.members.items())


def test_clean_world_end_to_end_is_ready(clean):
    """Through the SDK: a clean world with advisory hand fidelity is Ready with composite near 1."""
    dataset, ref, _ = clean
    result = asyncio.run(dataset.get_gate(GATE_ID).run(episode_id=ref.episode_id))
    validate_result(GATES[GATE_ID][0], result)
    assert (result["status"], result["verdict"]) == ("completed", "Ready")
    assert result["composite_score"] == pytest.approx(1.0)
    assert result["coverage"]["missing_evidence"] == []
    unassessed = {g.split(":")[0] for g in result["coverage"]["unassessed_optional"]}
    assert unassessed == {HAND, "label_integrity"}
    assert set(result["members"]) == set(ALL)
    for cid, member in result["members"].items():
        validate_result(CRITERIA[cid][0], member)
    assert result["limiting"]["criterion"] in ALL and result["explanation"].startswith("composite 1.000")


def test_required_hand_member_makes_the_gate_incomplete(tmp_path):
    """Without optional_members the unavailable hand criterion blocks the verdict and nulls the composite."""
    session = tmp_path / "s"
    ep = write_world(session)
    dataset = sdk.open_dataset(ep, make_profile(session, optional=()))
    result = asyncio.run(dataset.get_gate(GATE_ID).run(episode_id=dataset.episodes[0].episode_id))
    validate_result(GATES[GATE_ID][0], result)
    assert result["verdict"] == "Incomplete" and result["composite_score"] is None
    assert result["status"] == "unavailable"
    assert result["coverage"]["missing_evidence"][0].startswith(HAND)
    assert not any(g.startswith("label_integrity") for g in result["coverage"]["missing_evidence"])
    assert result["limiting"] is None and "composite unavailable" in result["explanation"]


def test_optional_member_is_advisory_when_unavailable_but_counts_when_measured(clean):
    """An optional member that cannot be measured is reported; one that is measured still gates."""
    dataset, _, members = clean
    assert members[HAND]["status"] == "unavailable"
    ready = score(dataset, members)
    assert ready["verdict"] == "Ready" and ready["coverage"]["unassessed_optional"]
    hand = {
        **members[HAND],
        "status": "completed",
        "diagnostic": None,
        "metrics": {"assessed_seconds": 3.0, "peak_landmark_mm": 40.0},
        "evidence": {"limiting_side": "left", "side_fractions": {"left": 0.4, "right": 1.0}},
    }
    measured = {**members, HAND: completed(hand, 0.4, 0)}
    result = score(dataset, measured)
    assert result["verdict"] == "Not Ready" and result["failed_criteria"] == [HAND]
    assert result["composite_score"] == pytest.approx(0.4) and result["limiting"]["criterion"] == HAND


def test_level_zero_member_is_not_ready(clean):
    """A required member at level 0 makes the gate Not Ready and the composite its score."""
    dataset, _, members = clean
    bad = {**members, "wrist_pose_fidelity": completed(members["wrist_pose_fidelity"], 0.5, 0)}
    result = score(dataset, bad)
    assert result["verdict"] == "Not Ready" and result["failed_criteria"] == ["wrist_pose_fidelity"]
    assert result["composite_score"] == pytest.approx(0.5)
    assert result["limiting"] == {"criterion": "wrist_pose_fidelity", "score": 0.5, "limiting_side": "left"}


def test_partial_and_ready_rules(clean):
    """All at top level is Ready; one at level 1 is Partial; the composite is the lowest score."""
    dataset, _, members = clean
    assert score(dataset, members)["verdict"] == "Ready"
    partial = {**members, "command_smoothness": completed(members["command_smoothness"], 0.9, 1)}
    result = score(dataset, partial)
    assert result["verdict"] == "Partial" and result["composite_score"] == pytest.approx(0.9)
    assert result["limiting"]["criterion"] == "command_smoothness"


def test_incomplete_overrides_not_ready_but_keeps_the_failure(clean):
    """An unavailable required member makes it Incomplete even when another member is at level 0."""
    dataset, _, members = clean
    mixed = {
        **members,
        "wrist_pose_fidelity": completed(members["wrist_pose_fidelity"], 0.1, 0),
        "joint_feasibility": unavailable(members["joint_feasibility"], "no limits"),
    }
    result = score(dataset, mixed)
    assert result["verdict"] == "Incomplete" and result["composite_score"] is None
    assert result["failed_criteria"] == ["wrist_pose_fidelity"]
    assert result["coverage"]["missing_evidence"] == ["joint_feasibility: no limits"]


def test_errored_member_makes_the_gate_error(clean):
    """A member that errored makes the gate an error carrying the reason."""
    dataset, _, members = clean
    broken = {**unavailable(members["command_smoothness"]), "status": "error", "diagnostic": {"reason": "boom"}}
    result = score(dataset, {**members, "command_smoothness": broken})
    assert result["status"] == "error" and "boom" in result["diagnostic"]["reason"]
    assert result["verdict"] == "Incomplete" and result["composite_score"] is None


def test_must_have_levels_are_reported(clean):
    """A minimum level a member does not reach is listed without changing the composite."""
    dataset, ref, _ = clean
    prof = sdk.Profile(
        profile_id=dataset.profile.profile_id,
        joint_quality=dataset.profile.joint_quality,
        minimum_levels={"wrist_pose_fidelity": 2},
    )
    under = {c: evaluate_criterion(*CRITERIA[c], ref, prof) for c in GATES[GATE_ID][0].members}
    partial = {**under, "wrist_pose_fidelity": completed(under["wrist_pose_fidelity"], 0.9, 1)}
    result = score(dataset, partial, prof)
    assert result["must_have_unmet"] == ["wrist_pose_fidelity"] and result["verdict"] == "Partial"


def test_advisories_are_collected(clean):
    """Member advisories reach the gate result."""
    dataset, _, members = clean
    noisy = {**members, "joint_feasibility": {**members["joint_feasibility"], "advisories": ["left: x"]}}
    assert score(dataset, noisy)["advisories"] == ["left: x"]


def test_source_gap_through_files_is_diagnostic_not_a_gate_failure(tmp_path):
    """A one-second source gap recorded in the files is named in evidence but is graded elsewhere, not here."""

    def gap(streams):
        """Zero the right controller for rows 20..49 (an untracked run of one second)."""
        streams["pico_controller/right_pose_interp"][20:50] = 0.0

    session = tmp_path / "s"
    ep = write_world(session, mutate=gap)
    dataset = sdk.open_dataset(ep, make_profile(session))
    result = asyncio.run(dataset.get_gate(GATE_ID).run(episode_id=dataset.episodes[0].episode_id))
    validate_result(GATES[GATE_ID][0], result)
    assert "conversion_data_quality" not in result["members"]
    assert result["failed_criteria"] == []
    findings = result["members"]["wrist_pose_fidelity"]["evidence"]["source_findings"]
    assert [(f["side"], f["frames"]) for f in findings] == [("right", [20, 49])]


def test_label_integrity_is_advisory_unless_rows_are_published(clean):
    """Under commands='mapping' label integrity cannot be measured and never blocks; 'published' requires it."""
    from data_quality_toolkit.sdk.gates.joint_quality import _optional

    dataset, _, members = clean
    assert members["label_integrity"]["status"] == "unavailable"
    assert "label_integrity" in _optional(dataset.profile)
    published = sdk.Profile(profile_id="t/v1", joint_quality={"commands": "published", "optional_members": []})
    assert "label_integrity" not in _optional(published)
    rejudged = {c: {**m, "profile_digest": published.digest} for c, m in members.items()}
    missing = score(dataset, rejudged, published)
    assert missing["verdict"] == "Incomplete"
    assert any(g.startswith("label_integrity") for g in missing["coverage"]["missing_evidence"])


def test_published_label_defect_fails_the_gate(clean):
    """A completed label_integrity at level 0 (a writer defect) makes the gate Not Ready."""
    dataset, _, members = clean
    label = {**copy.deepcopy(members["label_integrity"]), "status": "completed", "diagnostic": None}
    label.update(metrics={"checks_run": 11, "checks_failed": 1}, evidence={"checks": [], "failed": ["units"]})
    result = score(dataset, {**members, "label_integrity": completed(label, 10 / 11, 0)})
    assert result["verdict"] == "Not Ready" and result["failed_criteria"] == ["label_integrity"]


def test_profile_without_joint_quality_is_incomplete(tmp_path):
    """A profile that does not configure the gate yields Incomplete, never Ready."""
    ep = write_world(tmp_path / "s")
    dataset = sdk.open_dataset(ep, sdk.Profile(profile_id="t/v1"))
    result = asyncio.run(dataset.get_gate(GATE_ID).run(episode_id=dataset.episodes[0].episode_id))
    assert result["verdict"] == "Incomplete" and result["composite_score"] is None


def test_profile_joint_quality_round_trip_and_validation():
    """joint_quality is part of the JSON form and the digest; a non-object is rejected."""
    settings = {"robot_profile": "r.yaml", "solver": "dls", "budgets": {"wrist_position_mm": 5}}
    prof = sdk.Profile.from_json({"profile_id": "p", "joint_quality": settings})
    assert prof.to_json()["joint_quality"] == settings
    assert sdk.Profile.from_json(prof.to_json()).digest == prof.digest
    assert sdk.Profile(profile_id="p").digest != prof.digest
    assert sdk.Profile(profile_id="p").to_json()["joint_quality"] is None
    with pytest.raises(sdk.ValidationError, match="joint_quality must be an object"):
        sdk.Profile.from_json({"joint_quality": ["x"]})


def test_gate_batch_path_with_two_episodes(tmp_path):
    """A dataset of two worlds sharing one session runs the gate per episode through the shared path."""
    session = tmp_path / "s"
    write_world(session, "ep_a")
    write_world(session, "ep_b")
    dataset = sdk.open_dataset(session, make_profile(session))
    assert len(dataset.episodes) == 2
    for ref in dataset.episodes:
        result = asyncio.run(dataset.get_gate(GATE_ID).run(episode_id=ref.episode_id))
        assert result["verdict"] == "Ready" and result["episode_id"] == ref.episode_id
