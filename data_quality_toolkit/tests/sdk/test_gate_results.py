# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The timing gate, apply_gate_rule guarantees, result validation and criterion/gate registration."""

from __future__ import annotations

import asyncio
import copy
import json

import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.dataset import apply_gate_rule
from data_quality_toolkit.sdk.descriptors import validate_result
from data_quality_toolkit.sdk.gates import GATES
from sdk_support import (
    CAM,
    CAM_L,
    CAM_R,
    Ep,
    clean_times,
    evaluate,
    gate,
    members_of,
    open_one,
    profile,
    summary,
    write_delivery,
)


def score_timing(dataset, members, gate_id="timing"):
    """Score member results with a gate's descriptor and gate_rule through ``apply_gate_rule``."""
    descriptor, gate_rule = GATES[gate_id]
    return apply_gate_rule(descriptor, gate_rule, members, dataset.profile)


def cam32(seconds=3.0, start=0.0):
    """Acquisition times at exactly 32 Hz."""
    return start + np.arange(int(32 * seconds)) / 32.0


ACQ = {CAM: cam32()}


def stamps(n, seconds=5.0):
    """``n`` acquisition times spanning exactly ``seconds`` from 100."""
    return 100 + np.arange(n) * (seconds / (n - 1))


# ---- timing gate: acquisition evidence absent ------------------------------------------------------------


def test_timing_on_a_vanilla_delivery_is_incomplete_because_the_camera_rate_is_unavailable(tmp_path):
    r = gate(tmp_path, clean_times(32.0), profile(32.0))
    assert r["status"] == "unavailable" and r["verdict"] == "Incomplete" and r["composite_score"] is None
    assert r["coverage"]["missing_evidence"] and "minimum_camera_rate" in r["coverage"]["missing_evidence"][0]
    assert r["gate"] == {"id": "timing", "version": "5.0"} and r["gate_rule"] == {
        "id": "timing_gate_rule",
        "version": "5.0",
    }
    assert r["members"]["timestamp_integrity"]["status"] == "completed"
    assert r["members"]["minimum_camera_rate"]["status"] == "unavailable"
    json.dumps(r, allow_nan=False)


def test_timing_incomplete_keeps_a_measured_integrity_advisory(tmp_path):
    r = gate(tmp_path, [0.0, 1.0, 1.0, 2.0], profile(32.0))
    assert r["verdict"] == "Incomplete" and len(r["advisories"]) == 1


def test_a_required_camera_with_acquisition_evidence_reaches_ready(tmp_path):
    r = gate(tmp_path, clean_times(), profile(32.0, required=True), acquisition={CAM: cam32()})
    assert r["verdict"] == "Ready" and r["coverage"]["missing_evidence"] == []


def test_a_required_camera_without_acquisition_is_incomplete_through_the_rate_member_only(tmp_path):
    r = gate(tmp_path, clean_times(), profile(32.0, required=True))
    assert r["verdict"] == "Incomplete"
    assert r["members"]["timestamp_integrity"]["status"] == "completed"
    assert all(g.startswith("minimum_camera_rate") for g in r["coverage"]["missing_evidence"])


# ---- timing gate: with acquisition evidence --------------------------------------------------------------


def test_timing_clean_passes(tmp_path):
    r = gate(tmp_path, clean_times(), profile(32.0), acquisition={CAM: cam32()})
    assert (r["status"], r["verdict"]) == ("completed", "Ready")
    assert r["composite_score"] == pytest.approx(1.0) and r["advisories"] == []


def test_timing_composite_is_the_minimum(tmp_path):
    slow = np.arange(86) / 32.0 * (32 / 28.8)  # 90% of 32 Hz, above the 0.86 floor
    r = gate(tmp_path / "a", clean_times(), profile(32.0), acquisition={CAM: slow})
    assert r["verdict"] == "Ready" and r["composite_score"] == pytest.approx(0.9, abs=0.01)
    assert r["limiting"]["criterion"] == "minimum_camera_rate"
    times = list(clean_times())
    times[10], times[11], times[20], times[21] = times[11], times[10], times[21], times[20]
    r = gate(tmp_path / "b", times, profile(32.0), acquisition={CAM: cam32()})
    members = r["members"]
    assert r["composite_score"] == min(
        members["timestamp_integrity"]["score"], members["minimum_camera_rate"]["score"]
    )
    assert r["limiting"]["criterion"] == "timestamp_integrity" and r["verdict"] == "Ready"


def test_timing_camera_failure_fails_and_names_the_camera(tmp_path):
    r = gate(tmp_path, clean_times(), profile(32.0), acquisition={CAM: np.arange(48) / 16.0})
    assert r["verdict"] == "Not Ready" and r["failed_criteria"] == ["minimum_camera_rate"]
    assert r["limiting"]["stream"] == CAM and CAM in r["explanation"]


def test_timing_integrity_defects_are_an_advisory_and_the_gate_stays_ready(tmp_path):
    r = gate(tmp_path, [0.0, 1.0, 1.0, 2.0], profile(32.0), acquisition={CAM: cam32()})
    assert r["verdict"] == "Ready" and len(r["advisories"]) == 1


def test_timing_camera_failure_with_integrity_unavailable_is_incomplete_but_keeps_the_failure(tmp_path):
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    members = members_of(dataset, ref, acquisition={CAM: np.arange(48) / 16.0})
    members["timestamp_integrity"] = {
        **members["timestamp_integrity"],
        "status": "unavailable",
        "level": None,
        "score": None,
        "metrics": {},
        "diagnostic": {"reason": "no stream has timestamps"},
    }
    r = score_timing(dataset, members)
    assert r["verdict"] == "Incomplete" and r["composite_score"] is None
    assert r["failed_criteria"] == ["minimum_camera_rate"] and r["coverage"]["missing_evidence"]


def test_timing_required_camera_without_acquisition_is_unavailable_naming_it(tmp_path):
    prof = profile(32.0, cameras=(CAM, CAM_L), required=True)
    r = gate(tmp_path, clean_times(), prof, acquisition={CAM_L: cam32()})
    assert r["status"] == "unavailable" and r["verdict"] == "Incomplete" and r["composite_score"] is None
    assert any(
        g.startswith(f"minimum_camera_rate cannot assess required stream {CAM}:")
        for g in r["coverage"]["missing_evidence"]
    )


def test_timing_simultaneous_defects_are_not_ready_with_lower_score(tmp_path):
    times = list(clean_times())
    times[10], times[11] = times[11], times[10]
    r = gate(tmp_path, times, profile(32.0), acquisition={CAM: np.arange(96) / 16.0})
    m = r["members"]
    assert m["timestamp_integrity"]["advisories"] and r["verdict"] == "Not Ready"
    assert r["composite_score"] == min(m["timestamp_integrity"]["score"], m["minimum_camera_rate"]["score"])
    assert r["composite_score"] == m["minimum_camera_rate"]["score"]


def test_timing_unqualified_camera_names_the_camera_beside_an_assessable_one(tmp_path):
    bad = summary(301, None, None, "unavailable", "unknown_clock")
    r = gate(
        tmp_path,
        clean_times(),
        profile(60.0, cameras=(CAM, CAM_L), required=True),
        acquisition={CAM: bad, CAM_L: stamps(301)},
    )
    assert r["status"] == "unavailable" and r["composite_score"] is None
    assert any(CAM in gap and "not qualified" in gap for gap in r["coverage"]["missing_evidence"])
    json.dumps(r, allow_nan=False)


def test_timing_ignores_unavailable_hand_fields(tmp_path):
    r = gate(
        tmp_path,
        clean_times(),
        profile(32.0),
        acquisition={CAM: cam32()},
        unavailable=("left_hand_mask", "left_hand_confidence"),
    )
    assert r["verdict"] == "Ready"


# ---- optional cameras ------------------------------------------------------------------------------------


def optional_profile(rates):
    """Every camera optional; ``rates`` maps camera name to its expected_hz (None for no rate)."""
    streams = {c: sdk.StreamProfile(required=False, expected_hz=hz) for c, hz in rates.items()}
    return sdk.Profile(profile_id="t/v1", streams=streams, camera_streams=tuple(rates))


def test_optional_unassessed_camera_does_not_block_the_gate(tmp_path):
    prof = optional_profile({CAM: 60.0, CAM_L: None})
    r = gate(tmp_path, clean_times(), prof, acquisition={CAM: stamps(301), CAM_L: stamps(301)})
    assert r["status"] == "completed" and r["verdict"] == "Ready"
    assert r["coverage"]["missing_evidence"] == []
    unassessed = r["coverage"]["unassessed_optional"]
    assert len(unassessed) == 1 and CAM_L in unassessed[0]


def test_optional_unqualified_camera_is_reported_not_blocking(tmp_path):
    bad = summary(301, None, None, "unavailable", "receive_only")
    r = gate(
        tmp_path,
        clean_times(),
        optional_profile({CAM: 60.0, CAM_L: 60.0}),
        acquisition={CAM: stamps(301), CAM_L: bad},
    )
    assert r["status"] == "completed"
    assert any(CAM_L in u and "not qualified" in u for u in r["coverage"]["unassessed_optional"])


def test_all_optional_cameras_unassessable_is_unavailable(tmp_path):
    prof = optional_profile({CAM: None, CAM_L: None, CAM_R: None})
    r = gate(tmp_path, clean_times(), prof, acquisition={c: stamps(301) for c in (CAM, CAM_L, CAM_R)})
    assert r["status"] == "unavailable" and r["composite_score"] is None and r["coverage"]["missing_evidence"]


def test_required_unassessed_camera_still_blocks_and_optional_list_is_empty(tmp_path):
    prof = sdk.Profile(
        profile_id="t/v1",
        streams={CAM: sdk.StreamProfile(expected_hz=60.0), CAM_L: sdk.StreamProfile()},
        camera_streams=(CAM, CAM_L),
    )
    r = gate(tmp_path, clean_times(), prof, acquisition={CAM: stamps(301), CAM_L: stamps(301)})
    assert r["status"] == "unavailable"
    assert any(CAM_L in gap for gap in r["coverage"]["missing_evidence"])
    assert r["coverage"]["unassessed_optional"] == []


def test_complete_gate_reports_an_empty_unassessed_optional_list(tmp_path):
    r = gate(tmp_path, clean_times(), profile(60.0), acquisition={CAM: stamps(301)})
    assert r["coverage"] == {"missing_evidence": [], "unassessed_optional": []}


# ---- apply_gate_rule guarantees --------------------------------------------------------------


@pytest.fixture
def two_episodes(tmp_path):
    """A dataset of two episodes with identical data, and the two episode refs."""
    write_delivery(tmp_path, {"s": [Ep("ep_a", times=clean_times()), Ep("ep_b", times=clean_times())]})
    dataset = sdk.open_dataset(tmp_path, profile(32.0))
    refs = {r.episode_id: r for r in dataset.episodes}
    return dataset, refs


def test_score_accepts_matching_members(two_episodes):
    """Members of one episode are scored without recomputing."""
    dataset, refs = two_episodes
    r = score_timing(dataset, members_of(dataset, refs["ep_a"], acquisition=ACQ))
    assert r["episode_id"] == "ep_a" and r["status"] == "completed"


def test_gate_rule_rejects_members_from_two_episodes_with_identical_data(two_episodes):
    """Identical content does not make members from different episodes interchangeable."""
    dataset, refs = two_episodes
    a, b = members_of(dataset, refs["ep_a"], acquisition=ACQ), members_of(dataset, refs["ep_b"], acquisition=ACQ)
    mixed = {"timestamp_integrity": a["timestamp_integrity"], "minimum_camera_rate": b["minimum_camera_rate"]}
    with pytest.raises(sdk.ValidationError, match="different episode"):
        score_timing(dataset, mixed)


def test_gate_rule_rejects_members_from_another_profile(tmp_path):
    """Members judged against a different profile id are refused."""
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    members = members_of(dataset, ref, acquisition=ACQ)
    other = sdk.Profile(profile_id="other/v1", streams=profile(32.0).streams)
    with pytest.raises(sdk.ValidationError, match="profile"):
        score_timing(sdk.open_dataset(dataset.episodes[0].path, other), members)


def test_criterion_and_gate_results_carry_the_profile_digest(tmp_path):
    """Every result envelope records the digest of the profile it was judged under."""
    prof = profile(32.0)
    dataset, ref = open_one(tmp_path, clean_times(), prof)
    members = members_of(dataset, ref, acquisition=ACQ)
    assert all(m["profile_digest"] == prof.digest for m in members.values())
    assert score_timing(dataset, members)["profile_digest"] == prof.digest


def test_gate_rule_rejects_members_judged_under_changed_settings_of_the_same_profile_id(tmp_path):
    """Same profile_id with another limit or stream rate is a different judgement, so members are refused."""
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    members = members_of(dataset, ref, acquisition=ACQ)
    for changed in (profile(32.0, minimum_rate_threshold=0.5), profile(30.0)):
        assert changed.profile_id == dataset.profile.profile_id and changed.digest != dataset.profile.digest
        with pytest.raises(sdk.ValidationError, match="different settings"):
            score_timing(sdk.open_dataset(dataset.episodes[0].path, changed), members)


def test_gate_rule_rejects_members_with_differing_profile_digests(tmp_path):
    """Members evaluated under different settings are not mixed, whichever profile scores them."""
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    members = members_of(dataset, ref, acquisition=ACQ)
    members["minimum_camera_rate"] = {**members["minimum_camera_rate"], "profile_digest": "0" * 12}
    with pytest.raises(sdk.ValidationError, match="different episode, revision, reader or profile"):
        score_timing(dataset, members)


def test_gate_rule_rejects_a_member_of_the_wrong_version_or_id(tmp_path):
    """A member whose criterion version or id differs from the pin is refused."""
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    wrong_version = members_of(dataset, ref, acquisition=ACQ)
    wrong_version["minimum_camera_rate"]["criterion"]["version"] = "9.9"
    with pytest.raises(sdk.ValidationError, match="pins"):
        score_timing(dataset, wrong_version)
    wrong_id = members_of(dataset, ref, acquisition=ACQ)
    wrong_id["minimum_camera_rate"]["criterion"]["id"] = "timestamp_integrity"
    with pytest.raises(sdk.ValidationError, match="pins"):
        score_timing(dataset, wrong_id)


@pytest.mark.parametrize("tamper", ["score", "metrics", "status"])
def test_gate_rule_rejects_a_tampered_member(tmp_path, tamper):
    """A member that no longer satisfies its criterion's schema is refused."""
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    members = members_of(dataset, ref, acquisition=ACQ)
    bad = members["minimum_camera_rate"]
    if tamper == "score":
        bad["score"] = 2.0
    elif tamper == "metrics":
        del bad["metrics"]["lowest_ratio"]
    else:
        bad["status"] = "bogus"
    with pytest.raises(sdk.ValidationError, match="not a valid result"):
        score_timing(dataset, members)


def test_gate_rule_rejects_a_wrong_member_set(tmp_path):
    """Missing or extra members are refused."""
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    full = members_of(dataset, ref, acquisition=ACQ)
    with pytest.raises(sdk.ValidationError, match="exactly"):
        score_timing(dataset, {"timestamp_integrity": full["timestamp_integrity"]})
    with pytest.raises(sdk.ValidationError, match="exactly"):
        score_timing(dataset, {**full, "extra": copy.deepcopy(full["timestamp_integrity"])})


def test_gate_rule_rejects_gate_rule_output_that_fails_the_gate_schema(tmp_path, reserve):
    """A gate_rule returning a completed result with no composite is a ValidationError."""
    desc = sdk.GateDescriptor(
        id="bad_gate",
        version="1.0",
        purpose="GateRule breaks the schema.",
        members={"timestamp_integrity": "4.0"},
        gate_rule_id="bad",
        gate_rule_version="1.0",
        scoring_rule="none",
        min_coverage="none",
    )

    def gate_rule(members, prof):
        """Claim completion without a composite score."""
        return sdk.gate_result(desc, members, prof, status="completed", verdict="Ready", explanation="x")

    reserve(GATES, "bad_gate")
    sdk.register_gate(desc, gate_rule)
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    members = {"timestamp_integrity": evaluate(dataset, "timestamp_integrity", ref)}
    with pytest.raises(sdk.ValidationError, match="invalid result"):
        score_timing(dataset, members, "bad_gate")


# ---- every result path is schema-valid -------------------------------------------------------------------


def _fake(criterion_id, compute, reserve):
    """Register a one-metric fake criterion with ``compute`` and return its descriptor."""
    desc = sdk.CriterionDescriptor(
        id=criterion_id,
        version="1.0",
        purpose="Fake criterion for tests.",
        requires=(),
        optional=(),
        metrics={"n": sdk.MetricSpec("integer", "A count", "items", "always present", 0)},
        score_formula="score = 1",
    )
    reserve(CRITERIA, criterion_id)
    sdk.register_criterion(desc, compute)
    return desc


def test_every_result_path_is_schema_valid(tmp_path, reserve):
    """Completed, reader-unavailable, raising and invalid-result paths all validate against the schema."""
    ok = {"status": "completed", "level": 2, "score": 1.0, "metrics": {"n": 1}, "evidence": {}}

    def raises(data, prof):
        """A criterion with a bug."""
        raise RuntimeError("boom")

    descs = {
        "fake_ok": _fake("fake_ok", lambda d, p: ok, reserve),
        "fake_raises": _fake("fake_raises", raises, reserve),
        "fake_invalid": _fake("fake_invalid", lambda d, p: {**ok, "metrics": {"n": "many"}}, reserve),
    }
    dataset, ref = open_one(tmp_path, clean_times(), profile(32.0))
    results = {k: evaluate(dataset, k, ref) for k in descs}
    assert [results[k]["status"] for k in descs] == ["completed", "error", "error"]
    assert "boom" in results["fake_raises"]["diagnostic"]["reason"]
    assert "validation" in results["fake_invalid"]["diagnostic"]["reason"]
    # Reader failure: corrupt the stored array after the scan.
    for f in (ref.path / "data").rglob("*.parquet"):
        f.write_bytes(b"broken")
    results["unreadable"] = evaluate(dataset, "fake_ok", ref)
    assert results["unreadable"]["status"] in ("unavailable", "error")
    assert "different shard or revision" in results["unreadable"]["diagnostic"]["reason"]
    for key, result in results.items():
        descriptor = descs.get(key, descs["fake_ok"])
        validate_result(descriptor, result)


# ---- registration ----------------------------------------------------------------------------------------


def test_register_criterion_and_gate_example_from_the_readme(tmp_path, reserve):
    """The README example registers, is listed, and runs through criterion.run and gate.run."""
    reserve(CRITERIA, "stream_count")
    reserve(GATES, "inventory")
    descriptor = sdk.CriterionDescriptor(
        id="stream_count", version="1.0", purpose="Counts the streams an episode recorded.",
        requires=("a timestamp array per stream",), optional=(),
        metrics={"streams": sdk.MetricSpec("integer", "Streams recorded", "streams", "always present", 0)},
        score_formula="score = 1 if any stream was recorded, else unavailable.",
    )  # fmt: skip

    def compute(data, profile):
        """Count streams."""
        streams = sorted(data.timestamps)
        return {"status": "completed", "level": 2, "score": 1.0,
                "metrics": {"streams": len(streams)}, "evidence": {"streams": streams}}  # fmt: skip

    gate_descriptor = sdk.GateDescriptor(
        id="inventory", version="1.0", purpose="Streams are present.", members={"stream_count": "1.0"},
        gate_rule_id="inventory_gate_rule", gate_rule_version="1.0",
        scoring_rule="composite = stream_count's score.",
        min_coverage="stream_count completed",
    )  # fmt: skip

    def gate_rule(members, profile):
        """Pass the member's score through."""
        member = members["stream_count"]
        return sdk.gate_result(gate_descriptor, members, profile, status="completed", verdict="Ready",
                                composite_score=member["score"], explanation="stream_count passed")  # fmt: skip

    sdk.register_criterion(descriptor, compute)
    sdk.register_gate(gate_descriptor, gate_rule)
    assert "stream_count" in [c["id"] for c in sdk.list_criteria()]
    assert "inventory" in [s["id"] for s in sdk.list_gates()]
    dataset, ref = open_one(tmp_path, clean_times())
    criterion_result = asyncio.run(dataset.get_criterion("stream_count").run(episode_id=ref.episode_id))
    assert criterion_result["metrics"] == {"streams": 1}
    gate_out = asyncio.run(dataset.get_gate("inventory").run(episode_id=ref.episode_id))
    assert gate_out["composite_score"] == 1.0 and gate_out["status"] == "completed"


def test_duplicate_registration_is_refused():
    """Registering an installed criterion or gate id again raises."""
    with pytest.raises(ValueError, match="already registered"):
        sdk.register_criterion(*CRITERIA["timestamp_integrity"])
    with pytest.raises(ValueError, match="already registered"):
        sdk.register_gate(*GATES["timing"])


@pytest.mark.parametrize("pinned", [{"no_such_criterion": "1.0"}, {"timestamp_integrity": "0.1"}])
def test_gate_pinning_unregistered_or_wrong_version_criterion_is_refused(reserve, pinned):
    """A gate must pin registered criteria at their registered versions."""
    desc = sdk.GateDescriptor(
        id="pin_gate", version="1.0", purpose="p", members=pinned, gate_rule_id="s", gate_rule_version="1",
        scoring_rule="r", min_coverage="m",
    )  # fmt: skip
    reserve(GATES, "pin_gate")
    with pytest.raises(ValueError, match="not registered"):
        sdk.register_gate(desc, lambda m, p: {})
    assert "pin_gate" not in GATES


def test_listed_criteria_include_the_shipped_ones():
    """list_criteria and list_gates describe the shipped catalog without opening an episode."""
    assert {"timestamp_integrity", "minimum_camera_rate"} <= {c["id"] for c in sdk.list_criteria()}
    assert "timing" in [s["id"] for s in sdk.list_gates()]
    assert all("result_schema" in c for c in sdk.list_criteria())
    listed = {d["id"]: d for d in [*sdk.list_criteria(), *sdk.list_gates()]}
    for name in ("timestamp_integrity", "minimum_camera_rate", "timing"):
        assert listed[name]["score_interpretation"].strip(), name
    assert (
        "slowest assessed camera delivered 95% of its configured rate"
        in listed["minimum_camera_rate"]["score_interpretation"]
    )
