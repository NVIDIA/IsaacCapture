# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source brackets, the target join, conversion recipes and their effect on the joint quality criteria."""

from __future__ import annotations

import copy
import dataclasses
import shutil
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.conversion import artifact as artifact_mod
from data_quality_toolkit.sdk.conversion import build_artifacts
from data_quality_toolkit.sdk.conversion.artifact import RECIPES, artifacts_for, recipe_named
from data_quality_toolkit.sdk.conversion.evaluation import Commands, Evaluation, evaluation_of, joined_targets
from data_quality_toolkit.sdk.conversion.resample import brackets, resample_poses
from data_quality_toolkit.sdk.criteria import joint_quality as jq
from data_quality_toolkit.sdk.dataset import evaluate_criterion
from joint_world import SIDES, joint_settings
from test_joint_quality_criteria import DATA, PROFILE, col

# ---- helpers ---------------------------------------------------------------------------------------


@pytest.fixture
def run(monkeypatch, clean_art):
    """``run(compute, art=None, profile=None)``: a criterion's outcome on the given (default clean) artifacts."""

    def go(compute, art=None, profile=PROFILE):
        monkeypatch.setattr(jq, "artifacts_for", lambda *_: art or clean_art)
        return compute(DATA, profile)

    return go


def set_recipe(art, offset: int, terminal: str = "hold") -> None:
    """Record a recipe in the provenance and drop any evaluation built under the previous one."""
    art.provenance["target_offset_rows"] = offset
    art.provenance["target_terminal"] = terminal
    art._evaluation = None


def fast_ramp(art) -> None:
    """Ramp the first arm joint of both sides by 0.05 rad per row, holding still on the last two rows."""
    n = art.angles.shape[0]
    for side in SIDES:
        art.angles[:, col(art, f"{side}_arm_0")] = np.arange(n) * 0.05 - 2.2
    art.angles[-1] = art.angles[-2]


def targets_from_next_row(art) -> None:
    """Set the targets so that command row ``i`` reaches target row ``i + 1`` exactly."""
    fk = Evaluation(art.robot, Commands.from_artifacts(art)).fk
    for side in SIDES:
        reach = fk(side)
        art.targets.wrist[side][0] = reach[0]
        art.targets.wrist[side][1:] = reach[:-1]


# ---- 1. brackets -----------------------------------------------------------------------------------

TIMES = np.array([0.2, 0.0, 0.1, 0.5, 0.4])  # recorded out of order; sorted: 1, 2, 0, 4, 3
GRID = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, -0.1])
KINDS = [
    "exact",
    "interpolated",
    "exact",
    "interpolated",
    "exact",
    "outside",
    "exact",
    "exact",
    "outside",
    "outside",
]


def test_brackets_kinds_over_unsorted_times():
    b = brackets(TIMES, GRID, 0.15)
    assert b["kind"].tolist() == KINDS


def test_brackets_indices_map_back_to_recorded_order():
    b = brackets(TIMES, GRID, 0.15)
    # 0.05 lies between the samples recorded at index 1 (0.0) and 2 (0.1).
    assert (b["lo"][1], b["hi"][1]) == (1, 2) and b["frac"][1] == pytest.approx(0.5)
    # 0.15 lies between index 2 (0.1) and 0 (0.2).
    assert (b["lo"][3], b["hi"][3]) == (2, 0) and b["frac"][3] == pytest.approx(0.5)
    inside = b["kind"] == "interpolated"
    assert np.all(TIMES[b["lo"][inside]] <= GRID[inside]) and np.all(GRID[inside] <= TIMES[b["hi"][inside]])
    np.testing.assert_allclose(b["gap_s"][inside], TIMES[b["hi"][inside]] - TIMES[b["lo"][inside]])


def test_exact_grid_point_brackets_its_own_sample():
    b = brackets(TIMES, GRID, 0.15)
    for i in np.flatnonzero(b["kind"] == "exact"):
        assert GRID[i] in (TIMES[b["lo"][i]], TIMES[b["hi"][i]])


def test_gap_beyond_max_gap_is_outside_and_a_wider_gap_allows_it():
    narrow, wide = brackets(TIMES, GRID, 0.15), brackets(TIMES, GRID, 0.25)
    assert narrow["kind"][5] == "outside" and narrow["gap_s"][5] == pytest.approx(0.2)
    assert wide["kind"][5] == "interpolated"
    assert wide["kind"][8] == "outside" and wide["kind"][9] == "outside"  # beyond the span stays outside


def test_resample_poses_agrees_with_brackets():
    poses = np.tile(np.eye(4), (TIMES.size, 1, 1))
    poses[:, 0, 3] = TIMES
    valid = np.ones(TIMES.size, dtype=bool)
    out, ok = resample_poses(TIMES, poses, valid, GRID, 0.15)
    kind = brackets(TIMES, GRID, 0.15)["kind"]
    np.testing.assert_array_equal(ok, kind != "outside")
    np.testing.assert_allclose(out[ok, 0, 3], GRID[ok], atol=1e-12)


# ---- 2. Targets.joined -----------------------------------------------------------------------------


@pytest.fixture
def tg(clean_art):
    """The clean targets with a distinct reason string per row and a few invalid rows."""
    t = clean_art.targets
    t.valid["left"][5] = False
    t.hand_valid["right"][7] = False
    t.reasons = {s: [f"{s}-{i}" for i in range(t.times.size)] for s in SIDES}
    return t


def test_offset_zero_is_the_identical_object(tg):
    assert tg.joined(0) is tg and tg.joined(0, "invalid") is tg


@pytest.mark.parametrize("terminal", ["hold", "invalid"])
def test_offset_one_row_i_is_target_row_i_plus_one(tg, terminal):
    j, n = tg.joined(1, terminal), tg.times.size
    np.testing.assert_array_equal(j.times, tg.times)
    np.testing.assert_array_equal(j.head_relative[:-1], tg.head_relative[1:])
    assert j.landmark_names == tg.landmark_names
    for s in SIDES:
        np.testing.assert_array_equal(j.wrist[s][:-1], tg.wrist[s][1:])
        np.testing.assert_array_equal(j.landmarks[s][:-1], tg.landmarks[s][1:])
        np.testing.assert_array_equal(j.valid[s][:-1], tg.valid[s][1:])
        np.testing.assert_array_equal(j.hand_valid[s][:-1], tg.hand_valid[s][1:])
        assert j.reasons[s][:-1] == tg.reasons[s][1:] and len(j.reasons[s]) == n
    assert not j.valid["left"][4] and not j.hand_valid["right"][6]  # the shifted invalid rows


def test_hold_repeats_the_last_row_and_keeps_its_validity(tg):
    j = tg.joined(1, "hold")
    for s in SIDES:
        np.testing.assert_array_equal(j.wrist[s][-1], tg.wrist[s][-1])
        assert j.valid[s][-1] == tg.valid[s][-1] and j.reasons[s][-1] == tg.reasons[s][-1]


def test_invalid_terminal_marks_the_last_rows_invalid(tg):
    j = tg.joined(1, "invalid")
    for s in SIDES:
        assert not j.valid[s][-1] and not j.hand_valid[s][-1]
        assert j.valid[s][:-1].tolist() == tg.valid[s][1:].tolist()
    j3 = tg.joined(3, "invalid")
    assert not j3.valid["right"][-3:].any() and j3.valid["right"][:-3].all()


def test_negative_offset_looks_back_and_holds_the_first_row(tg):
    j = tg.joined(-1, "hold")
    for s in SIDES:
        np.testing.assert_array_equal(j.wrist[s][1:], tg.wrist[s][:-1])
        np.testing.assert_array_equal(j.wrist[s][0], tg.wrist[s][0])
        assert j.reasons[s][1:] == tg.reasons[s][:-1]
    inv = tg.joined(-1, "invalid")
    assert not inv.valid["right"][0] and inv.valid["right"][1:].all()


def test_offset_past_the_end_is_all_terminal(tg):
    n = tg.times.size
    held, dropped = tg.joined(n + 5, "hold"), tg.joined(n + 5, "invalid")
    np.testing.assert_array_equal(
        held.wrist["left"], np.broadcast_to(tg.wrist["left"][-1], held.wrist["left"].shape)
    )
    assert not dropped.valid["left"].any() and not dropped.hand_valid["right"].any()


def test_joined_does_not_mutate_the_source(tg):
    before = copy.deepcopy(tg)
    tg.joined(2, "invalid")
    for s in SIDES:
        np.testing.assert_array_equal(tg.wrist[s], before.wrist[s])
        np.testing.assert_array_equal(tg.valid[s], before.valid[s])
        assert tg.reasons[s] == before.reasons[s]


def test_unknown_terminal_raises(tg):
    with pytest.raises(ValueError, match="unknown terminal rule"):
        tg.joined(1, "wrap")


# ---- 3. a known frame shift, including the terminal row -----------------------------------------------


@pytest.fixture
def shifted(clean_art):
    """Commands whose forward kinematics equal the targets one row later."""
    fast_ramp(clean_art)
    targets_from_next_row(clean_art)
    return clean_art


def test_same_row_recipe_sees_the_shift_as_poor_fidelity(run, shifted):
    set_recipe(shifted, 0)
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] < 0.5 and out["level"] == 0 and out["metrics"]["peak_position_mm"] > 20.0


def test_next_row_hold_recipe_scores_the_shift_as_good_including_the_terminal_row(run, shifted):
    set_recipe(shifted, 1, "hold")
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] == pytest.approx(1.0) and out["level"] == 2
    assert out["metrics"]["peak_position_mm"] < 1.0 and out["metrics"]["assessed_seconds"] == pytest.approx(3.0)
    ev = evaluation_of(shifted)
    for s in SIDES:
        assert ev.wrist_error(s)[0][-1] < 1e-6 and ev.targets.valid[s][-1]


def test_invalid_terminal_drops_the_last_row_from_assessment(run, shifted):
    set_recipe(shifted, 1, "invalid")
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] == pytest.approx(1.0)
    assert out["metrics"]["assessed_seconds"] == pytest.approx(3.0 - 1 / 30)


def test_published_and_mapped_evaluations_use_the_same_join(shifted):
    set_recipe(shifted, 1)
    joined = joined_targets(shifted)
    np.testing.assert_array_equal(joined.wrist["left"][:-1], shifted.targets.wrist["left"][1:])
    assert evaluation_of(shifted).targets.wrist["left"] is not shifted.targets.wrist["left"]


# ---- 4. column swap, angle perturbation and the independence of fidelity and smoothness ----------------


def test_swapped_arm_columns_degrade_fidelity_not_smoothness(run, clean_art):
    a, b = col(clean_art, "left_arm_0"), col(clean_art, "left_arm_2")
    clean_art.angles[:, [a, b]] = clean_art.angles[:, [b, a]]
    wrist = run(jq.compute_wrist_pose_fidelity)
    assert wrist["level"] == 0 and wrist["evidence"]["limiting_side"] == "left"
    smooth = run(jq.compute_command_smoothness)
    assert smooth["score"] == pytest.approx(1.0) and smooth["level"] == 2


def test_perturbed_joint_degrades_fidelity_not_smoothness(run, clean_art):
    clean_art.angles[:, col(clean_art, "right_arm_1")] += 0.4
    wrist = run(jq.compute_wrist_pose_fidelity)
    assert wrist["level"] == 0 and wrist["evidence"]["limiting_side"] == "right"
    assert wrist["evidence"]["side_fractions"]["left"] == pytest.approx(1.0)
    assert run(jq.compute_command_smoothness)["score"] == pytest.approx(1.0)


def test_budgets_decide_whether_a_small_perturbation_passes(run, clean_art):
    clean_art.angles[:, col(clean_art, "left_arm_6")] += 0.05  # tool-axis twist: a few degrees, no translation
    assert run(jq.compute_wrist_pose_fidelity)["level"] == 2
    tight = sdk.Profile(
        profile_id="t/v1", joint_quality={"commands": "mapping", "budgets": {"wrist_rotation_deg": 1.0}}
    )
    assert run(jq.compute_wrist_pose_fidelity, profile=tight)["level"] == 0


def test_abrupt_but_accurate_commands_fail_smoothness_only(run, clean_art):
    clean_art.angles[:, col(clean_art, "right_hand_5")] = 0.2 * (np.arange(clean_art.angles.shape[0]) % 2)
    assert run(jq.compute_command_smoothness)["level"] == 0
    wrist = run(jq.compute_wrist_pose_fidelity)
    assert wrist["score"] == pytest.approx(1.0) and wrist["level"] == 2


# ---- 5. missing references and partial coverage -------------------------------------------------------


def test_invalid_target_rows_are_ineligible_under_the_join(run, clean_art):
    set_recipe(clean_art, 1)
    clean_art.targets.wrist["right"][21:51, 0, 3] += 0.5
    clean_art.targets.valid["right"][21:51] = False
    ev = evaluation_of(clean_art)
    assert not ev.targets.valid["right"][20:50].any() and ev.targets.valid["right"][:20].all()
    out = run(jq.compute_wrist_pose_fidelity)
    assert out["score"] == pytest.approx(1.0) and out["metrics"]["peak_position_mm"] < 20.0  # off-row error only


def test_side_without_any_eligible_row_is_unavailable(run, clean_art):
    clean_art.targets.valid["left"][:] = False
    with pytest.raises(sdk.EvidenceUnavailable, match="no eligible time on the left side"):
        run(jq.compute_wrist_pose_fidelity)


def test_invalid_terminal_with_a_single_eligible_row_shifted_away(run, clean_art):
    set_recipe(clean_art, 1, "invalid")
    for s in SIDES:
        clean_art.targets.valid[s][:] = False
        clean_art.targets.valid[s][-1] = True  # joined row n-2 is the only eligible one
    ev = evaluation_of(clean_art)
    assert ev.targets.valid["left"].sum() == 1 and ev.targets.valid["left"][-2]


def test_no_targets_makes_fidelity_unavailable_naming_the_evidence(run, clean_art):
    clean_art._evaluation = Evaluation(clean_art.robot, Commands.from_artifacts(clean_art), None, clean_art.status)
    with pytest.raises(sdk.EvidenceUnavailable, match="no wrist targets"):
        run(jq.compute_wrist_pose_fidelity)


def test_missing_evidence_for_one_criterion_leaves_the_others_available(run, clean_art):
    clean_art._evaluation = Evaluation(clean_art.robot, Commands.from_artifacts(clean_art), None, clean_art.status)
    with pytest.raises(sdk.EvidenceUnavailable):
        run(jq.compute_wrist_pose_fidelity)
    assert run(jq.compute_command_smoothness)["status"] == "completed"


def test_hand_fidelity_unavailable_leaves_wrist_available(run):
    with pytest.raises(sdk.EvidenceUnavailable, match="hand model"):
        run(jq.compute_hand_articulation_fidelity)
    assert run(jq.compute_wrist_pose_fidelity)["status"] == "completed"


# ---- 6. baseline parity ----------------------------------------------------------------------------


def test_default_recipe_uses_the_artifact_targets_unchanged(clean_art):
    assert joined_targets(clean_art) is clean_art.targets
    ev = evaluation_of(clean_art)
    assert ev.targets is clean_art.targets
    for s in SIDES:
        np.testing.assert_array_equal(ev.targets.wrist[s], clean_art.targets.wrist[s])


def test_artifacts_without_recipe_keys_behave_as_same_row(run, clean_art):
    for key in ("recipe", "target_offset_rows", "target_terminal"):
        clean_art.provenance.pop(key, None)
    clean_art._evaluation = None
    assert joined_targets(clean_art) is clean_art.targets
    explicit = run(jq.compute_wrist_pose_fidelity)
    assert explicit["score"] == pytest.approx(1.0) and explicit["level"] == 2


def test_default_conversion_records_the_same_row_recipe(clean_art):
    prov = clean_art.provenance
    assert prov["recipe"] == {"id": "same_row", "revision": "1"}
    assert (prov["target_offset_rows"], prov["target_terminal"], prov["wrist_method"]) == (0, "hold", "click")


# ---- recipes through a real conversion --------------------------------------------------------------


def test_recipe_registry_and_lookup():
    assert recipe_named(None) is RECIPES["same_row"] and recipe_named("same_row").target_offset_rows == 0
    nxt = recipe_named("next_row_hold")
    assert (nxt.target_offset_rows, nxt.terminal) == (1, "hold")
    with pytest.raises(sdk.EvidenceUnavailable, match="unknown conversion recipe 'bogus'"):
        recipe_named("bogus")


def test_build_artifacts_records_the_recipe_and_the_join_shifts_targets(world):
    session, episode = world
    art = build_artifacts(episode, session / "robot.yaml", recipe="next_row_hold")
    assert art.provenance["recipe"] == {"id": "next_row_hold", "revision": "1"}
    assert (art.provenance["target_offset_rows"], art.provenance["target_terminal"]) == (1, "hold")
    ev = evaluation_of(art)
    np.testing.assert_array_equal(ev.targets.wrist["left"][:-1], art.targets.wrist["left"][1:])
    np.testing.assert_array_equal(ev.targets.wrist["left"][-1], art.targets.wrist["left"][-1])


def test_build_artifacts_rejects_an_unknown_recipe_before_reading(world, tmp_path):
    session, _ = world
    with pytest.raises(sdk.EvidenceUnavailable, match="unknown conversion recipe"):
        build_artifacts(tmp_path / "missing_episode", session / "robot.yaml", recipe="nope")


# ---- 7. cache identity ------------------------------------------------------------------------------


@pytest.fixture
def keyed(monkeypatch, tmp_path, world, clean_art):
    """``(episode, settings, builds)``: a private copy of the world, an empty cache and a recording builder."""
    session, _ = world
    own = tmp_path / "session"
    shutil.copytree(session, own)
    builds = []

    def fake(episode, robot_profile, solver="dls", fps=None, recipe=None, **_):
        builds.append(SimpleNamespace(recipe=recipe, solver=solver, fps=fps))
        return copy.deepcopy(clean_art)

    monkeypatch.setattr(artifact_mod, "build_artifacts", fake)
    monkeypatch.setattr(artifact_mod, "_CACHE", OrderedDict())
    return own / "ep", joint_settings(own), builds


def key(episode, settings) -> str:
    return artifacts_for(episode, "rev", settings).identity


def test_same_inputs_share_one_conversion(keyed):
    episode, settings, builds = keyed
    assert key(episode, settings) == key(episode, dict(settings)) and len(builds) == 1


def test_recipe_setting_changes_the_key_and_reaches_the_builder(keyed):
    episode, settings, builds = keyed
    default = key(episode, settings)
    named = key(episode, {**settings, "recipe": "next_row_hold"})
    assert named != default and [b.recipe.id for b in builds] == ["same_row", "next_row_hold"]
    assert key(episode, {**settings, "recipe": "same_row"}) not in (
        default,
        named,
    )  # spelled out is a distinct key


def edit_recipe(monkeypatch, **changes) -> None:
    """Replace the registered ``next_row_hold`` recipe with a changed copy, keeping its name."""
    monkeypatch.setitem(
        artifact_mod.RECIPES, "next_row_hold", dataclasses.replace(RECIPES["next_row_hold"], **changes)
    )


@pytest.mark.parametrize("changes", [{"revision": "2"}, {"target_offset_rows": 2}, {"terminal": "invalid"}])
def test_changed_recipe_definition_rebuilds_with_the_new_recipe(keyed, monkeypatch, changes):
    episode, settings, builds = keyed
    settings = {**settings, "recipe": "next_row_hold"}
    before = key(episode, settings)
    edit_recipe(monkeypatch, **changes)
    after = key(episode, settings)
    assert after != before and len(builds) == 2
    assert builds[0].recipe is not builds[1].recipe
    for field, value in changes.items():
        assert getattr(builds[1].recipe, field) == value


def test_unchanged_recipe_definition_is_a_cache_hit(keyed, monkeypatch):
    episode, settings, builds = keyed
    settings = {**settings, "recipe": "next_row_hold"}
    first = key(episode, settings)
    edit_recipe(monkeypatch)  # an equal copy
    assert key(episode, settings) == first and len(builds) == 1


def test_changed_offset_changes_the_join_used_by_evaluation(monkeypatch, world, tmp_path):
    session, _ = world
    own = tmp_path / "session"
    shutil.copytree(session, own)
    monkeypatch.setattr(artifact_mod, "_CACHE", OrderedDict())
    settings = joint_settings(own, recipe="next_row_hold")
    first = artifacts_for(own / "ep", "rev", settings)
    left = first.targets.wrist["left"]
    np.testing.assert_array_equal(evaluation_of(first).targets.wrist["left"][:-1], left[1:])
    edit_recipe(monkeypatch, target_offset_rows=2)
    second = artifacts_for(own / "ep", "rev", settings)
    assert second.identity != first.identity and second.provenance["target_offset_rows"] == 2
    ev = evaluation_of(second)
    np.testing.assert_array_equal(ev.targets.wrist["left"][:-2], second.targets.wrist["left"][2:])
    assert not np.array_equal(ev.targets.wrist["left"][:-1], second.targets.wrist["left"][1:])


def test_calibration_edit_changes_the_key(keyed):
    episode, settings, builds = keyed
    before = key(episode, settings)
    path = episode.parent / "wrist_calibration_offsets.json"
    path.write_text(path.read_text().replace('"pose_source"', '"method": "click", "pose_source"', 1))
    assert key(episode, settings) != before and len(builds) == 2


def test_extrinsics_edit_changes_the_key(keyed):
    episode, settings, _ = keyed
    before = key(episode, settings)
    path = episode.parent / "head_camera_extrinsics.json"
    path.write_text(path.read_text() + " ")
    assert key(episode, settings) != before


def test_unknown_recipe_is_unavailable_evidence_through_the_real_builder(monkeypatch, world, tmp_path):
    session, episode = world
    monkeypatch.setattr(artifact_mod, "_CACHE", OrderedDict())
    settings = joint_settings(session, recipe="bogus")
    with pytest.raises(sdk.EvidenceUnavailable, match="unknown conversion recipe"):
        artifacts_for(episode, "rev-recipe", settings)
    prof = sdk.Profile(profile_id="t/v1", joint_quality=settings)
    ref = sdk.open_dataset(episode, prof).episodes[0]
    for descriptor, compute in jq.MEMBERS.values():
        out = evaluate_criterion(descriptor, compute, ref, prof)
        assert out["status"] == "unavailable" and "recipe" in out["diagnostic"]["reason"]


def test_recipe_survives_the_disk_cache(keyed, tmp_path, clean_art):
    episode, settings, builds = keyed
    settings = {**settings, "cache_dir": str(tmp_path / "cache"), "recipe": "next_row_hold"}
    (tmp_path / "cache").mkdir()
    clean_art.provenance.update(
        recipe={"id": "next_row_hold", "revision": "1"}, target_offset_rows=1, target_terminal="hold"
    )
    first = artifacts_for(episode, "rev", settings)
    artifact_mod._CACHE.clear()
    second = artifacts_for(episode, "rev", settings)
    assert len(builds) == 1 and second is not first
    assert second.provenance["target_offset_rows"] == 1 and second.provenance["recipe"]["id"] == "next_row_hold"
    assert dataclasses.is_dataclass(second) and joined_targets(second) is not second.targets
