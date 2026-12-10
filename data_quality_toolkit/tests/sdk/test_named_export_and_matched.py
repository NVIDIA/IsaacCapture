# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Named export publish/reopen, FK-target matching of delivered commands, missing inputs, camera provenance."""

from __future__ import annotations

import copy
import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import joint_world as jw
import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.conversion import build_artifacts
from data_quality_toolkit.sdk.conversion.diagnostics import ExportRecipe, diagnose_alignment, diagnose_encoding
from data_quality_toolkit.sdk.conversion.episode import camera_provenance, read_take
from data_quality_toolkit.sdk.conversion.lerobot import Delivered, embodiment_from_json
from data_quality_toolkit.sdk.conversion.matched import ClockAlignment, match_targets
from data_quality_toolkit.sdk.conversion.named_export import LAYOUT, reopen_named, write_named_dataset
from data_quality_toolkit.sdk.conversion.writer import MANIFEST_PATH
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.criteria import joint_quality as jq
from data_quality_toolkit.sdk.dataset import evaluate_criterion
from data_quality_toolkit.sdk.errors import EvidenceUnavailable, ValidationError

pytest.importorskip("pyarrow")

NECK = ("neck_a", "neck_b")
RECIPE = ExportRecipe("next-state", 1, "hold")
WRIST, HAND, SMOOTH = "wrist_pose_fidelity", "hand_articulation_fidelity", "command_smoothness"
BUDGET = {"velocity_rad_s": 6.0, "acceleration_rad_s2": 600.0}


def world_embodiment():
    """An embodiment carrying the synthetic robot's joint names."""
    return embodiment_from_json(
        {
            "id": "tiny/v1",
            "angle_unit": "rad",
            "arm_joints": {s: jw.arm_names(s) for s in jw.SIDES},
            "hand_joints": {s: jw.hand_names(s) for s in jw.SIDES},
            "neck_joints": list(NECK),
        }
    )


EMB = world_embodiment()


@pytest.fixture
def named(tmp_path, clean_art):
    """``(root, art)`` of a named export of the clean world with the one-row next-state recipe."""
    root = tmp_path / "named"
    write_named_dataset(clean_art, EMB, root, RECIPE)
    return root, clean_art


def solved(art) -> dict[str, np.ndarray]:
    """The artifacts' solved angles by joint name."""
    return {n: art.angles[:, i].astype(np.float64) for i, n in enumerate(art.robot.joint_names())}


# ---- 1. publish and reopen --------------------------------------------------------------------------


def test_reopen_gives_names_state_and_shifted_action(named):
    """State is the solved angles by name; action is state one row later, last row held."""
    root, art = named
    delivered, manifest = reopen_named(root)
    assert delivered.names["observation.state"] == tuple(EMB.joint_names())
    cols = [art.robot.joint_names().index(n) for n in EMB.joint_names()]
    np.testing.assert_allclose(delivered.state, art.angles[:, cols], atol=1e-6)
    expected = np.vstack([delivered.state[1:], delivered.state[-1:]])
    np.testing.assert_array_equal(delivered.action, expected)
    assert manifest["layout"] == LAYOUT == "named_channels/1"
    assert manifest["export_recipe"] == {"id": "next-state", "action_offset_rows": 1, "terminal": "hold"}


def test_alignment_and_round_trip_diagnostics_pass(named):
    """The observed offset equals the recipe, and decoding by name returns the solved angles."""
    root, art = named
    delivered, _ = reopen_named(root)
    alignment = diagnose_alignment(delivered, RECIPE)
    assert alignment["grading"]["matches"] and alignment["observed_offset_rows"] == 1
    expected = {n: v[np.clip(np.arange(v.size) + 1, 0, v.size - 1)] for n, v in solved(art).items()}
    enc = diagnose_encoding(delivered, EMB, expected, tolerance=1e-5)
    assert enc["kind"] == "round_trip" and enc["matches"] and enc["mismatched"] == {}


def test_two_row_recipe_shifts_action_by_two(tmp_path, clean_art):
    """The recipe's offset, not a constant, shifts the action rows."""
    root = tmp_path / "two"
    write_named_dataset(clean_art, EMB, root, ExportRecipe("two", 2))
    delivered, _ = reopen_named(root)
    idx = np.minimum(np.arange(delivered.state.shape[0]) + 2, delivered.state.shape[0] - 1)
    np.testing.assert_array_equal(delivered.action, delivered.state[idx])
    assert diagnose_alignment(delivered, ExportRecipe("two", 2))["grading"]["matches"]
    assert not diagnose_alignment(delivered, RECIPE)["grading"]["matches"]


def test_neck_channels_only_when_supplied(tmp_path, clean_art):
    """Neck channels are absent by default and appended, named, when supplied."""
    n = clean_art.angles.shape[0]
    plain = write_named_dataset(clean_art, EMB, tmp_path / "plain", RECIPE)
    assert plain.channels == len(EMB.joint_names())
    neck = {"neck_b": np.linspace(0.0, 0.1, n)}
    out = write_named_dataset(clean_art, EMB, tmp_path / "neck", RECIPE, neck=neck)
    delivered, _ = reopen_named(out.root)
    assert out.channels == len(EMB.joint_names()) + 1
    assert delivered.names["observation.state"][-1] == "neck_b"
    np.testing.assert_allclose(delivered.state[:, -1], neck["neck_b"], atol=1e-6)


@pytest.mark.parametrize(
    "neck",
    [
        {"unknown": np.zeros(90)},
        {"neck_a": np.zeros(5)},
        {"neck_a": np.full(90, np.nan)},
        {"neck_a": np.full(90, np.inf)},
    ],
    ids=["unknown-name", "wrong-length", "nan", "inf"],
)
def test_bad_neck_values_are_rejected(tmp_path, clean_art, neck):
    """Unknown names, wrong length and non-finite values never reach the file."""
    with pytest.raises(ValidationError):
        write_named_dataset(clean_art, EMB, tmp_path / "out", RECIPE, neck=neck)
    assert not (tmp_path / "out").exists()
    assert list(tmp_path.iterdir()) == []


def test_joint_mismatch_is_unavailable_and_named(tmp_path, clean_art):
    """An embodiment whose joints are not the conversion's joints names the offender."""
    bad_arm = {**{s: jw.arm_names(s) for s in jw.SIDES}, "left": [f"x_{i}" for i in range(7)]}
    emb = embodiment_from_json(
        {"id": "bad", "angle_unit": "rad", "arm_joints": bad_arm, "hand_joints": EMB.hand_joints}
    )
    with pytest.raises(EvidenceUnavailable, match="x_0"):
        write_named_dataset(clean_art, emb, tmp_path / "out", RECIPE)
    assert list(tmp_path.iterdir()) == []


def test_existing_output_is_never_replaced(named, clean_art):
    """Writing over an existing directory fails and leaves its content untouched."""
    root, _ = named
    before = (root / "meta/info.json").read_bytes()
    with pytest.raises(ValidationError, match="already exists"):
        write_named_dataset(clean_art, EMB, root, RECIPE)
    assert (root / "meta/info.json").read_bytes() == before


def test_unsupported_terminal_rule_is_rejected(tmp_path, clean_art):
    """A terminal rule the diagnostics cannot verify is refused before anything is written."""
    recipe = object.__new__(ExportRecipe)
    for key, value in (("id", "x"), ("action_offset_rows", 1), ("terminal", "repeat-zero")):
        object.__setattr__(recipe, key, value)
    with pytest.raises(ValidationError, match="terminal"):
        write_named_dataset(clean_art, EMB, tmp_path / "out", recipe)
    assert list(tmp_path.iterdir()) == []


def test_non_radian_embodiment_is_rejected(tmp_path, clean_art):
    """The writer emits radians, so another declared unit is refused."""
    with pytest.raises(ValidationError, match="unit"):
        write_named_dataset(clean_art, dataclasses.replace(EMB, angle_unit="deg"), tmp_path / "out", RECIPE)


def test_manifest_is_strict_json(named):
    """The manifest parses under the strict constants rule."""
    root, _ = named

    def refuse(token):
        raise ValueError(token)

    manifest = json.loads((root / MANIFEST_PATH).read_text(), parse_constant=refuse)
    assert manifest["layout"] == LAYOUT and manifest["frames"] == 90


def test_non_finite_provenance_fails_and_leaves_no_staging(tmp_path, clean_art):
    """A NaN that cannot be strict JSON aborts the publish without a stray staging directory."""
    art = copy.deepcopy(clean_art)
    art.provenance["bad"] = float("nan")
    with pytest.raises(ValueError):
        write_named_dataset(art, EMB, tmp_path / "out", RECIPE)
    assert list(tmp_path.iterdir()) == []


def test_reopen_rejects_wrong_layout_and_missing_manifest(named, tmp_path):
    """Only the named layout reopens; anything else is missing evidence."""
    root, _ = named
    copied = tmp_path / "copy"
    shutil.copytree(root, copied)
    manifest = json.loads((copied / MANIFEST_PATH).read_text())
    (copied / MANIFEST_PATH).write_text(json.dumps({**manifest, "layout": "other/9"}))
    with pytest.raises(EvidenceUnavailable, match="layout"):
        reopen_named(copied)
    (copied / MANIFEST_PATH).write_text("not json")
    with pytest.raises(EvidenceUnavailable, match="manifest"):
        reopen_named(copied)
    (copied / MANIFEST_PATH).unlink()
    with pytest.raises(EvidenceUnavailable, match="manifest"):
        reopen_named(copied)


# ---- 2. matched FK targets ---------------------------------------------------------------------------


def fidelity_profile(world, named_root, **overrides) -> sdk.Profile:
    """A profile whose reference is the world's native episode and whose recipe is next-state."""
    session, episode = world
    settings = {
        "embodiment": EMB.id,
        "robot_profile": str(session / "robot.yaml"),
        "motion_budget": BUDGET,
        "reference": {"native_episode": str(episode), "time_offset_s": OFFSET},
        "export_recipe": {"id": "next-state", "action_offset_rows": 1, "terminal": "hold"},
        **overrides,
    }
    return sdk.Profile(profile_id="t/v1", joint_quality=settings)


OFFSET = 100.0


@pytest.fixture
def embodiments(monkeypatch):
    """Make the profile's embodiment id resolve to the synthetic robot's names."""
    monkeypatch.setitem(jq.EMBODIMENTS, EMB.id, EMB)


def score(root, criterion, profile) -> dict:
    """One criterion's result on the delivered root."""
    ref = sdk.open_dataset(root, profile).episodes[0]
    return evaluate_criterion(*CRITERIA[criterion], ref, profile)


def test_correct_inputs_grade_wrist_fidelity_with_target_matching(world, named, embodiments):
    """Commands equal to the solved angles meet the wrist budget; coverage and provenance are evidence."""
    root, _ = named
    out = score(root, WRIST, fidelity_profile(world, root))
    assert out["status"] == "completed" and out["level"] == 2, out
    tm = out["evidence"]["target_matching"]
    assert tm["rows"] == tm["rows_with_target"] == 90 and tm["action_offset_rows"] == 1
    assert tm["wrist_method"] == "click" and set(tm["calibration"]) >= {"head_camera_extrinsics.json"}
    assert tm["camera"]["extrinsics"]["pose_source"] == "openxr"


def test_time_offset_beyond_tolerance_shrinks_assessed_time(world, named, embodiments):
    """A late clock leaves the final rows without a native target, so less time is assessed."""
    root, _ = named
    full = score(root, WRIST, fidelity_profile(world, root))
    late = score(
        root,
        WRIST,
        fidelity_profile(world, root, reference={"native_episode": str(world[1]), "time_offset_s": OFFSET + 1.0}),
    )
    assert late["status"] == "completed"
    assert late["metrics"]["assessed_seconds"] < full["metrics"]["assessed_seconds"] - 0.5
    assert late["evidence"]["target_matching"]["rows_with_target"] < 90
    assert late["metrics"]["peak_position_mm"] > 100.0  # the rows that remain are graded against the wrong pose


def test_time_offset_with_no_overlap_is_unavailable(world, named, embodiments):
    """When no command lands on a native row nothing is graded."""
    root, _ = named
    ref = {"native_episode": str(world[1]), "time_offset_s": OFFSET + 50.0}
    out = score(root, WRIST, fidelity_profile(world, root, reference=ref))
    assert out["status"] == "unavailable" and "tolerance" in out["diagnostic"]["reason"]


def test_recipe_off_by_one_row_degrades_fidelity(world, named, embodiments):
    """Aiming commands at the wrong target row raises the wrist residual."""
    root, _ = named
    good = score(root, WRIST, fidelity_profile(world, root))
    wrong = {"id": "x", "action_offset_rows": 2, "terminal": "hold"}
    bad = score(root, WRIST, fidelity_profile(world, root, export_recipe=wrong))
    assert bad["status"] == "completed"
    assert bad["metrics"]["peak_position_mm"] > good["metrics"]["peak_position_mm"] + 10.0
    assert bad["metrics"]["peak_rotation_deg"] > good["metrics"]["peak_rotation_deg"] + 1.0


def test_hand_fidelity_unavailable_when_hand_model_cannot_bind(world, named, embodiments):
    """The synthetic hand joints are not the Sharpa names, so hand fidelity is unavailable, not guessed."""
    root, _ = named
    out = score(root, HAND, fidelity_profile(world, root))
    assert out["status"] == "unavailable" and "hand model" in out["diagnostic"]["reason"]


def delivered_of(n=10, fps=10.0, offset=0) -> Delivered:
    """A bare delivered view with ``n`` rows at ``fps``."""
    z = np.zeros((n, 1))
    return Delivered(
        Path("."),
        fps,
        None,
        {"observation.state": ("a",), "action": ("a",)},
        np.arange(n) / fps,
        np.arange(n),
        z,
        z,
    )


def targets_on(times: np.ndarray):
    """Targets over ``times`` whose wrist x encodes the row index, with one invalid row."""
    from data_quality_toolkit.sdk.conversion.targets import Targets

    n = times.size
    wrist = {s: np.tile(np.eye(4), (n, 1, 1)) for s in jw.SIDES}
    for s in jw.SIDES:
        wrist[s][:, 0, 3] = np.arange(n)
    valid = {s: np.ones(n, dtype=bool) for s in jw.SIDES}
    return Targets(
        times,
        np.tile(np.eye(4), (n, 1, 1)),
        wrist,
        {s: np.zeros((n, 2, 3)) for s in jw.SIDES},
        ("p", "q"),
        valid,
        {s: np.ones(n, dtype=bool) for s in jw.SIDES},
        {s: ["" for _ in range(n)] for s in jw.SIDES},
    )


def test_match_nearest_row_and_default_tolerance():
    """Each command takes the nearest native row; the default tolerance is half a delivered row."""
    d = delivered_of()
    t = targets_on(50.0 + np.arange(40) / 40.0 * 4.0 / 1.0 * 0.25)  # 0.025 s grid from 50.0
    matched, cov = match_targets(d, t, ClockAlignment(50.0 + 0.01), ExportRecipe("r", 0))
    x = matched.wrist["left"][:, 0, 3]
    assert list(x) == [0, 4, 8, 12, 16, 20, 24, 28, 32, 36]
    assert cov["tolerance_s"] == pytest.approx(0.05) and cov["rows_with_target"] == 10


def test_match_recipe_offset_and_terminal_clamp():
    """Instants follow the state row the command aims at; the last row clamps to itself."""
    d = delivered_of()
    t = targets_on(50.0 + np.arange(100) / 100.0)
    matched, _ = match_targets(d, t, ClockAlignment(50.0), ExportRecipe("r", 2))
    x = matched.wrist["left"][:, 0, 3]
    assert list(x[:8]) == [20, 30, 40, 50, 60, 70, 80, 90] and x[-1] == x[-2] == 90


def test_match_rows_outside_coverage_are_invalid_with_reason():
    """Rows with no native row within tolerance are invalid and say why; covered rows keep their reason."""
    d = delivered_of()
    t = targets_on(50.0 + np.arange(5) / 10.0)  # covers delivered rows 0..4 only
    matched, cov = match_targets(d, t, ClockAlignment(50.0), ExportRecipe("r", 0))
    assert cov["rows_with_target"] == 5 and cov["max_gap_s"] == pytest.approx(0.5)
    assert matched.valid["left"].tolist() == [True] * 5 + [False] * 5
    assert matched.hand_valid["right"].tolist() == [True] * 5 + [False] * 5
    assert set(matched.reasons["left"][5:]) == {"no native target at the command's instant"}
    assert matched.reasons["left"][0] == ""


def test_match_explicit_tolerance():
    """A declared tolerance replaces the half-row default."""
    d = delivered_of()
    t = targets_on(50.0 + np.arange(10) / 10.0)
    _, tight = match_targets(d, t, ClockAlignment(50.03, 0.02), ExportRecipe("r", 0))
    _, loose = match_targets(d, t, ClockAlignment(50.03, 0.04), ExportRecipe("r", 0))
    assert tight["rows_with_target"] == 0 and loose["rows_with_target"] == 10


# ---- 3. missing historical inputs --------------------------------------------------------------------


def _drop(settings, *path):
    """``settings`` without the nested key at ``path``."""
    out = copy.deepcopy(settings)
    node = out
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    return out


@pytest.mark.parametrize(
    ("path", "needle"),
    [
        (("robot_profile",), "robot model"),
        (("reference",), "native episode"),
        (("reference", "native_episode"), "native episode"),
        (("reference", "time_offset_s"), "clock offset"),
        (("export_recipe",), "export recipe"),
    ],
    ids=["model", "reference", "native", "offset", "recipe"],
)
def test_missing_input_is_named(world, named, embodiments, path, needle):
    """Each undeclared input makes fidelity unavailable and names the missing piece; smoothness still grades."""
    root, _ = named
    base = fidelity_profile(world, root)
    settings = _drop(base.joint_quality, *path)
    profile = sdk.Profile(profile_id="t/v1", joint_quality=settings)
    out = score(root, WRIST, profile)
    assert out["status"] == "unavailable" and needle in out["diagnostic"]["reason"]
    assert score(root, SMOOTH, profile)["status"] == "completed"


def test_model_with_other_joint_names_is_unavailable(world, named, embodiments, monkeypatch):
    """A model whose joints are not the export's cannot grade it; the mismatch is named."""
    root, _ = named
    renamed = {s: tuple(f"alt_{s}_{i}" for i in range(7)) for s in jw.SIDES}
    monkeypatch.setitem(jq.EMBODIMENTS, EMB.id, dataclasses.replace(EMB, arm_joints=renamed))
    profile = fidelity_profile(world, root)
    ref = sdk.open_dataset(root, profile).episodes[0]
    with pytest.raises(EvidenceUnavailable, match="does not match"):
        jq._fidelity_evaluation(SimpleNamespace(ref=ref), profile)


def test_native_episode_without_calibration_is_unavailable(world, named, embodiments, tmp_path):
    """A native reference lacking its calibration files is missing evidence, not an identity guess."""
    root, _ = named
    session, episode = world
    lonely = tmp_path / "lonely"
    shutil.copytree(episode, lonely / episode.name)
    profile = fidelity_profile(
        world, root, reference={"native_episode": str(lonely / episode.name), "time_offset_s": OFFSET}
    )
    out = score(root, WRIST, profile)
    assert out["status"] == "unavailable"


def test_native_episode_path_that_does_not_exist_is_unavailable(world, named, embodiments, tmp_path):
    """A reference that cannot be opened is unavailable."""
    root, _ = named
    ref = {"native_episode": str(tmp_path / "nope"), "time_offset_s": OFFSET}
    out = score(root, WRIST, fidelity_profile(world, root, reference=ref))
    assert out["status"] == "unavailable"


# ---- 4. camera provenance ----------------------------------------------------------------------------


def test_artifact_provenance_carries_camera(world, clean_art):
    """The extrinsics identity and the unverified video alignment are in the artifact provenance."""
    session, _ = world
    cam = clean_art.provenance["camera"]
    ext = cam["extrinsics"]
    assert ext["file"] == "head_camera_extrinsics.json" and ext["pose_source"] == "openxr"
    assert ext["sha256"] == clean_art.provenance["calibration"]["head_camera_extrinsics.json"]
    assert np.allclose(ext["T_headset_camera"], np.eye(4))
    assert cam["video_pose_alignment"].startswith("not verified")


def test_camera_provenance_is_strict_json(world):
    """Serializable with NaN refused."""
    _, episode = world
    json.dumps(camera_provenance(read_take(episode)), allow_nan=False)


def test_changing_extrinsics_changes_digest_and_cache_key(tmp_path):
    """Editing the extrinsics in place changes the recorded hash and invalidates the artifact cache."""
    from data_quality_toolkit.sdk.conversion import artifact as art_mod

    session = tmp_path / "s"
    episode = jw.write_world(session)
    settings = jw.joint_settings(session)
    before = build_artifacts(episode, session / "robot.yaml")
    digests_before = art_mod._calibration_digests(episode)
    path = session / "head_camera_extrinsics.json"
    data = json.loads(path.read_text())
    data["T_headset_camera"][0][3] = 0.05
    path.write_text(json.dumps(data))
    after = build_artifacts(episode, session / "robot.yaml")
    b, a = before.provenance["camera"]["extrinsics"], after.provenance["camera"]["extrinsics"]
    assert a["sha256"] != b["sha256"] and a["T_headset_camera"][0][3] == 0.05
    assert art_mod._calibration_digests(episode) != digests_before
    assert settings["robot_profile"]


# ---- 5. target source and historical fidelity -------------------------------------------------------


def fidelity_evidence(world, root, **overrides) -> tuple[dict, dict]:
    """``(result, target_matching evidence)`` of wrist fidelity on ``root``."""
    out = score(root, WRIST, fidelity_profile(world, root, **overrides))
    return out, out["evidence"]["target_matching"]


def edited_copy(root, tmp_path, name, edit) -> Path:
    """A copy of ``root`` under ``tmp_path`` whose conversion manifest was passed through ``edit``."""
    copied = tmp_path / name
    shutil.copytree(root, copied)
    manifest = json.loads((copied / MANIFEST_PATH).read_text())
    edit(manifest)
    (copied / MANIFEST_PATH).write_text(json.dumps(manifest))
    return copied


def test_end_to_end_native_world_to_fidelity_with_target_source(world, tmp_path, embodiments):
    """Native episode to named export to fidelity: targets are reconstructed, the stored ones are not used."""
    session, episode = world
    art = build_artifacts(episode, session / "robot.yaml")
    root = tmp_path / "e2e"
    write_named_dataset(art, EMB, root, RECIPE)
    manifest = json.loads((root / MANIFEST_PATH).read_text())
    assert manifest["targets"]["source"] == "same_run_stored"
    out, tm = fidelity_evidence(world, root)
    assert out["status"] == "completed" and out["level"] == 2
    assert tm["target_source"]["kind"] == "reconstructed_from_native"
    assert tm["target_source"]["converter_version"] == art.provenance["converter_version"]
    assert tm["target_source"]["model_digest"] == art.robot.digest
    hist = tm["historical_fidelity"]
    assert hist["established"] is False and "reconstruction" in hist["reason"], hist
    agreement = hist["metadata_agreement"]
    assert agreement["robot_model"] and agreement["wrist_calibration"] and agreement["export_recipe_offset_rows"]
    assert agreement["source_episode_identity"] == "not recorded in the export"
    assert "same_run_stored" not in json.dumps(out["evidence"])
    json.dumps(out["evidence"], allow_nan=False)


def agreement_of(world, root, **overrides):
    """Fidelity is still scored; historical fidelity is never established from metadata alone."""
    out, tm = fidelity_evidence(world, root, **overrides)
    assert out["status"] == "completed" and out["metrics"]["peak_position_mm"] is not None, out
    hist = tm["historical_fidelity"]
    assert hist["established"] is False and "reconstruction" in hist["reason"], hist
    assert tm["target_source"]["kind"] == "reconstructed_from_native"
    return hist["metadata_agreement"]


def test_no_conversion_record_is_reported(world, named, embodiments, tmp_path):
    root, _ = named
    copied = tmp_path / "bare"
    shutil.copytree(root, copied)
    (copied / MANIFEST_PATH).unlink()
    assert agreement_of(world, copied) == "no conversion record in the export"


def test_unreadable_record_is_no_record(world, named, embodiments, tmp_path):
    root, _ = named
    copied = edited_copy(root, tmp_path, "junk", lambda m: None)
    (copied / MANIFEST_PATH).write_text("not json")
    assert agreement_of(world, copied) == "no conversion record in the export"


def test_other_robot_digest_disagrees(world, named, embodiments, tmp_path):
    root, _ = named
    copied = edited_copy(root, tmp_path, "digest", lambda m: m["provenance"].update(robot_digest="0" * 12))
    assert agreement_of(world, copied)["robot_model"] is False


def test_changed_wrist_calibration_disagrees(world, named, embodiments, tmp_path):
    root, _ = named

    def edit(m):
        calibration = m["provenance"]["calibration"]
        calibration[next(iter(calibration))] = "f" * 64

    assert agreement_of(world, edited_copy(root, tmp_path, "calib", edit))["wrist_calibration"] is False


def test_other_recipe_offset_disagrees(world, named, embodiments, tmp_path):
    root, _ = named
    other = {"id": "x", "action_offset_rows": 2, "terminal": "hold"}
    agreement = agreement_of(world, root, export_recipe=other)
    assert agreement["export_recipe_offset_rows"] is False and agreement["export_recipe_id"] is False


def test_matching_metadata_with_other_recipe_id_and_converter_version_is_not_historical(
    world, named, embodiments, tmp_path
):
    """Model, calibration and row offset agree, yet a different recipe id and converter version and no source
    episode identity leave the result a reconstruction, with each limit stated."""
    root, _ = named
    copied = edited_copy(root, tmp_path, "limits", lambda m: m["provenance"].update(converter_version="0"))
    other = {"id": "another_recipe", "action_offset_rows": RECIPE.action_offset_rows, "terminal": "hold"}
    agreement = agreement_of(world, copied, export_recipe=other)
    assert agreement["robot_model"] and agreement["wrist_calibration"] and agreement["export_recipe_offset_rows"]
    assert agreement["export_recipe_id"] is False and agreement["converter_version"] is False
    assert agreement["source_episode_identity"] == "not recorded in the export"


# ---- 6. robot camera alignment -----------------------------------------------------------------------


def test_artifact_camera_records_robot_alignment(world, clean_art):
    """The robot profile's identity, digest and camera matrix are recorded, unverified."""
    from data_quality_toolkit.sdk.conversion.robot import load_robot_profile

    session, _ = world
    robot = load_robot_profile(session / "robot.yaml")
    align = clean_art.provenance["camera"]["robot_camera_alignment"]
    assert robot.profile_id in align["source"]
    assert align["profile_digest"] == clean_art.robot.digest == robot.digest
    np.testing.assert_allclose(align["base_from_camera"], robot.base_from_camera)
    assert align["verified"] is False
    json.dumps(clean_art.provenance["camera"], allow_nan=False)


def test_camera_provenance_without_robot_says_not_recorded(world):
    """No robot profile means no alignment is claimed."""
    _, episode = world
    cam = camera_provenance(read_take(episode))
    align = cam["robot_camera_alignment"]
    assert align["source"].startswith("not recorded") and align["verified"] is False
    assert "base_from_camera" not in align and "profile_digest" not in align
    json.dumps(cam, allow_nan=False)


def test_matched_evidence_includes_robot_camera_alignment(world, named, embodiments):
    """Fidelity evidence carries the same alignment block as the artifacts, strict-JSON safe."""
    root, art = named
    out, tm = fidelity_evidence(world, root)
    align = tm["camera"]["robot_camera_alignment"]
    assert align == art.provenance["camera"]["robot_camera_alignment"]
    assert align["verified"] is False and align["profile_digest"] == art.robot.digest
    json.dumps(tm, allow_nan=False)


def test_recorded_conversion_recipe_is_provenance_not_agreement(world, named, embodiments):
    root, _ = named
    out, tm = fidelity_evidence(world, root)
    hist = tm["historical_fidelity"]
    assert "conversion_recipe_id" not in hist["metadata_agreement"]
    assert hist["recorded_provenance"]["agreement"] == "unknown" and out["status"] == "completed"


@pytest.mark.parametrize("record", ["[]", "null", '{"provenance": [], "export_recipe": null}'])
def test_malformed_record_members_do_not_crash_the_reconstruction(world, named, embodiments, tmp_path, record):
    root, _ = named
    copied = edited_copy(root, tmp_path, "malformed", lambda m: None)
    (copied / MANIFEST_PATH).write_text(record)
    out, tm = fidelity_evidence(world, copied)
    assert out["status"] == "completed" and tm["historical_fidelity"]["established"] is False
