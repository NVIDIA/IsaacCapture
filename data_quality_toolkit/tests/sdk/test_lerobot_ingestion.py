# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Delivered LeRobot v2.1 episodes: discovery, name-based resolution, diagnostics and the joint quality path."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.conversion.diagnostics import ExportRecipe, diagnose_alignment, diagnose_encoding
from data_quality_toolkit.sdk.conversion.lerobot import DUAL_ARM_HAND_NECK_V1 as EMB
from data_quality_toolkit.sdk.conversion.lerobot import Delivered, read_delivered, video_identities
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.criteria import joint_quality as jq
from data_quality_toolkit.sdk.dataset import evaluate_criterion
from data_quality_toolkit.sdk.errors import EvidenceUnavailable
from data_quality_toolkit.sdk.readers.lerobot import LeRobotReader

NAMES = [*EMB.joint_names(), *EMB.neck_joints]
N = 60
BUDGET = {"velocity_rad_s": 6.0, "acceleration_rad_s2": 60.0}
WRIST, HAND = "wrist_pose_fidelity", "hand_articulation_fidelity"
SMOOTH, FEAS = "command_smoothness", "joint_feasibility"
UNAVAILABLE_MEMBERS = [WRIST, HAND, FEAS]
CAMERAS = ("observation.images.head_left", "observation.images.head_right")


def smooth_state(n: int = N) -> np.ndarray:
    """Slow sinusoids per channel, (n, 61), in rad."""
    t = np.arange(n)[:, None] / 30.0
    return (0.2 * np.sin(2 * np.pi * 0.5 * t + np.arange(61) * 0.1)).astype(np.float32)


def next_state(state: np.ndarray, shift: int = 1) -> np.ndarray:
    """Action rows equal to the state ``shift`` rows later, holding the last state."""
    idx = np.minimum(np.arange(state.shape[0]) + shift, state.shape[0] - 1)
    return state[idx].copy()


def make_dataset(
    root: Path,
    *,
    state: np.ndarray | None = None,
    action: np.ndarray | None = None,
    names: list[str] | None = None,
    times: np.ndarray | None = None,
    task: str = "stack the cups",
) -> Path:
    """Write a single-episode LeRobot v2.1 dataset under ``root`` and return it."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    state = smooth_state() if state is None else state.astype(np.float32)
    action = next_state(state) if action is None else action.astype(np.float32)
    n = state.shape[0]
    times = np.arange(n) / 30.0 if times is None else times
    names = NAMES if names is None else names
    (root / "meta").mkdir(parents=True)
    feature = {"dtype": "float32", "shape": [len(names)], "names": names}
    info = {
        "codebase_version": "v2.1",
        "fps": 30,
        "robot_type": "dual_arm_hand_neck",
        "total_episodes": 1,
        "total_frames": n,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {"observation.state": feature, "action": feature},
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task}) + "\n")

    def packed(a: np.ndarray):
        """A fixed-size float32 list column."""
        return pa.FixedSizeListArray.from_arrays(pa.array(a.ravel(), pa.float32()), a.shape[1])

    table = pa.table(
        {
            "timestamp": pa.array(np.asarray(times), pa.float32()),
            "frame_index": pa.array(np.arange(n), pa.int64()),
            "episode_index": pa.array(np.zeros(n), pa.int64()),
            "index": pa.array(np.arange(n), pa.int64()),
            "task_index": pa.array(np.zeros(n), pa.int64()),
            "observation.state": packed(state),
            "action": packed(action),
        }
    )
    data = root / "data" / "chunk-000"
    data.mkdir(parents=True)
    pq.write_table(table, data / "episode_000000.parquet")
    for cam in CAMERAS:
        video = root / "videos" / "chunk-000" / cam
        video.mkdir(parents=True)
        (video / "episode_000000.mp4").write_bytes(b"fake-mp4-" + cam.encode())
    return root


def gate_profile(**extra) -> sdk.Profile:
    """A profile declaring the motion budget and leaving the unavailable members advisory."""
    settings = {"optional_members": UNAVAILABLE_MEMBERS, "motion_budget": BUDGET, **extra}
    return sdk.Profile(profile_id="t/v1", joint_quality=settings)


def member(root: Path, criterion: str, profile: sdk.Profile | None = None) -> dict:
    """One criterion's result on the delivered episode at ``root``."""
    profile = profile or gate_profile()
    ref = sdk.open_dataset(root, profile).episodes[0]
    return evaluate_criterion(*CRITERIA[criterion], ref, profile)


def run_gate(root: Path, profile: sdk.Profile) -> dict:
    """The joint_quality gate result on the delivered episode."""
    dataset = sdk.open_dataset(root, profile)
    return asyncio.run(dataset.get_gate("joint_quality").run(episode_id=dataset.episodes[0].episode_id))


@pytest.fixture
def ds(tmp_path) -> Path:
    """A default synthetic delivered dataset."""
    return make_dataset(tmp_path / "ds")


# ---- 1. discovery ----------------------------------------------------------------------------------


def test_discovery_registers_a_lerobot_episode(ds):
    """open_dataset finds one episode read by the lerobot reader."""
    dataset = sdk.open_dataset(ds, gate_profile())
    assert len(dataset.episodes) == 1 and dataset.episodes[0].reader == "lerobot"


def test_native_episode_stays_native(episode_factory, root):
    """A native episode directory keeps the native reader."""
    episode_factory("native_ep", {"a/x": np.arange(10.0)})
    episodes = sdk.open_dataset(root).episodes
    assert [e.reader for e in episodes] == ["native"]


def test_reader_exposes_action_row_timestamps(ds):
    """LeRobotReader.open gives an ``action`` stream of the row timestamps."""
    ref = sdk.open_dataset(ds, gate_profile()).episodes[0]
    reader = LeRobotReader()
    assert reader.id == "lerobot"
    data = reader.open(ref)
    assert set(data.timestamps) == {"action"}
    np.testing.assert_allclose(data.timestamps["action"], np.arange(N) / 30.0, atol=1e-6)


# ---- 2. name-based resolution ----------------------------------------------------------------------


def test_commands_resolve_by_name_not_position(tmp_path):
    """Shuffling names and columns together changes nothing; shuffling only the names does."""
    state = smooth_state()
    action = next_state(state) + np.linspace(0, 1, 61, dtype=np.float32)  # distinct per column
    base = read_delivered(make_dataset(tmp_path / "a", state=state, action=action)).commands(EMB)
    perm = np.random.default_rng(1).permutation(61)
    same = make_dataset(
        tmp_path / "b", state=state[:, perm], action=action[:, perm], names=[NAMES[i] for i in perm]
    )
    np.testing.assert_array_equal(read_delivered(same).commands(EMB).angles, base.angles)
    wrong = make_dataset(tmp_path / "c", state=state, action=action, names=[NAMES[i] for i in perm])
    assert not np.array_equal(read_delivered(wrong).commands(EMB).angles, base.angles)


# ---- 3. channels -----------------------------------------------------------------------------------


def test_every_channel_is_retained_and_neck_is_not_scored(ds):
    """61 state and action channels are kept; 58 are scored and the 3 neck channels are retained."""
    delivered = read_delivered(ds)
    assert delivered.state.shape == (N, 61) and delivered.action.shape == (N, 61)
    report = delivered.channel_report(EMB)
    for feature in ("observation.state", "action"):
        assert report[feature]["channels"] == 61 and report[feature]["scored"] == 58
        assert report[feature]["neck"] == list(EMB.neck_joints) and report[feature]["other"] == []
    channels = member(ds, SMOOTH)["evidence"]["delivery"]["channels"]
    assert channels["action"]["neck"] == list(EMB.neck_joints) and channels["rows"] == N


# ---- 4. ambiguous and missing names ----------------------------------------------------------------


@pytest.mark.parametrize("defect", ["ambiguous", "missing"])
def test_unresolvable_name_makes_the_criterion_unavailable(tmp_path, defect):
    """A duplicated or absent joint name is unavailable with a reason naming it; the gate is Incomplete."""
    names = list(NAMES)
    names[3] = names[2] if defect == "ambiguous" else "not_a_joint"
    root = make_dataset(tmp_path / defect, names=names)
    out = member(root, SMOOTH)
    assert out["status"] == "unavailable"
    reason = out["diagnostic"]["reason"]
    assert defect in reason and (names[2] if defect == "ambiguous" else NAMES[3]) in reason
    result = run_gate(root, gate_profile())
    assert result["verdict"] == "Incomplete" and result["composite_score"] is None


# ---- 5. smoothness ---------------------------------------------------------------------------------


def test_smoothness_needs_a_declared_budget(ds):
    """Without motion_budget the criterion is unavailable and says what to declare."""
    out = member(ds, SMOOTH, sdk.Profile(profile_id="t/v1", joint_quality={}))
    assert out["status"] == "unavailable" and "motion_budget" in out["diagnostic"]["reason"]


def test_smooth_trajectory_scores_full(ds):
    """A slow trajectory under a declared budget is completed at 1.0, level 2."""
    out = member(ds, SMOOTH)
    assert out["status"] == "completed" and out["score"] == pytest.approx(1.0) and out["level"] == 2
    assert out["evidence"]["excursions"] == []


def test_alternating_joint_produces_named_excursions(tmp_path):
    """One joint alternating 0.5 rad each row names the joint, side, interval and kind and lowers the score."""
    state = smooth_state()
    column = NAMES.index("Joint3_L")
    state[:, column] = 0.5 * (np.arange(N) % 2)
    out = member(make_dataset(tmp_path / "alt", state=state), SMOOTH)
    assert out["status"] == "completed" and out["score"] < 1.0
    excursions = out["evidence"]["excursions"]
    assert excursions and {e["joint"] for e in excursions} == {"Joint3_L"}
    assert {e["side"] for e in excursions} == {"left"} and {e["kind"] for e in excursions} <= {
        "velocity",
        "acceleration",
    }
    first = excursions[0]
    assert len(first["interval"]) == 2 and first["value"] > first["limit"]
    assert out["evidence"]["fastest_joint"] == {"left": "Joint3_L"}


def test_velocity_uses_the_row_timestamps(tmp_path):
    """On non-uniform timestamps, an interval's velocity is delta over that interval's dt."""
    n = 6
    times = np.array([0, 0.03125, 0.0625, 0.125, 0.15625, 0.1875])  # float32-exact
    action = np.zeros((n, 61), np.float32)
    action[:, NAMES.index("Joint1_R")] = np.array([0, 0.1, 0.1, 0.3, 0.3, 0.3])
    delivered = read_delivered(make_dataset(tmp_path / "t", state=np.zeros((n, 61)), action=action, times=times))
    ev = jq.Evaluation(EMB, delivered.commands(EMB), None, None, None)
    col = ev.commands.names.index("Joint1_R")
    assert ev.velocity[3, col] == pytest.approx(0.0)
    assert ev.velocity[2, col] == pytest.approx(0.2 / 0.0625)
    assert ev.velocity[0, col] == pytest.approx(0.1 / 0.03125)


# ---- 6. feasibility --------------------------------------------------------------------------------


class StubModel:
    """A robot model with explicit joint names and symmetric limits."""

    profile_id, digest = "stub", "stub-digest"

    def __init__(self, names, bound=1.0):
        """Names and the +/- limit applied to each."""
        self._names, self._bound = list(names), bound

    def joint_names(self):
        """The model's joint names."""
        return self._names

    def limits(self):
        """Limits by joint name."""
        return {n: (-self._bound, self._bound) for n in self._names}


def with_model(monkeypatch, model):
    """Patch the robot profile loader and return the settings that select it."""
    monkeypatch.setattr(jq, "load_robot_profile", lambda *_: model)
    return {"robot_profile": "stub"}


def test_feasibility_without_a_model_is_unavailable(ds):
    """No robot model means unknown limits."""
    out = member(ds, FEAS)
    assert out["status"] == "unavailable" and "no robot model" in out["diagnostic"]["reason"]


def test_feasibility_with_non_matching_model_is_unavailable(ds, monkeypatch):
    """A model whose names do not match the 58 channels cannot grade them; the count is named."""
    extra = with_model(monkeypatch, StubModel(["x", "y"]))
    out = member(ds, FEAS, gate_profile(**extra))
    assert out["status"] == "unavailable" and "58" in out["diagnostic"]["reason"]


def test_feasibility_with_non_radian_unit_is_unavailable(ds, monkeypatch):
    """An embodiment declaring degrees cannot use radian model limits."""
    deg = dataclasses.replace(EMB, angle_unit="deg")
    monkeypatch.setattr(jq, "EMBODIMENTS", {EMB.id: deg})
    extra = with_model(monkeypatch, StubModel(EMB.joint_names()))
    out = member(ds, FEAS, gate_profile(**extra))
    assert out["status"] == "unavailable" and "'deg'" in out["diagnostic"]["reason"]


def test_feasibility_counts_out_of_range_rows(tmp_path, monkeypatch):
    """Matching limits: clean data scores 1.0; an out-of-range angle lowers the score and is counted."""
    extra = with_model(monkeypatch, StubModel(EMB.joint_names()))
    clean = member(make_dataset(tmp_path / "ok"), FEAS, gate_profile(**extra))
    assert clean["status"] == "completed" and clean["score"] == pytest.approx(1.0)
    assert clean["metrics"]["held_rows"] == 0 and isinstance(clean["evidence"]["holds"], str)
    state = smooth_state()
    action = next_state(state)
    action[10:15, EMB.joint_names().index("Joint2_L")] = 2.0
    bad = member(make_dataset(tmp_path / "bad", state=state, action=action), FEAS, gate_profile(**extra))
    assert bad["status"] == "completed" and bad["score"] < 1.0
    assert bad["metrics"]["out_of_range_rows"] == 5 and bad["metrics"]["held_rows"] == 0


# ---- 7. fidelity -----------------------------------------------------------------------------------


@pytest.mark.parametrize("criterion", [WRIST, HAND])
def test_fidelity_is_unavailable_without_targets(ds, criterion):
    """Delivered commands carry no targets, and none are reconstructed from them."""
    out = member(ds, criterion)
    assert out["status"] == "unavailable" and "not reconstructed from the commands" in out["diagnostic"]["reason"]


# ---- 8. alignment ----------------------------------------------------------------------------------


def test_default_export_aligns_to_next_state_with_terminal_hold(ds):
    """Next-state actions with a held last row are observed at offset 1 and graded against a matching recipe."""
    delivered = read_delivered(ds)
    out = diagnose_alignment(delivered)
    assert out["observed_offset_rows"] == 1 and out["offsets"]["1"] == {"pairs": N - 1, "matched": N - 1}
    assert out["terminal_action_equals_last_state"] is True and out["grading"].startswith("ungraded")
    graded = diagnose_alignment(delivered, ExportRecipe("r", 1, "hold"))["grading"]
    assert graded["matches"] and graded["offset_matches"] and graded["terminal_matches"]


def test_two_row_shift_is_observed_and_fails_an_offset_one_recipe(tmp_path):
    """Actions two rows ahead are observed as offset 2 and do not match a recipe of 1."""
    state = smooth_state()
    delivered = read_delivered(make_dataset(tmp_path / "s2", state=state, action=next_state(state, 2)))
    out = diagnose_alignment(delivered, ExportRecipe("r", 1))
    assert out["observed_offset_rows"] == 2 and out["grading"]["offset_matches"] is False
    assert out["grading"]["matches"] is False
    assert diagnose_alignment(delivered, ExportRecipe("r", 2))["grading"]["matches"] is True


def test_broken_terminal_row_is_reported(tmp_path):
    """A last action that differs from the last state fails the terminal check only."""
    state = smooth_state()
    action = next_state(state)
    action[-1] += 0.5
    out = diagnose_alignment(
        read_delivered(make_dataset(tmp_path / "t", state=state, action=action)), ExportRecipe("r", 1, "hold")
    )
    assert out["terminal_action_equals_last_state"] is False
    assert out["grading"]["terminal_matches"] is False and out["grading"]["matches"] is False


def test_alignment_is_in_evidence_and_never_changes_the_score(tmp_path):
    """The diagnostic appears under evidence.delivery.alignment; the score is the same with or without a recipe."""
    root = make_dataset(tmp_path / "e")
    plain = member(root, SMOOTH)
    graded = member(root, SMOOTH, gate_profile(export_recipe={"id": "r", "action_offset_rows": 2}))
    assert plain["evidence"]["delivery"]["alignment"]["grading"].startswith("ungraded")
    assert graded["evidence"]["delivery"]["alignment"]["grading"]["matches"] is False
    assert plain["score"] == graded["score"] and plain["level"] == graded["level"]


# ---- 9. encoding -----------------------------------------------------------------------------------


def expected_of(delivered) -> dict[str, np.ndarray]:
    """The named values before packing, taken from the stored action by name."""
    return {n: delivered.action[:, i].astype(np.float64) for i, n in enumerate(delivered.names["action"])}


def swapped(tmp_path, a="Joint1_L", b="Joint2_L"):
    """``(delivered, expected)`` where two stored columns were swapped but the names kept."""
    base = make_dataset(tmp_path / "base", action=next_state(smooth_state()) + np.arange(61, dtype=np.float32))
    expected = expected_of(read_delivered(base))
    action = read_delivered(base).action.copy()
    i, j = NAMES.index(a), NAMES.index(b)
    action[:, [i, j]] = action[:, [j, i]]
    return read_delivered(make_dataset(tmp_path / "swap", action=action)), expected


def test_encoding_round_trip_matches(ds):
    """Named columns equal to the expected values match as a round trip."""
    delivered = read_delivered(ds)
    out = diagnose_encoding(delivered, EMB, expected_of(delivered))
    assert out["kind"] == "round_trip" and out["matches"] and out["mismatched"] == {} and out["unresolved"] == []


def test_encoding_swap_is_reported_for_each_joint(tmp_path):
    """Two swapped columns are both mismatched and each names the other as what it carries."""
    delivered, expected = swapped(tmp_path)
    out = diagnose_encoding(delivered, EMB, expected)
    assert not out["matches"] and set(out["mismatched"]) == {"Joint1_L", "Joint2_L"}
    assert {(s["published_as"], s["carries"]) for s in out["swaps"]} == {
        ("Joint1_L", "Joint2_L"),
        ("Joint2_L", "Joint1_L"),
    }


def test_encoding_with_loader_contract_is_independent(ds):
    """A name-to-index contract makes a match an independent verification; a wrong contract mismatches."""
    delivered = read_delivered(ds)
    expected = expected_of(delivered)
    contract = {n: i for i, n in enumerate(NAMES)}
    out = diagnose_encoding(delivered, EMB, expected, loader_contract=contract)
    assert out["kind"] == "independent_contract" and out["matches"]
    wrong = {**contract, "Joint1_L": contract["Joint2_L"], "Joint2_L": contract["Joint1_L"]}
    assert not diagnose_encoding(delivered, EMB, expected, loader_contract=wrong)["matches"]


def test_encoding_lists_unresolved_names(tmp_path):
    """Names that do not resolve are listed and prevent a match, with or without a contract."""
    names = list(NAMES)
    names[5] = "bogus"
    delivered = read_delivered(make_dataset(tmp_path / "u", names=names))
    expected = expected_of(delivered)
    out = diagnose_encoding(delivered, EMB, expected)
    assert out["unresolved"] == [NAMES[5]] and not out["matches"]
    contract = {n: i for i, n in enumerate(NAMES) if n != "Joint4_R"}
    out = diagnose_encoding(read_delivered(make_dataset(tmp_path / "v")), EMB, expected, contract)
    assert out["unresolved"] == ["Joint4_R"] and not out["matches"]


def named_delivered(state_names, action_names, state, action) -> Delivered:
    """An in-memory delivered episode (no files) with the given per-feature names and matrices."""
    n = state.shape[0]
    names = {"observation.state": tuple(state_names), "action": tuple(action_names)}
    return Delivered(Path("."), 30.0, None, names, np.arange(n) / 30.0, np.arange(n), state, action)


def reordered(seed_a: int, seed_s: int, action_shift: int = 1):
    """Canonical-order state and next-state action, then each feature independently permuted by name."""
    base = smooth_state()
    pa, ps = (np.random.default_rng(s).permutation(len(NAMES)) for s in (seed_a, seed_s))
    action = next_state(base, action_shift)
    return (
        [NAMES[i] for i in ps],
        [NAMES[i] for i in pa],
        base[:, ps],
        action[:, pa],
    )


def test_alignment_pairs_channels_by_name_across_reordered_features():
    """Independently reordered feature names still give offset 1 with a held terminal row."""
    state_names, action_names, state, action = reordered(1, 2)
    assert state_names != action_names
    delivered = named_delivered(state_names, action_names, state, action)
    out = diagnose_alignment(delivered, ExportRecipe("r", 1, "hold"))
    assert out["observed_offset_rows"] == 1 and out["terminal_action_equals_last_state"] is True
    assert out["channels_compared"] == len(NAMES) and out["partial"] is False
    assert out["grading"]["matches"] is True


def test_alignment_pairing_by_position_would_have_failed():
    """Guard: the same matrices paired by column position do not show the offset."""
    _, _, state, action = reordered(1, 2)
    same_names = named_delivered(NAMES, NAMES, state, action)
    assert diagnose_alignment(same_names)["observed_offset_rows"] != 1


def test_alignment_name_missing_from_one_feature_is_partial_and_not_a_match():
    """A name present in only one feature is listed in left_out, and a recipe cannot fully match."""
    state_names, action_names, state, action = reordered(3, 4)
    gone = state_names[0]
    state_names[0] = "stray_state_channel"
    out = diagnose_alignment(
        named_delivered(state_names, action_names, state, action), ExportRecipe("r", 1, "hold")
    )
    assert out["partial"] is True and out["channels_compared"] == len(NAMES) - 1
    assert {gone, "stray_state_channel"} <= set(out["left_out"]["only_in_one_feature"])
    assert out["observed_offset_rows"] == 1 and out["grading"]["matches"] is False


def test_alignment_duplicate_name_is_left_out_as_ambiguous():
    """A name appearing twice in one feature is ambiguous: excluded from the pairing and partial."""
    state_names, action_names, state, action = reordered(5, 6)
    dup, lost = state_names[0], state_names[1]
    state_names[1] = dup
    out = diagnose_alignment(
        named_delivered(state_names, action_names, state, action), ExportRecipe("r", 1, "hold")
    )
    assert dup in out["left_out"]["ambiguous"] and out["partial"] is True
    assert lost in out["left_out"]["only_in_one_feature"]
    assert out["grading"]["matches"] is False


def test_alignment_with_no_common_channel_observes_nothing_without_crashing():
    """Disjoint feature names give no observed offset, no comparisons and an ungradable recipe."""
    base = smooth_state()
    delivered = named_delivered([f"s{i}" for i in range(61)], [f"a{i}" for i in range(61)], base, next_state(base))
    out = diagnose_alignment(delivered)
    assert out["observed_offset_rows"] is None and out["offsets"] == {} and out["channels_compared"] == 0
    assert out["partial"] is True and out["terminal_action_equals_last_state"] is False
    graded = diagnose_alignment(delivered, ExportRecipe("r", 1, "hold"))["grading"]
    assert graded["matches"] is False and graded["offset_matches"] is False


def encoding_delivered(n: int = 20) -> Delivered:
    """An in-memory delivered episode whose action columns are distinct ramps, named in canonical order."""
    action = (np.arange(n)[:, None] * 0.01 + np.arange(61)[None, :]).astype(np.float32)
    return named_delivered(NAMES, NAMES, np.zeros_like(action), action)


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda r: np.where(np.arange(r) == 3, np.nan, 1.0), id="nan"),
        pytest.param(lambda r: np.where(np.arange(r) == 3, np.inf, 1.0), id="inf"),
        pytest.param(lambda r: np.array([1.0]), id="one-row-broadcast"),
        pytest.param(lambda r: np.float64(1.0), id="scalar"),
        pytest.param(lambda r: np.ones(r + 1), id="too-long"),
        pytest.param(lambda r: np.ones(r - 1), id="too-short"),
    ],
)
def test_encoding_unusable_reference_is_unavailable(bad):
    """A non-finite, scalar, broadcast or wrong-length reference is rejected, not silently compared."""
    delivered = encoding_delivered()
    expected = expected_of(delivered)
    expected["Joint3_R"] = bad(delivered.action.shape[0])
    with pytest.raises(EvidenceUnavailable, match="Joint3_R"):
        diagnose_encoding(delivered, EMB, expected)


def test_encoding_reference_missing_joints_is_partial_not_a_match():
    """Clean agreement on only some joints is partial and never matches."""
    delivered = encoding_delivered()
    expected = expected_of(delivered)
    del expected["Joint1_L"]
    out = diagnose_encoding(delivered, EMB, expected)
    assert out["matches"] is False and out["partial"] is True and out["mismatched"] == {}
    assert out["not_in_reference"] == ["Joint1_L"] and out["compared"] == len(EMB.joint_names()) - 1


def test_encoding_full_clean_match_is_not_partial():
    delivered = encoding_delivered()
    out = diagnose_encoding(delivered, EMB, expected_of(delivered))
    assert out["matches"] is True and out["partial"] is False and out["not_in_reference"] == []


def test_encoding_nan_in_delivered_column_is_a_non_finite_mismatch():
    """A NaN in the published column is reported as null and named, never a pass; strict JSON."""
    delivered = encoding_delivered()
    expected = expected_of(delivered)
    delivered.action[4, NAMES.index("Joint2_R")] = np.nan
    out = diagnose_encoding(delivered, EMB, expected)
    assert out["mismatched"] == {"Joint2_R": None} and out["non_finite_published"] == ["Joint2_R"]
    assert out["matches"] is False
    json.dumps(out, allow_nan=False)
    assert out["partial"] is False


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        pytest.param(lambda c: c.update(Joint1_L=61), "outside", id="out-of-range"),
        pytest.param(lambda c: c.update(Joint1_L=-1), "outside", id="negative"),
        pytest.param(lambda c: c.update(Joint1_L=c["Joint2_L"]), "more than one", id="duplicate"),
        pytest.param(lambda c: c.update(Joint1_L=True), "integers", id="boolean"),
        pytest.param(lambda c: c.update(Joint1_L=1.5), "integers", id="float"),
        pytest.param(lambda c: c.update(Joint1_L="0"), "integers", id="string"),
    ],
)
def test_encoding_malformed_loader_contract_is_unavailable(edit, match):
    delivered = encoding_delivered()
    contract = {n: i for i, n in enumerate(NAMES)}
    edit(contract)
    with pytest.raises(EvidenceUnavailable, match=match):
        diagnose_encoding(delivered, EMB, expected_of(delivered), loader_contract=contract)


def test_encoding_contract_swap_and_kind_with_partial_reference():
    """Under a contract a swapped pair is reported, and the kind stays independent_contract."""
    delivered = encoding_delivered()
    expected = expected_of(delivered)
    contract = {n: i for i, n in enumerate(NAMES)}
    contract["Joint1_L"], contract["Joint2_L"] = contract["Joint2_L"], contract["Joint1_L"]
    out = diagnose_encoding(delivered, EMB, expected, loader_contract=contract)
    assert out["kind"] == "independent_contract" and not out["matches"]
    assert {(s["published_as"], s["carries"]) for s in out["swaps"]} == {
        ("Joint1_L", "Joint2_L"),
        ("Joint2_L", "Joint1_L"),
    }
    del expected["Joint5_R"]
    clean = {n: i for i, n in enumerate(NAMES)}
    out = diagnose_encoding(delivered, EMB, expected, loader_contract=clean)
    assert out["kind"] == "independent_contract" and out["partial"] and not out["matches"]


# ---- 9b. data_path ---------------------------------------------------------------------------------


def relocate(root: Path, template: str, relative: str | None = None) -> Path:
    """Move the episode file to ``relative`` and point info.data_path at ``template``."""
    if relative is not None:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(root / "data" / "chunk-000" / "episode_000000.parquet", target)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["data_path"] = template
    info_path.write_text(json.dumps(info))
    return root


@pytest.mark.parametrize(
    ("template", "relative"),
    [
        ("parquet/ep{episode_index:06d}.parquet", "parquet/ep000000.parquet"),
        (
            "shards/part-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "shards/part-000/episode_000000.parquet",
        ),
    ],
)
def test_non_default_data_path_is_discovered_and_read(tmp_path, template, relative):
    root = relocate(make_dataset(tmp_path / "np"), template, relative)
    out = member(root, SMOOTH)
    assert sdk.open_dataset(root, gate_profile()).episodes[0].reader == "lerobot"
    assert out["status"] == "completed"
    assert read_delivered(root).state.shape == (N, 61)


@pytest.mark.parametrize(
    ("template", "relative"),
    [
        pytest.param("ABSOLUTE", None, id="absolute"),
        pytest.param("../outside/ep{episode_index}.parquet", "../outside_ep0.parquet", id="parent-escape"),
        pytest.param("nowhere/ep{episode_index:06d}.parquet", None, id="matches-nothing"),
        pytest.param(None, None, id="template-missing"),
    ],
)
def test_unreadable_data_path_is_registered_and_reported_unavailable(tmp_path, template, relative):
    root = make_dataset(tmp_path / "bad")
    if template == "ABSOLUTE":
        template = str(root / "data" / "chunk-000" / "episode_000000.parquet")
    if template is None:
        info_path = root / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        del info["data_path"]
        info_path.write_text(json.dumps(info))
        (root / "data" / "chunk-000" / "episode_000000.parquet").unlink()
    else:
        relocate(root, template)
        if relative is not None:
            shutil.copy(root / "data" / "chunk-000" / "episode_000000.parquet", root / relative)
    assert sdk.open_dataset(root, gate_profile()).episodes[0].reader == "lerobot"
    with pytest.raises(EvidenceUnavailable, match="data_path"):
        read_delivered(root)
    out = member(root, SMOOTH)
    assert out["status"] == "unavailable" and "data_path" in out["diagnostic"]["reason"]


# ---- 10. provenance --------------------------------------------------------------------------------


def test_video_identities_and_task_are_carried(ds):
    """Evidence carries each video's size and SHA-256 and the task string."""
    delivery = member(ds, SMOOTH)["evidence"]["delivery"]
    assert set(delivery["videos"]) == set(CAMERAS) and delivery["task"] == "stack the cups"
    for cam in CAMERAS:
        path = ds / "videos" / "chunk-000" / cam / "episode_000000.mp4"
        assert delivery["videos"][cam] == {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }


def add_second_episode(root: Path) -> None:
    """Add episode_000001 beside episode_000000: the same data and videos with different bytes."""
    data = root / "data" / "chunk-000"
    shutil.copy(data / "episode_000000.parquet", data / "episode_000001.parquet")
    for cam in CAMERAS:
        folder = root / "videos" / "chunk-000" / cam
        (folder / "episode_000001.mp4").write_bytes(b"other-episode-" + cam.encode())


def test_multi_episode_root_is_unavailable_not_episode_zero(tmp_path):
    """Two data files are not one episode: the error names the count and no score comes from episode 0."""
    root = make_dataset(tmp_path / "two")
    add_second_episode(root)
    with pytest.raises(EvidenceUnavailable, match="2 episodes"):
        read_delivered(root)
    out = member(root, SMOOTH)
    assert out["status"] == "unavailable" and "2 episodes" in out["diagnostic"]["reason"]
    assert out.get("score") is None


def test_video_identities_hash_only_the_named_episode(tmp_path):
    """On a single-episode root, identities cover that episode's files; a second episode's are never mixed in."""
    root = make_dataset(tmp_path / "one")
    ids = video_identities(root, "episode_000000")
    assert set(ids) == set(CAMERAS)
    for cam in CAMERAS:
        data = (root / "videos" / "chunk-000" / cam / "episode_000000.mp4").read_bytes()
        assert ids[cam] == {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    add_second_episode(root)
    assert video_identities(root, "episode_000000") == ids
    assert video_identities(root, "episode_000001")[CAMERAS[0]]["sha256"] != ids[CAMERAS[0]]["sha256"]


# ---- native path unchanged -------------------------------------------------------------------------


def test_native_smoothness_has_no_delivery_evidence(monkeypatch, clean_art):
    """A converted native episode's smoothness evidence carries no ``delivery`` key."""
    data = SimpleNamespace(ref=SimpleNamespace(path="ep", revision="r"))
    profile = sdk.Profile(profile_id="t/v1", joint_quality={"robot_profile": "unused", "commands": "mapping"})
    monkeypatch.setattr(jq, "artifacts_for", lambda *_: clean_art)
    out = jq.compute_command_smoothness(data, profile)
    assert out["status"] == "completed" and "delivery" not in out["evidence"]


# ---- 11. real archive smoke ------------------------------------------------------------------------


@pytest.mark.skipif(not os.environ.get("DQT_DELIVERED_ARCHIVE"), reason="DQT_DELIVERED_ARCHIVE is not set")
def test_real_archive_smoke():
    """A delivered archive grades through the gate with the three unmeasurable members advisory."""
    pytest.importorskip("pyarrow")
    profile = gate_profile()
    dataset = sdk.open_dataset(os.environ["DQT_DELIVERED_ARCHIVE"], profile)
    assert dataset.episodes[0].reader == "lerobot"
    result = run_gate(Path(os.environ["DQT_DELIVERED_ARCHIVE"]), profile)
    smooth = result["members"][SMOOTH]
    assert smooth["status"] == "completed"
    delivery = smooth["evidence"]["delivery"]
    if "DQT_DELIVERED_ROWS" in os.environ:
        assert delivery["timing"]["rows"] == int(os.environ["DQT_DELIVERED_ROWS"])
    state = delivery["channels"]["observation.state"]
    assert (state["channels"], state["scored"], len(state["neck"])) == (61, 58, 3)


def test_unsupported_terminal_rule_is_rejected_not_graded():
    with pytest.raises(ValueError, match="terminal rule"):
        ExportRecipe("odd", 1, terminal="zero")
