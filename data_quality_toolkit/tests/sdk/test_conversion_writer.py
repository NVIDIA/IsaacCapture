# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Packing into the fixed state and action layouts, and writing the LeRobot v2.1 dataset."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.conversion import convert_episode_to_lerobot, writer
from data_quality_toolkit.sdk.conversion.evaluation import artifact_identity, read_published
from data_quality_toolkit.sdk.conversion.robot import (
    ACTION_SLICES,
    ACTION_WIDTH,
    STATE_SLICES,
    STATE_WIDTH,
)
from data_quality_toolkit.sdk.conversion.targets import pose_9d
from data_quality_toolkit.sdk.errors import UnevenCadenceError, ValidationError
from joint_world import SIDES


def covers(slices, width):
    """Whether half-open slices tile ``[0, width)`` without overlap or gap."""
    spans = sorted(slices.values())
    return (
        spans[0][0] == 0
        and spans[-1][1] == width
        and all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
    )


def test_slice_tables_tile_their_vectors():
    """State is 85 wide and action 76 wide, and each group follows the previous one."""
    assert (STATE_WIDTH, ACTION_WIDTH) == (85, 76)
    assert covers(STATE_SLICES, 85) and covers(ACTION_SLICES, 76)
    assert [
        b - a for a, b in (STATE_SLICES["left_arm"], STATE_SLICES["left_hand"], STATE_SLICES["left_wrist"])
    ] == [
        7,
        22,
        9,
    ]


def test_pack_shapes_and_contents(clean_art):
    """Every group lands in its slice: head pose, arm and hand angles, wrist 9-D targets."""
    state, action = writer.pack(clean_art)
    n = clean_art.angles.shape[0]
    assert state.shape == (n, 85) and action.shape == (n, 76)
    names = clean_art.robot.joint_names()
    assert state[:, slice(*STATE_SLICES["head_pose"])] == pytest.approx(
        np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0], (n, 1))
    )
    for side in SIDES:
        arm = clean_art.angles[:, [names.index(j) for j in clean_art.robot.arm_joints[side]]]
        hand = clean_art.angles[:, [names.index(j) for j in clean_art.robot.hand_joints[side]]]
        wrist = pose_9d(clean_art.targets.wrist[side])
        for table, out in ((STATE_SLICES, state), (ACTION_SLICES, action)):
            assert (out[:, slice(*table[f"{side}_arm"])] == arm).all()
            assert (out[:, slice(*table[f"{side}_hand"])] == hand).all()
            assert out[:, slice(*table[f"{side}_wrist"])] == pytest.approx(wrist)
    assert np.isfinite(state).all() and np.isfinite(action).all()


def test_pack_uses_the_recorded_joint_order(clean_art):
    """Changing one named joint changes exactly its column in the action vector."""
    names = clean_art.robot.joint_names()
    before = writer.pack(clean_art)[1]
    clean_art.angles[:, names.index("right_hand_4")] += 0.5
    delta = writer.pack(clean_art)[1] - before
    changed = np.flatnonzero(np.abs(delta).max(axis=0) > 0)
    assert changed.tolist() == [ACTION_SLICES["right_hand"][0] + 4]


def test_missing_pyarrow_is_unavailable_evidence(clean_art, tmp_path, monkeypatch):
    """Without pyarrow writing reports the missing extra and creates nothing."""
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(sdk.EvidenceUnavailable, match="pyarrow"):
        writer.write_dataset(clean_art, tmp_path / "out")
    assert not (tmp_path / "out").exists() and list(tmp_path.iterdir()) == []


# ---- parquet-backed -------------------------------------------------------------------------------


@pytest.fixture
def pq():
    """pyarrow.parquet, or skip."""
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as parquet

    return parquet


def test_v21_layout(clean_art, tmp_path, pq):
    """The dataset has the v2.1 files, widths, frame count, fps and a readable action table."""
    result = writer.write_dataset(clean_art, tmp_path / "out")
    root = result.dataset_root
    n = clean_art.angles.shape[0]
    assert result.frames == n and result.manifest_path.is_file() and result.diagnostics_path.is_file()
    for rel in (
        "data/chunk-000/episode_000000.parquet",
        "meta/info.json",
        "meta/episodes_stats.jsonl",
        "meta/modality.json",
        "meta/episodes.jsonl",
        "meta/tasks.jsonl",
        "meta/conversion_manifest.json",
        "meta/diagnostics.parquet",
    ):
        assert (root / rel).is_file(), rel
    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["total_frames"] == n and info["fps"] == 30
    assert info["chunks_size"] >= n
    stats = json.loads((root / "meta/episodes_stats.jsonl").read_text().splitlines()[0])
    assert stats["episode_index"] == 0 and set(stats["stats"]) == set(info["features"])
    assert len(stats["stats"]["action"]["mean"]) == 76 and stats["stats"]["action"]["count"] == [n]
    assert info["features"]["observation.state"]["shape"] == [85] and info["features"]["action"]["shape"] == [76]
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet")
    assert table.num_rows == n and len(table.column("observation.state")[0]) == 85
    published = read_published(root)
    t, actions = published.timestamp, published.action
    assert actions.shape == (n, 76) and t[0] == 0.0 and t[1] == pytest.approx(1 / 30, abs=1e-6)
    assert actions == pytest.approx(writer.pack(clean_art)[1], abs=1e-6)
    modality = json.loads((root / "meta/modality.json").read_text())
    assert modality["action"]["right_hand"] == {"start": 45, "end": 67} and len(modality["joint_names"]) == 58
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["conventions"]["hands_solved"] is False and manifest["frames"] == n
    diagnostics = pq.read_table(result.diagnostics_path)
    assert diagnostics.num_rows == n and "left_status" in diagnostics.column_names
    assert diagnostics.column("left_status")[0].as_py() == "solved"
    assert json.loads((root / "meta/episodes.jsonl").read_text().splitlines()[0])["length"] == n


def test_existing_output_is_preserved(clean_art, tmp_path, pq):
    """An existing output directory is never replaced, and no staging directory is left beside it."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    with pytest.raises(sdk.ValidationError, match="already exists"):
        writer.write_dataset(clean_art, out)
    assert (out / "keep.txt").read_text() == "mine" and [p.name for p in tmp_path.iterdir()] == ["out"]


def test_staging_is_removed_on_failure(clean_art, tmp_path, pq, monkeypatch):
    """A failure while writing removes the staging directory and publishes nothing."""
    calls = {"n": 0}
    real = pq.write_table

    def flaky(table, where, *args, **kwargs):
        """Fail the second table, after the staging directory holds a file."""
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk full")
        return real(table, where, *args, **kwargs)

    monkeypatch.setattr(pq, "write_table", flaky)
    with pytest.raises(RuntimeError, match="disk full"):
        writer.write_dataset(clean_art, tmp_path / "out")
    assert calls["n"] == 2 and list(tmp_path.iterdir()) == []


def test_convert_episode_to_lerobot_end_to_end(world, tmp_path, pq):
    """The public entry point converts a recorded episode and refuses to overwrite its output."""
    session, episode = world
    out = tmp_path / "lerobot"
    result = convert_episode_to_lerobot(episode, output_dir=out, robot_profile=session / "robot.yaml", fps=30)
    assert result.frames == 90 and (out / "meta/info.json").is_file()
    with pytest.raises(sdk.ValidationError, match="already exists"):
        convert_episode_to_lerobot(episode, output_dir=out, robot_profile=session / "robot.yaml")


def test_identity_follows_the_conversion_inputs_not_just_the_commands(clean_art):
    """Identical commands from different targets, status or provenance never share a published dataset."""
    import copy

    base = artifact_identity(clean_art)
    other = copy.deepcopy(clean_art)
    assert artifact_identity(other) == base
    other.status["left"][5] = "held"
    assert artifact_identity(other) != base
    shifted = copy.deepcopy(clean_art)
    shifted.targets.wrist["right"][:, 0, 3] += 0.01
    assert artifact_identity(shifted) != base
    recalibrated = copy.deepcopy(clean_art)
    recalibrated.provenance = {**clean_art.provenance, "calibration": {"x": "other"}}
    assert artifact_identity(recalibrated) != base
    keyed = copy.deepcopy(clean_art)
    keyed.identity = "conversion-input-key"
    assert artifact_identity(keyed) == "conversion-input-key"


def test_artifacts_for_keys_the_export_by_the_conversion_inputs(world):
    """A new episode revision or setting gives a different identity even when the commands are identical."""
    from data_quality_toolkit.sdk.conversion import artifact as artifact_module
    from joint_world import joint_settings

    session, episode = world
    settings = joint_settings(session)
    one = artifact_module.artifacts_for(episode, "rev1", settings)
    two = artifact_module.artifacts_for(episode, "rev2", settings)
    assert one.identity and two.identity and one.identity != two.identity
    assert artifact_identity(one) == one.identity


def test_concurrent_publisher_that_won_the_rename_is_tolerated(clean_art, tmp_path, pq, monkeypatch):
    """When another worker publishes first, the loser's rename error is ignored and the winner's rows are read."""
    settings = {"export_dir": str(tmp_path)}
    real = writer.write_dataset

    def racing(art, root, *args, **kwargs):
        real(art, root, *args, **kwargs)  # the "winner" publishes ...
        raise OSError("directory not empty")  # ... and this worker's rename fails

    monkeypatch.setattr(writer, "write_dataset", racing)
    evaluation = writer.published_evaluation(clean_art, settings)
    assert evaluation.commands.angles.shape[0] == clean_art.angles.shape[0]


def test_published_rows_that_do_not_match_the_episode_are_unavailable(clean_art, tmp_path, pq):
    """A reopened export whose timestamps differ from the artifact's rows is not scored."""
    settings = {"export_dir": str(tmp_path)}
    root = writer._export_root(clean_art, settings)
    writer.write_dataset(clean_art, root)
    path = root / "data/chunk-000/episode_000000.parquet"
    table = pq.read_table(path)
    shifted = table.set_column(
        table.schema.get_field_index("timestamp"), "timestamp", table.column("timestamp").cast("float64")
    )
    import pyarrow as pa

    bumped = pa.array(np.asarray(shifted.column("timestamp")) + 0.01, pa.float32())
    pq.write_table(table.set_column(table.schema.get_field_index("timestamp"), "timestamp", bumped), path)
    with pytest.raises(sdk.EvidenceUnavailable, match="do not match the episode's rows"):
        writer.published_evaluation(clean_art, settings)


def test_a_failed_publication_with_no_winner_still_raises(clean_art, tmp_path, pq, monkeypatch):
    """An OSError with no complete dataset behind it is a real failure."""

    def failing(art, root, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(writer, "write_dataset", failing)
    with pytest.raises(OSError, match="disk full"):
        writer.published_evaluation(clean_art, {"export_dir": str(tmp_path)})


def test_artifact_built_from_a_file_replaced_mid_build_is_refused(tmp_path, monkeypatch):
    """A calibration file swapped between keying and building is never stored under the old key."""
    from data_quality_toolkit.sdk.conversion import artifact as artifact_module
    from joint_world import joint_settings, write_calibration, write_world

    episode = write_world(tmp_path)
    cache_dir = tmp_path / "cache"
    settings = joint_settings(tmp_path, cache_dir=str(cache_dir))
    real_build = artifact_module.build_artifacts

    def swapping(*args, **kwargs):
        built = real_build(*args, **kwargs)
        write_calibration(tmp_path, translation=(0.0, 0.0, 0.05))  # replaced after the build read it
        return built

    monkeypatch.setattr(artifact_module, "build_artifacts", swapping)
    artifact_module._CACHE.clear()
    with pytest.raises(sdk.EvidenceUnavailable, match="changed during conversion"):
        artifact_module.artifacts_for(episode, "rev", settings)
    assert not list(cache_dir.glob("*.npz")) and not artifact_module._CACHE


def test_non_uniform_cadence_is_rejected_not_resampled(clean_art, tmp_path, pq):
    """A dropped frame against the declared rate raises a clear error and publishes nothing."""
    clean_art.targets.times[40:] += 1 / 30  # one missing frame
    with pytest.raises(sdk.ValidationError, match="not uniformly sampled"):
        writer.write_dataset(clean_art, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_uneven_cadence_is_a_validation_error_and_a_subclass_of_it(clean_art, tmp_path, pq):
    """The public writer keeps raising ValidationError; the refusal has its own narrower type."""
    clean_art.targets.times[40:] += 0.02
    with pytest.raises(sdk.ValidationError) as caught:
        writer.write_dataset(clean_art, tmp_path / "out")
    assert isinstance(caught.value, UnevenCadenceError)


def test_published_evaluation_reports_uneven_cadence_as_unavailable(clean_art, tmp_path, pq):
    """The cadence refusal is missing evidence for scoring, with its reason kept."""
    clean_art.targets.times[40:] += 0.02
    with pytest.raises(sdk.EvidenceUnavailable, match="not uniformly sampled"):
        writer.published_evaluation(clean_art, {"export_dir": str(tmp_path)})


@pytest.mark.parametrize("failure", [ValidationError("bad export"), OSError("disk full")])
def test_other_writer_failures_are_not_masked_as_unavailable(clean_art, tmp_path, pq, monkeypatch, failure):
    """Only the cadence refusal becomes unavailable; any other writer failure still propagates."""

    def failing(art, root, *args, **kwargs):
        raise failure

    monkeypatch.setattr(writer, "write_dataset", failing)
    with pytest.raises(type(failure)):
        writer.published_evaluation(clean_art, {"export_dir": str(tmp_path)})
