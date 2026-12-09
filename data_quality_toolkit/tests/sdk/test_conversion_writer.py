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
from data_quality_toolkit.sdk.conversion.robot import (
    ACTION_SLICES,
    ACTION_WIDTH,
    STATE_SLICES,
    STATE_WIDTH,
)
from data_quality_toolkit.sdk.conversion.targets import pose_9d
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
    result = writer.write_dataset(clean_art, tmp_path / "out", fps=30)
    root = result.dataset_root
    n = clean_art.angles.shape[0]
    assert result.frames == n and result.manifest_path.is_file() and result.diagnostics_path.is_file()
    for rel in (
        "data/chunk-000/episode_000000.parquet",
        "meta/info.json",
        "meta/modality.json",
        "meta/episodes.jsonl",
        "meta/tasks.jsonl",
        "meta/conversion_manifest.json",
        "meta/diagnostics.parquet",
    ):
        assert (root / rel).is_file(), rel
    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["total_frames"] == n and info["fps"] == 30
    assert info["features"]["observation.state"]["shape"] == [85] and info["features"]["action"]["shape"] == [76]
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet")
    assert table.num_rows == n and len(table.column("observation.state")[0]) == 85
    t, actions = writer.read_actions(root)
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
