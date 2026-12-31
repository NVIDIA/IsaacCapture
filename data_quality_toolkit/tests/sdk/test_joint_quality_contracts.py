# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""How Joint Quality meets the framework: one shared preparation, what invalidates it, failure isolation, the batch
path and the reader boundary."""

from __future__ import annotations

import asyncio
import builtins
import json
import os
from pathlib import Path

import joint_quality_support as S
import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.batch_processing.__main__ import main
from data_quality_toolkit.batch_processing.runstate import run_dir
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.retarget.processor import RetargetProcessor

MEMBERS = ("wrist_pose_fidelity", "hand_articulation_fidelity", "command_smoothness", "joint_feasibility")
NATIVE_SUFFIXES = (".mcap", ".mp4", ".h5", ".hdf5", ".zarr", ".bag", ".db3", ".rrd")


@pytest.fixture
def builds(monkeypatch):
    """The list of episode ids the retarget preparation was actually built for."""
    calls: list[str] = []
    real = RetargetProcessor.build

    def counting(self, request, output_dir):
        calls.append(request.episode.episode_id)
        return real(self, request, output_dir)

    monkeypatch.setattr(RetargetProcessor, "build", counting)
    return calls


@pytest.fixture
def rig(tmp_path, monkeypatch):
    S.install_fake_hand(monkeypatch)
    return S.Rig(tmp_path)


def strip(result):
    return {k: result[k] for k in ("status", "score", "level", "metrics", "advisories")}


def test_one_preparation_serves_the_gate_and_all_four_members(rig, builds):
    shard = rig.shard([rig.recording()])
    S.run_gate(shard, rig.bench, rig.work, "ep")
    assert builds == ["ep"]
    for member in MEMBERS:  # a fresh dataset on the same work directory: every member reads the stored product
        assert S.run_gate(shard, rig.bench, rig.work, "ep", member)["status"] == "completed"
    assert builds == ["ep"]


def test_a_scoring_threshold_change_reuses_the_product_and_rescores_it(rig, builds):
    shard = rig.shard([rig.recording()])
    before = S.run_gate(shard, rig.bench, rig.work, "ep", "command_smoothness")
    strict = rig.stage("strict", lambda g: g.update(velocity_limit_rad_s=0.01))
    after = S.run_gate(shard, strict, rig.work, "ep", "command_smoothness")
    assert builds == ["ep"], "a scoring-only change must not prepare again"
    assert before["level"] == 2 and after["level"] == 0


def edit_iterations(gate):
    gate["preprocessing"]["solver"]["iterations"] += 1


def edit_scales(gate):
    gate["preprocessing"]["finger_scales"]["thumb"] = 1.1


def edit_placement(gate):
    gate["preprocessing"]["placement"]["base_from_camera0"][2][3] += 0.01


def edit_neutral(gate):
    gate["preprocessing"]["robot"]["neutral"] = {"left_elbow_joint": 0.1}


@pytest.mark.parametrize("edit", [edit_iterations, edit_scales, edit_placement, edit_neutral])
def test_a_preprocessing_setting_change_prepares_again(rig, builds, edit):
    shard = rig.shard([rig.recording()])
    S.run_gate(shard, rig.bench, rig.work, "ep")
    changed = rig.stage("changed", edit)
    S.run_gate(shard, changed, rig.work, "ep")
    assert builds == ["ep", "ep"]


def test_changed_urdf_content_prepares_again(rig, builds):
    shard = rig.shard([rig.recording()])
    S.run_gate(shard, rig.bench, rig.work, "ep")
    changed = rig.stage("changed")
    urdf = changed / "robot" / "H2_Plus.urdf"
    assert urdf.resolve() != (S.H2_DIR / "H2_Plus.urdf").resolve(), "the test edits its own copy"
    urdf.write_text(urdf.read_text() + "\n<!-- a model revision -->\n")
    S.run_gate(shard, changed, rig.work, "ep")
    assert builds == ["ep", "ep"]


def test_a_member_that_fails_does_not_break_the_others(rig, monkeypatch):
    descriptor, _ = CRITERIA["command_smoothness"]

    def broken(data, profile):
        raise RuntimeError("deliberate member failure")

    monkeypatch.setitem(CRITERIA, "command_smoothness", (descriptor, broken))
    result = rig.gate(rig.recording())
    members = result["members"]
    assert members["command_smoothness"]["status"] == "error"
    assert "deliberate member failure" in members["command_smoothness"]["diagnostic"]["reason"]
    for name in ("wrist_pose_fidelity", "hand_articulation_fidelity", "joint_feasibility"):
        assert members[name]["status"] == "completed" and members[name]["level"] == 2, name
    assert result["status"] == "error" and result["composite_score"] is None


def test_the_batch_path_gives_the_same_member_results_as_the_sdk(tmp_path, rig):
    source = tmp_path / "recordings"
    good, bad = (
        rig.recording(episode_id="e1"),
        rig.recording(episode_id="e2", data_from_tool=S.rot("x", np.pi / 2)),
    )
    S.write_shard(source / "e1", [good])
    S.write_shard(source / "e2", [bad])
    sdk_results = {e: asyncio_gate(source / e, rig, e) for e in ("e1", "e2")}
    work = tmp_path / "batch-work"
    code = main(
        [
            "run",
            str(source),
            "--process",
            "joint_quality",
            "--work-dir",
            str(work),
            "--run-id",
            "r1",
            "--profile",
            str(rig.bench),
        ]
    )
    assert code == 0
    summary = json.loads((run_dir(work, "r1") / "summary.json").read_text())["episodes"]
    for episode, expected in sdk_results.items():
        jobs = summary[episode]["jobs"]
        assert jobs["joint_quality_prepare"]["outcome"] == "produced"
        for name, member in expected["members"].items():
            got = jobs[name]["result"]
            assert (got["status"], got["level"]) == (member["status"], member["level"]), (episode, name)
            assert got["score"] == pytest.approx(member["score"]), (episode, name)
        gate = jobs["joint_quality"]["result"]
        assert gate["verdict"] == expected["verdict"] and gate["score"] == pytest.approx(
            expected["composite_score"]
        )


def asyncio_gate(shard, rig, episode):
    dataset = sdk.open_dataset(shard, rig.bench, work_dir=rig.root / f"sdk-work-{episode}")
    return asyncio.run(dataset.get_gate("joint_quality").run(episode_id=episode))


@pytest.fixture
def opened(monkeypatch):
    """Every path opened through ``open``, ``Path.open`` or ``os.open`` while a test runs."""
    seen: list[str] = []

    def wrap(real):
        def spy(file, *args, **kwargs):
            seen.append(str(file))
            return real(file, *args, **kwargs)

        return spy

    monkeypatch.setattr(builtins, "open", wrap(builtins.open))
    monkeypatch.setattr(os, "open", wrap(os.open))
    real_open = Path.open

    def path_open(self, *args, **kwargs):
        seen.append(str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", path_open)
    return seen


def test_no_native_recording_is_opened_only_the_shard_is_read(rig, opened, mp4_spy):
    shard = rig.shard([rig.recording()])
    dataset = sdk.open_dataset(shard, rig.bench, work_dir=rig.work)
    assert {e.reader for e in dataset.episodes} == {"human1m"}
    result = asyncio.run(dataset.get_gate("joint_quality").run(episode_id="ep"))
    assert result["status"] == "completed"
    assert not [p for p in opened if p.endswith(NATIVE_SUFFIXES)] and mp4_spy == []
    assert not [p for p in shard.rglob("*") if p.suffix in NATIVE_SUFFIXES], "the shard holds no native recording"
