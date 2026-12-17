# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A changed gate gate_rule invalidates the gate's batch product and nothing beneath it."""

from __future__ import annotations

import dataclasses
import json

from data_quality_toolkit import sdk
from data_quality_toolkit.batch_processing.__main__ import main
from data_quality_toolkit.batch_processing.planner import build_plan
from data_quality_toolkit.batch_processing.processes import default_registry
from data_quality_toolkit.sdk.gates import GATES
from sdk_support import CAM, clean_times, make_episode, profile

MEMBERS = ("minimum_camera_rate", "timestamp_integrity")


def registry_with_gate_rule_version(monkeypatch, version):
    """A default registry built while the timing gate carries ``gate_rule_version``.

    The scoring function is the shipped one; the wrapper only stamps the new version on its result, as a gate_rule
    built from the replaced descriptor would.
    """
    descriptor, gate_rule = GATES["timing"]
    renamed = dataclasses.replace(descriptor, gate_rule_version=version)

    def stamped(members, prof):
        """The shipped gate_rule's result, carrying the replaced gate_rule version."""
        out = gate_rule(members, prof)
        return {**out, "gate_rule": {"id": renamed.gate_rule_id, "version": version}}

    monkeypatch.setitem(GATES, "timing", (renamed, stamped))
    return default_registry(profile(60.0))


def keys(plan, episode_id):
    """Job key by process name for one episode."""
    return {job.process: job.key for job in plan.jobs[episode_id]}


def test_gate_rule_version_changes_only_the_gate_job_key(tmp_path, monkeypatch):
    """Registries differing only in the timing gate rule version give the gate a new key; members keep theirs."""
    episode = sdk.open_dataset(make_episode(tmp_path / "ep", {CAM: clean_times()})).episodes
    old = build_plan(episode, registry_with_gate_rule_version(monkeypatch, "2.0"), ["timing"])
    new = build_plan(episode, registry_with_gate_rule_version(monkeypatch, "2.1"), ["timing"])
    before, after = keys(old, "ep"), keys(new, "ep")
    assert before["timing"] != after["timing"]
    for member in MEMBERS:
        assert before[member] == after[member]


def test_changed_gate_rule_reuses_members_and_recomputes_the_gate(tmp_path, monkeypatch):
    """Running twice with a new gate_rule version reuses both member products and produces a new gate product."""
    episode = make_episode(tmp_path / "ep", {CAM: clean_times()})
    spec = tmp_path / "profile.json"
    spec.write_text(
        json.dumps({"profile_id": "t/v1", "camera_streams": [CAM], "streams": {CAM: {"expected_hz": 60}}})
    )
    work = tmp_path / "work"
    argv = ["run", str(episode), "--process", "timing", "--profile", str(spec), "--work-dir", str(work)]
    assert main([*argv, "--run-id", "a"], registry=registry_with_gate_rule_version(monkeypatch, "2.0")) == 0
    assert main([*argv, "--run-id", "b"], registry=registry_with_gate_rule_version(monkeypatch, "2.1")) == 0
    jobs = json.loads((work / "runs/b/summary.json").read_text())["episodes"]["ep"]["jobs"]
    assert {jobs[m]["outcome"] for m in MEMBERS} == {"reused"}
    assert jobs["timing"]["outcome"] == "produced"
    assert jobs["timing"]["result"]["verdict"] == "Ready"


def test_process_schemas_and_revisions_name_the_current_result_version():
    """Results cached under the earlier result schema have another revision and schema, so none is reused."""
    from data_quality_toolkit.batch_processing.processes import default_registry

    registry = default_registry()
    versions = {"timestamp_integrity": "3.2", "minimum_camera_rate": "2.2"}
    for name, version in versions.items():
        assert registry.get(name).schema == "criterion-result-v3"
        assert registry.get(name).revision.startswith(f"{name}-{version}+")
    assert registry.get("timing").schema == "gate-result-v3"
    assert registry.get("timing").revision.startswith("timing-3.2+timing_gate_rule-3.0+")


def test_joint_revisions_follow_the_robot_files_not_just_their_path(tmp_path):
    """Editing the robot profile file changes joint process revisions and leaves the others alone."""
    from data_quality_toolkit.batch_processing.processes.sdk import sdk_definitions
    from data_quality_toolkit.sdk.profile import Profile
    from joint_world import write_robot

    write_robot(tmp_path)
    robot = tmp_path / "robot.yaml"
    profile = Profile(joint_quality={"robot_profile": str(robot)})
    before = {d.name: d.revision for d in sdk_definitions(profile)}
    robot.write_text(robot.read_text() + "\n# edited\n")
    after = {d.name: d.revision for d in sdk_definitions(profile)}
    changed = {n for n in before if before[n] != after[n]}
    assert changed == {
        "wrist_pose_fidelity",
        "hand_articulation_fidelity",
        "command_smoothness",
        "joint_feasibility",
        "joint_quality",
    }


def test_robot_dependent_revisions_follow_the_converter_version(tmp_path, monkeypatch):
    """A converter bump changes the Joint Quality criterion and gate revisions and no others."""
    from data_quality_toolkit.batch_processing.processes import sdk as processes
    from data_quality_toolkit.batch_processing.processes.sdk import sdk_definitions
    from data_quality_toolkit.sdk.profile import Profile
    from joint_world import write_robot

    write_robot(tmp_path)
    profile = Profile(joint_quality={"robot_profile": str(tmp_path / "robot.yaml")})
    before = {d.name: d.revision for d in sdk_definitions(profile)}
    monkeypatch.setattr(processes, "CONVERTER_VERSION", "next")
    after = {d.name: d.revision for d in sdk_definitions(profile)}
    changed = {n for n in before if before[n] != after[n]}
    assert changed == {
        "wrist_pose_fidelity",
        "hand_articulation_fidelity",
        "command_smoothness",
        "joint_feasibility",
        "joint_quality",
    }
    assert all("+converter-next" in after[n] for n in changed)
