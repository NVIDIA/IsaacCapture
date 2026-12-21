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
from sdk_support import CAM, Ep, acquisition_evidence, clean_times, profile, write_shard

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
    episode = sdk.open_dataset(write_shard(tmp_path / "ep", [Ep("ep", times=clean_times())])).episodes
    old = build_plan(episode, registry_with_gate_rule_version(monkeypatch, "2.0"), ["timing"])
    new = build_plan(episode, registry_with_gate_rule_version(monkeypatch, "2.1"), ["timing"])
    before, after = keys(old, "ep"), keys(new, "ep")
    assert before["timing"] != after["timing"]
    for member in MEMBERS:
        assert before[member] == after[member]


def test_changed_gate_rule_reuses_members_and_recomputes_the_gate(tmp_path, monkeypatch):
    """Running twice with a new gate_rule version reuses both member products and produces a new gate product."""
    episode = write_shard(tmp_path / "ep", [Ep("ep", times=clean_times())])
    spec = tmp_path / "profile.json"
    spec.write_text(
        json.dumps({"profile_id": "t/v1", "camera_streams": [CAM], "streams": {CAM: {"expected_hz": 60}}})
    )
    work = tmp_path / "work"
    argv = ["run", str(episode), "--process", "timing", "--profile", str(spec), "--work-dir", str(work)]
    with acquisition_evidence({CAM: clean_times(60.0)}):
        assert main([*argv, "--run-id", "a"], registry=registry_with_gate_rule_version(monkeypatch, "2.0")) == 0
        assert main([*argv, "--run-id", "b"], registry=registry_with_gate_rule_version(monkeypatch, "2.1")) == 0
    jobs = json.loads((work / "runs/b/summary.json").read_text())["episodes"]["ep"]["jobs"]
    assert {jobs[m]["outcome"] for m in MEMBERS} == {"reused"}
    assert jobs["timing"]["outcome"] == "produced"
    assert jobs["timing"]["result"]["verdict"] == "Ready"


def test_process_schemas_and_revisions_name_the_current_result_version():
    """Results cached under an earlier result schema have another revision and schema, so none is reused."""
    registry = default_registry()
    versions = {"timestamp_integrity": "4.0", "minimum_camera_rate": "4.0"}
    for name, version in versions.items():
        assert registry.get(name).schema == "criterion-result-v4"
        assert registry.get(name).revision.startswith(f"{name}-{version}+human1m-")
    assert registry.get("timing").schema == "gate-result-v4"
    assert registry.get("timing").revision.startswith("timing-5.0+timing_gate_rule-5.0+human1m-")
