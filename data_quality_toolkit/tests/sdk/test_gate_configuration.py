# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-gate benchmark configuration: loading, validation, digests and parity with a legacy profile."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk import dataset as dataset_module
from data_quality_toolkit.sdk.config import Configuration, export_bundle, resolve_configuration
from data_quality_toolkit.sdk.errors import EvidenceUnavailable
from data_quality_toolkit.sdk.readers import reader_for
from gate_config_support import GATE, STREAMS, TOTAL, install, write_bundle
from sdk_support import CAM, clean_times, make_episode, profile

TIMING = {"streams": {CAM: {"expected_hz": 32.0}}, "camera_streams": [CAM], "minimum_rate_threshold": 0.9}


@pytest.fixture
def processor(reserve):
    return install(reserve)


def run(dataset, kind, name, ref):
    getter = dataset.get_gate if kind == "gate" else dataset.get_criterion
    return asyncio.run(getter(name).run(episode_id=ref.episode_id))


def test_loads_gate_files_and_validates_the_bundle(tmp_path, processor):
    root = write_bundle(tmp_path / "b", timing=TIMING)
    config = Configuration.load(root)
    assert config.profile_id == "bench/v1" and sorted(config.gates) == [GATE, "timing"]
    assert config.configures("timing") and not Configuration.load(write_bundle(tmp_path / "c")).configures(
        "timing"
    )
    assert Configuration.load(root / "profile.json").digest == config.digest
    view = config.profile_for("timing")
    assert view.minimum_rate_threshold == 0.9 and view.camera_streams == (CAM,)
    assert view.stream(CAM).expected_hz == 32.0
    assert config.profile_for(GATE).config == {"budget": 100}


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda r: (r / "gates" / "nope.json").write_text("{}"), "unknown gate 'nope'"),
        (lambda r: (r / "profile.json").write_text('{"schema_version": 2}'), "profile_id"),
        (lambda r: (r / "profile.json").write_text('{"schema_version": 1, "profile_id": "x"}'), "schema_version"),
        (
            lambda r: (r / "profile.json").write_text('{"schema_version": 2, "profile_id": "x", "gates": []}'),
            "unknown fields",
        ),
        (lambda r: (r / "gates" / "timing.json").write_text("{not json"), "cannot be read"),
        (
            lambda r: (r / "gates" / "timing.json").write_text('{"schema_version": 1, "bogus": 1}'),
            "timing.json: unknown settings: bogus",
        ),
        (
            lambda r: (r / "gates" / "timing.json").write_text(
                '{"schema_version": 1, "minimum_rate_threshold": 2}'
            ),
            "timing.json: .*minimum_rate_threshold",
        ),
        (
            lambda r: (r / "gates" / "timing.json").write_text(
                '{"schema_version": 1, "minimum_levels": {"nope": 1}}'
            ),
            "not a member",
        ),
        (
            lambda r: (r / "gates" / "timing.json").write_text(
                '{"schema_version": 1, "minimum_levels": {"timestamp_integrity": 9}}'
            ),
            "from 0 to",
        ),
        (
            lambda r: (r / "gates" / "timing.json").write_text(
                '{"schema_version": 1, "preprocessing": {"processor": "x"}}'
            ),
            "not supported",
        ),
        (
            lambda r: (r / "gates" / f"{GATE}.json").write_text('{"schema_version": 1, "budget": 0}'),
            "budget must be",
        ),
        (lambda r: (r / "models" / "model.json").unlink(), "does not exist"),
        (
            lambda r: (r / "gates" / "timing.json").write_text('{"schema_version": 1, "minimum_levels": []}'),
            "minimum_levels must be an object",
        ),
        (
            lambda r: (r / "gates" / "timing.json").write_text('{"schema_version": 1, "minimum_levels": false}'),
            "minimum_levels must be an object",
        ),
        (
            lambda r: (r / "gates" / "timing.json").write_text(
                '{"schema_version": 1, "preprocessing": {"processor": ["x"]}}'
            ),
            "processor must be a string",
        ),
        (
            lambda r: (r / "gates" / "timing.json").write_text(
                '{"schema_version": 1, "preprocessing": {"processor": {}}}'
            ),
            "processor must be a string",
        ),
        (
            lambda r: (r / "gates" / "timing.json").write_text('{"schema_version": 1, "preprocessing": []}'),
            "preprocessing must be an object",
        ),
    ],
)
def test_invalid_configuration_names_the_file_and_field(tmp_path, processor, edit, message):
    root = write_bundle(tmp_path / "b", timing=TIMING)
    edit(root)
    with pytest.raises(sdk.ValidationError, match=message):
        Configuration.load(root)


def test_references_stay_inside_the_benchmark_directory(tmp_path, processor):
    root = write_bundle(tmp_path / "b")
    (tmp_path / "outside.json").write_text(json.dumps({"table": "t.json"}))
    path = root / "gates" / f"{GATE}.json"
    gate = json.loads(path.read_text())
    gate["preprocessing"]["model"] = "../../outside.json"
    path.write_text(json.dumps(gate))
    with pytest.raises(sdk.ValidationError, match="outside the benchmark directory"):
        Configuration.load(root)


def test_in_memory_configuration_with_file_references_needs_a_base_directory(tmp_path, processor):
    gate = {"schema_version": 1, "preprocessing": {"processor": "offset", "model": "models/model.json"}}
    with pytest.raises(sdk.ValidationError, match="base directory"):
        Configuration.from_json({"schema_version": 2, "profile_id": "x"}, {GATE: gate})
    write_bundle(tmp_path / "b")
    config = Configuration.from_json({"schema_version": 2, "profile_id": "x"}, {GATE: gate}, tmp_path / "b")
    assert config.configures(GATE)


def test_gate_digest_tracks_only_its_own_inputs(tmp_path, processor):
    base = Configuration.load(write_bundle(tmp_path / "a", timing=TIMING))
    slower = Configuration.load(write_bundle(tmp_path / "b", timing={**TIMING, "minimum_rate_threshold": 0.5}))
    assert base.gates["timing"].digest != slower.gates["timing"].digest
    assert base.gates[GATE].digest == slower.gates[GATE].digest
    assert base.digest != slower.digest
    budget = Configuration.load(write_bundle(tmp_path / "c", timing=TIMING, budget=50))
    assert budget.gates[GATE].digest != base.gates[GATE].digest
    assert budget.gates[GATE].preprocessing_digest == base.gates[GATE].preprocessing_digest


def test_preprocessing_digest_tracks_processor_settings_and_nested_asset_bytes(tmp_path, processor):
    base = Configuration.load(write_bundle(tmp_path / "a")).gates[GATE]
    assert (
        Configuration.load(write_bundle(tmp_path / "g", gain=2)).gates[GATE].preprocessing_digest
        != base.preprocessing_digest
    )
    nested = Configuration.load(write_bundle(tmp_path / "n", offset=4)).gates[GATE]
    assert nested.preprocessing_digest != base.preprocessing_digest and nested.digest != base.digest
    assert sorted(base.assets) == ["models/model.json", "models/tables/offset.json"]


def test_digest_is_unchanged_by_moving_the_bundle(tmp_path, processor):
    root = write_bundle(tmp_path / "a", timing=TIMING)
    before = Configuration.load(root)
    moved = tmp_path / "elsewhere" / "renamed"
    moved.parent.mkdir()
    shutil.move(root, moved)
    after = Configuration.load(moved)
    assert after.digest == before.digest and after.root == moved


def test_requesting_a_gate_the_benchmark_does_not_configure_is_unavailable(tmp_path, processor):
    root = write_bundle(tmp_path / "b", gate=False)
    (root / "gates" / "timing.json").write_text(json.dumps({"schema_version": 1}))
    episode = make_episode(tmp_path / "ep", {CAM: clean_times(32.0)})
    dataset = sdk.open_dataset(episode, root)
    ref = dataset.episodes[0]
    gate = run(dataset, "gate", GATE, ref)
    assert gate["status"] == "unavailable" and gate["verdict"] == "Incomplete"
    member = run(dataset, "criterion", "prep_total", ref)
    assert (
        member["status"] == "unavailable"
        and "not configured by profile 'bench/v1'" in member["diagnostic"]["reason"]
    )
    assert run(dataset, "gate", "timing", ref)["status"] in ("completed", "unavailable")


@pytest.mark.parametrize("hz", [32.0, 20.0])
def test_split_configuration_scores_like_the_legacy_profile(tmp_path, processor, hz):
    legacy = profile(32.0, minimum_levels={"minimum_camera_rate": 1})
    root = tmp_path / "split"
    export_bundle(legacy, root)
    episode = make_episode(tmp_path / "ep", {CAM: clean_times(hz)})
    old = sdk.open_dataset(episode, legacy)
    new = sdk.open_dataset(episode, root)
    ref = old.episodes[0]
    for kind, names in (("criterion", ("timestamp_integrity", "minimum_camera_rate")), ("gate", ("timing",))):
        for name in names:
            a, b = run(old, kind, name, ref), run(new, kind, name, ref)
            keys = (
                "status",
                "score",
                "level",
                "verdict",
                "composite_score",
                "coverage",
                "failed_criteria",
                "must_have_unmet",
            )
            assert {k: a.get(k) for k in keys} == {k: b.get(k) for k in keys}, name


def test_shipped_default_benchmark_matches_the_default_profile(tmp_path):
    shipped = Path(sdk.__file__).parent.parent / "benchmarks" / "default"
    assert resolve_configuration(shipped).profile_for("timing").to_json() == {
        **sdk.Profile().to_json(),
        "profile_id": "default/v1",
    }
    episode = make_episode(tmp_path / "ep", {CAM: clean_times(30.0)})
    a, b = sdk.open_dataset(episode), sdk.open_dataset(episode, shipped)
    ref = a.episodes[0]
    x, y = run(a, "gate", "timing", ref), run(b, "gate", "timing", ref)
    assert (x["status"], x["verdict"], x["composite_score"]) == (y["status"], y["verdict"], y["composite_score"])


def test_legacy_profile_is_unchanged_and_applies_to_every_gate(tmp_path):
    legacy = profile(32.0)
    config = resolve_configuration(legacy)
    assert config.legacy is legacy and config.profile_for("timing") is legacy and config.digest == legacy.digest
    assert config.configures("anything") and config.preparation_for("timing") is None
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy.to_json()))
    assert resolve_configuration(path).legacy == legacy


def test_export_refuses_what_the_timing_file_cannot_hold(tmp_path):
    with pytest.raises(sdk.ValidationError, match="do not belong to the timing gate"):
        export_bundle(sdk.Profile(minimum_levels={"other": 1}), tmp_path / "x")


def test_a_relative_bundle_path_loads_with_processor_assets(tmp_path, processor, monkeypatch):
    write_bundle(tmp_path / "bundle")
    monkeypatch.chdir(tmp_path)
    assert Configuration.load("bundle").digest == Configuration.load(tmp_path / "bundle").digest


def test_a_gate_view_digest_tracks_the_profile_id(tmp_path, processor):
    root = write_bundle(tmp_path / "a", timing=TIMING)
    renamed = write_bundle(tmp_path / "b", timing=TIMING)
    profile_file = renamed / "profile.json"
    profile_file.write_text(profile_file.read_text().replace("bench/v1", "bench/v2"))
    a, b = Configuration.load(root), Configuration.load(renamed)
    assert a.gates["timing"].digest == b.gates["timing"].digest
    assert a.profile_for("timing").digest != b.profile_for("timing").digest


class OpenRecorder:
    """Stands in for the episode's reader, records opens and optionally fails them as the source would."""

    def __init__(self, real, failure=None):
        self.id, self.revision = real.id, real.revision
        self.failure, self.opened = failure, []

    def open(self, ref):
        self.opened.append(ref.episode_id)
        if self.failure is not None:
            raise self.failure
        raise AssertionError("an unconfigured gate must not open the episode")


@pytest.mark.parametrize("failure", [None, EvidenceUnavailable("the source cannot be read")])
@pytest.mark.parametrize("member", [TOTAL, STREAMS])
def test_unconfigured_gate_never_opens_the_episode(tmp_path, processor, monkeypatch, failure, member):
    root = write_bundle(tmp_path / "b", gate=False)
    episode = make_episode(tmp_path / "ep", {CAM: clean_times(32.0)})
    dataset = sdk.open_dataset(episode, root)
    ref = dataset.episodes[0]
    recorder = OpenRecorder(reader_for(ref), failure)
    monkeypatch.setattr(dataset_module, "reader_for", lambda _ref: recorder)
    result = run(dataset, "criterion", member, ref)
    assert result["status"] == "unavailable"
    assert "not configured by profile 'bench/v1'" in result["diagnostic"]["reason"]
    assert recorder.opened == []
