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
from data_quality_toolkit.sdk.config import Configuration, export_bundle, resolve_configuration
from gate_config_support import GATE, install, write_bundle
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


def test_snapshot_round_trip_and_staging_survive_moving_the_source(tmp_path, processor):
    root = write_bundle(tmp_path / "src", timing=TIMING)
    config = Configuration.load(root)
    staged = config.stage(tmp_path / "frozen")
    shutil.rmtree(root)
    restored = Configuration.from_snapshot(config.to_snapshot(), staged.root)
    assert restored.digest == config.digest and restored.gates[GATE].assets == config.gates[GATE].assets
    assert restored.preparation_for(GATE).root == staged.root


def test_snapshot_refuses_a_missing_or_changed_asset(tmp_path, processor):
    config = Configuration.load(write_bundle(tmp_path / "src"))
    staged = config.stage(tmp_path / "frozen")
    (staged.root / "models" / "tables" / "offset.json").write_text('{"offset": 99}')
    with pytest.raises(sdk.ValidationError, match="has changed"):
        Configuration.from_snapshot(config.to_snapshot(), staged.root)
    (staged.root / "models" / "tables" / "offset.json").unlink()
    with pytest.raises(sdk.ValidationError, match="is missing"):
        Configuration.from_snapshot(config.to_snapshot(), staged.root)


def test_staging_verifies_a_winner_that_published_first(tmp_path, processor, monkeypatch):
    first = Configuration.load(write_bundle(tmp_path / "a", offset=3))
    second = Configuration.load(write_bundle(tmp_path / "b", offset=4))
    target = tmp_path / "shared"
    real = Path.rename

    raced = []

    def lose_race(self, destination):
        if not raced:
            raced.append(True)
            first.stage(Path(destination))  # a competing writer publishes the same directory first
        return real(self, destination)

    monkeypatch.setattr(Path, "rename", lose_race)
    with pytest.raises(sdk.ValidationError, match="differs from the configuration"):
        second.stage(target)
    monkeypatch.undo()
    assert first.stage(target).root == target


def test_staging_an_existing_directory_checks_its_files(tmp_path, processor):
    config = Configuration.load(write_bundle(tmp_path / "a"))
    staged = config.stage(tmp_path / "frozen")
    (staged.root / "models" / "model.json").write_text("{}")
    with pytest.raises(sdk.ValidationError, match="differs from the configuration"):
        config.stage(tmp_path / "frozen")


def test_snapshot_requires_the_supported_version(tmp_path, processor):
    config = Configuration.load(write_bundle(tmp_path / "src"))
    staged = config.stage(tmp_path / "frozen")
    for version in (None, 1, 3, "2"):
        snapshot = {**config.to_snapshot(), "schema_version": version}
        with pytest.raises(sdk.ValidationError, match="schema_version"):
            Configuration.from_snapshot(snapshot, staged.root)


@pytest.mark.parametrize("logical", ["../outside.json", "/etc/hostname", "models/../../outside.json"])
def test_snapshot_refuses_asset_paths_outside_the_bundle(tmp_path, processor, logical):
    config = Configuration.load(write_bundle(tmp_path / "src"))
    staged = config.stage(tmp_path / "frozen")
    snapshot = config.to_snapshot()
    gate = snapshot["gates"][GATE]
    gate["assets"] = {**gate["assets"], logical: "0" * 64}
    with pytest.raises(sdk.ValidationError, match="asset path|outside the benchmark directory"):
        Configuration.from_snapshot(snapshot, staged.root)
    gate = config.to_snapshot()["gates"][GATE]
    snapshot = {**config.to_snapshot()}
    snapshot["gates"] = {GATE: {**gate, "preprocessing": {**gate["preprocessing"], "model": logical}}}
    with pytest.raises(sdk.ValidationError, match="asset path|outside the benchmark directory"):
        Configuration.from_snapshot(snapshot, staged.root)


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
