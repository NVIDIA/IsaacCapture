# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-gate benchmark configuration through the batch command line: preparation, resume and SDK parity."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk"))

from data_quality_toolkit import sdk  # noqa: E402
from data_quality_toolkit.batch_processing.__main__ import main  # noqa: E402
from data_quality_toolkit.batch_processing.app import (  # noqa: E402
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_PROBLEMS,
    EXIT_USAGE,
    resume_run,
    start_run,
)
from data_quality_toolkit.batch_processing.processes import default_registry  # noqa: E402
from data_quality_toolkit.batch_processing.runstate import run_dir  # noqa: E402
from data_quality_toolkit.sdk.config import resolve_configuration  # noqa: E402
from data_quality_toolkit.sdk.gates import GATES  # noqa: E402
from gate_config_support import GATE, TOTAL, install, make_episode, write_bundle  # noqa: E402
from sdk_support import CAM, clean_times, profile  # noqa: E402

PREPARE = f"{GATE}_prepare"
TIMING = {"streams": {CAM: {"expected_hz": 32.0}}, "camera_streams": [CAM], "minimum_rate_threshold": 0.9}


@pytest.fixture
def reserve(monkeypatch):
    """``reserve(registry, key)``: make ``key`` absent now and restored at teardown."""

    def reserve_key(registry, key):
        monkeypatch.setitem(registry, key, None)
        del registry[key]

    return reserve_key


@pytest.fixture
def processor(reserve):
    return install(reserve)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "recordings"
    make_episode(root / "e1", {CAM: clean_times(32.0)})
    make_episode(root / "e2", {CAM: clean_times(20.0)})
    return root


def batch(source, work, *args, run_id="r1", target=GATE):
    return main(["run", str(source), "--process", target, "--work-dir", str(work), "--run-id", run_id, *args])


def summary(work, run_id="r1"):
    return json.loads((run_dir(work, run_id) / "summary.json").read_text())


def outcomes(work, process, run_id="r1"):
    jobs = summary(work, run_id)["episodes"]
    return {e: jobs[e]["jobs"][process]["outcome"] for e in sorted(jobs)}


def scores(work, run_id="r1", process=GATE):
    jobs = summary(work, run_id)["episodes"]
    return {e: jobs[e]["jobs"][process]["result"]["score"] for e in sorted(jobs)}


def test_a_run_prepares_once_per_episode_and_produces_criteria_and_gate(tmp_path, processor, source):
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b")
    assert batch(source, work, "--profile", str(bundle)) == EXIT_OK
    assert outcomes(work, PREPARE) == {"e1": "produced", "e2": "produced"}
    for process in (TOTAL, "prep_streams", GATE):
        assert set(outcomes(work, process).values()) == {"produced"}
    assert sorted(processor.builds) == ["e1", "e2"]
    assert summary(work)["status"] == "complete"


def test_a_scoring_only_change_reuses_the_preparation_and_rescores(tmp_path, processor, source):
    work = tmp_path / "w"
    assert batch(source, work, "--profile", str(write_bundle(tmp_path / "a", budget=200))) == EXIT_OK
    first = scores(work)
    assert batch(source, work, "--profile", str(write_bundle(tmp_path / "b", budget=50)), run_id="r2") == EXIT_OK
    assert outcomes(work, PREPARE, "r2") == {"e1": "reused", "e2": "reused"}
    for process in (TOTAL, GATE):
        assert set(outcomes(work, process, "r2").values()) == {"produced"}
    assert len(processor.builds) == 2
    assert all(scores(work, "r2")[e] > first[e] for e in first)


def test_a_processor_input_change_prepares_again(tmp_path, processor, source):
    work = tmp_path / "w"
    assert batch(source, work, "--profile", str(write_bundle(tmp_path / "a"))) == EXIT_OK
    assert batch(source, work, "--profile", str(write_bundle(tmp_path / "b", gain=2.0)), run_id="r2") == EXIT_OK
    assert outcomes(work, PREPARE, "r2") == {"e1": "produced", "e2": "produced"}
    assert len(processor.builds) == 4


def test_resume_reloads_the_benchmark_it_started_from(tmp_path, processor, source):
    reference = tmp_path / "ref"
    assert batch(source, reference, "--profile", str(write_bundle(tmp_path / "ref-bundle"))) == EXIT_OK
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b")
    processor.failures.append(KeyboardInterrupt())
    assert batch(source, work, "--profile", str(bundle)) == EXIT_INTERRUPTED
    saved = json.loads((run_dir(work, "r1") / "run.json").read_text())["configuration"]
    assert saved == {
        "path": str((bundle / "profile.json").resolve()),
        "digest": resolve_configuration(str(bundle)).digest,
    }
    assert main(["resume", "r1", "--work-dir", str(work)]) == EXIT_OK
    assert summary(work)["status"] == "complete"
    assert scores(work) == scores(reference)


def test_a_profile_file_with_another_name_resumes_and_a_change_to_it_is_refused(
    tmp_path, processor, source, capsys
):
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b")
    (bundle / "profile.json").rename(bundle / "custom.json")
    processor.failures.append(KeyboardInterrupt())
    assert batch(source, work, "--profile", str(bundle / "custom.json")) == EXIT_INTERRUPTED
    assert main(["resume", "r1", "--work-dir", str(work)]) == EXIT_OK
    work = tmp_path / "w2"
    processor.failures.append(KeyboardInterrupt())
    assert batch(source, work, "--profile", str(bundle / "custom.json")) == EXIT_INTERRUPTED
    (bundle / "custom.json").write_text(json.dumps({"schema_version": 2, "profile_id": "other/v1"}))
    capsys.readouterr()
    assert main(["resume", "r1", "--work-dir", str(work)]) == EXIT_USAGE
    assert "changed since the run started" in capsys.readouterr().out


def test_editing_the_benchmark_while_a_run_is_in_progress_changes_no_later_job(tmp_path, processor, source):
    reference = tmp_path / "ref"
    assert batch(source, reference, "--profile", str(write_bundle(tmp_path / "ref-bundle"))) == EXIT_OK
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b")
    gate = bundle / "gates" / f"{GATE}.json"
    processor.during_build = lambda: gate.write_text(  # the gate's own settings, not the model files it reads
        json.dumps(
            {
                "schema_version": 1,
                "budget": 7,
                "preprocessing": {"processor": "offset", "model": "../models/model.json", "gain": 9.0},
            }
        )
    )
    assert batch(source, work, "--profile", str(bundle)) == EXIT_OK
    assert scores(work) == scores(reference)


@pytest.mark.parametrize("change", ["asset edited", "asset deleted", "gate file edited", "gate file deleted"])
def test_resume_refuses_a_benchmark_whose_inputs_changed_or_went_missing(
    tmp_path, processor, source, capsys, change
):
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b")
    processor.failures.append(RuntimeError("interrupted build"))
    assert batch(source, work, "--profile", str(bundle)) == EXIT_PROBLEMS
    asset, gate = bundle / "models" / "tables" / "offset.json", bundle / "gates" / f"{GATE}.json"
    {
        "asset edited": lambda: asset.write_text('{"offset": 1000}'),
        "asset deleted": asset.unlink,
        "gate file edited": lambda: gate.write_text(gate.read_text().replace('"gain": 1.0', '"gain": 2.0')),
        "gate file deleted": gate.unlink,
    }[change]()
    capsys.readouterr()
    assert main(["resume", "r1", "--work-dir", str(work)]) == EXIT_USAGE
    assert "cannot be resumed" in capsys.readouterr().out
    assert len(processor.builds) == 1


def test_a_run_started_with_a_legacy_profile_resumes_with_unchanged_revisions(tmp_path, source):
    legacy = profile(32.0)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy.to_json()))
    work = tmp_path / "w"
    assert batch(source, work, "--profile", str(path), target="timing") == EXIT_OK
    manifest = json.loads((run_dir(work, "r1") / "run.json").read_text())
    assert manifest["profile"] == legacy.to_json() and "configuration" not in manifest
    revisions = manifest["process_revisions"]
    assert not any(name.endswith("_prepare") for name in revisions)
    expected = default_registry(sdk.Profile.from_json(legacy.to_json()))
    assert all(revision == expected.get(name).revision for name, revision in revisions.items())
    assert re.fullmatch(rf"timing-.+\+profile-{legacy.digest[:12]}", revisions["timing"])
    assert main(["resume", "r1", "--work-dir", str(work)]) == EXIT_OK


def test_timing_through_the_batch_equals_timing_through_the_sdk(tmp_path, processor, source):
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b", timing=TIMING)
    assert batch(source, work, "--profile", str(bundle), target="timing") == EXIT_OK
    dataset = sdk.open_dataset(source, bundle)
    members = GATES["timing"][0].members
    for ref in dataset.episodes:
        expected = asyncio.run(dataset.get_gate("timing").run(episode_id=ref.episode_id))
        jobs = summary(work)["episodes"][ref.episode_id]["jobs"]
        got = jobs["timing"]["result"]
        assert (got["status"], got["verdict"], got["score"]) == (
            expected["status"],
            expected["verdict"],
            expected["composite_score"],
        )
        for member in members:
            sdk_member = expected["members"][member]
            batch_member = jobs[member]["result"]
            assert (batch_member["status"], batch_member["score"], batch_member["level"]) == (
                sdk_member["status"],
                sdk_member["score"],
                sdk_member["level"],
            )


def test_a_gate_the_benchmark_has_no_file_for_is_planned_unavailable(tmp_path, processor, source):
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b", timing=TIMING, gate=False)
    assert batch(source, work, "--profile", str(bundle)) == EXIT_OK
    jobs = summary(work)["episodes"]["e1"]["jobs"]
    assert jobs[GATE]["outcome"] == "unavailable" and "not configured" in jobs[GATE]["reason"]
    assert jobs[TOTAL]["outcome"] == "unavailable" and "not configured" in jobs[TOTAL]["reason"]
    assert PREPARE not in jobs and processor.builds == []


def test_an_invalid_gate_file_is_refused_before_anything_is_written(tmp_path, processor, source, capsys):
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b")
    (bundle / "gates" / f"{GATE}.json").write_text('{"schema_version": 1, "budget": -1}')
    assert batch(source, work, "--profile", str(bundle)) == EXIT_USAGE
    assert "budget must be" in capsys.readouterr().err
    assert not (work / "runs").exists()


def tree(root):
    """Every path under ``root`` with its bytes, so any write into it shows."""
    return {p.relative_to(root): p.read_bytes() if p.is_file() else None for p in sorted(root.rglob("*"))}


def test_a_work_dir_inside_a_recording_leaves_the_recording_untouched(tmp_path, processor, source):
    """Neither the command line nor ``start_run`` writes anything before the overlap check."""
    bundle, work = write_bundle(tmp_path / "b"), source / "e1" / "out"
    before = tree(source)
    assert batch(source, work, "--profile", str(bundle)) == EXIT_USAGE
    assert tree(source) == before
    code, message = start_run(
        source, work, [GATE], default_registry(), configuration=resolve_configuration(str(bundle))
    )
    assert code == EXIT_USAGE and "overlaps a delivered shard" in message
    assert tree(source) == before


def test_a_changed_sibling_calibration_invalidates_prepare_criteria_and_gate(tmp_path, processor, source):
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b")
    calibration = source / "calibration.json"
    calibration.write_text(json.dumps({"bias": 0.0}))
    assert batch(source, work, "--profile", str(bundle)) == EXIT_OK
    first = scores(work)
    calibration.write_text(json.dumps({"bias": 4.0}))
    assert batch(source, work, "--profile", str(bundle), run_id="r2") == EXIT_OK
    for process in (PREPARE, TOTAL, "prep_streams", GATE):
        assert set(outcomes(work, process, "r2").values()) == {"produced"}, process
    assert len(processor.builds) == 4
    assert all(scores(work, "r2")[e] > first[e] for e in first)
    assert batch(source, work, "--profile", str(bundle), run_id="r3") == EXIT_OK
    for process in (PREPARE, TOTAL, "prep_streams", GATE):
        assert set(outcomes(work, process, "r3").values()) == {"reused"}, process
    assert len(processor.builds) == 4


@pytest.mark.parametrize("damage", ["delete", "modify"])
def test_resume_run_checks_the_benchmark_even_when_every_job_is_cached(tmp_path, processor, source, damage):
    work, bundle = tmp_path / "w", write_bundle(tmp_path / "b")
    assert batch(source, work, "--profile", str(bundle)) == EXIT_OK
    asset = bundle / "models" / "tables" / "offset.json"
    asset.unlink() if damage == "delete" else asset.write_text('{"offset": 1000}')
    builds = len(processor.builds)
    events = run_dir(work, "r1") / "events.jsonl"
    before = events.read_bytes() if events.exists() else None
    code, message = resume_run("r1", work, default_registry(sdk.Profile()))
    assert code == EXIT_USAGE and "cannot be resumed" in message
    assert len(processor.builds) == builds
    assert (events.read_bytes() if events.exists() else None) == before


def test_batch_evidence_file_cannot_overwrite_a_processor_file(tmp_path, processor, source):
    """The processor writes its own evidence.json; the batch evidence file sits beside its directory."""
    work = tmp_path / "w"
    assert batch(source, work, "--profile", str(write_bundle(tmp_path / "b"))) == EXIT_OK
    jobs = summary(work)["episodes"]["e1"]["jobs"][PREPARE]
    directory = Path(jobs["artifact"])
    assert (directory / "product" / "evidence.json").read_text() == "processor-owned"
    framework = json.loads((directory / "evidence.json").read_text())
    assert framework.get("streams") == 1
    paths = {p["path"] for p in json.loads((directory / "manifest.json").read_text())["payloads"]}
    assert {"evidence.json", "product/evidence.json", "product/prepared.json"} <= paths
