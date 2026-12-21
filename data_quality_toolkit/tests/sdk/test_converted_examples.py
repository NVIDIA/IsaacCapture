# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The SDK and the batch app over a delivery the EgoCap converter produced from synthetic native takes.

Skipped when the converter checkout or its own dependencies are not importable. A conversion that runs and fails
is a test failure."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.batch_processing.__main__ import main

CONVERTER = Path(__file__).resolve().parents[3] / "converters" / "egocap_to_human1m"


@pytest.fixture
def converted(tmp_path, monkeypatch):
    """A converted delivery of two takes (``ep-0001`` and ``ep-0002``)."""
    if not (CONVERTER / "tests" / "synth.py").is_file():
        pytest.skip("converter checkout not available")
    monkeypatch.syspath_prepend(str(CONVERTER))
    monkeypatch.syspath_prepend(str(CONVERTER / "tests"))
    try:
        import egocap_to_human1m as converter
        import synth
    except ImportError as exc:
        pytest.skip(f"converter dependencies not installed: {exc}")
    archive = tmp_path / "archive"
    archive.mkdir()
    records, takes = [], []
    for n, episode_id in enumerate(("ep-0001", "ep-0002")):
        spec = synth.Spec(frames=12, episode_id=episode_id)
        takes.append(synth.build_session(archive, spec, session=f"session{n}"))
        records.extend(synth.label_records(spec))
    labels = synth.write_labels(tmp_path / "labels.parquet", records)
    out = tmp_path / "exports" / "batch"
    out.parent.mkdir()
    report = converter.convert(takes, out, metadata=synth.delivery_dict(labels))
    assert report.ok, f"synthetic takes did not convert: {report.to_json()}"
    return out


def test_the_sdk_reads_a_converted_delivery(converted):
    dataset = sdk.open_dataset(converted)
    assert sorted(r.episode_id for r in dataset.episodes) == ["ep-0001", "ep-0002"]
    result = asyncio.run(dataset.get_criterion("timestamp_integrity").run(episode_id="ep-0001"))
    assert (
        result["status"] == "completed"
        and result["metrics"]["rows"] == 12
        and result["metrics"]["defect_rows"] == 0
    )
    gate = asyncio.run(dataset.get_gate("timing").run(episode_id="ep-0002"))
    assert gate["verdict"] == "Incomplete"  # a converted delivery carries no acquisition evidence


def test_the_batch_app_runs_over_a_converted_delivery(converted, tmp_path):
    work = tmp_path / "work"
    argv = ["run", str(converted), "--process", "inventory", "--process", "timing", "--work-dir", str(work)]
    assert main([*argv, "--run-id", "r1"]) == 0
    summary = json.loads((work / "runs" / "r1" / "summary.json").read_text())
    assert sorted(summary["episodes"]) == ["ep-0001", "ep-0002"] and summary["outcomes"]["failed"] == 0
    assert main([*argv, "--run-id", "r2"]) == 0
    assert json.loads((work / "runs" / "r2" / "summary.json").read_text())["outcomes"]["produced"] == 0
