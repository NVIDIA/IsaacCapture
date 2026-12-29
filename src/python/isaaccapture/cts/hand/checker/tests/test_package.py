# SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Headless packaging preserves the take and rejects incomplete or changing inputs."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
import synth

from hand_cts import package
from hand_cts.labels import StepTimeline
from hand_cts.mcap_source import McapFrameSource
from hand_cts.report import run


@pytest.fixture
def take(tmp_path: Path) -> Path:
    recording = synth.write_recording(tmp_path / "take-hand.mcap", synth.both_hands(60))
    recording.with_suffix(".labels.json").write_text('{"steps": []}')
    recording.with_suffix(".json").write_text('{"device": "example"}')
    recording.with_suffix(".log").write_text("capture log\n")
    return recording


def test_headless_archive_preserves_all_inputs(take, tmp_path, capsys):
    paths = [take, *(take.with_suffix(s) for s in (".labels.json", ".json", ".log"))]
    before = {path.name: path.read_bytes() for path in paths}
    package.main([str(take), "--output-dir", str(tmp_path / "output")])
    result = json.loads(capsys.readouterr().out)
    archive = Path(result["archive"])
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == result["sha256"]
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        root = archive.stem
        report = json.loads(bundle.read(f"{root}/report.json"))
        assert report["verdict"] == result["verdict"]
        for item in report["inputs"]["files"]:
            original = before[item["name"]]
            assert bundle.read(f"{root}/{item['name']}") == original
            assert item["sha256"] == hashlib.sha256(original).hexdigest()
    assert {path.name: path.read_bytes() for path in paths} == before


def test_headless_archive_never_overwrites(take, capsys):
    package.main([str(take)])
    output = Path(json.loads(capsys.readouterr().out)["archive"])
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        package.main([str(take)])
    assert output.read_bytes() == original


def test_headless_packaging_rejects_incomplete_takes(take):
    take.with_suffix(".labels.json").unlink()
    with pytest.raises(SystemExit) as exited:
        package.main([str(take)])
    assert exited.value.code == 2
    assert not list(take.parent.glob("*.zip"))


def test_headless_packaging_rejects_a_concurrent_input_change(take, monkeypatch):
    original = package.bundle.build

    def changing_input(*args, **kwargs):
        archive = original(*args, **kwargs)
        take.with_suffix(".log").write_text("modified during packaging\n")
        return archive

    monkeypatch.setattr(package.bundle, "build", changing_input)
    with pytest.raises(RuntimeError, match="take changed during packaging"):
        package.main([str(take)])
    assert not list(take.parent.glob("*.zip"))


@pytest.mark.parametrize("during_read", [None, '{"steps": []}'])
def test_headless_packaging_scores_the_files_it_packs(
    tmp_path, monkeypatch, capsys, during_read
):
    """Labels that vanish or change while they are read, then come back.

    With its labels the take is a retake (the fist never closes); without them it passes.
    """
    frames = [
        synth.frame(i, side, synth.right_local(0.02 * i), wrist=(0.2 + 0.001 * i, 1, 0))
        for i in range(60)
        for side in ("left", "right")
    ]
    recording = synth.write_recording(tmp_path / "take-hand.mcap", frames)
    times = [f.sample_time_ns for f in frames]
    step = {"index": 0, "label": "fist"}
    step |= {"start_ns": min(times), "end_ns": max(times) + 1}
    original = json.dumps({"steps": [step]})
    labels = recording.with_suffix(".labels.json")
    recording.with_suffix(".json").write_text("{}")
    recording.with_suffix(".log").write_text("capture log\n")
    assert _verdict(recording) == "pass"
    labels.write_text(original)
    assert _verdict(recording) == "retake"
    beside = package.StepTimeline.beside

    def labels_change_and_return(path):
        labels.unlink()
        if during_read is not None:
            labels.write_text(during_read)
        try:
            return beside(path)
        finally:
            labels.write_text(original)

    with monkeypatch.context() as patched:
        patched.setattr(package.StepTimeline, "beside", labels_change_and_return)
        package.main([str(recording), "--output-dir", str(tmp_path / "output")])
    archive = Path(json.loads(capsys.readouterr().out)["archive"])
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(tmp_path / "replay")
    replay = tmp_path / "replay" / archive.stem
    report = json.loads((replay / "report.json").read_text())
    assert (replay / labels.name).read_text() == original
    assert report["verdict"] == _verdict(replay / recording.name) == "retake"
    assert report["source"] == str(recording)
    assert report["inputs"]["missing"] == []
    assert report["inputs"]["labels"]["present"] is True


def _verdict(recording: Path) -> str:
    timeline = StepTimeline.beside(recording)
    return str(run(McapFrameSource(recording), timeline=timeline).verdict)


def test_headless_packaging_rejects_an_archive_short_of_a_file(take, monkeypatch):
    original = package.bundle.build

    def without_labels(report, tracks, recording, timeline):
        recording.with_suffix(".labels.json").unlink()
        return original(report, tracks, recording, timeline)

    monkeypatch.setattr(package.bundle, "build", without_labels)
    with pytest.raises(RuntimeError, match="does not hold the complete take"):
        package.main([str(take)])
    assert not list(take.parent.glob("*.zip"))
