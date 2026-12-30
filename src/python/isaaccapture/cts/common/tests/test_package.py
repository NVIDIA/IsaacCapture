# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The shared packaging command leaves a complete archive or none."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from test_panel_bundle import report_of, result

from cts_common.checks.base import Status
from cts_common.labels import StepTimeline
from cts_common.panel import bundle, package

RECORDING_BYTES = 1 << 20


@pytest.fixture
def take(tmp_path: Path) -> Path:
    recording = tmp_path / "take.mcap"
    recording.write_bytes(os.urandom(RECORDING_BYTES))
    recording.with_suffix(".labels.json").write_text('{"steps": []}')
    recording.with_suffix(".json").write_text("{}")
    recording.with_suffix(".log").write_text("capture log\n")
    return recording


def build(recording: Path, shown_as: str):
    report = report_of(result("a.first", "one", Status.PASS))
    timeline = StepTimeline.beside(recording)
    name, data = bundle.build(
        report, recording, timeline, groups=(), series={}, package=recording.parent
    )
    return report, name, data


def test_a_write_that_fails_midway_leaves_nothing_and_can_be_retried(take, capsys):
    resource = pytest.importorskip("resource")
    before = sorted(take.parent.iterdir())
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    # The recording still fits; the archive, which is larger, is cut off partway.
    resource.setrlimit(resource.RLIMIT_FSIZE, (RECORDING_BYTES, hard))
    try:
        with pytest.raises(OSError):
            package.main(None, build, [str(take)])
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert sorted(take.parent.iterdir()) == before

    package.main(None, build, [str(take)])
    archive = Path(json.loads(capsys.readouterr().out)["archive"])
    assert sorted(take.parent.iterdir()) == sorted([*before, archive])


def no_hard_links(*_):
    raise PermissionError("this filesystem has no hard links")


def test_a_failed_rename_gives_the_name_back(take, monkeypatch):
    before = sorted(take.parent.iterdir())
    monkeypatch.setattr(os, "link", no_hard_links)

    def refuse(self, target):
        raise PermissionError(target)

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(PermissionError):
        package.main(None, build, [str(take)])
    assert sorted(take.parent.iterdir()) == before


@pytest.mark.parametrize("hard_links", [True, False])
def test_an_existing_archive_is_kept_and_nothing_is_left_beside_it(
    take, capsys, monkeypatch, hard_links
):
    if not hard_links:
        monkeypatch.setattr(os, "link", no_hard_links)
    package.main(None, build, [str(take)])
    archive = Path(json.loads(capsys.readouterr().out)["archive"])
    archive.write_bytes(b"already sent")
    before = sorted(take.parent.iterdir())
    with pytest.raises(FileExistsError):
        package.main(None, build, [str(take)])
    assert archive.read_bytes() == b"already sent"
    assert sorted(take.parent.iterdir()) == before
