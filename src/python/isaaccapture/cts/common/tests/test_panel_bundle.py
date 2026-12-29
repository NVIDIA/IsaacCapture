# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The shared submission bundle, fed what a schema package would supply."""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import zipfile

import pytest

from cts_common.checks.base import Attribution, Severity, Status
from cts_common.frames import SourceMetadata
from cts_common.labels import StepTimeline
from cts_common.panel import bundle
from cts_common.panel.sample import Sample
from cts_common.panel.status import grouped
from cts_common.report import CheckResult, Report, aggregate

METADATA = SourceMetadata(
    schema_name="core.ExampleRecord",
    schema_encoding="flatbuffer",
    schema_data=None,
    message_encoding="flatbuffer",
    topic="example",
    profile=None,
    channel_found=True,
)


def result(name: str, group: str, status: Status) -> CheckResult:
    return CheckResult(
        name=name,
        group=group,
        severity=Severity.HARD,
        attribution=Attribution.DEVICE,
        summary="",
        status=status,
        detail="",
        measurements={"peak": float("inf")},
    )


def report_of(*results: CheckResult) -> Report:
    return Report(
        source="take.mcap",
        frames=3,
        metadata=METADATA,
        results=results,
        verdict=aggregate(results),
    )


def sample(t_s: float, interval_ms: float | None, valid: int) -> Sample:
    return Sample(
        sequence=0,
        t_s=t_s,
        positions=(None,) * 3,
        valid=(True,) * valid + (False,) * (3 - valid),
        interval_ms=interval_ms,
        step=None,
    )


def packed_report(data: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        [name] = [n for n in archive.namelist() if n.endswith("/report.json")]
        return json.loads(archive.read(name))


def test_the_series_and_groups_are_packed_as_the_schema_supplies_them(tmp_path):
    recording = tmp_path / "take.mcap"
    recording.write_bytes(b"opaque")
    report = report_of(
        result("a.first", "one", Status.PASS), result("b.second", "two", Status.FAIL)
    )
    groups = grouped(report, (("two", "Second"), ("one", "First")))
    series = {"either": {"t_ms": [0.0], "rate_hz": [None], "valid": [3]}}

    name, data = bundle.build(
        report, recording, None, groups=groups, series=series, package=tmp_path
    )

    payload = packed_report(data)
    assert name == "take.fail.zip"
    assert payload["series"] == series
    assert payload["groups"] == [
        {"code": "two", "title": "Second", "checks": ["b.second"]},
        {"code": "one", "title": "First", "checks": ["a.first"]},
    ]
    assert payload["checks"][0]["measurements"] == {"peak": None}


def test_the_series_is_columnar_and_nulls_a_rate_it_cannot_state():
    samples = (sample(0.0, None, 3), sample(0.02, 20.0, 2), sample(0.02, 0.0, 1))
    assert bundle.series(samples) == {
        "t_ms": [0.0, 20.0, 20.0],
        "rate_hz": [None, 50.0, None],
        "valid": [3, 2, 1],
    }


def test_companions_that_are_not_there_are_named_not_raised(tmp_path):
    recording = tmp_path / "take.mcap"
    recording.write_bytes(b"opaque")
    (tmp_path / "take.log").write_text("log")
    present, missing = bundle.companions(recording)
    assert present == [tmp_path / "take.log"]
    assert missing == ["take.labels.json", "take.json"]


def test_the_tool_block_is_null_where_git_cannot_answer(tmp_path):
    assert bundle.tool(4, tmp_path) == {"commit": None, "dirty": None, "checks": 4}


def _repo_with_suite_and_common(root):
    def git(*args):
        subprocess.run(
            ("git", "-C", str(root), "-c", "commit.gpgsign=false", *args),
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    git("config", "user.email", "cts@example.com")
    git("config", "user.name", "cts")
    for name in ("suite", "common"):
        (root / name).mkdir()
        (root / name / "module.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    return root / "suite", root / "common"


@pytest.mark.parametrize(
    ("edited", "dirty"), [(None, False), ("suite", True), ("common", True)]
)
def test_uncommitted_shared_code_marks_the_tool_dirty(
    tmp_path, monkeypatch, edited, dirty
):
    suite, common = _repo_with_suite_and_common(tmp_path)
    monkeypatch.setattr(bundle, "COMMON", common, raising=False)
    if edited is not None:
        (tmp_path / edited / "module.py").write_text("x = 2\n")
    assert bundle.tool(4, suite)["dirty"] is dirty


@pytest.fixture
def take(tmp_path):
    recording = tmp_path / "take.mcap"
    recording.write_bytes(b"opaque")
    (tmp_path / "take.labels.json").write_text("{}")
    (tmp_path / "take.json").write_text("provenance")
    return recording


def test_the_private_copy_is_the_take_as_it_was_opened(take):
    with bundle.private_copy(take) as (recording, labels):
        folder = recording.parent
        for path in take.parent.iterdir():
            path.unlink()
        assert recording.read_bytes() == b"opaque"
        assert labels.read_text() == "{}"
        present, missing = bundle.companions(recording)
        assert (folder / "take.json") in present and "take.log" in missing
    assert not folder.exists()


def test_labels_that_were_not_there_when_the_take_was_opened_stay_out(take):
    sidecar = take.with_suffix(".labels.json")
    sidecar.unlink()
    with bundle.private_copy(take) as (recording, labels):
        sidecar.write_text("{}")
        assert labels is None
        assert "take.labels.json" in bundle.companions(recording)[1]


@pytest.mark.parametrize("name", ["take.json", "take.mcap", "report.json"])
def test_two_files_of_one_name_are_not_packed(take, tmp_path, name):
    elsewhere = tmp_path / "elsewhere" / name
    elsewhere.parent.mkdir()
    elsewhere.write_text('{"steps": []}')
    with bundle.private_copy(take, elsewhere) as (recording, labels):
        assert labels.read_text() == '{"steps": []}'
        assert recording.read_bytes() == b"opaque"
        with pytest.raises(FileExistsError, match=name):
            bundle.build(
                report_of(result("a.first", "one", Status.PASS)),
                recording,
                StepTimeline.load(labels),
                groups=(),
                series={},
                package=tmp_path,
            )


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="needs POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_closing_the_terminal_removes_the_private_copy(take, tmp_path, name):
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    code = (
        "import sys, time\n"
        "from cts_common.panel.bundle import private_copy\n"
        "with private_copy(sys.argv[1]):\n"
        "    print('open', flush=True)\n"
        "    time.sleep(60)\n"
    )
    child = subprocess.Popen(
        (sys.executable, "-c", code, str(take)),
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "TMPDIR": str(temporary),
        },
        stdout=subprocess.PIPE,
        text=True,
    )
    with child:
        assert child.stdout.readline() == "open\n"
        assert list(temporary.iterdir())
        child.send_signal(getattr(signal, name))
        assert child.wait(timeout=30) == 128 + getattr(signal, name)
    assert not list(temporary.iterdir())
