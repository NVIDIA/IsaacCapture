# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import re
import runpy
import sys
from pathlib import Path

import pytest
import zarr
from batch_support import Clock, FakeStream, Recorder, make_episode, make_registry
from data_quality_toolkit.batch_processing.__main__ import _parse_options, main
from data_quality_toolkit.batch_processing.episodes import Episode
from data_quality_toolkit.batch_processing.processes import default_registry
from data_quality_toolkit.batch_processing.processes.inventory import INVENTORY
from data_quality_toolkit.batch_processing.progress import Counts, Progress
from data_quality_toolkit.batch_processing.registry import JobContext, ProcessUnavailable


def test_redirected_progress_prints_stamped_lines_at_an_interval_and_always_at_the_end():
    stream, clock = FakeStream(False), Clock()
    progress = Progress(stream, interval=5.0, clock=clock)
    progress.scan(1, 0)
    clock.now = 1.0
    progress.scan(2, 1)  # throttled
    clock.now = 6.0
    progress.scan(9, 3)
    progress.scan(9, 3, final=True)
    lines = stream.getvalue().splitlines()
    assert len(lines) == 3
    assert all(re.match(r"\d\d:\d\d:\d\d Scanning", line) for line in lines)
    assert "\x1b" not in stream.getvalue()
    assert "9 folders visited  3 episodes found" in lines[-1]


def test_terminal_progress_redraws_in_place_and_message_closes_the_open_line():
    stream, clock = FakeStream(True), Clock()
    progress = Progress(stream, clock=clock)
    counts = Counts(episodes_total=4, episodes_settled=2, jobs_total=8, active=["a e1", "b e2", "c e3", "d e4"])
    counts.outcomes["produced"] = 3
    progress.run(counts)
    clock.now = 0.01
    progress.run(counts)  # throttled at 0.1s on a terminal
    out = stream.getvalue()
    assert out.count("\r\x1b[2K") == 1 and not out.endswith("\n")
    assert "[##########----------] 2/4 episodes  3/8 jobs settled" in out
    assert "active: a e1, b e2, c e3" in out and "d e4" not in out
    progress.message("a warning")
    assert stream.getvalue().endswith("\na warning\n")
    progress.message("another")
    assert stream.getvalue().endswith("a warning\nanother\n")
    progress.run(counts, final=True)
    assert stream.getvalue().endswith("\n") and "active:" not in stream.getvalue().splitlines()[-1]
    clock.now = 1.0
    progress.scan(1, 1)


def test_progress_with_no_episodes_does_not_divide_by_zero_and_defaults_to_stderr(capsys):
    stream = FakeStream(False)
    Progress(stream).run(Counts(), final=True)
    assert "0/0 episodes" in stream.getvalue()
    Progress().message("to stderr")
    assert capsys.readouterr().err == "to stderr\n"


def inventory_context(episode, output_dir):
    return JobContext(episode, {}, {}, output_dir)


def test_inventory_describes_a_real_episode(tmp_path):
    path = make_episode(
        tmp_path / "ep",
        sources={
            "hand": {"times": [1.0, 2.0, 3.0], "sequence": True, "field": "pos"},
            "scene": {"times": [2.0, float("nan"), 1.0, 4.0, 0.25], "receive_time": False},
            "single": {"times": [4.0]},
            "allnan": {"times": [float("nan")]},
        },
        attrs={"label": "t", "n": 3, "nested": [1, 2], "ok": True},
        video=("hand",),
    )
    group = zarr.open_group(str(path), mode="a")
    group.create_group("meta").attrs["x"] = 1  # a group that is not a source
    out = tmp_path / "out"
    out.mkdir()
    result = INVENTORY.run(inventory_context(Episode("ep", path, "r"), out))
    inventory = json.loads((out / "inventory.json").read_text())
    hand, scene = inventory["sources"]["hand"], inventory["sources"]["scene"]
    assert "meta" not in inventory["sources"]
    assert hand == {
        "rows": 3,
        "first_capture_time": 1.0,
        "last_capture_time": 3.0,
        "earliest_capture_time": 1.0,
        "latest_capture_time": 3.0,
        "monotonic": True,
        "has_receive_time": True,
        "has_source_sequence": True,
        "has_video": True,
        "fields": ["pos"],
    }
    assert scene["has_receive_time"] is False and scene["monotonic"] is False and not scene["has_video"]
    assert (scene["first_capture_time"], scene["last_capture_time"]) == (2.0, 0.25)
    assert (scene["earliest_capture_time"], scene["latest_capture_time"]) == (0.25, 4.0)
    assert inventory["sources"]["single"]["monotonic"] is True
    assert inventory["sources"]["allnan"]["first_capture_time"] is None
    assert inventory["sources"]["allnan"]["rows"] == 1
    assert inventory["duration_seconds"] == 4.0 - 0.25
    assert inventory["attributes"] == {"label": "t", "n": 3, "ok": True}
    assert result.coverage == {"duration_seconds": inventory["duration_seconds"], "sources": 4}
    assert result.payloads[0].path == "inventory.json"


def test_cli_accepts_an_option_with_an_empty_value(tmp_path):
    assert _parse_options(["p.x="]) == {"p": {"x": ""}}


def test_inventory_of_an_episode_with_no_rows_has_zero_duration(tmp_path):
    path = make_episode(tmp_path / "ep", sources={"hand": {"times": []}})
    out = tmp_path / "out"
    out.mkdir()
    result = INVENTORY.run(inventory_context(Episode("ep", path, "r"), out))
    assert result.coverage["duration_seconds"] == 0.0
    assert json.loads((out / "inventory.json").read_text())["sources"]["hand"]["rows"] == 0


def test_inventory_of_an_unopenable_episode_is_unavailable(tmp_path):
    broken = tmp_path / "broken"
    broken.mkdir()
    with pytest.raises(ProcessUnavailable, match="episode cannot be opened"):
        INVENTORY.run(inventory_context(Episode("broken", broken, "r"), tmp_path))


def test_cli_lists_processes(capsys):
    assert main(["processes"]) == 0
    out = capsys.readouterr().out
    assert "inventory" in out and "requires: none" in out and "options: none" in out
    assert main(["processes"], make_registry(Recorder())) == 0
    out = capsys.readouterr().out
    assert "requires: base" in out and "'mode': " not in out and "mode='a'" in out
    assert default_registry().names() == sorted(
        [
            "bimanual_placement_fidelity",
            "command_smoothness",
            "conversion_data_quality",
            "hand_articulation_fidelity",
            "inventory",
            "joint_feasibility",
            "joint_quality",
            "minimum_camera_rate",
            "timestamp_integrity",
            "timing",
            "wrist_pose_fidelity",
        ]
    )


def test_cli_run_and_resume_through_main(tmp_path, capsys):
    root = tmp_path / "rec"
    make_episode(root / "e1", video=("cam",))
    make_episode(root / "e2")
    work = tmp_path / "work"
    argv = [
        "run",
        str(root),
        "--process",
        "inventory",
        "--work-dir",
        str(work),
        "--run-id",
        "r1",
        "--workers",
        "1",
    ]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "run r1 complete" in out
    summary = json.loads((work / "runs" / "r1" / "summary.json").read_text())
    assert summary["outcomes"]["produced"] == 2
    assert main(["resume", "r1", "--work-dir", str(work), "--retries", "1"]) == 0
    assert "complete" in capsys.readouterr().out
    assert main([*argv[:-2], "--run-id", "r2"]) == 0
    assert json.loads((work / "runs" / "r2" / "summary.json").read_text())["outcomes"]["reused"] == 2


def test_cli_options_reach_the_process(tmp_path, capsys):
    root = tmp_path / "rec"
    make_episode(root / "e1")
    work = tmp_path / "work"
    argv = ["run", str(root), "--process", "mid", "--work-dir", str(work), "--run-id", "r1"]
    registry = make_registry(Recorder())
    assert main([*argv, "--option", "mid.mode=z", "--option", "mid.flag=true"], registry) == 0
    summary = json.loads((work / "runs" / "r1" / "summary.json").read_text())
    artifact = summary["episodes"]["e1"]["jobs"]["mid"]["artifact"]
    body = (Path(artifact) / "mid.txt").read_text()
    assert "'mode': 'z'" in body and "'flag': True" in body


@pytest.mark.parametrize("option", ["noequals", "nodot=1", ".x=1", "p.=1", "p.x"])
def test_cli_rejects_a_malformed_option(tmp_path, capsys, option):
    argv = ["run", str(tmp_path), "--process", "solo", "--work-dir", str(tmp_path / "w"), "--option", option]
    assert main(argv, make_registry(Recorder())) == 2
    assert "--option must look like process.option=value" in capsys.readouterr().err


def test_cli_unknown_process_and_empty_tree_exit_with_usage_status(tmp_path, capsys):
    registry = make_registry(Recorder())
    work = str(tmp_path / "w")
    assert main(["run", str(tmp_path), "--process", "nope", "--work-dir", work], registry) == 2
    assert "unknown process" in capsys.readouterr().out
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["run", str(empty), "--process", "solo", "--work-dir", work], registry) == 2
    assert "no episodes found" in capsys.readouterr().out


def test_cli_runs_as_a_module(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["episode-batch", "processes"])
    sys.modules.pop("data_quality_toolkit.batch_processing.__main__", None)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("data_quality_toolkit.batch_processing.__main__", run_name="__main__")
    assert exit_info.value.code == 0
    assert "inventory" in capsys.readouterr().out


def test_inventory_end_to_end_marks_an_unopenable_episode_unavailable(tmp_path, capsys):
    root = tmp_path / "rec"
    make_episode(root / "good")
    bad = make_episode(root / "bad")
    (bad / "zarr.json").write_text('{"zarr_format": 3, "node_type": "array"}')  # scans, but is no group
    work = tmp_path / "work"
    assert main(["run", str(root), "--process", "inventory", "--work-dir", str(work), "--run-id", "r1"]) == 0
    summary = json.loads((work / "runs" / "r1" / "summary.json").read_text())
    assert summary["episodes"]["bad"]["jobs"]["inventory"]["outcome"] == "unavailable"
    assert summary["episodes"]["good"]["jobs"]["inventory"]["outcome"] == "produced"
