# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import re
import runpy
import sys
from pathlib import Path

import pytest
from batch_support import Clock, FakeStream, Recorder, make_episode, make_registry
from data_quality_toolkit.batch_processing.__main__ import _parse_options, main
from data_quality_toolkit.batch_processing.episodes import scan
from data_quality_toolkit.batch_processing.processes import default_registry
from data_quality_toolkit.batch_processing.processes.inventory import INVENTORY
from data_quality_toolkit.batch_processing.progress import Counts, Progress
from data_quality_toolkit.batch_processing.registry import JobContext, ProcessUnavailable
from sdk_support import Ep, write_shard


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


def run_inventory(shard, episode_id, out):
    ref = next(e for e in scan(shard).episodes if e.episode_id == episode_id)
    out.mkdir(exist_ok=True)
    return INVENTORY.run(inventory_context(ref, out)), json.loads((out / "inventory.json").read_text())


def test_inventory_describes_a_packed_episode_without_opening_a_video(tmp_path):
    hands = ("observation.state.hand_left_cam", "left_hand_confidence")
    shard = write_shard(
        tmp_path / "s",
        [Ep("first", times=[1.0, 2.0, 3.0]), Ep("second", times=[4.0, 2.0, 2.5, 5.0], unavailable=hands)],
        mp4_stubs=True,
    )
    result, inventory = run_inventory(shard, "second", tmp_path / "out")
    assert inventory["episode_id"] == "second" and inventory["frame_count"] == 4
    assert inventory["unavailable_fields"] == sorted(hands)
    assert "timestamp" in inventory["observations"] and "left_hand_confidence" in inventory["observations"]
    assert inventory["delivered_time"] == {"first": 4.0, "last": 5.0, "min": 2.0, "max": 5.0, "monotonic": False}
    assert inventory["duration_seconds"] == 3.0
    assert set(inventory["views"]) == {"observation.images.main", "observation.images.wrist_left"}
    view = inventory["views"]["observation.images.main"]
    assert view["frame_count"] == 4 and view["segment_end_s"] > view["segment_start_s"]
    assert isinstance(inventory["metadata"], dict)
    assert result.coverage == {"duration_seconds": 3.0, "views": 2, "frames": 4}
    assert result.payloads[0].path == "inventory.json"


def test_inventory_marks_a_monotonic_episode_and_skips_non_finite_times(tmp_path):
    shard = write_shard(
        tmp_path / "s",
        [Ep("clean", times=[0.0, 0.5, 1.0]), Ep("nan", times=[float("nan"), 1.0, 3.0, float("inf")])],
    )
    _, clean = run_inventory(shard, "clean", tmp_path / "o1")
    _, nan = run_inventory(shard, "nan", tmp_path / "o2")
    assert clean["delivered_time"]["monotonic"] is True and clean["duration_seconds"] == 1.0
    assert (nan["delivered_time"]["first"], nan["delivered_time"]["last"]) == (1.0, 3.0)


def test_inventory_of_an_episode_with_no_rows_has_zero_duration(tmp_path):
    shard = write_shard(tmp_path / "s", [Ep("empty", frames=0, times=[])])
    result, inventory = run_inventory(shard, "empty", tmp_path / "out")
    assert result.coverage["duration_seconds"] == 0.0 and inventory["delivered_time"]["first"] is None


def test_inventory_never_opens_a_video_file(tmp_path, mp4_spy):
    shard = write_shard(tmp_path / "s", [Ep("a", frames=4)], mp4_stubs=True)
    mp4_spy.clear()  # writing the placeholders is not reading them
    run_inventory(shard, "a", tmp_path / "out")
    assert mp4_spy == []


def test_inventory_of_an_unreadable_shard_is_unavailable(tmp_path):
    shard = write_shard(tmp_path / "s", [Ep("a")])
    ref = scan(shard).episodes[0]
    (shard / "meta" / "info.json").unlink()
    with pytest.raises(ProcessUnavailable, match="episode cannot be read"):
        INVENTORY.run(inventory_context(ref, tmp_path))


def test_cli_accepts_an_option_with_an_empty_value():
    assert _parse_options(["p.x="]) == {"p": {"x": ""}}


def test_cli_lists_processes(capsys):
    assert main(["processes"]) == 0
    out = capsys.readouterr().out
    assert "inventory" in out and "requires: none" in out and "options: none" in out
    assert main(["processes"], make_registry(Recorder())) == 0
    out = capsys.readouterr().out
    assert "requires: base" in out and "'mode': " not in out and "mode='a'" in out
    assert default_registry().names() == [
        "command_smoothness",
        "hand_articulation_fidelity",
        "inventory",
        "joint_feasibility",
        "joint_quality",
        "minimum_camera_rate",
        "no_mock_data",
        "real_data",
        "timestamp_integrity",
        "timing",
        "wrist_pose_fidelity",
    ]


def test_cli_run_and_resume_through_main(tmp_path, capsys):
    root = tmp_path / "rec"
    make_episode(root / "e1", video=True)
    make_episode(root / "e2")
    work = tmp_path / "work"
    argv = ["run", str(root), "--process", "inventory", "--work-dir", str(work)]
    argv += ["--run-id", "r1", "--workers", "1"]
    assert main(argv) == 0
    assert "run r1 complete" in capsys.readouterr().out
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
    assert main([*argv, "--option", "mid.mode=z", "--option", "mid.flag=true"], make_registry(Recorder())) == 0
    summary = json.loads((work / "runs" / "r1" / "summary.json").read_text())
    body = (Path(summary["episodes"]["e1"]["jobs"]["mid"]["artifact"]) / "mid.txt").read_text()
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


def test_inventory_end_to_end_marks_an_unreadable_episode_unavailable_and_others_produced(tmp_path):
    root = tmp_path / "rec"
    make_episode(root / "good")
    make_episode(root / "bad")
    work = tmp_path / "work"
    argv = ["run", str(root), "--process", "inventory", "--work-dir", str(work), "--run-id", "r1"]
    assert main(argv) == 0
    (root / "bad" / "meta" / "info.json").unlink()
    assert main(["resume", "r1", "--work-dir", str(work)]) == 1
    jobs = json.loads((work / "runs" / "r1" / "summary.json").read_text())["episodes"]
    assert jobs["bad"]["jobs"]["inventory"]["outcome"] == "failed"
    assert jobs["good"]["jobs"]["inventory"]["outcome"] in ("produced", "reused")
