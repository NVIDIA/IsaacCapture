# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Discovery, numeric reads, criteria, gates and the inventory process never open an MP4 or import PyAV."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
from data_quality_toolkit import sdk
from data_quality_toolkit.batch_processing.__main__ import main
from data_quality_toolkit.sdk.readers import human1m
from sdk_support import Ep, clean_times, profile, write_delivery

TOOLKIT_PARENT = Path(__file__).resolve().parents[3]


def delivery_with_unreadable_videos(root):
    """Two shards whose every video file is placeholder bytes that no decoder could read."""
    write_delivery(
        root,
        {
            "a": [Ep("a1", times=clean_times()), Ep("a2", times=clean_times())],
            "b": [Ep("b1", times=clean_times())],
        },
        mp4_stubs=True,
    )
    assert len(list(root.rglob("*.mp4"))) == 4
    return root


def test_the_sdk_never_opens_an_mp4(tmp_path, mp4_spy):
    root = delivery_with_unreadable_videos(tmp_path / "d")
    mp4_spy.clear()
    dataset = sdk.open_dataset(root, profile(60.0))
    for ref in dataset.episodes:
        assert human1m.read(ref).timestamps["observation"].dtype == np.float64
    for runner in (dataset.get_criterion("timestamp_integrity"), dataset.get_criterion("minimum_camera_rate")):
        asyncio.run(runner.run(shard_id="a"))
    asyncio.run(dataset.get_gate("timing").run(episode_id="b1"))
    assert mp4_spy == []


def test_the_batch_run_including_inventory_never_opens_an_mp4(tmp_path, mp4_spy):
    root = delivery_with_unreadable_videos(tmp_path / "d")
    mp4_spy.clear()
    argv = ["run", str(root), "--work-dir", str(tmp_path / "w"), "--process", "inventory", "--process", "timing"]
    assert main([*argv, "--run-id", "r1"]) == 0
    assert mp4_spy == []
    summary = json.loads((tmp_path / "w" / "runs" / "r1" / "summary.json").read_text())
    assert summary["outcomes"]["failed"] == 0


def test_a_fresh_interpreter_never_imports_av(tmp_path):
    root = delivery_with_unreadable_videos(tmp_path / "d")
    script = textwrap.dedent(
        """
        import asyncio, sys
        from data_quality_toolkit import sdk
        from data_quality_toolkit.batch_processing.__main__ import main
        dataset = sdk.open_dataset(sys.argv[1])
        asyncio.run(dataset.get_gate("timing").run(shard_id="a"))
        argv = ["run", sys.argv[1], "--work-dir", sys.argv[2], "--process", "inventory", "--process", "timing"]
        assert main(argv) == 0
        assert "av" not in sys.modules and "cv2" not in sys.modules
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(root), str(tmp_path / "w")],
        env={"PYTHONPATH": str(TOOLKIT_PARENT), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert done.returncode == 0, done.stderr
