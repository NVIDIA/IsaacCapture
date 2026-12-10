# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A fresh interpreter imports the writer without any capture-stack module and writes a shard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTS_DIR = Path(__file__).resolve().parent
FORBIDDEN = ("egocap", "recording_service", "capture_server")

WRITE_SHARD = """
import json, sys
from pathlib import Path
sys.path.insert(0, {tests!r})
from data_quality_toolkit.humanm1.writer import begin_shard
from data_quality_toolkit.humanm1.types import ShardConfig
from support import *

banned = {banned!r}
leaked = sorted(m for m in sys.modules if any(m == b or m.startswith(b + ".") for b in banned))
config = ShardConfig("collection", FPS, {{MAIN: VIEWS[MAIN]}})
findings = []
shard = begin_shard({dest!r}, config, on_validation=findings.append)
cal = calibration()
cal["views"] = {{MAIN: cal["views"][MAIN]}}
episode = shard.begin_episode(metadata("ep-1"), cal)
write_frames(episode, 4)
path = episode.reserve_video_path(MAIN, (WIDTH, HEIGHT), "h264")
encode_mp4(path, [pattern(MAIN, i) for i in range(4)])
episode.submit_video_file(MAIN, 4)
episode.end_episode()
shard.end_shard()
published = (Path({dest!r}) / "meta" / "info.json").is_file()
print(json.dumps({{"leaked": leaked, "published": published, "findings": len(findings)}}))
"""

HEAVY = "print(sorted(x for x in ('pyarrow', 'cv2') if x in sys.modules))"
PROBE = "import sys, data_quality_toolkit.humanm1; " + HEAVY


def run_python(code: str, cwd: Path) -> str:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().splitlines()[-1]


def test_writer_imports_no_capture_modules_and_writes_a_shard(tmp_path):
    dest = tmp_path / "shard"
    code = WRITE_SHARD.format(tests=str(TESTS_DIR), banned=FORBIDDEN, dest=str(dest))
    result = json.loads(run_python(code, tmp_path))
    assert result == {"leaked": [], "published": True, "findings": 0}
    assert (dest / "meta" / "info.json").is_file()
    assert json.loads((dest / "meta" / "info.json").read_text())["total_frames"] == 4


def test_package_import_alone_loads_no_arrow_or_opencv(tmp_path):
    assert run_python(PROBE, tmp_path) == "[]"


def test_writer_package_import_alone_loads_no_arrow_or_opencv(tmp_path):
    code = "import sys, data_quality_toolkit.humanm1.writer; " + HEAVY
    assert run_python(code, tmp_path) == "[]"
