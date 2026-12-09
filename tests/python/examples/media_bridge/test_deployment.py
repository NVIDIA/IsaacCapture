# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise remote staging cleanup through local SSH/rsync stand-ins."""

import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize("exit_code", [0, 3])
def test_deployment_preserves_recording_and_removes_credentials(tmp_path, exit_code):
    remote = tmp_path / "remote"
    remote.mkdir()
    tools = tmp_path / "bin"
    tools.mkdir()
    ssh = tools / "ssh"
    ssh.write_text('#!/bin/bash\nexec bash -c "${!#}"\n')
    rsync = tools / "rsync"
    rsync.write_text(
        "#!/usr/bin/env python3\n"
        "import shutil, sys\n"
        "shutil.copytree(sys.argv[-2], sys.argv[-1].split(':', 1)[1], dirs_exist_ok=True)\n"
    )
    for path in (ssh, rsync):
        path.chmod(0o700)
    supervisor = (
        remote
        / "IsaacTeleop/build-media-bridge/examples/media_bridge/supervisor/media_bridge_run"
    )
    supervisor.parent.mkdir(parents=True)
    supervisor.write_text(
        '#!/bin/bash\nprintf video > "$CLIENT_BUNDLE/take.h264.segment"\n'
        f"exit {exit_code}\n"
    )
    supervisor.chmod(0o700)
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "sender.yaml").write_text("output: take.h264\n")
    (profile / "video.token").write_text("test-token")
    (profile / "connection.env").write_text("export LIVEKIT_URL=wss://test\n")
    script = (
        Path(__file__).resolve().parents[4]
        / "examples/media_bridge/tools/deploy_and_run.sh"
    )
    result = subprocess.run(
        ["bash", str(script), "--client", "user@client", "--profile-dir", str(profile)],
        env={
            **os.environ,
            "HOME": str(remote),
            "PATH": f"{tools}:{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == exit_code, result.stderr
    staging = list((remote / ".cache").glob("media-bridge-deploy.*"))
    assert len(staging) == 1
    assert [p.name for p in staging[0].iterdir()] == ["take.h264.segment"]
    assert (staging[0] / "take.h264.segment").read_text() == "video"
    assert (profile / "video.token").read_text() == "test-token"
