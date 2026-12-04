# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Encode real CameraReader frames without CUDA and decode the resulting H.264."""

import json
import os
from pathlib import Path
import subprocess
import time
import tempfile

import pytest


@pytest.mark.parametrize("format_name", ["nv12", "gray8", "bgra8", "rgba8"])
def test_software_access_units(tmp_path, format_name):
    sender = os.environ.get("MEDIA_BRIDGE_SENDER_TEST")
    camera = os.environ.get("MEDIA_BRIDGE_SYNTHETIC_TEST")
    if not sender or not camera:
        pytest.skip("Set sender and synthetic camera executable paths")
    # Unix socket paths must fit sockaddr_un even under deeply nested pytest paths.
    runtime_dir = tempfile.TemporaryDirectory(prefix="mb-", dir="/tmp")
    runtime = Path(runtime_dir.name)
    env = {
        **os.environ,
        "XDG_RUNTIME_DIR": str(runtime),
        "XDG_CONFIG_HOME": str(runtime),
    }
    with (tmp_path / "camera.log").open("w") as log:
        plugin = subprocess.Popen(
            [
                camera,
                f"--camera=encode:width=320,height=240,fps=30,streams=1,format={format_name}",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                result = subprocess.run(
                    [sender, "--list"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=True,
                )
                if "encode/0" in result.stdout:
                    break
                assert plugin.poll() is None, "Synthetic camera exited"
                time.sleep(0.1)
            else:
                pytest.fail("Camera not discoverable")
            recording = tmp_path / "encoded.h264"
            subprocess.run(
                [
                    sender,
                    "--group",
                    "encode",
                    "--stream",
                    "encode/0",
                    "--encoder",
                    "software",
                    "--seconds",
                    "3",
                    "--output",
                    str(recording),
                ],
                env=env,
                check=True,
                capture_output=True,
                timeout=15,
            )
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_frames",
                    "-show_streams",
                    "-of",
                    "json",
                    str(recording),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            decoded = json.loads(result.stdout)
            assert decoded["streams"][0]["codec_name"] == "h264"
            assert decoded["streams"][0]["width"] == 320
            assert decoded["streams"][0]["height"] == 240
            frames = decoded["frames"]
            assert len(frames) > 30
            assert sum(frame["key_frame"] for frame in frames) >= 2
            assert not any(frame["pict_type"] == "B" for frame in frames)
        finally:
            plugin.terminate()
            try:
                plugin.wait(timeout=10)
            except subprocess.TimeoutExpired:
                plugin.kill()
                plugin.wait(timeout=5)
            runtime_dir.cleanup()
