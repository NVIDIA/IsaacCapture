# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in Jetson processing-to-NVENC tests using an isolated synthetic camera."""

import json
import os
import struct
import subprocess
import tempfile
import time

import pytest


def write_test_table(path):
    """A deliberately invalid sampling location tests range-correct border fill."""
    payload = struct.pack("<ff", -1, -1) * (320 * 240)
    checksum = 0xCBF29CE484222325
    for byte in payload:
        checksum = ((checksum ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
    path.write_bytes(
        struct.pack("<8s6I2Q", b"ICRMAP01", 48, 320, 240, 320, 240, 0, checksum, 0)
        + payload
    )


@pytest.fixture
def processing_camera(tmp_path):
    sender = os.environ.get("MEDIA_BRIDGE_PROCESSING_SENDER_TEST")
    camera = os.environ.get("MEDIA_BRIDGE_SYNTHETIC_TEST")
    if not sender or not camera:
        pytest.skip("Set V4L2 processing sender and synthetic camera executable paths")
    with tempfile.TemporaryDirectory(prefix="mb-gpu-", dir="/tmp") as runtime:
        env = {**os.environ, "XDG_RUNTIME_DIR": runtime, "XDG_CONFIG_HOME": runtime}
        with (tmp_path / "camera.log").open("w") as log:
            plugin = subprocess.Popen(
                [
                    camera,
                    "--camera=process:width=320,height=240,fps=30,streams=2,format=nv12",
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    listed = subprocess.run(
                        [sender, "--list"],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=5,
                        check=True,
                    )
                    # The synthetic backend names a stereo pair left/right, not 0/1.
                    if "process/right" in listed.stdout:
                        break
                    assert plugin.poll() is None
                    time.sleep(0.1)
                else:
                    pytest.fail("Synthetic camera not discoverable")
                yield sender, env
            finally:
                plugin.terminate()
                try:
                    plugin.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    plugin.kill()
                    plugin.wait(timeout=5)


@pytest.mark.parametrize("full", [False, True])
def test_rectify_downscale_encode(processing_camera, tmp_path, full):
    sender, env = processing_camera
    table = tmp_path / "fill.remap"
    write_test_table(table)
    recording = tmp_path / "processed.h264"
    subprocess.run(
        [
            sender,
            "--group",
            "process",
            "--stream",
            "process/left",
            "--seconds",
            "2",
            "--gpu-step",
            f"process/left:rectify={table}",
            "--gpu-step",
            "box-downscale=2",
            "--color-range",
            "full" if full else "limited",
            "--output",
            str(recording),
        ],
        env=env,
        check=True,
        capture_output=True,
        timeout=20,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(recording)],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"]) == (160, 120)
    assert stream["color_range"] == ("pc" if full else "tv")
    frame = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(recording),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuvj420p" if full else "yuv420p",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    assert len(frame) == 160 * 120 * 3 // 2
    assert max(abs(value - (0 if full else 16)) for value in frame[: 160 * 120]) <= 2
    assert max(abs(value - 128) for value in frame[160 * 120 :]) <= 2


@pytest.mark.parametrize(
    "steps,selection,reason",
    [
        (["rectify=missing.remap"], ["--all-streams"], "explicit stream"),
        (
            ["absent:box-downscale=2"],
            ["--stream", "process/left"],
            "Unknown processing stream",
        ),
        (["box-downscale=0"], ["--stream", "process/left"], "divisor"),
        (["rectify=missing.remap"], ["--stream", "process/left"], "remap"),
        (["not-a-step"], ["--stream", "process/left"], "unknown GPU step"),
    ],
)
def test_refuses_bad_processing(processing_camera, tmp_path, steps, selection, reason):
    sender, env = processing_camera
    command = [sender, "--group", "process", *selection, "--seconds", "1"]
    # A deliberately unusable URL proves validation precedes any room connection.
    token = tmp_path / "token"
    token.write_text("not-a-real-token")
    command += ["--output", str(tmp_path / "out.h264")]
    if "--all-streams" in selection:
        command += [
            "--url",
            "wss://127.0.0.1:1",
            "--token-file",
            str(token),
            "--transport-plugin",
            "/unused-before-validation.so",
        ]
        command = (
            command[: command.index("--output")]
            + command[command.index("--output") + 2 :]
        )
    for step in steps:
        command += ["--gpu-step", step]
    result = subprocess.run(
        command, env=env, capture_output=True, text=True, timeout=10, check=False
    )
    assert result.returncode != 0
    assert reason in result.stderr
