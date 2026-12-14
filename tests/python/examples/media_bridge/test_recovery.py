# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in real LiveKit test: terminal room loss and camera process restart."""

import asyncio
import os
from pathlib import Path
import tempfile
import time

import pytest


def test_supervised_video_recovers(monkeypatch):
    bundle = os.environ.get("MEDIA_BRIDGE_LIVEKIT_BUNDLE_TEST")
    if not bundle or not os.environ.get("MEDIA_BRIDGE_RUN_TEST"):
        pytest.skip("Set the LiveKit bundle and native supervisor/sender test paths")
    monkeypatch.setenv("SSL_CERT_FILE", str(Path(bundle) / "host/ca.crt"))
    asyncio.run(recover(Path(bundle)))


async def recover(bundle):
    from livekit import api, rtc
    import yaml

    url = os.environ["MEDIA_BRIDGE_LIVEKIT_URL_TEST"]
    camera_path = os.environ["MEDIA_BRIDGE_SYNTHETIC_TEST"]
    sender_path = os.environ["MEDIA_BRIDGE_SENDER_TEST"]
    runner_path = os.environ["MEDIA_BRIDGE_RUN_TEST"]
    cfg = yaml.safe_load((bundle / "host/livekit.yaml").read_text())
    key, secret = next(iter(cfg["keys"].items()))
    room_name = "operations-test-" + str(time.time_ns())

    def token(identity):
        return (
            api.AccessToken(key, secret)
            .with_identity(identity)
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=room_name,
                    can_publish=True,
                    can_subscribe=True,
                    can_publish_data=True,
                )
            )
            .to_jwt()
        )

    with tempfile.TemporaryDirectory(prefix="mb-operations-") as directory:
        root = Path(directory)
        publisher_token = root / "video.token"
        publisher_token.write_text(token("operations-camera"))
        publisher_token.chmod(0o600)
        profile = root / "sender.yaml"
        profile.write_text(
            yaml.safe_dump(
                {
                    "group": ["operations"],
                    "stream": ["operations/0"],
                    "track-map": {"operations/0": "recorder.color"},
                    "encoder": "software",
                    "seconds": 60,
                    "camera-timeout": 2,
                    "url": url,
                    "token-file": "video.token",
                    "transport-plugin": os.environ["MEDIA_BRIDGE_TRANSPORT_TEST"],
                    "ca-file": str(bundle / "host/ca.crt"),
                }
            )
        )
        env = {**os.environ, "XDG_RUNTIME_DIR": str(root), "XDG_CONFIG_HOME": str(root)}
        reader, duplicate = rtc.Room(), rtc.Room()
        tasks, sessions = [], {}

        async def frames(track):
            stream = rtc.VideoStream(track)
            try:
                async for event in stream:
                    # Inspect decoded events; a new subscription alone does not prove recovery.
                    assert (event.frame.width, event.frame.height) == (320, 240)
                    sessions[track.sid] += 1
            finally:
                await stream.aclose()

        @reader.on("track_subscribed")
        def subscribed(track, publication, participant):
            if track.kind == rtc.TrackKind.KIND_VIDEO:
                assert publication.name == "recorder.color"
                sessions[track.sid] = 0
                tasks.append(asyncio.create_task(frames(track)))

        async def session_after(count):
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                if len(sessions) > count and list(sessions.values())[-1] >= 30:
                    return len(sessions)
                await asyncio.sleep(0.1)
            raise AssertionError(f"Video did not recover: {sessions}")

        camera = runner = None
        with (
            (root / "camera.log").open("w") as camera_log,
            (root / "supervisor.log").open("w") as run_log,
        ):

            async def start_camera():
                return await asyncio.create_subprocess_exec(
                    camera_path,
                    "--camera=operations:width=320,height=240,fps=30,streams=1,format=nv12",
                    env=env,
                    stdout=camera_log,
                    stderr=asyncio.subprocess.STDOUT,
                )

            try:
                camera = await start_camera()
                await asyncio.wait_for(
                    reader.connect(url, token("operations-reader")), timeout=15
                )
                runner = await asyncio.create_subprocess_exec(
                    runner_path,
                    "--sender",
                    sender_path,
                    "--config",
                    str(profile),
                    "--seconds",
                    "80",
                    "--restart-attempts",
                    "8",
                    env=env,
                    stdout=run_log,
                    stderr=asyncio.subprocess.STDOUT,
                )
                before = await session_after(0)
                # A duplicate identity forces a terminal room disconnect, not a brief ICE interruption.
                await asyncio.wait_for(
                    duplicate.connect(url, token("operations-camera")), timeout=15
                )
                await asyncio.wait_for(duplicate.disconnect(), timeout=10)
                after_disconnect = await session_after(before)
                camera.terminate()
                await asyncio.wait_for(camera.wait(), timeout=5)
                await asyncio.sleep(2)
                camera = await start_camera()
                await session_after(after_disconnect)
                assert runner.returncode is None
                print(f"Recovered video sessions: {list(sessions.values())}")
            finally:
                for proc in (runner, camera):
                    if proc and proc.returncode is None:
                        proc.terminate()
                        try:
                            await asyncio.wait_for(proc.wait(), timeout=8)
                        except asyncio.TimeoutError:
                            proc.kill()
                            await proc.wait()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await asyncio.wait_for(reader.disconnect(), timeout=10)
                await asyncio.wait_for(duplicate.disconnect(), timeout=10)
                run_log.flush()
                print((root / "supervisor.log").read_text())
