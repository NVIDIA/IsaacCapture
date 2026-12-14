# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in local server test using egocap's actual clock client and video metadata."""

import asyncio
import os
import json
import tempfile
import pathlib
import time
import pytest
from repo_paths import repo_root


@pytest.mark.parametrize("timestamp_basis", ["sdk-ready", "capture"])
def test_video_and_recorder_clock_share_identity(monkeypatch, timestamp_basis):
    bundle = os.environ.get("MEDIA_BRIDGE_LIVEKIT_BUNDLE_TEST")
    if not bundle:
        pytest.skip(
            "Set MEDIA_BRIDGE_LIVEKIT_BUNDLE_TEST to a running test server's bundle"
        )
    monkeypatch.syspath_prepend(str(repo_root() / "examples/egocap/backend"))
    monkeypatch.setenv("SSL_CERT_FILE", str(pathlib.Path(bundle) / "host/ca.crt"))
    asyncio.run(run_test(pathlib.Path(bundle), timestamp_basis))


async def run_test(bundle, timestamp_basis):
    from livekit import api, rtc
    import yaml

    from egocap_web.livekit_clock_sync import ClockSyncClient

    sender_path = os.environ["MEDIA_BRIDGE_SENDER_TEST"]
    camera_path = os.environ["MEDIA_BRIDGE_SYNTHETIC_TEST"]
    transport_path = os.environ["MEDIA_BRIDGE_TRANSPORT_TEST"]
    url = os.environ["MEDIA_BRIDGE_LIVEKIT_URL_TEST"]
    with tempfile.TemporaryDirectory(prefix="mb-recorder-") as tmp:
        tmp = pathlib.Path(tmp)
        cfg = yaml.safe_load((bundle / "host/livekit.yaml").read_text())
        key, secret = next(iter(cfg["keys"].items()))
        roomname = "recorder-compat-" + str(time.time_ns())

        def token(identity):
            return (
                api.AccessToken(key, secret)
                .with_identity(identity)
                .with_grants(
                    api.VideoGrants(
                        room_join=True,
                        room=roomname,
                        can_publish=True,
                        can_subscribe=True,
                        can_publish_data=True,
                    )
                )
                .to_jwt()
            )

        pub = tmp / "publisher.token"
        pub.write_text(token("compat-camera"))
        pub.chmod(0o600)
        env = {
            **os.environ,
            "XDG_RUNTIME_DIR": str(tmp),
            "XDG_CONFIG_HOME": str(tmp),
            "SSL_CERT_FILE": str(bundle / "host/ca.crt"),
        }
        room = rtc.Room()
        tasks = []
        counts = {"frames": 0, "metadata": 0, "clock_replies": 0}
        timestamps = []
        reply_identities = set()

        async def frames(track):
            stream = rtc.VideoStream(track)
            try:
                async for event in stream:
                    counts["frames"] += 1
                    if getattr(event, "metadata", None):
                        counts["metadata"] += 1
                        timestamps.append(event.metadata.user_timestamp)
            finally:
                await stream.aclose()

        @room.on("track_subscribed")
        def sub(track, pub, participant):
            if track.kind == rtc.TrackKind.KIND_VIDEO:
                tasks.append(asyncio.create_task(frames(track)))

        @room.on("data_received")
        def data(p):
            if p.topic == "isaaccapture.clock-sync" and len(p.data) == 29:
                reply_identities.add(p.participant.identity)
                counts["clock_replies"] += 1

        log = (tmp / "sender.log").open("w")
        camlog = (tmp / "camera.log").open("w")
        # Blocking subprocess management would distort the clock exchange under test.
        camera = await asyncio.create_subprocess_exec(
            *[
                camera_path,
                "--camera=compat:width=320,height=240,fps=30,streams=1,format=nv12",
            ],
            env=env,
            stdout=camlog,
            stderr=asyncio.subprocess.STDOUT,
        )
        sender = None
        clock = None
        try:
            await asyncio.sleep(1)
            await asyncio.wait_for(
                room.connect(url, token("compat-recorder")), timeout=15
            )
            clock = ClockSyncClient(room, "compat-camera", interval_s=0.2)
            clock.start()
            sender = await asyncio.create_subprocess_exec(
                *[
                    sender_path,
                    "--group",
                    "compat",
                    "--all-streams",
                    "--seconds",
                    "16",
                    "--encoder",
                    "software",
                    "--url",
                    url,
                    "--token-file",
                    str(pub),
                    "--transport-plugin",
                    transport_path,
                    "--timestamp",
                    timestamp_basis,
                    "--clock-peer",
                    "compat-recorder",
                    "--idr-frames",
                    "15",
                    "--color-range",
                    "full",
                    "--color-matrix",
                    "bt709",
                ],
                env=env,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
            )
            await asyncio.sleep(12)
            mapping = clock.mapping()
            result = {
                **counts,
                "clock_mapping": str(mapping),
                "sender_alive": sender.returncode is None,
                "metadata_sample": timestamps[:1],
            }
            print(json.dumps(result))
            assert (
                mapping is not None and abs(mapping.offset_ns) <= mapping.uncertainty_ns
            )
            assert 0 < mapping.uncertainty_ns < 250_000_000
            assert sender.returncode is None
            assert (
                counts["frames"] > 100
                and counts["clock_replies"] > 20
                and mapping is not None
            )
            assert counts["metadata"] > 100
            assert reply_identities == {"compat-camera"}
            assert all(b > a > 0 for a, b in zip(timestamps, timestamps[1:]))
            assert 0 <= time.monotonic_ns() - timestamps[-1] * 1000 < 2_000_000_000
        finally:
            if clock:
                await clock.stop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.wait_for(room.disconnect(), timeout=10)
            for proc in [sender, camera]:
                if proc and proc.returncode is None:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=10)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
            log.close()
            camlog.close()
