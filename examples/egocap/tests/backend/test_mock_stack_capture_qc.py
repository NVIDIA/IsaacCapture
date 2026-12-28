# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Takes through the whole mock stack, judged by the shipped thresholds: the manual run, automated.

The production CaptureServer runs in its mock mode, the backend's own capture monitor connects to it, and the
coordinator is configured by the application's factory. The mock offers tracking only, so a take records no
camera and its readiness is the live tracking alone. Each take lasts a few real seconds. A healthy take is
flagged only for being generated, and the mock tracking source's freeze fault adds the freeze failure.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from pathlib import Path

import zarr

from egocap.recording import capture_qc
from egocap_web import app as app_module
from egocap_web.capture_status import CaptureStatusMonitor
from egocap_web.config import CaptureStatusConfig
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import Disposition, QcDecision
from tests.support.capture_server import start_capture_server, stop_capture_server

TAKE_SECONDS = 3.5


@contextlib.asynccontextmanager
async def _mock_stack(port: int, output_root: Path, *, ic_faults=()):
    """The mock CaptureServer, the backend's monitor on it, and a coordinator ready to record."""
    running = await start_capture_server(port, ic_faults=set(ic_faults))
    config = CaptureStatusConfig(capture_server_url=f"ws://127.0.0.1:{port}")
    monitor = CaptureStatusMonitor(config, backend_instance_id=str(uuid.uuid4()))
    coordinator = RecordingSessionCoordinator(
        # OpenCV writes the video, so no encoder process is involved.
        app_module._recording_config_factory(monitor, "Bench A", output_root, video_encoder="opencv_mp4v"),
        queue_capacity=4096,
        queue_bytes=256 * 1024 * 1024,
        # The application's own check also wants a LiveKit camera, which the mock does not offer.
        readiness_check=lambda: (monitor.snapshot().running and monitor.preview.tracking() is not None, None),
    )
    monitor.set_recording(coordinator)
    await monitor.start()
    try:
        for _ in range(500):
            if coordinator.readiness()[0]:
                break
            await asyncio.sleep(0.02)
        assert coordinator.readiness() == (True, None)
        coordinator.set_task("pour water")
        yield coordinator
    finally:
        await coordinator.close(final=True)
        await monitor.stop()
        await stop_capture_server(running)


async def _take(coordinator: RecordingSessionCoordinator):
    episode = await coordinator.start_episode("alex")
    await asyncio.sleep(TAKE_SECONDS)
    return await coordinator.stop_episode(episode.episode_id)


async def test_a_healthy_take_through_the_mock_stack_is_judged_and_flagged_only_for_being_generated(
    unused_tcp_port, tmp_path
):
    root = tmp_path / "out"
    async with _mock_stack(unused_tcp_port, root) as coordinator:
        result = await _take(coordinator)
    # The mock declares its tracking generated in the descriptor; that is the one thing wrong with the take.
    assert result.disposition is Disposition.QUARANTINED and result.qc_decision is QcDecision.FLAGGED_BAD
    deciding = capture_qc.deciding_results(result.capture_quality, result.qc_decision)
    assert [r.name for r in deciding] == ["synthetic_capture"]
    attrs = zarr.open_group(str(result.quarantine_path), mode="r").attrs
    assert attrs["capture_qc_decision"] == "FLAGGED_BAD" and attrs["domain_checks"] == "EXECUTED"
    assert attrs["synthetic_capture"] is True


async def test_the_mock_tracking_freeze_fault_gets_the_take_quarantined(unused_tcp_port, tmp_path):
    root = tmp_path / "out"
    async with _mock_stack(unused_tcp_port, root, ic_faults={"sample_freeze"}) as coordinator:
        result = await _take(coordinator)
    assert result.disposition is Disposition.QUARANTINED and result.qc_decision is QcDecision.FLAGGED_BAD
    assert result.quarantine_path == root / "_quarantine" / result.session_id / "episode_0"
    frozen = {
        r.name for r in result.capture_quality.check_results if r.name.startswith("sustained_freeze") and r.issues
    }
    assert frozen == {
        "sustained_freeze:pico_controller/head_pose",
        "sustained_freeze:pico_controller/left_pose",
        "sustained_freeze:pico_controller/right_pose",
    }
