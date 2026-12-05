# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Takes through the whole mock stack, judged by the shipped thresholds: the manual run, automated.

The production CaptureServer runs in its mock mode with one camera, the backend's own capture monitor connects to
it, and the coordinator is configured by the application's factory and readiness check. Each take lasts a few
real seconds. A healthy take is kept, the mock camera's stall fault gets the take rejected and its media removed,
and the mock tracking source's freeze fault gets it quarantined.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from pathlib import Path

import zarr

from capture_server import protocol as p
from egocap_web import app as app_module
from egocap_web.capture_status import CaptureStatusMonitor
from egocap_web.config import CaptureStatusConfig
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import Disposition, QcDecision, RecordingPhase
from tests.support.capture_server import start_capture_server, stop_capture_server

CAMERA = "head_human_camera"
TAKE_SECONDS = 3.5


@contextlib.asynccontextmanager
async def _mock_stack(port: int, output_root: Path, *, camera_faults=(), ic_faults=()):
    """The mock CaptureServer, the backend's monitor on it, and a coordinator ready to record."""
    running = await start_capture_server(port, camera_faults=set(camera_faults), ic_faults=set(ic_faults))
    config = CaptureStatusConfig(
        capture_server_url=f"ws://127.0.0.1:{port}",
        cameras=(p.CameraSelection(name=CAMERA, type=p.CameraType.OAK_D_COLOR),),
    )
    monitor = CaptureStatusMonitor(config, backend_instance_id=str(uuid.uuid4()))
    coordinator = RecordingSessionCoordinator(
        # OpenCV writes the video, so no encoder process is involved.
        app_module._recording_config_factory(monitor, "Bench A", output_root, video_encoder="opencv_mp4v"),
        queue_capacity=4096,
        queue_bytes=256 * 1024 * 1024,
        readiness_check=app_module._recording_readiness_check(monitor, None, config.capture_server_url),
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


def _measured(result, name: str) -> dict:
    return next(r.measurements for r in result.capture_quality.check_results if r.name == name)


async def test_a_healthy_take_through_the_mock_stack_is_judged_and_kept(unused_tcp_port, tmp_path):
    async with _mock_stack(unused_tcp_port, tmp_path / "out") as coordinator:
        result = await _take(coordinator)
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    rate = _measured(result, f"camera_min_fps:{CAMERA}")
    # The adapter takes every frame the camera produces and counts nothing else: the recorded rate is the
    # declared one, neither short of it nor inflated by the empty polls between frames.
    assert 0.95 * rate["expected_fps"] < rate["fps"] < 1.05 * rate["expected_fps"]
    attrs = zarr.open_group(str(result.final_path), mode="r").attrs
    assert attrs["capture_qc_decision"] == "PASSED" and attrs["domain_checks"] == "EXECUTED"


async def test_the_mock_cameras_stall_fault_gets_the_take_rejected_and_its_media_removed(
    unused_tcp_port, tmp_path
):
    root = tmp_path / "out"
    async with _mock_stack(unused_tcp_port, root, camera_faults={"camera_stall"}) as coordinator:
        result = await _take(coordinator)
        # Each stall is shorter than the staleness limit, so the take ended normally: it was judged, not
        # interrupted, and the session is ready for the next take.
        assert coordinator.snapshot().service.phase is RecordingPhase.IDLE
    assert result.disposition is Disposition.REJECTED and result.qc_decision is QcDecision.REJECTED_CAMERA
    rate = _measured(result, f"camera_min_fps:{CAMERA}")
    assert rate["fps"] < 0.6 * rate["expected_fps"]
    session = root / result.session_id
    assert not (session / "episode_0.pending").exists() and not (session / "episode_0").exists()
    assert result.final_path is None and result.pending_path is None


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
