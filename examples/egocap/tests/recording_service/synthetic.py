# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Helpers that record takes built in the test through the public RecordingService API.

One tracker and one small camera, so the capture checks have something to judge without a recorded episode. The
defects a test asks for (a hole in the camera's frames, a pose that never changes) are constructed explicitly.
"""

import asyncio
import hashlib
from pathlib import Path

import numpy as np

from recording_service import (
    CaptureQcConfig,
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    PixelFormat,
    QcConfig,
    RecordingService,
    ServiceConfig,
    SubmissionStatus,
    VideoSample,
    VideoSourceSpec,
)

TRACKER = NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (4, 4)),))
#: Written by OpenCV, so no encoder process is involved.
CAMERA = VideoSourceSpec("cam", 64, 48, 30.0, "opencv_mp4v", False)
#: The camera gate and the freeze gate at their default limits, plus the checks that need a declaration.
CAPTURE = CaptureQcConfig(
    camera_expected_fps=(("cam", None),),
    pose_streams=(("tracker", "pose"),),
    tracking_gap_sources=("tracker",),
    duration_limits_s=(1.0, 600.0),
    camera_expected_size=(("cam", None),),
)


def make_config(output_root: Path, *, capture: CaptureQcConfig | None = CAPTURE, **overrides) -> ServiceConfig:
    """A service configuration over the synthetic tracker and camera."""
    qc = QcConfig(required_sources=("tracker", "cam"), capture=capture)
    return ServiceConfig(output_root, (TRACKER,), (CAMERA,), qc=qc, **overrides)


def take_samples(*, seconds: float = 2.0, camera_hole: float = 0.0, frozen: bool = False, start: float = 100.0):
    """A take's samples in capture-time order: the tracker at 20 Hz and the camera at its declared 30 Hz.

    ``camera_hole`` withholds that many seconds of camera frames from the middle of the take; ``frozen`` holds
    the pose at its first value.
    """
    samples = []
    for i in range(int(seconds * 20) + 1):
        pose = np.eye(4)
        pose[0, 3] = 0.0 if frozen else 0.01 * i
        samples.append(NumericSample("tracker", start + i / 20.0, start + i / 20.0, {"pose": pose}))
    hole_from = seconds / 2.0 - camera_hole / 2.0
    for i in range(int(seconds * 30) + 1):
        at = i / 30.0
        # The frames at both edges of the hole are kept, so the camera's own span still covers the whole take.
        if camera_hole and hole_from < at < hole_from + camera_hole:
            continue
        image = np.full((48, 64, 3), i % 255, dtype=np.uint8)
        samples.append(VideoSample("cam", image, PixelFormat.BGR8, start + at, start + at))
    return sorted(samples, key=lambda s: s.capture_time)


async def submit_all(service: RecordingService, episode_id: str, samples) -> None:
    """Submit every sample, retrying the same one while the queue is full."""
    for sample in samples:
        while service.submit_sample(episode_id, sample).status is SubmissionStatus.FULL:
            await asyncio.sleep(0.005)


async def record(service: RecordingService, samples=None, task: str = "t"):
    """Record one take to its result on an open session."""
    episode = await service.start_episode(task, "op")
    await submit_all(service, episode.episode_id, take_samples() if samples is None else samples)
    return await service.stop_episode(episode.episode_id)


def tree(root: Path) -> dict[str, str]:
    """Every file under ``root`` by relative path, with a digest of its bytes; lock files are left out.

    Comparing two of these shows exactly which files an operation removed, added or changed.
    """
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "session.lock"
    }


def changed(before: dict[str, str], after: dict[str, str]) -> tuple[set[str], set[str], set[str]]:
    """What differs between two :func:`tree` results, as (removed, added, modified) relative paths."""
    removed, added = set(before) - set(after), set(after) - set(before)
    modified = {path for path in set(before) & set(after) if before[path] != after[path]}
    return removed, added, modified
