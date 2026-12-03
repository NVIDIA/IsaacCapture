# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Takes built in the test and recorded through the real coordinator and the real recording service.

The frames are real wire values: tracking payloads encoded by the capture protocol and JPEG camera images, so a
take goes through the same conversion, ingress, writer and checks as one from a station. The session's
configuration comes from the application's own factory, so the checks that run are the ones a backend would run.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from capture_server import protocol as capture_protocol
from capture_server.client import CameraImage, CaptureFrame
from egocap.recording.capture_qc_policy import CaptureQcPolicy
from egocap_web import app as app_module
from egocap_web.recording_session import RecordingSessionCoordinator
from tests.backend.test_recording_session import (
    IDENTITY_QUAT,
    _controller_values,
    _hand_values,
    _tracking_descriptor,
)

CAMERA_NAME = "head_human_camera"
#: A CaptureServer camera as the capture monitor describes it once accepted.
CAMERA = SimpleNamespace(name=CAMERA_NAME, width=64, height=48, fps=30.0)
TRACKING_HZ = 60.0
#: Takes start here on the capture clock; any value works, since only differences are measured.
START_NS = 50_000_000_000

ALWAYS_READY = lambda: (True, None)  # noqa: E731


STATION = "Bench A"


def config_factory(
    output_root: Path,
    policy: CaptureQcPolicy | None = CaptureQcPolicy(),
    cameras=(CAMERA,),
    station: str | None = STATION,
):
    """The application's own recording configuration factory over a fixed set of accepted cameras.

    The video is written by OpenCV so that no encoder process is involved.
    """
    monitor = SimpleNamespace(camera_descriptors=tuple(cameras), native=SimpleNamespace(started=None))
    return app_module._recording_config_factory(
        monitor, station, output_root, video_encoder="opencv_mp4v", qc_policy=policy
    )


def make_coordinator(
    output_root: Path,
    policy: CaptureQcPolicy | None = CaptureQcPolicy(),
    *,
    cameras=(CAMERA,),
    station: str | None = STATION,
    watch_seconds: float = 0.0,
    **kwargs,
):
    """A coordinator over the real recording service, configured as the backend would configure it.

    ``watch_seconds`` is how far apart its two looks at a session's beat must be before it lists that session's
    takes. The backend's own value spans the recorder's one-second beat; here it is zero unless a test is about
    a session another recorder has open, so that a take left behind is listed by the first read.
    """
    return RecordingSessionCoordinator(
        config_factory(output_root, policy, cameras, station),
        queue_capacity=8192,
        readiness_check=kwargs.pop("readiness_check", ALWAYS_READY),
        watch_seconds=watch_seconds,
        **kwargs,
    )


def tracking_frame(at_s: float, *, head_x: float, hand_x: float, finger_spread: float = 1.0) -> CaptureFrame:
    """One fully valid tracking frame at ``at_s`` seconds into the take, with the head and controllers placed.

    ``finger_spread`` scales every hand joint's position: the recorded hand pose is relative to the wrist, so only
    a change of the joints against each other moves it.
    """
    values: dict[str, object] = {
        "head.present": 1,
        "head.position": (head_x, 0.0, 0.0),
        "head.orientation": IDENTITY_QUAT,
        "head.is_valid": 1,
        "head.is_tracked": 1,
    }
    for side, offset in (("left", -0.2), ("right", 0.2)):
        controller = _controller_values(f"controller_{side}")
        controller[f"controller_{side}.aim_position"] = (offset + hand_x, 1.0, 0.0)
        values.update(controller)
        hand = _hand_values(f"hand_{side}")
        hand[f"hand_{side}.joint_positions"] = hand[f"hand_{side}.joint_positions"] * finger_spread
        values.update(hand)
    at_ns = START_NS + int(round(at_s * 1e9))
    return CaptureFrame(
        session_id="capture-1",
        description=_tracking_descriptor(),
        stream_id=0,
        sequence=int(round(at_s * TRACKING_HZ)),
        capture_time_ns=at_ns,
        receive_time_ns=at_ns,
        payload=capture_protocol.encode_tracking_frame(values),
    )


def camera_image(at_s: float, index: int, name: str = CAMERA_NAME) -> CameraImage:
    """One JPEG camera frame at ``at_s`` seconds into the take."""
    buffer = io.BytesIO()
    Image.new("RGB", (CAMERA.width, CAMERA.height), color=(index % 255, 40, 90)).save(buffer, format="JPEG")
    at_ns = START_NS + int(round(at_s * 1e9))
    return CameraImage(
        session_id="capture-1",
        stream_id=1,
        sequence=index,
        capture_time_ns=at_ns,
        receive_time_ns=at_ns,
        name=name,
        jpeg=buffer.getvalue(),
    )


def take_frames(
    *, seconds: float = 2.0, camera_hole: float = 0.0, frozen_head: bool = False, frozen_hands: bool = False
):
    """Every frame of one take, in capture order: tracking at 60 Hz and the camera at its declared 30 Hz.

    ``camera_hole`` withholds that many seconds of camera frames from the middle of the take (the frames at both
    of its edges are delivered, so the camera's own span is still the whole take). ``frozen_head`` holds the head
    at one pose while the controllers keep moving; ``frozen_hands`` holds both hand skeletons still.
    """
    frames: list[tuple[float, object]] = []
    for i in range(int(seconds * TRACKING_HZ) + 1):
        at = i / TRACKING_HZ
        spread = 1.0 if frozen_hands else 1.0 + 0.001 * i
        head_x = 0.0 if frozen_head else 0.001 * i
        frames.append((at, tracking_frame(at, head_x=head_x, hand_x=0.001 * i, finger_spread=spread)))
    hole_from = seconds / 2.0 - camera_hole / 2.0
    for i in range(int(seconds * CAMERA.fps) + 1):
        at = i / CAMERA.fps
        if camera_hole and hole_from < at < hole_from + camera_hole:
            continue
        frames.append((at, camera_image(at, i)))
    return [frame for _at, frame in sorted(frames, key=lambda item: item[0])]


def offer(coordinator: RecordingSessionCoordinator, frames) -> None:
    """Hand frames to the coordinator the way the capture monitor's callbacks do."""
    for frame in frames:
        if isinstance(frame, CameraImage):
            coordinator.on_capture_image(frame)
        else:
            coordinator.on_capture_frame(frame)


async def record(coordinator: RecordingSessionCoordinator, frames=None, operator: str = "alex"):
    """Record one take to its result. The coordinator must hold a task."""
    episode = await coordinator.start_episode(operator)
    offer(coordinator, take_frames() if frames is None else frames)
    return await coordinator.stop_episode(episode.episode_id)


async def with_verdict(context, reply: dict) -> dict:
    """The reply to a page's stop, with the snapshot as it stands once the take's checks have ended.

    The page's stop is answered when the take is safe on disk and its verdict is published afterwards. A test
    about what the checks made of a take waits for that; ``test_checks_after_the_stop.py`` is about the wait.
    """
    await context.coordinator.verdicts_published()
    return {**reply, "snapshot": context.snapshot()} if reply.get("outcome") == "ok" else reply


def tree(root: Path) -> dict[str, str]:
    """Every file under ``root`` by relative path with a digest of its bytes; lock files are left out."""
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "session.lock"
    }


def changed(before: dict[str, str], after: dict[str, str]) -> tuple[set[str], set[str], set[str]]:
    """What differs between two :func:`tree` results, as (removed, added, modified) relative paths."""
    removed, added = set(before) - set(after), set(after) - set(before)
    return removed, added, {path for path in set(before) & set(after) if before[path] != after[path]}
