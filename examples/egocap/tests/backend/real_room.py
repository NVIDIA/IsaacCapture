# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The mock CaptureServer's head camera, and the recorder's video room stood in for so that real-application tests
can have frames: import ``livekit_room`` into a test module to apply it, and call ``feed_the_room`` once the
application is up."""

from __future__ import annotations

import threading
import time

import pytest

from capture_server import protocol as p
from egocap_web import livekit_recording
from tests.backend.test_livekit_recording_source import FakeReceiver
from tests.backend.test_livekit_recording_source import frame as room_frame
from tests.backend.test_preview_routes import _poll_until_sync

#: The head camera as the mock CaptureServer offers it: a LiveKit stream, of which the mock sends no frames.
HEAD_STREAM = p.LiveKitCameraStream(
    stream_id=16,
    name="head_human_camera",
    url="ws://127.0.0.1:7880",
    room="room",
    publisher="publisher",
    track="head",
    width=1280,
    height=720,
    fps=30.0,
)


@pytest.fixture(autouse=True)
def livekit_room(monkeypatch):
    """The recorder's video room replaced by the recorder's tests' stand-in, which these tests feed frames."""
    for name, value in (
        ("instances", []),
        ("start_error", None),
        ("start_gate", None),
        ("stop_gate", None),
        ("mapping_ready", True),
        ("tracks", {HEAD_STREAM.stream_id: HEAD_STREAM.track}),
        ("lost", set()),
    ):
        monkeypatch.setattr(FakeReceiver, name, value)
    monkeypatch.setattr(livekit_recording, "LiveKitFrameReceiver", FakeReceiver)
    monkeypatch.setattr(livekit_recording, "livekit_available", lambda: True)
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    yield
    for stop, thread in _FEEDERS:
        stop.set()
        thread.join(timeout=5)
    _FEEDERS.clear()


_FEEDERS: list[tuple[threading.Event, threading.Thread]] = []


def feed_the_room(client) -> None:
    """Send the head camera's frames into the stand-in room at the camera's rate for as long as the test runs."""
    stop = threading.Event()

    def feed() -> None:
        # Keep to the camera's schedule: a fixed pause after each frame runs below 30 Hz and fails the rate gate.
        due = time.monotonic()
        while not stop.is_set():
            for receiver in list(FakeReceiver.instances):
                queue = receiver.queues.get(HEAD_STREAM.stream_id)
                if queue is not None and queue.qsize() < 4:
                    counters = receiver.counters[HEAD_STREAM.stream_id]
                    counters.subscribed = True
                    counters.received += 1
                    client.portal.call(
                        queue.put_nowait,
                        room_frame(HEAD_STREAM.stream_id, width=HEAD_STREAM.width, height=HEAD_STREAM.height),
                    )
            due += 1 / HEAD_STREAM.fps
            stop.wait(max(0.0, due - time.monotonic()))

    thread = threading.Thread(target=feed, daemon=True)
    thread.start()
    _FEEDERS.append((stop, thread))


def wait_until_ready(client) -> None:
    """A take is admitted once the standing recorder is in the room with a frame of every camera."""
    coordinator = client.app.state.recording_context.coordinator
    try:
        _poll_until_sync(lambda: coordinator.readiness()[0], timeout_s=15.0)
    except AssertionError:
        raise AssertionError(f"not ready to record: {coordinator.readiness()}") from None
