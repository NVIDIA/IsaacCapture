# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The mock CaptureServer's head camera, and the recorder's video room stood in for so that real-application tests
can have frames: import ``livekit_room`` into a test module to apply it, and call ``feed_the_room`` once the
application is up."""

from __future__ import annotations

import dataclasses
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
    # The mock capture side declares its generated camera, which is all that tells it from a real one.
    mock=True,
)


def head_stream_of_size(width: int, height: int) -> p.LiveKitCameraStream:
    """The head camera as ``HEAD_STREAM`` offers it, at another picture size."""
    return dataclasses.replace(HEAD_STREAM, width=width, height=height)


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


def feed_the_room(client, stream: p.LiveKitCameraStream = HEAD_STREAM) -> None:
    """Send the head camera's frames, at the size and rate of ``stream``, into the stand-in room for as long as
    the test runs."""
    stop = threading.Event()

    def feed() -> None:
        # Keep to the camera's schedule: a fixed pause after each frame runs below 30 Hz and fails the rate gate.
        due = time.monotonic()
        while not stop.is_set():
            for receiver in list(FakeReceiver.instances):
                queue = receiver.queues.get(stream.stream_id)
                if queue is not None and queue.qsize() < 4:
                    counters = receiver.counters[stream.stream_id]
                    counters.subscribed = True
                    counters.received += 1
                    client.portal.call(
                        queue.put_nowait,
                        room_frame(stream.stream_id, width=stream.width, height=stream.height),
                    )
            due += 1 / stream.fps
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
