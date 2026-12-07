# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The camera adapter asks its queue several times per frame interval, so no frame is lost to a poll that
comes a moment early.

The real adapter is driven against the mock queue, and against a queue that overwrites its one slot the way a
device does, in the hard case: the frame clock exactly in phase with the adapter's poll clock, and polls that
land a little before and a little after each frame. Time is a clock the adapter's own sleeps move, so every
instant is exact and nothing waits in real time. One test runs the real server and counts in real time.
"""

from __future__ import annotations

import asyncio
import itertools

import pytest

from capture_server import protocol as p
from capture_server.acquisition import CameraSourceError, DepthAIAdapter
from capture_server.acquisition import depthai as depthai_adapter
from capture_server.client import CaptureClient
from capture_server.mock import mock_depthai as dai
from tests.support.capture_server import start_capture_server, stop_capture_server

SEED = 7
WIDTH, HEIGHT = 64, 48
#: How late each poll wakes, in seconds, repeating. At 10 fps the adapter's polls are 0.025 s apart. The mock
#: fixes its frame grid at the first poll, which is 0.012 s late, so later polls due on a frame land before it
#: (those less late than that) and after it (the others). One wakes later than a whole poll interval.
LATENESS = (0.012, 0.0, 0.02, 0.004, 0.016, 0.001, 0.04, 0.008, 0.0, 0.023)


class _Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def monotonic(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    """A clock that only the adapter's sleeps move: each ends late by the next entry of ``LATENESS``."""
    clock = _Clock()
    real_sleep = asyncio.sleep
    lateness = itertools.cycle(LATENESS)

    async def sleep(delay, *args, **kwargs):
        clock.t += delay + next(lateness)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    return clock


def _camera(fps: float) -> p.CameraStreamConfig:
    return p.CameraStreamConfig(
        stream_id=1,
        name="cam0",
        type=p.CameraType.OAK_D_COLOR,
        required=True,
        width=WIDTH,
        height=HEIGHT,
        fps=fps,
        jpeg_quality=80,
    )


def _frame_bytes(number: int) -> bytes:
    """The mock's frame of that number (counting from one): each has its own colour."""
    return dai._jpeg_bytes(width=WIDTH, height=HEIGHT, seed=SEED, frame_num=number)


def _mock_adapter(clock: _Clock, fps: float = 10.0) -> DepthAIAdapter:
    """The real adapter on the mock pipeline, both on the same clock."""

    def pipeline():
        return dai.Pipeline(device_id="mock-oakd-1", seed=SEED, clock=clock)

    return DepthAIAdapter(sdk=dai, pipeline_factory=pipeline, camera=_camera(fps), clock=clock)


class _DeviceQueue:
    """A camera's encoded-frame queue as a device keeps it: one slot, refilled on the device's own clock
    whether or not anyone asks. A frame not taken before the next is ready is overwritten and gone, which
    shows as a gap in the numbers of the frames handed out."""

    def __init__(self, clock: _Clock, interval: float, first_at: float) -> None:
        self._clock, self._interval, self._first_at = clock, interval, first_at
        self._last = -1
        self.taken: list[int] = []

    def setMaxSize(self, max_size: int) -> None:
        assert max_size == 1

    def setBlocking(self, blocking: bool) -> None:
        assert blocking is False

    def tryGet(self):
        now = self._clock.monotonic()
        if now < self._first_at:
            return None
        latest = int((now - self._first_at) / self._interval + 1e-9)
        if latest == self._last:
            return None
        self._last = latest
        self.taken.append(latest)
        return dai.EncodedFrame(
            data=_frame_bytes(latest + 1), width=WIDTH, height=HEIGHT, sequence_num=latest, timestamp_s=now
        )


def _device_adapter(clock: _Clock, queue: _DeviceQueue, fps: float = 10.0) -> DepthAIAdapter:
    """The real adapter on a pipeline whose encoder output is the device-like queue."""

    class Pipeline(dai.Pipeline):
        def _create_output_queue(self, *, resolution):
            return queue

    def pipeline():
        return Pipeline(device_id="mock-oakd-1", seed=SEED, clock=clock)

    return DepthAIAdapter(sdk=dai, pipeline_factory=pipeline, camera=_camera(fps), clock=clock)


async def _poll(adapter: DepthAIAdapter, clock: _Clock, polls: int) -> list[tuple[float, object]]:
    """Ask the adapter ``polls`` times; each entry is the instant of the poll and what it returned."""
    asked = []
    for _ in range(polls):
        result = await adapter.next_camera_jpeg()
        asked.append((clock.t, result))
    return asked


def _delivered(asked) -> list[tuple[float, int, bytes]]:
    """The polls that returned a frame, as (instant, timestamp in ns, bytes)."""
    return [(at, result[0], result[1]) for at, result in asked if result is not None]


async def test_every_due_frame_is_delivered_once_when_the_frame_grid_is_in_phase_with_jittering_polls(clock):
    adapter = _mock_adapter(clock)
    await adapter.enter()
    try:
        asked = await _poll(adapter, clock, 600)
    finally:
        await adapter.close()
    frames = _delivered(asked)
    interval, first = 0.1, frames[0][0]
    # The mock's grid starts at the first poll: a frame is due every interval from there. Each one due by the
    # last poll must have been delivered.
    due = int((asked[-1][0] - first) / interval + 1e-9) + 1
    assert due > 150
    assert len(frames) == due
    # In order, none twice and none missing: the mock numbers its frames, and each number has its own bytes.
    assert [data for _at, _stamp, data in frames] == [_frame_bytes(number) for number in range(1, due + 1)]
    # Each frame was taken in the interval it became due in, within a poll interval and the latest wake of it.
    waits = [at - (first + slot * interval) for slot, (at, _stamp, _data) in enumerate(frames)]
    assert min(waits) >= -1e-9 and max(waits) <= 0.025 + max(LATENESS) + 1e-9
    # The timestamp is the instant of the poll that took the frame.
    assert all(stamp == int(at * 1_000_000_000) for at, stamp, _data in frames)
    # Every other poll was empty and reported nothing, and none of them made the camera look unhealthy.
    assert sum(result is None for _at, result in asked) == 600 - due
    status = adapter.camera_status()
    assert (status.status, status.reason, status.error) == (p.DeviceState.CONNECTED, p.StatusReason.NONE, "")


async def test_polls_land_on_both_sides_of_the_frames_in_this_drive(clock):
    adapter = _mock_adapter(clock)
    await adapter.enter()
    try:
        asked = await _poll(adapter, clock, 600)
    finally:
        await adapter.close()
    frames = _delivered(asked)
    first = frames[0][0]
    waits = [round(at - (first + slot * 0.1), 6) for slot, (at, _stamp, _data) in enumerate(frames)]
    # Some frames were taken by the poll due on them (it woke after the frame), others only by the next poll, a
    # quarter interval on (the poll due on them woke before the frame): the hard case is really exercised.
    assert any(wait < 0.02 for wait in waits[1:]) and any(wait > 0.02 for wait in waits[1:])


async def test_asking_once_per_frame_interval_loses_frames_in_the_same_drive(clock, monkeypatch):
    # The control for the test above: with the cadence this adapter must not have, the same clock and the same
    # mock lose frames, so the drive is one in which frames can be lost.
    monkeypatch.setattr(depthai_adapter, "_POLLS_PER_FRAME", 1)
    adapter = _mock_adapter(clock)
    await adapter.enter()
    try:
        asked = await _poll(adapter, clock, 150)
    finally:
        await adapter.close()
    frames = _delivered(asked)
    due = int((asked[-1][0] - frames[0][0]) / 0.1 + 1e-9) + 1
    assert len(frames) < 0.9 * due


async def test_no_frame_is_overwritten_in_a_device_queue_in_phase_with_jittering_polls(clock):
    # The device's frames are ready on the adapter's own poll grid, 0.012 s after each fourth deadline: polls
    # that wake sooner than that find the slot not yet refilled.
    queue = _DeviceQueue(clock, 0.1, first_at=clock.t + 0.025 + 0.012)
    adapter = _device_adapter(clock, queue)
    await adapter.enter()
    try:
        asked = await _poll(adapter, clock, 600)
    finally:
        await adapter.close()
    frames = _delivered(asked)
    due = int((asked[-1][0] - (1000.0 + 0.025 + 0.012)) / 0.1 + 1e-9) + 1
    assert due > 150
    # The numbers of the frames handed out have no gap: the slot was emptied before each refill.
    assert queue.taken == list(range(due))
    assert [data for _at, _stamp, data in frames] == [_frame_bytes(number) for number in range(1, due + 1)]


async def test_asking_once_per_frame_interval_lets_the_device_queue_overwrite_frames(clock, monkeypatch):
    monkeypatch.setattr(depthai_adapter, "_POLLS_PER_FRAME", 1)
    queue = _DeviceQueue(clock, 0.1, first_at=clock.t + 0.1 + 0.012)
    adapter = _device_adapter(clock, queue)
    await adapter.enter()
    try:
        await _poll(adapter, clock, 150)
    finally:
        await adapter.close()
    assert queue.taken != list(range(queue.taken[-1] + 1))
    assert len(queue.taken) < 0.9 * (queue.taken[-1] + 1)


@pytest.mark.parametrize(
    ("fps", "timeout"),
    [
        (10.0, 5.0),
        (30.0, 5.0),
        # A slow camera: five frame intervals are ten seconds. Five poll intervals would be two and a half.
        (0.5, 10.0),
    ],
)
async def test_a_silent_camera_fails_after_the_same_time_whatever_the_poll_cadence(clock, fps, timeout):
    queue = _DeviceQueue(clock, 1.0 / fps, first_at=float("inf"))
    adapter = _device_adapter(clock, queue, fps)
    await adapter.enter()
    started = clock.t
    try:
        empty = 0
        with pytest.raises(CameraSourceError, match=r"no frame from the camera for \d+\.\ds") as failure:
            while True:
                assert await adapter.next_camera_jpeg() is None
                empty += 1
                # Until the timeout every empty poll reports nothing and leaves the camera connected.
                assert clock.t - started <= timeout
                assert adapter.camera_status().status == p.DeviceState.CONNECTED
        # It fails at the first poll past the timeout, which is at most one poll interval and one late wake on.
        silent = clock.t - started
        poll_interval = 1.0 / fps / 4
        assert timeout < silent <= timeout + poll_interval + max(LATENESS) + 1e-9
        assert str(failure.value) == f"no frame from the camera for {silent:.1f}s"
        assert failure.value.camera_name == "cam0"
        # There were more empty polls than frame intervals: the queue was asked more than once per interval.
        assert empty > timeout * fps
        status = adapter.camera_status()
        assert (status.status, status.reason) == (p.DeviceState.DEGRADED, p.StatusReason.NO_CURRENT_DATA)
    finally:
        await adapter.close()


async def test_the_no_frame_timeout_counts_from_the_last_frame_not_from_the_last_poll(clock):
    # Frames stop after the first; the empty polls that follow must not keep the camera alive.
    class OneFrameQueue(_DeviceQueue):
        def tryGet(self):
            return super().tryGet() if not self.taken else None

    queue = OneFrameQueue(clock, 0.1, first_at=clock.t)
    adapter = _device_adapter(clock, queue)
    await adapter.enter()
    try:
        first = None
        with pytest.raises(CameraSourceError, match="no frame from the camera"):
            while True:
                result = await adapter.next_camera_jpeg()
                if result is not None:
                    first = clock.t
        assert queue.taken == [0] and first is not None
        assert 5.0 < clock.t - first <= 5.0 + 0.025 + max(LATENESS) + 1e-9
    finally:
        await adapter.close()


def test_the_queue_is_asked_four_times_per_frame_interval_and_frame_measures_stay_on_the_frame_interval():
    adapter = DepthAIAdapter(sdk=None, pipeline_factory=lambda: None, camera=_camera(20.0))
    assert depthai_adapter._POLLS_PER_FRAME == 4
    assert adapter._interval == pytest.approx(0.05) and adapter._poll_interval == pytest.approx(0.0125)


async def test_the_server_publishes_one_frame_per_camera_frame_not_one_per_poll(unused_tcp_port):
    # Real time, through the real server and client: the mock camera is declared at 30 fps.
    running = await start_capture_server(unused_tcp_port)
    try:
        images, stopped, finished = [], [], asyncio.Event()
        client = CaptureClient(f"ws://127.0.0.1:{unused_tcp_port}")
        await client.start(
            sources=(p.SourceType.HEAD,),
            cameras=({"name": "camera_left", "type": p.CameraType.OAK_D_COLOR},),
            on_capture_image=images.append,
            on_stopped=lambda result: (stopped.append(result), finished.set()),
        )
        await asyncio.sleep(1.5)
        await client.stop()
        await asyncio.wait_for(finished.wait(), timeout=5)
    finally:
        await stop_capture_server(running)
    assert [image.sequence for image in images] == list(range(len(images)))
    span = (images[-1].capture_time_ns - images[0].capture_time_ns) / 1e9
    rate = (len(images) - 1) / span
    # Every frame, and no more than every frame: the empty polls between frames are counted nowhere.
    assert 0.95 * 30.0 < rate < 1.05 * 30.0
    camera = next(counters for counters in stopped[0].streams if counters.stream_id != 0)
    assert camera.produced == camera.sent + camera.dropped
    assert len(images) <= camera.produced <= len(images) + 3
