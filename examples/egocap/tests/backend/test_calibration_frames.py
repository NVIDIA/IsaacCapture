# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The newest decoded frame of each camera the recorder is fed over LiveKit, and the source that notes them on
their way into a take without changing what is recorded."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from egocap_web.calibration_frames import DecodedFrame, NewestFrames, NotingIngress, WatchedLiveKitSource
from egocap_web.livekit_recording import LiveKitRecordingSource
from recording_service import PixelFormat, VideoSample

HEAD, WRIST = "head_camera", "left_wrist_camera"


def picture(blue: int, green: int, red: int) -> np.ndarray:
    """A small picture of one colour, in the order OpenCV takes."""
    return np.full((4, 6, 3), (blue, green, red), dtype=np.uint8)


def sample(
    camera: str, image: np.ndarray, pixel_format: PixelFormat = PixelFormat.RGB8, capture_time: float = 1.0
) -> VideoSample:
    return VideoSample(camera, image, pixel_format, capture_time=capture_time, receive_time=1.0)


class Source:
    """The recorder's LiveKit source: every call noted, and a take fed through the ingress it is started with."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.ingress = None
        self.on_failure = None
        self.on_frame = None
        self.stop_error: Exception | None = None

    async def prepare(self) -> None:
        self.calls.append("prepare")

    def start(self, ingress, on_failure, on_frame=None) -> None:
        self.calls.append("start")
        self.ingress, self.on_failure, self.on_frame = ingress, on_failure, on_frame

    def timing_evidence(self):
        self.calls.append("timing_evidence")
        return {"clock": "mapped"}

    def loss(self):
        self.calls.append("loss")
        return {HEAD: {"received": 3, "missing_frames": 1}}

    def readiness(self):
        self.calls.append("readiness")
        return {"joined": True, "cameras": []}

    def stand(self) -> None:
        self.calls.append("stand")

    def problem(self) -> str | None:
        self.calls.append("problem")
        return "video not ready: joining the video room"

    async def close(self) -> None:
        self.calls.append("close")

    mock = frozenset()  # the sources this fake declares generated

    def mock_source_names(self) -> frozenset[str]:
        return self.mock

    def stop_feeding(self) -> None:
        self.calls.append("stop_feeding")

    async def stop(self) -> None:
        self.calls.append("stop")
        if self.stop_error is not None:
            raise self.stop_error


class Ingress:
    """A take's ingress: what it was offered, and whether it accepts."""

    def __init__(self, accepts: bool = True) -> None:
        self.offered: list = []
        self.accepts = accepts

    def offer(self, offered) -> bool:
        self.offered.append(offered)
        return self.accepts


def test_the_newest_frame_of_each_camera_is_kept_by_name_with_when_it_came_and_a_count():
    now = [10.0]
    frames = NewestFrames(lambda: now[0])
    assert frames.newest(HEAD) is None and frames.newest(None) is None
    first = picture(1, 2, 3)
    frames.note(sample(HEAD, first))
    kept = frames.newest(HEAD)
    # The take's own array, not a copy: a frame is noted on its way in, and nothing is spent on it there.
    assert kept.image is first and kept.pixel_format is PixelFormat.RGB8
    assert (kept.received_monotonic, kept.sequence) == (10.0, 1)
    # Its time is the one the feed placed it at, which is the time a take records it with.
    assert kept.capture_time == 1.0
    now[0] = 10.5
    frames.note(sample(WRIST, picture(4, 5, 6)))
    frames.note(sample(HEAD, picture(7, 8, 9)))
    # Each camera's newest, told from the one before by a count that never repeats.
    assert frames.newest(HEAD).sequence == 3 and frames.newest(HEAD).received_monotonic == 10.5
    assert frames.newest(WRIST).sequence == 2 and frames.newest("oak_camera") is None
    frames.clear()
    assert frames.newest(HEAD) is None and frames.newest(WRIST) is None
    # The count goes on after a take ended, so the next take's first frame is not taken for one already seen.
    frames.note(sample(HEAD, first))
    assert frames.newest(HEAD).sequence == 4


def test_anything_but_a_decoded_video_frame_is_nothing_to_look_at():
    frames = NewestFrames()
    frames.note(SimpleNamespace(source=HEAD, values={"v": 1.0}))
    frames.note(None)
    assert frames.newest(HEAD) is None
    frames.note(sample(HEAD, picture(1, 2, 3)))
    # Stamped on the clock the live pictures are aged by.
    assert frames.newest(HEAD).received_monotonic > 0


@pytest.mark.parametrize("pixel_format", [PixelFormat.RGB8, PixelFormat.BGR8])
def test_a_frame_is_handed_out_in_the_order_the_guides_take_as_an_array_of_its_own(pixel_format):
    stored = picture(10, 20, 30) if pixel_format is PixelFormat.BGR8 else picture(30, 20, 10)
    frame = DecodedFrame(stored, pixel_format, capture_time=0.0, received_monotonic=0.0, sequence=1)
    handed = frame.bgr()
    assert handed[0, 0].tolist() == [10, 20, 30]
    # Drawing on what was handed out writes nothing into the array the take records.
    before = stored.copy()
    handed[:] = 255
    assert np.array_equal(stored, before)


async def test_the_watched_source_passes_every_call_on_and_notes_each_frame_on_its_way_into_the_take():
    source, frames = Source(), NewestFrames()
    watched = WatchedLiveKitSource(source, frames)
    await watched.prepare()
    ingress = Ingress()

    def on_failure(reason: str) -> None:
        raise AssertionError(reason)

    watched.start(ingress, on_failure)
    assert watched.timing_evidence() == {"clock": "mapped"}
    assert source.calls == ["prepare", "start", "timing_evidence"] and source.on_failure is on_failure
    # The feed offers through an ingress of the watcher's: noted first, then offered on as it came.
    offered = sample(HEAD, picture(1, 2, 3))
    assert source.ingress is not ingress and source.ingress.offer(offered) is True
    assert ingress.offered == [offered] and frames.newest(HEAD).image is offered.image
    # The take's answer is passed back as it is, and a frame it turned away was still a picture to look at.
    ingress.accepts = False
    refused = sample(WRIST, picture(4, 5, 6))
    assert source.ingress.offer(refused) is False and frames.newest(WRIST).image is refused.image
    # Whatever else the feed offers is offered on untouched.
    tracking = SimpleNamespace(source="pico_controller")
    source.ingress.offer(tracking)
    assert ingress.offered == [offered, refused, tracking]
    await watched.stop()
    # The frames were of a take that has ended: none of them guides the next one.
    assert source.calls[-1] == "stop" and frames.newest(HEAD) is None and frames.newest(WRIST) is None


async def test_the_watched_source_hands_the_takes_per_frame_callback_to_the_source():
    source = Source()
    watched = WatchedLiveKitSource(source, NewestFrames())

    def on_frame() -> None:
        pass

    watched.start(Ingress(), lambda reason: None, on_frame)
    assert source.on_frame is on_frame


async def test_the_frames_of_a_take_are_forgotten_also_when_leaving_the_room_fails():
    source, frames = Source(), NewestFrames()
    watched = WatchedLiveKitSource(source, frames)
    watched.start(Ingress(), lambda reason: None)
    source.ingress.offer(sample(HEAD, picture(1, 2, 3)))
    source.stop_error = RuntimeError("the room is gone")
    with pytest.raises(RuntimeError, match="the room is gone"):
        await watched.stop()
    assert frames.newest(HEAD) is None


def test_an_ingress_that_only_notes_keeps_each_frame_as_its_cameras_newest_and_always_accepts():
    frames = NewestFrames()
    ingress = NotingIngress(frames)
    first, second = (
        sample(HEAD, picture(1, 2, 3), capture_time=7.25),
        sample(HEAD, picture(4, 5, 6), capture_time=7.5),
    )
    assert ingress.offer(first) is True and frames.newest(HEAD).capture_time == 7.25
    assert ingress.offer(second) is True
    assert frames.newest(HEAD).image is second.image and frames.newest(HEAD).capture_time == 7.5
    # Whatever is no decoded frame is accepted and passed over, as the take's watcher passes it over.
    assert (
        ingress.offer(SimpleNamespace(source="pico_controller")) is True
        and frames.newest("pico_controller") is None
    )


async def test_whatever_must_leave_the_room_for_a_take_has_left_before_the_recorder_joins():
    source, order = Source(), []

    async def leave() -> None:
        order.append("left")

    source.prepare = _then(order, "joined")
    watched = WatchedLiveKitSource(source, NewestFrames(), before_join=leave)
    await watched.prepare()
    assert order == ["left", "joined"]


def _then(order: list[str], word: str):
    async def noted() -> None:
        order.append(word)

    return noted


async def test_the_watched_source_passes_on_what_the_receiver_lost_which_the_recorder_asks_as_a_take_stops():
    source, frames = Source(), NewestFrames()
    watched = WatchedLiveKitSource(source, frames)
    watched.start(Ingress(), lambda reason: None)
    assert watched.loss() == {HEAD: {"received": 3, "missing_frames": 1}}
    assert source.calls == ["start", "loss"]


async def test_the_watched_source_passes_standing_in_the_room_on_and_forgets_its_frames_when_the_room_is_left():
    source = Source()
    frames = NewestFrames()
    watched = WatchedLiveKitSource(source, frames)
    watched.stand()
    assert watched.problem() == "video not ready: joining the video room"
    watched.start(Ingress(), lambda reason: None)
    source.ingress.offer(sample(HEAD, np.zeros((4, 6, 3), dtype=np.uint8)))
    assert frames.newest(HEAD) is not None
    await watched.close()
    assert source.calls == ["stand", "problem", "start", "close"] and frames.newest(HEAD) is None


def test_the_watched_source_passes_the_sources_readiness_on_as_it_is():
    source = Source()
    assert WatchedLiveKitSource(source, NewestFrames()).readiness() == {"joined": True, "cameras": []}
    assert source.calls == ["readiness"]


def test_the_watched_source_ends_the_feed_through_the_source():
    source = Source()
    WatchedLiveKitSource(source, NewestFrames()).stop_feeding()
    assert source.calls == ["stop_feeding"]


def test_the_watched_source_answers_every_call_the_recorder_makes_of_its_livekit_source():
    # It stands where the source stood: a call the source gains and the watcher lacks fails the take that makes it.
    public = {
        name
        for name, member in vars(LiveKitRecordingSource).items()
        if callable(member) and not name.startswith("_")
    }
    assert public == {
        "stand",
        "problem",
        "readiness",
        "close",
        "prepare",
        "start",
        "loss",
        "mock_source_names",
        "timing_evidence",
        "stop_feeding",
        "stop",
    }
    assert public <= {name for name in vars(WatchedLiveKitSource) if not name.startswith("_")}


def test_the_watched_source_reports_the_generated_cameras_of_the_source_it_stands_for():
    source = Source()
    source.mock = frozenset({HEAD})
    assert WatchedLiveKitSource(source, NewestFrames()).mock_source_names() == {HEAD}
