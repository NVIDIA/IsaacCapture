# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The live check of a head camera that arrives over LiveKit: the video room is joined only while a check runs
and left on every way out, each picture is placed on the head poses' clock as the recorder places it, a check
and a take never run together, and a room that cannot be used says so in words. The room is the frame receiver
stand-in of the recorder's own LiveKit tests; the pictures are rendered boards."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from capture_server import protocol as p
from capture_server.clock_exchange import ClockMapping
from capture_server.livekit_receiver import ReceivedFrame
from egocap.calibration.files import HEAD_EXTRINSICS, HEAD_INTRINSICS, OPENXR_POSES, POSE_SOURCE_KEY
from egocap_web import calibration_check as check_module
from egocap_web import calibration_check_pictures as pictures_module
from egocap_web import livekit_recording as lrec
from egocap_web.calibration_check import (
    ENDED_FOR_TAKE,
    ENDED_LONG,
    ENDED_UNASKED,
    JOINS_ROOM,
    LEASE_SECONDS,
    MAX_CHECK_SECONDS,
    NO_CHECK,
    READS_ONLY,
    TAKE_RUNNING,
    LiveCheckService,
)
from egocap_web.calibration_check_pictures import WAITING, DeliveredPictures, RoomPictures, VideoRoom
from egocap_web.calibration_frames import NewestFrames, WatchedLiveKitSource
from egocap_web.livekit_recording import CLOCK_MAPPING, FIRST_FRAME, JOINING, LiveKitRecordingSource
from tests.backend.test_calibration_check import BOARD, LOOK_S, POSE_S, World, board_at, refused, tree
from tests.backend.test_calibration_service import CAMERA_TAKE
from tests.backend.test_livekit_recording_source import FakeReceiver, livekit_stream
from tests.backend.test_livekit_recording_source import frame as room_frame
from tests.backend.test_preview_routes import _poll_until_sync, _ServerThread
from tests.recording.unit import calibration_synthetic as synthetic

HEAD = synthetic.CAMERA
WIDTH, HEIGHT = synthetic.SIZE
STREAM_ID = 16
#: The head camera as the capture session offers it over LiveKit, at the size the synthetic camera sends.
STREAM = dataclasses.replace(livekit_stream(STREAM_ID, width=WIDTH, height=HEIGHT), name=HEAD)
LOCAL_CAPTURE = "ws://127.0.0.1:8765"
AS_A_TAKE = "the check gets this camera's video the way a take does, and could not: "


@pytest.fixture(autouse=True)
def room(monkeypatch):
    """The recorder's frame receiver replaced by its tests' stand-in, as for the recorder's own tests."""
    FakeReceiver.instances = []
    FakeReceiver.start_error = None
    FakeReceiver.start_gate = FakeReceiver.stop_gate = None
    FakeReceiver.mapping_ready = True
    monkeypatch.setattr(lrec, "LiveKitFrameReceiver", FakeReceiver)
    monkeypatch.setattr(lrec, "livekit_available", lambda: True)
    # The recorder's source as it is, waiting only a moment where it would wait ten seconds.
    monkeypatch.setattr(
        pictures_module,
        "LiveKitRecordingSource",
        functools.partial(LiveKitRecordingSource, first_frame_timeout_s=0.2),
    )


async def settled(turns: int = 8) -> None:
    """Let the join and the feed, which run as tasks, take what was put before them."""
    for _ in range(turns):
        await asyncio.sleep(0)


def receiver() -> FakeReceiver:
    return FakeReceiver.instances[-1]


class RoomWorld(World):
    """A station whose head camera arrives over LiveKit: the capture server delivers no picture of it."""

    def __init__(self, tmp_path, *, stream=STREAM, capture_server_url=LOCAL_CAPTURE, lag_s: float = 0.0):
        super().__init__(tmp_path, lag_s=lag_s)
        self.taking = False
        self.tokens: list[str] = []
        #: How far the publisher's clock runs ahead of this machine's, in seconds.
        self.publisher_ahead_s = 0.0
        self.sent = 0
        self.service = LiveCheckService(
            monitor=SimpleNamespace(preview=self.preview),
            calibration_dir=lambda: self.directory,
            streams=None,
            camera_for=lambda role: self.camera if role == "ego" else None,
            monotonic=lambda: self.now,
            video_room=VideoRoom(
                lambda camera: stream if camera == HEAD else None,
                lambda room_name: self.tokens.append(room_name) or f"token-{room_name}",
                capture_server_url,
                lambda: self.now,
            ),
            take_running=lambda: self.taking,
            watch_seconds=0.01,
        )

    def frame(self, seconds: float, image: np.ndarray | None = None, stamped: bool = True) -> ReceivedFrame:
        """The room's frame of a moment, stamped on the publisher's clock later by the camera's lag."""
        picture = synthetic.render(board_at(seconds)) if image is None else image
        taken = seconds + self.lag_s
        self.sent += 1
        return ReceivedFrame(
            stream_id=STREAM_ID,
            # The room delivers RGB; the renderer draws in the order OpenCV takes.
            image=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB),
            # It arrives ten milliseconds after it was taken, on this machine's clock.
            receive_time_ns=round((taken + 0.010) * 1e9),
            transport_timestamp_us=self.sent,
            user_timestamp_us=round((taken + self.publisher_ahead_s) * 1e6) if stamped else None,
            frame_id=None,
            user_data=None,
        )

    def send(self, seconds: float, **frame) -> None:
        """Put the room's frame of a moment before the feed, with the tracking up to it delivered."""
        for moment in np.arange(self.fed, seconds + self.lag_s + 3 * POSE_S, POSE_S):
            self.track(float(moment))
        self.fed = seconds + self.lag_s + 3 * POSE_S
        receiver().queues[STREAM_ID].put_nowait(self.frame(seconds, **frame))

    async def joined(self) -> dict:
        """Start a check and bring it into the room: the join answered and the first frame taken."""
        started = await self.service.start({"board": BOARD})
        await settled()
        self.send(0.25)
        await settled()
        return started

    async def sweep(self, looks: int, start: float = 0.5) -> dict:
        """Send the board from a moving head ``looks`` times, polling after each; the last status."""
        status = {}
        for index in range(looks):
            self.send(start + index * LOOK_S)
            await settled()
            status = await self.service.poll()
        return status


@pytest.fixture
async def world(tmp_path):
    made = RoomWorld(tmp_path)
    yield made
    await made.service.aclose()


# --- joined only while a check runs, and for one camera's track -----------------------------------------------


async def test_the_room_is_joined_when_a_check_starts_and_at_no_other_time_and_the_check_says_so(world, tmp_path):
    before = tree(tmp_path)
    # Nothing is joined for looking at what is installed, or for a check that is refused.
    assert FakeReceiver.instances == []
    world.camera = None
    assert (
        await refused(world.service.start({"board": BOARD}), 409)
        == "no camera is assigned to the head camera role"
    )
    world.camera = HEAD
    assert FakeReceiver.instances == []
    started = await world.service.start({"board": BOARD})
    assert (started["video_room"], started["waiting"], started["check"]) == (True, WAITING[JOINING], None)
    assert started["note"] == f"{READS_ONLY} {JOINS_ROOM}"
    assert JOINS_ROOM == (
        "While it runs the backend is in the video room to see this camera, as it is during a take, and it leaves "
        "when the check ends."
    )
    await settled()
    # One receiver, of this one camera's track, joined as the recorder joins: its token, its clock sync.
    assert len(FakeReceiver.instances) == 1
    joined = receiver()
    assert [stream.name for stream in joined.streams] == [HEAD] and joined.clock_sync_requested
    assert (world.tokens, joined.token) == ([STREAM.room], f"token-{STREAM.room}")
    assert joined.events == ["start"] and joined.stops == 0
    assert await world.service.stop() == {"phase": "stopped", "note": READS_ONLY}
    assert joined.stops == 1
    # No take, no file, no ledger entry: the check in the room writes as little as the one outside it.
    assert tree(tmp_path) == before


async def test_a_check_in_the_room_follows_the_error_to_a_verdict_on_pictures_the_room_decoded(world, tmp_path):
    before = tree(tmp_path)
    await world.joined()
    done = await world.sweep(44)
    check = done["check"]
    assert (done["available"], done["waiting"], done["video_room"]) == (True, None, True)
    assert check["verdict"] == "excellent" and check["rms_px"] < 1.5 and check["views"] >= 10
    assert (done["preview"]["width"], done["preview"]["height"]) == synthetic.SIZE
    assert tree(tmp_path) == before


async def test_each_picture_is_placed_on_the_head_poses_clock_through_the_publishers_clock_mapping(tmp_path):
    # The publisher's clock runs five seconds ahead of this machine's, and the camera lags the tracking by 80 ms.
    world = RoomWorld(tmp_path, lag_s=0.08)
    world.publisher_ahead_s = 5.0
    await world.service.start({"board": BOARD})
    await settled()
    receiver().clock_sync.mapping = lambda: ClockMapping(
        epoch=1, offset_ns=5_000_000_000, rtt_ns=2_000, uncertainty_ns=1_000, accepted_at_ns=0
    )
    world.send(0.25)
    await settled()
    mapped = await world.sweep(40)
    assert mapped["camera_lag_ms"] == 80.0 and mapped["check"]["rms_px"] < 1.5
    await world.service.aclose()
    # Paired by any other time the same pictures meet the wrong head poses: here the stored lag is not stated.
    unstated = RoomWorld(tmp_path / "unstated")
    unstated.lag_s = 0.08
    await unstated.joined()
    wrong = (await unstated.sweep(40))["check"]
    # The pixels show it, and the check names it: the pictures are some 80 ms older than the file says.
    assert wrong["rms_px"] > 1.0 and wrong["verdict"] == "bad"
    assert wrong["camera_lag_off_s"] == pytest.approx(0.08, abs=0.02)
    await unstated.service.aclose()


async def test_the_check_says_what_it_waits_for_while_the_room_the_first_picture_and_the_clock_come(world):
    FakeReceiver.start_gate = asyncio.Event()
    FakeReceiver.mapping_ready = False
    await world.service.start({"board": BOARD})
    await settled()
    waiting = await world.service.poll()
    assert (waiting["available"], waiting["waiting"], waiting["check"]) == (True, WAITING[JOINING], None)
    assert WAITING[JOINING] == "Joining the video room to see this camera."
    # The room answers: the camera's first picture is waited for.
    FakeReceiver.start_gate.set()
    await settled()
    assert (await world.service.poll())["waiting"] == WAITING[FIRST_FRAME]
    assert WAITING[FIRST_FRAME] == "In the video room: waiting for this camera's first picture."
    # Pictures arrive before the publisher has answered a clock exchange: the check waits, and says for what.
    receiver().queues[STREAM_ID].put_nowait(world.frame(0.25))
    await settled()
    clockless = await world.service.poll()
    assert (clockless["available"], clockless["check"]) == (True, None)
    assert clockless["waiting"] == WAITING[CLOCK_MAPPING]
    assert WAITING[CLOCK_MAPPING] == (
        "Pictures are arriving: waiting for the camera sender's clock to be matched to this computer's, so "
        "that each picture's time can be placed among the head poses."
    )
    # The mapping comes: from then on pictures are looked at.
    receiver().clock_sync.ready = True
    await asyncio.sleep(0.1)
    await settled()
    assert (await world.service.poll())["waiting"] == WAITING[FIRST_FRAME]
    looked = await world.sweep(2)
    assert looked["waiting"] is None and looked["check"]["board_visible"] is True


# --- a room that cannot be used says so in words --------------------------------------------------------------


async def test_a_room_that_cannot_be_joined_says_so_in_a_sentence_of_its_own_and_is_not_stayed_in(world, caplog):
    # What a video server answers a refused join with can hold anything, its own configuration included.
    said = "signal failure: 401 Unauthorized - body of the server's answer, host=media.example path=/srv/config"
    FakeReceiver.start_error = RuntimeError(said)
    await world.service.start({"board": BOARD})
    await settled()
    unjoined = await world.service.poll()
    assert (unjoined["available"], unjoined["waiting"], unjoined["check"], unjoined["preview"]) == (
        False,
        None,
        None,
        None,
    )
    assert unjoined["unavailable_reason"] == (
        "the video room could not be joined, so the check has no picture of this camera: check that the video "
        "server is running and that this computer reaches it, then start the check again"
    )
    # The library's own words are for the log, and none of them reaches the page.
    assert said in caplog.text and "Unauthorized" not in json.dumps(unjoined)
    # Out of the room, the status no longer says the backend is in it.
    assert (unjoined["video_room"], unjoined["note"]) == (False, READS_ONLY)
    # The source left the room it could not use, and stopping the check leaves nothing to leave.
    assert receiver().stops == 1
    await world.service.stop()
    assert receiver().stops == 1


async def test_a_clock_that_is_never_matched_and_a_camera_that_never_sends_end_the_wait_with_the_reason(world):
    FakeReceiver.mapping_ready = False
    await world.service.start({"board": BOARD})
    await settled()
    receiver().queues[STREAM_ID].put_nowait(world.frame(0.25))
    await asyncio.sleep(0.4)
    assert (await world.service.poll())["unavailable_reason"] == (
        "this camera's pictures arrive, and the camera sender's clock could not be matched to this computer's, "
        "so their times cannot be placed among the head poses: check the camera's sender, then start the check "
        "again"
    )
    assert receiver().stops == 1
    # A camera whose track sends nothing: the second check's room is left the same way.
    FakeReceiver.mapping_ready = True
    await world.service.start({"board": BOARD})
    await asyncio.sleep(0.4)
    silent = await world.service.poll()
    assert silent["unavailable_reason"] == (
        "the video room was joined, and this camera's first picture did not come as a take needs it, so the "
        "check has no picture of it: check the camera's sender, then start the check again"
    )
    assert len(FakeReceiver.instances) == 2 and receiver().stops == 1


async def test_a_room_token_that_cannot_be_signed_says_so(tmp_path):
    world = RoomWorld(tmp_path)

    def unsigned(room_name: str) -> str:
        raise RuntimeError("the room's key pair is not set")

    world.service._room = VideoRoom(lambda camera: STREAM, unsigned, LOCAL_CAPTURE, lambda: world.now)
    await world.service.start({"board": BOARD})
    await settled()
    assert (await world.service.poll())["unavailable_reason"].startswith(
        "the video room could not be joined, so the check has no picture of this camera: check that the video "
    )
    assert FakeReceiver.instances == []
    await world.service.aclose()


async def test_video_that_could_not_be_placed_among_the_head_poses_is_refused_before_the_room_is_joined(
    tmp_path, monkeypatch
):
    start = {"board": BOARD}
    # Stamped on a clock that cannot be mapped onto this machine's: nothing that waiting in the room could change.
    unmappable = dataclasses.replace(STREAM, timestamp_basis=p.LiveKitTimestampBasis.PUBLISHER_PROCESSING_UNIX_US)
    assert await refused(RoomWorld(tmp_path / "a", stream=unmappable).service.start(start), 409) == (
        AS_A_TAKE + f"LiveKit stream {HEAD!r}: its timestamps are not on the publisher's monotonic clock, so it "
        "cannot be recorded"
    )
    # Tracking that comes from another machine is on another clock than the one frames are placed on.
    elsewhere = RoomWorld(tmp_path / "b", capture_server_url="ws://capture.example:8765")
    assert (await refused(elsewhere.service.start(start), 409)).startswith(
        AS_A_TAKE + f"LiveKit stream {HEAD!r}: recording needs CaptureServer on this machine"
    )
    monkeypatch.setattr(lrec, "livekit_available", lambda: False)
    assert (await refused(RoomWorld(tmp_path / "c").service.start(start), 409)).startswith(
        AS_A_TAKE + f"LiveKit stream {HEAD!r}: receiving LiveKit video needs the livekit package"
    )
    assert FakeReceiver.instances == []


async def test_video_that_stops_in_the_room_ends_the_looking_with_the_reason_and_the_room_is_left(world):
    await world.joined()
    assert (await world.sweep(8))["check"]["phase"] == "checking"
    # The camera's track is lost, which would end a take.
    receiver().queues[STREAM_ID].put_nowait(None)
    await settled()
    lost = await world.service.poll()
    assert (lost["available"], lost["preview"]) == (False, None)
    assert lost["unavailable_reason"] == AS_A_TAKE + f"{HEAD}: the LiveKit track was lost"
    # The backend has left the room, and the status says so.
    assert (lost["video_room"], lost["note"]) == (False, READS_ONLY)
    # What was found before stands, and the backend is no longer in the room.
    assert lost["check"]["phase"] == "checking" and receiver().stops == 1
    await world.service.stop()
    assert receiver().stops == 1


async def test_a_picture_without_the_publishers_time_is_not_placed_by_when_it_arrived(world):
    await world.joined()
    world.send(0.5, stamped=False)
    await settled()
    unstamped = await world.service.poll()
    assert unstamped["unavailable_reason"] == (
        AS_A_TAKE + f"{HEAD}: a frame arrived without the publisher's frame timestamp"
    )
    assert unstamped["check"] is None


async def test_a_picture_of_another_size_than_the_session_declares_is_refused_as_a_take_would_refuse_it(world):
    await world.service.start({"board": BOARD})
    await settled()
    half = cv2.resize(synthetic.render(synthetic.sweep_pose(0.0)), (WIDTH // 2, HEIGHT // 2))
    receiver().queues[STREAM_ID].put_nowait(world.frame(0.25, image=half))
    await settled()
    assert (await world.service.poll())["unavailable_reason"].startswith(
        "the video room was joined, and this camera's first picture did not come as a take needs it"
    )
    assert receiver().stops == 1


# --- the ways out of the room ---------------------------------------------------------------------------------


async def test_stopping_the_check_leaves_the_room_also_while_it_is_still_being_joined(world):
    await world.joined()
    assert receiver().stops == 0
    await world.service.stop()
    assert receiver().stops == 1 and await refused(world.service.poll(), 404) == NO_CHECK
    # Stopped before the room answered: the join is abandoned, and the room is left as soon as it does answer.
    FakeReceiver.start_gate = asyncio.Event()
    await world.service.start({"board": BOARD})
    await settled()
    await world.service.stop()
    assert receiver().stops == 0
    FakeReceiver.start_gate.set()
    await settled()
    assert len(FakeReceiver.instances) == 2 and receiver().stops == 1


async def test_a_check_no_page_asks_about_any_more_leaves_the_room_when_its_lease_runs_out(world):
    await world.joined()
    # A page that keeps asking keeps the check: each poll is the lease.
    for _ in range(3):
        world.now += LEASE_SECONDS - 5.0
        await asyncio.sleep(0.03)
        world.send(world.fed)
        await settled()
        assert (await world.service.poll())["phase"] == "checking"
    assert receiver().stops == 0
    # The page is closed without stopping the check.
    world.now += LEASE_SECONDS + 1.0
    await asyncio.sleep(0.05)
    assert receiver().stops == 1
    assert await refused(world.service.poll(), 404) == ENDED_UNASKED
    assert ENDED_UNASKED == "the check ended because the page that started it stopped asking about it"
    assert LEASE_SECONDS == 20.0


async def test_a_take_that_starts_ends_the_check_and_the_room_is_left_before_the_recorder_joins_it(world):
    await world.joined()
    order: list[str] = []
    check_receiver = receiver()

    class Recorder:
        async def prepare(self) -> None:
            order.append(f"the recorder joins with the check's receiver stopped {check_receiver.stops} time(s)")

    # As the application wires it: the recorder's source lets the check leave before its own join.
    recorder = WatchedLiveKitSource(Recorder(), NewestFrames(), before_join=world.service.yield_to_take)
    await recorder.prepare()
    assert order == ["the recorder joins with the check's receiver stopped 1 time(s)"]
    assert await refused(world.service.poll(), 404) == ENDED_FOR_TAKE
    assert ENDED_FOR_TAKE == "the check ended because a take started: the two never run together"
    # A take that starts with no check running ends nothing and is told nothing.
    await world.service.stop()
    await world.service.yield_to_take()
    assert await refused(world.service.poll(), 404) == NO_CHECK


async def test_a_check_is_refused_while_a_take_records_and_joins_no_room(world, tmp_path):
    world.taking = True
    assert await refused(world.service.start({"board": BOARD}), 409) == TAKE_RUNNING
    assert TAKE_RUNNING == (
        "a take is being recorded, and the check never runs beside one: finish or discard the take first"
    )
    assert FakeReceiver.instances == []
    # A take that starts while the installed files are being read is seen before the room is joined.
    answers = iter([False, True])
    racing = RoomWorld(tmp_path / "racing")
    racing.service._take_running = lambda: next(answers)
    assert await refused(racing.service.start({"board": BOARD}), 409) == TAKE_RUNNING
    assert FakeReceiver.instances == []
    # The take over, the check starts.
    world.taking = False
    assert (await world.service.start({"board": BOARD}))["video_room"] is True


async def _in_the_room_with_a_feed_whose_stop_raises(world) -> FakeReceiver:
    """A check in the room whose feed has died of something the feed does not expect: stopping it raises."""
    await world.joined()

    async def dead() -> None:
        raise KeyError("an exception the feed does not expect")

    world.service._check.pictures._source._feed.stop = dead
    return receiver()


async def test_a_leave_that_raises_refuses_no_take_and_the_room_is_still_left(world, caplog):
    joined = await _in_the_room_with_a_feed_whose_stop_raises(world)
    # The take's own hook: it must not raise into the recorder's join.
    await world.service.yield_to_take()
    assert joined.stops == 1
    assert await refused(world.service.poll(), 404) == ENDED_FOR_TAKE
    assert "The live calibration check did not leave cleanly" in caplog.text


async def test_a_leave_that_raises_answers_the_stop_and_does_not_cut_a_shutdown_short(world):
    joined = await _in_the_room_with_a_feed_whose_stop_raises(world)
    assert await world.service.stop() == {"phase": "stopped", "note": READS_ONLY}
    assert joined.stops == 1
    again = await _in_the_room_with_a_feed_whose_stop_raises(world)
    await world.service.aclose()
    assert again.stops == 1


@pytest.mark.parametrize(
    ("take_waits_s", "source_waits_s"),
    [(0.05, 5.0), (5.0, 0.02)],
    ids=["the take's own limit", "the limit of the check's leave"],
)
async def test_a_leave_that_stalls_does_not_hold_the_take_and_finishes_behind_it(
    world, monkeypatch, take_waits_s, source_waits_s
):
    monkeypatch.setattr(check_module, "YIELD_SECONDS", take_waits_s)
    monkeypatch.setattr(pictures_module, "LEAVE_SECONDS", source_waits_s)
    await world.joined()
    joined = receiver()
    # The room does not answer the leave.
    FakeReceiver.stop_gate = asyncio.Event()
    began = time.monotonic()
    await world.service.yield_to_take()
    assert time.monotonic() - began < 1.0
    # The check is over for the page and for the take, with its leave still under way.
    assert joined.stops == 0 and await refused(world.service.poll(), 404) == ENDED_FOR_TAKE
    # A shutdown gives a leave still under way a moment, and goes on without it.
    monkeypatch.setattr(check_module, "YIELD_SECONDS", 0.05)
    await world.service.aclose()
    assert joined.stops == 0
    FakeReceiver.stop_gate.set()
    await settled()
    assert joined.stops == 1


async def test_whatever_closing_a_checks_pictures_raises_the_check_is_over_and_nobody_is_failed(world, caplog):
    await world.joined()
    pictures = world.service._check.pictures
    close = pictures.close

    async def broken() -> None:
        await close()
        raise RuntimeError("pictures that could not be given up")

    pictures.close = broken
    assert await world.service.stop() == {"phase": "stopped", "note": READS_ONLY}
    assert receiver().stops == 1 and await refused(world.service.poll(), 404) == NO_CHECK
    assert "The live calibration check did not leave cleanly" in caplog.text


async def test_a_check_that_was_replaced_while_its_watcher_waited_is_not_ended_by_it(world):
    await world.joined()
    first = world.service._check
    async with world.service._changing:
        # The lease runs out while something else holds the service, and when the watcher is let in the
        # check it watched is no longer the one that runs.
        world.now += LEASE_SECONDS + 1.0
        await asyncio.sleep(0.05)
        world.service._check, world.service._ended = None, "ended by what held the service"
    await settled()
    # The watcher finds its check gone, ends nothing and says nothing of its own.
    assert receiver().stops == 0
    assert await refused(world.service.poll(), 404) == "ended by what held the service"
    await first.pictures.close()
    assert receiver().stops == 1


async def test_a_check_has_a_longest_length_however_long_a_page_keeps_asking(world):
    await world.joined()
    # A tab left open asks for ever: each poll renews the lease, and the check still ends.
    for _ in range(int(MAX_CHECK_SECONDS / 10.0) + 2):
        world.now += 10.0
        await asyncio.sleep(0.02)
        if receiver().stops:
            break
        assert (await world.service.poll())["phase"] == "checking"
    assert receiver().stops == 1
    assert await refused(world.service.poll(), 404) == ENDED_LONG
    assert ENDED_LONG == "the check ended after ten minutes, its longest: start it again to go on checking"
    assert MAX_CHECK_SECONDS == 600.0


async def test_a_join_that_is_given_up_is_said_and_never_waited_for(world):
    FakeReceiver.start_gate = asyncio.Event()
    await world.service.start({"board": BOARD})
    await settled()
    assert (await world.service.poll())["waiting"] == WAITING[JOINING]
    # The join is cancelled from outside the check, as a shutdown of its task would.
    world.service._check.pictures._joining.cancel()
    await settled()
    given_up = await world.service.poll()
    assert (given_up["waiting"], given_up["available"], given_up["video_room"]) == (None, False, False)
    assert given_up["unavailable_reason"] == (
        "the video room was left before this camera's pictures came, so the check has no picture of it: start "
        "the check again"
    )
    FakeReceiver.start_gate.set()


async def test_shutdown_leaves_the_room(world):
    await world.joined()
    await world.service.aclose()
    assert receiver().stops == 1
    # With no check running there is nothing to leave.
    await world.service.aclose()
    assert receiver().stops == 1


async def test_a_check_started_again_leaves_the_room_before_it_joins_it_again(world):
    await world.joined()
    first = receiver()
    FakeReceiver.start_gate = asyncio.Event()
    again = await world.service.start({"board": BOARD})
    await settled()
    # The first check's place in the room is given up before the second is taken.
    assert first.stops == 1 and len(FakeReceiver.instances) == 2 and receiver().stops == 0
    assert (again["check"], again["waiting"]) == (None, WAITING[JOINING])
    FakeReceiver.start_gate.set()


# --- a camera the capture server delivers, beside one that arrives over the room ------------------------------


async def test_a_camera_the_capture_server_delivers_joins_no_room_and_has_no_lease(tmp_path):
    world = RoomWorld(tmp_path)
    # The head role is filled by a camera the room does not carry.
    world.service._room = VideoRoom(lambda camera: None, lambda name: "token", LOCAL_CAPTURE, lambda: world.now)
    world.show(0.25)
    started = await world.service.start({"board": BOARD})
    assert (started["video_room"], started["waiting"], started["note"]) == (False, None, READS_ONLY)
    # Left alone for longer than a lease: it holds nothing, and goes on when the page asks again.
    world.now += 3 * LEASE_SECONDS
    await asyncio.sleep(0.05)
    world.show(0.5)
    assert (await world.service.poll())["available"] is True
    assert FakeReceiver.instances == []
    # A take ends it all the same: a check and a take never run together.
    await world.service.yield_to_take()
    assert await refused(world.service.poll(), 404) == ENDED_FOR_TAKE


async def test_the_capture_servers_pictures_have_nothing_to_wait_for_and_nothing_to_give_up():
    delivered = DeliveredPictures(SimpleNamespace(camera=lambda name: None), HEAD)
    delivered.open()
    assert (delivered.in_room, delivered.newest(), delivered.waiting(), delivered.failure()) == (
        False,
        None,
        None,
        None,
    )
    await delivered.close()


async def test_the_rooms_pictures_hold_no_place_in_the_room_before_they_are_opened_or_after_they_are_closed():
    unopened = RoomPictures(STREAM, lambda room_name: "token")
    # They would hold a place in the room, so a forgotten check must not keep them; they hold none yet.
    assert (unopened.leased, unopened.in_room) == (True, False)
    assert (unopened.newest(), unopened.waiting(), unopened.failure()) == (None, None, None)
    # Closing what was never opened joins nothing and leaves nothing.
    await unopened.close()
    assert FakeReceiver.instances == [] and unopened.in_room is False


# --- the application's own wiring -------------------------------------------------------------------------------


def test_the_real_application_joins_the_room_for_a_check_leaves_it_for_a_take_and_leaves_it_at_shutdown(
    monkeypatch, unused_tcp_port, tmp_path
):
    """The real application against the real CaptureServer in its mock mode. The mock offers its head camera as
    JPEGs; the check is told the camera arrives over LiveKit, so that it goes to the room, which is the
    recorder's tests' stand-in. Everything between the two is the application's."""
    from egocap_web import app as app_module
    from egocap_web.app import app as real_app

    camera, root = "head_human_camera", "/api/calibration"
    station_file = tmp_path / "station.yaml"
    station_file.write_text(f"video_sources:\n- type: oak_camera\n  name: {camera}\n", encoding="utf-8")
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(calibration))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    # The recorder's token function signs the check's room token; the key pair is made up.
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path / "recordings")
    server = _ServerThread(unused_tcp_port)
    try:
        with TestClient(real_app) as client:
            check, context, monitor = (
                client.app.state.calibration_check,
                client.app.state.recording_context,
                client.app.state.monitor,
            )
            auth = {"X-Control-Token": context.control_token}
            _poll_until_sync(lambda: monitor.snapshot().running and monitor.preview.camera(camera) is not None)
            width, height = monitor.camera_size(camera)
            stream = dataclasses.replace(livekit_stream(STREAM_ID, width=width, height=height), name=camera)
            lens = {
                "model": "pinhole",
                "K": [[0.7 * width, 0.0, width / 2], [0.0, 0.7 * width, height / 2], [0.0, 0.0, 1.0]],
                "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                "image_size_wh": [width, height],
            }
            (calibration / HEAD_INTRINSICS).write_text(json.dumps(lens))
            (calibration / HEAD_EXTRINSICS).write_text(
                json.dumps({POSE_SOURCE_KEY: OPENXR_POSES, "T_headset_camera": np.eye(4).tolist()})
            )
            roles = {"camera_roles": {"ego": camera}}
            assert client.put("/api/operator-settings", json=roles, headers=auth).status_code == 200
            # The tool reads the overview when it opens, which is when the stored roles are read again; it says
            # of this camera what the capture session says: delivered by the capture server.
            assert client.get(root, headers=auth).json()["cameras"][0]["video_room"] is False
            # The application asks the capture monitor which cameras arrive over LiveKit, and knows the capture
            # server is this machine. The mock delivers this camera itself, so the monitor is made to say it
            # arrives over LiveKit: the overview and the check both go by it.
            assert check._room.stream(camera) is None and check._room._capture_server_url.startswith(
                "ws://127.0.0.1:"
            )
            monitor.livekit_stream = lambda name: stream if name == camera else None
            assert client.get(root, headers=auth).json()["cameras"][0]["video_room"] is True

            started = client.post(f"{root}/check", json={"board": BOARD}, headers=auth)
            assert started.status_code == 200, started.json()
            assert (started.json()["video_room"], started.json()["waiting"]) == (True, WAITING[JOINING])
            _poll_until_sync(lambda: len(FakeReceiver.instances) == 1)
            joined = FakeReceiver.instances[0]
            # A token the room would accept: signed, for the stream's room.
            assert joined.token.count(".") == 2 and [s.name for s in joined.streams] == [camera]

            def send() -> None:
                client.portal.call(
                    joined.queues[STREAM_ID].put_nowait, room_frame(STREAM_ID, width=width, height=height)
                )

            send()
            _poll_until_sync(
                lambda: client.get(f"{root}/check", headers=auth).json()["waiting"] != WAITING[JOINING]
            )

            def looked() -> bool:
                send()
                return client.get(f"{root}/check", headers=auth).json()["check"] is not None

            # The room's pictures reach the check, at times the mock's tracking can be found around.
            _poll_until_sync(looked)
            status = client.get(f"{root}/check", headers=auth).json()
            assert status["available"] is True and status["check"]["board_visible"] is False
            assert joined.stops == 0

            # A take starts: the check has left the room before the recorder prepares its own video.
            take = client.post(f"{root}/recording", json={**CAMERA_TAKE, "mode": "intrinsic"}, headers=auth)
            assert take.status_code == 200, take.json()
            assert joined.stops == 1
            ended = client.get(f"{root}/check", headers=auth)
            assert (ended.status_code, ended.json()) == (404, {"detail": ENDED_FOR_TAKE})
            # And none is started beside the take.
            beside = client.post(f"{root}/check", json={"board": BOARD}, headers=auth)
            assert (beside.status_code, beside.json()) == (409, {"detail": TAKE_RUNNING})
            assert len(FakeReceiver.instances) == 1
            time.sleep(0.3)
            assert client.post(f"{root}/recording/cancel", json={}, headers=auth).status_code == 200

            # The take over, a check joins the room again, and the application leaves it when it shuts down.
            again = client.post(f"{root}/check", json={"board": BOARD}, headers=auth)
            assert again.status_code == 200, again.json()
            _poll_until_sync(lambda: len(FakeReceiver.instances) == 2)
            assert FakeReceiver.instances[1].stops == 0
        assert FakeReceiver.instances[1].stops == 1
    finally:
        server.stop()


def test_a_check_that_cannot_be_closed_does_not_cut_the_applications_shutdown_short(
    monkeypatch, unused_tcp_port, tmp_path, caplog
):
    """The real application against the real CaptureServer in its mock mode, shut down with a check whose
    closing raises: the steps of the shutdown after the check still run."""
    from egocap_web import app as app_module
    from egocap_web.app import app as real_app

    station_file = tmp_path / "station.yaml"
    station_file.write_text("video_sources:\n- type: oak_camera\n  name: head_human_camera\n", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path / "recordings")
    server = _ServerThread(unused_tcp_port)
    after: list[str] = []
    try:
        with TestClient(real_app) as client:
            state = client.app.state
            _poll_until_sync(lambda: state.monitor.snapshot().running)

            async def broken() -> None:
                raise KeyError("a check that cannot be closed")

            closing = state.calibration.aclose

            async def noted() -> None:
                after.append("the calibration tools were closed")
                await closing()

            state.calibration_check.aclose = broken
            state.calibration.aclose = noted
    finally:
        server.stop()
    assert after == ["the calibration tools were closed"]
    assert "The live calibration check could not be closed" in caplog.text
