# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The launcher's streams file as CaptureServer and the recorder take it: every stream is found by the track
the file states for it, whatever the tracks are called and however many there are."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from capture_server import livekit_receiver as lr
from capture_server import protocol
from capture_server.livekit_streams import load_livekit_streams
from egocap.calibration.files import ROLE_INTRINSICS, ROLE_LENS_INTRINSICS
from egocap.calibration.rectification_files import STREAMS_STATE_ENV, write_plan, write_streams_state
from egocap_web.livekit_recording import recordable_livekit_streams
from egocap_web.streams_state import SESSION_RECORD_NAME, SessionFiles, streams_state_from_env, streams_unknown
from tests.backend import test_livekit_receiver as receiving
from tests.backend import test_three_camera_run as three

EGOCAP = Path(__file__).resolve().parents[2]
# tools/ is a plain scripts directory, not a package.
sys.path.insert(0, str(EGOCAP / "tools"))
import start_system as launcher  # noqa: E402

fake_sdk = receiving.fake_sdk

#: A stereo head camera sent as two streams and two wrist cameras, at the sizes the bridge publishes.
FOUR = (("head_left", 1280, 992), ("head_right", 1280, 992), ("wrist_left", 960, 768), ("wrist_right", 960, 768))


def _offered(tmp_path: Path, streams=FOUR) -> tuple[protocol.LiveKitCameraStream, ...]:
    path = tmp_path / "streams.yaml"
    path.write_text(
        launcher.streams_yaml("ws://127.0.0.1:7880", "room", "bridge", streams, 30, launcher.TIMESTAMP_BASIS)
    )
    return load_livekit_streams(path)


def test_capture_server_offers_and_the_recorder_records_every_stream_of_a_four_stream_file(tmp_path):
    offered = _offered(tmp_path)
    protocol.check_livekit_streams(offered)
    assert [(one.name, one.track, one.width, one.height) for one in offered] == [
        (name, f"sensing-{name}", width, height) for name, width, height in FOUR
    ]
    # Every one of them is a recorded source, with or without a camera role.
    recorded = recordable_livekit_streams(SimpleNamespace(streams=offered))
    assert [one.name for one in recorded] == [name for name, _width, _height in FOUR]


async def test_the_recorders_receiver_finds_each_stream_by_the_track_its_descriptor_states(tmp_path, fake_sdk):
    offered = _offered(tmp_path, [("head", 8, 8), ("left_wrist", 8, 8), ("cam3", 8, 8), ("fourth", 8, 8)])
    receiver = lr.LiveKitFrameReceiver(list(offered), receiving.TOKEN, queue_frames=4)
    await receiver.start()
    try:
        # A track named as a role-named track used to be belongs to no stream of this file.
        receiving.subscribe(receiver, "sensing-wrist-left", who="bridge").push(receiving.event(99, frame_id=1))
        for value, stream in enumerate(offered, start=1):
            track = receiving.subscribe(receiver, launcher.stream_track(stream.name), who="bridge")
            track.push(receiving.event(value, frame_id=1))
        for value, stream in enumerate(offered, start=1):
            frame = await asyncio.wait_for(receiver.next_frame(stream.stream_id), 1)
            assert (frame.stream_id, int(frame.image[0, 0, 0])) == (stream.stream_id, value)
        assert sum(counter.received for counter in receiver.counters.values()) == len(offered)
    finally:
        await receiver.stop()


def test_a_run_of_four_streams_gives_a_session_the_files_of_its_roles_and_none_for_the_stream_without_one(
    tmp_path,
):
    """The launcher's own planning and writer, read by the backend: the fourth camera is in the record, as
    received, and no file of a role is made for it."""
    calibration, run = tmp_path / "calibration", tmp_path / "run"
    calibration.mkdir()
    run.mkdir()
    for role, record in three.lenses().items():
        (calibration / ROLE_INTRINSICS[role]).write_text(json.dumps(record, indent=2))
    write_plan(calibration, three.PLAN)
    # The fourth is spelt as a role is, and fills none.
    cameras = [*three.CAMERAS, ("wrist_left", (640, 496), None)]
    streams = [
        launcher.BridgedStream(name, launcher.stream_track(name), size, role) for name, size, role in cameras
    ]
    planned = launcher.plan_rectifications(streams, calibration, run)
    path = run / launcher.STREAMS_STATE_FILE
    write_streams_state(path, launcher.published_cameras(streams, planned), no_rectify=False)
    state = streams_state_from_env({STREAMS_STATE_ENV: str(path)})
    assert not streams_unknown(state) and list(state.cameras) == [name for name, _size, _role in cameras]
    extra = state.camera("wrist_left")
    assert (extra.role, extra.divisor, extra.published_size_wh) == (None, launcher.BRIDGE_DOWNSCALE, (320, 248))
    assert not state.rectified("wrist_left") and state.rectified("left_wrist")
    files = SessionFiles(state, lambda: calibration)
    names = [file.name for file in files.files]
    assert names[0] == SESSION_RECORD_NAME
    assert sorted(names[1:]) == sorted([*ROLE_INTRINSICS.values(), *ROLE_LENS_INTRINSICS.values()])
    assert files.ensure() is None and files.problem is None
    # The session's record is of the corrected cameras: the role wrist_left's is the camera saved under it,
    # and the stream that is spelt like the role has none.
    assert sorted(state.session_record()["cameras"]) == sorted(three.NAMES)
